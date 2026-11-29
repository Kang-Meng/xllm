/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"

#include <Mooncake/mooncake-transfer-engine/include/transport/ascend_transport/ascend_direct_transport/ascend_direct_transport.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace xllm {

namespace mooncake_embedding_internal {

void wait_for_writes(size_t task_count,
                     bool submitted,
                     const QueryTask& query_task,
                     const EmbeddingTransfer::WriteCompletion& complete,
                     const FreeBatch& free_batch) {
  CHECK_GT(task_count, 0u);
  if (!submitted) {
    // A batch the transport never accepted has no queryable completion.
    for (size_t task_index = 0; task_index < task_count; ++task_index) {
      complete(task_index, EmbeddingTargetWriteState::FAILED);
    }
    CHECK(free_batch()) << "Mooncake embedding batch release failed";
    return;
  }
  using State = mooncake::TransferStatusEnum;
  constexpr auto kMaxBackoff = std::chrono::microseconds(2000);
  auto backoff = std::chrono::microseconds(50);
  std::vector<size_t> pending(task_count);
  std::iota(pending.begin(), pending.end(), size_t{0});
  while (!pending.empty()) {
    const size_t before = pending.size();
    for (size_t next = 0; next < pending.size();) {
      const size_t task_index = pending[next];
      const auto status = query_task(task_index);
      CHECK(status.has_value())
          << "Mooncake embedding write completion is unknown: query failed";
      if (*status == State::COMPLETED || *status == State::FAILED) {
        pending[next] = pending.back();
        pending.pop_back();
        if (pending.empty()) {
          CHECK(free_batch()) << "Mooncake embedding batch release failed";
        }
        complete(task_index,
                 *status == State::COMPLETED
                     ? EmbeddingTargetWriteState::SUCCEEDED
                     : EmbeddingTargetWriteState::FAILED);
        continue;
      }
      CHECK(*status == State::WAITING || *status == State::PENDING)
          << "Mooncake embedding write completion is unknown: status="
          << static_cast<int32_t>(*status);
      ++next;
    }
    if (pending.size() == before) {
      // Keep all buffers pinned until the transport confirms completion.
      std::this_thread::sleep_for(backoff);
      backoff = std::min(backoff * 2, kMaxBackoff);
    }
  }
}

}  // namespace mooncake_embedding_internal

MooncakeEmbeddingTransfer::MooncakeEmbeddingTransfer(TransferEngine* engine,
                                                     std::string endpoint)
    : engine_(engine), endpoint_(std::move(endpoint)) {}

std::shared_ptr<MooncakeEmbeddingTransfer> MooncakeEmbeddingTransfer::open(
    uint16_t listen_port,
    const torch::Device& device) {
  if (device.type() != torch::kPrivateUse1) {
    LOG(ERROR) << "Embedding transfer requires an NPU device";
    return nullptr;
  }
  const torch::DeviceGuard guard(device);
  auto& core = MooncakeTransferEngineCore::get_instance();
  if (!core.initialize(listen_port, device)) {
    return nullptr;
  }
  TransferEngine* const engine = core.engine();
  if (engine == nullptr) {
    return nullptr;
  }
  if (engine->isUsingTent() || dynamic_cast<mooncake::AscendDirectTransport*>(
                                   engine->getTransport("ascend")) == nullptr) {
    LOG(ERROR) << "Embedding transfer requires AscendDirectTransport";
    return nullptr;
  }
  return std::shared_ptr<MooncakeEmbeddingTransfer>(
      new MooncakeEmbeddingTransfer(engine, core.addr()));
}

RegisteredSlabPool::Options MooncakeEmbeddingTransfer::build_slab_options(
    const std::shared_ptr<MooncakeEmbeddingTransfer>& transfer,
    int64_t capacity_bytes,
    const torch::Device& device) {
  return {.capacity_bytes = capacity_bytes,
          .device = device,
          .register_memory =
              [transfer](const torch::Tensor& storage) {
                return transfer->register_memory(storage);
              },
          .owner = transfer};
}

RegisteredSlabPool::RegistrationResult
MooncakeEmbeddingTransfer::register_memory(const torch::Tensor& storage) {
  const size_t storage_bytes = storage.nbytes();
  const torch::Device device = storage.device();
  const torch::DeviceGuard guard(device);
  void* const storage_address = storage.data_ptr();
  const uintptr_t original = reinterpret_cast<uintptr_t>(storage_address);
  const auto snapshot = c10_npu::NPUCachingAllocator::snapshot();
  const auto segment = std::find_if(
      snapshot.segments.begin(),
      snapshot.segments.end(),
      [&](const auto& candidate) {
        const uintptr_t base = static_cast<uintptr_t>(candidate.address);
        return candidate.device == device.index() && original >= base &&
               original - base <= candidate.total_size &&
               storage_bytes <= candidate.total_size - (original - base);
      });
  if (segment == snapshot.segments.end()) {
    return {.error_code = -EINVAL};
  }
  void* address =
      reinterpret_cast<void*>(static_cast<uintptr_t>(segment->address));
  const size_t bytes = segment->total_size;
  const int32_t error = engine_->registerLocalMemory(address,
                                                     bytes,
                                                     kNonKvNpuLocation,
                                                     /*remote_accessible=*/true,
                                                     /*update_metadata=*/true);
  if (error != 0) {
    return {.error_code = error};
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    registered_storage_.emplace_back(storage);
  }
  return {.owner =
              std::shared_ptr<const void>(shared_from_this(), storage_address)};
}

void MooncakeEmbeddingTransfer::write_batch(
    std::span<const EmbeddingWrite> writes,
    const WriteCompletion& complete) {
  if (writes.empty()) {
    return;
  }
  // Every source is staged in this transfer's send pool on one device.
  const torch::DeviceGuard guard(writes.front().source->device());
  TransferEngine* const engine = engine_;
  std::vector<mooncake::TransferRequest> requests;
  requests.reserve(writes.size());
  std::vector<size_t> write_indices;
  write_indices.reserve(writes.size());
  for (size_t index = 0; index < writes.size(); ++index) {
    const auto& target = writes[index].target;
    const mooncake::SegmentHandle handle = engine->openSegment(target.endpoint);
    // MultiTransport expects all target segments to route to valid transports.
    const auto segment =
        handle == static_cast<mooncake::SegmentHandle>(-1)
            ? nullptr
            : engine->getMetadata()->getSegmentDescByID(handle);
    if (!segment || segment->protocol != "ascend") {
      complete(index, EmbeddingTargetWriteState::FAILED);
      continue;
    }
    // One submission lets the transport group writes to the same target.
    mooncake::TransferRequest request;
    request.opcode = mooncake::TransferRequest::WRITE;
    request.source = writes[index].source->data_ptr();
    request.target_id = handle;
    request.target_offset = target.address;
    request.length = target.length;
    requests.emplace_back(request);
    write_indices.emplace_back(index);
  }
  if (requests.empty()) {
    return;
  }

  const mooncake::BatchID id = engine->allocateBatchID(requests.size());
  if (id == static_cast<mooncake::BatchID>(ERR_MEMORY) ||
      id == mooncake::INVALID_BATCH_ID) {
    for (size_t index : write_indices) {
      complete(index, EmbeddingTargetWriteState::FAILED);
    }
    return;
  }
  const auto submitted = engine->submitTransfer(id, requests);
  if (!submitted.ok()) {
    LOG(ERROR) << "Mooncake embedding submit failed: " << submitted.message();
  }
  mooncake_embedding_internal::wait_for_writes(
      requests.size(),
      submitted.ok(),
      [&](size_t index) -> std::optional<mooncake::TransferStatusEnum> {
        mooncake::TransferStatus status;
        const auto queried = engine->getTransferStatus(id, index, status);
        if (!queried.ok()) {
          LOG(ERROR) << "Mooncake embedding query failed: "
                     << queried.message();
          return std::nullopt;
        }
        return status.s;
      },
      [&](size_t index, EmbeddingTargetWriteState state) {
        complete(write_indices[index], state);
      },
      [&] {
        const auto released = engine->freeBatchID(id);
        if (!released.ok()) {
          LOG(ERROR) << "Mooncake embedding free failed: "
                     << released.message();
        }
        return released.ok();
      });
}

}  // namespace xllm
