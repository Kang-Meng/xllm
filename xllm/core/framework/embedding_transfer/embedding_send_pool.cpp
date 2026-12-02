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

#include "core/framework/embedding_transfer/embedding_send_pool.h"

#include <ATen/record_function.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>
#include <glog/logging.h>

#include <optional>
#include <utility>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/scope_guard.h"

namespace xllm {

EmbeddingSendPool::EmbeddingSendPool(RegisteredSlabPool::Options options)
    : device_(options.device), pool_(std::move(options)) {
  if (!device_.is_cpu()) {
    completion_pool_ = std::make_unique<ThreadPool>(
        /*num_threads=*/1,
        /*cpu_binding=*/false,
        /*pool_name=*/"encoder-staging-completion");
  }
  thread_pool_ = std::make_unique<ThreadPool>(/*num_threads=*/1,
                                              /*cpu_binding=*/false,
                                              /*pool_name=*/"encoder-staging");
}

Status EmbeddingSendPool::stage_async(
    const std::vector<torch::Tensor>& tensors,
    std::vector<size_t> output_indices,
    const MMBatchData& cpu_inputs,
    const MMBatchData& device_inputs,
    StreamEventPtr producer_event,
    std::function<void(std::vector<torch::Tensor>)> on_ready) {
  std::lock_guard<std::mutex> lock(staging_mutex_);
  if (!thread_pool_) {
    return {StatusCode::UNAVAILABLE, "encoder output staging is stopped"};
  }
  auto staged = allocate(tensors, output_indices);
  if (!staged.hasValue()) {
    return std::move(staged).error();
  }

  thread_pool_->schedule([this,
                          producer_event = std::move(producer_event),
                          retained_cpu_inputs = cpu_inputs,
                          retained_device_inputs = device_inputs,
                          sources = tensors,
                          output_indices = std::move(output_indices),
                          destinations = std::move(staged).value(),
                          on_ready = std::move(on_ready)]() mutable {
    const c10::InferenceMode inference_mode;
    const torch::DeviceGuard guard(device_);
    auto copied = copy(sources, output_indices, destinations, producer_event);
    // Copy and event wait can outlive the submission task.
    auto finish = [device = device_,
                   producer_event = std::move(producer_event),
                   copied = std::move(copied),
                   retained_cpu_inputs = std::move(retained_cpu_inputs),
                   retained_device_inputs = std::move(retained_device_inputs),
                   sources = std::move(sources),
                   destinations = std::move(destinations),
                   on_ready = std::move(on_ready)]() mutable {
      const torch::DeviceGuard guard(device);
      CHECK(!copied || copied->synchronize())
          << "Encoder copy completion is unknown";
      copied.reset();
      producer_event.reset();
      retained_cpu_inputs = {};
      retained_device_inputs = {};
      sources.clear();
      on_ready(std::move(destinations));
    };
    if (completion_pool_) {
      completion_pool_->schedule(std::move(finish));
    } else {
      finish();
    }
  });
  return {};
}

void EmbeddingSendPool::shutdown() {
  std::unique_ptr<ThreadPool> worker;
  {
    std::lock_guard<std::mutex> lock(staging_mutex_);
    worker = std::move(thread_pool_);
  }
  if (worker) {
    // All copy events must be queued before draining their completion worker.
    worker.reset();
    completion_pool_.reset();
  }
}

folly::Expected<std::vector<torch::Tensor>, Status> EmbeddingSendPool::allocate(
    const std::vector<torch::Tensor>& tensors,
    std::span<const size_t> output_indices) {
  std::vector<int64_t> lengths;
  lengths.reserve(output_indices.size());
  for (size_t index : output_indices) {
    const auto& tensor = tensors[index];
    const bool is_supported = tensor.defined() && tensor.device() == device_ &&
                              tensor.layout() == torch::kStrided &&
                              (tensor.scalar_type() == torch::kFloat32 ||
                               tensor.scalar_type() == torch::kFloat16 ||
                               tensor.scalar_type() == torch::kBFloat16);
    const auto bytes =
        is_supported ? embedding_nbytes(tensor.sizes(), tensor.scalar_type())
                     : std::nullopt;
    if (!bytes) {
      return folly::makeUnexpected(
          Status{StatusCode::INVALID_ARGUMENT,
                 "embedding send pool requires nonempty float features on its "
                 "device"});
    }
    lengths.emplace_back(*bytes);
  }
  const auto allocations = pool_.allocate(lengths);
  if (!allocations) {
    return folly::makeUnexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED,
               "embedding send pool capacity exhausted"});
  }
  std::vector<torch::Tensor> destinations;
  destinations.reserve(output_indices.size());
  for (size_t index = 0; index < output_indices.size(); ++index) {
    const auto& tensor = tensors[output_indices[index]];
    destinations.emplace_back(
        (*allocations)[index]->tensor(tensor.sizes(), tensor.options()));
  }
  return destinations;
}

StreamEventPtr EmbeddingSendPool::copy(
    const std::vector<torch::Tensor>& tensors,
    std::span<const size_t> output_indices,
    std::vector<torch::Tensor>& destinations,
    const StreamEventPtr& producer_event) {
  if (!device_.is_cpu() && !copy_stream_) {
    Device device(device_);
    copy_stream_ = device.get_stream_from_pool();
  }
  c10::OptionalStreamGuard stream_guard;
  if (copy_stream_) {
    stream_guard.reset_stream(copy_stream_->get_stream()->unwrap());
    CHECK(copy_stream_->wait_event(producer_event))
        << "Encoder production completion is unknown";
  } else {
    CHECK(!producer_event || producer_event->synchronize())
        << "Encoder production completion is unknown";
  }
  ScopeGuard complete([this] {
    CHECK(!copy_stream_ || copy_stream_->synchronize() == 0)
        << "Encoder copy completion is unknown";
  });
  {
    RECORD_FUNCTION("xllm::embedding_staging_copy",
                    c10::ArrayRef<c10::IValue>{});
    for (size_t index = 0; index < destinations.size(); ++index) {
      destinations[index].copy_(tensors[output_indices[index]],
                                /*non_blocking=*/true);
    }
  }
  auto copied = copy_stream_ ? copy_stream_->record_event() : nullptr;
  if (copied) {
    complete.dismiss();
  }
  return copied;
}

}  // namespace xllm
