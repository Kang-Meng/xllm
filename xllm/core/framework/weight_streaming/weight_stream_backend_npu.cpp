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

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/framework/weight_streaming/weight_stream_backend.h"

namespace xllm {
namespace {

constexpr uint64_t kAlignment = 512;
uint64_t align_bytes(uint64_t bytes) {
  return ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
}
void check_acl(aclError result, const char* operation) {
  if (result != ACL_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": ACL error " +
                             std::to_string(result));
  }
}
class CopyStream final {
 public:
  explicit CopyStream(torch::Device device) : device_(std::move(device)) {
    c10::DeviceGuard guard(device_);
    // DeviceGuard may select the device lazily. Raw ACL resource creation
    // requires its primary context to be materialized first.
    check_acl(c10_npu::SetDevice(device_.index()),
              "initialize weight copy device");
    check_acl(aclrtCreateStream(&stream_), "create weight copy stream");
  }
  CopyStream(const CopyStream&) = delete;
  CopyStream& operator=(const CopyStream&) = delete;
  ~CopyStream() {
    c10::DeviceGuard guard(device_);
    if (stream_ != nullptr && aclrtDestroyStream(stream_) != ACL_SUCCESS) {
      LOG(ERROR) << "Failed to destroy weight copy stream";
    }
  }
  aclrtStream stream() const { return stream_; }
  c10::DeviceIndex device_index() const { return device_.index(); }
  void synchronize() const {
    check_acl(aclrtSynchronizeStream(stream_), "retire weight copy stream");
  }

 private:
  torch::Device device_;
  aclrtStream stream_ = nullptr;
};

// Keep ACL copies and their control events in one submission domain. stream()
// flushes queued Torch commands to the compute stream, without waiting for NPU
// completion. The independently owned copy stream never runs Torch commands.
class NpuEvent final : public WeightStreamEvent {
 public:
  NpuEvent() = default;
  NpuEvent(const NpuEvent&) = delete;
  NpuEvent& operator=(const NpuEvent&) = delete;
  ~NpuEvent() override {
    if (event_ != nullptr) {
      c10::DeviceGuard guard(torch::Device(torch::kPrivateUse1, device_index_));
      if (aclrtDestroyEvent(event_) != ACL_SUCCESS) {
        LOG(ERROR) << "Failed to destroy weight streaming event";
      }
    }
  }
  void record(const c10_npu::NPUStream& stream) {
    _record(stream.stream(), stream.device_index());
  }
  void record(const CopyStream& stream) {
    _record(stream.stream(), stream.device_index());
  }
  void block(const c10_npu::NPUStream& stream) const {
    _block(stream.stream());
  }
  void block(const CopyStream& stream) const { _block(stream.stream()); }
  bool query() const override {
    if (event_ == nullptr) {
      return false;
    }
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    check_acl(aclrtQueryEventStatus(event_, &status), "query weight event");
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
  }
  void synchronize() const override {
    check_acl(aclrtSynchronizeEvent(event_), "retire weight event");
  }

 private:
  void _record(aclrtStream stream, c10::DeviceIndex device_index) {
    if (event_ == nullptr) {
      device_index_ = device_index;
      check_acl(aclrtCreateEventWithFlag(&event_, ACL_EVENT_SYNC),
                "create weight event");
    }
    check_acl(aclrtRecordEvent(event_, stream), "record weight event");
  }
  void _block(aclrtStream stream) const {
    if (event_ == nullptr) {
      throw std::logic_error("weight dependency was not recorded before wait");
    }
    check_acl(aclrtStreamWaitEvent(stream, event_), "wait for weight event");
  }
  c10::DeviceIndex device_index_ = -1;
  aclrtEvent event_ = nullptr;
};
using StorageDesc =
    decltype(std::declval<torch_npu::NPUStorageImpl>().npu_desc_);

class Buffer final {
 public:
  Buffer(torch::Device target, uint64_t size)
      : bytes_(size), device_(std::move(target)) {
    check_acl(aclrtMalloc(&address_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST),
              "allocate weight buffer");
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    c10::DeviceGuard guard(device_);
    if (address_ != nullptr && aclrtFree(address_) != ACL_SUCCESS) {
      LOG(ERROR) << "Failed to free weight buffer";
    }
  }
  void* address() const { return address_; }
  uint64_t bytes() const { return bytes_; }
  const torch::Device& device() const { return device_; }

 private:
  void* address_ = nullptr;
  uint64_t bytes_;
  torch::Device device_;
};
class PinnedBuffer final {
 public:
  PinnedBuffer(torch::Device device, uint64_t bytes)
      : device_(std::move(device)), bytes_(bytes) {
    c10::DeviceGuard guard(device_);
    check_acl(aclrtMallocHost(&address_, bytes),
              "allocate pinned weight group");
  }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() {
    c10::DeviceGuard guard(device_);
    if (address_ != nullptr && aclrtFreeHost(address_) != ACL_SUCCESS) {
      LOG(ERROR) << "Failed to free pinned weight group";
    }
  }
  void* address() const { return address_; }
  uint64_t bytes() const { return bytes_; }

 private:
  torch::Device device_;
  uint64_t bytes_;
  void* address_ = nullptr;
};
struct TensorLayout final {
  uint64_t offset = 0;
  uint64_t bytes = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t storage_offset = 0;
  torch::ScalarType dtype;
  StorageDesc storage_desc;
};
uint64_t physical_weight_bytes(const torch::Tensor& weight) {
  const auto* storage = static_cast<torch_npu::NPUStorageImpl*>(
      weight.storage().unsafeGetStorageImpl());
  uint64_t physical = static_cast<uint64_t>(weight.element_size());
  if (storage->npu_desc_.storage_sizes_.empty()) {
    return weight.storage().nbytes();
  }
  for (int64_t dimension : storage->npu_desc_.storage_sizes_) {
    physical *= static_cast<uint64_t>(dimension);
  }
  // Include full backing for aliases, and NZ padding even when logical
  // Storage::nbytes differs from the backend physical storage descriptor.
  return std::max<uint64_t>(physical, weight.storage().nbytes());
}

struct LayerStorage final {
  uint64_t group_offset = 0;
  std::vector<char> staging;
  std::vector<TensorLayout> tensors;
};

torch::Tensor bind_tensor(const TensorLayout& layout,
                          uint64_t layer_offset,
                          const std::shared_ptr<Buffer>& buffer) {
  auto options =
      torch::TensorOptions().dtype(layout.dtype).device(buffer->device());
  auto tensor = torch::empty({0}, options);
  void* address =
      static_cast<char*>(buffer->address()) + layer_offset + layout.offset;
  auto* owner = new std::shared_ptr<Buffer>(buffer);
  torch::DataPtr data(
      address,
      owner,
      [](void* context) {
        delete static_cast<std::shared_ptr<Buffer>*>(context);
      },
      buffer->device());
  auto create = c10::GetStorageImplCreate(buffer->device().type());
  auto storage = create(c10::StorageImpl::use_byte_size_t(),
                        c10::SymInt(layout.bytes),
                        std::move(data),
                        c10::GetAllocator(buffer->device().type()),
                        false);
  tensor.set_(torch::Storage(std::move(storage)),
              layout.storage_offset,
              layout.sizes,
              layout.strides);
  auto* npu_storage = static_cast<torch_npu::NPUStorageImpl*>(
      tensor.storage().unsafeGetStorageImpl());
  npu_storage->npu_desc_ = layout.storage_desc;
  return tensor;
}

class NpuWeightStreamBackend final : public WeightStreamBackend {
 public:
  explicit NpuWeightStreamBackend(const torch::Device& device)
      : device_(device), copy_stream_(device) {
    c10::DeviceGuard guard(device_);
    check_acl(aclrtGetCurrentContext(&copy_context_),
              "get weight copy context");
  }

  void register_resident_layer(
      const std::vector<torch::Tensor>& weights) override {
    for (const auto& weight : weights) {
      if (weight.device() != device_) {
        throw std::invalid_argument(
            "resident weight is not on the model device");
      }
      if (resident_storages_.insert(weight.storage().data_ptr().get()).second) {
        resident_bytes_ += physical_weight_bytes(weight);
      }
    }
  }

  void stage_layer(const std::vector<torch::Tensor>& weights,
                   bool group_complete) override {
    c10::DeviceGuard guard(device_);
    c10_npu::getCurrentNPUStream(device_.index()).synchronize();
    LayerStorage layer;
    layer.tensors.reserve(weights.size());
    std::unordered_map<void*, uint64_t> storage_offsets;
    for (const auto& weight : weights) {
      if (weight.device() != device_ || weight.numel() == 0) {
        throw std::invalid_argument(
            "streamed weight must be a nonempty tensor on the model device");
      }
      void* source = weight.storage().data_ptr().get();
      const uint64_t bytes = physical_weight_bytes(weight);
      uint64_t offset;
      auto previous = storage_offsets.find(source);
      if (previous != storage_offsets.end()) {
        offset = previous->second;
      } else {
        offset = align_bytes(layer.staging.size());
        layer.staging.resize(offset + bytes);
        check_acl(aclrtMemcpy(layer.staging.data() + offset,
                              bytes,
                              source,
                              bytes,
                              ACL_MEMCPY_DEVICE_TO_HOST),
                  "stage packed decoder weight");
        storage_offsets.emplace(source, offset);
      }
      const auto* storage = static_cast<torch_npu::NPUStorageImpl*>(
          weight.storage().unsafeGetStorageImpl());
      layer.tensors.push_back({offset,
                               bytes,
                               weight.sizes().vec(),
                               weight.strides().vec(),
                               weight.storage_offset(),
                               weight.scalar_type(),
                               storage->npu_desc_});
    }
    if (layer.staging.empty()) {
      throw std::invalid_argument("streamed decoder layer has no weights");
    }
    layer.staging.resize(align_bytes(layer.staging.size()));
    layer.group_offset = pending_group_bytes_;
    const uint64_t bytes = layer.staging.size();
    layers_.emplace_back(std::move(layer));
    pending_group_bytes_ += bytes;
    if (group_complete) {
      _pack_group();
    }
  }

  size_t slot_count() const override { return slots_.size(); }

  WeightStreamMemoryUsage allocate_slots() override {
    c10::DeviceGuard guard(device_);
    for (auto& slot : slots_) {
      slot = std::make_shared<Buffer>(device_, max_group_bytes_);
    }
    return {resident_bytes_, pinned_bytes_, max_group_bytes_ * slots_.size()};
  }

  std::vector<torch::Tensor> bind_layer(size_t layer, size_t slot) override {
    c10::DeviceGuard guard(device_);
    const auto& storage = layers_[layer];
    std::vector<torch::Tensor> weights;
    weights.reserve(storage.tensors.size());
    for (const auto& tensor : storage.tensors) {
      weights.emplace_back(
          bind_tensor(tensor, storage.group_offset, slots_[slot]));
    }
    return weights;
  }

  void release_storage() override {
    host_groups_.clear();
    layers_.clear();
    slots_ = {};
  }

  void enter_copy_context() override {
    check_acl(aclrtSetCurrentContext(copy_context_), "set weight copy context");
  }

  c10::Stream current_compute_stream() const override {
    return c10_npu::getCurrentNPUStream(device_.index()).unwrap();
  }

  std::shared_ptr<WeightStreamEvent> copy_group_async(size_t group,
                                                      size_t slot) override {
    const auto& device = slots_[slot];
    const auto& host = host_groups_[group];
    check_acl(aclrtMemcpyAsync(device->address(),
                               device->bytes(),
                               host->address(),
                               host->bytes(),
                               ACL_MEMCPY_HOST_TO_DEVICE,
                               copy_stream_.stream()),
              "load decoder weight group");
    return record_copy_event();
  }

  std::shared_ptr<WeightStreamEvent> record_copy_event() override {
    auto event = std::make_shared<NpuEvent>();
    event->record(copy_stream_);
    return event;
  }

  std::shared_ptr<WeightStreamEvent> record_compute_event(
      c10::Stream stream) override {
    auto event = std::make_shared<NpuEvent>();
    event->record(c10_npu::NPUStream(stream));
    return event;
  }

  void wait_on_copy(const WeightStreamEvent& event) override {
    static_cast<const NpuEvent&>(event).block(copy_stream_);
  }

  void wait_on_compute(c10::Stream stream,
                       const WeightStreamEvent& event) override {
    static_cast<const NpuEvent&>(event).block(c10_npu::NPUStream(stream));
  }

  void synchronize_copy() override { copy_stream_.synchronize(); }

 private:
  void _pack_group() {
    const uint64_t bytes = pending_group_bytes_;
    auto host = std::make_unique<PinnedBuffer>(device_, bytes);
    auto* address = static_cast<char*>(host->address());
    host_groups_.emplace_back(std::move(host));
    // Only the current group needs temporary Host staging.
    for (; packed_layers_ < layers_.size(); ++packed_layers_) {
      auto& layer = layers_[packed_layers_];
      std::memcpy(address + layer.group_offset,
                  layer.staging.data(),
                  layer.staging.size());
      std::vector<char>().swap(layer.staging);
    }
    max_group_bytes_ = std::max(max_group_bytes_, bytes);
    pinned_bytes_ += bytes;
    pending_group_bytes_ = 0;
  }

  torch::Device device_;
  CopyStream copy_stream_;
  aclrtContext copy_context_ = nullptr;
  std::vector<LayerStorage> layers_;
  std::unordered_set<void*> resident_storages_;
  std::vector<std::unique_ptr<PinnedBuffer>> host_groups_;
  std::array<std::shared_ptr<Buffer>, 2> slots_;
  size_t packed_layers_ = 0;
  uint64_t resident_bytes_ = 0;
  uint64_t pending_group_bytes_ = 0;
  uint64_t max_group_bytes_ = 0;
  uint64_t pinned_bytes_ = 0;
};

}  // namespace

std::unique_ptr<WeightStreamBackend> make_npu_weight_stream_backend(
    const torch::Device& device) {
  return std::make_unique<NpuWeightStreamBackend>(device);
}

}  // namespace xllm
