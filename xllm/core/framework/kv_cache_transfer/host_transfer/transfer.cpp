/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "framework/kv_cache_transfer/host_transfer/transfer.h"

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_set>
#include <utility>

#include "framework/kv_cache_transfer/host_transfer/basic_transfer.h"
#include "framework/kv_cache_transfer/host_transfer/compact_transfer.h"
#include "framework/kv_cache_transfer/host_transfer/transfer_utils.h"
#include "platform/batch_memcpy.h"
#include "platform/device.h"
#include "platform/layer_synchronizer.h"
#include "platform/platform.h"
#include "platform/stream.h"

namespace xllm {
namespace {

using BlockKey = std::pair<int32_t, int64_t>;

class BlockKeyHash final {
 public:
  size_t operator()(const BlockKey& key) const {
    const size_t group_hash = std::hash<int32_t>{}(key.first);
    const size_t block_hash = std::hash<int64_t>{}(key.second);
    return group_hash ^
           (block_hash + 0x9e3779b9U + (group_hash << 6U) + (group_hash >> 2U));
  }
};

bool valid_mappings(const HostKVLayout& layout,
                    const std::vector<HostKVMapping>& mappings,
                    bool is_load,
                    std::unordered_set<BlockKey, BlockKeyHash>& destinations) {
  for (const HostKVMapping& mapping : mappings) {
    if (layout.find_group(mapping.group_id) == nullptr ||
        mapping.host_block_id < 0 ||
        mapping.host_block_id >= layout.host_block_count(mapping.group_id) ||
        mapping.device_block_id < 0 ||
        mapping.device_block_id >=
            layout.device_block_count(mapping.group_id)) {
      LOG(ERROR) << "Host KV request contains an unknown group or block.";
      return false;
    }

    const int64_t destination =
        is_load ? mapping.device_block_id : mapping.host_block_id;
    if (!destinations.emplace(mapping.group_id, destination).second) {
      LOG(ERROR) << "Host KV request contains a duplicate destination.";
      return false;
    }
  }
  return true;
}

bool valid_host_backed_layout(const HostKVLayout& layout) {
  for (const auto& group : layout.groups()) {
    for (const auto& layer : group.layers) {
      for (const auto& [role, tensor] : layer.device_roles) {
        if (!tensor.is_cpu() || layer.block_type != BlockType::KV) {
          LOG(ERROR) << "Host-backed Device copy requires CPU KV planes.";
          return false;
        }
      }
    }
  }
  return true;
}

class HostToHostKVTransfer final : public HostKVTransfer {
 public:
  HostToHostKVTransfer(HostKVLayout layout,
                       const Device& device,
                       bool restore_owner)
      : HostKVTransfer(std::move(layout)),
        device_(device),
        restore_owner_(restore_owner),
        valid_layout_(valid_host_backed_layout(this->layout())) {}

  HostKVLoadHandle prepare_load(bool draft = false) override {
    const uint32_t base_events = load_event_count();
    HostKVLoadHandle handle{
        create_layer_synchronizer(base_events + static_cast<uint32_t>(draft)),
        layers_per_event()};
    if (draft) {
      handle.draft_event_index = base_events;
    }
    return handle;
  }

  void drain() override {}

 protected:
  bool valid_request(const HostKVRequest& request,
                     bool is_load) const override {
    return valid_layout_ && HostKVTransfer::valid_request(request, is_load);
  }

  uint32_t load_event_count() const override { return 1; }
  uint32_t layers_per_event() const override {
    return static_cast<uint32_t>(layout().num_layers());
  }

  bool load_impl(const HostKVRequest& request,
                 const HostKVLoadHandle& handle) override {
    if (!copy_if_owner(request.target_mappings, handle.target_layer_ready) ||
        !copy_if_owner(request.draft_mappings)) {
      return false;
    }
    std::unique_ptr<Stream> stream = current_stream();
    if (!handle.synchronizer->record_stream(/*layer_index=*/0, stream.get())) {
      return false;
    }
    if (!request.draft_mappings.empty()) {
      const uint32_t draft_event =
          handle.draft_event_index.value_or(load_event_count());
      return handle.synchronizer->record_stream(
          static_cast<int64_t>(draft_event), stream.get());
    }
    return true;
  }

  bool load_draft_impl(const std::vector<HostKVMapping>& draft_mappings,
                       const std::shared_ptr<LayerSynchronizer>& synchronizer,
                       uint32_t draft_event_index) override {
    if (!copy_if_owner(draft_mappings)) {
      return false;
    }
    std::unique_ptr<Stream> stream = current_stream();
    return synchronizer->record_stream(static_cast<int64_t>(draft_event_index),
                                       stream.get());
  }

  bool offload_impl(const HostKVRequest& request) override {
    if (!request.target_mappings.empty() &&
        !copy_host_backed_device_blocks(
            layout(), request.target_mappings, /*is_load=*/false)) {
      return false;
    }
    if (!request.draft_mappings.empty() &&
        !copy_host_backed_device_blocks(
            layout(), request.draft_mappings, /*is_load=*/false)) {
      return false;
    }
    return true;
  }

 private:
  bool copy_if_owner(
      const std::vector<HostKVMapping>& mappings,
      const std::function<void(int64_t)>& layer_ready = {}) const {
    if (!restore_owner_ || mappings.empty()) {
      return true;
    }
    return copy_host_backed_device_blocks(
        layout(), mappings, /*is_load=*/true, layer_ready);
  }

  std::unique_ptr<Stream> current_stream() const {
    return device_.unwrap().is_cpu() ? nullptr : device_.current_stream();
  }

  Device device_;
  bool restore_owner_ = true;
  const bool valid_layout_;
};

}  // namespace

class CompositeHostKVTransfer final : public HostKVTransfer {
 public:
  CompositeHostKVTransfer(std::unique_ptr<HostKVTransfer> target_transfer,
                          std::unique_ptr<HostKVTransfer> draft_transfer)
      : target_transfer_(std::move(target_transfer)),
        draft_transfer_(std::move(draft_transfer)) {
    CHECK(target_transfer_ != nullptr)
        << "Composite host KV transfer requires a target transfer.";
    CHECK(draft_transfer_ != nullptr)
        << "Composite host KV transfer requires a draft transfer.";
  }

  ~CompositeHostKVTransfer() override { drain(); }

  HostKVLoadHandle prepare_load(bool draft = false) override {
    const uint32_t base_events = load_event_count();
    HostKVLoadHandle handle{
        create_layer_synchronizer(base_events + static_cast<uint32_t>(draft)),
        layers_per_event()};
    if (draft) {
      handle.draft_event_index = base_events;
    }
    return handle;
  }

  void drain() override {
    if (drained_) {
      return;
    }
    drained_ = true;
    draft_transfer_->drain();
    target_transfer_->drain();
  }

 protected:
  uint32_t load_event_count() const override {
    return target_transfer_->load_event_count();
  }
  uint32_t layers_per_event() const override {
    return target_transfer_->layers_per_event();
  }

  bool valid_request(const HostKVRequest& request,
                     bool is_load) const override {
    if (request.target_mappings.empty() && request.draft_mappings.empty()) {
      LOG(ERROR) << "Host KV request must not be empty.";
      return false;
    }
    if (!request.target_mappings.empty() &&
        !target_transfer_->valid_request(HostKVRequest{request.target_mappings},
                                         is_load)) {
      return false;
    }
    if (!request.draft_mappings.empty() &&
        !draft_transfer_->valid_request(
            HostKVRequest{{}, request.draft_mappings}, is_load)) {
      return false;
    }
    return true;
  }

  bool load_impl(const HostKVRequest& request,
                 const HostKVLoadHandle& handle) override {
    HostKVLoadHandle target_handle{handle.synchronizer,
                                   target_transfer_->layers_per_event()};
    target_handle.target_layer_ready = handle.target_layer_ready;
    if (!target_transfer_->load_impl(HostKVRequest{request.target_mappings},
                                     target_handle)) {
      return false;
    }
    if (request.draft_mappings.empty()) {
      return true;
    }
    const uint32_t draft_event =
        handle.draft_event_index.value_or(load_event_count());
    return draft_transfer_->load_draft_impl(
        request.draft_mappings, handle.synchronizer, draft_event);
  }

  bool offload_impl(const HostKVRequest& request) override {
    if (!request.target_mappings.empty() &&
        !target_transfer_->offload(HostKVRequest{request.target_mappings})) {
      return false;
    }
    if (!request.draft_mappings.empty() &&
        !draft_transfer_->offload(HostKVRequest{{}, request.draft_mappings})) {
      return false;
    }
    return true;
  }

 private:
  std::unique_ptr<HostKVTransfer> target_transfer_;
  std::unique_ptr<HostKVTransfer> draft_transfer_;
  bool drained_ = false;
};

HostKVTransfer::HostKVTransfer(HostKVLayout layout)
    : layout_(std::move(layout)) {}

bool HostKVTransfer::validate_load(const HostKVRequest& request,
                                   const HostKVLoadHandle& handle) const {
  return valid_request(request, /*is_load=*/true) &&
         valid_handle(request, handle);
}

bool HostKVTransfer::load(const HostKVRequest& request,
                          const HostKVLoadHandle& handle) {
  if (!validate_load(request, handle)) {
    if (handle.synchronizer != nullptr) {
      handle.synchronizer->abort();
    }
    return false;
  }
  const bool success = load_impl(request, handle);
  if (!success) {
    handle.synchronizer->abort();
  }
  return success;
}

bool HostKVTransfer::offload(const HostKVRequest& request) {
  if (!valid_request(request, /*is_load=*/false)) {
    return false;
  }
  return offload_impl(request);
}

bool HostKVTransfer::load_draft_impl(
    const std::vector<HostKVMapping>& draft_mappings,
    const std::shared_ptr<LayerSynchronizer>& synchronizer,
    uint32_t draft_event_index) {
  HostKVLoadHandle handle{synchronizer, layers_per_event(), draft_event_index};
  return load_impl(HostKVRequest{{}, draft_mappings}, handle);
}

bool HostKVTransfer::valid_request(const HostKVRequest& request,
                                   bool is_load) const {
  CHECK(layout_.has_value()) << "Host KV layout is not initialized.";
  if (request.target_mappings.empty() && request.draft_mappings.empty()) {
    LOG(ERROR) << "Host KV request must not be empty.";
    return false;
  }

  std::unordered_set<BlockKey, BlockKeyHash> destinations;
  destinations.reserve(request.target_mappings.size() +
                       request.draft_mappings.size());
  return valid_mappings(
             *layout_, request.target_mappings, is_load, destinations) &&
         valid_mappings(
             *layout_, request.draft_mappings, is_load, destinations);
}

bool HostKVTransfer::valid_handle(const HostKVRequest& request,
                                  const HostKVLoadHandle& handle) const {
  if (handle.synchronizer == nullptr) {
    LOG(ERROR) << "Host KV load requires a synchronizer.";
    return false;
  }
  const uint32_t expected_event_count =
      load_event_count() +
      static_cast<uint32_t>(!request.draft_mappings.empty());
  if (handle.synchronizer->size() != expected_event_count ||
      handle.layers_per_event != layers_per_event()) {
    LOG(ERROR) << "Host KV load handle does not match the transfer strategy.";
    return false;
  }
  return true;
}

std::unique_ptr<HostKVTransfer> create_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    const HostKVTransferConfig& config) {
  if (config.mode == HostKVTransferMode::AUTO &&
      Platform::supports_compact_host_kv_transfer()) {
    return std::make_unique<CompactHostKVTransfer>(std::move(layout),
                                                   device,
                                                   compute_stream,
                                                   config.layer_copy_batches,
                                                   /*batch_memcpy=*/nullptr,
                                                   CompactTransferConfig{});
  }
  return std::make_unique<BasicHostKVTransfer>(std::move(layout),
                                               device,
                                               compute_stream,
                                               config.layer_copy_batches,
                                               /*batch_memcpy=*/nullptr);
}

std::unique_ptr<HostKVTransfer> create_host_to_host_kv_transfer(
    HostKVLayout layout,
    const Device& device,
    bool restore_owner) {
  return std::make_unique<HostToHostKVTransfer>(
      std::move(layout), device, restore_owner);
}

std::unique_ptr<HostKVTransfer> create_composite_host_kv_transfer(
    std::unique_ptr<HostKVTransfer> target_transfer,
    std::unique_ptr<HostKVTransfer> draft_transfer) {
  return std::make_unique<CompositeHostKVTransfer>(std::move(target_transfer),
                                                   std::move(draft_transfer));
}

bool copy_host_backed_device_blocks(
    const HostKVLayout& layout,
    const std::vector<HostKVMapping>& mappings,
    bool is_load,
    const std::function<void(int64_t)>& layer_ready) {
  std::unordered_set<BlockKey, BlockKeyHash> destinations;
  destinations.reserve(mappings.size());
  if (!valid_mappings(layout, mappings, is_load, destinations) ||
      !valid_host_backed_layout(layout)) {
    return false;
  }
  const auto copy_block = [&](const HostKVGroupLayout& group,
                              const HostKVLayerLayout& layer,
                              const HostKVMapping& mapping) {
    for (const auto& [role, device_tensor] : layer.device_roles) {
      if (!is_load && group.offload_read_only_roles.contains(role)) {
        continue;
      }
      const torch::Tensor& host_tensor = group.host_roles.at(role);
      uint8_t* host_data = host_layer_ptr(
          host_tensor, mapping.host_block_id, layer.group_layer_slot);
      auto* device_data = static_cast<uint8_t*>(device_tensor.data_ptr()) +
                          mapping.device_block_id * device_tensor.stride(0) *
                              device_tensor.element_size();
      copy_host_block(
          host_data, device_data, group.role_block_regions.at(role), is_load);
    }
  };
  if (!layer_ready) {
    for (const HostKVMapping& mapping : mappings) {
      const HostKVGroupLayout& group = layout.group(mapping.group_id);
      for (const HostKVLayerLayout& layer : group.layers) {
        copy_block(group, layer, mapping);
      }
    }
    return true;
  }
  const GroupedHostKVMappings mappings_by_group = group_mappings(mappings);
  for (int64_t index = 0; index < layout.num_layers(); ++index) {
    for (const auto& group : layout.groups()) {
      const auto group_entries = mappings_by_group.find(group.group_id);
      if (group_entries == mappings_by_group.end()) {
        continue;
      }
      for (const auto& layer : group.layers) {
        if (layer.absolute_layer_id != index) {
          continue;
        }
        for (const HostKVMapping& mapping : group_entries->second) {
          copy_block(group, layer, mapping);
        }
        break;
      }
    }
    layer_ready(index);
  }
  return true;
}

}  // namespace xllm
