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

#include "framework/kv_cache_transfer/host_transfer/compact_load_executor.h"

#include <glog/logging.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <sstream>
#include <utility>

#include "platform/batch_memcpy.h"
#include "platform/layer_synchronizer.h"

namespace xllm {
namespace {

std::vector<int64_t> make_staging_shape(
    const std::vector<int64_t>& device_block_shape,
    int64_t blocks_per_chunk,
    int64_t layer_count) {
  std::vector<int64_t> shape;
  shape.reserve(device_block_shape.size() + 2);
  shape.emplace_back(blocks_per_chunk);
  shape.emplace_back(layer_count);
  shape.insert(
      shape.end(), device_block_shape.begin(), device_block_shape.end());
  return shape;
}

const torch::Tensor& find_ref_device_tensor(const HostKVGroupLayout& group,
                                            KVCacheTensorRole::Value role) {
  for (const HostKVLayerLayout& layer : group.layers) {
    auto it = layer.device_roles.find(role);
    if (it != layer.device_roles.end()) {
      return it->second;
    }
  }
  LOG(FATAL) << "Compact H2D active role is missing its device tensor.";
}

void append_direct_h2d(const torch::Tensor& host_tensor,
                       const torch::Tensor& device_staging,
                       int64_t host_block_id,
                       int64_t mapping_offset,
                       int64_t slot_begin,
                       int64_t span_layers,
                       std::vector<torch::Tensor>* sources,
                       std::vector<torch::Tensor>* destinations) {
  torch::Tensor source =
      host_tensor[host_block_id].narrow(/*dim=*/0, slot_begin, span_layers);
  torch::Tensor destination = device_staging[mapping_offset].narrow(
      /*dim=*/0, /*start=*/0, span_layers);
  if (source.sizes() != destination.sizes()) {
    source = byte_view(source);
    destination = byte_view(destination);
  }
  sources->emplace_back(std::move(source));
  destinations->emplace_back(std::move(destination));
}

void append_slice_h2d(const torch::Tensor& host_tensor,
                      const torch::Tensor& device_staging,
                      const HostBlockAccessPlan& plan,
                      int64_t host_block_id,
                      int64_t mapping_offset,
                      int64_t slot_begin,
                      const std::vector<int64_t>& active_slots,
                      std::vector<torch::Tensor>* sources,
                      std::vector<torch::Tensor>* destinations) {
  const int64_t host_offset = static_cast<int64_t>(plan.host_offset);
  const int64_t slice_bytes = static_cast<int64_t>(plan.bytes);
  for (int64_t layer_slot : active_slots) {
    sources->emplace_back(byte_view(host_tensor[host_block_id][layer_slot])
                              .narrow(/*dim=*/0, host_offset, slice_bytes));
    destinations->emplace_back(
        byte_view(device_staging[mapping_offset][layer_slot - slot_begin]));
  }
}

void stage_and_append_h2d(const torch::Tensor& host_tensor,
                          const torch::Tensor& host_staging,
                          const torch::Tensor& device_staging,
                          const std::vector<HostCacheCopyRegion>& regions,
                          const std::vector<HostKVMapping>& mappings,
                          size_t offset,
                          size_t count,
                          int64_t slot_begin,
                          int64_t span_layers,
                          int64_t max_span_layers,
                          size_t block_bytes,
                          const std::vector<int64_t>& active_slots,
                          std::vector<torch::Tensor>* sources,
                          std::vector<torch::Tensor>* destinations) {
  const size_t span_bytes = static_cast<size_t>(span_layers) * block_bytes;
  uint8_t* const staging_base = host_staging.data_ptr<uint8_t>();
  for (size_t i = 0; i < count; ++i) {
    const int64_t host_block_id = mappings[offset + i].host_block_id;
    uint8_t* const staging_block = staging_base + i * span_bytes;
    for (int64_t layer_slot : active_slots) {
      const size_t staging_layer = static_cast<size_t>(layer_slot - slot_begin);
      copy_host_block(host_layer_ptr(host_tensor, host_block_id, layer_slot),
                      staging_block + staging_layer * block_bytes,
                      regions,
                      /*is_load=*/true);
    }
  }

  if (span_layers == max_span_layers) {
    const int64_t total_bytes = static_cast<int64_t>(count * span_bytes);
    sources->emplace_back(
        host_staging.narrow(/*dim=*/0, /*start=*/0, total_bytes));
    destinations->emplace_back(byte_view(device_staging.narrow(
        /*dim=*/0, /*start=*/0, static_cast<int64_t>(count))));
    return;
  }

  for (size_t i = 0; i < count; ++i) {
    sources->emplace_back(
        host_staging.narrow(/*dim=*/0,
                            static_cast<int64_t>(i * span_bytes),
                            static_cast<int64_t>(span_bytes)));
    destinations->emplace_back(
        byte_view(device_staging[static_cast<int64_t>(i)].narrow(
            /*dim=*/0, /*start=*/0, span_layers)));
  }
}

}  // namespace

CompactLoadExecutor::CompactLoadExecutor(const HostKVLayout& layout,
                                         const Device& device,
                                         uint32_t layer_copy_batches,
                                         BatchMemcpy& batch_memcpy,
                                         size_t target_bytes)
    : device_(device),
      target_bytes_(target_bytes),
      layers_per_event_(
          get_layers_per_event(layout.num_layers(), layer_copy_batches)),
      ranges_(build_layer_ranges(layout.num_layers(), layers_per_event_)),
      batch_memcpy_(batch_memcpy) {
  CHECK_GT(target_bytes_, 0U) << "compact H2D target bytes must be positive.";
  device_.set_device();
  init(layout);
}

CompactLoadExecutor::~CompactLoadExecutor() { drain(); }

bool CompactLoadExecutor::execute(
    const HostKVRequest& request,
    const std::shared_ptr<LayerSynchronizer>& synchronizer) {
  std::lock_guard<std::mutex> lock(mutex_);
  const GroupedHostKVMappings mappings_by_group =
      group_mappings(request.target_mappings);
  for (size_t range_index = 0; range_index < ranges_.size(); ++range_index) {
    for (const auto& [group_id, mappings] : mappings_by_group) {
      if (!submit_range(
              group_id, groups_.at(group_id), range_index, mappings)) {
        drain_or_die("H2D submission failed");
        return false;
      }
    }
    if (!synchronizer->record_stream(static_cast<int64_t>(range_index),
                                     copy_stream_.get())) {
      drain_or_die("layer-ready event recording failed");
      return false;
    }
  }
  if (request.draft_mappings.empty()) {
    return true;
  }
  return submit_draft_locked(request.draft_mappings,
                             synchronizer,
                             static_cast<uint32_t>(ranges_.size()));
}

bool CompactLoadExecutor::execute_draft(
    const std::vector<HostKVMapping>& draft_mappings,
    const std::shared_ptr<LayerSynchronizer>& synchronizer,
    uint32_t draft_event_index) {
  std::lock_guard<std::mutex> lock(mutex_);
  return submit_draft_locked(draft_mappings, synchronizer, draft_event_index);
}

void CompactLoadExecutor::drain() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (drained_) {
    return;
  }
  drain_or_die("shutdown");
  drained_ = true;
}

uint32_t CompactLoadExecutor::event_count() const {
  return static_cast<uint32_t>(ranges_.size());
}

uint32_t CompactLoadExecutor::layers_per_event() const {
  return layers_per_event_;
}

void CompactLoadExecutor::init(const HostKVLayout& layout) {
  int64_t max_blocks_per_chunk = 0;
  for (const HostKVGroupLayout& group : layout.groups()) {
    GroupState state = init_group(layout, group);
    max_blocks_per_chunk =
        std::max(max_blocks_per_chunk, state.blocks_per_chunk);
    groups_.emplace(group.group_id, std::move(state));
  }

  for (SlotState& slot : slots_) {
    for (const auto& [group_id, group] : groups_) {
      for (const auto& [role, role_state] : group.roles) {
        const GroupRoleKey key{group_id, role};
        torch::Tensor device_staging =
            torch::empty(make_staging_shape(role_state.device_block_shape,
                                            group.blocks_per_chunk,
                                            role_state.max_span_layers),
                         torch::TensorOptions()
                             .dtype(role_state.host_tensor.scalar_type())
                             .device(device_.unwrap()));
        const int64_t staging_bytes =
            static_cast<int64_t>(device_staging.nbytes());
        slot.device_staging.emplace(key, std::move(device_staging));
        if (role_state.access_plan.mode ==
            HostBlockAccessMode::STAGED_REGIONS) {
          HostStagingSlot& host_slot = slot.host_staging[key];
          create_host_page_aligned_tensor({staging_bytes},
                                          torch::kUInt8,
                                          &host_slot.tensor,
                                          &host_slot.region);
        }
      }
    }
    create_host_page_aligned_tensor({max_blocks_per_chunk},
                                    torch::kInt64,
                                    &slot.host_indices,
                                    &slot.index_region);
    slot.device_indices = torch::empty(
        {max_blocks_per_chunk},
        torch::TensorOptions().dtype(torch::kInt64).device(device_.unwrap()));
  }
  copy_stream_ = device_.get_stream_from_pool();
  CHECK(copy_stream_ != nullptr) << "Compact H2D copy stream is unavailable.";
  log_init();
}

CompactLoadExecutor::GroupState CompactLoadExecutor::init_group(
    const HostKVLayout& layout,
    const HostKVGroupLayout& group) const {
  GroupState state;
  state.layers.reserve(group.layers.size());
  for (const HostKVLayerLayout& layer : group.layers) {
    state.layers.emplace_back(LayerState{
        layer.absolute_layer_id, layer.group_layer_slot, layer.device_roles});
  }
  for (KVCacheTensorRole::Value role : layout.active_roles(group.group_id)) {
    const torch::Tensor& host_tensor = group.host_roles.at(role);
    const torch::Tensor& ref_device = find_ref_device_tensor(group, role);
    const size_t block_bytes = layout.block_bytes(group.group_id, role);
    const std::vector<HostCacheCopyRegion>& regions =
        group.role_block_regions.at(role);
    const HostBlockAccessPlan access_plan = classify_host_block_access(
        static_cast<size_t>(host_tensor[0][0].nbytes()),
        block_bytes,
        regions,
        /*is_load=*/true);
    CHECK(access_plan.mode != HostBlockAccessMode::NONE);
    if (access_plan.mode == HostBlockAccessMode::SINGLE_SLICE_DIRECT) {
      CHECK_EQ(access_plan.device_offset, 0U);
      CHECK_EQ(access_plan.bytes, block_bytes);
    }

    RoleState role_state;
    role_state.host_tensor = host_tensor;
    role_state.device_block_shape.assign(ref_device.sizes().begin() + 1,
                                         ref_device.sizes().end());
    role_state.block_bytes = block_bytes;
    role_state.access_plan = access_plan;
    if (access_plan.mode == HostBlockAccessMode::STAGED_REGIONS) {
      role_state.regions = regions;
    }
    state.roles.emplace(role, std::move(role_state));
  }

  state.ranges.reserve(ranges_.size());
  for (const LayerRange& range : ranges_) {
    RangeState range_state = init_range(state, range);
    const int64_t span_layers = range_state.slot_end - range_state.slot_begin;
    for (KVCacheTensorRole::Value role : range_state.active_roles) {
      RoleState& role_state = state.roles.at(role);
      role_state.max_span_layers =
          std::max(role_state.max_span_layers, span_layers);
      state.max_span_bytes =
          std::max(state.max_span_bytes,
                   static_cast<size_t>(span_layers) * role_state.block_bytes);
    }
    state.ranges.emplace_back(std::move(range_state));
  }
  CHECK_GT(state.max_span_bytes, 0U);
  const size_t block_count =
      std::max(target_bytes_ / state.max_span_bytes, static_cast<size_t>(1));
  CHECK_LE(block_count,
           static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  state.blocks_per_chunk = static_cast<int64_t>(block_count);
  return state;
}

CompactLoadExecutor::RangeState CompactLoadExecutor::init_range(
    const GroupState& group,
    const LayerRange& range) const {
  RangeState state;
  const LayerState* first = nullptr;
  const LayerState* last = nullptr;
  for (const LayerState& layer : group.layers) {
    if (layer.absolute_layer_id < range.begin ||
        layer.absolute_layer_id >= range.end) {
      continue;
    }
    if (first == nullptr) {
      first = &layer;
    }
    last = &layer;
    for (const auto& [role, tensor] : layer.device_roles) {
      (void)tensor;
      std::vector<int64_t>& slots = state.active_role_slots[role];
      if (slots.empty()) {
        state.active_roles.emplace_back(role);
      }
      slots.emplace_back(layer.group_layer_slot);
    }
  }
  std::sort(state.active_roles.begin(), state.active_roles.end());
  if (first == nullptr) {
    return state;
  }
  state.slot_begin = first->group_layer_slot;
  state.slot_end = last->group_layer_slot + 1;
  int64_t expected_slot = state.slot_begin;
  for (const LayerState& layer : group.layers) {
    if (layer.absolute_layer_id < range.begin ||
        layer.absolute_layer_id >= range.end) {
      continue;
    }
    CHECK_EQ(layer.group_layer_slot, expected_slot)
        << "Compact H2D range requires contiguous group-layer slots.";
    ++expected_slot;
  }
  CHECK_EQ(expected_slot, state.slot_end)
      << "Compact H2D range requires a contiguous Host slice.";
  for (KVCacheTensorRole::Value role : state.active_roles) {
    const RoleState& role_state = group.roles.at(role);
    if (role_state.access_plan.mode == HostBlockAccessMode::FULL_BLOCK_DIRECT) {
      CHECK(role_state.host_tensor[0]
                .narrow(/*dim=*/0,
                        state.slot_begin,
                        state.slot_end - state.slot_begin)
                .is_contiguous())
          << "Compact H2D Host range slice must be contiguous.";
    }
  }
  return state;
}

bool CompactLoadExecutor::submit_draft_locked(
    const std::vector<HostKVMapping>& draft_mappings,
    const std::shared_ptr<LayerSynchronizer>& synchronizer,
    uint32_t draft_event_index) {
  const GroupedHostKVMappings draft_by_group = group_mappings(draft_mappings);
  for (size_t range_index = 0; range_index < ranges_.size(); ++range_index) {
    for (const auto& [group_id, mappings] : draft_by_group) {
      if (!submit_range(
              group_id, groups_.at(group_id), range_index, mappings)) {
        drain_or_die("draft cache H2D submission failed");
        return false;
      }
    }
  }
  if (!synchronizer->record_stream(static_cast<int64_t>(draft_event_index),
                                   copy_stream_.get())) {
    drain_or_die("draft cache completion event recording failed");
    return false;
  }
  return true;
}

bool CompactLoadExecutor::submit_range(
    int32_t group_id,
    const GroupState& group,
    size_t range_index,
    const std::vector<HostKVMapping>& mappings) {
  const RangeState& range = group.ranges[range_index];
  if (range.slot_begin == range.slot_end) {
    return true;
  }
  const size_t chunk_size = static_cast<size_t>(group.blocks_per_chunk);
  for (size_t offset = 0; offset < mappings.size(); offset += chunk_size) {
    const size_t count = std::min(chunk_size, mappings.size() - offset);
    SlotState& slot = next_slot();
    wait_slot(slot);
    fill_indices(slot, mappings, offset, count);
    if (!enqueue_h2d(slot, group_id, group, range, mappings, offset, count)) {
      return false;
    }
    scatter(
        slot, group_id, group, range_index, range, static_cast<int64_t>(count));
    slot.completion_event = copy_stream_->record_event();
    if (slot.completion_event == nullptr) {
      return false;
    }
  }
  return true;
}

CompactLoadExecutor::SlotState& CompactLoadExecutor::next_slot() {
  SlotState& slot = slots_[next_slot_index_];
  next_slot_index_ = (next_slot_index_ + 1) % slots_.size();
  return slot;
}

void CompactLoadExecutor::wait_slot(const SlotState& slot) const {
  if (slot.completion_event != nullptr &&
      !slot.completion_event->synchronize()) {
    LOG(FATAL) << "Failed to reuse Compact H2D staging slot.";
  }
}

void CompactLoadExecutor::fill_indices(
    SlotState& slot,
    const std::vector<HostKVMapping>& mappings,
    size_t offset,
    size_t count) const {
  int64_t* ids = slot.host_indices.data_ptr<int64_t>();
  for (size_t i = 0; i < count; ++i) {
    ids[i] = mappings[offset + i].device_block_id;
  }
}

bool CompactLoadExecutor::enqueue_h2d(
    SlotState& slot,
    int32_t group_id,
    const GroupState& group,
    const RangeState& range,
    const std::vector<HostKVMapping>& mappings,
    size_t offset,
    size_t count) {
  const int64_t span_layers = range.slot_end - range.slot_begin;
  std::vector<torch::Tensor> sources;
  std::vector<torch::Tensor> destinations;
  sources.reserve(count * range.active_roles.size() + 1);
  destinations.reserve(count * range.active_roles.size() + 1);

  for (size_t i = 0; i < count; ++i) {
    const int64_t host_block_id = mappings[offset + i].host_block_id;
    for (KVCacheTensorRole::Value role : range.active_roles) {
      const RoleState& role_state = group.roles.at(role);
      const torch::Tensor& device_staging =
          slot.device_staging.at(GroupRoleKey{group_id, role});
      if (role_state.access_plan.mode ==
          HostBlockAccessMode::FULL_BLOCK_DIRECT) {
        append_direct_h2d(role_state.host_tensor,
                          device_staging,
                          host_block_id,
                          static_cast<int64_t>(i),
                          range.slot_begin,
                          span_layers,
                          &sources,
                          &destinations);
      } else if (role_state.access_plan.mode ==
                 HostBlockAccessMode::SINGLE_SLICE_DIRECT) {
        append_slice_h2d(role_state.host_tensor,
                         device_staging,
                         role_state.access_plan,
                         host_block_id,
                         static_cast<int64_t>(i),
                         range.slot_begin,
                         range.active_role_slots.at(role),
                         &sources,
                         &destinations);
      }
    }
  }

  for (KVCacheTensorRole::Value role : range.active_roles) {
    const RoleState& role_state = group.roles.at(role);
    if (role_state.access_plan.mode != HostBlockAccessMode::STAGED_REGIONS) {
      continue;
    }
    const GroupRoleKey key{group_id, role};
    stage_and_append_h2d(role_state.host_tensor,
                         slot.host_staging.at(key).tensor,
                         slot.device_staging.at(key),
                         role_state.regions,
                         mappings,
                         offset,
                         count,
                         range.slot_begin,
                         span_layers,
                         role_state.max_span_layers,
                         role_state.block_bytes,
                         range.active_role_slots.at(role),
                         &sources,
                         &destinations);
  }

  sources.emplace_back(slot.host_indices.narrow(
      /*dim=*/0, /*start=*/0, static_cast<int64_t>(count)));
  destinations.emplace_back(slot.device_indices.narrow(
      /*dim=*/0, /*start=*/0, static_cast<int64_t>(count)));
  return batch_memcpy_.submit_h2d(sources, destinations, copy_stream_.get());
}

void CompactLoadExecutor::scatter(SlotState& slot,
                                  int32_t group_id,
                                  const GroupState& group,
                                  size_t range_index,
                                  const RangeState& range,
                                  int64_t count) const {
  const LayerRange& layer_range = ranges_[range_index];
  const c10::StreamGuard guard = copy_stream_->set_stream_guard();
  const torch::Tensor indices =
      slot.device_indices.narrow(/*dim=*/0, /*start=*/0, count);
  for (const LayerState& layer : group.layers) {
    if (layer.absolute_layer_id < layer_range.begin ||
        layer.absolute_layer_id >= layer_range.end) {
      continue;
    }
    const int64_t staging_layer = layer.group_layer_slot - range.slot_begin;
    for (const auto& [role, device_tensor] : layer.device_roles) {
      const torch::Tensor& staging =
          slot.device_staging.at(GroupRoleKey{group_id, role});
      device_tensor.index_copy_(
          /*dim=*/0,
          indices,
          staging.narrow(/*dim=*/0, /*start=*/0, count)
              .select(/*dim=*/1, staging_layer));
    }
  }
}

void CompactLoadExecutor::log_init() const {
  size_t device_bytes = 0;
  for (const auto& [key, tensor] : slots_.front().device_staging) {
    (void)key;
    device_bytes += tensor.nbytes();
  }
  size_t host_bytes = 0;
  for (const auto& [key, host_slot] : slots_.front().host_staging) {
    (void)key;
    host_bytes += host_slot.tensor.nbytes();
  }
  LOG(INFO) << "Compact H2D initialized: ranges=" << ranges_.size()
            << ", groups=" << groups_.size()
            << ", target_bytes=" << target_bytes_
            << ", dual_slot_device_bytes=" << device_bytes * slots_.size()
            << ", dual_slot_host_bytes=" << host_bytes * slots_.size();
}

void CompactLoadExecutor::drain_or_die(const char* reason) {
  try {
    for (SlotState& slot : slots_) {
      if (slot.completion_event != nullptr &&
          !slot.completion_event->synchronize()) {
        LOG(FATAL) << "Failed to drain Compact H2D slot: reason=" << reason;
      }
    }
    if (copy_stream_ != nullptr && copy_stream_->synchronize() != 0) {
      LOG(FATAL) << "Failed to drain Compact H2D stream: reason=" << reason;
    }
  } catch (const std::exception& error) {
    LOG(FATAL) << "Failed to drain Compact H2D stream: reason=" << reason
               << ", error=" << error.what();
  }
}

}  // namespace xllm
