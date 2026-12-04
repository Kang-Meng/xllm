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

#include "framework/kv_cache_transfer/host_transfer/compact_offload_executor.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <utility>

#include "platform/batch_memcpy.h"
#if defined(USE_MLU)
#include "kernels/mlu/mlu_ops_api.h"
#endif

namespace xllm {
namespace {

constexpr size_t kCompactD2HSlotAlignment = 512;

bool mapping_less(const HostKVMapping& lhs, const HostKVMapping& rhs) {
  if (lhs.checkpoint_row != rhs.checkpoint_row) {
    return lhs.checkpoint_row < rhs.checkpoint_row;
  }
  if (lhs.device_block_id != rhs.device_block_id) {
    return lhs.device_block_id < rhs.device_block_id;
  }
  return lhs.host_block_id < rhs.host_block_id;
}

size_t checked_multiply(size_t lhs, size_t rhs, const char* message) {
  if (lhs == 0 || rhs == 0) {
    return 0;
  }
  CHECK_LE(lhs, std::numeric_limits<size_t>::max() / rhs) << message;
  return lhs * rhs;
}

size_t checked_add(size_t lhs, size_t rhs, const char* message) {
  CHECK_LE(lhs, std::numeric_limits<size_t>::max() - rhs) << message;
  return lhs + rhs;
}

}  // namespace

CompactOffloadExecutor::CompactOffloadExecutor(const HostKVLayout& layout,
                                               const Device& device,
                                               BatchMemcpy& batch_memcpy,
                                               size_t target_bytes)
    : device_(device),
      batch_memcpy_(batch_memcpy),
      target_bytes_(target_bytes) {
  CHECK_GT(target_bytes_, 0U) << "compact D2H target bytes must be positive.";
  device_.set_device();
  init(layout);
}

CompactOffloadExecutor::~CompactOffloadExecutor() { drain(); }

void CompactOffloadExecutor::execute(const HostKVRequest& request,
                                     const Stream& compute_stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (groups_.empty()) {
    return;
  }
  GroupedHostKVMappings request_groups =
      group_mappings(request.target_mappings);
  for (const HostKVMapping& mapping : request.draft_mappings) {
    request_groups[mapping.group_id].emplace_back(mapping);
  }
  pack_stream_->wait_stream(compute_stream);

  for (auto& [group_id, mappings] : request_groups) {
    auto group_it = groups_.find(group_id);
    if (group_it == groups_.end()) {
      continue;
    }
    const GroupState& group = group_it->second;
    std::sort(mappings.begin(), mappings.end(), mapping_less);

    for (size_t stage_begin = 0; stage_begin < mappings.size();) {
      const size_t checkpoint_row = mappings[stage_begin].checkpoint_row;
      size_t stage_end = stage_begin + 1;
      while (stage_end < mappings.size() &&
             mappings[stage_end].checkpoint_row == checkpoint_row) {
        ++stage_end;
      }
      for (size_t tile_begin = stage_begin; tile_begin < stage_end;
           tile_begin += static_cast<size_t>(group.blocks_per_tile)) {
        const size_t mapping_count = std::min(
            static_cast<size_t>(group.blocks_per_tile), stage_end - tile_begin);
        SlotState& slot = next_slot();
        reuse_slot(slot);
        submit(slot,
               group_id,
               group,
               mappings,
               tile_begin,
               mapping_count,
               checkpoint_row);
      }
      stage_begin = stage_end;
    }
  }
  flush_slots();
}

void CompactOffloadExecutor::drain() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (drained_) {
    return;
  }
  flush_slots();
  drained_ = true;
}

void CompactOffloadExecutor::append_role(GroupState* group,
                                         const HostKVLayout& layout,
                                         const HostKVGroupLayout& layout_group,
                                         KVCacheTensorRole::Value role) {
  const torch::Tensor& host_tensor = layout_group.host_roles.at(role);
  const size_t block_bytes = layout.block_bytes(layout_group.group_id, role);
  const std::vector<HostCacheCopyRegion>& regions =
      layout_group.role_block_regions.at(role);
  const HostBlockAccessPlan access_plan = classify_host_block_access(
      static_cast<size_t>(host_tensor[0][0].nbytes()),
      block_bytes,
      regions,
      /*is_load=*/false);
  if (access_plan.mode == HostBlockAccessMode::NONE) {
    return;
  }

  RoleState state;
  state.role = role;
  state.host = host_tensor;
  state.block_bytes = block_bytes;
  state.element_size = static_cast<size_t>(host_tensor.element_size());
  state.access_plan = access_plan;
  state.packed_offset = align_up(
      group->packed_bytes, state.element_size, "compact D2H offset overflows.");
  CHECK_EQ(state.block_bytes % state.element_size, 0U);

  const bool direct_full =
      access_plan.mode == HostBlockAccessMode::FULL_BLOCK_DIRECT;
  state.sources.reserve(layout_group.layers.size());
  size_t active_index = 0;
  for (const HostKVLayerLayout& layer : layout_group.layers) {
    if (!layer.device_roles.contains(role)) {
      continue;
    }
    const size_t slot_index = direct_full
                                  ? static_cast<size_t>(layer.group_layer_slot)
                                  : active_index;
    const size_t dst_offset = checked_add(
        state.packed_offset,
        checked_multiply(slot_index, state.block_bytes, "compact D2H overflow"),
        "compact D2H overflow");
    CHECK_EQ(dst_offset % state.element_size, 0U);
    state.sources.emplace_back(SourceState{dst_offset, &layer});
    ++active_index;
  }
  CHECK(!state.sources.empty());

  state.packed_bytes =
      direct_full ? static_cast<size_t>(state.host[0].nbytes())
                  : checked_multiply(state.sources.size(),
                                     state.block_bytes,
                                     "compact D2H role bytes overflow.");
  group->packed_bytes = checked_add(state.packed_offset,
                                    state.packed_bytes,
                                    "compact D2H packed bytes overflow.");
  if (direct_full &&
      state.sources.size() < static_cast<size_t>(state.host.size(1))) {
    group->needs_zero_fill = true;
  }
  if (access_plan.mode == HostBlockAccessMode::STAGED_REGIONS) {
    state.regions = regions;
    group->needs_host_staging = true;
  }
  group->roles.emplace_back(std::move(state));
}

CompactOffloadExecutor::GroupState CompactOffloadExecutor::make_group(
    const HostKVLayout& layout,
    const HostKVGroupLayout& layout_group) {
  GroupState group;
  const std::vector<KVCacheTensorRole::Value>& roles =
      layout.active_roles(layout_group.group_id);
  group.roles.reserve(roles.size());
  for (KVCacheTensorRole::Value role : roles) {
    if (!layout_group.offload_read_only_roles.contains(role)) {
      append_role(&group, layout, layout_group, role);
    }
  }
  if (group.roles.empty()) {
    return group;
  }

  size_t max_element_size = 1;
  group.all_roles_staged = true;
  for (const RoleState& role : group.roles) {
    max_element_size = std::max(max_element_size, role.element_size);
    if (role.access_plan.mode != HostBlockAccessMode::STAGED_REGIONS) {
      group.all_roles_staged = false;
    }
  }
  group.packed_bytes = align_up(group.packed_bytes,
                                max_element_size,
                                "compact D2H group alignment overflows.");
  return group;
}

void CompactOffloadExecutor::init(const HostKVLayout& layout) {
  size_t slot_bytes = 0;
  int64_t max_blocks_per_tile = 0;
  bool expanded_for_mapping = false;
  bool needs_host_staging = false;
  for (const HostKVGroupLayout& layout_group : layout.groups()) {
    GroupState group = make_group(layout, layout_group);
    if (group.roles.empty()) {
      continue;
    }
    expanded_for_mapping =
        expanded_for_mapping || group.packed_bytes > target_bytes_;
    needs_host_staging = needs_host_staging || group.needs_host_staging;
    const size_t tile_blocks =
        std::max<size_t>(1, target_bytes_ / group.packed_bytes);
    CHECK_LE(tile_blocks,
             static_cast<size_t>(std::numeric_limits<int64_t>::max()));
    group.blocks_per_tile = static_cast<int64_t>(tile_blocks);
    const size_t group_slot_bytes = checked_multiply(
        tile_blocks, group.packed_bytes, "compact D2H slot capacity overflow.");
    slot_bytes = std::max(slot_bytes, group_slot_bytes);
    max_blocks_per_tile =
        std::max(max_blocks_per_tile, static_cast<int64_t>(tile_blocks));
    groups_.emplace(layout_group.group_id, std::move(group));
  }
  if (groups_.empty()) {
    return;
  }

  slot_bytes = align_up(slot_bytes,
                        kCompactD2HSlotAlignment,
                        "compact D2H aligned slot capacity overflows.");
  const torch::TensorOptions byte_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device_.unwrap());
  const torch::TensorOptions id_options =
      torch::TensorOptions().dtype(torch::kInt64).device(device_.unwrap());
  for (SlotState& slot : slots_) {
    slot.packed =
        torch::zeros({static_cast<int64_t>(slot_bytes)}, byte_options);
    if (needs_host_staging) {
      create_host_page_aligned_tensor({static_cast<int64_t>(slot_bytes)},
                                      torch::kUInt8,
                                      &slot.host_staging,
                                      &slot.host_staging_region);
    }
    slot.host_block_ids = torch::empty({max_blocks_per_tile}, torch::kInt64);
    slot.device_block_ids = torch::empty({max_blocks_per_tile}, id_options);
  }
  pack_stream_ = device_.get_stream_from_pool();
  d2h_stream_ = device_.get_stream_from_pool();
  CHECK(pack_stream_ != nullptr);
  CHECK(d2h_stream_ != nullptr);

  const size_t total_slot_bytes = slot_bytes * slots_.size();
  LOG(INFO) << "Compact D2H initialized: target_bytes=" << target_bytes_
            << ", slot_bytes=" << slot_bytes << ", slots=" << slots_.size()
            << ", host_staging_bytes="
            << (needs_host_staging ? total_slot_bytes : 0U);
  if (expanded_for_mapping) {
    LOG(WARNING) << "Compact D2H mapping exceeds slot budget: budget_bytes="
                 << target_bytes_ << ", slot_bytes=" << slot_bytes;
  }
}

CompactOffloadExecutor::SlotState& CompactOffloadExecutor::next_slot() {
  SlotState& slot = slots_[next_slot_index_];
  next_slot_index_ = (next_slot_index_ + 1) % slots_.size();
  return slot;
}

void CompactOffloadExecutor::complete_slot_scatters(SlotState& slot) {
  for (const PendingScatter& scatter : slot.pending_scatters) {
    copy_host_block(
        scatter.host, scatter.packed, *scatter.regions, /*is_load=*/false);
  }
  slot.pending_scatters.clear();
}

void CompactOffloadExecutor::reuse_slot(SlotState& slot) {
  if (slot.d2h_complete == nullptr) {
    return;
  }
  if (!slot.pending_scatters.empty()) {
    CHECK(slot.d2h_complete->synchronize())
        << "Compact D2H completion event failed.";
    complete_slot_scatters(slot);
  } else {
    CHECK(pack_stream_->wait_event(slot.d2h_complete))
        << "compact D2H pack stream cannot wait for D2H completion.";
  }
  slot.d2h_complete.reset();
}

void CompactOffloadExecutor::pack_blocks(const GroupState& group,
                                         const torch::Tensor& block_ids,
                                         const torch::Tensor& packed,
                                         size_t checkpoint_row) {
#if defined(USE_MLU) || defined(USE_NPU)
  std::vector<torch::Tensor> sources;
  std::vector<torch::Tensor> destinations;
  std::unordered_map<const HostKVLayerLayout*, BlockTypeTensorMap>
      layer_tensors;
  for (const RoleState& role : group.roles) {
    for (const SourceState& source : role.sources) {
      auto [layer_it, inserted] =
          layer_tensors.try_emplace(source.layer, BlockTypeTensorMap{});
      if (inserted) {
        layer_it->second =
            get_device_transfer_tensors(*source.layer, checkpoint_row);
      }
      const torch::Tensor& source_tensor = layer_it->second.at(role.role);
      sources.emplace_back(source_tensor);
      std::vector<int64_t> shape = source_tensor.sizes().vec();
      shape[0] = block_ids.size(0);
      destinations.emplace_back(
          packed
              .narrow(/*dim=*/1,
                      static_cast<int64_t>(source.destination_offset),
                      static_cast<int64_t>(role.block_bytes))
              .view(source_tensor.scalar_type())
              .view(shape));
    }
  }
#if defined(USE_MLU)
  kernel::mlu::pack_cache_blocks(sources, block_ids, destinations);
#else
  for (size_t i = 0; i < sources.size(); ++i) {
    destinations[i].copy_(sources[i].index_select(/*dim=*/0, block_ids));
  }
#endif
#else
  (void)group;
  (void)block_ids;
  (void)packed;
  (void)checkpoint_row;
  LOG(FATAL) << "Compact D2H is only supported on MLU and NPU.";
#endif
}

void CompactOffloadExecutor::submit(SlotState& slot,
                                    int32_t group_id,
                                    const GroupState& group,
                                    const std::vector<HostKVMapping>& mappings,
                                    size_t mapping_offset,
                                    size_t mapping_count,
                                    size_t checkpoint_row) {
  if (group.needs_zero_fill && slot.last_group_id != group_id) {
    const c10::StreamGuard stream_guard = pack_stream_->set_stream_guard();
    slot.packed.zero_();
  }
  slot.last_group_id = group_id;

  const int64_t tile_count = static_cast<int64_t>(mapping_count);
  int64_t* const host_ids = slot.host_block_ids.data_ptr<int64_t>();
  for (size_t i = 0; i < mapping_count; ++i) {
    host_ids[i] = mappings[mapping_offset + i].device_block_id;
  }
  torch::Tensor device_ids =
      slot.device_block_ids.narrow(/*dim=*/0, /*start=*/0, tile_count);
  torch::Tensor packed =
      slot.packed
          .narrow(/*dim=*/0,
                  /*start=*/0,
                  static_cast<int64_t>(mapping_count * group.packed_bytes))
          .view({tile_count, static_cast<int64_t>(group.packed_bytes)});
  {
    const c10::StreamGuard stream_guard = pack_stream_->set_stream_guard();
    device_ids.copy_(
        slot.host_block_ids.narrow(/*dim=*/0, /*start=*/0, tile_count),
        /*non_blocking=*/true);
    pack_blocks(group, device_ids, packed, checkpoint_row);
  }

  StreamEventPtr pack_complete = pack_stream_->record_event();
  CHECK(pack_complete != nullptr);
  CHECK(d2h_stream_->wait_event(pack_complete));
  submit_d2h(slot, group, mappings, mapping_offset, mapping_count);
}

void CompactOffloadExecutor::submit_d2h(
    SlotState& slot,
    const GroupState& group,
    const std::vector<HostKVMapping>& mappings,
    size_t mapping_offset,
    size_t mapping_count) {
  std::vector<torch::Tensor> sources;
  std::vector<torch::Tensor> destinations;
  if (group.all_roles_staged) {
    const int64_t tile_bytes =
        static_cast<int64_t>(mapping_count * group.packed_bytes);
    sources.emplace_back(slot.packed.narrow(/*dim=*/0, 0, tile_bytes));
    destinations.emplace_back(
        slot.host_staging.narrow(/*dim=*/0, 0, tile_bytes));
  } else {
    sources.reserve(mapping_count * group.roles.size());
    destinations.reserve(mapping_count * group.roles.size());
    for (size_t i = 0; i < mapping_count; ++i) {
      const int64_t host_block_id = mappings[mapping_offset + i].host_block_id;
      const size_t base = i * group.packed_bytes;
      for (const RoleState& role : group.roles) {
        if (role.access_plan.mode == HostBlockAccessMode::FULL_BLOCK_DIRECT) {
          sources.emplace_back(slot.packed.narrow(
              /*dim=*/0,
              static_cast<int64_t>(base + role.packed_offset),
              static_cast<int64_t>(role.packed_bytes)));
          destinations.emplace_back(byte_view(role.host[host_block_id]));
        } else if (role.access_plan.mode ==
                   HostBlockAccessMode::SINGLE_SLICE_DIRECT) {
          const int64_t host_off =
              static_cast<int64_t>(role.access_plan.host_offset);
          const int64_t slice_bytes =
              static_cast<int64_t>(role.access_plan.bytes);
          for (const SourceState& src : role.sources) {
            const int64_t src_off = static_cast<int64_t>(
                base + src.destination_offset + role.access_plan.device_offset);
            sources.emplace_back(
                slot.packed.narrow(/*dim=*/0, src_off, slice_bytes));
            destinations.emplace_back(
                byte_view(role.host[host_block_id][src.layer->group_layer_slot])
                    .narrow(/*dim=*/0, host_off, slice_bytes));
          }
        } else {
          const int64_t off = static_cast<int64_t>(base + role.packed_offset);
          const int64_t len = static_cast<int64_t>(role.packed_bytes);
          sources.emplace_back(slot.packed.narrow(/*dim=*/0, off, len));
          destinations.emplace_back(
              slot.host_staging.narrow(/*dim=*/0, off, len));
        }
      }
    }
  }

  if (group.needs_host_staging) {
    record_slot_scatters(slot, group, mappings, mapping_offset, mapping_count);
  }
  CHECK(batch_memcpy_.submit_d2h(sources, destinations, d2h_stream_.get()))
      << "Compact D2H descriptor submission failed.";
  slot.d2h_complete = d2h_stream_->record_event();
  CHECK(slot.d2h_complete != nullptr);
}

void CompactOffloadExecutor::record_slot_scatters(
    SlotState& slot,
    const GroupState& group,
    const std::vector<HostKVMapping>& mappings,
    size_t mapping_offset,
    size_t mapping_count) const {
  uint8_t* const staging_base = slot.host_staging.data_ptr<uint8_t>();
  for (size_t i = 0; i < mapping_count; ++i) {
    const int64_t host_block_id = mappings[mapping_offset + i].host_block_id;
    const size_t base = i * group.packed_bytes;
    for (const RoleState& role : group.roles) {
      if (role.access_plan.mode != HostBlockAccessMode::STAGED_REGIONS) {
        continue;
      }
      for (const SourceState& src : role.sources) {
        slot.pending_scatters.emplace_back(PendingScatter{
            host_layer_ptr(
                role.host, host_block_id, src.layer->group_layer_slot),
            staging_base + base + src.destination_offset,
            &role.regions});
      }
    }
  }
}

void CompactOffloadExecutor::flush_slots() {
  for (SlotState& slot : slots_) {
    if (slot.d2h_complete == nullptr) {
      continue;
    }
    CHECK(slot.d2h_complete->synchronize())
        << "Compact D2H completion event failed.";
    if (!slot.pending_scatters.empty()) {
      complete_slot_scatters(slot);
    }
    slot.d2h_complete.reset();
  }
}

}  // namespace xllm
