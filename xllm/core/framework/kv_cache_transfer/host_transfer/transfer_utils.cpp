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

#include "framework/kv_cache_transfer/host_transfer/transfer_utils.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace xllm {

torch::Tensor byte_view(const torch::Tensor& tensor) {
  return tensor.view({-1}).view(torch::kUInt8);
}

uint8_t* host_layer_ptr(const torch::Tensor& host_tensor,
                        int64_t host_block_id,
                        int64_t group_layer_slot) {
  const int64_t element_size = static_cast<int64_t>(host_tensor.element_size());
  const int64_t byte_offset = (host_block_id * host_tensor.stride(0) +
                               group_layer_slot * host_tensor.stride(1)) *
                              element_size;
  return static_cast<uint8_t*>(host_tensor.data_ptr()) + byte_offset;
}

size_t align_up(size_t bytes, size_t alignment, const char* overflow_message) {
  CHECK_GT(alignment, 0U) << overflow_message;
  CHECK_LE(bytes, std::numeric_limits<size_t>::max() - (alignment - 1))
      << overflow_message;
  return ((bytes + alignment - 1) / alignment) * alignment;
}

HostBlockAccessPlan classify_host_block_access(
    size_t host_layer_bytes,
    size_t device_block_bytes,
    const std::vector<HostCacheCopyRegion>& regions,
    bool is_load) {
  size_t active_count = 0;
  const HostCacheCopyRegion* first_active = nullptr;
  for (const HostCacheCopyRegion& region : regions) {
    if (!is_load && !region.write_host) {
      continue;
    }
    if (first_active == nullptr) {
      first_active = &region;
    }
    ++active_count;
  }

  if (active_count == 0) {
    CHECK(!is_load) << "load access requires at least one host copy region.";
    return HostBlockAccessPlan{HostBlockAccessMode::NONE,
                               /*host_offset=*/0,
                               /*device_offset=*/0,
                               /*bytes=*/0};
  }

  if (active_count == 1 && first_active->rows == 1) {
    if (first_active->host_offset == 0 && first_active->device_offset == 0 &&
        first_active->bytes == host_layer_bytes &&
        first_active->bytes == device_block_bytes) {
      return HostBlockAccessPlan{HostBlockAccessMode::FULL_BLOCK_DIRECT,
                                 /*host_offset=*/0,
                                 /*device_offset=*/0,
                                 device_block_bytes};
    }
    if (!is_load || (first_active->device_offset == 0 &&
                     first_active->bytes == device_block_bytes)) {
      return HostBlockAccessPlan{HostBlockAccessMode::SINGLE_SLICE_DIRECT,
                                 first_active->host_offset,
                                 first_active->device_offset,
                                 first_active->bytes};
    }
  }

  return HostBlockAccessPlan{HostBlockAccessMode::STAGED_REGIONS,
                             /*host_offset=*/0,
                             /*device_offset=*/0,
                             device_block_bytes};
}

void copy_host_block(uint8_t* host,
                     uint8_t* packed,
                     const std::vector<HostCacheCopyRegion>& regions,
                     bool is_load) {
  for (const HostCacheCopyRegion& region : regions) {
    if (!is_load && !region.write_host) {
      continue;
    }
    for (size_t row = 0; row < region.rows; ++row) {
      uint8_t* canonical = host + region.host_offset + row * region.host_stride;
      uint8_t* local = packed + region.device_offset + row * region.bytes;
      if (is_load) {
        std::memcpy(local, canonical, region.bytes);
      } else {
        std::memcpy(canonical, local, region.bytes);
      }
    }
  }
}

uint32_t get_layers_per_event(int64_t num_layers, uint32_t requested_batches) {
  CHECK_GT(num_layers, 0) << "host KV layer count must be positive.";
  uint32_t layers_per_event =
      requested_batches == 0
          ? static_cast<uint32_t>(num_layers)
          : static_cast<uint32_t>(num_layers) / requested_batches;
  return std::max<uint32_t>(layers_per_event, 1);
}

std::vector<LayerRange> build_layer_ranges(int64_t num_layers,
                                           uint32_t layers_per_event) {
  CHECK_GT(num_layers, 0) << "host KV layer count must be positive.";
  CHECK_GT(layers_per_event, 0U) << "layers per event must be positive.";
  std::vector<LayerRange> ranges;
  ranges.reserve((static_cast<uint32_t>(num_layers) + layers_per_event - 1) /
                 layers_per_event);
  for (int64_t begin = 0; begin < num_layers; begin += layers_per_event) {
    ranges.emplace_back(
        LayerRange{begin, std::min(begin + layers_per_event, num_layers)});
  }
  return ranges;
}

GroupedHostKVMappings group_mappings(
    const std::vector<HostKVMapping>& mappings) {
  GroupedHostKVMappings grouped;
  for (const HostKVMapping& mapping : mappings) {
    grouped[mapping.group_id].emplace_back(mapping);
  }
  return grouped;
}

}  // namespace xllm
