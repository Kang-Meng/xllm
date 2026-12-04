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

#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "framework/kv_cache_transfer/host_transfer/layout.h"

namespace xllm {

struct LayerRange {
  int64_t begin = 0;
  int64_t end = 0;
};

using GroupedHostKVMappings = std::map<int32_t, std::vector<HostKVMapping>>;

enum class HostBlockAccessMode : uint8_t {
  NONE = 0,
  FULL_BLOCK_DIRECT = 1,
  SINGLE_SLICE_DIRECT = 2,
  STAGED_REGIONS = 3,
};

struct HostBlockAccessPlan {
  HostBlockAccessMode mode = HostBlockAccessMode::FULL_BLOCK_DIRECT;
  size_t host_offset = 0;
  size_t device_offset = 0;
  size_t bytes = 0;
};

// Flatten a contiguous tensor to a 1D uint8 byte view.
torch::Tensor byte_view(const torch::Tensor& tensor);

// Byte pointer to host_tensor[host_block_id][group_layer_slot].
uint8_t* host_layer_ptr(const torch::Tensor& host_tensor,
                        int64_t host_block_id,
                        int64_t group_layer_slot);

// Round bytes up to the next multiple of alignment (checks overflow).
size_t align_up(size_t bytes, size_t alignment, const char* overflow_message);

// Classify how one local block maps onto its canonical Host layer block.
HostBlockAccessPlan classify_host_block_access(
    size_t host_layer_bytes,
    size_t device_block_bytes,
    const std::vector<HostCacheCopyRegion>& regions,
    bool is_load);

// Copy one local block to or from its ranges in the canonical Host block.
void copy_host_block(uint8_t* host,
                     uint8_t* packed,
                     const std::vector<HostCacheCopyRegion>& regions,
                     bool is_load);

uint32_t get_layers_per_event(int64_t num_layers, uint32_t requested_batches);

std::vector<LayerRange> build_layer_ranges(int64_t num_layers,
                                           uint32_t layers_per_event);

GroupedHostKVMappings group_mappings(
    const std::vector<HostKVMapping>& mappings);

}  // namespace xllm
