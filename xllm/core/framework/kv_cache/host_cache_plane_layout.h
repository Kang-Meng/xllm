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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "framework/kv_cache/cache_layout_types.h"

namespace xllm {

struct HostCacheRankPlane {
  int32_t tp_rank = 0;
  int32_t token_stripe = 0;
  LogicalShardDescriptor descriptor;
};

struct HostCacheLogicalComponent {
  std::string name;
  size_t bytes = 0;
};

struct HostCacheCopyRegion {
  size_t host_offset = 0;
  size_t device_offset = 0;
  size_t bytes = 0;
  bool write_host = false;
  // Consecutive device rows can be separated by other ranks' data on Host.
  size_t rows = 1;
  size_t host_stride = 0;
};

struct HostCachePlaneLayout {
  std::vector<size_t> stripe_by_rank;
  std::vector<size_t> writer_by_stripe;
  std::vector<HostCacheLogicalComponent> components;
  std::vector<std::vector<HostCacheCopyRegion>> copies_by_stripe;
};

HostCachePlaneLayout plan_host_cache_plane(
    const std::vector<HostCacheRankPlane>& ranks,
    size_t bytes_per_block,
    int32_t token_stripe_count,
    bool replicated_indexer,
    size_t packed_rows = 1);

// Select one writer for each full-DP stripe from the ranks on this node.
std::vector<size_t> select_host_cache_plane_writers(
    const HostCachePlaneLayout& layout,
    size_t first_rank,
    size_t end_rank);

// Maps each DP-local rank to its token stripe in [0, max(kv_split_size, 1)).
std::vector<int32_t> build_token_stripe_by_local_rank(uint32_t dp_width,
                                                      int32_t kv_split_size,
                                                      bool adjacent_dcp);

}  // namespace xllm
