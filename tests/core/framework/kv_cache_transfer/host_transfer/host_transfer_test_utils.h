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

#include "core/framework/kv_cache_transfer/host_transfer/layout.h"

namespace xllm::test {

inline void fill_full_block_regions(HostKVGroupLayout& group) {
  for (const auto& [role, host_tensor] : group.host_roles) {
    if (group.role_block_regions.contains(role)) {
      continue;
    }
    const size_t bytes = static_cast<size_t>(host_tensor[0][0].nbytes());
    group.role_block_regions[role] = {
        HostCacheCopyRegion{0, 0, bytes, /*write_host=*/true, 1, 0}};
  }
}

inline HostKVLayoutInput with_full_block_regions(HostKVLayoutInput layout) {
  for (HostKVGroupLayout& group : layout.groups) {
    fill_full_block_regions(group);
  }
  return layout;
}

}  // namespace xllm::test
