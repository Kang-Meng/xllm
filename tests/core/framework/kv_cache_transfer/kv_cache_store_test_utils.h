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
#include <utility>
#include <vector>

#include "core/framework/kv_cache_transfer/kv_cache_store.h"

namespace xllm::test {

inline HostCacheStoreGroup canonical_store_group(
    const KVCache& cache,
    BlockType block_type,
    std::vector<int64_t> layer_ids = {}) {
  HostCacheStoreGroup group{std::move(layer_ids),
                            cache.get_block_type_tensors(block_type)};
  if (group.layer_ids.empty() && !group.tensors.empty()) {
    const int64_t layers = group.tensors.begin()->second.size(1);
    group.layer_ids.reserve(static_cast<size_t>(layers));
    for (int64_t layer = 0; layer < layers; ++layer) {
      group.layer_ids.emplace_back(layer);
    }
  }
  for (const auto& [role, tensor] : group.tensors) {
    group.logical_components.emplace(
        role,
        std::vector<HostCacheLogicalComponent>{
            {KVCacheTensorRole(role).to_string(),
             static_cast<size_t>(tensor[0][0].nbytes())}});
  }
  return group;
}

inline KVCacheStoreInitConfig make_store_config(
    std::string model_id = "target-model",
    int32_t kv_split_size = 1) {
  KVCacheStoreInitConfig config;
  config.model_id = std::move(model_id);
  config.kv_split_size = kv_split_size;
  return config;
}

}  // namespace xllm::test
