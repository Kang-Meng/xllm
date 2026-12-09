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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/framework/block/block_manager_options.h"
#include "core/framework/block/kv_cache_manager.h"

namespace xllm {

class CompositeBlockManager;
class Engine;
class Request;
class Sequence;

struct KvSplitGeometry {
  size_t unit_size = 0;
  size_t host_kv_block_size = 0;
  size_t kv_split = 1;
};

KvSplitGeometry resolve_kv_split_geometry(const BlockManagerOptions& options,
                                          size_t host_kv_block_size);

// Coordinates one asynchronous Store -> Host prefetch transaction for a
// single request. Pure-KV layouts use a single streaming pass; KV + LINEAR and
// KV + SWA layouts run batched KV streaming in parallel with an async
// ProbeStorage call that dynamically caps KV depth and guides a targeted
// Phase 2 G2H fetch (at most 1 LINEAR block or <= swa_blocks_per_seq SWA
// blocks).
class PrefetchSession final {
 public:
  using DoneCallback = KVCacheManager::PrefetchDoneCallback;

  static size_t compute_target_tokens(const CompositeBlockManager& host_manager,
                                      const BlockManagerOptions& options,
                                      const Sequence& sequence);

  static void start(Engine* engine,
                    CompositeBlockManager* host_manager,
                    const BlockManagerOptions& options,
                    int32_t dp_rank,
                    size_t base_tokens,
                    size_t target_tokens,
                    std::shared_ptr<Request> request,
                    DoneCallback done);
};

}  // namespace xllm
