/* Copyright 2025-2026 The xLLM Authors.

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
#include <map>
#include <string>
#include <vector>

#include "block.h"
#include "common/macros.h"

namespace xllm {

// Per-BlockType pool capacities keyed by BlockType.
using BlockCounts = std::map<BlockType, uint32_t>;

// Unified configuration shared by BlockManagerPool, HierarchyBlockManagerPool,
// CompositeBlockManager, and all physical BlockManager leaves.
// Each BlockManager kind owns its dedicated sizing field:
//   - KV / Pool / Composite: kv_block_size
//   - SWA: swa_block_size (plus kv_block_size for checkpoint alignment)
//   - LINEAR: linear_checkpoint_stride
//   - EMBEDDING: no block size / stride field
class BlockManagerOptions final {
 public:
  // Pool / DP / engine identity
  PROPERTY(int32_t, dp_size) = 1;
  PROPERTY(std::string, model_id);  // Model ID for multi-model support
  PROPERTY(int64_t, server_idx) = 0;
  PROPERTY(bool, is_draft_engine) = false;
  // Role flag: true on the DECODE side of disaggregated PD.
  PROPERTY(bool, instance_is_decode) = false;

  // Common pool / leaf capacity & prefix cache
  PROPERTY(uint32_t, num_blocks) = 0;
  PROPERTY(bool, enable_prefix_cache) = true;
  // Extra trailing tokens required by block hashing.
  PROPERTY(size_t, num_lookahead_tokens) = 0;
  // Block category served by a leaf (KV / SWA / EMBEDDING / LINEAR).
  PROPERTY(BlockType, block_type) = BlockType::KV;
  // Explicit per-BlockType leaf capacities. When empty, build_composite_leaves
  // falls back to a single KV leaf sized by num_blocks/kv_block_size.
  PROPERTY(BlockCounts, block_pools) = {};

  // Concurrency / Host tier / Offload
  // Wrap leaves in ConcurrentBlockManagerImpl when off-thread mutations occur
  // (disagg PD, kvcache store, or host prefix-cache offload).
  PROPERTY(bool, enable_disagg_pd) = false;
  PROPERTY(bool, enable_kvcache_store) = false;
  PROPERTY(bool, enable_host_offload) = false;
  // Decode schedule overlap. Used by HierarchyBlockManagerPool offload.
  PROPERTY(bool, enable_schedule_overlap) = false;
  PROPERTY(uint32_t, host_num_blocks) = 0;
  PROPERTY(BlockCounts, host_num_blocks_by_type) = {};
  PROPERTY(std::vector<BlockCounts>, host_counts_by_owner) = {};
  PROPERTY(std::vector<int32_t>, host_owner_by_dp) = {};

  // KV block sizing (shared by Pool, Composite, KV leaf, and SWA alignment)
  PROPERTY(int32_t, kv_block_size) = 0;
  // Number of KV token splits per folded logical HBM block. Host/Store operate
  // at physical_kv_block_size() = kv_block_size / kv_split_size.
  PROPERTY(int32_t, kv_split_size) = 1;
  // Optional hash granularity override for leaves whose checkpoint stride
  // differs from the physical Store/Host hash block size (e.g. LINEAR Host
  // leaf with stride B_hbm hashing on physical B_phys chain boundaries).
  PROPERTY(int32_t, hash_block_size) = 0;

  // SWA leaf configuration
  PROPERTY(int32_t, swa_block_size) = 0;
  // Token-level sliding window size.
  PROPERTY(uint32_t, sliding_window_size) = 0;
  // Base SWA block rows retained per sequence.
  PROPERTY(uint32_t, swa_blocks_per_seq) = 0;

  // LINEAR leaf / speculative decode configuration
  // Token stride between LINEAR prefix-cache / offload checkpoints.
  PROPERTY(int32_t, linear_checkpoint_stride) = 0;
  // Number of speculative tokens for MTP/DSpark/DFlash decode.
  PROPERTY(uint32_t, num_speculative_tokens) = 0;

  int32_t physical_kv_block_size() const {
    if (kv_split_size_ > 1 && kv_block_size_ > 0 &&
        kv_block_size_ % kv_split_size_ == 0) {
      return kv_block_size_ / kv_split_size_;
    }
    return kv_block_size_;
  }

  bool has_block_pool(BlockType type) const {
    return block_pools_.contains(type);
  }

  bool needs_concurrent_leaves() const {
    return enable_disagg_pd_ || enable_kvcache_store_ || enable_host_offload_;
  }
};

// Syncs top-level num_blocks from block_pools()[BlockType::KV] when present.
void normalize_pool_options(BlockManagerOptions* options);

// Returns explicit block_pools(), or a fallback single KV pool from
// num_blocks().
BlockCounts resolve_block_pools(const BlockManagerOptions& options);

// Builds a device leaf's BlockManagerOptions from pool options and capacity.
BlockManagerOptions make_device_leaf_options(
    const BlockManagerOptions& pool_options,
    BlockType type,
    uint32_t num_blocks,
    bool enable_prefix_cache);

// Builds a Host leaf's BlockManagerOptions from the matching device leaf.
BlockManagerOptions make_host_leaf_options(
    const BlockManagerOptions& device_leaf_options,
    const BlockManagerOptions& pool_options,
    BlockType type,
    uint32_t num_blocks,
    bool has_state_checkpoint);

}  // namespace xllm
