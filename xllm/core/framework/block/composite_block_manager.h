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

#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "block_manager.h"
#include "block_manager_options.h"

namespace xllm {

// Composition of BlockManager leaves keyed by BlockType. The map key decides
// which KVCacheState slot a leaf's blocks land in. CompositeBlockManager owns
// sequence-level multi-pool orchestration and does NOT inherit from
// BlockManager (which represents a single-type physical block pool).
class CompositeBlockManager final {
 public:
  using Options = BlockManagerOptions;

  // The admission / prefix roles live on the composite, not on the leaf: the
  // same leaf implementation can be prefix-capable or private according to
  // its declared resource role.
  struct LeafEntry {
    std::unique_ptr<BlockManager> leaf;
    bool participates_in_admission = true;
    bool supports_prefix_cache = false;
  };
  using LeafMap = std::map<BlockType, LeafEntry>;

  // Raw prefix-cache aliases returned by one leaf. The caller must either
  // mount every valid alias or destroy the vector so the references drop.
  struct ProbeResult {
    BlockType type = BlockType::KV;
    BlockManager* leaf = nullptr;
    std::vector<Block> blocks;
    size_t block_size = 0;
  };

  bool has_leaf(BlockType type) const;
  bool has_prefix_leaf(BlockType type) const;
  bool prefix_cache_enabled() const;
  size_t prefix_unit_size() const;

  CompositeBlockManager(LeafMap leaves, const Options& options);
  ~CompositeBlockManager() = default;

  const Options& options() const { return options_; }

  // Sequence-level orchestration. Drives each leaf's own primitives and writes
  // results back into KVCacheState under the leaf's block_type().
  bool allocate_sequence(Sequence* seq, size_t num_tokens);
  void deallocate_for_sequence(Sequence* seq);
  using PrefixHashCache =
      std::map<std::pair<size_t, size_t>, std::vector<XXH3Key>>;
  size_t prefix_hit_tokens(const Sequence& sequence) const;
  size_t prefix_hit_tokens(const Sequence& sequence,
                           PrefixHashCache& hashes) const;
  void allocate_shared_for_sequence(Sequence* seq);
  void allocate_shared_for_sequence(Sequence* seq, KVCacheState& kv_state);
  void cache_for_sequence(Sequence* seq);
  void cache_for_sequence(Sequence* seq, size_t num_tokens);
  void cache_full_blocks_for_sequence(Sequence* seq);
  void cache_blocks(BlockType type, const std::vector<Block>& blocks);
  void trim_prefetch_blocks(Sequence* seq, size_t max_hit_tokens);

  const LeafMap& leaf_entries() const { return leaves_; }

  // Typed block-level allocation routed to the leaf under `type`. Used for
  // beam copy-on-write.
  std::vector<Block> allocate_blocks(BlockType type, size_t num_blocks);

  // Admission headroom: physically free blocks plus prefix-cache residents
  // whose only reference is the cache, scaled like num_free_blocks().
  size_t num_available_blocks() const;

  // RL sleep/wakeup: fan out to every leaf (non-prefix leaves are a no-op).
  void reset_prefix_cache();

  // Stats are normalized to the composite's base scheduler block size.
  size_t num_blocks_in_prefix_cache() const;
  size_t num_free_blocks() const;
  size_t num_used_blocks() const;
  double kv_cache_utilization() const;
  std::unordered_map<BlockType, double> block_utilization_by_type() const;
  size_t num_total_blocks() const;

  size_t num_sub_managers() const { return leaves_.size(); }

 private:
  // Trim outcome. `to_mount` feeds the mount step; dropped probe blocks
  // release when trim_prefix_probes returns.
  struct TrimOutcome {
    std::vector<ProbeResult> to_mount;
    size_t safe_hit_tokens = 0;
  };

  static std::vector<ProbeResult> probe_prefix_cache(
      Sequence* seq,
      const LeafMap& leaves,
      const KVCacheState& existing_state);

  TrimOutcome trim_prefix_probes(std::vector<ProbeResult> probes,
                                 const Sequence& sequence) const;

  BlockManager* leaf_of(BlockType type) const;

  Options options_;
  LeafMap leaves_;
};

// Build the leaf map for one DP rank directly from `options.block_pools()`.
// When `block_pools()` is empty, defaults to a single KV leaf sized by
// `options.num_blocks()` and `options.kv_block_size()`. Leaves are wrapped in
// ConcurrentBlockManagerImpl for disagg-PD / kvcache store / host offload.
CompositeBlockManager::LeafMap build_composite_leaves(
    const CompositeBlockManager::Options& options);

}  // namespace xllm
