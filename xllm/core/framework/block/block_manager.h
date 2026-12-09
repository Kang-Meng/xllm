/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "block.h"
#include "block_manager_options.h"
#include "common/global_flags.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/framework/multimodal/mm_data.h"
#include "framework/prefix_cache/prefix_cache.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "util/timer.h"

namespace xllm {

// Abstract interface for a single-BlockType physical block pool (leaf).
// Implemented by BlockManagerImpl (and its specialized leaf subclasses) and
// wrapped by ConcurrentBlockManagerImpl when off-thread mutations occur.
// Multi-pool sequence orchestration lives in CompositeBlockManager.
class BlockManager {
 public:
  using Options = BlockManagerOptions;

  explicit BlockManager(Options options) : options_(options) {}
  virtual ~BlockManager() = default;

  virtual std::vector<Block> allocate(size_t num_blocks) = 0;

  virtual std::vector<uint8_t> probe_prefix_hits(
      const Slice<XXH3Key>& hashes) const = 0;

  // Returns the shared-prefix vector for the caller's Sequence. The vector's
  // shape is leaf-defined:
  //   - KV returns a solid prefix `[valid, valid, ..., valid]`;
  //     length in blocks * block_size() is the matched-token count.
  //   - SWA returns a gap-tolerant `[opt_valid, ..., valid_last]` where the
  //     length equals last-hit-index + 1 in base blocks (attention only reads
  //     the last swa_blocks_per_seq base blocks; the composite enforces the
  //     tail-continuity check).
  //   - LINEAR (constraint leaf) returns `[inv, inv, ..., deepest_valid]` at
  //     chunk-stride granularity; the deepest slot is the class-A checkpoint
  //     restore source, and length in chunks * block_size() is the recoverable
  //     prefix length.
  virtual std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {}) = 0;

  virtual void cache(const Slice<int32_t>& token_ids,
                     std::vector<Block>& blocks,
                     size_t existed_shared_blocks_num = 0,
                     const MMData& mm_data = MMData(),
                     const Slice<XXH3Key>& block_hashes = {}) = 0;
  virtual void cache(const std::vector<Block>& blocks) = 0;

  virtual size_t num_blocks_in_prefix_cache() const = 0;
  virtual size_t num_free_blocks() const = 0;
  virtual size_t num_used_blocks() const = 0;
  // Prefix-cache residents whose only remaining reference is the cache node.
  virtual size_t num_evictable_blocks() const = 0;
  // Physically free blocks plus evictable prefix-cache residents.
  virtual size_t num_available_blocks() const = 0;
  virtual double kv_cache_utilization() const = 0;

  // Evict all entries from the prefix cache (returning their blocks to the free
  // pool). Used by RL sleep/wakeup: after deep sleep the KV physical memory is
  // discarded, so any cached prefix would point to garbage and must be dropped.
  virtual void reset_prefix_cache() = 0;

  const Options& options() const { return options_; }

  virtual size_t block_size() const = 0;

  BlockType block_type() const { return options_.block_type(); }

  // BlockManagerImpl performs the atomic update. ConcurrentBlockManagerImpl
  // holds its recursive mutex and forwards here, including the re-entry from
  // free().
  virtual void incr_ref_count(std::atomic<uint32_t>* ref_count) = 0;
  virtual uint32_t dec_ref_count(std::atomic<uint32_t>* ref_count) = 0;

  // Called with this alias still counted. refcount 2 and membership in the
  // prefix cache means the cache will be the only owner after the drop.
  // refcount 1 is the last alias and may return the id to the free list.
  // The leaf then calls dec_ref_count().
  virtual void free(Block* block) = 0;

  virtual size_t num_total_blocks() const = 0;

  // Grows this leaf's block_type() blocks for a sequence and returns the
  // blocks it newly allocated this round (empty when nothing is needed),
  // std::nullopt on shortage. Most leaves do NOT insert into the sequence --
  // CompositeBlockManager stages the returned blocks and commits them under
  // block_type() (the SWA leaf also releases its own slid-out blocks in place).
  virtual std::optional<std::vector<Block>> allocate_for_sequence(
      Sequence* seq,
      size_t num_tokens) = 0;

  virtual bool allocate_for_prefetch(Sequence* seq, size_t num_tokens) = 0;

  // Finalize a Store prefetch on the Host tier. The leaf owns the physical
  // block accounting and prefix-cache insertion policy for its block type;
  // `max_hit_tokens` is the accepted logical token boundary.
  virtual void trim_prefetch_blocks(Sequence* seq, size_t max_hit_tokens) = 0;

 protected:
  Options options_;
};

// Zero-copy view over prefix hashes aligned to leaf.block_size(). Borrows
// Sequence's cached hash slice when hash_block_size == block_size, and owns a
// sampled vector only when downsampling from a finer physical hash chain.
class LeafBlockHashes final {
 public:
  LeafBlockHashes() = default;
  explicit LeafBlockHashes(Slice<XXH3Key> view) : view_(view) {}
  explicit LeafBlockHashes(std::vector<XXH3Key> owned)
      : owned_(std::move(owned)), view_(owned_) {}

  LeafBlockHashes(const LeafBlockHashes&) = delete;
  LeafBlockHashes& operator=(const LeafBlockHashes&) = delete;
  LeafBlockHashes(LeafBlockHashes&& other) noexcept
      : owned_(std::move(other.owned_)),
        view_(owned_.empty() ? other.view_ : Slice<XXH3Key>(owned_)) {}
  LeafBlockHashes& operator=(LeafBlockHashes&& other) noexcept {
    if (this != &other) {
      owned_ = std::move(other.owned_);
      view_ = owned_.empty() ? other.view_ : Slice<XXH3Key>(owned_);
    }
    return *this;
  }

  Slice<XXH3Key> slice() const { return view_; }
  size_t size() const { return view_.size(); }
  bool empty() const { return view_.empty(); }
  const XXH3Key& operator[](size_t index) const { return view_[index]; }

 private:
  std::vector<XXH3Key> owned_;
  Slice<XXH3Key> view_;
};

LeafBlockHashes compute_leaf_block_hashes(Sequence& seq,
                                          const BlockManager& leaf);

}  // namespace xllm
