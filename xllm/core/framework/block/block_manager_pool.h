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

#include <atomic>
#include <list>
#include <map>
#include <memory>
#include <queue>
#include <unordered_map>
#include <vector>

#include "block_manager.h"
#include "framework/block/embedding_block_manager.h"
#include "framework/block/kv_cache_manager.h"

namespace xllm {

class CompositeBlockManager;

class BlockManagerPool : public KVCacheManager {
 public:
  using HostBlockCounts = std::map<BlockType, uint32_t>;

  class Options final {
   public:
    PROPERTY(int32_t, dp_size) = 1;
    PROPERTY(uint32_t, num_blocks) = 0;
    PROPERTY(uint32_t, host_num_blocks) = 0;
    // Host prefix-cache capacity keyed by the cache block type. Empty keeps the
    // legacy flat-KV behavior and uses host_num_blocks for BlockType::KV.
    PROPERTY(HostBlockCounts, host_num_blocks_by_type) = {};
    // DP ranks on the same machine can share one Host cache owner.
    PROPERTY(std::vector<int32_t>, host_owner_by_dp) = {};
    PROPERTY(std::vector<HostBlockCounts>, host_counts_by_owner) = {};
    PROPERTY(int32_t, block_size) = 0;
    // SWA has an independent block size.
    PROPERTY(int32_t, swa_block_size) = 0;
    PROPERTY(bool, enable_linear_state) = false;
    // Total physical state slots [0, N) for the unified GDN/KPool slot pool
    // (= num_linear_state_blocks). Only used when enable_linear_state is true.
    PROPERTY(int32_t, linear_state_num_slots) = 0;
    PROPERTY(bool, enable_prefix_cache) = true;
    PROPERTY(bool, enable_disagg_pd) = false;
    PROPERTY(bool, enable_kvcache_store) = false;
    PROPERTY(uint32_t, prefetch_batch_size) = 2;
    // Valid LINEAR blocks placed in one prefetch batch. Forwarded only to the
    // host LINEAR leaf.
    PROPERTY(uint32_t, prefetch_valid_blocks_per_batch) = 1;
    // Host prefix-cache offload. Wraps composite
    // leaves in ConcurrentBlockManagerImpl so the async D2H offload callback
    // can free blocks off-thread safely.
    PROPERTY(bool, enable_host_offload) = false;
    PROPERTY(int64_t, num_layers) = 0;
    PROPERTY(int64_t, slot_size) = 0;
    PROPERTY(std::string, model_id);  // Model ID for multi-model support
    PROPERTY(int64_t, server_idx) = 0;
    PROPERTY(bool, is_draft_engine) = false;
    // Token-level sliding window size for CompositeBlockManager.
    PROPERTY(uint32_t, sliding_window_size) = 0;
    // Base SWA/cache-state block rows retained per sequence.
    PROPERTY(uint32_t, swa_blocks_per_seq) = 0;
    // Total physical SWA rows. This is computed by the KV cache estimator and
    // shared with the device tensor shape to keep both id spaces identical.
    PROPERTY(uint32_t, swa_num_blocks) = 0;
    // Scheduler token budget used to size the shared SWA burst pool.
    PROPERTY(uint32_t, max_tokens_per_batch) = 0;
    // For CompositeBlockManager.
    PROPERTY(std::vector<uint32_t>, manager_types) = {};
    PROPERTY(uint32_t, max_seqs_per_batch) = 0;
    // Hasher type bound to the engine (TEXT for LLM, MM for VLM).
    PROPERTY(size_t, num_lookahead_tokens) = 0;
    PROPERTY(uint32_t, num_embedding_blocks) = 0;
    PROPERTY(uint32_t, num_speculative_tokens) = 0;
    // Role flag: true on the DECODE side of disaggregated PD. Forwarded to
    // BlockManager::Options for every composite leaf; the leaf's prefix
    // cache participation goes through the shared predicate (see
    // composite_block_manager.cpp::leaf_participates_in_prefix_cache).
    PROPERTY(bool, instance_is_decode) = false;
    // Decode schedule overlap. Forwarded to every composite leaf. LINEAR
    // uses it to decide which slot holds the completed checkpoint.
    PROPERTY(bool, enable_schedule_overlap) = false;
  };

  explicit BlockManagerPool(Options options);

  ~BlockManagerPool() override;

  bool allocate(Sequence* sequence) override;
  bool allocate(std::vector<Sequence*>& sequences) override;
  bool allocate(Sequence* sequence, size_t num_tokens) override;
  // Try to allocate blocks with num_tokens,
  // return {} if not enough blocks
  std::vector<Block> allocate(size_t num_tokens, int32_t& dp_rank) override;

  bool try_allocate(Sequence* sequence) override;

  void deallocate(Request* request) override;
  void deallocate(std::vector<Sequence*>& sequences) override;
  void deallocate(Sequence* sequence) override;

  std::vector<size_t> prefix_hit_tokens_per_dp(
      const Sequence& sequence,
      const std::vector<size_t>& ranks) const override;
  void allocate_shared(Sequence* sequence) override;
  size_t prefix_hit_tokens(const Sequence& sequence,
                           int32_t rank) const override;
  void cache(Sequence* sequence) override;
  void cache(Sequence* sequence, size_t num_tokens) override;

  std::vector<std::vector<BlockTransferInfo>>* get_swap_block_transfer_infos()
      override;

  // Legacy heartbeat field: arithmetic mean of DP-local admission-cache
  // utilization ratios, not a physical device-memory percentage.
  virtual float get_gpu_cache_usage_perc() const;

  uint32_t num_blocks() const override;
  int32_t block_size() const override;
  void reset_prefix_cache() override;
  std::vector<size_t> num_blocks_in_prefix_cache() const override;
  std::vector<size_t> num_free_blocks() const override;
  std::vector<size_t> num_available_blocks() const override;
  std::vector<size_t> num_total_blocks() const;
  std::vector<size_t> num_used_blocks() const override;
  double kv_cache_utilization() const override;
  std::vector<double> kv_cache_utilization_per_dp() const override;
  std::vector<std::unordered_map<BlockType, double>>
  block_utilization_by_type_per_dp() const override;

  void report_pool_occupancy() const override;

  int32_t select_dp_rank() const override;

  // get the options for the block manager
  const Options& options() const { return options_; }

 protected:
  // Select the DP rank with the most effective headroom. Prefix-cache-only
  // blocks count as available because they can be evicted during allocation;
  // equal candidates are selected round-robin.
  int32_t get_manager_with_max_available_blocks() const;
  int32_t get_dp_rank(Sequence* sequence) const;

  bool process_beam_search(Sequence* sequence, bool need_swap = false);

 private:
  struct PoolMetric {
    // Non-owning: the pool keeps its fixed leaf topology alive through
    // teardown.
    const BlockManager* manager_ = nullptr;
    std::list<std::string> labels_;
  };

  // Registered during construction/init; fixed while scheduling is running.
  std::vector<PoolMetric> kv_cache_pool_metrics_;
  mutable std::atomic<size_t> dp_selection_cursor_{0};
  std::vector<std::vector<BlockTransferInfo>> swap_block_transfer_infos_;

 protected:
  void log_block_counts(const CompositeBlockManager& manager,
                        int32_t dp_rank,
                        int32_t dp_count,
                        const char* tier) const;
  void add_pool_metrics(const CompositeBlockManager& manager,
                        int32_t dp_rank,
                        const char* memory_type);

  // the options for the block manager
  Options options_;
  std::vector<std::unique_ptr<CompositeBlockManager>> block_managers_;
};

}  // namespace xllm
