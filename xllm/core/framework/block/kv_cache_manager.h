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

#include <functional>
#include <unordered_map>
#include <vector>

#include "common/macros.h"
#include "framework/batch/batch.h"
#include "framework/model/model_input_params.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"

namespace xllm {

struct PrefixCacheHit {
  size_t device_tokens = 0;
  size_t host_tokens = 0;
};

inline bool operator==(const PrefixCacheHit& lhs, const PrefixCacheHit& rhs) {
  return lhs.device_tokens == rhs.device_tokens &&
         lhs.host_tokens == rhs.host_tokens;
}

class KVCacheManager {
 public:
  using PrefetchDoneCallback = std::function<void(std::shared_ptr<Request>)>;

  virtual ~KVCacheManager() = default;

  virtual bool allocate(Sequence* sequence) = 0;
  virtual bool allocate(std::vector<Sequence*>& sequences) = 0;
  virtual bool allocate(Sequence* sequence, size_t num_tokens) = 0;
  virtual bool try_allocate(Sequence* sequence) = 0;

  virtual void transfer_blocks(std::vector<Batch>& batches) {};
  virtual void transfer_blocks() {};

  virtual void prefetch_from_storage(std::shared_ptr<Request> request,
                                     PrefetchDoneCallback done) {
    done(std::move(request));
  }

  virtual std::vector<Block> allocate(size_t num_tokens, int32_t& dp_rank) = 0;
  virtual void deallocate(Request* request) = 0;
  virtual void deallocate(std::vector<Sequence*>& sequences) = 0;
  virtual void deallocate(Sequence* sequence) = 0;

  virtual void allocate_shared(Sequence* sequence) = 0;

  virtual size_t prefix_hit_tokens(const Sequence&, int32_t) const { return 0; }
  virtual std::vector<PrefixCacheHit> prefix_hit_tokens_per_dp(
      const Sequence& sequence,
      const std::vector<size_t>& ranks) const {
    std::vector<PrefixCacheHit> hits;
    hits.reserve(ranks.size());
    for (size_t rank : ranks) {
      hits.emplace_back(
          PrefixCacheHit{.device_tokens = prefix_hit_tokens(
                             sequence, static_cast<int32_t>(rank))});
    }
    return hits;
  }
  // Whether shared matching is needed before sizing the next prefill chunk.
  virtual bool needs_shared_reprobe(Sequence* sequence) const {
    return sequence->kv_state().num_blocks(BlockType::KV) == 0;
  }
  virtual bool supports_host_cache_restore() const { return false; }
  virtual bool has_pending_async_block_release() const { return false; }
  virtual void cache(Sequence* sequence) = 0;
  // Cache only the full blocks covered by the first `num_tokens` tokens. Used
  // by in-batch prefix cache to publish admitted prefill blocks before they are
  // deallocated, so later requests in the same batch can share them.
  virtual void cache(Sequence* sequence, size_t num_tokens) = 0;

  virtual std::vector<std::vector<BlockTransferInfo>>*
  get_swap_block_transfer_infos() = 0;

  virtual uint32_t num_blocks() const = 0;
  virtual int32_t block_size() const = 0;
  // Drop all prefix-cache entries (RL sleep/wakeup: discarded KV would make
  // cached prefixes point to garbage). Default no-op for managers without a
  // prefix cache.
  virtual void reset_prefix_cache() {}
  virtual std::vector<size_t> num_blocks_in_prefix_cache() const = 0;
  virtual std::vector<size_t> num_free_blocks() const = 0;
  // Per-DP admission headroom: free blocks plus evictable prefix-cache
  // residents. Managers without a prefix cache report the free-block count.
  virtual std::vector<size_t> num_available_blocks() const {
    return num_free_blocks();
  }
  virtual std::vector<size_t> num_used_blocks() const = 0;
  virtual double kv_cache_utilization() const = 0;
  // Per-DP KV-pool usage ratios for monitoring. Values are not device-memory
  // percentages; presentation layers may render them as percentages.
  virtual std::vector<double> kv_cache_utilization_per_dp() const = 0;
  // Per-DP effective utilization of each block/slot leaf: used / capacity.
  // Evictable prefix-cache residents do not count as used where supported.
  // This reflects resource pressure, not physical slot or memory occupancy;
  // some leaf types do not participate in KV admission.
  virtual std::vector<std::unordered_map<BlockType, double>>
  block_utilization_by_type_per_dp() const = 0;

  // Report current device/Host pool resource occupancy after batch preparation.
  virtual void report_pool_occupancy() const {}

  // Predict which DP rank a fresh sequence would be assigned to during
  // allocation. Uses the same effective-headroom metric and round-robin
  // tie-break as the real allocation path so callers can perform accurate
  // per-rank admission checks before allocation happens.
  // Returns 0 for single-rank or non-pool managers.
  virtual int32_t select_dp_rank() const { return 0; }

 protected:
  KVCacheManager() = default;

 private:
  DISALLOW_COPY_AND_ASSIGN(KVCacheManager);
};

}  // namespace xllm
