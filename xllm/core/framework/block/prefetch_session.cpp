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

#include "core/framework/block/prefetch_session.h"

#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/block/block_utils.h"
#include "core/framework/block/composite_block_manager.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/kv_cache_transfer/prefetch_result.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "util/env_var.h"
#include "util/timer.h"

namespace xllm {

KvSplitGeometry resolve_kv_split_geometry(const BlockManagerOptions& options,
                                          size_t host_kv_block_size) {
  CHECK_GT(host_kv_block_size, 0u);
  const size_t unit_size = options.kv_block_size() > 0
                               ? static_cast<size_t>(options.kv_block_size())
                               : host_kv_block_size;
  CHECK_GT(unit_size, 0u);
  CHECK_EQ(unit_size % host_kv_block_size, 0u);
  return {unit_size, host_kv_block_size, unit_size / host_kv_block_size};
}

namespace {

int64_t prefetch_duration_from_ms(double duration_ms) {
  if (!std::isfinite(duration_ms) || duration_ms <= 0.0) {
    return 0;
  }
  const double duration_us = duration_ms * 1000.0;
  if (duration_us >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
    return std::numeric_limits<int64_t>::max();
  }
  return static_cast<int64_t>(duration_us);
}

// Recorded independently of diagnostics. Tokens are the published reusable
// prefix, not Worker GET volume.
void record_store_prefetch_master_metrics(size_t prompt_tokens,
                                          size_t host_hit_tokens,
                                          size_t target_tokens,
                                          size_t fetched_tokens,
                                          double latency_ms,
                                          PrefetchStopReason stop_reason) {
  MULTI_COUNTER_ADD(store_prefetch_master_sessions_total,
                    prefetch_stop_reason_name(stop_reason),
                    1);
  COUNTER_ADD(store_prefetch_master_prompt_tokens_total, prompt_tokens);
  COUNTER_ADD(store_prefetch_master_host_hit_tokens_total, host_hit_tokens);
  COUNTER_ADD(store_prefetch_master_target_tokens_total, target_tokens);
  COUNTER_ADD(store_prefetch_master_fetched_tokens_total, fetched_tokens);
  HISTOGRAM_OBSERVE(store_prefetch_master_latency_microseconds,
                    prefetch_duration_from_ms(latency_ms));
}

void log_prefetch_summary(const Request& request,
                          const Sequence& sequence,
                          int32_t dp_rank,
                          size_t host_hit_tokens,
                          size_t target_tokens,
                          size_t fetched_tokens,
                          const PrefetchSummary& summary) {
  LOG(INFO) << "[StorePrefetch] request_id: " << request.request_id()
            << ", dp_rank: " << dp_rank
            << ", prompt_tokens: " << sequence.num_prompt_tokens()
            << ", host_hit_tokens: " << host_hit_tokens
            << ", target_tokens: " << target_tokens
            << ", fetched_tokens: " << fetched_tokens << ", stop_reason: "
            << prefetch_stop_reason_name(summary.stop_reason) << std::fixed
            << std::setprecision(1) << ", latency: " << summary.latency_ms
            << "ms";
}

bool has_prefix_leaf(const CompositeBlockManager::LeafMap& leaves,
                     BlockType type) {
  const auto it = leaves.find(type);
  return it != leaves.end() && it->second.supports_prefix_cache &&
         it->second.leaf != nullptr;
}

size_t prefetch_align_size(const CompositeBlockManager::LeafMap& leaves,
                           const BlockManagerOptions& options) {
  if (options.kv_block_size() > 0) {
    return static_cast<size_t>(options.kv_block_size());
  }
  const auto kv_leaf = leaves.find(BlockType::KV);
  CHECK(kv_leaf != leaves.end());
  CHECK_GT(kv_leaf->second.leaf->block_size(), 0u);
  return kv_leaf->second.leaf->block_size();
}

size_t valid_block_size(const Slice<Block>& blocks) {
  for (const Block& block : blocks) {
    if (block.is_valid()) {
      return block.size();
    }
  }
  return 0;
}

struct FlatKvPrefetchPlan {
  StoragePrefetchRequest request;
  size_t host_kv_block_size = 0;
  size_t base_kv_blocks = 0;
};

FlatKvPrefetchPlan build_flat_kv_prefetch_request(const Sequence* sequence) {
  CHECK(sequence != nullptr);
  const KVCacheState& host_state = sequence->host_kv_state();
  const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
  const size_t host_kv_block_size = valid_block_size(kv_blocks);
  if (host_kv_block_size == 0 || kv_blocks.empty()) {
    return {};
  }
  const size_t base_kv_blocks =
      host_state.shared_tokens_num() / host_kv_block_size;
  if (base_kv_blocks >= kv_blocks.size()) {
    return {};
  }

  FlatKvPrefetchPlan plan;
  plan.host_kv_block_size = host_kv_block_size;
  plan.base_kv_blocks = base_kv_blocks;
  plan.request.blocks.reserve(kv_blocks.size() - base_kv_blocks);
  for (size_t block_index = base_kv_blocks; block_index < kv_blocks.size();
       ++block_index) {
    if (!kv_blocks[block_index].is_valid()) {
      break;
    }
    plan.request.blocks.emplace_back(
        /*src_id=*/-1,
        /*dst_id=*/kv_blocks[block_index].id(),
        kv_blocks[block_index].get_immutable_hash_value(),
        TransferType::G2H,
        BlockType::KV);
  }
  return plan;
}

void finalize_kv_and_commit(Sequence* sequence,
                            CompositeBlockManager* host_manager,
                            size_t kv_publish_tokens,
                            size_t final_tokens,
                            bool publish) {
  CHECK(sequence != nullptr);
  CHECK(host_manager != nullptr);
  KVCacheState& host_state = sequence->host_kv_state();
  if (!publish) {
    host_state.reset();
    return;
  }
  PrefixCacheAdapterIdScope adapter_scope(sequence->adapter_id());
  const auto& leaves = host_manager->leaf_entries();
  const auto kv_it = leaves.find(BlockType::KV);
  if (kv_it != leaves.end() && kv_it->second.leaf != nullptr) {
    const size_t publish_tokens = std::max(kv_publish_tokens, final_tokens);
    kv_it->second.leaf->trim_prefetch_blocks(sequence, publish_tokens);
    if (publish_tokens > final_tokens) {
      const size_t kv_bs = kv_it->second.leaf->block_size();
      const size_t keep_kv = kv_bs > 0 ? final_tokens / kv_bs : 0;
      std::vector<Block> kv_blocks = host_state.take_blocks(BlockType::KV);
      if (kv_blocks.size() > keep_kv) {
        kv_blocks.resize(keep_kv);
      }
      if (kv_blocks.empty()) {
        host_state.erase_blocks(BlockType::KV);
      } else {
        host_state.replace_composite_blocks(
            BlockType::KV, std::move(kv_blocks), keep_kv, keep_kv);
      }
    }
  }
  host_state.set_kv_cache_tokens_num(final_tokens);
  host_state.set_prefix_cache_matched();
}

size_t contiguous_hit_blocks(const PrefetchSummary& summary) {
  size_t hits = 0;
  while (hits < summary.hits.size() && summary.hits[hits] != 0) {
    ++hits;
  }
  return hits;
}

struct LinearProbeCandidate {
  size_t tokens = 0;
  size_t checkpoint_index = 0;
  bool host_present = false;
  size_t probe_index = 0;
};

struct SwaProbePlan {
  size_t swa_block_size = 0;
  size_t swa_blocks_per_seq = 0;
  size_t min_idx = 0;
  std::vector<uint8_t> host_present;
};

class ParallelAuxSession final
    : public std::enable_shared_from_this<ParallelAuxSession> {
 public:
  Engine* engine = nullptr;
  CompositeBlockManager* host_manager = nullptr;
  std::shared_ptr<Request> request;
  Sequence* sequence = nullptr;
  int32_t dp_rank = 0;
  size_t base_tokens = 0;
  size_t base_aligned = 0;
  size_t base_kv_tokens = 0;
  size_t host_kv_block_size = 0;
  size_t target_tokens = 0;
  size_t align_tokens = 0;
  size_t kv_dispatched_blocks = 0;
  size_t probe_block_count = 0;
  bool has_linear = false;
  std::shared_ptr<std::atomic<size_t>> max_useful_blocks;
  std::vector<LinearProbeCandidate> linear_candidates;
  SwaProbePlan swa_plan;
  PrefetchSession::DoneCallback done;
  Timer timer;

  std::mutex mutex;
  bool kv_done = false;
  bool probe_done = false;
  PrefetchSummary kv_summary;
  std::vector<uint8_t> store_probe_hits;

  void on_probe_done(bool ok,
                     std::vector<uint8_t> hits,
                     const std::string& error = {}) {
    const bool valid =
        ok && (probe_block_count == 0 || hits.size() == probe_block_count);
    if (!valid) {
      COUNTER_ADD(store_prefetch_probe_failed_total, 1);
      LOG(WARNING) << "[StorePrefetch] ProbeStorage failed for request_id="
                   << request->request_id() << ", dp_rank=" << dp_rank
                   << ", probe_blocks=" << probe_block_count
                   << ", returned_hits=" << hits.size()
                   << (error.empty() ? "" : ", error=" + error);
      hits.clear();
    }
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      store_probe_hits = std::move(hits);
      const size_t current_cap =
          max_useful_blocks->load(std::memory_order_acquire);
      const size_t new_cap = compute_max_useful_blocks(current_cap);
      max_useful_blocks->store(new_cap, std::memory_order_release);
      probe_done = true;
      ready = kv_done;
    }
    if (ready) {
      run_phase2_or_finalize();
    }
  }

  void on_kv_done(PrefetchSummary summary) {
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      kv_summary = std::move(summary);
      kv_done = true;
      ready = probe_done;
    }
    if (ready) {
      run_phase2_or_finalize();
    }
  }

 private:
  bool store_hit(size_t index) const {
    return index < store_probe_hits.size() && store_probe_hits[index] != 0;
  }

  size_t find_deepest_swa_tokens(size_t max_tokens) const {
    const size_t max_aligned = (max_tokens / align_tokens) * align_tokens;
    for (size_t tokens = max_aligned; tokens > base_aligned;
         tokens -= align_tokens) {
      const size_t swa_end = tokens / swa_plan.swa_block_size;
      const size_t swa_begin =
          swa_end - swa_tail_blocks(swa_end, swa_plan.swa_blocks_per_seq);
      if (swa_begin < swa_plan.min_idx ||
          swa_end - swa_plan.min_idx > swa_plan.host_present.size()) {
        continue;
      }
      bool complete = true;
      for (size_t idx = swa_begin; idx < swa_end; ++idx) {
        const size_t off = idx - swa_plan.min_idx;
        if (swa_plan.host_present[off] == 0 && !store_hit(off)) {
          complete = false;
          break;
        }
      }
      if (complete) {
        return tokens;
      }
    }
    return 0;
  }

  size_t compute_max_useful_blocks(size_t max_blocks) const {
    const size_t max_tokens = base_kv_tokens + max_blocks * host_kv_block_size;
    size_t best_tokens = 0;
    if (has_linear) {
      for (const auto& c : linear_candidates) {
        if (c.tokens <= max_tokens &&
            (c.host_present || store_hit(c.probe_index))) {
          best_tokens = std::max(best_tokens, c.tokens);
        }
      }
    } else {
      best_tokens = find_deepest_swa_tokens(max_tokens);
    }
    return best_tokens <= base_kv_tokens
               ? 0
               : (best_tokens - base_kv_tokens) / host_kv_block_size;
  }

  void finish(size_t kv_publish_tokens,
              size_t final_tokens,
              bool publish,
              PrefetchStopReason stop_reason,
              bool record_metrics) {
    if (record_metrics) {
      const double latency_ms = timer.elapsed_milliseconds();
      const size_t fetched_tokens =
          publish ? final_tokens - std::min(final_tokens, base_tokens) : 0;
      request->record_store_prefetch(fetched_tokens, latency_ms);
      record_store_prefetch_master_metrics(sequence->num_prompt_tokens(),
                                           base_tokens,
                                           target_tokens,
                                           fetched_tokens,
                                           latency_ms,
                                           stop_reason);
      if (util::store_prefetch_stats_enabled()) {
        PrefetchSummary logged = kv_summary;
        logged.stop_reason = stop_reason;
        logged.latency_ms = latency_ms;
        log_prefetch_summary(*request,
                             *sequence,
                             dp_rank,
                             base_tokens,
                             target_tokens,
                             fetched_tokens,
                             logged);
      }
    }
    finalize_kv_and_commit(
        sequence, host_manager, kv_publish_tokens, final_tokens, publish);
    done(std::move(request));
  }

  void run_phase2_linear(size_t kv_hit_tokens) {
    BlockManager& linear_leaf =
        *host_manager->leaf_entries().at(BlockType::LINEAR).leaf;
    std::optional<std::vector<Block>> host_matched_linear;
    for (auto it = linear_candidates.rbegin(); it != linear_candidates.rend();
         ++it) {
      const LinearProbeCandidate& cand = *it;
      if (cand.tokens > kv_hit_tokens) {
        continue;
      }
      if (cand.host_present) {
        if (!host_matched_linear.has_value()) {
          const LeafBlockHashes owned_hashes =
              compute_leaf_block_hashes(*sequence, linear_leaf);
          host_matched_linear =
              linear_leaf.allocate_shared(sequence->hash_tokens(),
                                          {},
                                          sequence->mm_data(),
                                          owned_hashes.slice());
        }
        if (cand.checkpoint_index < host_matched_linear->size() &&
            (*host_matched_linear)[cand.checkpoint_index].is_valid()) {
          std::vector<Block> retained(1);
          retained[0] =
              std::move((*host_matched_linear)[cand.checkpoint_index]);
          sequence->host_kv_state().replace_composite_blocks(
              BlockType::LINEAR,
              std::move(retained),
              /*num_shared_blocks=*/0,
              /*cache_publish_cursor=*/0);
          finish(kv_hit_tokens,
                 cand.tokens,
                 /*publish=*/true,
                 kv_summary.stop_reason,
                 /*record_metrics=*/true);
          return;
        }
      }
      if (!store_hit(cand.probe_index)) {
        continue;
      }
      if (!linear_leaf.allocate_for_prefetch(sequence, cand.tokens)) {
        break;
      }
      const Slice<Block> linear_blocks =
          sequence->host_kv_state().blocks(BlockType::LINEAR);
      CHECK_GT(linear_blocks.size(), cand.checkpoint_index);
      const Block& tail_block = linear_blocks[cand.checkpoint_index];
      CHECK(tail_block.is_valid());

      StoragePrefetchRequest phase2_req;
      phase2_req.request_id = request->request_id();
      phase2_req.blocks.emplace_back(
          /*src_id=*/-1,
          /*dst_id=*/tail_block.id(),
          tail_block.get_immutable_hash_value(),
          TransferType::G2H,
          BlockType::LINEAR);
      auto phase2_req_ptr =
          std::make_shared<const StoragePrefetchRequest>(std::move(phase2_req));
      auto self = shared_from_this();
      engine->prefetch_from_storage(
          dp_rank,
          phase2_req_ptr,
          [req = request]() { return req->finished() || req->cancelled(); },
          [self = std::move(self), kv_hit_tokens, cand](
              PrefetchSummary p2_summary) mutable {
            CHECK(!p2_summary.unconfirmed_writes)
                << "Phase 2 LINEAR G2H completion unknown for request "
                << self->request->request_id();
            if (self->request->finished() || self->request->cancelled()) {
              self->finish(/*kv_publish_tokens=*/0,
                           /*final_tokens=*/0,
                           /*publish=*/false,
                           PrefetchStopReason::CANCELLED,
                           /*record_metrics=*/true);
              return;
            }
            PrefixCacheAdapterIdScope adapter_scope(
                self->sequence->adapter_id());
            BlockManager& leaf =
                *self->host_manager->leaf_entries().at(BlockType::LINEAR).leaf;
            const bool p2_hit =
                p2_summary.hits.size() == 1 && p2_summary.hits[0] != 0;
            if (p2_hit) {
              leaf.trim_prefetch_blocks(self->sequence, cand.tokens);
              self->finish(kv_hit_tokens,
                           cand.tokens,
                           /*publish=*/true,
                           self->kv_summary.stop_reason,
                           /*record_metrics=*/true);
              return;
            }
            leaf.trim_prefetch_blocks(self->sequence, self->base_tokens);
            self->finish(kv_hit_tokens,
                         self->base_tokens,
                         /*publish=*/true,
                         p2_summary.stop_reason,
                         /*record_metrics=*/true);
          });
      return;
    }
    finish(kv_hit_tokens,
           base_tokens,
           /*publish=*/true,
           kv_summary.stop_reason,
           /*record_metrics=*/true);
  }

  void run_phase2_swa(size_t kv_hit_tokens) {
    BlockManager& swa_leaf =
        *host_manager->leaf_entries().at(BlockType::SWA).leaf;
    const Slice<Block> existing_swa =
        sequence->host_kv_state().blocks(BlockType::SWA);
    std::optional<std::vector<Block>> host_matched_swa;
    const size_t max_aligned = (kv_hit_tokens / align_tokens) * align_tokens;
    for (size_t tokens = max_aligned; tokens > base_aligned;
         tokens -= align_tokens) {
      const size_t swa_end = tokens / swa_plan.swa_block_size;
      const size_t swa_begin =
          swa_end - swa_tail_blocks(swa_end, swa_plan.swa_blocks_per_seq);
      if (swa_begin < swa_plan.min_idx ||
          swa_end - swa_plan.min_idx > swa_plan.host_present.size()) {
        continue;
      }
      bool window_possible = true;
      for (size_t idx = swa_begin; idx < swa_end; ++idx) {
        const size_t off = idx - swa_plan.min_idx;
        if (swa_plan.host_present[off] == 0 && !store_hit(off)) {
          window_possible = false;
          break;
        }
      }
      if (!window_possible) {
        continue;
      }

      std::vector<Block> target_swa(swa_end);
      std::vector<size_t> missing_indices;
      bool window_ready = true;
      for (size_t idx = swa_begin; idx < swa_end; ++idx) {
        if (idx < existing_swa.size() && existing_swa[idx].is_valid()) {
          target_swa[idx] = existing_swa[idx];
          continue;
        }
        const size_t off = idx - swa_plan.min_idx;
        if (swa_plan.host_present[off] != 0) {
          if (!host_matched_swa.has_value()) {
            const Slice<XXH3Key> all_hashes = sequence->block_hashes(
                static_cast<uint32_t>(swa_plan.swa_block_size),
                swa_leaf.options().num_lookahead_tokens());
            host_matched_swa = swa_leaf.allocate_shared(
                sequence->hash_tokens(), {}, sequence->mm_data(), all_hashes);
          }
          if (idx < host_matched_swa->size() &&
              (*host_matched_swa)[idx].is_valid()) {
            target_swa[idx] = std::move((*host_matched_swa)[idx]);
            continue;
          }
        }
        if (store_hit(off)) {
          missing_indices.push_back(idx);
        } else {
          window_ready = false;
          break;
        }
      }
      if (!window_ready) {
        continue;
      }

      if (missing_indices.empty()) {
        PrefixCacheAdapterIdScope adapter_scope(sequence->adapter_id());
        sequence->host_kv_state().replace_composite_blocks(
            BlockType::SWA, std::move(target_swa), swa_end, swa_end);
        swa_leaf.trim_prefetch_blocks(sequence, tokens);
        finish(kv_hit_tokens,
               tokens,
               /*publish=*/true,
               kv_summary.stop_reason,
               /*record_metrics=*/true);
        return;
      }

      const size_t cached_swa =
          sequence->host_kv_state().num_cached_blocks(BlockType::SWA);
      for (size_t idx = 0; idx < existing_swa.size() && idx < target_swa.size();
           ++idx) {
        if (!target_swa[idx].is_valid() && existing_swa[idx].is_valid()) {
          target_swa[idx] = existing_swa[idx];
        }
      }
      sequence->host_kv_state().replace_composite_blocks(
          BlockType::SWA, std::move(target_swa), cached_swa, cached_swa);
      if (!swa_leaf.allocate_for_prefetch(sequence, tokens)) {
        swa_leaf.trim_prefetch_blocks(sequence, base_tokens);
        break;
      }

      const Slice<Block> swa_blocks =
          sequence->host_kv_state().blocks(BlockType::SWA);
      StoragePrefetchRequest phase2_req;
      phase2_req.request_id = request->request_id();
      phase2_req.blocks.reserve(missing_indices.size());
      for (const size_t idx : missing_indices) {
        CHECK_LT(idx, swa_blocks.size());
        CHECK(swa_blocks[idx].is_valid());
        phase2_req.blocks.emplace_back(
            /*src_id=*/-1,
            /*dst_id=*/swa_blocks[idx].id(),
            swa_blocks[idx].get_immutable_hash_value(),
            TransferType::G2H,
            BlockType::SWA);
      }
      const size_t missing_count = missing_indices.size();
      auto phase2_req_ptr =
          std::make_shared<const StoragePrefetchRequest>(std::move(phase2_req));
      auto self = shared_from_this();
      engine->prefetch_from_storage(
          dp_rank,
          phase2_req_ptr,
          [req = request]() { return req->finished() || req->cancelled(); },
          [self = std::move(self), kv_hit_tokens, tokens, missing_count](
              PrefetchSummary p2_summary) mutable {
            CHECK(!p2_summary.unconfirmed_writes)
                << "Phase 2 SWA G2H completion unknown for request "
                << self->request->request_id();
            if (self->request->finished() || self->request->cancelled()) {
              self->finish(/*kv_publish_tokens=*/0,
                           /*final_tokens=*/0,
                           /*publish=*/false,
                           PrefetchStopReason::CANCELLED,
                           /*record_metrics=*/true);
              return;
            }
            PrefixCacheAdapterIdScope adapter_scope(
                self->sequence->adapter_id());
            BlockManager& leaf =
                *self->host_manager->leaf_entries().at(BlockType::SWA).leaf;
            const bool p2_hit =
                contiguous_hit_blocks(p2_summary) == missing_count;
            if (p2_hit) {
              leaf.trim_prefetch_blocks(self->sequence, tokens);
              self->finish(kv_hit_tokens,
                           tokens,
                           /*publish=*/true,
                           self->kv_summary.stop_reason,
                           /*record_metrics=*/true);
              return;
            }
            leaf.trim_prefetch_blocks(self->sequence, self->base_tokens);
            self->finish(kv_hit_tokens,
                         self->base_tokens,
                         /*publish=*/true,
                         p2_summary.stop_reason,
                         /*record_metrics=*/true);
          });
      return;
    }

    finish(kv_hit_tokens,
           base_tokens,
           /*publish=*/true,
           kv_summary.stop_reason,
           /*record_metrics=*/true);
  }

  void run_phase2_or_finalize() {
    CHECK(!kv_summary.unconfirmed_writes)
        << "G2H completion unknown for request " << request->request_id()
        << " at dp_rank=" << dp_rank;
    const bool kv_transfer_ok = kv_dispatched_blocks == 0 ||
                                kv_summary.hits.size() == kv_dispatched_blocks;
    const bool cancelled = request->finished() || request->cancelled();
    if (!kv_transfer_ok || cancelled) {
      finish(/*kv_publish_tokens=*/0,
             /*final_tokens=*/0,
             /*publish=*/false,
             kv_summary.stop_reason,
             /*record_metrics=*/kv_dispatched_blocks > 0);
      return;
    }

    const size_t kv_hit_blocks = contiguous_hit_blocks(kv_summary);
    const size_t kv_hit_tokens =
        kv_hit_blocks == 0
            ? base_tokens
            : std::max(base_tokens,
                       base_kv_tokens + kv_hit_blocks * host_kv_block_size);
    if (kv_hit_blocks == 0) {
      finish(base_tokens,
             base_tokens,
             /*publish=*/true,
             kv_summary.stop_reason,
             /*record_metrics=*/kv_dispatched_blocks > 0);
      return;
    }

    if (has_linear) {
      run_phase2_linear(kv_hit_tokens);
    } else {
      run_phase2_swa(kv_hit_tokens);
    }
  }
};

}  // namespace

size_t PrefetchSession::compute_target_tokens(
    const CompositeBlockManager& host_manager,
    const BlockManagerOptions& options,
    const Sequence& sequence) {
  const size_t align_tokens =
      prefetch_align_size(host_manager.leaf_entries(), options);
  const size_t max_prefix_tokens =
      sequence.tokens().empty() ? 0 : sequence.tokens().size() - 1;
  return (max_prefix_tokens / align_tokens) * align_tokens;
}

void PrefetchSession::start(Engine* engine,
                            CompositeBlockManager* host_manager,
                            const BlockManagerOptions& options,
                            int32_t dp_rank,
                            size_t base_tokens,
                            size_t target_tokens,
                            std::shared_ptr<Request> request,
                            DoneCallback done) {
  CHECK(host_manager != nullptr);
  CHECK(request != nullptr);
  CHECK(done != nullptr);

  Sequence* sequence = request->sequences().front().get();
  CHECK(sequence != nullptr);
  const CompositeBlockManager::LeafMap& host_leaves =
      host_manager->leaf_entries();
  const size_t align_tokens = prefetch_align_size(host_leaves, options);

  const bool has_kv = has_prefix_leaf(host_leaves, BlockType::KV);
  const bool has_linear = has_prefix_leaf(host_leaves, BlockType::LINEAR);
  const bool has_swa = host_leaves.contains(BlockType::SWA);
  CHECK(!(has_linear && has_swa))
      << "Store prefetch for KV+LINEAR+SWA is not supported yet";

  auto finish_without_store = [&](size_t final_tokens) {
    finalize_kv_and_commit(
        sequence, host_manager, final_tokens, final_tokens, /*publish=*/true);
    done(std::move(request));
  };

  if (!has_kv) {
    finish_without_store(base_tokens);
    return;
  }

  // Allocate Host KV destinations first. Auxiliary leaves (LINEAR / SWA) are
  // NOT pre-allocated up front: they are probed in parallel with KV streaming
  // and allocated only for the winning checkpoint / trailing window.
  host_leaves.at(BlockType::KV)
      .leaf->allocate_for_prefetch(sequence, target_tokens);

  FlatKvPrefetchPlan kv_plan = build_flat_kv_prefetch_request(sequence);
  StoragePrefetchRequest kv_request = std::move(kv_plan.request);
  kv_request.request_id = request->request_id();
  if (kv_request.blocks.empty()) {
    finish_without_store(base_tokens);
    return;
  }

  CHECK(engine != nullptr) << "Mooncake prefetch requires an Engine.";
  const size_t host_kv_block_size = kv_plan.host_kv_block_size;
  const size_t base_kv_tokens = kv_plan.base_kv_blocks * host_kv_block_size;

  // Fast single-phase path for pure KV models (no LINEAR, no SWA).
  if (!has_linear && !has_swa) {
    auto storage_request_ptr =
        std::make_shared<const StoragePrefetchRequest>(std::move(kv_request));
    auto finalize = [host_manager,
                     request,
                     sequence,
                     dp_rank,
                     base_tokens,
                     base_kv_tokens,
                     host_kv_block_size,
                     target_tokens,
                     storage_request_ptr,
                     done = std::move(done)](PrefetchSummary summary) mutable {
      CHECK(!summary.unconfirmed_writes)
          << "G2H completion unknown for request " << request->request_id()
          << " at dp_rank=" << dp_rank;
      const bool transfer_ok =
          summary.hits.size() == storage_request_ptr->blocks.size();
      const bool publish =
          transfer_ok && !request->finished() && !request->cancelled();
      const size_t hit_blocks = contiguous_hit_blocks(summary);
      const size_t final_tokens =
          hit_blocks == 0
              ? base_tokens
              : std::max(base_tokens,
                         base_kv_tokens + hit_blocks * host_kv_block_size);
      const size_t fetched_tokens =
          publish ? final_tokens - std::min(final_tokens, base_tokens) : 0;
      request->record_store_prefetch(fetched_tokens, summary.latency_ms);
      record_store_prefetch_master_metrics(sequence->num_prompt_tokens(),
                                           base_tokens,
                                           target_tokens,
                                           fetched_tokens,
                                           summary.latency_ms,
                                           summary.stop_reason);
      if (util::store_prefetch_stats_enabled()) {
        log_prefetch_summary(*request,
                             *sequence,
                             dp_rank,
                             base_tokens,
                             target_tokens,
                             fetched_tokens,
                             summary);
      }
      finalize_kv_and_commit(
          sequence, host_manager, final_tokens, final_tokens, publish);
      done(std::move(request));
    };

    CHECK(storage_request_ptr->valid());
    engine->prefetch_from_storage(
        dp_rank,
        storage_request_ptr,
        [request]() { return request->finished() || request->cancelled(); },
        std::move(finalize));
    return;
  }

  // Parallel two-phase path for KV + LINEAR or KV + SWA.
  const size_t base_aligned = (base_tokens / align_tokens) * align_tokens;
  const size_t kv_blocks = kv_request.blocks.size();
  const size_t kv_max_tokens = base_kv_tokens + kv_blocks * host_kv_block_size;

  std::vector<BlockTransferInfo> probe_blocks;
  std::vector<LinearProbeCandidate> linear_candidates;
  SwaProbePlan swa_plan;

  if (has_linear) {
    BlockManager& linear_leaf = *host_leaves.at(BlockType::LINEAR).leaf;
    const size_t linear_bs = linear_leaf.block_size();
    CHECK_GT(linear_bs, 0u);
    const size_t align_size =
        SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
            align_tokens);
    const LeafBlockHashes owned_hashes =
        compute_leaf_block_hashes(*sequence, linear_leaf);
    const Slice<XXH3Key> linear_hashes = owned_hashes.slice();
    const std::vector<uint8_t> host_hits =
        linear_leaf.probe_prefix_hits(linear_hashes);
    for (size_t tokens = base_aligned + align_tokens; tokens <= kv_max_tokens;
         tokens += align_tokens) {
      if (tokens <= base_tokens || tokens % linear_bs != 0 ||
          tokens % align_size != 0) {
        continue;
      }
      const size_t checkpoint_index = tokens / linear_bs - 1;
      if (checkpoint_index >= linear_hashes.size()) {
        break;
      }
      const XXH3Key hash = linear_hashes[checkpoint_index];
      const bool host_present = checkpoint_index < host_hits.size() &&
                                host_hits[checkpoint_index] != 0;
      const size_t probe_idx = probe_blocks.size();
      probe_blocks.emplace_back(
          /*src_id=*/-1,
          /*dst_id=*/-1,
          hash.data,
          TransferType::G2H,
          BlockType::LINEAR);
      linear_candidates.push_back(LinearProbeCandidate{
          tokens, checkpoint_index, host_present, probe_idx});
    }
    if (linear_candidates.empty()) {
      finish_without_store(base_tokens);
      return;
    }
  } else {
    BlockManager& swa_leaf = *host_leaves.at(BlockType::SWA).leaf;
    swa_plan.swa_block_size = static_cast<size_t>(options.swa_block_size());
    swa_plan.swa_blocks_per_seq =
        static_cast<size_t>(options.swa_blocks_per_seq());
    CHECK_GT(swa_plan.swa_block_size, 0u);
    CHECK_EQ(align_tokens % swa_plan.swa_block_size, 0u);
    const Slice<XXH3Key> swa_hashes =
        sequence->block_hashes(static_cast<uint32_t>(swa_plan.swa_block_size),
                               swa_leaf.options().num_lookahead_tokens());
    const size_t first_swa_end =
        (base_aligned + align_tokens) / swa_plan.swa_block_size;
    swa_plan.min_idx =
        first_swa_end -
        swa_tail_blocks(first_swa_end, swa_plan.swa_blocks_per_seq);
    const size_t max_aligned = (kv_max_tokens / align_tokens) * align_tokens;
    const size_t max_idx =
        std::min(max_aligned / swa_plan.swa_block_size, swa_hashes.size());
    if (max_idx <= swa_plan.min_idx) {
      finish_without_store(base_tokens);
      return;
    }
    const Slice<Block> existing_swa =
        sequence->host_kv_state().blocks(BlockType::SWA);
    const std::vector<uint8_t> host_hits =
        swa_leaf.probe_prefix_hits(swa_hashes);
    const size_t count = max_idx - swa_plan.min_idx;
    swa_plan.host_present.reserve(count);
    probe_blocks.reserve(count);
    for (size_t idx = swa_plan.min_idx; idx < max_idx; ++idx) {
      const bool in_state =
          idx < existing_swa.size() && existing_swa[idx].is_valid();
      const bool in_cache =
          !in_state && idx < host_hits.size() && host_hits[idx] != 0;
      swa_plan.host_present.push_back((in_state || in_cache) ? 1 : 0);
      probe_blocks.emplace_back(
          /*src_id=*/-1,
          /*dst_id=*/-1,
          swa_hashes[idx].data,
          TransferType::G2H,
          BlockType::SWA);
    }
  }

  auto session = std::make_shared<ParallelAuxSession>();
  session->engine = engine;
  session->host_manager = host_manager;
  session->request = request;
  session->sequence = sequence;
  session->dp_rank = dp_rank;
  session->base_tokens = base_tokens;
  session->base_aligned = base_aligned;
  session->base_kv_tokens = base_kv_tokens;
  session->host_kv_block_size = host_kv_block_size;
  session->target_tokens = target_tokens;
  session->align_tokens = align_tokens;
  session->probe_block_count = probe_blocks.size();
  session->has_linear = has_linear;
  session->max_useful_blocks = std::make_shared<std::atomic<size_t>>(kv_blocks);
  session->linear_candidates = std::move(linear_candidates);
  session->swa_plan = std::move(swa_plan);
  session->done = std::move(done);

  kv_request.max_useful_blocks = session->max_useful_blocks;

  // Launch auxiliary ProbeStorage first so it hits the wire immediately in
  // parallel with KV streaming.
  engine->probe_from_storage(dp_rank, probe_blocks)
      .via(&folly::InlineExecutor::instance())
      .thenTry([session](folly::Try<std::vector<uint8_t>> result) {
        if (result.hasValue()) {
          session->on_probe_done(/*ok=*/true, std::move(result.value()));
        } else {
          session->on_probe_done(
              /*ok=*/false,
              {},
              result.hasException() ? result.exception().what().toStdString()
                                    : "unknown probe error");
        }
      });

  // If the probe resolved synchronously (e.g. in unit tests) before KV
  // dispatch, we can immediately trim or skip the KV request up front.
  bool probe_already_done = false;
  size_t capped_blocks = kv_blocks;
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    probe_already_done = session->probe_done;
    capped_blocks = session->max_useful_blocks->load(std::memory_order_acquire);
  }
  if (probe_already_done && capped_blocks == 0) {
    session->kv_dispatched_blocks = 0;
    session->on_kv_done(PrefetchSummary{});
    return;
  }
  if (probe_already_done && capped_blocks < kv_request.blocks.size()) {
    kv_request.blocks.erase(
        kv_request.blocks.begin() + static_cast<std::ptrdiff_t>(capped_blocks),
        kv_request.blocks.end());
  }

  session->kv_dispatched_blocks = kv_request.blocks.size();
  auto kv_request_ptr =
      std::make_shared<const StoragePrefetchRequest>(std::move(kv_request));
  CHECK(kv_request_ptr->valid());
  engine->prefetch_from_storage(
      dp_rank,
      kv_request_ptr,
      [request]() { return request->finished() || request->cancelled(); },
      [session](PrefetchSummary summary) {
        session->on_kv_done(std::move(summary));
      });
}

}  // namespace xllm
