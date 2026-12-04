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

#include "block_manager_pool.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <string_view>
#include <unordered_map>

#include "block_manager_impl.h"
#include "common/global_flags.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/config/kv_cache_config.h"
#include "framework/model/model_input_params.h"
#include "framework/prefix_cache/prefix_cache_journal.h"
#include "linear_state_block_manager.h"
#include "util/utils.h"

namespace xllm {

BlockManagerPool::BlockManagerPool(Options options)
    : options_(std::move(options)) {
  const int32_t dp_size = options_.dp_size();
  CHECK(dp_size > 0) << "dp_size must be greater than 0";
  block_managers_.reserve(dp_size);
  BlockManager::Options block_options;
  block_options.num_blocks(options_.num_blocks())
      .block_size(options_.block_size())
      .swa_block_size(options_.swa_block_size())
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .enable_host_offload(options_.enable_host_offload())
      .sliding_window_size(options_.sliding_window_size())
      .swa_blocks_per_seq(options_.swa_blocks_per_seq())
      .swa_num_blocks(options_.swa_num_blocks())
      .max_tokens_per_batch(options_.max_tokens_per_batch())
      .manager_types(options_.manager_types())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .num_lookahead_tokens(options_.num_lookahead_tokens())
      .num_layers(options_.num_layers())
      .slot_size(options_.slot_size())
      .model_id(options_.model_id())
      .enable_linear_state(options_.enable_linear_state())
      .linear_state_num_slots(options_.linear_state_num_slots())
      .enable_schedule_overlap(options_.enable_schedule_overlap())
      .num_speculative_tokens(options_.num_speculative_tokens())
      .instance_is_decode(options_.instance_is_decode());

  for (int32_t i = 0; i < dp_size; ++i) {
    auto leaves = build_composite_leaves(block_options, /*dp_rank=*/i);
    if (options_.num_embedding_blocks() > 0 &&
        options_.num_speculative_tokens() > 0) {
      // EMBEDDING uses the same wrapper as the other leaves when sequence-level
      // entry points run off the scheduler thread.
      std::unique_ptr<BlockManager> embedding_leaf =
          std::make_unique<EmbeddingBlockManager>(
              /*num_blocks=*/options_.num_embedding_blocks(),
              /*resource_name=*/"embedding block",
              /*exhaustion_message=*/"No more embedding-block ids available");
      if (options_.enable_disagg_pd() || options_.enable_kvcache_store() ||
          options_.enable_host_offload()) {
        embedding_leaf = std::make_unique<ConcurrentBlockManagerImpl>(
            std::move(embedding_leaf));
      }
      leaves.emplace(
          BlockType::EMBEDDING,
          CompositeBlockManager::LeafEntry{std::move(embedding_leaf),
                                           /*participates_in_admission=*/false,
                                           /*supports_prefix_cache=*/false});
    }
    auto manager = std::make_unique<CompositeBlockManager>(std::move(leaves),
                                                           block_options);
    log_block_counts(*manager, i, /*dp_count=*/1, "hbm");
    add_pool_metrics(*manager, i, "device");
    block_managers_.emplace_back(std::move(manager));
  }
  swap_block_transfer_infos_.clear();
  swap_block_transfer_infos_.resize(block_managers_.size());
}

int32_t BlockManagerPool::get_manager_with_max_available_blocks() const {
  if (block_managers_.empty()) {
    return 0;
  }

  // Prefix-cache entries consume physical free blocks but remain evictable.
  // Rank by effective headroom instead of the raw free-list size so a DP group
  // with an idle, full prefix cache is not mistaken for a busy group.
  size_t max_available = 0;
  std::vector<size_t> candidate_indices;
  candidate_indices.reserve(block_managers_.size());
  for (size_t i = 0; i < block_managers_.size(); ++i) {
    const size_t available_blocks = block_managers_[i]->num_available_blocks();
    CHECK_LE(available_blocks, block_managers_[i]->num_total_blocks());
    if (candidate_indices.empty() || available_blocks > max_available) {
      max_available = available_blocks;
      candidate_indices.clear();
      candidate_indices.emplace_back(i);
    } else if (available_blocks == max_available) {
      candidate_indices.emplace_back(i);
    }
  }

  CHECK(!candidate_indices.empty());
  if (candidate_indices.size() == 1) {
    return static_cast<int32_t>(candidate_indices.front());
  }
  // A fixed first-match tie break concentrates requests on DP 0 when every
  // group's physical pool is full. Rotate equal candidates to spread admission.
  const size_t candidate_offset =
      dp_selection_cursor_.fetch_add(1, std::memory_order_relaxed) %
      candidate_indices.size();
  return static_cast<int32_t>(candidate_indices[candidate_offset]);
}

int32_t BlockManagerPool::select_dp_rank() const {
  return get_manager_with_max_available_blocks();
}

int32_t BlockManagerPool::get_dp_rank(Sequence* sequence) const {
  int32_t dp_rank;
  if (sequence->dp_rank() >= 0) {
    dp_rank = sequence->dp_rank();
  } else {
    dp_rank = get_manager_with_max_available_blocks();
    sequence->set_dp_rank(dp_rank);
  }
  return dp_rank;
}

void BlockManagerPool::deallocate(Request* request) {
  DCHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    deallocate(sequence.get());
  }
}

void BlockManagerPool::deallocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    deallocate(sequence);
  }
}

void BlockManagerPool::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  // The composite fans deallocate (with final cache) out across all leaves,
  // including the EMBEDDING, LINEAR and KV leaves.
  block_managers_[dp_rank]->deallocate_for_sequence(sequence);
  sequence->reset();
}

std::vector<std::vector<BlockTransferInfo>>*
BlockManagerPool::get_swap_block_transfer_infos() {
  return &swap_block_transfer_infos_;
}

bool BlockManagerPool::allocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  return allocate(sequence, sequence->num_tokens());
}

bool BlockManagerPool::allocate(std::vector<Sequence*>& sequences) {
  for (auto* sequence : sequences) {
    DCHECK(sequence != nullptr);
    if (!allocate(sequence, sequence->num_tokens())) {
      // should we guarantee the atomicity of the allocation? all or nothing?
      return false;
    }
  }
  return true;
}

bool BlockManagerPool::allocate(Sequence* sequence, size_t num_tokens) {
  AUTO_COUNTER(allocate_blocks_latency_seconds);
  DCHECK(sequence != nullptr);
  int32_t dp_rank = get_dp_rank(sequence);
  // A window-only sequence already owns cache even without KV.
  // Failed growth must preserve those blocks rather than reset the sequence.
  const bool started_empty = !sequence->has_any_blocks();

  // The leaves (KV / SWA / EMBEDDING / LINEAR) apply their own
  // strategy; the pool only orchestrates prefix-share-then-beam-then-grow,
  // which beam (KV copy-on-write) must sit between.
  auto* composite = block_managers_[dp_rank].get();
  if (started_empty) {
    composite->allocate_shared_for_sequence(sequence);
  }
  // Beam swap decision uses the KV block count after the shared attach.
  const bool kv_already_satisfied =
      num_tokens <= sequence->kv_state().current_max_tokens_capacity();
  if (!process_beam_search(sequence, /*need_swap*/ kv_already_satisfied)) {
    return false;
  }
  // Always run the composite growth pass: even when KV is already satisfied, a
  // sequence (e.g. a fork/clone of a beam parent) may still be missing its
  // per-sequence EMBEDDING / LINEAR block. The composite skips no-op leaves
  // internally.
  if (!composite->allocate_sequence(sequence, num_tokens)) {
    if (started_empty) {
      composite->deallocate_for_sequence(sequence);
      sequence->reset();
    }
    return false;
  }
  return true;
}

std::vector<Block> BlockManagerPool::allocate(size_t num_tokens,
                                              int32_t& dp_rank) {
  dp_rank = get_manager_with_max_available_blocks();
  const size_t block_size = options_.block_size();
  const size_t num_blocks_needed = (num_tokens + block_size - 1) / block_size;
  // This flat-KV-only helper seeds or evicts the prefix cache via the KV leaf.
  return block_managers_[dp_rank]->allocate_blocks(BlockType::KV,
                                                   num_blocks_needed);
}

bool BlockManagerPool::try_allocate(Sequence* sequence) {
  int32_t dp_rank = get_dp_rank(sequence);

  // Composite path: prefix-share + grow via the leaves, then advance the token
  // counter (try_allocate admits the full prompt up front).
  auto* composite = block_managers_[dp_rank].get();
  composite->allocate_shared_for_sequence(sequence);
  if (!composite->allocate_sequence(sequence, sequence->num_tokens())) {
    composite->deallocate_for_sequence(sequence);
    sequence->reset();
    return false;
  }
  // add_shared_blocks (called inside allocate_shared_for_sequence) may have
  // already advanced kv_cache_tokens_num_ to num_shared_tokens on a prefix hit.
  // Only increment the remaining delta so the total reaches tokens().size().
  const size_t already_counted = sequence->kv_state().kv_cache_tokens_num();
  const size_t total_tokens = sequence->tokens().size();
  if (total_tokens > already_counted) {
    sequence->kv_state().incr_kv_cache_tokens_num(total_tokens -
                                                  already_counted);
  }
  return true;
}

bool BlockManagerPool::process_beam_search(Sequence* sequence, bool need_swap) {
  if (!sequence->check_beam_search()) {
    return true;
  }

  auto src_blocks = sequence->kv_state().src_blocks();
  if (src_blocks.size() == 0) {
    return true;
  }

  // when sequence need to swap the last block and no new block appended,
  // allocate a new block for this sequence
  if (need_swap && sequence->kv_state().need_swap()) {
    int32_t dp_rank = get_dp_rank(sequence);
    // Beam copy-on-write needs exactly one KV block; route through the
    // composite's typed allocation so it reaches the (possibly concurrency-
    // wrapped) KV leaf.
    std::vector<Block> new_blocks =
        block_managers_[dp_rank]->allocate_blocks(BlockType::KV, 1);
    if (new_blocks.size() == 0) {
      return false;
    }
    swap_block_transfer_infos_[dp_rank].emplace_back(src_blocks.back().id(),
                                                     new_blocks[0].id());
    sequence->kv_state().process_beam_search(new_blocks[0]);
  } else {
    sequence->kv_state().process_beam_search(std::nullopt);
  }
  return true;
}

size_t BlockManagerPool::prefix_hit_tokens(const Sequence& sequence,
                                           int32_t rank) const {
  if (!options_.enable_prefix_cache() || rank < 0 ||
      static_cast<size_t>(rank) >= block_managers_.size()) {
    return 0;
  }
  return block_managers_[rank]->prefix_hit_tokens(sequence);
}

std::vector<size_t> BlockManagerPool::prefix_hit_tokens_per_dp(
    const Sequence& sequence,
    const std::vector<size_t>& ranks) const {
  CompositeBlockManager::PrefixHashCache hashes;
  std::vector<size_t> hits;
  hits.reserve(ranks.size());
  for (size_t rank : ranks) {
    if (!options_.enable_prefix_cache() || rank >= block_managers_.size()) {
      hits.emplace_back(0);
      continue;
    }
    hits.emplace_back(
        block_managers_[rank]->prefix_hit_tokens(sequence, hashes));
  }
  return hits;
}

void BlockManagerPool::allocate_shared(Sequence* sequence) {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  if ((composite->leaf_combination() ==
           CompositeBlockManager::LeafCombination::SWA_KV ||
       composite->leaf_combination() ==
           CompositeBlockManager::LeafCombination::FLAT_KV_LINEAR) &&
      sequence->kv_state().prefix_cache_matched()) {
    return;
  }
  composite->allocate_shared_for_sequence(sequence);
}

void BlockManagerPool::cache(Sequence* sequence) {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  block_managers_[dp_rank]->cache_for_sequence(sequence);
}

void BlockManagerPool::cache(Sequence* sequence, size_t num_tokens) {
  CHECK(sequence != nullptr);
  if (!options_.enable_prefix_cache()) {
    return;
  }
  int32_t dp_rank = get_dp_rank(sequence);
  // Fan out the in-batch publish to the prefix leaf (KV); the composite no-ops
  // for shapes without a prefix-capable KV leaf (DSV4).
  block_managers_[dp_rank]->cache_for_sequence(sequence, num_tokens);
}

float BlockManagerPool::get_gpu_cache_usage_perc() const {
  // Preserve the legacy routing value: each DP has equal weight regardless of
  // its admission-cache capacity. Per-DP monitoring uses separate metrics.
  return static_cast<float>(util::sum(kv_cache_utilization_per_dp()) /
                            block_managers_.size());
}

uint32_t BlockManagerPool::num_blocks() const { return options_.num_blocks(); }

int32_t BlockManagerPool::block_size() const { return options_.block_size(); }

void BlockManagerPool::reset_prefix_cache() {
  if (!options_.enable_prefix_cache()) {
    return;
  }
  for (auto& block_manager : block_managers_) {
    block_manager->reset_prefix_cache();
  }
  PrefixCacheJournal::instance()->publish_cleared();
}

std::vector<size_t> BlockManagerPool::num_blocks_in_prefix_cache() const {
  std::vector<size_t> num_blocks_in_prefix_cache(block_managers_.size());
  if (!options_.enable_prefix_cache()) {
    return num_blocks_in_prefix_cache;
  }
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_blocks_in_prefix_cache[dp_rank] =
        block_managers_[dp_rank]->num_blocks_in_prefix_cache();
  }
  return num_blocks_in_prefix_cache;
}

std::vector<size_t> BlockManagerPool::num_free_blocks() const {
  std::vector<size_t> num_free_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_free_blocks[dp_rank] = block_managers_[dp_rank]->num_free_blocks();
  }
  return num_free_blocks;
}

std::vector<size_t> BlockManagerPool::num_available_blocks() const {
  std::vector<size_t> available(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    available[dp_rank] = block_managers_[dp_rank]->num_available_blocks();
  }
  return available;
}

std::vector<size_t> BlockManagerPool::num_total_blocks() const {
  std::vector<size_t> total(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    total[dp_rank] = block_managers_[dp_rank]->num_total_blocks();
  }
  return total;
}

std::vector<size_t> BlockManagerPool::num_used_blocks() const {
  std::vector<size_t> num_used_blocks(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    num_used_blocks[dp_rank] = block_managers_[dp_rank]->num_used_blocks();
  }
  return num_used_blocks;
}

double BlockManagerPool::kv_cache_utilization() const {
  if (block_managers_.empty()) {
    return 0.0;
  }
  double min_utilization = block_managers_.front()->kv_cache_utilization();
  for (size_t i = 1; i < block_managers_.size(); ++i) {
    min_utilization =
        std::min(min_utilization, block_managers_[i]->kv_cache_utilization());
  }
  return min_utilization;
}

std::vector<double> BlockManagerPool::kv_cache_utilization_per_dp() const {
  std::vector<double> utilization(block_managers_.size());
  for (size_t dp_rank = 0; dp_rank < block_managers_.size(); ++dp_rank) {
    utilization[dp_rank] = block_managers_[dp_rank]->kv_cache_utilization();
  }
  return utilization;
}

std::vector<std::unordered_map<BlockType, double>>
BlockManagerPool::block_utilization_by_type_per_dp() const {
  std::vector<std::unordered_map<BlockType, double>> utilization;
  utilization.reserve(block_managers_.size());
  for (const auto& manager : block_managers_) {
    utilization.emplace_back(manager->block_utilization_by_type());
  }
  return utilization;
}

BlockManagerPool::~BlockManagerPool() {
  for (const auto& metric : kv_cache_pool_metrics_) {
    set_multi_gauge_value(
        MULTI_GAUGE_kv_cache_pool_occupied_resources, metric.labels_, 0.0);
  }
}

void BlockManagerPool::log_block_counts(const CompositeBlockManager& manager,
                                        int32_t dp_rank,
                                        int32_t dp_count,
                                        const char* tier) const {
  for (const auto& [type, entry] : manager.leaf_entries()) {
    const BlockManager& leaf = *entry.leaf;
    LOG(INFO) << "[KVCacheInit] component=scheduler tier=" << tier
              << " event=blocks model_id=" << options_.model_id()
              << " model_role="
              << (options_.is_draft_engine() ? "draft" : "target")
              << " dp_rank=" << dp_rank << " dp_count=" << dp_count
              << " block_type=" << block_type_label(type)
              << " num_blocks=" << leaf.options().num_blocks()
              << " usable_blocks=" << leaf.num_total_blocks()
              << " block_size=" << leaf.block_size();
  }
}

void BlockManagerPool::add_pool_metrics(const CompositeBlockManager& manager,
                                        int32_t dp_rank,
                                        const char* memory_type) {
  // Only the target engine's allocation pool reports occupancy.
  if (options_.is_draft_engine() || options_.model_id().empty()) {
    return;
  }
  std::string model_id;
  bvar::to_underscored_name(&model_id, options_.model_id());
  kv_cache_pool_metrics_.reserve(kv_cache_pool_metrics_.size() +
                                 manager.leaf_entries().size());
  for (const auto& [type, entry] : manager.leaf_entries()) {
    if (type == BlockType::EMBEDDING) {
      continue;
    }
    kv_cache_pool_metrics_.emplace_back(
        PoolMetric{entry.leaf.get(),
                   {model_id,
                    std::to_string(options_.server_idx()),
                    std::to_string(dp_rank),
                    block_type_label(type),
                    memory_type}});
  }
}

void BlockManagerPool::report_pool_occupancy() const {
  for (const auto& metric : kv_cache_pool_metrics_) {
    // Physically occupied resources include evictable prefix-cache residents.
    const BlockManager& manager = *metric.manager_;
    const size_t occupied =
        manager.num_total_blocks() - manager.num_free_blocks();
    set_multi_gauge_value(MULTI_GAUGE_kv_cache_pool_occupied_resources,
                          metric.labels_,
                          static_cast<double>(occupied));
  }
}

}  // namespace xllm
