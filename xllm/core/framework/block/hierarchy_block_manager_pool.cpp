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

#include "hierarchy_block_manager_pool.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <unordered_set>

#include "block_manager_impl.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/block/block_utils.h"
#include "core/framework/block/offload_session.h"
#include "core/framework/block/prefetch_session.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/util/utils.h"
#include "linear_state_block_manager.h"
#include "sliding_window_block_manager.h"

namespace xllm {

namespace {

void clear_host_blocks(KVCacheState& host_state,
                       const std::unordered_set<const Block*>& kept) {
  for (const auto& [type, blocks] : host_state.blocks()) {
    if (blocks.empty()) {
      continue;
    }
    for (Block& block : *host_state.mutable_blocks(type)) {
      if (block.is_valid() && kept.find(&block) == kept.end()) {
        block = Block{};
      }
    }
  }
}

// Wrap a leaf in the concurrency adapter when the D2H offload callback frees
// blocks off-thread. Host-offload leaves always need this wrap.
std::unique_ptr<BlockManager> wrap_for_offload(
    std::unique_ptr<BlockManagerImpl> l,
    bool need_concurrent) {
  if (need_concurrent) {
    return std::make_unique<ConcurrentBlockManagerImpl>(std::move(l));
  }
  return l;
}

struct OffloadSource {
  const Block* block;
  XXH3Key hash;
  size_t checkpoint_row = 0;
  int32_t token_stripe = -1;
};

bool enqueue_offload_pairs(
    CompositeBlockManager& host_manager,
    HierarchyBlockManagerPool::OffloadBlockPairQueue& queue,
    BlockType type,
    Slice<OffloadSource> sources) {
  if (sources.empty()) {
    return true;
  }
  std::vector<Block> destinations =
      host_manager.allocate_blocks(type, sources.size());
  if (destinations.size() != sources.size()) {
    return false;
  }
  std::vector<std::shared_ptr<OffloadBlockPair>> pairs;
  pairs.reserve(sources.size());
  for (size_t index = 0; index < sources.size(); ++index) {
    const OffloadSource& source = sources[index];
    Block& dst = destinations[index];
    dst.set_hash_value(source.hash.data);
    pairs.emplace_back(std::make_shared<OffloadBlockPair>(
        OffloadBlockPair{*source.block,
                         std::move(dst),
                         type,
                         source.checkpoint_row,
                         source.token_stripe}));
  }
  return queue.enqueue_bulk(pairs.begin(), pairs.size());
}

struct KvOffloadPlan {
  std::vector<OffloadSource> sources;
  size_t kv_end = 0;
};

KvOffloadPlan kv_offload_sources(Sequence& sequence,
                                 const BlockManager& leaf,
                                 Slice<Block> blocks,
                                 size_t kv_begin,
                                 size_t kv_limit,
                                 size_t kv_split) {
  CHECK_GT(kv_split, 0u);
  const uint32_t stride = static_cast<uint32_t>(leaf.block_size());
  const Slice<XXH3Key> hashes =
      sequence.block_hashes(stride, leaf.options().num_lookahead_tokens());
  const size_t max_hbm_blocks = hashes.size() / kv_split;
  const size_t kv_end = std::min(kv_limit, max_hbm_blocks);
  if (kv_end <= kv_begin || kv_end > blocks.size()) {
    return {};
  }
  const bool probe_existing =
      kv_split > 1 && leaf.options().enable_prefix_cache();
  const size_t hash_range_begin = kv_begin * kv_split;
  const size_t hash_range_end = kv_end * kv_split;
  const std::vector<uint8_t> existing_hits =
      probe_existing ? leaf.probe_prefix_hits(
                           hashes.slice(hash_range_begin, hash_range_end))
                     : std::vector<uint8_t>{};
  KvOffloadPlan plan;
  plan.kv_end = kv_end;
  plan.sources.reserve(hash_range_end - hash_range_begin);
  for (size_t index = kv_begin; index < kv_end; ++index) {
    if (!blocks[index].is_valid()) {
      return {};
    }
    for (size_t stripe = 0; stripe < kv_split; ++stripe) {
      const size_t hash_index = index * kv_split + stripe;
      const size_t hit_offset = hash_index - hash_range_begin;
      if (hit_offset < existing_hits.size() && existing_hits[hit_offset] != 0) {
        continue;
      }
      plan.sources.emplace_back(
          OffloadSource{&blocks[index],
                        hashes[hash_index],
                        /*checkpoint_row=*/0,
                        kv_split > 1 ? static_cast<int32_t>(stripe) : -1});
    }
  }
  return plan;
}

std::vector<OffloadSource> swa_offload_sources(Sequence& sequence,
                                               const BlockManager& leaf,
                                               size_t swa_blocks_per_seq,
                                               Slice<Block> blocks,
                                               size_t checkpoint_tokens) {
  const uint32_t stride = static_cast<uint32_t>(leaf.block_size());
  CHECK_GT(stride, 0u);
  CHECK_EQ(checkpoint_tokens % stride, 0u);
  const Slice<XXH3Key> hashes =
      sequence.block_hashes(stride, leaf.options().num_lookahead_tokens());
  const size_t end = checkpoint_tokens / stride;
  const size_t tail = swa_tail_blocks(end, swa_blocks_per_seq);
  if (end > std::min(blocks.size(), hashes.size())) {
    return {};
  }
  std::vector<OffloadSource> sources;
  sources.reserve(tail);
  for (size_t page = end - tail; page < end; ++page) {
    if (!blocks[page].is_valid()) {
      return {};
    }
    sources.emplace_back(OffloadSource{&blocks[page], hashes[page]});
  }
  return sources;
}

std::vector<OffloadSource> linear_offload_sources(Sequence& sequence,
                                                  const BlockManager& leaf,
                                                  Slice<Block> blocks,
                                                  size_t checkpoint_index,
                                                  bool is_decode,
                                                  size_t checkpoint_size,
                                                  bool schedule_overlap) {
  if (!is_decode && !sequence.is_prefill_stage() &&
      sequence.num_committed_generated_tokens() != 1) {
    return {};
  }
  const bool use_front = is_decode && schedule_overlap;
  if (use_front && blocks.size() != 2) {
    return {};
  }
  const Block& src = use_front ? blocks.front() : blocks.back();
  const std::optional<size_t> row =
      is_decode ? last_decode_step_checkpoint_row(sequence, checkpoint_size)
                : std::optional<size_t>{0};
  if (!src.is_valid() || !row.has_value()) {
    return {};
  }
  const LeafBlockHashes owned_hashes =
      compute_leaf_block_hashes(sequence, leaf);
  const Slice<XXH3Key> hashes = owned_hashes.slice();
  if (checkpoint_index >= hashes.size() ||
      !leaf.probe_prefix_hits(
               hashes.slice(checkpoint_index, checkpoint_index + 1))
           .empty()) {
    return {};
  }
  return {{&src, hashes[checkpoint_index], *row, /*token_stripe=*/-1}};
}

}  // namespace

HierarchyBlockManagerPool::HierarchyBlockManagerPool(
    BlockManagerPool::Options options,
    Engine* engine)
    : BlockManagerPool(std::move(options)), engine_(engine) {
  const int32_t dp_size = options_.dp_size();
  auto& host_owner_by_dp = options_.host_owner_by_dp();
  const auto& host_counts_by_owner = options_.host_counts_by_owner();
  if (host_owner_by_dp.empty()) {
    host_owner_by_dp.resize(dp_size);
    std::iota(host_owner_by_dp.begin(), host_owner_by_dp.end(), 0);
  }
  CHECK_EQ(host_owner_by_dp.size(), dp_size);
  CHECK(host_counts_by_owner.empty() ||
        host_counts_by_owner.size() == host_owner_by_dp.size());
  std::vector<int32_t> dp_count_by_owner(dp_size, 0);
  for (int32_t dp_rank = 0; dp_rank < dp_size; ++dp_rank) {
    const int32_t owner = host_owner_by_dp[dp_rank];
    CHECK_GE(owner, 0);
    CHECK_LE(owner, dp_rank);
    CHECK_EQ(host_owner_by_dp[owner], owner);
    ++dp_count_by_owner[owner];
  }
  host_block_managers_.reserve(dp_size);

  for (int32_t i = 0; i < dp_size; ++i) {
    const int32_t owner = host_owner_by_dp[i];
    if (i != owner) {
      host_block_managers_.emplace_back(host_block_managers_.at(owner));
      continue;
    }
    CompositeBlockManager::LeafMap per_type;
    const auto* composite = block_managers_[i].get();
    if (options_.enable_prefix_cache() && !composite->prefix_cache_enabled()) {
      std::ostringstream leaf_summary;
      for (const auto& [type, entry] : composite->leaf_entries()) {
        leaf_summary << static_cast<int32_t>(type)
                     << ":prefix=" << entry.supports_prefix_cache << ",";
      }
      LOG(FATAL) << "Unsupported prefix-cache leaf layout: instance_is_decode="
                 << options_.instance_is_decode() << ", leaves=["
                 << leaf_summary.str() << "]";
    }
    const CompositeBlockManager::LeafMap& device_leaves =
        composite->leaf_entries();
    auto host_capacities = host_counts_by_owner.empty()
                               ? options_.host_num_blocks_by_type()
                               : host_counts_by_owner[owner];
    if (host_capacities.empty() && options_.host_num_blocks() > 0) {
      host_capacities.emplace(BlockType::KV, options_.host_num_blocks());
    }
    const bool has_state_checkpoint =
        !device_leaves.contains(BlockType::LINEAR) ||
        host_capacities.contains(BlockType::LINEAR);
    const int32_t local_dp_count =
        host_counts_by_owner.empty() ? dp_count_by_owner[owner] : 1;
    for (const auto& [type, blocks_per_dp] : host_capacities) {
      const uint64_t capacity =
          static_cast<uint64_t>(blocks_per_dp) * local_dp_count;
      CHECK_LE(capacity, std::numeric_limits<int32_t>::max());
      const uint32_t num_blocks = static_cast<uint32_t>(capacity);
      const auto device_leaf_it = device_leaves.find(type);
      if (device_leaf_it == device_leaves.end() || num_blocks == 0) {
        continue;
      }
      const BlockManagerOptions host_options =
          make_host_leaf_options(device_leaf_it->second.leaf->options(),
                                 composite->options(),
                                 type,
                                 num_blocks,
                                 has_state_checkpoint);
      const bool need_concurrent = options_.needs_concurrent_leaves();
      std::unique_ptr<BlockManagerImpl> leaf_impl;
      if (type == BlockType::SWA) {
        leaf_impl = std::make_unique<SlidingWindowBlockManager>(host_options);
      } else if (type == BlockType::LINEAR) {
        leaf_impl = std::make_unique<LinearStateBlockManager>(host_options);
      } else {
        leaf_impl = std::make_unique<BlockManagerImpl>(host_options);
      }
      std::unique_ptr<BlockManager> leaf =
          wrap_for_offload(std::move(leaf_impl), need_concurrent);
      per_type.emplace(
          type,
          CompositeBlockManager::LeafEntry{
              std::move(leaf),
              /*participates_in_admission=*/false,
              /*supports_prefix_cache=*/host_options.enable_prefix_cache()});
    }
    if (per_type.empty()) {
      host_block_managers_.emplace_back(nullptr);
    } else {
      auto manager = std::make_shared<CompositeBlockManager>(
          std::move(per_type), composite->options());
      log_block_counts(*manager, owner, dp_count_by_owner[owner], "host");
      add_pool_metrics(*manager, i, "host");
      host_block_managers_.emplace_back(std::move(manager));
    }
  }
  load_block_transfer_infos_.resize(host_block_managers_.size());
  offload_block_pair_queues_.resize(dp_size);
}

void HierarchyBlockManagerPool::reset_prefix_cache() {
  BlockManagerPool::reset_prefix_cache();
  if (!options_.enable_prefix_cache()) {
    return;
  }
  for (size_t dp_rank = 0; dp_rank < host_block_managers_.size(); ++dp_rank) {
    if (static_cast<size_t>(options_.host_owner_by_dp()[dp_rank]) != dp_rank) {
      continue;
    }
    const auto& host_manager = host_block_managers_[dp_rank];
    if (host_manager != nullptr) {
      host_manager->reset_prefix_cache();
    }
  }
}

void HierarchyBlockManagerPool::deallocate(Sequence* sequence) {
  DCHECK(sequence != nullptr);
  int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  composite->cache_full_blocks_for_sequence(sequence);

  collect_offload_pairs(sequence);

  // Release device blocks via the composite (includes prefix cache flush).
  composite->deallocate_for_sequence(sequence);
  sequence->reset();
}

void HierarchyBlockManagerPool::collect_offload_pairs(Sequence* sequence) {
  const int32_t dp_rank = sequence->dp_rank();
  auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);

  const KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  const auto& leaves = host_manager->leaf_entries();
  const auto kv = leaves.find(BlockType::KV);
  CHECK(kv != leaves.end()) << "Host offload requires a KV leaf";
  const BlockManager& kv_leaf = *kv->second.leaf;
  const KvSplitGeometry geom =
      resolve_kv_split_geometry(options_, kv_leaf.block_size());
  const size_t kv_block_size = geom.unit_size;
  const size_t kv_split = geom.kv_split;
  const size_t cached_tokens = hbm_state.kv_cache_tokens_num();
  const size_t host_cached_tokens = host_state.kv_cache_tokens_num();
  const size_t kv_begin = host_cached_tokens / kv_block_size;
  const size_t kv_limit = cached_tokens / kv_block_size;
  if (cached_tokens <= hbm_state.shared_tokens_num() || kv_limit <= kv_begin) {
    return;
  }
  const KvOffloadPlan kv_plan =
      kv_offload_sources(*sequence,
                         kv_leaf,
                         hbm_state.blocks(BlockType::KV),
                         kv_begin,
                         kv_limit,
                         kv_split);
  if (kv_plan.kv_end <= kv_begin) {
    return;
  }
  for (const auto& [host_type, blocks] : host_state.blocks()) {
    std::vector<Block>& slots = *host_state.mutable_blocks(host_type);
    std::fill(slots.begin(), slots.end(), Block{});
  }
  auto& queue = offload_block_pair_queues_[dp_rank];
  if (!enqueue_offload_pairs(
          *host_manager, queue, BlockType::KV, kv_plan.sources)) {
    return;
  }
  const size_t offloaded_tokens = kv_plan.kv_end * kv_block_size;
  host_state.set_kv_cache_tokens_num(offloaded_tokens);

  // SWA and LINEAR checkpoints follow the prompt tail or the decode chunk.
  const bool is_decode = !sequence->is_prefill_stage() &&
                         (options_.instance_is_decode() ||
                          cached_tokens != sequence->num_prompt_tokens());
  const int32_t chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const size_t checkpoint_size = is_decode && chunk_size > 0
                                     ? static_cast<size_t>(chunk_size)
                                     : kv_block_size;
  const size_t tail_align =
      SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
          kv_block_size);
  const size_t checkpoint_tokens =
      is_decode ? offloaded_tokens / checkpoint_size * checkpoint_size
                : sequence->num_prompt_tokens() / tail_align * tail_align;

  if (checkpoint_tokens <= host_cached_tokens ||
      checkpoint_tokens > offloaded_tokens ||
      checkpoint_tokens % kv_block_size != 0) {
    return;
  }

  const Slice<Block> swa_blocks = hbm_state.blocks(BlockType::SWA);
  if (const auto swa = leaves.find(BlockType::SWA);
      swa != leaves.end() && !swa_blocks.empty()) {
    const auto swa_sources = swa_offload_sources(*sequence,
                                                 *swa->second.leaf,
                                                 options_.swa_blocks_per_seq(),
                                                 swa_blocks,
                                                 checkpoint_tokens);
    enqueue_offload_pairs(*host_manager, queue, BlockType::SWA, swa_sources);
  }

  const Slice<Block> linear_blocks = hbm_state.blocks(BlockType::LINEAR);
  if (const auto linear = leaves.find(BlockType::LINEAR);
      linear != leaves.end() && !linear_blocks.empty() &&
      cached_tokens == checkpoint_tokens) {
    const auto linear_sources =
        linear_offload_sources(*sequence,
                               *linear->second.leaf,
                               linear_blocks,
                               checkpoint_tokens / kv_block_size - 1,
                               is_decode,
                               checkpoint_size,
                               options_.enable_schedule_overlap());
    enqueue_offload_pairs(
        *host_manager, queue, BlockType::LINEAR, linear_sources);
  }
}

HierarchyBlockManagerPool::~HierarchyBlockManagerPool() {
  CHECK_EQ(prefetching_requests_.load(std::memory_order_acquire), 0u)
      << "HierarchyBlockManagerPool destroyed with pending prefetch callbacks";
}

bool HierarchyBlockManagerPool::try_allocate(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (!BlockManagerPool::try_allocate(sequence)) {
    return false;
  }

  const KVCacheState& hbm_state = sequence->kv_state();
  KVCacheState& host_state = sequence->host_kv_state();
  host_state.reset();
  for (const auto& [type, blocks] : hbm_state.blocks()) {
    host_state.mutable_blocks(type)->resize(blocks.size());
  }
  host_state.set_kv_cache_tokens_num(hbm_state.kv_cache_tokens_num());
  return true;
}

bool HierarchyBlockManagerPool::allocate(Sequence* sequence,
                                         size_t num_tokens) {
  CHECK(sequence != nullptr);
  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  const bool started_empty = !sequence->has_any_blocks();
  if (should_probe_prefix_cache(sequence)) {
    allocate_shared(sequence);
  }

  const size_t restore_tokens = sequence->kv_cache_tokens_num();
  KVCacheState& hbm_state = sequence->kv_state();
  CHECK_LE(hbm_state.kv_cache_tokens_num(), restore_tokens);
  CHECK_LE(restore_tokens, num_tokens);

  auto* composite = block_managers_[dp_rank].get();
  KVCacheState& host_state = sequence->host_kv_state();
  auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);

  collect_offload_pairs(sequence);
  if (!composite->allocate_sequence(sequence, num_tokens)) {
    if (started_empty) {
      composite->deallocate_for_sequence(sequence);
      sequence->reset();
    }
    return false;
  }
  collect_load_block_transfer_infos(sequence);

  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    if (type != BlockType::EMBEDDING) {
      std::vector<Block>& slots = *host_state.mutable_blocks(type);
      slots.resize(std::max(slots.size(), hbm_state.num_blocks(type)));
    }
  }

  CHECK_GE(hbm_state.current_max_tokens_capacity(), restore_tokens);
  return true;
}

void HierarchyBlockManagerPool::collect_load_block_transfer_infos(
    Sequence* sequence) {
  const int32_t dp_rank = sequence->dp_rank();
  const auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);
  KVCacheState& host_state = sequence->host_kv_state();
  KVCacheState& hbm_state = sequence->kv_state();
  const size_t raw_host_cached_tokens = host_state.kv_cache_tokens_num();
  const KvSplitGeometry kv_geom = resolve_kv_split_geometry(
      options_,
      host_manager->leaf_entries().at(BlockType::KV).leaf->block_size());
  const size_t hbm_kv_block_size = kv_geom.unit_size;
  // Align Host/Store restore length down to the folded HBM kv_block_size.
  const size_t host_cached_tokens =
      (raw_host_cached_tokens / hbm_kv_block_size) * hbm_kv_block_size;
  const size_t hbm_cached_tokens = hbm_state.kv_cache_tokens_num();
  if (host_cached_tokens <= hbm_cached_tokens) {
    return;
  }
  struct PendingLoad {
    BlockType type;
    Block* source;
    Block* destination;
    XXH3Key hash;
    int32_t token_stripe = -1;
  };
  std::vector<PendingLoad> pending;
  const auto& groups = host_state.blocks();
  pending.reserve(std::accumulate(groups.begin(),
                                  groups.end(),
                                  size_t{0},
                                  [](size_t count, const auto& group) {
                                    return count + group.second.size();
                                  }));
  for (const auto& [type, entry] : host_manager->leaf_entries()) {
    const size_t block_size = entry.leaf->block_size();
    CHECK_GT(block_size, 0u);
    const size_t num_lookahead_tokens =
        entry.leaf->options().num_lookahead_tokens();
    auto& host_blocks = *host_state.mutable_blocks(type);
    auto& hbm_blocks = *hbm_state.mutable_blocks(type);
    if (type == BlockType::LINEAR) {
      if (host_blocks.empty() || !host_blocks.front().is_valid() ||
          hbm_blocks.size() < 2 || !hbm_blocks.front().is_valid() ||
          host_cached_tokens < block_size ||
          host_cached_tokens % block_size != 0) {
        return;
      }
      const size_t checkpoint_index = host_cached_tokens / block_size - 1;
      const LeafBlockHashes hashes =
          compute_leaf_block_hashes(*sequence, *entry.leaf);
      if (checkpoint_index >= hashes.size()) {
        return;
      }
      pending.push_back({type,
                         &host_blocks.front(),
                         &hbm_blocks.front(),
                         hashes[checkpoint_index],
                         /*token_stripe=*/-1});
      continue;
    }

    if (type == BlockType::KV && kv_geom.kv_split > 1) {
      const size_t kv_split = kv_geom.kv_split;
      const size_t begin_hbm = hbm_cached_tokens / hbm_kv_block_size;
      const size_t end_hbm = host_cached_tokens / hbm_kv_block_size;
      const Slice<XXH3Key> hashes = sequence->block_hashes(
          static_cast<uint32_t>(block_size), num_lookahead_tokens);
      for (size_t hbm_index = begin_hbm; hbm_index < end_hbm; ++hbm_index) {
        if (hbm_index >= hbm_blocks.size() ||
            !hbm_blocks[hbm_index].is_valid()) {
          return;
        }
        for (size_t stripe = 0; stripe < kv_split; ++stripe) {
          const size_t host_index = hbm_index * kv_split + stripe;
          if (host_index >= host_blocks.size() ||
              !host_blocks[host_index].is_valid() ||
              host_index >= hashes.size()) {
            return;
          }
          pending.push_back({type,
                             &host_blocks[host_index],
                             &hbm_blocks[hbm_index],
                             hashes[host_index],
                             static_cast<int32_t>(stripe)});
        }
      }
      continue;
    }

    const size_t begin_block = hbm_cached_tokens / block_size;
    const size_t end_block = host_cached_tokens / block_size;
    const size_t required_begin =
        type == BlockType::SWA
            ? end_block -
                  swa_tail_blocks(end_block, options_.swa_blocks_per_seq())
            : begin_block;
    const Slice<XXH3Key> hashes = sequence->block_hashes(
        static_cast<uint32_t>(block_size), num_lookahead_tokens);
    for (size_t block_index = begin_block; block_index < end_block;
         ++block_index) {
      if (block_index >= host_blocks.size() ||
          block_index >= hbm_blocks.size() ||
          !host_blocks[block_index].is_valid() ||
          !hbm_blocks[block_index].is_valid()) {
        if (block_index >= required_begin) {
          return;
        }
        continue;
      }
      if (block_index >= hashes.size()) {
        return;
      }
      pending.push_back({type,
                         &host_blocks[block_index],
                         &hbm_blocks[block_index],
                         hashes[block_index],
                         /*token_stripe=*/-1});
    }
  }
  if (pending.empty()) {
    return;
  }
  RoutedTransferBatch& load_batch = load_block_transfer_infos_[dp_rank];
  std::unordered_set<const Block*> load_sources;
  load_sources.reserve(pending.size());
  for (const PendingLoad& load : pending) {
    load.source->set_hash_value(load.hash.data);
    if (load.token_stripe < 0) {
      load.destination->set_hash_value(load.hash.data);
    }
    if (load.type == BlockType::LINEAR) {
      const auto& hbm_linear =
          block_managers_[dp_rank]->leaf_entries().at(load.type);
      hbm_linear.leaf->cache(std::vector<Block>{*load.destination});
    }
    BlockTransferInfo info(load.source->id(),
                           load.destination->id(),
                           load.hash.data,
                           TransferType::H2D,
                           load.type);
    if (load.token_stripe >= 0) {
      const size_t stripe = static_cast<size_t>(load.token_stripe);
      if (load_batch.kv_by_stripe.size() <= stripe) {
        load_batch.kv_by_stripe.resize(stripe + 1);
      }
      load_batch.kv_by_stripe[stripe].emplace_back(std::move(info));
    } else {
      load_batch.shared_transfers.emplace_back(std::move(info));
    }
    load_sources.emplace(load.source);
  }
  clear_host_blocks(host_state, load_sources);
  hbm_state.set_kv_cache_tokens_num(host_cached_tokens);
}

CompositeBlockManager* HierarchyBlockManagerPool::host_manager_for_dp(
    size_t rank) const {
  // Each DP entry resolves to the Host owner selected by the engine.
  if (rank >= host_block_managers_.size()) {
    return nullptr;
  }
  return host_block_managers_[rank].get();
}

std::vector<PrefixCacheHit> HierarchyBlockManagerPool::prefix_hit_tokens_per_dp(
    const Sequence& sequence,
    const std::vector<size_t>& ranks) const {
  CompositeBlockManager::PrefixHashCache hashes;
  auto hits =
      BlockManagerPool::prefix_hit_tokens_per_dp(sequence, ranks, hashes);
  if (!options_.enable_disagg_pd() || options_.instance_is_decode() ||
      !options_.enable_prefix_cache()) {
    return hits;
  }

  for (size_t i = 0; i < ranks.size(); ++i) {
    const size_t rank = ranks[i];
    const CompositeBlockManager* host_manager = host_manager_for_dp(rank);
    if (host_manager != nullptr) {
      hits[i].host_tokens = host_manager->prefix_hit_tokens(sequence, hashes);
    }
  }
  return hits;
}

void HierarchyBlockManagerPool::allocate_shared(Sequence* sequence) {
  CHECK(sequence != nullptr);
  if (!should_probe_prefix_cache(sequence)) {
    return;
  }

  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  auto* composite = block_managers_[dp_rank].get();
  KVCacheState& hbm_state = sequence->kv_state();
  if (!hbm_state.prefix_cache_matched()) {
    composite->allocate_shared_for_sequence(sequence);
  }

  KVCacheState& host_state = sequence->host_kv_state();
  if (!host_state.prefix_cache_matched()) {
    auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
    CHECK(host_manager);
    host_manager->allocate_shared_for_sequence(sequence, host_state);
    host_state.set_prefix_cache_matched();
  }
}

bool HierarchyBlockManagerPool::should_probe_prefix_cache(
    Sequence* sequence) const {
  if (!options_.enable_prefix_cache() || sequence == nullptr) {
    return false;
  }
  // Decode only has a device cache.  Prefill may enter with Host already
  // matched by Mooncake, so the tier completion flags, rather than block
  // presence, define whether another probe is needed.
  KVCacheState& hbm_state = sequence->kv_state();
  if (sequence->stage() == SequenceStage::DECODE) {
    return !hbm_state.prefix_cache_matched();
  }
  if (!hbm_state.prefix_cache_matched()) {
    return true;
  }
  // A Host match released after an HBM allocation failure may be re-probed
  // while HBM still contains only its immutable prefix aliases. Once forward
  // has advanced beyond that prefix, re-probing would detach computed DSV4
  // SWA/KV blocks and replace the cursor with a shorter cache match.
  if (hbm_state.kv_cache_tokens_num() > hbm_state.shared_tokens_num()) {
    return false;
  }
  return !sequence->host_kv_state().prefix_cache_matched();
}

BlockManager* HierarchyBlockManagerPool::leaf_of(BlockType type,
                                                 int32_t dp_rank) const {
  const auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);
  const auto& leaves = host_manager->leaf_entries();
  const auto leaf = leaves.find(type);
  return leaf == leaves.end() ? nullptr : leaf->second.leaf.get();
}

void HierarchyBlockManagerPool::prefetch_from_storage(
    std::shared_ptr<Request> request,
    PrefetchDoneCallback done) {
  CHECK(request != nullptr);
  CHECK(done != nullptr);
  if (!options_.enable_prefix_cache() || !options_.enable_kvcache_store() ||
      request->sequences().empty()) {
    done(std::move(request));
    return;
  }

  Sequence* sequence = request->sequences().front().get();
  CHECK(sequence != nullptr);
  CHECK(!sequence->has_any_blocks())
      << "Mooncake prefetch admission requires an empty Sequence state.";

  const int32_t dp_rank = BlockManagerPool::get_dp_rank(sequence);
  auto* host_manager = host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager);
  if (!host_manager->prefix_cache_enabled()) {
    done(std::move(request));
    return;
  }

  prefetching_requests_.fetch_add(1, std::memory_order_relaxed);
  const size_t target_tokens = PrefetchSession::compute_target_tokens(
      *host_manager, options_, *sequence);
  host_manager->allocate_shared_for_sequence(sequence,
                                             sequence->host_kv_state());
  const size_t base_tokens = sequence->host_kv_state().kv_cache_tokens_num();
  VLOG(1) << "[HostCache][PrefetchHit] sequence_id=" << sequence->seq_id()
          << " host_hit_tokens=" << base_tokens;
  if (base_tokens >= target_tokens) {
    done(std::move(request));
    const size_t previous =
        prefetching_requests_.fetch_sub(1, std::memory_order_acq_rel);
    CHECK_GT(previous, 0u);
    return;
  }

  PrefetchSession::start(
      engine_,
      host_manager,
      options_,
      dp_rank,
      base_tokens,
      target_tokens,
      std::move(request),
      [this,
       done = std::move(done)](std::shared_ptr<Request> completed) mutable {
        done(std::move(completed));
        const size_t previous =
            prefetching_requests_.fetch_sub(1, std::memory_order_acq_rel);
        CHECK_GT(previous, 0u);
      });
}

void HierarchyBlockManagerPool::transfer_blocks(std::vector<Batch>& batches) {
  for (size_t i = 0; i < load_block_transfer_infos_.size(); ++i) {
    if (load_block_transfer_infos_[i].empty()) {
      continue;
    }
    CHECK_LT(i, batches.size())
        << "Missing batch for pending H2D transfer at dp_rank=" << i;
    batches[i].set_batch_id();
    batches[i].require_host_restore();
    engine_->transfer_kv_blocks(
        i, batches[i].batch_id(), load_block_transfer_infos_[i]);
    load_block_transfer_infos_[i] = RoutedTransferBatch{};
  }

  transfer_offload_blocks();
}

void HierarchyBlockManagerPool::transfer_blocks() { transfer_offload_blocks(); }

void HierarchyBlockManagerPool::transfer_offload_blocks() {
  const bool write_store =
      options_.enable_kvcache_store() &&
      !(options_.enable_disagg_pd() && options_.instance_is_decode() &&
        KVCacheStoreConfig::get_instance().decode_store_memory_only());
  for (size_t dp_rank = 0; dp_rank < offload_block_pair_queues_.size();
       ++dp_rank) {
    auto& queue = offload_block_pair_queues_[dp_rank];
    std::shared_ptr<OffloadBlockPair> pair;
    if (!queue.try_dequeue(pair)) {
      continue;
    }
    OffloadSession session;
    do {
      session.add(std::move(*pair));
    } while (queue.try_dequeue(pair));

    auto completion = offload_transfers_.track();
    std::move(session)
        .start(*engine_, dp_rank, *host_block_managers_[dp_rank], write_store)
        .ensure([completion = std::move(completion)]() mutable {
          completion.reset();
        });
  }
}

bool HierarchyBlockManagerPool::has_pending_async_block_release() const {
  if (offload_transfers_.has_pending()) {
    return true;
  }
  for (const OffloadBlockPairQueue& queue : offload_block_pair_queues_) {
    if (queue.size_approx() > 0) {
      return true;
    }
  }
  return false;
}

}  // namespace xllm
