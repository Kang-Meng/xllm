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

#include "composite_block_manager.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

#include "block_manager_impl.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "embedding_block_manager.h"
#include "linear_state_block_manager.h"
#include "sliding_window_block_manager.h"

namespace xllm {

namespace {

size_t sequence_prefix_token_limit(const Sequence& sequence) {
  const size_t num_tokens = sequence.num_tokens();
  size_t limit = num_tokens == 0 ? 0 : num_tokens - 1;
  // Leave the final token to compute. Sampling also needs the hidden state
  // immediately before each requested position, which a KV hit cannot supply.
  for (const SampleSlot& slot : sequence.sample_slots()) {
    const size_t source_position =
        slot.token_position == 0 ? 0 : slot.token_position - 1;
    limit = std::min(limit, source_position);
  }
  return limit;
}

// KV completion bounds the block contents. The hasher's lookahead token needs
// no completed KV.
size_t publishable_tokens(const Sequence& seq, const BlockManager& leaf) {
  const size_t token_count = seq.hash_tokens().size();
  const size_t lookahead = leaf.options().num_lookahead_tokens();
  const size_t ready_tokens =
      token_count > lookahead ? token_count - lookahead : 0;
  return std::min(seq.kv_cache_tokens_num(), ready_tokens);
}

// Publish a dependency-complete range and advance its cursor together. Callers
// select the range; the leaf's identity policy owns the extra hash tokens.
void publish_blocks(Sequence* seq,
                    BlockManager& leaf,
                    size_t begin,
                    size_t end) {
  if (end <= begin) {
    return;
  }
  const BlockType type = leaf.block_type();
  const size_t num_lookahead_tokens = leaf.options().num_lookahead_tokens();
  const size_t block_size = leaf.block_size();
  const size_t token_end = end * block_size + num_lookahead_tokens;
  KVCacheState& kv = seq->kv_state();
  std::vector<Block>* blocks = kv.mutable_blocks(type);
  CHECK(blocks != nullptr);
  CHECK_LE(end, blocks->size());
  leaf.cache(seq->hash_tokens().slice(/*start=*/0, token_end),
             *blocks,
             begin,
             seq->mm_data(),
             seq->block_hashes(static_cast<uint32_t>(block_size),
                               num_lookahead_tokens));
  kv.set_num_cached_blocks(type, end);
}

// Whether a leaf of the given BlockType participates in prefix cache under
// the current role. On PREFILL/MIX (instance_is_decode == false), supported
// cache-bearing leaves participate. On DECODE we skip SWA and
// LINEAR because the D forward never reads their shared prefix before P
// overwrites it -- SWA hits carry gap-invalid placeholders that would break
// the grouped-response CHECK, and LINEAR restore is a net waste (D does no
// prefill). EMBEDDING has never had a prefix cache and stays out on both sides.
//
// Host offload is intentionally broader than this predicate: decode keeps an
// offload-only SWA Host leaf, while this predicate still prevents SWA from
// being probed or restored as a prefix.
bool leaf_participates_in_prefix_cache(BlockType type,
                                       bool instance_is_decode) {
  switch (type) {
    case BlockType::KV:
      return true;
    case BlockType::SWA:
    case BlockType::LINEAR:
      return !instance_is_decode;
    case BlockType::EMBEDDING:
      return false;
    default:
      break;
  }
  // Fail loudly on unhandled BlockType. Falling back to false would silently
  // disable prefix cache for the new leaf across both P and D, and every
  // request would end up re-prefilling its prompt with no visible error.
  LOG(FATAL) << "leaf_participates_in_prefix_cache: unhandled BlockType="
             << static_cast<int32_t>(type);
  return false;
}

// Wrap the leaf in a concurrency adapter when sequence-level calls may run
// off the scheduler thread (disagg PD / kvcache store / host-offload).
std::unique_ptr<BlockManager> maybe_concurrent(
    std::unique_ptr<BlockManagerImpl> leaf,
    const BlockManagerOptions& options) {
  if (options.needs_concurrent_leaves()) {
    return std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
  }
  return leaf;
}

}  // namespace

CompositeBlockManager::LeafMap build_composite_leaves(
    const BlockManagerOptions& options) {
  CompositeBlockManager::LeafMap leaves;

  const BlockCounts pools = resolve_block_pools(options);

  const bool is_decode = options.instance_is_decode();
  bool prefix_cache_on = options.enable_prefix_cache();
  // KV participates on both Prefill and Decode. SWA and LINEAR stay private on
  // Decode, so the KV leaf is the prefix-cache anchor.
  if (prefix_cache_on && !pools.contains(BlockType::KV)) {
    LOG(WARNING) << "cache pool composition has no prefix-cache-capable KV; "
                    "disabling prefix cache for this instance";
    prefix_cache_on = false;
  }

  for (const auto& [type, num_blocks] : pools) {
    const bool participates =
        leaf_participates_in_prefix_cache(type, is_decode);
    const bool leaf_prefix_cache = prefix_cache_on && participates;

    switch (type) {
      case BlockType::KV: {
        const BlockManagerOptions kv_opts = make_device_leaf_options(
            options, BlockType::KV, num_blocks, leaf_prefix_cache);
        leaves.emplace(
            BlockType::KV,
            CompositeBlockManager::LeafEntry{
                maybe_concurrent(std::make_unique<BlockManagerImpl>(kv_opts),
                                 options),
                /*participates_in_admission=*/true,
                /*supports_prefix_cache=*/leaf_prefix_cache});
        break;
      }
      case BlockType::SWA: {
        const BlockManagerOptions swa_opts = make_device_leaf_options(
            options, BlockType::SWA, num_blocks, leaf_prefix_cache);
        // SWA is not an admission leaf (pool sized by ring, not token budget)
        // but serves gap-tolerant prefix cache.
        leaves.emplace(
            BlockType::SWA,
            CompositeBlockManager::LeafEntry{
                maybe_concurrent(
                    std::make_unique<SlidingWindowBlockManager>(swa_opts),
                    options),
                /*participates_in_admission=*/false,
                /*supports_prefix_cache=*/leaf_prefix_cache});
        break;
      }
      case BlockType::LINEAR: {
        const BlockManagerOptions linear_opts = make_device_leaf_options(
            options, BlockType::LINEAR, num_blocks, leaf_prefix_cache);
        leaves.emplace(
            BlockType::LINEAR,
            CompositeBlockManager::LeafEntry{
                maybe_concurrent(
                    std::make_unique<LinearStateBlockManager>(linear_opts),
                    options),
                /*participates_in_admission=*/false,
                /*supports_prefix_cache=*/leaf_prefix_cache});
        break;
      }
      case BlockType::EMBEDDING: {
        CHECK_GT(num_blocks, 0u) << "EMBEDDING block count must be positive";
        std::unique_ptr<BlockManagerImpl> embedding_leaf =
            std::make_unique<EmbeddingBlockManager>(
                /*num_blocks=*/num_blocks,
                /*resource_name=*/"embedding block",
                /*exhaustion_message=*/
                "No more embedding-block ids available");
        leaves.emplace(BlockType::EMBEDDING,
                       CompositeBlockManager::LeafEntry{
                           maybe_concurrent(std::move(embedding_leaf), options),
                           /*participates_in_admission=*/false,
                           /*supports_prefix_cache=*/false});
        break;
      }
      default:
        LOG(FATAL) << "Unknown BlockType " << static_cast<int32_t>(type);
    }
  }
  const auto kv = leaves.find(BlockType::KV);
  if (kv != leaves.end()) {
    CHECK(kv->second.participates_in_admission)
        << "KV leaf must participate in admission";
  }
  return leaves;
}

CompositeBlockManager::CompositeBlockManager(LeafMap leaves,
                                             const Options& options)
    : options_(options), leaves_(std::move(leaves)) {
  normalize_pool_options(&options_);
  CHECK(!leaves_.empty()) << "CompositeBlockManager requires at least one leaf";
  if (has_prefix_leaf(BlockType::SWA) && !has_prefix_leaf(BlockType::KV)) {
    LOG(FATAL) << "SWA prefix cache requires a KV leaf";
  }
  if (has_prefix_leaf(BlockType::KV) && has_leaf(BlockType::SWA)) {
    CHECK(!has_prefix_leaf(BlockType::LINEAR))
        << "SWA+KV must not carry a LINEAR prefix leaf yet";
  }
}

bool CompositeBlockManager::has_leaf(BlockType type) const {
  return leaves_.find(type) != leaves_.end();
}

bool CompositeBlockManager::has_prefix_leaf(BlockType type) const {
  const auto it = leaves_.find(type);
  return it != leaves_.end() && it->second.supports_prefix_cache &&
         it->second.leaf != nullptr;
}

bool CompositeBlockManager::prefix_cache_enabled() const {
  return has_prefix_leaf(BlockType::KV);
}

size_t CompositeBlockManager::prefix_unit_size() const {
  size_t unit = 0;
  for (const auto& [type, entry] : leaves_) {
    if (!entry.supports_prefix_cache || entry.leaf == nullptr ||
        type == BlockType::EMBEDDING) {
      continue;
    }
    const size_t bs = entry.leaf->block_size();
    if (bs == 0) {
      continue;
    }
    unit = unit == 0 ? bs : std::lcm(unit, bs);
  }
  return unit;
}

BlockManager* CompositeBlockManager::leaf_of(BlockType type) const {
  auto it = leaves_.find(type);
  return it == leaves_.end() ? nullptr : it->second.leaf.get();
}

void CompositeBlockManager::cache_full_blocks_for_sequence(Sequence* seq) {
  if (seq == nullptr || seq->is_graph_warmup() || !prefix_cache_enabled()) {
    return;
  }
  // LoRA prefix-cache isolation: seed the published block hashes with this
  // sequence's adapter id. This is the single full-block publish entry (all
  // cache_for_sequence / deallocate flush paths route through here), so the
  // guard here covers every scheduler's publish path.
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  KVCacheState& kv = seq->kv_state();

  const bool has_swa = has_leaf(BlockType::SWA);
  size_t cacheable_tokens =
      std::min(seq->kv_cache_tokens_num(), seq->tokens().size());
  size_t cache_unit_size = 0;
  if (has_swa) {
    BlockManager* anchor = nullptr;
    for (const auto& [type, entry] : leaves_) {
      if (!entry.supports_prefix_cache || type == BlockType::SWA ||
          type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
        continue;
      }
      if (anchor == nullptr ||
          entry.leaf->block_size() > anchor->block_size()) {
        anchor = entry.leaf.get();
      }
    }
    CHECK(anchor != nullptr);
    cacheable_tokens = publishable_tokens(*seq, *anchor);
    cache_unit_size = anchor->block_size();
    CHECK_GT(cache_unit_size, 0u);

    // V4/V4.1 prefixes restore only at a complete largest-block unit.
    // Cap the boundary by every participating leaf's allocated logical
    // capacity so no partially allocated composite unit can become visible.
    for (const auto& [type, entry] : leaves_) {
      if (!entry.supports_prefix_cache || type == BlockType::EMBEDDING ||
          type == BlockType::LINEAR) {
        continue;
      }
      const size_t block_size = entry.leaf->block_size();
      CHECK_GT(block_size, 0u);
      CHECK_EQ(cache_unit_size % block_size, 0u)
          << "Cache leaf block size must divide the prefix cache unit";
      cacheable_tokens =
          std::min(cacheable_tokens, kv.num_blocks(type) * block_size);
    }
    cacheable_tokens = (cacheable_tokens / cache_unit_size) * cache_unit_size;
  }

  for (auto& [type, entry] : leaves_) {
    if (type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
      continue;
    }
    if (!entry.supports_prefix_cache || entry.leaf == nullptr) {
      continue;
    }
    BlockManager& leaf = *entry.leaf;
    const size_t block_size = leaf.block_size();
    if (block_size == 0) {
      continue;
    }
    std::vector<Block>* blocks = kv.mutable_blocks(type);
    if (blocks == nullptr || blocks->empty()) {
      continue;
    }
    const size_t num_full = has_swa
                                ? cacheable_tokens / block_size
                                : publishable_tokens(*seq, leaf) / block_size;
    size_t cached = kv.num_cached_blocks(type);
    const size_t end = std::min(num_full, blocks->size());
    if (end <= cached) {
      continue;
    }

    if (has_swa && type == BlockType::SWA) {
      const size_t blocks_per_unit = cache_unit_size / block_size;
      const size_t blocks_per_window =
          static_cast<size_t>(options_.swa_blocks_per_seq());
      CHECK_GT(blocks_per_unit, 0u);
      CHECK_GT(blocks_per_window, 0u);

      // SWA only needs the window immediately preceding each restorable
      // checkpoint. Advance the cursor over earlier positions without
      // inserting them; LinearStatePrefixCache keeps those positions sparse.
      const size_t completed_units = cacheable_tokens / cache_unit_size;
      for (size_t unit = cached / blocks_per_unit + 1; unit <= completed_units;
           ++unit) {
        const size_t unit_end = unit * blocks_per_unit;
        const size_t window_begin =
            unit_end > blocks_per_window ? unit_end - blocks_per_window : 0;
        const size_t publish_begin = std::max(cached, window_begin);
        publish_blocks(seq, leaf, publish_begin, unit_end);
        cached = unit_end;
      }
      continue;
    }

    publish_blocks(seq, leaf, cached, end);
  }
}

bool CompositeBlockManager::allocate_sequence(Sequence* seq,
                                              size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }
  KVCacheState& kv_state = seq->kv_state();

  // Publish blocks completed by the previous forward before growing again.
  // SlidingWindowBlockManager can then release a cached, slid-out block and
  // retry when its first allocation attempt exhausts the SWA pool.
  cache_full_blocks_for_sequence(seq);

  // Fan out growth. Each leaf returns its newly allocated blocks (or nullopt
  // on failure). Stage keyed by BlockType; commit only after every leaf
  // succeeds so a failure rolls back cleanly.
  std::map<BlockType, std::vector<Block>> staged;

  for (auto& [type, entry] : leaves_) {
    auto blocks = entry.leaf->allocate_for_sequence(seq, num_tokens);
    if (!blocks.has_value()) {
      LOG_FIRST_N(INFO, 32)
          << "[CacheAllocation] request_id=" << seq->request_id()
          << " dp_rank=" << seq->dp_rank()
          << " tier=" << (&kv_state == &seq->kv_state() ? "device" : "host")
          << " block_type=" << static_cast<int32_t>(type)
          << " target_tokens=" << num_tokens
          << " cached_tokens=" << seq->kv_cache_tokens_num()
          << " held_slots=" << kv_state.num_blocks(type)
          << " block_tokens=" << entry.leaf->block_size()
          << " free_blocks=" << entry.leaf->num_free_blocks()
          << " evictable_blocks=" << entry.leaf->num_evictable_blocks()
          << " total_blocks=" << entry.leaf->num_total_blocks();
      return false;
    }
    if (!blocks->empty()) {
      staged.emplace(type, std::move(*blocks));
    }
  }

  // Grow-or-fail: every cache-bearing leaf must cover num_tokens now.
  // Without this a leaf that mistakenly returned an empty vector under
  // pressure would let the pool report admission success while the device
  // is under-provisioned -- batch_input_builder's CHECK then fires
  // downstream. Rolling back lets the scheduler defer to the next tick.
  // EMBEDDING / LINEAR are per-sequence resource slots, not token cache.
  for (const auto& [type, entry] : leaves_) {
    if (type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
      continue;
    }
    const size_t leaf_block_size = entry.leaf->block_size();
    if (leaf_block_size == 0) {
      continue;
    }
    const size_t needed = (num_tokens + leaf_block_size - 1) / leaf_block_size;
    const auto staged_it = staged.find(type);
    const size_t staged_for_type =
        staged_it == staged.end() ? 0 : staged_it->second.size();
    const size_t total = kv_state.num_blocks(type) + staged_for_type;
    if (total < needed) {
      return false;
    }
  }

  for (auto& [type, blocks] : staged) {
    kv_state.add_blocks(type, std::move(blocks));
  }
  staged.clear();
  cache_full_blocks_for_sequence(seq);
  return true;
}

void CompositeBlockManager::deallocate_for_sequence(Sequence* seq) {
  if (seq == nullptr) {
    return;
  }
  // Publish prefix cache first, then release blocks. seq->reset() belongs to
  // the pool caller.
  cache_for_sequence(seq);
  for (const auto& [type, entry] : leaves_) {
    (void)entry;
    seq->kv_state().erase_blocks(type);
  }
}

std::vector<CompositeBlockManager::ProbeResult>
CompositeBlockManager::probe_prefix_cache(Sequence* seq,
                                          const LeafMap& leaves,
                                          const KVCacheState& existing_state) {
  std::vector<ProbeResult> probes;
  if (seq == nullptr) {
    return probes;
  }
  probes.reserve(leaves.size());
  const Slice<int32_t> tokens = seq->hash_tokens();
  const auto match_leaf =
      [&](BlockType type, const LeafEntry& entry, size_t token_limit) {
        BlockManager& leaf = *entry.leaf;
        const size_t block_size = leaf.block_size();
        const size_t lookahead = leaf.options().num_lookahead_tokens();
        const size_t match_tokens =
            token_limit + std::min(tokens.size() - token_limit,
                                   lookahead + (type == BlockType::LINEAR));
        const Slice<XXH3Key> hashes =
            seq->block_hashes(static_cast<uint32_t>(block_size), lookahead);
        Slice<Block> existed;
        if (type != BlockType::LINEAR) {
          existed = existing_state.blocks(type).slice(
              0, existing_state.shared_blocks_num(type));
        }
        probes.push_back(ProbeResult{
            type,
            &leaf,
            leaf.allocate_shared(
                tokens.slice(0, match_tokens), existed, seq->mm_data(), hashes),
            block_size});
      };

  const auto kv = leaves.find(BlockType::KV);
  if (kv == leaves.end() || !kv->second.supports_prefix_cache ||
      kv->second.leaf == nullptr) {
    return probes;
  }
  match_leaf(BlockType::KV, kv->second, tokens.size());
  const size_t stateful_limit =
      std::min({tokens.size(),
                sequence_prefix_token_limit(*seq),
                probes.front().blocks.size() * probes.front().block_size});
  if (stateful_limit == 0 ||
      seq->cache_allocation_mode() == CacheAllocationMode::DECODE_RECEIVE) {
    return probes;
  }

  for (const auto& [type, entry] : leaves) {
    if (type == BlockType::KV || !entry.supports_prefix_cache ||
        entry.leaf == nullptr) {
      continue;
    }
    if (type == BlockType::LINEAR && seq->stage() == SequenceStage::DECODE) {
      continue;
    }
    match_leaf(type, entry, stateful_limit);
  }
  return probes;
}

namespace {

using ProbeResult = CompositeBlockManager::ProbeResult;

std::optional<ProbeResult> take_probe(std::vector<ProbeResult>& probes,
                                      BlockType type) {
  for (auto it = probes.begin(); it != probes.end(); ++it) {
    if (it->type == type) {
      ProbeResult probe = std::move(*it);
      probes.erase(it);
      return probe;
    }
  }
  return std::nullopt;
}

}  // namespace

// Unified composable trim across any subset of {KV, LINEAR, SWA}.
// Steps downward in `unit_size` (lcm of participating prefix leaf block sizes)
// until every participating leaf's restorability predicate holds:
//   - KV:     dense prefix length >= T / B_KV
//   - LINEAR: probe[T / B_LIN - 1].is_valid()
//   - SWA:    tail window [end - min(end, W_SWA), end) all is_valid()
// Retains only the deepest single LINEAR checkpoint block [T* / B_LIN - 1] so
// logical placeholders never stay on the sequence.
CompositeBlockManager::TrimOutcome CompositeBlockManager::trim_prefix_probes(
    std::vector<ProbeResult> probes,
    const Sequence& sequence) const {
  const bool has_swa_leaf = has_leaf(BlockType::SWA);
  const bool has_linear_prefix_leaf = has_prefix_leaf(BlockType::LINEAR) &&
                                      sequence.stage() != SequenceStage::DECODE;
  const size_t unit_size = prefix_unit_size();
  const size_t swa_window_blocks =
      static_cast<size_t>(options_.swa_blocks_per_seq());
  TrimOutcome out;
  if (sequence.cache_allocation_mode() == CacheAllocationMode::DECODE_RECEIVE) {
    auto kv_probe = take_probe(probes, BlockType::KV);
    if (!kv_probe.has_value() || kv_probe->block_size == 0) {
      return out;
    }
    size_t safe_hit_tokens = kv_probe->blocks.size() * kv_probe->block_size;
    if (!has_swa_leaf) {
      const size_t limit = sequence_prefix_token_limit(sequence);
      safe_hit_tokens =
          (std::min(safe_hit_tokens, limit) / kv_probe->block_size) *
          kv_probe->block_size;
      const size_t target_len = safe_hit_tokens / kv_probe->block_size;
      if (kv_probe->blocks.size() > target_len) {
        kv_probe->blocks.resize(target_len);
      }
    }
    if (safe_hit_tokens == 0) {
      return out;
    }
    out.safe_hit_tokens = safe_hit_tokens;
    out.to_mount.emplace_back(std::move(*kv_probe));
    return out;
  }

  auto find_probe = [&probes](BlockType type) -> ProbeResult* {
    for (auto& probe : probes) {
      if (probe.type == type) {
        return &probe;
      }
    }
    return nullptr;
  };

  ProbeResult* kv_probe = find_probe(BlockType::KV);
  if (kv_probe == nullptr || kv_probe->block_size == 0) {
    return out;
  }
  ProbeResult* swa_probe = find_probe(BlockType::SWA);
  if (has_swa_leaf) {
    if (swa_probe == nullptr || swa_probe->block_size == 0 ||
        std::none_of(swa_probe->blocks.begin(),
                     swa_probe->blocks.end(),
                     [](const Block& block) { return block.is_valid(); })) {
      return out;
    }
  }
  ProbeResult* linear_probe = find_probe(BlockType::LINEAR);
  if (has_linear_prefix_leaf) {
    if (linear_probe == nullptr || linear_probe->block_size == 0 ||
        std::none_of(linear_probe->blocks.begin(),
                     linear_probe->blocks.end(),
                     [](const Block& block) { return block.is_valid(); })) {
      return out;
    }
  }
  if (unit_size == 0) {
    return out;
  }

  size_t safe_hit_tokens = sequence_prefix_token_limit(sequence);
  for (const auto& probe : probes) {
    if (probe.block_size == 0) {
      return out;
    }
    safe_hit_tokens =
        std::min(safe_hit_tokens, probe.blocks.size() * probe.block_size);
  }
  safe_hit_tokens = (safe_hit_tokens / unit_size) * unit_size;

  while (safe_hit_tokens >= unit_size) {
    bool all_ok = true;
    if (linear_probe != nullptr) {
      const size_t linear_index =
          safe_hit_tokens / linear_probe->block_size - 1;
      if (safe_hit_tokens % linear_probe->block_size != 0 ||
          linear_index >= linear_probe->blocks.size() ||
          !linear_probe->blocks[linear_index].is_valid()) {
        all_ok = false;
      }
    }
    if (all_ok && swa_probe != nullptr && swa_window_blocks > 0) {
      const size_t end = safe_hit_tokens / swa_probe->block_size;
      const size_t tail_required = std::min(end, swa_window_blocks);
      for (size_t i = end - tail_required; i < end; ++i) {
        if (i >= swa_probe->blocks.size() || !swa_probe->blocks[i].is_valid()) {
          all_ok = false;
          break;
        }
      }
    }
    if (all_ok) {
      break;
    }
    safe_hit_tokens -= unit_size;
  }
  if (safe_hit_tokens < unit_size) {
    return out;
  }

  out.to_mount.reserve(probes.size());
  for (auto& probe : probes) {
    const size_t target_len = safe_hit_tokens / probe.block_size;
    if (probe.type == BlockType::LINEAR) {
      // Keep only the deepest checkpoint. Logical placeholders before that
      // checkpoint must not stay on the sequence: allocate_prefill allows at
      // most two LINEAR blocks.
      std::vector<Block> source_blocks(1);
      source_blocks.front() = std::move(probe.blocks[target_len - 1]);
      out.to_mount.emplace_back(ProbeResult{
          probe.type, probe.leaf, std::move(source_blocks), probe.block_size});
    } else {
      if (probe.blocks.size() > target_len) {
        probe.blocks.resize(target_len);
      }
      out.to_mount.emplace_back(std::move(probe));
    }
  }
  out.safe_hit_tokens = safe_hit_tokens;
  return out;
}

size_t CompositeBlockManager::prefix_hit_tokens(
    const Sequence& sequence) const {
  PrefixHashCache hashes;
  return prefix_hit_tokens(sequence, hashes);
}

size_t CompositeBlockManager::prefix_hit_tokens(
    const Sequence& sequence,
    PrefixHashCache& hash_cache) const {
  if (!prefix_cache_enabled() || sequence.num_tokens() == 0) {
    return 0;
  }
  PrefixCacheAdapterIdScope adapter_scope(sequence.adapter_id());
  std::vector<ProbeResult> probes;
  probes.reserve(leaves_.size());
  for (const auto& [type, entry] : leaves_) {
    if (type == BlockType::LINEAR &&
        sequence.stage() == SequenceStage::DECODE) {
      continue;
    }
    if (!entry.supports_prefix_cache || entry.leaf == nullptr) {
      continue;
    }
    const BlockManager& leaf = *entry.leaf;
    const size_t block_size = leaf.block_size();
    if (block_size == 0) {
      return 0;
    }
    const auto tokens = sequence.hash_tokens();
    const size_t token_count = type == BlockType::LINEAR && !tokens.empty()
                                   ? tokens.size() - 1
                                   : tokens.size();
    const size_t num_lookahead_tokens = leaf.options().num_lookahead_tokens();
    auto& hashes = hash_cache[{block_size, num_lookahead_tokens}];
    extend_prefix_hashes(sequence.mm_data(),
                         tokens.slice(/*start=*/0, token_count),
                         block_size,
                         hashes,
                         num_lookahead_tokens);
    const size_t hash_count =
        num_hash_blocks(num_lookahead_tokens, token_count, block_size);
    const auto hits =
        leaf.probe_prefix_hits(Slice<XXH3Key>(hashes).slice(0, hash_count));
    ProbeResult probe{type, entry.leaf.get(), {}, block_size};
    probe.blocks.reserve(hits.size());
    for (uint8_t hit : hits) {
      probe.blocks.emplace_back(hit != 0 ? Block::Placeholder::VALID
                                         : Block::Placeholder::INVALID);
    }
    probes.emplace_back(std::move(probe));
  }
  if (probes.empty()) {
    return 0;
  }
  return trim_prefix_probes(std::move(probes), sequence).safe_hit_tokens;
}

void CompositeBlockManager::allocate_shared_for_sequence(Sequence* seq) {
  if (seq == nullptr) {
    return;
  }
  allocate_shared_for_sequence(seq, seq->kv_state());
}

void CompositeBlockManager::allocate_shared_for_sequence(
    Sequence* seq,
    KVCacheState& kv_state) {
  // Shared flow: probe -> unified composable trim -> mount.
  if (seq == nullptr || !prefix_cache_enabled()) {
    return;
  }
  // LoRA prefix-cache isolation: seed the block hash with this sequence's
  // adapter id for the whole probe/mount flow, so different adapters never
  // share a prefix chain. Sunk here (not only in BlockManagerPool) because
  // the disaggregated decode scheduler reaches the hashing paths through
  // BlockManagerPool::allocate/try_allocate, which hold no pool-level guard.
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  // Host and HBM have separate states. Preserve this tier's mounted prefix
  // and computed tokens across allocation retries and continuation requests.
  if (kv_state.prefix_cache_matched() || kv_state.kv_cache_tokens_num() > 0) {
    return;
  }
  std::vector<ProbeResult> probes = probe_prefix_cache(seq, leaves_, kv_state);
  if (probes.empty()) {
    kv_state.set_prefix_cache_matched();
    return;
  }

  TrimOutcome trimmed = trim_prefix_probes(std::move(probes), *seq);

  const bool dedup_existing_kv =
      !has_leaf(BlockType::SWA) && !kv_state.blocks(BlockType::KV).empty();
  if (dedup_existing_kv) {
    for (ProbeResult& probe : trimmed.to_mount) {
      if (probe.type == BlockType::LINEAR) {
        kv_state.mount_composite_shared(probe.type, std::move(probe.blocks));
      } else {
        kv_state.add_shared_blocks(
            probe.type, std::move(probe.blocks), seq->num_tokens());
      }
    }
  } else {
    for (ProbeResult& probe : trimmed.to_mount) {
      kv_state.mount_composite_shared(probe.type, std::move(probe.blocks));
    }
    kv_state.set_kv_cache_tokens_num(trimmed.safe_hit_tokens);
  }
  kv_state.set_prefix_cache_matched();
}

void CompositeBlockManager::cache_for_sequence(Sequence* seq) {
  cache_full_blocks_for_sequence(seq);
}

void CompositeBlockManager::cache_for_sequence(Sequence* seq,
                                               size_t num_tokens) {
  // Chunked-prefill mid-step: only KV needs a token-clamped flush when no SWA
  // leaf is present; SWA layouts get their flush from the pre-grow hook at the
  // top of the next allocate_sequence.
  if (seq == nullptr || seq->is_graph_warmup() || !prefix_cache_enabled() ||
      has_leaf(BlockType::SWA)) {
    return;
  }
  // LoRA prefix-cache isolation: seed the mid-step (chunked-prefill) flush
  // hashes with this sequence's adapter id, same as the full-block path.
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  BlockManager& kv_leaf = *leaf_of(BlockType::KV);
  KVCacheState& kv_state = seq->kv_state();
  const size_t block_size = kv_leaf.block_size();
  const size_t num_lookahead_tokens = kv_leaf.options().num_lookahead_tokens();
  const Slice<int32_t> tokens = seq->hash_tokens();
  const size_t completed_tokens =
      num_lookahead_tokens == 0 ? num_tokens : kv_state.kv_cache_tokens_num();
  const size_t available_tokens_num =
      std::min({num_tokens,
                completed_tokens,
                kv_state.num_blocks(BlockType::KV) * block_size});
  const size_t publish_end = std::min(
      available_tokens_num / block_size,
      num_hash_blocks(num_lookahead_tokens, tokens.size(), block_size));
  const size_t publish_begin = kv_state.num_cached_blocks(BlockType::KV);
  publish_blocks(seq, kv_leaf, publish_begin, publish_end);
}

void CompositeBlockManager::cache_blocks(BlockType type,
                                         const std::vector<Block>& blocks) {
  BlockManager* leaf = leaf_of(type);
  CHECK(leaf != nullptr) << "Missing block manager for block type "
                         << static_cast<int32_t>(type);
  leaf->cache(blocks);
}

void CompositeBlockManager::trim_prefetch_blocks(Sequence* seq,
                                                 size_t max_hit_tokens) {
  if (seq == nullptr) {
    return;
  }
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  // Prefetch finalization is deliberately leaf-owned. In particular, the
  // LINEAR and SWA leaves collapse their sparse temporary vectors differently
  // from KV leaves; the composite only fans out the
  // same logical boundary and never interprets physical block counts.
  for (auto& [type, entry] : leaves_) {
    if (type == BlockType::EMBEDDING) {
      continue;
    }
    entry.leaf->trim_prefetch_blocks(seq, max_hit_tokens);
  }
}

std::vector<Block> CompositeBlockManager::allocate_blocks(BlockType type,
                                                          size_t num_blocks) {
  BlockManager* leaf = leaf_of(type);
  CHECK(leaf != nullptr) << "CompositeBlockManager has no leaf for block type "
                         << static_cast<int>(type);
  return leaf->allocate(num_blocks);
}

size_t CompositeBlockManager::num_available_blocks() const {
  size_t available = std::numeric_limits<size_t>::max();
  bool any_leaf = false;
  for (const auto& [type, entry] : leaves_) {
    (void)type;
    if (!entry.participates_in_admission || entry.leaf == nullptr) {
      continue;
    }
    any_leaf = true;
    CHECK_GT(options_.kv_block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.kv_block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.kv_block_size();
    const size_t leaf_available = entry.leaf->num_available_blocks();
    available = std::min(available, leaf_available * scale);
  }
  return any_leaf ? available : 0;
}

void CompositeBlockManager::reset_prefix_cache() {
  for (auto& [type, entry] : leaves_) {
    entry.leaf->reset_prefix_cache();
  }
}

size_t CompositeBlockManager::num_blocks_in_prefix_cache() const {
  size_t total = 0;
  for (const auto& [type, entry] : leaves_) {
    total += entry.leaf->num_blocks_in_prefix_cache();
  }
  return total;
}

size_t CompositeBlockManager::num_free_blocks() const {
  size_t free_blocks = std::numeric_limits<size_t>::max();
  for (const auto& [type, entry] : leaves_) {
    if (!entry.participates_in_admission) {
      continue;
    }
    CHECK_GT(options_.kv_block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.kv_block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.kv_block_size();
    free_blocks = std::min(free_blocks, entry.leaf->num_free_blocks() * scale);
  }
  return free_blocks == std::numeric_limits<size_t>::max() ? 0 : free_blocks;
}

size_t CompositeBlockManager::num_used_blocks() const {
  size_t used_blocks = 0;
  for (const auto& [type, entry] : leaves_) {
    if (!entry.participates_in_admission) {
      continue;
    }
    CHECK_GT(options_.kv_block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.kv_block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.kv_block_size();
    used_blocks = std::max(used_blocks, entry.leaf->num_used_blocks() * scale);
  }
  return used_blocks;
}

double CompositeBlockManager::kv_cache_utilization() const {
  const size_t total = num_total_blocks();
  if (total == 0) {
    return 0.0;
  }
  return static_cast<double>(num_used_blocks()) / static_cast<double>(total);
}

std::unordered_map<BlockType, double>
CompositeBlockManager::block_utilization_by_type() const {
  std::unordered_map<BlockType, double> utilization;
  utilization.reserve(leaves_.size());
  for (const auto& [type, entry] : leaves_) {
    // Leaf utilization counts effective used blocks, not evictable prefix
    // residents. Retain a zero-capacity leaf's type with a zero sample;
    // BlockManagerImpl does not guard against division by zero.
    const size_t total = entry.leaf->num_total_blocks();
    utilization.emplace(type,
                        total == 0 ? 0.0 : entry.leaf->kv_cache_utilization());
  }
  return utilization;
}

size_t CompositeBlockManager::num_total_blocks() const {
  size_t total_blocks = std::numeric_limits<size_t>::max();
  for (const auto& [type, entry] : leaves_) {
    if (!entry.participates_in_admission) {
      continue;
    }
    CHECK_GT(options_.kv_block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.kv_block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.kv_block_size();
    total_blocks =
        std::min(total_blocks, entry.leaf->num_total_blocks() * scale);
  }
  return total_blocks == std::numeric_limits<size_t>::max() ? 0 : total_blocks;
}

}  // namespace xllm
