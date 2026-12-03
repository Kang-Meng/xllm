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
#include <optional>
#include <unordered_map>
#include <utility>

#include "block_manager_impl.h"
#include "concurrent_block_manager_impl.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "embedding_block_manager.h"
#include "linear_state_block_manager.h"
#include "sliding_window_block_manager.h"

namespace xllm {

namespace {

constexpr uint32_t kManagerTypeBlockManagerImpl = 0;
constexpr uint32_t kManagerTypeSlidingWindowBlockManager = 1;

// KV completion bounds the block contents. The hasher's lookahead token needs
// no completed KV.
size_t publishable_tokens(const Sequence& seq, const BlockManager& leaf) {
  const BlockHasherType type = leaf.options().hasher_type();
  const size_t token_count = seq.hash_tokens(type).size();
  const size_t lookahead = block_hash_lookahead(type);
  const size_t ready_tokens =
      token_count > lookahead ? token_count - lookahead : 0;
  return std::min(seq.kv_cache_tokens_num(), ready_tokens);
}

// Publish a dependency-complete range and advance its cursor together. Callers
// select the range; the leaf's identity policy owns the extra hash tokens.
void publish_blocks(Sequence* seq,
                    BlockManager& leaf,
                    BlockType type,
                    size_t begin,
                    size_t end) {
  if (end <= begin) {
    return;
  }
  const BlockHasherType hasher_type = leaf.options().hasher_type();
  const size_t block_size = leaf.block_size();
  const size_t token_end = end * block_size + block_hash_lookahead(hasher_type);
  KVCacheState& kv = seq->kv_state();
  std::vector<Block>* blocks = kv.mutable_blocks(type);
  CHECK(blocks != nullptr);
  CHECK_LE(end, blocks->size());
  seq->update_block_hashes(static_cast<uint32_t>(block_size), hasher_type);
  leaf.cache(seq->hash_tokens(hasher_type).slice(0, token_end),
             *blocks,
             begin,
             seq->mm_data(),
             seq->block_hashes(static_cast<uint32_t>(block_size)));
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
    std::unique_ptr<BlockManager> leaf,
    const BlockManager::Options& options) {
  if (options.enable_disagg_pd() || options.enable_kvcache_store() ||
      options.enable_host_offload()) {
    return std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf));
  }
  return leaf;
}

}  // namespace

CompositeBlockManager::LeafMap build_composite_leaves(
    const BlockManager::Options& options,
    int32_t dp_rank) {
  CompositeBlockManager::LeafMap leaves;

  const bool is_decode = options.instance_is_decode();
  const bool linear_participates =
      leaf_participates_in_prefix_cache(BlockType::LINEAR, is_decode);
  const bool swa_participates =
      leaf_participates_in_prefix_cache(BlockType::SWA, is_decode);
  const bool kv_participates =
      leaf_participates_in_prefix_cache(BlockType::KV, is_decode);

  bool prefix_cache_on = options.enable_prefix_cache();
  // KV participates on both Prefill and Decode. SWA stays private
  // on Decode, so the KV leaf is the prefix-cache anchor there.
  const bool grouped_anchor_participates =
      std::find(options.manager_types().begin(),
                options.manager_types().end(),
                kManagerTypeBlockManagerImpl) != options.manager_types().end();
  if (prefix_cache_on && !options.manager_types().empty() &&
      !grouped_anchor_participates) {
    LOG(WARNING) << "grouped cache has no prefix-cache-capable KV; "
                    "disabling prefix cache for this instance";
    prefix_cache_on = false;
  }

  if (options.enable_linear_state()) {
    CHECK_GT(options.linear_state_num_slots(), 0)
        << "linear_state_num_slots must be set when linear state is enabled";
    // Decode offload snapshots the rolling HBM state at chunk checkpoints.
    const bool linear_prefix_cache = prefix_cache_on && linear_participates;
    CHECK_GT(options.block_size(), 0u)
        << "KV block_size must be positive for linear state";
    // Prefix cache matches on the KV block. Without it, one linear slot
    // covers the larger of the KV block and the prefill chunk.
    int32_t chunk_stride =
        SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
    if (chunk_stride <= 0) {
      chunk_stride = static_cast<int32_t>(options.block_size());
    }
    const int32_t linear_block_size =
        linear_prefix_cache
            ? static_cast<int32_t>(options.block_size())
            : std::max(static_cast<int32_t>(options.block_size()),
                       chunk_stride);
    BlockManager::Options linear_options = options;
    linear_options.num_blocks(
        static_cast<uint32_t>(options.linear_state_num_slots()));
    linear_options.block_size(linear_block_size);
    linear_options.enable_prefix_cache(linear_prefix_cache);
    linear_options.block_type(BlockType::LINEAR);
    leaves.emplace(
        BlockType::LINEAR,
        CompositeBlockManager::LeafEntry{
            maybe_concurrent(
                std::make_unique<LinearStateBlockManager>(linear_options),
                options),
            /*participates_in_admission=*/false,
            /*supports_prefix_cache=*/linear_prefix_cache});
  }

  if (options.manager_types().empty()) {
    // Normal and Qwen layouts use a single KV leaf.
    BlockManager::Options kv_opts = options;
    kv_opts.block_type(BlockType::KV);
    const bool kv_prefix_cache = prefix_cache_on && kv_participates;
    kv_opts.enable_prefix_cache(kv_prefix_cache);
    leaves.emplace(
        BlockType::KV,
        CompositeBlockManager::LeafEntry{
            maybe_concurrent(std::make_unique<BlockManagerImpl>(kv_opts),
                             options),
            /*participates_in_admission=*/true,
            /*supports_prefix_cache=*/kv_prefix_cache});
    return leaves;
  }

  const size_t n = options.manager_types().size();

  for (size_t i = 0; i < n; ++i) {
    const uint32_t type = options.manager_types()[i];
    BlockManager::Options opts = options;

    if (type == kManagerTypeBlockManagerImpl) {
      const BlockType key = BlockType::KV;
      CHECK_GT(options.num_blocks(), 0u) << "missing KV block count";
      CHECK_GT(options.block_size(), 0)
          << "KV block size must be declared by cache capacity planning";

      const bool kv_participates =
          leaf_participates_in_prefix_cache(key, is_decode);
      const bool kv_prefix_cache = prefix_cache_on && kv_participates;
      opts.block_type(key)
          .enable_prefix_cache(kv_prefix_cache)
          .hasher_type(options.hasher_type());
      // KV uses full attention (no window), so hits must form a
      // solid left-to-right prefix. The default BlockManagerImpl probe is
      // exactly right. Cross-leaf min happens in the composite.
      leaves.emplace(key,
                     CompositeBlockManager::LeafEntry{
                         maybe_concurrent(
                             std::make_unique<BlockManagerImpl>(opts), options),
                         /*participates_in_admission=*/true,
                         /*supports_prefix_cache=*/kv_prefix_cache});
    } else if (type == kManagerTypeSlidingWindowBlockManager) {
      const uint32_t swa_blocks_per_seq = options.swa_blocks_per_seq();
      CHECK_GT(swa_blocks_per_seq, 0u) << "swa_blocks_per_seq must be positive";
      CHECK_GT(options.block_size(), 0) << "block_size must be positive";
      const uint32_t sliding_window_size =
          std::max(options.sliding_window_size(), 1u);
      const uint32_t swa_total_blocks = options.swa_num_blocks();
      CHECK_GT(swa_total_blocks, 0u)
          << "swa_num_blocks must be provided by the KV cache estimator";
      const bool swa_prefix_cache = prefix_cache_on && swa_participates;
      CHECK_GT(options.swa_block_size(), 0);
      opts.num_blocks(swa_total_blocks)
          .swa_blocks_per_seq(swa_blocks_per_seq)
          .sliding_window_size(sliding_window_size)
          .block_type(BlockType::SWA)
          .enable_prefix_cache(swa_prefix_cache)
          .hasher_type(options.hasher_type());
      // SWA is not an admission leaf (pool sized by ring, not token budget)
      // but serves gap-tolerant prefix cache.
      leaves.emplace(
          BlockType::SWA,
          CompositeBlockManager::LeafEntry{
              maybe_concurrent(
                  std::make_unique<SlidingWindowBlockManager>(opts), options),
              /*participates_in_admission=*/false,
              /*supports_prefix_cache=*/swa_prefix_cache});
    } else {
      LOG(FATAL) << "Unknown manager_type " << type;
    }
  }
  const auto kv = leaves.find(BlockType::KV);
  if (kv != leaves.end()) {
    CHECK(kv->second.participates_in_admission)
        << "KV leaf must participate in admission";
  }
  return leaves;
}

CompositeBlockManager::CompositeBlockManager(
    LeafMap leaves,
    const BlockManager::Options& options)
    : BlockManager(options),
      leaves_(std::move(leaves)),
      combination_(classify_leaf_combination(leaves_)) {
  CHECK(!leaves_.empty()) << "CompositeBlockManager requires at least one leaf";
}

CompositeBlockManager::LeafCombination
CompositeBlockManager::classify_leaf_combination(const LeafMap& leaves) {
  auto has_prefix = [&](BlockType t) {
    const auto it = leaves.find(t);
    return it != leaves.end() && it->second.supports_prefix_cache;
  };
  const bool has_kv = has_prefix(BlockType::KV);
  // Decode receives the window through PD and does not probe its SWA prefix.
  // Its physical SWA dependency still selects KV/SWA recovery rules.
  const bool has_swa = leaves.contains(BlockType::SWA);
  const bool has_linear = has_prefix(BlockType::LINEAR);
  if (has_kv && has_swa) {
    CHECK(!has_linear) << "SWA_KV must not carry a LINEAR prefix leaf";
    return LeafCombination::SWA_KV;
  }
  if (has_prefix(BlockType::SWA)) {
    LOG(FATAL) << "SWA prefix cache requires a KV leaf";
  }
  if (has_kv) {
    return has_linear ? LeafCombination::FLAT_KV_LINEAR
                      : LeafCombination::FLAT_KV;
  }
  return LeafCombination::UNSUPPORTED;
}

BlockManager* CompositeBlockManager::leaf_of(BlockType type) const {
  auto it = leaves_.find(type);
  return it == leaves_.end() ? nullptr : it->second.leaf.get();
}

void CompositeBlockManager::cache_full_blocks_for_sequence(Sequence* seq) {
  if (seq == nullptr || seq->is_graph_warmup()) {
    return;
  }
  // LoRA prefix-cache isolation: seed the published block hashes with this
  // sequence's adapter id. This is the single full-block publish entry (all
  // cache_for_sequence / deallocate flush paths route through here), so the
  // guard here covers every scheduler's publish path.
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  KVCacheState& kv = seq->kv_state();

  size_t cacheable_tokens =
      std::min(seq->kv_cache_tokens_num(), seq->tokens().size());
  size_t cache_unit_size = 0;
  if (combination_ == LeafCombination::SWA_KV) {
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
          << "Cache leaf block size must divide the prefix cache "
             "unit";
      cacheable_tokens =
          std::min(cacheable_tokens, kv.num_blocks(type) * block_size);
    }
    cacheable_tokens = (cacheable_tokens / cache_unit_size) * cache_unit_size;
  }

  for (auto& [type, entry] : leaves_) {
    if (type == BlockType::EMBEDDING || type == BlockType::LINEAR) {
      continue;
    }
    if (!entry.supports_prefix_cache) {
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
    const size_t num_full = combination_ == LeafCombination::SWA_KV
                                ? cacheable_tokens / block_size
                                : publishable_tokens(*seq, leaf) / block_size;
    size_t cached = kv.num_cached_blocks(type);
    const size_t end = std::min(num_full, blocks->size());
    if (end <= cached) {
      continue;
    }

    if (combination_ == LeafCombination::SWA_KV && type == BlockType::SWA) {
      const size_t blocks_per_unit = cache_unit_size / block_size;
      const size_t blocks_per_window =
          static_cast<size_t>(leaf.options().swa_blocks_per_seq());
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
        publish_blocks(seq, leaf, type, publish_begin, unit_end);
        cached = unit_end;
      }
      continue;
    }

    publish_blocks(seq, leaf, type, cached, end);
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
  for (const auto& [type, entry] : leaves) {
    // LINEAR state is a rolling decode window. Decode/fused-decode must use
    // the live slot selected by the recurrent kernel; only prefill probes the
    // LINEAR prefix cache.
    if (type == BlockType::LINEAR && seq->stage() == SequenceStage::DECODE) {
      continue;
    }
    if (!entry.supports_prefix_cache || entry.leaf == nullptr) {
      continue;
    }
    BlockManager& leaf = *entry.leaf;
    Slice<XXH3Key> hashes;
    Slice<Block> existed;
    seq->update_block_hashes(static_cast<uint32_t>(leaf.block_size()),
                             leaf.options().hasher_type());
    hashes = seq->block_hashes(static_cast<uint32_t>(leaf.block_size()));
    if (type != BlockType::LINEAR) {
      existed = existing_state.blocks(type).slice(
          0, existing_state.shared_blocks_num(type));
    }
    probes.emplace_back(ProbeResult{
        /*type=*/type,
        /*leaf=*/&leaf,
        /*blocks=*/
        leaf.allocate_shared(seq->hash_tokens(leaf.options().hasher_type()),
                             existed,
                             seq->mm_data(),
                             hashes),
        /*block_size=*/leaf.block_size()});
  }
  return probes;
}

namespace {

using ProbeResult = CompositeBlockManager::ProbeResult;

// Trim outcome. `to_mount` feeds the shape's mount step; dropped probe blocks
// release when the trimming function returns.
struct TrimOutcome {
  std::vector<ProbeResult> to_mount;
  size_t safe_hit_tokens = 0;
};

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

// FLAT_KV: no trim; KVCacheState owns replace + exact-repeat.
TrimOutcome trim_flat_kv(std::vector<ProbeResult> probes) {
  CHECK_EQ(probes.size(), 1u) << "FLAT_KV expects a single KV probe";
  TrimOutcome out;
  out.to_mount = std::move(probes);
  return out;
}

// FLAT_KV_LINEAR: retain only a KV prefix whose token boundary has an exact
// LINEAR checkpoint.
TrimOutcome trim_flat_kv_linear(std::vector<ProbeResult> probes) {
  auto linear = take_probe(probes, BlockType::LINEAR);
  CHECK_EQ(probes.size(), 1u)
      << "FLAT_KV_LINEAR expects one KV probe (LINEAR removed above)";
  TrimOutcome out;

  ProbeResult& kv = probes.front();
  const size_t kv_block_size = kv.block_size;
  size_t safe_count = 0;
  if (linear.has_value() && kv_block_size > 0 && linear->block_size > 0) {
    const size_t linear_reach_tokens =
        linear->blocks.size() * linear->block_size;
    safe_count =
        std::min(kv.blocks.size(), linear_reach_tokens / kv_block_size);
    while (safe_count > 0) {
      const size_t safe_hit_tokens = safe_count * kv_block_size;
      if (safe_hit_tokens % linear->block_size == 0) {
        const size_t linear_index = safe_hit_tokens / linear->block_size - 1;
        if (linear_index < linear->blocks.size() &&
            linear->blocks[linear_index].is_valid()) {
          break;
        }
      }
      --safe_count;
    }
  }

  if (safe_count < kv.blocks.size()) {
    kv.blocks.resize(safe_count);
  }
  out.safe_hit_tokens = safe_count * kv_block_size;
  out.to_mount = std::move(probes);
  if (linear.has_value()) {
    if (out.safe_hit_tokens > 0) {
      const size_t source_index = out.safe_hit_tokens / linear->block_size - 1;
      // A linear model keeps only the deepest checkpoint. Logical placeholders
      // before that checkpoint must not stay on the sequence: allocate_prefill
      // allows at most two LINEAR blocks.
      decltype(linear->blocks) source_blocks(1);
      source_blocks.front() = std::move(linear->blocks[source_index]);
      out.to_mount.emplace_back(ProbeResult{linear->type,
                                            linear->leaf,
                                            std::move(source_blocks),
                                            linear->block_size});
    }
  }
  return out;
}

// SWA_KV: cross-leaf min -> largest-block clamp -> SWA tail-continuity
// (fallback in complete KV blocks) -> per-leaf trim.
TrimOutcome trim_swa_kv(std::vector<ProbeResult> probes,
                        size_t max_prefix_tokens) {
  TrimOutcome out;
  const auto swa_it =
      std::find_if(probes.begin(), probes.end(), [](const ProbeResult& probe) {
        return probe.type == BlockType::SWA;
      });
  if (swa_it == probes.end() ||
      std::none_of(swa_it->blocks.begin(),
                   swa_it->blocks.end(),
                   [](const Block& block) { return block.is_valid(); })) {
    return out;
  }

  size_t cache_unit_size = 0;
  for (const auto& p : probes) {
    if (p.type != BlockType::SWA) {
      cache_unit_size = std::max(cache_unit_size, p.block_size);
    }
  }
  CHECK_GT(cache_unit_size, 0u) << "SWA_KV trim requires a KV "
                                   "leaf with non-zero block_size";

  size_t safe_hit_tokens = std::numeric_limits<size_t>::max();
  for (const auto& p : probes) {
    safe_hit_tokens = std::min(safe_hit_tokens, p.blocks.size() * p.block_size);
  }
  safe_hit_tokens = (safe_hit_tokens / cache_unit_size) * cache_unit_size;

  // Clamp to the caller's compute boundary before validating the SWA window,
  // because the window at the boundary can be valid while the preceding
  // window has already been evicted.
  safe_hit_tokens =
      (std::min(safe_hit_tokens, max_prefix_tokens) / cache_unit_size) *
      cache_unit_size;

  // SWA attention reads the last `swa_blocks_per_seq` base blocks; a middle
  // invalid placeholder in that tail means garbage KV. Fall back in
  // KV block steps until the tail is fully valid.
  if (safe_hit_tokens > 0) {
    const size_t swa_block_size = swa_it->block_size;
    const size_t window_blocks =
        static_cast<size_t>(swa_it->leaf->options().swa_blocks_per_seq());
    const auto& swa_vector = swa_it->blocks;
    if (swa_block_size > 0 && window_blocks > 0) {
      while (safe_hit_tokens >= cache_unit_size) {
        const size_t trimmed_len = safe_hit_tokens / swa_block_size;
        // The trimmed prefix needs only the window within the sequence.
        const size_t tail_required = std::min(trimmed_len, window_blocks);
        bool tail_ok = true;
        for (size_t i = trimmed_len - tail_required; i < trimmed_len; ++i) {
          if (i >= swa_vector.size() || !swa_vector[i].is_valid()) {
            tail_ok = false;
            break;
          }
        }
        if (tail_ok) {
          break;
        }
        safe_hit_tokens -= cache_unit_size;
      }
      if (safe_hit_tokens < cache_unit_size) {
        safe_hit_tokens = 0;
      }
    }
  }

  if (safe_hit_tokens == 0) {
    return out;
  }

  out.to_mount.reserve(probes.size());
  for (auto& p : probes) {
    const size_t target_len = safe_hit_tokens / p.block_size;
    if (p.blocks.size() > target_len) {
      p.blocks.resize(target_len);
    }
    out.to_mount.emplace_back(std::move(p));
  }
  out.safe_hit_tokens = safe_hit_tokens;
  return out;
}

}  // namespace

size_t CompositeBlockManager::prefix_hit_tokens(
    const Sequence& sequence) const {
  PrefixHashCache hashes;
  return prefix_hit_tokens(sequence, hashes);
}

size_t CompositeBlockManager::prefix_hit_tokens(
    const Sequence& sequence,
    PrefixHashCache& hash_cache) const {
  if (combination_ == LeafCombination::UNSUPPORTED ||
      sequence.num_tokens() == 0) {
    return 0;
  }
  PrefixCacheAdapterIdScope adapter_scope(sequence.adapter_id());
  std::vector<ProbeResult> probes;
  probes.reserve(leaves_.size());
  for (const auto& [type, entry] : leaves_) {
    if (!entry.supports_prefix_cache || entry.leaf == nullptr) {
      continue;
    }
    const BlockManager& leaf = *entry.leaf;
    const size_t block_size = leaf.block_size();
    if (block_size == 0) {
      return 0;
    }
    const auto tokens = sequence.hash_tokens(leaf.options().hasher_type());
    const size_t token_count = type == BlockType::LINEAR && !tokens.empty()
                                   ? tokens.size() - 1
                                   : tokens.size();
    auto& hashes = hash_cache[{leaf.options().hasher_type(), block_size}];
    extend_prefix_hashes(
        leaf.options().hasher_type(),
        sequence.mm_data(),
        tokens.slice(0, token_count),
        block_size,
        num_hash_blocks(leaf.options().hasher_type(), token_count, block_size),
        hashes);
    const size_t hash_count =
        num_hash_blocks(leaf.options().hasher_type(), token_count, block_size);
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
  if (combination_ == LeafCombination::SWA_KV) {
    if (sequence.cache_allocation_mode() ==
        CacheAllocationMode::DECODE_RECEIVE) {
      auto kv = take_probe(probes, BlockType::KV);
      return kv.has_value() ? kv->blocks.size() * kv->block_size : 0;
    }
    size_t max_tokens = sequence.num_tokens() - 1;
    for (const SampleSlot& slot : sequence.sample_slots()) {
      max_tokens = std::min(
          max_tokens, slot.token_position == 0 ? 0 : slot.token_position - 1);
    }
    return trim_swa_kv(std::move(probes), max_tokens).safe_hit_tokens;
  }
  if (combination_ == LeafCombination::FLAT_KV_LINEAR) {
    return trim_flat_kv_linear(std::move(probes)).safe_hit_tokens;
  }
  const ProbeResult& probe = probes.front();
  size_t tokens = probe.blocks.size() * probe.block_size;
  if (tokens == sequence.num_tokens() && tokens > 0) {
    tokens -= probe.block_size;
  }
  return tokens;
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
  // Shared flow: probe -> trim -> mount. Trim strategy is per-shape (see
  // trim_flat_kv / trim_flat_kv_linear / trim_swa_kv).
  if (seq == nullptr || combination_ == LeafCombination::UNSUPPORTED) {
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

  TrimOutcome trimmed;
  switch (combination_) {
    case LeafCombination::FLAT_KV:
      trimmed = trim_flat_kv(std::move(probes));
      break;
    case LeafCombination::FLAT_KV_LINEAR:
      trimmed = trim_flat_kv_linear(std::move(probes));
      break;
    case LeafCombination::SWA_KV: {
      if (seq->cache_allocation_mode() == CacheAllocationMode::DECODE_RECEIVE) {
        auto kv_probe = take_probe(probes, BlockType::KV);
        CHECK(kv_probe.has_value()) << "SWA_KV expects a KV probe";
        trimmed.safe_hit_tokens =
            kv_probe->blocks.size() * kv_probe->block_size;
        trimmed.to_mount.emplace_back(std::move(*kv_probe));
        probes.clear();
        break;
      }
      size_t max_prefix_tokens =
          seq->tokens().empty() ? 0 : seq->tokens().size() - 1;
      // KV aliases do not retain hidden states needed by /v1/sample. Keep the
      // earliest selector's preceding token in the next forward.
      for (const SampleSlot& slot : seq->sample_slots()) {
        const size_t source_position =
            slot.token_position == 0 ? 0 : slot.token_position - 1;
        max_prefix_tokens = std::min(max_prefix_tokens, source_position);
      }
      trimmed = trim_swa_kv(std::move(probes), max_prefix_tokens);
      break;
    }
    case LeafCombination::UNSUPPORTED:
      return;
  }

  // FLAT_KV{,_LINEAR} let KVCacheState own replace and exact-repeat. Composite
  // layouts mount every leaf before advancing the sequence-level token count
  // once.
  switch (combination_) {
    case LeafCombination::FLAT_KV:
    case LeafCombination::FLAT_KV_LINEAR: {
      for (ProbeResult& probe : trimmed.to_mount) {
        if (probe.type == BlockType::LINEAR) {
          kv_state.mount_composite_shared(probe.type, std::move(probe.blocks));
        } else {
          kv_state.add_shared_blocks(
              probe.type, std::move(probe.blocks), seq->num_tokens());
        }
      }
      break;
    }
    case LeafCombination::SWA_KV: {
      for (ProbeResult& probe : trimmed.to_mount) {
        kv_state.mount_composite_shared(probe.type, std::move(probe.blocks));
      }
      kv_state.set_kv_cache_tokens_num(trimmed.safe_hit_tokens);
      break;
    }
    case LeafCombination::UNSUPPORTED:
      break;
  }
  kv_state.set_prefix_cache_matched();
}

void CompositeBlockManager::cache_for_sequence(Sequence* seq) {
  cache_full_blocks_for_sequence(seq);
}

void CompositeBlockManager::cache_for_sequence(Sequence* seq,
                                               size_t num_tokens) {
  // Chunked-prefill mid-step: only KV needs a token-clamped flush now;
  // SWA / KV get their flush from the pre-grow hook at the top of
  // the next allocate_sequence.
  if (seq == nullptr || seq->is_graph_warmup() ||
      combination_ == LeafCombination::UNSUPPORTED) {
    return;
  }
  // LoRA prefix-cache isolation: seed the mid-step (chunked-prefill) flush
  // hashes with this sequence's adapter id, same as the full-block path.
  PrefixCacheAdapterIdScope adapter_scope(seq->adapter_id());
  switch (combination_) {
    case LeafCombination::FLAT_KV:
    case LeafCombination::FLAT_KV_LINEAR: {
      BlockManager& kv_leaf = *leaf_of(BlockType::KV);
      KVCacheState& kv_state = seq->kv_state();
      const size_t block_size = kv_leaf.block_size();
      const BlockHasherType hasher_type = kv_leaf.options().hasher_type();
      const Slice<int32_t> tokens = seq->hash_tokens(hasher_type);
      const size_t completed_tokens = block_hash_lookahead(hasher_type) == 0
                                          ? num_tokens
                                          : kv_state.kv_cache_tokens_num();
      const size_t available_tokens_num =
          std::min({num_tokens,
                    completed_tokens,
                    kv_state.num_blocks(BlockType::KV) * block_size});
      const size_t publish_end =
          std::min(available_tokens_num / block_size,
                   num_hash_blocks(hasher_type, tokens.size(), block_size));
      const size_t publish_begin = kv_state.num_cached_blocks(BlockType::KV);
      publish_blocks(seq, kv_leaf, BlockType::KV, publish_begin, publish_end);
      break;
    }
    case LeafCombination::SWA_KV:
    case LeafCombination::UNSUPPORTED:
      break;
  }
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
    CHECK_GT(options_.block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.block_size();
    const size_t leaf_available = entry.leaf->num_available_blocks();
    available = std::min(available, leaf_available * scale);
  }
  return any_leaf ? available : 0;
}

std::vector<Block> CompositeBlockManager::allocate(size_t /*num_blocks*/) {
  NOT_IMPLEMENTED();
  return {};
}

std::optional<std::vector<Block>> CompositeBlockManager::allocate_for_sequence(
    Sequence* /*seq*/,
    size_t /*num_tokens*/) {
  NOT_IMPLEMENTED();
  return std::nullopt;
}

std::vector<Block> CompositeBlockManager::allocate_shared(
    const Slice<int32_t>& /*tokens_ids*/,
    const Slice<Block>& /*existed_shared_blocks*/,
    const MMData& /*mm_data*/,
    const Slice<XXH3Key>& /*block_hashes*/) {
  NOT_IMPLEMENTED();
  return {};
}

void CompositeBlockManager::cache(const Slice<int32_t>& /*token_ids*/,
                                  std::vector<Block>& /*blocks*/,
                                  size_t /*existed_shared_blocks_num*/,
                                  const MMData& /*mm_data*/,
                                  const Slice<XXH3Key>& /*block_hashes*/) {
  NOT_IMPLEMENTED();
}

void CompositeBlockManager::cache(const std::vector<Block>& /*blocks*/) {
  NOT_IMPLEMENTED();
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
    CHECK_GT(options_.block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.block_size();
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
    CHECK_GT(options_.block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.block_size();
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

void CompositeBlockManager::free(Block* /*block*/) {
  LOG(FATAL) << "CompositeBlockManager::free should not be called";
}

size_t CompositeBlockManager::num_total_blocks() const {
  size_t total_blocks = std::numeric_limits<size_t>::max();
  for (const auto& [type, entry] : leaves_) {
    if (!entry.participates_in_admission) {
      continue;
    }
    CHECK_GT(options_.block_size(), 0);
    CHECK_EQ(entry.leaf->block_size() % options_.block_size(), 0u);
    const size_t scale = entry.leaf->block_size() / options_.block_size();
    total_blocks =
        std::min(total_blocks, entry.leaf->num_total_blocks() * scale);
  }
  return total_blocks == std::numeric_limits<size_t>::max() ? 0 : total_blocks;
}

}  // namespace xllm
