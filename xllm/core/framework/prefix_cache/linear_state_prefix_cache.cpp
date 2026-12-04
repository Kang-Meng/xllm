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

#include "linear_state_prefix_cache.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <memory>
#include <optional>

namespace xllm {

std::vector<uint8_t> LinearStatePrefixCache::probe(
    const Slice<XXH3Key>& hashes) const {
  std::vector<uint8_t> hits;
  hits.reserve(hashes.size());
  for (const auto& hash : hashes) {
    const auto iter = cached_blocks_.find(hash);
    const bool hit =
        iter != cached_blocks_.end() && iter->second->block.is_valid();
    hits.emplace_back(hit ? 1 : 0);
  }
  while (!hits.empty() && hits.back() == 0) {
    hits.pop_back();
  }
  return hits;
}

std::vector<Block> LinearStatePrefixCache::match(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes) {
  return match_prefix_blocks<true>(
      token_ids, existed_shared_blocks, mm_data, block_hashes);
}

size_t LinearStatePrefixCache::insert(const Slice<int32_t>& token_ids,
                                      std::vector<Block>& blocks,
                                      size_t existed_shared_blocks_num,
                                      const MMData& mm_data,
                                      const Slice<XXH3Key>& block_hashes) {
  const size_t n_blocks =
      std::min(num_hash_blocks(options_.num_lookahead_tokens(),
                               token_ids.size(),
                               options_.block_size()),
               blocks.size());

  if (n_blocks <= existed_shared_blocks_num) {
    return n_blocks * options_.block_size();
  }
  const int64_t now = absl::ToUnixMicros(absl::Now());

  DNodeList node_list;

  // Slid-out SWA blocks have no digest to seed the fallback chain.
  const bool use_precomputed = block_hashes.size() >= n_blocks;
  XXH3Key token_hash_key{};
  std::optional<BlockHasher> hasher;
  if (!use_precomputed) {
    hasher.emplace(token_ids,
                   mm_data,
                   options_.block_size(),
                   options_.num_lookahead_tokens());
    for (size_t b = 0; b < existed_shared_blocks_num; ++b) {
      hasher->compute(b, token_hash_key);
    }
  }
  for (size_t block_idx = existed_shared_blocks_num; block_idx < n_blocks;
       ++block_idx) {
    if (hasher) {
      hasher->compute(block_idx, token_hash_key);
    } else {
      token_hash_key = block_hashes[block_idx];
    }
    // Skip invalid placeholders (e.g. SWA slid-out slots): the chain-hash
    // cursor has already advanced above, but there is no physical block to
    // stamp or emplace here.
    if (!blocks[block_idx].is_valid()) {
      continue;
    }
    blocks[block_idx].set_hash_value(token_hash_key.data);

    auto iter = cached_blocks_.find(token_hash_key);
    if (iter != cached_blocks_.end()) {
      iter->second->last_access_time = now;

      lru_lst_.remove_node(iter->second);
      node_list.push_front(iter->second);
    } else {
      // A new hash must name a block that is not already registered under
      // another hash. One physical block, one chain key.
      CHECK(blocks_by_id_.find(blocks[block_idx].id()) == blocks_by_id_.end())
          << "Duplicate block id " << blocks[block_idx].id();
      Node* new_node = new Node();

      new_node->block = blocks[block_idx];
      new_node->last_access_time = now;

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));
      blocks_by_id_.insert(new_node->block.id());

      num_blocks_++;
    }
  }

  const size_t n_tokens = n_blocks * options_.block_size();
  while (!node_list.is_empty()) {
    Node* node = node_list.pop_front();
    lru_lst_.push_back(node);
  }
  return n_tokens;
}

}  // namespace xllm
