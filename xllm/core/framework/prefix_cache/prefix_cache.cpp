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

#include "prefix_cache.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <algorithm>
#include <optional>
#include <thread>

#include "core/framework/multimodal/mm_data.h"
#include "prefix_cache_journal.h"

namespace xllm {

PrefixCache::~PrefixCache() {
  Node* node = lru_lst_.get_first();
  while (!lru_lst_.is_last(node)) {
    Node* next = lru_lst_.remove_node(node);
    if (node->block.is_valid() && node->block.ref_count() == 1) {
      release_evictable_slot();
    }
    if (node->block.is_valid()) {
      blocks_by_id_.erase(node->block.id());
    }
    delete node;
    node = next;
  }
  cached_blocks_.clear();
  blocks_by_id_.clear();
  num_blocks_ = 0;
}

bool PrefixCache::update_evictable(const Block* block) {
  if (block == nullptr || block->id() < 0) {
    return false;
  }
  const bool resident = blocks_by_id_.find(block->id()) != blocks_by_id_.end();
  if (resident && block->ref_count() == 1) {
    ++num_evictable_;
  }
  return resident;
}

void PrefixCache::release_evictable_slot() {
  // update_evictable() counts a resident only after the owning manager drops
  // the last external alias. Unit tests that construct a PrefixCache beside
  // the manager never make that call, so the counter stays zero and there is
  // no slot to release.
  if (num_evictable_ == 0) {
    return;
  }
  --num_evictable_;
}

std::vector<uint8_t> PrefixCache::probe(const Slice<XXH3Key>& hashes) const {
  std::vector<uint8_t> hits;
  hits.reserve(hashes.size());
  for (const auto& hash : hashes) {
    const auto iter = cached_blocks_.find(hash);
    const bool hit =
        iter != cached_blocks_.end() && iter->second->block.is_valid();
    if (!hit) {
      break;
    }
    hits.emplace_back(/*value=*/1);
  }
  return hits;
}

std::vector<Block> PrefixCache::match(const Slice<int32_t>& token_ids,
                                      const Slice<Block>& existed_shared_blocks,
                                      const MMData& mm_data,
                                      const Slice<XXH3Key>& block_hashes) {
  return match_prefix_blocks<false>(
      token_ids, existed_shared_blocks, mm_data, block_hashes);
}

template <bool allow_sparse_hits>
std::vector<Block> PrefixCache::match_prefix_blocks(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes) {
  const size_t n_blocks = num_hash_blocks(
      options_.num_lookahead_tokens(), token_ids.size(), options_.block_size());
  if (n_blocks == 0) {
    return {};
  }
  total_blocks_.fetch_add(n_blocks);

  const size_t start_block = std::min(existed_shared_blocks.size(), n_blocks);
  std::vector<Block> blocks;
  blocks.reserve(n_blocks);
  blocks.insert(blocks.end(),
                existed_shared_blocks.begin(),
                existed_shared_blocks.begin() + start_block);

  DNodeList node_list;
  std::vector<Node*> matched_nodes;
  [[maybe_unused]] size_t keep = start_block;
  [[maybe_unused]] size_t valid_hits = start_block;
  if constexpr (allow_sparse_hits) {
    matched_nodes.resize(n_blocks, nullptr);
    valid_hits = std::count_if(blocks.begin(),
                               blocks.end(),
                               [](const Block& b) { return b.is_valid(); });
  }
  auto match_block = [&](const XXH3Key& hash) {
    const auto it = cached_blocks_.find(hash);
    if (it == cached_blocks_.end()) {
      if constexpr (allow_sparse_hits) {
        blocks.emplace_back();
      }
      return allow_sparse_hits;
    }
    Node* node = it->second;
    if (node->block.is_valid() && node->block.ref_count() == 1) {
      release_evictable_slot();
    }
    blocks.emplace_back(node->block);
    if constexpr (allow_sparse_hits) {
      keep = blocks.size();
      matched_nodes[keep - 1] = node;
      ++valid_hits;
    } else {
      lru_lst_.remove_node(node);
      node_list.push_front(node);
    }
    return true;
  };

  if (block_hashes.size() >= n_blocks) {
    for (size_t b = start_block; b < n_blocks; ++b) {
      if (!match_block(block_hashes[b])) {
        break;
      }
    }
  } else if (start_block < n_blocks) {
    XXH3Key chain_hash = start_block == 0
                             ? XXH3Key{}
                             : XXH3Key(existed_shared_blocks[start_block - 1]
                                           .get_immutable_hash_value());
    BlockHasher hasher(token_ids,
                       mm_data,
                       options_.block_size(),
                       options_.num_lookahead_tokens());
    for (size_t b = start_block; b < n_blocks; ++b) {
      hasher.compute(b, chain_hash);
      if (!match_block(chain_hash)) {
        break;
      }
    }
  }

  while (!node_list.is_empty()) {
    lru_lst_.push_back(node_list.pop_front());
  }
  if constexpr (allow_sparse_hits) {
    blocks.resize(keep);
    const size_t tail = std::max<size_t>(1, options_.tail_block_num());
    size_t end = keep;
    size_t contiguous = 0;
    for (size_t i = keep; i > 0; --i) {
      if (!blocks[i - 1].is_valid()) {
        end = i - 1;
        contiguous = 0;
        continue;
      }
      if (++contiguous == std::min(end, tail)) {
        for (size_t j = end - contiguous; j < end; ++j) {
          if (matched_nodes[j] != nullptr) {
            lru_lst_.move_back(matched_nodes[j]);
          }
        }
        break;
      }
    }
    matched_blocks_.fetch_add(valid_hits);
  } else {
    matched_blocks_.fetch_add(blocks.size());
  }
  return blocks;
}

template std::vector<Block> PrefixCache::match_prefix_blocks<true>(
    const Slice<int32_t>&,
    const Slice<Block>&,
    const MMData&,
    const Slice<XXH3Key>&);

size_t PrefixCache::insert(const Slice<int32_t>& token_ids,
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

  const bool use_precomputed = block_hashes.size() >= n_blocks;
  XXH3Key token_hash_key;
  std::optional<BlockHasher> hasher;
  if (!use_precomputed) {
    hasher.emplace(token_ids,
                   mm_data,
                   options_.block_size(),
                   options_.num_lookahead_tokens());
    if (existed_shared_blocks_num != 0) {
      token_hash_key.set(
          blocks[existed_shared_blocks_num - 1].get_immutable_hash_value());
    }
  }

  for (size_t block_idx = existed_shared_blocks_num; block_idx < n_blocks;
       ++block_idx) {
    if (hasher) {
      hasher->compute(block_idx, token_hash_key);
    } else {
      token_hash_key = block_hashes[block_idx];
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

      PrefixCacheJournal::instance()->publish_stored(token_hash_key,
                                                     options_.block_type());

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

size_t PrefixCache::insert(Slice<Block> blocks) {
  const int64_t now = absl::ToUnixMicros(absl::Now());
  DNodeList node_list;
  XXH3Key token_hash_key;

  for (size_t i = 0; i < blocks.size(); i++) {
    if (!blocks[i].is_valid()) {
      continue;
    }
    token_hash_key.set(blocks[i].get_immutable_hash_value());

    auto iter = cached_blocks_.find(token_hash_key);
    if (iter != cached_blocks_.end()) {
      iter->second->last_access_time = now;

      lru_lst_.remove_node(iter->second);
      node_list.push_front(iter->second);
    } else {
      // A new hash must name a block that is not already registered under
      // another hash. One physical block, one chain key.
      CHECK(blocks_by_id_.find(blocks[i].id()) == blocks_by_id_.end())
          << "Duplicate block id " << blocks[i].id();
      Node* new_node = new Node();

      new_node->block = blocks[i];
      new_node->last_access_time = now;

      PrefixCacheJournal::instance()->publish_stored(token_hash_key,
                                                     options_.block_type());

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));
      blocks_by_id_.insert(new_node->block.id());

      num_blocks_++;
    }
  }

  while (!node_list.is_empty()) {
    Node* node = node_list.pop_front();
    lru_lst_.push_back(node);
  }
  return blocks.size() * options_.block_size();
}

size_t PrefixCache::evict(size_t n_blocks) {
  if (num_blocks_ == 0 || lru_lst_.is_empty()) {
    return 0;
  }

  size_t evict_count = 0;
  Node* iter_node = lru_lst_.get_first();
  while (evict_count < n_blocks) {
    if (lru_lst_.is_last(iter_node)) {
      break;
    }

    if (iter_node->block.is_shared()) {  // in use
      iter_node = iter_node->next;

      continue;
    }

    Node* del_node = iter_node;

    iter_node = lru_lst_.remove_node(del_node);

    XXH3Key token_hash_key(del_node->block.get_immutable_hash_value());

    release_evictable_slot();
    blocks_by_id_.erase(del_node->block.id());
    cached_blocks_.erase(token_hash_key);

    PrefixCacheJournal::instance()->publish_removed(token_hash_key,
                                                    options_.block_type());

    delete del_node;
    ++evict_count;
    --num_blocks_;
  }
  return evict_count;
}

}  // namespace xllm
