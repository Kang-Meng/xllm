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

#include "framework/encoder_cache/encoder_cache.h"

#include <glog/logging.h>

#include <utility>

namespace xllm {

EncoderCache::EncoderCache(int64_t max_size) : max_size_(max_size) {
  CHECK_GE(max_size, 0) << "EncoderCache max_size must be non-negative";
}

std::optional<torch::Tensor> EncoderCache::lookup(const XXH3Key& key) {
  EntryMap::iterator it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }

  touch(it);
  return it->second.tensor;
}

std::optional<torch::Tensor> EncoderCache::insert(const XXH3Key& key,
                                                  torch::Tensor embedding) {
  return insert(key, std::move(embedding), /*share_storage=*/false);
}

std::optional<torch::Tensor> EncoderCache::insert_read_only(
    const XXH3Key& key,
    torch::Tensor embedding) {
  const bool share_storage = embedding.defined() && embedding.is_contiguous() &&
                             embedding.storage_offset() == 0 &&
                             embedding.storage().nbytes() == embedding.nbytes();
  return insert(key, std::move(embedding), share_storage);
}

std::optional<torch::Tensor> EncoderCache::insert(const XXH3Key& key,
                                                  torch::Tensor embedding,
                                                  bool share_storage) {
  if (!embedding.defined() || embedding.numel() == 0) {
    return std::nullopt;
  }
  EntryMap::iterator it = entries_.find(key);
  if (it != entries_.end()) {
    touch(it);
    return it->second.tensor;
  }

  const int64_t size = static_cast<int64_t>(embedding.nbytes());
  if (size > max_size_) {
    return std::nullopt;
  }

  torch::Tensor owned =
      share_storage ? std::move(embedding) : embedding.clone();
  evict_until_fit(size);

  lru_keys_.push_back(key);
  entries_.emplace(key, Entry{owned, size, std::prev(lru_keys_.end())});
  current_size_ += size;
  return owned;
}

void EncoderCache::clear() {
  entries_.clear();
  lru_keys_.clear();
  current_size_ = 0;
}

void EncoderCache::touch(EntryMap::iterator it) {
  lru_keys_.splice(lru_keys_.end(), lru_keys_, it->second.lru_it);
}

void EncoderCache::erase(EntryMap::iterator it) {
  current_size_ -= it->second.size;
  lru_keys_.erase(it->second.lru_it);
  entries_.erase(it);
}

void EncoderCache::evict_until_fit(int64_t size) {
  while (!lru_keys_.empty() && current_size_ + size > max_size_) {
    const XXH3Key& evict_key = lru_keys_.front();
    EntryMap::iterator it = entries_.find(evict_key);
    CHECK(it != entries_.end());
    erase(it);
  }
}

MMSideOutputCache::MMSideOutputCache(int64_t max_size) : max_size_(max_size) {
  CHECK_GE(max_size, 0) << "MMSideOutputCache max_size must be non-negative";
}

std::optional<MMSideOutputCache::SideOutput> MMSideOutputCache::lookup(
    const XXH3Key& key) {
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  lru_keys_.splice(lru_keys_.end(), lru_keys_, it->second.lru_it);
  return it->second.output;
}

void MMSideOutputCache::insert(const XXH3Key& key,
                               torch::Tensor ids,
                               torch::Tensor conf) {
  // Empty but defined IDs are valid for all-blank CTC output.
  if (!ids.defined() || !conf.defined() || max_size_ == 0) {
    return;
  }
  if (entries_.find(key) != entries_.end()) {
    return;
  }

  int64_t size = static_cast<int64_t>(ids.nbytes() + conf.nbytes());
  if (size > max_size_) {
    return;
  }
  // Own the tensors even when the incoming tensors are already on CPU.
  ids = ids.cpu().contiguous().clone();
  conf = conf.cpu().contiguous().clone();
  while (!lru_keys_.empty() && current_size_ + size > max_size_) {
    auto it = entries_.find(lru_keys_.front());
    CHECK(it != entries_.end());
    current_size_ -= it->second.size;
    entries_.erase(it);
    lru_keys_.pop_front();
  }
  lru_keys_.push_back(key);
  entries_.emplace(key,
                   Entry{SideOutput{std::move(ids), std::move(conf)},
                         size,
                         std::prev(lru_keys_.end())});
  current_size_ += size;
}

void MMSideOutputCache::clear() {
  entries_.clear();
  lru_keys_.clear();
  current_size_ = 0;
}

}  // namespace xllm
