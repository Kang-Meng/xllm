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

#include <torch/torch.h>

#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>

#include "util/hash_util.h"

namespace xllm {

class EncoderCache {
 public:
  explicit EncoderCache(int64_t max_size);
  ~EncoderCache() = default;

  std::optional<torch::Tensor> lookup(const XXH3Key& key);
  // Both inserts return the cached tensor, or nullopt when it is not cached.
  std::optional<torch::Tensor> insert(const XXH3Key& key,
                                      torch::Tensor embedding);
  // The caller keeps the output read-only. Views of larger storage are copied
  // so the cache budget counts the bytes kept alive by the entry.
  std::optional<torch::Tensor> insert_read_only(const XXH3Key& key,
                                                torch::Tensor embedding);
  void clear();

 private:
  using LruList = std::list<XXH3Key>;

  struct Entry {
    torch::Tensor tensor;
    int64_t size = 0;
    LruList::iterator lru_it;
  };

  using EntryMap = std::
      unordered_map<XXH3Key, Entry, FixedStringKeyHash, FixedStringKeyEqual>;

  std::optional<torch::Tensor> insert(const XXH3Key& key,
                                      torch::Tensor embedding,
                                      bool share_storage);
  void touch(EntryMap::iterator it);
  void erase(EntryMap::iterator it);
  void evict_until_fit(int64_t size);

  int64_t max_size_ = 0;
  int64_t current_size_ = 0;
  LruList lru_keys_;
  EntryMap entries_;
};

// Stores CTC side outputs independently of the encoder embedding cache.
class MMSideOutputCache final {
 public:
  using SideOutput = std::pair<torch::Tensor, torch::Tensor>;

  explicit MMSideOutputCache(int64_t max_size);
  std::optional<SideOutput> lookup(const XXH3Key& key);
  void insert(const XXH3Key& key, torch::Tensor ids, torch::Tensor conf);
  void clear();

 private:
  using LruList = std::list<XXH3Key>;

  struct Entry {
    SideOutput output;
    int64_t size = 0;
    LruList::iterator lru_it;
  };

  using EntryMap = std::
      unordered_map<XXH3Key, Entry, FixedStringKeyHash, FixedStringKeyEqual>;

  int64_t max_size_ = 0;
  int64_t current_size_ = 0;
  LruList lru_keys_;
  EntryMap entries_;
};

}  // namespace xllm
