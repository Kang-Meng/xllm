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

#pragma once

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "framework/kv_cache_transfer/prefetch_result.h"

namespace xllm {

// Blocks beyond a worker's contiguous hit prefix, checked for existence after
// the stream closes. This includes blocks read in the last batch after a miss
// that are not usable as a prefix. Presence is per rank, not a global measure
// of reusable KV or recomputed tokens.
class PrefetchTailProbe final {
 public:
  // First block of the tail after a batch starting at block_begin: the first
  // miss, or the block after the batch when every block hit. Only the first
  // block_count entries of block_hits are real blocks.
  static size_t tail_begin(size_t block_begin,
                           const std::vector<uint8_t>& block_hits,
                           size_t block_count) {
    CHECK_LE(block_count, block_hits.size());
    const auto end =
        block_hits.begin() + static_cast<std::ptrdiff_t>(block_count);
    const auto miss =
        std::find(block_hits.begin(), end, static_cast<uint8_t>(0));
    return block_begin + static_cast<size_t>(miss - block_hits.begin());
  }

  // Blocks in [begin_block, request.block_count()) form the tail; a begin_block
  // past the end yields an empty tail.
  PrefetchTailProbe(const StoragePrefetchRequest& request, size_t begin_block) {
    const size_t total = request.block_count();
    const size_t begin = std::min(begin_block, total);
    transfers_.assign(
        request.blocks.begin() + static_cast<std::ptrdiff_t>(begin),
        request.blocks.end());
  }

  size_t block_count() const { return transfers_.size(); }

  std::vector<BlockTransferInfo>& transfers() { return transfers_; }

  // present holds one entry per transfers() element.
  std::optional<size_t> count_present_blocks(
      const std::vector<uint8_t>& present) const {
    if (present.size() != transfers_.size()) {
      LOG(ERROR) << "Invalid prefetch probe result size: " << present.size()
                 << ", expected: " << transfers_.size();
      return std::nullopt;
    }
    return static_cast<size_t>(std::count_if(
        present.begin(), present.end(), [](uint8_t hit) { return hit != 0; }));
  }

 private:
  std::vector<BlockTransferInfo> transfers_;
};

}  // namespace xllm
