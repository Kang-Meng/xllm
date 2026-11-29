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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/common/types.h"
#include "core/framework/multimodal/embedding_span.h"

namespace xllm {

class EmbeddingReceiveState final
    : public std::enable_shared_from_this<EmbeddingReceiveState> {
 public:
  // Spans must be sorted and nonoverlapping. Without spans, every item is
  // required.
  EmbeddingReceiveState(
      size_t item_count,
      std::string request_uid,
      std::function<void()> on_consumer_done = {},
      std::optional<std::vector<EmbeddingSpan>> embedding_spans = std::nullopt);
  const std::string& request_uid() const { return request_uid_; }
  // Largest e in [begin, end] such that [begin, e) has every embedding it
  // reads. Monotonic in readiness; returns begin after a failure.
  size_t ready_end(size_t begin, size_t end) const;
  // Keeps received embeddings readable until the returned pin is released.
  std::shared_ptr<const void> pin();
  std::optional<Status> failure() const;
  bool can_admit() const;
  void request_release();

  bool publish_ready_item(uint32_t mm_item_index);
  void publish_failure(Status status);
  // Failure prevents new pins. If any item became readable, Finish still waits
  // for consumer release and the last pin.
  bool can_finish() const;

 private:
  bool all_items_ready_locked() const;
  void unpin();

  const size_t item_count_;
  const std::optional<std::vector<EmbeddingSpan>> embedding_spans_;
  const std::string request_uid_;
  mutable std::mutex mutex_;
  std::function<void()> on_consumer_done_;
  std::unordered_set<uint32_t> ready_items_;
  std::optional<Status> failure_;
  size_t active_pins_ = 0;
  bool release_requested_ = false;
};

}  // namespace xllm
