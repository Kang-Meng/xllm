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

#include "core/framework/embedding_transfer/embedding_receive_state.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

namespace xllm {

EmbeddingReceiveState::EmbeddingReceiveState(
    size_t item_count,
    std::string request_uid,
    std::function<void()> on_consumer_done,
    std::optional<std::vector<EmbeddingSpan>> embedding_spans)
    : item_count_(item_count),
      embedding_spans_(std::move(embedding_spans)),
      request_uid_(std::move(request_uid)),
      on_consumer_done_(std::move(on_consumer_done)) {
  CHECK_GT(item_count_, 0u) << "Embedding receive requires an item";
}

std::optional<Status> EmbeddingReceiveState::failure() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failure_) {
    return failure_;
  }
  if (release_requested_) {
    return Status{StatusCode::CANCELLED, "embedding receive cancelled"};
  }
  return std::nullopt;
}

bool EmbeddingReceiveState::all_items_ready_locked() const {
  return ready_items_.size() == item_count_;
}

bool EmbeddingReceiveState::can_admit() const {
  if (embedding_spans_) {
    return true;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return all_items_ready_locked() && !failure_ && !release_requested_;
}

size_t EmbeddingReceiveState::ready_end(size_t begin, size_t end) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (failure_ || release_requested_) {
    return begin;
  }
  if (all_items_ready_locked()) {
    return end;
  }
  if (!embedding_spans_) {
    return begin;
  }
  const auto& spans = *embedding_spans_;
  const auto first_needed = std::partition_point(
      spans.begin(), spans.end(), [begin](const EmbeddingSpan& span) {
        return span.end_token <= begin;
      });
  for (auto span = first_needed; span != spans.end() && span->first_token < end;
       ++span) {
    if (!ready_items_.contains(span->mm_item_index)) {
      return std::max(begin, span->first_token);
    }
  }
  return end;
}

std::shared_ptr<const void> EmbeddingReceiveState::pin() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++active_pins_;
  }
  return std::shared_ptr<const void>(
      this,
      [self = shared_from_this()](const void* /*unused*/) { self->unpin(); });
}

void EmbeddingReceiveState::unpin() {
  std::function<void()> notify;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    CHECK_GT(active_pins_, 0u);
    if (--active_pins_ == 0 && release_requested_) {
      notify = std::move(on_consumer_done_);
    }
  }
  if (notify) {
    notify();
  }
}

void EmbeddingReceiveState::request_release() {
  std::function<void()> notify;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (release_requested_) {
      return;
    }
    release_requested_ = true;
    if (active_pins_ == 0) {
      notify = std::move(on_consumer_done_);
    }
  }
  if (notify) {
    notify();
  }
}

bool EmbeddingReceiveState::can_finish() const {
  std::lock_guard<std::mutex> lock(mutex_);
  // A failure can bypass consumer release only if no item was ever readable.
  return active_pins_ == 0 &&
         (release_requested_ || (failure_ && ready_items_.empty()));
}

bool EmbeddingReceiveState::publish_ready_item(uint32_t mm_item_index) {
  std::lock_guard<std::mutex> lock(mutex_);
  ready_items_.insert(mm_item_index);
  return all_items_ready_locked();
}

void EmbeddingReceiveState::publish_failure(Status status) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!failure_) {
    failure_ = std::move(status);
  }
}

}  // namespace xllm
