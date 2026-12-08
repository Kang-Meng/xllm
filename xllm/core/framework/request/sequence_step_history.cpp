/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/framework/request/sequence_step_history.h"

#include <algorithm>
#include <tuple>

namespace xllm {

SequenceStepHistory::Priority SequenceStepHistory::priority(
    const SequenceStepRecord& step) {
  if (step.prefill) {
    return Priority::PREFILL;
  }
  if (step.restart || step.got_real_result == false ||
      step.device_kv_tokens != step.scheduler_kv_tokens) {
    return Priority::EXCEPTION;
  }
  return Priority::DECODE;
}

bool SequenceStepHistory::prefer(const Entry& left, const Entry& right) {
  // Protect the Prefill/Decode boundary within the ordinary Decode quota.
  const auto key = [](const Entry& entry) {
    const Priority rank = priority(entry.step);
    return std::make_tuple(
        rank, rank == Priority::DECODE && entry.starts_decode, entry.ordinal);
  };
  return key(left) > key(right);
}

void SequenceStepHistory::retain(const Entry& entry) {
  const bool ordinary = priority(entry.step) == Priority::DECODE;
  if (retained_.size() < kMaxRecords &&
      (!ordinary || retained_decode_ < kMaxOrdinaryDecodeRecords)) {
    retained_.push_back(entry);
  } else {
    if (!prefer(entry, retained_.front())) {
      return;
    }
    retained_decode_ -= priority(retained_.front().step) == Priority::DECODE;
    std::pop_heap(retained_.begin(), retained_.end(), prefer);
    retained_.back() = entry;
  }
  retained_decode_ += ordinary;
  std::push_heap(retained_.begin(), retained_.end(), prefer);
}

void SequenceStepHistory::record(const SequenceStepRecord& step) {
  std::lock_guard<std::mutex> guard(mutex_);
  if (pending_size_ == pending_.size()) {
    // Keep an outstanding entry eligible for a later reclaim as long as it
    // fits the retained budget, even if a caller advances without its ACK.
    retain(pending_.front());
    pending_.front() = pending_.back();
    --pending_size_;
  }
  const Priority rank = priority(step);
  observed_prefill_ += rank == Priority::PREFILL;
  observed_exception_ += rank == Priority::EXCEPTION;
  if (!first_dispatch_at_ns_.has_value()) {
    first_dispatch_at_ns_ = step.scheduled_at_ns;
  }
  pending_[pending_size_++] = {
      step,
      observed_++,
      !step.prefill &&
          (previous_prefill_ || step.receive_to_first_dispatch_ns.has_value())};
  previous_prefill_ = step.prefill;
}

void SequenceStepHistory::add_speculative_tokens(uint64_t batch_id,
                                                 int64_t accepted,
                                                 int64_t proposed) {
  std::lock_guard<std::mutex> guard(mutex_);
  // An overlapping forward can return after a newer dispatch. Match the
  // producing batch even when reclaim has already moved it into retention.
  const auto update = [&](auto begin, auto end) {
    const auto it = std::find_if(begin, end, [batch_id](const Entry& entry) {
      return entry.step.batch_id == batch_id;
    });
    if (it == end) {
      return false;
    }
    it->step.speculative_accepted += accepted;
    it->step.speculative_proposed += proposed;
    return true;
  };
  if (!update(pending_.begin(), pending_.begin() + pending_size_)) {
    update(retained_.begin(), retained_.end());
  }
}

void SequenceStepHistory::mark_reclaimed(
    Entry& entry,
    bool got_real_result,
    std::optional<int64_t> batch_elapsed_ns) {
  // Each batch contributes its actual outcome once, even if reclaim is
  // repeated. Intrinsic exceptions already counted at dispatch stay counted.
  if (entry.step.got_real_result.has_value()) {
    return;
  }
  const bool ordinary = priority(entry.step) == Priority::DECODE;
  entry.step.got_real_result = got_real_result;
  entry.step.batch_elapsed_ns = batch_elapsed_ns;
  observed_exception_ += ordinary && !got_real_result;
}

void SequenceStepHistory::reclaim(uint64_t batch_id,
                                  bool got_real_result,
                                  std::optional<int64_t> batch_elapsed_ns) {
  std::lock_guard<std::mutex> guard(mutex_);
  for (size_t index = 0; index < pending_size_; ++index) {
    auto& entry = pending_[index];
    if (entry.step.batch_id == batch_id) {
      mark_reclaimed(entry, got_real_result, batch_elapsed_ns);
      retain(entry);
      if (index == 0 && pending_size_ == pending_.size()) {
        pending_.front() = pending_.back();
      }
      --pending_size_;
      return;
    }
  }
  const auto it = std::find_if(
      retained_.begin(), retained_.end(), [batch_id](const Entry& entry) {
        return entry.step.batch_id == batch_id;
      });
  if (it == retained_.end()) {
    return;
  }
  const Priority previous = priority(it->step);
  mark_reclaimed(*it, got_real_result, batch_elapsed_ns);
  if (previous != priority(it->step)) {
    --retained_decode_;
    std::make_heap(retained_.begin(), retained_.end(), prefer);
  }
}

SequenceStepHistorySnapshot SequenceStepHistory::snapshot() const {
  std::lock_guard<std::mutex> guard(mutex_);
  auto selected = retained_;
  selected.insert(
      selected.end(), pending_.begin(), pending_.begin() + pending_size_);
  std::sort(selected.begin(), selected.end(), prefer);
  size_t kept = 0;
  size_t ordinary = 0;
  uint64_t prefill = 0;
  uint64_t exception = 0;
  for (const Entry& entry : selected) {
    const Priority rank = priority(entry.step);
    ordinary += rank == Priority::DECODE;
    if (kept == kMaxRecords || ordinary > kMaxOrdinaryDecodeRecords) {
      break;
    }
    ++kept;
    prefill += rank == Priority::PREFILL;
    exception += rank == Priority::EXCEPTION;
  }
  selected.resize(kept);
  std::sort(
      selected.begin(), selected.end(), [](const Entry& a, const Entry& b) {
        return a.ordinal < b.ordinal;
      });
  SequenceStepHistorySnapshot snapshot;
  snapshot.first_dispatch_at_ns = first_dispatch_at_ns_;
  snapshot.steps.reserve(kept);
  for (const Entry& entry : selected) {
    snapshot.steps.push_back(entry.step);
  }
  snapshot.dropped_steps = observed_ - kept;
  snapshot.dropped_prefill_steps = observed_prefill_ - prefill;
  snapshot.dropped_exception_steps = observed_exception_ - exception;
  return snapshot;
}

}  // namespace xllm
