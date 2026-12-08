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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace xllm {

struct SequenceStepBatchFootprint {
  int64_t total_tokens = 0;
  int64_t sequence_count = 0;
  int64_t request_count = 0;
  int64_t prefill_sequences = 0;
  int64_t decode_sequences = 0;
  int64_t prefill_tokens = 0;
  int64_t decode_tokens = 0;
};

// Dispatch fields are sampled before forward. The scheduler adds the original
// batch's reclaim outcome once available.
struct SequenceStepRecord {
  uint64_t batch_id = 0;
  int64_t dp_rank = -1;
  int32_t tokens = 0;
  // Device KV can include a shared prefix and earlier work by this request.
  int32_t device_kv_tokens = 0;
  int32_t prefix_cache_tokens = 0;
  // Logical cursor includes device, host and selected restore candidates.
  int32_t scheduler_kv_tokens = 0;
  // Draft tokens verified for this sequence in the original physical batch.
  int64_t speculative_accepted = 0;
  int64_t speculative_proposed = 0;
  bool prefill = false;
  bool restart = false;
  std::optional<bool> got_real_result;
  // The same observation provides the original batch totals and dispatch
  // timestamp. Reclaim adds a duration using that observation's clock.
  std::optional<int64_t> scheduled_at_ns;
  std::optional<int64_t> batch_elapsed_ns;
  std::optional<SequenceStepBatchFootprint> batch_footprint;
  std::optional<int64_t> receive_to_first_dispatch_ns;
};

struct SequenceStepHistorySnapshot {
  std::vector<SequenceStepRecord> steps;
  std::optional<int64_t> first_dispatch_at_ns;
  uint64_t dropped_steps = 0;
  uint64_t dropped_prefill_steps = 0;
  uint64_t dropped_exception_steps = 0;
};

// A single retention budget shared by Prefill, exceptional Decode and
// ordinary Decode. The scheduler owns mutations. A mutex allows the terminal
// logger to copy a consistent view while overlap reclaims the final batch.
class SequenceStepHistory final {
 public:
  static constexpr size_t kMaxRecords = 128;
  static constexpr size_t kMaxOrdinaryDecodeRecords = 32;

  void record(const SequenceStepRecord& step);
  void add_speculative_tokens(uint64_t batch_id,
                              int64_t accepted,
                              int64_t proposed);
  void reclaim(uint64_t batch_id,
               bool got_real_result,
               std::optional<int64_t> batch_elapsed_ns = std::nullopt);
  SequenceStepHistorySnapshot snapshot() const;

 private:
  // Overlap can dispatch the next step before reclaiming the previous one.
  // Stage both until their outcome is known so a newly missed Decode step
  // can compete for priority even when the ordinary Decode window is full.
  static constexpr size_t kPendingDispatches = 2;

  enum class Priority { DECODE, EXCEPTION, PREFILL };
  struct Entry {
    SequenceStepRecord step;
    uint64_t ordinal = 0;
    bool starts_decode = false;
  };

  static Priority priority(const SequenceStepRecord& step);
  static bool prefer(const Entry& left, const Entry& right);

  // Called with mutex_ held. The heap front is the first eviction candidate.
  void retain(const Entry& entry);
  void mark_reclaimed(Entry& entry,
                      bool got_real_result,
                      std::optional<int64_t> batch_elapsed_ns);

  mutable std::mutex mutex_;
  std::vector<Entry> retained_;
  std::array<Entry, kPendingDispatches> pending_{};
  size_t pending_size_ = 0;
  size_t retained_decode_ = 0;
  // Keep one stable time origin even when the first record is trimmed.
  std::optional<int64_t> first_dispatch_at_ns_;
  bool previous_prefill_ = false;
  uint64_t observed_ = 0;
  uint64_t observed_prefill_ = 0;
  uint64_t observed_exception_ = 0;
};

}  // namespace xllm
