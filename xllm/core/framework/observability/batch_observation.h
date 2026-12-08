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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xllm {

enum class BatchStage : uint8_t {
  DECODE = 0,
  PREFILL = 1,
  MIXED = 2,
};

const char* batch_stage_name(BatchStage stage);

// Batch IDs restart with the Engine process. Use this ID when merging logs
// across Engine processes or hosts. Zero is reserved for unsampled inputs.
uint64_t batch_log_producer_id();

BatchStage classify_batch_stage(int64_t prefill_sequences,
                                int64_t decode_sequences);

// Value-only identity captured at dispatch. Beam selection may replace
// Sequence objects before reclaim, so tracing must not retain their pointers.
struct SequenceStepIdentity {
  std::string request_id;
  std::string sequence_id;
  size_t sequence_slot = 0;
  uint64_t batch_sequence_index = 0;
  bool prefill = false;
  int64_t tokens = 0;
  int32_t device_kv_tokens = 0;
  int32_t prefix_cache_tokens = 0;
  std::string request_uid;
  std::optional<uint64_t> attempt_seq;
  std::optional<int64_t> receive_to_first_dispatch_ns;
};

// Dispatch snapshot for one DP-rank batch. Retain it until reclaim so logs
// and per-request counters refer to the same batch and original membership.
class BatchObservation final {
 public:
  static constexpr size_t kMaxLoggedMembers = 32;
  bool log_physical_batch = false;
  uint64_t batch_id = 0;
  int64_t dp_rank = -1;
  int64_t sequence_count = 0;
  int64_t request_count = 0;
  int64_t prefill_sequences = 0;
  int64_t decode_sequences = 0;
  int64_t prefill_tokens = 0;
  int64_t decode_tokens = 0;
  // Prefix cache hits among this batch's sequences: the sum of each member
  // sequence's Sequence::num_prefix_cache_tokens(). This is reused work, not
  // computed work, so it is never part of prefill_tokens/decode_tokens.
  int64_t prefix_cache_hit_tokens = 0;
  BatchStage stage = BatchStage::DECODE;
  // Steady-clock nanoseconds taken when the batch was handed to the engine.
  int64_t scheduled_at_ns = 0;

  // Stamped when the original batch's result is processed.
  int64_t finished_at_ns = 0;

  // Sampled physical prefix and budgeted L3 members in dispatch order.
  // Result processing can replace sequences before reclaim.
  std::vector<SequenceStepIdentity> dispatched_sequences;

  int64_t total_tokens() const { return prefill_tokens + decode_tokens; }

  int64_t elapsed_ns() const {
    return finished_at_ns > scheduled_at_ns ? finished_at_ns - scheduled_at_ns
                                            : 0;
  }

  std::string format_dispatch_line() const;
  // Missing and unsuccessful results within the displayed physical prefix.
  std::string format_completion_line(size_t missed_sequences) const;
};

}  // namespace xllm
