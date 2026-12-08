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

#include "core/framework/observability/batch_observation.h"

#include <iomanip>
#include <random>
#include <sstream>

namespace xllm {

uint64_t batch_log_producer_id() {
  static const uint64_t id = [] {
    std::random_device entropy;
    return std::uniform_int_distribution<uint64_t>(1)(entropy);
  }();
  return id;
}

const char* batch_stage_name(BatchStage stage) {
  switch (stage) {
    case BatchStage::DECODE:
      return "decode";
    case BatchStage::PREFILL:
      return "prefill";
    case BatchStage::MIXED:
      return "mixed";
  }
  return "unknown";
}

BatchStage classify_batch_stage(int64_t prefill_sequences,
                                int64_t decode_sequences) {
  if (prefill_sequences == 0 && decode_sequences == 0) {
    return BatchStage::DECODE;
  }
  if (decode_sequences == 0) {
    return BatchStage::PREFILL;
  }
  if (prefill_sequences == 0) {
    return BatchStage::DECODE;
  }
  return BatchStage::MIXED;
}

std::string BatchObservation::format_dispatch_line() const {
  std::ostringstream stream;
  stream << "event=batch_step_dispatched producer_id="
         << batch_log_producer_id() << " batch_id=" << batch_id
         << " dp_rank=" << dp_rank << " stage=" << batch_stage_name(stage)
         << " requests=" << request_count << " sequences=" << sequence_count
         << " scheduled_tokens=" << total_tokens()
         << " prefill_sequences=" << prefill_sequences
         << " decode_sequences=" << decode_sequences
         << " prefill_tokens=" << prefill_tokens
         << " decode_tokens=" << decode_tokens
         << " prefix_cache_hit_tokens=" << prefix_cache_hit_tokens;
  if (sequence_count > static_cast<int64_t>(kMaxLoggedMembers)) {
    stream << " omitted_members=" << sequence_count - kMaxLoggedMembers;
  }
  stream << " dispatch_ns=" << scheduled_at_ns;
  // Each member carries its dispatch index so completion can be joined to
  // the original physical batch even when result processing reorders beams.
  for (const auto& member : dispatched_sequences) {
    if (member.batch_sequence_index >= kMaxLoggedMembers) {
      break;
    }
    stream << " member[" << member.batch_sequence_index
           << "]={request=" << std::quoted(member.request_id)
           << ",sequence=" << std::quoted(member.sequence_id)
           << ",slot=" << member.sequence_slot
           << ",uid=" << std::quoted(member.request_uid);
    if (member.attempt_seq) {
      stream << ",attempt=" << *member.attempt_seq;
    }
    if (member.receive_to_first_dispatch_ns) {
      stream << ",receive_to_first_dispatch_ns="
             << *member.receive_to_first_dispatch_ns;
    }
    stream << ",stage=" << (member.prefill ? "prefill" : "decode")
           << ",tokens=" << member.tokens
           << ",device_kv=" << member.device_kv_tokens
           << ",prefix_cache=" << member.prefix_cache_tokens << '}';
  }
  return stream.str();
}

std::string BatchObservation::format_completion_line(
    size_t missed_sequences) const {
  std::ostringstream stream;
  // Report the complete footprint even when only a prefix was logged.
  stream << "event=batch_step_completed producer_id=" << batch_log_producer_id()
         << " batch_id=" << batch_id << " dp_rank=" << dp_rank
         << " stage=" << batch_stage_name(stage)
         << " requests=" << request_count << " sequences=" << sequence_count
         << " scheduled_tokens=" << total_tokens()
         << " elapsed_ms=" << std::fixed << std::setprecision(3)
         << static_cast<double>(elapsed_ns()) / 1'000'000.0
         << " dispatch_ns=" << scheduled_at_ns
         << " reclaim_ns=" << finished_at_ns;
  if (stage == BatchStage::MIXED) {
    stream << " prefill_sequences=" << prefill_sequences
           << " decode_sequences=" << decode_sequences
           << " prefill_tokens=" << prefill_tokens
           << " decode_tokens=" << decode_tokens;
  }
  if (prefix_cache_hit_tokens != 0 && stage != BatchStage::DECODE) {
    stream << " prefix_cache_hit_tokens=" << prefix_cache_hit_tokens;
  }
  if (missed_sequences != 0) {
    stream << (sequence_count > static_cast<int64_t>(kMaxLoggedMembers)
                   ? " missed_displayed_sequences="
                   : " missed_sequences=")
           << missed_sequences;
  }
  return stream.str();
}

}  // namespace xllm
