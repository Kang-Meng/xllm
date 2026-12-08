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

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "observability.pb.h"

namespace brpc {
class Controller;
}  // namespace brpc

namespace xllm {

// Defined in core/framework/request/request_timing.h; only referenced here.
struct RequestTimingSnapshot;
// Defined in batch_observation.h; only referenced here.
struct BatchObservation;

// Per-request aggregation of Sequence::num_scheduled(), computed by the
// request at terminal time. A request with n>1 sequences sees one count per
// sequence; the batch layout (which dp rank a sequence landed on, how many
// siblings shared the same batch) never changes these numbers.
struct SequenceScheduleSummary {
  size_t sequence_count = 0;
  uint64_t steps_total = 0;
  uint64_t steps_max = 0;
  uint64_t steps_min = 0;
  // Normal-step breakdown of steps_total by the stage each step computed
  // (Sequence::stage()). The three sum to steps_total; a step that re-prefills
  // after preemption still counts as prefill/chunked.
  uint64_t steps_prefill = 0;
  uint64_t steps_chunked_prefill = 0;
  uint64_t steps_decode = 0;
  // Count sequences that restart prefill with empty KV after a prior step.
  // Each restart has one reason; unclassified restarts count as KV loss.
  uint64_t reschedules = 0;
  uint64_t reschedules_pause = 0;
  uint64_t reschedules_kv_capacity = 0;
  uint64_t reschedules_beam_allocate_failed = 0;
  uint64_t reschedules_kv_lost = 0;
  // Speculative decoding totals summed over this request's sequences.
  // Request-level SpeculativeTokenStats already aggregates the same numbers,
  // but it is shared by every sequence; these are the per-sequence sum, so a
  // sequence with no acceptance is visible as such.
  int64_t speculative_accepted_total = 0;
  int64_t speculative_proposed_total = 0;
  // Request shape as the engine saw it. These answer "what did the caller ask
  // for" (input size, output budget, streaming) next to the step numbers that
  // answer "what did it cost". Log fields only -- never metric labels.
  uint64_t prompt_tokens = 0;
  uint64_t max_tokens = 0;
  bool stream = false;
  // Preemption signals recorded for this request.
  uint64_t preemptions = 0;
  // Prefix cache reuse across this request's sequences. `total` sums each
  // sequence's own hit, so for n>1 (beam/best-of) it counts the shared prefix
  // once per sequence; `max` matches Request::num_prefix_cache_tokens(), the
  // single-sequence view.
  uint64_t prefix_cache_tokens_total = 0;
  uint64_t prefix_cache_tokens_max = 0;
  // Preformatted, bounded recent-step detail (only populated for requests
  // that opted into Debug Level 3); empty otherwise.
  std::string recent_steps;
};

// Request-scoped correlation and diagnostic counters shared from ingress
// through completion. Timing snapshots are read from RequestTiming.
class RequestObservationCollector final {
 public:
  // Reuse trusted Service identity and detail settings. For direct HTTP,
  // generate local identity, use a valid traceparent when available, and cap
  // requested detail. X-Return-Trace overrides the body opt-in. The controller
  // may be null.
  static std::shared_ptr<RequestObservationCollector> resolve(
      std::optional<proto::RequestObservationContext> wire_context,
      const brpc::Controller* controller,
      bool trust_wire_context = true,
      uint32_t max_trace_level = 2);

  const proto::RequestObservationContext& context() const { return context_; }

  // Record this request's scheduled tokens and prefill participation once per
  // DP-rank batch.
  void record_batch_participation(const BatchObservation& batch,
                                  int64_t request_tokens,
                                  bool any_prefill_sequence);
  // Count reclaimed and missed sequence results once per request and batch.
  // elapsed_ns spans dispatch to batch completion and can overlap other steps.
  void record_batch_completion(int64_t elapsed_ns,
                               int64_t reclaimed,
                               int64_t missed);

  // Freeze the local request's participation and reclaim counters together
  // for terminal consumers. The scheduler calls this before handing output
  // to another thread.
  proto::EngineBatchSummary snapshot_batch_summary() const;

  // Format a bounded terminal summary from borrowed timing and counter snapshots.
  std::string format_summary(const RequestTimingSnapshot& timing,
                             const SequenceScheduleSummary& schedule) const;

 private:
  proto::RequestObservationContext context_;
  // Batch participation, aggregated from BatchObservation over the request's
  // lifetime. Counts one entry per (request, dp-rank batch), so a request with
  // several sequences in the same batch still records one step for it.
  std::atomic<uint64_t> batch_steps_{0};
  std::atomic<uint64_t> prefill_steps_{0};
  std::atomic<uint64_t> batch_tokens_total_{0};
  std::atomic<uint64_t> batch_sequence_sum_{0};
  std::atomic<uint64_t> max_batch_sequences_{0};
  std::atomic<uint64_t> last_batch_id_{0};
  std::atomic<int64_t> last_batch_dp_rank_{-1};
  std::atomic<uint64_t> last_batch_sequences_{0};
  std::atomic<int32_t> last_batch_stage_{0};
  // Completion side, folded once per (request, batch) at reclaim time. Kept
  // separate from batch_steps_ because they are counted at different points:
  // the batch a request is still in flight in has been dispatched but not yet
  // reclaimed when the request terminates.
  std::atomic<uint64_t> batch_completions_{0};
  std::atomic<uint64_t> batch_elapsed_total_ns_{0};
  std::atomic<uint64_t> reclaimed_results_{0};
  std::atomic<uint64_t> missed_results_{0};
};

}  // namespace xllm
