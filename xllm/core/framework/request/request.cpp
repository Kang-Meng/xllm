/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/request/request.h"

#include <absl/strings/ascii.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "api_service/call.h"
#include "core/common/instance_name.h"
#include "core/common/metrics.h"
#include "core/framework/config/service_config.h"
#include "core/framework/observability/batch_observation.h"
#include "core/framework/request/sequence.h"
#include "core/util/env_var.h"
#include "core/util/log_field.h"
#include "core/util/timer.h"

namespace xllm {
namespace {

// Write optional fields directly into the log stream without allocating a
// concatenated string. The label includes its separator.
class OptionalLogField final {
 public:
  OptionalLogField(std::string_view label, std::string_view value)
      : label_(label), value_(value) {}

  friend std::ostream& operator<<(std::ostream& stream,
                                  const OptionalLogField& field) {
    if (!field.value_.empty()) {
      stream << field.label_ << field.value_;
    }
    return stream;
  }

 private:
  std::string_view label_;
  std::string_view value_;
};

OptionalLogField optional_field(std::string_view label,
                                std::string_view value) {
  return OptionalLogField(label, value);
}

int64_t clamped_token_count(uint64_t tokens) {
  return static_cast<int64_t>(std::min<uint64_t>(
      tokens, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
}

bool complete(const RequestTimingSample& sample) {
  // Constructed snapshots, including wire imports, can bypass span().
  // Revalidate complete samples at the recorder boundary.
  return sample.valid && !sample.partial && sample.milliseconds.has_value() &&
         std::isfinite(*sample.milliseconds) && *sample.milliseconds >= 0 &&
         *sample.milliseconds * 1000.0 <
             static_cast<double>(std::numeric_limits<int64_t>::max()) &&
         sample.reason == RequestTimingReason::COMPLETE;
}

const char* skipped_sample_reason(const RequestTimingSample& sample) {
  return sample.reason == RequestTimingReason::MISSING_START ? "missing_start"
         : sample.reason == RequestTimingReason::MISSING_END ? "missing_end"
         : sample.reason == RequestTimingReason::UNKNOWN_BOUNDARY
             ? "unknown_boundary"
         : sample.reason == RequestTimingReason::INTERRUPTED ? "interrupted"
                                                             : "invalid_sample";
}

const char* segment_exclusion(const RequestTimingSample& sample,
                              const char* exclusion) {
  return exclusion != nullptr || complete(sample)
             ? exclusion
             : skipped_sample_reason(sample);
}

void observe(bvar::LatencyRecorder& recorder,
             const RequestTimingSample& sample,
             const char* phase = nullptr,
             const char* exclusion = nullptr) {
  if (exclusion == nullptr && complete(sample)) {
    recorder << static_cast<int64_t>(*sample.milliseconds * 1000.0);
  } else if (phase != nullptr) {
    const char* reason =
        exclusion != nullptr ? exclusion : skipped_sample_reason(sample);
    bvar::Adder<int64_t>* counter =
        MULTI_COUNTER_xllm_request_phase_skipped_total.get_stats(
            {phase, reason});
    if (counter != nullptr) {
      *counter << 1;
    }
  }
}

void observe(bvar::LatencyRecorder* recorder,
             const RequestTimingSample& sample,
             const char* phase,
             const char* exclusion) {
  if (recorder != nullptr) {
    observe(*recorder, sample, phase, exclusion);
  }
}

}  // namespace

void observe_request_ttft_metric(const RequestTimingSnapshot& snapshot,
                                 bool single_output) {
  if (single_output && !snapshot.pd_local) {
    observe(HISTOGRAM_xllm_request_ttft_microseconds, snapshot.server_ttft);
  }
}

void observe_request_phase_metrics(const RequestTimingSnapshot& snapshot,
                                   bool single_output,
                                   uint64_t num_generation_tokens,
                                   const char* exclusion) {
  if (!snapshot.terminal) {
    return;
  }
  if (exclusion == nullptr && !single_output) {
    exclusion = "unsupported_output";
  }
  if (snapshot.pd_local) {
    // An original P request has no local Decode segment to sample or skip.
    if (!snapshot.pd_imported) {
      return;
    }
    const RequestTimingSample tpot =
        request_pd_tpot_sample(snapshot, num_generation_tokens);
    if (exclusion == nullptr) {
      if (!snapshot.pd_decode_tokens_at_start.has_value()) {
        exclusion = "missing_start";
      } else if (num_generation_tokens <= *snapshot.pd_decode_tokens_at_start) {
        exclusion = "no_local_tokens";
      }
    }
    // No local output means no Decode segment. Validate the raw span before
    // TPOT division so overflow cannot be hidden by the token denominator.
    const char* decode_exclusion =
        segment_exclusion(snapshot.pd_decode_time, exclusion);
    observe(MULTI_HISTOGRAM_xllm_pd_request_queue_microseconds.get_stats(
                {"decode"}),
            snapshot.pd_queued_time,
            "pd_decode_queue",
            decode_exclusion);
    observe(MULTI_HISTOGRAM_xllm_pd_request_decode_microseconds.get_stats(
                {"decode"}),
            snapshot.pd_decode_time,
            "pd_decode",
            decode_exclusion);
    observe(
        MULTI_HISTOGRAM_xllm_pd_request_tpot_microseconds.get_stats({"decode"}),
        tpot,
        "pd_tpot",
        decode_exclusion);
    return;
  }
  observe(HISTOGRAM_xllm_request_queue_microseconds,
          snapshot.queued_time,
          "queue",
          exclusion);
  observe(HISTOGRAM_xllm_request_prefill_microseconds,
          snapshot.prefill_time,
          "prefill",
          exclusion);
  if (exclusion == nullptr && num_generation_tokens == 1) {
    exclusion = "single_token";
  }
  observe(HISTOGRAM_xllm_request_decode_microseconds,
          snapshot.decode_time,
          "decode",
          exclusion);
  observe(HISTOGRAM_xllm_request_tpot_microseconds,
          request_tpot_sample(snapshot, num_generation_tokens),
          "tpot",
          exclusion);
}

void observe_request_pd_prefill_metrics(const RequestTimingSnapshot& snapshot,
                                        bool single_output,
                                        const char* exclusion) {
  if (!snapshot.pd_local || snapshot.pd_imported) {
    return;
  }
  if (exclusion == nullptr && !single_output) {
    exclusion = "unsupported_output";
  }
  // Prefill completes before generation terminal. Publish at the first
  // confirmed core result; later handoff success is a different boundary.
  observe(
      MULTI_HISTOGRAM_xllm_pd_request_queue_microseconds.get_stats({"prefill"}),
      snapshot.queued_time,
      "pd_prefill_queue",
      segment_exclusion(snapshot.prefill_time, exclusion));
  observe(MULTI_HISTOGRAM_xllm_pd_request_prefill_microseconds.get_stats(
              {"prefill"}),
          snapshot.prefill_time,
          "pd_prefill",
          exclusion);
}

Request::Request(
    const std::string& request_id,
    const std::string& x_request_id,
    const std::string& x_request_time,
    RequestState state,
    const std::string& service_request_id,
    const std::string& source_xservice_addr,
    RateLimiter* rate_limiter,
    std::shared_ptr<RequestObservationCollector> observation_collector)
    : RequestBase(request_id,
                  x_request_id,
                  x_request_time,
                  service_request_id,
                  source_xservice_addr,
                  rate_limiter,
                  std::move(observation_collector)),
      state_(std::move(state)) {
  if (!state_.timing) {
    state_.timing = std::make_shared<RequestTiming>();
  }
  create_sequences_group();
  if (rate_limiter != nullptr) {
    begin_inflight();
  }
}

Request::~Request() {
  end_inflight();
  release_embedding_receive();
  if (!VLOG_IS_ON(1)) {
    return;
  }
  const RequestTokenCounts counts = request_tokens_.snapshot();
  if (counts.enabled) {
    VLOG(1) << "record_type: request_token_summary, request_id: " << request_id_
            << ", service_request_id: " << service_request_id_
            << ", input_tokens: " << counts.input_tokens
            << ", output_tokens: " << counts.output_tokens;
  }
}

void Request::create_sequences_group() {
  SequenceParams sequence_params;
  sequence_params.seq_capacity = state_.seq_capacity;
  sequence_params.skip_special_tokens = state_.skip_special_tokens;
  sequence_params.include_stop_str_in_output =
      state_.include_stop_str_in_output;
  sequence_params.echo = state_.echo;
  sequence_params.logprobs = state_.logprobs;
  sequence_params.n = state_.n;
  sequence_params.best_of = state_.best_of;
  sequence_params.streaming = state_.stream;
  sequence_params.collect_core_output_times =
      state_.stream && supports_single_output_timing() &&
      ServiceConfig::get_instance().enable_per_request_metrics();
  sequence_params.enable_schedule_overlap = state_.enable_schedule_overlap;
  sequence_params.is_graph_warmup = state_.is_graph_warmup;
  sequence_params.bos_token_id = state_.bos_token_id;
  sequence_params.request_id = request_id_;
  sequence_params.adapter_id = state_.adapter_id;
  sequence_params.sample_slots = &(state_.sample_slots);
  sequence_params.sampling_param = &(state_.sampling_param);
  sequence_params.stopping_checker = &(state_.stopping_checker);
  sequence_params.json_object_grammar = state_.json_object_grammar;
  sequence_params.constraint_machine = state_.constraint_machine;
  sequence_params.xgrammar_constraint = state_.xgrammar_constraint;
  sequence_params.json_reasoning_enabled = state_.json_reasoning_enabled;
  sequence_params.request_failure_state = failure_state_;
  sequence_params.speculative_metrics = state_.speculative_metrics;
  sequence_params.speculative_token_stats = speculative_token_stats_;
  sequence_params.request_timing = state_.timing;
  sequences_group_ =
      std::make_unique<SequencesGroup>(state_.prompt,
                                       state_.prompt_tokens,
                                       state_.input_embedding,
                                       state_.mm_data,
                                       std::move(sequence_params));
}

bool Request::finished() const {
  return error_status().has_value() || sequences_group_->finished();
}

std::optional<Status> Request::error_status() const {
  return pd_decode_preempted() ? pd_decode_preemption_error()
                               : failure_state_->status;
}

bool Request::expand_sequences(bool share_prefix) {
  if (!sequences_group_->expand_sequences(share_prefix)) {
    return false;
  }
  set_sequence_embedding_receive_state();
  return true;
}

void Request::reset() {
  // These blocks never entered a forward, so they must not be published.
  // Sequence::reset drops the aliases without the pool's prefix-cache flush.
  for (const auto& sequence : sequences()) {
    if (sequence != nullptr) {
      sequence->reset();
    }
  }
}

void Request::record_token_admission() {
  if (state_.is_graph_warmup) {
    return;
  }
  if (offline()) {
    if (!offline_input_length_observed_.exchange(true,
                                                 std::memory_order_relaxed)) {
      HISTOGRAM_OBSERVE(num_prompt_tokens_per_request,
                        clamped_token_count(state_.prompt_tokens.size()));
    }
    return;
  }
  bool first_admission = false;
  const uint64_t delta =
      request_tokens_.admit(state_.prompt_tokens.size(), &first_admission);
  COUNTER_ADD(request_input_tokens_total, delta);
  if (first_admission) {
    HISTOGRAM_OBSERVE(num_prompt_tokens_per_request,
                      clamped_token_count(delta));
  }
  if (delta > 0) {
    VLOG(1) << "record_type: request_tokens, request_id: " << request_id_
            << ", event: admission, input_delta: " << delta
            << ", output_delta: 0";
  }
}

void Request::enable_forwarded_token_output() {
  request_tokens_.forward(state_.stream);
}

void Request::confirm_upstream_output(uint64_t tokens) {
  if (!request_tokens_.confirm_upstream_output(tokens)) {
    LOG(WARNING) << "Invalid Prefill token confirmation for single-token PD "
                    "handoff, request_id: "
                 << request_id_ << ", confirmed_output_tokens: " << tokens;
  }
}

void Request::begin_inflight() {
  if (offline() || state_.is_graph_warmup) {
    return;
  }
  std::lock_guard<std::mutex> lock(inflight_metrics_mutex_);
  if (!inflight_started_ && !inflight_ended_) {
    inflight_started_ = true;
    COUNTER_engine_inflight_requests << 1;
  }
}

void Request::end_inflight() {
  std::lock_guard<std::mutex> lock(inflight_metrics_mutex_);
  if (!inflight_ended_) {
    inflight_ended_ = true;
    if (inflight_started_) {
      COUNTER_engine_inflight_requests << -1;
    }
  }
}

void Request::record_token_output(const RequestOutput& output, bool submitted) {
  const bool offline_lengths = offline() && !state_.is_graph_warmup;
  if (!request_tokens_.enabled() && !offline_lengths) {
    return;
  }
  if (output.cancelled || (output.status.has_value() && !output.status->ok()) ||
      (!state_.stream && output.finished_on_prefill_instance)) {
    return;
  }
  const bool per_sequence_submission = output.token_submission_tracked;
  if (!per_sequence_submission) {
    // Custom/batch callbacks acknowledge the whole output via their bool.
    // Successfully submitting an error response is not a token submission.
    if (!submitted || (state_.call_.has_value() &&
                       state_.call_.value()->has_response_error())) {
      return;
    }
  }
  if (offline_lengths) {
    // Offline generation contributes request lengths, not online Token/s.
    // A streaming terminal may contain no deltas or usage; non-streaming
    // snapshots contain the complete selected candidates.
    const bool terminal_success =
        terminal_outcome_.load(std::memory_order_relaxed) ==
        RequestTerminalOutcome::SUCCESS;
    if (!output.finished || !terminal_success || !submitted ||
        output.finished_on_prefill_instance ||
        output_length_observed_.load(std::memory_order_relaxed) ||
        (per_sequence_submission &&
         !std::all_of(output.outputs.begin(),
                      output.outputs.end(),
                      [](const SequenceOutput& sequence) {
                        return sequence.token_submission_confirmed;
                      }))) {
      return;
    }
    uint64_t tokens = 0;
    if (state_.stream) {
      if (output.usage.has_value()) {
        if (output.usage->num_generated_tokens < 0) {
          return;
        }
        tokens = static_cast<uint64_t>(output.usage->num_generated_tokens);
      } else {
        // Successful terminal generation has stopped. Match final usage's
        // sequence totals, excluding uncommitted overlap placeholders.
        for (const auto& sequence : sequences()) {
          tokens += sequence->num_committed_generated_tokens();
        }
      }
    } else {
      for (const SequenceOutput& sequence : output.outputs) {
        tokens += sequence.generated_token_count;
      }
    }
    if (!output_length_observed_.exchange(true, std::memory_order_relaxed)) {
      HISTOGRAM_OBSERVE(num_generated_tokens_per_request,
                        clamped_token_count(tokens));
    }
    return;
  }
  // HTTP streaming acknowledges each sequence separately. A later write may
  // return false without invalidating earlier confirmed deltas.
  token_progress_buf_.clear();
  token_progress_buf_.reserve(output.outputs.size());
  for (const SequenceOutput& sequence : output.outputs) {
    if (per_sequence_submission && !sequence.token_submission_confirmed) {
      continue;
    }
    token_progress_buf_.emplace_back(
        OutputTokenProgress{sequence.index, sequence.generated_token_count});
  }
  const uint64_t delta = request_tokens_.commit(token_progress_buf_);
  COUNTER_ADD(request_output_tokens_total, delta);
  // Final dispatch follows terminal ownership and earlier serialized deltas.
  // Sample after accounting, never from the still-advancing Sequence state.
  const bool terminal_success =
      terminal_outcome_.load(std::memory_order_relaxed) ==
      RequestTerminalOutcome::SUCCESS;
  if (output.finished && terminal_success && submitted &&
      !output.finished_on_prefill_instance &&
      !output_length_observed_.load(std::memory_order_relaxed)) {
    const std::optional<uint64_t> tokens = confirmed_output_tokens();
    const bool all_confirmed =
        !per_sequence_submission ||
        std::all_of(output.outputs.begin(),
                    output.outputs.end(),
                    [](const SequenceOutput& sequence) {
                      return sequence.token_submission_confirmed;
                    });
    const bool complete_stream_length =
        !state_.stream ||
        (tokens.has_value() && output.usage.has_value() &&
         output.usage->num_generated_tokens >= 0 &&
         *tokens == static_cast<uint64_t>(output.usage->num_generated_tokens));
    if (tokens.has_value() && all_confirmed && complete_stream_length &&
        !output_length_observed_.exchange(true, std::memory_order_relaxed)) {
      HISTOGRAM_OBSERVE(num_generated_tokens_per_request,
                        clamped_token_count(*tokens));
    }
  }
  if (delta > 0) {
    VLOG(10) << "record_type: request_tokens, request_id: " << request_id_
             << ", event: submission, input_delta: 0, output_delta: " << delta;
  }
}

// Nested timing locks always follow timing_metrics_mutex_ -> RequestTiming's
// mutex_. Timing methods release their lock before any callback into Request.
void Request::update_timing_after_execution(bool generation_terminal) {
  if (state_.is_graph_warmup) {
    return;
  }
  const bool terminal = generation_terminal && finished();
  const bool prefill =
      !generation_terminal && state_.timing->has_generated_token() &&
      !pd_prefill_metrics_observed_.load(std::memory_order_acquire);
  if (!terminal && !prefill && !cancelled() && !error_status().has_value()) {
    return;
  }
  // Recheck under the same lock used to publish cancellation.
  std::lock_guard<std::mutex> lock(timing_metrics_mutex_);
  if (cancelled() || error_status().has_value()) {
    state_.timing->update_from_finished_request(/*generation_complete=*/false);
    observe_terminal_timing_locked(cancelled() ? "cancelled" : "failed");
    return;
  }
  if (terminal) {
    state_.timing->update_from_finished_request(/*generation_complete=*/true);
    observe_terminal_timing_locked(/*exclusion=*/nullptr);
  } else if (!pd_prefill_metrics_observed_.load(std::memory_order_relaxed)) {
    observe_request_pd_prefill_metrics(state_.timing->snapshot(),
                                       supports_single_output_timing());
    pd_prefill_metrics_observed_.store(true, std::memory_order_release);
  }
}

void Request::observe_terminal_timing_locked(const char* exclusion) {
  if (phase_metrics_observed_ || state_.is_graph_warmup) {
    return;
  }
  const RequestTimingSnapshot snapshot = state_.timing->snapshot();
  const bool single_output =
      supports_single_output_timing() && sequences().size() == 1;
  if (snapshot.pd_local && !snapshot.pd_imported) {
    if (!pd_prefill_metrics_observed_.exchange(true,
                                               std::memory_order_acq_rel)) {
      observe_request_pd_prefill_metrics(snapshot, single_output, exclusion);
    }
  } else {
    observe_request_phase_metrics(
        snapshot,
        single_output,
        single_output ? sequences().front()->num_committed_generated_tokens()
                      : 0,
        exclusion);
  }
  phase_metrics_observed_ = true;
}

void Request::record_timing_failure(const Status& status) {
  std::lock_guard<std::mutex> lock(timing_metrics_mutex_);
  state_.timing->update_from_finished_request(/*generation_complete=*/false);
  observe_terminal_timing_locked(
      status.code() == StatusCode::CANCELLED ? "cancelled" : "failed");
}

bool Request::supports_single_output_timing() const {
  return state_.n == 1 && state_.best_of == 1 && !check_beam_search() &&
         state_.sample_slots.empty() && !state_.sampling_param.is_embeddings &&
         !state_.is_graph_warmup;
}

RequestTimingSnapshot Request::timing_snapshot() const {
  // RequestTiming synchronizes its sampled fields; this read-only view is
  // safe without an additional lock.
  return state_.timing->snapshot();
}

std::optional<RequestSpeculativeMetricsSnapshot>
Request::speculative_metrics_snapshot() const {
  const std::shared_ptr<RequestSpeculativeMetrics> metrics =
      state_.speculative_metrics;
  if (!metrics) {
    return std::nullopt;
  }
  return metrics->snapshot();
}

bool Request::record_server_first_token(RequestTiming::TimePoint observed_at) {
  if (cancelled() || error_status().has_value() ||
      !state_.sample_slots.empty() || state_.sampling_param.is_embeddings ||
      state_.is_graph_warmup || state_.timing->has_observed_token() ||
      !state_.timing->has_generated_token()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(timing_metrics_mutex_);
  // The lock-free checks are hints; recheck before publishing a sample.
  if (cancelled() || error_status().has_value() ||
      !state_.timing->has_generated_token() ||
      state_.timing->has_observed_token()) {
    return false;
  }
  state_.timing->record_first_token_observed(observed_at);
  const RequestTimingSnapshot snapshot = state_.timing->snapshot(observed_at);
  // Unlike the single-output vLLM comparison cohort below, this metric is
  // once per Request, including n/best_of. Never publish an unfinished wait
  // as TTFT. PD is complete only on the original ingress after handoff ACK.
  if (snapshot.server_ttft.valid && !snapshot.server_ttft.partial &&
      snapshot.server_ttft.milliseconds.has_value()) {
    HISTOGRAM_OBSERVE(server_time_to_first_token_latency_milliseconds,
                      static_cast<int64_t>(*snapshot.server_ttft.milliseconds));
  }
  observe_request_ttft_metric(snapshot, supports_single_output_timing());
  return snapshot.server_ttft.valid;
}

void Request::set_upstream_latency_seconds(double upstream_latency_seconds) {
  const double latency_offset = upstream_latency_seconds - elapsed_seconds();
  end_to_end_latency_offset_seconds_ =
      std::max(end_to_end_latency_offset_seconds_, latency_offset);
}

double Request::end_to_end_latency_seconds() const {
  return elapsed_seconds() + end_to_end_latency_offset_seconds_;
}

RequestTerminalOutcome Request::claim_terminal_outcome(
    const std::optional<Status>& status) {
  RequestTerminalOutcome outcome = RequestTerminalOutcome::NONE;
  StatusCode terminal_code = StatusCode::OK;
  if (status.has_value() && !status->ok()) {
    terminal_code = status->code();
    outcome = terminal_code == StatusCode::CANCELLED
                  ? RequestTerminalOutcome::CANCELLED
                  : RequestTerminalOutcome::FAILURE;
  } else if (cancelled()) {
    outcome = RequestTerminalOutcome::CANCELLED;
    terminal_code = StatusCode::CANCELLED;
  } else if (finished()) {
    outcome = RequestTerminalOutcome::SUCCESS;
  }
  if (outcome == RequestTerminalOutcome::NONE) {
    return outcome;
  }
  RequestTerminalOutcome expected = RequestTerminalOutcome::NONE;
  if (!terminal_outcome_.compare_exchange_strong(
          expected, outcome, std::memory_order_relaxed)) {
    return RequestTerminalOutcome::NONE;
  }
  if (!offline() && !state_.is_graph_warmup) {
    record_request_status(terminal_code);
  }
  end_inflight();
  if (outcome != RequestTerminalOutcome::SUCCESS) {
    record_timing_failure(Status(terminal_code));
  }
  return outcome;
}

namespace {

// The Collector formats its local aggregate. The terminal log adds correlation
// presence and marks the dispatch-time coverage visible to log consumers.
void log_request_observation_summary(
    const std::string& request_id,
    const RequestObservationCollector& collector,
    const RequestTimingSnapshot& timing,
    const SequenceScheduleSummary& schedule) {
  const proto::RequestCorrelation& correlation =
      collector.context().correlation();
  VLOG(2) << collector.format_summary(timing, schedule)
          << ", request_id: " << encode_log_field(request_id)
          << ", batch_attribution_scope: observed_steps"
          << (correlation.has_attempt_seq()
                  ? ", attempt_seq: " +
                        std::to_string(correlation.attempt_seq())
                  : "");
}

}  // namespace

void Request::log_terminal_statistic(RequestTerminalOutcome outcome,
                                     const Status& status,
                                     double total_latency) {
  // Client-side cancellation can leave the output status OK. Normalize the
  // terminal log without changing the status sent to the caller.
  const Status logged_status =
      (outcome == RequestTerminalOutcome::CANCELLED && status.ok())
          ? Status(StatusCode::CANCELLED, "Cancelled")
          : status;
  const char* outcome_name =
      outcome == RequestTerminalOutcome::SUCCESS     ? "success"
      : outcome == RequestTerminalOutcome::CANCELLED ? "cancelled"
                                                     : "failure";
  LOG(INFO) << "record_type: request_terminal, request_id: " << request_id_
            << optional_field(", x-request-id: ", x_request_id_)
            << ", outcome: " << outcome_name
            << ", status_code: " << static_cast<int32_t>(logged_status.code())
            << optional_field(", x-request-time: ", x_request_time_);
  if (VLOG_IS_ON(1) && observation_context()) {
    const auto& ids = observation_context()->correlation();
    VLOG(1) << "event=request_finished request_uid=" << ids.request_uid()
            << " request_id=" << request_id_
            << (ids.has_attempt_seq()
                    ? " attempt_seq=" + std::to_string(ids.attempt_seq())
                    : "")
            << " stream=" << state_.stream
            << " elapsed_ms=" << total_latency * 1000;
  }
  if (VLOG_IS_ON(2) && observation_collector_ != nullptr) {
    // Sum per-sequence dispatch counts; a batch can contain multiple siblings.
    SequenceScheduleSummary schedule;
    schedule.preemptions = num_preemptions();
    uint64_t steps_min = std::numeric_limits<uint64_t>::max();
    // Bounded detail dump: at most kTerminalDumpSequences sequences and
    // kTerminalDumpSteps steps each, so the terminal line stays readable.
    constexpr size_t kTerminalDumpSequences = 4;
    constexpr size_t kTerminalDumpSteps = 8;
    size_t sequence_index = 0;
    for (const auto& seq : sequences()) {
      if (seq == nullptr) {
        continue;
      }
      const uint64_t steps = seq->num_scheduled();
      ++schedule.sequence_count;
      schedule.steps_total += steps;
      schedule.steps_max = std::max(schedule.steps_max, steps);
      steps_min = std::min(steps_min, steps);
      schedule.steps_prefill += seq->num_scheduled_prefill();
      schedule.steps_chunked_prefill += seq->num_scheduled_chunked_prefill();
      schedule.steps_decode += seq->num_scheduled_decode();
      schedule.reschedules += seq->num_rescheduled();
      schedule.reschedules_pause +=
          seq->num_rescheduled(PreemptionReason::PAUSE);
      schedule.reschedules_kv_capacity +=
          seq->num_rescheduled(PreemptionReason::KV_CAPACITY);
      schedule.reschedules_beam_allocate_failed +=
          seq->num_rescheduled(PreemptionReason::BEAM_ALLOCATE_FAILED);
      schedule.reschedules_kv_lost +=
          seq->num_rescheduled(PreemptionReason::KV_LOST);
      schedule.speculative_accepted_total += seq->speculative_accepted_tokens();
      schedule.speculative_proposed_total += seq->speculative_proposed_tokens();
      // Request shape: max across sequences so a beam/best_of request reports
      // the same input size and output budget it would have as a single
      // sequence, not a multiple of them.
      schedule.prompt_tokens =
          std::max<uint64_t>(schedule.prompt_tokens, seq->num_prompt_tokens());
      schedule.max_tokens = std::max<uint64_t>(
          schedule.max_tokens,
          seq->stopping_checker()->get_max_generated_tokens());
      schedule.stream = schedule.stream || state_.stream;
      // Read at terminal time: the hit is fixed at admission and
      // num_prefix_cache_tokens() clamps by prompt length, so this is the
      // sequence's own hit, not a step-local derivative.
      const uint64_t prefix_cache_tokens = seq->num_prefix_cache_tokens();
      schedule.prefix_cache_tokens_total += prefix_cache_tokens;
      schedule.prefix_cache_tokens_max =
          std::max(schedule.prefix_cache_tokens_max, prefix_cache_tokens);
      if (VLOG_IS_ON(3) && sequence_index < kTerminalDumpSequences) {
        const auto history = seq->snapshot_step_history();
        const auto& records = history.steps;
        const size_t record_count = records.size();
        const size_t begin =
            record_count - std::min(record_count, kTerminalDumpSteps);
        for (size_t i = begin; i < record_count; ++i) {
          const SequenceStepRecord& record = records[i];
          if (!schedule.recent_steps.empty()) {
            schedule.recent_steps += ';';
          }
          schedule.recent_steps +=
              "s" + std::to_string(sequence_index) + "/b" +
              std::to_string(record.batch_id) + "/d" +
              std::to_string(record.dp_rank) + (record.prefill ? "/P" : "/D") +
              "/t" + std::to_string(record.tokens) + "/c" +
              std::to_string(record.device_kv_tokens) + "/p" +
              std::to_string(record.prefix_cache_tokens) +
              // Only when the logical cursor differs
              // from the device count, i.e. a Host match
              // or restore the device has not caught up
              // with yet; otherwise it is noise.
              (record.scheduler_kv_tokens != record.device_kv_tokens
                   ? "/k" + std::to_string(record.scheduler_kv_tokens)
                   : "") +
              // Speculative acceptance so far, printed
              // only when the feature is in use.
              (record.speculative_proposed > 0
                   ? "/a" + std::to_string(record.speculative_accepted) + "n" +
                         std::to_string(record.speculative_proposed)
                   : "") +
              (record.restart ? "/R" : "");
        }
      }
      ++sequence_index;
    }
    schedule.steps_min = schedule.sequence_count == 0 ? 0 : steps_min;
    log_request_observation_summary(request_id_,
                                    *observation_collector_,
                                    state_.timing->snapshot(),
                                    schedule);
  }
  if (outcome == RequestTerminalOutcome::SUCCESS) {
    log_statistic(total_latency, /*prefill_stage=*/false);
  } else {
    log_error_statistic(logged_status, outcome_name);
  }
}

void Request::log_prefill_statistic(double total_latency) {
  if (prefill_statistic_logged_.exchange(true, std::memory_order_relaxed)) {
    return;
  }
  log_statistic(total_latency, /*prefill_stage=*/true);
}

void Request::record_first_batched_time() {
  if (first_batched_time_ == absl::InfinitePast()) {
    first_batched_time_ = absl::Now();
  }
}

double Request::queue_to_batch_latency_ms() const {
  if (first_batched_time_ == absl::InfinitePast()) {
    return -1.0;
  }
  return absl::ToDoubleMilliseconds(first_batched_time_ - created_time_);
}

void Request::log_statistic(double total_latency, bool prefill_stage) {
  // Keep the client ID on every record for grep; request time belongs to the
  // request terminal or the non-terminal PD prefill stage, not each sequence.
  const std::string_view request_time =
      prefill_stage ? std::string_view(x_request_time_) : std::string_view();
  int32_t idx = 0;
  for (const auto& seq : sequences()) {
    const double ttft = seq->time_to_first_token_latency_seconds();
    const size_t gen_tokens = seq->num_committed_generated_tokens();
    double tpot = 0.0;
    double gen_speed = 0.0;
    // Preserve these legacy response-inclusive statistics. The request-level
    // xllm_request_tpot_microseconds uses the core first-to-last token span.
    if (gen_tokens > 1 && total_latency > ttft && ttft > 0) {
      const double generation_latency = total_latency - ttft;
      tpot = (generation_latency * 1000.0) / (gen_tokens - 1);
      gen_speed = gen_tokens / generation_latency;
    }
    std::string queue_to_batch_log;
    {
      std::ostringstream stream;
      stream << std::fixed << std::setprecision(1)
             << "queue_to_batch: " << queue_to_batch_latency_ms() << "ms, ";
      queue_to_batch_log = stream.str();
    }
    std::string speculative_stats_log;
    if (speculative_token_stats_->proposed_tokens > 0) {
      const double acceptance_rate =
          static_cast<double>(speculative_token_stats_->accepted_tokens) /
          static_cast<double>(speculative_token_stats_->proposed_tokens);
      std::ostringstream stream;
      stream << ", speculative_accepted_tokens: "
             << speculative_token_stats_->accepted_tokens
             << ", speculative_proposed_tokens: "
             << speculative_token_stats_->proposed_tokens << std::fixed
             << std::setprecision(4)
             << ", speculative_token_acceptance_rate: " << acceptance_rate;
      speculative_stats_log = stream.str();
    }
    std::string store_prefetch_log;
    if (util::store_prefetch_stats_enabled()) {
      std::ostringstream stream;
      stream << ", store_prefetch_tokens: " << store_prefetch_tokens_
             << std::fixed << std::setprecision(1)
             << ", store_prefetch_latency: " << store_prefetch_latency_ms_
             << "ms";
      store_prefetch_log = stream.str();
    }
    const std::string finish_reason =
        seq->finish_reason().to_string().value_or("");
    LOG(INFO) << "record_type: "
              << (prefill_stage ? "pd_prefill_stage" : "sequence_terminal")
              << ", request_id: " << request_id_
              << optional_field(", x-request-id: ", x_request_id_)
              << ", sequence: " << idx++
              << optional_field(", finish_reason: ", finish_reason)
              << ", prompt_tokens: " << seq->num_prompt_tokens() << ", "
              << "generated_tokens: " << gen_tokens << ", "
              << queue_to_batch_log << std::fixed << std::setprecision(1)
              << "ttft: " << ttft * 1000 << "ms, "
              << "total_latency: " << total_latency * 1000 << "ms, "
              << "avg tpot: " << tpot << "ms, "
              << "generation speed: " << gen_speed << " tokens/s"
              << ", max_tokens: "
              << seq->stopping_checker()->get_max_generated_tokens()
              << ", temperature: " << std::defaultfloat << std::setprecision(6)
              << seq->sampling_param()->temperature
              << ", num_prefix_cache_tokens: " << seq->num_prefix_cache_tokens()
              << speculative_stats_log << store_prefetch_log
              << optional_field(", x-request-time: ", request_time);
    // only log once when beam search is enabled
    if (check_beam_search()) {
      break;
    }
  }
}

void Request::log_error_statistic(const Status& status,
                                  const char* outcome_name) {
  // log the request statistics
  const double request_elapsed_s = elapsed_seconds();
  const double local_enqueue_elapsed_s =
      state_.timing->local_elapsed_since_queued_seconds().value_or(-1.0);
  int32_t idx = 0;
  for (const auto& seq : sequences()) {
    LOG(INFO) << "record_type: sequence_terminal, request_id: " << request_id_
              << optional_field(", x-request-id: ", x_request_id_)
              << ", sequence: " << idx++ << ", "
              << "outcome: " << outcome_name << ", "
              << "status_code: " << static_cast<int32_t>(status.code())
              << optional_field(", status_msg: ", status.message())
              << ", prompt_tokens: " << seq->num_prompt_tokens() << ", "
              << "generated_tokens: " << seq->num_committed_generated_tokens()
              << ", max_tokens: "
              << seq->stopping_checker()->get_max_generated_tokens() << ", "
              << "temperature: " << seq->sampling_param()->temperature
              << std::fixed << std::setprecision(3)
              << ", request_elapsed_s: " << request_elapsed_s
              << ", local_enqueue_elapsed_s: " << local_enqueue_elapsed_s;
  }
}

void Request::set_cancel() {
  {
    // Serialize cancellation publication with successful metric sampling.
    std::lock_guard<std::mutex> lock(timing_metrics_mutex_);
    state_.timing->update_from_finished_request(/*generation_complete=*/false);
    cancelled_.store(true, std::memory_order_relaxed);
    observe_terminal_timing_locked("cancelled");
  }
  for (const auto& seq : sequences()) {
    seq->set_cancel();
  }
}

void Request::handle_last_token() {
  state_.handle_last_token_done = true;
  for (const auto& seq : sequences()) {
    seq->handle_last_token();
  }
}

bool Request::can_return_engine_trace() const {
  const auto& context = observation_context();
  return context.has_value() && context->trace_level() >= 3 &&
         context->return_trace();
}

std::optional<double> Request::trace_tpot_ms(
    const RequestTimingSnapshot& timing) const {
  const auto& sequences = sequences_group_->sequences();
  if (!supports_single_output_timing() || sequences.size() != 1) {
    return std::nullopt;
  }
  const uint64_t generated =
      sequences.front()->num_committed_generated_tokens();
  const RequestTimingSample sample =
      timing.pd_imported ? request_pd_tpot_sample(timing, generated)
                         : request_tpot_sample(timing, generated);
  return complete(sample) ? sample.milliseconds : std::nullopt;
}

void Request::fill_engine_trace_timing(InstanceRole role,
                                       proto::EngineRequestTrace& trace) const {
  const RequestTimingSnapshot timing = state_.timing->snapshot();
  const auto ttft = state_.timing->first_token_ready_ms();
  if (role == InstanceRole::PREFILL) {
    auto* visit = trace.mutable_prefill()->mutable_timing();
    if (ttft) {
      visit->set_ttft_ms(*ttft);
    }
    if (complete(timing.queued_time)) {
      visit->set_queue_ms(*timing.queued_time.milliseconds);
    }
    return;
  }

  auto* summary = trace.mutable_timing_summary();
  if (ttft) {
    summary->set_ttft_ms(*ttft);
  } else if (timing.pd_imported && trace.prefill().timing().has_ttft_ms()) {
    summary->set_ttft_ms(trace.prefill().timing().ttft_ms());
  }
  if (complete(timing.queued_time)) {
    summary->set_ingress_queue_ms(*timing.queued_time.milliseconds);
  }
  if (const auto tpot = trace_tpot_ms(timing)) {
    summary->set_tpot_ms(*tpot);
  }
  if (role != InstanceRole::DECODE) {
    return;
  }
  if (complete(timing.pd_queued_time)) {
    const double queue_ms = *timing.pd_queued_time.milliseconds;
    summary->set_decode_queue_ms(queue_ms);
    trace.mutable_decode()->mutable_timing()->set_queue_ms(queue_ms);
  }
  const auto& handoff = state_.decode_handoff;
  if (handoff && timing.pd_first_decode_commit &&
      *timing.pd_first_decode_commit >= handoff->received) {
    using Millis = std::chrono::duration<double, std::milli>;
    trace.mutable_decode()
        ->mutable_timing()
        ->set_receive_to_first_decode_token_ms(
            Millis(*timing.pd_first_decode_commit - handoff->received).count());
  }
}

namespace {

// Compare dispatch points on the same sequence/visit clock. A pending step
// keeps its dispatch offset and footprint. Elapsed time is available when
// reclaim precedes the snapshot.
void append_trace_batch_fields(const SequenceStepRecord& record,
                               InstanceRole role,
                               std::optional<int64_t> first_dispatch_at_ns,
                               proto::EngineSequenceTraceStep* step) {
  constexpr double kNanosecondsPerMillisecond = 1'000'000.0;
  if (first_dispatch_at_ns.has_value() && record.scheduled_at_ns.has_value() &&
      *record.scheduled_at_ns >= *first_dispatch_at_ns) {
    step->set_dispatch_offset_ms(
        static_cast<double>(*record.scheduled_at_ns - *first_dispatch_at_ns) /
        kNanosecondsPerMillisecond);
  }
  if (record.receive_to_first_dispatch_ns.has_value()) {
    step->set_receive_to_first_dispatch_ms(
        static_cast<double>(*record.receive_to_first_dispatch_ns) /
        kNanosecondsPerMillisecond);
  }
  if (record.batch_elapsed_ns.has_value()) {
    step->set_elapsed_ms(static_cast<double>(*record.batch_elapsed_ns) /
                         kNanosecondsPerMillisecond);
  }
  if (record.batch_footprint.has_value()) {
    const auto& batch = *record.batch_footprint;
    step->set_total_tokens(batch.total_tokens);
    step->set_sequence_count(batch.sequence_count);
    if (batch.request_count != batch.sequence_count) {
      step->set_request_count(batch.request_count);
    }
    // Totals describe the physical batch even when unrelated requests share
    // it. On P only exceptional composition needs an override; on D keep
    // the full breakdown whenever any prefill work ran.
    if (role == InstanceRole::PREFILL) {
      if (batch.prefill_sequences != batch.sequence_count) {
        step->set_prefill_sequences(batch.prefill_sequences);
      }
      if (batch.prefill_tokens != batch.total_tokens) {
        step->set_prefill_tokens(batch.prefill_tokens);
      }
      return;
    }
    if (role == InstanceRole::DECODE && batch.prefill_sequences == 0 &&
        batch.prefill_tokens == 0) {
      return;
    }
    step->set_prefill_sequences(batch.prefill_sequences);
    step->set_decode_sequences(batch.decode_sequences);
    step->set_prefill_tokens(batch.prefill_tokens);
    step->set_decode_tokens(batch.decode_tokens);
    step->set_stage(batch_stage_name(
        classify_batch_stage(batch.prefill_sequences, batch.decode_sequences)));
  }
}

// Use fixed defaults for the common Decode step. Emit overrides for measured
// values that differ, including a zero token count, and for unfinished reclaim.
void append_compact_step(const SequenceStepRecord& record,
                         InstanceRole role,
                         const proto::EngineTraceStepDefaults& defaults,
                         std::optional<int64_t> first_dispatch_at_ns,
                         proto::EngineSequenceTraceStep* step) {
  step->set_batch_id(record.batch_id);
  step->set_dp_rank(record.dp_rank);
  if (record.tokens != defaults.tokens()) {
    step->set_tokens(record.tokens);
  }
  step->set_device_kv_tokens(record.device_kv_tokens);
  step->set_prefix_cache_tokens(record.prefix_cache_tokens);
  if (record.scheduler_kv_tokens != record.device_kv_tokens) {
    step->set_scheduler_kv_tokens(record.scheduler_kv_tokens);
  }
  if (record.speculative_proposed > 0) {
    step->set_draft_accepted(record.speculative_accepted);
    step->set_draft_proposed(record.speculative_proposed);
  }
  if (record.prefill != (role == InstanceRole::PREFILL)) {
    step->set_prefill(record.prefill);
  }
  step->set_restarted(record.restart);
  if (!record.got_real_result.has_value()) {
    step->set_result(proto::EngineSequenceTraceStep::PENDING);
  } else if (!*record.got_real_result) {
    step->set_result(proto::EngineSequenceTraceStep::MISSED);
  }
  append_trace_batch_fields(record, role, first_dispatch_at_ns, step);
}

}  // namespace

std::optional<proto::EngineRequestTrace> Request::snapshot_engine_trace(
    InstanceRole role,
    bool speculative_enabled) const {
  if (!can_return_engine_trace()) {
    return std::nullopt;
  }
  const auto& context = *observation_context();
  proto::EngineRequestTrace trace;
  trace.set_request_id(request_id_);
  trace.set_request_uid(context.correlation().request_uid());
  // A handoff identifies the D visit even on a mixed-role worker.
  if (state_.decode_handoff || prefill_engine_trace_) {
    role = InstanceRole::DECODE;
  }
  const bool separated =
      role == InstanceRole::PREFILL || role == InstanceRole::DECODE;
  trace.set_mode(separated ? "pd-disagg" : "mix");
  proto::EngineTraceVisit* visit;
  if (role == InstanceRole::PREFILL) {
    visit = trace.mutable_prefill();
  } else if (role == InstanceRole::DECODE) {
    visit = trace.mutable_decode();
  } else {
    visit = trace.mutable_mix();
  }
  if (role != InstanceRole::PREFILL) {
    visit->set_scheduling_mode(state_.enable_schedule_overlap ? "overlap"
                                                              : "sequential");
  }
  if (role == InstanceRole::DECODE && num_decode_cached_tokens_.has_value()) {
    visit->set_admission_cached_tokens(*num_decode_cached_tokens_);
  }
  visit->set_batch_producer_id(std::to_string(batch_log_producer_id()));
  if (const auto& observation = state_.decode_handoff) {
    auto* handoff = trace.mutable_decode_handoff();
    handoff->set_rpc_attempt_id(observation->rpc_attempt_id);
    handoff->set_reservation_id(state_.pd_reservation_id);
    handoff->set_transfer_mode(observation->transfer_mode);
    if (observation->pull_started && observation->kv_ready_observed) {
      using Millis = std::chrono::duration<double, std::milli>;
      handoff->set_receive_to_pull_start_ms(
          Millis(*observation->pull_started - observation->received).count());
      handoff->set_pull_call_ms(
          Millis(*observation->kv_ready_observed - *observation->pull_started)
              .count());
      handoff->set_receive_to_kv_ready_ms(
          Millis(*observation->kv_ready_observed - observation->received)
              .count());
    }
    handoff->set_receive_to_enqueue_start_ms(
        std::chrono::duration<double, std::milli>(observation->enqueue_started -
                                                  observation->received)
            .count());
  }
  if (context.correlation().has_attempt_seq()) {
    trace.set_attempt_seq(context.correlation().attempt_seq());
  }
  visit->set_producer_id(absl::AsciiStrToLower(role.to_string()) + ":" +
                         InstanceName::name()->get_name_hash());
  if (prefill_engine_trace_ != nullptr) {
    *trace.mutable_prefill() = *prefill_engine_trace_;
  }
  fill_engine_trace_timing(role, trace);
  if (const auto& collector = observation_collector()) {
    auto summary = collector->snapshot_batch_summary();
    // Freeze the request-wide output counters before handing the terminal
    // snapshot to the response thread. Step retention does not affect them.
    if (speculative_enabled && role != InstanceRole::PREFILL) {
      summary.set_draft_accepted(speculative_token_stats_->accepted_tokens);
      summary.set_draft_proposed(speculative_token_stats_->proposed_tokens);
    }
    *visit->mutable_batch_summary() = std::move(summary);
  }
  uint64_t locally_committed = 0;
  // Physical batches may contain unrelated requests. Project only the
  // sequences in this request's group and preserve their batch IDs.
  for (const auto& sequence : sequences_group_->sequences()) {
    locally_committed += sequence->num_locally_committed_output_tokens();
    const auto history = sequence->snapshot_step_history();
    if (history.steps.empty()) {
      continue;
    }
    auto* sequence_trace = visit->add_sequences();
    sequence_trace->set_sequence_id(sequence->sample_sequence_id());
    sequence_trace->set_dropped_steps(history.dropped_steps);
    sequence_trace->set_dropped_prefill_steps(history.dropped_prefill_steps);
    sequence_trace->set_dropped_exception_steps(
        history.dropped_exception_steps);
    sequence_trace->set_step_format("compact_v1");
    auto* defaults = sequence_trace->mutable_step_defaults();
    defaults->set_tokens(1);
    defaults->set_result(proto::EngineSequenceTraceStep::PROCESSED);
    sequence_trace->mutable_steps()->Reserve(
        static_cast<int32_t>(history.steps.size()));
    for (const auto& step : history.steps) {
      append_compact_step(step,
                          role,
                          *defaults,
                          history.first_dispatch_at_ns,
                          sequence_trace->add_steps());
    }
  }
  visit->mutable_batch_summary()->set_committed_output_tokens(
      locally_committed);
  return trace;
}

namespace {

bool matches_engine_trace_identity(const proto::EngineRequestTrace& trace,
                                   const std::string& request_id,
                                   const proto::RequestCorrelation& ids) {
  return trace.request_id() == request_id && !ids.request_uid().empty() &&
         trace.request_uid() == ids.request_uid() &&
         trace.has_attempt_seq() == ids.has_attempt_seq() &&
         trace.attempt_seq() == ids.attempt_seq();
}

bool valid_engine_trace_sequences(const proto::EngineTraceVisit& trace,
                                  const std::string& request_id,
                                  size_t sequence_limit) {
  const std::string sequence_prefix = request_id + "#";
  return (!trace.sequences().empty() || trace.has_timing() ||
          trace.has_batch_summary()) &&
         static_cast<size_t>(trace.sequences_size()) <= sequence_limit &&
         std::all_of(
             trace.sequences().begin(),
             trace.sequences().end(),
             [&sequence_prefix](const proto::EngineSequenceTrace& sequence) {
               return sequence.sequence_id().starts_with(sequence_prefix) &&
                      static_cast<size_t>(sequence.steps_size()) <=
                          SequenceStepHistory::kMaxRecords;
             });
}

}  // namespace

void Request::import_prefill_engine_trace(
    const proto::EngineRequestTrace* trace) {
  if (trace == nullptr || trace->request_id().empty() ||
      !can_return_engine_trace()) {
    return;
  }
  const auto& correlation = observation_context()->correlation();
  // Prefill and Decode share request and attempt identity. The additional
  // namespace is accepted only from a single upstream visit with bounded
  // per-sequence history.
  if (!matches_engine_trace_identity(*trace, request_id_, correlation) ||
      trace->mode() != "pd-disagg" || !trace->has_prefill() ||
      trace->has_decode() || trace->has_mix() ||
      !trace->prefill().producer_id().starts_with("prefill:")) {
    VLOG(1) << "Discarding mismatched Prefill trace, request_id="
            << request_id_;
    return;
  }
  if (!valid_engine_trace_sequences(trace->prefill(), request_id_, best_of())) {
    VLOG(1) << "Discarding invalid Prefill trace history, request_id="
            << request_id_;
    return;
  }
  prefill_engine_trace_ =
      std::make_unique<proto::EngineTraceVisit>(trace->prefill());
}

RequestOutput Request::generate_output(const Tokenizer& tokenizer,
                                       ThreadPool* thread_pool) {
  // summarize statistics for all sequences
  Usage usage;
  usage.num_prompt_tokens = state_.prompt_tokens.size();
  for (const auto& seq : sequences()) {
    usage.num_generated_tokens +=
        static_cast<int32_t>(seq->num_committed_generated_tokens());
  }
  CHECK_LE(num_prefix_cache_tokens_,
           static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  usage.num_cached_tokens = static_cast<int32_t>(num_prefix_cache_tokens_);
  usage.num_decode_cached_tokens = num_decode_cached_tokens_;
  usage.num_total_tokens = usage.num_prompt_tokens + usage.num_generated_tokens;

  RequestOutput output;
  output.request_id = request_id_;
  output.service_request_id = service_request_id_;
  output.target_xservice_addr = source_xservice_addr_;
  output.observation_context = observation_context();
  output.usage = usage;
  output.publish_usage = state_.publish_usage;
  output.finished = finished();
  output.cancelled = cancelled();
  const std::optional<Status> request_error = error_status();
  if (request_error.has_value()) {
    output.status = request_error.value();
    return output;
  }
  if (output.cancelled) {
    output.status = Status(StatusCode::CANCELLED);
    return output;
  }
  output.status = Status(StatusCode::OK);
  sequences_group_->generate_outputs(output.outputs, tokenizer, thread_pool);
  prepare_stream_output_candidate(&output);
  return output;
}

void Request::prepare_stream_output_candidate(RequestOutput* output) const {
  CHECK(output != nullptr);
  if (!state_.stream || !supports_single_output_timing() ||
      !ServiceConfig::get_instance().enable_per_request_metrics()) {
    return;
  }

  std::optional<RequestTiming::TimePoint> candidate_time;
  for (const SequenceOutput& sequence_output : output->outputs) {
    if (!sequence_output.core_output_time.has_value()) {
      continue;
    }
    if (!candidate_time.has_value() ||
        *sequence_output.core_output_time < *candidate_time) {
      candidate_time = sequence_output.core_output_time;
    }
  }
  if (!candidate_time.has_value()) {
    candidate_time = state_.timing->last_output_time();
  }
  if (candidate_time.has_value()) {
    output->first_content_candidate_ms =
        state_.timing->first_content_candidate_ms(*candidate_time);
  }
}

void Request::record_num_prefix_cache_tokens() {
  size_t current_max = num_decode_cached_tokens_.value_or(0);
  if (!num_decode_cached_tokens_.has_value()) {
    for (const auto& seq : sequences()) {
      current_max = std::max(current_max, seq->num_prefix_cache_tokens());
    }
    record_num_prefix_cache_tokens(current_max);
  }
  if (prefix_cache_hit_metrics_recorded_) {
    return;
  }
  // On remote Decode, report the admission sample, not a later KV rematch.
  record_prefix_cache_hit_metrics(state_.prompt_tokens.size(), current_max);
  prefix_cache_hit_metrics_recorded_ = true;
}

void Request::record_num_prefix_cache_tokens(size_t num_prefix_cache_tokens) {
  num_prefix_cache_tokens_ =
      std::max(num_prefix_cache_tokens_, num_prefix_cache_tokens);
}

void Request::record_pd_prefix_cache_tokens(int32_t prefill_cached_tokens,
                                            size_t decode_cached_tokens) {
  CHECK_GE(prefill_cached_tokens, 0);
  CHECK_LE(decode_cached_tokens,
           static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  num_prefix_cache_tokens_ = static_cast<size_t>(prefill_cached_tokens);
  num_decode_cached_tokens_ = static_cast<int32_t>(decode_cached_tokens);
}

void Request::update_embedding_receive_status() {
  if (embedding_receive_state_ && !error_status()) {
    if (const auto failure = embedding_receive_state_->failure()) {
      sequences().front()->fail(*failure);
    }
  }
}

void Request::update_connection_status() {
  if (!state_.call_.has_value()) {
    return;
  }
  Call* call = state_.call_.value();
  CHECK(call != nullptr);
  bool is_disconnected = call->is_disconnected();
  if (!is_disconnected) {
    return;
  }
  set_cancel();
}

void Request::set_embedding_receive_state(
    std::shared_ptr<EmbeddingReceiveState> receive_state) {
  CHECK(!embedding_receive_state_);
  CHECK(receive_state);
  embedding_receive_state_ = std::move(receive_state);
  set_sequence_embedding_receive_state();
}

void Request::set_sequence_embedding_receive_state() {
  if (!embedding_receive_state_) {
    return;
  }
  for (const auto& sequence : sequences()) {
    sequence->set_embedding_receive_state(embedding_receive_state_);
  }
}

bool Request::can_admit_embedding_receive() const {
  return embedding_receive_state_ != nullptr &&
         embedding_receive_state_->can_admit();
}

void Request::release_embedding_receive() {
  if (embedding_receive_state_) {
    embedding_receive_state_->request_release();
  }
}

}  // namespace xllm
