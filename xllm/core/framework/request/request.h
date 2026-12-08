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

#pragma once
#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common.pb.h"
#include "core/common/types.h"
#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/request/request_speculative_metrics.h"
#include "core/framework/request/request_timing.h"
#include "core/framework/request/request_token_accounting.h"
#include "observability.pb.h"
#include "request_base.h"
#include "request_state.h"
#include "sequences_group.h"
#include "stopping_checker.h"
#include "util/threadpool.h"

namespace xllm {

enum class Urgency { STARVED = 2, URGENT = 1, NORMAL = 0 };

enum class RequestTerminalOutcome { NONE, SUCCESS, FAILURE, CANCELLED };

class Request : public RequestBase {
 public:
  Request(const std::string& request_id,
          const std::string& x_request_id,
          const std::string& x_request_time,
          RequestState state,
          const std::string& service_request_id = "",
          const std::string& source_xservice_addr = "",
          RateLimiter* rate_limiter = nullptr,
          std::shared_ptr<RequestObservationCollector> observation_collector =
              nullptr);

  ~Request() override;

  // Requests consumer release; pinned dispatches and receive cleanup may defer
  // the actual release of received embeddings.
  void release_embedding_receive();
  bool can_admit_embedding_receive() const;
  void update_embedding_receive_status();
  void set_embedding_receive_state(
      std::shared_ptr<EmbeddingReceiveState> receive_state);

  bool finished() const;

  std::vector<std::unique_ptr<Sequence>>& sequences() {
    return sequences_group_->sequences();
  }
  bool expand_sequences(bool share_prefix = true);

  SequencesGroup* sequence_group() { return sequences_group_.get(); }

  void set_cancel();

  bool cancelled() const { return cancelled_.load(std::memory_order_relaxed); }

  // Drop blocks that never entered a forward. The Request stays alive.
  void reset();

  // Called after reserving ingress capacity, before publishing the request.
  void record_token_admission();

  // A local accepted Request includes preprocessing, waiting and KV restore.
  // Handoff, terminal cleanup and destruction release the same slot once.
  void begin_inflight();
  void end_inflight();

  // Online dispatch serializes callbacks and token accounting per Request.
  // Offline terminal callbacks may concurrently claim the length sample.
  void record_token_output(const RequestOutput& output, bool submitted);

  // Only for Decode reconstructing an admitted PD request; no new input charge.
  void enable_forwarded_token_output();

  std::optional<uint64_t> confirmed_output_tokens() const {
    return request_tokens_.confirmed_output_tokens();
  }
  void confirm_upstream_output(uint64_t tokens);

  bool token_accounting_enabled() const { return request_tokens_.enabled(); }

  bool mark_pd_decode_preempted() {
    return !failure_state_->pd_decode_preempted.exchange(
        true, std::memory_order_acq_rel);
  }
  bool pd_decode_preempted() const {
    return failure_state_->pd_decode_preempted.load(std::memory_order_acquire);
  }

  std::optional<Status> error_status() const;

  // Whether this request's PUSH transfer could not prove that the destination
  // buffers stopped being written. Set from the batch output before the
  // scheduler releases the Decode reservation.
  bool kv_push_unsafe() const { return failure_state_->kv_push_unsafe; }

  // Snapshot while the scheduler owns the sequence history, before publishing
  // the terminal output or transferring the request to the handoff worker.
  std::optional<proto::EngineRequestTrace> snapshot_engine_trace(
      InstanceRole role = InstanceRole::DEFAULT,
      bool speculative_enabled = false) const;

  // Decode imports a matching Prefill visit before publishing the request to
  // its scheduling queue. Invalid or missing diagnostics do not fail handoff.
  void import_prefill_engine_trace(const proto::EngineRequestTrace* trace);

  RequestOutput generate_output(const Tokenizer& tokenizer,
                                ThreadPool* thread_pool = nullptr);
  // Attach a same-batch Engine-clock duration to a streaming output. PD
  // Decode sends these outputs directly to Service, so the candidate must be
  // present before wire encoding; the Service parser still decides visibility.
  void prepare_stream_output_candidate(RequestOutput* output) const;

  void handle_last_token();

  bool last_token_handled() const { return state_.handle_last_token_done; }

  // Count preemption signals, including repeated signals for one decision.
  // Each sequence retains its first pending reason until it restarts.
  void set_preempted(PreemptionReason reason = PreemptionReason::UNKNOWN) {
    state_.preempted = true;
    preemption_count_.fetch_add(1, std::memory_order_relaxed);
    for (const auto& sequence : sequences()) {
      if (sequence != nullptr) {
        sequence->set_cache_allocation_mode(CacheAllocationMode::LOCAL_COMPUTE);
        sequence->set_pending_preemption_reason(reason);
      }
    }
  }

  bool preempted() const { return state_.preempted; }

  uint32_t num_preemptions() const {
    return preemption_count_.load(std::memory_order_relaxed);
  }

  // The first terminal callback owns the request-level summary and response.
  RequestTerminalOutcome claim_terminal_outcome(
      const std::optional<Status>& status);

  bool has_terminal_outcome() const {
    return terminal_outcome_.load(std::memory_order_relaxed) !=
           RequestTerminalOutcome::NONE;
  }

  void log_terminal_statistic(RequestTerminalOutcome outcome,
                              const Status& status,
                              double total_latency);

  // PD Prefill's first token is a stage event, not a terminal success.
  void log_prefill_statistic(double total_latency);

  // Rebase local elapsed time with cumulative upstream latency at handoff.
  void set_upstream_latency_seconds(double upstream_latency_seconds);

  double end_to_end_latency_seconds() const;

  // Record first-token output readiness after scheduler metrics, before local
  // detokenization, or after successful PD handoff. Repeated calls are
  // idempotent.
  bool record_server_first_token(
      RequestTiming::TimePoint now = RequestTiming::Clock::now());

  absl::Time created_time() const { return created_time_; }

  int32_t get_deadline_ms() const { return deadline_ms_; }

  void set_deadline_ms() {
    auto& sequence = sequences()[0];
    // w/o first token buffer
    if (sequence->is_prefill_stage()) {
      deadline_ms_ = ttft_slo_ms();
    } else {
      // deadline_ms_ =
      //     std::min(static_cast<int32_t>(
      //                  sequence->time_to_first_token_latency_seconds() *
      //                  1000),
      //              ttft_slo_ms()) +
      //     (sequence->num_tokens() - sequence->num_prompt_tokens()) *
      //         tpot_slo_ms();

      // only optimize for slo attainment
      deadline_ms_ = sequence->time_to_first_token_latency_seconds() * 1000 +
                     (sequence->num_tokens() - sequence->num_prompt_tokens()) *
                         tpot_slo_ms();
    }
    // w/ first token buffer
    // deadline_ms_ = ttft_slo_ms_ + (sequence->num_tokens() -
    // sequence->num_prompt_tokens()) * tpot_slo_ms_;
  }

  int32_t get_remaining_time() const {
    return get_deadline_ms() - get_elapsed_time_ms();
  }

  void set_elapsed_time_ms() {
    elapsed_time_ms_ = static_cast<int32_t>(
        absl::ToDoubleSeconds(absl::Now() - created_time_) * 1000);
  }
  int32_t get_elapsed_time_ms() const { return elapsed_time_ms_; }

  const bool offline() const { return state_.scheduler_param.offline; }
  const RequestPriority priority() const {
    return state_.scheduler_param.priority;
  }
  // time to last token (end-to-end latency)
  const int32_t ttlt_slo_ms() const {
    return state_.scheduler_param.ttlt_slo_ms;
  }
  const int32_t ttft_slo_ms() const {
    return state_.scheduler_param.ttft_slo_ms;
  }
  const int32_t tpot_slo_ms() const {
    return state_.scheduler_param.tpot_slo_ms;
  }
  const int32_t tpot_priority_weight() const {
    return state_.scheduler_param.tpot_priority_weight *
           state_.scheduler_param.priority_weight;
  }
  const int32_t ttft_priority_weight() const {
    return state_.scheduler_param.ttft_priority_weight *
           state_.scheduler_param.priority_weight;
  }
  const int32_t ttlt_priority_weight() const {
    return state_.scheduler_param.ttlt_priority_weight *
           state_.scheduler_param.priority_weight;
  }

  void set_urgency(Urgency urgency) { urgency_ = urgency; }
  Urgency urgency() const { return urgency_; }

  void set_starved(bool starved) { starved_ = starved; }
  bool is_starved() const { return starved_; }

  RequestState& state() { return state_; }
  const RequestState& state() const { return state_; }
  // Called after actual completion, before response-threadpool enqueueing.
  void update_timing_after_execution(bool generation_terminal);
  // Failed admission may have no Sequence terminal or core output callback.
  void record_timing_failure(const Status& status);
  void mark_first_scheduled(RequestTiming::TimePoint scheduled_at) {
    if (!state_.timing->has_scheduled() ||
        state_.timing->needs_pd_scheduling()) {
      state_.timing->record_scheduled(scheduled_at);
    }
  }
  // First compatibility cohort: one output, one candidate, generation only.
  // Multi-Sequence Request aggregates remain diagnostic, not vLLM child
  // samples.
  bool supports_single_output_timing() const;

  // A stable snapshot for response serialization. Metrics only rely on data
  // already frozen before the API callback receives the output.
  RequestTimingSnapshot timing_snapshot() const;

  // Request-level speculative snapshot; nullopt when no collector is active.
  std::optional<RequestSpeculativeMetricsSnapshot>
  speculative_metrics_snapshot() const;

  size_t best_of() const { return state_.best_of; }
  void update_connection_status();

  bool check_beam_search() const {
    return state_.sampling_param.beam_width > 1;
  }

  bool is_chunked_prefill_stage() const {
    return sequences_group_->is_chunked_prefill_stage();
  }

  void record_num_prefix_cache_tokens();

  void record_num_prefix_cache_tokens(size_t num_prefix_cache_tokens);

  // Capture validated prompt-token counts at the remote PD handoff, before
  // bootstrap or transfer can mutate the Decode sequence. Zero is a sample.
  void record_pd_prefix_cache_tokens(int32_t prefill_cached_tokens,
                                     size_t decode_cached_tokens);

  // Prefill work avoided. On remote Decode this is the upstream Prefill count,
  // not the local match. Decode admission has its own metric and usage field.
  size_t num_prefix_cache_tokens() const { return num_prefix_cache_tokens_; }

  // First time this request is selected into a batch. Later steps and
  // preemption restores keep the original timestamp.
  void record_first_batched_time();

  // Milliseconds from request creation to the first batch selection.
  // Negative when the request never entered a batch.
  double queue_to_batch_latency_ms() const;

  // Recorded by Mooncake Store prefetch admission independently of diagnostics.
  void record_store_prefetch(size_t tokens, double latency_ms) {
    store_prefetch_tokens_ = tokens;
    store_prefetch_latency_ms_ = latency_ms;
  }

 private:
  void set_sequence_embedding_receive_state();
  bool can_return_engine_trace() const;
  void fill_engine_trace_timing(InstanceRole role,
                                proto::EngineRequestTrace& trace) const;
  std::optional<double> trace_tpot_ms(
      const RequestTimingSnapshot& timing) const;
  std::unique_ptr<proto::EngineTraceVisit> prefill_engine_trace_;

  // Caller holds timing_metrics_mutex_; each phase records or skips once.
  void observe_terminal_timing_locked(const char* exclusion);
  RequestTokenAccounting request_tokens_;
  std::mutex inflight_metrics_mutex_;
  bool inflight_started_ = false;
  bool inflight_ended_ = false;
  std::atomic<bool> offline_input_length_observed_{false};
  // Claims a sample only; does not publish Request state between callbacks.
  std::atomic<bool> output_length_observed_{false};
  // Reuse capacity across the serialized response deltas of this request.
  std::vector<OutputTokenProgress> token_progress_buf_;
  std::shared_ptr<EmbeddingReceiveState> embedding_receive_state_;
  RequestState state_;
  std::shared_ptr<RequestFailureState> failure_state_ =
      std::make_shared<RequestFailureState>();
  std::shared_ptr<SpeculativeTokenStats> speculative_token_stats_ =
      std::make_shared<SpeculativeTokenStats>();
  // list of sequences to generate completions for the prompt
  // use deque instead of vector to avoid no-copy move for Sequence
  //  std::deque<Sequence> sequences;
  std::unique_ptr<SequencesGroup> sequences_group_;

  std::atomic<bool> cancelled_{false};

  std::atomic<RequestTerminalOutcome> terminal_outcome_{
      RequestTerminalOutcome::NONE};
  std::atomic<bool> prefill_statistic_logged_{false};
  // Count preemption signals independently of sequence restarts.
  std::atomic<uint32_t> preemption_count_{0};
  // Serialize first/terminal sampling.
  // Ordinary decode rounds retain the existing atomic fast path.
  std::mutex timing_metrics_mutex_;
  bool phase_metrics_observed_ = false;
  std::atomic<bool> pd_prefill_metrics_observed_{false};

  int32_t elapsed_time_ms_ = 0;

  int32_t deadline_ms_ = 0;

  Urgency urgency_ = Urgency::NORMAL;

  bool starved_ = false;

  size_t num_prefix_cache_tokens_ = 0;

  // Also identifies a remote PD handoff: local matches must not replace the
  // Prefill usage once Decode has received it.
  std::optional<int32_t> num_decode_cached_tokens_;

  size_t store_prefetch_tokens_ = 0;

  double store_prefetch_latency_ms_ = 0.0;

  bool prefix_cache_hit_metrics_recorded_ = false;

  double end_to_end_latency_offset_seconds_ = 0.0;

  // InfinitePast until the request is selected into a batch for the first
  // time.
  absl::Time first_batched_time_ = absl::InfinitePast();

  void create_sequences_group();

  void log_statistic(double total_latency, bool prefill_stage);
  void log_error_statistic(const Status& status, const char* outcome_name);
};

}  // namespace xllm
