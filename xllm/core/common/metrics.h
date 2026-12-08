/* Copyright 2025-2026 The xLLM Authors.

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

#include <bvar/bvar.h>
#include <bvar/multi_dimension.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

#include "common/macros.h"
#include "util/timer.h"

namespace xllm {

using bvar::Adder;

// Pure observation, independent of the ingress RateLimiter's capacity slots.
extern bvar::Adder<int64_t> COUNTER_engine_inflight_requests;

enum class StatusCode : uint8_t;
struct RequestTimingSnapshot;

void record_request_status(StatusCode code);

// Bound the metric to four buckets. Any level above 3 has the same
// step-detail semantics as level 3.
void record_request_observation_debug_level(uint32_t debug_level);

// Handoff labels are fixed literals chosen at the scheduling boundary.
// Latencies use local steady-clock durations in microseconds.
void observe_pd_handoff_latency(const char* phase, int64_t elapsed_us);
void record_pd_handoff_result(const char* phase,
                              const char* result,
                              const char* reason);

// Observe once at first output and generation completion, before response work.
// Only complete local single-output samples enter these latency recorders.
void observe_request_ttft_metric(const RequestTimingSnapshot& snapshot,
                                 bool single_output);
void observe_request_phase_metrics(const RequestTimingSnapshot& snapshot,
                                   bool single_output,
                                   uint64_t num_generation_tokens,
                                   const char* exclusion = nullptr);
// PD uses role-local boundaries, not complete-request or remote-clock spans.
void observe_request_pd_prefill_metrics(const RequestTimingSnapshot& snapshot,
                                        bool single_output,
                                        const char* exclusion = nullptr);

namespace scheduler_queue_metric {
inline constexpr char kIngress[] = "ingress";
inline constexpr char kPrefill[] = "prefill";
inline constexpr char kChunk[] = "chunk";
inline constexpr char kDecode[] = "decode";
inline constexpr char kUnified[] = "unified";
inline constexpr char kRestore[] = "restore";
inline constexpr char kPrefetch[] = "prefetch";
inline constexpr char kPdDispatch[] = "pd_dispatch";
inline constexpr char kPdDispatchActive[] = "pd_dispatch_active";
inline constexpr char kPdKvPrepare[] = "pd_kv_prepare";
inline constexpr char kPdReservation[] = "pd_reservation";
inline constexpr char kPdKvLease[] = "pd_kv_lease";
inline constexpr char kOfflinePrefill[] = "offline_prefill";
inline constexpr char kOfflineDecode[] = "offline_decode";
inline constexpr char kDiTDeferred[] = "dit_deferred";
inline constexpr char kFixedPrefetched[] = "fixed_prefetched";
inline constexpr char kRerankGroup[] = "rerank_group";
}  // namespace scheduler_queue_metric

class AutoCounter final {
 public:
  explicit AutoCounter(bvar::Adder<double>& counter,
                       bvar::LatencyRecorder* latency = nullptr)
      : counter_(counter), latency_(latency) {}

  ~AutoCounter() {
    // add the elapsed time to the counter
    const double seconds = timer_.elapsed_seconds();
    counter_ << seconds;
    if (latency_ != nullptr) {
      *latency_ << static_cast<int64_t>(seconds * 1e6);
    }
  }

 private:
  // NOLINTNEXTLINE
  bvar::Adder<double>& counter_;
  bvar::LatencyRecorder* latency_ = nullptr;

  // the timer
  Timer timer_;
};

// Token-weighted rolling rate over the latest 60 one-second buckets. Both
// values enter and leave the window together, never as independent rates or
// averaged per-request percentages. Reads expire idle buckets too. The clock
// is evaluated under the lock so concurrent updates cannot reorder buckets.
class PrefixCacheHitWindow final {
 public:
  using Clock = std::chrono::steady_clock;
  using ClockFunction = std::function<Clock::time_point()>;
  static constexpr int64_t kWindowSeconds = 60;

  explicit PrefixCacheHitWindow(ClockFunction clock = Clock::now)
      : clock_(std::move(clock)) {}

  void record(size_t prompt_tokens, size_t hit_tokens) {
    if (prompt_tokens == 0 || hit_tokens > prompt_tokens) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t second = current_second();
    expire(second);
    if (buckets_.empty() || buckets_.back().second != second) {
      buckets_.push_back({second, 0.0, 0.0});
    }
    const double prompt = static_cast<double>(prompt_tokens);
    const double hit = static_cast<double>(hit_tokens);
    buckets_.back().prompt_tokens += prompt;
    buckets_.back().hit_tokens += hit;
    prompt_tokens_ += prompt;
    hit_tokens_ += hit;
  }

  double hit_rate() {
    std::lock_guard<std::mutex> lock(mutex_);
    expire(current_second());
    return prompt_tokens_ > 0.0 ? hit_tokens_ * 100.0 / prompt_tokens_
                                : std::numeric_limits<double>::quiet_NaN();
  }

  bool has_samples() {
    std::lock_guard<std::mutex> lock(mutex_);
    expire(current_second());
    return prompt_tokens_ > 0.0;
  }

 private:
  struct Bucket final {
    int64_t second;
    double prompt_tokens;
    double hit_tokens;
  };

  int64_t current_second() const {
    return std::chrono::duration_cast<std::chrono::seconds>(
               clock_().time_since_epoch())
        .count();
  }

  void expire(int64_t second) {
    const int64_t cutoff = second - kWindowSeconds;
    while (!buckets_.empty() && buckets_.front().second <= cutoff) {
      prompt_tokens_ -= buckets_.front().prompt_tokens;
      hit_tokens_ -= buckets_.front().hit_tokens;
      buckets_.pop_front();
    }
    if (buckets_.empty()) {
      prompt_tokens_ = 0.0;
      hit_tokens_ = 0.0;
    }
  }

  ClockFunction clock_;
  std::mutex mutex_;
  std::deque<Bucket> buckets_;
  double prompt_tokens_ = 0.0;
  double hit_tokens_ = 0.0;
};

// Records a paired prompt/hit sample at the first resolved allocation of each
// local prefix-cache stage. PD roles are stage samples, not unique requests.
// Cumulative and rolling rates share the same token-weighted sample.
// Reject invalid pairs from both aggregates, retaining their diagnostic count.
void record_prefix_cache_hit_metrics(size_t prompt_tokens, size_t hit_tokens);

// Set a labeled gauge, reporting failures instead of silently dropping a
// monitoring sample when bvar cannot create or retrieve the series.
void set_multi_gauge_value(
    bvar::MultiDimension<bvar::Status<double>>& metric,
    const bvar::MultiDimension<bvar::Status<double>>::key_type& labels,
    double value);

}  // namespace xllm

// define helpful macros to hide boilerplate code
// NOLINTBEGIN(bugprone-macro-parentheses)

// desc documents metrics in source only; these bvar constructors do not
// export descriptions to monitoring consumers.
// define gauge (using bvar::Status for single values)
#define DEFINE_GAUGE(name, desc) bvar::Status<double> GAUGE_##name(#name, 0.0);

#define GAUGE_SET(name, value) GAUGE_##name.set_value(value);

#define GAUGE_ADD(name, value) \
  GAUGE_##name.set_value(GAUGE_##name.get_value() + value);

#define GAUGE_INC(name) GAUGE_##name.set_value(GAUGE_##name.get_value() + 1);

#define GAUGE_VALUE(name) (GAUGE_##name.get_value())

// define counter (using bvar::Adder for accumulating values)
#define DEFINE_COUNTER(name, desc) bvar::Adder<double> COUNTER_##name(#name);

#define COUNTER_ADD(name, value) COUNTER_##name << (value);

#define COUNTER_VALUE(name) (COUNTER_##name.get_value())

#define COUNTER_INC(name) COUNTER_##name << 1;

// Declares a latency counter having a variable name based on line number.
// example: AUTO_COUNTER(a_counter_name);
#define AUTO_COUNTER(name) \
  xllm::AutoCounter SAFE_CONCAT(name, __LINE__)(COUNTER_##name);

// One elapsed-time sample drives both the existing cumulative timer and the
// new operation count/avg/P99 recorder, including early returns.
#define AUTO_PREFIX_CACHE_COUNTER(operation)                              \
  xllm::AutoCounter SAFE_CONCAT(prefix_cache_operation_timer_, __LINE__)( \
      COUNTER_prefix_cache_latency_seconds_##operation,                   \
      &HISTOGRAM_prefix_cache_operation_latency_microseconds_##operation);

// define histogram (using bvar::LatencyRecorder for latency measurements)
#define DEFINE_HISTOGRAM(name, desc) \
  bvar::LatencyRecorder HISTOGRAM_##name(#name);

// value must be int64_t
#define HISTOGRAM_OBSERVE(name, value) HISTOGRAM_##name << (value);

// define multi histogram (using bvar::MultiDimension for multi-dimensional
// measurements)
#define DEFINE_MULTI_HISTOGRAM(name, label, desc)                     \
  bvar::MultiDimension<bvar::LatencyRecorder> MULTI_HISTOGRAM_##name( \
      #name, {(label)});

#define MULTI_HISTOGRAM_OBSERVE(name, key, value)  \
  bvar::LatencyRecorder* latency_recorder_##name = \
      MULTI_HISTOGRAM_##name.get_stats({(key)});   \
  if (latency_recorder_##name) {                   \
    *latency_recorder_##name << (value);           \
  }

// define multi counter (using bvar::MultiDimension for labeled counters)
#define DEFINE_MULTI_COUNTER(name, label, desc)                         \
  bvar::MultiDimension<bvar::Adder<double>> MULTI_COUNTER_##name(#name, \
                                                                 {(label)});

#define DEFINE_MULTI_COUNTER_2_LABELS(name, label1, label2, desc) \
  bvar::MultiDimension<bvar::Adder<double>> MULTI_COUNTER_##name( \
      #name, {(label1), (label2)});

#define DEFINE_MULTI_COUNTER_3_LABELS(name, label1, label2, label3, desc) \
  bvar::MultiDimension<bvar::Adder<double>> MULTI_COUNTER_##name(         \
      #name, {(label1), (label2), (label3)});

#define MULTI_COUNTER_ADD(name, key, value)      \
  do {                                           \
    bvar::Adder<double>* counter_##name =        \
        MULTI_COUNTER_##name.get_stats({(key)}); \
    if (counter_##name) {                        \
      *counter_##name << (value);                \
    }                                            \
  } while (false)

#define MULTI_COUNTER_ADD_2_LABELS(name, key1, key2, value) \
  do {                                                      \
    bvar::Adder<double>* counter_##name =                   \
        MULTI_COUNTER_##name.get_stats({(key1), (key2)});   \
    if (counter_##name) {                                   \
      *counter_##name << (value);                           \
    }                                                       \
  } while (false)

#define MULTI_COUNTER_ADD_3_LABELS(name, key1, key2, key3, value) \
  do {                                                            \
    bvar::Adder<double>* counter_##name =                         \
        MULTI_COUNTER_##name.get_stats({(key1), (key2), (key3)}); \
    if (counter_##name) {                                         \
      *counter_##name << (value);                                 \
    }                                                             \
  } while (false)

// define multi gauge (using bvar::MultiDimension for labeled settable values)
#define DEFINE_MULTI_GAUGE(name, label, desc)                          \
  bvar::MultiDimension<bvar::Status<double>> MULTI_GAUGE_##name(#name, \
                                                                {(label)});

#define DEFINE_MULTI_GAUGE_2_LABELS(name, label1, label2, desc)  \
  bvar::MultiDimension<bvar::Status<double>> MULTI_GAUGE_##name( \
      #name, {(label1), (label2)});

#define MULTI_GAUGE_SET(name, key, value)                              \
  do {                                                                 \
    xllm::set_multi_gauge_value(MULTI_GAUGE_##name, {(key)}, (value)); \
  } while (false)

#define MULTI_GAUGE_SET_2_LABELS(name, key1, key2, value) \
  do {                                                    \
    xllm::set_multi_gauge_value(                          \
        MULTI_GAUGE_##name, {(key1), (key2)}, (value));   \
  } while (false)

// declare gauge
#define DECLARE_GAUGE(name) extern bvar::Status<double> GAUGE_##name;

// declare counter
#define DECLARE_COUNTER(name) extern bvar::Adder<double> COUNTER_##name;

// declare histogram
#define DECLARE_HISTOGRAM(name) extern bvar::LatencyRecorder HISTOGRAM_##name;

// declare multi histogram
#define DECLARE_MULTI_HISTOGRAM(name) \
  extern bvar::MultiDimension<bvar::LatencyRecorder> MULTI_HISTOGRAM_##name;

// declare multi counter
#define DECLARE_MULTI_COUNTER(name) \
  extern bvar::MultiDimension<bvar::Adder<double>> MULTI_COUNTER_##name;

// declare multi gauge
#define DECLARE_MULTI_GAUGE(name) \
  extern bvar::MultiDimension<bvar::Status<double>> MULTI_GAUGE_##name;

// NOLINTEND(bugprone-macro-parentheses)

// total number of request status
DECLARE_COUNTER(request_status_total_ok);
DECLARE_COUNTER(request_status_total_cancelled);
DECLARE_COUNTER(request_status_total_unknown);
DECLARE_COUNTER(request_status_total_invalid_argument);
DECLARE_COUNTER(request_status_total_deadline_exceeded);
DECLARE_COUNTER(request_status_total_resource_exhausted);
DECLARE_COUNTER(request_status_total_unauthenticated);
DECLARE_COUNTER(request_status_total_unavailable);
DECLARE_COUNTER(request_status_total_unimplemented);

// latency of request handling in seconds
DECLARE_COUNTER(request_handling_latency_seconds_chat);
DECLARE_COUNTER(request_handling_latency_seconds_completion);
DECLARE_COUNTER(tokenization_latency_seconds);
DECLARE_COUNTER(chat_template_latency_seconds);

// latency of multimodal input stages in milliseconds
DECLARE_HISTOGRAM(mm_transfer_latency_milliseconds);
DECLARE_HISTOGRAM(mm_processor_latency_milliseconds);

DECLARE_MULTI_COUNTER(mm_input_stage_failures_total);
DECLARE_MULTI_COUNTER(mm_input_items_total);
DECLARE_MULTI_COUNTER(mm_cache_lookups_total);

DECLARE_HISTOGRAM(dit_input_parse_latency_milliseconds);
DECLARE_HISTOGRAM(dit_output_build_latency_milliseconds);
DECLARE_MULTI_HISTOGRAM(dit_input_stage_host_latency_microseconds);
DECLARE_MULTI_COUNTER(dit_input_stage_failures_total);

// encoder cache hit rate in percent
DECLARE_HISTOGRAM(encoder_cache_hit_rate);

// latency of prefix cache operations in seconds
DECLARE_COUNTER(prefix_cache_latency_seconds_insert);
DECLARE_COUNTER(prefix_cache_latency_seconds_match);
DECLARE_COUNTER(prefix_cache_latency_seconds_evict);
DECLARE_HISTOGRAM(prefix_cache_operation_latency_microseconds_insert);
DECLARE_HISTOGRAM(prefix_cache_operation_latency_microseconds_match);
DECLARE_HISTOGRAM(prefix_cache_operation_latency_microseconds_evict);
DECLARE_COUNTER(prefix_cache_invalid_hit_samples_total);
DECLARE_COUNTER(prefix_cache_prompt_tokens_total);
DECLARE_COUNTER(prefix_cache_hit_tokens_total);

// Store prefetch diagnostics; distinct from mooncake_transfer_* and prefix
// cache hit counters. Each process exports its own Master or Worker work.
DECLARE_MULTI_COUNTER(store_prefetch_master_sessions_total);
DECLARE_COUNTER(store_prefetch_master_prompt_tokens_total);
DECLARE_COUNTER(store_prefetch_master_host_hit_tokens_total);
DECLARE_COUNTER(store_prefetch_master_target_tokens_total);
DECLARE_COUNTER(store_prefetch_master_fetched_tokens_total);
DECLARE_HISTOGRAM(store_prefetch_master_latency_microseconds);
DECLARE_MULTI_COUNTER(store_prefetch_worker_sessions_total);
DECLARE_COUNTER(store_prefetch_worker_requested_units_total);
DECLARE_COUNTER(store_prefetch_worker_executed_units_total);
DECLARE_COUNTER(store_prefetch_worker_hit_units_total);
DECLARE_COUNTER(store_prefetch_worker_requested_blocks_total);
DECLARE_COUNTER(store_prefetch_worker_hit_blocks_total);
DECLARE_HISTOGRAM(store_prefetch_worker_hit_blocks_per_session);
DECLARE_HISTOGRAM(store_prefetch_worker_block_hit_rate_basis_points);
extern bvar::Adder<uint64_t> COUNTER_store_prefetch_worker_read_bytes_total;
// Integer counts avoid MultiDimension's default six-significant-digit
// floating-point serialization rounding Store object/byte totals.
extern bvar::MultiDimension<bvar::Adder<uint64_t>>
    MULTI_COUNTER_store_prefetch_worker_read_tier_objects_total;
extern bvar::MultiDimension<bvar::Adder<uint64_t>>
    MULTI_COUNTER_store_prefetch_worker_read_tier_bytes_total;
DECLARE_COUNTER(store_prefetch_worker_batches_total);
DECLARE_MULTI_HISTOGRAM(store_prefetch_worker_latency_microseconds);
DECLARE_MULTI_COUNTER(store_prefetch_worker_probe_sessions_total);
DECLARE_COUNTER(store_prefetch_worker_probed_units_total);
DECLARE_COUNTER(store_prefetch_worker_probed_present_units_total);
DECLARE_COUNTER(allocate_blocks_latency_seconds);

// Scheduler-to-worker dispatch metrics by transport (shm or brpc).
DECLARE_MULTI_HISTOGRAM(worker_dispatch_latency_microseconds);
DECLARE_MULTI_HISTOGRAM(pd_kv_first_submit_wait_microseconds);
DECLARE_MULTI_HISTOGRAM(pd_kv_submit_span_microseconds);
DECLARE_MULTI_HISTOGRAM(worker_dispatch_token_count);
DECLARE_MULTI_HISTOGRAM(worker_dispatch_kv_cache_hit_tokens);

// latency of detokenization operations in seconds
DECLARE_COUNTER(detokenization_latency_seconds_stream);
DECLARE_COUNTER(detokenization_latency_seconds_non_stream);

DECLARE_GAUGE(prefix_cache_token_hit_rate_perc);
// Latest 60 one-second buckets; expires on scrape even without new requests.
extern bvar::PassiveStatus<double>
    GAUGE_prefix_cache_token_hit_rate_window_perc;
// 1 only while the current rolling window has a nonzero prompt denominator.
// Empty-window rate is NaN, not a measured zero-hit rate. The NaN also avoids
// fabricating zero hits when a request arrives between rate/valid scrapes.
extern bvar::PassiveStatus<int64_t>
    GAUGE_prefix_cache_token_hit_rate_window_valid;

// total number of model execution operations
DECLARE_COUNTER(num_model_execution_total_eager);

// MoonCake KV transfer metrics
DECLARE_COUNTER(mooncake_transfer_completed_total_read);
DECLARE_COUNTER(mooncake_transfer_completed_total_write);
DECLARE_COUNTER(mooncake_transfer_bytes_total_read);
DECLARE_COUNTER(mooncake_transfer_bytes_total_write);
DECLARE_COUNTER(mooncake_transfer_failed_total);
DECLARE_COUNTER(kv_transfer_destruction_pending_total);
DECLARE_COUNTER(kv_transfer_destruction_abandoned_total);
DECLARE_HISTOGRAM(mooncake_transfer_latency_microseconds_read);
DECLARE_HISTOGRAM(mooncake_transfer_latency_microseconds_write);

// latency of worker execution operations in seconds
DECLARE_COUNTER(execution_latency_seconds_model);
DECLARE_COUNTER(execution_latency_seconds_logits_processing);
DECLARE_COUNTER(execution_latency_seconds_sampling);

// JSON object constrained-decoding mask metrics.
DECLARE_COUNTER(json_object_mask_cache_hits_total);
DECLARE_COUNTER(json_object_mask_cache_misses_total);
DECLARE_HISTOGRAM(json_object_mask_vocab_scan_latency_microseconds);
DECLARE_HISTOGRAM(json_object_mask_batch_build_latency_microseconds);
DECLARE_HISTOGRAM(json_object_mask_device_copy_latency_microseconds);
DECLARE_HISTOGRAM(json_object_mask_transfer_submission_latency_microseconds);
DECLARE_COUNTER(json_object_mask_build_calls_normal_total);
DECLARE_COUNTER(json_object_mask_build_calls_target_total);
DECLARE_COUNTER(json_object_mask_build_rows_normal_total);
DECLARE_COUNTER(json_object_mask_build_rows_target_total);
DECLARE_COUNTER(json_object_mask_build_constrained_rows_normal_total);
DECLARE_COUNTER(json_object_mask_build_constrained_rows_target_total);

DECLARE_GAUGE(num_pending_requests);
DECLARE_MULTI_GAUGE(scheduler_queue_requests);
DECLARE_MULTI_GAUGE(scheduler_waiting_requests);
DECLARE_GAUGE(num_running_requests);
DECLARE_GAUGE(num_waiting_requests);
DECLARE_GAUGE(num_preempted_requests);
DECLARE_COUNTER(scheduler_preempted_requests_total);
DECLARE_GAUGE(num_offline_decode_preempt_offline_requests);
DECLARE_GAUGE(num_online_decode_preempt_online_requests);
DECLARE_GAUGE(num_online_prefill_preempt_offline_requests);
DECLARE_GAUGE(num_online_decode_preempt_offline_requests);
DECLARE_GAUGE(num_running_sequences);
// Legacy unscaled admission-pressure ratio of the least-loaded DP; unlike the
// new per-DP and max gauges, this existing metric is not multiplied by 100.
// Composite admission-leaf ratios can exceed 1.
DECLARE_GAUGE(kv_cache_utilization_perc);
DECLARE_MULTI_GAUGE(kv_cache_dp_utilization_perc);
// Per-leaf effective block/slot usage (non-evictable), not physical occupancy.
// Each series identifies one DP rank and one allocated block pool.
DECLARE_MULTI_GAUGE(block_type_dp_utilization_perc);
DECLARE_MULTI_GAUGE(kv_cache_pool_occupied_resources);
DECLARE_GAUGE(kv_cache_max_utilization_perc);
DECLARE_GAUGE(num_blocks_in_prefix_cache);
// Legacy least-loaded DP views: maximum free and minimum used block counts.
DECLARE_GAUGE(num_free_blocks);
DECLARE_GAUGE(num_used_blocks);
DECLARE_COUNTER(scheduling_latency_seconds);

// total number of processing tokens
DECLARE_COUNTER(num_processing_tokens_total_prompt);
DECLARE_COUNTER(num_processing_tokens_total_generated);

// Online, non-warmup request tokens, not per-batch processing work. Count input
// once and confirmed output in accepted response deltas (including hidden
// tokens). PD instances hold separate counters; sum Prefill and Decode.
DECLARE_COUNTER(request_input_tokens_total);
DECLARE_COUNTER(request_output_tokens_total);

DECLARE_HISTOGRAM(num_prompt_tokens_per_request);
DECLARE_HISTOGRAM(num_generated_tokens_per_request);

DECLARE_HISTOGRAM(time_to_first_token_latency_milliseconds);
DECLARE_HISTOGRAM(server_time_to_first_token_latency_milliseconds);
DECLARE_HISTOGRAM(xllm_request_ttft_microseconds);
DECLARE_HISTOGRAM(xllm_request_queue_microseconds);
DECLARE_HISTOGRAM(xllm_request_prefill_microseconds);
DECLARE_HISTOGRAM(xllm_request_decode_microseconds);
DECLARE_HISTOGRAM(xllm_request_tpot_microseconds);
DECLARE_MULTI_HISTOGRAM(xllm_pd_request_queue_microseconds);
DECLARE_MULTI_HISTOGRAM(xllm_pd_request_prefill_microseconds);
DECLARE_MULTI_HISTOGRAM(xllm_pd_request_decode_microseconds);
DECLARE_MULTI_HISTOGRAM(xllm_pd_request_tpot_microseconds);
DECLARE_MULTI_HISTOGRAM(xllm_pd_handoff_latency_microseconds);
extern bvar::MultiDimension<bvar::Adder<double>>
    MULTI_COUNTER_xllm_pd_handoff_attempts_total;
extern bvar::MultiDimension<bvar::Adder<int64_t>>
    MULTI_COUNTER_xllm_request_phase_skipped_total;
DECLARE_HISTOGRAM(inter_token_latency_milliseconds);
DECLARE_HISTOGRAM(inter_token_latency_microseconds);

// latency of responding in seconds
DECLARE_COUNTER(responsing_latency_seconds_stream);
DECLARE_COUNTER(responsing_latency_seconds_non_stream);

DECLARE_HISTOGRAM(end_2_end_latency_milliseconds);

// Count requests by fixed RPC method name to bound label cardinality.
DECLARE_MULTI_COUNTER(server_request_in_total);
DECLARE_COUNTER(server_request_total_ok);
DECLARE_COUNTER(server_request_total_limit);
DECLARE_COUNTER(server_request_total_fail);
// One terminal per inference API entry (including failures before Request).
// PD hops and retries have separate entries; this is not a client success rate.
DECLARE_MULTI_COUNTER(api_request_terminal_total);

DECLARE_GAUGE(num_concurrent_requests);

DECLARE_GAUGE(xllm_cpu_num);
DECLARE_GAUGE(xllm_cpu_utilization);
DECLARE_GAUGE(xllm_gpu_num);
DECLARE_GAUGE(xllm_gpu_utilization);

// latency of speculative execution in seconds
DECLARE_COUNTER(speculative_execution_latency_seconds_draft);
DECLARE_COUNTER(speculative_execution_latency_seconds_target);
DECLARE_COUNTER(speculative_execution_latency_seconds_validation);
DECLARE_COUNTER(speculative_num_drafts_total);
DECLARE_COUNTER(speculative_num_accepted_tokens_total);
DECLARE_COUNTER(speculative_num_draft_tokens_total);
DECLARE_COUNTER(speculative_num_committed_tokens_total);
DECLARE_MULTI_COUNTER(speculative_num_accepted_tokens_per_pos);
DECLARE_GAUGE(speculative_mean_acceptance_length);
DECLARE_COUNTER(speculative_num_accepted_tokens_constrained_total);
DECLARE_COUNTER(speculative_num_accepted_tokens_plain_total);
DECLARE_COUNTER(speculative_num_draft_tokens_constrained_total);
DECLARE_COUNTER(speculative_num_draft_tokens_plain_total);

// latency of proto conversion in seconds
DECLARE_COUNTER(proto_latency_seconds_proto2i);
DECLARE_COUNTER(proto_latency_seconds_i2proto);
DECLARE_COUNTER(proto_latency_seconds_proto2o);
DECLARE_COUNTER(proto_latency_seconds_o2proto);

// engine metrics
DECLARE_COUNTER(prepare_input_latency_seconds);

DECLARE_HISTOGRAM(prepare_input_latency_microseconds);

// multi node metrics
DECLARE_COUNTER(worker_service_latency_seconds);
DECLARE_COUNTER(engine_latency_seconds);

// memory metrics
DECLARE_GAUGE(total_memory_size_in_kilobytes);
DECLARE_GAUGE(weight_size_in_kilobytes);
DECLARE_GAUGE(total_kv_cache_size_in_kilobytes);
DECLARE_GAUGE(total_activation_size_in_kilobytes);

DECLARE_MULTI_HISTOGRAM(active_kv_cache_size_in_kilobytes);
DECLARE_MULTI_HISTOGRAM(prefill_active_activation_size_in_kilobytes);
DECLARE_MULTI_HISTOGRAM(decode_active_activation_size_in_kilobytes);
DECLARE_MULTI_HISTOGRAM(prefill_step_token_count);
DECLARE_MULTI_HISTOGRAM(decode_step_token_count);
// Per-DP-rank batch sizes and host dispatch-to-reclaim durations.
DECLARE_MULTI_HISTOGRAM(batch_sequence_count);
DECLARE_MULTI_HISTOGRAM(batch_request_count);
// Wall time for synchronous forward execution and result application.
DECLARE_MULTI_HISTOGRAM(batch_step_milliseconds);
// Overlap dispatch-to-reclaim period includes scheduling the next batch.
DECLARE_MULTI_HISTOGRAM(batch_step_interval_milliseconds);
// Per-sequence prefix cache hit tokens, sampled once at the sequence's first
// dispatch (the hit is fixed at admission). Distinct from the block-manager's
// prefix_cache_hit_tokens_total counter: this is the per-sequence distribution
// the scheduler can attribute to a request, that one counts cache events.
DECLARE_MULTI_HISTOGRAM(sequence_prefix_cache_hit_tokens);
// A sequence entering prefill with an empty KV cache after at least one prior
// step was preempted and re-scheduled; the tokens it recomputes are extra
// work, not part of the user's logical prompt.
DECLARE_MULTI_COUNTER(requeue_total);
DECLARE_COUNTER(recompute_tokens_total);
// Requests by the observation detail level that actually took effect, sampled
// once at ingress. Tells capacity planning how much step-level tracing is
// being requested, which is what the step-trace budget has to absorb.
DECLARE_MULTI_COUNTER(request_observation_debug_level_total);

// Native control metrics. All names are intentionally label-free and
// low-cardinality for bvar export.
DECLARE_COUNTER(engine_heartbeat_total);
DECLARE_COUNTER(engine_heartbeat_failures_total);
DECLARE_COUNTER(kv_event_publish_failures_total);
DECLARE_HISTOGRAM(kv_event_publish_batch_size);
DECLARE_GAUGE(kv_event_queue_length);
