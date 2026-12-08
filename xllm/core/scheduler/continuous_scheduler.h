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

#include <absl/time/time.h>
#include <bvar/passive_status.h>
#include <bvar/status.h>
#include <folly/MPMCQueue.h>
#include <folly/futures/Future.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "async_response_processor.h"
#include "common/macros.h"
#include "common/types.h"
#include "core/framework/observability/batch_observation.h"
#include "framework/batch/batch.h"
#include "framework/block/kv_cache_manager.h"
#include "framework/request/priority_comparator.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "runtime/xservice_client.h"
#include "scheduler.h"
#include "scheduler/decode_admission.h"
#include "scheduler/dp_request_load.h"
#include "scheduler/profile/profile_manager.h"
#include "scheduler/request_priority_queue.h"

namespace xllm {
class Engine;
class RequestPriorityQueue;
class SchedulerPolicy;
class LinearPrefixAdmissionPolicy;
struct SchedulerState;
struct ScheduleBudget;

struct DecodeRestoreEntry {
  std::shared_ptr<Request> request;
  absl::Time started_at;
};

// BatchMode captures the scheduling policy configuration.
// The concrete SchedulerPolicy subclass is selected based on these fields:
//   - enable_mix_batch=false → PrefillFirstPolicy (exclusive batch)
//   - enable_mix_batch=true + priority_strategy!="multi_slo_and_prio" →
//   DecodeFirstPolicy
//   - enable_mix_batch=true + priority_strategy=="multi_slo_and_prio" →
//   UnifiedPolicy
//
// Mapping from old scheduler classes:
//   {false, false, "fcfs"}              → PrefillFirstPolicy (original
//   ContinuousScheduler) {true,  true,  "fcfs"}              →
//   DecodeFirstPolicy  (original ChunkedPrefillScheduler) {false, true, "fcfs"}
//   → PrefillFirstPolicy (original PrefillOnlyScheduler) {true,  true,
//   "multi_slo_and_prio"}   → UnifiedPolicy      (original MixScheduler)
struct BatchMode {
  bool enable_mix_batch = false;
  bool enable_chunked_prefill = false;
  // "fcfs": first-come-first-served
  // "multi_slo_and_prio": multi-priority multi-SLO aware scheduling (ProSched)
  // "priority": static priority weight
  // "deadline": earliest-deadline-first
  std::string priority_strategy = "fcfs";
};

// Hands requests from other threads to the scheduler thread.
class RequestHandoffQueue final {
 public:
  void submit(std::shared_ptr<Request> request);
  void submit_all(std::vector<std::shared_ptr<Request>> requests);
  std::vector<std::shared_ptr<Request>> take_all();

 private:
  std::mutex mutex_;
  std::vector<std::shared_ptr<Request>> requests_;
};

using CancelRequestQueue = RequestHandoffQueue;

class ContinuousScheduler : public Scheduler {
 public:
  class Options final {
   public:
    // the maximum number of tokens per batch
    PROPERTY(int32_t, max_tokens_per_batch) = 20000;

    // the maximum number of sequences per batch
    PROPERTY(int32_t, max_seqs_per_batch) = 256;

    // the max tokens per chunk for request in prefill stage.
    PROPERTY(int32_t, max_tokens_per_chunk_for_prefill);

    // the number of speculative tokens per step
    PROPERTY(int32_t, num_speculative_tokens) = 0;

    PROPERTY(std::string, speculative_algorithm) = "MTP";

    // the number of tp*dp*cp nodes
    PROPERTY(int32_t, nnodes) = 1;

    // the number of speculative tokens per step
    PROPERTY(int32_t, dp_size) = 1;

    PROPERTY(int32_t, cp_size) = 1;

    // enable disaggregated PD mode.
    PROPERTY(bool, enable_disagg_pd) = false;

    // for master service, current instance name(ID).
    PROPERTY(std::optional<std::string>, instance_name);

    PROPERTY(std::optional<InstanceRole>,
             instance_role) = InstanceRole::DEFAULT;

    PROPERTY(std::string, kv_cache_transfer_mode) = "PUSH";

    // In general decode instance send a batch responses to prefill in disagg pd
    // mode. here, we add a flag to control whether send a batch or single
    // response once, This will help us to debug code. default value is false.
    PROPERTY(bool, enable_batch_response) = false;

    // support P send batch reqs to D.
    // max_reqs_p2d_once represents the maximum number
    // of requests that can be sent once.
    // default value is 1.
    PROPERTY(int32_t, max_reqs_p2d_once) = 1;

    PROPERTY(bool, enable_schedule_overlap) = true;

    PROPERTY(bool, enable_chunked_prefill) = true;

    PROPERTY(bool, enable_service_routing) = false;

    PROPERTY(bool, disable_log_stats) = false;

    // TODO: think if distinguish prefill and decode priority strategy
    PROPERTY(std::string,
             priority_strategy) = "fcfs";  // priority, deadline, fcfs
    PROPERTY(bool, enable_online_preempt_offline) = true;

    PROPERTY(bool, enable_profile_step_time) = false;
    // use predicted latency for latency aware schedule
    PROPERTY(bool, enable_profile_token_budget) = false;

    PROPERTY(bool, enable_latency_aware_schedule) = false;
    // the max prompt length for profile
    PROPERTY(int32_t, profile_max_prompt_length) = 2048;
    // true if generate kv cache for profile
    PROPERTY(bool, enable_profile_kv_blocks) = true;
    // true if disable ttft profiling
    PROPERTY(bool, disable_ttft_profiling) = false;
    // true if enable forward interruption
    PROPERTY(bool, enable_forward_interruption) = false;
    // all requests use single global ttft
    PROPERTY(int32_t, max_global_ttft_ms) = std::numeric_limits<int32_t>::max();
    // all requests use single global tpot
    PROPERTY(int32_t, max_global_tpot_ms) = std::numeric_limits<int32_t>::max();

    // Index ID for internal server ID, which must be set different values
    // if the model supports multiple version or there are multiple models.
    PROPERTY(int64_t, server_idx) = 0;
  };

  ContinuousScheduler(Engine* engine, const Options& options);
  ~ContinuousScheduler() override;

  bool add_request(std::shared_ptr<Request>& request) override;

  Status add_rerank_group(
      std::vector<std::shared_ptr<Request>> requests) override;

  void step(const absl::Duration& timeout) override;

  void generate() override;

  // inc/dec pending requests
  void incr_pending_requests(size_t count) override {
    pending_requests_.fetch_add(count, std::memory_order_relaxed);
  }
  void decr_pending_requests() override {
    const auto old_value =
        pending_requests_.fetch_sub(1, std::memory_order_relaxed);
    CHECK_GT(old_value, 0) << "pending requests underflow";
  }

  size_t num_pending_requests() override {
    return pending_requests_.load(std::memory_order_relaxed);
  }

  uint32_t get_waiting_requests_num() const override {
    return prefill_queue_->size() + chunk_queue_->size() +
           decode_restore_waiting_.size() +
           rerank_waiting_members_.load(std::memory_order_relaxed) +
           pending_admission_requests();
  }

  const DPRequestLoad& get_dp_request_load() const { return dp_request_load_; }

  void get_latency_metrics(std::vector<int64_t>& ttft,
                           std::vector<int64_t>& tbt) override {}

  const InstanceInfo& get_instance_info() override { return instance_info_; }

  // Async RL training support: pause/resume
  enum class PauseState {
    RUNNING = 0,  // Normal operation
    PAUSING = 1,  // Requested pause, transitioning to PAUSED
    PAUSED = 2    // Fully paused
  };

  // How to handle in-flight requests when pausing.
  enum class PauseMode {
    KEEP = 0,   // Preempt running requests, free KV cache, push back to waiting
                // queue; recomputed (re-prefill) on resume. Default for RL.
    ABORT = 1,  // Cancel all running requests; clients must retry.
    WAIT = 2    // Stop admitting new requests; let running requests finish
                // naturally, then pause. KV cache is not discarded.
  };

  // Pause the scheduler. See PauseMode for in-flight request handling.
  void reset_prefix_cache() override;

  void pause(PauseMode mode = PauseMode::KEEP);

  // Block until the scheduler has fully transitioned to PAUSED (i.e. running
  // requests have been handled per mode and it is safe to update weights).
  // Returns true if paused, false if it timed out first.
  bool wait_until_paused(int64_t timeout_ms = -1);

  // Resume the scheduler.
  void resume();

  // Check if scheduler is paused or pausing
  bool is_paused() const;

 private:
  static constexpr absl::Duration kRerankGroupMaxQueueWait = absl::Seconds(30);

  // Drive the PAUSING -> PAUSED transition from within step(). Returns true if
  // the scheduler is paused (caller should skip normal scheduling).
  bool try_complete_pause();

  // KEEP mode: preempt all running requests, free KV cache, push to waiting.
  void preempt_all_running_requests();

  // ABORT mode: cancel all running requests; they are not rescheduled.
  void abort_all_running_requests();

 protected:
  void report_request_queue_metrics();
  virtual void append_request_queue_metrics(
      std::vector<std::pair<std::string, size_t>>&) {}
  void clear_mtp_bootstrap(Request* request);
  // Whole groups stay outside ordinary queues until a complete forward fits.
  // The mutex protects producer publication; only the scheduler executes them.
  std::mutex rerank_group_mutex_;
  std::deque<std::vector<std::shared_ptr<Request>>> rerank_groups_;
  std::atomic<size_t> rerank_waiting_members_{0};
  uint64_t rerank_step_id_ = 0;
  void schedule_rerank_group(ScheduleBudget& budget);

  virtual void enqueue_ready_request(std::shared_ptr<Request> request);
  virtual bool overlaps_decode_admission(const Request& /*request*/) const {
    return false;
  }
  // False retains input admission ownership for a later consumer step.
  virtual bool enqueue_input_ready_request(std::shared_ptr<Request> request) {
    enqueue_ready_request(std::move(request));
    return true;
  }
  void queue_embedding_admission(std::shared_ptr<Request> request);
  void clear_embedding_admission();
  void drain_embedding_admission();
  bool retire_terminal_input_request(const std::shared_ptr<Request>& request);
  virtual void release_failed_request(const std::shared_ptr<Request>& request) {
  }
  virtual bool reject_queued_request(const std::shared_ptr<Request>& request) {
    return false;
  }

  static int64_t microseconds_to_milliseconds(int64_t microseconds);
  // i.e. round(latency / num_tokens). num_tokens must be > 0.
  static int64_t amortized_token_latency(int64_t latency, size_t num_tokens);

  const Options options_;
  DPRequestLoad dp_request_load_;

  const std::string server_label_;
  std::vector<std::pair<std::string, size_t>> request_queue_samples_;
  std::unordered_map<std::string, bvar::Status<double>*> request_queue_metrics_;
  bvar::Status<double>* waiting_requests_metric_ = nullptr;

  // BatchMode resolved from options/global config (subsumes old scheduler
  // hierarchy selection).
  BatchMode batch_mode_;

  // Policy object that encapsulates all batch-assembly logic.
  std::unique_ptr<SchedulerPolicy> policy_;
  std::unique_ptr<LinearPrefixAdmissionPolicy> linear_prefix_admission_policy_;

  // the engine to run the batch
  Engine* engine_;

  KVCacheManager* kv_cache_manager_;

  // a thread safe queue of requests, bounded by
  // owns the requests and manages their lifetimes.
  folly::MPMCQueue<std::shared_ptr<Request>> request_queue_;

  // Accepted requests not yet enqueued or retired: DP routing and storage
  // prefetch plus embedding admission. get_waiting_requests_num() and the
  // prefetch gauge read it as waiting work.
  size_t pending_admission_requests() const {
    return prefetching_requests_.load(std::memory_order_relaxed) +
           embedding_admission_requests_.load(std::memory_order_relaxed);
  }

  // a batch of requests in running state, sorted by priority from high to low.
  // This may include decoding requests and prefill requests in chunked prefill
  // scheudler.
  std::vector<std::shared_ptr<Request>> running_requests_;

  // a batch of sequences that scheduled to run, sorted by priority from high to
  std::vector<Sequence*> running_sequences_;

  // token budget for each running sequence
  std::vector<size_t> running_sequences_budgets_;

  // preemptible requests that hold cache slots, sorted by priority from high to
  // low.
  std::deque<std::shared_ptr<Request>> preemptable_requests_;

  std::shared_ptr<CancelRequestQueue> cancel_request_queue_;

  std::unique_ptr<AsyncResponseProcessor> response_processor_;

  std::unique_ptr<ProfileManager> profile_manager_;

  bool enable_prefix_cache_ = false;
  bool enable_in_batch_prefix_cache_ = false;

  // the number of requests that are waiting to be scheduled
  std::atomic<size_t> pending_requests_{0};
  std::unique_ptr<bvar::PassiveStatus<size_t>> preprocessing_requests_metric_;

  // Prefill queue: holds new prefill requests (kv_cache_tokens_num == 0).
  std::unique_ptr<RequestPriorityQueue> prefill_queue_;

  // Chunk queue: chunked prefill continuations (has partial KV cache,
  // can be preempted to free blocks when decode needs memory).
  std::unique_ptr<RequestPriorityQueue> chunk_queue_;

  // is last step handle prefill requests
  bool last_step_prefill_ = false;
  // First SCHEDULED uses the start of the selecting scheduling round.
  RequestTiming::TimePoint scheduled_timestamp_;

  // Decode queue: holds all decode-stage requests.
  std::unique_ptr<RequestPriorityQueue> decode_queue_;

  // Decode victims that wait for D2H publication and device KV capacity before
  // re-entering the existing Prefill/H2D restore path.
  std::deque<DecodeRestoreEntry> decode_restore_waiting_;
  // PD decode admission gate, set by DisaggPDScheduler. Host restore pauses
  // it while decode_restore_waiting_ drains.
  std::unique_ptr<DecodeAdmission> decode_admission_;

  // Unified queue: used by UnifiedPolicy only (all requests in one queue).
  std::list<std::shared_ptr<Request>> unified_queue_;

  InstanceInfo instance_info_;

  int32_t min_speculative_tokens_required_ = 0;

  // Freeze the ingress request count before reading the round clock, then
  // return it. Draining only this many requests keeps a later arrival from
  // acquiring a SCHEDULED stamp earlier than its own QUEUED event.
  size_t begin_schedule_round();

  // build a batch of requests from the priority queue
  virtual std::vector<Batch> prepare_batch();

  // tokenizer
  std::unique_ptr<Tokenizer> tokenizer_;

  XServiceClient* xservice_client_ = nullptr;

  // params for enable_schedule_overlap case
  std::vector<Batch> last_batch_;
  // Rotate observations with their batches so overlap reclaim uses the
  // original dispatch timestamp and membership.
  std::vector<BatchObservation> last_batch_observations_;
  std::vector<BatchObservation> pending_batch_observations_;
  // Rotate the request lookup with last_batch_ to attribute reclaimed results
  // to their original owners.
  std::unordered_map<std::string, Request*> current_request_by_id_;
  std::unordered_map<std::string, Request*> last_request_by_id_;
  std::vector<std::shared_ptr<Request>> last_running_requests_;
  std::vector<Sequence*> last_running_sequences_;
  bool is_first_step_ = true;

  // Pause state (atomic for thread-safe access)
  std::atomic<PauseState> pause_state_{PauseState::RUNNING};
  // How to handle in-flight requests for the current pause. Only read while
  // pause_state_ != RUNNING; written by pause() before publishing the state.
  std::atomic<PauseMode> pause_mode_{PauseMode::KEEP};
  // Signals the PAUSING -> PAUSED transition to callers blocked in
  // wait_until_paused(). Notified by the scheduler loop thread.
  std::mutex pause_mutex_;
  std::condition_variable pause_cv_;

 private:
  // Construct a SchedulerState snapshot for the policy.
  SchedulerState make_state();

  void apply_cancel_requests();

  void drain_decode_restore_waiting(
      std::vector<std::shared_ptr<Request>>& finished);

  std::vector<Batch> schedule_request(const absl::Duration& timeout);

  virtual void update_token_latency_metrics(std::vector<Sequence*>& sequences);

  // process the batch output
  void process_batch_output(bool enable_schedule_overlap);

  void step_with_schedule_overlap(const absl::Duration& timeout);

  // Count scheduled tokens after per-sequence chunk limits. Attribute every
  // member independently of physical batch log sampling.
  void record_step_observation(std::vector<Batch>& batch);

  // Per-request token contribution within a DP batch. Request IDs keep
  // the always-on request_count independent of the optional trace index.
  struct RequestBatchSlice {
    int64_t tokens = 0;
    bool any_prefill = false;
  };

  // Captured only for traced members. Publish after totaling all members of
  // the same DP batch so the recorded footprint includes ordinary requests.
  struct TraceStepDispatch {
    Sequence* sequence;
    SequenceStepRecord record;
  };

  // Rebuilds current_request_by_id_ from running_requests_, or clears it
  // without rebuilding when `collect_request_level` is false (see
  // record_step_observation's comment on why this index is conditional).
  void rebuild_current_request_index(bool collect_all_requests);

  // The per-dp-rank-batch fields known before any sequence is inspected.
  BatchObservation build_batch_observation_header(
      const Batch& one_batch,
      int64_t dp_rank,
      int64_t scheduled_at_ns) const;

  // Record one member's scheduling, prefix hit and restart reason. Capture
  // bounded step history for L3 requests.
  void accumulate_sequence_observation(
      Sequence& sequence,
      size_t index_in_batch,
      const std::vector<uint32_t>& allowed_max_tokens,
      int64_t dp_rank,
      bool collect_request_level,
      bool verbose_trace_enabled,
      BatchObservation& observation,
      std::unordered_map<std::string, RequestBatchSlice>& slices,
      std::vector<TraceStepDispatch>& trace_steps);

  // Closes out one dp-rank batch: request_count/stage, the dispatch log line,
  // folding into each member request's collector, and the batch-level
  // histograms.
  void finalize_batch_observation(
      BatchObservation& observation,
      const std::unordered_map<std::string, RequestBatchSlice>& slices,
      bool collect_request_level,
      bool verbose_trace_enabled,
      int64_t dp_rank);

  // Measures the synchronous engine call before recording its completion.
  void record_synchronous_step_duration(std::vector<Batch>& batch,
                                        int64_t elapsed_ns);

  // Both modes use the same completion accounting at real result processing.
  // Keep observations and the request index from the original dispatch so
  // log toggles and the next overlap batch cannot misattribute results.
  void record_step_completion(
      std::vector<Batch>& batch,
      std::vector<BatchObservation>& observations,
      const std::unordered_map<std::string, Request*>& request_by_id,
      int64_t finished_at_ns);

  // The caller reserves a request-level slot before copying member identity.
  void trace_request_step_dispatch(const proto::RequestCorrelation* correlation,
                                   const SequenceStepIdentity& sequence,
                                   const BatchObservation& observation,
                                   int64_t tokens_this_step,
                                   int32_t prefix_cache_tokens,
                                   int32_t device_kv_tokens);

  const proto::RequestCorrelation* step_dispatch_trace_correlation(
      const Request* request);

  bool step_dispatch_trace_budget_available();
  int64_t step_dispatch_trace_window_start_ns_ = 0;
  uint32_t step_dispatch_trace_lines_in_window_ = 0;

  // Emit one record for each dispatch member after applying the result of
  // this batch. Use sample identities because beam search can change the
  // sequence objects and their order. Count unsuccessful results only in the
  // displayed physical prefix, even when further L3 members were retained.
  size_t trace_sequence_step_completions(
      Batch& batch,
      const BatchObservation& observation,
      const std::unordered_map<std::string, Request*>& request_by_id);

  // The overlap interval includes the next dispatch and ends at reclaim.
  void record_overlap_step_completion(std::vector<Batch>& last_batch);

  void refresh_sequences_from_requests(
      const std::vector<std::shared_ptr<Request>>& requests,
      std::vector<Sequence*>& sequences) const;

  std::vector<int64_t> get_num_occupied_slots(
      std::vector<Sequence*>& sequences) const;
  std::vector<int64_t> get_active_activation_in_bytes();
  void update_memory_metrics(std::vector<Sequence*>& sequences);

  void create_queues(const Options& options);

  // On the scheduler thread: pins each queued receive request to a DP rank,
  // starts its receive, then hands it to storage prefetch.
  void route_embedding_receives();
  // Storage prefetch, then embedding admission or the ready queue.
  void prefetch_for_admission(std::shared_ptr<Request> request);

  // Chunked prefill waits only for the received embeddings each chunk reads.
  // Derived from supports_chunked_embedding_receive() so the policy's wait
  // granularity cannot drift from the spans handed to start_embedding_receive.
  bool enable_chunked_embedding_receive_ = false;
  // Fixed by engine initialization. Without it no request can carry received
  // embeddings, so the scheduler skips embedding routing and admission.
  bool receives_embeddings_ = false;
  // Requests waiting for DP routing or storage prefetch. Incremented by
  // add_request(); decremented by the prefetch callback, or for a request
  // retired before routing.
  std::atomic<size_t> prefetching_requests_{0};
  // Requests owned by embedding admission, including a batch being drained.
  // Changed only where requests enter or leave embedding_admission_.
  std::atomic<size_t> embedding_admission_requests_{0};
  // Accepted receive requests the scheduler thread has not routed yet.
  RequestHandoffQueue embedding_routing_;
  RequestHandoffQueue embedding_admission_;
};

// Resolves the BatchMode from the scheduler options and global configs.
// Maps the old scheduler-selection logic (factory) to a BatchMode value.
BatchMode resolve_batch_mode(const ContinuousScheduler::Options& options);

// Emits KV-cache monitoring gauges from the given manager. Maximum
// utilization tracks the hottest DP rank; legacy free/used counts keep their
// maximum-free/minimum-used semantics and may come from different ranks.
// The legacy utilization gauge remains an unscaled least-loaded ratio.
// Centralized so the three scheduler report sites cannot drift.
void report_kv_cache_metrics(const KVCacheManager& kv_cache_manager);

}  // namespace xllm
