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

#include "continuous_scheduler.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <folly/MPMCQueue.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/common/instance_role_util.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/util/verbose_trace_logger.h"
#if defined(USE_NPU)
#include "core/kernels/npu/utils.h"
#endif
#include "distributed_runtime/engine.h"
#include "framework/batch/batch_factory.h"
#include "framework/model/model_args.h"
#include "framework/request/priority_comparator.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "scheduler/linear_prefix_admission_policy.h"
#include "scheduler/request_priority_queue.h"
#include "scheduler/scheduler_policy.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

void RequestHandoffQueue::submit(std::shared_ptr<Request> request) {
  std::lock_guard<std::mutex> lock(mutex_);
  requests_.emplace_back(std::move(request));
}

void RequestHandoffQueue::submit_all(
    std::vector<std::shared_ptr<Request>> requests) {
  std::lock_guard<std::mutex> lock(mutex_);
  requests_.insert(requests_.end(),
                   std::make_move_iterator(requests.begin()),
                   std::make_move_iterator(requests.end()));
}

std::vector<std::shared_ptr<Request>> RequestHandoffQueue::take_all() {
  std::vector<std::shared_ptr<Request>> requests;
  std::lock_guard<std::mutex> lock(mutex_);
  requests.swap(requests_);
  return requests;
}

BatchMode resolve_batch_mode(const ContinuousScheduler::Options& options) {
  BatchMode mode;
  mode.priority_strategy = options.priority_strategy();
  mode.enable_chunked_prefill = options.enable_chunked_prefill();
  mode.enable_mix_batch =
      ::xllm::SchedulerConfig::get_instance().enable_mix_batch();

  // multi_slo_and_prio requires chunked prefill.
  if (mode.priority_strategy == "multi_slo_and_prio") {
    mode.enable_chunked_prefill = true;
  }

  // CP/KV-sharded decode/MTP: prefill cannot mix with decode in one batch.
  if (options.cp_size() > 1 ||
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective() > 1 ||
      options.num_speculative_tokens() > 0) {
    mode.enable_mix_batch = false;
  }

  // No chunked prefill: prefill occupies the full batch exclusively.
  if (!mode.enable_chunked_prefill) {
    mode.enable_mix_batch = false;
  }

  // PD PREFILL instance: always use exclusive batch (PrefillFirstPolicy).
  // Online decode for these requests runs on the decode instance, so mix batch
  // buys nothing and PrefillFirstPolicy gives cleaner chunk_queue priority.
  if (is_pd_prefill_role(options)) {
    mode.enable_mix_batch = false;
  }

  return mode;
}

namespace {

void decrement_pending(std::atomic<size_t>& counter) {
  const size_t previous = counter.fetch_sub(1, std::memory_order_relaxed);
  CHECK_GT(previous, 0u) << "pending admission count underflow";
}

}  // namespace

void report_kv_cache_metrics(const KVCacheManager& kv_cache_manager) {
  const std::vector<double> dp_utilization =
      kv_cache_manager.kv_cache_utilization_per_dp();
  CHECK(!dp_utilization.empty()) << "KV cache manager must expose a DP pool";
  const std::vector<std::unordered_map<BlockType, double>> type_utilization =
      kv_cache_manager.block_utilization_by_type_per_dp();
  CHECK_EQ(dp_utilization.size(), type_utilization.size());
  // Process-global gauges assume one reporting manager with fixed DP/leaf
  // topology.
  for (size_t dp_rank = 0; dp_rank < dp_utilization.size(); ++dp_rank) {
    const std::string rank_label = std::to_string(dp_rank);
    MULTI_GAUGE_SET(kv_cache_dp_utilization_perc,
                    rank_label,
                    dp_utilization[dp_rank] * 100.0);
    for (const auto& [type, ratio] : type_utilization[dp_rank]) {
      MULTI_GAUGE_SET_2_LABELS(block_type_dp_utilization_perc,
                               block_type_label(type),
                               rank_label,
                               ratio * 100.0);
    }
  }
  // Reuse the DP samples for the legacy least-loaded view instead of querying
  // all managers a second time within the same report.
  GAUGE_SET(kv_cache_utilization_perc, util::min(dp_utilization));
  GAUGE_SET(kv_cache_max_utilization_perc, util::max(dp_utilization) * 100.0);
  // Prefix residency keeps its historical minimum; it is not KV pressure.
  GAUGE_SET(num_blocks_in_prefix_cache,
            util::min(kv_cache_manager.num_blocks_in_prefix_cache()));
  GAUGE_SET(num_free_blocks, util::max(kv_cache_manager.num_free_blocks()));
  GAUGE_SET(num_used_blocks, util::min(kv_cache_manager.num_used_blocks()));
}

ContinuousScheduler::ContinuousScheduler(Engine* engine, const Options& options)
    : options_(options),
      dp_request_load_(options.dp_size()),
      server_label_(std::to_string(options.server_idx())),
      batch_mode_(resolve_batch_mode(options)),
      engine_(engine),
      request_queue_(SchedulerConfig::get_instance().request_queue_size()) {
  CHECK(engine_ != nullptr);

  // UnifiedPolicy's mixed prefill/decode redistribution can trim or re-admit a
  // chunk independently of the LINEAR checkpoint boundary. LINEAR state can
  // only be restored at its rolling checkpoint, so keep these models on the
  // exclusive prefill-first policy as a defensive guard.
  if (has_linear_attention_layers(engine_->model_args()) &&
      batch_mode_.enable_mix_batch &&
      batch_mode_.priority_strategy == "multi_slo_and_prio") {
    LOG(WARNING) << "Disabling UnifiedPolicy for models with LINEAR state.";
    batch_mode_.enable_mix_batch = false;
  }

  kv_cache_manager_ = engine_->block_manager_pool();
  CHECK(kv_cache_manager_ != nullptr);

  enable_prefix_cache_ =
      ::xllm::KVCacheConfig::get_instance().enable_prefix_cache();
  enable_in_batch_prefix_cache_ =
      enable_prefix_cache_ &&
      ::xllm::KVCacheConfig::get_instance().enable_in_batch_prefix_cache();

  const auto& cache_options = engine_->block_manager_pool()->options();
  const int32_t block_size = kv_cache_manager_->block_size();
  const int32_t chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  LinearPrefixAdmissionPolicy::Options admission_options{
      .chunk_size = chunk_size,
      .num_lookahead_tokens_ = cache_options.num_lookahead_tokens()};
  const bool has_linear_pool = cache_options.has_block_pool(BlockType::LINEAR);
  const bool admission_enabled =
      enable_prefix_cache_ && cache_options.enable_prefix_cache() &&
      batch_mode_.enable_chunked_prefill &&
      has_linear_attention_layers(engine_->model_args()) && has_linear_pool &&
      !cache_options.has_block_pool(BlockType::SWA) &&
      !cache_options.instance_is_decode() && block_size > 0 && chunk_size > 0 &&
      block_size % chunk_size != 0;
  if (admission_enabled) {
    linear_prefix_admission_policy_ =
        std::make_unique<LinearPrefixAdmissionPolicy>(
            static_cast<size_t>(block_size), admission_options);
  }
  if (has_linear_pool) {
    LOG(INFO) << "LinearPrefixAdmission: "
              << (admission_enabled ? "enabled" : "disabled")
              << " dp_size=" << options_.dp_size() << " block=" << block_size
              << " chunk=" << chunk_size
              << " max_entries=" << admission_options.max_entries
              << " min_distinct_successors="
              << admission_options.min_distinct_successors;
  }

  last_batch_.resize(options_.dp_size());

  ProfileManager::Options profile_manager_options;
  profile_manager_options.dp_size(options.dp_size())
      .enable_schedule_overlap(options.enable_schedule_overlap())
      .enable_profile_step_time(options.enable_profile_step_time())
      .profile_max_prompt_length(options.profile_max_prompt_length())
      .enable_profile_kv_blocks(options.enable_profile_kv_blocks())
      .max_tokens_per_batch(options.max_tokens_per_batch())
      .max_seqs_per_batch(options.max_seqs_per_batch())
      .max_global_tpot_ms(options.max_global_tpot_ms())
      .max_global_ttft_ms(options.max_global_ttft_ms())
      .instance_role(options.instance_role().value_or(InstanceRole::DEFAULT))
      .enable_profile_token_budget(options.enable_profile_token_budget());
  profile_manager_ =
      std::make_unique<ProfileManager>(engine, profile_manager_options);

  // Construct the scheduling policy from the resolved BatchMode.
  policy_ = create_scheduler_policy(batch_mode_, options_);

  cancel_request_queue_ = std::make_shared<CancelRequestQueue>();
  response_processor_ = std::make_unique<AsyncResponseProcessor>(
      engine_->tokenizer(),
      options_.instance_role(),
      options_.enable_service_routing(),
      options_.disable_log_stats(),
      [cancel_request_queue =
           cancel_request_queue_](std::shared_ptr<Request> request) {
        cancel_request_queue->submit(std::move(request));
      },
      options_.num_speculative_tokens() > 0);
  // Token-level input readiness has one definition, shared with
  // SchedulerPolicy::allocate_for_prefill.
  enable_chunked_embedding_receive_ =
      supports_chunked_embedding_receive(batch_mode_, options_);
  receives_embeddings_ = engine_->can_receive_embeddings();
  create_queues(options);
  request_queue_samples_.reserve(12);
  preprocessing_requests_metric_ =
      std::make_unique<bvar::PassiveStatus<size_t>>(
          "scheduler_preprocessing_requests_" + server_label_,
          [](void* counter) {
            return static_cast<std::atomic<size_t>*>(counter)->load(
                std::memory_order_relaxed);
          },
          &pending_requests_);
  if (options_.enable_service_routing()) {
    // connect to master service
    xservice_client_ = XServiceClient::get_instance();
    if (!xservice_client_->initialize_done()) {
      LOG(FATAL) << "XServiceClient not init.";
      return;
    }
    xservice_client_->set_scheduler(this);
  }

  instance_info_.name = options_.instance_name().value_or("");
  // DEFAULT uses the API endpoint; DisaggPDScheduler overrides the PD address.
  instance_info_.rpc_address = instance_info_.name;
  instance_info_.type = options_.instance_role().value().to_string();
  instance_info_.dp_size = options.dp_size();
  instance_info_.kv_split_size =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();

  if (options_.enable_schedule_overlap()) {
    // MTP overlap reserves N tokens for the unresolved Host update and N+1
    // for the next first draft, including the verifier bonus. Use this
    // conservative bound independently of model/backend execution admission.
    if (options_.num_speculative_tokens() > 0 &&
        SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm())) {
      CHECK_LE(options_.num_speculative_tokens(),
               (std::numeric_limits<int32_t>::max() - 1) / 2);
      min_speculative_tokens_required_ =
          options_.num_speculative_tokens() * 2 + 1;
    } else {
      min_speculative_tokens_required_ = options_.num_speculative_tokens() * 2;
    }
    // In overlap mode the worker may first correct the scheduler's fake
    // position by N tokens. DFlash2 prelaunch can then accept N+1 and issue
    // another N+1-row proposal, requiring 3*N+1 extra slots beyond the host
    // anchor.
#if defined(USE_NPU)
    const bool is_ascend_a3 = kernel::npu::is_ascend_a3();
#else
    const bool is_ascend_a3 = false;
#endif
    // Match DFlash2WorkerImpl::prelaunch_enabled_ for the conditions visible
    // to the scheduler. The worker additionally checks its local NPU device.
    if (::xllm::SpeculativeConfig::is_dflash2_algorithm(
            options_.speculative_algorithm()) &&
        is_ascend_a3 &&
        ModelConfig::is_python_model_impl(
            ModelConfig::get_instance().model_impl()) &&
        options_.cp_size() == 1 &&
        (!options_.enable_disagg_pd() ||
         options_.instance_role() == InstanceRole::DECODE)) {
      min_speculative_tokens_required_ += options_.num_speculative_tokens() + 1;
    }
  } else {
    min_speculative_tokens_required_ = options_.num_speculative_tokens();
  }
}

ContinuousScheduler::~ContinuousScheduler() {
  // No producer remains after LLMMaster joins its preprocessing pool.
  for (auto& group : rerank_groups_) {
    for (auto& request : group) {
      response_processor_->process_failed_request(
          request,
          {StatusCode::CANCELLED, "Scheduler shut down before rerank"});
    }
  }
  rerank_groups_.clear();
  rerank_waiting_members_.store(0, std::memory_order_relaxed);
  clear_embedding_admission();
  CHECK_EQ(prefetching_requests_.load(std::memory_order_acquire), 0u)
      << "ContinuousScheduler destroyed with pending prefetch callbacks";
  CHECK_EQ(embedding_admission_requests_.load(std::memory_order_acquire), 0u)
      << "ContinuousScheduler destroyed with pending embedding admission";
  if (options_.enable_schedule_overlap() && !is_first_step_ &&
      std::any_of(last_batch_.begin(),
                  last_batch_.end(),
                  [](const Batch& batch) { return !batch.empty(); })) {
    engine_->update_last_step_result(last_batch_);
    last_batch_.clear();
  }
  running_requests_.clear();
  for (const auto& [queue_name, metric] : request_queue_metrics_) {
    metric->set_value(0.0);
  }
  if (waiting_requests_metric_ != nullptr) {
    waiting_requests_metric_->set_value(0.0);
  }
}

bool ContinuousScheduler::add_request(std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());
  if (options_.enable_disagg_pd()) {
    // Role classification also applies to failed admission. Only record_queued
    // below signals acceptance; rejected requests cannot emit complete metrics.
    request->state().timing->mark_pd_local();
  }

  if ((request->check_beam_search() || request->best_of() > 1) &&
      has_linear_attention_layers(engine_->model_args())) {
    response_processor_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "Beam search and best_of > 1 are not supported with LINEAR "
         "attention."});
    return true;
  }

  // Reserve first so concurrent admissions see each other in the check.
  const size_t pending_before_reservation =
      prefetching_requests_.fetch_add(1, std::memory_order_relaxed) +
      embedding_admission_requests_.load(std::memory_order_relaxed);
  const size_t queued_requests =
      static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0));
  if (queued_requests + pending_before_reservation >=
      request_queue_.capacity()) {
    decrement_pending(prefetching_requests_);
    return false;
  }

  // Input counts admission, including requests that later fail or cancel.
  request->begin_inflight();
  request->record_token_admission();
  // Accepted into the scheduler's waiting domain, before asynchronous KV
  // prefetch. Rejected admission is not a QUEUED event.
  request->state().timing->record_queued();
  if (has_remote_embeddings(request->state().embedding_receive) &&
      !request->cancelled() && !request->finished()) {
    // DP routing reads scheduler-thread state and must precede both the
    // receive start and the storage prefetch, so the scheduler thread does
    // all three. Ingress admits embedding sources only where this holds.
    CHECK(receives_embeddings_);
    embedding_routing_.submit(request);
  } else {
    prefetch_for_admission(request);
  }
  VLOG(1) << "[Mooncake][AdmissionPending] request=" << request->request_id();
  return true;
}

void ContinuousScheduler::route_embedding_receives() {
  std::vector<std::shared_ptr<Request>> routing = embedding_routing_.take_all();
  if (routing.empty()) {
    return;
  }
  std::vector<std::shared_ptr<Request>> live;
  live.reserve(routing.size());
  for (auto& request : routing) {
    if (retire_terminal_input_request(request)) {
      decrement_pending(prefetching_requests_);
      continue;
    }
    live.emplace_back(std::move(request));
  }
  policy_->pin_receive_dp_rank(live, make_state());
  for (auto& request : live) {
    // The spans are the admission granularity: with them prefill may start per
    // chunk, without them it waits for every item.
    auto& receive_spans = request->state().embedding_receive.spans;
    if (enable_chunked_embedding_receive_) {
      // Empty spans would make every prompt token look ready.
      CHECK(receive_spans.has_value() && !receive_spans->empty())
          << "Received embeddings have no prompt spans, request_id="
          << request->request_id();
    } else {
      receive_spans.reset();
    }
    engine_->start_embedding_receive(*request);
    prefetch_for_admission(std::move(request));
  }
}

void ContinuousScheduler::prefetch_for_admission(
    std::shared_ptr<Request> request) {
  kv_cache_manager_->prefetch_from_storage(
      std::move(request), [this](std::shared_ptr<Request> completed) {
        const bool terminal = retire_terminal_input_request(completed);
        if (!terminal) {
          // Chunked receive admits at once; its chunks wait in the policy.
          if (has_remote_embeddings(completed->state().embedding_receive) &&
              !overlaps_decode_admission(*completed) &&
              !completed->can_admit_embedding_receive()) {
            // Counted by embedding admission before prefetch lets go below.
            queue_embedding_admission(completed);
          } else {
            enqueue_ready_request(completed);
          }
        }
        decrement_pending(prefetching_requests_);
        VLOG(1) << (terminal ? "[Mooncake][AdmissionCancelled] request="
                             : "[Mooncake][AdmissionReady] request=")
                << completed->request_id();
      });
}

Status ContinuousScheduler::add_rerank_group(
    std::vector<std::shared_ptr<Request>> requests) {
  // Eager, one-token scoring is the supported atomic contract.
  // Reject incompatible modes before publication or allocation, never split.
  if (requests.empty() || options_.enable_disagg_pd() ||
      options_.dp_size() != 1 || options_.cp_size() != 1 ||
      options_.num_speculative_tokens() != 0 ||
      options_.enable_schedule_overlap() ||
      has_linear_attention_layers(engine_->model_args())) {
    return {StatusCode::INVALID_ARGUMENT,
            "Atomic rerank requires a standalone, non-overlap, dense scoring "
            "engine with DP=CP=1 and no speculative decoding"};
  }
  size_t tokens = 0;
  size_t blocks = 0;
  const size_t block_size = kv_cache_manager_->block_size();
  for (const auto& request : requests) {
    if (request->sequences().size() != 1 || request->best_of() != 1 ||
        request->check_beam_search() || request->state().stream ||
        request->sequences()[0]
                ->stopping_checker()
                ->get_max_generated_tokens() != 1) {
      return {StatusCode::INVALID_ARGUMENT,
              "Atomic rerank members must be one-shot single sequences"};
    }
    const size_t count = request->sequences()[0]->num_tokens();
    tokens += count;
    blocks += (count + block_size - 1) / block_size;
  }
  if (requests.size() > static_cast<size_t>(options_.max_seqs_per_batch()) ||
      tokens > static_cast<size_t>(options_.max_tokens_per_batch()) ||
      blocks >= kv_cache_manager_->num_blocks()) {
    return {StatusCode::INVALID_ARGUMENT,
            "Rerank group exceeds single-step sequence, token or KV capacity"};
  }
  std::lock_guard<std::mutex> lock(rerank_group_mutex_);
  if (rerank_waiting_members_.load(std::memory_order_relaxed) +
          requests.size() >
      request_queue_.capacity()) {
    return {StatusCode::RESOURCE_EXHAUSTED, "Rerank group queue is full"};
  }
  for (const auto& request : requests) {
    request->record_token_admission();
    request->state().timing->record_queued();
  }
  rerank_waiting_members_ += requests.size();
  rerank_groups_.emplace_back(std::move(requests));
  return {};
}

void ContinuousScheduler::schedule_rerank_group(ScheduleBudget& budget) {
  ++rerank_step_id_;
  const size_t max_batch_tokens =
      static_cast<size_t>(options_.max_tokens_per_batch());
  size_t scheduled_tokens = 0;
  for (const size_t count : running_sequences_budgets_) {
    scheduled_tokens += count;
  }
  std::unique_lock<std::mutex> lock(rerank_group_mutex_);
  while (!rerank_groups_.empty()) {
    auto& group = rerank_groups_.front();
    // A disconnected or expired group terminates together, including members
    // that have not yet been allocated. Bound waiting under ordinary traffic.
    bool cancelled = false;
    for (const auto& request : group) {
      request->update_connection_status();
      cancelled = cancelled || request->cancelled();
    }
    const bool expired =
        absl::Now() - group.front()->created_time() > kRerankGroupMaxQueueWait;
    if (cancelled || expired) {
      auto rejected = std::move(group);
      rerank_waiting_members_ -= rejected.size();
      rerank_groups_.pop_front();
      lock.unlock();
      for (const auto& request : rejected) {
        response_processor_->process_failed_request(
            request,
            {cancelled ? StatusCode::CANCELLED : StatusCode::RESOURCE_EXHAUSTED,
             cancelled ? "Rerank group cancelled"
                       : "Rerank group wait expired"});
      }
      lock.lock();
      continue;
    }
    // Ordinary policy selection keeps its original order. Only append a
    // complete group when its full prompt budget fits; never turn a decode-only
    // batch into a mixed batch when that execution mode is disabled.
    size_t group_tokens = 0;
    for (const auto& request : group) {
      group_tokens += request->sequences()[0]->num_need_compute_tokens();
    }
    if (group_tokens > budget.remaining_token_budget ||
        group_tokens >
            max_batch_tokens - std::min(scheduled_tokens, max_batch_tokens) ||
        group.size() > budget.remaining_seq_budget ||
        (!running_sequences_.empty() && !last_step_prefill_ &&
         !resolve_batch_mode(options_).enable_mix_batch)) {
      break;
    }
    const int32_t dp_rank = kv_cache_manager_->select_dp_rank();
    size_t allocated = 0;
    for (const auto& request : group) {
      Sequence* sequence = request->sequences()[0].get();
      sequence->set_dp_rank(dp_rank);
      if (!kv_cache_manager_->allocate(sequence, sequence->num_tokens())) {
        break;
      }
      ++allocated;
    }
    if (allocated != group.size()) {
      // A failed allocation cleans up its own blocks. Roll back only members
      // whose allocations succeeded before keeping the whole group queued.
      for (size_t index = 0; index < allocated; ++index) {
        kv_cache_manager_->deallocate(group[index].get());
      }
      break;
    }
    size_t tokens = 0;
    size_t item_index = 0;
    for (const auto& request : group) {
      Sequence* sequence = request->sequences()[0].get();
      const size_t count = sequence->num_need_compute_tokens();
      tokens += count;
      request->record_first_batched_time();
      request->mark_first_scheduled(scheduled_timestamp_);
      request->record_num_prefix_cache_tokens();
      running_requests_.emplace_back(request);
      running_sequences_.emplace_back(sequence);
      running_sequences_budgets_.emplace_back(count);
      LOG(INFO) << "rerank_group_member group_id="
                << group.front()->request_id() << " step_id=" << rerank_step_id_
                << " item_index=" << item_index++
                << " compute_tokens=" << count;
    }
    budget.remaining_token_budget -= tokens;
    budget.remaining_seq_budget -= group.size();
    scheduled_tokens += tokens;
    last_step_prefill_ = true;
    LOG(INFO) << "rerank_group_scheduled group_id="
              << group.front()->request_id() << " step_id=" << rerank_step_id_
              << " items=" << group.size() << " compute_tokens=" << tokens;
    rerank_waiting_members_ -= group.size();
    rerank_groups_.pop_front();
  }
}

void ContinuousScheduler::enqueue_ready_request(
    std::shared_ptr<Request> request) {
  request_queue_.blockingWrite(std::move(request));
}

void ContinuousScheduler::report_request_queue_metrics() {
  GAUGE_SET(num_pending_requests,
            pending_requests_.load(std::memory_order_relaxed));
  request_queue_samples_.clear();
  request_queue_samples_.emplace_back(
      scheduler_queue_metric::kIngress,
      static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0)));
  request_queue_samples_.emplace_back(
      scheduler_queue_metric::kRerankGroup,
      rerank_waiting_members_.load(std::memory_order_relaxed));
  request_queue_samples_.emplace_back(scheduler_queue_metric::kPrefill,
                                      prefill_queue_->size());
  request_queue_samples_.emplace_back(scheduler_queue_metric::kChunk,
                                      chunk_queue_->size());
  request_queue_samples_.emplace_back(scheduler_queue_metric::kDecode,
                                      decode_queue_->size());
  request_queue_samples_.emplace_back(scheduler_queue_metric::kUnified,
                                      unified_queue_.size());
  request_queue_samples_.emplace_back(scheduler_queue_metric::kRestore,
                                      decode_restore_waiting_.size());
  request_queue_samples_.emplace_back(scheduler_queue_metric::kPrefetch,
                                      pending_admission_requests());
  append_request_queue_metrics(request_queue_samples_);
  size_t waiting_requests = 0;
  for (const auto& [queue_name, count] : request_queue_samples_) {
    if (queue_name != scheduler_queue_metric::kPdDispatchActive &&
        queue_name != scheduler_queue_metric::kPdKvPrepare &&
        queue_name != scheduler_queue_metric::kPdKvLease &&
        queue_name != scheduler_queue_metric::kPrefetch) {
      waiting_requests += count;
    }
    auto metric = request_queue_metrics_.find(queue_name);
    if (metric == request_queue_metrics_.end()) {
      bvar::Status<double>* gauge =
          MULTI_GAUGE_scheduler_queue_requests.get_stats(
              {queue_name, server_label_});
      if (gauge == nullptr) {
        LOG_EVERY_N(WARNING, 100)
            << "Failed to register scheduler queue metric: " << queue_name
            << ", server_idx=" << server_label_;
        continue;
      }
      metric = request_queue_metrics_.emplace(queue_name, gauge).first;
    }
    metric->second->set_value(static_cast<double>(count));
  }
  if (waiting_requests_metric_ == nullptr) {
    waiting_requests_metric_ =
        MULTI_GAUGE_scheduler_waiting_requests.get_stats({server_label_});
  }
  if (waiting_requests_metric_ != nullptr) {
    waiting_requests_metric_->set_value(static_cast<double>(waiting_requests));
  } else {
    LOG_EVERY_N(WARNING, 100)
        << "Failed to register scheduler waiting metric, server_idx="
        << server_label_;
  }
}

void ContinuousScheduler::create_queues(const Options& options) {
  if (options.priority_strategy() == "multi_slo_and_prio" ||
      options.priority_strategy() == "fcfs") {
    prefill_queue_ = std::make_unique<DequeQueue>();
    chunk_queue_ = std::make_unique<DequeQueue>();
    decode_queue_ = std::make_unique<DequeQueue>();
  } else {
    auto prefill_cmp = create_comparator(options.priority_strategy(), false);
    auto decode_cmp = create_comparator(options.priority_strategy(), true);
    prefill_queue_ = std::make_unique<HeapQueue>(prefill_cmp);
    chunk_queue_ = std::make_unique<SetQueue>(decode_cmp);
    decode_queue_ = std::make_unique<SetQueue>(decode_cmp);
  }
}

void ContinuousScheduler::clear_mtp_bootstrap(Request* request) {
  if (!options_.enable_disagg_pd() || options_.num_speculative_tokens() == 0 ||
      request == nullptr || request->sequences().empty()) {
    return;
  }
  Sequence* sequence = request->sequences()[0].get();
  if (sequence == nullptr) {
    return;
  }
  sequence->clear_mtp_bootstrap_embedding();
}

void ContinuousScheduler::drain_decode_restore_waiting(
    std::vector<std::shared_ptr<Request>>& finished) {
  for (auto it = decode_restore_waiting_.begin();
       it != decode_restore_waiting_.end();) {
    std::shared_ptr<Request>& request = it->request;
    CHECK(request != nullptr);
    request->update_embedding_receive_status();
    request->update_connection_status();
    if (!request->finished() && !request->cancelled()) {
      ++it;
      continue;
    }
    LOG(INFO) << "Decode restore waiter ended, request_id="
              << request->request_id() << ", cancelled=" << request->cancelled()
              << ", waiting_seconds="
              << absl::ToDoubleSeconds(absl::Now() - it->started_at);
    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());
    finished.emplace_back(request);
    it = decode_restore_waiting_.erase(it);
  }
}

size_t ContinuousScheduler::begin_schedule_round() {
  const size_t ingress_request_count =
      static_cast<size_t>(std::max<ssize_t>(request_queue_.size(), 0));
  scheduled_timestamp_ = RequestTiming::Clock::now();
  return ingress_request_count;
}

std::vector<Batch> ContinuousScheduler::prepare_batch() {
  const size_t ingress_request_count = begin_schedule_round();
  Timer timer;
  auto state = make_state();
  state.ingress_request_count = ingress_request_count;

  // Common phases (strategy-independent)
  policy_->drain_request_queue(state, request_queue_);
  auto finished = policy_->collect_finished(state);
  drain_decode_restore_waiting(finished);

  // Initialize budget
  ScheduleBudget budget;
  budget.estimate_latency = profile_manager_->get_constant_overhead();
  budget.remaining_token_budget = options_.enable_profile_token_budget()
                                      ? profile_manager_->get_token_budget()
                                      : options_.max_tokens_per_batch();
  budget.remaining_seq_budget = std::max(options_.max_seqs_per_batch(), 1);
  budget.latency_budget = options_.max_global_tpot_ms();
  budget.num_preempted_requests = 0;
  if (::xllm::SchedulerConfig::get_instance().enable_dp_fair_token_budget() &&
      options_.dp_size() > 1 && options_.instance_role().has_value() &&
      options_.instance_role().value() == InstanceRole::PREFILL) {
    // Fair per-group token budget: each DP group can receive at most
    // max_tokens_per_batch / dp_size tokens per scheduling round, which also
    // bounds the DSV4 SWA burst on any single rank to the per-group share.
    // Anchor the cap to max_tokens_per_batch (not the profile token budget,
    // which may exceed it) so it matches the KV cache estimation burst.
    const int64_t dp_size = options_.dp_size();
    const int64_t max_batch_tokens = options_.max_tokens_per_batch();
    int64_t per_group_cap = (max_batch_tokens + dp_size - 1) / dp_size;
    if (::xllm::SchedulerConfig::get_instance().enable_chunked_prefill()) {
      // Floor the share at one prefill chunk so a single long sequence
      // still advances at full chunk speed even when the budget is below
      // dp_size * chunk.
      per_group_cap = std::max(
          per_group_cap,
          std::min<int64_t>(options_.max_tokens_per_chunk_for_prefill(),
                            max_batch_tokens));
    } else {
      // Non-chunked prefill computes a whole sequence in one round; a share
      // below the sequence length could never accumulate, so fall back to
      // the full budget (fair sharing requires chunked prefill).
      per_group_cap = max_batch_tokens;
    }
    per_group_cap =
        std::min(std::max<int64_t>(1, per_group_cap),
                 static_cast<int64_t>(budget.remaining_token_budget));
    budget.dp_group_token_caps.assign(static_cast<size_t>(dp_size),
                                      static_cast<size_t>(per_group_cap));
    budget.dp_group_token_used.assign(static_cast<size_t>(dp_size), 0);
  }

  const size_t initial_tokens = budget.remaining_token_budget;
  const size_t initial_sequences = budget.remaining_seq_budget;
  // Strategy-driven scheduling
  policy_->schedule(state, budget, finished);
  schedule_rerank_group(budget);
  policy_->publish_decode_load(state);
  if (VLOG_IS_ON(1) && !budget.dp_group_token_caps.empty() &&
      !running_sequences_.empty()) {
    std::string group_usage;
    for (size_t rank = 0; rank < budget.dp_group_token_caps.size(); ++rank) {
      if (rank != 0) {
        group_usage += ',';
      }
      group_usage += std::to_string(budget.dp_group_token_used[rank]);
      group_usage += '/';
      group_usage += std::to_string(budget.dp_group_token_caps[rank]);
    }
    VLOG(1) << "PD prefill round groups=" << group_usage
            << ", fresh_waiting=" << state.prefill_queue.size()
            << ", chunk_waiting=" << state.chunk_queue.size()
            << ", running_sequences=" << running_sequences_.size()
            << ", schedule_ms=" << timer.elapsed_milliseconds();
  }

  // Finalize
  if (!finished.empty()) {
    response_processor_->process_completed_requests(finished);
  }

  auto batches =
      BatchFactory::get_instance(options_.dp_size())
          ->create_batches(running_requests_,
                           running_sequences_,
                           running_sequences_budgets_,
                           kv_cache_manager_->get_swap_block_transfer_infos());

  // Report round-wide admission constraints separately from the per-rank
  // batch footprint. Overlap completion may occur in a later round.
  if (VerboseTraceLogger::get_instance().enabled()) {
    for (auto& batch : batches) {
      if (!batch.empty() &&
          VerboseTraceLogger::get_instance().take_batch_log_slot()) {
        batch.select_for_batch_log();
        XLLM_VERBOSE_TRACE()
            << "event=batch_formed producer_id=" << batch_log_producer_id()
            << " batch_id=" << batch.batch_id()
            << " round_token_budget=" << initial_tokens
            << " remaining_tokens=" << budget.remaining_token_budget
            << " round_sequence_budget=" << initial_sequences
            << " remaining_sequences=" << budget.remaining_seq_budget
            << " candidate_exceeded_budget="
            << static_cast<int32_t>(budget.candidate_exceeded_budget)
            << " candidate_lacked_blocks="
            << static_cast<int32_t>(budget.candidate_lacked_blocks)
            << " preempted_requests=" << budget.num_preempted_requests;
      }
    }
  }

  bool is_batches_empty = std::all_of(
      batches.begin(), batches.end(), [](const Batch& b) { return b.empty(); });
  if (!is_batches_empty) {
    COUNTER_ADD(scheduling_latency_seconds, timer.elapsed_seconds());
    kv_cache_manager_->transfer_blocks(batches);
  } else {
    kv_cache_manager_->transfer_blocks();
  }

  policy_->report_metrics(
      state, timer.elapsed_seconds(), budget.num_preempted_requests);
  report_request_queue_metrics();
  return batches;
}

SchedulerState ContinuousScheduler::make_state() {
  return SchedulerState{
      .prefill_queue = *prefill_queue_,
      .chunk_queue = *chunk_queue_,
      .decode_queue = *decode_queue_,
      .unified_queue = unified_queue_,
      .decode_restore_waiting = decode_restore_waiting_,
      .running_requests = running_requests_,
      .running_sequences = running_sequences_,
      .running_sequences_budgets = running_sequences_budgets_,
      .kv_cache_manager = kv_cache_manager_,
      .linear_prefix_admission_policy = linear_prefix_admission_policy_.get(),
      .profile_manager = profile_manager_.get(),
      .response_processor = response_processor_.get(),
      .model_args = engine_->model_args(),
      .last_step_prefill = last_step_prefill_,
      .options = options_,
      .min_speculative_tokens_required = min_speculative_tokens_required_,
      .enable_prefix_cache = enable_prefix_cache_,
      .release_failed_request =
          [this](const std::shared_ptr<Request>& request) {
            release_failed_request(request);
          },
      .reject_queued_request =
          [this](const std::shared_ptr<Request>& request) {
            return reject_queued_request(request);
          },
      .decode_admission = decode_admission_.get(),
      .scheduled_timestamp = scheduled_timestamp_,
      .dp_request_load = &dp_request_load_,
  };
}

std::vector<Batch> ContinuousScheduler::schedule_request(
    const absl::Duration& timeout) {
  const auto deadline = absl::Now() + timeout;
  std::vector<Batch> batch;
  while (true) {
    apply_cancel_requests();
    if (receives_embeddings_) {
      route_embedding_receives();
      // Embeddings can become ready while an otherwise idle scheduler
      // retries.
      drain_embedding_admission();
    }
    batch = prepare_batch();
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (!all_empty) {
      kv_cache_manager_->report_pool_occupancy();
      return batch;
    }

    if (options_.enable_schedule_overlap() &&
        std::any_of(last_batch_.begin(),
                    last_batch_.end(),
                    [](const Batch& pending) { return !pending.empty(); })) {
      kv_cache_manager_->report_pool_occupancy();
      return batch;
    }

    const auto now = absl::Now();
    if (now >= deadline) {
      break;
    }
    // Queued requests may still be waiting for resources. Bound every empty
    // batch retry, including completion sources without a direct notifier.
    constexpr uint64_t kStepSleepTimeMs = 1;
    const auto time_to_sleep =
        std::min(absl::Milliseconds(kStepSleepTimeMs), deadline - now);
    absl::SleepFor(time_to_sleep);
  }
  kv_cache_manager_->report_pool_occupancy();
  // return an empty batch
  return batch;
}

void ContinuousScheduler::apply_cancel_requests() {
  std::vector<std::shared_ptr<Request>> requests =
      cancel_request_queue_->take_all();
  for (const std::shared_ptr<Request>& request : requests) {
    if (!request->has_terminal_outcome()) {
      request->set_cancel();
    }
    dp_request_load_.remove(request);
  }
}

// step the scheduler forward by one step
// may get blocked if there are no requests to process
void ContinuousScheduler::step(const absl::Duration& timeout) {
  if (try_complete_pause()) {
    report_request_queue_metrics();
    return;
  }

  // Check if paused - block instead of busy-waiting.
  //
  // step() is called in a tight loop by LLMMaster::run() with no sleep, so a
  // bare `return` here would spin a CPU core at 100% while paused. Block on
  // pause_cv_ until resume() flips the state. resume() holds pause_mutex_ when
  // storing RUNNING and then notifies, so there is no lost-wakeup window.
  //
  // We use wait_for with a bounded timeout rather than an unbounded wait: the
  // owning LLMMaster signals shutdown via its own `stoped_` flag (not visible
  // here) and joins this loop thread WITHOUT calling resume() (see
  // ~LLMMaster). An unbounded wait would therefore deadlock shutdown if the
  // engine is destroyed while paused. The timeout lets the loop periodically
  // fall through so the `stoped_` check in LLMMaster::run() can break the loop.
  if (pause_state_.load(std::memory_order_acquire) == PauseState::PAUSED) {
    report_request_queue_metrics();
    std::unique_lock<std::mutex> lock(pause_mutex_);
    pause_cv_.wait_for(lock, std::chrono::milliseconds(100), [this] {
      return pause_state_.load(std::memory_order_acquire) != PauseState::PAUSED;
    });
    return;  // Stay paused (or fall through to shutdown check on next loop)
  }

  if (!options_.enable_schedule_overlap()) {
    // get a new batch of requests
    std::vector<Batch> batch = schedule_request(timeout);
    bool all_empty =
        std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (all_empty) {
      return;
    }

    record_step_observation(batch);

    const int64_t step_started_ns = steady_now_ns();
    engine_->step(batch);
    record_synchronous_step_duration(batch, steady_now_ns() - step_started_ns);

    // process request output in batch
    process_batch_output(false);
  } else {
    step_with_schedule_overlap(timeout);
  }
}

void ContinuousScheduler::step_with_schedule_overlap(
    const absl::Duration& timeout) {
  // get a new batch of requests
  std::vector<Batch> batch = schedule_request(timeout);
  bool cur_batch_all_empty =
      std::all_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
        return one_batch.empty();
      });
  bool last_batch_all_empty = std::all_of(
      last_batch_.begin(), last_batch_.end(), [](const Batch& one_batch) {
        return one_batch.empty();
      });
  if (cur_batch_all_empty && last_batch_all_empty) {
    return;
  }

  pending_batch_observations_.clear();
  if (!cur_batch_all_empty) {
    record_step_observation(batch);
    engine_->step(batch);
  } else {
    // Nothing scheduled this round: keep current_request_by_id_ from going
    // stale so the rotation below does not hand an old map to the completion
    // accounting of a batch it does not describe.
    current_request_by_id_.clear();
  }

  // producer-consumer mode, make sure only one step is scheduled in advance
  if (!is_first_step_ && !last_batch_all_empty) {
    engine_->update_last_step_result(last_batch_);
    record_overlap_step_completion(last_batch_);
    process_batch_output(true);
  }
  last_batch_observations_ = std::move(pending_batch_observations_);
  last_request_by_id_ = std::move(current_request_by_id_);
  last_batch_ = std::move(batch);
  last_running_sequences_ = running_sequences_;
  last_running_requests_ = running_requests_;
  is_first_step_ = false;
}

void ContinuousScheduler::generate() {
  bool batch_empty = false;
  while (num_pending_requests() > 0 || !batch_empty ||
         request_queue_.size() > 0 ||
         rerank_waiting_members_.load(std::memory_order_relaxed) > 0) {
    // build a batch of requests/sequences
    const auto timeout = absl::Milliseconds(50);
    std::vector<Batch> batch = schedule_request(timeout);
    batch_empty = true;
    for (auto& b : batch) {
      batch_empty &= b.empty();
    }
    if (batch_empty) {
      continue;
    }

    // run inference for the batch
    record_step_observation(batch);
    const int64_t step_started_ns = steady_now_ns();
    engine_->step(batch);
    record_synchronous_step_duration(batch, steady_now_ns() - step_started_ns);

    // process request output in batch
    process_batch_output(false);
  }

  // wait for all responses done
  response_processor_->wait_completion();
}

int64_t ContinuousScheduler::microseconds_to_milliseconds(
    int64_t microseconds) {
  return (microseconds + 500) / 1000;
}

int64_t ContinuousScheduler::amortized_token_latency(int64_t latency,
                                                     size_t num_tokens) {
  const int64_t n = static_cast<int64_t>(num_tokens);
  return (latency + n / 2) / n;
}

void ContinuousScheduler::update_token_latency_metrics(
    std::vector<Sequence*>& sequences) {
  const auto now = absl::Now();
  const bool speculative_metrics_enabled =
      options_.num_speculative_tokens() > 0;
  for (Sequence* sequence : sequences) {
    if (sequence->cancelled() || sequence->is_chunked_prefill_stage() ||
        sequence->last_token_handled()) {
      // skip chunked prefill stage
      continue;
    }
    // Read the committed-token count before tbt(), which resets it.
    const size_t committed_tokens = sequence->generated_tokens_since_latency();
    if (committed_tokens == 0) {
      continue;
    }
    const int64_t tbt_microseconds = sequence->tbt_microseconds(now);
    const int64_t tbt_milliseconds =
        microseconds_to_milliseconds(tbt_microseconds);
    if (sequence->is_first_token()) {
      // Preserve the legacy Sequence TTFT; Request server TTFT is separate.
      sequence->set_time_to_first_token_latency_seconds(
          static_cast<double>(tbt_milliseconds) / 1000);
      HISTOGRAM_OBSERVE(time_to_first_token_latency_milliseconds,
                        tbt_milliseconds);
    } else {
      int64_t inter_token_latency_us = tbt_microseconds;
      if (speculative_metrics_enabled && committed_tokens > 0) {
        inter_token_latency_us =
            amortized_token_latency(tbt_microseconds, committed_tokens);
      }
      HISTOGRAM_OBSERVE(inter_token_latency_microseconds,
                        inter_token_latency_us);
      HISTOGRAM_OBSERVE(inter_token_latency_milliseconds,
                        microseconds_to_milliseconds(inter_token_latency_us));
    }
  }
}

void ContinuousScheduler::process_batch_output(bool enable_schedule_overlap) {
  std::vector<Sequence*>& to_be_processed_sequences =
      enable_schedule_overlap ? last_running_sequences_ : running_sequences_;
  std::vector<std::shared_ptr<Request>>& to_be_processed_requests =
      enable_schedule_overlap ? last_running_requests_ : running_requests_;
  // Beam search may replace Sequence objects inside SequencesGroup.
  // Always refresh the sequence pointers from requests before dereferencing.
  refresh_sequences_from_requests(to_be_processed_requests,
                                  to_be_processed_sequences);
  // update token latency metrics
  update_token_latency_metrics(to_be_processed_sequences);

  // update slot usage and activation metrics
  update_memory_metrics(to_be_processed_sequences);

  // Match PR #2588: one result-batch time after scheduler metrics, before
  // output dispatch/detokenization. Reuse it for every Request in this batch.
  const RequestTiming::TimePoint output_time = RequestTiming::Clock::now();
  std::vector<std::shared_ptr<Request>> stream_requests;
  // process request output in batch
  for (auto request : to_be_processed_requests) {
    // PD Prefill observes the accepted handoff on its original local clock.
    // Decode has no ingress arrival and cannot emit a duplicate server TTFT.
    if (request->state().decode_address.empty()) {
      request->record_server_first_token(output_time);
    }
    request->update_timing_after_execution(
        /*generation_terminal=*/!options_.enable_disagg_pd() ||
        options_.instance_role() == InstanceRole::DECODE);
    if (request->finished() || request->cancelled() ||
        request->error_status().has_value()) {
      dp_request_load_.remove(request);
    }
    if (request->cancelled() || request->error_status().has_value()) {
      release_failed_request(request);
      continue;
    }
    // ignore cancelled/finished requests when enable_schedule_overlap.
    if (options_.enable_schedule_overlap()) {
      if (request->state().stream) {
        if (!request->finished()) {
          stream_requests.emplace_back(request);
          continue;
        }
        // handle token when last token not be handled.
        if (request->finished() && !request->last_token_handled()) {
          request->handle_last_token();
          stream_requests.emplace_back(request);
        }
      } else if (request->finished() && !request->last_token_handled()) {
        request->handle_last_token();
      }
    } else if (request->state().stream) {
      stream_requests.emplace_back(request);
    }
  }
  if (!stream_requests.empty()) {
    response_processor_->process_stream_requests(stream_requests);
  }
}

void ContinuousScheduler::refresh_sequences_from_requests(
    const std::vector<std::shared_ptr<Request>>& requests,
    std::vector<Sequence*>& sequences) const {
  sequences.clear();
  for (const auto& request : requests) {
    if (request == nullptr) {
      continue;
    }
    auto& request_sequences = request->sequences();
    for (auto& sequence : request_sequences) {
      if (sequence != nullptr) {
        sequences.emplace_back(sequence.get());
      }
    }
  }
}

std::vector<int64_t> ContinuousScheduler::get_num_occupied_slots(
    std::vector<Sequence*>& sequences) const {
  std::vector<int64_t> num_occupied_slots(options_.dp_size());
  std::vector<int64_t> num_unfilled_blocks(options_.dp_size());
  std::vector<size_t> num_used_blocks = kv_cache_manager_->num_used_blocks();

  auto block_size = kv_cache_manager_->block_size();

  for (auto& sequence : sequences) {
    const int32_t dp_rank = sequence->dp_rank();
    // last_block_len is the length of the last unfilled block of each
    // sequence.
    int32_t last_block_len =
        sequence->kv_state().kv_cache_tokens_num() % block_size;
    num_occupied_slots[dp_rank] += last_block_len;
    num_unfilled_blocks[dp_rank] += last_block_len > 0 ? 1 : 0;
  }

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    num_occupied_slots[dp_rank] +=
        (num_used_blocks[dp_rank] - num_unfilled_blocks[dp_rank]) * block_size;
  }
  return num_occupied_slots;
}

std::vector<int64_t> ContinuousScheduler::get_active_activation_in_bytes() {
  std::vector<int64_t> all_active_activation_in_bytes =
      engine_->get_active_activation_memory();
  std::vector<int64_t> active_activation_in_bytes(options_.dp_size());

  const int32_t dp_local_tp_size =
      all_active_activation_in_bytes.size() / options_.dp_size();

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    active_activation_in_bytes[dp_rank] =
        all_active_activation_in_bytes[dp_rank * dp_local_tp_size];
  }
  return active_activation_in_bytes;
}

void ContinuousScheduler::update_memory_metrics(
    std::vector<Sequence*>& sequences) {
  if (sequences.empty()) {
    return;
  }
  std::vector<int64_t> num_occupied_slots = get_num_occupied_slots(sequences);
  std::vector<int64_t> active_activation_size_in_bytes =
      get_active_activation_in_bytes();
  int64_t num_total_slots =
      kv_cache_manager_->num_blocks() * kv_cache_manager_->block_size();

  for (int32_t dp_rank = 0; dp_rank < options_.dp_size(); ++dp_rank) {
    double occupied_slots_ratio =
        static_cast<double>(num_occupied_slots[dp_rank]) / num_total_slots;
    double active_kv_cache_size_in_kilobytes =
        occupied_slots_ratio * GAUGE_VALUE(total_kv_cache_size_in_kilobytes);
    int64_t active_activation_size_in_kilobytes =
        active_activation_size_in_bytes[dp_rank] / 1024;

    MULTI_HISTOGRAM_OBSERVE(
        active_kv_cache_size_in_kilobytes,
        std::to_string(dp_rank),
        static_cast<int64_t>(active_kv_cache_size_in_kilobytes));

    if (::xllm::SchedulerConfig::get_instance().enable_chunked_prefill()) {
      MULTI_HISTOGRAM_OBSERVE(decode_active_activation_size_in_kilobytes,
                              std::to_string(dp_rank),
                              active_activation_size_in_kilobytes);
    } else {
      if (sequences[0]->is_first_token()) {
        MULTI_HISTOGRAM_OBSERVE(prefill_active_activation_size_in_kilobytes,
                                std::to_string(dp_rank),
                                active_activation_size_in_kilobytes);
      } else {
        MULTI_HISTOGRAM_OBSERVE(decode_active_activation_size_in_kilobytes,
                                std::to_string(dp_rank),
                                active_activation_size_in_kilobytes);
      }
    }
  }
}

void ContinuousScheduler::record_step_observation(std::vector<Batch>& batch) {
  const bool verbose_trace_enabled =
      ::xllm::VerboseTraceLogger::get_instance().enabled();
  // Ordinary members need request attribution only for a sampled batch or
  // the process-level batch summary. L3 requests are always indexed.
  const bool sampled =
      std::any_of(batch.begin(), batch.end(), [](const Batch& one_batch) {
        return one_batch.selected_for_batch_log();
      });
  rebuild_current_request_index(VLOG_IS_ON(2) || sampled);
  const bool collect_request_level = !current_request_by_id_.empty();
  pending_batch_observations_.clear();
  // Use a common dispatch timestamp across DP ranks to exclude scan-order skew.
  const int64_t step_accounted_at_ns = steady_now_ns();
  for (size_t dp_rank = 0; dp_rank < batch.size(); ++dp_rank) {
    Batch& one_batch = batch[dp_rank];
    const std::vector<uint32_t>& allowed_max_tokens =
        one_batch.get_allowed_max_tokens();
    BatchObservation observation = build_batch_observation_header(
        one_batch, static_cast<int64_t>(dp_rank), step_accounted_at_ns);
    observation.log_physical_batch = one_batch.selected_for_batch_log();
    if (observation.log_physical_batch) {
      observation.dispatched_sequences.reserve(std::min<size_t>(
          one_batch.size(), BatchObservation::kMaxLoggedMembers));
    }
    std::unordered_map<std::string, RequestBatchSlice> slices;
    std::vector<TraceStepDispatch> trace_steps;
    for (size_t i = 0; i < one_batch.size(); ++i) {
      Sequence* sequence = one_batch[i];
      if (sequence == nullptr) {
        continue;
      }
      accumulate_sequence_observation(*sequence,
                                      i,
                                      allowed_max_tokens,
                                      static_cast<int64_t>(dp_rank),
                                      collect_request_level,
                                      verbose_trace_enabled,
                                      observation,
                                      slices,
                                      trace_steps);
    }
    const SequenceStepBatchFootprint footprint{
        observation.total_tokens(),
        observation.sequence_count,
        static_cast<int64_t>(slices.size()),
        observation.prefill_sequences,
        observation.decode_sequences,
        observation.prefill_tokens,
        observation.decode_tokens};
    for (auto& dispatch : trace_steps) {
      dispatch.record.batch_footprint = footprint;
      dispatch.sequence->record_step(dispatch.record);
    }
    finalize_batch_observation(observation,
                               slices,
                               collect_request_level,
                               verbose_trace_enabled,
                               static_cast<int64_t>(dp_rank));
  }
}

void ContinuousScheduler::rebuild_current_request_index(
    bool collect_all_requests) {
  // Sequence -> owning Request lookup. Sequence has no back-pointer to its
  // Request, so it is rebuilt here each step. Kept as a member so the
  // completion accounting on the synchronous path can reuse it without
  // building a second map per step.
  current_request_by_id_.clear();
  if (collect_all_requests) {
    current_request_by_id_.reserve(running_requests_.size());
  }
  for (const std::shared_ptr<Request>& request : running_requests_) {
    if (request == nullptr) {
      continue;
    }
    const auto& context = request->observation_context();
    // Level 3 retention is request-scoped and independent of file logging.
    if (collect_all_requests ||
        (context.has_value() && context->trace_level() >= 3)) {
      current_request_by_id_.emplace(request->request_id(), request.get());
    }
  }
}

BatchObservation ContinuousScheduler::build_batch_observation_header(
    const Batch& one_batch,
    int64_t dp_rank,
    int64_t scheduled_at_ns) const {
  BatchObservation observation;
  observation.batch_id = one_batch.batch_id();
  observation.dp_rank = dp_rank;
  observation.sequence_count = static_cast<int64_t>(one_batch.size());
  observation.scheduled_at_ns = scheduled_at_ns;
  return observation;
}

void ContinuousScheduler::accumulate_sequence_observation(
    Sequence& sequence,
    size_t index_in_batch,
    const std::vector<uint32_t>& allowed_max_tokens,
    int64_t dp_rank,
    bool collect_request_level,
    bool verbose_trace_enabled,
    BatchObservation& observation,
    std::unordered_map<std::string, RequestBatchSlice>& slices,
    std::vector<TraceStepDispatch>& trace_steps) {
  // Count each sequence once per dispatch. Sample its prefix hit on first use.
  const bool first_schedule = sequence.num_scheduled() == 0;
  sequence.note_scheduled();
  // Cap remaining tokens by the per-sequence chunk budget for this dispatch.
  const size_t need_compute = sequence.num_need_compute_tokens();
  const size_t cap =
      index_in_batch < allowed_max_tokens.size()
          ? static_cast<size_t>(allowed_max_tokens[index_in_batch])
          : need_compute;
  const int64_t tokens_this_step =
      static_cast<int64_t>(std::min(need_compute, cap));
  const bool prefill_stage = sequence.is_prefill_stage();
  // Sampled before the forward pass, so it is the cache state this step
  // started from.
  const int32_t device_kv_tokens =
      static_cast<int32_t>(sequence.cached_tokens().size());
  // Shared-prefix tokens reused by this sequence, clamped by prompt length
  // and the usable KV cursor. The device cursor also includes tokens this
  // request computed in earlier steps.
  const int32_t prefix_cache_tokens =
      static_cast<int32_t>(sequence.num_prefix_cache_tokens());
  observation.prefix_cache_hit_tokens += prefix_cache_tokens;
  // A sequence's hit is fixed by admission, so one sample per sequence at
  // its first dispatch is a per-sequence distribution; sampling every
  // step would just repeat the same value.
  if (first_schedule) {
    MULTI_HISTOGRAM_OBSERVE(sequence_prefix_cache_hit_tokens,
                            std::to_string(dp_rank),
                            static_cast<int64_t>(prefix_cache_tokens));
  }
  // Normal-step breakdown: the stage this step actually computes. A step
  // that re-prefills a preempted sequence still counts here, so these
  // three always add up to num_scheduled().
  const SequenceStage sequence_stage = sequence.stage();
  sequence.note_scheduled_stage(sequence_stage);
  // A prefill starting from an empty KV cache, after this sequence has
  // already been scheduled at least once, means it was preempted (or lost
  // its blocks) and is now being recomputed. Counted for every request,
  // not only those that asked for step-level detail.
  const bool restart =
      prefill_stage && device_kv_tokens == 0 && sequence.num_scheduled() > 1;
  if (restart) {
    // The reason was recorded by whatever decided to preempt; a restart
    // with nothing recorded is reported as kv_lost rather than mislabelled.
    const PreemptionReason reason = sequence.take_pending_preemption_reason();
    const PreemptionReason counted_reason = reason == PreemptionReason::UNKNOWN
                                                ? PreemptionReason::KV_LOST
                                                : reason;
    MULTI_COUNTER_ADD(requeue_total, preemption_reason_name(counted_reason), 1);
    COUNTER_ADD(recompute_tokens_total, tokens_this_step);
    sequence.note_rescheduled(counted_reason);
  }
  if (prefill_stage) {
    observation.prefill_sequences += 1;
    observation.prefill_tokens += tokens_this_step;
  } else {
    observation.decode_sequences += 1;
    observation.decode_tokens += tokens_this_step;
  }
  // Always accumulated: this both feeds request_count (an always-on
  // metric) and carries the per-request token slice used below.
  RequestBatchSlice& slice = slices[sequence.request_id()];
  slice.tokens += tokens_this_step;
  slice.any_prefill = slice.any_prefill || prefill_stage;
  Request* owning_request = nullptr;
  if (collect_request_level) {
    const auto it = current_request_by_id_.find(sequence.request_id());
    if (it != current_request_by_id_.end()) {
      owning_request = it->second;
    }
  }
  std::optional<int64_t> receive_to_first_dispatch_ns;
  if (first_schedule && owning_request &&
      owning_request->state().decode_handoff) {
    const auto received = owning_request->state().decode_handoff->received;
    const int64_t received_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            received.time_since_epoch())
            .count();
    receive_to_first_dispatch_ns = observation.scheduled_at_ns - received_ns;
  }
  if (owning_request != nullptr) {
    // Retain bounded step history for requests with trace level 3 or higher.
    const std::optional<proto::RequestObservationContext>& context =
        owning_request->observation_context();
    if (context.has_value() && context->trace_level() >= 3) {
      SequenceStepRecord record;
      record.batch_id = observation.batch_id;
      record.dp_rank = observation.dp_rank;
      record.tokens = static_cast<int32_t>(tokens_this_step);
      record.device_kv_tokens = device_kv_tokens;
      record.prefix_cache_tokens = prefix_cache_tokens;
      record.scheduler_kv_tokens =
          static_cast<int32_t>(sequence.kv_cache_tokens_num());
      record.prefill = prefill_stage;
      record.restart = restart;
      record.scheduled_at_ns = observation.scheduled_at_ns;
      record.receive_to_first_dispatch_ns = receive_to_first_dispatch_ns;
      trace_steps.push_back({&sequence, std::move(record)});
    }
  }
  // Only materialize identity for a displayed member or a budgeted L3 request.
  const auto* correlation =
      verbose_trace_enabled ? step_dispatch_trace_correlation(owning_request)
                            : nullptr;
  if (correlation || (observation.log_physical_batch &&
                      index_in_batch < BatchObservation::kMaxLoggedMembers)) {
    observation.dispatched_sequences.push_back(
        {sequence.request_id(),
         sequence.sample_sequence_id(),
         sequence.sample_sequence_slot(),
         static_cast<uint64_t>(index_in_batch),
         prefill_stage,
         tokens_this_step,
         device_kv_tokens,
         prefix_cache_tokens,
         {},
         std::nullopt,
         receive_to_first_dispatch_ns});
    auto& member = observation.dispatched_sequences.back();
    if (owning_request && owning_request->observation_context()) {
      const auto& ids = owning_request->observation_context()->correlation();
      member.request_uid = ids.request_uid();
      if (ids.has_attempt_seq()) {
        member.attempt_seq = ids.attempt_seq();
      }
    }
    trace_request_step_dispatch(correlation,
                                observation.dispatched_sequences.back(),
                                observation,
                                tokens_this_step,
                                prefix_cache_tokens,
                                device_kv_tokens);
  }
}

void ContinuousScheduler::finalize_batch_observation(
    BatchObservation& observation,
    const std::unordered_map<std::string, RequestBatchSlice>& slices,
    bool collect_request_level,
    bool verbose_trace_enabled,
    int64_t dp_rank) {
  observation.request_count = static_cast<int64_t>(slices.size());
  observation.stage = classify_batch_stage(observation.prefill_sequences,
                                           observation.decode_sequences);
  // Write the original membership before overlap or beam selection can
  // replace it. Request-level detail logging keeps its separate line budget.
  if (verbose_trace_enabled && observation.log_physical_batch) {
    XLLM_VERBOSE_TRACE() << observation.format_dispatch_line();
  }
  // Same numbers attributed to each member request, so the request-level
  // terminal summary can report batch size/stage/token history too. One
  // index lookup per distinct request, and only when request-level
  // collection is on.
  if (collect_request_level) {
    for (const auto& [request_id, slice] : slices) {
      const auto it = current_request_by_id_.find(request_id);
      if (it == current_request_by_id_.end() || it->second == nullptr) {
        continue;
      }
      if (const std::shared_ptr<RequestObservationCollector>& collector =
              it->second->observation_collector()) {
        collector->record_batch_participation(
            observation, slice.tokens, slice.any_prefill);
      }
    }
  }
  MULTI_HISTOGRAM_OBSERVE(batch_sequence_count,
                          std::to_string(dp_rank),
                          observation.sequence_count);
  MULTI_HISTOGRAM_OBSERVE(
      batch_request_count, std::to_string(dp_rank), observation.request_count);
  if (observation.prefill_tokens > 0) {
    MULTI_HISTOGRAM_OBSERVE(prefill_step_token_count,
                            std::to_string(dp_rank),
                            observation.prefill_tokens);
  }
  if (observation.decode_tokens > 0) {
    MULTI_HISTOGRAM_OBSERVE(decode_step_token_count,
                            std::to_string(dp_rank),
                            observation.decode_tokens);
  }
  // Move the dispatch membership along with the original rank observation.
  pending_batch_observations_.push_back(std::move(observation));
}

void ContinuousScheduler::record_synchronous_step_duration(
    std::vector<Batch>& batch,
    int64_t elapsed_ns) {
  const int64_t elapsed_ms = elapsed_ns / 1'000'000;
  for (size_t dp_rank = 0; dp_rank < batch.size(); ++dp_rank) {
    MULTI_HISTOGRAM_OBSERVE(
        batch_step_milliseconds, std::to_string(dp_rank), elapsed_ms);
  }
  // Synchronous step() has applied results when it returns; account them now.
  record_step_completion(batch,
                         pending_batch_observations_,
                         current_request_by_id_,
                         steady_now_ns());
}

bool ContinuousScheduler::step_dispatch_trace_budget_available() {
  constexpr int64_t kWindowNs = 1'000'000'000;
  constexpr uint32_t kMaxLinesPerWindow = 1000;
  const int64_t now = steady_now_ns();
  if (now - step_dispatch_trace_window_start_ns_ >= kWindowNs) {
    step_dispatch_trace_window_start_ns_ = now;
    step_dispatch_trace_lines_in_window_ = 0;
  }
  if (step_dispatch_trace_lines_in_window_ >= kMaxLinesPerWindow) {
    return false;
  }
  ++step_dispatch_trace_lines_in_window_;
  return true;
}

namespace {

const proto::RequestCorrelation* request_trace_correlation(
    const Request* request) {
  if (request != nullptr && request->observation_context().has_value()) {
    return &request->observation_context()->correlation();
  }
  return nullptr;
}

void append_sequence_step_identity(detail::VerboseTraceMessage& line,
                                   const SequenceStepIdentity& sequence,
                                   const BatchObservation& observation,
                                   const proto::RequestCorrelation* correlation,
                                   bool detailed) {
  line << " producer_id=" << batch_log_producer_id()
       << " batch_id=" << observation.batch_id
       << " dp_rank=" << observation.dp_rank;
  const bool has_uid =
      correlation != nullptr && !correlation->request_uid().empty();
  if (has_uid) {
    line << " request_uid=" << correlation->request_uid();
  }
  if (!has_uid || detailed) {
    line << " request_id=" << sequence.request_id;
  }
  if (correlation != nullptr && correlation->has_attempt_seq()) {
    line << " attempt_seq=" << correlation->attempt_seq();
  }
  line << " sequence_slot=" << sequence.sequence_slot;
  if (detailed) {
    line << " batch_sequence_index=" << sequence.batch_sequence_index;
  }
}

// Successfully applying a step may produce no generated token, e.g. for
// chunked prefill. This status describes result processing at the Scheduler.
const char* sequence_step_completion_status(const Sequence* sequence) {
  if (sequence == nullptr) {
    return "unmatched";
  }
  if (sequence->cancelled()) {
    return "cancelled";
  }
  return sequence->error_status().has_value() ? "failed" : "processed";
}

}  // namespace

const proto::RequestCorrelation*
ContinuousScheduler::step_dispatch_trace_correlation(const Request* request) {
  if (request == nullptr) {
    return nullptr;
  }
  const auto& context = request->observation_context();
  if (!context.has_value() || context->trace_level() < 3 ||
      !step_dispatch_trace_budget_available()) {
    return nullptr;
  }
  return &context->correlation();
}

void ContinuousScheduler::trace_request_step_dispatch(
    const proto::RequestCorrelation* correlation,
    const SequenceStepIdentity& sequence,
    const BatchObservation& observation,
    int64_t tokens_this_step,
    int32_t prefix_cache_tokens,
    int32_t device_kv_tokens) {
  if (correlation == nullptr) {
    return;
  }
  detail::VerboseTraceMessage line;
  line << "event=request_step_dispatch";
  append_sequence_step_identity(
      line, sequence, observation, correlation, /*detailed=*/true);
  line << " batch_member_count=" << observation.sequence_count
       << " tokens_this_step=" << tokens_this_step
       << " prefix_cache_tokens=" << prefix_cache_tokens
       << " device_kv_tokens=" << device_kv_tokens;
}

size_t ContinuousScheduler::trace_sequence_step_completions(
    Batch& batch,
    const BatchObservation& observation,
    const std::unordered_map<std::string, Request*>& request_by_id) {
  // The result path can reorder or replace Sequence objects. Resolve by the
  // forward path's sample identity and emit in the original dispatch order.
  std::unordered_map<std::string, const Sequence*> completed_by_id;
  completed_by_id.reserve(batch.size());
  for (size_t i = 0; i < batch.size(); ++i) {
    if (const Sequence* sequence = batch[i]) {
      completed_by_id.emplace(sequence->sample_sequence_id(), sequence);
    }
  }

  size_t missed_sequences = 0;
  const bool detailed = VLOG_IS_ON(3);
  for (const SequenceStepIdentity& dispatched :
       observation.dispatched_sequences) {
    const auto result = completed_by_id.find(dispatched.sequence_id);
    const Sequence* sequence =
        result == completed_by_id.end() ? nullptr : result->second;
    const auto owner = request_by_id.find(dispatched.request_id);
    const Request* request =
        owner == request_by_id.end() ? nullptr : owner->second;
    const char* outcome = sequence_step_completion_status(sequence);
    missed_sequences += static_cast<size_t>(
        dispatched.batch_sequence_index < BatchObservation::kMaxLoggedMembers &&
        std::string_view(outcome) != "processed");
    detail::VerboseTraceMessage line;
    line << "event=sequence_step_completed";
    append_sequence_step_identity(line,
                                  dispatched,
                                  observation,
                                  request_trace_correlation(request),
                                  detailed);
    line << " outcome=" << outcome;
  }
  return missed_sequences;
}

void ContinuousScheduler::record_overlap_step_completion(
    std::vector<Batch>& last_batch) {
  record_step_completion(last_batch,
                         last_batch_observations_,
                         last_request_by_id_,
                         steady_now_ns());
  // Only the overlap path spans the next dispatch before reclaim.
  const size_t batch_count =
      std::min(last_batch.size(), last_batch_observations_.size());
  for (size_t i = 0; i < batch_count; ++i) {
    const BatchObservation& observation = last_batch_observations_[i];
    MULTI_HISTOGRAM_OBSERVE(batch_step_interval_milliseconds,
                            std::to_string(observation.dp_rank),
                            observation.elapsed_ns() / 1'000'000);
  }
}

void ContinuousScheduler::record_step_completion(
    std::vector<Batch>& batch,
    std::vector<BatchObservation>& observations,
    const std::unordered_map<std::string, Request*>& request_by_id,
    int64_t finished_at_ns) {
  const size_t batch_count = std::min(batch.size(), observations.size());
  const bool verbose_trace_enabled =
      VerboseTraceLogger::get_instance().enabled();
  // Per-request view of the reclaimed/missed counts for this dp-rank batch,
  // so a request with several sequences here is folded in once with their sum
  // instead of once per sequence.
  struct RequestCompletion {
    int64_t reclaimed = 0;
    int64_t missed = 0;
  };
  std::unordered_map<Request*, RequestCompletion> completions;
  for (size_t dp_rank = 0; dp_rank < batch_count; ++dp_rank) {
    Batch& one_batch = batch[dp_rank];
    BatchObservation& observation = observations[dp_rank];
    observation.finished_at_ns = finished_at_ns;
    const int64_t batch_elapsed_ns = observation.elapsed_ns();
    completions.clear();
    if (!request_by_id.empty()) {
      completions.reserve(one_batch.size());
    }
    for (size_t i = 0; i < one_batch.size(); ++i) {
      Sequence* sequence = one_batch[i];
      if (sequence == nullptr) {
        continue;
      }
      // The original batch has been processed on both execution paths.
      // A successful step can still produce no token, e.g. chunked prefill.
      const bool got_real_result =
          !sequence->cancelled() && !sequence->error_status().has_value();
      sequence->record_step_reclaim(
          observation.batch_id, got_real_result, batch_elapsed_ns);
      if (request_by_id.empty()) {
        continue;
      }
      const auto it = request_by_id.find(sequence->request_id());
      if (it == request_by_id.end() || it->second == nullptr) {
        continue;
      }
      RequestCompletion& completion = completions[it->second];
      completion.reclaimed += static_cast<int64_t>(got_real_result);
      completion.missed += static_cast<int64_t>(!got_real_result);
    }
    if (verbose_trace_enabled && !observation.dispatched_sequences.empty()) {
      const size_t missed_sequences = trace_sequence_step_completions(
          one_batch, observation, request_by_id);
      if (observation.log_physical_batch) {
        XLLM_VERBOSE_TRACE()
            << observation.format_completion_line(missed_sequences);
      }
    }
    for (const auto& [request, completion] : completions) {
      if (const std::shared_ptr<RequestObservationCollector>& collector =
              request->observation_collector()) {
        collector->record_batch_completion(
            batch_elapsed_ns, completion.reclaimed, completion.missed);
      }
    }
  }
}

bool ContinuousScheduler::try_complete_pause() {
  if (pause_state_.load(std::memory_order_acquire) != PauseState::PAUSING) {
    return false;
  }

  const PauseMode mode = pause_mode_.load(std::memory_order_acquire);

  // WAIT mode: do not preempt. Let already-running requests finish naturally,
  // and only transition to PAUSED once nothing is left running/in-flight. We
  // return false here so step() proceeds with normal scheduling to drain them.
  // Ongoing requests complete before the engine pauses.
  if (mode == PauseMode::WAIT) {
    const bool last_batch_in_flight =
        options_.enable_schedule_overlap() && !is_first_step_ &&
        !std::all_of(last_batch_.begin(),
                     last_batch_.end(),
                     [](const Batch& b) { return b.empty(); });
    if (!running_requests_.empty() || last_batch_in_flight) {
      return false;  // still draining; keep stepping normally
    }
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO) << "Scheduler paused (WAIT mode: all in-flight requests drained, "
                 "KV cache preserved)";
    return true;
  }

  // KEEP / ABORT: drain the in-flight overlap pipeline first.
  //
  // With enable_schedule_overlap, a forward batch may still be in flight on the
  // device (tracked by last_batch_). We must collect its results and let the
  // sequence/KV state settle BEFORE deallocating KV cache, otherwise we would
  // free blocks that the in-flight forward still reads/writes, corrupting the
  // recomputation after resume (garbled output).
  if (options_.enable_schedule_overlap() && !is_first_step_) {
    const bool last_batch_all_empty = std::all_of(
        last_batch_.begin(), last_batch_.end(), [](const Batch& one_batch) {
          return one_batch.empty();
        });
    if (!last_batch_all_empty) {
      engine_->update_last_step_result(last_batch_);
      record_overlap_step_completion(last_batch_);
      process_batch_output(true);
    }
    last_batch_.clear();
    last_batch_.resize(options_.dp_size());
    last_running_requests_.clear();
    last_running_sequences_.clear();
    is_first_step_ = true;
  }

  // Now the pipeline is drained; handle running requests per mode.
  if (mode == PauseMode::ABORT) {
    abort_all_running_requests();
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO)
        << "Scheduler paused (ABORT mode: all running requests cancelled)";
  } else {  // KEEP
    preempt_all_running_requests();
    {
      std::lock_guard<std::mutex> lock(pause_mutex_);
      pause_state_.store(PauseState::PAUSED, std::memory_order_release);
    }
    pause_cv_.notify_all();
    LOG(INFO) << "Scheduler paused (KEEP mode: requests preempted to waiting "
                 "queue, KV cache freed, will re-prefill on resume)";
  }
  return true;
}

// ============== Async RL training support: Pause/Resume ==============
void ContinuousScheduler::reset_prefix_cache() {
  if (kv_cache_manager_ != nullptr) {
    kv_cache_manager_->reset_prefix_cache();
  }
  if (linear_prefix_admission_policy_ != nullptr) {
    linear_prefix_admission_policy_->reset();
  }
}

void ContinuousScheduler::pause(PauseMode mode) {
  const char* mode_str = mode == PauseMode::KEEP    ? "KEEP"
                         : mode == PauseMode::ABORT ? "ABORT"
                                                    : "WAIT";
  LOG(INFO) << "Pausing scheduler (mode=" << mode_str << ")";

  // Publish the mode before the state so the loop thread, upon observing
  // PAUSING, reads a consistent mode.
  pause_mode_.store(mode, std::memory_order_relaxed);

  PauseState expected = PauseState::RUNNING;
  if (!pause_state_.compare_exchange_strong(expected,
                                            PauseState::PAUSING,
                                            std::memory_order_release,
                                            std::memory_order_relaxed)) {
    LOG(WARNING) << "Scheduler already paused or pausing";
    return;
  }

  LOG(INFO) << "Scheduler pause requested (mode=" << mode_str
            << "). Running requests: " << running_requests_.size();
}

bool ContinuousScheduler::wait_until_paused(int64_t timeout_ms) {
  std::unique_lock<std::mutex> lock(pause_mutex_);
  // Wait until the transition settles: either fully PAUSED, or no longer
  // pausing at all (e.g. a concurrent resume() moved it back to RUNNING).
  // This avoids hanging forever if pause() was a no-op or resume() raced in.
  auto settled = [this] {
    return pause_state_.load(std::memory_order_acquire) != PauseState::PAUSING;
  };
  bool ok;
  if (timeout_ms < 0) {
    pause_cv_.wait(lock, settled);
    ok = true;
  } else {
    ok = pause_cv_.wait_for(
        lock, std::chrono::milliseconds(timeout_ms), settled);
  }
  // Only report "paused" if we actually ended up PAUSED.
  return ok &&
         pause_state_.load(std::memory_order_acquire) == PauseState::PAUSED;
}

void ContinuousScheduler::resume() {
  LOG(INFO) << "Resuming scheduler";

  // Resume from either PAUSING or PAUSED. Using exchange() unconditionally sets
  // RUNNING and returns the previous state, so a resume() issued before step()
  // has advanced PAUSING -> PAUSED still works. Hold the lock and notify so any
  // thread blocked in wait_until_paused() is released.
  PauseState prev;
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    prev =
        pause_state_.exchange(PauseState::RUNNING, std::memory_order_acq_rel);
  }
  pause_cv_.notify_all();
  if (prev == PauseState::RUNNING) {
    LOG(WARNING) << "Scheduler was not paused; resume() is a no-op";
    return;
  }

  LOG(INFO) << "Scheduler resumed. Preempted requests in waiting queue: "
            << get_waiting_requests_num()
            << " (will need re-prefill with new weights)";
}

bool ContinuousScheduler::is_paused() const {
  auto state = pause_state_.load(std::memory_order_acquire);
  return state == PauseState::PAUSED || state == PauseState::PAUSING;
}

void ContinuousScheduler::preempt_all_running_requests() {
  const size_t total_to_preempt =
      running_requests_.size() + decode_queue_->size() + chunk_queue_->size();
  if (total_to_preempt == 0) {
    return;
  }

  LOG(INFO) << "Preempting " << total_to_preempt
            << " running requests for pause";

  size_t preempted_count = 0;

  // Preempt a single request: free its KV cache and move it back to the
  // prefill queue so it will be re-prefilled on resume.
  auto preempt_one = [&](const std::shared_ptr<Request>& request) {
    if (!request) {
      return;
    }

    // Skip already finished requests
    if (request->finished()) {
      dp_request_load_.remove(request);
      return;
    }

    // Deallocate KV cache blocks (critical for RL weight updates)
    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());

    // Mark as preempted
    request->set_preempted(PreemptionReason::PAUSE);
    dp_request_load_.mark_waiting(request);

    // Push back to prefill queue (will need re-prefill on resume)
    prefill_queue_->push(request);

    preempted_count++;
  };

  // 1. Requests selected into the current batch.
  for (auto& request : running_requests_) {
    preempt_one(request);
  }

  // 2. Chunked prefill continuations in the chunk queue.
  while (!chunk_queue_->empty()) {
    preempt_one(chunk_queue_->top());
    chunk_queue_->pop_top();
  }

  // 3. Active decoding requests still waiting in the decode queue. These were
  // pushed back to decode_queue_ at the start of the step but were not selected
  // into running_requests_ (e.g. budget exhausted, or this step scheduled
  // prefill so decode was skipped). They still hold KV cache and must be
  // preempted as well.
  while (!decode_queue_->empty()) {
    preempt_one(decode_queue_->top());
    decode_queue_->pop_top();
  }

  // Clear running state
  running_requests_.clear();
  running_sequences_.clear();
  running_sequences_budgets_.clear();

  LOG(INFO) << "Preempted " << preempted_count
            << " requests, KV cache freed, moved to prefill queue";
}

void ContinuousScheduler::abort_all_running_requests() {
  const size_t total_to_abort = running_requests_.size() +
                                decode_queue_->size() + chunk_queue_->size() +
                                decode_restore_waiting_.size();
  if (total_to_abort == 0) {
    return;
  }

  LOG(INFO) << "Aborting " << total_to_abort << " running requests";

  size_t aborted_count = 0;

  // Abort a single request: free its KV cache and notify the client. Unlike
  // KEEP, aborted requests are NOT pushed back to the prefill queue.
  auto abort_one = [&](const std::shared_ptr<Request>& request) {
    if (!request) {
      return;
    }
    if (request->finished()) {
      dp_request_load_.remove(request);
      return;
    }

    clear_mtp_bootstrap(request.get());
    kv_cache_manager_->deallocate(request.get());
    request->set_cancel();
    dp_request_load_.remove(request);
    response_processor_->process_failed_request(
        request,
        {StatusCode::CANCELLED, "Request aborted due to scheduler pause"});
    aborted_count++;
  };

  // 1. Requests selected into the current batch.
  for (auto& request : running_requests_) {
    abort_one(request);
  }

  // 2. Chunked prefill continuations in the chunk queue.
  while (!chunk_queue_->empty()) {
    abort_one(chunk_queue_->top());
    chunk_queue_->pop_top();
  }

  // 3. Active decoding requests still waiting in the decode queue.
  while (!decode_queue_->empty()) {
    abort_one(decode_queue_->top());
    decode_queue_->pop_top();
  }

  // 4. Decode victims that are waiting for D2H publication or HBM capacity.
  while (!decode_restore_waiting_.empty()) {
    abort_one(decode_restore_waiting_.front().request);
    decode_restore_waiting_.pop_front();
  }

  // Clear running state.
  running_requests_.clear();
  running_sequences_.clear();
  running_sequences_budgets_.clear();

  LOG(INFO) << "Aborted " << aborted_count
            << " requests, KV cache freed (not rescheduled)";
}

bool ContinuousScheduler::retire_terminal_input_request(
    const std::shared_ptr<Request>& request) {
  request->update_embedding_receive_status();
  request->update_connection_status();
  const auto error = request->error_status();
  if (!error && !request->finished() && !request->cancelled()) {
    return false;
  }
  release_failed_request(request);
  // error_status includes safe-point deadline expiry. Do not submit completion
  // first: the response processor's terminal claim would hide the expiry.
  if (error) {
    response_processor_->process_failed_request(request, *error);
  } else {
    response_processor_->process_completed_request(request);
  }
  return true;
}

void ContinuousScheduler::queue_embedding_admission(
    std::shared_ptr<Request> request) {
  // Drained only when receives_embeddings_ holds.
  CHECK(receives_embeddings_);
  // Counted as waiting work until drain or clear takes it out.
  embedding_admission_requests_.fetch_add(1, std::memory_order_relaxed);
  embedding_admission_.submit(std::move(request));
}

void ContinuousScheduler::clear_embedding_admission() {
  const std::vector<std::shared_ptr<Request>> routing =
      embedding_routing_.take_all();
  const std::vector<std::shared_ptr<Request>> pending =
      embedding_admission_.take_all();
  // Unrouted requests have not started a receive or a prefetch.
  for (const auto& request : routing) {
    release_failed_request(request);
    decrement_pending(prefetching_requests_);
  }
  for (const auto& request : pending) {
    request->release_embedding_receive();
    release_failed_request(request);
    decrement_pending(embedding_admission_requests_);
  }
}

void ContinuousScheduler::drain_embedding_admission() {
  std::vector<std::shared_ptr<Request>> pending =
      embedding_admission_.take_all();
  // Requests still waiting stay counted and rejoin under one lock, instead of
  // taking the mutex once per waiting request.
  std::vector<std::shared_ptr<Request>> retry;
  retry.reserve(pending.size());
  for (auto& request : pending) {
    if (!retire_terminal_input_request(request) &&
        (!request->can_admit_embedding_receive() ||
         !enqueue_input_ready_request(request))) {
      retry.emplace_back(std::move(request));
      continue;
    }
    decrement_pending(embedding_admission_requests_);
  }
  if (!retry.empty()) {
    embedding_admission_.submit_all(std::move(retry));
  }
}

}  // namespace xllm
