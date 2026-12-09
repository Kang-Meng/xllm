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

#include "scheduler/scheduler_policy.h"

#include <absl/time/clock.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "async_response_processor.h"
#include "common/metrics.h"
#include "core/common/instance_role_util.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "framework/batch/batch_factory.h"
#include "framework/lora/lora_config.h"
#include "framework/lora/lora_metrics.h"
#include "framework/model/model_args.h"
#include "framework/request/priority_comparator.h"
#include "scheduler/linear_prefix_admission_policy.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

bool supports_chunked_embedding_receive(
    const BatchMode& batch_mode,
    const ContinuousScheduler::Options& options) {
  return batch_mode.enable_chunked_prefill && options.nnodes() == 1 &&
         options.cp_size() == 1 && options.num_speculative_tokens() == 0 &&
         !(batch_mode.enable_mix_batch &&
           batch_mode.priority_strategy == "multi_slo_and_prio");
}

namespace {

std::vector<size_t> count_prefill_requests_per_dp(const SchedulerState& state) {
  const size_t dp_size = state.options.dp_size();
  std::vector<size_t> counts(dp_size, 0);
  for (const auto& request : state.running_requests) {
    if (!request) {
      continue;
    }
    std::vector<uint8_t> counted(dp_size, 0);
    for (const auto& sequence : request->sequences()) {
      if (!sequence || !sequence->is_prefill_stage()) {
        continue;
      }
      const int32_t rank = sequence->dp_rank();
      if (rank >= 0 && static_cast<size_t>(rank) < dp_size && !counted[rank]) {
        ++counts[rank];
        counted[rank] = 1;
      }
    }
  }
  return counts;
}

// Shared prefix hits advance the KV cursor without computing new tokens.
size_t private_kv_tokens(const Sequence& sequence) {
  const size_t shared_tokens = sequence.num_prefix_cache_tokens();
  const size_t cached_tokens = sequence.kv_cache_tokens_num();
  return cached_tokens > shared_tokens ? cached_tokens - shared_tokens : 0;
}

// Drops a prefix-cache match that is the only KV a pending sequence holds.
void release_shared_prefix_match(Sequence* seq, SchedulerState& state) {
  const bool has_shared_kv = seq->kv_state().shared_tokens_num() > 0 ||
                             seq->host_kv_state().shared_tokens_num() > 0;
  if (has_shared_kv && private_kv_tokens(*seq) == 0) {
    state.kv_cache_manager->deallocate(seq);
  }
}

// Align chunk down to kv_split_size*block_size.
// TODO: refactor kv-split block mapping to remove this limitation.
inline size_t maybe_align_cp_chunk_tokens(size_t num_tokens,
                                          int32_t kv_split_size,
                                          int32_t block_size,
                                          size_t remaining_in_seq) {
  if (kv_split_size <= 1) {
    return num_tokens;
  }
  if (block_size <= 0 || num_tokens == 0) {
    return num_tokens;
  }
  if (num_tokens >= remaining_in_seq) {
    return num_tokens;
  }
  const size_t kv_term =
      static_cast<size_t>(kv_split_size) * static_cast<size_t>(block_size);
  if (num_tokens < kv_term) {
    return num_tokens;
  }
  return (num_tokens / kv_term) * kv_term;
}

// Estimate extra blocks needed for a decode step with speculative tokens.
size_t estimate_decode_extra_blocks(Sequence* sequence,
                                    size_t updated_num_tokens,
                                    size_t block_size) {
  const size_t num_blocks = sequence->kv_state().num_blocks(BlockType::KV);
  const size_t num_blocks_needed =
      (updated_num_tokens + block_size - 1) / block_size;
  if (num_blocks_needed > num_blocks) {
    return num_blocks_needed - num_blocks;
  }
  if (sequence->check_beam_search() &&
      !sequence->kv_state().src_blocks().empty() &&
      sequence->kv_state().need_swap()) {
    return 1;
  }
  return 0;
}

size_t get_sequence_free_blocks_for_rank(KVCacheManager* kv_cache_manager,
                                         int32_t dp_rank) {
  const auto free_blocks = kv_cache_manager->num_free_blocks();
  if (free_blocks.empty()) {
    return 0;
  }
  if (dp_rank >= 0 && static_cast<size_t>(dp_rank) < free_blocks.size()) {
    return free_blocks[dp_rank];
  }
  return util::max(free_blocks);
}

// Blocks a prefill-stage sequence (e.g. an in-flight host restore) still
// needs to reach its full length.
size_t missing_footprint_blocks(Sequence& sequence, size_t block_size) {
  if (!sequence.is_prefill_stage()) {
    return 0;
  }
  const size_t footprint = util::ceil_div(sequence.num_tokens(), block_size);
  const size_t held = sequence.kv_state().num_blocks(BlockType::KV);
  return footprint > held ? footprint - held : 0;
}

void restore_skipped_requests(
    RequestPriorityQueue* queue,
    const std::vector<std::shared_ptr<Request>>& skipped) {
  for (auto it = skipped.rbegin(); it != skipped.rend(); ++it) {
    queue->push(*it);
  }
}

size_t maybe_cap_linear_state_prefill_chunk(size_t current_tokens,
                                            size_t candidate_tokens,
                                            const SchedulerState& state,
                                            Sequence* seq) {
  if (candidate_tokens == 0 || !state.enable_prefix_cache ||
      !has_linear_attention_layers(state.model_args) ||
      state.kv_cache_manager == nullptr) {
    return candidate_tokens;
  }
  // Decode does not publish LINEAR checkpoints, so its prefill chunks stay
  // on the normal token budget.
  if (state.options.instance_role().has_value() &&
      state.options.instance_role().value() == InstanceRole::DECODE) {
    return candidate_tokens;
  }

  const int32_t checkpoint_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const int32_t block_size = state.kv_cache_manager->block_size();
  if (checkpoint_stride <= 0 || block_size <= 0) {
    return candidate_tokens;
  }

  // Align to next checkpoint boundary
  const size_t stride = static_cast<size_t>(checkpoint_stride);
  const size_t prompt_tokens = seq->num_prompt_tokens();
  const size_t offset = current_tokens % stride;
  size_t tokens_to_next_checkpoint = (offset == 0) ? stride : (stride - offset);

  // Handle tail checkpoint (unaligned prompt end)
  // If prompt length is not aligned to checkpoint_stride and exceeds one block,
  // we need to stop at the last block-aligned position before the prompt end.
  const size_t tail_align =
      SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
          static_cast<size_t>(block_size));
  const size_t block_aligned_tail = (prompt_tokens / tail_align) * tail_align;

  const bool has_unaligned_tail = (prompt_tokens > tail_align) &&
                                  (block_aligned_tail != prompt_tokens) &&
                                  (block_aligned_tail % stride != 0);

  if (has_unaligned_tail && block_aligned_tail > current_tokens) {
    tokens_to_next_checkpoint = std::min(tokens_to_next_checkpoint,
                                         block_aligned_tail - current_tokens);
  }

  // A frequently reused front prefix can end between chunk boundaries. Stop
  // the next chunk there once that prefix has been seen often enough.
  const size_t hot_prefix =
      state.linear_prefix_admission_policy == nullptr
          ? 0
          : state.linear_prefix_admission_policy->plan_checkpoint(seq);
  if (seq->kv_state().prefix_cache_matched() && hot_prefix > current_tokens) {
    tokens_to_next_checkpoint =
        std::min(tokens_to_next_checkpoint, hot_prefix - current_tokens);
  }

  return std::min(candidate_tokens, tokens_to_next_checkpoint);
}

// Ends a chunk at or before ready_tokens with the alignment of a chunk limited
// by budget. Returns cached_tokens when no aligned end fits.
size_t align_prefill_end(size_t cached_tokens,
                         size_t ready_tokens,
                         const SchedulerState& state,
                         Sequence* seq) {
  if (ready_tokens <= cached_tokens) {
    return cached_tokens;
  }
  size_t tokens = maybe_align_cp_chunk_tokens(
      ready_tokens - cached_tokens,
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective(),
      state.kv_cache_manager->block_size(),
      seq->num_tokens() - cached_tokens);
  tokens =
      maybe_cap_linear_state_prefill_chunk(cached_tokens, tokens, state, seq);
  CHECK_LE(tokens, ready_tokens - cached_tokens);
  return cached_tokens + tokens;
}

void reserve_full_footprint(const Sequence& sequence,
                            size_t block_size,
                            std::vector<size_t>& reserved_full_footprint) {
  const int32_t dp_rank = sequence.dp_rank();
  CHECK(dp_rank >= 0 &&
        dp_rank < static_cast<int32_t>(reserved_full_footprint.size()))
      << "seq dp_rank=" << dp_rank << " out of range [0,"
      << reserved_full_footprint.size() << ")";
  reserved_full_footprint[dp_rank] +=
      (sequence.num_tokens() + block_size - 1) / block_size;
}

// A started prefill still needs its full footprint once its inputs arrive.
void reserve_full_footprints(Request& request,
                             const SchedulerState& state,
                             std::vector<size_t>& reserved_full_footprint) {
  const size_t block_size =
      static_cast<size_t>(state.kv_cache_manager->block_size());
  for (const auto& sequence : request.sequences()) {
    if (!sequence->finished() && private_kv_tokens(*sequence) > 0) {
      reserve_full_footprint(*sequence, block_size, reserved_full_footprint);
    }
  }
}

}  // namespace

// =============================================================================
// Construction
// =============================================================================

SchedulerPolicy::SchedulerPolicy(const BatchMode& mode,
                                 const ContinuousScheduler::Options& options)
    : batch_mode_(mode), options_(options) {}

bool SchedulerPolicy::supports_load_aware_routing(
    const SchedulerState& state) const {
  return !state.options.enable_disagg_pd() || is_pd_prefill_role(state.options);
}

void SchedulerPolicy::track_dp_request(const std::shared_ptr<Request>& request,
                                       const SchedulerState& state) {
  if (supports_load_aware_routing(state) && state.dp_request_load != nullptr) {
    state.dp_request_load->track_waiting(request);
  }
}

bool SchedulerPolicy::bind_prefill_dp(
    const std::shared_ptr<Request>& request,
    const SchedulerState& state,
    const std::vector<size_t>& reserved_footprint) {
  if (!supports_load_aware_routing(state) || request->sequences().size() != 1 ||
      request->check_beam_search() || request->best_of() != 1) {
    return true;
  }
  Sequence* sequence = request->sequences().front().get();
  if (sequence->dp_rank() >= 0 || sequence->has_any_blocks()) {
    if (sequence->dp_rank_pinned()) {
      // pin_receive_dp_rank() routed it without tracking; it is waiting load
      // on that rank once queued.
      track_dp_request(request, state);
    }
    return true;
  }
  if (state.dp_request_load == nullptr) {
    return true;
  }
  const int32_t selected = choose_prefill_dp_rank(*sequence,
                                                  state,
                                                  reserved_footprint,
                                                  /*pending_per_dp=*/{});
  if (selected < 0) {
    return false;
  }
  sequence->set_dp_rank(selected);
  track_dp_request(request, state);
  return true;
}

void SchedulerPolicy::pin_receive_dp_rank(
    const std::vector<std::shared_ptr<Request>>& requests,
    const SchedulerState& state) {
  const size_t dp_size = state.dp_request_load == nullptr
                             ? 0
                             : state.dp_request_load->waiting().size();
  // Requests routed in this call are not in the load counts yet.
  std::vector<size_t> pending_per_dp(dp_size, 0);
  for (const auto& request : requests) {
    Sequence* first = request->sequences().front().get();
    int32_t dp_rank = -1;
    if (dp_size > 0 && supports_load_aware_routing(state) &&
        request->sequences().size() == 1 && !request->check_beam_search() &&
        request->best_of() == 1) {
      dp_rank = choose_prefill_dp_rank(*first,
                                       state,
                                       /*reserved_footprint=*/{},
                                       pending_per_dp);
    }
    if (dp_rank < 0) {
      // Every rank is at the prefill cap, or load-aware routing does not
      // apply; receive still needs a rank now.
      dp_rank = state.kv_cache_manager->select_dp_rank();
    }
    for (const auto& sequence : request->sequences()) {
      sequence->pin_dp_rank(dp_rank);
    }
    if (static_cast<size_t>(dp_rank) < pending_per_dp.size()) {
      ++pending_per_dp[dp_rank];
    }
  }
}

int32_t SchedulerPolicy::choose_prefill_dp_rank(
    const Sequence& sequence,
    const SchedulerState& state,
    const std::vector<size_t>& reserved_footprint,
    const std::vector<size_t>& pending_per_dp) {
  const auto& dp_waiting = state.dp_request_load->waiting();
  const auto& dp_running = state.dp_request_load->running();
  const auto& routing_config = SchedulerConfig::get_instance();
  const size_t dp_size = dp_waiting.size();
  if (dp_size == 0 || dp_running.size() != dp_size) {
    return -1;
  }
  std::vector<size_t> dp_load(dp_size, 0);
  for (size_t rank = 0; rank < dp_size; ++rank) {
    dp_load[rank] = dp_waiting[rank] + dp_running[rank] +
                    (rank < pending_per_dp.size() ? pending_per_dp[rank] : 0);
  }
  const auto prefills = should_limit_prefill_requests(state)
                            ? count_prefill_requests_per_dp(state)
                            : std::vector<size_t>(dp_size, 0);
  std::vector<size_t> candidates;
  candidates.reserve(dp_size);
  int32_t selected = -1;
  size_t best_load = std::numeric_limits<size_t>::max();
  for (size_t offset = 0; offset < dp_size; ++offset) {
    const size_t rank = (dp_routing_cursor_ + offset) % dp_size;
    if (!reserved_footprint.empty()) {
      const size_t total = state.kv_cache_manager->num_blocks();
      const size_t footprint = util::ceil_div(
          sequence.num_tokens(),
          static_cast<size_t>(state.kv_cache_manager->block_size()));
      if (rank >= reserved_footprint.size() || footprint > total ||
          reserved_footprint[rank] > total - footprint) {
        continue;
      }
    }
    if (should_limit_prefill_requests(state) &&
        prefills[rank] >=
            static_cast<size_t>(
                state.model_args.max_concurrent_prefills_per_dp())) {
      continue;
    }
    candidates.emplace_back(rank);
    if (dp_load[rank] < best_load) {
      selected = static_cast<int32_t>(rank);
      best_load = dp_load[rank];
    }
  }
  if (selected < 0) {
    return -1;
  }
  bool imbalanced = false;
  size_t selected_hit_tokens = 0;
  if (candidates.size() > 1) {
    size_t min_load = std::numeric_limits<size_t>::max();
    size_t max_load = 0;
    for (size_t rank : candidates) {
      min_load = std::min(min_load, dp_load[rank]);
      max_load = std::max(max_load, dp_load[rank]);
    }
    imbalanced =
        max_load - min_load >
            static_cast<size_t>(routing_config.dp_balance_abs_threshold()) &&
        static_cast<double>(max_load) >
            static_cast<double>(min_load) *
                routing_config.dp_balance_rel_threshold();
    if (!imbalanced && state.enable_prefix_cache && sequence.num_tokens() > 0) {
      int32_t hit_rank = -1;
      size_t best_hit = 0;
      size_t hit_load = std::numeric_limits<size_t>::max();
      const auto hits = state.kv_cache_manager->prefix_hit_tokens_per_dp(
          sequence, candidates);
      for (size_t index = 0; index < candidates.size(); ++index) {
        const size_t rank = candidates[index];
        const size_t hit = index < hits.size() ? hits[index].device_tokens : 0;
        if (hit > best_hit ||
            (hit > 0 && hit == best_hit && dp_load[rank] < hit_load)) {
          best_hit = hit;
          hit_load = dp_load[rank];
          hit_rank = static_cast<int32_t>(rank);
        }
      }
      if (hit_rank >= 0 && static_cast<double>(best_hit) /
                                   static_cast<double>(sequence.num_tokens()) >
                               routing_config.dp_cache_threshold()) {
        selected = hit_rank;
        selected_hit_tokens = best_hit;
      }
    }
  }
  VLOG(1) << "[DPRouting] rank=" << selected << " min_load=" << best_load
          << " imbalanced=" << imbalanced
          << " hit_tokens=" << selected_hit_tokens
          << " waiting=" << dp_waiting[selected]
          << " running=" << dp_running[selected];
  dp_routing_cursor_ = (dp_routing_cursor_ + 1) % dp_size;
  return selected;
}

void SchedulerPolicy::mark_dp_running(const std::shared_ptr<Request>& request,
                                      const SchedulerState& state) {
  if (supports_load_aware_routing(state) && state.dp_request_load != nullptr) {
    state.dp_request_load->mark_running(request);
  }
}

void SchedulerPolicy::mark_dp_waiting(const std::shared_ptr<Request>& request,
                                      const SchedulerState& state) {
  if (state.dp_request_load != nullptr) {
    state.dp_request_load->mark_waiting(request);
  }
}

void SchedulerPolicy::remove_dp_request(const std::shared_ptr<Request>& request,
                                        const SchedulerState& state) {
  if (state.dp_request_load != nullptr) {
    state.dp_request_load->remove(request);
  }
}

bool SchedulerPolicy::should_limit_prefill_requests(
    const SchedulerState& state) const {
  return state.model_args.max_concurrent_prefills_per_dp() > 0;
}

int32_t SchedulerPolicy::select_prefill_dp_rank(
    const Sequence* sequence,
    const SchedulerState& state) const {
  const size_t cap =
      static_cast<size_t>(state.model_args.max_concurrent_prefills_per_dp());
  const int32_t dp_size = state.options.dp_size();
  const auto per_dp_counts = count_prefill_requests_per_dp(state);

  const int32_t current_dp_rank = sequence->dp_rank();
  if (current_dp_rank >= 0 && current_dp_rank < dp_size) {
    return per_dp_counts[current_dp_rank] < cap ? current_dp_rank : -1;
  }

  const std::vector<size_t> available_blocks =
      state.kv_cache_manager->num_available_blocks();
  int32_t selected_dp_rank = -1;
  size_t selected_available_blocks = 0;
  for (int32_t dp_rank = 0; dp_rank < dp_size; ++dp_rank) {
    if (static_cast<size_t>(dp_rank) >= available_blocks.size() ||
        per_dp_counts[dp_rank] >= cap) {
      continue;
    }
    if (selected_dp_rank < 0 ||
        available_blocks[dp_rank] > selected_available_blocks) {
      selected_dp_rank = dp_rank;
      selected_available_blocks = available_blocks[dp_rank];
    }
  }
  return selected_dp_rank;
}

void SchedulerPolicy::adjust_latency_budget_and_reorder(
    RequestPriorityQueue* /*first_queue*/,
    RequestPriorityQueue* /*second_queue*/,
    double& /*latency_budget*/,
    bool /*for_prefill*/,
    const SchedulerState& /*state*/) {}

// =============================================================================
// Common phases
// =============================================================================

void SchedulerPolicy::drain_request_queue(
    SchedulerState& state,
    folly::MPMCQueue<std::shared_ptr<Request>>& request_queue) {
  std::vector<std::shared_ptr<Request>> incoming;
  std::shared_ptr<Request> request;
  incoming.reserve(std::min(
      state.ingress_request_count,
      static_cast<size_t>(std::max<ssize_t>(request_queue.size(), 0))));
  for (size_t index = 0;
       index < state.ingress_request_count && request_queue.read(request);
       ++index) {
    CHECK(request);
    incoming.emplace_back(std::move(request));
  }
  if (incoming.empty()) {
    return;
  }
  // MPMC drain order is not arrival order across producer threads. Restore
  // FCFS before the waiting queues see the batch.
  if (batch_mode_.priority_strategy == "fcfs") {
    pending_decode_handoffs_.reserve(pending_decode_handoffs_.size() +
                                     incoming.size());
    std::stable_sort(incoming.begin(),
                     incoming.end(),
                     create_comparator("fcfs", /*is_reversed=*/true));
  }

  for (std::shared_ptr<Request>& queued : incoming) {
    if (state.reject_queued_request && state.reject_queued_request(queued)) {
      continue;
    }
    if (queued->finished() || queued->cancelled()) {
      // prepare_batch collects terminal requests before policy requeue.
      state.running_requests.emplace_back(std::move(queued));
      continue;
    }
    if (!state.enable_prefix_cache &&
        !(state.options.enable_disagg_pd() &&
          state.options.instance_role().has_value() &&
          state.options.instance_role().value() != InstanceRole::DECODE)) {
      queued->expand_sequences(/*force=*/false);
    }

    track_dp_request(queued, state);
    if (queued->sequences()[0]->kv_state().kv_cache_tokens_num() == 0) {
      // New request goes to waiting queue (back = FIFO from MPMC).
      state.prefill_queue.push(std::move(queued), /*if_back=*/true);
      continue;
    }

    // A remote PD handoff already captured both counts. Record the local
    // Decode metric without changing the Prefill usage reported to Service.
    queued->record_num_prefix_cache_tokens();
    if (batch_mode_.priority_strategy == "fcfs") {
      pending_decode_handoffs_.emplace_back(std::move(queued));
    } else {
      // Other strategies retain admission and preparation by policy requeue.
      state.running_requests.emplace_back(std::move(queued));
    }
  }
}

bool SchedulerPolicy::collect_terminal(
    std::shared_ptr<Request>& request,
    SchedulerState& state,
    std::vector<std::shared_ptr<Request>>& finished,
    bool connection_status_updated) {
  if (request == nullptr) {
    return false;
  }
  if (!connection_status_updated) {
    request->update_embedding_receive_status();
    request->update_connection_status();
  }
  if (!request->finished() && !request->cancelled()) {
    return false;
  }
  if (state.release_failed_request) {
    state.release_failed_request(request);
  }
  remove_dp_request(request, state);
  clear_mtp_bootstrap(request.get(), state);
  state.kv_cache_manager->deallocate(request.get());
  // Moving leaves running/handoff slots null, marking them collected.
  finished.emplace_back(std::move(request));
  return true;
}

std::vector<std::shared_ptr<Request>> SchedulerPolicy::collect_finished(
    SchedulerState& state) {
  std::vector<std::shared_ptr<Request>> finished_requests;
  finished_requests.reserve(state.running_requests.size() +
                            pending_decode_handoffs_.size());
  for (auto it = state.running_requests.rbegin();
       it != state.running_requests.rend();
       ++it) {
    collect_terminal(*it, state, finished_requests);
  }
  for (auto it = pending_decode_handoffs_.rbegin();
       it != pending_decode_handoffs_.rend();
       ++it) {
    collect_terminal(*it, state, finished_requests);
  }
  // Poll every waiter: socket stop callbacks do not set Request::cancelled()
  // until update_connection_status() observes them. A cancellation counter
  // alone would miss disconnected clients that have no further SSE output.
  // Avoid rebuilding ordered queues unless a waiter has terminated.
  bool has_terminal_waiter = false;
  size_t num_polled_waiters = 0;
  for (const auto& request : state.decode_queue) {
    request->update_embedding_receive_status();
    request->update_connection_status();
    ++num_polled_waiters;
    if (request->finished() || request->cancelled()) {
      has_terminal_waiter = true;
      break;
    }
  }
  if (!has_terminal_waiter) {
    return finished_requests;
  }
  const size_t num_decode_waiters = state.decode_queue.size();
  finished_requests.reserve(finished_requests.size() + num_decode_waiters);

  // Hold live waiters until the queue is drained: immediate reinsertion into
  // an ordered queue would repeatedly visit the same live head and skip tails.
  std::vector<std::shared_ptr<Request>> live_waiters;
  live_waiters.reserve(num_decode_waiters);
  // Iteration and pop_top visit the same order: reuse polling of the scanned
  // prefix, but still update the suffix after the first terminal waiter.
  for (size_t index = 0; index < num_decode_waiters; ++index) {
    std::shared_ptr<Request> request = state.decode_queue.top();
    state.decode_queue.pop_top();
    if (collect_terminal(
            request,
            state,
            finished_requests,
            /*connection_status_updated=*/index < num_polled_waiters)) {
      continue;
    }
    live_waiters.emplace_back(std::move(request));
  }
  for (std::shared_ptr<Request>& request : live_waiters) {
    if (state.decode_queue.supports_sort()) {
      // Deque queues retain their current order, including SLO reordering.
      state.decode_queue.push(std::move(request), /*if_back=*/true);
    } else {
      state.decode_queue.push(std::move(request));
    }
  }
  return finished_requests;
}

void SchedulerPolicy::reset_batch_state(SchedulerState& state) {
  state.last_step_prefill = false;
  state.running_requests.clear();
  state.running_sequences.clear();
  state.running_sequences_budgets.clear();
  // Policy-specific requeue is complete, including policies that append old
  // requests at the back. New arrivals cannot bypass either those or waiters.
  for (std::shared_ptr<Request>& request : pending_decode_handoffs_) {
    if (request == nullptr) {
      continue;
    }
    // Keep expansion/cache and finished-sequence cleanup in the requeue phase.
    // Expand here if drain skipped expansion; otherwise expansion is a no-op.
    handle_running_requests(request, state);
    state.decode_queue.push(std::move(request), /*if_back=*/true);
  }
  // Retain capacity for the next incoming batch.
  pending_decode_handoffs_.clear();
}

// =============================================================================
// Requeue helper
// =============================================================================
// Prefill scheduling
// =============================================================================

void SchedulerPolicy::schedule_prefill_from_queue(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    ScheduleBudget& budget,
    std::vector<std::shared_ptr<Request>>& finished,
    std::vector<size_t>& reserved_full_footprint) {
  if (queue == nullptr || queue->empty()) {
    return;
  }

  bool budget_exhausted = false;
  bool blocks_exhausted = false;
  std::vector<std::shared_ptr<Request>> skipped;
  const bool use_pd_prefill_routing =
      options_.enable_disagg_pd() && options_.dp_size() > 1 &&
      options_.instance_role() == InstanceRole::PREFILL &&
      util::is_deepseek_v41_model_type(state.model_args.model_type());

  while (!queue->empty() && budget.remaining_seq_budget > 0 &&
         budget.remaining_token_budget > 0 &&
         budget.latency_budget > budget.estimate_latency) {
    // Memory-utilization short-circuit.
    if (!options_.enable_disagg_pd() &&
        state.kv_cache_manager->kv_cache_utilization() >=
            SchedulerConfig::get_instance()
                .prefill_scheduling_memory_usage_threshold()) {
      blocks_exhausted = true;
      break;
    }

    std::shared_ptr<Request> request(queue->top());
    if (collect_terminal(request, state, finished)) {
      queue->pop_top();
      continue;
    }

    const bool check_footprint =
        batch_mode_.enable_chunked_prefill &&
        request->sequences()[0]->kv_state().kv_cache_tokens_num() == 0;
    if (!use_pd_prefill_routing &&
        !bind_prefill_dp(request,
                         state,
                         check_footprint ? reserved_full_footprint
                                         : std::vector<size_t>{})) {
      if (should_limit_prefill_requests(state) &&
          select_prefill_dp_rank(request->sequences()[0].get(), state) < 0) {
        skipped.emplace_back(request);
        queue->pop_top();
        continue;
      }
      blocks_exhausted = true;
      break;
    }
    const size_t num_sequences = request->sequences().size();
    if (!request->preempted()) {
      CHECK(num_sequences == 1 || num_sequences == request->best_of())
          << "Waiting request should have either 1 or best_of("
          << request->best_of() << ") sequences, got " << num_sequences;
    }

    // Full-footprint admission (fresh requests only): check that the system
    // has enough capacity for this request's full KV plus all already-reserved
    // blocks. In-flight chunked requests retain their assigned DP group.
    // Fresh PD prefill requests also need a rank for non-chunked routing.
    if (check_footprint || (use_pd_prefill_routing && num_sequences == 1 &&
                            !request->sequences()[0]->has_any_blocks())) {
      const size_t block_size =
          static_cast<size_t>(state.kv_cache_manager->block_size());
      const size_t total_blocks =
          static_cast<size_t>(state.kv_cache_manager->num_blocks());
      const size_t full_footprint =
          (request->sequences()[0]->num_tokens() + block_size - 1) / block_size;
      // Blocks pin the sequence to the DP manager that owns them. A sequence
      // with no blocks can be placed here, using the same available-blocks
      // metric and round-robin tie-break as KVCacheManager::select_dp_rank.
      Sequence* sequence = request->sequences()[0].get();
      int32_t dp_rank = sequence->dp_rank();
      if (!sequence->has_any_blocks() && !sequence->dp_rank_pinned() &&
          (use_pd_prefill_routing || !supports_load_aware_routing(state) ||
           request->sequences().size() != 1 || request->check_beam_search() ||
           request->best_of() != 1 || dp_rank < 0)) {
        dp_rank = state.kv_cache_manager->select_dp_rank();
        const bool needs_budget_fallback =
            use_pd_prefill_routing && !budget.dp_group_token_caps.empty() &&
            budget.dp_group_token_used[dp_rank] >=
                budget.dp_group_token_caps[dp_rank];
        const bool use_prefix_affinity =
            use_pd_prefill_routing && state.enable_prefix_cache &&
            num_sequences == 1 && !request->check_beam_search() &&
            request->best_of() == 1;
        const auto available =
            needs_budget_fallback || use_prefix_affinity
                ? state.kv_cache_manager->num_available_blocks()
                : std::vector<size_t>{};
        if (needs_budget_fallback) {
          size_t best_available = 0;
          for (size_t rank = 0; rank < reserved_full_footprint.size(); ++rank) {
            if (budget.dp_group_token_used[rank] <
                    budget.dp_group_token_caps[rank] &&
                reserved_full_footprint[rank] + full_footprint <=
                    total_blocks &&
                available[rank] > best_available) {
              dp_rank = static_cast<int32_t>(rank);
              best_available = available[rank];
            }
          }
        }
        if (use_prefix_affinity) {
          std::vector<size_t> candidates;
          candidates.reserve(reserved_full_footprint.size());
          for (size_t rank = 0; rank < reserved_full_footprint.size(); ++rank) {
            const bool has_budget = budget.dp_group_token_caps.empty() ||
                                    budget.dp_group_token_used[rank] <
                                        budget.dp_group_token_caps[rank];
            if (has_budget && available[rank] > 0 &&
                reserved_full_footprint[rank] + full_footprint <=
                    total_blocks) {
              candidates.push_back(rank);
            }
          }
          const auto hits = state.kv_cache_manager->prefix_hit_tokens_per_dp(
              *sequence, candidates);
          const double min_hit =
              sequence->num_tokens() *
              SchedulerConfig::get_instance().dp_cache_threshold();
          std::tuple<bool, size_t, size_t, size_t> best_score{};
          for (size_t i = 0; i < hits.size(); ++i) {
            const auto& hit = hits[i];
            const size_t total_hit =
                std::max(hit.device_tokens, hit.host_tokens);
            if (total_hit <= min_hit) {
              continue;
            }
            // A sufficient device hit can be reused without a Host restore.
            const bool has_device_hit = hit.device_tokens > min_hit;
            const auto score =
                std::make_tuple(has_device_hit,
                                has_device_hit ? hit.device_tokens : total_hit,
                                hit.device_tokens,
                                available[candidates[i]]);
            if (score > best_score) {
              best_score = score;
              dp_rank = static_cast<int32_t>(candidates[i]);
            }
          }
        }
        sequence->set_dp_rank(dp_rank);
      }
      if (check_footprint &&
          reserved_full_footprint[dp_rank] + full_footprint > total_blocks) {
        blocks_exhausted = true;
        break;
      }
    }

    size_t allocated_tokens = 0;
    size_t allocated_seqs = 0;
    double allocated_estimate_latency = 0;
    bool can_schedule = true;
    // Missing inputs or a full pinned rank hold back only this request.
    bool defer_request = false;
    std::vector<Sequence*> prefill_sequences;
    std::vector<size_t> prefill_sequences_budget;
    prefill_sequences.reserve(request->sequences().size());
    prefill_sequences_budget.reserve(request->sequences().size());

    for (auto& prefill_sequence : request->sequences()) {
      if (prefill_sequence->finished()) {
        continue;
      }

      if (should_limit_prefill_requests(state)) {
        const int32_t dp_rank =
            select_prefill_dp_rank(prefill_sequence.get(), state);
        if (dp_rank < 0) {
          LOG_EVERY_N(INFO, 100)
              << "[prefill_cap] no eligible DP rank is below the cap of "
              << state.model_args.max_concurrent_prefills_per_dp()
              << " prefill requests; deferring remaining prefills";
          can_schedule = false;
          defer_request = prefill_sequence->dp_rank_pinned();
          break;
        }
        // An assigned rank is kept, so a pinned sequence stays on the rank
        // that holds its inputs.
        prefill_sequence->set_dp_rank(dp_rank);
      } else if (!budget.dp_group_token_caps.empty() &&
                 prefill_sequence->dp_rank() < 0) {
        // Non-chunked requests need a rank before allocation so the fair
        // budget is charged to the same DP that will allocate their blocks.
        prefill_sequence->set_dp_rank(state.kv_cache_manager->select_dp_rank());
      }

      size_t num_tokens = compute_prefill_tokens(
          prefill_sequence.get(),
          budget.remaining_token_budget - allocated_tokens,
          state);
      if (!budget.dp_group_token_caps.empty()) {
        const int32_t dp_rank = prefill_sequence->dp_rank();
        CHECK(dp_rank >= 0 &&
              dp_rank < static_cast<int32_t>(budget.dp_group_token_caps.size()))
            << "seq dp_rank=" << dp_rank << " out of range [0,"
            << budget.dp_group_token_caps.size() << ")";
        const size_t group_remaining = budget.dp_group_token_caps[dp_rank] -
                                       budget.dp_group_token_used[dp_rank];
        num_tokens = std::min(num_tokens, group_remaining);
      }
      if (num_tokens == 0) {
        continue;
      }

      if (budget.remaining_token_budget < allocated_tokens + num_tokens ||
          budget.remaining_seq_budget < allocated_seqs + 1) {
        can_schedule = false;
        budget_exhausted = true;
        break;
      }

      // Latency check.
      double seq_estimate_latency = 0;
      if (options_.enable_latency_aware_schedule()) {
        size_t kv_cache_tokens_num =
            prefill_sequence->kv_state().kv_cache_tokens_num();
        seq_estimate_latency = state.profile_manager->predict_step_time(
            num_tokens + kv_cache_tokens_num, kv_cache_tokens_num, false);
        if (budget.estimate_latency + allocated_estimate_latency +
                seq_estimate_latency >
            budget.latency_budget) {
          can_schedule = false;
          budget_exhausted = true;
          break;
        }
      }

      size_t actual_tokens = 0;
      // allocate_for_prefill internally handles cleanup on failure:
      // - Fresh requests (no prior blocks): prefix cache blocks are released
      //   on NO_BLOCKS by kv_cache_manager->allocate() and on WAIT_EMBEDDING
      //   by allocate_for_prefill itself.
      // - In-flight chunked requests: existing blocks are preserved.
      // No external deallocate needed here.
      const PrefillAllocation allocation = allocate_for_prefill(
          prefill_sequence.get(), num_tokens, &actual_tokens, state);
      if (allocation == PrefillAllocation::WAIT_EMBEDDING) {
        if (batch_mode_.enable_chunked_prefill) {
          reserve_full_footprints(*request, state, reserved_full_footprint);
        }
        can_schedule = false;
        defer_request = true;
        break;
      }
      if (allocation == PrefillAllocation::NO_BLOCKS) {
        can_schedule = false;
        blocks_exhausted = true;
        break;
      }

      prefill_sequences_budget.emplace_back(actual_tokens);
      prefill_sequences.emplace_back(prefill_sequence.get());
      allocated_tokens += actual_tokens;
      allocated_seqs += 1;
      allocated_estimate_latency += seq_estimate_latency;
      if (!budget.dp_group_token_used.empty()) {
        budget.dp_group_token_used[prefill_sequence->dp_rank()] +=
            actual_tokens;
      }
    }

    if (!can_schedule) {
      if (defer_request) {
        skipped.emplace_back(request);
        queue->pop_top();
        continue;
      }
      break;
    }
    // Keep requests whose sequences received no tokens in the prefill queue.
    // Otherwise a DP-group quota exhaustion can admit an empty request and
    // incorrectly move it into the decode path.
    if (prefill_sequences.empty()) {
      skipped.emplace_back(request);
      queue->pop_top();
      continue;
    }

    budget.remaining_token_budget -= allocated_tokens;
    budget.remaining_seq_budget -= allocated_seqs;
    budget.estimate_latency += allocated_estimate_latency;
    queue->pop_top();
    request->record_first_batched_time();
    request->mark_first_scheduled(state.scheduled_timestamp);
    state.running_requests.emplace_back(request);
    mark_dp_running(request, state);
    request->record_num_prefix_cache_tokens();
    if (VLOG_IS_ON(1) && check_footprint && state.enable_prefix_cache &&
        use_pd_prefill_routing) {
      const auto& sequence = *request->sequences().front();
      VLOG(1) << "PD prefill prefix request_id=" << request->request_id()
              << ", selected_rank=" << sequence.dp_rank()
              << ", mounted_tokens=" << request->num_prefix_cache_tokens();
    }
    state.running_sequences.insert(state.running_sequences.end(),
                                   prefill_sequences.begin(),
                                   prefill_sequences.end());
    state.running_sequences_budgets.insert(
        state.running_sequences_budgets.end(),
        prefill_sequences_budget.begin(),
        prefill_sequences_budget.end());
    cache_in_batch_prefix(prefill_sequences, prefill_sequences_budget, state);

    // Update reserved footprint for the admission gate.
    if (batch_mode_.enable_chunked_prefill) {
      const size_t block_size =
          static_cast<size_t>(state.kv_cache_manager->block_size());
      for (auto* seq : prefill_sequences) {
        reserve_full_footprint(*seq, block_size, reserved_full_footprint);
      }
    }
  }

  budget.candidate_exceeded_budget |= budget_exhausted;
  budget.candidate_lacked_blocks |= blocks_exhausted;
  // Handle unschedulable head request.
  handle_unschedulable_head(
      queue, state, finished, budget_exhausted, blocks_exhausted);
  restore_skipped_requests(queue, skipped);
}

size_t SchedulerPolicy::compute_prefill_tokens(Sequence* seq,
                                               size_t remaining_budget,
                                               const SchedulerState& state) {
  if (!batch_mode_.enable_chunked_prefill) {
    // Full prefill: compute all remaining tokens.
    return seq->num_need_compute_tokens();
  }

  // Chunked prefill: compute min(remaining, max_chunk, budget).
  const size_t max_tokens_per_chunk =
      options_.max_tokens_per_chunk_for_prefill();
  size_t num_tokens = seq->num_tokens();
  size_t assume_max = std::min(max_tokens_per_chunk, remaining_budget);
  num_tokens = std::min(assume_max, num_tokens);

  // CP-aware chunk alignment.
  const size_t kv_cache_tokens_num = seq->kv_state().kv_cache_tokens_num();
  const size_t remaining_in_seq = seq->num_tokens() > kv_cache_tokens_num
                                      ? seq->num_tokens() - kv_cache_tokens_num
                                      : 0;
  const int32_t kv_split_for_align =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
  num_tokens = maybe_align_cp_chunk_tokens(num_tokens,
                                           kv_split_for_align,
                                           state.kv_cache_manager->block_size(),
                                           remaining_in_seq);

  return maybe_cap_linear_state_prefill_chunk(
      kv_cache_tokens_num, num_tokens, state, seq);
}

SchedulerPolicy::PrefillAllocation SchedulerPolicy::allocate_for_prefill(
    Sequence* seq,
    size_t token_budget,
    size_t* actual_tokens,
    SchedulerState& state,
    bool skip_shared) {
  if (!skip_shared) {
    allocate_shared_blocks_for(seq, state);
  }
  const size_t cached_tokens = seq->kv_cache_tokens_num();
  size_t target_tokens = 0;
  if (!batch_mode_.enable_chunked_prefill) {
    target_tokens = cached_tokens + seq->num_need_compute_tokens();
  } else {
    // Shared prefix matching can advance cached tokens after the chunk budget
    // was computed. Recap so the chunk still ends on a linear checkpoint.
    token_budget = maybe_cap_linear_state_prefill_chunk(
        cached_tokens, token_budget, state, seq);
    target_tokens = std::min(cached_tokens + token_budget, seq->num_tokens());
    CHECK_GT(target_tokens, cached_tokens);
  }
  const size_t ready_tokens =
      seq->embedding_ready_end(cached_tokens, target_tokens);
  if (ready_tokens < target_tokens) {
    const bool started = private_kv_tokens(*seq) > 0;
    bool allow_partial = started;
    if (is_pd_prefill_role(options_) &&
        seq->num_tokens() <=
            static_cast<size_t>(options_.max_tokens_per_chunk_for_prefill())) {
      // Overlap one useful prefix with remote image production. Coalesce the
      // remaining images to avoid one language-model forward per arrival.
      const size_t block_size = state.kv_cache_manager->block_size();
      allow_partial = !started && ready_tokens > cached_tokens &&
                      ready_tokens - cached_tokens >= block_size;
    }
    target_tokens =
        supports_chunked_embedding_receive(batch_mode_, options_) &&
                allow_partial
            ? align_prefill_end(cached_tokens, ready_tokens, state, seq)
            : cached_tokens;
  }
  if (target_tokens <= cached_tokens) {
    // A waiting sequence keeps no prefix match taken by this call.
    if (!skip_shared) {
      release_shared_prefix_match(seq, state);
    }
    *actual_tokens = 0;
    return PrefillAllocation::WAIT_EMBEDDING;
  }
  *actual_tokens = target_tokens - cached_tokens;
  return state.kv_cache_manager->allocate(seq, target_tokens)
             ? PrefillAllocation::ALLOCATED
             : PrefillAllocation::NO_BLOCKS;
}

void SchedulerPolicy::allocate_shared_blocks_for(Sequence* seq,
                                                 SchedulerState& state) {
  if (state.linear_prefix_admission_policy != nullptr) {
    state.linear_prefix_admission_policy->plan_checkpoint(seq);
  }
  if (!seq->kv_state().has_any_blocks()) {
    state.kv_cache_manager->allocate_shared(seq);
    return;
  }
  // Refresh the shared match before sizing the next chunk when required by
  // the cache manager.
  if (state.kv_cache_manager->needs_shared_reprobe(seq)) {
    state.kv_cache_manager->allocate_shared(seq);
    return;
  }
  if (seq->is_chunked_prefill_stage()) {
    if (has_linear_attention_layers(state.model_args) &&
        state.enable_prefix_cache) {
      // Linear-state prefix cache can only resume at saved state checkpoints.
      // Re-match at every chunk boundary.
      state.kv_cache_manager->allocate_shared(seq);
      return;
    }
    const size_t max_tokens_per_chunk =
        std::max(options_.max_tokens_per_chunk_for_prefill(), 64);
    size_t total_chunked_size =
        (seq->num_tokens() + max_tokens_per_chunk - 1) / max_tokens_per_chunk;
    if (total_chunked_size <
        ::xllm::SchedulerConfig::get_instance().chunked_match_frequency()) {
      state.kv_cache_manager->allocate_shared(seq);
      return;
    }
    size_t prefix_cache_interval =
        (total_chunked_size +
         ::xllm::SchedulerConfig::get_instance().chunked_match_frequency() -
         1) /
        ::xllm::SchedulerConfig::get_instance().chunked_match_frequency();
    size_t cur_chunked_index =
        seq->kv_state().kv_cache_tokens_num() / max_tokens_per_chunk;
    if (cur_chunked_index % prefix_cache_interval == 0) {
      state.kv_cache_manager->allocate_shared(seq);
    }
  }
}

DecodeRankLoad compute_decode_rank_load(const SchedulerState& state,
                                        int32_t reserved_tokens) {
  const size_t dp_size =
      static_cast<size_t>(std::max(state.options.dp_size(), 1));
  DecodeRankLoad load{.reserved_blocks = std::vector<size_t>(dp_size, 0),
                      .num_requests = std::vector<size_t>(dp_size, 0)};
  const size_t block_size =
      static_cast<size_t>(state.kv_cache_manager->block_size());
  auto add_request = [&](const std::shared_ptr<Request>& request) {
    if (request == nullptr || request->sequences().empty()) {
      return;
    }
    load.requests.insert(request.get());
    const int32_t dp_rank = request->sequences()[0]->dp_rank();
    if (request->finished() || request->cancelled() || dp_rank < 0 ||
        static_cast<size_t>(dp_rank) >= dp_size) {
      return;
    }
    ++load.num_requests[dp_rank];
    for (const auto& sequence : request->sequences()) {
      if (sequence->finished()) {
        continue;
      }
      load.reserved_blocks[dp_rank] +=
          decode_reserve_blocks(*sequence, reserved_tokens, block_size) +
          missing_footprint_blocks(*sequence, block_size);
    }
  };
  for (const auto& request : state.running_requests) {
    add_request(request);
  }
  for (auto it = state.decode_queue.begin(); it != state.decode_queue.end();
       ++it) {
    add_request(*it);
  }
  for (auto it = state.chunk_queue.begin(); it != state.chunk_queue.end();
       ++it) {
    add_request(*it);
  }
  // Restore waiters hold no device blocks; they are only owned.
  for (const DecodeRestoreEntry& entry : state.decode_restore_waiting) {
    load.requests.insert(entry.request.get());
  }
  return load;
}

void SchedulerPolicy::publish_decode_load(const SchedulerState& state) {
  DecodeAdmission* admission = state.decode_admission;
  if (admission == nullptr || admission->reserved_tokens_per_request() <= 0) {
    return;
  }
  admission->publish(compute_decode_rank_load(
      state, admission->reserved_tokens_per_request()));
}

void SchedulerPolicy::maybe_reopen_decode_admission(SchedulerState& state) {
  if (!state.decode_restore_waiting.empty() || !inflight_restores_.empty() ||
      state.kv_cache_manager->has_pending_async_block_release()) {
    return;
  }
  state.decode_admission->reopen();
}

void SchedulerPolicy::prune_inflight_restores() {
  inflight_restores_.erase(
      std::remove_if(inflight_restores_.begin(),
                     inflight_restores_.end(),
                     [](const std::shared_ptr<Request>& request) {
                       return request->finished() || request->cancelled() ||
                              !request->sequences()[0]->is_prefill_stage();
                     }),
      inflight_restores_.end());
}

bool SchedulerPolicy::is_inflight_restore(const Request* request) const {
  return std::any_of(inflight_restores_.begin(),
                     inflight_restores_.end(),
                     [request](const std::shared_ptr<Request>& inflight) {
                       return inflight.get() == request;
                     });
}

void SchedulerPolicy::forget_inflight_restore(const Request* request) {
  inflight_restores_.erase(
      std::remove_if(inflight_restores_.begin(),
                     inflight_restores_.end(),
                     [request](const std::shared_ptr<Request>& inflight) {
                       return inflight.get() == request;
                     }),
      inflight_restores_.end());
}

bool SchedulerPolicy::fail_preempted_pd_decode(
    const std::shared_ptr<Request>& request,
    SchedulerState& state) {
  if (!state.options.enable_disagg_pd() ||
      state.options.instance_role() != InstanceRole::DECODE) {
    return false;
  }
  // Stop overlap output without writing Sequence fields a response thread
  // may still be reading while detokenizing the previous step.
  if (!request->mark_pd_decode_preempted()) {
    return true;
  }
  forget_inflight_restore(request.get());
  remove_dp_request(request, state);
  clear_mtp_bootstrap(request.get(), state);
  state.kv_cache_manager->deallocate(request.get());
  state.response_processor->process_failed_request(
      request, pd_decode_preemption_error().value());
  return true;
}

void SchedulerPolicy::requeue_preempted(const std::shared_ptr<Request>& request,
                                        SchedulerState& state) {
  if (fail_preempted_pd_decode(request, state)) {
    return;
  }
  const bool inflight = is_inflight_restore(request.get());
  forget_inflight_restore(request.get());
  enqueue_decode_restore(request, state, /*to_front=*/inflight);
}

void SchedulerPolicy::fail_decode_restore(std::shared_ptr<Request> request,
                                          absl::Time started_at,
                                          SchedulerState& state) {
  LOG(WARNING) << "Decode restore failed, request_id=" << request->request_id()
               << ", dp=" << request->sequences()[0]->dp_rank()
               << ", tokens=" << request->sequences()[0]->num_tokens()
               << ", waiting_seconds="
               << absl::ToDoubleSeconds(absl::Now() - started_at);
  forget_inflight_restore(request.get());
  clear_mtp_bootstrap(request.get(), state);
  state.kv_cache_manager->deallocate(request.get());
  state.response_processor->process_failed_request(
      std::move(request),
      {StatusCode::RESOURCE_EXHAUSTED,
       "Insufficient device KV cache to restore preempted decode request"});
}

bool SchedulerPolicy::has_blocked_decode(const SchedulerState& state) const {
  const std::shared_ptr<Request> blocked = blocked_decode_.lock();
  if (blocked == nullptr || blocked->finished() || blocked->cancelled()) {
    return false;
  }
  for (auto it = state.decode_queue.begin(); it != state.decode_queue.end();
       ++it) {
    if (*it == blocked) {
      return true;
    }
  }
  return false;
}

void SchedulerPolicy::schedule_decode_restore(SchedulerState& state,
                                              ScheduleBudget& budget) {
  prune_inflight_restores();
  DecodeAdmission* admission = state.decode_admission;
  if (admission == nullptr) {
    return;
  }
  auto& waiting = state.decode_restore_waiting;
  if (waiting.empty()) {
    maybe_reopen_decode_admission(state);
    return;
  }
  admission->pause();
  // Blocks freed by a preemption belong to the decode that needed them; a
  // restore only starts once that decode has been served.
  if (state.kv_cache_manager->has_pending_async_block_release() ||
      has_blocked_decode(state) || budget.num_preempted_requests > 0) {
    return;
  }

  // Committed blocks per rank: the scheduled load plus the reserve of
  // admitted requests whose KV is still in transfer.
  DecodeRankLoad load =
      compute_decode_rank_load(state, admission->reserved_tokens_per_request());
  const std::vector<size_t> unscheduled =
      admission->unscheduled_reserve_blocks(load);
  CHECK_EQ(unscheduled.size(), load.reserved_blocks.size());
  for (size_t rank = 0; rank < unscheduled.size(); ++rank) {
    load.reserved_blocks[rank] += unscheduled[rank];
  }
  const std::vector<size_t> used_blocks =
      state.kv_cache_manager->num_used_blocks();
  std::vector<bool> rank_blocked(load.reserved_blocks.size(), false);

  size_t num_restored = 0;
  for (auto it = waiting.begin();
       it != waiting.end() && !budget_exhausted(budget);) {
    Sequence* sequence = it->request->sequences().front().get();
    if (sequence->dp_rank() < 0) {
      // Never allocated (no host copy to tie it to a rank): place it like a
      // fresh sequence.
      sequence->set_dp_rank(state.kv_cache_manager->select_dp_rank());
    }
    const int32_t dp_rank = sequence->dp_rank();
    CHECK(dp_rank >= 0 && static_cast<size_t>(dp_rank) < rank_blocked.size())
        << "restore dp_rank=" << dp_rank << " out of range";
    if (rank_blocked[dp_rank]) {
      ++it;
      continue;
    }
    // Nothing else holds blocks on an idle rank, so no future release can
    // make room for a request that does not fit now.
    const bool rank_idle =
        used_blocks[dp_rank] == 0 && load.num_requests[dp_rank] == 0;
    const RestoreOutcome outcome =
        try_restore(it->request, rank_idle, load, state, budget);
    if (outcome == RestoreOutcome::OUT_OF_BUDGET) {
      break;
    }
    if (outcome == RestoreOutcome::RESTORED) {
      it = waiting.erase(it);
      ++num_restored;
      continue;
    }
    rank_blocked[dp_rank] = true;
    if (!rank_idle) {
      ++it;
      continue;
    }
    std::shared_ptr<Request> request = std::move(it->request);
    const absl::Time started_at = it->started_at;
    it = waiting.erase(it);
    fail_decode_restore(std::move(request), started_at, state);
  }
  if (num_restored > 0) {
    LOG(INFO) << "Decode restore batch, restored=" << num_restored
              << ", waiting=" << waiting.size()
              << ", inflight=" << inflight_restores_.size();
  }
}

SchedulerPolicy::RestoreOutcome SchedulerPolicy::try_restore(
    const std::shared_ptr<Request>& request,
    bool rank_idle,
    DecodeRankLoad& load,
    SchedulerState& state,
    ScheduleBudget& budget) {
  CHECK_EQ(request->sequences().size(), 1u);
  Sequence* sequence = request->sequences().front().get();
  const int32_t dp_rank = sequence->dp_rank();
  const size_t block_size =
      static_cast<size_t>(state.kv_cache_manager->block_size());
  const size_t footprint = util::ceil_div(sequence->num_tokens(), block_size);
  const size_t own_reserve =
      state.decode_admission->own_reserve_blocks(*sequence, rank_idle);
  if (decode_headroom_blocks(*state.kv_cache_manager, dp_rank) <
      load.reserved_blocks[dp_rank] + footprint + own_reserve) {
    return RestoreOutcome::NO_ROOM;
  }
  const size_t num_tokens =
      compute_prefill_tokens(sequence, budget.remaining_token_budget, state);
  if (num_tokens == 0 || num_tokens > budget.remaining_token_budget ||
      budget.remaining_seq_budget == 0) {
    return RestoreOutcome::OUT_OF_BUDGET;
  }
  size_t actual_tokens = 0;
  // Pending input is handled like missing headroom.
  if (allocate_for_prefill(sequence, num_tokens, &actual_tokens, state) !=
      PrefillAllocation::ALLOCATED) {
    return RestoreOutcome::NO_ROOM;
  }

  CHECK_LE(actual_tokens, budget.remaining_token_budget);
  request->mark_first_scheduled(state.scheduled_timestamp);
  state.running_requests.emplace_back(request);
  state.running_sequences.emplace_back(sequence);
  state.running_sequences_budgets.emplace_back(actual_tokens);
  budget.remaining_token_budget -= actual_tokens;
  --budget.remaining_seq_budget;
  cache_in_batch_prefix({sequence}, {actual_tokens}, state);
  load.reserved_blocks[dp_rank] +=
      missing_footprint_blocks(*sequence, block_size) + own_reserve;
  ++load.num_requests[dp_rank];
  inflight_restores_.emplace_back(request);
  return RestoreOutcome::RESTORED;
}

// =============================================================================
// Decode scheduling
// =============================================================================

void SchedulerPolicy::schedule_decode_from_queue(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    ScheduleBudget& budget,
    std::vector<std::shared_ptr<Request>>& finished) {
  blocked_decode_.reset();
  if (queue == nullptr || queue->empty()) {
    return;
  }

  // Adapter-affinity gate, rebuilt per tick so flag changes apply immediately.
  AffinityGate gate;
  gate.enabled =
      FLAGS_enable_lora && FLAGS_max_loras_per_batch < FLAGS_max_loras;
  gate.K = FLAGS_max_loras_per_batch;
  gate.max_wait_ms = FLAGS_lora_drain_wait_thresh;
  std::vector<std::shared_ptr<Request>> deferred;
  // Put deferred requests back on every exit path (the loop below has early
  // returns); the priority queue re-heapifies on push, so order is preserved.
  struct DeferredRestore {
    RequestPriorityQueue* queue;
    std::vector<std::shared_ptr<Request>>* deferred;
    ~DeferredRestore() {
      for (auto& r : *deferred) queue->push(r);
    }
  } deferred_restore{queue, &deferred};

  while (!queue->empty() &&
         budget.remaining_token_budget >
             static_cast<size_t>(state.min_speculative_tokens_required) &&
         budget.latency_budget > budget.estimate_latency &&
         budget.remaining_seq_budget > 0) {
    std::shared_ptr<Request> request = queue->top();
    if (collect_terminal(request, state, finished)) {
      queue->pop_top();
      continue;
    }

    // Adapter-affinity gate: skip requests that would over-diversify the
    // batch. The wait is bounded by wall-clock age, so a request cannot be
    // deferred forever.
    if (gate.enabled) {
      const uint64_t aid =
          !request->sequences().empty() && request->sequences()[0]
              ? request->sequences()[0]->adapter_id()
              : 0;
      request->set_elapsed_time_ms();
      const AffinityGate::Decision decision =
          gate.decide(aid, request->get_elapsed_time_ms());
      if (decision == AffinityGate::DEFER) {
        queue->pop_top();
        deferred.emplace_back(request);
        LoRAMetrics::instance().inc_affinity_deferred("deferred");
        continue;
      }
      if (decision == AffinityGate::FORCE_ADMIT) {
        LoRAMetrics::instance().inc_affinity_deferred("forced_admit");
      }
    }

    const size_t num_sequences = request->sequences().size();
    std::vector<Sequence*> candidate_sequences;
    std::vector<size_t> candidate_token_budgets;
    candidate_sequences.reserve(num_sequences);
    candidate_token_budgets.reserve(num_sequences);

    bool has_enough_budget = true;
    bool has_enough_blocks = true;
    bool terminal = false;
    size_t allocated_tokens = 0;
    size_t allocated_seqs = 0;
    double allocated_estimate_latency = 0;

    if (request->check_beam_search()) {
      // Beam search path.
      std::vector<Sequence*> active_sequences;
      active_sequences.reserve(num_sequences);
      for (auto& seq : request->sequences()) {
        if (!seq->finished()) {
          active_sequences.emplace_back(seq.get());
        }
      }
      if (active_sequences.empty()) {
        queue->pop_top();
        continue;
      }

      const size_t decode_step_tokens =
          state.min_speculative_tokens_required + 1;
      if (decode_step_tokens * active_sequences.size() >
              budget.remaining_token_budget ||
          active_sequences.size() > budget.remaining_seq_budget) {
        has_enough_budget = false;
      }

      if (has_enough_budget && options_.enable_latency_aware_schedule() &&
          !(options_.instance_role().has_value() &&
            options_.instance_role().value() == InstanceRole::PREFILL)) {
        for (auto* sequence : active_sequences) {
          const double seq_latency =
              state.profile_manager->predict_step_time(sequence, false);
          if (budget.estimate_latency + allocated_estimate_latency +
                  seq_latency >
              budget.latency_budget) {
            has_enough_budget = false;
            break;
          }
          allocated_estimate_latency += seq_latency;
        }
      }
      allocated_estimate_latency = 0.0;

      if (has_enough_budget) {
        const size_t block_size = state.kv_cache_manager->block_size();
        size_t needed_blocks = 0;
        for (auto* sequence : active_sequences) {
          const size_t updated_num_tokens =
              sequence->num_tokens() + state.min_speculative_tokens_required;
          needed_blocks += estimate_decode_extra_blocks(
              sequence, updated_num_tokens, block_size);
        }
        const int32_t dp_rank = active_sequences.front()->dp_rank();
        const size_t free_blocks =
            get_sequence_free_blocks_for_rank(state.kv_cache_manager, dp_rank);
        if (needed_blocks > free_blocks) {
          has_enough_blocks = false;
        }
      }

      if (has_enough_budget && has_enough_blocks) {
        bool allocate_failed = false;
        for (auto* sequence : active_sequences) {
          const size_t updated_num_tokens =
              sequence->num_tokens() + state.min_speculative_tokens_required;
          if (!state.kv_cache_manager->allocate(sequence, updated_num_tokens)) {
            allocate_failed = true;
            break;
          }
          if (sequence->if_cache_block_for_prefill()) {
            state.kv_cache_manager->cache(sequence);
          }
          candidate_sequences.emplace_back(sequence);
          candidate_token_budgets.emplace_back(decode_step_tokens);
          allocated_tokens += decode_step_tokens;
          allocated_seqs += 1;
        }

        if (allocate_failed) {
          LOG(ERROR) << "Beam strict scheduling allocation failed. "
                     << "request_id=" << request->request_id()
                     << ", beam=" << request->check_beam_search();
          queue->pop_top();
          if (fail_preempted_pd_decode(request, state)) {
            ++budget.num_preempted_requests;
            continue;
          }
          state.kv_cache_manager->deallocate(request.get());
          request->set_preempted(PreemptionReason::BEAM_ALLOCATE_FAILED);
          mark_dp_waiting(request, state);
          state.prefill_queue.push(request);
          continue;
        }

        if (options_.enable_latency_aware_schedule() &&
            !(options_.instance_role().has_value() &&
              options_.instance_role().value() == InstanceRole::PREFILL)) {
          for (auto* sequence : candidate_sequences) {
            allocated_estimate_latency +=
                state.profile_manager->predict_step_time(sequence, false);
          }
        }
      }
    } else {
      // Non-beam-search decode path.
      for (auto& sequence : request->sequences()) {
        if (sequence->finished()) {
          continue;
        }
        const bool is_prefill = sequence->is_prefill_stage();
        const size_t remaining_tokens =
            budget.remaining_token_budget - allocated_tokens;
        size_t num_tokens = state.min_speculative_tokens_required + 1;
        if (is_prefill) {
          allocate_shared_blocks_for(sequence.get(), state);
          num_tokens = std::min(
              compute_prefill_tokens(sequence.get(), remaining_tokens, state),
              sequence->num_need_compute_tokens());
        }
        if (num_tokens == 0 || num_tokens > remaining_tokens ||
            allocated_seqs >= budget.remaining_seq_budget) {
          has_enough_budget = false;
          break;
        }
        double seq_estimate_latency = 0;
        if (options_.enable_latency_aware_schedule() &&
            !(options_.instance_role().has_value() &&
              options_.instance_role().value() == InstanceRole::PREFILL)) {
          seq_estimate_latency =
              is_prefill ? state.profile_manager->predict_step_time(
                               sequence->kv_cache_tokens_num() + num_tokens,
                               sequence->kv_cache_tokens_num(),
                               false)
                         : state.profile_manager->predict_step_time(
                               sequence.get(), false);
          if (budget.estimate_latency + allocated_estimate_latency +
                  seq_estimate_latency >
              budget.latency_budget) {
            has_enough_budget = false;
            break;
          }
        }
        PrefillAllocation allocation = PrefillAllocation::ALLOCATED;
        if (is_prefill) {
          allocation = allocate_for_prefill(sequence.get(),
                                            num_tokens,
                                            &num_tokens,
                                            state,
                                            /*skip_shared=*/true);
        } else if (!state.kv_cache_manager->allocate(
                       sequence.get(),
                       sequence->num_tokens() +
                           state.min_speculative_tokens_required)) {
          allocation = PrefillAllocation::NO_BLOCKS;
        }
        if (allocation == PrefillAllocation::WAIT_EMBEDDING) {
          // Every live request in the decode queue has the embeddings
          // needed by any sibling still in prefill.
          terminal = collect_terminal(request, state, finished);
          CHECK(terminal) << "decode queue prefill waits for input, "
                          << "request_id=" << request->request_id();
          break;
        }
        if (allocation == PrefillAllocation::NO_BLOCKS) {
          has_enough_blocks = false;
          break;
        }
        if (sequence->if_cache_block_for_prefill()) {
          state.kv_cache_manager->cache(sequence.get());
        }
        allocated_tokens += num_tokens;
        allocated_seqs += 1;
        allocated_estimate_latency += seq_estimate_latency;
        candidate_sequences.emplace_back(sequence.get());
        candidate_token_budgets.emplace_back(num_tokens);
      }
    }

    if (terminal) {
      queue->pop_top();
      continue;
    }
    if (has_enough_budget && has_enough_blocks) {
      if (blocked_decode_.lock() == request) {
        blocked_decode_.reset();
      }
      queue->pop_top();
      request->record_first_batched_time();
      request->mark_first_scheduled(state.scheduled_timestamp);
      state.running_requests.emplace_back(request);
      mark_dp_running(request, state);
      if (gate.enabled) {
        const uint64_t admitted_aid =
            !request->sequences().empty() && request->sequences()[0]
                ? request->sequences()[0]->adapter_id()
                : 0;
        gate.record_admit(admitted_aid);
      }
      state.running_sequences.insert(state.running_sequences.end(),
                                     candidate_sequences.begin(),
                                     candidate_sequences.end());
      state.running_sequences_budgets.insert(
          state.running_sequences_budgets.end(),
          candidate_token_budgets.begin(),
          candidate_token_budgets.end());
      budget.remaining_token_budget -= allocated_tokens;
      budget.remaining_seq_budget -= allocated_seqs;
      budget.estimate_latency += allocated_estimate_latency;
      continue;
    }

    budget.candidate_exceeded_budget |= !has_enough_budget;
    budget.candidate_lacked_blocks |= !has_enough_blocks;
    // Budget exhausted: partial schedule or fail.
    if (!has_enough_budget) {
      // handle_abnormal_decode_request commits a partial schedule when
      // candidate sequences exist; count that request as admitted.
      if (gate.enabled && !candidate_sequences.empty() &&
          !request->check_beam_search()) {
        const uint64_t admitted_aid =
            !request->sequences().empty() && request->sequences()[0]
                ? request->sequences()[0]->adapter_id()
                : 0;
        gate.record_admit(admitted_aid);
      }
      handle_abnormal_decode_request(queue,
                                     state,
                                     budget,
                                     request,
                                     candidate_sequences,
                                     candidate_token_budgets,
                                     allocated_tokens,
                                     allocated_seqs,
                                     allocated_estimate_latency,
                                     /*budget_exhausted=*/true);
      break;
    }

    // Blocks exhausted: wait for an in-flight async release before selecting
    // another victim. The released blocks remain unavailable until the
    // transfer completes. The mark clears once the request gets its blocks.
    blocked_decode_ = request;
    if (state.kv_cache_manager->has_pending_async_block_release()) {
      return;
    }

    // First try preempting from chunk_queue (has KV blocks to free), then
    // from the decode queue's lowest priority. A preempted in-flight restore
    // goes back to the head of the restore queue to keep FIFO order.
    if (!has_enough_blocks && !state.chunk_queue.empty()) {
      std::shared_ptr<Request> request_to_preempt = state.chunk_queue.back();
      ++budget.num_preempted_requests;
      state.chunk_queue.pop_back();
      requeue_preempted(request_to_preempt, state);
      if (state.kv_cache_manager->has_pending_async_block_release()) {
        return;
      }
      continue;
    }
    if (!has_enough_blocks && queue->size() > 1) {
      std::shared_ptr<Request> request_to_preempt = queue->back();
      if (request_to_preempt.get() != request.get()) {
        ++budget.num_preempted_requests;
        queue->pop_back();
        requeue_preempted(request_to_preempt, state);
        if (state.kv_cache_manager->has_pending_async_block_release()) {
          return;
        }
        continue;
      }
    }

    // Cannot preempt or single request left.
    if (gate.enabled && !candidate_sequences.empty() &&
        !request->check_beam_search()) {
      const uint64_t admitted_aid =
          !request->sequences().empty() && request->sequences()[0]
              ? request->sequences()[0]->adapter_id()
              : 0;
      gate.record_admit(admitted_aid);
    }
    handle_abnormal_decode_request(queue,
                                   state,
                                   budget,
                                   request,
                                   candidate_sequences,
                                   candidate_token_budgets,
                                   allocated_tokens,
                                   allocated_seqs,
                                   allocated_estimate_latency,
                                   /*budget_exhausted=*/false);
    break;
  }

  // gate.size() is the number of distinct adapters admitted in this batch.
  if (gate.enabled) {
    LoRAMetrics::instance().observe_batch_lora(gate.size(),
                                               state.running_sequences.size());
  }
}

bool SchedulerPolicy::should_wait_for_decode_restore(
    const std::shared_ptr<Request>& request,
    const SchedulerState& state) const {
  if (state.decode_admission == nullptr || !state.options.enable_disagg_pd() ||
      !state.options.instance_role().has_value() ||
      state.options.instance_role().value() != InstanceRole::DECODE ||
      !state.enable_prefix_cache || state.options.enable_schedule_overlap() ||
      !state.kv_cache_manager->supports_host_cache_restore() ||
      request == nullptr || request->sequences().size() != 1 ||
      request->check_beam_search()) {
    return false;
  }

  return state.options.num_speculative_tokens() == 0 ||
         SpeculativeConfig::is_mtp_algorithm(
             state.options.speculative_algorithm());
}

bool SchedulerPolicy::requires_multimodal_recompute(Request& request) const {
  if (!request.state().multimodal_metadata_only) {
    return false;
  }
  for (const auto& sequence : request.sequences()) {
    if (sequence->finished() || !sequence->is_prefill_stage()) {
      continue;
    }
    const MMData& media = sequence->mm_data();
    if (request.preempted() || sequence->num_generated_tokens() != 0 ||
        sequence->kv_state().kv_cache_tokens_num() == 0 ||
        sequence->kv_cache_tokens_num() !=
            sequence->kv_state().kv_cache_tokens_num() ||
        !media.valid() || !media.hold<MMItemVec>() || media.empty()) {
      return true;
    }
    const size_t cached_tokens = sequence->kv_state().kv_cache_tokens_num();
    for (const MMDataItem& item : media.items<MMItemVec>()) {
      const auto& span = item.state().token_pos();
      if (span.offset < 0 || span.length <= 0 ||
          static_cast<size_t>(span.offset) > cached_tokens ||
          static_cast<size_t>(span.length) >
              cached_tokens - static_cast<size_t>(span.offset)) {
        return true;
      }
    }
  }
  return false;
}

void SchedulerPolicy::enqueue_decode_restore(
    const std::shared_ptr<Request>& request,
    SchedulerState& state,
    bool to_front) {
  const bool should_wait = should_wait_for_decode_restore(request, state);
  if (should_wait) {
    // Pause before the blocks free up so no admission can take them.
    state.decode_admission->pause();
    clear_mtp_bootstrap(request.get(), state);
  }
  state.kv_cache_manager->deallocate(request.get());
  // Both destinations below (decode_restore_waiting and the prefill_queue
  // recompute fallback) are KV-pressure outcomes of the same decision.
  request->set_preempted(PreemptionReason::KV_CAPACITY);
  mark_dp_waiting(request, state);
  if (should_wait) {
    DecodeRestoreEntry entry{request, absl::Now()};
    if (to_front) {
      state.decode_restore_waiting.emplace_front(std::move(entry));
    } else {
      state.decode_restore_waiting.emplace_back(std::move(entry));
    }
    VLOG(1) << "Decode restore queued, request_id=" << request->request_id()
            << ", dp=" << request->sequences()[0]->dp_rank()
            << ", waiting=" << state.decode_restore_waiting.size();
    return;
  }
  state.prefill_queue.push(request);
}

// =============================================================================
// Preemption and error handling
// =============================================================================

void SchedulerPolicy::handle_abnormal_decode_request(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    ScheduleBudget& budget,
    std::shared_ptr<Request>& request,
    const std::vector<Sequence*>& candidate_sequences,
    const std::vector<size_t>& candidate_token_budgets,
    size_t allocated_tokens,
    size_t allocated_seqs,
    double allocated_estimate_latency,
    bool budget_exhausted) {
  if (!candidate_sequences.empty() && !request->check_beam_search()) {
    // Partial schedule: commit the sequences we already allocated.
    queue->pop_top();
    request->record_first_batched_time();
    request->mark_first_scheduled(state.scheduled_timestamp);
    state.running_requests.emplace_back(request);
    mark_dp_running(request, state);
    state.running_sequences.insert(state.running_sequences.end(),
                                   candidate_sequences.begin(),
                                   candidate_sequences.end());
    state.running_sequences_budgets.insert(
        state.running_sequences_budgets.end(),
        candidate_token_budgets.begin(),
        candidate_token_budgets.end());
    budget.remaining_token_budget -= allocated_tokens;
    budget.remaining_seq_budget -= allocated_seqs;
    budget.estimate_latency += allocated_estimate_latency;
  } else if (candidate_sequences.empty() && state.running_sequences.empty()) {
    // Nothing scheduled at all -- request is unschedulable.
    queue->pop_top();
    forget_inflight_restore(request.get());
    remove_dp_request(request, state);
    clear_mtp_bootstrap(request.get(), state);
    state.kv_cache_manager->deallocate(request.get());
    if (budget_exhausted) {
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough budget to schedule a single sequence."});
    } else {
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough memory to schedule a single sequence."});
    }
  }
}

void SchedulerPolicy::handle_unschedulable_head(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    std::vector<std::shared_ptr<Request>>& finished,
    bool budget_exhausted,
    bool blocks_exhausted) {
  if (blocks_exhausted &&
      state.kv_cache_manager->has_pending_async_block_release()) {
    return;
  }
  // A skipped chunked prefill, e.g. one waiting for inputs, keeps its KV and
  // will release it, so a fresh head waits for it instead of failing.
  if (state.running_sequences.empty() && !queue->empty() &&
      state.decode_queue.empty() &&
      (queue == &state.chunk_queue || state.chunk_queue.empty())) {
    std::shared_ptr<Request> request(queue->top());
    queue->pop_top();
    if (blocks_exhausted && is_inflight_restore(request.get())) {
      // Blocks held elsewhere (e.g. PD reservations) will be released, so a
      // blocked restore waits at the head of the restore queue. It fails
      // there only if its rank turns idle and it still cannot fit.
      requeue_preempted(request, state);
      return;
    }
    forget_inflight_restore(request.get());
    remove_dp_request(request, state);
    if (state.release_failed_request) {
      state.release_failed_request(request);
    }
    clear_mtp_bootstrap(request.get(), state);
    state.kv_cache_manager->deallocate(request.get());
    if (blocks_exhausted) {
      LOG(ERROR) << "Request prompt is too long, no enough memory to schedule "
                    "a single sequence.";
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough memory to schedule single sequence"});
    } else if (budget_exhausted) {
      LOG(ERROR) << "Request prompt is too long, no enough budget to schedule "
                    "a single sequence. Please set a larger budget.";
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough budget to schedule single sequence."});
    } else {
      LOG(FATAL) << "Unexpected error: blocks and budget are enough but can "
                    "not schedule.";
    }
  }
}

// =============================================================================
// Metrics reporting
// =============================================================================

void SchedulerPolicy::report_metrics(const SchedulerState& state,
                                     double elapsed_seconds,
                                     size_t num_preempted_requests) {
  GAUGE_SET(num_running_requests, state.running_requests.size());
  GAUGE_SET(num_waiting_requests,
            state.prefill_queue.size() + state.decode_restore_waiting.size());
  GAUGE_SET(num_preempted_requests, num_preempted_requests);
  COUNTER_ADD(scheduler_preempted_requests_total, num_preempted_requests);
  GAUGE_SET(num_running_sequences, state.running_sequences.size());
  report_kv_cache_metrics(*state.kv_cache_manager);
}

// =============================================================================
// Helpers
// =============================================================================

void SchedulerPolicy::handle_running_requests(
    const std::shared_ptr<Request>& request,
    SchedulerState& state) {
  if (request->finished() || request->cancelled()) {
    LOG(FATAL) << "Unknown error, finished/cancelled request should have been "
                  "handled before. request_id is "
               << request->request_id();
  }

  const size_t previous_size = request->sequences().size();
  if (request->expand_sequences()) {
    Sequence* source = request->sequences()[0].get();
    state.kv_cache_manager->cache(source);
    if (request->state().multimodal_metadata_only && !request->preempted() &&
        state.enable_prefix_cache) {
      // These are fresh best_of candidates, not restored sequences. Match on
      // the donor's rank while its completed prompt blocks are still pinned,
      // including when the donor finished on the first generated token. The
      // real cache owner retains only immutable, complete blocks and leaves a
      // private writable suffix for independent sampling. Never alias a
      // partial last block, per-sequence LINEAR state, or EMBEDDING slot here.
      for (size_t index = previous_size; index < request->sequences().size();
           ++index) {
        Sequence* candidate = request->sequences()[index].get();
        candidate->set_dp_rank(source->dp_rank());
        allocate_shared_blocks_for(candidate, state);
      }
      if (!requires_multimodal_recompute(*request)) {
        for (size_t index = previous_size; index < request->sequences().size();
             ++index) {
          Sequence* candidate = request->sequences()[index].get();
          candidate->prepare_mrope_text_suffix();
        }
      }
    }
  }

  for (auto& sequence : request->sequences()) {
    if (sequence->finished()) {
      state.kv_cache_manager->deallocate(sequence.get());
    }
  }
}

void SchedulerPolicy::cache_in_batch_prefix(
    const std::vector<Sequence*>& sequences,
    const std::vector<size_t>& token_budgets,
    SchedulerState& state) {
  if (!state.enable_prefix_cache || sequences.empty()) {
    return;
  }
  bool enable_in_batch =
      ::xllm::KVCacheConfig::get_instance().enable_in_batch_prefix_cache();
  if (!enable_in_batch) {
    return;
  }
  CHECK_EQ(sequences.size(), token_budgets.size());
  for (size_t i = 0; i < sequences.size(); ++i) {
    Sequence* sequence = sequences[i];
    if (sequence == nullptr || !sequence->is_prefill_stage()) {
      continue;
    }
    const size_t max_handle_num_tokens =
        sequence->kv_state().kv_cache_tokens_num() + token_budgets[i];
    state.kv_cache_manager->cache(sequence, max_handle_num_tokens);
  }
}

void SchedulerPolicy::clear_mtp_bootstrap(Request* request,
                                          const SchedulerState& state) {
  if (!state.options.enable_disagg_pd() ||
      state.options.num_speculative_tokens() == 0 || request == nullptr ||
      request->sequences().empty()) {
    return;
  }
  Sequence* sequence = request->sequences()[0].get();
  if (sequence == nullptr) {
    return;
  }
  sequence->clear_mtp_bootstrap_embedding();
}

// =============================================================================
// Factory
// =============================================================================

std::unique_ptr<SchedulerPolicy> create_scheduler_policy(
    const BatchMode& mode,
    const ContinuousScheduler::Options& options) {
  if (mode.enable_mix_batch && mode.priority_strategy == "multi_slo_and_prio") {
    return std::make_unique<UnifiedPolicy>(mode, options);
  } else if (mode.enable_mix_batch) {
    return std::make_unique<DecodeFirstPolicy>(mode, options);
  } else {
    return std::make_unique<PrefillFirstPolicy>(mode, options);
  }
}

}  // namespace xllm
