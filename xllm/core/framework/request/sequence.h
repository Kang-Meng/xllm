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
#include <folly/futures/Future.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/constraint/state_machine.h"
#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/request/request_timing.h"
#include "core/framework/request/sequence_step_history.h"
#include "core/framework/sampling/json_object_grammar.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/sampling/xgrammar_constraint.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/util/slice.h"
#include "finish_reason.h"
#include "framework/block/block.h"
#include "incremental_decoder.h"
#include "request_output.h"
#include "sample_slot.h"
#include "sequence_kv_state.h"
#include "sequence_logprob_state.h"
#include "stopping_checker.h"

namespace xllm {

struct ModelArgs;

using OptionalModelArgsRef =
    std::optional<std::reference_wrapper<const ModelArgs>>;

enum class SequenceOutputType : int8_t {
  TOKENS = 0,
  EMBEDDINGS = 1,
  MM_EMBEDDINGS = 2,
  ENCODER_RESULT = 3,
};

enum class SequenceStage : int8_t {
  // Prefill without using kv cache.
  PREFILL = 0,
  // Chunked prefill using kv cache.
  CHUNKED_PREFILL = 1,
  // Decode one token.
  DECODE = 2
};

enum class CacheAllocationMode : uint8_t {
  LOCAL_COMPUTE,
  DECODE_RECEIVE,
};

// Shared by every sequence in a request, including overlap batches.
const std::optional<Status>& pd_decode_preemption_error();

// Reason recorded at preemption. Use KV_LOST for an unattributed restart.
enum class PreemptionReason : uint8_t {
  UNKNOWN = 0,
  PAUSE = 1,
  KV_CAPACITY = 2,
  BEAM_ALLOCATE_FAILED = 3,
  KV_LOST = 4,
};

const char* preemption_reason_name(PreemptionReason reason);

struct RequestFailureState final {
  std::atomic<bool> pd_decode_preempted{false};
  std::optional<Status> status;
  // The request's PUSH transfer ended without proof that the destination
  // buffers stopped being written. Releasing its Decode reservation must lease
  // the blocks instead of returning them to the pool.
  bool kv_push_unsafe = false;
};

struct SequenceParams {
  // max tokens count in the sequence.
  size_t seq_capacity = 0;

  // whether to skip special tokens in the output text. default = true.
  bool skip_special_tokens = true;

  // whether to include stop strings or stop tokens in the output text.
  // default = false.
  bool include_stop_str_in_output = false;

  // whether to echo the prompt in the output text. default = false.
  bool echo = false;

  // whether to return the log probabilities of the tokens. default = false.
  bool logprobs = false;

  // the num of outputs.
  size_t n = 1;

  // the num of sequences to generate for each prompt and select the best
  // among.
  size_t best_of = 1;

  // whether the request is streaming
  bool streaming = false;

  // Core-output timestamps are only consumed by per-request metrics for
  // single-output streaming requests. Keeping the decision per sequence avoids
  // touching the default inference path and non-streaming requests.
  bool collect_core_output_times = false;

  // enable_schedule_overlap or not. default = false.
  bool enable_schedule_overlap = false;

  bool is_graph_warmup = false;

  int32_t bos_token_id = 0;

  // LoRA adapter int_id for this sequence (0 = base model, no adapter).
  // Propagated from RequestState::adapter_id via
  // Request::create_sequences_group.
  uint64_t adapter_id = 0;

  // request id for suffix-decoding request identity
  std::string request_id;

  const std::vector<SampleSlot>* sample_slots = nullptr;

  // sampling params
  // reference from request
  RequestSamplingParam* sampling_param;  // not owned

  // stopping checker
  // reference from request
  StoppingChecker* stopping_checker;  // not owned

  std::shared_ptr<const JsonObjectGrammar> json_object_grammar;
  std::shared_ptr<ConstraintStateMachine> constraint_machine;
  std::shared_ptr<const CompiledXGrammar> xgrammar_constraint;
  bool json_reasoning_enabled = false;
  std::shared_ptr<RequestFailureState> request_failure_state;
  std::shared_ptr<RequestSpeculativeMetrics> speculative_metrics;
  std::shared_ptr<SpeculativeTokenStats> speculative_token_stats;
  std::shared_ptr<RequestTiming> request_timing;
};

class Sequence final {
 public:
  CacheAllocationMode cache_allocation_mode() const {
    return cache_allocation_mode_;
  }
  void set_cache_allocation_mode(CacheAllocationMode mode) {
    cache_allocation_mode_ = mode;
  }

  Sequence(size_t index,
           const std::vector<int32_t>& prompt_token_ids,
           torch::Tensor input_embedding,
           const MMData& mm_data,
           const IncrementalDecoder& incremental_decoder,
           const SequenceParams& seq_params);

  Sequence(const Sequence& other);
  Sequence(const Sequence& other, size_t index);

  // get mm data
  const MMData& mm_data() const { return mm_data_; }
  MMData& mutable_mm_data() { return mm_data_; }
  // Upper bound of prefill progress from [begin, end) that asynchronously
  // arriving embeddings allow; end when no embedding is received.
  size_t embedding_ready_end(size_t begin, size_t end) const {
    return embedding_receive_state_
               ? embedding_receive_state_->ready_end(begin, end)
               : end;
  }
  // Every sequence of a request shares one receive state. The owning Request
  // installs it once and re-broadcasts after expansion, because a new sequence
  // is built from the prompt rather than copied from an existing one.
  void set_embedding_receive_state(
      std::shared_ptr<EmbeddingReceiveState> receive_state) {
    embedding_receive_state_ = std::move(receive_state);
  }
  void set_mrope_position_delta(int val) { mrope_position_delta_ = val; }
  int get_mrope_position_delta() { return mrope_position_delta_; }

  // For a new candidate whose device KV covers every media span. Only the
  // text suffix is forwarded; its positions use the transferred final delta.
  // Cached media positions are deliberately not reconstructed without pixels.
  void prepare_mrope_text_suffix();

  // Full-prompt mRoPE positions cache, see `mrope_positions_`.
  void set_mrope_positions(const torch::Tensor& positions) {
    CHECK(!positions.defined() || positions.dim() == 2)
        << "mrope_positions must be 2-D [3, num_tokens], got dim="
        << (positions.defined() ? positions.dim() : -1);
    mrope_positions_ = positions;
  }
  const torch::Tensor& mrope_positions() const { return mrope_positions_; }
  bool has_mrope_positions() const {
    return mrope_positions_.defined() && mrope_positions_.dim() == 2 &&
           mrope_positions_.size(1) == static_cast<int64_t>(num_tokens_);
  }

  // get token ids to count map
  const std::unordered_map<int32_t, int32_t>& token_to_count_map() const {
    return token_to_count_map_;
  }

  // check if in prefill stage
  bool is_chunked_prefill_stage() const {
    return stage() == SequenceStage::CHUNKED_PREFILL;
  }
  bool is_prefill_stage() const { return stage() != SequenceStage::DECODE; }
  // get the sequence stage
  SequenceStage stage() const {
    const size_t cached_tokens = kv_cache_tokens_num();
    if (cached_tokens <
        std::max(volatile_num_prompt_tokens_, num_prompt_tokens())) {
      if (cached_tokens > 0) {
        return SequenceStage::CHUNKED_PREFILL;
      }
      return SequenceStage::PREFILL;
    }
    return SequenceStage::DECODE;
  }

  // whether the new added token is the first token
  bool is_first_token() const { return is_first_token_; }
  std::optional<RemoteToken>& first_token() { return first_token_; }

  bool is_engram_history_restored() const {
    return is_engram_history_restored_;
  }
  void mark_engram_history_restored() { is_engram_history_restored_ = true; }

  // get the total number of tokens
  size_t num_tokens() const { return num_tokens_; }
  // get the number of prompt tokens
  size_t num_prompt_tokens() const { return num_prompt_tokens_; }
  // get the number of generated tokens
  // returns 0 in prefill stage
  size_t num_generated_tokens() const {
    return num_tokens_ - num_prompt_tokens_;
  }
  // Overlap may leave zero, one, or more uncommitted placeholders at the end.
  size_t num_valid_tokens() const {
    size_t size = num_tokens_;
    while (size > num_prompt_tokens_ && tokens_[size - 1] < 0) {
      --size;
    }
    return size;
  }
  size_t num_committed_generated_tokens() const {
    return num_valid_tokens() - num_prompt_tokens_;
  }
  // Capture the transferred prefix once, before the first Decode dispatch.
  void mark_imported_output_tokens() {
    imported_output_tokens_ = num_committed_generated_tokens();
  }
  size_t num_locally_committed_output_tokens() const {
    const auto committed = num_committed_generated_tokens();
    return committed - std::min(committed, imported_output_tokens_);
  }
  // Count each dispatch of this sequence, including chunked prefill and
  // work scheduled again after preemption.
  uint32_t num_scheduled() const {
    return num_scheduled_.load(std::memory_order_relaxed);
  }
  void note_scheduled() {
    num_scheduled_.fetch_add(1, std::memory_order_relaxed);
  }
  // Normal-step breakdown of num_scheduled(): which stage this step actually
  // computed. A step that re-prefills a preempted sequence still counts as
  // prefill/chunked; the abnormal part is reported separately by
  // num_rescheduled(reason). The three add up to num_scheduled().
  void note_scheduled_stage(SequenceStage stage);
  uint32_t num_scheduled_prefill() const {
    return num_scheduled_prefill_.load(std::memory_order_relaxed);
  }
  uint32_t num_scheduled_chunked_prefill() const {
    return num_scheduled_chunked_prefill_.load(std::memory_order_relaxed);
  }
  uint32_t num_scheduled_decode() const {
    return num_scheduled_decode_.load(std::memory_order_relaxed);
  }

  // The preemption reason is recorded where it is known (the call site that
  // decided to preempt) instead of being inferred from an empty KV cache.
  // Only the first reason sticks: one decision can touch several call sites,
  // and the next restart should report the decision, not the last touch.
  void set_pending_preemption_reason(PreemptionReason reason) {
    uint8_t expected = static_cast<uint8_t>(PreemptionReason::UNKNOWN);
    const uint8_t desired = static_cast<uint8_t>(reason);
    pending_preemption_reason_.compare_exchange_strong(
        expected, desired, std::memory_order_relaxed);
  }
  // Consumed at the restart step; clears the slot so a later restart without a
  // fresh preemption is reported as KV_LOST rather than reusing a stale
  // reason.
  PreemptionReason take_pending_preemption_reason() {
    return static_cast<PreemptionReason>(pending_preemption_reason_.exchange(
        static_cast<uint8_t>(PreemptionReason::UNKNOWN),
        std::memory_order_relaxed));
  }

  // Allocate step history only when the scheduler records a detailed trace.
  void record_step(const SequenceStepRecord& record);
  // Match the original dispatch, even if the scheduler sent a later step.
  void record_step_reclaim(
      uint64_t batch_id,
      bool got_real_result,
      std::optional<int64_t> batch_elapsed_ns = std::nullopt) {
    if (step_history_ != nullptr) {
      step_history_->reclaim(batch_id, got_real_result, batch_elapsed_ns);
    }
  }
  SequenceStepHistorySnapshot snapshot_step_history() const;
  // Bumped by the scheduler whenever record_step's restart condition holds;
  // kept independent of record_step so the metric and counter are not limited
  // to requests that opted into per-step history. `reason` is the pending
  // preemption reason consumed at that same step.
  void note_rescheduled(PreemptionReason reason);
  // Steps that re-prefilled from an empty KV cache after at least one prior
  // step, i.e. the sequence was preempted (or lost its blocks) and got
  // scheduled again.
  uint32_t num_rescheduled() const {
    return num_rescheduled_.load(std::memory_order_relaxed);
  }
  // Same total, split by the reason recorded at preemption time.
  uint32_t num_rescheduled(PreemptionReason reason) const;
  Slice<int32_t> tokens() const { return {tokens_, num_tokens_}; }
  // get tokens in kv cache
  Slice<int32_t> cached_tokens() const {
    return {tokens_, kv_state_.kv_cache_tokens_num()};
  }

  // get token ids in host kv cache
  Slice<int32_t> cached_host_tokens() const {
    return {tokens_, host_kv_state_.kv_cache_tokens_num()};
  }

  // get the number of tokens need compute
  size_t num_need_compute_tokens() const {
    return num_tokens_ - kv_cache_tokens_num();
  }

  size_t kv_cache_tokens_num() const {
    return std::max(kv_state_.kv_cache_tokens_num(),
                    host_kv_state_.kv_cache_tokens_num());
  }

  size_t accepted_length() const { return accepted_length_; }
  void set_accepted_length(size_t length) { accepted_length_ = length; }

  size_t num_prefix_cache_tokens() const;

  // add a new token id to the sequence and update the count
  // the token would be discarded if the sequence is still in prefill stage
  void append_token(const Token& token);
  void append_token(int64_t token_id) { append_token(Token(token_id)); }
  void update_token(size_t index, const Token& token);
  bool restore_json_object_state(const JsonObjectGrammarSnapshot& snapshot);
  void update_last_step_token(const Token& token, size_t token_offset = 0);
  bool has_new_tokens_generated() const {
    return num_tokens_ > stream_output_token_offset_;
  }

  bool should_collect_core_output_times() const {
    return sequence_params_.collect_core_output_times;
  }

  // Attach the core-output batch boundary after confirmed tokens are appended.
  // Streaming output consumes the earliest marker represented by its delta so
  // delayed response callbacks do not inflate parser-owned timing metrics.
  void record_core_output_time(RequestTiming::TimePoint now);

  // update mm embeddings to the sequence
  void update_mm_embeddings(const std::vector<torch::Tensor>& mm_embeddings,
                            OptionalModelArgsRef model_args = std::nullopt);
  void set_mm_dict(MMDict mm_dict) { mm_dict_ = std::move(mm_dict); }
  // update embeddings to the sequence
  void update_encoder_result(const EncoderResult& result);
  void update_embeddings(const torch::Tensor& embedding);
  void update_mtp_bootstrap_embedding(const torch::Tensor& embedding);
  void record_speculative_token_stats(uint64_t batch_id,
                                      const SpeculativeTokenStats& stats);
  // Speculative decoding totals for this sequence alone. The request-level
  // SpeculativeTokenStats object is shared by every sequence of the request,
  // so it cannot attribute acceptance to one sequence; these can.
  int64_t speculative_accepted_tokens() const {
    return speculative_accepted_tokens_.load(std::memory_order_relaxed);
  }
  int64_t speculative_proposed_tokens() const {
    return speculative_proposed_tokens_.load(std::memory_order_relaxed);
  }
  torch::Tensor get_mtp_bootstrap_embedding() const {
    return mtp_bootstrap_embedding_;
  }
  void clear_mtp_bootstrap_embedding() {
    mtp_bootstrap_embedding_ = torch::Tensor();
  }

  // Latest valid block id for `type` (e.g. BlockType::EMBEDDING row or
  // BlockType::LINEAR live slot), or -1 when absent.
  bool has_block(BlockType type) const { return kv_state_.has_block(type); }
  int32_t last_block_id(BlockType type) const {
    return kv_state_.last_block_id(type);
  }

  // The request id already lives in sequence_params_; don't keep a second
  // copy per sequence (a heap allocation each for UUID-length ids).
  const std::string& request_id() const { return sequence_params_.request_id; }
  uint64_t instance_id() const { return instance_id_; }
  const std::shared_ptr<RequestTiming>& request_timing() const {
    return sequence_params_.request_timing;
  }
  // LoRA adapter int_id assigned to this sequence. Reads through
  // sequence_params_ like request_id() -- the value already lives there.
  uint64_t adapter_id() const { return sequence_params_.adapter_id; }
  std::string sample_sequence_id() const {
    return sequence_params_.request_id + "#" + std::to_string(index_);
  }
  size_t sample_sequence_slot() const { return index_; }

  bool is_graph_warmup() const { return sequence_params_.is_graph_warmup; }
  // get input embedding
  torch::Tensor get_input_embedding() const { return input_embedding_; }

  void add_shared_host_blocks(BlockType type, std::vector<Block>&& blocks);

  std::vector<Block> get_inflight_blocks() const;

  Slice<int32_t> hash_tokens() const;
  Slice<XXH3Key> block_hashes(uint32_t block_size,
                              size_t num_lookahead_tokens = 0);

  std::optional<size_t> linear_prefix_checkpoint_tokens() const {
    return linear_prefix_checkpoint_;
  }

  void set_linear_prefix_checkpoint_tokens(size_t token_count) {
    linear_prefix_checkpoint_ = token_count;
  }

  // Whether the prefill stage has been cached.
  bool if_cache_block_for_prefill() {
    bool if_cache =
        !is_cache_block_for_prefill_ && num_tokens() > num_prompt_tokens();
    is_cache_block_for_prefill_ |= if_cache;
    return if_cache;
  }

  FinishReason finish_reason() const { return finish_reason_; }
  bool pd_decode_preempted() const {
    return sequence_params_.request_failure_state->pd_decode_preempted.load(
        std::memory_order_acquire);
  }
  const std::optional<Status>& error_status() const {
    return pd_decode_preempted()
               ? pd_decode_preemption_error()
               : sequence_params_.request_failure_state->status;
  }
  bool kv_push_unsafe() const {
    return sequence_params_.request_failure_state->kv_push_unsafe;
  }
  void mark_kv_push_unsafe() {
    sequence_params_.request_failure_state->kv_push_unsafe = true;
  }
  // check finish status, use cached value if not invalidated
  bool finished() const;
  void finish();
  void fail(Status status);

  std::optional<SequenceOutput> generate_streaming_output(
      const Tokenizer& tokenizer);
  // get the full output of the sequence
  SequenceOutput generate_output(const Tokenizer& tokenizer);
  SequenceOutput generate_output();
  void generate_sample_outputs(std::vector<SequenceOutput>& outputs,
                               const Tokenizer& tokenizer);

  // get the sampling parameters
  const RequestSamplingParam* sampling_param() const {
    return sequence_params_.sampling_param;
  }

  const JsonObjectGrammarState* json_object_state() const {
    return json_object_state_.get();
  }

  // Machine-backed state for the constraint channels; empty when
  // unconstrained or when no machine is attached. The xgrammar state is a
  // non-owning view: the sequence keeps owning the matcher.
  ConstraintState json_constraint_state() const {
    if (constraint_machine_ == nullptr) {
      return ConstraintState();
    }
    if (xgrammar_state_ != nullptr) {
      // Fork an independent copy for the channel, matching the builtin branch:
      // the worker advances the copy while the scheduler commits the live
      // matcher via update_last_step_token's accept_token. A non-owning
      // aliasing view would be advanced by both threads (a data race) and
      // would dangle if the sequence is released before the worker drains it.
      ConstraintState live(
          std::shared_ptr<XGrammarState>(std::shared_ptr<XGrammarState>(),
                                         xgrammar_state_.get()),
          constraint_machine_);
      return live.fork();
    }
    if (json_object_state_ != nullptr) {
      // Fork an independent copy for the channel: the worker advances the copy
      // while the scheduler commits the live state exactly once. Returning the
      // shared payload would double-advance it under schedule overlap (worker
      // advance + scheduler try_commit on the same token) and race the
      // non-atomic matcher between the two threads.
      ConstraintState live(json_object_state_, constraint_machine_);
      return live.fork();
    }
    return ConstraintState();
  }

  // get the stopping criteria
  const StoppingChecker* stopping_checker() const {
    return sequence_params_.stopping_checker;
  }

  // close the sequence once all outputs have been sent
  void close() { closed_ = true; }
  bool is_closed() const { return closed_; }

  // time between two tokens
  int64_t tbt(const absl::Time& now);
  int64_t tbt_microseconds(const absl::Time& now);

  // Number of real tokens committed to this sequence since the last tbt/tbt_us
  // reset. Speculative/MTP steps commit multiple tokens per step, so this is
  // used to amortize the per-step inter-token latency into a per-token value.
  size_t generated_tokens_since_latency() const {
    return generated_tokens_since_latency_;
  }

  void set_wait_time_ms() {
    wait_time_ms_ = static_cast<int32_t>(
        absl::ToDoubleSeconds(absl::Now() - latest_generate_time_) * 1000);
  }
  int32_t get_wait_time_ms() const { return wait_time_ms_; }

  // set sequence ttft
  void set_time_to_first_token_latency_seconds(
      double time_to_first_token_latency_seconds) {
    time_to_first_token_latency_seconds_ = time_to_first_token_latency_seconds;
  }
  double time_to_first_token_latency_seconds() const {
    return time_to_first_token_latency_seconds_;
  }

  // A pinned sequence keeps its rank; placement may only reassert it.
  void set_dp_rank(int32_t dp_rank) {
    CHECK(!dp_rank_pinned_ || dp_rank == dp_rank_)
        << "pinned dp_rank=" << dp_rank_ << " cannot move to " << dp_rank;
    dp_rank_ = dp_rank;
  }
  // Binds the sequence to the DP rank that holds its inputs, so placement
  // must not move it.
  void pin_dp_rank(int32_t dp_rank) {
    dp_rank_ = dp_rank;
    dp_rank_pinned_ = true;
  }
  bool dp_rank_pinned() const { return dp_rank_pinned_; }

  int32_t dp_rank() const { return dp_rank_; }

  // P uses the same stop-suppression bound as generate_streaming_output(),
  // excluding overlap placeholders via num_valid_tokens(). D consumes the
  // transferred flag instead of recomputing this bound from its local tokens.
  bool prefill_text_withheld() const {
    return get_decodable_token_count(num_valid_tokens()) <= num_prompt_tokens_;
  }

  void enable_checking_prefill_token(bool prefill_text_withheld) {
    if (!prefill_text_withheld) {
      decoder_.enable_checking_prefill_token();
    }
    // Prefill already emitted this token's metadata. Keep the text decoder
    // independent so it can still complete an unfinished byte sequence.
    stream_output_token_offset_ =
        std::max(stream_output_token_offset_, num_prompt_tokens_ + 1);
  }

  // get all generated token IDs (excluding prompt tokens)
  Slice<int32_t> get_generated_tokens() const;

  std::queue<bool>& pre_scheduled_step_prefill_queue() {
    return is_pre_scheduled_step_prefill_;
  }

  KVCacheState& kv_state() { return kv_state_; }
  const KVCacheState& kv_state() const { return kv_state_; }

  bool has_any_blocks() const {
    return kv_state_.has_any_blocks() || host_kv_state_.has_any_blocks();
  }

  KVCacheState& host_kv_state() { return host_kv_state_; }
  const KVCacheState& host_kv_state() const { return host_kv_state_; }

  // for generated tokens
  float get_acc_logprob();
  // Returns the beam base score: accumulated logprob excluding last token.
  float get_base_logprob();
  void generate_output_tokens_logprobs(
      size_t start_idx,
      size_t end_idx,
      const Tokenizer& tokenizer,
      std::optional<std::vector<LogProb>>& out_logprobs);

  void reset();

  bool check_beam_search() {
    return sequence_params_.sampling_param->beam_width > 1;
  }

  const std::vector<SampleSlot>& sample_slots() const {
    static const std::vector<SampleSlot> kEmpty;
    return sequence_params_.sample_slots == nullptr
               ? kEmpty
               : *sequence_params_.sample_slots;
  }

  bool check_need_unique_tokens() { return need_unique_tokens_; }

  // True if this sequence received token updates after the previous
  // SequencesGroup::process_beam_search() round.
  bool updated_since_last_beam_search() const {
    return updated_since_last_beam_search_;
  }

  void clear_updated_since_last_beam_search() {
    updated_since_last_beam_search_ = false;
  }

  // Beam search may clone a finished sequence and then rewrite tokens to a
  // non-finished candidate. Reset cached finish state so finished() is
  // re-evaluated from current tokens.
  void reset_finish_state_for_beam_search();

  LogprobState* logprob_state() { return &logprob_state_; }
  void set_estimated_latency(double estimated_latency) {
    estimated_latency_ = estimated_latency;
  }

  double estimated_latency() const { return estimated_latency_; }

  // set sequence id
  void set_seq_id(int32_t seq_id) { seq_id_ = seq_id; }

  // get sequence id
  int32_t seq_id() const { return seq_id_; }

  void set_cancel() { cancelled_.store(true, std::memory_order_relaxed); }

  bool cancelled() const { return cancelled_.load(std::memory_order_relaxed); }

  void handle_last_token() {
    last_token_handled_.store(true, std::memory_order_relaxed);
  }

  bool last_token_handled() const {
    return last_token_handled_.load(std::memory_order_relaxed);
  }

 private:
  void record_first_token(const Token& token);
  // Sample-slot results and their positive-id placeholders are not generation.
  bool counts_as_generated_event(int32_t token_id) const {
    return token_id >= 0 && !cancelled() && sample_slots().empty() &&
           !sequence_params_.sampling_param->is_embeddings &&
           sequence_params_.request_timing;
  }
  bool try_commit_json_object_token(int32_t token_id, int64_t token_offset);

  // Drop cached block hashes that may be stale after the token at
  // `token_index` was rewritten (beam search / speculative / disagg PD).
  void invalidate_block_hashes_from(size_t token_index);

  // Number of tokens available to the decoder after applying stop-output
  // suppression and streaming buffering. The underlying sequence retains all
  // generated tokens for usage and scheduling accounting.
  size_t get_decodable_token_count(size_t size) const;

  SequenceOutputType output_type();
  void generate_embeddings_output(SequenceOutput& output);
  void generate_mm_embeddings_output(SequenceOutput& output);
  void fill_ctc_output(const Tokenizer& tokenizer,
                       SequenceOutput& output) const;
  torch::Tensor generate_mm_embeddings_tags(const ModelArgs& model_args) const;

  int32_t wait_time_ms_ = 0;
  double estimated_latency_ = 0.0;

  // the index of the sequence in the request
  size_t index_ = 0;
  uint64_t instance_id_ = 0;

  KVCacheState kv_state_;

  KVCacheState host_kv_state_;

  // Maximum accepted draft offset in the most recent sample. A regular decode
  // target occupies offset zero, so it records zero here.
  size_t accepted_length_ = 0;

  // Held by value: it is always present after construction, so a unique_ptr
  // only added a heap allocation per sequence and an indirection on the
  // per-token update_logprob() path.
  LogprobState logprob_state_;

  // latest token generate time
  absl::Time latest_generate_time_;

  // number of real tokens committed since the last tbt() reset
  size_t generated_tokens_since_latency_ = 0;

  // sequence ttft latency
  double time_to_first_token_latency_seconds_ = 0.0;

  // whether the added token is the first generated token
  bool is_first_token_ = false;
  // Local batch construction has emitted the initial Engram history.
  bool is_engram_history_restored_ = false;

  // whether the prefill stage has been cached.
  bool is_cache_block_for_prefill_ = false;

  SequenceParams sequence_params_;

  // incremental decoder to decode the tokens
  IncrementalDecoder decoder_;

  // All tokens before this offset have been returned in streaming output.
  // This is independent from the decoder offset because hidden stop tokens
  // remain present in token_ids and logprobs.
  size_t stream_output_token_offset_ = 0;

  struct CoreOutputMark {
    size_t token_end;
    RequestTiming::TimePoint time;
  };
  // Bounded by the number of core output batches not yet returned to a client.
  mutable std::mutex core_output_marks_mutex_;
  std::deque<CoreOutputMark> core_output_marks_;

  // token ids generated for the sequence
  std::vector<int32_t> tokens_;

  torch::Tensor input_embedding_;

  MMData mm_data_;
  std::shared_ptr<EmbeddingReceiveState> embedding_receive_state_;
  std::optional<EncoderResult> encoder_result_;
  int mrope_position_delta_ = 0;

  // Full-prompt mRoPE positions [3, num_tokens], generated once on the first
  // prefill chunk and sliced per chunk afterwards. Cached here so chunked
  // prefill and prefix-cache hits do not regenerate the whole sequence's
  // positions on every step. Only valid during the prefill stage; the decode
  // stage derives positions from mrope_position_delta_ instead.
  torch::Tensor mrope_positions_;

  // mm embedding of the sequence
  std::vector<torch::Tensor> output_mm_embeddings_;
  torch::Tensor output_mm_embeddings_tags_;

  MMDict mm_dict_;

  // embeddings of the sequence
  torch::Tensor output_embedding_;

  // temporary PD handoff bootstrap hidden state for first MTP decode.
  torch::Tensor mtp_bootstrap_embedding_;

  // number of tokens in the sequence
  size_t num_tokens_ = 0;

  // the count of each token id
  std::unordered_map<int32_t, int32_t> token_to_count_map_;
  bool need_unique_tokens_ = false;

  // the length of the prompt tokens
  size_t num_prompt_tokens_ = 0;
  size_t imported_output_tokens_ = 0;

  std::map<std::pair<uint32_t, size_t>, std::vector<XXH3Key>> block_hashes_;

  std::optional<size_t> linear_prefix_checkpoint_;

  std::shared_ptr<JsonObjectGrammarState> json_object_state_;
  std::shared_ptr<ConstraintStateMachine> constraint_machine_;
  std::unique_ptr<XGrammarState> xgrammar_state_;

  // NOTE: MUST FIXME Later
  // record all tokens num in last turn when the request is
  // interrupted due to the lack of kv cache capacity.
  // All block tables are released when request be interrupted,
  // but the generated tokens are retained for the next execution.
  // In the next execution, we should treat these generated tokens as prompts.
  size_t volatile_num_prompt_tokens_ = 0;
  CacheAllocationMode cache_allocation_mode_ =
      CacheAllocationMode::LOCAL_COMPUTE;

  // is the sequence finished
  mutable bool finished_ = false;

  // is the finish status invalidated
  mutable bool finish_status_invalidated_ = true;

  // the reason why the sequence is finished
  mutable FinishReason finish_reason_ = FinishReason::NONE;

  // Number of trailing tokens that matched the stopping criterion. These
  // tokens remain in `tokens_` and are omitted from decoded output when
  // `include_stop_str_in_output` is false.
  mutable size_t matched_stop_token_count_ = 0;

  // is the sequence closed.
  bool closed_ = false;

  // dp_rank
  int32_t dp_rank_ = -1;
  bool dp_rank_pinned_ = false;

  // seq id in the batch
  int32_t seq_id_ = -1;

  // for enable_schedule_overlap case
  uint32_t cur_generated_token_idx_;

  // record first token in disaggregated PD mode.
  std::optional<RemoteToken> first_token_;

  // when enable_schedule_overlap, use this to record whether is the
  // "prefill" stage at the execution of appending the fake token id.
  // In the appending stage, we push the state into the queue, in the
  // update stage, we pop the state from the queue.
  // 2 valid elements at most, maximum 2 steps pre scheduled.
  std::queue<bool> is_pre_scheduled_step_prefill_;

  std::atomic<bool> cancelled_{false};

  // whether the last token is handled
  std::atomic<bool> last_token_handled_{false};

  // Mark whether the sequence has new token updates in current decode step.
  // This is only consumed by software beam search to distinguish:
  // 1) beams that were already finished before current step and
  // 2) beams that just became finished in current step.
  bool updated_since_last_beam_search_ = false;

  // Read by the response thread while the scheduler updates the dispatch count.
  std::atomic<uint32_t> num_scheduled_{0};
  std::atomic<uint32_t> num_scheduled_prefill_{0};
  std::atomic<uint32_t> num_scheduled_chunked_prefill_{0};
  std::atomic<uint32_t> num_scheduled_decode_{0};
  std::atomic<uint32_t> num_rescheduled_{0};
  // Indexed by PreemptionReason; only the four counted buckets are stored.
  std::atomic<uint32_t> num_rescheduled_pause_{0};
  std::atomic<uint32_t> num_rescheduled_kv_capacity_{0};
  std::atomic<uint32_t> num_rescheduled_beam_allocate_failed_{0};
  std::atomic<uint32_t> num_rescheduled_kv_lost_{0};
  std::atomic<uint8_t> pending_preemption_reason_{
      static_cast<uint8_t>(PreemptionReason::UNKNOWN)};
  std::atomic<int64_t> speculative_accepted_tokens_{0};
  std::atomic<int64_t> speculative_proposed_tokens_{0};

  // Created on the scheduler before terminal response processing can read it.
  std::unique_ptr<SequenceStepHistory> step_history_;
};

}  // namespace xllm
