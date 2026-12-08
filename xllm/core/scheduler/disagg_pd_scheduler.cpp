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

#include "core/scheduler/disagg_pd_scheduler.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/string_view.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/errno.pb.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <glog/logging.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <vector>

#include "common/global_flags.h"
#include "common/macros.h"
#include "core/common/metrics.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/snapshot.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/request/request_timing_proto.h"
#include "core/util/log_field.h"
#include "core/util/uuid.h"
#include "core/util/verbose_trace_logger.h"
#include "disagg_pd.pb.h"
#include "distributed_runtime/engine.h"
#include "framework/batch/batch_factory.h"
#include "framework/block/block_manager_pool.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/kv_cache_transfer/pd_topology_guard.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/request/sequence.h"
#include "runtime/xservice_client.h"
#include "scheduler/continuous_scheduler.h"
#include "util/env_var.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"
#include "util/uuid.h"

namespace xllm {

namespace {

struct PrefillHandoff {
  std::shared_ptr<Request> request;
  std::unique_ptr<proto::EngineRequestTrace> trace;
};

int64_t observe_pd_elapsed(const char* phase,
                           RequestTiming::TimePoint started) {
  const auto elapsed = RequestTiming::Clock::now() - started;
  const int64_t elapsed_us =
      std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
  observe_pd_handoff_latency(phase, elapsed_us);
  return elapsed_us;
}

// One local attempt emits one outcome even when it ends before sending RPC.
// IDs are diagnostic fields and never participate in metric labels.
class PdHandoffAttempt final {
 public:
  PdHandoffAttempt(const char* phase, const Request& request)
      : phase_(phase), request_(request) {}

  ~PdHandoffAttempt() {
    const int64_t elapsed_us = observe_pd_elapsed(phase_, started_);
    record_pd_handoff_result(phase_, result_, reason_);
    const bool process_log = VLOG_IS_ON(log_level_);
    if (process_log || VerboseTraceLogger::get_instance().enabled()) {
      const auto& context = request_.observation_context();
      std::ostringstream line;
      line << "event=pd_handoff phase=" << phase_ << " result=" << result_
           << " reason=" << reason_ << " elapsed_us=" << elapsed_us
           << " request_id=" << encode_log_field(request_.request_id());
      if (context) {
        line << " request_uid="
             << encode_log_field(context->correlation().request_uid());
      }
      line << " reservation_id="
           << encode_log_field(request_.state().pd_reservation_id)
           << " rpc_attempt_id=" << rpc_attempt_id_
           << " peer=" << encode_log_field(request_.state().decode_address);
      if (context && context->correlation().has_attempt_seq()) {
        line << " attempt_seq=" << context->correlation().attempt_seq();
      }
      if (rpc_elapsed_us_) {
        line << " rpc_elapsed_us=" << *rpc_elapsed_us_;
      }
      const std::string message = line.str();
      LOG_IF(INFO, process_log) << message;
      XLLM_VERBOSE_TRACE() << message;
    }
  }

  void finish(const char* result, const char* reason, int32_t log_level = 1) {
    log_level_ = log_level;
    result_ = result;
    reason_ = reason;
  }

  void record_rpc_elapsed(int64_t elapsed_us) { rpc_elapsed_us_ = elapsed_us; }

  const std::string& new_rpc_attempt_id() {
    rpc_attempt_id_ = ShortUUID().random();
    return rpc_attempt_id_;
  }

 private:
  const char* phase_;
  const Request& request_;
  RequestTiming::TimePoint started_ = RequestTiming::Clock::now();
  const char* result_ = "failed";
  const char* reason_ = "prepare";
  int32_t log_level_ = 1;
  std::string rpc_attempt_id_;
  std::optional<int64_t> rpc_elapsed_us_;
};

bool fill_multimodal_metadata(Request& request, proto::DisaggRequest* output) {
  output->clear_mm_data();
  if (request.sequences().empty() || request.sequences().front() == nullptr) {
    return false;
  }
  const MMData& data = request.sequences().front()->mm_data();
  if (!data.valid()) {
    return !request.state().multimodal_metadata_only &&
           !request.state().mm_data.valid();
  }
  proto::MMDataEntry metadata;
  if (!mmdata_entry_to_proto(data, &metadata, /*include_tensors=*/false) ||
      !proto_to_mmdata_entry(metadata)) {
    return false;
  }
  *output->mutable_mm_data() = std::move(metadata);
  return true;
}

using RequestPtr = std::shared_ptr<Request>;

std::string reservation_key(const std::string& req_id,
                            const std::string& reservation_id) {
  return absl::StrCat(req_id, absl::string_view("\0", 1), reservation_id);
}

constexpr absl::Duration kCancellationTombstoneTtl = absl::Minutes(5);
constexpr absl::Duration kCancellationPruneInterval = absl::Minutes(1);

Status rpc_failure_status(const brpc::Controller& controller) {
  switch (controller.ErrorCode()) {
    case brpc::ERPCTIMEDOUT:
      return {StatusCode::DEADLINE_EXCEEDED, controller.ErrorText()};
    case ECONNREFUSED:
    case ECONNRESET:
    case ENOTCONN:
    case EHOSTDOWN:
    case EHOSTUNREACH:
    case ENETUNREACH:
    case EPIPE:
    case brpc::EFAILEDSOCKET:
    case brpc::EEOF:
    case brpc::ELOGOFF:
    case brpc::ECLOSE:
      return {StatusCode::UNAVAILABLE, controller.ErrorText()};
    default:
      return {StatusCode::UNKNOWN, controller.ErrorText()};
  }
}

struct DecodeAllocationFailure {
  Status status;
  const char* reason;
};

// Transport errors and malformed reply counts can both hide an existing
// reservation. The caller releases it against the peer that served the RPC.
std::optional<DecodeAllocationFailure> decode_allocation_failure(
    const brpc::Controller& controller,
    size_t expected_count,
    int32_t actual_count) {
  if (controller.Failed()) {
    return DecodeAllocationFailure{rpc_failure_status(controller), "transport"};
  }
  if (expected_count != static_cast<size_t>(actual_count)) {
    return DecodeAllocationFailure{
        {StatusCode::UNAVAILABLE,
         "Unexpected Decode allocation response count"},
        "response_count"};
  }
  return std::nullopt;
}

// Build one reservation item from Prefill's immutable request inputs. A
// missing multimodal payload prevents the item from being sent to Decode.
bool fill_decode_allocation_request(Request& request,
                                    proto::DisaggRequest* req) {
  if (!fill_multimodal_metadata(request, req)) {
    return false;
  }
  RequestState& state = request.state();
  req->set_req_id(request.request_id());
  req->set_request_token_accounting(request.token_accounting_enabled());
  req->set_reservation_id(state.pd_reservation_id);
  req->set_service_req_id(request.service_request_id());
  req->set_source_xservice_addr(request.source_xservice_addr());
  req->set_tokens_num(state.prompt_tokens.size());
  req->set_prompt(state.prompt);
  ADD_VECTOR_TO_PROTO(req->mutable_prompt_tokens(), state.prompt_tokens);
  req->set_stream(state.stream);
  req->set_x_request_id(request.x_request_id());
  req->set_x_request_time(request.x_request_time());
  req->set_seq_capacity(state.seq_capacity);
  req->set_max_tokens(state.stopping_checker.get_max_generated_tokens());
  req->set_max_context_len(state.stopping_checker.get_max_context_len());
  req->set_ignore_eos(state.stopping_checker.get_ignore_eos());
  req->set_eos_token_id(state.stopping_checker.get_eos_token());
  if (state.stopping_checker.get_stop_tokens().size() > 0) {
    ADD_VECTOR_TO_PROTO(req->mutable_stop_token_ids(),
                        state.stopping_checker.get_stop_tokens());
  }
  if (state.stopping_checker.get_stop_sequences().size() > 0) {
    for (auto& stop_sequence : state.stopping_checker.get_stop_sequences()) {
      auto proto_seq = req->mutable_stop_sequences()->Add();
      ADD_VECTOR_TO_PROTO(proto_seq->mutable_seq_tokens(), stop_sequence);
    }
  }
  req->set_n(state.n);
  req->set_best_of(state.best_of);
  req->set_frequency_penalty(state.sampling_param.frequency_penalty);
  req->set_presence_penalty(state.sampling_param.presence_penalty);
  req->set_repetition_penalty(state.sampling_param.repetition_penalty);
  req->set_temperature(state.sampling_param.temperature);
  req->set_top_p(state.sampling_param.top_p);
  req->set_top_k(state.sampling_param.top_k);
  req->set_logprobs(state.sampling_param.logprobs);
  req->set_top_logprobs(state.sampling_param.top_logprobs);
  req->set_is_embeddings(state.sampling_param.is_embeddings);
  req->set_echo(state.echo);
  req->set_skip_special_tokens(state.skip_special_tokens);
  req->set_include_stop_str_in_output(state.include_stop_str_in_output);
  if (state.publish_usage.has_value()) {
    req->set_publish_usage(*state.publish_usage);
  }
  req->set_json_object(state.sampling_param.json_object);
  req->set_json_reasoning_enabled(state.json_reasoning_enabled);
  // Forward the grammar identity so Decode rebuilds the same constraint.
  const GrammarSpec& spec = state.xgrammar_spec;
  req->set_grammar_type(static_cast<int32_t>(spec.type));
  req->set_grammar_source(spec.source);
  req->set_grammar_strict(spec.strict);
  if (request.observation_context().has_value()) {
    *req->mutable_observation_context() = *request.observation_context();
  }
  return true;
}

// Copy the retained first token into the handoff envelope. The RPC owns
// its copies of token metadata after the Prefill request is released.
void fill_first_generation_token(Sequence& sequence,
                                 proto::DisaggGenerationsRequest* gen) {
  const auto& first_token = sequence.first_token();
  if (!first_token.has_value()) {
    return;
  }
  auto* token = gen->add_tokens();
  token->set_token_id(first_token->token_id);
  token->set_time_to_first_token_latency_seconds(
      sequence.time_to_first_token_latency_seconds());
  token->set_prefill_text_withheld(sequence.prefill_text_withheld());
  token->set_has_logprob(first_token->token_logprob.has_value());
  if (first_token->token_logprob.has_value()) {
    token->set_logprob(*first_token->token_logprob);
  }
  ADD_VECTOR_TO_PROTO(token->mutable_top_tokens(),
                      first_token->token_top_tokens);
  ADD_VECTOR_TO_PROTO(token->mutable_top_logprobs(),
                      first_token->token_top_logprobs);
}

// Read the delivery counter after Prefill's callback is complete. Transfer
// the value snapshot so Decode never reads the upstream scheduler's state.
void fill_first_generation_observation(const Request& request,
                                       proto::EngineRequestTrace* prefill_trace,
                                       proto::DisaggGenerationsRequest* gen) {
  const std::optional<uint64_t> confirmed_tokens =
      request.confirmed_output_tokens();
  if (confirmed_tokens.has_value()) {
    gen->set_confirmed_upstream_output_tokens(*confirmed_tokens);
  }
  gen->set_upstream_elapsed_seconds(request.end_to_end_latency_seconds());
  request_timing_to_proto(request.state().timing->snapshot(),
                          gen->mutable_phase_timing());
  if (request.observation_context().has_value()) {
    *gen->mutable_observation_context() = *request.observation_context();
  }
  if (prefill_trace != nullptr) {
    gen->mutable_prefill_engine_trace()->Swap(prefill_trace);
  }
}

// Returns true when |a| has lower scheduling priority than |b| (i.e. |a|
// should be dispatched after |b|).  std::priority_queue is a max-heap, so the
// comparator that returns true for "lower priority" places the highest-priority
// request on top.  Ordering mirrors the original
// wait_dequeue_timed(online) / try_dequeue(offline) loop:
//   1. online requests always come before offline ones, and
//   2. within each group the earliest created_time wins.
struct RequestPriorityComparator {
  bool operator()(const RequestPtr& a, const RequestPtr& b) const {
    const bool a_online = !a->offline();
    const bool b_online = !b->offline();
    if (a_online != b_online) {
      return !a_online;
    }
    return a->created_time() > b->created_time();
  }
};

using PendingQueue = std::priority_queue<RequestPtr,
                                         std::vector<RequestPtr>,
                                         RequestPriorityComparator>;

// ConcurrentQueue is not FIFO across the HTTP handling threads. Drain what is
// currently queued so dispatch can restore created_time order.
void drain_dispatch_queue(
    moodycamel::BlockingConcurrentQueue<RequestPtr>& queue,
    PendingQueue* pending,
    bool* exit_requested) {
  RequestPtr incoming;
  while (queue.try_dequeue(incoming)) {
    if (incoming == nullptr) {
      *exit_requested = true;
      return;
    }
    pending->push(std::move(incoming));
  }
}

void send_reservation_release(const std::string& req_id,
                              const std::string& reservation_id,
                              const std::string& address,
                              bool unsafe) {
  constexpr int32_t kMaxAttempts = 3;
  constexpr int32_t kTimeoutMs = 1000;
  constexpr int32_t kBackoffMs = 50;
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.timeout_ms = kTimeoutMs;
  options.connect_timeout_ms = kTimeoutMs;
  options.max_retry = 0;
  if (channel.Init(address.c_str(), nullptr, &options) != 0) {
    LOG(ERROR) << "Decode reservation release failed, request_id=" << req_id
               << ", peer=" << address << ", channel initialization failed; "
               << "reservation may remain allocated";
    return;
  }
  proto::DisaggPDService_Stub stub(&channel);
  proto::ReleaseReservationRequest req;
  req.set_req_id(req_id);
  req.set_reservation_id(reservation_id);
  req.set_unsafe(unsafe);
  for (int32_t attempt = 1; attempt <= kMaxAttempts; ++attempt) {
    brpc::Controller cntl;
    proto::ReleaseReservationResponse resp;
    stub.ReleaseReservation(&cntl, &req, &resp, nullptr);
    if (!cntl.Failed() &&
        (resp.result() == proto::ReleaseReservationResponse::RELEASED ||
         resp.result() == proto::ReleaseReservationResponse::NOT_WAITING)) {
      if (unsafe && !resp.unsafe_leased()) {
        LOG(ERROR) << "Decode did not lease an unsafe reservation, "
                   << "request_id=" << req_id << ", peer=" << address
                   << ", result=" << resp.result()
                   << "; blocks may be reused while the transfer is still "
                      "writing";
      } else {
        LOG(INFO) << "Decode reservation release, request_id=" << req_id
                  << ", peer=" << address << ", result=" << resp.result()
                  << ", unsafe=" << unsafe
                  << ", unsafe_leased=" << resp.unsafe_leased()
                  << ", attempt=" << attempt;
      }
      return;
    }
    LOG(WARNING) << "Decode reservation release retry, request_id=" << req_id
                 << ", peer=" << address << ", unsafe=" << unsafe
                 << ", attempt=" << attempt << ", result=" << resp.result()
                 << ", rpc_error=" << cntl.ErrorText();
    if (attempt < kMaxAttempts) {
      absl::SleepFor(absl::Milliseconds(kBackoffMs));
    }
  }
  // An undelivered release never runs Decode's release path, so the blocks
  // are not reset or reused; the waiting reservation stays allocated until
  // unlink reclaims it. That is a capacity leak, not a use-after-free.
  LOG(ERROR) << "Decode reservation release exhausted retries, request_id="
             << req_id << ", peer=" << address << ", unsafe=" << unsafe
             << "; Decode keeps the reservation until unlink";
}

}  // namespace

bool is_permanent_rejection(int32_t status_code) {
  return status_code == kDecodeAddNewPromptTooLongStatusCode ||
         status_code == kDecodeConstraintRejectedStatusCode;
}

bool exceeds_decode_capacity(size_t num_prompt_tokens,
                             size_t block_size,
                             size_t num_blocks) {
  if (block_size == 0) {
    return true;
  }
  const size_t needed_blocks = util::ceil_div(num_prompt_tokens, block_size);
  const size_t usable_blocks = num_blocks == 0 ? 0 : num_blocks - 1;
  return needed_blocks > usable_blocks;
}

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response) {
  return std::all_of(
      response.groups().begin(),
      response.groups().end(),
      [](const proto::KVTransferGroup& group) {
        const std::optional<BlockType> block_type =
            block_type_from_cache_group_id(group.group_id());
        return block_type.has_value() &&
               (block_type.value() == BlockType::KV ||
                !is_kv_split_cache_block_type(block_type.value()));
      });
}

KvSplitDispatchPlan resolve_kv_split_plan(
    int32_t src_kv_split_size,
    int32_t src_cp_index_write_mode,
    const InstanceInfo& remote_info,
    const proto::DisaggResponse* response) {
  KvSplitDispatchPlan resolved;
  resolved.plan = plan_kv_split_widths(src_kv_split_size,
                                       remote_info.kv_split_size,
                                       src_cp_index_write_mode,
                                       remote_info.cp_index_write_mode,
                                       &resolved.reason);
  // Only a RANK_LOCAL plan licenses the 1:1 mapping, and only once the
  // destination's allocation response proves every KV-split group keeps this
  // rank's blocks (has_rank_preserving_kv_groups); anything else stays
  // strided so filter_kv_split_infos remaps each rank's own slice.
  resolved.rank_local_mapping = resolved.plan == KvSplitWidthPlan::RANK_LOCAL &&
                                response != nullptr &&
                                has_rank_preserving_kv_groups(*response);
  return resolved;
}

DisaggPDScheduler::DisaggPDScheduler(Engine* engine, const Options& options)
    : DisaggPDScheduler(engine, options, /*start_services=*/true) {}

DisaggPDScheduler::DisaggPDScheduler(Engine* engine,
                                     const Options& options,
                                     bool start_services)
    : ContinuousScheduler(engine, options), server_name_("DisaggPDServer") {
  if (!options_.instance_role().has_value()) {
    LOG(FATAL) << "Instance type is not set in disagg pd mode.";
  }
  const bool reserve_decode = options_.instance_role() == InstanceRole::DECODE;
  const ::xllm::SchedulerConfig& scheduler_config =
      ::xllm::SchedulerConfig::get_instance();
  decode_admission_ = std::make_unique<DecodeAdmission>(
      engine_->block_manager_pool(),
      DecodeAdmission::Options{
          .dp_size = options_.dp_size(),
          .reserved_tokens_per_request =
              reserve_decode
                  ? scheduler_config.decode_reserved_tokens_per_request()
                  : 0,
          .num_speculative_tokens = options_.num_speculative_tokens(),
          .max_kv_cache_utilization =
              scheduler_config.prefill_scheduling_memory_usage_threshold()});

  if (start_services) {
    // Start dispatch thread for prefill instance
    dispatch_thread_ = std::make_unique<std::thread>(
        &DisaggPDScheduler::dispatch_requests, this);

    // Start RPC server thread
    server_name_.append(std::to_string(options.server_idx()));
    rpc_server_thread_ = std::make_unique<std::thread>(
        &DisaggPDScheduler::start_rpc_server, this);
    initialize_rpc_server(server_name_);
    register_instance_info(server_name_, engine);

    // Profile ttft & topt and update instance info (for mix instances)
    if (!options_.disable_ttft_profiling() &&
        options_.instance_role().value() == InstanceRole::MIX) {
      profile_ttft();
      profile_tpot();
    }
  }
}

DisaggPDScheduler::~DisaggPDScheduler() {
  // start_rpc_server() waits in Server::Join; stop it before joining its
  // thread.
  auto* rpc_server = ServerRegistry::get_instance().get_server(server_name_);
  if (rpc_server != nullptr) {
    rpc_server->stop();
  }

  if (dispatch_thread_ && dispatch_thread_->joinable()) {
    prefill_request_queue_.enqueue(nullptr);
  }

  if (rpc_server_thread_ && rpc_server_thread_->joinable()) {
    rpc_server_thread_->join();
  }

  if (dispatch_thread_ && dispatch_thread_->joinable()) {
    dispatch_thread_->join();
  }

  clear_embedding_admission();

  // Keep the registry-owned server alive until its borrowed thread pointer
  // ends.
  if (rpc_server != nullptr) {
    ServerRegistry::get_instance().unregister_server(server_name_);
  }
}

void DisaggPDScheduler::initialize_rpc_server(const std::string& server_name) {
  // wait rpc server initialized
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  while (!rpc_server || !rpc_server->has_initialized()) {
    absl::SleepFor(absl::Milliseconds(100));
    rpc_server = ServerRegistry::get_instance().get_server(server_name);
  }
  // connect to master service
  xservice_client_ = XServiceClient::get_instance();
  if (!xservice_client_->initialize_done()) {
    LOG(FATAL) << "XServiceClient not init.";
    return;
  }
  xservice_client_->set_scheduler(this);
}

void DisaggPDScheduler::register_instance_info(const std::string& server_name,
                                               Engine* engine) {
  // register instance info
  instance_info_.name = xservice_client_->get_instance_name();
  auto rpc_server = ServerRegistry::get_instance().get_server(server_name);
  instance_info_.rpc_address = rpc_server->listen_address();
  instance_info_.type = options_.instance_role().value().to_string();
  LOG(INFO) << "Instance info: instance name = " << instance_info_.name
            << ", instance rpc_address = " << instance_info_.rpc_address
            << ", instance type = " << instance_info_.type;

  engine->get_cache_info(
      instance_info_.cluster_ids, instance_info_.addrs, instance_info_.ports);
  instance_info_.dp_size = options_.dp_size();
  instance_info_.kv_split_size =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
  // The declared CP index write mode is the other half of the admission
  // input: a source in the sharded mode cannot serve an equal-width
  // kv_split_size > 1 decode (plan_kv_split_widths refuses the pair), so an
  // operator links kv_split instances only after checking this against the
  // peer's declaration.
  instance_info_.cp_index_write_mode = declared_cp_index_write_mode();
  // The declared width and write mode are the peer's only inputs to the PUSH
  // mapping plan, so print both at startup on both roles: this line is what
  // an operator checks against the other side before a kv_split_size > 1
  // decode is rolled out.
  LOG(INFO) << "Instance declares kv_split_size = "
            << instance_info_.kv_split_size
            << ", cp_index_write_mode = " << instance_info_.cp_index_write_mode
            << " ("
            << cp_index_write_mode_label(instance_info_.cp_index_write_mode)
            << "), dp_size = " << instance_info_.dp_size;
}

void DisaggPDScheduler::profile_ttft() {
  LOG(INFO) << "Start profiling TTFT.";
  // get the maximum prefill token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  // warm up
  profile_manager_->run_request(max_context_len, 0);

  // get TTFT starting from max_context_len
  for (int32_t token_length = max_context_len; token_length > 1;
       token_length *= 0.9) {
    double latency = profile_manager_->run_request(token_length, 0);
    instance_info_.ttft_profiling_data.emplace_back(
        std::make_pair(token_length, latency));
  }
}

void DisaggPDScheduler::profile_tpot() {
  LOG(INFO) << "Start profiling TPOT.";
  // get the maximum token length
  auto& model_args = engine_->model_args();
  int32_t max_context_len = model_args.max_position_embeddings();
  if (!options_.enable_chunked_prefill()) {
    max_context_len =
        std::min(max_context_len, options_.max_tokens_per_batch());
  }

  int32_t num_blocks = kv_cache_manager_->num_blocks();
  int32_t block_size = kv_cache_manager_->block_size();
  int32_t max_seqs_per_batch = options_.max_seqs_per_batch();
  int32_t request_blocks = max_context_len / block_size + 1;
  int32_t max_batch_size = num_blocks / request_blocks;

  // warm up
  profile_manager_->run_request(
      max_context_len, max_context_len - 1, max_batch_size);

  // get TPOT starting from max_context_len, dividing the token length by 2 in
  // each loop iteration. Skip small token lengths to speed up profiling.
  for (int32_t token_length = max_context_len; token_length > 64;
       token_length >>= 1) {
    max_batch_size = num_blocks / (token_length / block_size + 1);
    int32_t current_max_batch_size = max_batch_size > max_seqs_per_batch
                                         ? max_seqs_per_batch
                                         : max_batch_size;
    for (int32_t batch_size = current_max_batch_size; batch_size > 0;
         batch_size *= 0.9) {
      double latency = profile_manager_->profile_decode_step_time(
          token_length, batch_size, /*min_context_len=*/64, max_context_len);
      instance_info_.tpot_profiling_data.emplace_back(
          token_length, batch_size, latency);
    }
  }
}

void DisaggPDScheduler::cache_prefill_blocks(Request* request) {
  CHECK(request != nullptr);
  for (auto& sequence : request->sequences()) {
    if (sequence->if_cache_block_for_prefill()) {
      kv_cache_manager_->cache(sequence.get());
    }
  }
}

// TODO: maybe we should consider update info case even if info already exists
// in local.
bool DisaggPDScheduler::check_remote_instance_info(
    const std::string& instance_name) {
  if (remote_instances_info_.find(instance_name) !=
      remote_instances_info_.end()) {
    return true;
  }

  InstanceInfo instance_info =
      xservice_client_->get_instance_info(instance_name);
  if (instance_info.name.empty()) {
    LOG(ERROR)
        << "Failed to get instance info from master server, instance name: "
        << instance_name;
    return false;
  }

  remote_instances_info_[instance_name] = instance_info;
  return true;
}

proto::DisaggPDService_Stub* DisaggPDScheduler::create_rpc_channel(
    const std::string& instance_name) {
  std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
  auto it = instance_channel_map_.find(instance_name);
  if (it == instance_channel_map_.end()) {
    LOG(INFO) << "Create rpc channel to instance: " << instance_name;
    // check prefill instance info
    if (!check_remote_instance_info(instance_name)) {
      LOG(ERROR) << "Check remote instance info failed, instance name: "
                 << instance_name;
      return nullptr;
    }
    // create channel to prefill instance
    brpc::Channel* channel = new brpc::Channel();
    brpc::ChannelOptions options;
    options.timeout_ms =
        ::xllm::ServiceConfig::get_instance().rpc_channel_timeout_ms();
    options.max_retry = 3;
    std::string load_balancer = "";
    if (channel->Init(remote_instances_info_[instance_name].rpc_address.c_str(),
                      load_balancer.c_str(),
                      &options) != 0) {
      LOG(ERROR) << "Fail to initialize channel for "
                 << remote_instances_info_[instance_name].rpc_address;
      remote_instances_info_.erase(instance_name);
      delete channel;
      return nullptr;
    }

    proto::DisaggPDService_Stub* stub =
        new proto::DisaggPDService_Stub(channel);
    instance_channel_map_[instance_name] = stub;
    return stub;
  }

  return it->second;
}

void DisaggPDScheduler::start_rpc_server() {
  std::unique_ptr<DisaggPDService> service =
      std::make_unique<DisaggPDService>(this, engine_);
  auto rpc_server =
      ServerRegistry::get_instance().register_server(server_name_);
  if (!rpc_server->start(std::move(service))) {
    LOG(ERROR) << "Failed to start brpc disagg pd server on port "
               << ::xllm::DisaggPDConfig::get_instance().disagg_pd_port();
    return;
  }
}

void DisaggPDScheduler::step(const absl::Duration& timeout) {
  release_expired_kv_unsafe_leases();
  ContinuousScheduler::step(timeout);
  // Send first generation token to decode instance.
  // Always check (not gated on last_step_prefill_) because chunked prefill
  // mode does not set that flag and a chunked prefill may complete at any step.
  // prefill_send_first_generation() internally checks
  // num_generated_tokens() == 1 so spurious calls are harmless.
  if (options_.instance_role() != InstanceRole::DECODE) {
    prefill_send_first_generation();
  }
}

bool DisaggPDScheduler::overlaps_decode_admission(
    const Request& request) const {
  const auto& state = request.state();
  return !batch_mode_.enable_chunked_prefill &&
         options_.instance_role() == InstanceRole::PREFILL &&
         has_remote_embeddings(state.embedding_receive) &&
         !state.decode_address.empty();
}

bool DisaggPDScheduler::admit_decode_grant(std::shared_ptr<Request> request) {
  if (overlaps_decode_admission(*request)) {
    // Retain the grant while E input or ingress space is pending.
    queue_embedding_admission(std::move(request));
    return true;
  }
  return submit_reserved_prefill(request);
}

bool DisaggPDScheduler::enqueue_input_ready_request(
    std::shared_ptr<Request> request) {
  if (overlaps_decode_admission(*request)) {
    CHECK(!request->state().decode_rpc_address.empty());
    return request_queue_.write(request);
  }
  enqueue_ready_request(std::move(request));
  return true;
}

void DisaggPDScheduler::enqueue_ready_request(
    std::shared_ptr<Request> request) {
  request->state().pd_dispatch_queued_at = RequestTiming::Clock::now();
  dispatch_waiting_requests_.fetch_add(1, std::memory_order_relaxed);
  if (request->offline()) {
    prefill_request_queue_offline_.enqueue(std::move(request));
    return;
  }
  prefill_request_queue_.enqueue(std::move(request));
}

void DisaggPDScheduler::append_request_queue_metrics(
    std::vector<std::pair<std::string, size_t>>& queues) {
  queues.emplace_back(
      scheduler_queue_metric::kPdDispatch,
      dispatch_waiting_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(
      scheduler_queue_metric::kPdDispatchActive,
      dispatch_active_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(scheduler_queue_metric::kPdKvPrepare,
                      kv_preparing_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(
      scheduler_queue_metric::kPdReservation,
      reservation_waiting_requests_.load(std::memory_order_relaxed));
  queues.emplace_back(scheduler_queue_metric::kPdKvLease,
                      kv_unsafe_lease_holders_.load(std::memory_order_relaxed));
}

bool DisaggPDScheduler::discard_cancelled_dispatch_request(
    const std::shared_ptr<Request>& request) {
  if (has_remote_embeddings(request->state().embedding_receive) &&
      retire_terminal_input_request(request)) {
    kv_cache_manager_->deallocate(request.get());
    return true;
  }
  request->update_connection_status();
  if (!request->cancelled()) {
    return false;
  }
  release_failed_request(request);
  kv_cache_manager_->deallocate(request.get());
  response_processor_->process_failed_request(
      request, {StatusCode::CANCELLED, "Request cancelled before PD dispatch"});
  return true;
}

bool DisaggPDScheduler::submit_reserved_prefill(
    const std::shared_ptr<Request>& request) {
  if (request_queue_.write(request)) {
    return true;
  }
  LOG(ERROR) << "Prefill queue full after Decode reservation, request_id="
             << request->request_id()
             << ", reservation_id=" << request->state().pd_reservation_id
             << ", peer=" << request->state().decode_rpc_address;
  release_failed_request(request);
  kv_cache_manager_->deallocate(request.get());
  response_processor_->process_failed_request(
      request,
      {StatusCode::RESOURCE_EXHAUSTED,
       "Prefill scheduler queue is full",
       FailureReason::TEMPORARY_OVERLOAD});
  return false;
}

// prefill send new request to remote instance
void DisaggPDScheduler::dispatch_requests() {
  PendingQueue pending;
  while (true) {
    bool exit_requested = false;
    drain_dispatch_queue(prefill_request_queue_, &pending, &exit_requested);
    if (exit_requested) {
      break;
    }

    if (pending.empty()) {
      const auto timeout = std::chrono::milliseconds(100);
      // Wait for online request until timeout.
      // If timeout, try to get offline request once. If no offline request,
      // continue to wait for online request. This can avoid offline request
      // blocking online request for too long time.
      std::shared_ptr<Request> incoming;
      if (!prefill_request_queue_.wait_dequeue_timed(incoming, timeout)) {
        if (!prefill_request_queue_offline_.try_dequeue(incoming)) {
          continue;
        }
      }
      if (incoming == nullptr) {
        break;
      }
      pending.push(std::move(incoming));
      drain_dispatch_queue(prefill_request_queue_, &pending, &exit_requested);
      if (exit_requested) {
        break;
      }
    }

    std::shared_ptr<Request> request = pending.top();
    pending.pop();
    dispatch_active_requests_.fetch_add(1, std::memory_order_relaxed);
    dispatch_waiting_requests_.fetch_sub(1, std::memory_order_relaxed);
    ScopeGuard dispatch_guard([this] {
      dispatch_active_requests_.fetch_sub(1, std::memory_order_relaxed);
    });
    PdHandoffAttempt attempt("prefill_allocation", *request);
    observe_pd_elapsed("prefill_dispatch_queue",
                       request->state().pd_dispatch_queued_at);
    if (discard_cancelled_dispatch_request(request)) {
      attempt.finish("cancelled", "cancelled");
      continue;
    }

    std::string selected_instance = request->state().decode_address;
    if (selected_instance.empty()) {
      attempt.finish("rejected", "missing_decode_address");
      response_processor_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "No decode address provided to the prefill instance"});
      continue;
    }

    // Stamp the reservation attempt before the RPC: unlink may arrive while
    // AddNewRequests is in flight, even if the name is later linked again.
    {
      std::lock_guard<std::mutex> lock(decode_availability_mutex_);
      request->state().decode_link_epoch =
          decode_link_epochs_[selected_instance];
    }

    std::vector<std::shared_ptr<Request>> requests;
    requests.emplace_back(request);

    const InstanceInfo remote_info =
        xservice_client_->get_instance_info(selected_instance);
    // Cleanup still needs this address if allocation times out before connect.
    if (remote_info.name.empty() || remote_info.rpc_address.empty()) {
      attempt.finish("failed", "peer_lookup");
      response_processor_->process_failed_request(
          request,
          {StatusCode::UNAVAILABLE,
           "failed to fetch remote decode instance info"});
      continue;
    }
    remote_instances_info_[selected_instance] = remote_info;

    const PdTopoResult topo_result = check_pd_topo(
        instance_info_, remote_info, options_.kv_cache_transfer_mode());
    const bool allow_pd_topo = topo_result.status == PdTopoStatus::ALLOW_HOMO ||
                               topo_result.status == PdTopoStatus::ALLOW_HETERO;
    if (!allow_pd_topo) {
      attempt.finish("rejected", "topology");
      if (topo_result.status == PdTopoStatus::INVALID_REMOTE) {
        remote_instances_info_.erase(selected_instance);
      }
      response_processor_->process_failed_request(
          request,
          {StatusCode::INVALID_ARGUMENT,
           "decode instance " + selected_instance +
               " is incompatible: " + topo_result.reason});
      continue;
    }
    // The destination's DECLARED KV split width is what decides which block
    // mapping a push may use. Deriving it from the response's group types
    // instead made the gate width-blind: it was true for a destination that
    // declares kv_split_size = 1 -- the settled decode width -- and then every
    // source shard addressed the same destination blocks. Refuse before the
    // decode reservation and the AddNewRequests RPC when the pair is not
    // expressible as a mapping. resolve_kv_split_plan is the shared
    // validation compose the same decision.
    // The admission sequence (registry snapshot -> fail closed -> width
    // plan -> reject) lives in admit_kv_split_request; the record this
    // dispatch just seeded the registry with is the one the helper reads
    // back under the lock. remote_info stays in hand for the topology
    // checks above and the response-side re-resolve below.
    if (!admit_kv_split_request(request,
                                selected_instance,
                                /*release_prefill_blocks=*/false)
             .has_value()) {
      attempt.finish("rejected", "kv_layout");
      continue;
    }
    if (topo_result.status == PdTopoStatus::ALLOW_HETERO && VLOG_IS_ON(1)) {
      const PdTopo local_topo = get_pd_topo(instance_info_);
      const PdTopo remote_topo = get_pd_topo(remote_info);
      VLOG(1) << "Allow hetero pd topo guard: local dp/tp="
              << local_topo.dp_size << "/" << local_topo.tp_size
              << ", remote dp/tp=" << remote_topo.dp_size << "/"
              << remote_topo.tp_size;
    }
    proto::DisaggPDService_Stub* stub = create_rpc_channel(selected_instance);
    if (stub == nullptr) {
      attempt.finish("failed", "channel");
      response_processor_->process_failed_request(
          request, {StatusCode::UNKNOWN, "Fail to create rpc channel"});
      continue;
    }

    if (request->state().pd_reservation_id.empty()) {
      request->state().pd_reservation_id = ShortUUID().random();
    }

    // NOTE: TODO: maybe we need to support batch disatch
    // later, this maybe decrease the communication cost.
    // currently we only support one request per dispatch.

    // TODO: try to get a batch request.

    {
      std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
      for (auto& req : requests) {
        req_to_channel_map_[req->request_id()] = stub;
      }
    }

    // TODO: send the request to the selected D instance
    // Send 'DisaggRequests' and recv 'DisaggResponses'
    Timer decode_allocation_timer;
    const auto allocation_prepare_started = RequestTiming::Clock::now();
    xllm::proto::DisaggRequests reqs;
    xllm::proto::DisaggResponses resps;
    // prefill name (ID)
    reqs.set_prefill_name(xservice_client_->get_instance_name());
    // Covers this one AddNewRequests RPC as a whole; see
    // RpcObservationContext in observability.proto.
    reqs.mutable_rpc_context()->set_schema_version(1);
    reqs.mutable_reqs()->Reserve(requests.size());
    // currently we only support one request once.
    bool valid_requests = true;
    for (size_t i = 0; i < requests.size(); ++i) {
      if (!fill_decode_allocation_request(*requests[i], reqs.add_reqs())) {
        const Status status(StatusCode::INVALID_ARGUMENT,
                            "Invalid VLM PD metadata");
        response_processor_->process_failed_request(requests[i], status);
        valid_requests = false;
        break;
      }
    }
    if (!valid_requests) {
      attempt.finish("rejected", "request_metadata");
      std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
      for (const auto& failed : requests) {
        req_to_channel_map_.erase(failed->request_id());
      }
      continue;
    }
    reqs.mutable_cluster_infos()->mutable_cluster_ids()->Add(
        instance_info_.cluster_ids.begin(), instance_info_.cluster_ids.end());
    reqs.mutable_cluster_infos()->mutable_addrs()->Add(
        instance_info_.addrs.begin(), instance_info_.addrs.end());
    reqs.mutable_cluster_infos()->mutable_ports()->Add(
        instance_info_.ports.begin(), instance_info_.ports.end());
    reqs.mutable_cluster_infos()->set_dp_size(options_.dp_size());
    observe_pd_elapsed("prefill_allocation_prepare",
                       allocation_prepare_started);
    const double allocation_prepare_seconds =
        decode_allocation_timer.elapsed_seconds();

    // TODO: sync rpc here currently
    brpc::Controller cntl;
    Timer allocation_rpc_timer;
    reqs.mutable_rpc_context()->set_rpc_attempt_id(
        attempt.new_rpc_attempt_id());
    const auto allocation_rpc_started = RequestTiming::Clock::now();
    stub->AddNewRequests(&cntl, &reqs, &resps, nullptr);
    observe_pd_elapsed("prefill_allocation_rpc", allocation_rpc_started);
    const double allocation_rpc_seconds =
        allocation_rpc_timer.elapsed_seconds();
    const auto failure =
        decode_allocation_failure(cntl, requests.size(), resps.resps_size());
    if (failure.has_value()) {
      attempt.finish("failed", failure->reason);
      LOG(ERROR) << "Failed to add new requests to decode instance : "
                 << selected_instance << ", error text : " << cntl.ErrorText()
                 << ", expected_responses=" << requests.size()
                 << ", received_responses=" << resps.resps_size();
      const std::string allocation_peer =
          cntl.remote_side().port == 0
              ? remote_info.rpc_address
              : butil::endpoint2str(cntl.remote_side()).c_str();
      for (auto& request : requests) {
        // The RPC may have allocated Decode blocks before its reply was lost.
        request->state().decode_rpc_address = allocation_peer;
        release_failed_request(request);
        response_processor_->process_failed_request(request, failure->status);
      }
      continue;
    }

    // check reqs which can not dispatch to D instance,
    // and push back to prefill_request_queue_
    // insert instance name to linked_instance_
    {
      std::lock_guard<std::mutex> lock(linked_instances_mutex_);
      linked_instance_.emplace(selected_instance);
    }
    for (size_t i = 0; i < requests.size(); ++i) {
      if (resps.resps()[i].status_code() != 200) {
        if (discard_cancelled_dispatch_request(requests[i])) {
          attempt.finish("cancelled", "cancelled");
          continue;
        }
        if (resps.resps()[i].status_code() ==
            kDecodeConstraintRejectedStatusCode) {
          attempt.finish("rejected", "constraint");
          reject_unreconcilable_kv_split(
              requests[i],
              selected_instance,
              "cannot restore the forwarded structured-output constraint",
              /*release_prefill_blocks=*/true);
          continue;
        }
        if (is_permanent_rejection(resps.resps()[i].status_code())) {
          attempt.finish("rejected", "prompt_capacity");
          LOG(ERROR) << "Decode rejected an oversized prompt, request_id="
                     << requests[i]->request_id() << ", prompt_tokens="
                     << requests[i]->state().prompt_tokens.size()
                     << ", selected_instance=" << selected_instance;
          do_permanent_rejection(requests[i]);
          continue;
        }
        // Keep created_time order: retry from the local pending queue instead
        // of the MPMC queue, which is not FIFO across HTTP threads.
        attempt.finish("retry",
                       resps.resps()[i].status_code() == 404 ? "decode_capacity"
                                                             : "decode_error",
                       /*log_level=*/2);
        requests[i]->state().pd_dispatch_queued_at =
            RequestTiming::Clock::now();
        dispatch_waiting_requests_.fetch_add(1, std::memory_order_relaxed);
        pending.push(requests[i]);

      } else {
        const auto& resp = resps.resps()[i];
        for (auto& sequence : requests[i]->sequences()) {
          TransferKVInfo info;
          info.request_id = requests[i]->request_id();
          info.reservation_id = requests[i]->state().pd_reservation_id;
          // Re-resolve with the allocation response now at hand: the plan is
          // unchanged (same declared widths and write mode) while the
          // response's group layout decides whether the rank-local mapping
          // claim is appropriate for this destination.
          const KvSplitDispatchPlan resolved =
              resolve_kv_split_plan(instance_info_.kv_split_size,
                                    instance_info_.cp_index_write_mode,
                                    remote_info,
                                    &resp);
          info.rank_local_mapping = resolved.rank_local_mapping;
          info.mappings.reserve(resp.groups_size());
          for (const proto::KVTransferGroup& proto_group : resp.groups()) {
            KVTransferMapping mapping;
            mapping.group_id = proto_group.group_id();
            mapping.remote_ids.assign(proto_group.ids().begin(),
                                      proto_group.ids().end());
            mapping.remote_shared_num = proto_group.remote_shared_num();
            info.mappings.emplace_back(std::move(mapping));
          }
          info.dp_rank = resps.resps()[i].dp_rank();
          // The same record the gate above resolved against: the unlocked
          // operator[] read here could observe a mid-flight registration
          // (and inserts a default width-1 record for a missing key) while
          // the gate used the scoped snapshot -- keep one source of truth.
          info.remote_instance_info = remote_info;

          sequence->kv_state().set_transfer_kv_info(std::move(info));

          // Compress the per-group transfer cursors to the D-side shared
          // count so this rank starts pushing at the first block D needs.
          advance_transfer_cursor_to_shared_prefix(
              sequence.get(),
              static_cast<uint32_t>(instance_info_.kv_split_size));
        }

        // Retain the peer that actually accepted this RPC, even if discovery
        // changes before the asynchronous release task runs.
        requests[i]->state().decode_rpc_address =
            butil::endpoint2str(cntl.remote_side()).c_str();
        if (discard_cancelled_dispatch_request(requests[i])) {
          attempt.finish("cancelled", "cancelled");
          continue;
        }
        const auto enqueue_started = RequestTiming::Clock::now();
        const bool queued = admit_decode_grant(requests[i]);
        observe_pd_elapsed("prefill_enqueue", enqueue_started);
        attempt.finish(queued ? "succeeded" : "failed",
                       queued ? "none" : "prefill_queue_full",
                       /*log_level=*/queued ? 2 : 1);
      }
    }
    VLOG(20) << "Prefill Decode allocation request_id="
             << requests.front()->request_id()
             << ", request_count=" << requests.size()
             << ", prepare_ms=" << allocation_prepare_seconds * 1000.0
             << ", rpc_ms=" << allocation_rpc_seconds * 1000.0 << ", total_ms="
             << decode_allocation_timer.elapsed_seconds() * 1000.0;
  }
}

void DisaggPDScheduler::prefill_send_first_generation() {
  if (running_sequences_.size() == 0) {
    return;
  }

  std::vector<PrefillHandoff> requests;
  std::vector<std::shared_ptr<Request>> non_stream_requests;
  requests.reserve(running_requests_.size());
  non_stream_requests.reserve(running_requests_.size());
  for (size_t i = 0; i < running_requests_.size(); ++i) {
    auto request = running_requests_[i];
    // Check if the request is a recently completed prefill request
    if (request->sequences()[0]->num_generated_tokens() == 1) {
      dp_request_load_.remove(request);
      if (!options_.disable_log_stats()) {
        request->log_prefill_statistic(request->elapsed_seconds());
      }
      // EOS or max_tokens=1 can finish generation on Prefill. Deliver a
      // terminal response instead of a handoff-only response: the service
      // discards non-stream Prefill responses while waiting for Decode.
      if (request->finished()) {
        running_requests_[i] = nullptr;
        release_failed_request(request);
        response_processor_->process_completed_request(request);
        cache_prefill_blocks(request.get());
        kv_cache_manager_->deallocate(request.get());
        continue;
      }
      // Reclaim has published the Prefill step before this scheduler hands the
      // request to the worker. Pass a value snapshot, never the live step ring.
      auto trace = request->snapshot_engine_trace(InstanceRole::PREFILL);
      requests.emplace_back(PrefillHandoff{
          request,
          trace.has_value()
              ? std::make_unique<proto::EngineRequestTrace>(std::move(*trace))
              : nullptr});
      if (!request->state().stream) {
        non_stream_requests.emplace_back(request);
      }
      running_requests_[i] = nullptr;
    }
  }
  // call non_stream_request's callback in P instance when its prefill ends
  if (!non_stream_requests.empty()) {
    response_processor_->process_completed_requests(non_stream_requests,
                                                    /*terminal=*/false);
  }

  // No prefill request needs to be transferred to decode.
  if (requests.size() == 0) {
    return;
  }

  prefill_threadpool_.schedule([this,
                                requests = std::move(requests)]() mutable {
    // send request first token to remote instance
    // TODO: here we only support one sequence for now.
    auto fail_request = [this](const std::shared_ptr<Request>& request,
                               Status status) {
      response_processor_->process_failed_request(request, status);
      {
        std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
        req_to_channel_map_.erase(request->request_id());
      }
      response_processor_->wait_completion();
      kv_cache_manager_->deallocate(request.get());
    };
    // Release the Decode reservation when handoff preparation or the
    // FirstGeneration RPC fails. The non-stream Prefill response is only a
    // phase output (finished=false), so failure must send a terminal error.
    auto fail_handoff_request = [this, &fail_request](
                                    const std::shared_ptr<Request>& request,
                                    Status status) {
      release_failed_request(request);
      if (request->state().stream) {
        fail_request(request, status);
        return;
      }
      response_processor_->process_failed_request(request, status);
      response_processor_->wait_completion();
      kv_cache_manager_->deallocate(request.get());
    };
    for (auto& [request, prefill_trace] : requests) {
      PdHandoffAttempt attempt("prefill_first_generation", *request);
      const auto prepare_started = RequestTiming::Clock::now();
      Timer first_generation_timer;
      // TODO: support batch request later
      proto::DisaggGenerationsRequests gens;
      auto gen = gens.mutable_multi_gens()->Add();
      gen->set_req_id(request->request_id());
      gen->set_mrope_position_delta(
          request->sequences()[0]->get_mrope_position_delta());
      gen->set_x_request_id(request->x_request_id());
      gen->set_x_request_time(request->x_request_time());
      const size_t num_cached_tokens = request->num_prefix_cache_tokens();
      if (num_cached_tokens >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        LOG(WARNING) << "Invalid num_cached_tokens on prefill, request_id: "
                     << request->request_id()
                     << ", num_cached_tokens: " << num_cached_tokens
                     << ". Falling back to 0.";
        gen->set_num_cached_tokens(0);
      } else {
        gen->set_num_cached_tokens(static_cast<int32_t>(num_cached_tokens));
      }
      fill_first_generation_token(*request->sequences().front(), gen);
      gen->set_kv_cache_transfer_mode(options_.kv_cache_transfer_mode());
      // PUSH is completed before FirstGeneration. Only native PULL needs
      // source cache metadata in this request.
      if (options_.kv_cache_transfer_mode() == "PULL") {
        ADD_VECTOR_TO_PROTO(gen->mutable_cluster_ids(),
                            instance_info_.cluster_ids);
        ADD_VECTOR_TO_PROTO(gen->mutable_addrs(), instance_info_.addrs);
        Sequence* sequence = request->sequences()[0].get();
        for (const auto& [block_type, blocks] : sequence->kv_state().blocks()) {
          if (blocks.empty() || !is_kv_split_cache_block_type(block_type)) {
            continue;
          }
          proto::KVTransferGroup* group = gen->add_source_groups();
          group->set_group_id(cache_group_id(block_type));
          group->mutable_ids()->Reserve(blocks.size());
          for (const Block& block : blocks) {
            if (block.is_valid()) {
              group->add_ids(static_cast<uint64_t>(block.id()));
            } else {
              CHECK(block_type == BlockType::SWA)
                  << "Prefill PULL source contains an invalid non-SWA block, "
                  << "group_id=" << cache_group_id(block_type);
            }
          }
        }
        if (has_linear_attention_layers(engine_->model_args())) {
          const int32_t linear_state_id =
              sequence->last_block_id(BlockType::LINEAR);
          CHECK_GE(linear_state_id, 0)
              << "Prefill did not allocate a linear-state slot.";
          proto::KVTransferGroup* group = gen->add_source_groups();
          group->set_group_id(cache_group_id(BlockType::LINEAR));
          group->add_ids(static_cast<uint64_t>(linear_state_id));
        }
        gen->set_dp_size(instance_info_.dp_size);
        gen->set_dp_rank(sequence->dp_rank());
      }
      if (options_.num_speculative_tokens() > 0 &&
          SpeculativeConfig::is_eagle_family(
              options_.speculative_algorithm())) {
        torch::Tensor embedding =
            request->sequences()[0]->get_mtp_bootstrap_embedding();
        if (!embedding.defined()) {
          LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: "
                     << request->request_id();
          fail_handoff_request(
              request,
              {StatusCode::UNKNOWN, "Missing MTP bootstrap embedding"});
          continue;
        }
        torch::Tensor embedding_cpu = safe_to(embedding, torch::kCPU);
        if (!util::torch_to_proto(embedding_cpu,
                                  gen->mutable_mtp_bootstrap_embedding())) {
          LOG(ERROR) << "Failed to serialize MTP bootstrap embedding, "
                     << "request_id: " << request->request_id();
          fail_handoff_request(request,
                               {StatusCode::UNKNOWN,
                                "Failed to serialize MTP bootstrap embedding"});
          continue;
        }
        request->sequences()[0]->clear_mtp_bootstrap_embedding();
      }
      const double prepare_seconds = first_generation_timer.elapsed_seconds();

      // send first gens to remote instance
      proto::DisaggPDService_Stub* stub = nullptr;
      {
        std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
        const auto it = req_to_channel_map_.find(request->request_id());
        if (it != req_to_channel_map_.end()) {
          stub = it->second;
        }
      }
      if (stub == nullptr) {
        attempt.finish("failed", "channel");
        fail_handoff_request(
            request,
            {StatusCode::UNAVAILABLE, "Missing Decode handoff channel"});
        continue;
      }

      // Finish the Prefill response before Decode can produce later tokens.
      response_processor_->wait_completion();
      fill_first_generation_observation(*request, prefill_trace.get(), gen);

      // TODO: Async call later
      proto::Status resp;
      brpc::Controller cntl;
      Timer rpc_timer;
      // Covers this one FirstGeneration RPC as a whole; see
      // RpcObservationContext in observability.proto.
      gens.mutable_rpc_context()->set_schema_version(1);
      gens.mutable_rpc_context()->set_rpc_attempt_id(
          attempt.new_rpc_attempt_id());
      const int64_t prepare_us = observe_pd_elapsed(
          "prefill_first_generation_prepare", prepare_started);
      if (gen->has_prefill_engine_trace()) {
        gen->mutable_prefill_engine_trace()
            ->mutable_prefill()
            ->mutable_timing()
            ->set_handoff_prepare_ms(static_cast<double>(prepare_us) / 1000.0);
      }
      const auto rpc_started = RequestTiming::Clock::now();
      stub->FirstGeneration(&cntl, &gens, &resp, nullptr);
      attempt.record_rpc_elapsed(
          observe_pd_elapsed("prefill_first_generation_rpc", rpc_started));
      const double rpc_seconds = rpc_timer.elapsed_seconds();
      VLOG(2) << "Prefill first-generation request_id=" << request->request_id()
              << ", prepare_ms=" << prepare_seconds * 1000.0
              << ", rpc_ms=" << rpc_seconds * 1000.0 << ", total_ms="
              << first_generation_timer.elapsed_seconds() * 1000.0;

      const bool sent_first_generation = !cntl.Failed() && resp.ok();
      if (!sent_first_generation) {
        attempt.finish("failed",
                       cntl.Failed() ? "transport" : "decode_rejected");
        LOG(ERROR) << "Failed to send first generation to decode instance : "
                   << request->state().decode_address
                   << ", error text : " << cntl.ErrorText()
                   << ", response status: " << resp.ok();
        fail_handoff_request(
            request,
            {StatusCode::UNAVAILABLE,
             "Failed to send first generation to decode instance"});
        continue;
      }

      // Use the original ingress clock after Decode acknowledges acceptance.
      // This completes ingress TTFT only; generation stages remain pd_local.
      // Never subtract clocks across hosts.
      request->state().timing->mark_pd_handoff_accepted();
      attempt.finish("succeeded", "none");
      request->record_server_first_token();
      request->end_inflight();

      // The handoff succeeded, so the Decode instance owns the reservation.
      request->state().decode_rpc_address.clear();

      {
        std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
        req_to_channel_map_.erase(request->request_id());
      }
      cache_prefill_blocks(request.get());
      kv_cache_manager_->deallocate(request.get());
    }
  });
}

void DisaggPDScheduler::release_failed_request(
    const std::shared_ptr<Request>& request) {
  // Two terminal paths (batch output and terminal collection) can call this
  // for the same request. Serialize the gate with the channel erase: the first
  // caller takes the address and sends the release; later callers see it empty.
  std::string address;
  bool unsafe = false;
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    req_to_channel_map_.erase(request->request_id());
    unsafe = request->kv_push_unsafe();
    address = std::move(request->state().decode_rpc_address);
    request->state().decode_rpc_address.clear();
  }
  if (address.empty()) {
    if (unsafe) {
      LOG(WARNING) << "Unsafe KV push release skipped: the Decode address was "
                   << "already consumed by another terminal path or the "
                   << "request was never accepted, request_id="
                   << request->request_id();
    }
    return;
  }
  const std::string req_id = request->request_id();
  const std::string reservation_id = request->state().pd_reservation_id;
  if (reservation_id.empty()) {
    LOG(ERROR)
        << "Cannot release Decode reservation without identity, request_id="
        << req_id << ", peer=" << address << ", unsafe=" << unsafe;
    return;
  }

  // This request has been removed from the scheduling queue. LLMEngine::step
  // waits for every worker, whose step_internal waits for all PUSH futures
  // (also in overlap mode). Thus prior chunks cannot still write remote KV,
  // and this failed request cannot enter a later batch or FirstGeneration.
  // Capture values only: neither Request nor the scheduler's cached raw stub
  // is needed by retries. The pool drains these tasks during destruction.
  reservation_release_threadpool_.schedule(
      [req_id, reservation_id, address, unsafe] {
        send_reservation_release(req_id, reservation_id, address, unsafe);
      });
}

bool DisaggPDScheduler::reject_queued_request(
    const std::shared_ptr<Request>& request) {
  // Only the normal Prefill dispatch queue holds a Decode reservation but
  // has not yet entered a forward. Do not release an already scheduled
  // chunk whose source KV may still be in use.
  if (options_.instance_role() == InstanceRole::DECODE ||
      request->cancelled() || request->has_terminal_outcome() ||
      request->state().decode_address.empty() ||
      request->state().pd_reservation_id.empty()) {
    return false;
  }
  const std::string& decode_name = request->state().decode_address;
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    const auto it = decode_link_epochs_.find(decode_name);
    if (!unlinked_instances_.contains(decode_name) &&
        (it == decode_link_epochs_.end() ||
         request->state().decode_link_epoch >= it->second)) {
      return false;
    }
  }
  LOG(WARNING) << "Decode instance unlinked before Prefill scheduling, "
               << "request_id=" << request->request_id()
               << ", decode_instance=" << decode_name;
  release_failed_request(request);
  kv_cache_manager_->deallocate(request.get());
  response_processor_->process_failed_request(
      request,
      {StatusCode::UNAVAILABLE,
       "Decode instance unlinked before Prefill KV transfer"});
  return true;
}

std::shared_ptr<Request> DisaggPDScheduler::take_waiting_request(
    const std::string& req_id) {
  auto it = received_request_map_.find(req_id);
  if (it == received_request_map_.end()) {
    return nullptr;
  }
  auto request = std::move(it->second);
  received_request_map_.erase(it);
  reservation_waiting_requests_.store(received_request_map_.size(),
                                      std::memory_order_relaxed);
  auto inst_it = request_to_instance_map_.find(req_id);
  if (inst_it != request_to_instance_map_.end()) {
    auto reverse_it = instance_to_received_requests_map_.find(inst_it->second);
    if (reverse_it != instance_to_received_requests_map_.end()) {
      reverse_it->second.erase(req_id);
      if (reverse_it->second.empty()) {
        instance_to_received_requests_map_.erase(reverse_it);
      }
    }
    request_to_instance_map_.erase(inst_it);
  }
  return request;
}

void DisaggPDScheduler::prune_cancelled_reservations(absl::Time now) {
  if (now < next_cancellation_prune_) {
    return;
  }
  for (auto it = decode_cancellation_entries_.begin();
       it != decode_cancellation_entries_.end();) {
    if (it->second.request.expired()) {
      it = decode_cancellation_entries_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = cancelled_reservations_.begin();
       it != cancelled_reservations_.end();) {
    if (it->second <= now) {
      it = cancelled_reservations_.erase(it);
    } else {
      ++it;
    }
  }
  next_cancellation_prune_ = now + kCancellationPruneInterval;
}

bool DisaggPDScheduler::is_cancelled_reservation(const Request& request) {
  prune_cancelled_reservations(absl::Now());
  return cancelled_reservations_.contains(
      reservation_key(request.request_id(), request.state().pd_reservation_id));
}

bool DisaggPDScheduler::release_reservation(const std::string& req_id,
                                            const std::string& reservation_id,
                                            bool unsafe,
                                            bool* unsafe_leased) {
  if (unsafe_leased != nullptr) {
    *unsafe_leased = false;
  }
  if (req_id.empty() || reservation_id.empty()) {
    return false;
  }
  std::shared_ptr<Request> request;
  bool leased = false;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    prune_cancelled_reservations(now);
    // Release may arrive before AddNewRequests registers the reservation.
    // Tombstone this attempt even if it is absent or a different attempt is
    // waiting; a late AddNewRequests must not resurrect a released allocation.
    cancelled_reservations_[reservation_key(req_id, reservation_id)] =
        now + kCancellationTombstoneTtl;
    auto it = received_request_map_.find(req_id);
    if (it == received_request_map_.end() ||
        it->second->state().pd_reservation_id != reservation_id) {
      if (unsafe) {
        LOG(WARNING) << "Unsafe release has no matching waiting reservation, "
                     << "request_id=" << req_id
                     << ", reservation_id=" << reservation_id;
      }
      return false;
    }
    request = take_waiting_request(req_id);
    decode_cancellation_entries_.erase(req_id);
    leased = lease_waiting_reservation_if_unsafe_locked(
        req_id, request, now, unsafe);
  }
  // Deallocation stays outside the lock, as in the clean path.
  if (request != nullptr && !leased) {
    request->reset();
    request->end_inflight();
  }
  if (unsafe_leased != nullptr) {
    *unsafe_leased = leased;
  }
  return true;
}

bool DisaggPDScheduler::lease_waiting_reservation_if_unsafe_locked(
    const std::string& req_id,
    const std::shared_ptr<Request>& request,
    absl::Time now,
    bool unsafe) {
  if (request == nullptr || !unsafe) {
    return false;
  }
  // The sender could not prove it stopped writing these buffers. Park the
  // request (and with it every target block) until the lease expires instead
  // of returning the blocks to the pool for immediate reuse.
  const absl::Time lease_deadline =
      now +
      absl::Seconds(
          ::xllm::DisaggPDConfig::get_instance().kv_unsafe_lease_seconds());
  kv_unsafe_leases_.push_back({request, lease_deadline});
  kv_unsafe_lease_holders_.fetch_add(1, std::memory_order_relaxed);
  LOG(WARNING) << "Decode holds KV blocks of an unsafe PUSH transfer, "
               << "request_id=" << req_id
               << ", reservation_id=" << request->state().pd_reservation_id
               << ", release_at=" << lease_deadline;
  return true;
}

void DisaggPDScheduler::release_expired_kv_unsafe_leases() {
  if (kv_unsafe_lease_holders_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  std::vector<std::shared_ptr<Request>> expired;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    const absl::Time now = absl::Now();
    for (auto it = kv_unsafe_leases_.begin(); it != kv_unsafe_leases_.end();) {
      if (it->deadline <= now) {
        expired.emplace_back(std::move(it->request));
        it = kv_unsafe_leases_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (expired.empty()) {
    return;
  }
  kv_unsafe_lease_holders_.fetch_sub(expired.size(), std::memory_order_relaxed);
  for (const auto& request : expired) {
    LOG(INFO) << "KV unsafe-transfer lease expired, returning blocks, "
              << "request_id=" << request->request_id();
    request->reset();
  }
}

proto::CancelRequestResponse::Result DisaggPDScheduler::cancel_request(
    const proto::CancelRequestRequest& cancellation) {
  using Response = proto::CancelRequestResponse;
  if (cancellation.req_id().empty() || cancellation.service_req_id().empty() ||
      cancellation.source_xservice_addr().empty()) {
    return Response::INVALID_ARGUMENT;
  }
  if (options_.instance_role() != InstanceRole::DECODE) {
    return Response::NOT_SUPPORTED;
  }
  std::shared_ptr<Request> request;
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    auto it = decode_cancellation_entries_.find(cancellation.req_id());
    if (it == decode_cancellation_entries_.end()) {
      return Response::NOT_FOUND;
    }
    request = it->second.request.lock();
    if (request == nullptr) {
      decode_cancellation_entries_.erase(it);
      return Response::NOT_FOUND;
    }
    if (request->service_request_id() != cancellation.service_req_id() ||
        request->source_xservice_addr() !=
            cancellation.source_xservice_addr()) {
      return Response::NOT_FOUND;
    }
    if (request->has_terminal_outcome()) {
      return Response::ALREADY_FINISHED;
    }
    if (!it->second.ready) {
      return Response::NOT_READY;
    }
    if (it->second.cancel_requested) {
      return Response::ACCEPTED;
    }
    // Claim the submission before unlocking so concurrent retries share it.
    it->second.cancel_requested = true;
  }
  // Scheduler-side apply_cancel_requests() skips requests finished meanwhile.
  cancel_request_queue_->submit(std::move(request));
  return Response::ACCEPTED;
}

// request is received from prefill
bool DisaggPDScheduler::decode_schedule(
    std::shared_ptr<Request>& request,
    const std::string& prefill_instance_name) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  {
    std::unique_lock<std::mutex> lock(received_request_map_mutex_);
    if (is_cancelled_reservation(*request)) {
      lock.unlock();
      request->reset();
      return false;
    }
    const auto cancellation_it =
        decode_cancellation_entries_.find(request->request_id());
    if (cancellation_it != decode_cancellation_entries_.end() &&
        !cancellation_it->second.request.expired()) {
      LOG(ERROR) << "Decode receive duplicate request_id from prefill: "
                 << request->request_id();
      lock.unlock();
      request->reset();
      return false;
    }
    request->begin_inflight();
    received_request_map_[request->request_id()] = request;
    decode_cancellation_entries_[request->request_id()] = {
        request, /*ready=*/false, /*cancel_requested=*/false};
    instance_to_received_requests_map_[prefill_instance_name].insert(
        request->request_id());
    request_to_instance_map_[request->request_id()] = prefill_instance_name;
    reservation_waiting_requests_.store(received_request_map_.size(),
                                        std::memory_order_relaxed);
  }

  return true;
}

bool DisaggPDScheduler::decode_recv_first_generation(
    const std::string& req_id,
    int64_t token_id,
    bool has_logprob,
    float logprob,
    double time_to_first_token_latency_seconds,
    double upstream_elapsed_seconds,
    std::vector<int64_t> top_tokens,
    std::vector<float> top_logprobs,
    const std::string& kv_cache_transfer_mode,
    std::vector<uint64_t> src_cluster_ids,
    std::vector<std::string> src_addrs,
    std::vector<KVTransferMapping> source_mappings,
    int32_t src_dp_size,
    int32_t src_dp_rank,
    bool prefill_text_withheld,
    torch::Tensor mtp_bootstrap_embedding,
    int32_t num_cached_tokens,
    const proto::RequestPhaseTiming* phase_timing,
    std::optional<int32_t> mrope_position_delta,
    std::optional<uint64_t> confirmed_upstream_output_tokens,
    const proto::EngineRequestTrace* prefill_engine_trace,
    const std::string& rpc_attempt_id,
    const proto::RequestObservationContext* rpc_observation) {
  Timer receive_timer;
  const auto receive_started = RequestTiming::Clock::now();
  const char* result = "failed";
  const char* reason = "missing_reservation";
  // Keep the owner alive until the receive outcome has been logged, even
  // when the scheduler consumes the request before this RPC returns.
  std::shared_ptr<Request> request;
  ScopeGuard receive_observation([&] {
    const int64_t elapsed_us =
        observe_pd_elapsed("decode_first_generation", receive_started);
    const bool process_log = VLOG_IS_ON(1);
    if (process_log || VerboseTraceLogger::get_instance().enabled()) {
      std::ostringstream line;
      line << "event=pd_handoff phase=decode_first_generation result=" << result
           << " reason=" << reason << " request_id=" << encode_log_field(req_id)
           << " rpc_attempt_id=" << encode_log_field(rpc_attempt_id)
           << " transfer_mode=" << encode_log_field(kv_cache_transfer_mode)
           << " elapsed_us=" << elapsed_us << " received_ns="
           << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  receive_started.time_since_epoch())
                  .count();
      if (request) {
        line << " reservation_id="
             << encode_log_field(request->state().pd_reservation_id);
      }
      const auto* context = rpc_observation;
      if (context == nullptr && request && request->observation_context()) {
        context = &*request->observation_context();
      }
      if (context) {
        line << " request_uid="
             << encode_log_field(context->correlation().request_uid());
        if (context->correlation().has_attempt_seq()) {
          line << " attempt_seq=" << context->correlation().attempt_seq();
        }
      }
      const std::string message = line.str();
      LOG_IF(INFO, process_log) << message;
      XLLM_VERBOSE_TRACE() << message;
    }
    record_pd_handoff_result("decode_first_generation", result, reason);
  });
  // Resolve the Decode reservation before preparing or queueing work.
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    request = take_waiting_request(req_id);
  }
  if (!request) {
    LOG(ERROR) << "Failed to find request, request id: " << req_id;
    return false;
  }

  reason = "request_metadata";
  auto& sequences = request->sequences();
  kv_preparing_requests_.fetch_add(1, std::memory_order_relaxed);
  ScopeGuard prepare_guard([this] {
    kv_preparing_requests_.fetch_sub(1, std::memory_order_relaxed);
  });
  bool kv_restored = false;
  ScopeGuard release_unqueued_blocks([&] {
    if (kv_restored) {
      for (const auto& sequence : sequences) {
        if (sequence) {
          kv_cache_manager_->deallocate(sequence.get());
        }
      }
    } else {
      request->reset();
    }
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    decode_cancellation_entries_.erase(req_id);
  });
  if (sequences.empty() || sequences[0] == nullptr) {
    LOG(ERROR) << "Request has no valid sequences, request_id: " << req_id;
    return false;
  }
  Sequence* sequence = sequences.front().get();
  if (request->state().multimodal_metadata_only &&
      !mrope_position_delta.has_value()) {
    LOG(ERROR) << "Missing mRoPE position delta, request_id: " << req_id;
    return false;
  }
  const bool speculative = options_.num_speculative_tokens() > 0;
  if (speculative) {
    if (!sequence->has_block(BlockType::EMBEDDING)) {
      LOG(ERROR) << "Invalid MTP bootstrap slot, request_id: " << req_id;
      return false;
    }
    if (token_id < 0 ||
        token_id > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      LOG(ERROR) << "Invalid MTP bootstrap token, request_id: " << req_id
                 << ", token_id: " << token_id;
      return false;
    }
  }
  const bool needs_bootstrap_hidden =
      speculative &&
      SpeculativeConfig::is_eagle_family(options_.speculative_algorithm());
  if (needs_bootstrap_hidden && !mtp_bootstrap_embedding.defined()) {
    LOG(ERROR) << "Missing MTP bootstrap embedding, request_id: " << req_id;
    return false;
  }

  if (num_cached_tokens < 0 ||
      static_cast<size_t>(num_cached_tokens) > sequence->num_prompt_tokens()) {
    LOG(WARNING) << "Invalid num_cached_tokens from prefill, request_id: "
                 << req_id << ", num_cached_tokens: " << num_cached_tokens
                 << ", num_prompt_tokens: " << sequence->num_prompt_tokens()
                 << ". Falling back to 0.";
    num_cached_tokens = 0;
  }
  const size_t decode_cached_tokens = sequence->num_prefix_cache_tokens();

  const auto receive_token_time = RequestTiming::Clock::now();
  const auto receive_sequence_time = absl::Now();
  double pull_seconds = 0;
  std::optional<RequestTiming::TimePoint> kv_ready_observed;
  std::optional<RequestTiming::TimePoint> pull_call_started;
  if (kv_cache_transfer_mode == "PUSH") {
    kv_ready_observed = receive_started;
  }
  if (kv_cache_transfer_mode == "PULL") {
    reason = "kv_pull";
    const auto pull_started = RequestTiming::Clock::now();
    ScopeGuard pull_observation(
        [pull_started] { observe_pd_elapsed("decode_kv_pull", pull_started); });
    for (KVTransferMapping& mapping : source_mappings) {
      const std::optional<BlockType> block_type =
          block_type_from_cache_group_id(mapping.group_id);
      if (!block_type.has_value()) {
        LOG(ERROR) << "Unknown source KV transfer group, request_id=" << req_id
                   << ", group_id=" << mapping.group_id;
        return false;
      }

      if (block_type.value() == BlockType::LINEAR ||
          block_type.value() == BlockType::EMBEDDING) {
        const int32_t local_id = sequence->last_block_id(block_type.value());
        if (local_id >= 0) {
          mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
        }
      } else {
        const Slice<Block> blocks =
            sequence->kv_state().blocks(block_type.value());
        size_t local_begin = 0;
        if (block_type.value() == BlockType::SWA &&
            mapping.remote_ids.size() < blocks.size()) {
          local_begin = blocks.size() - mapping.remote_ids.size();
        }
        mapping.local_ids.reserve(blocks.size() - local_begin);
        for (size_t index = local_begin; index < blocks.size(); ++index) {
          const Block& block = blocks[index];
          if (block.is_valid()) {
            mapping.local_ids.emplace_back(static_cast<uint64_t>(block.id()));
          }
        }
      }
      if (mapping.local_ids.size() != mapping.remote_ids.size()) {
        LOG(ERROR) << "PULL KV mapping size mismatch, request_id=" << req_id
                   << ", group_id=" << mapping.group_id
                   << ", local=" << mapping.local_ids.size()
                   << ", remote=" << mapping.remote_ids.size();
        return false;
      }
    }

    Timer pull_timer;
    const int32_t dst_dp_rank = sequence->dp_rank();
    pull_call_started = RequestTiming::Clock::now();
    const bool pulled = engine_->pull_kv_blocks(src_dp_size,
                                                src_dp_rank,
                                                src_cluster_ids,
                                                src_addrs,
                                                dst_dp_rank,
                                                source_mappings,
                                                rpc_attempt_id);
    if (!pulled) {
      LOG(ERROR) << "Failed to pull KV blocks, request_id: " << req_id;
      return false;
    }
    kv_ready_observed = RequestTiming::Clock::now();
    pull_seconds = pull_timer.elapsed_seconds();
    VLOG(2) << "Decode KV restore request_id=" << req_id
            << ", pull_ms=" << pull_seconds * 1000.0;
  }

  if (confirmed_upstream_output_tokens.has_value()) {
    request->confirm_upstream_output(*confirmed_upstream_output_tokens);
  }
  request->state().timing->restore_pd(request_timing_from_proto(phase_timing));
  if (mrope_position_delta.has_value()) {
    sequence->set_mrope_position_delta(*mrope_position_delta);
  }
  request->record_pd_prefix_cache_tokens(num_cached_tokens,
                                         decode_cached_tokens);
  if (needs_bootstrap_hidden) {
    sequence->update_mtp_bootstrap_embedding(mtp_bootstrap_embedding);
  }
  Token first_token(token_id);
  if (has_logprob) {
    first_token.logprob = logprob;
    if (!top_tokens.empty() && !top_logprobs.empty()) {
      first_token.top_tokens = top_tokens;
      first_token.top_logprobs = top_logprobs;
    }
  }
  if (request->state().stream) {
    sequence->enable_checking_prefill_token(prefill_text_withheld);
  }

  restore_disaggregated_latency(request.get(),
                                time_to_first_token_latency_seconds,
                                upstream_elapsed_seconds);
  sequence->tbt(receive_sequence_time);

  if (enable_schedule_overlap()) {
    Token fake_token(-1);
    sequence->append_token(fake_token);
    sequence->update_last_step_token(first_token);
  } else {
    sequence->append_token(first_token);
  }
  sequence->mark_imported_output_tokens();
  request->state().timing->record_pd_decode_start(
      sequence->num_committed_generated_tokens(), receive_token_time);
  const double prepare_seconds = receive_timer.elapsed_seconds() - pull_seconds;

  observe_pd_handoff_latency("decode_first_generation_prepare",
                             static_cast<int64_t>(prepare_seconds * 1000000.0));
  kv_restored = true;
  reason = "decode_queue_full";
  Timer enqueue_timer;
  // Merge the upstream visit before publishing the request to the scheduler.
  request->import_prefill_engine_trace(prefill_engine_trace);
  const auto enqueue_started = RequestTiming::Clock::now();
  request->state().decode_handoff.emplace(
      RequestState::DecodeHandoffObservation{receive_started,
                                             enqueue_started,
                                             rpc_attempt_id,
                                             kv_cache_transfer_mode,
                                             kv_ready_observed,
                                             pull_call_started});
  // Until ready is published, concurrent cancellation returns NOT_READY.
  request->state().timing->record_queued();
  const bool enqueued = request_queue_.write(request);
  observe_pd_elapsed("decode_enqueue", enqueue_started);
  if (!enqueued) {
    LOG(ERROR) << "Failed to enqueue decode request, request_id: " << req_id;
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    auto cancellation_it = decode_cancellation_entries_.find(req_id);
    if (cancellation_it != decode_cancellation_entries_.end()) {
      cancellation_it->second.ready = true;
    }
  }
  release_unqueued_blocks.dismiss();
  VLOG(2) << "Decode first-generation request_id=" << req_id
          << ", prepare_ms=" << prepare_seconds * 1000.0
          << ", enqueue_ms=" << enqueue_timer.elapsed_seconds() * 1000.0
          << ", total_ms=" << receive_timer.elapsed_seconds() * 1000.0;
  result = "succeeded";
  reason = "none";
  return true;
}

void DisaggPDScheduler::restore_disaggregated_latency(
    Request* request,
    double time_to_first_token_latency_seconds,
    double upstream_elapsed_seconds) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());

  Sequence* sequence = request->sequences()[0].get();
  if (time_to_first_token_latency_seconds > 0 &&
      sequence->time_to_first_token_latency_seconds() <= 0) {
    sequence->set_time_to_first_token_latency_seconds(
        time_to_first_token_latency_seconds);
  }

  const double cumulative_upstream_latency_seconds =
      std::max(upstream_elapsed_seconds,
               sequence->time_to_first_token_latency_seconds());
  if (cumulative_upstream_latency_seconds > 0) {
    request->set_upstream_latency_seconds(cumulative_upstream_latency_seconds);
  }
}

DecodeAdmissionResult DisaggPDScheduler::try_admit(
    const std::shared_ptr<Request>& request) {
  return decode_admission_->admit(request);
}

bool DisaggPDScheduler::exceeds_decode_capacity(Sequence* sequence) const {
  CHECK(sequence != nullptr);
  const BlockManagerPool* block_manager = engine_->block_manager_pool();
  CHECK(block_manager != nullptr);
  const BlockManagerPool::Options& block_options = block_manager->options();
  if (block_options.has_block_pool(BlockType::SWA) ||
      (block_options.enable_host_offload() &&
       options_.instance_role() != InstanceRole::DECODE)) {
    return false;
  }
  return ::xllm::exceeds_decode_capacity(
      sequence->num_prompt_tokens(),
      static_cast<size_t>(block_manager->block_size()),
      static_cast<size_t>(block_manager->num_blocks()));
}

void DisaggPDScheduler::do_permanent_rejection(
    const std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  response_processor_->process_failed_request(
      request,
      {StatusCode::RESOURCE_EXHAUSTED,
       "Request prompt exceeds decode KV cache capacity",
       FailureReason::PROMPT_TOO_LONG});
  kv_cache_manager_->deallocate(request.get());
  std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
  req_to_channel_map_.erase(request->request_id());
}

void DisaggPDScheduler::reject_unreconcilable_kv_split(
    const std::shared_ptr<Request>& request,
    const std::string& instance_name,
    const std::string& reason,
    bool release_prefill_blocks) {
  LOG(ERROR) << "Rejecting " << (release_prefill_blocks ? "offline " : "")
             << "request " << request->request_id() << " for decode instance "
             << instance_name << ": " << reason;
  // The pair can never be expressed as a mapping, so requeueing against
  // the same pulled instance would spin forever; fail the request, and on
  // the offline path also release the prefill-side blocks it already
  // holds (the same cleanup do_permanent_rejection performs, with the
  // mismatch named in the status).
  response_processor_->process_failed_request(
      request,
      {StatusCode::INVALID_ARGUMENT,
       "decode instance " + instance_name + ": " + reason});
  if (release_prefill_blocks) {
    kv_cache_manager_->deallocate(request.get());
  }
  // The same channel-map cleanup do_permanent_rejection performs: the
  // request is terminal, so its stub mapping must not linger. The retry
  // paths re-dispatch a request WITHOUT erasing its earlier entry, so a
  // rejection after a retry would otherwise leave a dead mapping behind
  // (and the map only grows).
  {
    std::lock_guard<std::mutex> lock(req_to_channel_map_mutex_);
    req_to_channel_map_.erase(request->request_id());
  }
}

std::optional<InstanceInfo> DisaggPDScheduler::admit_kv_split_request(
    const std::shared_ptr<Request>& request,
    const std::string& instance_name,
    bool release_prefill_blocks) {
  const std::optional<InstanceInfo> remote_record =
      locked_remote_instance_info(instance_name);
  if (!remote_record.has_value()) {
    LOG(ERROR) << "Rejecting request " << request->request_id()
               << ": no registered record for decode instance " << instance_name
               << " (unlinked or registration raced the dispatch)";
    response_processor_->process_failed_request(
        request,
        {StatusCode::INVALID_ARGUMENT,
         "decode instance " + instance_name +
             ": no registered instance record, KV split width cannot be "
             "validated"});
    return std::nullopt;
  }
  const KvSplitDispatchPlan kv_split_plan =
      resolve_kv_split_plan(instance_info_.kv_split_size,
                            instance_info_.cp_index_write_mode,
                            *remote_record,
                            /*response=*/nullptr);
  if (kv_split_plan.plan == KvSplitWidthPlan::UNRECONCILABLE) {
    reject_unreconcilable_kv_split(
        request, instance_name, kv_split_plan.reason, release_prefill_blocks);
    return std::nullopt;
  }
  return remote_record;
}

std::optional<InstanceInfo> DisaggPDScheduler::locked_remote_instance_info(
    const std::string& instance_name) {
  std::lock_guard<std::mutex> lock(instance_channel_map_mutex_);
  const auto it = remote_instances_info_.find(instance_name);
  if (it == remote_instances_info_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void DisaggPDScheduler::update_token_latency_metrics(
    std::vector<Sequence*>& sequences) {
  std::lock_guard<std::mutex> lock(latency_metrics_mutex_);

  const auto now = absl::Now();
  const bool speculative_metrics_enabled =
      options_.num_speculative_tokens() > 0;
  for (Sequence* sequence : sequences) {
    if (sequence->cancelled() || sequence->is_chunked_prefill_stage() ||
        sequence->last_token_handled()) {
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
      // Preserve the legacy Sequence TTFT and heartbeat/deadline value.
      sequence->set_time_to_first_token_latency_seconds(
          static_cast<double>(tbt_milliseconds) / 1000);
      HISTOGRAM_OBSERVE(time_to_first_token_latency_milliseconds,
                        tbt_milliseconds);
      recent_ttft_.emplace_back(tbt_milliseconds);
    } else {
      int64_t inter_token_latency_us = tbt_microseconds;
      recent_tbt_.emplace_back(tbt_milliseconds);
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

void DisaggPDScheduler::get_latency_metrics(std::vector<int64_t>& ttft,
                                            std::vector<int64_t>& tbt) {
  std::lock_guard<std::mutex> lock(latency_metrics_mutex_);
  ttft = std::move(recent_ttft_);
  tbt = std::move(recent_tbt_);
}

bool DisaggPDScheduler::link_instance(const std::string& instance_name,
                                      const std::vector<uint64_t>& cluster_ids,
                                      const std::vector<std::string>& addrs,
                                      const std::vector<uint16_t>& ports,
                                      const int32_t dp_size,
                                      const int32_t src_kv_split_size) {
  std::lock_guard<std::mutex> lock(linked_instances_mutex_);
  uint64_t observed_epoch;
  {
    std::lock_guard<std::mutex> lock(decode_availability_mutex_);
    observed_epoch = decode_link_epochs_[instance_name];
  }
  // proto3's 0 means the peer's registration (or the service that served it)
  // predates the kv_split_size field entirely. Such a peer never splits KV,
  // so its effective TOPOLOGY width is 1 for the layout negotiation; the
  // registration record keeps the verbatim 0 (see xservice_client) so the
  // push plan still refuses to map a transfer against an undeclared width
  // -- folding the 0 into the plan is what once made a decode intending
  // dcp=4 silently take the 1:1 mapping path. Normalize only here, at the
  // topology boundary, never in the record.
  const int32_t topology_kv_split_size =
      src_kv_split_size > 0 ? src_kv_split_size : 1;
  if (!engine_->link_cluster(
          cluster_ids, addrs, ports, dp_size, topology_kv_split_size)) {
    LOG(ERROR) << "Link instance failed, instance_name: " << instance_name;
    return false;
  }
  LOG(INFO) << "Successfully linked instance, instance_name: " << instance_name
            << ", prefill_kv_split_size: " << src_kv_split_size
            << (src_kv_split_size > 0
                    ? ""
                    : " (undeclared; negotiated as 1 for legacy topology)");
  linked_instance_.emplace(instance_name);
  {
    std::lock_guard<std::mutex> availability_lock(decode_availability_mutex_);
    // A queued unlink may have published down but not yet acquired the link
    // lock. Do not admit requests until that unlink finishes and a later link
    // succeeds.
    if (decode_link_epochs_[instance_name] == observed_epoch &&
        !pending_unlinks_.contains(instance_name)) {
      unlinked_instances_.erase(instance_name);
    }
  }
  return true;
}

bool DisaggPDScheduler::unlink_instance(
    const std::string& instance_name,
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    const int32_t dp_size,
    const int32_t src_kv_split_size) {
  // Publish down before any cleanup or unlink_cluster waits for workers; a
  // slow worker must not block rejection of unscheduled reservations.
  {
    std::lock_guard<std::mutex> availability_lock(decode_availability_mutex_);
    ++decode_link_epochs_[instance_name];
    unlinked_instances_.emplace(instance_name);
    ++pending_unlinks_[instance_name];
  }
  // Clear received requests from this instance
  {
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    auto it = instance_to_received_requests_map_.find(instance_name);
    if (it != instance_to_received_requests_map_.end()) {
      // This reverse index excludes preparing and handed-off requests.
      const absl::Time now = absl::Now();
      for (const auto& req_id : it->second) {
        auto request_it = received_request_map_.find(req_id);
        if (request_it != received_request_map_.end()) {
          auto request = std::move(request_it->second);
          received_request_map_.erase(request_it);
          // The Prefill instance is gone, so no release can tell us whether
          // its PUSH transfers retired; lease every waiting reservation of
          // that instance instead of reusing blocks a dying writer may still
          // reach. PULL waiting reservations have no writer yet (Decode pulls
          // only after FirstGeneration consumes them), so the mode gate keeps
          // them out of the lease.
          (void)lease_waiting_reservation_if_unsafe_locked(
              req_id,
              request,
              now,
              /*unsafe=*/options_.kv_cache_transfer_mode() == "PUSH");
        }
        request_to_instance_map_.erase(req_id);
        decode_cancellation_entries_.erase(req_id);
      }
      instance_to_received_requests_map_.erase(it);
    }
    reservation_waiting_requests_.store(received_request_map_.size(),
                                        std::memory_order_relaxed);
  }

  std::lock_guard<std::mutex> lock(linked_instances_mutex_);
  // Same normalization as link_instance: proto3's 0 means the peer never
  // declared a width, and the topology it was linked under is 1.
  // unlink_cluster validates src_kv_split_size > 0 exactly like
  // link_cluster, so passing the raw 0 for an undeclared peer would make
  // every unlink of that peer fail -- the linked edges would never close
  // and linked_instance_ would never release the name.
  const int32_t topology_kv_split_size =
      src_kv_split_size > 0 ? src_kv_split_size : 1;
  const bool unlinked = engine_->unlink_cluster(
      cluster_ids, addrs, ports, dp_size, topology_kv_split_size);
  {
    std::lock_guard<std::mutex> availability_lock(decode_availability_mutex_);
    auto it = pending_unlinks_.find(instance_name);
    CHECK(it != pending_unlinks_.end());
    if (--it->second == 0) {
      pending_unlinks_.erase(it);
    }
  }
  if (!unlinked) {
    LOG(ERROR) << "Unlink instance failed, instance_name: " << instance_name;
    return false;
  }
  LOG(INFO) << "Successfully unlinked instance, instance_name: "
            << instance_name;
  linked_instance_.erase(instance_name);
  return true;
}

}  // namespace xllm
