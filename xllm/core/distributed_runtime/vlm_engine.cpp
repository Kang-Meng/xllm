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

#include "core/distributed_runtime/vlm_engine.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <folly/executors/InlineExecutor.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <optional>

#include "common/device_monitor.h"
#include "common/interruption_bus.h"
#include "common/metrics.h"
#include "core/common/global_flags.h"
#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/distributed_runtime/master.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/parallel_state/context_parallel_topology.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/request/request.h"
#include "core/runtime/forward_shared_memory_manager.h"
#include "distributed_runtime/embedding_receive_coordinator.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "framework/model_loader.h"
#include "framework/parallel_state/linear_attention_parallel.h"
#include "framework/parallel_state/parallel_state.h"
#include "models/model_registry.h"
#include "platform/platform.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/params_utils.h"
#include "util/env_var.h"
#include "util/pretty_print.h"
#include "util/tensor_helper.h"
#include "util/utils.h"

namespace xllm {

VLMEngine::VLMEngine(const runtime::Options& options,
                     std::shared_ptr<DistManager> dist_manager)
    : options_(options), dist_manager_(dist_manager) {
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " VLM need to set master node addr, Please set --master_node_addr.";
  const auto& devices = options_.devices();
  CHECK_GT(devices.size(), 0) << "At least one device is required";

  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  const auto device_type = devices[0].type();
  for (const auto device : devices) {
    CHECK_EQ(device.type(), device_type)
        << "All devices should be the same type";
  }
#if defined(USE_NPU)
  FLAGS_enable_atb_comm_multiprocess =
      options.enable_offline_inference() || (options.nnodes() > 1);
#endif

  // setup all workers and create worker clients in nnode_rank=0 engine side.
  setup_workers(options);

  CHECK_GT(options_.dp_size(), 0);
  CHECK_GT(options_.cp_size(), 0);
  dp_size_ = static_cast<uint32_t>(options_.dp_size());
  cp_size_ = static_cast<uint32_t>(options_.cp_size());
  CHECK_LE(worker_clients_.size(), std::numeric_limits<int32_t>::max());
  worker_clients_num_ = static_cast<uint32_t>(worker_clients_.size());
  CHECK(worker_clients_num_ > 0 || options_.node_rank() > 0);
  CHECK_EQ(worker_clients_num_ % dp_size_, 0U);
  dp_local_size_ = worker_clients_num_ / dp_size_;
  store_worker_by_dp_ = build_store_worker_by_dp(
      options_, worker_clients_num_, dist_manager_.get());
  {
    const int32_t kv_split =
        ParallelConfig::get_instance().kv_split_size_effective();
    token_stripe_by_local_rank_ = build_token_stripe_by_local_rank(
        dp_local_size_,
        kv_split,
        uses_adjacent_dcp_token_stripes(
            options_.cp_size(), kv_split, args_.model_type()));
  }
  CHECK_EQ(dp_local_size_ % cp_size_, 0U);
  dp_worker_ranks_.reserve(dp_size_);
  // Non-driver engines have no worker clients and never dispatch batches.
  if (worker_clients_num_ > 0) {
    for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      const parallel_state::ContextParallelTopology topology(
          static_cast<int32_t>(dp_rank * dp_local_size_),
          static_cast<int32_t>(worker_clients_num_),
          options_.dp_size(),
          options_.cp_size(),
          /*dcp_size=*/1);
      dp_worker_ranks_.emplace_back(topology.dp_group_ranks());
    }
    dp_local_tp_size_ = dp_local_size_ / cp_size_;
  }
  init_host_restore_threadpool(options_, dp_local_size_);

  process_group_test();

  // init thread pool
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/16,
      /*cpu_binding=*/false,
      /*pool_name=*/"VLMEngine.forward_input");
}

VLMEngine::~VLMEngine() = default;

runtime::DecodeGraphWarmupConfig VLMEngine::decode_graph_warmup_config() const {
  return build_decode_graph_warmup_config(options_);
}

void VLMEngine::process_group_test() {
#if !defined(USE_NPU)
  // In multi-node serving mode, only driver engine
  // create worker_clients_.
  if (worker_clients_num_ > 1) {
    // test process group
    std::vector<folly::SemiFuture<folly::Unit>> futures;
    futures.reserve(worker_clients_num_);
    for (auto& worker : worker_clients_) {
      futures.emplace_back(worker->process_group_test_async());
    }
    // Wait for all futures to complete with a configurable timeout.
    // The timeout can be adjusted via the
    // XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS environment variable (default: 4
    // seconds). This is particularly important in multi-node multi-device
    // communication scenarios where network latency may require a longer
    // timeout period.
    const int timeout_seconds = util::get_process_group_test_timeout_seconds();
    folly::collectAll(futures)
        .within(std::chrono::seconds(timeout_seconds))
        .get();
  }
#endif
}

bool VLMEngine::init(MasterStatus master_status) {
  if (!init_model(master_status)) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }

  if (options_.instance_role() == InstanceRole::ENCODER) {
    if (!init_embedding_resources()) {
      LOG(ERROR) << "Failed to initialize embedding resources";
      return false;
    }
    // Encoder batches use logical block IDs for admission and packing.
    // Encoding never reads language-model KV tensors.
    // TODO: Remove these logical blocks once the encoder runs on a stateless
    // engine. See MMEmbedVLMWorkerImpl.
    const int64_t block_size = options_.block_size();
    const int64_t max_context_tokens = args_.max_position_embeddings();
    const int64_t max_seqs = options_.max_seqs_per_batch();
    CHECK_GT(max_context_tokens, 0);
    CHECK_LE(max_context_tokens, std::numeric_limits<int32_t>::max());
    CHECK_GT(max_seqs, 0);
    const int64_t num_blocks =
        util::ceil_div(max_context_tokens, block_size) * max_seqs + 1;
    CHECK_LE(num_blocks, std::numeric_limits<int32_t>::max())
        << "Encoder logical block count exceeds the block ID range";
    BlockManagerPool::Options block_options;
    block_options.num_blocks(static_cast<uint32_t>(num_blocks))
        .dp_size(dp_size_)
        .kv_block_size(options_.block_size())
        .enable_prefix_cache(false);
    kv_cache_manager_ =
        std::make_unique<BlockManagerPool>(std::move(block_options));
    return true;
  }

  if (!initialize_kv_cache()) {
    LOG(ERROR) << "Failed to allocate kv cache";
    return false;
  }

  return true;
}

bool VLMEngine::init_model(MasterStatus master_status) {
  const std::string& model_path = options_.model_path();
  auto model_loader = ModelLoader::create(model_path);
  LOG(INFO) << "Initializing model from: " << model_path;

  tokenizer_ = model_loader->tokenizer();
  CHECK(tokenizer_ != nullptr);

  args_ = model_loader->model_args();
  if (options_.num_speculative_tokens() > 0 &&
      SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm()) &&
      is_glm5_next_target_model(args_)) {
    args_.num_speculative_tokens(options_.num_speculative_tokens());
  }
  const LinearAttentionPolicy linear_policy =
      ModelRegistry::get_linear_attention_policy(args_.model_type());
  const std::optional<std::string> linear_kv_split_error =
      validate_linear_attention_kv_split(
          args_,
          linear_policy,
          ParallelConfig::get_instance().kv_split_size_effective());
  CHECK(!linear_kv_split_error.has_value()) << linear_kv_split_error.value();
  configure_prefix_cache(options_);

  quant_args_ = model_loader->quant_args();
  tokenizer_args_ = model_loader->tokenizer_args();

  const int64_t tokenizer_vocab_size =
      static_cast<int64_t>(tokenizer_->vocab_size());
  int64_t model_vocab_size = args_.vocab_size();
  if (tokenizer_vocab_size != model_vocab_size) {
    // use tokenizer vocab size if model vocab size is not set
    if (model_vocab_size <= 0) {
      LOG(WARNING) << "Model vocab size is not set, using tokenizer vocab "
                      "size: "
                   << tokenizer_vocab_size;
      args_.vocab_size(tokenizer_vocab_size);
    } else if (tokenizer_vocab_size > model_vocab_size) {
      LOG(WARNING) << "Unsafe vocab mismatch: tokenizer: "
                   << tokenizer_vocab_size << ", model: " << model_vocab_size;
    } else {
      LOG(INFO) << "Tokenizer/model vocab differ: tokenizer="
                << tokenizer_vocab_size << ", model=" << model_vocab_size;
    }
  }

  LOG(INFO) << "Initializing model with " << args_;
  LOG(INFO) << "Initializing model with quant args: " << quant_args_;
  LOG(INFO) << "Initializing model with tokenizer args: " << tokenizer_args_;
  LOG(INFO) << "Initializing model with random seed: "
            << ::xllm::ExecutionConfig::get_instance().random_seed();

  // init model for each worker in parallel
  // multiple workers, call async init
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->init_model_async(
        model_path,
        ::xllm::ExecutionConfig::get_instance().random_seed(),
        MasterStatus::WAKEUP));
  }
  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  return true;
}

bool VLMEngine::initialize_kv_cache() {
  CHECK_EQ(KVCacheConfig::get_instance().decode_dsa_host_memory_gb(), 0)
      << "--decode_dsa_host_memory_gb is not supported by VLMEngine.";
  // Allocate the receive pool before workers profile memory for KV cache.
  if (options_.embedding_receive_pool_size() > 0 &&
      !init_embedding_resources()) {
    LOG(ERROR) << "Failed to initialize embedding resources";
    return false;
  }
  const CacheBlockCounts hbm = profile_worker_cache(worker_clients_);
  std::vector<CacheBlockCounts> host_by_rank;
  if (!allocate_worker_cache(worker_clients_, hbm, &host_by_rank)) {
    return false;
  }

  const int32_t kv_split =
      ParallelConfig::get_instance().kv_split_size_effective();
  token_stripe_by_local_rank_ = build_token_stripe_by_local_rank(
      dp_local_size_,
      kv_split,
      uses_adjacent_dcp_token_stripes(
          options_.cp_size(), kv_split, args_.model_type()));
  const int32_t folded_kv_block_size =
      fold_kv_cache_block_size(options_.block_size(), kv_split);
  SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
      static_cast<size_t>(folded_kv_block_size));
  BlockManagerPool::Options block_options;
  block_options.kv_block_size(folded_kv_block_size)
      .kv_split_size(kv_split)
      .num_lookahead_tokens(SpeculativeConfig::num_lookahead_tokens(
          options_.num_speculative_tokens(),
          options_.speculative_algorithm(),
          options_.is_draft_engine()))
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.cache_store_enabled())
      .model_id(options_.model_id())
      .server_idx(options_.server_idx())
      .instance_is_decode(options_.instance_role() == InstanceRole::DECODE)
      .enable_schedule_overlap(options_.enable_schedule_overlap());
  configure_device_block_manager(block_options, options_, args_, hbm);
  if (options_.enable_prefix_cache() && hbm.contains(BlockType::LINEAR)) {
    const auto& scheduler = SchedulerConfig::get_instance();
    CHECK(scheduler.enable_chunked_prefill())
        << "State-cache prefix caching requires chunked prefill.";
    CHECK_EQ(scheduler.max_tokens_per_chunk_for_prefill() %
                 block_options.kv_block_size(),
             0)
        << "State-cache prefix caching requires KV-block-aligned chunks.";
  }
  kv_cache_manager_ = make_cache_manager(
      std::move(block_options), this, store_worker_by_dp_, host_by_rank);
  return true;
}

ForwardOutput VLMEngine::step(std::vector<Batch>& batch) {
  if (worker_clients_.empty()) {
    // empty worker, return
    return {};
  }
  Timer timer;
  DCHECK(dp_size_ == batch.size())
      << "Split DP batch failed with dp_size as " << dp_size_
      << " and actual batch size as " << batch.size() << ".";

  std::vector<uint64_t> limits(dp_size_, std::numeric_limits<uint64_t>::max());
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    for (const int32_t rank : dp_worker_ranks_[dp_rank]) {
      limits[dp_rank] = std::min(limits[dp_rank],
                                 worker_clients_[rank]->forward_input_limit());
    }
  }
  // Batch metadata is staged too: a rejected preview must not reorder the
  // scheduler's sequences or replace its output targets.
  // Containers and block references are copied; Sequence pointers and tensor
  // storage remain shared, with sequence mutations deferred until commit.
  auto candidate_batch = batch;
  auto prepared_inputs = prepare_inputs(candidate_batch);
  const auto sizes = forward_input_sizes(prepared_inputs);
  bool fits = true;
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    if (sizes[dp_rank] <= limits[dp_rank]) {
      continue;
    }
    fits = false;
    LOG(WARNING) << "VLM inference input exceeds transport capacity: dp_rank="
                 << dp_rank << " input_bytes=" << sizes[dp_rank]
                 << " capacity_bytes=" << limits[dp_rank]
                 << " excess_bytes=" << sizes[dp_rank] - limits[dp_rank]
                 << " schedule_overlap=" << options_.enable_schedule_overlap();
  }
  if (fits) {
    batch = std::move(candidate_batch);
    execute_batch(batch, std::move(prepared_inputs));
    COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
    return {};
  }

  prepared_inputs.clear();
  candidate_batch.clear();

  if (options_.enable_schedule_overlap()) {
    // The overlap protocol has one outstanding result slot per worker. Do not
    // overwrite it by issuing multiple forwards for one scheduler step.
    for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      if (sizes[dp_rank] <= limits[dp_rank]) {
        continue;
      }
      for (Sequence* sequence : batch[dp_rank].get_sequences()) {
        sequence->fail(Status(
            StatusCode::RESOURCE_EXHAUSTED,
            "Inference batch exceeds transport capacity with schedule overlap; "
            "reduce multimodal input size or disable schedule overlap to allow "
            "request-level batch splitting"));
      }
      batch[dp_rank] = Batch();
    }
    if (std::any_of(batch.begin(), batch.end(), [](const Batch& b) {
          return !b.empty();
        })) {
      execute_batch(batch, prepare_inputs(batch));
    }
    return {};
  }

  LOG(INFO) << "Splitting inference batch before dispatch: transport capacity "
               "exceeded";

  // An oversized candidate has not advanced any sequence or reached a worker.
  // Split at request boundaries, never inside one request's multimodal item.
  std::vector<std::vector<Batch>> parts(dp_size_);
  size_t num_rounds = 0;
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    if (!batch[dp_rank].empty()) {
      parts[dp_rank] = batch[dp_rank].split_by_request();
      num_rounds = std::max(num_rounds, parts[dp_rank].size());
    }
  }
  for (size_t round = 0; round < num_rounds; ++round) {
    std::vector<Batch> sub_batch(dp_size_);
    for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      if (round < parts[dp_rank].size()) {
        sub_batch[dp_rank] = std::move(parts[dp_rank][round]);
      }
    }
    auto sub_inputs = prepare_inputs(sub_batch);
    const auto sub_sizes = forward_input_sizes(sub_inputs);
    bool rejected = false;
    for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      if (sub_sizes[dp_rank] <= limits[dp_rank]) {
        continue;
      }
      const std::string message =
          "Serialized inference input exceeds transport capacity: " +
          std::to_string(sub_sizes[dp_rank]) + " bytes required, " +
          std::to_string(limits[dp_rank]) +
          " bytes available. Reduce image resolution/count or video frames.";
      LOG(WARNING) << message << " dp_rank=" << dp_rank;
      for (Sequence* sequence : sub_batch[dp_rank].get_sequences()) {
        sequence->fail(Status(StatusCode::INVALID_ARGUMENT, message));
      }
      sub_batch[dp_rank] = Batch();
      rejected = true;
    }
    const bool all_empty =
        std::all_of(sub_batch.begin(), sub_batch.end(), [](const Batch& b) {
          return b.empty();
        });
    if (!all_empty) {
      if (rejected) {
        // Empty ranks change DP globals; rebuild only on this rejection path.
        sub_inputs = prepare_inputs(sub_batch);
      }
      execute_batch(sub_batch, std::move(sub_inputs));
    }
  }
  // Beam updates can replace sequences in the shared groups. Rebuild the
  // caller's pointer lists as well as the sub-batch lists refreshed above.
  for (auto& dp_batch : batch) {
    dp_batch.refresh_sequences_from_groups();
  }
  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

std::vector<uint64_t> VLMEngine::forward_input_sizes(
    const std::vector<PreparedForwardInput>& inputs) const {
  std::vector<uint64_t> sizes;
  sizes.reserve(inputs.size());
  for (const auto& input : inputs) {
    sizes.emplace_back(ForwardSharedMemoryManager::input_size(input.input()));
  }
  return sizes;
}

[[noreturn]] void VLMEngine::abort_execution(const std::string& reason) {
  HealthCheckManager::instance().set_unhealthy(reason);
  for (auto& worker : worker_clients_) {
    worker->cancel_execution();
  }
  LOG(FATAL) << reason
             << "; worker state is not recoverable, restart the worker group";
}

void VLMEngine::execute_batch(
    std::vector<Batch>& batch,
    std::vector<PreparedForwardInput> prepared_inputs) {
  std::vector<ForwardInput> forward_inputs;
  forward_inputs.reserve(prepared_inputs.size());
  for (size_t dp_rank = 0; dp_rank < prepared_inputs.size(); ++dp_rank) {
    forward_inputs.emplace_back(batch[dp_rank].commit_forward_input(
        std::move(prepared_inputs[dp_rank])));
  }

  // Last guard before any rank can observe an input. A mismatch with the
  // preview is an invariant failure, not a reason to switch transports.
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    const uint64_t input_size =
        ForwardSharedMemoryManager::input_size(forward_inputs[dp_rank]);
    for (const int32_t rank : dp_worker_ranks_[dp_rank]) {
      if (input_size > worker_clients_[rank]->forward_input_limit()) {
        abort_execution("Forward input capacity changed after preflight");
      }
    }
  }

  DCHECK(dp_size_ == forward_inputs.size())
      << "The processed forward inputs size " << forward_inputs.size()
      << " is not equal to dp size " << dp_size_ << ".";

  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_num_);

  // Each DP input is sent to every CP and TP worker in that replica.
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    for (const int32_t worker_rank : dp_worker_ranks_[dp_rank]) {
      futures.emplace_back(worker_clients_[worker_rank]->step_remote_async(
          forward_inputs[dp_rank]));
    }
  }

  // wait for the all future to complete
  auto completion =
      folly::collectAll(futures)
          .within(std::chrono::milliseconds(
              ExecutionConfig::get_instance().forward_execution_timeout_ms()))
          .getTry();
  if (completion.hasException()) {
    abort_execution("Failed or timed out waiting for the worker group");
  }
  auto results = std::move(completion).value();
  for (const auto& result : results) {
    if (result.hasException() || !result.value().has_value()) {
      abort_execution("Worker group execution failed");
    }
  }

  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    const int32_t worker_rank = dp_worker_ranks_[dp_rank].front();
    auto result = results[worker_rank].value();
    const bool empty_shard = batch[dp_rank].size() == 0 &&
                             (!forward_inputs[dp_rank].token_ids.defined() ||
                              forward_inputs[dp_rank].token_ids.numel() == 0);
    if (empty_shard) {
      continue;
    }
    if (result.value().outputs.empty() && layer_forward_interrupted_) {
      throw ForwardInterruptedException();
    }
    // if src_seq_idxes is not empty, skip sample output processing and
    // process beam search output instead
    if (result.value().src_seq_idxes.size() == 0) {
      // set second input param enable_schedule_overlap to false,
      // if it's not enabled, process_sample_output will append the real
      // token, if it's enabled, this false here will append the fake token in
      // process_sample_output
      batch[dp_rank].process_sample_output(
          result.value(), /*replace_fake_token=*/false, std::cref(args_));
    } else {
      batch[dp_rank].process_beam_search_output(result.value(), false);
    }
    // Keep Batch::sequences_ aligned with SequencesGroup after beam updates.
    batch[dp_rank].refresh_sequences_from_groups();
  }
}

void VLMEngine::update_last_step_result(std::vector<Batch>& last_batch) {
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_num_);
  std::vector<RawForwardOutput> raw_forward_outputs;
  raw_forward_outputs.reserve(dp_size_);

  // NOTE: We only need to get the output from the driver worker,
  // cause the output on other workers is the same as that on driver.
  // Under data parallelism (DP), we need to get dp_size outputs.
  for (const auto& worker_ranks : dp_worker_ranks_) {
    futures.emplace_back(
        worker_clients_[worker_ranks.front()]->get_last_step_result_async());
  }
  // wait for the all future to complete
  auto completion =
      folly::collectAll(futures)
          .within(std::chrono::milliseconds(
              ExecutionConfig::get_instance().forward_execution_timeout_ms()))
          .getTry();
  if (completion.hasException()) {
    abort_execution("Failed or timed out retrieving overlapped worker results");
  }
  auto last_step_results = std::move(completion).value();
  for (const auto& result : last_step_results) {
    if (result.hasException() || !result.value().has_value()) {
      abort_execution("Failed to retrieve overlapped worker results");
    }
  }

  for (const auto& last_step_result : last_step_results) {
    auto result = last_step_result.value();
    raw_forward_outputs.emplace_back(std::move(result.value()));
  }

  for (size_t i = 0; i < last_batch.size(); ++i) {
    last_batch[i].process_sample_output(raw_forward_outputs[i],
                                        options_.enable_schedule_overlap());
    // Keep Batch::sequences_ aligned with SequencesGroup after beam updates.
    last_batch[i].refresh_sequences_from_groups();
  }
}

void VLMEngine::setup_workers(const runtime::Options& options) {
  if (!dist_manager_) {
    dist_manager_ = std::make_shared<DistManager>(options);
  }
  worker_clients_ = dist_manager_->get_worker_clients();
}

std::vector<int64_t> VLMEngine::get_active_activation_memory() const {
  // call worker to get active activation memory
  std::vector<folly::SemiFuture<int64_t>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->get_active_activation_memory_async());
  }

  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  std::vector<int64_t> active_activation_memories;
  active_activation_memories.reserve(worker_clients_num_);
  for (auto& result : results) {
    active_activation_memories.push_back(result.value());
  }
  return active_activation_memories;
}

std::vector<PreparedForwardInput> VLMEngine::prepare_inputs(
    std::vector<Batch>& batch) {
  std::vector<PreparedForwardInput> batched_inputs;
  batched_inputs.reserve(dp_size_);
  // some dp related variables
  std::vector<int32_t> dp_global_token_nums(dp_size_);
  std::vector<int32_t> dp_global_kv_max_seq_lens(dp_size_);
  std::vector<int32_t> dp_is_decode(dp_size_, 0);
  // when enable dp, we need to check the forward type of each batch
  // and set the empty forward type of each batch to the same value as the first
  // batch
  BatchForwardType batch_forward_type;

  for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    if (batch[dp_rank].empty()) {
      // Use value-initialization to zero primitive fields for empty shard.
      batched_inputs.emplace_back();
      batched_inputs.back().input().input_params.meta.batch_forward_type =
          BatchForwardType();
      batched_inputs.back().input().input_params.meta.batch_id =
          UNINITIALIZED_BATCH_ID;
    } else {
      batched_inputs.emplace_back(
          batch[dp_rank].prepare_forward_input_candidate(
              args_,
              threadpool_.get(),
              static_cast<int32_t>(cp_size_),
              options_.speculative_algorithm()));
    }
    dp_global_token_nums[dp_rank] = static_cast<int32_t>(
        batched_inputs[dp_rank].input().host_token_ids().numel());
    dp_global_kv_max_seq_lens[dp_rank] =
        batched_inputs[dp_rank].input().input_params.meta.kv_max_seq_len;
    if (batch_forward_type.is_empty() &&
        !batched_inputs[dp_rank]
             .input()
             .input_params.meta.batch_forward_type.is_empty()) {
      batch_forward_type =
          batched_inputs[dp_rank].input().input_params.meta.batch_forward_type;
    }
    dp_is_decode[dp_rank] =
        batched_inputs[dp_rank]
            .input()
            .input_params.meta.batch_forward_type.is_decode() &&
        batched_inputs[dp_rank].input().input_params.meta.q_max_seq_len == 1;
  }

  // Empty DP ranks inherit decode below and use fake inputs in WorkerImpl.
  if (::xllm::ExecutionConfig::get_instance().enable_graph() &&
      batch_forward_type.is_decode()) {
    for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      if (batched_inputs[dp_rank]
              .input()
              .input_params.meta.batch_forward_type.is_empty() &&
          dp_global_token_nums[dp_rank] == 0) {
        dp_is_decode[dp_rank] = 1;
      }
    }
  }

  // update dp_global_token_nums and batch_forward_type
  for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    batched_inputs[dp_rank].input().input_params.parallel.dp_global_token_nums =
        dp_global_token_nums;
    batched_inputs[dp_rank]
        .input()
        .input_params.parallel.raw_dp_global_token_nums = dp_global_token_nums;
    batched_inputs[dp_rank]
        .input()
        .input_params.parallel.dp_global_kv_max_seq_lens =
        dp_global_kv_max_seq_lens;
    batched_inputs[dp_rank].input().input_params.parallel.dp_is_decode =
        dp_is_decode;
    if (batched_inputs[dp_rank]
            .input()
            .input_params.meta.batch_forward_type.is_empty()) {
      batched_inputs[dp_rank].input().input_params.meta.batch_forward_type =
          batch_forward_type;
    }
  }

  return batched_inputs;
}

void VLMEngine::accept_embedding_delivery_async(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  worker_clients_.front()
      ->accept_embedding_delivery_async(plan)
      .via(&folly::InlineExecutor::instance())
      .thenValue(std::move(done));
}

void VLMEngine::shutdown_embedding_resources() {
  if (embedding_receive_coordinator_) {
    embedding_receive_coordinator_->shutdown();
  }
  if (options_.instance_role() == InstanceRole::ENCODER &&
      !worker_clients_.front()->shutdown_embedding_resources()) {
    LOG(ERROR) << "Could not confirm embedding send shutdown for "
                  "worker rank 0; continuing shutdown";
  }
}

bool VLMEngine::init_embedding_resources() {
  CHECK(!worker_clients_.empty());
  const bool is_encoder = options_.instance_role() == InstanceRole::ENCODER;
  // Only the encoder driver owns an embedding send pool.
  const size_t worker_count = is_encoder ? 1 : worker_clients_.size();
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_count);
  for (size_t rank = 0; rank < worker_count; ++rank) {
    futures.emplace_back(
        worker_clients_[rank]->init_embedding_resources_async());
  }
  const auto results = folly::collectAll(futures).get();
  bool initialized = true;
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const auto& result = results[rank];
    if (!result.hasValue() || !result.value()) {
      LOG(ERROR) << "Failed to initialize embedding resources on worker rank "
                 << rank;
      initialized = false;
    }
  }
  if (is_encoder || !initialized) {
    return initialized;
  }
  // The receive coordinator is created once the control endpoint is known.
  can_receive_embeddings_ = true;
  return true;
}

bool VLMEngine::can_receive_embeddings() const {
  return can_receive_embeddings_;
}

void VLMEngine::set_embedding_report_endpoint(std::string endpoint) {
  CHECK(can_receive_embeddings_);
  CHECK(embedding_receive_coordinator_ == nullptr)
      << "embedding report endpoint was already set";
  // Only the leader master initializes the engine, so it owns every worker.
  // TODO: Pass the DP-local CP x TP layout once receive supports cp_size > 1.
  embedding_receive_coordinator_ =
      std::make_unique<EmbeddingReceiveCoordinator>(
          dp_size_,
          dp_local_tp_size_,
          worker_clients_,
          std::move(endpoint),
          std::chrono::milliseconds(
              MultimodalConfig::get_instance().embedding_receive_timeout_ms()),
          kEmbeddingShutdownTimeout);
}

bool VLMEngine::cancel_embedding_receive(std::string uid,
                                         int64_t deadline_unix_ms) {
  if (options_.instance_role() == InstanceRole::ENCODER) {
    worker_clients_.front()
        ->cancel_embedding_request_async(uid, deadline_unix_ms)
        .via(&folly::InlineExecutor::instance())
        .thenTry([uid](folly::Try<bool> result) {
          if (!result.hasValue() || !result.value()) {
            LOG(WARNING) << "Encoder cancellation unavailable: request_uid="
                         << uid;
          }
        });
    return true;
  }
  return embedding_receive_coordinator_ &&
         embedding_receive_coordinator_->cancel_receive(std::move(uid),
                                                        deadline_unix_ms);
}

bool VLMEngine::notify_embedding_timeout(std::string uid,
                                         uint32_t mm_item_index) {
  return embedding_receive_coordinator_ &&
         embedding_receive_coordinator_->notify_item_timeout(std::move(uid),
                                                             mm_item_index);
}

bool VLMEngine::report_embedding_delivery_async(
    std::vector<EmbeddingTargetReport> reports,
    std::function<void(std::vector<EmbeddingTargetAck>)> done) {
  if (!embedding_receive_coordinator_) {
    return false;
  }
  embedding_receive_coordinator_->report_async(std::move(reports),
                                               std::move(done));
  return true;
}

void VLMEngine::start_embedding_receive(Request& consumer) {
  CHECK(embedding_receive_coordinator_);
  const auto& receive = consumer.state().embedding_receive;
  CHECK(has_remote_embeddings(receive));
  const auto& sequences = consumer.sequences();
  CHECK(!sequences.empty());
  const auto& sequence = sequences.front();
  CHECK(sequence->dp_rank_pinned());
  consumer.set_embedding_receive_state(
      embedding_receive_coordinator_->start(consumer.service_request_id(),
                                            consumer.request_id(),
                                            sequence->dp_rank(),
                                            receive));
}

bool VLMEngine::pull_kv_blocks(const int32_t src_dp_size,
                               const int32_t src_dp_rank,
                               const std::vector<uint64_t>& src_cluster_ids,
                               const std::vector<std::string>& src_addrs,
                               const int32_t dst_dp_rank,
                               const std::vector<KVTransferMapping>& mappings,
                               const std::string& rpc_attempt_id) {
  if (src_dp_size <= 0 || src_dp_rank < 0 || src_dp_rank >= src_dp_size ||
      dst_dp_rank < 0 || static_cast<uint32_t>(dst_dp_rank) >= dp_size_ ||
      src_cluster_ids.empty() || src_addrs.size() != src_cluster_ids.size() ||
      src_cluster_ids.size() % static_cast<size_t>(src_dp_size) != 0 ||
      dp_local_size_ == 0) {
    LOG(ERROR) << "Invalid VLM topology for KV pull";
    return false;
  }
  // src_cluster_ids includes CP, so src_tp_size is the full DP-local width.
  const size_t src_tp_size =
      src_cluster_ids.size() / static_cast<size_t>(src_dp_size);
  if (cp_size_ > 1 && src_tp_size != dp_local_size_) {
    LOG(ERROR) << "VLM CP KV pull requires matching P/D DP-local worker widths";
    return false;
  }
  const auto dst_workers =
      dp_group_worker_indices(static_cast<uint32_t>(dst_dp_rank),
                              dp_size_,
                              dp_local_size_,
                              worker_clients_.size());
  std::vector<bool> results;
  results.reserve(dst_workers.size());
  // CP workers also own a shard of the cache and must participate in P/D
  // transfer. Use the complete DP group stride, not the TP-only subrange.
  for (const uint32_t dst_worker_rank : dst_workers) {
    // get_cache_info emits cluster IDs and addresses in worker-rank order;
    // the PD request preserves that paired order. Do not sort opaque IDs.
    // Preserve existing LLM/VLM global-rank routing when TP widths differ.
    const size_t src_worker_rank =
        static_cast<size_t>(src_dp_rank) * src_tp_size +
        dst_worker_rank % src_tp_size;
    results.push_back(worker_clients_[dst_worker_rank]->pull_kv_blocks(
        src_cluster_ids[src_worker_rank],
        src_addrs[src_worker_rank],
        mappings,
        rpc_attempt_id));
  }

  for (bool result : results) {
    if (!result) {
      return false;
    }
  }
  return true;
}

HostTransferDispatch VLMEngine::transfer_kv_blocks(
    const uint32_t dp_rank,
    const RoutedTransferBatch& batch) {
  return dispatch_host_transfer(worker_clients_,
                                dp_rank,
                                dp_size_,
                                dp_local_size_,
                                store_worker_by_dp_,
                                token_stripe_by_local_rank_,
                                batch);
}

void VLMEngine::transfer_kv_blocks(const uint32_t dp_rank,
                                   const uint64_t batch_id,
                                   const RoutedTransferBatch& batch) {
  register_host_restore(worker_clients_,
                        dp_rank,
                        dp_size_,
                        dp_local_size_,
                        batch_id,
                        batch,
                        token_stripe_by_local_rank_);
}

void VLMEngine::prefetch_from_storage(
    const uint32_t dp_rank,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done) {
  const auto worker_indices = storage_worker_indices(
      dp_rank, worker_clients_.size(), store_worker_by_dp_);
  dispatch_storage_prefetch(worker_clients_,
                            worker_indices,
                            std::move(request),
                            options_.prefetch_batch_size(),
                            options_.prefetch_timeout(),
                            std::move(stop_requested),
                            std::move(done));
}

folly::SemiFuture<std::vector<uint8_t>> VLMEngine::probe_from_storage(
    const uint32_t dp_rank,
    const std::vector<BlockTransferInfo>& blocks) {
  const auto worker_indices = storage_worker_indices(
      dp_rank, worker_clients_.size(), store_worker_by_dp_);
  return dispatch_storage_probe(
      worker_clients_, worker_indices, blocks, options_.prefetch_timeout());
}

void VLMEngine::get_cache_info(std::vector<uint64_t>& cluster_ids,
                               std::vector<std::string>& addrs,
                               std::vector<uint16_t>& ports) {
  cluster_ids.reserve(worker_clients_num_);
  addrs.reserve(worker_clients_num_);
  ports.reserve(worker_clients_num_);
  for (size_t worker_rank = 0; worker_rank < worker_clients_num_;
       ++worker_rank) {
    uint64_t cluster_id = 0;
    std::string addr;
    uint16_t port = 0;
    worker_clients_[worker_rank]->get_cache_info(cluster_id, addr, port);
    cluster_ids.emplace_back(cluster_id);
    addrs.emplace_back(std::move(addr));
    ports.emplace_back(port);
  }
}

bool VLMEngine::link_cluster(const std::vector<uint64_t>& cluster_ids,
                             const std::vector<std::string>& addrs,
                             const std::vector<uint16_t>& ports,
                             const int32_t src_dp_size,
                             const int32_t src_kv_split_size) {
  const int32_t src_world_size = static_cast<int32_t>(cluster_ids.size());
  if (src_dp_size <= 0 || src_kv_split_size <= 0 || src_world_size <= 0 ||
      src_world_size % src_dp_size != 0 ||
      (src_world_size / src_dp_size) % src_kv_split_size != 0 ||
      addrs.size() != cluster_ids.size() ||
      ports.size() != cluster_ids.size()) {
    LOG(ERROR) << "Invalid source topology for cache layout negotiation.";
    return false;
  }

  // Every D worker negotiates with all P workers. Logical shard intersection
  // determines which edges carry bytes; modulo TP routing cannot represent
  // non-integer TP changes or KV-head replication.
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (size_t worker_rank = 0; worker_rank < worker_clients_num_;
       ++worker_rank) {
    std::vector<uint64_t> target_cluster_ids;
    std::vector<std::string> target_addrs;
    std::vector<uint16_t> target_ports;
    target_cluster_ids.reserve(static_cast<size_t>(src_world_size));
    target_addrs.reserve(static_cast<size_t>(src_world_size));
    target_ports.reserve(static_cast<size_t>(src_world_size));
    for (int32_t source_rank = 0; source_rank < src_world_size; ++source_rank) {
      target_cluster_ids.emplace_back(cluster_ids[source_rank]);
      target_addrs.emplace_back(addrs[source_rank]);
      target_ports.emplace_back(ports[source_rank]);
    }

    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    threadpool_->schedule([this,
                           promise = std::move(promise),
                           worker_rank,
                           target_cluster_ids = std::move(target_cluster_ids),
                           target_addrs = std::move(target_addrs),
                           target_ports = std::move(target_ports)]() mutable {
      promise.setValue(worker_clients_[worker_rank]->link_cluster(
          target_cluster_ids, target_addrs, target_ports));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Link cluster failed.";
      return false;
    }
  }
  return true;
}

bool VLMEngine::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                               const std::vector<std::string>& addrs,
                               const std::vector<uint16_t>& ports,
                               const int32_t src_dp_size,
                               const int32_t src_kv_split_size) {
  const int32_t src_world_size = static_cast<int32_t>(cluster_ids.size());
  if (src_dp_size <= 0 || src_kv_split_size <= 0 || src_world_size <= 0 ||
      src_world_size % src_dp_size != 0 ||
      (src_world_size / src_dp_size) % src_kv_split_size != 0 ||
      addrs.size() != cluster_ids.size() ||
      ports.size() != cluster_ids.size()) {
    LOG(ERROR) << "Invalid source topology for cache unlink.";
    return false;
  }

  // Symmetric to link_cluster: close every negotiated source edge.
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (size_t worker_rank = 0; worker_rank < worker_clients_num_;
       ++worker_rank) {
    std::vector<uint64_t> target_cluster_ids;
    std::vector<std::string> target_addrs;
    std::vector<uint16_t> target_ports;
    target_cluster_ids.reserve(static_cast<size_t>(src_world_size));
    target_addrs.reserve(static_cast<size_t>(src_world_size));
    target_ports.reserve(static_cast<size_t>(src_world_size));
    for (int32_t source_rank = 0; source_rank < src_world_size; ++source_rank) {
      target_cluster_ids.emplace_back(cluster_ids[source_rank]);
      target_addrs.emplace_back(addrs[source_rank]);
      target_ports.emplace_back(ports[source_rank]);
    }

    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    threadpool_->schedule([this,
                           promise = std::move(promise),
                           worker_rank,
                           target_cluster_ids = std::move(target_cluster_ids),
                           target_addrs = std::move(target_addrs),
                           target_ports = std::move(target_ports)]() mutable {
      promise.setValue(worker_clients_[worker_rank]->unlink_cluster(
          target_cluster_ids, target_addrs, target_ports));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Unlink cluster failed.";
      return false;
    }
  }
  return true;
}

}  // namespace xllm
