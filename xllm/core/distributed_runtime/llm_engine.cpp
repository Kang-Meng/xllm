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

#include "llm_engine.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "common/device_monitor.h"
#include "common/interruption_bus.h"
#include "common/metrics.h"
#include "common/options.h"
#include "core/common/global_flags.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/eplb/eplb_utils.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/platform/platform.h"
#include "framework/block/block_utils.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "framework/model/mtp_utils.h"
#include "framework/model_loader.h"
#include "framework/parallel_state/linear_attention_parallel.h"
#include "models/model_registry.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/llm_worker_impl.h"
#include "runtime/params_utils.h"
#include "runtime/prefill_layerwise_eligibility.h"
#include "runtime/worker.h"
#include "server/xllm_server_registry.h"
#include "util/env_var.h"
#include "util/pretty_print.h"
#include "util/tensor_helper.h"
#include "util/utils.h"

namespace xllm {
namespace {

bool contains_graph_warmup(const std::vector<ForwardInput>& inputs) {
  return std::any_of(
      inputs.begin(), inputs.end(), [](const ForwardInput& input) {
        return input.input_params.meta.is_graph_warmup;
      });
}

bool contains_graph_warmup(const std::vector<Batch>& batches) {
  for (const Batch& batch : batches) {
    const std::vector<Sequence*> sequences = batch.get_sequences();
    if (std::any_of(sequences.begin(), sequences.end(), [](Sequence* sequence) {
          return sequence != nullptr && sequence->is_graph_warmup();
        })) {
      return true;
    }
  }
  return false;
}

}  // namespace

// Extra weight pages reserved for mapping/alignment overhead.

LLMEngine::LLMEngine(const runtime::Options& options,
                     std::shared_ptr<DistManager> dist_manager)
    : options_(options), dist_manager_(dist_manager) {
  InterruptionBus::get_instance().subscribe([this](bool interrupted) {
    this->layer_forward_interrupted_ = interrupted;
  });
  auto master_node_addr = options.master_node_addr().value_or("");
  CHECK(!master_node_addr.empty())
      << " LLM need to set master node addr, Please set --master_node_addr.";
  const auto& devices = options_.devices();
  // initialize device monitor
  DeviceMonitor::get_instance().initialize(devices);
  CHECK_GT(devices.size(), 0) << "At least one device is required";

  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  const auto device_type = devices[0].type();
  for (const auto device : devices) {
    CHECK_EQ(device.type(), device_type)
        << "All devices should be the same type";
#if defined(USE_NPU)
    FLAGS_enable_atb_comm_multiprocess =
        options.enable_offline_inference() || (options.nnodes() > 1);
#endif
  }

  // setup all workers and create worker clients in nnode_rank=0 engine side.
  setup_workers(options);

  init_worker_topology();

  // create ThreadPool for link cluster
  link_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/worker_clients_num_,
      /*cpu_binding=*/false,
      /*pool_name=*/"LLMEngine.link");

  process_group_test();

  // init thread pool
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/16,
      /*cpu_binding=*/false,
      /*pool_name=*/"LLMEngine.forward_input");
}

LLMEngine::LLMEngine(runtime::Options options,
                     std::vector<std::shared_ptr<WorkerClient>> worker_clients)
    : options_(std::move(options)), worker_clients_(std::move(worker_clients)) {
  init_worker_topology();
}

void LLMEngine::init_worker_topology() {
  CHECK_GT(options_.dp_size(), 0);
  CHECK_GT(options_.cp_size(), 0);
  dp_size_ = static_cast<uint32_t>(options_.dp_size());
  cp_size_ = static_cast<uint32_t>(options_.cp_size());
  CHECK_LE(worker_clients_.size(), std::numeric_limits<uint32_t>::max());
  worker_clients_num_ = static_cast<uint32_t>(worker_clients_.size());
  CHECK(worker_clients_num_ > 0 || options_.node_rank() > 0);
  CHECK_EQ(worker_clients_num_ % dp_size_, 0U);
  dp_local_size_ = worker_clients_num_ / dp_size_;
  // MLU and NPU model-side CP both use orthogonal CP x attention-TP, so the
  // DP-local TP width is divided by CP.
  CHECK_EQ(dp_local_size_ % cp_size_, 0U);
  dp_local_tp_size_ = dp_local_size_ / cp_size_;
  dp_batch_embedding_ids_.resize(dp_size_);
  dp_batch_request_ids_.resize(dp_size_);
  dp_batch_generations_.resize(dp_size_, 0);
  init_host_restore_threadpool(options_, dp_local_size_);
}

runtime::DecodeGraphWarmupConfig LLMEngine::decode_graph_warmup_config() const {
  return build_decode_graph_warmup_config(options_);
}

void LLMEngine::process_group_test() {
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
    // scenarios where network latency may require a longer timeout period.
    const int timeout_seconds = util::get_process_group_test_timeout_seconds();
    folly::collectAll(futures)
        .within(std::chrono::seconds(timeout_seconds))
        .get();
  }
#endif
}

bool LLMEngine::init(MasterStatus master_status) {
  if (!init_model(master_status)) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }

  init_eplb_manager();

  auto kv_cache_cap = estimate_kv_cache_capacity();

  if (!allocate_kv_cache(kv_cache_cap)) {
    LOG(ERROR) << "Failed to initialize kv cache";
    return false;
  } else {
    LOG(INFO) << "Successfully initialized kv cache";
  }

  return true;
}

void LLMEngine::init_eplb_manager() {
  if (!::xllm::EPLBConfig::get_instance().enable_eplb()) {
    return;
  }

  CHECK(eplb_manager_ == nullptr) << "EPLB manager is already initialized.";
  const int32_t num_layers = args_.n_layers() - args_.first_k_dense_replace();
  const int32_t num_experts = args_.n_routed_experts();
  const int32_t worker_num = static_cast<int32_t>(worker_clients_num_);
  const int32_t eplb_device_num =
      eplb::effective_device_num(worker_num, options_.ep_size());
  eplb_manager_ =
      std::make_unique<EplbManager>(num_layers, eplb_device_num, num_experts);
}

bool LLMEngine::init_model(MasterStatus master_status) {
  const std::string& model_path = options_.model_path();
  auto model_loader = ModelLoader::create(model_path);
  LOG(INFO) << "Initializing model from: " << model_path;

  args_ = model_loader->model_args();
  ModelRegistry::configure_mtp_args(
      args_,
      options_.speculative_algorithm(),
      options_.is_draft_engine(),
      ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl()));
  linear_attention_policy_ =
      ModelRegistry::get_linear_attention_policy(args_.model_type());
  const std::optional<std::string> linear_kv_split_error =
      validate_linear_attention_kv_split(
          args_,
          linear_attention_policy_,
          ParallelConfig::get_instance().kv_split_size_effective());
  CHECK(!linear_kv_split_error.has_value()) << linear_kv_split_error.value();
  configure_prefix_cache(options_);
  quant_args_ = model_loader->quant_args();

  if (options_.num_speculative_tokens() > 0 &&
      SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm()) &&
      is_glm5_next_target_model(args_)) {
    args_.num_speculative_tokens(options_.num_speculative_tokens());
  }
  // Block-diffusion targets (DFlash2/DSpark) run spec-verify batches of
  // (num_speculative_tokens + 1) rows per sequence. Mirror the
  // WorkerImpl::init_model sync so engine-form deployments that read
  // ModelArgs (e.g. the C++ model impl sizing the MegaMoE communication
  // capacity) see the live width as well.
  if (options_.enable_speculative_decode() &&
      SpeculativeConfig::is_block_diffusion_algorithm(
          options_.speculative_algorithm()) &&
      !options_.is_draft_engine()) {
    args_.num_speculative_tokens(options_.num_speculative_tokens());
  }

  // A draft engine is fed token ids and detokenized by the target, so it
  // shares the target vocabulary and loads no tokenizer of its own.
  if (!options_.is_draft_engine()) {
    tokenizer_ = model_loader->tokenizer();
    CHECK(tokenizer_ != nullptr);
    tokenizer_args_ = model_loader->tokenizer_args();
  }

  // compute the number of local kv heads and head dim
  const uint32_t world_size = dp_local_tp_size_;
  const int64_t n_heads = args_.n_heads();
  const int64_t n_kv_heads = args_.n_kv_heads().value_or(n_heads);
  n_local_kv_heads_ = std::max<int64_t>(1, n_kv_heads / world_size);
  n_local_q_heads_ = std::max<int64_t>(1, n_heads / world_size);
  head_dim_ = args_.head_dim();
  dtype_ = util::parse_dtype(args_.dtype(), options_.devices()[0]);
  // For qwen3_next hybrid attention.
  if (has_linear_attention_layers(args_)) {
    const int64_t head_tp_size = linear_head_tp_size(
        linear_attention_policy_, world_size, options_.cp_size());
    const int64_t linear_n_k_heads = args_.linear_num_key_heads();
    const int64_t linear_n_v_heads = args_.linear_num_value_heads();
    n_local_linear_k_heads_ =
        std::max<int64_t>(1, linear_n_k_heads / head_tp_size);
    n_local_linear_v_heads_ =
        std::max<int64_t>(1, linear_n_v_heads / head_tp_size);
  }
  // key + value for all layers
  LOG(INFO) << "Block info, block_size: " << options_.block_size()
            << ", n_local_kv_heads: " << n_local_kv_heads_
            << ", head_dim: " << head_dim_ << ", n_layers: " << args_.n_layers()
            << ", dtype: " << dtype_
            << ", kv_cache_dtype: " << options_.kv_cache_dtype();

  if (tokenizer_ != nullptr) {
    const int64_t tokenizer_vocab_size = tokenizer_->vocab_size();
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
        master_status));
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

KVCacheCapacity LLMEngine::estimate_kv_cache_capacity() {
  if (util::is_deepseek_v4_model_type(args_.model_type())) {
    CHECK_EQ(ParallelConfig::get_instance().kv_split_size_effective(), 1)
        << "DSV4 grouped cache allocation does not support KV split.";
  }
  const KVCacheConfig& cache_config = KVCacheConfig::get_instance();
  const int32_t prefill_buffers = cache_config.prefill_layerwise_num_buffers();
  const PrefillLayerwiseEligibility layerwise_eligibility =
      build_prefill_layerwise_eligibility(
          options_,
          args_.model_type(),
          ModelConfig::get_instance().model_impl());
  // The external draft engine shares the workers but owns no layerwise cache.
  // Its target engine performs the single combined allocation.
  const bool target_configures_layerwise =
      prefill_buffers > 0 && !options_.is_draft_engine();
  if (target_configures_layerwise) {
    CHECK(layerwise_eligibility.supported())
        << layerwise_eligibility.error().value();
    CHECK_LE(prefill_buffers, args_.n_layers());
  }
  const int32_t active_prefill_buffers =
      target_configures_layerwise ? prefill_buffers : 0;
  const int64_t max_cache_size = options_.max_cache_size();
  const double max_memory_utilization = options_.max_memory_utilization();

  int64_t cache_size_in_bytes = std::numeric_limits<int64_t>::max();

  std::vector<folly::SemiFuture<std::tuple<int64_t, int64_t>>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->estimate_kv_cache_capacity_async());
  }

  auto results = folly::collectAll(futures).get();
  for (size_t i = 0; i < results.size(); ++i) {
    if (!results[i].hasValue()) {
      LOG(ERROR) << "Failed to estimate kv cache capacity for worker: " << i;
      continue;
    }

    auto [available_memory, total_memory] = results[i].value();
    LOG(INFO) << "worker #" << i
              << ": available memory: " << readable_size(available_memory)
              << ", total memory: " << readable_size(total_memory)
              << ". Using max_memory_utilization: " << max_memory_utilization
              << ", max_cache_size: " << readable_size(max_cache_size);
    GAUGE_SET(weight_size_in_kilobytes,
              (total_memory - available_memory) / 1024);
    GAUGE_SET(total_memory_size_in_kilobytes, total_memory / 1024);
    // apply memory cap from config if it is set
    if (max_memory_utilization < 1.0) {
      const int64_t buffer_memory =
          total_memory * (1.0 - max_memory_utilization);
      available_memory -= buffer_memory;
    }
    if (max_cache_size > 0) {
      available_memory = std::min(available_memory, max_cache_size);
    }
    cache_size_in_bytes = std::min(cache_size_in_bytes, available_memory);
  }

  KVCacheEstimateOptions estimate_options;
  estimate_options.dtype = dtype_;
  estimate_options.kv_cache_dtype = options_.kv_cache_dtype();
  estimate_options.indexer_cache_dtype =
      ::xllm::KVCacheConfig::get_instance().indexer_cache_dtype();
  estimate_options.cache_size_in_bytes = cache_size_in_bytes;
  estimate_options.block_size = options_.block_size();
  estimate_options.world_size = dp_local_tp_size_;
  estimate_options.n_local_kv_heads = n_local_kv_heads_;
  estimate_options.n_local_linear_k_heads = n_local_linear_k_heads_;
  estimate_options.n_local_linear_v_heads = n_local_linear_v_heads_;
  estimate_options.max_seqs_per_batch =
      static_cast<int64_t>(options_.max_seqs_per_batch());
  estimate_options.max_concurrent_requests = static_cast<int64_t>(
      ::xllm::ServiceConfig::get_instance().max_concurrent_requests());
  estimate_options.num_speculative_tokens =
      static_cast<int64_t>(options_.num_speculative_tokens());
  estimate_options.max_tokens_per_batch =
      static_cast<int64_t>(options_.max_tokens_per_batch());
  estimate_options.max_tokens_per_chunk_for_prefill =
      static_cast<int64_t>(options_.max_tokens_per_chunk_for_prefill());
  estimate_options.max_linear_state_cache_slots =
      options_.max_linear_state_cache_slots();
  estimate_options.is_draft_engine = options_.is_draft_engine();
  estimate_options.enable_chunked_prefill = options_.enable_chunked_prefill();
  estimate_options.enable_schedule_overlap = options_.enable_schedule_overlap();
  estimate_options.enable_prefix_cache = options_.enable_prefix_cache();
  estimate_options.enable_disagg_pd = options_.enable_disagg_pd();
  estimate_options.instance_role = options_.instance_role();
  estimate_options.prefill_layerwise_num_buffers = active_prefill_buffers;
  estimate_options.prefill_layerwise_host_memory_bytes =
      active_prefill_buffers > 0
          ? cache_config.prefill_layerwise_host_memory_bytes()
          : 0;
  estimate_options.dp_size = options_.dp_size();
  estimate_options.enable_dp_fair_token_budget =
      ::xllm::SchedulerConfig::get_instance().enable_dp_fair_token_budget();
  if (options_.enable_mtp_draft_body_tp1() && options_.is_draft_engine()) {
    estimate_options.world_size = 1;
    estimate_options.n_local_kv_heads =
        args_.n_kv_heads().value_or(args_.n_heads());
    estimate_options.n_local_linear_k_heads = args_.linear_num_key_heads();
    estimate_options.n_local_linear_v_heads = args_.linear_num_value_heads();
  }
  estimate_options.layerwise_split_size =
      options_.is_draft_engine()
          ? 1
          : ParallelConfig::get_instance().layerwise_split_size();

  KVCacheCapacity kv_cache_cap =
      ::xllm::estimate_kv_cache_capacity(args_, estimate_options);
  if (!options_.is_draft_engine() &&
      cache_config.decode_dsa_host_memory_gb() > 0) {
#if defined(USE_NPU)
    const auto& parallel = ParallelConfig::get_instance();
    CHECK(options_.instance_role() == InstanceRole::DECODE &&
          options_.enable_disagg_pd() &&
          options_.kv_cache_transfer_mode() == "PUSH")
        << "Decode DSA Host KV requires a Decode rank using PD PUSH: role="
        << options_.instance_role().to_string()
        << ", enable_disagg_pd=" << options_.enable_disagg_pd()
        << ", transfer_mode=" << options_.kv_cache_transfer_mode();
    const std::string& model_impl = ModelConfig::get_instance().model_impl();
    CHECK(ModelConfig::is_python_model_impl(model_impl) &&
          args_.model_type() == "glm_moe_dsa" && args_.kv_lora_rank() == 512 &&
          args_.qk_rope_head_dim() == 64 && args_.index_kpool() == 1 &&
          !args_.index_kpool_compress() && dtype_ == torch::kBFloat16 &&
          options_.kv_cache_dtype() == "auto" && options_.block_size() == 128)
        << "Decode DSA Host KV requires Python glm_moe_dsa BF16 page128: "
           "model_impl="
        << model_impl << ", model_type=" << args_.model_type()
        << ", dtype=" << dtype_
        << ", kv_cache_dtype=" << options_.kv_cache_dtype()
        << ", block_size=" << options_.block_size();
    CHECK(options_.cp_size() == 1 && parallel.kv_split_size_effective() == 1 &&
          parallel.layerwise_split_size() == 1)
        << "Decode DSA Host KV requires unsharded Decode KV: cp_size="
        << options_.cp_size()
        << ", kv_split=" << parallel.kv_split_size_effective()
        << ", layerwise_split=" << parallel.layerwise_split_size();
    CHECK(!options_.enable_sleep_mode() && !options_.enable_kvcache_store() &&
          options_.host_blocks_factor() == 0 && active_prefill_buffers == 0)
        << "Decode DSA Host KV conflicts with sleep mode or another Host KV "
           "tier: enable_sleep_mode="
        << options_.enable_sleep_mode()
        << ", enable_kvcache_store=" << options_.enable_kvcache_store()
        << ", host_blocks_factor=" << options_.host_blocks_factor()
        << ", prefill_layerwise_num_buffers=" << active_prefill_buffers;
    CHECK(options_.num_speculative_tokens() == 0 ||
          SpeculativeConfig::draft_manages_own_kv_shape(
              options_.speculative_algorithm()))
        << "Decode DSA Host KV requires an independent draft KV layout.";
    apply_decode_dsa_host_budget(
        kv_cache_cap,
        cache_config.decode_dsa_host_memory_bytes(),
        runtime::get_dsa_decode_selection_rows(options_));
#else
    LOG(FATAL) << "Decode DSA Host KV requires an NPU build.";
#endif
  }
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            kv_cache_cap.cache_size_in_bytes() / 1024);

  for (auto& device : options_.devices()) {
    DeviceMonitor::get_instance().set_total_kv_cache_memory(
        device.index(), kv_cache_cap.cache_size_in_bytes());
    DeviceMonitor::get_instance().set_total_activation_memory(device.index());
  }

  return kv_cache_cap;
}

bool LLMEngine::allocate_kv_cache(const KVCacheCapacity& kv_cache_cap) {
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();

  LOG(INFO) << "kv cache capacity: "
            << readable_size(kv_cache_cap.cache_size_in_bytes())
            << ", blocks: " << kv_cache_cap.n_blocks()
            << ", slot_size: " << kv_cache_cap.slot_size()
            << ", index_slot_size: " << kv_cache_cap.index_slot_size()
            << ", indexer_layers: " << kv_cache_cap.num_indexer_layers()
            << ", scale_slot_size: " << kv_cache_cap.scale_slot_size()
            << ", linear_slot_size: " << kv_cache_cap.linear_slot_size()
            << ", linear_blocks: " << kv_cache_cap.num_linear_state_blocks()
            << ", state_slots: "
            << ((has_linear_attention_layers(args_) ||
                 kv_cache_cap.kpool_tail_slot_size() > 0)
                    ? kv_cache_cap.num_linear_state_blocks()
                    : 0)
            << ", gdn_state_bytes: "
            << readable_size(kv_cache_cap.num_linear_attention_layers() *
                             kv_cache_cap.linear_slot_size())
            << ", kpool_state_bytes: "
            << readable_size(kv_cache_cap.num_indexer_layers() *
                             kv_cache_cap.kpool_tail_slot_size())
            << ", max_linear_state_cache_slots: "
            << options_.max_linear_state_cache_slots()
            << ", reserved_state_bytes: "
            << readable_size(kv_cache_cap.linear_cache_size_in_bytes())
            << ", n_layers: " << kv_cache_cap.n_layers()
            << ", kv_cache_dtype: " << options_.kv_cache_dtype();

  CHECK(kv_cache_cap.n_blocks() > 0 || kv_cache_cap.swa_count() > 0)
      << "no memory for kv cache";
  const int32_t block_size = static_cast<int32_t>(kv_cache_cap.block_size());
  const bool has_gdn_state = has_linear_attention_layers(args_);
  const bool has_kpool_state = kv_cache_cap.kpool_tail_slot_size() > 0;
  const bool enable_state_cache = has_gdn_state || has_kpool_state;
  // Validate host offload before constructing block managers or asking workers
  // to allocate potentially large pinned host tensors.
  const KVCacheShape kv_cache_shape(
      kv_cache_cap,
      args_,
      dp_local_tp_size_,
      linear_head_tp_size(
          linear_attention_policy_, dp_local_tp_size_, options_.cp_size()));
  const int32_t kv_split_size_eff =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
  const std::optional<std::string> host_cache_error =
      validate_host_cache_options(build_host_cache_validation_options(
          options_, args_, kv_cache_shape, kv_cache_cap, kv_split_size_eff));
  if (host_cache_error.has_value()) {
    LOG(FATAL) << *host_cache_error;
  }

  // init kv cache for each worker
  kv_cache_shape.print_shapes();

  // initialize block manager
  BlockManagerPool::Options options;
  options.num_blocks(kv_cache_cap.n_blocks())
      .hasher_type(mtp_hasher_type(BlockHasherType::TEXT,
                                   options_.num_speculative_tokens(),
                                   options_.speculative_algorithm()))
      .block_size(fold_kv_cache_block_size(block_size, kv_split_size_eff))
      .host_num_blocks(kv_cache_cap.n_blocks() * options_.host_blocks_factor())
      .enable_linear_state(enable_state_cache)
      .enable_prefix_cache(options_.enable_prefix_cache())
      .enable_disagg_pd(options_.enable_disagg_pd())
      .enable_kvcache_store(options_.enable_kvcache_store())
      .prefetch_batch_size(options_.prefetch_batch_size())
      .prefetch_valid_blocks_per_batch(
          options_.prefetch_valid_blocks_per_batch())
      .num_layers(args_.n_layers())
      .slot_size(kv_cache_cap.slot_size())
      .model_id(options_.model_id())
      .server_idx(options_.server_idx())
      .is_draft_engine(options_.is_draft_engine())
      .max_seqs_per_batch(options_.max_seqs_per_batch())
      .num_speculative_tokens(options_.num_speculative_tokens())
      .num_embedding_blocks(
          static_cast<uint32_t>(kv_cache_shape.key_cache_shape()[0]))
      .instance_is_decode(options_.instance_role() == InstanceRole::DECODE)
      .enable_schedule_overlap(options_.enable_schedule_overlap());
  if (enable_state_cache) {
    // The unified state slot pool spans all physical slots [0, N); it can
    // contain GDN state and KPool tail state.
    options.linear_state_num_slots(
        static_cast<int32_t>(kv_cache_cap.num_linear_state_blocks()));
  }
  configure_dsv4_block_manager_options(
      args_, options, kv_cache_cap, options_.max_tokens_per_batch());

  kv_cache_manager_ = create_kv_cache_manager(
      options, options_, kv_cache_cap, has_gdn_state, this, dp_size_);

  // init kv cache for each worker in parallel
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  if (options_.instance_role() == InstanceRole::DEFAULT) {
    for (auto& worker : worker_clients_) {
      futures.push_back(worker->allocate_kv_cache_async(kv_cache_shape));
    }
  } else {
    for (auto& worker : worker_clients_) {
      futures.push_back(
          worker->allocate_kv_cache_with_transfer_async(kv_cache_shape));
    }
  }
  // wait for all futures to complete
  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  if (!options_.is_draft_engine()) {
    if (!options.manager_types().empty()) {
      LOG(INFO) << "KV token capacity: N/A (grouped cache)";
    } else {
      const auto free_blocks_per_dp = kv_cache_manager_->num_free_blocks();
      const int64_t kv_block_size = kv_cache_manager_->block_size();
      for (size_t dp_rank = 0; dp_rank < free_blocks_per_dp.size(); ++dp_rank) {
        const int64_t token_capacity =
            static_cast<int64_t>(free_blocks_per_dp[dp_rank]) * kv_block_size;
        // Block size already includes KV splitting. This is a DP-level
        // slot upper bound; sequence tails and other state can limit admission.
        LOG(INFO) << "KV token capacity: dp_rank=" << dp_rank
                  << ", kv_split_size=" << kv_split_size_eff
                  << ", estimated_kv_token_capacity=" << token_capacity
                  << " (upper bound)";
      }
    }
  }

  return true;
}

bool LLMEngine::pull_kv_blocks(const int32_t src_dp_size,
                               const int32_t src_dp_rank,
                               const std::vector<uint64_t>& src_cluster_ids,
                               const std::vector<std::string>& src_addrs,
                               const int32_t dst_dp_rank,
                               const std::vector<KVTransferMapping>& mappings) {
  int32_t src_world_size = src_cluster_ids.size();
  int32_t src_tp_size = src_world_size / src_dp_size;
  int32_t dst_world_size = options_.nnodes();
  int32_t dst_tp_size = dst_world_size / dp_size_;

  std::vector<bool> results;
  results.reserve(dst_tp_size);
  // Pull the KV cache for all workers in the current DP rank.
  for (size_t tp_rank = 0; tp_rank < dst_tp_size; ++tp_rank) {
    int32_t dst_worker_rank = dst_dp_rank * dst_tp_size + tp_rank;
    // Determine the ranks of the remote workers connected to the current
    // worker.
    int32_t src_dp_worker_rank = dst_worker_rank % src_tp_size;
    int32_t src_worker_rank = src_dp_rank * src_tp_size + src_dp_worker_rank;
    results.push_back(worker_clients_[dst_worker_rank]->pull_kv_blocks(
        src_cluster_ids[src_worker_rank],
        src_addrs[src_worker_rank],
        mappings));
  }

  for (bool result : results) {
    if (!result) {
      return false;
    }
  }
  return true;
}

std::vector<folly::SemiFuture<uint32_t>> LLMEngine::transfer_kv_blocks(
    const uint32_t dp_rank,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto worker_indices = dp_group_worker_indices(
      dp_rank, dp_size_, dp_local_size_, worker_clients_.size());
  std::vector<folly::SemiFuture<uint32_t>> futures;
  futures.reserve(worker_indices.size());
  for (const uint32_t worker_rank : worker_indices) {
    futures.emplace_back(
        worker_clients_[worker_rank]->transfer_kv_blocks(block_transfer_info));
  }
  return futures;
}

void LLMEngine::transfer_kv_blocks(
    const uint32_t dp_rank,
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const auto worker_indices = dp_group_worker_indices(
      dp_rank, dp_size_, dp_local_size_, worker_clients_.size());
  register_host_restore(
      worker_clients_, worker_indices, batch_id, block_transfer_info);
}

void LLMEngine::prefetch_from_storage(
    const uint32_t dp_rank,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done) {
  const auto worker_indices = dp_group_worker_indices(
      dp_rank, dp_size_, dp_local_size_, worker_clients_.size());
  dispatch_storage_prefetch(worker_clients_,
                            worker_indices,
                            std::move(request),
                            options_.prefetch_batch_size(),
                            options_.prefetch_timeout(),
                            std::move(stop_requested),
                            std::move(done));
}

void LLMEngine::get_cache_info(std::vector<uint64_t>& cluster_ids,
                               std::vector<std::string>& addrs,
                               std::vector<uint16_t>& ports) {
  // MUSA prefill context parallelism leaves the complete KV cache (and the
  // final recurrent state) on the last CP rank of each DP replica; earlier
  // ranks hold only their own row range. Publish one worker per DP x (last CP
  // rank x tp) so a peer PULLs from a full-KV owner and sees a TP-only layout,
  // matching pull_kv_blocks which indexes the source list by [dp][tp].
  const bool kv_complete_on_last_cp_rank =
      Platform::is_musa() && cp_size_ > 1 &&
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective() == 1;
  if (kv_complete_on_last_cp_rank) {
    const size_t published_workers = worker_clients_num_ / cp_size_;
    cluster_ids.reserve(published_workers);
    addrs.reserve(published_workers);
    ports.reserve(published_workers);
    for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      const uint32_t base_worker =
          dp_rank * dp_local_size_ + (cp_size_ - 1) * dp_local_tp_size_;
      for (uint32_t tp_rank = 0; tp_rank < dp_local_tp_size_; ++tp_rank) {
        const size_t worker_rank = base_worker + tp_rank;
        uint64_t cluster_id = 0;
        std::string addr;
        uint16_t port = 0;
        worker_clients_[worker_rank]->get_cache_info(cluster_id, addr, port);
        cluster_ids.emplace_back(cluster_id);
        addrs.emplace_back(std::move(addr));
        ports.emplace_back(port);
      }
    }
    return;
  }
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

bool LLMEngine::link_cluster(const std::vector<uint64_t>& cluster_ids,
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
    link_threadpool_->schedule(
        [this,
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

bool LLMEngine::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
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
    link_threadpool_->schedule(
        [this,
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

ForwardOutput LLMEngine::step(std::vector<Batch>& batch) {
  if (worker_clients_.empty()) {
    // empty worker, return
    return {};
  }
  Timer timer;
  DCHECK(dp_size_ == batch.size())
      << "Split DP batch failed with dp_size as " << dp_size_
      << " and actual batch size as " << batch.size() << ".";

  auto forward_inputs = prepare_inputs(batch);
  const bool is_graph_warmup = contains_graph_warmup(forward_inputs);
  int64_t dispatched_activation_token = -1;
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    CHECK(!forward_inputs.empty());
    dispatched_activation_token =
        forward_inputs.front().input_params.expert.eplb_info.activation_token;
    for (const ForwardInput& input : forward_inputs) {
      CHECK_EQ(input.input_params.expert.eplb_info.activation_token,
               dispatched_activation_token)
          << "EPLB activation token must be identical across DP inputs.";
    }
    if (options_.enable_schedule_overlap()) {
      pending_eplb_activation_tokens_.push_back(dispatched_activation_token);
    }
  }
  DCHECK(dp_size_ == forward_inputs.size())
      << "The processed forward inputs size " << forward_inputs.size()
      << " is not equal to dp size " << dp_size_ << ".";

  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_num_);

  // Engine sends full global tokens; model-side CP shards inside the worker.
  for (auto worker_rank = 0; worker_rank < worker_clients_num_; ++worker_rank) {
    const int32_t dp_rank = worker_rank / dp_local_size_;
    futures.emplace_back(worker_clients_[worker_rank]->step_remote_async(
        forward_inputs[dp_rank]));
  }

  // wait for the all future to complete
  auto results = folly::collectAll(futures).get();

  DCHECK_EQ(dp_size_, worker_clients_num_ / dp_local_size_);
  // Every worker must have produced a value before EPLB consumes all results
  // and before promotions are committed to the shared prefix cache below; an
  // interrupted or failed worker must not reach those non-reversible steps.
  for (uint32_t worker_rank = 0; worker_rank < worker_clients_num_;
       ++worker_rank) {
    if (!results[worker_rank].hasValue() || !results[worker_rank].value()) {
      LOG(FATAL) << "Failed to execute model, result has no value";
    }
  }
  // Interruption is reported per dp group via its driver worker's output.
  for (uint32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    const uint32_t worker_begin = dp_rank * dp_local_size_;
    const auto& result = results[worker_begin].value();
    if (result.value().outputs.empty() && layer_forward_interrupted_) {
      throw ForwardInterruptedException();
    }
  }

  if (::xllm::EPLBConfig::get_instance().enable_eplb() &&
      !options_.enable_schedule_overlap() && !is_graph_warmup) {
    process_eplb_data(results, dispatched_activation_token);
  }

  size_t dp_rank = 0;
  for (auto worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += dp_local_size_) {
    auto result = results[worker_rank].value();
    // if src_seq_idxes is not empty, skip sample output processing and
    // process beam search output instead
    if (result.value().src_seq_idxes.size() == 0) {
      // set second input param enable_schedule_overlap to false,
      // if it's not enabled, process_sample_output will append the real
      // token, if it's enabled, this false here will append the fake token in
      // process_sample_output
      batch[dp_rank].process_sample_output(result.value(), false);
    } else {
      batch[dp_rank].process_beam_search_output(result.value(), false);
    }
    // Keep Batch::sequences_ aligned with SequencesGroup after beam updates.
    batch[dp_rank].refresh_sequences_from_groups();
    ++dp_rank;
  }

  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
  return {};
}

void LLMEngine::update_last_step_result(std::vector<Batch>& last_batch) {
  const bool is_graph_warmup = contains_graph_warmup(last_batch);
  int64_t completed_activation_token = -1;
  if (::xllm::EPLBConfig::get_instance().enable_eplb() && !is_graph_warmup) {
    CHECK(!pending_eplb_activation_tokens_.empty())
        << "Missing EPLB activation metadata for completed overlap step.";
    completed_activation_token = pending_eplb_activation_tokens_.front();
    pending_eplb_activation_tokens_.pop_front();
  }
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_num_);
  std::vector<RawForwardOutput> raw_forward_outputs;
  raw_forward_outputs.reserve(dp_size_);

  // NOTE: We only need to get the output from the driver worker,
  // cause the output on other workers is the same as that on driver.
  // Under data parallelism (DP), we need to get dp_size outputs.
  // The `stride` means the workers num we can skip.
  // One retrievable result per DP group lives on its driver worker
  // (dp_driver_: rank % (tp_size*cp_size) == 0), spaced dp_local_size_
  // (= tp_size*cp_size) apart. dp_local_tp_size_ divides by cp_size, so
  // under cp_size>1 it lands on cp_rank=1 non-driver workers whose
  // get_last_step_result() blocks forever on cv_.wait(is_recorded_).
  uint32_t stride = dp_local_size_;
  // If EPLB is enabled, we need to get results from all workers,
  // because the experts on each worker are different,
  // and the tokens load of all experts needs to be returned to engine.
  // so we can not skip any worker.
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    stride = 1;
  }

  for (auto worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += stride) {
    futures.emplace_back(
        worker_clients_[worker_rank]->get_last_step_result_async());
  }
  // wait for the all future to complete
  auto last_step_results = folly::collectAll(futures).get();

  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    process_eplb_data(last_step_results, completed_activation_token);
  }

  for (auto worker_rank = 0; worker_rank < worker_clients_num_;
       worker_rank += dp_local_size_) {
    auto result = last_step_results[worker_rank / stride].value();
    if (result.has_value()) {
      raw_forward_outputs.emplace_back(std::move(result.value()));
    } else {
      LOG(FATAL) << "Failed to get last step results, result has no value";
    }
  }

  for (auto i = 0; i < last_batch.size(); i++) {
    last_batch[i].process_sample_output(raw_forward_outputs[i],
                                        options_.enable_schedule_overlap());
    // Keep Batch::sequences_ aligned with SequencesGroup after beam updates.
    last_batch[i].refresh_sequences_from_groups();
  }
}

std::vector<int64_t> LLMEngine::get_active_activation_memory() const {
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

void LLMEngine::setup_workers(const runtime::Options& options) {
  if (!dist_manager_) {
    dist_manager_ = std::make_shared<DistManager>(options);
  }
  worker_clients_ = dist_manager_->get_worker_clients();
}

void LLMEngine::process_eplb_data(
    const std::vector<folly::Try<std::optional<RawForwardOutput>>>& results,
    int64_t completed_activation_token) {
  CHECK(eplb_manager_ != nullptr)
      << "EPLB manager must be initialized before processing expert loads.";
  CHECK_EQ(results.size(), static_cast<size_t>(worker_clients_num_))
      << "EPLB requires forward results from all workers.";
  const int32_t num_layers = args_.n_layers() - args_.first_k_dense_replace();
  const int32_t worker_num = static_cast<int32_t>(worker_clients_num_);
  const int32_t eplb_device_num =
      eplb::effective_device_num(worker_num, options_.ep_size());
  const int32_t num_device_experts = eplb::local_physical_experts_num(
      args_.n_routed_experts(),
      eplb_device_num,
      ::xllm::EPLBConfig::get_instance().redundant_experts_num());
  std::vector<torch::Tensor> tensors;
  std::vector<int64_t> prepare_tokens(results.size(), -1);
  tensors.reserve(eplb_device_num);
  for (size_t worker_rank = 0; worker_rank < results.size(); ++worker_rank) {
    const int32_t eplb_rank = eplb::eplb_rank_from_worker_rank(
        static_cast<int32_t>(worker_rank), worker_num, eplb_device_num);
    CHECK_EQ(eplb_rank, static_cast<int32_t>(worker_rank))
        << "EPLB currently expects one worker per EP rank.";
    auto result = results[worker_rank].value();
    if (result.has_value()) {
      const size_t expected_size = static_cast<size_t>(num_layers) *
                                   static_cast<size_t>(num_device_experts);
      CHECK_EQ(result.value().expert_load_data.size(), expected_size)
          << "EPLB expert_load_data size mismatch from worker " << worker_rank;
      tensors.emplace_back(
          torch::from_blob(result.value().expert_load_data.data(),
                           {num_layers, num_device_experts},
                           torch::TensorOptions().dtype(torch::kInt64))
              .clone());
      prepare_tokens[worker_rank] = result.value().prepared_token;
    } else {
      LOG(ERROR) << "Failed to process EPLB data";
    }
  }
  CHECK_EQ(tensors.size(), static_cast<size_t>(eplb_device_num))
      << "EPLB expert load tensor count mismatch.";
  eplb_manager_->set_prepared_tokens(prepare_tokens);
  eplb_manager_->update_expert_load(tensors, completed_activation_token);
}

std::vector<ForwardInput> LLMEngine::prepare_inputs(std::vector<Batch>& batch) {
  std::vector<ForwardInput> batched_inputs;
  batched_inputs.reserve(dp_size_ * cp_size_);
  // some dp related variables
  std::vector<int32_t> dp_global_token_nums(dp_size_);
  std::vector<int32_t> dp_global_kv_max_seq_lens(dp_size_);
  std::vector<int32_t> dp_is_decode(dp_size_, 0);
  // when enable dp, we need to check the forward type of each batch
  // and set the empty forward type of each batch to the same value as the first
  // batch
  BatchForwardType batch_forward_type;
  bool has_non_empty_batch = false;
  bool all_non_empty_batches_are_decode = true;

  // build model input for every single micro batch
  for (auto dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    // Linear-state saves deferred from the previous step are executed by the
    // LINEAR leaf inside allocate_for_sequence (scheduler-side), so the builder
    // below already sees the rotated live slot -- no apply step is needed here.
    batched_inputs.emplace_back(std::move(batch[dp_rank].prepare_forward_input(
        args_, threadpool_.get(), cp_size_)));
    const BatchForwardType& current_batch_forward_type =
        batched_inputs[dp_rank].input_params.meta.batch_forward_type;
    dp_global_token_nums[dp_rank] =
        static_cast<int32_t>(batched_inputs[dp_rank].host_token_ids().numel());
    dp_global_kv_max_seq_lens[dp_rank] =
        batched_inputs[dp_rank].input_params.meta.kv_max_seq_len;
    // BatchInputBuilder returns materialized states/snapshots; packing happens
    // at dispatch. Never infer plain traffic from a lazily packed input.
    CHECK(!batched_inputs[dp_rank].input_host_buffer_has_layout);
    if (util::is_deepseek_v4_model_type(args_.model_type())) {
      const int64_t actual_scheduled_tokens = static_cast<int64_t>(
          batched_inputs[dp_rank].host_token_ids().numel());
      const int64_t max_tokens_per_batch =
          static_cast<int64_t>(options_.max_tokens_per_batch());
      CHECK_LE(actual_scheduled_tokens, max_tokens_per_batch)
          << "DSV4 actual scheduled tokens exceed max_tokens_per_batch used "
             "for SWA cache allocation. This can make the shared SWA burst "
             "pool smaller than the block/table consumer needs and may cause "
             "SWA KV rows to be overwritten or read from the wrong position. "
             "Please increase --max_tokens_per_batch, reduce scheduler token "
             "load, or check chunked-prefill padding. Details: dp_rank="
          << dp_rank << ", actual_scheduled_tokens=" << actual_scheduled_tokens
          << ", max_tokens_per_batch=" << max_tokens_per_batch
          << ", q_max_seq_len="
          << batched_inputs[dp_rank].input_params.meta.q_max_seq_len
          << ", kv_max_seq_len="
          << batched_inputs[dp_rank].input_params.meta.kv_max_seq_len
          << ", batch_forward_type=" << current_batch_forward_type.to_string();
    }
    if (batch_forward_type.is_empty() &&
        !current_batch_forward_type.is_empty()) {
      batch_forward_type = current_batch_forward_type;
    }
    if (!current_batch_forward_type.is_empty()) {
      has_non_empty_batch = true;
      all_non_empty_batches_are_decode = all_non_empty_batches_are_decode &&
                                         current_batch_forward_type.is_decode();
    }
    dp_is_decode[dp_rank] =
        current_batch_forward_type.is_decode() &&
        batched_inputs[dp_rank].input_params.meta.q_max_seq_len == 1;

    const ModelEmbeddingInput& embedding =
        batched_inputs[dp_rank].input_params.embedding;
    if (dp_batch_embedding_ids_[dp_rank] != embedding.embedding_ids ||
        dp_batch_request_ids_[dp_rank] != embedding.request_ids) {
      dp_batch_embedding_ids_[dp_rank] = embedding.embedding_ids;
      dp_batch_request_ids_[dp_rank] = embedding.request_ids;
      ++dp_batch_generations_[dp_rank];
    }
  }

  // eplb related
  EplbInfo eplb_info;
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    CHECK(eplb_manager_ != nullptr)
        << "EPLB manager must be initialized before preparing inputs.";
    eplb_info = eplb_manager_->get_eplb_info(
        /*allow_eplb_command=*/has_non_empty_batch &&
        all_non_empty_batches_are_decode &&
        !contains_graph_warmup(batched_inputs));
    std::vector<torch::Tensor> decode_masks;
    decode_masks.reserve(batched_inputs.size());
    for (const ForwardInput& input : batched_inputs) {
      const torch::Tensor& local_mask =
          input.input_params.expert.eplb_decode_token_mask;
      if (!local_mask.defined()) {
        CHECK_EQ(input.host_token_ids().numel(), 0)
            << "EPLB requires a per-token decode mask.";
        decode_masks.emplace_back(torch::empty({0}, torch::kBool));
      } else {
        decode_masks.emplace_back(local_mask);
      }
    }
    const torch::Tensor global_decode_mask =
        eplb::build_global_decode_token_mask(decode_masks,
                                             dp_global_token_nums);
    for (ForwardInput& input : batched_inputs) {
      input.input_params.expert.eplb_decode_token_mask = global_decode_mask;
    }
  }

  // Empty DP ranks inherit decode below and use fake inputs in WorkerImpl.
  if (::xllm::ExecutionConfig::get_instance().enable_graph() &&
      batch_forward_type.is_decode()) {
    for (int32_t dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
      if (batched_inputs[dp_rank]
              .input_params.meta.batch_forward_type.is_empty() &&
          dp_global_token_nums[dp_rank] == 0) {
        dp_is_decode[dp_rank] = 1;
      }
    }
  }

  // All ranks must join Static Kernel preparation, including empty DP ranks.
  // Preserve the original per-rank warmup flags when Static Kernel is disabled.
  const bool static_kernel_warmup =
      ExecutionConfig::get_instance().enable_static_kernel() &&
      contains_graph_warmup(batched_inputs);

  // update dp_global_token_nums and batch_forward_type
  for (auto dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    if (static_kernel_warmup) {
      batched_inputs[dp_rank].input_params.meta.is_graph_warmup = true;
    }
    batched_inputs[dp_rank].input_params.parallel.dp_global_token_nums =
        dp_global_token_nums;
    batched_inputs[dp_rank].input_params.parallel.raw_dp_global_token_nums =
        dp_global_token_nums;
    batched_inputs[dp_rank].input_params.parallel.dp_global_batch_generations =
        dp_batch_generations_;
    batched_inputs[dp_rank].input_params.parallel.dp_global_kv_max_seq_lens =
        dp_global_kv_max_seq_lens;
    batched_inputs[dp_rank].input_params.parallel.dp_is_decode = dp_is_decode;
    if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
      batched_inputs[dp_rank].input_params.expert.eplb_info = eplb_info;
    }
    if (batched_inputs[dp_rank]
            .input_params.meta.batch_forward_type.is_empty()) {
      batched_inputs[dp_rank].input_params.meta.batch_forward_type =
          batch_forward_type;
    }
  }

  return batched_inputs;
}

bool LLMEngine::rl_sleep(MasterStatus master_status) {
  LOG(INFO) << "Starting RL sleep. Worker clients count: "
            << worker_clients_num_;
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available to sleep.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->sleep_async(master_status));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "RL sleep failed.";
      return false;
    }
  }
  return true;
}

bool LLMEngine::sleep(MasterStatus master_status) {
  if (options_.enable_sleep_mode()) {
    return rl_sleep(master_status);
  }
  return false;
}

bool LLMEngine::update_weights(const std::string& weights_path) {
  LOG(INFO) << "Updating weights on " << worker_clients_num_
            << " worker(s) from: "
            << (weights_path.empty() ? "<original path>" : weights_path);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available to update weights.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.emplace_back(worker->update_weights_async(weights_path));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.hasValue() || !result.value()) {
      LOG(ERROR) << "UpdateWeights failed on a worker.";
      return false;
    }
  }
  return true;
}

bool LLMEngine::load_lora_broadcast(const std::string& lora_name,
                                    const std::string& lora_path,
                                    const std::string& base_model_name,
                                    uint64_t lora_int_id) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available for LoRA load broadcast.";
    return false;
  }
  LOG(INFO) << "Broadcasting LoadLoraAdapter '" << lora_name
            << "' path=" << lora_path << " id=" << lora_int_id << " to "
            << worker_clients_num_ << " worker(s)";
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.emplace_back(worker->load_lora_adapter_async(
        lora_name, lora_path, base_model_name, lora_int_id));
  }
  auto results = folly::collectAll(futures).get();
  bool all_ok = true;
  for (const auto& r : results) {
    if (!r.hasValue() || !r.value()) {
      all_ok = false;
      break;
    }
  }
  if (!all_ok) {
    // #506 review (critical): compensate the workers that DID succeed so
    // the cluster returns to the pre-load state. Without this, the API
    // side rolls back and a retry re-registers the name with a fresh id,
    // while the succeeded workers still bind the name to the old id --
    // the forced-id mismatch then makes every retry fail permanently.
    std::vector<folly::SemiFuture<bool>> rollback;
    rollback.reserve(worker_clients_.size());
    for (size_t i = 0; i < worker_clients_.size(); ++i) {
      const bool worker_ok = results[i].hasValue() && results[i].value();
      if (worker_ok) {
        rollback.emplace_back(
            worker_clients_[i]->unload_lora_adapter_async(lora_name));
      }
    }
    if (!rollback.empty()) {
      auto rollback_results = folly::collectAll(rollback).get();
      for (const auto& r : rollback_results) {
        if (!r.hasValue() || !r.value()) {
          // #506 review: a failed rollback leaves a worker holding the
          // adapter while the API side forgets the name/id. Every future
          // load of the same name re-registers with a fresh id and hits
          // the forced-id conflict on that worker. That is a state
          // divergence an operator must clear (restart or manual unload),
          // so surface it at ERROR, not WARNING.
          LOG(ERROR) << "LoadLoraAdapter rollback unload FAILED on a worker; "
                        "it may still hold the adapter under id="
                     << lora_int_id
                     << " while the API side drops the binding. Manual "
                        "unload or worker restart needed to resync.";
        }
      }
    }
    LOG(ERROR) << "LoadLoraAdapter broadcast failed on a worker; rolled "
                  "back the workers that succeeded";
    return false;
  }
  return true;
}

bool LLMEngine::unload_lora_broadcast(const std::string& lora_name) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available for LoRA unload broadcast.";
    return false;
  }
  LOG(INFO) << "Broadcasting UnloadLoraAdapter '" << lora_name << "' to "
            << worker_clients_num_ << " worker(s)";
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.emplace_back(worker->unload_lora_adapter_async(lora_name));
  }
  auto results = folly::collectAll(futures).get();
  for (const auto& r : results) {
    if (!r.hasValue() || !r.value()) {
      LOG(ERROR) << "UnloadLoraAdapter broadcast failed on a worker.";
      return false;
    }
  }
  return true;
}

bool LLMEngine::start_profile() {
  LOG(INFO) << "Starting profiler on " << worker_clients_num_ << " worker(s).";
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available to start profiling.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->start_profile_async());
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Start profile failed on a worker.";
      return false;
    }
  }

  return true;
}

bool LLMEngine::stop_profile() {
  LOG(INFO) << "Stopping profiler on " << worker_clients_num_ << " worker(s).";
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available to stop profiling.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->stop_profile_async());
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Stop profile failed on a worker.";
      return false;
    }
  }

  return true;
}

bool LLMEngine::rl_wakeup(const WakeupOptions& options) {
  LOG(INFO) << "Starting RL wakeup. Worker clients count: "
            << worker_clients_num_;
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available to wakeup.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_num_);
  for (auto& worker : worker_clients_) {
    futures.push_back(worker->wakeup_async(options));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "RL wakeup failed.";
      return false;
    }
  }
  return true;
}

bool LLMEngine::wakeup(const WakeupOptions& options) {
  if (options_.enable_sleep_mode()) {
    return rl_wakeup(options);
  }
  return false;
}

}  // namespace xllm
