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
#include <folly/executors/InlineExecutor.h>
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
#include "core/framework/observability/batch_observation.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/platform/platform.h"
#include "core/util/verbose_trace_logger.h"
#include "framework/block/block_utils.h"
#include "framework/kv_cache/kv_cache_estimation.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "framework/model/mtp_utils.h"
#include "framework/model_loader.h"
#include "framework/parallel_state/linear_attention_parallel.h"
#include "models/model_registry.h"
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

// The original per-rank futures have completed before this snapshot is read.
void log_worker_dispatch(const std::vector<Batch>& batch,
                         uint32_t workers_per_dp,
                         const std::vector<int64_t>& rank_dispatch_us) {
  // Same process-local clock as batch_completion.reclaim_ns. Under
  // overlap the join can precede the original batch's scheduler reclaim.
  const auto master_join_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  for (size_t dp = 0; dp < batch.size(); ++dp) {
    if (!batch[dp].selected_for_batch_log()) {
      continue;
    }
    const auto begin = rank_dispatch_us.begin() + dp * workers_per_dp;
    const auto end = begin + workers_per_dp;
    const auto slowest = std::max_element(begin, end);
    XLLM_VERBOSE_TRACE()
        << "event=batch_worker_dispatch batch_log_producer_id="
        << batch_log_producer_id() << " batch_id=" << batch[dp].batch_id()
        << " master_join_ns=" << master_join_ns << " dp_rank=" << dp
        << " expected_ranks=" << static_cast<uint64_t>(workers_per_dp)
        << " observed_ranks="
        << std::count_if(begin, end, [](int64_t us) { return us >= 0; })
        << " slowest_observed_rank=" << (slowest - rank_dispatch_us.begin())
        << " max_dispatch_to_ready_us=" << *slowest;
  }
}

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

  if (!initialize_kv_cache()) {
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
  const LinearAttentionPolicy linear_attention_policy =
      ModelRegistry::get_linear_attention_policy(args_.model_type());
  const std::optional<std::string> linear_kv_split_error =
      validate_linear_attention_kv_split(
          args_,
          linear_attention_policy,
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

bool LLMEngine::initialize_kv_cache() {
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
  kv_cache_manager_ = make_cache_manager(
      std::move(block_options), this, store_worker_by_dp_, host_by_rank);
  return true;
}

bool LLMEngine::pull_kv_blocks(const int32_t src_dp_size,
                               const int32_t src_dp_rank,
                               const std::vector<uint64_t>& src_cluster_ids,
                               const std::vector<std::string>& src_addrs,
                               const int32_t dst_dp_rank,
                               const std::vector<KVTransferMapping>& mappings,
                               const std::string& rpc_attempt_id) {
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

HostTransferDispatch LLMEngine::transfer_kv_blocks(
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

void LLMEngine::transfer_kv_blocks(const uint32_t dp_rank,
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

void LLMEngine::prefetch_from_storage(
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

folly::SemiFuture<std::vector<uint8_t>> LLMEngine::probe_from_storage(
    const uint32_t dp_rank,
    const std::vector<BlockTransferInfo>& blocks) {
  const auto worker_indices = storage_worker_indices(
      dp_rank, worker_clients_.size(), store_worker_by_dp_);
  return dispatch_storage_probe(
      worker_clients_, worker_indices, blocks, options_.prefetch_timeout());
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
  std::shared_ptr<std::vector<int64_t>> rank_dispatch_us;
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
    ForwardInput& input = forward_inputs[dp_rank];
    if (!batch[dp_rank].selected_for_batch_log()) {
      futures.emplace_back(
          worker_clients_[worker_rank]->step_remote_async(input));
      continue;
    }
    // All ranks in a DP group consume the same prepared input. Publish the
    // producer before handing the first copy to any worker in that group.
    if (worker_rank % dp_local_size_ == 0) {
      input.input_params.meta.batch_log_producer_id = batch_log_producer_id();
    }
    if (!rank_dispatch_us) {
      rank_dispatch_us =
          std::make_shared<std::vector<int64_t>>(worker_clients_num_, -1);
    }
    // Timestamp readiness on the completing thread, before collectAll waits
    // for other ranks. Each callback owns a distinct slot and the storage.
    const auto start = std::chrono::steady_clock::now();
    futures.emplace_back(
        worker_clients_[worker_rank]
            ->step_remote_async(input)
            .via(&folly::InlineExecutor::instance())
            .ensure([rank_dispatch_us, worker_rank, start]() {
              (*rank_dispatch_us)[worker_rank] =
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
            })
            .semi());
  }

  // wait for the all future to complete
  auto results = folly::collectAll(futures).get();

  if (rank_dispatch_us) {
    log_worker_dispatch(batch, dp_local_size_, *rank_dispatch_us);
  }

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
  bool dp_prefill_only = cp_size_ > 1;
  int32_t dp_prefill_max_num_sequences = 0;

  // build model input for every single micro batch
  for (auto dp_rank = 0; dp_rank < dp_size_; ++dp_rank) {
    // Linear-state saves deferred from the previous step are executed by the
    // LINEAR leaf inside allocate_for_sequence (scheduler-side), so the builder
    // below already sees the rotated live slot -- no apply step is needed here.
    batched_inputs.emplace_back(std::move(batch[dp_rank].prepare_forward_input(
        args_, threadpool_.get(), cp_size_, options_.speculative_algorithm())));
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
      if (dp_prefill_only) {
        dp_prefill_only = current_batch_forward_type.no_decode();
        dp_prefill_max_num_sequences =
            std::max(dp_prefill_max_num_sequences,
                     batched_inputs[dp_rank].input_params.meta.num_sequences);
      }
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
    batched_inputs[dp_rank].input_params.parallel.dp_prefill_max_num_sequences =
        dp_prefill_only ? dp_prefill_max_num_sequences : 0;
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
