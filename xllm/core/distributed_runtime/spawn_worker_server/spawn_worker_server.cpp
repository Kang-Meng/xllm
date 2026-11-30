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

#include "core/distributed_runtime/spawn_worker_server/spawn_worker_server.h"

#if defined(USE_NPU)
#include <acl/acl.h>
#endif
#include <signal.h>
#include <unistd.h>

#include "core/common/global_flags.h"
#include "core/common/types.h"
#include "core/distributed_runtime/worker_server.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/lora/lora_config.h"
#include "core/framework/lora/lora_runtime.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/framework/config/multimodal_config.h"
#include "core/runtime/options.h"

namespace xllm {

namespace {

std::string get_backend_from_worker_type(const std::string& worker_type) {
  if (worker_type == "LLM" || worker_type == "ELM") {
    return "llm";
  }
  if (worker_type == "VLM" || worker_type == "EVLM" ||
      worker_type == "MMEVLM") {
    return "vlm";
  }
  if (worker_type == "DIT") {
    return "dit";
  }
  return "";
}
}  // namespace

SpawnWorkerServer::SpawnWorkerServer(const std::string& master_node_addr,
                                     int32_t local_rank,
                                     int32_t global_rank,
                                     int32_t world_size,
                                     int32_t device_idx,
                                     int32_t block_size,
                                     const std::string& indexer_cache_dtype,
                                     int32_t max_tokens_per_batch,
                                     int32_t max_seqs_per_batch,
                                     bool enable_shm,
                                     uint64_t input_shm_size,
                                     uint64_t output_shm_size,
                                     bool is_local,
                                     const std::string& task_type,
                                     const std::string& worker_type,
                                     bool enable_speculative_decode,
                                     int32_t num_speculative_tokens,
                                     const std::string& speculative_algorithm,
                                     const std::string& communication_backend,
                                     const std::string& npu_kernel_backend,
                                     const std::string& rank_tablefile,
                                     bool enable_graph,
                                     bool enable_graph_mode_decode_no_padding,
                                     bool enable_prefill_piecewise_graph,
                                     int32_t max_tokens_for_graph_mode,
                                     int64_t max_encoder_cache_size,
                                     int32_t dp_size,
                                     int32_t tp_size,
                                     int32_t sp_size,
                                     int32_t cfg_size,
                                     int32_t text_encoder_tp_size,
                                     int32_t cp_size,
                                     int32_t ep_size,
                                     const InstanceRole& instance_role,
                                     bool enable_mtp_draft_body_tp1,
                                     bool enable_probabilistic_draft,
                                     int32_t kv_split_size,
                                     int32_t vae_size,
                                     int32_t comm_buffer_offset) {
  // TODO: pass whole xllm::runtime::Options here from main process.
  xllm::runtime::Options runner_options;
  const LoRAConfig& lora_config = LoRAConfig::get_instance();
  const std::string backend = get_backend_from_worker_type(worker_type);
  CHECK(!backend.empty()) << "Unsupported worker_type for backend mapping: "
                          << worker_type;
  const bool is_dit_backend = backend == "dit";
  const int32_t effective_sp_size = is_dit_backend ? sp_size : 1;
  if (is_dit_backend) {
    runner_options.sp_mode(ParallelConfig::get_instance().sp_mode());
  }
  const int32_t effective_cfg_size = is_dit_backend ? cfg_size : 1;
  const int32_t effective_text_encoder_tp_size =
      is_dit_backend ? text_encoder_tp_size : 1;
  const SpeculativeConfig& speculative_config =
      SpeculativeConfig::get_instance();
  const auto& cache = KVCacheConfig::get_instance();
  const auto& scheduler = SchedulerConfig::get_instance();
  const auto& pd = DisaggPDConfig::get_instance();
  runner_options.block_size(block_size)
      .max_cache_size(cache.max_cache_size())
      .max_memory_utilization(cache.max_memory_utilization())
      .enable_prefix_cache(cache.enable_prefix_cache())
      .kv_cache_dtype(cache.kv_cache_dtype())
      .max_linear_state_cache_slots(cache.max_linear_state_cache_slots())
      .enable_chunked_prefill(scheduler.enable_chunked_prefill())
      .max_tokens_per_chunk_for_prefill(
          scheduler.max_tokens_per_chunk_for_prefill())
      .enable_disagg_pd(pd.enable_disagg_pd())
      .kv_cache_transfer_mode(pd.kv_cache_transfer_mode())
      .comm_buffer_offset(comm_buffer_offset)
      .backend(backend)
      .enable_lora(lora_config.enable_lora)
      .max_loras(lora_config.max_loras)
      .max_cpu_loras(lora_config.max_cpu_loras)
      .max_lora_rank(lora_config.max_lora_rank)
      .lora_target_modules(lora_config.lora_target_modules)
      .lora_modules(lora_config.lora_modules)
      .allow_runtime_lora_updating(lora_config.allow_runtime_lora_updating)
      .max_loras_per_batch(lora_config.max_loras_per_batch)
      .lora_drain_wait_thresh(lora_config.lora_drain_wait_thresh)
      .world_size(world_size)
      .max_tokens_per_batch(max_tokens_per_batch)
      .max_seqs_per_batch(max_seqs_per_batch)
      .enable_speculative_decode(enable_speculative_decode)
      .enable_mtp_draft_body_tp1(enable_mtp_draft_body_tp1)
      .num_speculative_tokens(num_speculative_tokens)
      .speculative_algorithm(speculative_algorithm)
      .enable_probabilistic_draft(enable_probabilistic_draft)
      .synthetic_acceptance_rates(speculative_config.acceptance_rate_per_pos())
      .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
      .enable_offline_inference(/*enable_offline_inference=*/true)
      .master_node_addr(master_node_addr)
      .dp_size(dp_size)
      .ep_size(ep_size)
      .cp_size(cp_size)
      .tp_size(tp_size)
      .sp_size(effective_sp_size)
      .cfg_size(effective_cfg_size)
      .vae_size(vae_size)
      .text_encoder_tp_size(effective_text_encoder_tp_size)
      .enable_shm(enable_shm)
      .input_shm_size(input_shm_size)
      .output_shm_size(output_shm_size)
      .is_local(is_local)
      .npu_kernel_backend(npu_kernel_backend)
      .enable_graph(enable_graph)
      .enable_graph_mode_decode_no_padding(enable_graph_mode_decode_no_padding)
      .enable_prefill_piecewise_graph(enable_prefill_piecewise_graph)
      .max_tokens_for_graph_mode(max_tokens_for_graph_mode)
      .task_type(task_type)
      .instance_role(instance_role)
      .embedding_receive_pool_size(
          MultimodalConfig::get_instance().embedding_receive_pool_size())
      .embedding_send_pool_size(
          MultimodalConfig::get_instance().embedding_send_pool_size())
      .max_encoder_cache_size(max_encoder_cache_size);
  if (backend == "vlm") {
    MultimodalConfig::validate_embedding_pool_sizes(
        runner_options.embedding_receive_pool_size(),
        runner_options.embedding_send_pool_size(),
        runner_options.max_encoder_cache_size());
  }
  SchedulerConfig::get_instance()
      .max_tokens_per_batch(max_tokens_per_batch)
      .max_seqs_per_batch(max_seqs_per_batch)
      .enable_schedule_overlap(false);
  ParallelConfig::get_instance()
      .dp_size(dp_size)
      .ep_size(ep_size)
      .cp_size(cp_size)
      .kv_split_size(kv_split_size)
      .tp_size(tp_size)
      .sp_size(effective_sp_size)
      .cfg_size(effective_cfg_size)
      .vae_size(vae_size)
      .text_encoder_tp_size(effective_text_encoder_tp_size)
      .communication_backend(communication_backend);
  DistributedConfig::get_instance().master_node_addr(master_node_addr);
  KVCacheConfig::get_instance()
      .block_size(block_size)
      .indexer_cache_dtype(indexer_cache_dtype);
  KVCacheConfig::get_instance().validate();
  EPLBConfig::get_instance().rank_tablefile(rank_tablefile);

  xllm::Device device{device_idx};
  device.set_device();

#if defined(USE_NPU)
  device.init_device_context();
  KernelConfig::get_instance().npu_kernel_backend(npu_kernel_backend);
  FLAGS_enable_atb_comm_multiprocess = true;
#endif
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  // Bind worker process to the same NUMA node as the device
  // This prevents the process from spanning across NUMA nodes, which would
  // significantly degrade memory access and other performance aspects
  int32_t numa_node = numa::get_device_numa_node(device_idx);
  if (numa_node >= 0) {
    LOG(INFO) << "Worker process (device " << device_idx
              << ") binding to NUMA node " << numa_node;
    int32_t ret = numa::bind_process_to_numa_node(numa_node);
    if (ret != 0) {
      LOG(WARNING) << "Failed to bind worker process to NUMA node " << numa_node
                   << ", continuing without NUMA binding";
    }
  } else {
    LOG(INFO) << "NUMA node detection not available or not needed for device "
              << device_idx;
  }
#endif

  if (runner_options.enable_lora()) {
    runner_options.model_id(ModelConfig::get_instance().model_id());
    CHECK(!runner_options.model_id().empty())
        << "Worker LoRA requires a model ID";
    LoRARuntime::instance().init(LoRAConfig::from_options(runner_options));
  }

  ParallelArgs parallel_args(global_rank,
                             world_size,
                             dp_size,
                             cp_size,
                             /* process_group = */ nullptr,
                             ep_size);
  worker_server_ = std::make_unique<WorkerServer>(local_rank,
                                                  master_node_addr,
                                                  done_,
                                                  parallel_args,
                                                  device,
                                                  runner_options,
                                                  worker_type,
                                                  false);
}

SpawnWorkerServer::~SpawnWorkerServer() = default;

void SpawnWorkerServer::run() {
  signal(SIGINT, SpawnWorkerServer::handle_signal);
  signal(SIGTERM, SpawnWorkerServer::handle_signal);
  signal(SIGHUP, SpawnWorkerServer::handle_signal);

#if defined(USE_NPU)
  // Poll instead of pause(): the signal can arrive on another thread or just
  // before the wait, and must still let run() reach terminal cleanup.
  while (!shutdown_requested()) {
    sleep(1);
  }
  LOG(INFO) << "Stopping spawned NPU worker before Python subprocess cleanup";
  worker_server_.reset();
#else
  // Keep process alive until SIGTERM/SIGINT arrives from parent teardown.
  while (true) {
    pause();
  }
#endif
}

}  // namespace xllm
