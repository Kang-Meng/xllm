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

#include <torch/torch.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "common/types.h"
#include "framework/kv_cache/kv_cache_capacity.h"

namespace xllm {
namespace runtime {

class Options {
 public:
  PROPERTY(std::string, model_path);

  PROPERTY(std::string, model_id);

  PROPERTY(std::optional<std::string>, draft_model_path);

  // model backend
  PROPERTY(std::string, backend);

  // devices for execute model
  PROPERTY(std::vector<torch::Device>, devices);

  // the number of slots per block, default 128, value must be multiple of 16
  PROPERTY(int32_t, block_size) = 128;

  // Global tokens covered by one main block-table column. Zero uses block_size.
  PROPERTY(int64_t, block_table_token_span) = 0;

  // 0 means that cache size is calculated by available memory
  PROPERTY(int64_t, max_cache_size) = 0;

  // maximum memory utilization allowed, default 0.9
  PROPERTY(double, max_memory_utilization) = 0.9;

  // enable prefix cache
  PROPERTY(bool, enable_prefix_cache) = true;

  // Embedding receive pool capacity in MiB; 0 disables embedding reception.
  PROPERTY(int64_t, embedding_receive_pool_size) = 0;

  // Embedding send pool capacity in MiB; 0 uses the encoder memory budget.
  PROPERTY(int64_t, embedding_send_pool_size) = 4096;

  // maximum encoder cache size in MB (0 disables encoder cache)
  PROPERTY(int64_t, max_encoder_cache_size) = 0;

  // maximum processor cache item count (default 256; 0 disables)
  PROPERTY(int64_t, max_processor_cache_items) = 256;

  // Active linear-state slots. 0 uses min(ceil(1.5 * max_seqs_per_batch),
  // proportional KV cache budget) for Decode with prefix cache, and the
  // proportional budget otherwise.
  PROPERTY(int64_t, max_linear_state_cache_slots) = 0;

  // the number of speculative tokens per step
  PROPERTY(int32_t, num_speculative_tokens) = 0;

  PROPERTY(std::string, speculative_algorithm) = "mtp";

  PROPERTY(bool, enable_probabilistic_draft) = false;

  PROPERTY(std::vector<double>, synthetic_acceptance_rates);

  PROPERTY(int32_t, speculative_suffix_cache_max_depth) = 64;

  PROPERTY(int32_t, speculative_suffix_max_cached_requests) = -1;

  // enable speculative decode
  PROPERTY(bool, enable_speculative_decode) = false;

  PROPERTY(bool, enable_mtp_draft_body_tp1) = false;

  PROPERTY(bool, is_draft_engine) = false;

  // DFlash2 proposal attention (XFIA) is enabled only for the prelaunch mode:
  // A3, Python, DP/CP 1, schedule overlap, and the same PD/adaptive limits.
  PROPERTY(bool, enable_dflash_xfia) = false;

  PROPERTY(int32_t, world_size) = 1;

  // task type, support 'generate' and 'embed' currently
  PROPERTY(std::string, task_type) = "generate";

  PROPERTY(bool, enable_mla) = false;

  PROPERTY(std::string, npu_kernel_backend) = "AUTO";

  // master node address when we launch a multi-node task.
  PROPERTY(std::optional<std::string>, master_node_addr);

  // total nodes num
  PROPERTY(int32_t, nnodes) = 1;

  // the node_rank of current worker process at.
  PROPERTY(int32_t, node_rank) = 0;

  // data parallelism size, currently mainly used for MoE model
  // default set as 1 for non-MoE model
  PROPERTY(int32_t, dp_size) = 1;

  // expert parallelism size, currently mainly used for MoE model
  // Default set as 1 for non-MoE model.
  PROPERTY(int32_t, ep_size) = 1;

  // Context parallelism size
  PROPERTY(int32_t, cp_size) = 1;

  // tensor parallelism size
  // Default set as 1
  PROPERTY(int32_t, tp_size) = 1;

  // sequence parallelism size
  // Default set as 1
  PROPERTY(int32_t, sp_size) = 1;

  // classifier-free guidance parallelism size
  // Default set as 1
  PROPERTY(int32_t, cfg_size) = 1;

  // vae patch parallelism size
  // Default set as 1
  PROPERTY(int32_t, vae_size) = 1;

  // text encoder tensor parallelism size
  // Default set as 1
  PROPERTY(int32_t, text_encoder_tp_size) = 1;

  // enable enable_schedule_overlap to improve runtime execution efficiency.
  PROPERTY(bool, enable_schedule_overlap) = true;

  // enable chunked prefill.
  PROPERTY(bool, enable_chunked_prefill) = true;

  // Flash Communication 1 (FC1) sequence-parallel optimization.
  PROPERTY(bool, enable_flashcomm1) = false;

  PROPERTY(int32_t, flashcomm1_min_prefill_tokens) = 8192;

  PROPERTY(bool, enable_mmrs_fusion) = false;

  PROPERTY(std::string, mmrs_comm_mode) = "aiv";

  // enable returning aux_hidden_states in graph executor output.
  PROPERTY(bool, enable_graph_aux_hidden_states) = false;

  // the max sequences limit of a batch.
  PROPERTY(int32_t, max_seqs_per_batch) = 256;

  // the max tokens per chunk for request in prefill stage.
  PROPERTY(int32_t, max_tokens_per_chunk_for_prefill);

  // for master service, current instance name(ID).
  PROPERTY(std::optional<std::string>, instance_name);

  // enable disaggregated prefill-decode mode.
  PROPERTY(bool, enable_disagg_pd) = false;

  // instance role, support `DEFAULT`, `PREFILL`, `DECODE`, `MIX`
  PROPERTY(InstanceRole, instance_role) = InstanceRole::DEFAULT;

  // transfer kv mode in disaggregated prefill and decode execution.
  // support `PUSH` and `PULL`
  PROPERTY(std::string, kv_cache_transfer_mode) = "PUSH";

  // transfer_listen_port needed in disaggregated prefill and decode execution.
  PROPERTY(uint16_t, transfer_listen_port) = 26000;

  // enable service routing mode.
  PROPERTY(bool, enable_service_routing) = false;

  PROPERTY(std::string, priority_strategy) = "fcfs";

  PROPERTY(bool, enable_online_preempt_offline) = true;

  PROPERTY(double, max_host_memory_utilization) = 0.0;
  PROPERTY(double, store_memory_utilization) = 0.0;

  // Explicit capacities for in-process callers with pre-sized Host pools.
  PROPERTY(CacheBlockCounts, host_block_counts);

  // enable kvcache store.
  PROPERTY(bool, enable_kvcache_store) = false;

  bool host_cache_enabled() const {
    return max_host_memory_utilization() > 0.0 || !host_block_counts().empty();
  }
  bool cache_store_enabled() const {
    return store_memory_utilization() > 0.0 || enable_kvcache_store();
  }

  // store transfer protocol.
  PROPERTY(std::string, store_protocol) = "tcp";

  PROPERTY(std::string, store_rdma_devices) = "";

  // The address information of the Master (IP:Port for default mode and
  // etcd://IP:Port;IP:Port;...;IP:Port for high availability mode)
  PROPERTY(std::string, store_master_server_address) = "";

  // the address of the metadata service (e.g., etcd/Redis) required for
  // Transfer Engine initialization
  PROPERTY(std::string, store_metadata_server) = "";

  //  the IP:Port of the local machine or an accessible domain name (default
  //  value used if port is not included)
  PROPERTY(std::string, store_local_hostname) = "";

  // Prefetch from kvcache store copy batch size
  PROPERTY(uint32_t, prefetch_batch_size) = 2;

  // Valid LINEAR blocks placed in one prefetch batch.
  PROPERTY(uint32_t, prefetch_valid_blocks_per_batch) = 1;

  // Maximum idle time for a Store prefetch stream. Zero disables the timeout.
  PROPERTY(uint32_t, prefetch_timeout) = 120000;

  // Layer wise H2D copy batchs
  PROPERTY(uint32_t, layers_wise_copy_batchs) = 4;

  PROPERTY(bool, enable_lora) = false;

  PROPERTY(int32_t, max_loras) = 16;

  PROPERTY(int32_t, max_cpu_loras) = 64;

  PROPERTY(int32_t, max_lora_rank) = 32;

  PROPERTY(std::optional<std::vector<std::string>>, lora_target_modules);

  PROPERTY(decltype(std::vector<std::pair<std::string, std::string>>{}),
           lora_modules);

  PROPERTY(bool, allow_runtime_lora_updating) = true;

  PROPERTY(int32_t, max_loras_per_batch) = 16;

  PROPERTY(int32_t, lora_drain_wait_thresh) = 200;

  // dit
  // max requests per batch
  PROPERTY(int32_t, max_requests_per_batch) = 0;

  // start with offline inference, default is false
  PROPERTY(bool, enable_offline_inference) = false;

  // enable RL sleep/wakeup memory mode (SleepableAllocator). Propagated from
  // the user-facing Options so that the engine and worker route the offline
  PROPERTY(bool, enable_sleep_mode) = false;

  // disable per-request statistic logs.
  PROPERTY(bool, disable_log_stats) = false;

  // the path to spawn worker binary
  PROPERTY(std::string, spawn_worker_path) = "";

  // use shared memory for inter-process communication in the single-machine
  // multi-GPU scenario.
  PROPERTY(bool, enable_shm) = false;

  // Input shared memory size
  PROPERTY(uint64_t, input_shm_size) = 1024;

  // Output shared memory size
  PROPERTY(uint64_t, output_shm_size) = 128;

  // whether the worker and master are on the same machine.
  PROPERTY(bool, is_local) = false;

  // Index ID for internal server ID, which must be set different values
  // if the model supports multiple version or there are multiple models.
  PROPERTY(int64_t, server_idx) = 0;

  // Rank-independent ATB cache namespace; reserve two offsets per model.
  PROPERTY(int32_t, comm_buffer_offset) = 0;

  // enable CUDA graph/ACL graph for performance optimization
  PROPERTY(bool, enable_graph) = false;
  // enable graph-mode decode without padding
  PROPERTY(bool, enable_graph_mode_decode_no_padding) = false;
  // enable piecewise graph for prefill
  PROPERTY(bool, enable_prefill_piecewise_graph) = false;
  // maximum number of tokens for graph execution
  PROPERTY(int32_t, max_tokens_for_graph_mode) = 2048;

  // beam width for beam search
  PROPERTY(int32_t, beam_width) = 128;

  // max tokens per batch
  PROPERTY(int32_t, max_tokens_per_batch) = 4096;

  // KV cache data type for quantization.
  // "auto" (default): KV cache dtype aligns with model dtype (no quantization).
  // "int8": Enables INT8 quantization. Only supported on MLU backend.
  PROPERTY(std::string, kv_cache_dtype) = "auto";

  // max concurrency for rec worker
};

}  // namespace runtime
}  // namespace xllm
