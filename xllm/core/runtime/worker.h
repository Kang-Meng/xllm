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

#include <folly/futures/Future.h>
#include <torch/torch.h>

#include <optional>
#include <span>
#include <vector>

#include "common/types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "forward_params.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "runtime/executor.h"
#include "runtime/options.h"
#include "runtime/worker_impl.h"
#include "util/threadpool.h"

namespace xllm {

class Worker {
 public:
  Worker(const ParallelArgs& parallel_args,
         const torch::Device& device,
         const runtime::Options& options,
         WorkerType worker_type);

  ~Worker();

  // initialize model, cache manager. blocking call
  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status);

  bool sleep(MasterStatus master_status);

  bool wakeup(const WakeupOptions& options);

  bool update_weights(const std::string& weights_path);

  // Multi-tenant LoRA serving: load / unload an adapter in this
  // process's LoRARuntime. Call from a threadpool thread that shares
  // the model-init executor (see WorkerService::LoadLoraAdapter).
  // lora_int_id is assigned by the API process and must be adopted
  // verbatim so the name->id binding matches on every rank.
  bool load_lora_adapter(const std::string& lora_name,
                         const std::string& lora_path,
                         const std::string& base_model_name,
                         uint64_t lora_int_id);
  bool unload_lora_adapter(const std::string& lora_name);

  folly::SemiFuture<bool> wakeup_async(const WakeupOptions& options);

  // Start/stop online timeline profiling on this worker's device.
  bool start_profile();

  bool stop_profile();

  folly::SemiFuture<bool> start_profile_async();

  folly::SemiFuture<bool> stop_profile_async();

  std::tuple<int64_t, int64_t> estimate_kv_cache_capacity();

  // allocate kv cache. blocking call
  bool allocate_kv_cache(const KVCacheShape& kv_cache_shape);

  void get_cache_info(uint64_t& cluster_id, std::string& addr, uint16_t& port);

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports);

  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports);

  // P2P link for weight transfer
  const bool is_driver();

  // prepare input for execution
  ForwardInput prepare_inputs(Batch& batch);

  std::optional<ForwardOutput> step(const ForwardInput& inputs);

  // initialize model, cache manager. async call
  folly::SemiFuture<bool> init_model_async(
      const std::string& model_weights_path,
      int32_t random_seed,
      MasterStatus master_status);

  folly::SemiFuture<std::tuple<int64_t, int64_t>>
  estimate_kv_cache_capacity_async();

  // initialize kv cache. async call
  CacheBlockCounts probe_cache_capacity();
  CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm);

  // initialize kv cache with kv cache transfer. async call
  virtual folly::SemiFuture<bool> pull_kv_blocks_async(
      const uint64_t src_cluster_id,
      const std::string& src_addr,
      const std::vector<KVTransferMapping>& mappings,
      const std::string& rpc_attempt_id = {});

  virtual uint32_t transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info);

  // stats may be null; when set, Store Get volume and tiers are accumulated.
  virtual std::vector<uint8_t> prefetch_kv_blocks(
      Slice<BlockTransferInfo>& block_transfer_info,
      StoreGetStats* stats);

  // Metadata-only Store existence check for each logical block.
  virtual std::vector<uint8_t> probe_kv_blocks(
      Slice<BlockTransferInfo>& block_transfer_info);

  // Run the model on the given input. async call
  // the future returns a successful status with no meaningful value
  folly::SemiFuture<std::optional<ForwardOutput>> step_async(
      const ForwardInput& inputs);

  folly::SemiFuture<folly::Unit> process_group_test_async();

  const torch::Device& device() const;

  folly::SemiFuture<std::optional<ForwardOutput>> get_last_step_result_async();

  int64_t get_active_activation_memory();

  folly::SemiFuture<int64_t> get_active_activation_memory_async();

  // Creates or releases the embedding send resources of an encoder worker.
  bool cancel_embedding_request(const std::string& uid,
                                int64_t deadline_unix_ms);
  bool init_embedding_resources();
  bool shutdown_embedding_resources();
  // Resolves once the encoder has accepted or rejected the delivery plan.
  folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(EmbeddingDeliveryPlan plan);

  // Embedding receive control completes inline on the caller thread.
  EmbeddingReceivePreparation prepare_embedding_receive(
      const std::string& request_uid,
      const std::string& attach_id,
      int64_t late_prepare_fence_unix_ms,
      std::vector<EmbeddingReceiveItem> items);
  // Returns one ack per delivered report, in input order. A worker without a
  // receive pool acks nothing.
  std::vector<EmbeddingTargetAck> report_embedding_delivery(
      std::span<const EmbeddingTargetReport> reports);
  bool finish_embedding_receive(
      const std::string& request_uid,
      int64_t late_prepare_fence_unix_ms,
      std::span<const uint32_t> not_written_mm_item_indices);

 private:
  WorkerImpl* impl_ = nullptr;
  ThreadPool threadpool_{/*num_threads=*/1,
                         /*cpu_binding=*/false,
                         /*pool_name=*/"Worker.async"};
};

}  // namespace xllm
