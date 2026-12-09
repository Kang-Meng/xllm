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

#include <folly/futures/Future.h>
#include <torch/torch.h>

#include <limits>
#include <string>
#include <vector>

#include "common/types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "forward_params.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "runtime/executor.h"
#include "runtime/worker.h"
#include "util/threadpool.h"

namespace xllm {

// Light client for call local thread worker,
// which just a wrapper of worker instance.
class WorkerClient {
 public:
  WorkerClient() = default;
  explicit WorkerClient(Worker* w) : worker_(w) {}
  virtual ~WorkerClient() = default;

  virtual uint64_t forward_input_limit() const {
    return std::numeric_limits<uint64_t>::max();
  }
  virtual void cancel_execution() {}
  // Encoder workers create and release their embedding send resources.
  virtual folly::SemiFuture<bool> cancel_embedding_request_async(
      const std::string& uid,
      int64_t deadline_unix_ms);
  virtual folly::SemiFuture<bool> init_embedding_resources_async();
  virtual bool shutdown_embedding_resources();
  virtual folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(const EmbeddingDeliveryPlan& plan);

  // initialize model, cache manager. blocking call
  virtual bool init_model(const std::string& model_weights_path,
                          int32_t random_seed,
                          MasterStatus master_status);

  virtual folly::SemiFuture<bool> sleep_async(MasterStatus master_status);

  virtual folly::SemiFuture<bool> wakeup_async(const WakeupOptions& options);

  virtual folly::SemiFuture<bool> update_weights_async(
      const std::string& weights_path);

  // Multi-tenant LoRA serving.
  virtual folly::SemiFuture<bool> load_lora_adapter_async(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      uint64_t lora_int_id);
  virtual folly::SemiFuture<bool> unload_lora_adapter_async(
      const std::string& lora_name);

  // Start/stop online timeline profiling on the underlying worker.
  virtual folly::SemiFuture<bool> start_profile_async();

  virtual folly::SemiFuture<bool> stop_profile_async();

  virtual std::tuple<int64_t, int64_t> estimate_kv_cache_capacity();

  virtual void get_cache_info(uint64_t& cluster_id,
                              std::string& addr,
                              uint16_t& port);

  virtual bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                            const std::vector<std::string>& addrs,
                            const std::vector<uint16_t>& ports);

  virtual bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports);

  // P2P link for weight transfer
  virtual bool pull_kv_blocks(const uint64_t src_cluster_id,
                              const std::string& src_addr,
                              const std::vector<KVTransferMapping>& mappings,
                              const std::string& rpc_attempt_id = {});

  // prepare input for execution
  virtual ForwardInput prepare_inputs(Batch& batch);

  virtual std::optional<ForwardOutput> step(const ForwardInput& inputs);

  // initialize model, cache manager. async call
  virtual folly::SemiFuture<bool> init_model_async(
      const std::string& model_weights_path,
      int32_t random_seed,
      MasterStatus master_status);

  virtual folly::SemiFuture<std::tuple<int64_t, int64_t>>
  estimate_kv_cache_capacity_async();

  // allocate kv cache. async call
  virtual CacheBlockCounts probe_cache_capacity();
  virtual CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm);

  virtual folly::SemiFuture<bool> pull_kv_blocks_async(
      const uint64_t src_cluster_id,
      const std::string& src_addr,
      const std::vector<KVTransferMapping>& mappings,
      const std::string& rpc_attempt_id = {});

  virtual folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& block_transfer_info);

  virtual void transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info);

  virtual void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>& request,
      std::shared_ptr<PrefetchResult> result,
      size_t worker_index);

  virtual folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const std::vector<BlockTransferInfo>& blocks,
      uint32_t timeout_ms = 0);

  // Run the model on the given input. async call
  // the future returns a successful status with no meaningful value
  virtual folly::SemiFuture<std::optional<ForwardOutput>> step_async(
      const ForwardInput& inputs);

  // Remote execution path: send ForwardInput transport payload and decode
  // worker response as RawForwardOutput for distributed engine handling.
  virtual folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& inputs);

  virtual folly::SemiFuture<folly::Unit> process_group_test_async();

  virtual const torch::Device& device() const;

  virtual folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_step_result_async();

  virtual folly::SemiFuture<std::optional<ForwardOutput>>
  get_last_step_result_single_process_async();

  virtual int64_t get_active_activation_memory();

  virtual folly::SemiFuture<int64_t> get_active_activation_memory_async();

  virtual folly::SemiFuture<EmbeddingReceivePreparation>
  prepare_embedding_receive_async(
      const std::string& request_uid,
      const std::string& attach_id,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<EmbeddingReceiveItem>& items);
  // Resolves true once the worker has closed acquisition and drained writes.
  virtual folly::SemiFuture<bool> finish_embedding_receive_async(
      const std::string& request_uid,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<uint32_t>& not_written_mm_item_indices);
  virtual folly::SemiFuture<std::vector<EmbeddingTargetAck>>
  report_embedding_delivery_async(
      const std::vector<EmbeddingTargetReport>& reports);

 private:
  Worker* worker_ = nullptr;  // not owend
};

}  // namespace xllm
