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

#include <brpc/channel.h>
#include <folly/futures/Future.h>
#include <torch/torch.h>

#include "comm_channel.h"
#include "common/macros.h"
#include "common/types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "runtime/executor.h"
#include "runtime/forward_params.h"
#include "runtime/forward_shared_memory_manager.h"
#include "runtime/worker_client.h"
#include "util/threadpool.h"
#include "worker.pb.h"

namespace xllm {

class RemoteWorker : public WorkerClient {
 public:
  uint64_t forward_input_limit() const override {
    return channel_->forward_input_limit();
  }
  void cancel_execution() override { channel_->cancel_execution(); }
  explicit RemoteWorker(int32_t global_rank,
                        const std::string& server_address,
                        const torch::Device& d,
                        std::unique_ptr<CommChannel> channel);
  virtual ~RemoteWorker() = default;

  bool wait_for_server_ready(const std::string& server_address);

  bool init_model(const std::string& model_weights_path,
                  int32_t random_seed,
                  MasterStatus master_status) override;

  std::tuple<int64_t, int64_t> estimate_kv_cache_capacity() override;

  void get_cache_info(uint64_t& cluster_id,
                      std::string& addr,
                      uint16_t& port) override;

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports) override;

  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports) override;

  // P2P link for weight transfer
  bool pull_kv_blocks(const uint64_t src_cluster_id,
                      const std::string& src_addr,
                      const std::vector<KVTransferMapping>& mappings,
                      const std::string& rpc_attempt_id = {}) override;

  // prepare input request
  ForwardInput prepare_inputs(Batch& batch) override;

  std::optional<ForwardOutput> step(const ForwardInput& inputs) override;

  folly::SemiFuture<bool> init_model_async(
      const std::string& model_weights_path,
      int32_t random_seed,
      MasterStatus master_status) override;

  folly::SemiFuture<std::tuple<int64_t, int64_t>>
  estimate_kv_cache_capacity_async() override;

  CacheBlockCounts probe_cache_capacity() override;
  CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm) override;

  folly::SemiFuture<bool> pull_kv_blocks_async(
      const uint64_t src_cluster_id,
      const std::string& src_addr,
      const std::vector<KVTransferMapping>& mappings,
      const std::string& rpc_attempt_id = {}) override;

  folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& block_transfer_info) override;

  void transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info) override;

  void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>& request,
      std::shared_ptr<PrefetchResult> result,
      size_t worker_index) override;

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const std::vector<BlockTransferInfo>& blocks,
      uint32_t timeout_ms = 0) override;

  // Run the model and return the output.
  folly::SemiFuture<std::optional<ForwardOutput>> step_async(
      const ForwardInput& inputs) override;

  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& inputs) override;

  folly::SemiFuture<folly::Unit> process_group_test_async() override;

  const torch::Device& device() const override;

  folly::SemiFuture<std::optional<RawForwardOutput>>
  get_last_step_result_async();

  int64_t get_active_activation_memory() override;

  folly::SemiFuture<int64_t> get_active_activation_memory_async() override;

  // Check if the connection to worker is healthy
  bool check_health();

  // Get worker global rank
  int32_t global_rank() const { return global_rank_; }

  folly::SemiFuture<bool> sleep_async(MasterStatus master_status) override;

  folly::SemiFuture<bool> wakeup_async(const WakeupOptions& options) override;

  folly::SemiFuture<bool> update_weights_async(
      const std::string& weights_path) override;

  // Multi-tenant LoRA serving.
  folly::SemiFuture<bool> load_lora_adapter_async(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      uint64_t lora_int_id) override;
  folly::SemiFuture<bool> unload_lora_adapter_async(
      const std::string& lora_name) override;

  folly::SemiFuture<bool> start_profile_async() override;

  folly::SemiFuture<bool> stop_profile_async() override;

  folly::SemiFuture<EmbeddingReceivePreparation>
  prepare_embedding_receive_async(
      const std::string& request_uid,
      const std::string& attach_id,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<EmbeddingReceiveItem>& items) override;
  folly::SemiFuture<bool> finish_embedding_receive_async(
      const std::string& request_uid,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<uint32_t>& not_written_mm_item_indices) override;
  folly::SemiFuture<std::vector<EmbeddingTargetAck>>
  report_embedding_delivery_async(
      const std::vector<EmbeddingTargetReport>& reports) override;
  folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(const EmbeddingDeliveryPlan& plan) override;
  folly::SemiFuture<bool> cancel_embedding_request_async(
      const std::string& uid,
      int64_t deadline_unix_ms) override;
  folly::SemiFuture<bool> init_embedding_resources_async() override;
  bool shutdown_embedding_resources() override;

 private:
  DISALLOW_COPY_AND_ASSIGN(RemoteWorker);

 private:
  int32_t global_rank_;
  // connection resource
  std::unique_ptr<CommChannel> channel_;
  ThreadPool threadpool_{/*num_threads=*/1,
                         /*cpu_binding=*/false,
                         /*pool_name=*/"RemoteWorker.request"};
  // copy working thread
  ThreadPool probe_threadpool_{/*num_threads=*/2,
                               /*init_func=*/nullptr,
                               /*cpu_binding=*/false,
                               /*pool_name=*/"RemoteWorker.probe"};
  ThreadPool copy_threadpool_{/*num_threads=*/4,
                              /*cpu_binding=*/false,
                              /*pool_name=*/"RemoteWorker.copy"};
  const torch::Device device_;
};
}  // namespace xllm
