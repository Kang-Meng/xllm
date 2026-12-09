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
#include <brpc/controller.h>
#include <folly/futures/Future.h>

#include <memory>
#include <string>
#include <vector>

#include "common/types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "runtime/forward_params.h"
#include "runtime/params_utils.h"
#include "util/timer.h"
#include "worker.pb.h"

namespace xllm {

class CommChannel {
 public:
  virtual uint64_t forward_input_limit() const { return forward_input_limit_; }
  virtual void cancel_execution() {}
  CommChannel() = default;
  virtual ~CommChannel() = default;

  bool init_brpc(const std::string& server_address);

  virtual bool hello();

  virtual CacheBlockCounts profile_cache_capacity();

  virtual CacheAllocation allocate_kv_cache(const CacheBlockCounts& hbm);

  virtual bool get_cache_info(uint64_t& cluster_id,
                              std::string& addr,
                              uint16_t& port);

  virtual bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                            const std::vector<std::string>& addrs,
                            const std::vector<uint16_t>& ports);

  virtual bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports);

  // P2P link for weight transfer
  virtual bool init_model(const std::string& model_weights_path,
                          int32_t random_seed,
                          MasterStatus master_status);

  virtual bool init_model_async(const std::string& model_weights_path,
                                int32_t random_seed,
                                folly::Promise<bool>& promise,
                                MasterStatus master_status);

  virtual bool estimate_kv_cache_capacity(int64_t& available_memory,
                                          int64_t& total_memory);

  virtual bool pull_kv_blocks(const uint64_t src_cluster_id,
                              const std::string& src_addr,
                              const std::vector<KVTransferMapping>& mappings,
                              const std::string& rpc_attempt_id = {});

  virtual void execute_model_async(
      const ForwardInput& input,
      folly::Promise<std::optional<RawForwardOutput>>& promise);

  virtual bool process_group_test();

  virtual void transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& block_transfer_info,
      folly::Promise<uint32_t>& promise);

  virtual void transfer_kv_blocks(
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info);

  virtual void prefetch_from_storage(const StoragePrefetchRequest& request,
                                     std::shared_ptr<PrefetchResult> result,
                                     size_t worker_index);

  virtual void probe_from_storage(const std::vector<BlockTransferInfo>& blocks,
                                  folly::Promise<std::vector<uint8_t>>& promise,
                                  uint32_t timeout_ms = 0);

  virtual bool get_last_step_result_async(
      folly::Promise<std::optional<RawForwardOutput>>& promise);

  virtual bool get_active_activation_memory(int64_t& memory);

  virtual bool get_active_activation_memory_async(
      folly::Promise<int64_t>& promise);

  // Check if the connection to worker is healthy
  virtual bool check_health();

  virtual bool sleep(MasterStatus master_status);

  virtual bool update_weights(const std::string& weights_path);

  // Multi-tenant LoRA serving: load / unload an adapter on this worker.
  // The load must execute on the worker's own threadpool (see
  // WorkerService::LoadLoraAdapter), which this RPC provides. lora_int_id
  // is assigned by the API process and adopted verbatim so the name->id
  // binding is identical on every rank.
  virtual bool load_lora_adapter(const std::string& lora_name,
                                 const std::string& lora_path,
                                 const std::string& base_model_name,
                                 uint64_t lora_int_id);
  virtual bool unload_lora_adapter(const std::string& lora_name);

  virtual bool wakeup(const WakeupOptions& options);

  virtual bool start_profile();

  virtual bool stop_profile();

  // Async control RPCs retain the channel and never retry on timeout. A
  // failed RPC resolves to the outcome-unknown result of each call.
  folly::SemiFuture<EmbeddingReceivePreparation>
  prepare_embedding_receive_async(
      const std::string& request_uid,
      const std::string& attach_id,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<EmbeddingReceiveItem>& items);
  folly::SemiFuture<bool> finish_embedding_receive_async(
      const std::string& request_uid,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<uint32_t>& not_written_mm_item_indices);
  folly::SemiFuture<std::vector<EmbeddingTargetAck>>
  report_embedding_delivery_async(
      const std::vector<EmbeddingTargetReport>& reports);
  folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(const EmbeddingDeliveryPlan& plan);
  folly::SemiFuture<bool> cancel_embedding_request_async(
      const std::string& uid,
      int64_t deadline_unix_ms);
  folly::SemiFuture<bool> init_embedding_resources_async();
  bool shutdown_embedding_resources();

 protected:
  // Measure a physical input submission at the transport boundary. SHM
  // readers share the driver's input and must not record another sample.
  static void observe_dispatch_input_metrics(const ForwardInput& input,
                                             const char* transport);

  bool execute_model_with_brpc(
      const ForwardInput& input,
      folly::Promise<std::optional<RawForwardOutput>>& promise);

 private:
  uint64_t forward_input_limit_ = 0;
  brpc::Channel channel_;
  brpc::ChannelOptions options_;
  std::unique_ptr<proto::DistributeWorker_Stub> stub_;
};

class InitModelClosure : public google::protobuf::Closure {
 public:
  void Run();

  proto::Status response;
  brpc::Controller cntl;
  folly::Promise<bool> promise;
};

class ExecuteModelClosure : public google::protobuf::Closure {
 public:
  void Run();

  proto::ForwardOutput pb_output;
  brpc::Controller cntl;
  folly::Promise<std::optional<RawForwardOutput>> promise;
  // Measure from RPC issue to callback, including local callback delay.
  Timer dispatch_timer;
};

class TransferBlocksClosure : public google::protobuf::Closure {
 public:
  void Run();

  proto::TransferStatus response;
  brpc::Controller cntl;
  folly::Promise<uint32_t> promise;
};

class ProbeStorageClosure : public google::protobuf::Closure {
 public:
  void Run();

  proto::ProbeStorageResponse response;
  brpc::Controller cntl;
  folly::Promise<std::vector<uint8_t>> promise;
  size_t expected_size = 0;
};
}  // namespace xllm
