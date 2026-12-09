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

#include <gflags/gflags.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/macros.h"
#include "core/distributed_runtime/dist_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch_input_builder.h"
#include "framework/batch/batch.h"
#include "framework/block/block_manager_pool.h"
#include "framework/quant_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "framework/tokenizer/tokenizer_args.h"
#include "runtime/worker.h"
#include "runtime/worker_client.h"
#include "util/threadpool.h"

namespace xllm {
class EmbeddingReceiveCoordinator;

class VLMEngine : public Engine {
 public:
  // create an engine with the given devices
  VLMEngine(const runtime::Options& options,
            std::shared_ptr<DistManager> dist_manager = nullptr);

  ~VLMEngine() override;

  bool can_receive_embeddings() const override;
  void start_embedding_receive(Request& consumer) override;
  bool cancel_embedding_receive(std::string uid,
                                int64_t deadline_unix_ms) override;
  bool notify_embedding_timeout(std::string uid,
                                uint32_t mm_item_index) override;
  bool report_embedding_delivery_async(
      std::vector<EmbeddingTargetReport> reports,
      std::function<void(std::vector<EmbeddingTargetAck>)> done) override;
  void accept_embedding_delivery_async(
      EmbeddingDeliveryPlan plan,
      std::function<void(EmbeddingDeliveryAcceptance)> done) override;
  void set_embedding_report_endpoint(std::string endpoint) override;
  void shutdown_embedding_resources() override;

  ForwardOutput step(std::vector<Batch>& batch) override;

  const runtime::Options& options() const { return options_; }

  runtime::DecodeGraphWarmupConfig decode_graph_warmup_config() const override;

  bool init(MasterStatus master_status) override;

  void update_last_step_result(std::vector<Batch>& batch) override;

  // return the active activation memory
  std::vector<int64_t> get_active_activation_memory() const override;

  // P/D
  bool pull_kv_blocks(const int32_t src_dp_size,
                      const int32_t src_dp_rank,
                      const std::vector<uint64_t>& src_cluster_ids,
                      const std::vector<std::string>& src_addrs,
                      const int32_t dst_dp_rank,
                      const std::vector<KVTransferMapping>& mappings,
                      const std::string& rpc_attempt_id = {}) override;

  HostTransferDispatch transfer_kv_blocks(
      const uint32_t dp_rank,
      const RoutedTransferBatch& batch) override;

  void transfer_kv_blocks(const uint32_t dp_rank,
                          const uint64_t batch_id,
                          const RoutedTransferBatch& batch) override;

  void prefetch_from_storage(
      const uint32_t dp_rank,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override;

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) override;

  void get_cache_info(std::vector<uint64_t>& cluster_ids,
                      std::vector<std::string>& addrs,
                      std::vector<uint16_t>& ports) override;

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports,
                    const int32_t src_dp_size,
                    const int32_t src_kv_split_size = 1) override;

  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports,
                      const int32_t src_dp_size,
                      const int32_t src_kv_split_size = 1) override;

  // P2P link for weight transfer - each worker links to one remote addr
 private:
  template <typename TargetEngine>
  friend class SpeculativeEngineBase;
  bool init_model(MasterStatus master_status);
  bool init_embedding_resources();
  bool initialize_kv_cache();
  std::vector<PreparedForwardInput> prepare_inputs(std::vector<Batch>& batch);
  void execute_batch(std::vector<Batch>& batch,
                     std::vector<PreparedForwardInput> prepared_inputs);
  std::vector<uint64_t> forward_input_sizes(
      const std::vector<PreparedForwardInput>& inputs) const;
  [[noreturn]] void abort_execution(const std::string& reason);
  void setup_workers(const runtime::Options& options);
  void process_group_test();

 private:
  // options
  runtime::Options options_;

  // dtype

  // quantization args
  QuantArgs quant_args_;

  // a list of process groups, with each process group handling a single device
  std::vector<std::unique_ptr<ProcessGroup>> process_groups_;

  // a list of workers, with each worker handling a partial of model
  std::vector<std::shared_ptr<WorkerClient>> worker_clients_;
  std::vector<uint32_t> store_worker_by_dp_;
  std::vector<int32_t> token_stripe_by_local_rank_;

  // common frequently used args
  uint32_t dp_size_;
  uint32_t cp_size_;
  uint32_t worker_clients_num_;
  // Worker dispatch spans every CP and TP rank in a DP replica. Cache heads
  // are partitioned only over TP; each CP rank keeps a complete token cache.
  uint32_t dp_local_size_;
  std::vector<std::vector<int32_t>> dp_worker_ranks_;
  uint32_t dp_local_tp_size_ = 0;

  bool layer_forward_interrupted_ = false;

  std::shared_ptr<DistManager> dist_manager_ = nullptr;

  std::unique_ptr<ThreadPool> threadpool_ = nullptr;

  // config for kv cache

  // Declared last so it is destroyed before the workers and thread pool.
  // Set once the receive worker pools are initialized; the coordinator itself
  // is created when the report endpoint is assigned.
  bool can_receive_embeddings_ = false;
  std::unique_ptr<EmbeddingReceiveCoordinator> embedding_receive_coordinator_;
};

}  // namespace xllm
