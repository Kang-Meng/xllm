/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine_utils.h"
#include "core/distributed_runtime/llm_engine.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/platform/platform.h"
#include "framework/batch/batch.h"
#include "framework/block/block_manager_pool.h"
#include "framework/config/execution_config.h"
#include "framework/request/request.h"
#include "framework/request/stopping_checker.h"

namespace xllm {
namespace {

RoutedTransferBatch make_shared_transfer_batch(
    std::vector<BlockTransferInfo> transfers) {
  RoutedTransferBatch batch;
  batch.shared_transfers = std::move(transfers);
  return batch;
}

TEST(DraftEngineCacheTest, WorkerRanksBuildWithoutControllerClients) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        runtime::Options target;
        target.node_rank(1)
            .dp_size(1)
            .cp_size(8)
            .tp_size(1)
            .speculative_algorithm("DFlash2");
        const runtime::Options draft =
            build_draft_engine_options(target, /*world_size=*/0);
        std::_Exit(draft.node_rank() == 1 && draft.cp_size() == 8 &&
                           draft.is_draft_engine()
                       ? 0
                       : 1);
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(DraftEngineCacheTest, CpPrefillBudgetMatchesDraftTensorParallelCache) {
  if (!Platform::uses_cp_independent_tp_for_block_diffusion_draft()) {
    GTEST_SKIP() << "Requires CP-independent draft tensor parallelism";
  }
  runtime::Options target;
  target.dp_size(1).cp_size(8).tp_size(1).speculative_algorithm("DFlash2");
  const runtime::Options draft =
      build_draft_engine_options(target, /*world_size=*/8);
  ModelArgs args;
  args.model_type("qwen3").n_layers(5).n_heads(32).n_kv_heads(8).head_dim(128);
  KVCacheEstimateOptions estimate;
  estimate.dtype = torch::kBFloat16;
  estimate.cache_size_in_bytes = 409600;
  estimate.block_size = 16;
  estimate.world_size = draft.world_size() / draft.dp_size() / draft.cp_size();
  estimate.n_local_kv_heads =
      std::max<int64_t>(1, args.n_kv_heads().value() / estimate.world_size);
  estimate.is_draft_engine = draft.is_draft_engine();
  const KVCacheCapacity capacity = estimate_kv_cache_capacity(args, estimate);

  // Five BF16 layers, K+V, 16 tokens and one local 128-wide KV head:
  // each TP8 rank pays 40,960 bytes per block, so this budget fits ten.
  EXPECT_EQ(capacity.slot_size(), 512);
  EXPECT_EQ(capacity.n_blocks(), 10);
  const KVCacheShape worker_shape(capacity, args, /*world_size=*/8);
  EXPECT_EQ(worker_shape.key_cache_shape(),
            (std::vector<int64_t>{10, 1, 16, 128}));
  EXPECT_EQ(worker_shape.value_cache_shape(),
            (std::vector<int64_t>{10, 1, 16, 128}));
  EXPECT_EQ(target.cp_size(), 8);
  EXPECT_EQ(target.tp_size(), 1);
}

TEST(DraftEngineCacheTest, CpDraftRetainsDataParallelOwnership) {
  if (!Platform::uses_cp_independent_tp_for_block_diffusion_draft()) {
    GTEST_SKIP() << "Requires CP-independent draft tensor parallelism";
  }
  runtime::Options target;
  target.world_size(16).dp_size(2).cp_size(4).tp_size(2).speculative_algorithm(
      "DFlash2");
  const runtime::Options draft =
      build_draft_engine_options(target, /*world_size=*/16);
  EXPECT_EQ(draft.world_size(), 16);
  EXPECT_EQ(draft.dp_size(), 2);
  EXPECT_EQ(draft.cp_size(), 1);
  EXPECT_EQ(draft.tp_size(), 8);
}

TEST(DraftEngineCacheTest, PreservesDecodeAndNonBlockDiffusionLayouts) {
  runtime::Options target;
  target.world_size(8).dp_size(1).cp_size(1).tp_size(8).speculative_algorithm(
      "DFlash2");
  const runtime::Options decode =
      build_draft_engine_options(target, /*world_size=*/8);
  EXPECT_EQ(decode.cp_size(), 1);
  EXPECT_EQ(decode.tp_size(), 8);

  target.cp_size(8).tp_size(1).speculative_algorithm("MTP");
  const runtime::Options mtp =
      build_draft_engine_options(target, /*world_size=*/8);
  EXPECT_EQ(mtp.cp_size(), 8);
  EXPECT_EQ(mtp.tp_size(), 1);
}

class RecordingWorker final : public WorkerClient {
 public:
  void prefetch_from_storage(
      const std::shared_ptr<const StoragePrefetchRequest>& request,
      std::shared_ptr<PrefetchResult> result,
      size_t worker_index) override {
    prefetch_request_ = request;
    prefetch_result_ = std::move(result);
    prefetch_index_ = worker_index;
  }

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const std::vector<BlockTransferInfo>& blocks,
      uint32_t timeout_ms = 0) override {
    ++probe_count_;
    probe_blocks_ = blocks;
    probe_timeout_ms_ = timeout_ms;
    if (probe_reply_.has_value()) {
      return folly::makeSemiFuture(*probe_reply_);
    }
    return folly::makeSemiFuture(std::vector<uint8_t>(blocks.size(), 1));
  }

  folly::SemiFuture<uint32_t> transfer_kv_blocks(
      const std::vector<BlockTransferInfo>& infos) override {
    ++offload_count_;
    offload_infos_ = infos;
    return folly::makeSemiFuture(static_cast<uint32_t>(infos.size()));
  }

  void transfer_kv_blocks(
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& infos) override {
    ++load_count_;
    load_batch_id_ = batch_id;
    load_infos_ = infos;
  }

  uint32_t offload_count_ = 0;
  uint32_t probe_count_ = 0;
  uint32_t probe_timeout_ms_ = 0;
  std::vector<BlockTransferInfo> probe_blocks_;
  std::optional<std::vector<uint8_t>> probe_reply_;
  uint32_t load_count_ = 0;
  uint64_t load_batch_id_ = 0;
  std::vector<BlockTransferInfo> offload_infos_;
  std::vector<BlockTransferInfo> load_infos_;
  std::shared_ptr<const StoragePrefetchRequest> prefetch_request_;
  std::shared_ptr<PrefetchResult> prefetch_result_;
  size_t prefetch_index_ = 0;
};

class ClientEngine final : public LLMEngine {
 public:
  ClientEngine(runtime::Options options,
               std::vector<std::shared_ptr<WorkerClient>> clients)
      : LLMEngine(std::move(options), std::move(clients)) {}

  void register_host_restore_for_test(
      uint32_t dp_rank,
      uint64_t batch_id,
      const RoutedTransferBatch& batch,
      std::span<const int32_t> token_stripe_by_local_rank) {
    register_host_restore(worker_clients_,
                          dp_rank,
                          dp_size_,
                          dp_local_size_,
                          batch_id,
                          batch,
                          token_stripe_by_local_rank);
  }
};

class RestoreAckWorker final : public WorkerClient {
 public:
  explicit RestoreAckWorker(std::future<void> ack = {})
      : ack_(std::move(ack)) {}

  void transfer_kv_blocks(
      uint64_t /*unused*/,
      const std::vector<BlockTransferInfo>& /*unused*/) override {
    entered.set_value();
    if (ack_.valid()) {
      ack_.get();
    }
  }

  std::promise<void> entered;

 private:
  std::future<void> ack_;
};

TEST(EngineHostRestoreTest, SubmitsInParallelAndWaitsForEveryAck) {
  using namespace std::chrono_literals;
  std::promise<void> slow_ack;
  auto slow_worker = std::make_shared<RestoreAckWorker>(slow_ack.get_future());
  auto fast_worker = std::make_shared<RestoreAckWorker>();
  runtime::Options options;
  options.world_size(2).dp_size(1).cp_size(1).max_host_memory_utilization(0.8);
  ClientEngine engine(std::move(options), {slow_worker, fast_worker});
  BlockTransferInfo info(/*src_block_id=*/3, /*dst_block_id=*/7);
  info.transfer_type = TransferType::H2D;
  auto registration = std::async(std::launch::async, [&] {
    engine.transfer_kv_blocks(/*dp_rank=*/0,
                              /*batch_id=*/123,
                              make_shared_transfer_batch({info}));
  });
  auto release_ack = folly::makeGuard([&] { slow_ack.set_value(); });

  ASSERT_EQ(slow_worker->entered.get_future().wait_for(5s),
            std::future_status::ready);
  ASSERT_EQ(fast_worker->entered.get_future().wait_for(5s),
            std::future_status::ready);
  EXPECT_EQ(registration.wait_for(20ms), std::future_status::timeout);

  slow_ack.set_value();
  release_ack.dismiss();
  EXPECT_EQ(registration.wait_for(5s), std::future_status::ready);
  EXPECT_NO_THROW(registration.get());
}

TEST(EngineHostRestoreTest, RegistrationWaitHasItsOwnDeadline) {
  using namespace std::chrono_literals;
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        ExecutionConfig::get_instance().forward_execution_timeout_ms(5000);
        auto worker = std::make_shared<RestoreAckWorker>(std::async(
            std::launch::async, [] { std::this_thread::sleep_for(2s); }));
        runtime::Options options;
        options.world_size(1).dp_size(1).cp_size(1).max_host_memory_utilization(
            0.8);
        ClientEngine engine(std::move(options), {worker});
        BlockTransferInfo info(/*src_block_id=*/3, /*dst_block_id=*/7);
        info.transfer_type = TransferType::H2D;
        engine.transfer_kv_blocks(/*dp_rank=*/0,
                                  /*batch_id=*/123,
                                  make_shared_transfer_batch({info}));
      },
      "H2D registration wait failed for batch_id=123");
}

struct TransferTopology {
  uint32_t workers_;
  uint32_t dp_;
  uint32_t cp_;
  uint32_t rank_;
  std::vector<uint32_t> expected_;
};

class EngineHostTransferTest
    : public ::testing::TestWithParam<TransferTopology> {};

TEST_P(EngineHostTransferTest, TransfersEveryShardInOnlyTheRequestedDpGroup) {
  const auto& topology = GetParam();
  std::vector<std::shared_ptr<WorkerClient>> clients;
  clients.reserve(topology.workers_);
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  workers.reserve(topology.workers_);
  for (uint32_t i = 0; i < topology.workers_; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  runtime::Options options;
  options.world_size(static_cast<int32_t>(topology.workers_))
      .dp_size(static_cast<int32_t>(topology.dp_))
      .cp_size(static_cast<int32_t>(topology.cp_))
      .max_host_memory_utilization(0.8);
  options.nnodes(topology.dp_);
  ClientEngine engine(std::move(options), std::move(clients));
  BlockTransferInfo info(/*src_block_id=*/3, /*dst_block_id=*/7);
  info.transfer_type = TransferType::D2H;
  info.block_type = BlockType::KV;
  std::fill(std::begin(info.hash_key), std::end(info.hash_key), 42);
  auto futures = engine.transfer_kv_blocks(topology.rank_,
                                           make_shared_transfer_batch({info}));
  EXPECT_EQ(futures.target_count, topology.expected_.size());
  EXPECT_EQ(futures.replies.size(), topology.expected_.size());
  for (auto& future : futures.replies) {
    EXPECT_EQ(std::move(future).get(), 1U);
  }
  info.transfer_type = TransferType::H2D;
  engine.transfer_kv_blocks(topology.rank_,
                            /*batch_id=*/123,
                            make_shared_transfer_batch({info}));
  engine.transfer_kv_blocks(
      topology.rank_, /*batch_id=*/124, RoutedTransferBatch{});
  std::vector<uint32_t> offloaded;
  std::vector<uint32_t> loaded;
  offloaded.reserve(topology.workers_);
  loaded.reserve(topology.workers_);
  for (uint32_t i = 0; i < topology.workers_; ++i) {
    const auto& worker = *workers[i];
    EXPECT_LE(worker.offload_count_, 1U);
    EXPECT_LE(worker.load_count_, 1U);
    if (worker.offload_count_ != 0) {
      offloaded.emplace_back(i);
      ASSERT_EQ(worker.offload_infos_.size(), 1U);
      EXPECT_EQ(worker.offload_infos_[0].src_block_id, 3);
      EXPECT_EQ(worker.offload_infos_[0].dst_block_id, 7);
      EXPECT_EQ(worker.offload_infos_[0].transfer_type, TransferType::D2H);
    }
    if (worker.load_count_ == 0) {
      continue;
    }
    loaded.emplace_back(i);
    EXPECT_EQ(worker.load_batch_id_, 123U);
    ASSERT_EQ(worker.load_infos_.size(), 1U);
    EXPECT_EQ(worker.load_infos_[0].src_block_id, 3);
    EXPECT_EQ(worker.load_infos_[0].dst_block_id, 7);
    EXPECT_EQ(worker.load_infos_[0].block_type, BlockType::KV);
    EXPECT_EQ(worker.load_infos_[0].transfer_type, TransferType::H2D);
    EXPECT_TRUE(std::equal(std::begin(info.hash_key),
                           std::end(info.hash_key),
                           std::begin(worker.load_infos_[0].hash_key)));
  }
  EXPECT_EQ(offloaded, topology.expected_);
  EXPECT_EQ(loaded, topology.expected_);

  info.transfer_type = TransferType::H2G;
  const std::vector<uint32_t> store_workers = {topology.expected_.front()};
  auto puts = engine.transfer_kv_blocks(topology.rank_,
                                        make_shared_transfer_batch({info}));
  EXPECT_EQ(puts.target_count, store_workers.size());
  ASSERT_EQ(puts.replies.size(), store_workers.size());
  for (auto& put : puts.replies) {
    EXPECT_EQ(std::move(put).get(), 1U);
  }
  for (uint32_t rank : topology.expected_) {
    const bool puts_to_store =
        std::find(store_workers.begin(), store_workers.end(), rank) !=
        store_workers.end();
    EXPECT_EQ(workers[rank]->offload_count_, puts_to_store ? 2U : 1U);
    EXPECT_EQ(workers[rank]->offload_infos_.front().transfer_type,
              puts_to_store ? TransferType::H2G : TransferType::D2H);
  }
}

TEST_P(EngineHostTransferTest, PrefetchIntersectsStoreReadersAtFirstMiss) {
  const auto& topology = GetParam();
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  clients.reserve(topology.workers_);
  workers.reserve(topology.workers_);
  for (uint32_t i = 0; i < topology.workers_; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  runtime::Options options;
  options.world_size(static_cast<int32_t>(topology.workers_))
      .dp_size(static_cast<int32_t>(topology.dp_))
      .cp_size(static_cast<int32_t>(topology.cp_))
      .prefetch_timeout(0)
      .prefetch_batch_size(5)
      .max_host_memory_utilization(0.8);
  options.nnodes(topology.dp_);
  ClientEngine engine(std::move(options), std::move(clients));
  auto request = std::make_shared<StoragePrefetchRequest>();
  for (int32_t i = 0; i < 5; ++i) {
    BlockTransferInfo info(/*src_block_id=*/i, /*dst_block_id=*/i);
    info.transfer_type = TransferType::G2H;
    request->blocks.emplace_back(info);
  }
  size_t callbacks = 0;
  size_t common_prefix = 0;
  engine.prefetch_from_storage(
      topology.rank_,
      request,
      [] { return false; },
      [&](PrefetchSummary summary) {
        ++callbacks;
        common_prefix = 0;
        while (common_prefix < summary.hits.size() &&
               summary.hits[common_prefix] != 0) {
          ++common_prefix;
        }
      });
  std::vector<uint32_t> prefetched;
  prefetched.reserve(topology.workers_);
  for (uint32_t i = 0; i < topology.workers_; ++i) {
    if (workers[i]->prefetch_request_ != nullptr) {
      prefetched.emplace_back(i);
    }
  }
  const std::vector<uint32_t> expected = {topology.expected_.front()};
  ASSERT_EQ(prefetched, expected);
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto& worker = *workers[expected[i]];
    ASSERT_EQ(worker.prefetch_request_->block_count(), request->block_count());
    EXPECT_EQ(worker.prefetch_index_, i);
    EXPECT_EQ(worker.prefetch_result_->worker_count(), expected.size());
    EXPECT_EQ(callbacks, 0U);
    const bool last = i + 1 == expected.size();
    const std::vector<uint8_t> block_hits =
        last ? std::vector<uint8_t>{1, 1, 1, 0, 1}
             : std::vector<uint8_t>{1, 1, 1, 1, 1};
    EXPECT_EQ(worker.prefetch_result_->record_batch_result(i, block_hits),
              PrefetchControl::STOP);
    EXPECT_EQ(callbacks, 0U);
    worker.prefetch_result_->mark_worker_ended(i, /*worker_ok=*/true);
  }
  EXPECT_EQ(callbacks, 1U);
  EXPECT_EQ(common_prefix, 3U);
}

INSTANTIATE_TEST_SUITE_P(
    DpCp,
    EngineHostTransferTest,
    ::testing::Values(
        TransferTopology{8, 1, 1, 0, {0, 1, 2, 3, 4, 5, 6, 7}},
        TransferTopology{8, 1, 4, 0, {0, 1, 2, 3, 4, 5, 6, 7}},
        TransferTopology{16, 2, 1, 1, {8, 9, 10, 11, 12, 13, 14, 15}},
        TransferTopology{16, 2, 4, 0, {0, 1, 2, 3, 4, 5, 6, 7}},
        TransferTopology{16, 2, 4, 1, {8, 9, 10, 11, 12, 13, 14, 15}}));

class StepCaptureWorker final : public WorkerClient {
 public:
  folly::SemiFuture<std::optional<RawForwardOutput>> step_remote_async(
      const ForwardInput& inputs) override {
    ++step_count_;
    captured_token_ids_ =
        inputs.token_ids.defined() ? inputs.token_ids.clone() : torch::Tensor();
    captured_is_graph_warmup_ = inputs.input_params.meta.is_graph_warmup;
    RawForwardOutput output;
    RawSampleOutput sample;
    RawToken token;
    token.id = 5;
    sample.tokens.emplace_back(std::move(token));
    output.outputs.emplace_back(std::move(sample));
    return folly::makeSemiFuture(
        std::optional<RawForwardOutput>(std::move(output)));
  }

  uint32_t step_count() const { return step_count_; }
  bool captured_is_graph_warmup() const { return captured_is_graph_warmup_; }
  const torch::Tensor& captured_token_ids() const {
    return captured_token_ids_;
  }

 private:
  uint32_t step_count_ = 0;
  bool captured_is_graph_warmup_ = false;
  torch::Tensor captured_token_ids_;
};

std::shared_ptr<Request> make_overlap_step_request(
    bool is_graph_warmup = false) {
  const std::vector<int32_t> prompt{1, 2, 3, 4};
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(32);
  stopping_checker.set_max_context_len(30000);
  stopping_checker.set_ignore_eos(true);
  RequestState req_state("x",
                         prompt,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt.size() + 30000,
                         /*n=*/1,
                         /*best_of=*/1,
                         /*logprobs=*/false,
                         /*stream=*/false,
                         /*echo=*/false,
                         /*skip_special_tokens=*/false,
                         /*enable_schedule_overlap=*/false,
                         /*output_func=*/nullptr,
                         /*outputs_func=*/nullptr);
  req_state.is_graph_warmup = is_graph_warmup;
  return std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
}

class EngineWarmupInputTest
    : public ::testing::TestWithParam<std::tuple<bool, bool>> {
 protected:
  void TearDown() override {
    ExecutionConfig::get_instance() = original_execution_;
  }

 private:
  ExecutionConfig original_execution_ = ExecutionConfig::get_instance();
};

TEST_P(EngineWarmupInputTest, MarksEmptyDpOnlyForStaticKernelWarmup) {
  const bool static_kernel = std::get<0>(GetParam());
  const bool warmup = std::get<1>(GetParam());
  ExecutionConfig::get_instance().enable_static_kernel() = static_kernel;
  ExecutionConfig::get_instance().enable_graph() = true;
  auto active = std::make_shared<StepCaptureWorker>();
  auto empty = std::make_shared<StepCaptureWorker>();
  runtime::Options options;
  options.world_size(2).dp_size(2).cp_size(1);
  ClientEngine engine(std::move(options), {active, empty});
  BlockManagerPool::Options pool_options;
  pool_options.num_blocks(32).kv_block_size(4);
  BlockManagerPool pool(pool_options.dp_size(2));
  auto request = make_overlap_step_request(warmup);
  Sequence* sequence = request->sequences().front().get();
  ASSERT_TRUE(pool.try_allocate(sequence));
  sequence->kv_state().set_kv_cache_tokens_num(0);
  std::vector<Batch> batches(2);
  batches[0] = Batch(sequence);
  engine.step(batches);
  EXPECT_EQ(active->step_count(), 1U);
  EXPECT_EQ(empty->step_count(), 1U);
  EXPECT_EQ(active->captured_is_graph_warmup(), warmup);
  EXPECT_EQ(empty->captured_is_graph_warmup(), static_kernel && warmup);
  EXPECT_TRUE(active->captured_token_ids().defined());
  EXPECT_FALSE(empty->captured_token_ids().defined());
}

INSTANTIATE_TEST_SUITE_P(StaticKernelAndWarmup,
                         EngineWarmupInputTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()));

TEST(LLMEngineOverlapOwnershipTest, CpDispatchPreservesBatchPinsUntilRelease) {
  // CP ranks receive global tokens; the batch retains its inflight pins.
  std::vector<std::shared_ptr<StepCaptureWorker>> workers;
  std::vector<std::shared_ptr<WorkerClient>> clients;
  workers.reserve(2);
  clients.reserve(2);
  for (int32_t worker_rank = 0; worker_rank < 2; ++worker_rank) {
    auto worker = std::make_shared<StepCaptureWorker>();
    workers.emplace_back(worker);
    clients.emplace_back(std::move(worker));
  }
  runtime::Options options;
  options.world_size(2).dp_size(1).cp_size(2).enable_schedule_overlap(true);
  ClientEngine engine(std::move(options), std::move(clients));

  BlockManagerPool::Options pool_options;
  pool_options.num_blocks(32).kv_block_size(4);
  BlockManagerPool pool(pool_options);
  auto request = make_overlap_step_request();
  Sequence* sequence = request->sequences().front().get();
  ASSERT_TRUE(pool.try_allocate(sequence));
  ASSERT_GT(sequence->kv_state().num_blocks(BlockType::KV), 0u);
  // A prefill batch processes every prompt token: no KV tokens yet.
  sequence->kv_state().set_kv_cache_tokens_num(0);

  std::vector<Batch> batches;
  batches.emplace_back(sequence);
  const auto kv_blocks = sequence->kv_state().blocks(BlockType::KV);
  ASSERT_FALSE(kv_blocks.empty());
  EXPECT_EQ(kv_blocks.front().ref_count(), 2u);
  engine.step(batches);

  // Both CP ranks ran the same batch with byte-identical token inputs.
  for (const auto& worker : workers) {
    ASSERT_EQ(worker->step_count(), 1u);
    EXPECT_TRUE(torch::equal(worker->captured_token_ids(),
                             torch::tensor({1, 2, 3, 4}, torch::kInt32)));
  }

  EXPECT_EQ(kv_blocks.front().ref_count(), 2u);
  batches.clear();
  EXPECT_EQ(kv_blocks.front().ref_count(), 1u);
}

TEST(TokenStripeRoutingTest, BuildTokenStripeByLocalRank) {
  EXPECT_TRUE(build_token_stripe_by_local_rank(0, 2, false).empty());
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 1, false),
            (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 1, true),
            (std::vector<int32_t>{0, 0, 0, 0}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/false),
            (std::vector<int32_t>{0, 0, 1, 1}));
  EXPECT_EQ(build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/true),
            (std::vector<int32_t>{0, 1, 0, 1}));
  EXPECT_EQ(build_token_stripe_by_local_rank(8, 4, /*adjacent_dcp=*/false),
            (std::vector<int32_t>{0, 0, 1, 1, 2, 2, 3, 3}));
  EXPECT_EQ(build_token_stripe_by_local_rank(8, 4, /*adjacent_dcp=*/true),
            (std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3}));

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(build_token_stripe_by_local_rank(3, 2, false),
               "must be divisible by kv_split_size");
}

TEST(TokenStripeRoutingTest, UsesAdjacentDcpTokenStripes) {
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/2, /*kv_split_size=*/2, "qwen3_5"));
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/1, "qwen3_5"));
#if defined(USE_NPU)
  const auto saved_model_impl = ModelConfig::get_instance().model_impl();
  const auto saved_kernel_backend =
      KernelConfig::get_instance().npu_kernel_backend();
  auto restore = folly::makeGuard([&] {
    ModelConfig::get_instance().model_impl(saved_model_impl);
    KernelConfig::get_instance().npu_kernel_backend(saved_kernel_backend);
  });

  ModelConfig::get_instance().model_impl("python");
  EXPECT_TRUE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "qwen3_5"));
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "glm_moe_dsa"));

  ModelConfig::get_instance().model_impl("cpp");
  KernelConfig::get_instance().npu_kernel_backend("TORCH");
  EXPECT_TRUE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "glm_moe_dsa"));
  KernelConfig::get_instance().npu_kernel_backend("ATB");
  EXPECT_FALSE(uses_adjacent_dcp_token_stripes(
      /*cp_size=*/1, /*kv_split_size=*/2, "qwen3_5"));
#endif
}

TEST(EngineHostTransferRoutingTest, MultiStripeRoutesPerWorkerForD2HAndH2G) {
  // dp_width = 4, kv_split = 2, contiguous stripes {0, 0, 1, 1}.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const std::vector<uint32_t> store_workers = {0};
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(4, 2, /*adjacent_dcp=*/false);

  BlockTransferInfo kv_s0(/*src_block_id=*/10, /*dst_block_id=*/100);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;

  BlockTransferInfo kv_s1(/*src_block_id=*/10, /*dst_block_id=*/101);
  kv_s1.transfer_type = TransferType::D2H;
  kv_s1.block_type = BlockType::KV;

  BlockTransferInfo linear_info(/*src_block_id=*/20, /*dst_block_id=*/200);
  linear_info.transfer_type = TransferType::D2H;
  linear_info.block_type = BlockType::LINEAR;
  linear_info.checkpoint_row = 3;

  RoutedTransferBatch batch;
  batch.kv_by_stripe = {{kv_s0}, {kv_s1}};
  batch.shared_transfers = {linear_info};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         store_workers,
                                         stripes,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 4U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{2, 2, 2, 2}));
  for (auto& reply : dispatch.replies) {
    EXPECT_EQ(std::move(reply).get(), 2U);
  }
  for (size_t rank = 0; rank < 4; ++rank) {
    ASSERT_EQ(workers[rank]->offload_infos_.size(), 2U);
    EXPECT_EQ(workers[rank]->offload_infos_[0].dst_block_id,
              rank < 2 ? 100 : 101);
    EXPECT_EQ(workers[rank]->offload_infos_[1].block_type, BlockType::LINEAR);
    EXPECT_EQ(workers[rank]->offload_infos_[1].checkpoint_row, 3U);
  }

  // H2G flattens all stripes and dispatches only to the store worker.
  batch.kv_by_stripe[0][0].transfer_type = TransferType::H2G;
  batch.kv_by_stripe[1][0].transfer_type = TransferType::H2G;
  batch.shared_transfers[0].transfer_type = TransferType::H2G;
  auto h2g = dispatch_host_transfer(clients,
                                    /*dp_rank=*/0,
                                    /*dp_size=*/1,
                                    /*dp_width=*/4,
                                    store_workers,
                                    stripes,
                                    batch);
  EXPECT_EQ(h2g.target_count, 1U);
  EXPECT_EQ(h2g.expected_counts, (std::vector<size_t>{3}));
  EXPECT_EQ(std::move(h2g.replies.front()).get(), 3U);
  EXPECT_EQ(workers[0]->offload_count_, 2U);
  ASSERT_EQ(workers[0]->offload_infos_.size(), 3U);
  EXPECT_EQ(workers[1]->offload_count_, 1U);
}

TEST(EngineHostTransferRoutingTest,
     MultiStripeWithEqualWorkersAndStripesRoutesEachStripeOnly) {
  // dp_width == kv_split == 2, adjacent stripes {0, 1}.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 2; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const std::vector<uint32_t> store_workers = {0};
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(2, 2, /*adjacent_dcp=*/true);

  BlockTransferInfo kv_s0(/*src_block_id=*/100, /*dst_block_id=*/10);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;

  BlockTransferInfo kv_s1(/*src_block_id=*/101, /*dst_block_id=*/10);
  kv_s1.transfer_type = TransferType::D2H;
  kv_s1.block_type = BlockType::KV;

  RoutedTransferBatch batch;
  batch.kv_by_stripe = {{kv_s0}, {kv_s1}};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/2,
                                         store_workers,
                                         stripes,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 2U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{1, 1}));
  for (auto& reply : dispatch.replies) {
    EXPECT_EQ(std::move(reply).get(), 1U);
  }
  ASSERT_EQ(workers[0]->offload_infos_.size(), 1U);
  EXPECT_EQ(workers[0]->offload_infos_[0].src_block_id, 100);
  ASSERT_EQ(workers[1]->offload_infos_.size(), 1U);
  EXPECT_EQ(workers[1]->offload_infos_[0].src_block_id, 101);
}

TEST(EngineHostTransferRoutingTest,
     DispatchStorageProbeIntersectsStoreWorkers) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 3; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  workers[0]->probe_reply_ = std::vector<uint8_t>{1, 1, 0};
  workers[2]->probe_reply_ = std::vector<uint8_t>{1, 0, 1};

  BlockTransferInfo b0(-1, -1);
  b0.block_type = BlockType::LINEAR;
  std::vector<BlockTransferInfo> blocks = {b0, b0, b0};

  // Single store worker forwards directly without querying other workers.
  auto single = dispatch_storage_probe(clients, {0}, blocks).get();
  EXPECT_EQ(single, (std::vector<uint8_t>{1, 1, 0}));
  EXPECT_EQ(workers[0]->probe_count_, 1U);
  EXPECT_EQ(workers[1]->probe_count_, 0U);
  EXPECT_EQ(workers[2]->probe_count_, 0U);

  // Multiple store workers intersect per-block presence with logical AND.
  auto multi =
      dispatch_storage_probe(clients, {0, 2}, blocks, /*timeout_ms=*/45000)
          .get();
  EXPECT_EQ(multi, (std::vector<uint8_t>{1, 0, 0}));
  EXPECT_EQ(workers[0]->probe_count_, 2U);
  EXPECT_EQ(workers[2]->probe_count_, 1U);
  EXPECT_EQ(workers[0]->probe_timeout_ms_, 45000U);
  EXPECT_EQ(workers[2]->probe_timeout_ms_, 45000U);
}

TEST(EngineHostTransferRoutingTest,
     PartialStripeSingleZeroDoesNotBroadcastToOtherStripes) {
  // dp_width = 4, kv_split = 4, stripes {0, 1, 2, 3}.
  // Simulate offload dedup where stripes 1..3 already hit Host and only stripe
  // 0 needs D2H, so kv_by_stripe.size() == 1.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const std::vector<uint32_t> store_workers = {0};
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false);

  BlockTransferInfo kv_s0(/*src_block_id=*/40, /*dst_block_id=*/4);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;

  RoutedTransferBatch batch;
  batch.kv_by_stripe = {{kv_s0}};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         store_workers,
                                         stripes,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 1U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{1}));
  ASSERT_EQ(dispatch.replies.size(), 1U);
  EXPECT_EQ(std::move(dispatch.replies[0]).get(), 1U);

  EXPECT_EQ(workers[0]->offload_count_, 1U);
  ASSERT_EQ(workers[0]->offload_infos_.size(), 1U);
  EXPECT_EQ(workers[0]->offload_infos_[0].src_block_id, 40);
  EXPECT_EQ(workers[1]->offload_count_, 0U);
  EXPECT_EQ(workers[2]->offload_count_, 0U);
  EXPECT_EQ(workers[3]->offload_count_, 0U);
}

TEST(EngineHostTransferRoutingTest,
     PartialStripeSparseSubsetDoesNotCrashAndDeliversShared) {
  // dp_width = 4, kv_split = 4, stripes {0, 1, 2, 3}.
  // Stripes 0 and 2 have KV (kv_by_stripe.size() == 3 < 4), while stripe 3 has
  // no KV (already in Host). Must not crash on stripe 3, and shared LINEAR
  // still goes to every rank.
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  const std::vector<uint32_t> store_workers = {0};
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false);

  BlockTransferInfo kv_s0(/*src_block_id=*/10, /*dst_block_id=*/1);
  kv_s0.transfer_type = TransferType::D2H;
  kv_s0.block_type = BlockType::KV;

  BlockTransferInfo kv_s2(/*src_block_id=*/12, /*dst_block_id=*/3);
  kv_s2.transfer_type = TransferType::D2H;
  kv_s2.block_type = BlockType::KV;

  BlockTransferInfo linear(/*src_block_id=*/99, /*dst_block_id=*/9);
  linear.transfer_type = TransferType::D2H;
  linear.block_type = BlockType::LINEAR;

  RoutedTransferBatch batch;
  batch.kv_by_stripe = {{kv_s0}, {}, {kv_s2}};
  batch.shared_transfers = {linear};

  auto dispatch = dispatch_host_transfer(clients,
                                         /*dp_rank=*/0,
                                         /*dp_size=*/1,
                                         /*dp_width=*/4,
                                         store_workers,
                                         stripes,
                                         batch);
  EXPECT_EQ(dispatch.target_count, 4U);
  EXPECT_EQ(dispatch.expected_counts, (std::vector<size_t>{2, 1, 2, 1}));
  for (size_t i = 0; i < dispatch.replies.size(); ++i) {
    EXPECT_EQ(std::move(dispatch.replies[i]).get(),
              dispatch.expected_counts[i]);
  }
  ASSERT_EQ(workers[0]->offload_infos_.size(), 2U);
  EXPECT_EQ(workers[0]->offload_infos_[0].src_block_id, 10);
  EXPECT_EQ(workers[0]->offload_infos_[1].block_type, BlockType::LINEAR);

  ASSERT_EQ(workers[1]->offload_infos_.size(), 1U);
  EXPECT_EQ(workers[1]->offload_infos_[0].block_type, BlockType::LINEAR);

  ASSERT_EQ(workers[2]->offload_infos_.size(), 2U);
  EXPECT_EQ(workers[2]->offload_infos_[0].src_block_id, 12);
  EXPECT_EQ(workers[2]->offload_infos_[1].block_type, BlockType::LINEAR);

  ASSERT_EQ(workers[3]->offload_infos_.size(), 1U);
  EXPECT_EQ(workers[3]->offload_infos_[0].block_type, BlockType::LINEAR);
}

TEST(EngineHostRestoreTest,
     RegisterHostRestorePartialStripeRoutesOnlyNonEmptyWorkers) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  runtime::Options options;
  options.world_size(4).dp_size(1).cp_size(1).max_host_memory_utilization(0.8);
  ClientEngine engine(std::move(options), clients);
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false);

  BlockTransferInfo kv_s0(/*src_block_id=*/1, /*dst_block_id=*/10);
  kv_s0.transfer_type = TransferType::H2D;
  kv_s0.block_type = BlockType::KV;

  BlockTransferInfo kv_s2(/*src_block_id=*/3, /*dst_block_id=*/12);
  kv_s2.transfer_type = TransferType::H2D;
  kv_s2.block_type = BlockType::KV;

  // Case (a): partial stripes without shared_transfers -> only workers 0 & 2
  // receive H2D registration and the call completes promptly.
  RoutedTransferBatch partial_kv;
  partial_kv.kv_by_stripe = {{kv_s0}, {}, {kv_s2}};
  engine.register_host_restore_for_test(
      /*dp_rank=*/0, /*batch_id=*/701, partial_kv, stripes);
  EXPECT_EQ(workers[0]->load_count_, 1U);
  EXPECT_EQ(workers[0]->load_batch_id_, 701U);
  ASSERT_EQ(workers[0]->load_infos_.size(), 1U);
  EXPECT_EQ(workers[0]->load_infos_[0].dst_block_id, 10);
  EXPECT_EQ(workers[1]->load_count_, 0U);
  EXPECT_EQ(workers[2]->load_count_, 1U);
  EXPECT_EQ(workers[2]->load_batch_id_, 701U);
  ASSERT_EQ(workers[2]->load_infos_.size(), 1U);
  EXPECT_EQ(workers[2]->load_infos_[0].dst_block_id, 12);
  EXPECT_EQ(workers[3]->load_count_, 0U);

  // Case (b): partial stripes + shared LINEAR -> all 4 workers register;
  // stripes 0 & 2 get KV+LINEAR while stripes 1 & 3 get LINEAR only.
  BlockTransferInfo linear(/*src_block_id=*/9, /*dst_block_id=*/99);
  linear.transfer_type = TransferType::H2D;
  linear.block_type = BlockType::LINEAR;
  RoutedTransferBatch with_shared = partial_kv;
  with_shared.shared_transfers = {linear};
  engine.register_host_restore_for_test(
      /*dp_rank=*/0, /*batch_id=*/702, with_shared, stripes);
  EXPECT_EQ(workers[0]->load_count_, 2U);
  ASSERT_EQ(workers[0]->load_infos_.size(), 2U);
  EXPECT_EQ(workers[1]->load_count_, 1U);
  ASSERT_EQ(workers[1]->load_infos_.size(), 1U);
  EXPECT_EQ(workers[1]->load_infos_[0].block_type, BlockType::LINEAR);
  EXPECT_EQ(workers[2]->load_count_, 2U);
  ASSERT_EQ(workers[2]->load_infos_.size(), 2U);
  EXPECT_EQ(workers[3]->load_count_, 1U);
  ASSERT_EQ(workers[3]->load_infos_.size(), 1U);
  EXPECT_EQ(workers[3]->load_infos_[0].block_type, BlockType::LINEAR);
}

TEST(EngineHostRestoreTest, RegisterHostRestoreEmptyBatchReturnsImmediately) {
  std::vector<std::shared_ptr<WorkerClient>> clients;
  std::vector<std::shared_ptr<RecordingWorker>> workers;
  for (int i = 0; i < 4; ++i) {
    auto worker = std::make_shared<RecordingWorker>();
    clients.emplace_back(worker);
    workers.emplace_back(std::move(worker));
  }
  runtime::Options options;
  options.world_size(4).dp_size(1).cp_size(1).max_host_memory_utilization(0.8);
  ClientEngine engine(std::move(options), clients);
  const std::vector<int32_t> stripes =
      build_token_stripe_by_local_rank(4, 4, /*adjacent_dcp=*/false);

  RoutedTransferBatch empty_batch;
  empty_batch.kv_by_stripe = {{}, {}, {}};
  engine.register_host_restore_for_test(
      /*dp_rank=*/0, /*batch_id=*/703, empty_batch, stripes);
  for (const auto& worker : workers) {
    EXPECT_EQ(worker->load_count_, 0U);
  }
}

}  // namespace
}  // namespace xllm
