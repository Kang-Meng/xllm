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

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/kv_cache/cache_layout_builder.h"
#include "core/framework/kv_cache/kv_cache_capacity.h"
#include "core/framework/kv_cache/kv_cache_shape.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/runtime/llm_worker_impl.h"
#include "core/runtime/options.h"
#include "core/util/slice.h"

namespace xllm {
namespace {

constexpr int64_t kBlockCount = 2;
constexpr int64_t kBlockSize = 4;
constexpr int64_t kLayerCount = 1;

ModelArgs make_model_args() {
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(kLayerCount)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  return model_args;
}

KVCacheShape make_cache_shape(const ModelArgs& model_args) {
  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);
  return KVCacheShape(capacity, model_args, /*world_size=*/1);
}

KVCacheCreateOptions make_create_options(const torch::Device& device) {
  KVCacheCreateOptions create_options;
  create_options.device(device)
      .dtype(torch::kFloat32)
      .num_layers(kLayerCount)
      .model_type("test_model");
  return create_options;
}

runtime::Options make_runtime_options(bool enable_host_cache) {
  runtime::Options options;
  options.model_id("test_model-" + std::to_string(::getpid()))
      .master_node_addr("worker-hierarchy-cache-test")
      .block_size(kBlockSize)
      .world_size(1)
      .dp_size(1)
      .cp_size(1);
  if (enable_host_cache) {
    options.host_block_counts({{BlockType::KV, 16}, {BlockType::SWA, 16}});
  }
  return options;
}

ParallelArgs make_single_rank_parallel_args() {
  ParallelArgs args(/*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  args.host_cache_local_rank_ = 0;
  args.host_cache_local_world_size_ = 1;
  return args;
}

class TestHierarchyWorker final : public LLMWorkerImpl {
 public:
  TestHierarchyWorker(const ParallelArgs& parallel_args,
                      const torch::Device& device,
                      const runtime::Options& options,
                      const ModelArgs& model_args)
      : TestHierarchyWorker(
            options,
            ModelContext(
                parallel_args,
                model_args,
                QuantArgs(),
                torch::TensorOptions().dtype(torch::kFloat32).device(device))) {
  }

  TestHierarchyWorker(const runtime::Options& options, ModelContext context)
      : LLMWorkerImpl(context.get_parallel_args(),
                      context.get_tensor_options().device(),
                      options) {
    dtype_ = torch::kFloat32;
    context_ = std::move(context);
  }

  void initialize_hierarchy_cache(const KVCacheShape& cache_shape,
                                  const KVCacheCreateOptions& create_options) {
    allocate_kv_caches(kv_caches_, cache_shape, create_options);
    init_hierarchy_kv_cache_transfer(cache_shape, create_options);
  }

  std::shared_ptr<HierarchyKVCacheTransfer> recreate_hierarchy_transfer() {
    std::shared_ptr<HierarchyKVCacheTransfer> transfer =
        create_hierarchy_kv_cache_transfer();
    register_hierarchy_kv_cache(*transfer,
                                HierarchyKVCacheTransfer::CacheRole::TARGET,
                                compute_stream_.get());
    EXPECT_TRUE(transfer->finalize_registration());
    return transfer;
  }

  torch::Tensor key_cache() const { return kv_caches_.front().get_k_cache(); }

  void queue_blocked_step(std::promise<void> started,
                          std::future<void> release) {
    threadpool_.schedule(
        [started = std::move(started), release = std::move(release)]() mutable {
          started.set_value();
          release.wait();
        });
  }

  bool owns_npu_parallel_input_prepare() const override { return false; }
};

class WorkerHierarchyKVCacheTransferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() < 1) {
      GTEST_SKIP()
          << "An accelerator device is required for hierarchy KV transfer.";
    }

    device_ = std::make_unique<Device>(/*device_index=*/0);
    device_->set_device();
    device_->init_device_context();
  }

  std::unique_ptr<Device> device_;
};

TEST_F(WorkerHierarchyKVCacheTransferTest,
       DisabledHostCacheKeepsTransferUnbound) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*enable_host_cache=*/false),
                             model_args);
  worker.initialize_hierarchy_cache(cache_shape, create_options);

  EXPECT_EQ(worker.get_hierarchy_kv_cache_transfer(), nullptr);

  std::vector<BlockTransferInfo> transfer_info = {
      BlockTransferInfo(/*src_block_id=*/0, /*dst_block_id=*/1)};
  EXPECT_EQ(worker.transfer_kv_blocks(/*batch_id=*/1, transfer_info), 0U);
  Slice<BlockTransferInfo> transfer_slice(transfer_info);
  EXPECT_EQ(worker.prefetch_kv_blocks(transfer_slice, /*stats=*/nullptr),
            std::vector<uint8_t>({0}));
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       OverlapOffloadsCompletedBlockWithoutWaitingForNextStep) {
  constexpr int32_t kCompletedValue = 37;
  const ModelArgs model_args = make_model_args();
  const ParallelArgs parallel_args = make_single_rank_parallel_args();
  runtime::Options options = make_runtime_options(/*enable_host_cache=*/true);
  options.enable_schedule_overlap(true);
  TestHierarchyWorker worker(
      parallel_args, device_->unwrap(), options, model_args);
  worker.initialize_hierarchy_cache(make_cache_shape(model_args),
                                    make_create_options(device_->unwrap()));
  torch::Tensor key_cache = worker.key_cache();
  key_cache.zero_();
  key_cache[0].fill_(kCompletedValue);
  ASSERT_EQ(device_->synchronize_default_stream(), 0);

  std::promise<void> next_step_started;
  std::promise<void> release_next_step;
  std::future<void> started = next_step_started.get_future();
  worker.queue_blocked_step(std::move(next_step_started),
                            release_next_step.get_future());
  started.get();

  std::future<uint32_t> offload = std::async(std::launch::async, [&worker] {
    BlockTransferInfo info(/*src_block_id=*/0, /*dst_block_id=*/0);
    info.transfer_type = TransferType::D2H;
    return worker.transfer_kv_blocks(/*batch_id=*/1, {info});
  });
  const auto offload_status = offload.wait_for(std::chrono::seconds(5));
  release_next_step.set_value();
  EXPECT_EQ(offload_status, std::future_status::ready);
  ASSERT_EQ(offload.get(), 1U);

  BlockTransferInfo load(/*src_block_id=*/0, /*dst_block_id=*/1);
  load.transfer_type = TransferType::H2D;
  ASSERT_EQ(worker.transfer_kv_blocks(/*batch_id=*/2, {load}), 1U);
  ModelInputParams params;
  params.meta.batch_id = 2;
  params.meta.requires_host_restore = true;
  worker.get_hierarchy_kv_cache_transfer()->set_layer_synchronizer(params);
  ASSERT_TRUE(params.synchronize_layer(/*layer_idx=*/0));
  EXPECT_TRUE(torch::equal(key_cache[1],
                           torch::full_like(key_cache[1], kCompletedValue)));
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       RequiredRestoreRejectsMissingManager) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const ModelArgs model_args = make_model_args();
  const ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*enable_host_cache=*/false),
                             model_args);
  ModelInputParams params;
  params.meta.batch_id = 91;
  worker.set_hierarchy_layer_synchronizer(params);
  EXPECT_EQ(params.parallel.layer_wise_load_synchronizer, nullptr);
  params.meta.requires_host_restore = true;
  EXPECT_DEATH(worker.set_hierarchy_layer_synchronizer(params),
               "Missing Host restore manager");
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       SharedTransferCanBeClearedAndRecreatedFromSavedContext) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args = make_single_rank_parallel_args();
  TestHierarchyWorker worker(parallel_args,
                             device_->unwrap(),
                             make_runtime_options(/*enable_host_cache=*/true),
                             model_args);
  worker.initialize_hierarchy_cache(cache_shape, create_options);

  std::shared_ptr<HierarchyKVCacheTransfer> transfer =
      worker.get_hierarchy_kv_cache_transfer();
  ASSERT_NE(transfer, nullptr);
  std::weak_ptr<HierarchyKVCacheTransfer> original_transfer = transfer;
  transfer.reset();

  worker.clear_hierarchy_kv_cache_transfer();
  EXPECT_TRUE(original_transfer.expired());
  worker.clear_hierarchy_kv_cache_transfer();

  std::shared_ptr<HierarchyKVCacheTransfer> recreated_transfer =
      worker.recreate_hierarchy_transfer();
  ASSERT_NE(recreated_transfer, nullptr);
  EXPECT_EQ(worker.get_hierarchy_kv_cache_transfer(), nullptr);
  std::weak_ptr<HierarchyKVCacheTransfer> recreated_lifetime =
      recreated_transfer;
  worker.set_hierarchy_kv_cache_transfer(recreated_transfer);
  EXPECT_TRUE(recreated_transfer->supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::TARGET, BlockType::KV));
  recreated_transfer.reset();
  worker.clear_hierarchy_kv_cache_transfer();
  EXPECT_TRUE(recreated_lifetime.expired());
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       WorkerDestructionReleasesOwnedTransfer) {
  const ModelArgs model_args = make_model_args();
  const KVCacheShape cache_shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  const ParallelArgs parallel_args = make_single_rank_parallel_args();
  std::weak_ptr<HierarchyKVCacheTransfer> owned_transfer;

  {
    auto worker = std::make_unique<TestHierarchyWorker>(
        parallel_args,
        device_->unwrap(),
        make_runtime_options(/*enable_host_cache=*/true),
        model_args);
    worker->initialize_hierarchy_cache(cache_shape, create_options);
    std::shared_ptr<HierarchyKVCacheTransfer> transfer =
        worker->get_hierarchy_kv_cache_transfer();
    ASSERT_NE(transfer, nullptr);
    owned_transfer = transfer;
    transfer.reset();
  }

  EXPECT_TRUE(owned_transfer.expired());
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       EmptyHybridTargetInitializesAndResetsAcceptedTokens) {
  ModelArgs model_args = make_model_args();
  model_args.full_attention_interval(2);
  runtime::Options options = make_runtime_options(/*enable_host_cache=*/false);
  options.world_size(2)
      .dp_size(2)
      .num_speculative_tokens(/*num_speculative_tokens=*/3)
      .enable_speculative_decode(true)
      .enable_schedule_overlap(false);
  const ParallelArgs parallel_args(1, 2, 2, 1, nullptr, 1);
  TestHierarchyWorker worker(
      parallel_args, device_->unwrap(), options, model_args);

  for (bool has_previous_acceptance : {false, true}) {
    ForwardInput input;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    input.input_params.parallel.dp_global_token_nums = {4, 0};
    input.input_params.parallel.raw_dp_global_token_nums = {4, 0};
    if (has_previous_acceptance) {
      input.input_params.num_accepted_tokens_host = {4, 2};
      input.input_params.num_accepted_tokens =
          torch::tensor({4, 2}, torch::kInt32);
    }
    ForwardInput prepared;
    worker.prepare_work_before_execute(input, prepared);
    auto stream = device_->current_stream();
    ASSERT_TRUE(stream->wait_event(prepared.metadata_ready_event));
    ASSERT_EQ(stream->synchronize(), 0);

    EXPECT_EQ(prepared.input_params.meta.num_sequences, 0);
    EXPECT_EQ(prepared.token_ids.numel(), 1);
    EXPECT_EQ(prepared.input_params.num_accepted_tokens_host,
              std::vector<int64_t>({1}));
    const torch::Tensor& accepted = prepared.input_params.num_accepted_tokens;
    ASSERT_TRUE(accepted.defined());
    EXPECT_EQ(accepted.scalar_type(), torch::kInt32);
    EXPECT_EQ(accepted.device(), device_->unwrap());
    EXPECT_TRUE(torch::equal(accepted.cpu(), torch::ones({1}, torch::kInt32)));
    EXPECT_TRUE(
        torch::equal(prepared.input_params.embedding.linear_state_indices.cpu(),
                     torch::zeros({1}, torch::kInt32)));
  }
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       EmptyNonSpeculativeOrDenseTargetLeavesAcceptanceAbsent) {
  for (int32_t decoding_tokens : {1, 4}) {
    ModelArgs model_args = make_model_args();
    model_args.full_attention_interval(decoding_tokens == 1 ? 2 : 1);
    runtime::Options options =
        make_runtime_options(/*enable_host_cache=*/false);
    options.world_size(2)
        .dp_size(2)
        .num_speculative_tokens(decoding_tokens - 1)
        .enable_speculative_decode(decoding_tokens > 1)
        .enable_schedule_overlap(false);
    const ParallelArgs parallel_args(1, 2, 2, 1, nullptr, 1);
    TestHierarchyWorker worker(
        parallel_args, device_->unwrap(), options, model_args);
    ForwardInput input;
    input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    ForwardInput prepared;
    worker.prepare_work_before_execute(input, prepared);
    auto stream = device_->current_stream();
    ASSERT_TRUE(stream->wait_event(prepared.metadata_ready_event));
    ASSERT_EQ(stream->synchronize(), 0);

    EXPECT_EQ(prepared.token_ids.numel(), 1);
    EXPECT_TRUE(prepared.input_params.num_accepted_tokens_host.empty());
    EXPECT_FALSE(prepared.input_params.num_accepted_tokens.defined());
  }
}

TEST_F(WorkerHierarchyKVCacheTransferTest,
       RestoresParallelShardsAndDraftFromFreshHostCaches) {
  const char* master = std::getenv("XLLM_TEST_STORE_MASTER");
  if (master == nullptr) {
    GTEST_SKIP() << "Set XLLM_TEST_STORE_MASTER to a local TCP Mooncake Store.";
  }
  constexpr int32_t kWorldSize = 8;
  constexpr int32_t kCpSize = 4;
  using CacheRole = HierarchyKVCacheTransfer::CacheRole;
  struct SplitCase {
    int32_t size;
    bool draft;
    std::array<int32_t, kWorldSize> values;
    int32_t node_count = 1;
  };
  struct RankCache {
    std::vector<KVCache> target;
    std::vector<KVCache> draft;
    std::shared_ptr<HierarchyKVCacheTransfer> transfer;
  };
  std::vector<SplitCase> cases = {{0, true, {1, 1, 2, 2, 3, 3, 4, 4}},
                                  {1, false, {1, 1, 1, 1, 1, 1, 1, 1}},
                                  {2, false, {1, 1, 1, 1, 2, 2, 2, 2}},
                                  {4, true, {1, 1, 2, 2, 3, 3, 4, 4}},
                                  {8, true, {1, 2, 3, 4, 5, 6, 7, 8}}};
  const ModelArgs model_args = make_model_args();
  const KVCacheShape shape = make_cache_shape(model_args);
  const KVCacheCreateOptions create_options =
      make_create_options(device_->unwrap());
  std::unique_ptr<Stream> stream = device_->current_stream();
  // Simulated ranks share one device context. Each restore still creates
  // fresh target and draft caches, Host arenas and Store clients.
  const ModelContext model_context(
      make_single_rank_parallel_args(),
      model_args,
      QuantArgs(),
      torch::TensorOptions().dtype(torch::kFloat32).device(device_->unwrap()));
  constexpr bool canonical = true;
  if (canonical) {
    cases.emplace_back(SplitCase{1, false, {1, 1, 1, 1, 1, 1, 1, 1}, 2});
  }
  for (const SplitCase& topology : cases) {
    runtime::Options options = make_runtime_options(/*enable_host_cache=*/true);
    options.world_size(kWorldSize)
        .nnodes(canonical ? topology.node_count : kWorldSize)
        .cp_size(kCpSize)
        .enable_mla(true)
        .enable_kvcache_store(true)
        .store_protocol("tcp")
        .store_metadata_server("P2PHANDSHAKE")
        .store_master_server_address(master)
        .store_local_hostname("127.0.0.1:25100")
        .model_id("worker-split-test:" + std::to_string(::getpid()) + ":" +
                  std::to_string(topology.size) + ":" +
                  std::to_string(topology.node_count));
    const int32_t node_width = kWorldSize / topology.node_count;
    const int32_t stripe_width =
        kWorldSize / (topology.size > 0 ? topology.size : kCpSize);
    const auto initialize =
        [&](int32_t rank, bool restore, bool missing_draft, RankCache& cache) {
          ParallelArgs args(rank,
                            kWorldSize,
                            /*dp_size=*/1,
                            kCpSize,
                            /*process_group=*/nullptr,
                            /*ep_size=*/kWorldSize);
          args.kv_split_size(topology.size);
          args.host_cache_local_rank_ = rank % node_width;
          args.host_cache_local_world_size_ = node_width;
          runtime::Options rank_options = options;
          rank_options.node_rank(rank / node_width);
          TestHierarchyWorker worker(rank_options,
                                     model_context.with_parallel_args(args));
          allocate_kv_caches(cache.target, shape, create_options);
          const bool losing_replica =
              canonical && (rank % node_width) % stripe_width != 0;
          const int32_t value =
              topology.values[rank] + (losing_replica ? 100 : 0);
          cache.target.front().get_k_cache().fill_(restore ? 0 : value);
          cache.target.front().get_v_cache().fill_(restore ? 0 : value + 10);
          if (topology.draft) {
            allocate_kv_caches(cache.draft, shape, create_options);
            cache.draft.front().get_k_cache().fill_(restore ? 0 : value + 20);
            cache.draft.front().get_v_cache().fill_(restore ? 0 : value + 30);
          }
          ASSERT_EQ(device_->synchronize_default_stream(), 0);
          cache.transfer = worker.create_hierarchy_kv_cache_transfer();
          const auto register_cache = [&](std::vector<KVCache>& caches,
                                          CacheRole role,
                                          const std::string& component) {
            HierarchyKVCacheTransfer::CacheRegistration registration;
            registration.role = role;
            registration.device_kv_caches = &caches;
            registration.kv_cache_shape = shape;
            registration.create_options = create_options;
            registration.tensor_layout = make_cache_tensor_layout_context(
                args, model_args, kBlockSize, LinearAttentionPolicy());
            apply_cache_shape_layout(shape, &registration.tensor_layout);
            registration.producer_stream = stream.get();
            registration.store_key_component = component;
            cache.transfer->register_cache(std::move(registration));
          };
          register_cache(cache.target, CacheRole::TARGET, "main");
          if (topology.draft) {
            register_cache(cache.draft,
                           CacheRole::DRAFT,
                           missing_draft ? "missing-draft" : "draft");
          }
          ASSERT_TRUE(cache.transfer->finalize_registration());
          EXPECT_EQ(cache.transfer->owns_canonical_store(),
                    canonical && rank % node_width == 0);
        };
    const auto round_trip = [&](bool restore, bool missing_draft = false) {
      SCOPED_TRACE(::testing::Message()
                   << "size=" << topology.size
                   << " nodes=" << topology.node_count << " restore=" << restore
                   << " missing_draft=" << missing_draft);
      std::array<RankCache, kWorldSize> ranks;
      for (int32_t rank = 0; rank < kWorldSize; ++rank) {
        ASSERT_NO_FATAL_FAILURE(
            initialize(rank, restore, missing_draft, ranks[rank]));
      }
      BlockTransferInfo info(/*src_block_id=*/0, /*dst_block_id=*/0);
      std::fill(std::begin(info.hash_key), std::end(info.hash_key), 93);
      if (!restore) {
        info.transfer_type = TransferType::D2H;
        for (const RankCache& cache : ranks) {
          ASSERT_EQ(cache.transfer->transfer_kv_blocks(1, {info}), 1U);
        }
        info.transfer_type = TransferType::H2G;
        const int32_t writer_count = canonical ? 1 : kWorldSize;
        for (int32_t rank = 0; rank < writer_count; ++rank) {
          ASSERT_EQ(ranks[rank].transfer->transfer_kv_blocks(1, {info}), 1U);
        }
        if (topology.node_count == 1) {
          return;
        }
      } else {
        info.transfer_type = TransferType::G2H;
        std::vector<BlockTransferInfo> infos = {info};
        Slice<BlockTransferInfo> slice(infos);
        const int32_t reader_stride = canonical ? node_width : 1;
        for (int32_t rank = 0; rank < kWorldSize; rank += reader_stride) {
          ASSERT_EQ(
              ranks[rank].transfer->prefetch_kv_blocks(slice, nullptr),
              std::vector<uint8_t>({missing_draft ? uint8_t{0} : uint8_t{1}}));
        }
        if (missing_draft) {
          return;
        }
      }
      info.transfer_type = TransferType::H2D;
      info.dst_block_id = 1;
      for (int32_t rank = 0; rank < kWorldSize; ++rank) {
        SCOPED_TRACE(rank);
        const RankCache& cache = ranks[rank];
        ASSERT_EQ(cache.transfer->transfer_kv_blocks(2, {info}), 1U);
        ModelInputParams params;
        params.meta.batch_id = 2;
        params.meta.requires_host_restore = true;
        cache.transfer->set_layer_synchronizer(params);
        ASSERT_TRUE(params.synchronize_layer(/*layer_id=*/0));
        const auto expect_kv = [](const KVCache& kv_cache, int32_t expected) {
          const torch::Tensor key = kv_cache.get_k_cache()[1];
          const torch::Tensor value = kv_cache.get_v_cache()[1];
          EXPECT_TRUE(torch::equal(key, torch::full_like(key, expected)));
          EXPECT_TRUE(
              torch::equal(value, torch::full_like(value, expected + 10)));
        };
        expect_kv(cache.target.front(), topology.values[rank]);
        if (topology.draft) {
          ASSERT_TRUE(params.synchronize_draft_layer());
          expect_kv(cache.draft.front(), topology.values[rank] + 20);
        }
      }
    };
    ASSERT_NO_FATAL_FAILURE(round_trip(/*restore=*/false));
    ASSERT_NO_FATAL_FAILURE(round_trip(/*restore=*/true));
    if (topology.draft) {
      ASSERT_NO_FATAL_FAILURE(
          round_trip(/*restore=*/true, /*missing_draft=*/true));
    }
  }
}

}  // namespace
}  // namespace xllm
