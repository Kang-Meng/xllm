/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "framework/kv_cache_transfer/hierarchy_kv_cache_transfer.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/framework/config/scheduler_config.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {
namespace {

BlockTypeTensorMap transfer_tensors(const KVCache& cache, BlockType type) {
  return cache.get_block_type_tensors(type, /*checkpoint_row=*/0);
}

std::string unique_canonical_key(const char* tag) {
  static std::atomic<uint64_t> counter{0};
  return std::string(tag) + ":" + std::to_string(::getpid()) + ":" +
         std::to_string(counter.fetch_add(1));
}

HierarchyKVCacheTransfer::Options make_canonical_options(const char* tag) {
  HierarchyKVCacheTransfer::Options options;
  options.host_cache_token_stripe_by_rank({0}).host_cache_instance_key(
      unique_canonical_key(tag));
  return options;
}

CacheTensorLayoutContext make_single_rank_layout(const ModelArgs& args,
                                                 const KVCacheShape& shape,
                                                 int64_t block_size) {
  ParallelArgs parallel(
      /*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr);
  CacheTensorLayoutContext layout = make_cache_tensor_layout_context(
      parallel, args, block_size, LinearAttentionPolicy());
  apply_cache_shape_layout(shape, &layout);
  return layout;
}

class CompressedKVHostTransferTest
    : public ::testing::TestWithParam<std::vector<int32_t>> {};

TEST_P(CompressedKVHostTransferTest, LogicalRequestRestoresAllPhysicalGroups) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(0);
  device.set_device();
  device.init_device_context();
  const std::vector<int32_t>& ratios = GetParam();
  const int64_t layer_count = static_cast<int64_t>(ratios.size());
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(4).n_blocks(2);
  ModelArgs model_args;
  model_args.model_type("deepseek_v4").n_layers(layer_count);
  const KVCacheShape cache_shape(capacity, model_args, 1);
  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(layer_count)
      .model_type("deepseek_v4")
      .block_size(128)
      .head_dim(16)
      .index_head_dim(8)
      .window_size(128)
      .compress_ratios(ratios);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);
  for (KVCache& cache : caches) {
    cache.get_swa_cache()[1].fill_(-7);
    for (const KVCacheTensor& tensor : cache.get_cache_tensors()) {
      if (tensor.role == KVCacheTensorRole::KEY ||
          tensor.role == KVCacheTensorRole::INDEX ||
          tensor.role == KVCacheTensorRole::INDEX_SCALE) {
        tensor.tensor[0].fill_(3);
        tensor.tensor[1].zero_();
      }
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("dsv4-compressed");
  transfer_options
      .host_block_counts({{BlockType::KV, 16}, {BlockType::SWA, 16}})
      .layers_wise_copy_batchs(1);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  const auto tensor_layout = make_single_rank_layout(
      model_args, cache_shape, create_options.block_size());
  HierarchyKVCacheTransfer transfer(transfer_options,
                                    device.unwrap(),
                                    compute_stream.get(),
                                    &caches,
                                    cache_shape,
                                    create_options,
                                    tensor_layout);
  ASSERT_TRUE(transfer.supports_block_type(BlockType::KV));
  ASSERT_TRUE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::TARGET, BlockType::KV));
  EXPECT_FALSE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::KV));

  BlockTransferInfo offload(0, 0);
  offload.block_type = BlockType::KV;
  offload.transfer_type = TransferType::D2H;
  ASSERT_EQ(transfer.transfer_kv_blocks(17, {offload}), 1U);
  BlockTransferInfo load(0, 1);
  load.block_type = BlockType::KV;
  load.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(17, {load}), 1U);
  ModelInputParams input_params;
  input_params.meta.batch_id = 17;
  input_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(input_params);
  ASSERT_TRUE(input_params.synchronize_all_layers());
  for (KVCache& cache : caches) {
    for (const KVCacheTensor& tensor : cache.get_cache_tensors()) {
      if (tensor.role == KVCacheTensorRole::KEY ||
          tensor.role == KVCacheTensorRole::INDEX ||
          tensor.role == KVCacheTensorRole::INDEX_SCALE) {
        EXPECT_TRUE(torch::equal(tensor.tensor[0], tensor.tensor[1]));
      }
    }
    EXPECT_TRUE(torch::all(cache.get_swa_cache()[1] == -7).item<bool>());
  }
}

INSTANTIATE_TEST_SUITE_P(PhysicalGroups,
                         CompressedKVHostTransferTest,
                         ::testing::Values(std::vector<int32_t>{4},
                                           std::vector<int32_t>{128},
                                           std::vector<int32_t>{1, 4, 128, 4}));

TEST(HierarchyKVCacheTransferTest,
     OneHistoryResourceCopiesHeterogeneousPlanes) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for hierarchy KV transfer.";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::TensorOptions options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());
  std::vector<KVCache> caches;
  caches.reserve(3);
  caches.emplace_back(KVCacheTensors{torch::zeros({3, 8, 1, 4}, options), {}});
  caches.emplace_back(KVCacheTensors{torch::zeros({3, 4, 1, 4}, options), {}});
  IndexedKVCacheTensors indexed;
  indexed.kv_cache_tensors.key_cache = torch::zeros({3, 4, 1, 4}, options);
  indexed.index_cache = torch::zeros({3, 4, 1, 2}, options.dtype(torch::kInt8));
  indexed.index_cache_scale =
      torch::zeros({3, 4, 1}, options.dtype(torch::kFloat16));
  indexed.kpool_tail = torch::full({3, 2, 4, 4}, 45, options);
  indexed.kpool_tail[1].fill_(-1);
  caches.emplace_back(indexed);
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         caches[layer].get_block_type_tensors(BlockType::KV)) {
      tensor[0].fill_(static_cast<int32_t>(role) + layer + 1);
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("heterogeneous-planes");
  transfer_options.host_block_counts({{BlockType::KV, 16}})
      .layers_wise_copy_batchs(2);
  KVCacheCreateOptions create_options;
  create_options.block_size(128);
  CacheTensorLayoutContext tensor_layout;
  tensor_layout.block_token_capacity = 128;
  tensor_layout.kv_head_count = 1;
  tensor_layout.has_grouped_cache_layout = true;
  std::unique_ptr<Stream> stream = device.current_stream();
  HierarchyKVCacheTransfer transfer(transfer_options,
                                    device.unwrap(),
                                    stream.get(),
                                    &caches,
                                    KVCacheShape{},
                                    create_options,
                                    tensor_layout);
  ASSERT_TRUE(transfer.supports_block_type(BlockType::KV));
  EXPECT_FALSE(transfer.supports_block_type(BlockType::LINEAR));
  BlockTransferInfo offload(/*src_id=*/0, /*dst_id=*/0);
  offload.transfer_type = TransferType::D2H;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/18, {offload}), 1U);
  BlockTransferInfo load(/*src_id=*/0, /*dst_id=*/1);
  load.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/18, {load}), 1U);
  ModelInputParams params;
  params.meta.batch_id = 18;
  params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(params);
  ASSERT_TRUE(params.synchronize_all_layers());
  for (const KVCache& cache : caches) {
    for (const auto& [role, tensor] :
         cache.get_block_type_tensors(BlockType::KV)) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[1]));
    }
  }
  EXPECT_TRUE(torch::all(indexed.kpool_tail[0] == 45).item<bool>());
  EXPECT_TRUE(torch::all(indexed.kpool_tail[1] == -1).item<bool>());
}

#if defined(USE_NPU)
class DecodeDsaHierarchyTransferTest : public ::testing::TestWithParam<bool> {};

TEST_P(DecodeDsaHierarchyTransferTest, RoundTripsMixedPlacementKv) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An NPU is required for Decode DSA Host KV transfer.";
  }
  const bool use_store = GetParam();
  const char* master = std::getenv("XLLM_TEST_STORE_MASTER");
  if (use_store && master == nullptr) {
    GTEST_SKIP() << "Set XLLM_TEST_STORE_MASTER to an active Mooncake Store.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> producer = device.get_stream_from_pool();
  const c10::StreamGuard guard = producer->set_stream_guard();
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .enable_mla(true)
      .kv_lora_rank(512)
      .qk_rope_head_dim(64)
      .index_n_heads(1)
      .index_head_dim(128);
  KVCacheCapacity capacity;
  capacity.block_size(128).n_blocks(2).decode_dsa_host_block_limit(2);
  const KVCacheShape decode_shape(capacity, args, /*world_size=*/1);
  capacity.decode_dsa_host_block_limit(0);
  const KVCacheShape prefill_shape(capacity, args, /*world_size=*/1);
  KVCacheCreateOptions prefill_options;
  prefill_options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .model_type(args.model_type())
      .block_size(128)
      .enable_lighting_indexer(true);
  KVCacheCreateOptions decode_options = prefill_options;
  decode_options.tensor_allocator(dsa_decode_host_kv_allocator());
  std::vector<KVCache> decode_caches;
  allocate_kv_caches(decode_caches, decode_shape, decode_options);
  const BlockTypeTensorMap decode =
      transfer_tensors(decode_caches[0], BlockType::KV);
  ASSERT_TRUE(decode.at(KVCacheTensorRole::KEY).is_cpu());
  ASSERT_TRUE(decode.at(KVCacheTensorRole::VALUE).is_cpu());
  ASSERT_EQ(decode.at(KVCacheTensorRole::INDEX).device(), device.unwrap());
  for (const auto& [role, tensor] : decode) {
    tensor[0].fill_(static_cast<int32_t>(role) + 1);
    tensor[1].zero_();
  }

  auto options = make_canonical_options("decode-dsa");
  options.host_block_counts({{BlockType::KV, 2}})
      .instance_role(InstanceRole::DECODE);
  if (use_store) {
    options.enable_kvcache_store(true)
        .store_protocol("tcp")
        .store_master_server_address(master)
        .store_metadata_server("P2PHANDSHAKE")
        .store_namespace(
            options.host_cache_instance_key() + ":" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
  }
  std::vector<KVCache> prefill_caches;
  auto transfer = std::make_unique<HierarchyKVCacheTransfer>(
      options,
      device.unwrap(),
      producer.get(),
      &decode_caches,
      decode_shape,
      decode_options,
      make_single_rank_layout(args, decode_shape, /*block_size=*/128));
  std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash{};
  BlockTransferInfo info(/*src_id=*/0,
                         /*dst_id=*/1,
                         hash.data(),
                         TransferType::D2H,
                         BlockType::KV);
  ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/1, {info}), 1U);

  const std::vector<KVCache>* restored = &decode_caches;
  if (use_store) {
    info.transfer_type = TransferType::H2G;
    ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/1, {info}), 1U);
    transfer.reset();
    allocate_kv_caches(prefill_caches, prefill_shape, prefill_options);
    options.instance_role(InstanceRole::PREFILL)
        .host_cache_instance_key(unique_canonical_key("prefill-dsa"));
    transfer = std::make_unique<HierarchyKVCacheTransfer>(
        options,
        device.unwrap(),
        producer.get(),
        &prefill_caches,
        prefill_shape,
        prefill_options,
        make_single_rank_layout(args, prefill_shape, /*block_size=*/128));
    std::vector<BlockTransferInfo> fetch{
        {-1, 0, hash.data(), TransferType::G2H, BlockType::KV}};
    Slice<BlockTransferInfo> fetch_slice(fetch);
    ASSERT_EQ(transfer->prefetch_kv_blocks(fetch_slice, /*stats=*/nullptr),
              (std::vector<uint8_t>{1}));
    restored = &prefill_caches;
  }
  const BlockTransferInfo load(/*src_id=*/use_store ? 0 : 1,
                               /*dst_id=*/1,
                               hash.data(),
                               TransferType::H2D,
                               BlockType::KV);
  ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/2, {load}), 1U);
  ModelInputParams params;
  params.meta.batch_id = 2;
  params.meta.requires_host_restore = true;
  transfer->set_layer_synchronizer(params);
  ASSERT_TRUE(params.synchronize_all_layers());
  const BlockTypeTensorMap restored_tensors =
      transfer_tensors(restored->front(), BlockType::KV);
  ASSERT_EQ(restored_tensors.size(), decode.size());
  for (const auto& [role, tensor] : decode) {
    EXPECT_TRUE(
        torch::equal(tensor[0].cpu(), restored_tensors.at(role)[1].cpu()))
        << KVCacheTensorRole(role).to_string();
  }
}

INSTANTIATE_TEST_SUITE_P(HostCacheAndStore,
                         DecodeDsaHierarchyTransferTest,
                         ::testing::Bool());
#endif

class V41HierarchyTransferTest : public ::testing::TestWithParam<bool> {};

TEST_P(V41HierarchyTransferTest, TokenSourceLayersRoundTripAllRoles) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "A healthy accelerator is required for hierarchy KV transfer";
  }
  const char* master = std::getenv("XLLM_TEST_STORE_MASTER");
  if (GetParam() && master == nullptr) {
    GTEST_SKIP()
        << "Set XLLM_TEST_STORE_MASTER to a Mooncake master with an active "
           "storage node; host-only coverage is the /0 case";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  KVCacheCapacity capacity;
  capacity.block_size(128).swa_count(4).n_blocks(4);
  ModelArgs args;
  args.model_type("deepseek_v41");
  const KVCacheShape shape(capacity, args, /*world_size=*/1);
  KVCacheCreateOptions options;
  options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(6)
      .model_type("deepseek_v41")
      .block_size(128)
      .head_dim(16)
      .index_head_dim(8)
      .window_size(128)
      .compress_ratios({0, 0, 2, 2, 1, 1})
      .kv_source_layer_ids({2, 4});
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);
  HierarchyKVCacheTransfer::Options transfer_options;
  transfer_options
      .host_block_counts({{BlockType::KV, 16}, {BlockType::SWA, 16}})
      .layers_wise_copy_batchs(2)
      .instance_role(GetParam() ? InstanceRole::DECODE : InstanceRole::PREFILL);
  if (GetParam()) {
    const char* protocol = std::getenv("XLLM_TEST_STORE_PROTOCOL");
    const char* devices = std::getenv("XLLM_TEST_STORE_RDMA_DEVICES");
    transfer_options.enable_kvcache_store(true)
        .store_protocol(protocol == nullptr ? "tcp" : protocol)
        .store_rdma_devices(devices == nullptr ? "" : devices)
        .store_master_server_address(master)
        .store_metadata_server("P2PHANDSHAKE")
        .store_namespace(
            "v41-hierarchy-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
  }
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  const auto tensor_layout =
      make_single_rank_layout(args, shape, options.block_size());
  auto make_transfer = [&]() {
    HierarchyKVCacheTransfer::Options instance_options = transfer_options;
    instance_options.host_cache_token_stripe_by_rank({0})
        .host_cache_instance_key(unique_canonical_key("v41-roles"));
    return std::make_unique<HierarchyKVCacheTransfer>(instance_options,
                                                      device.unwrap(),
                                                      compute_stream.get(),
                                                      &caches,
                                                      shape,
                                                      options,
                                                      tensor_layout);
  };
  auto transfer = make_transfer();
  ASSERT_TRUE(transfer->supports_block_type(BlockType::KV));
  EXPECT_FALSE(transfer->supports_block_type(BlockType::LINEAR));
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    for (KVCache& cache : caches) {
      for (const auto& [role, tensor] : transfer_tensors(cache, type)) {
        tensor[1].fill_(static_cast<int32_t>(role) + 1);
        tensor[2].zero_();
      }
    }
    ASSERT_EQ(device.synchronize_default_stream(), 0);
    std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash{};
    hash.fill(static_cast<uint8_t>(type));
    BlockTransferInfo offload(
        /*src_id=*/1, /*dst_id=*/0, hash.data(), TransferType::D2H, type);
    ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/81, {offload}), 1u);
    if (GetParam()) {
      offload.transfer_type = TransferType::H2G;
      ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/81, {offload}), 1u);
    }
  }
  if (GetParam()) {
    // Fresh Host buffers on P must fetch objects produced by D, rather than
    // accidentally reading the writer's D2H staging memory.
    transfer.reset();
    transfer_options.instance_role(InstanceRole::PREFILL);
    transfer = make_transfer();
  }
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash{};
    hash.fill(static_cast<uint8_t>(type));
    if (GetParam()) {
      std::vector<BlockTransferInfo> infos;
      infos.emplace_back(-1, 1, hash.data(), TransferType::G2H, type);
      Slice<BlockTransferInfo> slice(infos);
      // Read into a different Host block; H2D cannot reuse the D2H buffer.
      EXPECT_EQ(transfer->prefetch_kv_blocks(slice, /*stats=*/nullptr),
                (std::vector<uint8_t>{1}));
    }
    BlockTransferInfo load(/*src_id=*/GetParam() ? 1 : 0,
                           /*dst_id=*/2,
                           hash.data(),
                           TransferType::H2D,
                           type);
    ASSERT_EQ(transfer->transfer_kv_blocks(/*batch_id=*/81, {load}), 1u);
    ModelInputParams params;
    params.meta.batch_id = 81;
    params.meta.requires_host_restore = true;
    transfer->set_layer_synchronizer(params);
    for (int32_t layer = 0; layer < 6; ++layer) {
      ASSERT_TRUE(params.synchronize_layer(layer));
    }
    for (KVCache& cache : caches) {
      for (const auto& [role, tensor] : transfer_tensors(cache, type)) {
        EXPECT_TRUE(torch::equal(tensor[1], tensor[2]))
            << static_cast<int32_t>(role);
      }
    }
  }
}

TEST_P(V41HierarchyTransferTest,
       DSparkRestoresTargetAndDraftFromOneCheckpoint) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "An accelerator is required for hierarchy KV transfer";
  }
  const char* master = std::getenv("XLLM_TEST_STORE_MASTER");
  if (GetParam() && master == nullptr) {
    GTEST_SKIP() << "Set XLLM_TEST_STORE_MASTER to an active Mooncake Store";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  for (const int64_t window : {128, 512}) {
    for (const bool has_c1 : {false, true}) {
      SCOPED_TRACE(window);
      SCOPED_TRACE(has_c1);
      KVCacheCapacity capacity;
      capacity.block_size(128).swa_count(4).n_blocks(4);
      ModelArgs args;
      args.model_type("deepseek_v41");
      const KVCacheShape shape(capacity, args, /*world_size=*/1);
      KVCacheCreateOptions target_options;
      target_options.device(device.unwrap())
          .dtype(torch::kBFloat16)
          .num_layers(6)
          .model_type("deepseek_v41")
          .block_size(128)
          .head_dim(16)
          .index_head_dim(8)
          .window_size(window)
          .compress_ratios(has_c1 ? std::vector<int32_t>{0, 0, 2, 2, 1, 1}
                                  : std::vector<int32_t>{0, 0, 2, 2, 0, 0})
          .kv_source_layer_ids(has_c1 ? std::vector<int32_t>{2, 4}
                                      : std::vector<int32_t>{2});
      KVCacheCreateOptions draft_options = target_options;
      draft_options.model_type("deepseek_v41_dspark")
          .num_layers(3)
          .compress_ratios({0, 0, 0})
          .kv_source_layer_ids({});
      std::vector<KVCache> target_caches;
      std::vector<KVCache> draft_caches;
      allocate_kv_caches(target_caches, shape, target_options);
      allocate_kv_caches(draft_caches, shape, draft_options);
      HierarchyKVCacheTransfer::Options transfer_options;
      transfer_options
          .host_block_counts({{BlockType::KV, 16}, {BlockType::SWA, 16}})
          .layers_wise_copy_batchs(2)
          .instance_role(GetParam() ? InstanceRole::DECODE
                                    : InstanceRole::PREFILL);
      if (GetParam()) {
        const char* protocol = std::getenv("XLLM_TEST_STORE_PROTOCOL");
        const char* devices = std::getenv("XLLM_TEST_STORE_RDMA_DEVICES");
        transfer_options.enable_kvcache_store(true)
            .store_protocol(protocol == nullptr ? "tcp" : protocol)
            .store_rdma_devices(devices == nullptr ? "" : devices)
            .store_master_server_address(master)
            .store_metadata_server("P2PHANDSHAKE")
            .store_namespace("v41-dspark-" +
                             std::to_string(std::chrono::steady_clock::now()
                                                .time_since_epoch()
                                                .count()));
      }
      bool is_reader = false;
      auto make_transfer = [&](const std::string& draft_component) {
        auto role_options = transfer_options;
        role_options.host_cache_token_stripe_by_rank({0})
            .host_cache_instance_key(unique_canonical_key("v41-dspark"));
        if (is_reader) {
          role_options.instance_role(InstanceRole::PREFILL);
        }
        auto transfer = std::make_unique<HierarchyKVCacheTransfer>(
            role_options, device.unwrap());
        const auto grouped_layout =
            make_single_rank_layout(args, shape, target_options.block_size());
        HierarchyKVCacheTransfer::CacheRegistration registration;
        registration.role = HierarchyKVCacheTransfer::CacheRole::DRAFT;
        registration.device_kv_caches = &draft_caches;
        registration.kv_cache_shape = shape;
        registration.create_options = draft_options;
        registration.tensor_layout = grouped_layout;
        registration.producer_stream = compute_stream.get();
        registration.store_key_component = draft_component;
        transfer->register_cache(registration);
        registration.role = HierarchyKVCacheTransfer::CacheRole::TARGET;
        registration.device_kv_caches = &target_caches;
        registration.create_options = target_options;
        registration.tensor_layout = grouped_layout;
        registration.store_key_component = "main";
        transfer->register_cache(registration);
        CHECK(transfer->finalize_registration());
        return transfer;
      };
      auto transfer = make_transfer("spec_draft::dspark::v41-test");
      EXPECT_TRUE(transfer->supports_block_type(
          HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::SWA));
      EXPECT_FALSE(transfer->supports_block_type(
          HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::KV));
      const std::vector<BlockType> block_types = {BlockType::SWA,
                                                  BlockType::KV};
      std::vector<BlockTransferInfo> offloads;
      std::vector<BlockTransferInfo> gets;
      std::vector<BlockTransferInfo> loads;
      for (const BlockType type : block_types) {
        for (size_t layer = 0; layer < target_caches.size(); ++layer) {
          for (const auto& [role, tensor] :
               transfer_tensors(target_caches[layer], type)) {
            tensor[1].fill_(static_cast<int32_t>(role) + layer + 1);
            tensor[2].zero_();
          }
        }
        for (size_t layer = 0; layer < draft_caches.size(); ++layer) {
          for (const auto& [role, tensor] :
               transfer_tensors(draft_caches[layer], type)) {
            tensor[1].fill_(static_cast<int32_t>(role) + layer + 31);
            tensor[2].zero_();
          }
        }
        std::array<uint8_t, XXH3_128BITS_HASH_VALUE_LEN> hash{};
        hash.fill(static_cast<uint8_t>(type));
        const int64_t host_row = 7;
        offloads.emplace_back(
            1, host_row, hash.data(), TransferType::D2H, type);
        gets.emplace_back(-1, 0, hash.data(), TransferType::G2H, type);
        loads.emplace_back(
            GetParam() ? 0 : host_row, 2, hash.data(), TransferType::H2D, type);
      }
      ASSERT_EQ(device.synchronize_default_stream(), 0);
      ASSERT_EQ(transfer->transfer_kv_blocks(91, offloads), block_types.size());
      if (GetParam()) {
        for (BlockTransferInfo& offload : offloads) {
          offload.transfer_type = TransferType::H2G;
        }
        ASSERT_EQ(transfer->transfer_kv_blocks(91, offloads),
                  block_types.size());
        is_reader = true;
        transfer.reset();
        transfer = make_transfer("spec_draft::dspark::different-weights");
        Slice<BlockTransferInfo> missing_draft(gets);
        std::vector<uint8_t> expected(block_types.size(), 1);
        expected[0] = 0;
        EXPECT_EQ(transfer->prefetch_kv_blocks(missing_draft, nullptr),
                  expected);
        transfer.reset();
        transfer = make_transfer("spec_draft::dspark::v41-test");
        Slice<BlockTransferInfo> slice(gets);
        ASSERT_EQ(transfer->prefetch_kv_blocks(slice, nullptr),
                  std::vector<uint8_t>(block_types.size(), 1));
      }
      ASSERT_EQ(transfer->transfer_kv_blocks(92, loads), block_types.size());
      ModelInputParams params;
      params.meta.batch_id = 92;
      params.meta.requires_host_restore = true;
      transfer->set_layer_synchronizer(params);
      for (int32_t layer = 0; layer < 6; ++layer) {
        ASSERT_TRUE(params.synchronize_layer(layer));
      }
      ASSERT_TRUE(params.synchronize_draft_layer());
      for (const BlockType type : block_types) {
        for (const auto* caches : {&target_caches, &draft_caches}) {
          for (const KVCache& cache : *caches) {
            for (const auto& [role, tensor] : transfer_tensors(cache, type)) {
              EXPECT_TRUE(torch::equal(tensor[1], tensor[2]))
                  << static_cast<int32_t>(type) << ":"
                  << static_cast<int32_t>(role);
            }
          }
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Transport,
                         V41HierarchyTransferTest,
                         ::testing::Bool());

TEST(HierarchyKVCacheTransferTest,
     RoundTripPublishesStrategyLayerReadyGranularity) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  constexpr int64_t kBlockCount = 2;
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kLayerCount = 4;
  constexpr int64_t kSourceBlockId = 0;
  constexpr int64_t kDestinationBlockId = 1;
  constexpr uint64_t kBatchId = 7;

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  KVCacheCapacity capacity;
  capacity.n_blocks(kBlockCount).block_size(kBlockSize);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(kLayerCount)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);

  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(kLayerCount)
      .model_type("test_model");
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);
  ASSERT_EQ(caches.size(), static_cast<size_t>(kLayerCount));

  for (size_t layer_index = 0; layer_index < caches.size(); ++layer_index) {
    const double layer_value = static_cast<double>(layer_index);
    caches[layer_index].get_k_cache()[kSourceBlockId].fill_(3.0 + layer_value);
    caches[layer_index].get_v_cache()[kSourceBlockId].fill_(7.0 + layer_value);
    caches[layer_index].get_k_cache()[kDestinationBlockId].zero_();
    caches[layer_index].get_v_cache()[kDestinationBlockId].zero_();
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("layer-ready");
  transfer_options.host_block_counts({{BlockType::KV, 16}})
      .layers_wise_copy_batchs(2);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  HierarchyKVCacheTransfer transfer(
      transfer_options,
      device.unwrap(),
      compute_stream.get(),
      &caches,
      cache_shape,
      create_options,
      make_single_rank_layout(model_args, cache_shape, kBlockSize));

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  // A missing handle fails the batch by throwing (the former process abort
  // was degraded so one lost registration cannot restart the whole group);
  // assert the throw and its message instead of a death.
  auto expect_missing_handle_failure = [&transfer](ModelInputParams& params) {
    try {
      transfer.set_layer_synchronizer(params);
      FAIL() << "expected the missing-handle batch failure";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find("Host restore handle missing"),
                std::string::npos);
    }
  };
  ModelInputParams missing;
  missing.meta.batch_id = kBatchId;
  missing.meta.requires_host_restore = true;
  expect_missing_handle_failure(missing);

  BlockTransferInfo offload_info(kSourceBlockId, /*dst_block_id=*/0);
  offload_info.block_type = BlockType::KV;
  offload_info.transfer_type = TransferType::D2H;
  EXPECT_EQ(transfer.transfer_kv_blocks(kBatchId, {offload_info}), 1U);

  BlockTransferInfo load_info(/*src_block_id=*/0, kDestinationBlockId);
  load_info.block_type = BlockType::KV;
  load_info.transfer_type = TransferType::H2D;
  EXPECT_EQ(transfer.transfer_kv_blocks(kBatchId, {load_info}), 1U);

  missing.meta.batch_id = kBatchId + 1;
  expect_missing_handle_failure(missing);

  ModelInputParams input_params;
  input_params.meta.batch_id = kBatchId;
  input_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(input_params);
  ASSERT_NE(input_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  EXPECT_EQ(input_params.parallel.layer_wise_load_batch_id, kBatchId);
  const auto synchronizer = input_params.parallel.layer_wise_load_synchronizer;
  transfer.set_layer_synchronizer(input_params);
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer, synchronizer);
  EXPECT_FALSE(input_params.meta.requires_host_restore);
  // A stale flag that carries a synchronizer installed for ANOTHER batch
  // must not silently reuse it: the layer events belong to that batch, not
  // this one. The batch-id stamp fails the batch instead.
  ModelInputParams foreign = input_params;
  foreign.meta.batch_id = kBatchId + 5;
  foreign.meta.requires_host_restore = true;
  try {
    transfer.set_layer_synchronizer(foreign);
    FAIL() << "expected the foreign-synchronizer batch failure";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("belongs to another batch"),
              std::string::npos);
  }
  missing.meta.batch_id = kBatchId;
  expect_missing_handle_failure(missing);
  ModelInputParams next;
  next.meta.batch_id = kBatchId + 1;
  transfer.set_layer_synchronizer(next);
  EXPECT_EQ(next.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_FALSE(next.meta.requires_host_restore);
  EXPECT_EQ(input_params.parallel.layer_wise_load_synchronizer->size(), 2U);
  EXPECT_EQ(input_params.parallel.layers_per_event, 2U);
  for (uint32_t layer_index = 0; layer_index < kLayerCount; ++layer_index) {
    ASSERT_TRUE(input_params.synchronize_layer(layer_index));
  }

  for (KVCache& cache : caches) {
    EXPECT_TRUE(torch::equal(cache.get_k_cache()[kSourceBlockId],
                             cache.get_k_cache()[kDestinationBlockId]));
    EXPECT_TRUE(torch::equal(cache.get_v_cache()[kSourceBlockId],
                             cache.get_v_cache()[kDestinationBlockId]));
  }
}

void verify_committed_linear_round_trip(const char* model_type) {
  constexpr int64_t kSlotCount = 3;
  constexpr int64_t kSourceSlot = 1;
  constexpr int64_t kDestinationSlot = 2;
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  KVCacheCapacity capacity;
  capacity.n_blocks(2)
      .block_size(4)
      .num_linear_state_blocks(kSlotCount)
      .linear_conv_state_len(5)
      .linear_ssm_checkpoint_stride(3);
  ModelArgs model_args;
  model_args.model_type(model_type)
      .n_layers(2)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(4)
      .full_attention_interval(2)
      .linear_conv_kernel_dim(4)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(2)
      .linear_value_head_dim(2);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .ssm_dtype(torch::kFloat32)
      .block_size(4)
      .num_layers(2)
      .full_attention_interval(2)
      .enable_linear_attention(true)
      .model_type(model_type);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);
  torch::Tensor conv = caches[0].get_conv_cache();
  torch::Tensor ssm = caches[0].get_ssm_cache();
  conv[kSourceSlot].copy_(
      torch::arange(conv[kSourceSlot].numel(), conv.options())
          .view_as(conv[kSourceSlot]));
  ssm.narrow(0, kSourceSlot * 3, 3)
      .copy_(torch::arange(ssm[0].numel() * 3, ssm.options())
                 .view_as(ssm.narrow(0, kSourceSlot * 3, 3)));
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("linear-checkpoint");
  transfer_options
      .host_block_counts({{BlockType::KV, 16}, {BlockType::LINEAR, 16}})
      .layers_wise_copy_batchs(1);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  const int32_t old_chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(8);
  HierarchyKVCacheTransfer transfer(
      transfer_options,
      device.unwrap(),
      compute_stream.get(),
      &caches,
      cache_shape,
      create_options,
      make_single_rank_layout(model_args, cache_shape, /*block_size=*/4));
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(
      old_chunk_size);
  BlockTransferInfo offload(kSourceSlot, /*dst_block_id=*/0);
  offload.block_type = BlockType::LINEAR;
  offload.transfer_type = TransferType::D2H;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/9, {offload}), 1U);

  conv[kDestinationSlot].fill_(-1.0);
  ssm.narrow(0, kDestinationSlot * 3, 3).fill_(-1.0);
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  BlockTransferInfo load(/*src_block_id=*/0, kDestinationSlot);
  load.block_type = BlockType::LINEAR;
  load.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/9, {load}), 1U);
  ModelInputParams input_params;
  input_params.meta.batch_id = 9;
  input_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(input_params);
  ASSERT_TRUE(input_params.synchronize_all_layers());
  EXPECT_FALSE(transfer.take_load_handle(/*batch_id=*/9).has_value());

  constexpr int64_t kConvHistoryAxis = 0;
  const torch::Tensor destination_conv = conv[kDestinationSlot];
  const torch::Tensor source_conv = conv[kSourceSlot];
  EXPECT_TRUE(torch::equal(destination_conv.narrow(kConvHistoryAxis, 0, 3),
                           source_conv.narrow(kConvHistoryAxis, 0, 3)));
  EXPECT_TRUE(torch::all(destination_conv.narrow(kConvHistoryAxis, 3, 2) == -1)
                  .item<bool>());
  EXPECT_TRUE(torch::equal(ssm[kDestinationSlot * 3], ssm[kSourceSlot * 3]));
  EXPECT_TRUE(torch::all(ssm.narrow(0, kDestinationSlot * 3 + 1, 2) == -1)
                  .item<bool>());
}

TEST(HierarchyKVCacheTransferTest,
     LinearRoundTripCopiesOnlyCommittedCheckpoint) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 4;
  for (const char* model_type : {"qwen3_5_text", "glm5_next"}) {
    SCOPED_TRACE(model_type);
    verify_committed_linear_round_trip(model_type);
  }
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      original_chunk_stride;
}

TEST(HierarchyKVCacheTransferTest, RejectsMixedOffloadBatchBeforeSubmission) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  KVCacheCapacity capacity;
  capacity.n_blocks(2).block_size(4);
  ModelArgs model_args;
  model_args.model_type("test_model")
      .n_layers(1)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape cache_shape(capacity, model_args, /*world_size=*/1);
  KVCacheCreateOptions create_options;
  create_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(1)
      .model_type("test_model");
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, cache_shape, create_options);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("reject-mixed");
  transfer_options.host_block_counts({{BlockType::KV, 16}})
      .layers_wise_copy_batchs(1);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  HierarchyKVCacheTransfer transfer(
      transfer_options,
      device.unwrap(),
      compute_stream.get(),
      &caches,
      cache_shape,
      create_options,
      make_single_rank_layout(model_args, cache_shape, /*block_size=*/4));

  BlockTransferInfo d2h_info(/*src_block_id=*/0, /*dst_block_id=*/0);
  d2h_info.block_type = BlockType::KV;
  d2h_info.transfer_type = TransferType::D2H;
  BlockTransferInfo h2d_info(/*src_block_id=*/0, /*dst_block_id=*/1);
  h2d_info.block_type = BlockType::KV;
  h2d_info.transfer_type = TransferType::H2D;

  EXPECT_DEATH(
      {
        (void)transfer.transfer_kv_blocks(/*batch_id=*/7, {d2h_info, h2d_info});
      },
      "mixed transfer types");
}

std::vector<KVCache> allocate_host_backed_kv_caches(int64_t num_layers,
                                                    const KVCacheShape& shape,
                                                    torch::ScalarType dtype) {
  std::vector<KVCache> caches;
  caches.reserve(static_cast<size_t>(num_layers));
  const torch::TensorOptions opts = torch::dtype(dtype).device(torch::kCPU);
  for (int64_t layer = 0; layer < num_layers; ++layer) {
    KVCacheTensors kv{torch::zeros(shape.key_cache_shape(), opts),
                      torch::zeros(shape.value_cache_shape(), opts)};
    caches.emplace_back(KVCache(kv));
  }
  return caches;
}

struct MixedTransferFixture {
  std::vector<KVCache> target_caches;
  std::vector<KVCache> draft_caches;
  std::unique_ptr<HierarchyKVCacheTransfer> transfer;
};

MixedTransferFixture create_mixed_kv_transfer_fixture(
    Device& device,
    const Stream* compute_stream,
    int64_t target_layers,
    int64_t draft_layers,
    int64_t num_blocks,
    bool restore_owner) {
  KVCacheCapacity capacity;
  capacity.n_blocks(num_blocks).block_size(4);

  ModelArgs target_args;
  target_args.model_type("test_model")
      .n_layers(target_layers)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape target_shape(capacity, target_args, /*world_size=*/1);
  KVCacheCreateOptions target_options;
  target_options.device(torch::kCPU)
      .dtype(torch::kFloat32)
      .num_layers(target_layers)
      .block_size(4)
      .model_type("test_model");

  ModelArgs draft_args;
  draft_args.model_type("test_model")
      .n_layers(draft_layers)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape draft_shape(capacity, draft_args, /*world_size=*/1);
  KVCacheCreateOptions draft_options;
  draft_options.device(device.unwrap())
      .dtype(torch::kFloat32)
      .num_layers(draft_layers)
      .block_size(4)
      .model_type("test_model");

  MixedTransferFixture fixture;
  fixture.target_caches = allocate_host_backed_kv_caches(
      target_layers, target_shape, torch::kFloat32);
  allocate_kv_caches(fixture.draft_caches, draft_shape, draft_options);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("mixed-h2h-h2d");
  transfer_options.host_block_counts({{BlockType::KV, 16}})
      .layers_wise_copy_batchs(2);
  fixture.transfer = std::make_unique<HierarchyKVCacheTransfer>(
      transfer_options, device.unwrap());

  HierarchyKVCacheTransfer::CacheRegistration target_reg;
  target_reg.role = HierarchyKVCacheTransfer::CacheRole::TARGET;
  target_reg.device_kv_caches = &fixture.target_caches;
  target_reg.host_backed_device = true;
  target_reg.restore_owner = restore_owner;
  target_reg.kv_cache_shape = target_shape;
  target_reg.create_options = target_options;
  target_reg.tensor_layout =
      make_single_rank_layout(target_args, target_shape, /*block_size=*/4);
  target_reg.producer_stream = compute_stream;
  target_reg.store_key_component = "main";
  fixture.transfer->register_cache(std::move(target_reg));

  HierarchyKVCacheTransfer::CacheRegistration draft_reg;
  draft_reg.role = HierarchyKVCacheTransfer::CacheRole::DRAFT;
  draft_reg.device_kv_caches = &fixture.draft_caches;
  draft_reg.host_backed_device = false;
  draft_reg.kv_cache_shape = draft_shape;
  draft_reg.create_options = draft_options;
  draft_reg.tensor_layout =
      make_single_rank_layout(draft_args, draft_shape, /*block_size=*/4);
  draft_reg.producer_stream = compute_stream;
  draft_reg.store_key_component = "draft";
  fixture.transfer->register_cache(std::move(draft_reg));

  CHECK(fixture.transfer->finalize_registration());
  return fixture;
}

TEST(HierarchyKVCacheTransferTest, MixedH2HAndH2DRoundTripForSharedBlockType) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> compute_stream = device.current_stream();

  constexpr int64_t kTargetLayers = 4;
  constexpr int64_t kDraftLayers = 2;
  constexpr int64_t kNumBlocks = 7;
  constexpr int64_t kSentinelBlock = 6;
  const std::vector<int64_t> src_blocks = {0, 2, 4};
  const std::vector<int64_t> host_blocks = {3, 7, 11};
  const std::vector<int64_t> dst_blocks = {1, 3, 5};

  MixedTransferFixture fixture =
      create_mixed_kv_transfer_fixture(device,
                                       compute_stream.get(),
                                       kTargetLayers,
                                       kDraftLayers,
                                       kNumBlocks,
                                       /*restore_owner=*/true);

  ASSERT_TRUE(fixture.transfer->supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::TARGET, BlockType::KV));
  ASSERT_TRUE(fixture.transfer->supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::KV));

  for (size_t layer = 0; layer < fixture.target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.target_caches[layer], BlockType::KV)) {
      ASSERT_TRUE(tensor.is_cpu());
      tensor.zero_();
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        const float value = static_cast<float>(
            100 * static_cast<int32_t>(layer + 1) +
            10 * static_cast<int32_t>(role) + static_cast<int32_t>(i + 1));
        tensor[src_blocks[i]].fill_(value);
      }
      tensor[kSentinelBlock].fill_(-99.0f);
    }
  }
  for (size_t layer = 0; layer < fixture.draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.draft_caches[layer], BlockType::KV)) {
      ASSERT_FALSE(tensor.is_cpu());
      tensor.zero_();
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        const float value = static_cast<float>(
            1000 * static_cast<int32_t>(layer + 1) +
            10 * static_cast<int32_t>(role) + static_cast<int32_t>(i + 1));
        tensor[src_blocks[i]].fill_(value);
      }
      tensor[kSentinelBlock].fill_(-77.0f);
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  // Simulate scheduler offload batch: Target uses H2H, Draft uses D2H.
  std::vector<BlockTransferInfo> offloads;
  offloads.reserve(src_blocks.size());
  for (size_t i = 0; i < src_blocks.size(); ++i) {
    BlockTransferInfo info(src_blocks[i], host_blocks[i]);
    info.block_type = BlockType::KV;
    info.transfer_type = TransferType::D2H;
    offloads.emplace_back(std::move(info));
  }
  ASSERT_EQ(fixture.transfer->transfer_kv_blocks(/*batch_id=*/41, offloads),
            offloads.size());

  // Simulate scheduler restore batch: Target uses H2H, Draft uses H2D.
  std::vector<BlockTransferInfo> loads;
  loads.reserve(host_blocks.size());
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    BlockTransferInfo info(host_blocks[i], dst_blocks[i]);
    info.block_type = BlockType::KV;
    info.transfer_type = TransferType::H2D;
    loads.emplace_back(std::move(info));
  }
  ASSERT_EQ(fixture.transfer->transfer_kv_blocks(/*batch_id=*/42, loads),
            loads.size());

  ModelInputParams params;
  params.meta.batch_id = 42;
  params.meta.requires_host_restore = true;
  fixture.transfer->set_layer_synchronizer(params);

  ASSERT_NE(params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_EQ(params.parallel.layer_wise_load_synchronizer->size(), 2U);
  EXPECT_EQ(params.parallel.layers_per_event,
            static_cast<uint32_t>(kTargetLayers));
  ASSERT_TRUE(params.parallel.draft_load_event_index.has_value());
  EXPECT_EQ(*params.parallel.draft_load_event_index, 1U);
  EXPECT_FALSE(params.meta.requires_host_restore);

  for (uint32_t layer = 0; layer < static_cast<uint32_t>(kTargetLayers);
       ++layer) {
    ASSERT_TRUE(params.synchronize_layer(layer));
  }
  ASSERT_TRUE(params.synchronize_draft_layer());
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  for (size_t layer = 0; layer < fixture.target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.target_caches[layer], BlockType::KV)) {
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        EXPECT_TRUE(torch::equal(tensor[src_blocks[i]], tensor[dst_blocks[i]]))
            << "Target H2H mismatch at layer=" << layer
            << ", role=" << static_cast<int32_t>(role) << ", index=" << i;
      }
      EXPECT_TRUE(
          torch::equal(tensor[kSentinelBlock],
                       torch::full_like(tensor[kSentinelBlock], -99.0f)));
    }
  }
  for (size_t layer = 0; layer < fixture.draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.draft_caches[layer], BlockType::KV)) {
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        EXPECT_TRUE(torch::equal(tensor[src_blocks[i]], tensor[dst_blocks[i]]))
            << "Draft H2D mismatch at layer=" << layer
            << ", role=" << static_cast<int32_t>(role) << ", index=" << i;
      }
      EXPECT_TRUE(
          torch::equal(tensor[kSentinelBlock],
                       torch::full_like(tensor[kSentinelBlock], -77.0f)));
    }
  }
}

TEST(HierarchyKVCacheTransferTest,
     MixedH2HSkipsTargetRestoreWhenNotOwnerWhileDraftRestoresH2D) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> compute_stream = device.current_stream();

  constexpr int64_t kTargetLayers = 4;
  constexpr int64_t kDraftLayers = 2;
  constexpr int64_t kNumBlocks = 5;
  const std::vector<int64_t> src_blocks = {0, 2};
  const std::vector<int64_t> host_blocks = {4, 9};
  const std::vector<int64_t> dst_blocks = {1, 3};

  MixedTransferFixture fixture =
      create_mixed_kv_transfer_fixture(device,
                                       compute_stream.get(),
                                       kTargetLayers,
                                       kDraftLayers,
                                       kNumBlocks,
                                       /*restore_owner=*/false);

  for (size_t layer = 0; layer < fixture.target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.target_caches[layer], BlockType::KV)) {
      tensor.zero_();
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        tensor[src_blocks[i]].fill_(static_cast<float>(
            50 * static_cast<int32_t>(layer + 1) + static_cast<int32_t>(role) +
            static_cast<int32_t>(i + 1)));
        tensor[dst_blocks[i]].fill_(-55.0f);
      }
    }
  }
  for (size_t layer = 0; layer < fixture.draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.draft_caches[layer], BlockType::KV)) {
      tensor.zero_();
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        tensor[src_blocks[i]].fill_(static_cast<float>(
            500 * static_cast<int32_t>(layer + 1) + static_cast<int32_t>(role) +
            static_cast<int32_t>(i + 1)));
      }
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  std::vector<BlockTransferInfo> offloads;
  offloads.reserve(src_blocks.size());
  std::vector<BlockTransferInfo> loads;
  loads.reserve(src_blocks.size());
  for (size_t i = 0; i < src_blocks.size(); ++i) {
    BlockTransferInfo offload_info(src_blocks[i], host_blocks[i]);
    offload_info.block_type = BlockType::KV;
    offload_info.transfer_type = TransferType::D2H;
    offloads.emplace_back(std::move(offload_info));

    BlockTransferInfo load_info(host_blocks[i], dst_blocks[i]);
    load_info.block_type = BlockType::KV;
    load_info.transfer_type = TransferType::H2D;
    loads.emplace_back(std::move(load_info));
  }

  ASSERT_EQ(fixture.transfer->transfer_kv_blocks(/*batch_id=*/51, offloads),
            offloads.size());
  ASSERT_EQ(fixture.transfer->transfer_kv_blocks(/*batch_id=*/52, loads),
            loads.size());

  ModelInputParams params;
  params.meta.batch_id = 52;
  params.meta.requires_host_restore = true;
  fixture.transfer->set_layer_synchronizer(params);

  ASSERT_NE(params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_EQ(params.parallel.layer_wise_load_synchronizer->size(), 2U);
  ASSERT_TRUE(params.parallel.draft_load_event_index.has_value());
  EXPECT_EQ(*params.parallel.draft_load_event_index, 1U);

  for (uint32_t layer = 0; layer < static_cast<uint32_t>(kTargetLayers);
       ++layer) {
    ASSERT_TRUE(params.synchronize_layer(layer));
  }
  ASSERT_TRUE(params.synchronize_draft_layer());
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  for (size_t layer = 0; layer < fixture.target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.target_caches[layer], BlockType::KV)) {
      for (const int64_t dst_block : dst_blocks) {
        EXPECT_TRUE(torch::equal(tensor[dst_block],
                                 torch::full_like(tensor[dst_block], -55.0f)))
            << "Non-owner Target H2H unexpectedly overwrote layer=" << layer
            << ", role=" << static_cast<int32_t>(role);
      }
    }
  }
  for (size_t layer = 0; layer < fixture.draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(fixture.draft_caches[layer], BlockType::KV)) {
      for (size_t i = 0; i < src_blocks.size(); ++i) {
        EXPECT_TRUE(torch::equal(tensor[src_blocks[i]], tensor[dst_blocks[i]]))
            << "Draft H2D restore mismatch at layer=" << layer
            << ", role=" << static_cast<int32_t>(role) << ", index=" << i;
      }
    }
  }
}

TEST(HierarchyKVCacheTransferTest,
     MixedSchedulerBatchDispatchesDistinctH2HAndH2DBlockTypes) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator device is required for hierarchy KV transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> compute_stream = device.current_stream();

  constexpr int64_t kTargetLayers = 2;
  constexpr int64_t kDraftLayers = 2;
  constexpr int64_t kNumBlocks = 6;
  constexpr int64_t kSentinelBlock = 5;

  // Target owns BlockType::KV on CPU (H2H).
  KVCacheCapacity target_capacity;
  target_capacity.n_blocks(kNumBlocks).block_size(4);
  ModelArgs target_args;
  target_args.model_type("test_model")
      .n_layers(kTargetLayers)
      .n_heads(2)
      .n_kv_heads(1)
      .head_dim(8);
  const KVCacheShape target_shape(
      target_capacity, target_args, /*world_size=*/1);
  KVCacheCreateOptions target_options;
  target_options.device(torch::kCPU)
      .dtype(torch::kFloat32)
      .num_layers(kTargetLayers)
      .block_size(4)
      .model_type("test_model");

  // Draft owns BlockType::SWA on accelerator (H2D).
  KVCacheCapacity draft_capacity;
  draft_capacity.block_size(128).swa_count(kNumBlocks).n_blocks(kNumBlocks);
  ModelArgs draft_args;
  draft_args.model_type("deepseek_v41");
  const KVCacheShape draft_shape(draft_capacity, draft_args, /*world_size=*/1);
  KVCacheCreateOptions draft_options;
  draft_options.device(device.unwrap())
      .dtype(torch::kBFloat16)
      .num_layers(kDraftLayers)
      .model_type("deepseek_v41_dspark")
      .block_size(128)
      .head_dim(16)
      .index_head_dim(8)
      .window_size(128)
      .compress_ratios({0, 0})
      .kv_source_layer_ids({});

  std::vector<KVCache> target_caches;
  std::vector<KVCache> draft_caches;
  target_caches = allocate_host_backed_kv_caches(
      kTargetLayers, target_shape, torch::kFloat32);
  allocate_kv_caches(draft_caches, draft_shape, draft_options);

  HierarchyKVCacheTransfer::Options transfer_options =
      make_canonical_options("mixed-distinct-types");
  transfer_options
      .host_block_counts({{BlockType::KV, 16}, {BlockType::SWA, 16}})
      .layers_wise_copy_batchs(1);
  HierarchyKVCacheTransfer transfer(transfer_options, device.unwrap());

  HierarchyKVCacheTransfer::CacheRegistration target_reg;
  target_reg.role = HierarchyKVCacheTransfer::CacheRole::TARGET;
  target_reg.device_kv_caches = &target_caches;
  target_reg.host_backed_device = true;
  target_reg.restore_owner = true;
  target_reg.kv_cache_shape = target_shape;
  target_reg.create_options = target_options;
  target_reg.tensor_layout =
      make_single_rank_layout(target_args, target_shape, /*block_size=*/4);
  target_reg.producer_stream = compute_stream.get();
  target_reg.store_key_component = "main";
  transfer.register_cache(std::move(target_reg));

  CacheTensorLayoutContext draft_layout;
  draft_layout.block_token_capacity = 128;
  apply_cache_shape_layout(draft_shape, &draft_layout);
  HierarchyKVCacheTransfer::CacheRegistration draft_reg;
  draft_reg.role = HierarchyKVCacheTransfer::CacheRole::DRAFT;
  draft_reg.device_kv_caches = &draft_caches;
  draft_reg.host_backed_device = false;
  draft_reg.kv_cache_shape = draft_shape;
  draft_reg.create_options = draft_options;
  draft_reg.tensor_layout = draft_layout;
  draft_reg.producer_stream = compute_stream.get();
  draft_reg.store_key_component = "draft";
  transfer.register_cache(std::move(draft_reg));
  ASSERT_TRUE(transfer.finalize_registration());

  ASSERT_TRUE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::TARGET, BlockType::KV));
  ASSERT_FALSE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::TARGET, BlockType::SWA));
  ASSERT_TRUE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::SWA));
  ASSERT_FALSE(transfer.supports_block_type(
      HierarchyKVCacheTransfer::CacheRole::DRAFT, BlockType::KV));

  for (size_t layer = 0; layer < target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(target_caches[layer], BlockType::KV)) {
      ASSERT_TRUE(tensor.is_cpu());
      tensor.zero_();
      tensor[0].fill_(static_cast<float>(10 * (layer + 1) +
                                         static_cast<int32_t>(role) + 1));
      tensor[2].fill_(static_cast<float>(20 * (layer + 1) +
                                         static_cast<int32_t>(role) + 1));
      tensor[kSentinelBlock].fill_(-11.0f);
    }
  }
  for (size_t layer = 0; layer < draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(draft_caches[layer], BlockType::SWA)) {
      ASSERT_FALSE(tensor.is_cpu());
      tensor.zero_();
      tensor[0].fill_(static_cast<int32_t>(30 * (layer + 1) +
                                           static_cast<int32_t>(role) + 1));
      tensor[2].fill_(static_cast<int32_t>(40 * (layer + 1) +
                                           static_cast<int32_t>(role) + 1));
      tensor[kSentinelBlock].fill_(-22);
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  // 1) Mixed scheduler batch: KV block routes to Target H2H, SWA block routes
  //    to Draft H2D within the same transfer_kv_blocks() submission.
  std::vector<BlockTransferInfo> mixed_offload;
  mixed_offload.reserve(4);
  for (const int64_t block_id : {0, 2}) {
    BlockTransferInfo kv_offload(block_id, block_id + 1);
    kv_offload.block_type = BlockType::KV;
    kv_offload.transfer_type = TransferType::D2H;
    mixed_offload.emplace_back(std::move(kv_offload));

    BlockTransferInfo swa_offload(block_id, block_id + 2);
    swa_offload.block_type = BlockType::SWA;
    swa_offload.transfer_type = TransferType::D2H;
    mixed_offload.emplace_back(std::move(swa_offload));
  }
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/61, mixed_offload),
            mixed_offload.size());

  std::vector<BlockTransferInfo> mixed_load;
  mixed_load.reserve(2);
  {
    BlockTransferInfo kv_load(/*src_block_id=*/1, /*dst_block_id=*/1);
    kv_load.block_type = BlockType::KV;
    kv_load.transfer_type = TransferType::H2D;
    mixed_load.emplace_back(std::move(kv_load));

    BlockTransferInfo swa_load(/*src_block_id=*/2, /*dst_block_id=*/1);
    swa_load.block_type = BlockType::SWA;
    swa_load.transfer_type = TransferType::H2D;
    mixed_load.emplace_back(std::move(swa_load));
  }
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/62, mixed_load),
            mixed_load.size());
  ModelInputParams mixed_params;
  mixed_params.meta.batch_id = 62;
  mixed_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(mixed_params);
  ASSERT_NE(mixed_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_EQ(mixed_params.parallel.layer_wise_load_synchronizer->size(), 2U);
  ASSERT_TRUE(mixed_params.parallel.draft_load_event_index.has_value());
  EXPECT_EQ(*mixed_params.parallel.draft_load_event_index, 1U);
  for (uint32_t layer = 0; layer < static_cast<uint32_t>(kTargetLayers);
       ++layer) {
    ASSERT_TRUE(mixed_params.synchronize_layer(layer));
  }
  ASSERT_TRUE(mixed_params.synchronize_draft_layer());
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  for (size_t layer = 0; layer < target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(target_caches[layer], BlockType::KV)) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[1]));
      EXPECT_TRUE(torch::equal(tensor[3], torch::zeros_like(tensor[3])));
    }
  }
  for (size_t layer = 0; layer < draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(draft_caches[layer], BlockType::SWA)) {
      EXPECT_TRUE(torch::equal(tensor[0], tensor[1]));
      EXPECT_TRUE(torch::equal(tensor[3], torch::zeros_like(tensor[3])));
    }
  }

  // 2) Pure H2H scheduler batch on the same composite transfer (KV only).
  BlockTransferInfo h2h_only_load(/*src_block_id=*/3, /*dst_block_id=*/3);
  h2h_only_load.block_type = BlockType::KV;
  h2h_only_load.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/63, {h2h_only_load}), 1U);
  ModelInputParams h2h_params;
  h2h_params.meta.batch_id = 63;
  h2h_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(h2h_params);
  ASSERT_NE(h2h_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_EQ(h2h_params.parallel.layer_wise_load_synchronizer->size(), 1U);
  EXPECT_FALSE(h2h_params.parallel.draft_load_event_index.has_value());
  ASSERT_TRUE(h2h_params.synchronize_all_layers());

  // 3) Pure H2D scheduler batch on the same composite transfer (SWA only).
  BlockTransferInfo h2d_only_load(/*src_block_id=*/4, /*dst_block_id=*/3);
  h2d_only_load.block_type = BlockType::SWA;
  h2d_only_load.transfer_type = TransferType::H2D;
  ASSERT_EQ(transfer.transfer_kv_blocks(/*batch_id=*/64, {h2d_only_load}), 1U);
  ModelInputParams h2d_params;
  h2d_params.meta.batch_id = 64;
  h2d_params.meta.requires_host_restore = true;
  transfer.set_layer_synchronizer(h2d_params);
  ASSERT_NE(h2d_params.parallel.layer_wise_load_synchronizer, nullptr);
  EXPECT_EQ(h2d_params.parallel.layer_wise_load_synchronizer->size(), 2U);
  ASSERT_TRUE(h2d_params.parallel.draft_load_event_index.has_value());
  EXPECT_EQ(*h2d_params.parallel.draft_load_event_index, 1U);
  ASSERT_TRUE(h2d_params.synchronize_all_layers());
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  for (size_t layer = 0; layer < target_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(target_caches[layer], BlockType::KV)) {
      EXPECT_TRUE(torch::equal(tensor[2], tensor[3]));
      EXPECT_TRUE(
          torch::equal(tensor[kSentinelBlock],
                       torch::full_like(tensor[kSentinelBlock], -11.0f)));
    }
  }
  for (size_t layer = 0; layer < draft_caches.size(); ++layer) {
    for (const auto& [role, tensor] :
         transfer_tensors(draft_caches[layer], BlockType::SWA)) {
      EXPECT_TRUE(torch::equal(tensor[2], tensor[3]));
      EXPECT_TRUE(torch::equal(tensor[kSentinelBlock],
                               torch::full_like(tensor[kSentinelBlock], -22)));
    }
  }
}

}  // namespace
}  // namespace xllm
