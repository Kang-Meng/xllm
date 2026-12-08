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

#include "framework/kv_cache_transfer/mooncake_transfer_engine.h"

#include <brpc/controller.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "tests/core/common/scoped_environment_variable.h"
#include "tests/scoped_port_range.h"

#if defined(USE_NPU)
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <barrier>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/deepseek_v4_cache_policy.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/kv_cache_transfer/mooncake_kv_cache_transfer.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "util/net.h"
#include "util/scope_guard.h"
#include "worker.pb.h"

namespace xllm {

namespace {

constexpr size_t kScaleBlockBytes = 96 * sizeof(float);

TEST(MooncakeByteRegionBatchesTest, CountsOnlyRetiredBytesAcrossSubmissions) {
  MooncakeTransferEngine::MoveObservation observed;
  const auto start = observed.started;
  const auto tick = std::chrono::microseconds(1);
  std::vector<mooncake::TransferRequest> entries(2);
  entries[0].length = 31;
  entries[1].length = 17;
  observed.finish_batch(start + tick, start + 3 * tick, entries, nullptr);
  observed.finish_batch(
      start + 8 * tick, start + 9 * tick, entries, "completion");
  ASSERT_TRUE(observed.first_submit);
  EXPECT_EQ(*observed.first_submit, start + tick);
  EXPECT_EQ(observed.submitted_time, 3 * tick);
  EXPECT_EQ(observed.last_submission_end - *observed.first_submit, 8 * tick);
  EXPECT_EQ(observed.completed_bytes, 48u);
  EXPECT_STREQ(observed.failure_stage, "completion");
}

TEST(MooncakeByteRegionBatchesTest, CoversMixedPlacementsWithoutGaps) {
  mooncake_detail::ByteRegionBatches batches(/*separate_placements=*/true);
  batches.add_region("*", "cpu");
  batches.add_region("*", "cpu");
  for (size_t region = 0; region < 4096; ++region) {
    batches.add_region("*", "*");
  }
  batches.add_region("cpu", "*");
  batches.add_region("cpu", "cpu");
  batches.add_region("cpu", "cpu");

  EXPECT_EQ(batches.next(), std::make_pair(size_t{0}, size_t{2}));
  EXPECT_EQ(batches.next(), std::make_pair(size_t{2}, size_t{4098}));
  EXPECT_EQ(batches.next(), std::make_pair(size_t{4098}, size_t{4099}));
  EXPECT_EQ(batches.next(), std::make_pair(size_t{4099}, size_t{4101}));
  EXPECT_FALSE(batches.next().has_value());
}

// The transfer engine core is a process-wide singleton and owns the BRPC
// server plus Mooncake's transport threads. Shut it down while the test runtime
// is still alive instead of relying on static destruction after NPU teardown.
class MooncakeTransferEngineShutdownListener final
    : public ::testing::EmptyTestEventListener {
 public:
  void OnTestEnd(const ::testing::TestInfo& /*test_info*/) override {
    MooncakeTransferEngineCore::get_instance().shutdown();
  }
};

struct RegisterMooncakeTransferEngineShutdownListener {
  RegisterMooncakeTransferEngineShutdownListener() {
    ::testing::UnitTest::GetInstance()->listeners().Append(
        new MooncakeTransferEngineShutdownListener());
  }
};

const RegisterMooncakeTransferEngineShutdownListener
    kRegisterMooncakeTransferEngineShutdownListener;

WorkerCacheLayoutManifest published_layout() {
  const auto manifest =
      MooncakeTransferEngineCore::get_instance().local_cache_layout();
  CHECK(manifest.has_value()) << "Cache registration did not publish a layout";
  return *manifest;
}

KVCache make_layout_cache(int64_t local_heads) {
#if defined(USE_MLU) || defined(USE_ILU)
  const std::vector<int64_t> shape = {1, local_heads, 128, 1};
#else
  const std::vector<int64_t> shape = {1, 128, local_heads, 1};
#endif
  return KVCache(KVCacheTensors{torch::zeros(shape), torch::zeros(shape)});
}

TransferKVInfo make_info(int32_t dst_dp_size,
                         int32_t dst_tp_size,
                         int32_t dst_dp_rank) {
  TransferKVInfo info;
  info.request_id = "req";
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {11, 12};
  mapping.remote_ids = {21, 22};
  info.mappings.emplace_back(std::move(mapping));
  info.dp_rank = dst_dp_rank;
  info.remote_instance_info.dp_size = dst_dp_size;

  int32_t dst_world_size = dst_dp_size * dst_tp_size;
  for (int32_t i = 0; i < dst_world_size; ++i) {
    info.remote_instance_info.cluster_ids.emplace_back(
        static_cast<uint64_t>(100 + i));
    info.remote_instance_info.addrs.emplace_back("addr_" + std::to_string(i));
  }

  return info;
}

ParallelArgs make_args(int32_t rank, int32_t world_size, int32_t dp_size) {
  return ParallelArgs(rank, world_size, dp_size, nullptr);
}

WorkerCacheLayoutManifest make_peer_manifest(const std::string& addr,
                                             const std::string& incarnation,
                                             uint64_t generation) {
  WorkerCacheLayoutManifest manifest;
  manifest.incarnation_id = incarnation;
  manifest.layout_generation = generation;
  manifest.fingerprint = "peer-test-model";
  manifest.backend = "cpu";
  manifest.layout_family = "token_head_dim";
  manifest.cluster_id = 1;
  manifest.addr = addr;
  manifest.listen_port = 20000;

  CacheTensorManifest tensor;
  tensor.cache_namespace = CacheNamespace::MAIN;
  tensor.layer_id = 0;
  tensor.role = static_cast<int32_t>(KVCacheTensorRole::KEY);
  tensor.group_id = cache_group_id(BlockType::KV);
  tensor.mooncake_buffer_id = 0;
  tensor.scalar_type = 0;
  tensor.element_bytes = 1;
  tensor.shape = {2, 1, 1, 1};
  tensor.stride = {1, 1, 1, 1};
  tensor.contiguous = true;
  tensor.resource_count = 2;
  tensor.resource_stride_bytes = 1;
  tensor.buffer_bytes = 2;
  tensor.block_token_capacity = 1;
  tensor.shard.kind = LogicalShardKind::SHARDED;
  tensor.shard.resource_scope = CacheResourceScope::BLOCK;
  LogicalSpan span;
  span.logical_tensor = "key";
  span.bytes_per_region = 1;
  span.repeat_count = 1;
  tensor.shard.spans.emplace_back(std::move(span));
  manifest.tensors.emplace_back(std::move(tensor));
  return manifest;
}

WorkerCacheLayoutManifest make_pcp_manifest(int32_t tp_rank,
                                            int32_t tp_size,
                                            int32_t cp_rank,
                                            int32_t cp_size,
                                            const std::string& addr,
                                            uint64_t cluster_id) {
  WorkerCacheLayoutManifest manifest =
      make_peer_manifest(addr, addr + "-incarnation", 1);
  manifest.cluster_id = cluster_id;
  manifest.coordinates.tp_rank = tp_rank;
  manifest.coordinates.tp_size = tp_size;
  manifest.coordinates.cp_rank = cp_rank;
  manifest.coordinates.cp_size = cp_size;
  manifest.tensors[0].mooncake_buffer_id = static_cast<int64_t>(cluster_id);
  manifest.tensors[0].shard.kind = LogicalShardKind::REPLICATED;
  manifest.tensors[0].shard.spans[0].owner_tp_rank = 0;
  return manifest;
}

class RecordingMooncakeTransferEngine final : public MooncakeTransferEngine {
 public:
  struct MoveCall {
    std::string remote_addr;
    std::vector<BufferTransferMapping> mappings;
    MoveOpcode opcode;
  };

  struct PeerCall {
    std::string remote_addr;
    CachePeerMode mode;
  };

  RecordingMooncakeTransferEngine(uint16_t listen_port,
                                  const torch::Device& device)
      : MooncakeTransferEngine(listen_port, device) {}

  bool register_memory(std::vector<void*> addrs,
                       std::vector<size_t> lens,
                       std::vector<uint64_t> buf_bytes,
                       std::unordered_map<void*, torch::Tensor>) override {
    registered_addrs.emplace_back(std::move(addrs));
    registered_lens.emplace_back(std::move(lens));
    registered_block_bytes.emplace_back(std::move(buf_bytes));
    return true;
  }

  bool move_memory_groups(const std::string& remote_addr,
                          const std::vector<BufferTransferMapping>& mappings,
                          MoveOpcode opcode,
                          MoveObservation* = nullptr) override {
    move_calls.emplace_back(MoveCall{remote_addr, mappings, opcode});
    return move_result;
  }

  bool move_memory_regions(const std::string& remote_addr,
                           const std::vector<ByteRegion>& /*regions*/,
                           MoveOpcode opcode,
                           bool* unsafe = nullptr,
                           MoveObservation* = nullptr) override {
    move_calls.emplace_back(MoveCall{remote_addr, {}, opcode});
    if (unsafe != nullptr) {
      *unsafe = move_unsafe;
    }
    return move_result;
  }

  bool has_reshard_plan(const std::string& remote_addr) const override {
    return planned_addrs.find(remote_addr) != planned_addrs.end();
  }

  bool fetch_cache_layout(uint64_t cluster_id,
                          const std::string& remote_addr,
                          WorkerCacheLayoutManifest* manifest) override {
    const auto it = remote_layouts.find(remote_addr);
    if (it == remote_layouts.end() || it->second.cluster_id != cluster_id) {
      return false;
    }
    *manifest = it->second;
    return true;
  }

  bool set_remote_peer(uint64_t /*cluster_id*/,
                       const std::string& remote_addr,
                       const WorkerCacheLayoutManifest& /*manifest*/,
                       CachePeerMode mode) override {
    peer_calls.emplace_back(PeerCall{remote_addr, mode});
    return (mode == CachePeerMode::ABSENT && close_result) ||
           remote_addr != failed_peer;
  }

  bool set_local_peer(const WorkerCacheLayoutManifest& manifest,
                      CachePeerMode mode) override {
    local_peer_calls.emplace_back(PeerCall{manifest.addr, mode});
    return true;
  }

  bool move_result = true;
  bool move_unsafe = false;
  bool close_result = true;
  std::unordered_set<std::string> planned_addrs;
  std::unordered_map<std::string, WorkerCacheLayoutManifest> remote_layouts;
  std::string failed_peer;
  std::vector<std::vector<void*>> registered_addrs;
  std::vector<std::vector<size_t>> registered_lens;
  std::vector<std::vector<uint64_t>> registered_block_bytes;
  std::vector<MoveCall> move_calls;
  std::vector<PeerCall> peer_calls;
  std::vector<PeerCall> local_peer_calls;
};

TEST(MooncakeKVCacheTransferInitializeTest,
     EmptyEngineAddressFailsWithItsOwnMessage) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");

  // Reexec and public shutdown make this refusal independent of suite order.
  // MC_TCP_PROTO=1 is rejected before binding ports or touching hardware.
  xllm::tests::ScopedEnvironmentVariable mc_tcp_proto("MC_TCP_PROTO");
  ASSERT_TRUE(mc_tcp_proto.set("1"));
  auto engine = std::make_unique<MooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));

  EXPECT_DEATH(
      {
        MooncakeTransferEngineCore::get_instance().shutdown();
        transfer.initialize(/*device_id=*/0);
      },
      "Mooncake transfer engine failed to initialize");
}

// Pins the pair (width, rank) the cache-layout producer publishes. The removed
// hybrid mode published `linear_parallel_width = tp_size * cp_size` while
// keeping the attention tp_rank, which was 0 on every rank, so every rank
// claimed the first `local_head_count` heads and the same shard ownership.
// The producer now derives the width once and the rank inside it; this test
// holds that pair together and against the engine-side derivation
// (`llm_engine.cpp`: dp_local_size_ / cp_size_) for the settled shapes.
TEST(MooncakeKVCacheTransferLayoutTest, PublishedTpWidthAndRankAlwaysAgree) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  struct Shape {
    int32_t world_size;
    int32_t dp_size;
    int32_t cp_size;
  };
  const Shape shapes[] = {{16, 4, 1}, {16, 1, 4}, {16, 2, 2}, {8, 1, 1}};
  for (const Shape& shape : shapes) {
    for (int32_t rank : {0, shape.world_size - 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "world=" << shape.world_size << " dp=" << shape.dp_size
                   << " cp=" << shape.cp_size << " rank=" << rank);
      auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
          /*listen_port=*/0,
          torch::Device(Platform::type_torch(), /*device_index=*/0));
      MooncakeKVCacheTransferDefault transfer(
          /*device_id=*/0,
          /*listen_port=*/0,
          torch::Device(Platform::type_torch(), /*device_index=*/0),
          /*model_type=*/"test",
          std::move(engine));
      transfer.initialize(/*device_id=*/0);
      const ParallelArgs parallel(rank,
                                  shape.world_size,
                                  shape.dp_size,
                                  shape.cp_size,
                                  /*process_group=*/nullptr,
                                  /*ep_size=*/1);
      ModelArgs args;
      args.model_type("test").n_layers(1).n_heads(16).head_dim(1);
      transfer.configure_cache_layout(parallel,
                                      args,
                                      /*block_token_capacity=*/128,
                                      /*is_spec_draft=*/false);
      const int32_t expected_tp_size =
          shape.world_size / shape.dp_size / shape.cp_size;
      std::vector<KVCache> caches;
      caches.emplace_back(make_layout_cache(16 / expected_tp_size));
      transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
      const WorkerCacheLayoutManifest manifest = published_layout();
      EXPECT_EQ(manifest.coordinates.tp_size, expected_tp_size);
      EXPECT_EQ(manifest.coordinates.tp_rank, rank % expected_tp_size);
      EXPECT_EQ(manifest.coordinates.cp_rank,
                (rank / expected_tp_size) % shape.cp_size);
      EXPECT_EQ(manifest.coordinates.dp_rank,
                rank / (expected_tp_size * shape.cp_size));
      EXPECT_EQ(manifest.coordinates.kv_split_size,
                parallel.kv_split_size_effective());
      ASSERT_FALSE(manifest.tensors.empty());
      ASSERT_FALSE(manifest.tensors.front().shard.spans.empty());
      EXPECT_EQ(
          manifest.tensors.front().shard.spans.front().logical_offset_bytes,
          static_cast<uint64_t>(rank % expected_tp_size) *
              (16 / expected_tp_size) * sizeof(float));
    }
  }
}

TEST(MooncakeKVCacheTransferLayoutTest,
     LinearHeadPolicyKeepsWidthAndRankTogether) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  for (const LinearHeadSharding sharding :
       {LinearHeadSharding::ATTENTION_TP, LinearHeadSharding::CP_TP}) {
    const LinearAttentionPolicy policy{sharding, false};
    const int32_t linear_tp_size =
        sharding == LinearHeadSharding::CP_TP ? 8 : 2;
    for (int32_t rank : {0, 7, 15}) {
      SCOPED_TRACE(::testing::Message()
                   << "linear_tp=" << linear_tp_size << " rank=" << rank);
      auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
          /*listen_port=*/0,
          torch::Device(Platform::type_torch(), /*device_index=*/0));
      MooncakeKVCacheTransferDefault transfer(
          /*device_id=*/0,
          /*listen_port=*/0,
          torch::Device(Platform::type_torch(), /*device_index=*/0),
          /*model_type=*/"test",
          std::move(engine));
      transfer.initialize(/*device_id=*/0);
      ModelArgs args;
      args.model_type("test")
          .n_layers(1)
          .n_heads(16)
          .head_dim(1)
          .linear_num_key_heads(16)
          .linear_num_value_heads(16)
          .linear_key_head_dim(1)
          .linear_value_head_dim(1);
      const ParallelArgs parallel(rank,
                                  /*world_size=*/16,
                                  /*dp_size=*/2,
                                  /*cp_size=*/4,
                                  /*process_group=*/nullptr,
                                  /*ep_size=*/1);
      transfer.configure_cache_layout(parallel,
                                      args,
                                      /*block_token_capacity=*/128,
                                      /*is_spec_draft=*/false,
                                      policy);
      const int64_t local_heads = 16 / linear_tp_size;
      std::vector<KVCache> caches;
      caches.emplace_back(
          LinearAttentionKVCacheTensors{torch::zeros({1, 1, 3 * local_heads}),
                                        torch::zeros({1, local_heads, 1, 1})});
      transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
      const WorkerCacheLayoutManifest manifest = published_layout();
      EXPECT_EQ(manifest.coordinates.tp_size, 2);
      EXPECT_EQ(manifest.coordinates.tp_rank, rank % 2);
      const auto ssm = std::find_if(
          manifest.tensors.begin(),
          manifest.tensors.end(),
          [](const CacheTensorManifest& tensor) {
            return tensor.role == static_cast<int32_t>(KVCacheTensorRole::SSM);
          });
      ASSERT_NE(ssm, manifest.tensors.end());
      ASSERT_FALSE(ssm->shard.spans.empty());
      EXPECT_EQ(ssm->shard.spans.front().logical_offset_bytes,
                static_cast<uint64_t>(rank % linear_tp_size) * local_heads *
                    sizeof(float));
    }
  }
}

// ---------------------------------------------------------------------------
// Role axis: KEY / VALUE / INDEX are described independently by the production
// layout builder, so each role carries its own shard kind, owner and byte
// range rather than sharing one blob's mapping. The descriptors below come
// from describe_cache_tensor, the same call register_kv_cache makes; nothing
// here is hand-built geometry. The transfer side consumes one descriptor per
// role at move time (mooncake_kv_cache_transfer.cpp), so a role riding on
// another role's geometry would move the wrong bytes silently.
// ---------------------------------------------------------------------------
struct RoleDescriptorProbe {
  KVCacheTensorRole::Value role;
  LogicalShardDescriptor descriptor;
};

RoleDescriptorProbe describe_role(KVCacheTensorRole::Value role,
                                  const CacheTensorLayoutContext& context,
                                  const torch::Tensor& tensor,
                                  int32_t group_id) {
  KVCacheTensor cache_tensor{role, tensor, group_id};
  std::string error;
  EXPECT_TRUE(describe_cache_tensor(context, &cache_tensor, &error)) << error;
  EXPECT_TRUE(cache_tensor.shard_descriptor.has_value());
  RoleDescriptorProbe probe;
  probe.role = role;
  probe.descriptor = cache_tensor.shard_descriptor.value();
  return probe;
}

TEST(KvRoleAxisTest, KeyValueAndIndexCarryIndependentShardDescriptors) {
  // One topology, three roles: tp=4, attention heads sharded by TP, the index
  // pool replicated. The roles must come back with different ownership, not
  // with one role's mapping standing in for another's.
  constexpr int32_t kTpRank = 2;
  constexpr int32_t kTpSize = 4;
  constexpr int64_t kGlobalHeads = 8;
  constexpr int64_t kTokens = 3;
  constexpr int64_t kHeadDim = 4;

  CacheTensorLayoutContext context;
  context.tp_rank = kTpRank;
  context.tp_size = kTpSize;
  context.block_token_capacity = kTokens;
  context.kv_head_count = kGlobalHeads;
  context.index_head_count = 1;

  const int64_t local_heads = kGlobalHeads / kTpSize;
  const auto head_tensor = [&]() {
    return torch::zeros({/*resources=*/2, kTokens, local_heads, kHeadDim});
  };

  const RoleDescriptorProbe key = describe_role(KVCacheTensorRole::KEY,
                                                context,
                                                head_tensor(),
                                                cache_group_id(BlockType::KV));
  const RoleDescriptorProbe value =
      describe_role(KVCacheTensorRole::VALUE,
                    context,
                    head_tensor(),
                    cache_group_id(BlockType::KV));
  const RoleDescriptorProbe index =
      describe_role(KVCacheTensorRole::INDEX,
                    context,
                    torch::zeros({/*resources=*/2, kTokens, 1, kHeadDim * 2}),
                    cache_group_id(BlockType::KV));

  // KEY and VALUE are TP-sharded: this rank owns its heads, and the two roles
  // carry the same partition but their own descriptors.
  for (const RoleDescriptorProbe& probe : {key, value}) {
    EXPECT_EQ(probe.descriptor.kind, LogicalShardKind::SHARDED);
    ASSERT_EQ(probe.descriptor.spans.size(), static_cast<size_t>(local_heads));
    for (const LogicalSpan& span : probe.descriptor.spans) {
      EXPECT_EQ(span.owner_tp_rank, kTpRank);
      EXPECT_EQ(span.repeat_count, static_cast<uint64_t>(kTokens));
      EXPECT_GT(span.bytes_per_region, 0U);
    }
  }
  EXPECT_EQ(key.descriptor.spans[0].logical_offset_bytes,
            value.descriptor.spans[0].logical_offset_bytes);

  // INDEX is replicated: one span, one static owner for every rank, so it can
  // never ride on a KEY/VALUE owner stripe.
  EXPECT_EQ(index.descriptor.kind, LogicalShardKind::REPLICATED);
  ASSERT_EQ(index.descriptor.spans.size(), 1U);
  EXPECT_EQ(index.descriptor.spans[0].owner_tp_rank, 0);
  EXPECT_NE(index.descriptor.kind, key.descriptor.kind);

  // Distinct payloads: the three roles describe different byte counts, so a
  // mapping that shipped one role under another role's geometry would leave a
  // visible gap rather than coincidentally matching.
  const uint64_t key_bytes = key.descriptor.spans[0].bytes_per_region;
  const uint64_t value_bytes = value.descriptor.spans[0].bytes_per_region;
  const uint64_t index_bytes = index.descriptor.spans[0].bytes_per_region;
  EXPECT_EQ(key_bytes, value_bytes);
  EXPECT_NE(index_bytes, key_bytes);
}

TEST(MooncakeTransferEngineTest, KeepsKvBufferIdsWithTransportLocationNames) {
  using Buffer = mooncake::TransferMetadata::BufferDesc;
  std::array<char, 32> local_storage{};
  const uint64_t base = reinterpret_cast<uintptr_t>(local_storage.data());
  const auto buffer = [](const char* name, uint64_t addr) {
    Buffer desc;
    desc.name = name;
    desc.addr = addr;
    desc.length = 8;
    return desc;
  };
  std::vector<Buffer> local = {buffer("cpu:0", base), buffer("cpu", base + 8)};
  std::vector<Buffer> remote = {buffer("remote-host", 100), buffer("*", 200)};
  ByteRegion first;
  first.remote_buffer_id = 1;
  first.local_offset = 1;
  first.remote_offset = 2;
  first.length = 3;
  ByteRegion second;
  second.local_buffer_id = 1;
  second.length = 4;
  const auto check_requests = [&] {
    std::vector<mooncake::TransferRequest> requests;
    mooncake_detail::ByteRegionBatches batches(/*separate_placements=*/true);
    uint64_t bytes = 0;
    const Status status =
        mooncake_transfer_internal::build_kv_transfer_requests(
            local,
            remote,
            {first, second},
            mooncake::TransferRequest::WRITE,
            /*remote_handle=*/7,
            &requests,
            &bytes,
            batches);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(requests.size(), 2U);
    EXPECT_EQ(requests[0].source, local_storage.data() + 1);
    EXPECT_EQ(requests[0].target_offset, 202U);
    EXPECT_EQ(requests[1].source, local_storage.data() + 8);
    EXPECT_EQ(requests[1].target_offset, 100U);
    EXPECT_EQ(bytes, 7U);
    EXPECT_EQ(batches.next(), (std::pair<size_t, size_t>{0, 1}));
    EXPECT_EQ(batches.next(), (std::pair<size_t, size_t>{1, 2}));
    EXPECT_FALSE(batches.next().has_value());
  };

  check_requests();
  local.insert(local.begin(), buffer(kNonKvNpuLocation, base + 16));
  remote.insert(remote.begin() + 1, buffer(kNonKvNpuLocation, 300));
  check_requests();
}

TEST(MooncakeTransferEngineTest,
     ShutdownBeforeInitializationClearsLayoutAndAllowsRepeatedCleanup) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  core.shutdown();
  auto local = make_peer_manifest("shutdown-local", "shutdown", 1);
  ASSERT_TRUE(core.set_local_cache_layout(local).ok());
  ASSERT_TRUE(core.local_cache_layout().has_value());

  core.shutdown();
  std::barrier start(/*expected=*/3);
  std::thread reader([&] {
    start.arrive_and_wait();
    for (int32_t i = 0; i < 128; ++i) {
      const auto snapshot = core.local_cache_layout();
      if (snapshot.has_value()) {
        EXPECT_EQ(snapshot->incarnation_id, local.incarnation_id);
        EXPECT_EQ(snapshot->layout_generation, local.layout_generation);
      }

      EXPECT_TRUE(core.close_session(/*cluster_id=*/0, "127.0.0.1:5001"));
      EXPECT_EQ(core.get_handle("127.0.0.1:5001"),
                static_cast<SegmentHandle>(-1));
    }
  });
  std::thread cleanup([&] {
    start.arrive_and_wait();
    for (int32_t i = 0; i < 32; ++i) {
      core.shutdown();
    }
  });
  start.arrive_and_wait();
  for (int32_t i = 0; i < 32; ++i) {
    EXPECT_TRUE(core.set_local_cache_layout(local).ok());
    core.shutdown();
  }
  reader.join();
  cleanup.join();

  EXPECT_FALSE(core.local_cache_layout().has_value());

  core.shutdown();
  EXPECT_TRUE(core.close_session(/*cluster_id=*/0, "127.0.0.1:5001"));
  EXPECT_TRUE(core.close_session(/*cluster_id=*/1, "127.0.0.1:5001"));
  EXPECT_FALSE(core.open_session(/*cluster_id=*/1, "127.0.0.1:5001"));
  EXPECT_EQ(core.get_handle("127.0.0.1:5001"), static_cast<SegmentHandle>(-1));
  MooncakeTransferEngine transfer(/*listen_port=*/0,
                                  torch::Device(torch::kCPU));
  EXPECT_FALSE(transfer.register_memory({}, {}, {}));
  ByteRegion region;
  region.length = 1;
  MooncakeTransferEngine::MoveObservation obs;
  EXPECT_FALSE(
      transfer.move_memory_regions("127.0.0.1:5001",
                                   {region},
                                   MooncakeTransferEngine::MoveOpcode::WRITE,
                                   nullptr,
                                   &obs));
  EXPECT_FALSE(obs.first_submit);
  EXPECT_EQ(obs.completed_bytes, 0u);
  EXPECT_STREQ(obs.failure_stage, "prepare");
}

TEST(MooncakeTransferEngineTest, LinksAllPcpSourcesWithOneActiveOwner) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  WorkerCacheLayoutManifest destination = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "destination",
      /*cluster_id=*/1);
  ASSERT_TRUE(core.set_local_cache_layout(destination).ok());

  RecordingMooncakeTransferEngine transfer(/*listen_port=*/0,
                                           torch::Device(torch::kCPU));
  std::vector<uint64_t> cluster_ids;
  std::vector<std::string> remote_addrs;
  for (int32_t cp_rank = 0; cp_rank < 4; ++cp_rank) {
    for (int32_t tp_rank = 0; tp_rank < 2; ++tp_rank) {
      const int32_t rank = cp_rank * 2 + tp_rank;
      const std::string addr = "source_" + std::to_string(rank);
      const uint64_t cluster_id = static_cast<uint64_t>(rank + 10);
      transfer.remote_layouts.emplace(addr,
                                      make_pcp_manifest(tp_rank,
                                                        /*tp_size=*/2,
                                                        cp_rank,
                                                        /*cp_size=*/4,
                                                        addr,
                                                        cluster_id));
      cluster_ids.emplace_back(cluster_id);
      remote_addrs.emplace_back(addr);
    }
  }

  ASSERT_TRUE(transfer.link_sessions(cluster_ids, remote_addrs));
  ASSERT_EQ(transfer.peer_calls.size(), 8U);
  ASSERT_EQ(transfer.local_peer_calls.size(), 8U);
  EXPECT_EQ(transfer.peer_calls[0].mode, CachePeerMode::ACTIVE);
  EXPECT_EQ(transfer.local_peer_calls[0].mode, CachePeerMode::ACTIVE);
  for (size_t index = 1; index < transfer.peer_calls.size(); ++index) {
    EXPECT_EQ(transfer.peer_calls[index].mode, CachePeerMode::PLAN_ONLY);
    EXPECT_EQ(transfer.local_peer_calls[index].mode, CachePeerMode::PLAN_ONLY);
  }

  for (size_t index = 0; index < remote_addrs.size(); ++index) {
    EXPECT_TRUE(
        transfer.close_session(cluster_ids[index], remote_addrs[index]));
  }
  ASSERT_EQ(transfer.local_peer_calls.size(), 16U);
  EXPECT_EQ(transfer.local_peer_calls[8].mode, CachePeerMode::ABSENT);
}

TEST(MooncakeTransferEngineTest, LinkFailureRollsBackEveryPcpSource) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  WorkerCacheLayoutManifest destination = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "rollback-destination",
      /*cluster_id=*/2);
  ASSERT_TRUE(core.set_local_cache_layout(destination).ok());

  RecordingMooncakeTransferEngine transfer(/*listen_port=*/0,
                                           torch::Device(torch::kCPU));
  std::vector<uint64_t> cluster_ids;
  std::vector<std::string> remote_addrs;
  for (int32_t cp_rank = 0; cp_rank < 4; ++cp_rank) {
    for (int32_t tp_rank = 0; tp_rank < 2; ++tp_rank) {
      const int32_t rank = cp_rank * 2 + tp_rank;
      const std::string addr = "rollback-source_" + std::to_string(rank);
      const uint64_t cluster_id = static_cast<uint64_t>(rank + 20);
      transfer.remote_layouts.emplace(addr,
                                      make_pcp_manifest(tp_rank,
                                                        /*tp_size=*/2,
                                                        cp_rank,
                                                        /*cp_size=*/4,
                                                        addr,
                                                        cluster_id));
      cluster_ids.emplace_back(cluster_id);
      remote_addrs.emplace_back(addr);
    }
  }
  transfer.failed_peer = remote_addrs[3];

  EXPECT_FALSE(transfer.link_sessions(cluster_ids, remote_addrs));
  EXPECT_EQ(
      std::count_if(transfer.peer_calls.begin(),
                    transfer.peer_calls.end(),
                    [](const RecordingMooncakeTransferEngine::PeerCall& call) {
                      return call.mode == CachePeerMode::ABSENT;
                    }),
      8);
  EXPECT_EQ(
      std::count_if(transfer.local_peer_calls.begin(),
                    transfer.local_peer_calls.end(),
                    [](const RecordingMooncakeTransferEngine::PeerCall& call) {
                      return call.mode == CachePeerMode::ABSENT;
                    }),
      8);
}

TEST(MooncakeTransferEngineTest, RemoteCloseFailureStillCleansLocalPeer) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const WorkerCacheLayoutManifest local =
      make_peer_manifest("close-source", "close-source-incarnation", 1);
  ASSERT_TRUE(core.set_local_cache_layout(local).ok());
  const WorkerCacheLayoutManifest remote = make_peer_manifest(
      "close-destination", "close-destination-incarnation", 1);
  RecordingMooncakeTransferEngine transfer(/*listen_port=*/0,
                                           torch::Device(torch::kCPU));
  transfer.remote_layouts.emplace(remote.addr, remote);
  ASSERT_TRUE(transfer.link_sessions({remote.cluster_id}, {remote.addr}));
  transfer.failed_peer = remote.addr;
  transfer.close_result = false;
  EXPECT_FALSE(transfer.close_session(remote.cluster_id, remote.addr));
  ASSERT_EQ(transfer.local_peer_calls.size(), 2U);
  EXPECT_EQ(transfer.local_peer_calls.back().mode, CachePeerMode::ABSENT);
  EXPECT_TRUE(transfer.close_session(remote.cluster_id, remote.addr));
  EXPECT_EQ(transfer.local_peer_calls.size(), 2U);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     MergeIncludesActiveAndPlanOnlyDestinations) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  engine->planned_addrs = {"addr_1", "addr_3"};
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/4,
                                  /*dst_dp_rank=*/0);
  const ParallelArgs parallel_args = make_args(/*rank=*/0,
                                               /*world_size=*/2,
                                               /*dp_size=*/1);
  std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo> merged_kv_infos;

  info.request_id = "request-a";
  info.reservation_id = "reservation-a";
  auto second = info;
  second.request_id = "request-b";
  second.reservation_id = "reservation-b";
  transfer.merge_kv_blocks(
      merged_kv_infos, {info, second, info}, parallel_args);
  for (const auto& [key, merged] : merged_kv_infos) {
    EXPECT_EQ(merged.request_ids,
              (std::vector<std::string>{"request-a", "request-b"}));
    EXPECT_EQ(merged.reservation_ids,
              (std::vector<std::string>{"reservation-a", "reservation-b"}));
  }

  ASSERT_EQ(merged_kv_infos.size(), 4U);
  EXPECT_NE(merged_kv_infos.find("100_addr_0"), merged_kv_infos.end());
  EXPECT_NE(merged_kv_infos.find("101_addr_1"), merged_kv_infos.end());
  EXPECT_NE(merged_kv_infos.find("102_addr_2"), merged_kv_infos.end());
  EXPECT_NE(merged_kv_infos.find("103_addr_3"), merged_kv_infos.end());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     MissingNegotiationSurfacesEveryDestinationToPush) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  const TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                        /*dst_tp_size=*/4,
                                        /*dst_dp_rank=*/0);
  const ParallelArgs parallel_args = make_args(/*rank=*/0,
                                               /*world_size=*/2,
                                               /*dp_size=*/1);
  std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo> merged_kv_infos;

  transfer.merge_kv_blocks(merged_kv_infos, {info}, parallel_args);

  EXPECT_EQ(merged_kv_infos.size(), 4U);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     LogicalDcpMappingsPreserveOneToOneRemoteBlocks) {
  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.rank_local_mapping = true;
  info.mappings[0].local_ids = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  info.mappings[0].remote_ids = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30};

  const std::vector<TransferKVInfo> filtered = filter_kv_split_infos(
      /*kv_split_rank=*/3, /*kv_split_size=*/4, {info});

  ASSERT_EQ(filtered.size(), 1U);
  ASSERT_EQ(filtered[0].mappings.size(), 1U);
  EXPECT_EQ(filtered[0].mappings[0].local_ids, info.mappings[0].local_ids);
  EXPECT_EQ(filtered[0].mappings[0].remote_ids, info.mappings[0].remote_ids);
}

#if defined(USE_NPU)
// Use the default HCCL resource discovery for same-host HCCS transfers.
// An explicit global resource config selects HIXL endpoint discovery, which
// requires device IPs even when the test only needs an intra-host connection.
// Child processes inherit these settings until scope exit.
class ScopedIntraHostNpuTransferEnv final {
 public:
  ScopedIntraHostNpuTransferEnv() {
    ok_ = resource_config_.set("") && intra_roce_.set("0") &&
          intra_pcie_.set("0") && auto_connect_.set("0");
  }

  ScopedIntraHostNpuTransferEnv(const ScopedIntraHostNpuTransferEnv&) = delete;
  ScopedIntraHostNpuTransferEnv& operator=(
      const ScopedIntraHostNpuTransferEnv&) = delete;

  bool ok() const { return ok_; }

 private:
  xllm::tests::ScopedEnvironmentVariable resource_config_{
      "ASCEND_GLOBAL_RESOURCE_CONFIG"};
  xllm::tests::ScopedEnvironmentVariable intra_roce_{"HCCL_INTRA_ROCE_ENABLE"};
  xllm::tests::ScopedEnvironmentVariable intra_pcie_{"HCCL_INTRA_PCIE_ENABLE"};
  xllm::tests::ScopedEnvironmentVariable auto_connect_{"ASCEND_AUTO_CONNECT"};
  bool ok_ = false;
};

std::string make_hccl_npu_socket_port_range(int32_t base_port, int32_t count) {
  return std::to_string(base_port) + "-" +
         std::to_string(base_port + count - 1);
}

// Reads the HCCL NPU socket block reserved by the test environment before
// aclInit. A forked peer that needs its own HCCL group takes the block that
// follows this one, so both processes start with disjoint ranges.
bool read_hccl_npu_socket_range(int32_t* base_port, int32_t* count) {
  const char* value = std::getenv("HCCL_NPU_SOCKET_PORT_RANGE");
  if (value == nullptr) {
    return false;
  }
  char* first_end = nullptr;
  const long first = std::strtol(value, &first_end, 10);
  if (first_end == value || *first_end != '-') {
    return false;
  }
  char* last_end = nullptr;
  const long last = std::strtol(first_end + 1, &last_end, 10);
  if (last_end == first_end + 1 || *last_end != '\0' || first <= 0 ||
      last < first || last > UINT16_MAX) {
    return false;
  }
  *base_port = static_cast<int32_t>(first);
  *count = static_cast<int32_t>(last - first + 1);
  return true;
}

constexpr int32_t kValidatePushCommand = 1;
constexpr int32_t kPreparePullCommand = 2;
constexpr int32_t kStopChildCommand = 3;
constexpr char kPeerCommandFdEnv[] = "XLLM_MOONCAKE_TEST_PEER_COMMAND_FD";
constexpr char kPeerStatusFdEnv[] = "XLLM_MOONCAKE_TEST_PEER_STATUS_FD";
constexpr char kPeerListenPortEnv[] = "XLLM_MOONCAKE_TEST_PEER_LISTEN_PORT";
constexpr char kPeerDeviceIndexEnv[] = "XLLM_MOONCAKE_TEST_PEER_DEVICE_INDEX";
constexpr char kLocalDeviceIndexEnv[] = "XLLM_MOONCAKE_TEST_LOCAL_DEVICE_INDEX";
constexpr char kRemoteDeviceIndexEnv[] =
    "XLLM_MOONCAKE_TEST_REMOTE_DEVICE_INDEX";
constexpr char kControllerProcessEnv[] =
    "XLLM_MOONCAKE_TEST_CONTROLLER_PROCESS";

bool write_all(int fd, const void* data, size_t size) {
  const char* cursor = static_cast<const char*>(data);
  while (size > 0) {
    const ssize_t written = write(fd, cursor, size);
    if (written < 0 && errno == EINTR) {
      continue;
    }
    if (written <= 0) {
      return false;
    }
    cursor += written;
    size -= static_cast<size_t>(written);
  }
  return true;
}

bool read_all(int fd, void* data, size_t size) {
  char* cursor = static_cast<char*>(data);
  while (size > 0) {
    const ssize_t received = read(fd, cursor, size);
    if (received < 0 && errno == EINTR) {
      continue;
    }
    if (received <= 0) {
      return false;
    }
    cursor += received;
    size -= static_cast<size_t>(received);
  }
  return true;
}

bool write_endpoint(int fd,
                    uint64_t cluster_id,
                    uint16_t listen_port,
                    const std::string& addr) {
  const uint32_t addr_size = static_cast<uint32_t>(addr.size());
  return write_all(fd, &cluster_id, sizeof(cluster_id)) &&
         write_all(fd, &listen_port, sizeof(listen_port)) &&
         write_all(fd, &addr_size, sizeof(addr_size)) &&
         write_all(fd, addr.data(), addr_size);
}

bool read_endpoint(int fd,
                   uint64_t* cluster_id,
                   uint16_t* listen_port,
                   std::string* addr) {
  uint32_t addr_size = 0;
  if (!read_all(fd, cluster_id, sizeof(*cluster_id)) ||
      !read_all(fd, listen_port, sizeof(*listen_port)) ||
      !read_all(fd, &addr_size, sizeof(addr_size)) || addr_size == 0 ||
      addr_size > 1024) {
    return false;
  }
  addr->resize(addr_size);
  return read_all(fd, addr->data(), addr_size);
}

class ChildProcessGuard final {
 public:
  explicit ChildProcessGuard(pid_t pid) : pid_(pid) {}
  ~ChildProcessGuard() {
    if (pid_ > 0) {
      kill(pid_, SIGKILL);
      while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
      }
    }
  }

  void release() { pid_ = -1; }

 private:
  pid_t pid_;
};

class ScopedSigpipeIgnore final {
 public:
  ScopedSigpipeIgnore() : previous_handler_(signal(SIGPIPE, SIG_IGN)) {}
  ~ScopedSigpipeIgnore() {
    if (previous_handler_ != SIG_ERR) {
      signal(SIGPIPE, previous_handler_);
    }
  }

 private:
  using SignalHandler = void (*)(int);
  SignalHandler previous_handler_;
};

struct NpuMixedTransferCaches {
  torch::Tensor conv;
  torch::Tensor ssm;
  torch::Tensor key;
  torch::Tensor value;
  torch::Tensor index;
  torch::Tensor index_scale;
  std::vector<KVCache> caches;
};

NpuMixedTransferCaches make_npu_mixed_transfer_caches(
    const torch::Device& device) {
  NpuMixedTransferCaches tensors;
  // Match production KV memory: HCCL IPC requires exportable huge-page buffers.
  const auto allocate = [&device](const std::vector<int64_t>& shape) {
    torch::Tensor tensor =
        alloc_npu_huge_page_tensor(shape, torch::kBFloat16, ACL_FORMAT_ND);
    CHECK_EQ(tensor.device(), device);
    return tensor.zero_();
  };
  tensors.conv = allocate({2, 1024, 384});
  tensors.ssm = allocate({2, 1, 128, 384});
  tensors.key = allocate({2, 1024, 1, 384});
  tensors.value = allocate({2, 1024, 1, 384});
  tensors.index = allocate({2, 1024, 1, 384});
  tensors.index_scale = allocate({2, 1024, 1, 384});
  tensors.caches.emplace_back(
      LinearAttentionKVCacheTensors{tensors.conv, tensors.ssm});
  tensors.caches.emplace_back(
      IndexedKVCacheTensors{KVCacheTensors{tensors.key, tensors.value},
                            tensors.index,
                            tensors.index_scale});
  return tensors;
}

ModelArgs make_npu_round_trip_model_args() {
  ModelArgs args;
  args.model_type("test")
      .n_layers(2)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(384)
      .index_n_heads(1)
      .linear_num_key_heads(1)
      .linear_num_value_heads(1)
      .linear_key_head_dim(128)
      .linear_value_head_dim(384);
  return args;
}

KVCacheShape make_npu_round_trip_cache_shape() {
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {2, 1024, 384}) {
    dimensions.conv_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {2, 1, 128, 384}) {
    dimensions.ssm_cache_shape.emplace_back(dim);
  }
  return KVCacheShape(std::move(dimensions));
}

void fill_mixed_transfer_block(NpuMixedTransferCaches* tensors,
                               int64_t block_id,
                               bool pull_pattern) {
  const double offset = pull_pattern ? 4.0 : 0.0;
  tensors->conv.index({block_id}).fill_(1.25 + offset);
  tensors->ssm.index({block_id}).fill_(-2.5 - offset);
  tensors->key.index({block_id}).fill_(3.5 + offset);
  tensors->value.index({block_id}).fill_(-4.5 - offset);
  tensors->index.index({block_id}).fill_(pull_pattern ? 17 : 42);
  tensors->index_scale.index({block_id}).fill_(pull_pattern ? 0.25 : 0.125);
}

void zero_mixed_transfer_block(NpuMixedTransferCaches* tensors,
                               int64_t block_id) {
  tensors->conv.index({block_id}).zero_();
  tensors->ssm.index({block_id}).zero_();
  tensors->key.index({block_id}).zero_();
  tensors->value.index({block_id}).zero_();
  tensors->index.index({block_id}).zero_();
  tensors->index_scale.index({block_id}).zero_();
}

bool tensor_block_has_value(const torch::Tensor& tensor,
                            int64_t block_id,
                            double value) {
  const torch::Tensor block = tensor.index({block_id}).cpu();
  return torch::equal(block, torch::full_like(block, value));
}

bool mixed_transfer_block_matches(const NpuMixedTransferCaches& tensors,
                                  int64_t block_id,
                                  bool pull_pattern) {
  const double offset = pull_pattern ? 4.0 : 0.0;
  return tensor_block_has_value(tensors.conv, block_id, 1.25 + offset) &&
         tensor_block_has_value(tensors.ssm, block_id, -2.5 - offset) &&
         tensor_block_has_value(tensors.key, block_id, 3.5 + offset) &&
         tensor_block_has_value(tensors.value, block_id, -4.5 - offset) &&
         tensor_block_has_value(
             tensors.index, block_id, pull_pattern ? 17 : 42) &&
         tensor_block_has_value(
             tensors.index_scale, block_id, pull_pattern ? 0.25 : 0.125);
}

int run_npu_round_trip_peer(int command_fd,
                            int status_fd,
                            uint16_t listen_port,
                            int32_t device_index) {
  Device remote_device(device_index);
  remote_device.set_device();
  remote_device.init_device_context();
  const torch::Device remote_torch_device = remote_device.unwrap();
  MooncakeKVCacheTransferDefault remote_transfer(device_index,
                                                 listen_port,
                                                 remote_torch_device,
                                                 /*model_type=*/"test");
  remote_transfer.initialize(device_index);
  NpuMixedTransferCaches remote_caches =
      make_npu_mixed_transfer_caches(remote_torch_device);
  remote_transfer.configure_cache_layout(make_args(/*rank=*/0,
                                                   /*world_size=*/1,
                                                   /*dp_size=*/1),
                                         make_npu_round_trip_model_args(),
                                         /*block_token_capacity=*/1024,
                                         /*is_spec_draft=*/false);
  remote_transfer.register_kv_cache(remote_caches.caches,
                                    make_npu_round_trip_cache_shape(),
                                    torch::kBFloat16);

  uint64_t remote_cluster_id = 0;
  std::string remote_addr;
  remote_transfer.get_cache_info(remote_cluster_id, remote_addr);
  if (remote_addr.empty() ||
      !write_endpoint(status_fd, remote_cluster_id, listen_port, remote_addr)) {
    return 11;
  }

  uint64_t local_cluster_id = 0;
  uint16_t local_listen_port = 0;
  std::string local_addr;
  if (!read_endpoint(
          command_fd, &local_cluster_id, &local_listen_port, &local_addr)) {
    return 12;
  }
  const uint8_t link_success =
      remote_transfer.link_clusters(
          {local_cluster_id}, {local_addr}, {local_listen_port})
          ? 1
          : 0;
  if (!write_all(status_fd, &link_success, sizeof(link_success)) ||
      link_success == 0) {
    return 13;
  }

  while (true) {
    int32_t command = 0;
    if (!read_all(command_fd, &command, sizeof(command))) {
      return 14;
    }

    uint8_t success = 0;
    if (command == kValidatePushCommand) {
      remote_device.set_device();
      success = remote_device.synchronize_default_stream() == 0 &&
                        mixed_transfer_block_matches(remote_caches,
                                                     /*block_id=*/1,
                                                     /*pull_pattern=*/false)
                    ? 1
                    : 0;
    } else if (command == kPreparePullCommand) {
      remote_device.set_device();
      fill_mixed_transfer_block(
          &remote_caches, /*block_id=*/1, /*pull_pattern=*/true);
      success = remote_device.synchronize_default_stream() == 0 ? 1 : 0;
    } else if (command == kStopChildCommand) {
      close(command_fd);
      close(status_fd);
      // The peer is an exec-isolated test process. The transfer and remote
      // session have already been verified and closed by the parent before
      // this command. Bypass third-party process-global teardown, which can
      // terminate on a still-joinable TransferEngine thread.
      _exit(0);
    } else {
      return 15;
    }

    if (!write_all(status_fd, &success, sizeof(success))) {
      return 16;
    }
  }
}
#endif

#if defined(USE_MLU)
KVCacheShape make_indexer_int8_transfer_shape() {
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : std::vector<int64_t>{2, 1, 1, 16}) {
    dimensions.key_cache_shape.emplace_back(dim);
    dimensions.value_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : std::vector<int64_t>{2, 96, 1, 8}) {
    dimensions.index_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : std::vector<int64_t>{2, 96, 1}) {
    dimensions.index_cache_scale_shape.emplace_back(dim);
  }
  return KVCacheShape(std::move(dimensions));
}

std::vector<KVCache> make_mixed_transfer_caches(const torch::Device& device) {
  std::shared_ptr<KVCacheTensorAllocator> allocator =
      default_kv_tensor_allocator();
  auto make_full_cache = [&allocator, &device]() {
    torch::Tensor key = allocator->allocate(
        KVCacheTensorRole::KEY, {2, 1, 1, 16}, torch::kBFloat16, device);
    torch::Tensor index = allocator->allocate(
        KVCacheTensorRole::INDEX, {2, 96, 1, 8}, torch::kChar, device);
    torch::Tensor index_scale = allocator->allocate(
        KVCacheTensorRole::INDEX_SCALE, {2, 96, 1}, torch::kFloat32, device);
    return KVCache(IndexedKVCacheTensors{
        KVCacheTensors{key, torch::Tensor()}, index, index_scale});
  };
  auto make_shared_cache = [&allocator, &device]() {
    torch::Tensor key = allocator->allocate(
        KVCacheTensorRole::KEY, {2, 1, 1, 16}, torch::kChar, device);
    torch::Tensor key_scale = allocator->allocate(
        KVCacheTensorRole::KEY_SCALE, {2, 1, 1}, torch::kFloat32, device);
    return KVCache(QuantizedKVCacheTensors{
        KVCacheTensors{key, torch::Tensor()}, key_scale, torch::Tensor()});
  };

  std::vector<KVCache> caches;
  caches.reserve(4);
  caches.emplace_back(make_full_cache());
  caches.emplace_back(make_shared_cache());
  caches.emplace_back(make_full_cache());
  caches.emplace_back(make_shared_cache());
  return caches;
}
#endif

}  // namespace

TEST(MooncakeTransferEngineServiceTest, OpenSessionRejectsMissingAddr) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  brpc::Controller cntl;

  service.OpenSession(&cntl, &request, &response, nullptr);

  EXPECT_FALSE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, SetCachePeerRejectsUnspecifiedMode) {
  MooncakeTransferEngineService service;
  proto::CachePeerRequest request;
  proto::Status response;
  brpc::Controller cntl;

  service.SetCachePeer(&cntl, &request, &response, nullptr);

  EXPECT_FALSE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, PlanOnlyBindsAsSuccessfulNoOp) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const WorkerCacheLayoutManifest local =
      make_peer_manifest("source", "plan-only-source", 1);
  ASSERT_TRUE(core.set_local_cache_layout(local).ok());
  const WorkerCacheLayoutManifest destination =
      make_peer_manifest("destination", "plan-only-destination", 1);

  MooncakeTransferEngineService service;
  proto::CachePeerRequest request;
  cache_layout_to_proto(destination, request.mutable_destination_manifest());
  request.set_mode(proto::CACHE_PEER_MODE_PLAN_ONLY);
  proto::Status response;
  brpc::Controller cntl;
  service.SetCachePeer(&cntl, &request, &response, nullptr);
  ASSERT_TRUE(response.ok());

  MooncakeTransferEngine transfer(/*listen_port=*/0,
                                  torch::Device(torch::kCPU));
  std::vector<ByteRegion> regions;
  EXPECT_TRUE(transfer
                  .bind_outgoing_regions(destination.addr,
                                         {},
                                         CacheNamespace::MAIN,
                                         /*layer_id=*/0,
                                         &regions)
                  .ok());
  EXPECT_TRUE(regions.empty());

  std::vector<ByteRegion> explicit_regions;
  EXPECT_TRUE(transfer
                  .bind_outgoing_regions_explicit(destination.addr,
                                                  {},
                                                  CacheNamespace::MAIN,
                                                  /*layer_id=*/0,
                                                  &explicit_regions)
                  .ok());
  EXPECT_TRUE(explicit_regions.empty());

  request.set_mode(proto::CACHE_PEER_MODE_ABSENT);
  service.SetCachePeer(&cntl, &request, &response, nullptr);
  EXPECT_TRUE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, CachePeerTransitionsAreIdempotent) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const WorkerCacheLayoutManifest local =
      make_peer_manifest("source", "transition-source", 1);
  ASSERT_TRUE(core.set_local_cache_layout(local).ok());
  const WorkerCacheLayoutManifest destination =
      make_peer_manifest("transition-peer", "transition-destination", 1);

  ASSERT_TRUE(core.set_cache_peer(destination, CachePeerMode::PLAN_ONLY).ok());
  EXPECT_TRUE(core.set_cache_peer(destination, CachePeerMode::PLAN_ONLY).ok());
  EXPECT_FALSE(core.set_cache_peer(destination, CachePeerMode::ACTIVE).ok());

  WorkerCacheLayoutManifest mismatched = destination;
  mismatched.incarnation_id = "new-destination";
  EXPECT_TRUE(core.set_cache_peer(mismatched, CachePeerMode::ABSENT).ok());
  EXPECT_TRUE(core.has_reshard_plan(destination.addr));

  WorkerCacheLayoutManifest updated_local = local;
  updated_local.layout_generation = 2;
  EXPECT_FALSE(core.set_local_cache_layout(updated_local).ok());

  EXPECT_TRUE(core.set_cache_peer(destination, CachePeerMode::ABSENT).ok());
  EXPECT_FALSE(core.has_reshard_plan(destination.addr));
  EXPECT_TRUE(core.set_local_cache_layout(updated_local).ok());
}

TEST(MooncakeTransferEngineServiceTest,
     ActiveSessionFailureDoesNotPublishPeer) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const WorkerCacheLayoutManifest local =
      make_peer_manifest("source", "active-failure-source", 1);
  ASSERT_TRUE(core.set_local_cache_layout(local).ok());
  const WorkerCacheLayoutManifest destination =
      make_peer_manifest("unreachable", "active-failure-destination", 1);

  EXPECT_FALSE(core.set_cache_peer(destination, CachePeerMode::ACTIVE).ok());
  EXPECT_FALSE(core.has_reshard_plan(destination.addr));

  MooncakeTransferEngine transfer(/*listen_port=*/0,
                                  torch::Device(torch::kCPU));
  std::vector<ByteRegion> regions;
  EXPECT_FALSE(transfer
                   .bind_outgoing_regions(destination.addr,
                                          {},
                                          CacheNamespace::MAIN,
                                          /*layer_id=*/0,
                                          &regions)
                   .ok());
  EXPECT_FALSE(transfer
                   .bind_outgoing_regions_explicit(destination.addr,
                                                   {},
                                                   CacheNamespace::MAIN,
                                                   /*layer_id=*/0,
                                                   &regions)
                   .ok());

  WorkerCacheLayoutManifest updated_local = local;
  updated_local.layout_generation = 2;
  EXPECT_TRUE(core.set_local_cache_layout(updated_local).ok());
}

TEST(MooncakeTransferEngineServiceTest, ActivePeerRejectsEmptyOutgoingPlan) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  // Disjoint shards: the receiver holds no bytes the sender holds, so its
  // outgoing plan stays empty even when replica copies are included.
  WorkerCacheLayoutManifest receiver = make_pcp_manifest(
      /*tp_rank=*/1,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "disjoint-receiver",
      /*cluster_id=*/1);
  receiver.tensors[0].shard.kind = LogicalShardKind::SHARDED;
  receiver.tensors[0].shard.spans[0].logical_offset_bytes = 1;
  receiver.tensors[0].shard.spans[0].owner_tp_rank = 1;
  WorkerCacheLayoutManifest sender = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "disjoint-sender",
      /*cluster_id=*/2);
  sender.tensors[0].shard.kind = LogicalShardKind::SHARDED;
  ASSERT_TRUE(core.set_local_cache_layout(receiver).ok());

  ReshardPlanTemplate outgoing_plan;
  ASSERT_TRUE(ReshardPlanner()
                  .build_outgoing_plan(receiver,
                                       sender,
                                       &outgoing_plan,
                                       /*include_replicas=*/true)
                  .ok());
  ASSERT_TRUE(outgoing_plan.regions.empty());

  // The remote sending RPC must reject an empty outgoing plan.
  const Status status = core.set_cache_peer(sender, CachePeerMode::ACTIVE);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "active cache peer requires a non-empty plan");
  EXPECT_FALSE(core.has_reshard_plan(sender.addr));

  WorkerCacheLayoutManifest updated_receiver = receiver;
  ++updated_receiver.layout_generation;
  EXPECT_TRUE(core.set_local_cache_layout(updated_receiver).ok());
}

TEST(MooncakeTransferEngineServiceTest, ReplicatedReceiverRequiresSession) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const WorkerCacheLayoutManifest receiver = make_pcp_manifest(
      /*tp_rank=*/1,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "replicated-receiver",
      /*cluster_id=*/1);
  const WorkerCacheLayoutManifest sender = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "replicated-sender",
      /*cluster_id=*/2);
  ASSERT_TRUE(core.set_local_cache_layout(receiver).ok());

  ReshardPlanTemplate incoming_plan;
  ASSERT_TRUE(ReshardPlanner()
                  .build_outgoing_plan(sender, receiver, &incoming_plan)
                  .ok());
  ASSERT_FALSE(incoming_plan.regions.empty());
  // A linked pair owns every replica copy it holds, so the non-owning
  // receiver still has a non-empty reverse plan toward the sender.
  ReshardPlanTemplate reverse_plan;
  ASSERT_TRUE(ReshardPlanner()
                  .build_outgoing_plan(receiver,
                                       sender,
                                       &reverse_plan,
                                       /*include_replicas=*/true)
                  .ok());
  ASSERT_FALSE(reverse_plan.regions.empty());

  // Both modes pass plan validation and must open a real data session. This
  // CPU fixture has no initialized transport, so session setup fails without
  // publishing a peer.
  for (const bool require_outgoing_plan : {true, false}) {
    const Status status = core.set_cache_peer(
        sender, CachePeerMode::ACTIVE, require_outgoing_plan);
    EXPECT_EQ(status.code(), StatusCode::UNAVAILABLE);
    EXPECT_EQ(status.message(), "failed to open cache peer data session");
    EXPECT_FALSE(core.has_reshard_plan(sender.addr));
    EXPECT_FALSE(core.has_outgoing_plan(sender.addr, CacheNamespace::MAIN));
  }

  WorkerCacheLayoutManifest updated_receiver = receiver;
  ++updated_receiver.layout_generation;
  EXPECT_TRUE(core.set_local_cache_layout(updated_receiver).ok());
}

TEST(MooncakeTransferEngineServiceTest,
     Cp1ReceiverLinksCpPrefillPeerWithoutReversePlan) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  // PCP x PD shape: the decode side stays cp1 while the prefill peer runs
  // CP, so the reverse (decode->prefill) direction never carries bytes.
  const WorkerCacheLayoutManifest decode = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "cp1-decode-receiver",
      /*cluster_id=*/1);
  const WorkerCacheLayoutManifest prefill = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/2,
      "cp2-prefill-peer",
      /*cluster_id=*/2);
  ASSERT_TRUE(core.set_local_cache_layout(decode).ok());

  // The reshard planner keeps rejecting the reverse pair: PR370 only
  // supports collapsing a CP source into a cp1 destination, never the
  // reverse, so local-peer admission must skip the reverse plan instead of
  // asking the planner to build one.
  ReshardPlanTemplate reverse_plan;
  EXPECT_FALSE(ReshardPlanner()
                   .build_outgoing_plan(decode,
                                        prefill,
                                        &reverse_plan,
                                        /*include_replicas=*/true)
                   .ok());

  // set_local_peer's receiver path (require_outgoing_plan=false) must get
  // past plan negotiation. This CPU fixture has no initialized transport,
  // so the call stops at session setup rather than the partition check.
  const Status receiver_status = core.set_cache_peer(
      prefill, CachePeerMode::ACTIVE, /*require_outgoing_plan=*/false);
  EXPECT_EQ(receiver_status.code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ(receiver_status.message(),
            "failed to open cache peer data session");
  EXPECT_FALSE(core.has_reshard_plan(prefill.addr));

  // The sending RPC contract is unchanged: an active sender still requires
  // a non-empty outgoing plan, so a CP peer cannot register itself as a
  // push destination through the RPC path.
  const Status sender_status =
      core.set_cache_peer(prefill, CachePeerMode::ACTIVE);
  EXPECT_EQ(sender_status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(sender_status.message(),
            "active cache peer requires a non-empty plan");
  EXPECT_FALSE(core.has_reshard_plan(prefill.addr));

  WorkerCacheLayoutManifest updated_decode = decode;
  ++updated_decode.layout_generation;
  EXPECT_TRUE(core.set_local_cache_layout(updated_decode).ok());
}

TEST(MooncakeTransferEngineServiceTest,
     Cp1ReceiverRejectsLayoutIncompatibleCpPrefillPeer) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  // Same PCP x PD receiver shape as above, but the CP prefill peer carries
  // a different model fingerprint: the receiver link bypasses the reshard
  // planner, so admission itself must reject the layout-incompatible peer
  // instead of accepting it and failing later in the data plane.
  const WorkerCacheLayoutManifest decode = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "cp1-decode-mismatched-receiver",
      /*cluster_id=*/1);
  WorkerCacheLayoutManifest prefill = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/2,
      "cp2-prefill-fingerprint-mismatch",
      /*cluster_id=*/2);
  prefill.fingerprint = "another-model-fingerprint";
  ASSERT_TRUE(core.set_local_cache_layout(decode).ok());

  // The receiver path (require_outgoing_plan=false) must reject the peer
  // with INVALID_ARGUMENT naming the mismatched identity field, before
  // any session setup.
  const Status receiver_status = core.set_cache_peer(
      prefill, CachePeerMode::ACTIVE, /*require_outgoing_plan=*/false);
  EXPECT_EQ(receiver_status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(receiver_status.message().find("fingerprint"), std::string::npos);
  EXPECT_FALSE(core.has_reshard_plan(prefill.addr));
  EXPECT_FALSE(core.has_outgoing_plan(prefill.addr, CacheNamespace::MAIN));

  // The RPC sender contract rejects the same layout-incompatible peer.
  const Status sender_status =
      core.set_cache_peer(prefill, CachePeerMode::ACTIVE);
  EXPECT_EQ(sender_status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(sender_status.message().find("fingerprint"), std::string::npos);
  EXPECT_FALSE(core.has_reshard_plan(prefill.addr));

  // A backend mismatch is named just like a fingerprint mismatch.
  WorkerCacheLayoutManifest other_prefill = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/2,
      "cp2-prefill-backend-mismatch",
      /*cluster_id=*/2);
  other_prefill.backend = "npu";
  const Status backend_status = core.set_cache_peer(
      other_prefill, CachePeerMode::ACTIVE, /*require_outgoing_plan=*/false);
  EXPECT_EQ(backend_status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(backend_status.message().find("backend"), std::string::npos);
  EXPECT_FALSE(core.has_reshard_plan(other_prefill.addr));

  WorkerCacheLayoutManifest updated_decode = decode;
  ++updated_decode.layout_generation;
  EXPECT_TRUE(core.set_local_cache_layout(updated_decode).ok());
}

TEST(MooncakeTransferEngineServiceTest,
     CpPrefillKeepsNonEmptyPlanTowardCp1Decode) {
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  // The transfer-bearing direction: a CP prefill local pushing into a cp1
  // decode peer must keep negotiating a real (non-empty) outgoing plan.
  const WorkerCacheLayoutManifest prefill = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/2,
      "cp2-prefill-sender",
      /*cluster_id=*/3);
  const WorkerCacheLayoutManifest decode = make_pcp_manifest(
      /*tp_rank=*/0,
      /*tp_size=*/8,
      /*cp_rank=*/0,
      /*cp_size=*/1,
      "cp1-decode-destination",
      /*cluster_id=*/4);
  ASSERT_TRUE(core.set_local_cache_layout(prefill).ok());

  ReshardPlanTemplate outgoing_plan;
  ASSERT_TRUE(ReshardPlanner()
                  .build_outgoing_plan(prefill,
                                       decode,
                                       &outgoing_plan,
                                       /*include_replicas=*/true)
                  .ok());
  EXPECT_FALSE(outgoing_plan.regions.empty());

  // The RPC default (require_outgoing_plan=true) passes the plan check and
  // only fails on this transport-less fixture at session setup.
  const Status status = core.set_cache_peer(decode, CachePeerMode::ACTIVE);
  EXPECT_EQ(status.code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ(status.message(), "failed to open cache peer data session");
  EXPECT_FALSE(core.has_reshard_plan(decode.addr));

  WorkerCacheLayoutManifest updated_prefill = prefill;
  ++updated_prefill.layout_generation;
  EXPECT_TRUE(core.set_local_cache_layout(updated_prefill).ok());
}

TEST(MooncakeTransferEngineServiceTest, CloseSessionRejectsMissingAddr) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  proto::Status response;
  brpc::Controller cntl;

  service.CloseSession(&cntl, &request, &response, nullptr);

  EXPECT_FALSE(response.ok());
}

TEST(MooncakeTransferEngineServiceTest, CloseSessionWithoutHandleReturnsTrue) {
  MooncakeTransferEngineService service;
  proto::SessionInfo request;
  request.set_addr("127.0.0.1:5001");
  proto::Status response;
  brpc::Controller cntl;

  service.CloseSession(&cntl, &request, &response, nullptr);

  EXPECT_TRUE(response.ok());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PullUsesGroupSpecificMappingsForKvAndLinearBuffers) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  caches.emplace_back(LinearAttentionKVCacheTensors{torch::zeros({1, 3}),
                                                    torch::zeros({1, 5})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  KVTransferMapping kv_mapping;
  kv_mapping.group_id = cache_group_id(BlockType::KV);
  kv_mapping.local_ids = {1, 2};
  kv_mapping.remote_ids = {11, 12};
  KVTransferMapping linear_mapping;
  linear_mapping.group_id = cache_group_id(BlockType::LINEAR);
  linear_mapping.local_ids = {0};
  linear_mapping.remote_ids = {7};

  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, "remote", {kv_mapping, linear_mapping}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const RecordingMooncakeTransferEngine::MoveCall& call =
      engine_observer->move_calls[0];
  EXPECT_EQ(call.remote_addr, "remote");
  EXPECT_EQ(call.opcode, MooncakeTransferEngine::MoveOpcode::READ);
  ASSERT_EQ(call.mappings.size(), 4U);
  EXPECT_EQ(call.mappings[0].buf_id, 0);
  EXPECT_EQ(call.mappings[1].buf_id, 1);
  EXPECT_EQ(call.mappings[0].local_ids, kv_mapping.local_ids);
  EXPECT_EQ(call.mappings[1].remote_ids, kv_mapping.remote_ids);
  EXPECT_EQ(call.mappings[2].buf_id, 2);
  EXPECT_EQ(call.mappings[3].buf_id, 3);
  EXPECT_EQ(call.mappings[2].local_ids, linear_mapping.local_ids);
  EXPECT_EQ(call.mappings[3].remote_ids, linear_mapping.remote_ids);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     RegistersAliasedLayerBuffersOnceWithLogicalLayerMappings) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  RecordingMooncakeTransferEngine* observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      0,
      0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      "glm_moe_dsa",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs args;
  args.model_type("glm_moe_dsa")
      .n_layers(5)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(4);
  transfer.configure_cache_layout(make_args(0, 1, 1), args, 2, false);
  std::vector<KVCache> caches;
#if defined(USE_MLU) || defined(USE_ILU)
  const std::vector<int64_t> slot_shape = {4, 1, 2, 4};
#else
  const std::vector<int64_t> slot_shape = {4, 2, 1, 4};
#endif
  const std::vector<KVCacheTensors> slots{
      {torch::zeros(slot_shape), torch::zeros(slot_shape)},
      {torch::zeros(slot_shape), torch::zeros(slot_shape)}};
  for (int64_t layer = 0; layer < 5; ++layer) {
    caches.emplace_back(slots[static_cast<size_t>(layer % 2)]);
  }
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
  ASSERT_EQ(observer->registered_addrs.size(), 1U);
  ASSERT_EQ(observer->registered_addrs[0].size(), 4U);
  const WorkerCacheLayoutManifest source = published_layout();
  ASSERT_EQ(source.tensors.size(), 10U);
  for (int64_t layer = 0; layer < 5; ++layer) {
    for (int64_t role = 0; role < 2; ++role) {
      const CacheTensorManifest& tensor =
          source.tensors[static_cast<size_t>(2 * layer + role)];
      EXPECT_EQ(tensor.layer_id, layer);
      EXPECT_EQ(tensor.mooncake_buffer_id, 2 * (layer % 2) + role);
      EXPECT_EQ(observer->registered_addrs[0][static_cast<size_t>(
                    tensor.mooncake_buffer_id)],
                role == 0 ? caches[layer].get_k_cache().data_ptr()
                          : caches[layer].get_v_cache().data_ptr());
    }
  }
  WorkerCacheLayoutManifest destination = source;
  destination.addr = "decode-independent-layers";
  destination.incarnation_id += "-decode";
  ++destination.cluster_id;
  for (size_t index = 0; index < destination.tensors.size(); ++index) {
    destination.tensors[index].mooncake_buffer_id = static_cast<int64_t>(index);
  }
  ReshardPlanTemplate plan;
  ASSERT_TRUE(
      ReshardPlanner().build_outgoing_plan(source, destination, &plan).ok());
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  for (int64_t layer = 0; layer < 5; ++layer) {
    std::vector<ByteRegion> regions;
    ASSERT_TRUE(
        RequestRegionBinder()
            .bind(plan, {mapping}, CacheNamespace::MAIN, layer, &regions)
            .ok());
    std::array<uint64_t, 2> bytes{};
    for (const ByteRegion& region : regions) {
      const uint64_t role = region.remote_buffer_id - 2 * layer;
      ASSERT_LT(role, 2U);
      EXPECT_EQ(region.local_buffer_id, 2 * (layer % 2) + role);
      EXPECT_EQ(region.remote_offset - region.local_offset, 32U);
      bytes[role] += region.length;
    }
    EXPECT_EQ(bytes[0], 32U);
    EXPECT_EQ(bytes[1], 32U);
  }
}

TEST(MooncakeKVCacheTransferDefaultTest,
     RegistersCheckpointedSsmAsLogicalSequenceSlots) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      /*model_type=*/"qwen3_5",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs model_args;
  model_args.model_type("qwen3_5")
      .n_layers(1)
      .n_heads(4)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(1)
      .linear_value_head_dim(1);
  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/1,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/128,
                                  /*is_spec_draft=*/false);

  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {2, 1, 6}) {
    dimensions.conv_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {6, 2, 1, 1}) {
    dimensions.ssm_cache_shape.emplace_back(dim);
  }
  const KVCacheShape shape = KVCacheShape(std::move(dimensions));
  std::vector<KVCache> caches;
  caches.emplace_back(LinearAttentionKVCacheTensors{
      torch::zeros({2, 1, 6}), torch::zeros({6, 2, 1, 1})});

  transfer.register_kv_cache(caches, shape, torch::kFloat32);

  ASSERT_EQ(engine_observer->registered_block_bytes.size(), 1U);
  ASSERT_EQ(engine_observer->registered_block_bytes[0].size(), 2U);
  EXPECT_EQ(engine_observer->registered_block_bytes[0][0], 24U);
  EXPECT_EQ(engine_observer->registered_block_bytes[0][1], 24U);
  const WorkerCacheLayoutManifest published = published_layout();
  ASSERT_EQ(published.tensors.size(), 2U);
  const auto ssm_it = std::find_if(
      published.tensors.begin(),
      published.tensors.end(),
      [](const CacheTensorManifest& tensor) {
        return tensor.role == static_cast<int32_t>(KVCacheTensorRole::SSM);
      });
  ASSERT_NE(ssm_it, published.tensors.end());
  EXPECT_EQ(ssm_it->resource_count, 2U);
  EXPECT_EQ(ssm_it->physical_rows_per_resource, 3U);
  EXPECT_EQ(ssm_it->resource_stride_bytes, 24U);
  ASSERT_EQ(ssm_it->shard.spans.size(), 2U);
  EXPECT_EQ(ssm_it->shard.spans[0].repeat_count, 3U);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     Dsv4FingerprintIncludesCompressedCacheGeometry) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      /*model_type=*/"deepseek_v4",
      std::move(engine));
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(43)
      .n_heads(64)
      .head_dim(512)
      .index_n_heads(64);

  transfer.initialize(/*device_id=*/0);
  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/1,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/128,
                                  /*is_spec_draft=*/false);

  std::vector<KVCache> caches;
  caches.emplace_back(make_layout_cache(/*local_heads=*/64));
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
  const WorkerCacheLayoutManifest manifest = published_layout();
#if defined(USE_MLU)
  constexpr int64_t kKvBlockSize = kDsv4FixedBlockSize;
#else
  constexpr int64_t kKvBlockSize = kDsv4NpuBlockSize;
#endif
  const std::string expected_geometry =
      "|dsv4_compressed_geometry:" + std::to_string(kKvBlockSize) + ":" +
      std::to_string(dsv4_physical_dim(kKvBlockSize, kDsv4C4CompressRatio)) +
      ":" +
      std::to_string(dsv4_physical_dim(kKvBlockSize, kDsv4C128CompressRatio));
  EXPECT_NE(manifest.fingerprint.find(expected_geometry), std::string::npos);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     Dsv41FingerprintIncludesGroupedCacheGeometry) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto v41_fingerprint = [](std::vector<int32_t> ratios,
                            std::vector<int32_t> kv_source_layers,
                            std::vector<int32_t> engram_layers = {},
                            int32_t max_ngram_size = 0) {
    auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
        /*listen_port=*/0,
        torch::Device(Platform::type_torch(), /*device_index=*/0));
    MooncakeKVCacheTransferDefault transfer(
        /*device_id=*/0,
        /*listen_port=*/0,
        torch::Device(Platform::type_torch(), /*device_index=*/0),
        /*model_type=*/"deepseek_v41",
        std::move(engine));
    ModelArgs model_args;
    model_args.model_type("deepseek_v41")
        .n_layers(43)
        .n_heads(64)
        .head_dim(512)
        .index_n_heads(64)
        .compress_ratios(std::move(ratios))
        .kv_source_layer_ids(std::move(kv_source_layers))
        .engram_layer_ids(std::move(engram_layers))
        .engram_max_ngram_size(max_ngram_size);
    transfer.initialize(/*device_id=*/0);
    transfer.configure_cache_layout(make_args(/*rank=*/0,
                                              /*world_size=*/1,
                                              /*dp_size=*/1),
                                    model_args,
                                    /*block_token_capacity=*/128,
                                    /*is_spec_draft=*/false);
    std::vector<KVCache> caches;
    caches.emplace_back(make_layout_cache(/*local_heads=*/64));
    transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
    return published_layout().fingerprint;
  };

  const std::string fingerprint =
      v41_fingerprint(/*ratios=*/{2, 1}, /*kv_source_layers=*/{2, 8, 14, 20});
  EXPECT_NE(fingerprint.find("|dsv41_grouped_geometry:2,8,14,20,"),
            std::string::npos);
  EXPECT_NE(fingerprint.find("|dsv41_compress_ratios:2,1,"), std::string::npos);

  // The fingerprint is the first cross-side pairing gate
  // (same_instance_layout in reshard_planner). A peer running a different
  // V4.1 layer plan must fail it explicitly instead of pairing and hitting a
  // resource-semantics error at the first block transfer.
  const std::string other_plan =
      v41_fingerprint(/*ratios=*/{1}, /*kv_source_layers=*/{2, 8, 14, 20});
  EXPECT_NE(fingerprint, other_plan);
  const std::string engram_enabled =
      v41_fingerprint({2, 1}, {2, 8, 14, 20}, {1}, 4);
  EXPECT_NE(fingerprint, engram_enabled);
  EXPECT_NE(engram_enabled, v41_fingerprint({2, 1}, {2, 8, 14, 20}, {2}, 4));
  EXPECT_NE(engram_enabled, v41_fingerprint({2, 1}, {2, 8, 14, 20}, {1}, 5));
}

TEST(MooncakeKVCacheTransferDefaultTest,
     Dsv41GroupedPoolsCarryStateRingWithSwa) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      /*model_type=*/"deepseek_v41",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs model_args;
  model_args.model_type("deepseek_v41")
      .n_layers(3)
      .n_heads(1)
      .head_dim(64)
      .index_n_heads(1)
      .index_head_dim(32)
      .compress_ratios({2, 0, 0})
      .kv_source_layer_ids({0});
  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/1,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/128,
                                  /*is_spec_draft=*/false);

  // One ratio-2 kv-source layer owns KV history and fp32 compressor state
  // ring; the other two layers reuse it and own only SWA buffers.
  const int64_t block_size = 128;
  const int64_t head_dim = 64;
  const int64_t index_head_dim = 32;
  const auto make_block_cache = [block_size](int64_t block_count, int64_t dim) {
#if defined(USE_MLU) || defined(USE_ILU)
    return torch::zeros({block_count, 1, block_size, dim}, torch::kBFloat16);
#else
    return torch::zeros({block_count, block_size, 1, dim}, torch::kBFloat16);
#endif
  };
  KVCacheCapacity capacity;
  capacity.block_size(block_size).swa_count(4).n_blocks(8);
  const KVCacheShape shape(capacity, model_args, /*world_size=*/1);
  std::vector<KVCache> caches;
  caches.reserve(3);
  DeepSeekV4KVCacheTensors c2_layer;
  c2_layer.key_cache = make_block_cache(/*block_count=*/8, head_dim);
  c2_layer.index_cache = make_block_cache(/*block_count=*/8, index_head_dim);
  c2_layer.swa_cache = make_block_cache(/*block_count=*/4, head_dim);
#if defined(USE_MLU)
  const int64_t state_width = 2 * head_dim;
  c2_layer.compress_state =
      torch::zeros({4, kDsv41CompressStateRows, state_width}, torch::kFloat32);
  const std::vector<KVCacheTensorRole> state_roles = {
      KVCacheTensorRole::COMPRESS_STATE};
#else
  const int64_t state_width = head_dim;
  c2_layer.compress_kv_state =
      torch::zeros({4, kDsv41CompressStateRows, state_width}, torch::kFloat32);
  c2_layer.compress_score_state =
      torch::zeros({4, kDsv41CompressStateRows, state_width}, torch::kFloat32);
  const std::vector<KVCacheTensorRole> state_roles = {
      KVCacheTensorRole::KV_STATE, KVCacheTensorRole::SCORE_STATE};
#endif
  caches.emplace_back(c2_layer);
  for (int32_t layer = 1; layer < 3; ++layer) {
    DeepSeekV4KVCacheTensors reuse_layer;
    reuse_layer.swa_cache = make_block_cache(/*block_count=*/4, head_dim);
    caches.emplace_back(reuse_layer);
  }

  transfer.register_kv_cache(caches, shape, torch::kBFloat16);

  // Ratio-2 kv-source layer: KEY + INDEX under KV; SWA and fp32
  // state-ring buffers under the SWA group. MLU exports one packed state
  // buffer, while other backends export separate KV and score planes.
  // The reuse layers contribute only their SWA plane.
  const size_t expected_buffer_count = 5u + state_roles.size();
  ASSERT_EQ(engine_observer->registered_block_bytes.size(), 1U);
  ASSERT_EQ(engine_observer->registered_block_bytes[0].size(),
            expected_buffer_count);
  const WorkerCacheLayoutManifest published = published_layout();
  const auto& manifests = published.tensors;
  ASSERT_EQ(manifests.size(), expected_buffer_count);
  const auto find_manifest = [&manifests](int64_t layer_id,
                                          KVCacheTensorRole role) {
    return std::find_if(manifests.begin(),
                        manifests.end(),
                        [layer_id, role](const CacheTensorManifest& manifest) {
                          return manifest.layer_id == layer_id &&
                                 manifest.role == static_cast<int32_t>(role);
                        });
  };
  const auto expect_manifest_group = [&](KVCacheTensorRole role,
                                         BlockType expected_block_type) {
    const auto manifest = find_manifest(0, role);
    ASSERT_NE(manifest, manifests.end()) << role.to_string();
    EXPECT_EQ(manifest->group_id, cache_group_id(expected_block_type))
        << role.to_string();
  };
  expect_manifest_group(KVCacheTensorRole::KEY, BlockType::KV);
  expect_manifest_group(KVCacheTensorRole::INDEX, BlockType::KV);
  expect_manifest_group(KVCacheTensorRole::SWA, BlockType::SWA);
  // The state ring is one resource per SWA block row, not per token.
  for (const KVCacheTensorRole role : state_roles) {
    expect_manifest_group(role, BlockType::SWA);
    const auto state = find_manifest(/*layer_id=*/0, role);
    ASSERT_NE(state, manifests.end()) << role.to_string();
    EXPECT_EQ(state->resource_count, 4U);
    EXPECT_EQ(state->physical_rows_per_resource, 1U);
    EXPECT_EQ(state->shape,
              (std::vector<int64_t>{4, kDsv41CompressStateRows, state_width}));
    EXPECT_EQ(state->scalar_type, static_cast<int32_t>(torch::kFloat32));
    EXPECT_EQ(state->resource_stride_bytes,
              static_cast<uint64_t>(kDsv41CompressStateRows * state_width) *
                  sizeof(float));
  }

  // The load-bearing PD invariant: a SWA-group block mapping fans out to
  // every buffer registered under that group, so the parked partial-group
  // state rows transfer with the SWA blocks without any extra mapping.
  std::vector<KVTransferMapping> mappings;
  KVTransferMapping swa_mapping;
  swa_mapping.group_id = cache_group_id(BlockType::SWA);
  swa_mapping.local_ids = {1};
  swa_mapping.remote_ids = {2};
  KVTransferMapping c2_mapping;
  c2_mapping.group_id = cache_group_id(BlockType::KV);
  c2_mapping.local_ids = {3};
  c2_mapping.remote_ids = {4};
  mappings.emplace_back(swa_mapping);
  mappings.emplace_back(c2_mapping);
  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, /*src_addr=*/"remote-state-ring", mappings));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const auto& buffer_mappings = engine_observer->move_calls.front().mappings;
  for (const KVCacheTensorRole role : state_roles) {
    const auto tensor =
        std::find_if(published.tensors.begin(),
                     published.tensors.end(),
                     [role](const CacheTensorManifest& entry) {
                       return entry.role == static_cast<int32_t>(role);
                     });
    ASSERT_NE(tensor, published.tensors.end()) << role.to_string();
    const auto mapped = std::find_if(
        buffer_mappings.begin(),
        buffer_mappings.end(),
        [&tensor](
            const MooncakeTransferEngine::BufferTransferMapping& mapping) {
          return mapping.buf_id == tensor->mooncake_buffer_id;
        });
    ASSERT_NE(mapped, buffer_mappings.end()) << role.to_string();
    EXPECT_EQ(mapped->local_ids, std::vector<uint64_t>{1});
    EXPECT_EQ(mapped->remote_ids, std::vector<uint64_t>{2});
  }
}

TEST(MooncakeKVCacheTransferDefaultTest, RegistersCompressedIndexAndKpoolTail) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }

  for (const int32_t pool_size : {1, 4}) {
    SCOPED_TRACE(pool_size);
    auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
        /*listen_port=*/0,
        torch::Device(Platform::type_torch(), /*device_index=*/0));
    RecordingMooncakeTransferEngine* engine_observer = engine.get();
    MooncakeKVCacheTransferDefault transfer(
        /*device_id=*/0,
        /*listen_port=*/0,
        torch::Device(Platform::type_torch(), /*device_index=*/0),
        /*model_type=*/"glm5",
        std::move(engine));
    transfer.initialize(/*device_id=*/0);
    ModelArgs args;
    args.n_layers(1)
        .n_heads(1)
        .n_kv_heads(1)
        .head_dim(8)
        .index_n_heads(1)
        .index_head_dim(8)
        .index_kpool(pool_size)
        .index_kpool_compress(true);
    KVCacheCapacity capacity;
    capacity.n_blocks(4).block_size(16).num_linear_state_blocks(2).kpool_layout(
        KPoolCacheLayout::COMPRESSED_WITH_TAIL);
    const KVCacheShape shape(capacity, args, /*world_size=*/1);
    IndexedKVCacheTensors tensors;
    tensors.kv_cache_tensors.key_cache =
        torch::zeros(shape.key_cache_shape(), torch::kBFloat16);
    tensors.kv_cache_tensors.value_cache =
        torch::zeros(shape.value_cache_shape(), torch::kBFloat16);
    tensors.index_cache =
        torch::zeros(shape.index_cache_shape(), torch::kBFloat16);
    tensors.kpool_tail =
        torch::zeros(shape.kpool_tail_shape(), torch::kBFloat16);
    std::vector<KVCache> caches;
    caches.emplace_back(std::move(tensors));
    transfer.configure_cache_layout(make_args(/*rank=*/0,
                                              /*world_size=*/1,
                                              /*dp_size=*/1),
                                    args,
                                    /*block_token_capacity=*/16,
                                    /*is_spec_draft=*/false);
    transfer.register_kv_cache(caches, shape, torch::kBFloat16);

    // Ordinary caches retain the indexer's declared physical geometry.
    const WorkerCacheLayoutManifest published = published_layout();
    const auto& manifests = published.tensors;
    ASSERT_EQ(manifests.size(), 4U);
    const auto index = std::find_if(
        manifests.begin(), manifests.end(), [](const CacheTensorManifest& m) {
          return m.role == static_cast<int32_t>(KVCacheTensorRole::INDEX);
        });
    const auto tail = std::find_if(
        manifests.begin(), manifests.end(), [](const CacheTensorManifest& m) {
          return m.role == static_cast<int32_t>(KVCacheTensorRole::KPOOL_TAIL);
        });
    ASSERT_NE(index, manifests.end());
    ASSERT_NE(tail, manifests.end());
    EXPECT_EQ(index->group_id, cache_group_id(BlockType::KV));
    EXPECT_EQ(index->resource_count, 4U);
    EXPECT_EQ(index->resource_stride_bytes, 16U / pool_size * 8 * 2);
    EXPECT_EQ(index->block_token_capacity, 16U / pool_size);
    ASSERT_EQ(index->shard.spans.size(), 1U);
    EXPECT_EQ(index->shard.spans[0].repeat_count, 16U / pool_size);
    EXPECT_EQ(tail->group_id, cache_group_id(BlockType::LINEAR));
    EXPECT_EQ(tail->resource_count, 2U);
    EXPECT_EQ(tail->resource_stride_bytes, 2U * pool_size * 8 * 2);
    EXPECT_EQ(tail->shard.resource_scope, CacheResourceScope::SEQUENCE);

    KVTransferMapping pages;
    pages.group_id = cache_group_id(BlockType::KV);
    pages.local_ids = {1};
    pages.remote_ids = {3};
    KVTransferMapping slots;
    slots.group_id = cache_group_id(BlockType::LINEAR);
    slots.local_ids = {0};
    slots.remote_ids = {1};
    ASSERT_TRUE(transfer.pull_kv_blocks(
        /*src_cluster_id=*/1, "remote", {pages, slots}));
    ASSERT_EQ(engine_observer->move_calls.size(), 1U);
    const auto& mappings = engine_observer->move_calls[0].mappings;
    ASSERT_EQ(mappings.size(), 4U);
    EXPECT_EQ(mappings[index->mooncake_buffer_id].local_ids, pages.local_ids);
    EXPECT_EQ(mappings[index->mooncake_buffer_id].remote_ids, pages.remote_ids);
    EXPECT_EQ(mappings[tail->mooncake_buffer_id].local_ids, slots.local_ids);
    EXPECT_EQ(mappings[tail->mooncake_buffer_id].remote_ids, slots.remote_ids);
  }
}

// DSV4 typed pools: every pool's tensors carry that pool's physical token
// span (SWA: block size, C4/C128: compressed physical dims), so registration
// must describe each tensor against its own pool instead of the uniform
// scheduler block size and report the same span in the manifests. The case
// covers the NPU layout contract: token-major axes and one tensor per state
// role. MLU swaps the head/token axes and packs the states into merged
// tensors, which deserves its own layout-specific case. The C4 INDEX tensor
// runs at a compressed KPool's narrower span, so its descriptor validates
// against index_block_capacity while the manifest keeps the pool span.
#if defined(USE_NPU)
TEST(MooncakeKVCacheTransferDefaultTest,
     RegistersDsv4TypedPoolsWithPerPoolSpans) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      /*model_type=*/"deepseek_v4",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .n_heads(1)
      .head_dim(64)
      .index_n_heads(1)
      .index_head_dim(32);
  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/1,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/128,
                                  /*is_spec_draft=*/false);

  // Layer composition mirrors create_dsv4_cache_tensors on NPU: a SWA layer,
  // a C4 layer with the lightning indexer cache and compress states, and a
  // C128 layer.
#if defined(USE_MLU)
  constexpr int64_t kKvBlockSize = kDsv4FixedBlockSize;
#else
  constexpr int64_t kKvBlockSize = kDsv4NpuBlockSize;
#endif
  const int64_t c4_physical_dim =
      dsv4_physical_dim(kKvBlockSize, kDsv4C4CompressRatio);
  const int64_t c128_physical_dim =
      dsv4_physical_dim(kKvBlockSize, kDsv4C128CompressRatio);
  const int64_t block_size = 128;
  const int64_t head_dim = 64;
  const int64_t index_head_dim = 32;
  // Use a grouped producer shape. The index plane deliberately has fewer rows
  // than KEY so registration must read each tensor's own shape.
  ModelArgs shape_args;
  shape_args.model_type("deepseek_v4")
      .n_layers(3)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(64)
      .index_n_heads(1)
      .index_head_dim(32);
  KVCacheCapacity shape_capacity;
  shape_capacity.n_blocks(4).block_size(128).swa_count(4);
  const KVCacheShape producer_shape(
      shape_capacity, shape_args, /*world_size=*/1);
  const int64_t index_span = block_size / 4;
  std::vector<KVCache> caches;
  DeepSeekV4KVCacheTensors swa_layer;
  swa_layer.swa_cache =
      torch::zeros({4, block_size, 1, head_dim}, torch::kBFloat16);
  caches.emplace_back(swa_layer);

  DeepSeekV4KVCacheTensors c4_layer;
  c4_layer.key_cache =
      torch::zeros({8, c4_physical_dim, 1, head_dim}, torch::kBFloat16);
  c4_layer.index_cache =
      torch::zeros({8, index_span, 1, index_head_dim}, torch::kInt8);
  c4_layer.swa_cache =
      torch::zeros({4, block_size, 1, head_dim}, torch::kBFloat16);
  c4_layer.compress_kv_state =
      torch::zeros({4, block_size, 2 * head_dim}, torch::kFloat32);
  c4_layer.compress_score_state =
      torch::zeros({4, block_size, 2 * head_dim}, torch::kFloat32);
  c4_layer.compress_index_kv_state =
      torch::zeros({4, block_size, 2 * index_head_dim}, torch::kFloat32);
  c4_layer.compress_index_score_state =
      torch::zeros({4, block_size, 2 * index_head_dim}, torch::kFloat32);
  caches.emplace_back(c4_layer);

  DeepSeekV4KVCacheTensors c128_layer;
  c128_layer.key_cache =
      torch::zeros({16, c128_physical_dim, 1, head_dim}, torch::kBFloat16);
  c128_layer.swa_cache =
      torch::zeros({4, block_size, 1, head_dim}, torch::kBFloat16);
  c128_layer.compress_kv_state =
      torch::zeros({4, block_size, head_dim}, torch::kFloat32);
  c128_layer.compress_score_state =
      torch::zeros({4, block_size, head_dim}, torch::kFloat32);
  caches.emplace_back(c128_layer);

  transfer.register_kv_cache(caches, producer_shape, torch::kBFloat16);

  // One engine registration covers every cache tensor: the SWA layer's
  // SWA, the C4 layer's seven tensors and the C128 layer's four.
  ASSERT_EQ(engine_observer->registered_block_bytes.size(), 1U);
  ASSERT_EQ(engine_observer->registered_block_bytes[0].size(), 12U);
  const WorkerCacheLayoutManifest published = published_layout();
  const auto& manifests = published.tensors;
  // SWA layer: SWA. C4 layer: KEY, INDEX, SWA and four state tensors.
  // C128 layer: KEY, SWA and two state tensors.
  ASSERT_EQ(manifests.size(), 12U);
  const auto find_manifest = [&manifests](int64_t layer_id,
                                          KVCacheTensorRole role) {
    return std::find_if(manifests.begin(),
                        manifests.end(),
                        [layer_id, role](const CacheTensorManifest& manifest) {
                          return manifest.layer_id == layer_id &&
                                 manifest.role == static_cast<int32_t>(role);
                        });
  };

  const auto c4_key = find_manifest(1, KVCacheTensorRole::KEY);
  ASSERT_NE(c4_key, manifests.end());
  EXPECT_EQ(c4_key->group_id, cache_group_id(BlockType::KV));
  EXPECT_EQ(c4_key->block_token_capacity,
            static_cast<uint64_t>(c4_physical_dim));
  EXPECT_EQ(c4_key->resource_count, 8U);
  ASSERT_EQ(c4_key->shard.spans.size(), 1U);

  // The index plane uses its own physical shape.
  const auto c4_index = find_manifest(1, KVCacheTensorRole::INDEX);
  ASSERT_NE(c4_index, manifests.end());
  EXPECT_EQ(c4_index->group_id, cache_group_id(BlockType::KV));
  EXPECT_EQ(c4_index->block_token_capacity, static_cast<uint64_t>(index_span));
  EXPECT_EQ(c4_index->resource_count, 8U);
  ASSERT_EQ(c4_index->shard.spans.size(), 1U);
  EXPECT_EQ(c4_index->shard.spans[0].repeat_count,
            static_cast<uint64_t>(index_span));

  const auto c128_key = find_manifest(2, KVCacheTensorRole::KEY);
  ASSERT_NE(c128_key, manifests.end());
  EXPECT_EQ(c128_key->group_id, cache_group_id(BlockType::KV));
  EXPECT_EQ(c128_key->block_token_capacity,
            static_cast<uint64_t>(c128_physical_dim));
  EXPECT_EQ(c128_key->resource_count, 16U);

  // The SWA plane and the state tensors retain their SWA block coverage.
  const auto c4_window = find_manifest(1, KVCacheTensorRole::SWA);
  ASSERT_NE(c4_window, manifests.end());
  EXPECT_EQ(c4_window->group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(c4_window->block_token_capacity, static_cast<uint64_t>(block_size));

  const auto swa_window = find_manifest(0, KVCacheTensorRole::SWA);
  ASSERT_NE(swa_window, manifests.end());
  EXPECT_EQ(swa_window->group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(swa_window->block_token_capacity,
            static_cast<uint64_t>(block_size));

  const auto c4_state = find_manifest(1, KVCacheTensorRole::KV_STATE);
  ASSERT_NE(c4_state, manifests.end());
  EXPECT_EQ(c4_state->group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(c4_state->block_token_capacity, static_cast<uint64_t>(block_size));
  EXPECT_EQ(c4_state->resource_count, 4U);

  // Each engine buffer inherits its pool's block geometry: its block bytes
  // equal one block row of its tensor.
  const auto buffer_block_bytes = [&engine_observer](
                                      const torch::Tensor& tensor) {
    const std::vector<void*>& addrs = engine_observer->registered_addrs[0];
    const auto it = std::find(addrs.begin(), addrs.end(), tensor.data_ptr());
    return it == addrs.end()
               ? 0U
               : engine_observer->registered_block_bytes[0][it - addrs.begin()];
  };
  EXPECT_EQ(buffer_block_bytes(c4_layer.key_cache),
            static_cast<uint64_t>(c4_physical_dim * head_dim * 2));
  EXPECT_EQ(buffer_block_bytes(c128_layer.key_cache),
            static_cast<uint64_t>(c128_physical_dim * head_dim * 2));
  EXPECT_EQ(buffer_block_bytes(swa_layer.swa_cache),
            static_cast<uint64_t>(block_size * head_dim * 2));
}
#endif

TEST(MooncakeKVCacheTransferDefaultTest, RegistersDraftTp8BesideMainCp4Tp2) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }

  for (int32_t rank = 0; rank < 8; ++rank) {
    auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
        /*listen_port=*/0,
        torch::Device(Platform::type_torch(), /*device_index=*/0));
    MooncakeKVCacheTransferDefault transfer(
        0,
        0,
        torch::Device(Platform::type_torch(), /*device_index=*/0),
        "qwen3",
        std::move(engine));
    transfer.initialize(/*device_id=*/0);
    ModelArgs args;
    args.model_type("qwen3").n_layers(1).n_heads(8).n_kv_heads(8).head_dim(2);
    ParallelArgs main(rank, 8, 1, 4, nullptr, 1);
    main.kv_split_size(1);
#if defined(USE_MLU) || defined(USE_ILU)
    const std::vector<int64_t> main_shape = {2, 4, 16, 2};
    const std::vector<int64_t> draft_shape = {2, 1, 16, 2};
#else
    const std::vector<int64_t> main_shape = {2, 16, 4, 2};
    const std::vector<int64_t> draft_shape = {2, 16, 1, 2};
#endif
    std::vector<KVCache> main_caches;
    main_caches.emplace_back(
        KVCacheTensors{torch::zeros(main_shape), torch::zeros(main_shape)});
    transfer.configure_cache_layout(main, args, 16, false);
    transfer.register_kv_cache(main_caches, KVCacheShape(), torch::kFloat32);
    ParallelArgs draft(rank, 8, 1, 1, nullptr, 1);
    draft.kv_split_size(1);
    std::vector<KVCache> draft_caches;
    draft_caches.emplace_back(
        KVCacheTensors{torch::zeros(draft_shape), torch::zeros(draft_shape)});
    transfer.configure_cache_layout(draft, args, 16, true);
    transfer.register_kv_cache_spec(
        draft_caches, KVCacheShape(), torch::kFloat32);
    const WorkerCacheLayoutManifest published = published_layout();
    const WorkerCacheLayoutManifest& manifest = published;
    ASSERT_TRUE(validate_worker_cache_layout(manifest).ok());
    EXPECT_EQ(manifest.coordinates.tp_size, 2);
    EXPECT_EQ(manifest.coordinates.cp_size, 4);
    ASSERT_TRUE(manifest.draft_coordinates.has_value());
    EXPECT_EQ(manifest.draft_coordinates->tp_size, 8);
    EXPECT_EQ(manifest.draft_coordinates->tp_rank, rank);
    for (const CacheTensorManifest& tensor : manifest.tensors) {
      if (tensor.cache_namespace != CacheNamespace::SPEC_DRAFT) {
        continue;
      }
      ASSERT_FALSE(tensor.shard.spans.empty());
      EXPECT_EQ(tensor.shard.spans[0].owner_tp_rank, rank);
    }
  }
}

TEST(MooncakeKVCacheTransferDefaultTest,
     Glm5NextTransfersMainAndDraftPagesAndRequestState) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      0,
      0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      "glm5_next",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs args;
  args.model_type("glm5_next")
      .n_layers(2)
      .n_heads(4)
      .enable_mla(true)
      .index_kpool_compress(true)
      .linear_num_key_heads(4)
      .linear_num_value_heads(4)
      .linear_key_head_dim(2)
      .linear_value_head_dim(2);
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : {4, 3, 12}) {
    dimensions.conv_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : {12, 2, 2, 2}) {
    dimensions.ssm_cache_shape.emplace_back(dim);
  }
  const KVCacheShape shape = KVCacheShape(std::move(dimensions));
  std::vector<KVCache> main_caches;
  std::vector<KVCache> draft_caches;
  const int64_t index_pages = indexer_pages_per_block();
  for (std::vector<KVCache>* caches : {&main_caches, &draft_caches}) {
    IndexedKVCacheTensors indexed;
    indexed.kv_cache_tensors.key_cache = torch::zeros({4, 16, 1, 8});
    indexed.index_cache = torch::zeros({4 * index_pages, 1, 4, 4});
    indexed.kpool_tail = torch::zeros({4, 2, 8, 4});
    caches->emplace_back(indexed);
  }
  main_caches.emplace_back(LinearAttentionKVCacheTensors{
      torch::zeros({4, 3, 12}), torch::zeros({12, 2, 2, 2})});
  const ParallelArgs parallel = make_args(1, 2, 1);
  transfer.configure_cache_layout(parallel, args, 16, false);
  transfer.register_kv_cache(main_caches, shape, torch::kFloat32);
  transfer.configure_cache_layout(parallel, args, 16, true);
  transfer.register_kv_cache_spec(draft_caches, shape, torch::kFloat32);

  const WorkerCacheLayoutManifest published = published_layout();
  const auto& tensors = published.tensors;
  ASSERT_EQ(tensors.size(), 8U);
  ASSERT_EQ(engine_observer->registered_block_bytes.size(), 2U);
  const uint64_t index_block_bytes = 64U * static_cast<uint64_t>(index_pages);
  EXPECT_EQ(engine_observer->registered_block_bytes[0],
            (std::vector<uint64_t>{512, index_block_bytes, 256, 144, 96}));
  EXPECT_EQ(engine_observer->registered_block_bytes[1],
            (std::vector<uint64_t>{512, index_block_bytes, 256}));
  for (const CacheTensorManifest& tensor : tensors) {
    const bool recurrent =
        tensor.role == static_cast<int32_t>(KVCacheTensorRole::CONV) ||
        tensor.role == static_cast<int32_t>(KVCacheTensorRole::SSM);
    const bool sequence_scoped =
        recurrent ||
        tensor.role == static_cast<int32_t>(KVCacheTensorRole::KPOOL_TAIL);
    EXPECT_EQ(tensor.resource_count, 4U);
    EXPECT_EQ(
        tensor.group_id,
        cache_group_id(sequence_scoped ? BlockType::LINEAR : BlockType::KV));
    EXPECT_EQ(tensor.shard.resource_scope,
              sequence_scoped ? CacheResourceScope::SEQUENCE
                              : CacheResourceScope::BLOCK);
    ASSERT_FALSE(tensor.shard.spans.empty());
    for (const LogicalSpan& span : tensor.shard.spans) {
      EXPECT_EQ(span.owner_tp_rank, recurrent ? 1 : 0);
    }
    if (tensor.role == static_cast<int32_t>(KVCacheTensorRole::SSM)) {
      EXPECT_EQ(tensor.physical_rows_per_resource, 3U);
      EXPECT_EQ(tensor.shard.spans[0].repeat_count, 3U);
    }
    EXPECT_EQ(tensor.cache_namespace,
              tensor.mooncake_buffer_id < 5 ? CacheNamespace::MAIN
                                            : CacheNamespace::SPEC_DRAFT);
  }

  KVTransferMapping pages;
  pages.group_id = cache_group_id(BlockType::KV);
  pages.local_ids = {3, 1};
  pages.remote_ids = {0, 2};
  KVTransferMapping state;
  state.group_id = cache_group_id(BlockType::LINEAR);
  state.local_ids = {2};
  state.remote_ids = {1};
  ASSERT_TRUE(transfer.pull_kv_blocks(1, "prefill", {pages, state}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const auto& call = engine_observer->move_calls[0];
  EXPECT_EQ(call.opcode, MooncakeTransferEngine::MoveOpcode::READ);
  ASSERT_EQ(call.mappings.size(), tensors.size());
  for (size_t index = 0; index < tensors.size(); ++index) {
    const KVTransferMapping& expected =
        tensors[index].group_id == state.group_id ? state : pages;
    EXPECT_EQ(call.mappings[index].buf_id, tensors[index].mooncake_buffer_id);
    EXPECT_EQ(call.mappings[index].local_ids, expected.local_ids);
    EXPECT_EQ(call.mappings[index].remote_ids, expected.remote_ids);
  }
  // Pages alone cannot restore either the KDA state or the KPool tail.
  EXPECT_FALSE(transfer.pull_kv_blocks(1, "prefill", {pages}));
  EXPECT_EQ(engine_observer->move_calls.size(), 1U);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     RegistersTp1SpecDraftBesideTp2MainCache) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0));
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(Platform::type_torch(), /*device_index=*/0),
      /*model_type=*/"qwen3_5",
      std::move(engine));
  transfer.initialize(/*device_id=*/0);
  ModelArgs model_args;
  model_args.model_type("qwen3_5")
      .n_layers(1)
      .n_heads(4)
      .n_kv_heads(4)
      .head_dim(1);
  KVCacheCapacity cache_capacity;
  cache_capacity.n_blocks(4).block_size(3);

  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/2,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/3,
                                  /*is_spec_draft=*/false);
  const KVCacheShape main_shape(cache_capacity, model_args, /*world_size=*/2);
  std::vector<KVCache> main_caches;
  main_caches.emplace_back(
      KVCacheTensors{torch::zeros(main_shape.key_cache_shape()),
                     torch::zeros(main_shape.value_cache_shape())});
  transfer.register_kv_cache(main_caches, main_shape, torch::kFloat32);

  transfer.configure_cache_layout(make_args(/*rank=*/0,
                                            /*world_size=*/1,
                                            /*dp_size=*/1),
                                  model_args,
                                  /*block_token_capacity=*/3,
                                  /*is_spec_draft=*/true);
  const KVCacheShape draft_shape(cache_capacity, model_args, /*world_size=*/1);
  std::vector<KVCache> draft_caches;
  draft_caches.emplace_back(
      KVCacheTensors{torch::zeros(draft_shape.key_cache_shape()),
                     torch::zeros(draft_shape.value_cache_shape())});
  transfer.register_kv_cache_spec(draft_caches, draft_shape, torch::kFloat32);

  const WorkerCacheLayoutManifest published = published_layout();
  EXPECT_EQ(published.coordinates.tp_size, 2);
  ASSERT_EQ(published.tensors.size(), 4U);
  const CacheTensorManifest& spec_key = published.tensors[2];
  EXPECT_EQ(spec_key.cache_namespace, CacheNamespace::SPEC_DRAFT);
  ASSERT_EQ(spec_key.shard.spans.size(), 4U);
  EXPECT_TRUE(std::all_of(
      spec_key.shard.spans.begin(),
      spec_key.shard.spans.end(),
      [](const LogicalSpan& span) { return span.owner_tp_rank == 0; }));
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PullUsesCanonicalSwaAndHistoryMappings) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"deepseek_v4",
                                          std::move(engine));
  DeepSeekV4KVCacheTensors tensors;
  tensors.key_cache = torch::zeros({4, 2});
  tensors.swa_cache = torch::zeros({4, 3});
  std::vector<KVCache> caches;
  caches.emplace_back(tensors);
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  KVTransferMapping swa_mapping;
  swa_mapping.group_id = cache_group_id(BlockType::SWA);
  swa_mapping.local_ids = {1};
  swa_mapping.remote_ids = {11};
  KVTransferMapping c4_mapping;
  c4_mapping.group_id = cache_group_id(BlockType::KV);
  c4_mapping.local_ids = {2};
  c4_mapping.remote_ids = {12};

  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, "remote", {c4_mapping, swa_mapping}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const std::vector<MooncakeTransferEngine::BufferTransferMapping>& mappings =
      engine_observer->move_calls[0].mappings;
  ASSERT_EQ(mappings.size(), 2U);
  EXPECT_EQ(mappings[0].buf_id, 0);
  EXPECT_EQ(mappings[0].local_ids, swa_mapping.local_ids);
  EXPECT_EQ(mappings[1].buf_id, 1);
  EXPECT_EQ(mappings[1].remote_ids, c4_mapping.remote_ids);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     CanonicalHistoryMappingCoversHeterogeneousLayersAndDraft) {
  for (const std::vector<int64_t>& physical_rows :
       {std::vector<int64_t>{256, 8, 256}, std::vector<int64_t>{64, 128, 64}}) {
    SCOPED_TRACE(physical_rows.front());
    auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
        0, torch::Device(torch::kCPU));
    RecordingMooncakeTransferEngine* engine_observer = engine.get();
    MooncakeKVCacheTransferDefault transfer(
        0, 0, torch::Device(torch::kCPU), "test", std::move(engine));
    std::vector<KVCache> caches;
    caches.reserve(physical_rows.size());
    for (const int64_t rows : physical_rows) {
      DeepSeekV4KVCacheTensors tensors;
      tensors.swa_cache = torch::zeros({4, 3});
      tensors.key_cache = torch::zeros({4, rows});
      tensors.index_cache = torch::zeros({4, rows / 2});
      caches.emplace_back(std::move(tensors));
    }
    transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
    KVTransferMapping swa;
    swa.group_id = cache_group_id(BlockType::SWA);
    swa.local_ids = {1};
    swa.remote_ids = {2};
    KVTransferMapping history;
    history.group_id = cache_group_id(BlockType::KV);
    history.local_ids = {2, 3};
    history.remote_ids = {0, 1};
    history.remote_shared_num = 1;
    ASSERT_TRUE(transfer.pull_kv_blocks(1, "remote", {swa, history}));
    ASSERT_EQ(engine_observer->move_calls.size(), 1U);
    const auto& buffers = engine_observer->move_calls[0].mappings;
    ASSERT_EQ(buffers.size(), physical_rows.size() * 3);
    for (size_t index = 0; index < buffers.size(); ++index) {
      const KVTransferMapping& expected = index % 3 == 0 ? swa : history;
      EXPECT_EQ(buffers[index].buf_id, static_cast<int64_t>(index));
      EXPECT_EQ(buffers[index].local_ids, expected.local_ids);
      EXPECT_EQ(buffers[index].remote_ids, expected.remote_ids);
    }
    KVTransferMapping empty_history;
    empty_history.group_id = history.group_id;
    ASSERT_TRUE(transfer.pull_kv_blocks(1, "remote", {swa, empty_history}));
    ASSERT_EQ(engine_observer->move_calls.size(), 2U);
    EXPECT_EQ(engine_observer->move_calls[1].mappings.size(),
              physical_rows.size());
    EXPECT_FALSE(transfer.pull_kv_blocks(1, "remote", {swa, history, history}));
    EXPECT_FALSE(transfer.pull_kv_blocks(1, "remote", {swa, swa, history}));
    EXPECT_EQ(engine_observer->move_calls.size(), 2U);
    std::vector<KVCache> draft_caches;
    draft_caches.emplace_back(
        KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
    transfer.register_kv_cache_spec(
        draft_caches, KVCacheShape(), torch::kFloat32);
    ASSERT_TRUE(transfer.pull_kv_blocks(1, "remote", {swa, history}));
    ASSERT_EQ(engine_observer->move_calls.size(), 3U);
    EXPECT_EQ(engine_observer->move_calls[2].mappings.size(),
              physical_rows.size() * 3 + 2);
  }
}

TEST(MooncakeKVCacheTransferDefaultTest,
     HistoryMappingCannotReplaceRequiredWindow) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(
      0, 0, torch::Device(torch::kCPU), "test", std::move(engine));
  DeepSeekV4KVCacheTensors tensors;
  tensors.swa_cache = torch::zeros({4, 2});
  std::vector<KVCache> caches;
  caches.emplace_back(std::move(tensors));
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  EXPECT_FALSE(transfer.pull_kv_blocks(1, "remote", {mapping}));
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PullCoversMainAndSpecLayoutsInOneRead) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> main_caches;
  main_caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  std::vector<KVCache> spec_caches;
  spec_caches.emplace_back(LinearAttentionKVCacheTensors{torch::zeros({1, 3}),
                                                         torch::zeros({1, 5})});
  transfer.register_kv_cache(main_caches, KVCacheShape(), torch::kFloat32);
  transfer.register_kv_cache_spec(spec_caches, KVCacheShape(), torch::kFloat32);

  KVTransferMapping kv_mapping;
  kv_mapping.group_id = cache_group_id(BlockType::KV);
  kv_mapping.local_ids = {1};
  kv_mapping.remote_ids = {11};
  KVTransferMapping linear_mapping;
  linear_mapping.group_id = cache_group_id(BlockType::LINEAR);
  linear_mapping.local_ids = {0};
  linear_mapping.remote_ids = {7};

  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, "remote", {kv_mapping, linear_mapping}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const std::vector<MooncakeTransferEngine::BufferTransferMapping>& mappings =
      engine_observer->move_calls[0].mappings;
  ASSERT_EQ(mappings.size(), 4U);
  EXPECT_EQ(mappings[0].buf_id, 0);
  EXPECT_EQ(mappings[1].buf_id, 1);
  EXPECT_EQ(mappings[2].buf_id, 2);
  EXPECT_EQ(mappings[3].buf_id, 3);
}

TEST(MooncakeKVCacheTransferDefaultTest, PullRejectsInvalidMappings) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  KVTransferMapping mismatched;
  mismatched.group_id = cache_group_id(BlockType::KV);
  mismatched.local_ids = {1, 2};
  mismatched.remote_ids = {11};
  const bool previous = FLAGS_logtostderr;
  SCOPE_GUARD([&] { FLAGS_logtostderr = previous; });
  FLAGS_logtostderr = true;
  testing::internal::CaptureStderr();
  EXPECT_FALSE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, "remote addr", {mismatched}, "rpc, 1"));
  const std::string logs = testing::internal::GetCapturedStderr();
  EXPECT_NE(logs.find(R"(peer=remote\040addr rpc_attempt_id=rpc\054\0401 )"),
            std::string::npos);

  KVTransferMapping duplicate;
  duplicate.group_id = cache_group_id(BlockType::KV);
  duplicate.local_ids = {1};
  duplicate.remote_ids = {11};
  EXPECT_FALSE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, "remote", {duplicate, duplicate}));

  KVTransferMapping wrong_group;
  wrong_group.group_id = cache_group_id(BlockType::LINEAR);
  wrong_group.local_ids = {0};
  wrong_group.remote_ids = {7};
  EXPECT_FALSE(
      transfer.pull_kv_blocks(/*src_cluster_id=*/1, "remote", {wrong_group}));
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

// Exercise registration and the public async PUSH validation path without a
// device or peer. The destination DP rank is outside the destination instance,
// so merge_kv_blocks drops it only AFTER both mapping validation sites. A
// successful validation therefore returns no tasks, while a rejected mapping
// returns the request's failure. This does not test network delivery.
class DraftKvPushMappingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
        /*listen_port=*/0, torch::Device(torch::kCPU));
    transfer_ = std::make_unique<MooncakeKVCacheTransferDefault>(
        /*device_id=*/0,
        /*listen_port=*/0,
        torch::Device(torch::kCPU),
        /*model_type=*/"deepseek_v41",
        std::move(engine));
    main_caches_.reserve(1);
    DeepSeekV4KVCacheTensors main_tensors;
    main_tensors.swa_cache = torch::zeros({8, 3});
    main_tensors.key_cache = torch::zeros({8, 2});
    main_caches_.emplace_back(main_tensors);
    transfer_->register_kv_cache(main_caches_, KVCacheShape(), torch::kFloat32);

    info_ = make_info(/*dst_dp_size=*/1,
                      /*dst_tp_size=*/1,
                      /*dst_dp_rank=*/1);
    info_.remote_instance_info.kv_split_size = 1;
    info_.mappings[0].group_id = cache_group_id(BlockType::SWA);
    info_.mappings[0].local_ids = {1};
    info_.mappings[0].remote_ids = {2};
    info_.mappings[0].remote_shared_num = 1;
    KVTransferMapping compressed;
    compressed.group_id = cache_group_id(BlockType::KV);
    compressed.local_ids = {3};
    compressed.remote_ids = {4, 5, 6, 7};
    info_.mappings.emplace_back(std::move(compressed));
  }

  void register_draft(bool with_compressed_layer) {
    draft_caches_.reserve(with_compressed_layer ? 3 : 1);
    DeepSeekV4KVCacheTensors draft_tensors;
    draft_tensors.swa_cache = torch::zeros({8, 3});
    draft_caches_.emplace_back(draft_tensors);
    if (with_compressed_layer) {
      draft_tensors.key_cache = torch::zeros({8, 2});
      draft_caches_.emplace_back(draft_tensors);
      draft_caches_.emplace_back(draft_tensors);
    }
    transfer_->register_kv_cache_spec(
        draft_caches_, KVCacheShape(), torch::kFloat32);
  }

  std::vector<KVTransferTaskResult> push(bool is_spec_draft,
                                         int32_t kv_split_size) {
    ParallelArgs parallel_args = make_args(/*rank=*/0,
                                           /*world_size=*/4,
                                           /*dp_size=*/1);
    parallel_args.kv_split_size(kv_split_size);
    return std::move(
               transfer_->push_kv_blocks_async({info_},
                                               parallel_args,
                                               /*layer_synchronizer=*/nullptr,
                                               is_spec_draft))
        .get();
  }

  void expect_draft_failure() {
    const auto results = push(/*is_spec_draft=*/true, /*kv_split_size=*/1);
    ASSERT_EQ(results.size(), 1U);
    EXPECT_EQ(results[0].error_code, KVTransferErrorCode::FAILED);
    EXPECT_EQ(results[0].request_ids,
              (std::vector<std::string>{info_.request_id}));
  }

  std::unique_ptr<MooncakeKVCacheTransferDefault> transfer_;
  std::vector<KVCache> main_caches_;
  std::vector<KVCache> draft_caches_;
  TransferKVInfo info_;
};

TEST_F(DraftKvPushMappingTest, UnsplitDraftIgnoresTargetOnlyHistory) {
  register_draft(/*with_compressed_layer=*/false);
  info_.mappings[1].group_id = cache_group_id(BlockType::KV);
  EXPECT_TRUE(push(/*is_spec_draft=*/true, /*kv_split_size=*/1).empty());
  // Preparing the asynchronous draft view must not mutate target metadata.
  ASSERT_EQ(info_.mappings.size(), 2U);
  EXPECT_EQ(info_.mappings[0].remote_shared_num, 1U);
  EXPECT_EQ(info_.mappings[1].local_ids, (std::vector<uint64_t>{3}));
  EXPECT_EQ(info_.mappings[1].remote_ids, (std::vector<uint64_t>{4, 5, 6, 7}));
  EXPECT_TRUE(push(/*is_spec_draft=*/false, /*kv_split_size=*/4).empty());
  // MAIN still validates its history resource instead of filtering it away.
  EXPECT_FALSE(push(/*is_spec_draft=*/false, /*kv_split_size=*/1).empty());
}

TEST_F(DraftKvPushMappingTest, DraftPushDoesNotReleaseTargetPrefillSlots) {
  int32_t completion_calls = 0;
  transfer_->set_push_completion_callback(
      [&completion_calls](std::optional<int64_t> /*layer*/, bool /*safe*/) {
        ++completion_calls;
      });
  register_draft(/*with_compressed_layer=*/false);

  EXPECT_TRUE(push(/*is_spec_draft=*/true, /*kv_split_size=*/1).empty());
  // The future is published before the completion guard exits. Join the PUSH
  // worker before observing the callback count.
  transfer_.reset();
  EXPECT_EQ(completion_calls, 0);
}

TEST_F(DraftKvPushMappingTest, RejectsUnregisteredDraft) {
  info_.mappings.pop_back();
  expect_draft_failure();
}

TEST_F(DraftKvPushMappingTest, RejectsMissingRequiredDraftGroup) {
  register_draft(/*with_compressed_layer=*/false);
  info_.mappings.erase(info_.mappings.begin());
  expect_draft_failure();
}

TEST_F(DraftKvPushMappingTest, RejectsMismatchedRequiredDraftGroup) {
  register_draft(/*with_compressed_layer=*/false);
  info_.mappings[0].remote_ids.emplace_back(3);
  expect_draft_failure();
}

TEST_F(DraftKvPushMappingTest, RejectsDuplicateRequiredDraftGroup) {
  register_draft(/*with_compressed_layer=*/false);
  info_.mappings.emplace_back(info_.mappings[0]);
  expect_draft_failure();
}

TEST_F(DraftKvPushMappingTest, KeepsHistoryRegisteredByLaterLayers) {
  register_draft(/*with_compressed_layer=*/true);
  info_.mappings[1].group_id = cache_group_id(BlockType::KV);
  // History actually owned by the draft cannot be discarded to
  // make a width-one transfer appear valid. A sharded MTP-style draft keeps
  // the original width-four mapping and must still pass.
  expect_draft_failure();
  EXPECT_TRUE(push(/*is_spec_draft=*/true, /*kv_split_size=*/4).empty());
  EXPECT_EQ(info_.mappings[1].group_id, cache_group_id(BlockType::KV));
  info_.mappings.pop_back();
  expect_draft_failure();
}

#if defined(USE_NPU)
TEST(MooncakeKVCacheTransferDefaultTest,
     PushRejectsDuplicateMappingsBeforeMerge) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.mappings.emplace_back(info.mappings[0]);
  const ParallelArgs parallel_args = make_args(/*rank=*/0,
                                               /*world_size=*/1,
                                               /*dp_size=*/1);
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer;
  std::promise<bool> completion;
  transfer.set_push_completion_callback(
      [&completion](std::optional<int64_t> layer, bool success) {
        EXPECT_FALSE(layer.has_value());
        completion.set_value(success);
      });

  std::vector<TransferKVInfo> infos(9, info);
  for (size_t i = 0; i < infos.size(); ++i) {
    infos[i].request_id = "req," + std::to_string(i);
    infos[i].reservation_id = "res " + std::to_string(i);
  }
  testing::internal::CaptureStderr();
  auto future = transfer.push_kv_blocks_async(
      infos, parallel_args, synchronizer, /*is_spec_draft=*/false);
  const auto failures = std::move(future).get();
  EXPECT_TRUE(completion.get_future().get());
  const std::string logs = testing::internal::GetCapturedStderr();
  ASSERT_EQ(failures.size(), 1U);
  EXPECT_EQ(failures.front().request_ids.size(), infos.size());
  const std::string event = "event=pd_kv_transfer mode=PUSH result=failed";
  const size_t first = logs.find(event);
  ASSERT_NE(first, std::string::npos);
  const size_t second = logs.find(event, first + event.size());
  ASSERT_NE(second, std::string::npos);
  EXPECT_EQ(logs.find(event, second + event.size()), std::string::npos);
  EXPECT_NE(
      logs.substr(first, second - first)
          .find(
              R"(entry_count=8 total_entries=9 request_ids=req\0540,req\0541)"),
      std::string::npos);
  EXPECT_NE(
      logs.substr(second).find(
          R"(entry_count=1 total_entries=9 request_ids=req\0548 reservation_ids=res\0408)"),
      std::string::npos);
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     KvSplitFilterAcceptsCompleteAndPartialFinalCoverage) {
  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.mappings[0].remote_ids = {21, 22, 23};

  std::vector<TransferKVInfo> rank_zero_infos = filter_kv_split_infos(
      /*kv_split_rank=*/0, /*kv_split_size=*/2, {info});
  ASSERT_EQ(rank_zero_infos.size(), 1U);
  ASSERT_EQ(rank_zero_infos[0].mappings.size(), 1U);
  EXPECT_EQ(rank_zero_infos[0].mappings[0].local_ids,
            (std::vector<uint64_t>{11, 12}));
  EXPECT_EQ(rank_zero_infos[0].mappings[0].remote_ids,
            (std::vector<uint64_t>{21, 23}));

  std::vector<TransferKVInfo> rank_one_infos = filter_kv_split_infos(
      /*kv_split_rank=*/1, /*kv_split_size=*/2, {info});
  ASSERT_EQ(rank_one_infos.size(), 1U);
  ASSERT_EQ(rank_one_infos[0].mappings.size(), 1U);
  EXPECT_EQ(rank_one_infos[0].mappings[0].local_ids,
            (std::vector<uint64_t>{11}));
  EXPECT_EQ(rank_one_infos[0].mappings[0].remote_ids,
            (std::vector<uint64_t>{22}));
}

TEST(MooncakeKVCacheTransferDefaultTest,
     KvSplitFilterRemapsHistoryAndKeepsStateSlots) {
  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.mappings[0].group_id = cache_group_id(BlockType::KV);
  info.mappings[0].remote_ids = {21, 22, 23, 24};
  KVTransferMapping linear_mapping;
  linear_mapping.group_id = cache_group_id(BlockType::LINEAR);
  linear_mapping.local_ids = {31};
  linear_mapping.remote_ids = {41};
  info.mappings.emplace_back(std::move(linear_mapping));

  std::vector<TransferKVInfo> rank_one_infos = filter_kv_split_infos(
      /*kv_split_rank=*/1, /*kv_split_size=*/2, {info});

  ASSERT_EQ(rank_one_infos.size(), 1U);
  ASSERT_EQ(rank_one_infos[0].mappings.size(), 2U);
  EXPECT_EQ(rank_one_infos[0].mappings[0].local_ids,
            (std::vector<uint64_t>{11, 12}));
  EXPECT_EQ(rank_one_infos[0].mappings[0].remote_ids,
            (std::vector<uint64_t>{22, 24}));
  EXPECT_EQ(rank_one_infos[0].mappings[1].local_ids,
            (std::vector<uint64_t>{31}));
  EXPECT_EQ(rank_one_infos[0].mappings[1].remote_ids,
            (std::vector<uint64_t>{41}));
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PushRejectsIncompleteKvSplitCoverageBeforeFilter) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  // Two source blocks but only one destination block: every source block that
  // holds tokens must own at least one destination block, so this is short by
  // construction. (A destination list of exactly two blocks is legitimate: the
  // last source block of a prompt is usually partial, which is why the lower
  // bound is local_count rather than max - split + 1.)
  info.mappings[0].remote_ids = {21};
  ParallelArgs parallel_args = make_args(/*rank=*/0,
                                         /*world_size=*/2,
                                         /*dp_size=*/1);
  parallel_args.kv_split_size(2);
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer;

  folly::SemiFuture<std::vector<KVTransferTaskResult>> future =
      transfer.push_kv_blocks_async(
          {info}, parallel_args, synchronizer, /*is_spec_draft=*/false);
  EXPECT_FALSE(std::move(future).get().empty());
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PushRejectsExcessKvSplitCoverageBeforeFilter) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.mappings[0].remote_ids = {21, 22, 23, 24, 25};
  ParallelArgs parallel_args = make_args(/*rank=*/0,
                                         /*world_size=*/2,
                                         /*dp_size=*/1);
  parallel_args.kv_split_size(2);
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer;

  folly::SemiFuture<std::vector<KVTransferTaskResult>> future =
      transfer.push_kv_blocks_async(
          {info}, parallel_args, synchronizer, /*is_spec_draft=*/false);
  EXPECT_FALSE(std::move(future).get().empty());
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

// The push path validates twice: once BEFORE the KV-split filter with the
// source's real declared width, and once AFTER it with the literal 1, which
// means "each rank's mapping is 1:1 now" and says nothing about a declared
// width. A destination that declares the same width as the source must survive
// BOTH sites. Reading the post-filter literal as a declared width refused every
// push to a destination that declares kv_split_size > 1 -- i.e. exactly the
// equal-width topologies this path exists for.
//
// The measurement below drives the real call path, not the classifier: the
// argument wiring is what broke, and no unit test on plan_kv_split_widths()
// can see a caller passing the wrong argument.
//
// The destination DP rank is deliberately one this source worker is not linked
// to, so merge_kv_blocks() drops the request and the future reports the
// validation outcome alone (no transfer is attempted, nothing needs a peer):
// an empty task-result vector means "nothing failed".
TEST(MooncakeKVCacheTransferDefaultTest,
     EqualDeclaredKvSplitWidthsSurviveBothPushValidationSites) {
  // The push-side width defense reads the source's declared write mode from
  // the process environment; an exported XLLM_CP_INDEX_WRITE_MODE=sharded
  // would flip this equal-width pair to UNRECONCILABLE and fail the
  // expectation, so pin the ambient environment off for this scope. The
  // shared ScopedEnvironmentVariable guard restores the caller's value on
  // scope exit -- including when a fatal ASSERT below returns early or the
  // async future throws, where the old manual setenv epilogue never ran.
  xllm::tests::ScopedEnvironmentVariable write_mode_guard(
      "XLLM_CP_INDEX_WRITE_MODE");
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  // Destination: dp=2 tp=2, dp_rank 5 not linked to this worker (linked ranks
  // are {0, 1} for this source shape).
  TransferKVInfo info = make_info(/*dst_dp_size=*/2,
                                  /*dst_tp_size=*/2,
                                  /*dst_dp_rank=*/5);
  info.rank_local_mapping = true;
  // Both registration records declare width 2, so the decision is rank-local.
  info.remote_instance_info.kv_split_size = 2;
  ParallelArgs parallel_args = make_args(/*rank=*/0,
                                         /*world_size=*/2,
                                         /*dp_size=*/1);
  parallel_args.kv_split_size(2);
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer;

  folly::SemiFuture<std::vector<KVTransferTaskResult>> future =
      transfer.push_kv_blocks_async(
          {info}, parallel_args, synchronizer, /*is_spec_draft=*/false);
  EXPECT_TRUE(std::move(future).get().empty())
      << "an equal-width pair must pass both push validation sites";
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

// The push-side backstop for the settled heterogeneous pair: a mapping that
// claims rank-local (1:1) while the destination declared kv_split_size = 1 and
// the source declares 2 is exactly the mis-addressing the width gate exists to
// prevent -- both owners would write the same destination blocks. The width
// plan must refuse it before any bytes are mapped, with a failed task result
// naming the request, so a regression of the scheduler gate fails loudly
// instead of corrupting the transfer.
TEST(MooncakeKVCacheTransferDefaultTest,
     PushRefusesRankLocalClaimAgainstDeclaredWidth) {
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  // What the pre-fix width-blind gate derived for the settled pair: the
  // response's group types are rank-preserving and the source is split, so
  // rank_local_mapping = true even though the destination declares 1.
  TransferKVInfo info = make_info(/*dst_dp_size=*/1,
                                  /*dst_tp_size=*/1,
                                  /*dst_dp_rank=*/0);
  info.rank_local_mapping = true;
  info.remote_instance_info.kv_split_size = 1;
  ParallelArgs parallel_args = make_args(/*rank=*/0,
                                         /*world_size=*/2,
                                         /*dp_size=*/1);
  parallel_args.kv_split_size(2);
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer;

  folly::SemiFuture<std::vector<KVTransferTaskResult>> future =
      transfer.push_kv_blocks_async(
          {info}, parallel_args, synchronizer, /*is_spec_draft=*/false);
  const std::vector<KVTransferTaskResult> results = std::move(future).get();
  ASSERT_EQ(results.size(), 1U);
  EXPECT_EQ(results[0].error_code, KVTransferErrorCode::FAILED);
  EXPECT_EQ(results[0].request_ids, (std::vector<std::string>{"req"}));
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

TEST(MooncakeKVCacheTransferDefaultTest,
     DISABLED_NpuLinearIndexerScaleRoundTripPeerProcess) {
  const char* command_fd_env = std::getenv(kPeerCommandFdEnv);
  const char* status_fd_env = std::getenv(kPeerStatusFdEnv);
  const char* listen_port_env = std::getenv(kPeerListenPortEnv);
  const char* device_index_env = std::getenv(kPeerDeviceIndexEnv);
  ASSERT_NE(command_fd_env, nullptr);
  ASSERT_NE(status_fd_env, nullptr);
  ASSERT_NE(listen_port_env, nullptr);
  ASSERT_NE(device_index_env, nullptr);

  const int command_fd = std::atoi(command_fd_env);
  const int status_fd = std::atoi(status_fd_env);
  const int listen_port = std::atoi(listen_port_env);
  const int device_index = std::atoi(device_index_env);
  ASSERT_GE(command_fd, 0);
  ASSERT_GE(status_fd, 0);
  ASSERT_GT(listen_port, 0);
  ASSERT_LE(listen_port, UINT16_MAX);
  ASSERT_GE(device_index, 0);
  EXPECT_EQ(run_npu_round_trip_peer(command_fd,
                                    status_fd,
                                    static_cast<uint16_t>(listen_port),
                                    device_index),
            0);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     NpuLinearIndexerScalePushAndPullRoundTrip) {
  // HCCL_NPU_SOCKET_PORT_RANGE is not honoured on every CANN path, so this
  // two-process group can lose the default NPU socket port 16666 to a
  // parallel ctest neighbour. Keep the case for manual runs on an idle host;
  // enable it explicitly instead of failing every MR pipeline.
  if (std::getenv("XLLM_RUN_MOONCAKE_NPU_ROUND_TRIP") == nullptr) {
    GTEST_SKIP() << "Set XLLM_RUN_MOONCAKE_NPU_ROUND_TRIP=1 to run; the "
                    "default NPU socket port is not isolated on all CANN "
                    "paths.";
  }
  ScopedIntraHostNpuTransferEnv env;
  ASSERT_TRUE(env.ok());

  if (std::getenv(kControllerProcessEnv) == nullptr) {
    xllm::tests::ScopedEnvironmentVariable controller_process(
        kControllerProcessEnv);
    ASSERT_TRUE(controller_process.set("1"));

    const pid_t controller_pid = fork();
    ASSERT_GE(controller_pid, 0);
    if (controller_pid == 0) {
      execl("/proc/self/exe",
            "mooncake_transfer_engine_test",
            "--gtest_filter=MooncakeKVCacheTransferDefaultTest."
            "NpuLinearIndexerScalePushAndPullRoundTrip",
            "--gtest_color=no",
            static_cast<char*>(nullptr));
      _exit(127);
    }

    ChildProcessGuard controller_guard(controller_pid);
    int controller_status = 0;
    pid_t waited_pid = -1;
    do {
      waited_pid = waitpid(controller_pid, &controller_status, 0);
    } while (waited_pid < 0 && errno == EINTR);
    if (waited_pid == controller_pid) {
      controller_guard.release();
    }
    ASSERT_EQ(waited_pid, controller_pid);
    ASSERT_TRUE(WIFEXITED(controller_status));
    EXPECT_EQ(WEXITSTATUS(controller_status), 0);
    return;
  }

  const int32_t device_count = Platform::device_count();
  if (device_count < 2) {
    GTEST_SKIP() << "Two NPU devices are required for Mooncake memory "
                    "transfer.";
  }
  int32_t local_device_index = 0;
  int32_t remote_device_index = device_count > 4 ? 4 : 1;
  if (const char* value = std::getenv(kLocalDeviceIndexEnv); value != nullptr) {
    local_device_index = std::atoi(value);
  }
  if (const char* value = std::getenv(kRemoteDeviceIndexEnv);
      value != nullptr) {
    remote_device_index = std::atoi(value);
  }
  ASSERT_GE(local_device_index, 0);
  ASSERT_GE(remote_device_index, 0);
  ASSERT_NE(local_device_index, remote_device_index);

  xllm::tests::ScopedPortRange local_rpc_ports;
  xllm::tests::ScopedPortRange remote_rpc_ports;
  const int32_t local_listen_port = local_rpc_ports.base_port();
  const int32_t remote_listen_port = remote_rpc_ports.base_port();
  // HCCL derives several listener ports from each process's base port.
  xllm::tests::ScopedPortRange local_hccl_ports(/*count=*/64);
  xllm::tests::ScopedPortRange remote_hccl_ports(/*count=*/64);
  ASSERT_GT(local_listen_port, 0);
  ASSERT_GT(remote_listen_port, 0);

  int parent_to_child[2];
  int child_to_parent[2];
  ASSERT_EQ(pipe(parent_to_child), 0);
  ASSERT_EQ(pipe(child_to_parent), 0);
  ScopedSigpipeIgnore sigpipe_guard;
  xllm::tests::ScopedEnvironmentVariable hccl_base_port("HCCL_IF_BASE_PORT");
  ASSERT_TRUE(hccl_base_port.set(
      std::to_string(remote_hccl_ports.base_port()).c_str()));
  // HCCL reads this variable while the process initializes its runtime, so
  // the controller keeps the block reserved before aclInit. The peer re-execs
  // with its own environment, so give it the adjacent block and restore the
  // controller's block before it creates its device.
  xllm::tests::ScopedEnvironmentVariable hccl_npu_socket_port_range(
      "HCCL_NPU_SOCKET_PORT_RANGE");
  int32_t controller_hccl_npu_base = 0;
  int32_t controller_hccl_npu_count = 0;
  ASSERT_TRUE(read_hccl_npu_socket_range(&controller_hccl_npu_base,
                                         &controller_hccl_npu_count))
      << "HCCL_NPU_SOCKET_PORT_RANGE was not reserved for this process";
  ASSERT_LE(controller_hccl_npu_base + 2 * controller_hccl_npu_count - 1,
            UINT16_MAX);
  const std::string controller_hccl_npu_port_range =
      make_hccl_npu_socket_port_range(controller_hccl_npu_base,
                                      controller_hccl_npu_count);
  const std::string remote_hccl_npu_port_range =
      make_hccl_npu_socket_port_range(
          controller_hccl_npu_base + controller_hccl_npu_count,
          controller_hccl_npu_count);
  ASSERT_TRUE(
      hccl_npu_socket_port_range.set(remote_hccl_npu_port_range.c_str()));

  ASSERT_EQ(setenv(kPeerCommandFdEnv,
                   std::to_string(parent_to_child[0]).c_str(),
                   /*overwrite=*/1),
            0);
  ASSERT_EQ(setenv(kPeerStatusFdEnv,
                   std::to_string(child_to_parent[1]).c_str(),
                   /*overwrite=*/1),
            0);
  ASSERT_EQ(setenv(kPeerListenPortEnv,
                   std::to_string(remote_listen_port).c_str(),
                   /*overwrite=*/1),
            0);
  ASSERT_EQ(setenv(kPeerDeviceIndexEnv,
                   std::to_string(remote_device_index).c_str(),
                   /*overwrite=*/1),
            0);

  remote_rpc_ports.release();
  remote_hccl_ports.release();
  const pid_t child_pid = fork();
  ASSERT_GE(child_pid, 0);
  if (child_pid == 0) {
    close(parent_to_child[1]);
    close(child_to_parent[0]);
    execl("/proc/self/exe",
          "mooncake_transfer_engine_test",
          "--gtest_filter=MooncakeKVCacheTransferDefaultTest."
          "DISABLED_NpuLinearIndexerScaleRoundTripPeerProcess",
          "--gtest_also_run_disabled_tests",
          "--gtest_color=no",
          static_cast<char*>(nullptr));
    _exit(127);
  }

  ASSERT_TRUE(
      hccl_base_port.set(std::to_string(local_hccl_ports.release()).c_str()));
  ASSERT_TRUE(
      hccl_npu_socket_port_range.set(controller_hccl_npu_port_range.c_str()));
  local_rpc_ports.release();

  unsetenv(kPeerCommandFdEnv);
  unsetenv(kPeerStatusFdEnv);
  unsetenv(kPeerListenPortEnv);
  unsetenv(kPeerDeviceIndexEnv);

  close(parent_to_child[0]);
  close(child_to_parent[1]);
  ChildProcessGuard child_guard(child_pid);

  Device local_device(local_device_index);
  local_device.set_device();
  local_device.init_device_context();
  const torch::Device local_torch_device = local_device.unwrap();
  MooncakeKVCacheTransferDefault local_transfer(
      local_device_index,
      static_cast<uint16_t>(local_listen_port),
      local_torch_device,
      /*model_type=*/"test");
  local_transfer.initialize(local_device_index);
  NpuMixedTransferCaches local_caches =
      make_npu_mixed_transfer_caches(local_torch_device);
  local_transfer.configure_cache_layout(make_args(/*rank=*/0,
                                                  /*world_size=*/1,
                                                  /*dp_size=*/1),
                                        make_npu_round_trip_model_args(),
                                        /*block_token_capacity=*/1024,
                                        /*is_spec_draft=*/false);
  local_transfer.register_kv_cache(
      local_caches.caches, make_npu_round_trip_cache_shape(), torch::kBFloat16);

  uint64_t local_cluster_id = 0;
  std::string local_addr;
  local_transfer.get_cache_info(local_cluster_id, local_addr);
  ASSERT_FALSE(local_addr.empty());

  uint64_t remote_cluster_id = 0;
  uint16_t received_remote_port = 0;
  std::string remote_addr;
  ASSERT_TRUE(read_endpoint(child_to_parent[0],
                            &remote_cluster_id,
                            &received_remote_port,
                            &remote_addr));
  ASSERT_EQ(received_remote_port, static_cast<uint16_t>(remote_listen_port));
  ASSERT_FALSE(remote_addr.empty());
  ASSERT_TRUE(write_endpoint(parent_to_child[1],
                             local_cluster_id,
                             static_cast<uint16_t>(local_listen_port),
                             local_addr));
  uint8_t child_success = 0;
  ASSERT_TRUE(
      read_all(child_to_parent[0], &child_success, sizeof(child_success)));
  ASSERT_EQ(child_success, 1);
  ASSERT_TRUE(local_transfer.link_clusters(
      {remote_cluster_id}, {remote_addr}, {received_remote_port}));

  KVTransferMapping linear_mapping;
  linear_mapping.group_id = cache_group_id(BlockType::LINEAR);
  linear_mapping.local_ids = {0};
  linear_mapping.remote_ids = {1};
  KVTransferMapping kv_mapping;
  kv_mapping.group_id = cache_group_id(BlockType::KV);
  kv_mapping.local_ids = {0};
  kv_mapping.remote_ids = {1};

  local_device.set_device();
  fill_mixed_transfer_block(
      &local_caches, /*block_id=*/0, /*pull_pattern=*/false);
  ASSERT_EQ(local_device.synchronize_default_stream(), 0);

  KVCacheTransfer::KVCacheInfo info;
  info.dst_cluster_id = remote_cluster_id;
  info.dst_addr = remote_addr;
  info.mappings = {linear_mapping, kv_mapping};
  std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo> merged_infos;
  merged_infos.emplace(remote_addr, std::move(info));
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer =
      std::make_shared<KVPushSynchronizerImpl>(/*num_layers=*/2);
  ASSERT_TRUE(synchronizer->record_event(/*layer_index=*/0,
                                         /*device_index=*/0));
  ASSERT_TRUE(synchronizer->record_event(/*layer_index=*/1,
                                         /*device_index=*/0));
  ASSERT_TRUE(local_transfer
                  .push_kv_blocks(merged_infos,
                                  synchronizer,
                                  /*is_spec_draft=*/false,
                                  /*kv_split_rank=*/0,
                                  /*kv_split_size=*/1)
                  .empty());

  int32_t command = kValidatePushCommand;
  ASSERT_TRUE(write_all(parent_to_child[1], &command, sizeof(command)));
  child_success = 0;
  ASSERT_TRUE(
      read_all(child_to_parent[0], &child_success, sizeof(child_success)));
  ASSERT_EQ(child_success, 1);

  command = kPreparePullCommand;
  ASSERT_TRUE(write_all(parent_to_child[1], &command, sizeof(command)));
  ASSERT_TRUE(
      read_all(child_to_parent[0], &child_success, sizeof(child_success)));
  ASSERT_EQ(child_success, 1);

  local_device.set_device();
  zero_mixed_transfer_block(&local_caches, /*block_id=*/0);
  ASSERT_EQ(local_device.synchronize_default_stream(), 0);
  ASSERT_TRUE(local_transfer.pull_kv_blocks(
      remote_cluster_id, remote_addr, {linear_mapping, kv_mapping}));
  ASSERT_EQ(local_device.synchronize_default_stream(), 0);
  EXPECT_TRUE(mixed_transfer_block_matches(
      local_caches, /*block_id=*/0, /*pull_pattern=*/true));

  ASSERT_TRUE(local_transfer.unlink_cluster(remote_cluster_id,
                                            remote_addr,
                                            received_remote_port,
                                            /*force_flag=*/true));
  command = kStopChildCommand;
  ASSERT_TRUE(write_all(parent_to_child[1], &command, sizeof(command)));
  close(parent_to_child[1]);
  close(child_to_parent[0]);

  int child_status = 0;
  pid_t waited_pid = -1;
  do {
    waited_pid = waitpid(child_pid, &child_status, 0);
  } while (waited_pid < 0 && errno == EINTR);
  if (waited_pid == child_pid) {
    child_guard.release();
  }
  ASSERT_EQ(waited_pid, child_pid);
  ASSERT_TRUE(WIFEXITED(child_status));
  EXPECT_EQ(WEXITSTATUS(child_status), 0);

  const int32_t exit_status = ::testing::Test::HasFailure() ? 1 : 0;
  _exit(exit_status);
}

TEST(MooncakeKVCacheTransferDefaultTest,
     PushPropagatesSynchronizeLayerFailure) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "NPU device is required for synchronizer failure test.";
  }
  Device device(/*device_id=*/0);
  device.set_device();
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch::Device(torch::kCPU));
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch::Device(torch::kCPU),
                                          /*model_type=*/"test",
                                          std::move(engine));
  std::vector<KVCache> caches;
  caches.emplace_back(
      KVCacheTensors{torch::zeros({4, 2}), torch::zeros({4, 2})});
  transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);

  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {2};
  KVCacheTransfer::KVCacheInfo info;
  info.dst_cluster_id = 1;
  info.dst_addr = "remote";
  info.request_ids = {"id,1", "id 2"};
  info.reservation_ids = {"", "r,2"};
  info.mappings.emplace_back(std::move(mapping));
  std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo> merged_infos;
  merged_infos.emplace("remote", std::move(info));
  std::shared_ptr<KVPushSynchronizerImpl> synchronizer =
      std::make_shared<KVPushSynchronizerImpl>(/*num_layers=*/1);
  synchronizer->abort();

  const bool previous = FLAGS_logtostderr;
  SCOPE_GUARD([&] { FLAGS_logtostderr = previous; });
  FLAGS_logtostderr = true;
  testing::internal::CaptureStderr();
  EXPECT_FALSE(transfer
                   .push_kv_blocks(merged_infos,
                                   synchronizer,
                                   /*is_spec_draft=*/false,
                                   /*kv_split_rank=*/0,
                                   /*kv_split_size=*/1)
                   .empty());
  const std::string logs = testing::internal::GetCapturedStderr();
  EXPECT_NE(logs.find(R"(request_ids=id\0541,id\0402 )"), std::string::npos);
  EXPECT_NE(logs.find(R"(reservation_ids=,r\0542 )"), std::string::npos);
  EXPECT_TRUE(engine_observer->move_calls.empty());
}

TEST(MooncakeKVCacheTransferDefaultTest, PushStopsAfterLayerFailure) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "NPU device is required for the layer synchronizer.";
  }
  ScopedIntraHostNpuTransferEnv env;
  ASSERT_TRUE(env.ok());

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      ([&] {
        Device device(/*device_id=*/0);
        device.set_device();
        MooncakeTransferEngineCore& core =
            MooncakeTransferEngineCore::get_instance();
        ASSERT_TRUE(core.initialize(/*listen_port=*/0, device.unwrap()));
        WorkerCacheLayoutManifest local =
            make_peer_manifest("push-source", "push-source-incarnation", 1);
        for (int64_t layer_id = 1; layer_id < 3; ++layer_id) {
          CacheTensorManifest tensor = local.tensors.front();
          tensor.layer_id = layer_id;
          local.tensors.emplace_back(std::move(tensor));
        }
        ASSERT_TRUE(core.set_local_cache_layout(local).ok());
        WorkerCacheLayoutManifest remote = local;
        remote.addr = core.addr();
        remote.incarnation_id = "push-destination-incarnation";
        ASSERT_TRUE(core.set_cache_peer(remote, CachePeerMode::ACTIVE).ok());
        auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
            /*listen_port=*/0, torch::Device(torch::kCPU));
        RecordingMooncakeTransferEngine* observer = engine.get();
        observer->move_result = false;
        MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                                /*listen_port=*/0,
                                                torch::Device(torch::kCPU),
                                                /*model_type=*/"test",
                                                std::move(engine));
        std::vector<KVCache> caches;
        caches.reserve(3);
        for (int64_t layer = 0; layer < 3; ++layer) {
          caches.emplace_back(
              KVCacheTensors{torch::zeros({2, 1, 1}), torch::Tensor()});
        }
        transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32);
        KVCacheTransfer::KVCacheInfo info;
        info.dst_addr = remote.addr;
        info.request_ids = {"failed-request"};
        KVTransferMapping mapping;
        mapping.group_id = cache_group_id(BlockType::KV);
        mapping.local_ids = {0};
        mapping.remote_ids = {1};
        info.mappings.emplace_back(std::move(mapping));
        std::unordered_map<std::string, KVCacheTransfer::KVCacheInfo> infos;
        infos.emplace(remote.addr, std::move(info));
        std::shared_ptr<KVPushSynchronizerImpl> synchronizer =
            std::make_shared<KVPushSynchronizerImpl>(/*num_layers=*/3);
        for (int64_t layer_id = 0; layer_id < 3; ++layer_id) {
          ASSERT_TRUE(synchronizer->record_event(layer_id, /*device_index=*/0));
        }
        std::vector<uint8_t> reusable_layers;
        transfer.set_push_completion_callback(
            [&reusable_layers](std::optional<int64_t> layer, bool safe) {
              ASSERT_TRUE(layer.has_value());
              EXPECT_EQ(*layer, static_cast<int64_t>(reusable_layers.size()));
              reusable_layers.emplace_back(safe);
            });
        for (const bool unsafe : {false, true}) {
          SCOPED_TRACE(unsafe);
          observer->move_unsafe = unsafe;
          observer->move_calls.clear();
          reusable_layers.clear();
          const auto results = transfer.push_kv_blocks(infos,
                                                       synchronizer,
                                                       /*is_spec_draft=*/false,
                                                       /*kv_split_rank=*/0,
                                                       /*kv_split_size=*/1);
          ASSERT_EQ(results.size(), 1U);
          EXPECT_EQ(results.front().request_ids,
                    (std::vector<std::string>{"failed-request"}));
          EXPECT_EQ(results.front().error_code,
                    unsafe ? KVTransferErrorCode::UNSAFE
                           : KVTransferErrorCode::FAILED);
          EXPECT_EQ(observer->move_calls.size(), 1U);
          EXPECT_EQ(reusable_layers, (std::vector<uint8_t>{!unsafe, 1, 1}));
        }
        EXPECT_TRUE(core.set_cache_peer(remote, CachePeerMode::ABSENT).ok());
        // Match the isolated NPU round-trip test: ADXL owns process threads.
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      }()),
      ::testing::ExitedWithCode(0),
      "");
}

#endif

#if defined(USE_MLU)

TEST(MooncakeKVCacheTransferDefaultTest,
     RegistersMixedLayersFromProtocolRolesInStableOrder) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for Mooncake registration tests.";
  }
  Device device(/*device_id=*/0);
  device.set_device();
  const torch::Device torch_device = device.unwrap();
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch_device);
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch_device,
                                          /*model_type=*/"glm_moe_dsa",
                                          std::move(engine));
  std::vector<KVCache> caches = make_mixed_transfer_caches(torch_device);
  const KVCacheShape shape = make_indexer_int8_transfer_shape();

  transfer.register_kv_cache(caches, shape, torch::kBFloat16);

  ASSERT_EQ(engine_observer->registered_addrs.size(), 1U);
  ASSERT_EQ(engine_observer->registered_addrs[0].size(), 10U);
  const std::vector<void*> expected_addrs = {
      caches[0].get_k_cache().data_ptr(),
      caches[0].get_index_cache().data_ptr(),
      caches[0].get_indexer_cache_scale()->data_ptr(),
      caches[1].get_k_cache().data_ptr(),
      caches[1].get_k_cache_scale()->data_ptr(),
      caches[2].get_k_cache().data_ptr(),
      caches[2].get_index_cache().data_ptr(),
      caches[2].get_indexer_cache_scale()->data_ptr(),
      caches[3].get_k_cache().data_ptr(),
      caches[3].get_k_cache_scale()->data_ptr()};
  EXPECT_EQ(engine_observer->registered_addrs[0], expected_addrs);
  EXPECT_EQ(engine_observer->registered_lens[0][2],
            caches[0].get_indexer_cache_scale()->nbytes());
  EXPECT_EQ(engine_observer->registered_block_bytes[0][2],
            caches[0].get_indexer_cache_scale()->nbytes() / 2);
  EXPECT_EQ(engine_observer->registered_lens[0][4],
            caches[1].get_k_cache_scale()->nbytes());
  EXPECT_EQ(engine_observer->registered_block_bytes[0][4],
            caches[1].get_k_cache_scale()->nbytes() / 2);

  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {0};
  EXPECT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, /*src_addr=*/"remote", {mapping}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  ASSERT_EQ(engine_observer->move_calls[0].mappings.size(), 10U);
  for (size_t index = 0; index < engine_observer->move_calls[0].mappings.size();
       ++index) {
    EXPECT_EQ(engine_observer->move_calls[0].mappings[index].buf_id,
              static_cast<int64_t>(index));
  }
}

TEST(MooncakeKVCacheTransferDefaultTest,
     SpecRegistrationStartsAfterActualMainBufferCount) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for Mooncake registration tests.";
  }
  Device device(/*device_id=*/0);
  device.set_device();
  const torch::Device torch_device = device.unwrap();
  auto engine = std::make_unique<RecordingMooncakeTransferEngine>(
      /*listen_port=*/0, torch_device);
  RecordingMooncakeTransferEngine* engine_observer = engine.get();
  MooncakeKVCacheTransferDefault transfer(/*device_id=*/0,
                                          /*listen_port=*/0,
                                          torch_device,
                                          /*model_type=*/"glm_moe_dsa",
                                          std::move(engine));
  std::vector<KVCache> main_caches = make_mixed_transfer_caches(torch_device);
  std::vector<KVCache> draft_source = make_mixed_transfer_caches(torch_device);
  std::vector<KVCache> draft_caches;
  draft_caches.reserve(2);
  draft_caches.emplace_back(std::move(draft_source[1]));
  draft_caches.emplace_back(std::move(draft_source[0]));
  const KVCacheShape shape = make_indexer_int8_transfer_shape();

  transfer.register_kv_cache(main_caches, shape, torch::kBFloat16);
  transfer.register_kv_cache_spec(draft_caches, shape, torch::kBFloat16);

  ASSERT_EQ(engine_observer->registered_addrs.size(), 2U);
  EXPECT_EQ(engine_observer->registered_addrs[0].size(), 10U);
  EXPECT_EQ(engine_observer->registered_addrs[1].size(), 5U);
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {0};
  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/1, /*src_addr=*/"remote", {mapping}));
  ASSERT_EQ(engine_observer->move_calls.size(), 1U);
  const auto& mappings = engine_observer->move_calls.front().mappings;
  ASSERT_EQ(mappings.size(), 15U);
  for (size_t index = 0; index < mappings.size(); ++index) {
    EXPECT_EQ(mappings[index].buf_id, static_cast<int64_t>(index));
  }
}

TEST(MooncakeKVCacheTransferDefaultTest, AddBufRejectsNonContiguousTensor) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      /*listen_port=*/0,
      torch::Device(torch::kCPU),
      /*model_type=*/"test");
  torch::Tensor tensor = torch::zeros({2, 96, 2}, torch::kFloat32)
                             .transpose(/*dim0=*/1, /*dim1=*/2);
  std::vector<KVCache> caches;
  caches.emplace_back(KVCacheTensors{tensor, torch::Tensor()});
  EXPECT_DEATH(
      transfer.register_kv_cache(caches, KVCacheShape(), torch::kFloat32),
      "contiguous");
}

TEST(MooncakeKVCacheTransferDefaultTest,
     Glm5NextRequestStateRoundTripsLogicalSlots) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for Mooncake memory transfer.";
  }
  Device device(/*device_id=*/0);
  device.set_device();
  const torch::Device torch_device = device.unwrap();
  const int32_t listen_port = net::get_local_free_port();
  ASSERT_GT(listen_port, 0);
  MooncakeKVCacheTransferDefault transfer(
      0, static_cast<uint16_t>(listen_port), torch_device, "glm5_next");
  transfer.initialize(/*device_id=*/0);

  const auto allocator = default_kv_tensor_allocator();
  IndexedKVCacheTensors indexed;
  indexed.kv_cache_tensors.key_cache = allocator->allocate(
      KVCacheTensorRole::KEY, {4, 16, 1, 8}, torch::kBFloat16, torch_device);
  indexed.index_cache = allocator->allocate(
      KVCacheTensorRole::INDEX, {4, 1, 4, 4}, torch::kBFloat16, torch_device);
  indexed.kpool_tail = allocator->allocate(KVCacheTensorRole::KPOOL_TAIL,
                                           {4, 2, 8, 4},
                                           torch::kBFloat16,
                                           torch_device);
  LinearAttentionKVCacheTensors recurrent;
  recurrent.conv_cache = allocator->allocate(
      KVCacheTensorRole::CONV, {4, 3, 12}, torch::kBFloat16, torch_device);
  recurrent.ssm_cache = allocator->allocate(
      KVCacheTensorRole::SSM, {12, 2, 2, 2}, torch::kFloat32, torch_device);
  std::vector<KVCache> caches;
  caches.emplace_back(indexed);
  caches.emplace_back(recurrent);
  KVCacheShapeDimensions dimensions;
  for (int64_t dim : recurrent.conv_cache.sizes()) {
    dimensions.conv_cache_shape.emplace_back(dim);
  }
  for (int64_t dim : recurrent.ssm_cache.sizes()) {
    dimensions.ssm_cache_shape.emplace_back(dim);
  }
  transfer.register_kv_cache(
      caches, KVCacheShape(std::move(dimensions)), torch::kBFloat16);

  std::vector<torch::Tensor> actual;
  std::vector<torch::Tensor> expected;
  for (const KVCache& cache : caches) {
    for (const KVCacheTensor& buffer : cache.get_cache_tensors()) {
      const int64_t rows = buffer.role == KVCacheTensorRole::SSM ? 3 : 1;
      const bool sequence_scoped =
          buffer.group_id == cache_group_id(BlockType::LINEAR);
      const int64_t source_id = sequence_scoped ? 1 : 0;
      const int64_t destination_id = sequence_scoped ? 3 : 2;
      torch::Tensor tensor = buffer.tensor;
      tensor.fill_(-7);
      torch::Tensor source = tensor.narrow(0, source_id * rows, rows);
      source.copy_(torch::arange(source.numel(), source.options())
                       .reshape(source.sizes()));
      torch::Tensor reference = tensor.clone();
      reference.narrow(0, destination_id * rows, rows).copy_(source);
      actual.emplace_back(tensor);
      expected.emplace_back(reference);
    }
  }
  ASSERT_EQ(device.synchronize_default_stream(), 0);

  uint64_t cluster_id = 0;
  std::string addr;
  transfer.get_cache_info(cluster_id, addr);
  ASSERT_TRUE(MooncakeTransferEngineCore::get_instance().open_session(
      /*cluster_id=*/0, addr));
  KVTransferMapping pages;
  pages.group_id = cache_group_id(BlockType::KV);
  pages.local_ids = {2};
  pages.remote_ids = {0};
  KVTransferMapping state;
  state.group_id = cache_group_id(BlockType::LINEAR);
  state.local_ids = {3};
  state.remote_ids = {1};
  // Use the real transfer engine with a loopback peer: no model weights or
  // second instance are needed to verify the MLU byte ranges and slot strides.
  ASSERT_TRUE(transfer.pull_kv_blocks(0, addr, {pages, state}));
  ASSERT_EQ(device.synchronize_default_stream(), 0);
  for (size_t index = 0; index < actual.size(); ++index) {
    EXPECT_TRUE(torch::equal(actual[index], expected[index])) << index;
  }
  EXPECT_TRUE(transfer.unlink_cluster(
      0, addr, static_cast<uint16_t>(listen_port), /*force_flag=*/true));
}

TEST(MooncakeKVCacheTransferDefaultTest,
     IndexScaleRegistersAndRoundTripsWithKvBlocks) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for Mooncake memory transfer.";
  }

  Device device(/*device_id=*/0);
  device.set_device();
  const torch::Device torch_device = device.unwrap();
  const int32_t listen_port = net::get_local_free_port();
  ASSERT_GT(listen_port, 0);

  MooncakeKVCacheTransferDefault transfer(
      /*device_id=*/0,
      static_cast<uint16_t>(listen_port),
      torch_device,
      /*model_type=*/"deepseek_v32");
  transfer.initialize(/*device_id=*/0);

  const KVCacheShape shape = make_indexer_int8_transfer_shape();
  KVCacheCreateOptions options;
  options.device(torch_device)
      .dtype(torch::kBFloat16)
      .num_layers(1)
      .model_type("deepseek_v32")
      .enable_lighting_indexer(true)
      .enable_indexer_cache_quant(true);
  std::vector<KVCache> caches;
  allocate_kv_caches(caches, shape, options);
  ASSERT_EQ(caches.size(), 1U);

  KVCache& cache = caches[0];
  torch::Tensor key_cache = cache.get_k_cache();
  torch::Tensor value_cache = cache.get_v_cache();
  torch::Tensor index_cache = cache.get_index_cache();
  std::optional<torch::Tensor> index_scale = cache.get_indexer_cache_scale();
  ASSERT_TRUE(index_scale.has_value());
  ASSERT_EQ(index_cache.scalar_type(), torch::kChar);
  ASSERT_EQ(index_scale->scalar_type(), torch::kFloat32);
  EXPECT_EQ(index_scale->nbytes(), 2 * kScaleBlockBytes);
  EXPECT_EQ(index_scale->storage().nbytes(), index_scale->nbytes());

  key_cache.index({0}).fill_(1.25);
  key_cache.index({1}).zero_();
  value_cache.index({0}).fill_(-2.5);
  value_cache.index({1}).zero_();
  index_cache.index({0}).fill_(42);
  index_cache.index({1}).zero_();
  index_scale->index({0}).fill_(0.125);
  index_scale->index({1}).zero_();
  device.synchronize_default_stream();

  transfer.register_kv_cache(caches, shape, torch::kBFloat16);

  uint64_t cluster_id = 0;
  std::string addr;
  transfer.get_cache_info(cluster_id, addr);
  ASSERT_FALSE(addr.empty());
  ASSERT_TRUE(MooncakeTransferEngineCore::get_instance().open_session(
      /*cluster_id=*/0, addr));
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(BlockType::KV);
  mapping.local_ids = {1};
  mapping.remote_ids = {0};
  ASSERT_TRUE(transfer.pull_kv_blocks(
      /*src_cluster_id=*/0, addr, {mapping}));
  device.synchronize_default_stream();

  EXPECT_TRUE(torch::equal(key_cache.index({1}), key_cache.index({0})));
  EXPECT_TRUE(torch::equal(value_cache.index({1}), value_cache.index({0})));
  EXPECT_TRUE(torch::equal(index_cache.index({1}), index_cache.index({0})));
  EXPECT_TRUE(torch::equal(index_scale->index({1}), index_scale->index({0})));

  EXPECT_TRUE(transfer.unlink_cluster(
      /*cluster_id=*/0,
      addr,
      static_cast<uint16_t>(listen_port),
      /*force_flag=*/true));
}
#endif

}  // namespace xllm
