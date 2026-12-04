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

#if defined(USE_MLU)
#include <cnrt.h>
#endif
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache_transfer/host_transfer/compact_transfer.h"
#include "framework/kv_cache_transfer/host_transfer/layout.h"
#include "platform/batch_memcpy.h"
#include "platform/device.h"
#include "platform/layer_synchronizer.h"
#include "platform/platform.h"
#include "platform/stream.h"
#include "tests/core/framework/kv_cache_transfer/host_transfer/host_transfer_test_utils.h"

namespace xllm {
namespace {

class SynchronousD2HBatchMemcpy final : public BatchMemcpy {
 public:
  void init(int32_t /*device_id*/) override {}

  bool submit_h2d(const std::vector<torch::Tensor>& /*src_tensors*/,
                  const std::vector<torch::Tensor>& /*dst_tensors*/,
                  Stream* /*stream*/) override {
    ADD_FAILURE() << "Compact D2H must not submit H2D copies.";
    return false;
  }

  bool submit_d2h(const std::vector<torch::Tensor>& src_tensors,
                  const std::vector<torch::Tensor>& dst_tensors,
                  Stream* stream) override {
    CHECK(stream != nullptr);
    CHECK_EQ(stream->synchronize(), 0);
    ++submit_count_;
    descriptor_counts_.emplace_back(src_tensors.size());
    descriptor_count_ += src_tensors.size();
    if (src_tensors.size() != dst_tensors.size()) {
      return false;
    }
    for (size_t index = 0; index < src_tensors.size(); ++index) {
      dst_tensors[index].copy_(src_tensors[index].to(torch::kCPU));
    }
    return true;
  }

  bool copy_d2h(const std::vector<torch::Tensor>& /*src_tensors*/,
                const std::vector<torch::Tensor>& /*dst_tensors*/,
                Stream* /*stream*/) override {
    ADD_FAILURE() << "Compact D2H must use submit_d2h.";
    return false;
  }

  size_t submit_count() const { return submit_count_; }
  size_t descriptor_count() const { return descriptor_count_; }
  const std::vector<size_t>& descriptor_counts() const {
    return descriptor_counts_;
  }

 private:
  size_t submit_count_ = 0;
  size_t descriptor_count_ = 0;
  std::vector<size_t> descriptor_counts_;
};

class BorrowedBatchMemcpy final : public BatchMemcpy {
 public:
  explicit BorrowedBatchMemcpy(BatchMemcpy& delegate) : delegate_(delegate) {}

  void init(int32_t device_id) override { delegate_.init(device_id); }

  bool submit_h2d(const std::vector<torch::Tensor>& src_tensors,
                  const std::vector<torch::Tensor>& dst_tensors,
                  Stream* stream) override {
    return delegate_.submit_h2d(src_tensors, dst_tensors, stream);
  }

  bool submit_d2h(const std::vector<torch::Tensor>& src_tensors,
                  const std::vector<torch::Tensor>& dst_tensors,
                  Stream* stream) override {
    return delegate_.submit_d2h(src_tensors, dst_tensors, stream);
  }

  bool copy_d2h(const std::vector<torch::Tensor>& src_tensors,
                const std::vector<torch::Tensor>& dst_tensors,
                Stream* stream) override {
    return delegate_.copy_d2h(src_tensors, dst_tensors, stream);
  }

 private:
  BatchMemcpy& delegate_;
};

HostKVLayout make_canonical_layout(HostKVLayoutInput layout,
                                   const torch::Device& device) {
  return HostKVLayout(test::with_full_block_regions(std::move(layout)), device);
}

HostKVLayout make_canonical_layout(int64_t num_layers,
                                   std::vector<HostKVGroupLayout> groups,
                                   const torch::Device& device) {
  HostKVLayoutInput layout;
  layout.num_layers = num_layers;
  layout.groups = std::move(groups);
  return make_canonical_layout(std::move(layout), device);
}

class CompactOffloadHarness final {
 public:
  CompactOffloadHarness(HostKVLayout layout,
                        const Device& device,
                        BatchMemcpy& batch_memcpy,
                        size_t target_bytes = 64ULL * 1024 * 1024) {
    compute_stream_ = device.current_stream();
    const uint32_t layer_copy_batches =
        static_cast<uint32_t>(layout.num_layers());
    CompactTransferConfig config;
    config.load_target_bytes = 8;
    config.offload_target_bytes = target_bytes;
    transfer_ = std::make_unique<CompactHostKVTransfer>(
        std::move(layout),
        device,
        *compute_stream_,
        layer_copy_batches,
        std::make_unique<BorrowedBatchMemcpy>(batch_memcpy),
        config);
  }

  bool execute(const HostKVRequest& request, const Stream& /*compute_stream*/) {
    return transfer_->offload(request);
  }

  void drain() { transfer_->drain(); }

 private:
  std::unique_ptr<Stream> compute_stream_;
  std::unique_ptr<CompactHostKVTransfer> transfer_;
};

#if defined(USE_MLU)
void wait_for_queue_gate(void* user_data) {
  std::atomic<bool>* gate_open = static_cast<std::atomic<bool>*>(user_data);
  while (!gate_open->load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
}

class GatedD2HBatchMemcpy final : public BatchMemcpy {
 public:
  GatedD2HBatchMemcpy(const Device& device, std::atomic<bool>* gate_open)
      : delegate_(create_batch_memcpy(device)), gate_open_(gate_open) {
    CHECK(delegate_ != nullptr);
    CHECK(gate_open_ != nullptr);
  }

  void init(int32_t /*device_id*/) override {}

  bool submit_h2d(const std::vector<torch::Tensor>& /*src_tensors*/,
                  const std::vector<torch::Tensor>& /*dst_tensors*/,
                  Stream* /*stream*/) override {
    ADD_FAILURE() << "Compact D2H must not submit H2D copies.";
    return false;
  }

  bool submit_d2h(const std::vector<torch::Tensor>& src_tensors,
                  const std::vector<torch::Tensor>& dst_tensors,
                  Stream* stream) override {
    CHECK(stream != nullptr);
    if (!gate_submitted_) {
      if (cnrtInvokeHostFunc(stream->get_stream()->stream(),
                             wait_for_queue_gate,
                             gate_open_) != cnrtSuccess) {
        return false;
      }
      gate_submitted_.store(true, std::memory_order_release);
    }
    ++submit_count_;
    return delegate_->submit_d2h(src_tensors, dst_tensors, stream);
  }

  bool copy_d2h(const std::vector<torch::Tensor>& /*src_tensors*/,
                const std::vector<torch::Tensor>& /*dst_tensors*/,
                Stream* /*stream*/) override {
    ADD_FAILURE() << "Compact D2H must use submit_d2h.";
    return false;
  }

  bool gate_submitted() const {
    return gate_submitted_.load(std::memory_order_acquire);
  }
  size_t submit_count() const { return submit_count_; }

 private:
  std::unique_ptr<BatchMemcpy> delegate_;
  std::atomic<bool>* gate_open_ = nullptr;
  std::atomic<bool> gate_submitted_{false};
  size_t submit_count_ = 0;
};

bool wait_for_gate_submission(const GatedD2HBatchMemcpy& batch_memcpy) {
  const std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!batch_memcpy.gate_submitted() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  return batch_memcpy.gate_submitted();
}
#endif

torch::Tensor make_host_blocks(int64_t block_count, int64_t layer_count) {
  return torch::full(
      {block_count, layer_count, 2},
      -1.0,
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
}

torch::Tensor make_device_blocks(const Device& device,
                                 int64_t block_count,
                                 double offset) {
  torch::Tensor blocks = torch::empty(
      {block_count, 2},
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap()));
  for (int64_t block_id = 0; block_id < block_count; ++block_id) {
    blocks[block_id].fill_(offset + static_cast<double>(block_id));
  }
  return blocks;
}

HostKVLayoutInput make_layout(const torch::Tensor& host_key,
                              const torch::Tensor& host_value,
                              const torch::Tensor& key_layer_zero,
                              const torch::Tensor& key_layer_two,
                              const torch::Tensor& value_layer_two) {
  HostKVGroupLayout group;
  group.group_id = 17;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.host_roles.emplace(KVCacheTensorRole::VALUE, host_value);
  group.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, key_layer_zero}}},
      HostKVLayerLayout{2,
                        1,
                        {{KVCacheTensorRole::KEY, key_layer_two},
                         {KVCacheTensorRole::VALUE, value_layer_two}}},
  };
  HostKVLayoutInput layout;
  layout.num_layers = 3;
  layout.groups = {std::move(group)};
  return layout;
}

TEST(CompactOffloadTest, CopiesPaddedRolesAcrossTiles) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  constexpr int64_t kBlockCount = 4;
  torch::Tensor host_key = make_host_blocks(kBlockCount, /*layer_count=*/2);
  torch::Tensor host_value = make_host_blocks(kBlockCount, /*layer_count=*/2);
  torch::Tensor key_layer_zero =
      make_device_blocks(device, kBlockCount, /*offset=*/10.0);
  torch::Tensor key_layer_two =
      make_device_blocks(device, kBlockCount, /*offset=*/20.0);
  torch::Tensor value_layer_two =
      make_device_blocks(device, kBlockCount, /*offset=*/30.0);
  HostKVLayout layout = make_canonical_layout(
      make_layout(
          host_key, host_value, key_layer_zero, key_layer_two, value_layer_two),
      device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/96);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  HostKVRequest request;
  request.target_mappings = {
      HostKVMapping{17, 3, 2},
      HostKVMapping{17, 0, 3},
      HostKVMapping{17, 1, 3},
      HostKVMapping{17, 2, 0},
  };
  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));

  EXPECT_EQ(batch_memcpy.submit_count(), 2);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 8);
  EXPECT_EQ(batch_memcpy.descriptor_counts(), (std::vector<size_t>{6, 2}));
  const std::vector<int64_t> host_blocks = {2, 3, 0, 1};
  const std::vector<int64_t> device_blocks = {0, 2, 3, 3};
  for (size_t index = 0; index < host_blocks.size(); ++index) {
    const int64_t host_block = host_blocks[index];
    const int64_t device_block = device_blocks[index];
    EXPECT_TRUE(torch::equal(host_key[host_block][0],
                             key_layer_zero[device_block].to(torch::kCPU)));
    EXPECT_TRUE(torch::equal(host_key[host_block][1],
                             key_layer_two[device_block].to(torch::kCPU)));
    EXPECT_TRUE(torch::equal(host_value[host_block][1],
                             value_layer_two[device_block].to(torch::kCPU)));
    EXPECT_TRUE(torch::equal(host_value[host_block][0],
                             torch::zeros_like(host_value[host_block][0])));
  }
  compact_offload.drain();
  compact_offload.drain();
}

TEST(CompactOffloadTest, SplitsLinearMappingsByAcceptedStage) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::TensorOptions host_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  const torch::TensorOptions device_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());
  constexpr int64_t kBlockCount = 2;
  constexpr int64_t kCheckpointStride = 4;
  constexpr int64_t kConvHistoryRows = 6;
  torch::Tensor conv_cache =
      torch::empty({kBlockCount, kConvHistoryRows, 2}, device_options);
  torch::Tensor ssm_cache =
      torch::empty({kBlockCount * kCheckpointStride, 2}, device_options);
  for (int64_t block_id = 0; block_id < kBlockCount; ++block_id) {
    for (int64_t row = 0; row < kConvHistoryRows; ++row) {
      conv_cache[block_id][row].fill_(
          static_cast<double>(block_id * 100 + row * 10));
    }
    for (int64_t checkpoint = 0; checkpoint < kCheckpointStride; ++checkpoint) {
      ssm_cache[block_id * kCheckpointStride + checkpoint].fill_(
          static_cast<double>(block_id * 1000 + checkpoint * 100));
    }
  }
  KVCache device_cache(LinearAttentionKVCacheTensors{conv_cache, ssm_cache});

  torch::Tensor host_conv =
      torch::full({kBlockCount, 1, 3, 2}, -1.0, host_options);
  torch::Tensor host_ssm =
      torch::full({kBlockCount, 1, 1, 2}, -1.0, host_options);
  HostKVGroupLayout group;
  group.group_id = 41;
  group.host_roles.emplace(KVCacheTensorRole::CONV, host_conv);
  group.host_roles.emplace(KVCacheTensorRole::SSM, host_ssm);
  HostKVLayerLayout layer;
  layer.absolute_layer_id = 0;
  layer.group_layer_slot = 0;
  layer.device_roles = device_cache.get_block_type_tensors(
      BlockType::LINEAR, /*checkpoint_row=*/0);
  layer.device_cache = &device_cache;
  layer.block_type = BlockType::LINEAR;
  group.layers.emplace_back(std::move(layer));

  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/1, {std::move(group)}, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/1024);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);
  const HostKVRequest request{
      {HostKVMapping{41, 1, 1, 3}, HostKVMapping{41, 0, 0, 0}}};

  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));

  EXPECT_EQ(batch_memcpy.submit_count(), 2U);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 4U);
  EXPECT_TRUE(torch::equal(host_conv[0][0],
                           conv_cache[0]
                               .narrow(/*dim=*/0,
                                       /*start=*/0,
                                       /*length=*/3)
                               .to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_conv[1][0],
                           conv_cache[1]
                               .narrow(/*dim=*/0,
                                       /*start=*/3,
                                       /*length=*/3)
                               .to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_ssm[0][0][0], ssm_cache[0].to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_ssm[1][0][0],
                           ssm_cache[kCheckpointStride + 3].to(torch::kCPU)));
  compact_offload.drain();
}

TEST(CompactOffloadTest, RejectsInvalidRequestsWithoutSubmittingOrScattering) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  torch::Tensor host_key =
      make_host_blocks(/*block_count=*/3, /*layer_count=*/2);
  torch::Tensor host_value =
      make_host_blocks(/*block_count=*/3, /*layer_count=*/2);
  torch::Tensor key_layer_zero =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/10.0);
  torch::Tensor key_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/20.0);
  torch::Tensor value_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/30.0);
  HostKVLayout layout = make_canonical_layout(
      make_layout(
          host_key, host_value, key_layer_zero, key_layer_two, value_layer_two),
      device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/8);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  const std::vector<HostKVRequest> invalid_requests = {
      HostKVRequest{},
      HostKVRequest{{HostKVMapping{99, 0, 0}}},
      HostKVRequest{{HostKVMapping{17, -1, 0}}},
      HostKVRequest{{HostKVMapping{17, 0, -1}}},
      HostKVRequest{{HostKVMapping{17, 3, 0}}},
      HostKVRequest{{HostKVMapping{17, 0, 3}}},
      HostKVRequest{{HostKVMapping{17, 0, 0}, HostKVMapping{17, 0, 1}}},
  };
  for (const HostKVRequest& request : invalid_requests) {
    EXPECT_FALSE(compact_offload.execute(request, *compute_stream));
  }
  EXPECT_EQ(batch_memcpy.submit_count(), 0);
  EXPECT_TRUE(torch::equal(host_key, torch::full_like(host_key, -1.0)));
  EXPECT_TRUE(torch::equal(host_value, torch::full_like(host_value, -1.0)));
  compact_offload.drain();
}

TEST(CompactOffloadTest, CopiesMultipleGroupsWithPartialLayerRoles) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  torch::Tensor host_key =
      make_host_blocks(/*block_count=*/4, /*layer_count=*/2);
  torch::Tensor host_value =
      make_host_blocks(/*block_count=*/4, /*layer_count=*/2);
  torch::Tensor key_layer_zero =
      make_device_blocks(device, /*block_count=*/4, /*offset=*/10.0);
  torch::Tensor key_layer_two =
      make_device_blocks(device, /*block_count=*/4, /*offset=*/20.0);
  torch::Tensor value_layer_two =
      make_device_blocks(device, /*block_count=*/4, /*offset=*/30.0);
  torch::Tensor second_host_key =
      make_host_blocks(/*block_count=*/3, /*layer_count=*/1);
  torch::Tensor second_key_layer =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/40.0);
  HostKVLayoutInput layout_input = make_layout(
      host_key, host_value, key_layer_zero, key_layer_two, value_layer_two);
  HostKVGroupLayout second_group;
  second_group.group_id = 31;
  second_group.host_roles.emplace(KVCacheTensorRole::KEY, second_host_key);
  second_group.layers = {
      HostKVLayerLayout{1, 0, {{KVCacheTensorRole::KEY, second_key_layer}}}};
  layout_input.groups.emplace_back(std::move(second_group));
  HostKVLayout layout = make_canonical_layout(layout_input, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/8);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  HostKVRequest request;
  request.target_mappings = {
      HostKVMapping{31, 1, 2},
      HostKVMapping{17, 3, 1},
      HostKVMapping{17, 0, 2},
  };
  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));

  EXPECT_EQ(batch_memcpy.submit_count(), 3);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 5);
  EXPECT_TRUE(torch::equal(host_key[3][0], key_layer_zero[1].to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_key[3][1], key_layer_two[1].to(torch::kCPU)));
  EXPECT_TRUE(
      torch::equal(host_value[3][1], value_layer_two[1].to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_key[0][0], key_layer_zero[2].to(torch::kCPU)));
  EXPECT_TRUE(torch::equal(host_key[0][1], key_layer_two[2].to(torch::kCPU)));
  EXPECT_TRUE(
      torch::equal(host_value[0][1], value_layer_two[2].to(torch::kCPU)));
  EXPECT_TRUE(
      torch::equal(second_host_key[1][0], second_key_layer[2].to(torch::kCPU)));
  EXPECT_TRUE(
      torch::equal(host_value[3][0], torch::zeros_like(host_value[3][0])));
  compact_offload.drain();
}

TEST(CompactOffloadTest, ExpandsBothSlotsForOversizedMapping) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  torch::Tensor host_key =
      make_host_blocks(/*block_count=*/3, /*layer_count=*/2);
  torch::Tensor host_value =
      make_host_blocks(/*block_count=*/3, /*layer_count=*/2);
  torch::Tensor key_layer_zero =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/10.0);
  torch::Tensor key_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/20.0);
  torch::Tensor value_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/30.0);
  HostKVLayout layout = make_canonical_layout(
      make_layout(
          host_key, host_value, key_layer_zero, key_layer_two, value_layer_two),
      device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/8);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);
  const HostKVRequest request{{HostKVMapping{17, 0, 2},
                               HostKVMapping{17, 1, 0},
                               HostKVMapping{17, 2, 1}}};
  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));
  for (const HostKVMapping& mapping : request.target_mappings) {
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][0],
                     key_layer_zero[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][1],
                     key_layer_two[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_value[mapping.host_block_id][1],
                     value_layer_two[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_value[mapping.host_block_id][0],
                     torch::zeros_like(host_value[mapping.host_block_id][0])));
  }
  compact_offload.drain();
}

#if defined(USE_MLU)
TEST(CompactOffloadTest, FinalFlushWaitsForQueuedD2HBeforeReusingSlots) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  torch::Tensor key_layer_zero =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/10.0);
  torch::Tensor key_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/20.0);
  torch::Tensor value_layer_two =
      make_device_blocks(device, /*block_count=*/3, /*offset=*/30.0);
  torch::Tensor host_key;
  HostPageAlignedRegion host_key_region;
  create_host_page_aligned_tensor(
      {3, 2, 2}, torch::kFloat32, &host_key, &host_key_region);
  host_key.fill_(-1.0);
  torch::Tensor host_value;
  HostPageAlignedRegion host_value_region;
  create_host_page_aligned_tensor(
      {3, 2, 2}, torch::kFloat32, &host_value, &host_value_region);
  host_value.fill_(-1.0);
  HostKVLayout layout = make_canonical_layout(
      make_layout(
          host_key, host_value, key_layer_zero, key_layer_two, value_layer_two),
      device.unwrap());
  std::atomic<bool> gate_open{false};
  GatedD2HBatchMemcpy batch_memcpy(device, &gate_open);
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/24);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  const HostKVRequest request{{HostKVMapping{17, 2, 1},
                               HostKVMapping{17, 0, 2},
                               HostKVMapping{17, 1, 0}}};
  std::future<bool> result =
      std::async(std::launch::async,
                 [&compact_offload, &compute_stream, &device, &request]() {
                   device.set_device();
                   device.init_device_context();
                   return compact_offload.execute(request, *compute_stream);
                 });

  if (!wait_for_gate_submission(batch_memcpy)) {
    gate_open.store(true, std::memory_order_release);
    ADD_FAILURE() << "Compact D2H did not submit the queued D2H copy.";
    return;
  }
  EXPECT_EQ(result.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  gate_open.store(true, std::memory_order_release);

  ASSERT_EQ(result.wait_for(std::chrono::seconds(2)),
            std::future_status::ready);
  EXPECT_TRUE(result.get());
  EXPECT_EQ(batch_memcpy.submit_count(), 3U);
  for (const HostKVMapping& mapping : request.target_mappings) {
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][0],
                     key_layer_zero[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][1],
                     key_layer_two[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_value[mapping.host_block_id][1],
                     value_layer_two[mapping.device_block_id].to(torch::kCPU)));
    EXPECT_TRUE(
        torch::equal(host_value[mapping.host_block_id][0],
                     torch::zeros_like(host_value[mapping.host_block_id][0])));
  }
}

#endif

TEST(CompactOffloadTest, ClearsSharedSlotsWhenGroupsChange) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "MLU device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  torch::Tensor host_a = make_host_blocks(/*block_count=*/2, /*layer_count=*/3);
  torch::Tensor host_b = make_host_blocks(/*block_count=*/2, /*layer_count=*/3);
  torch::Tensor layer_a_zero =
      make_device_blocks(device, /*block_count=*/2, /*offset=*/10.0);
  torch::Tensor layer_a_two =
      make_device_blocks(device, /*block_count=*/2, /*offset=*/20.0);
  torch::Tensor layer_b_one =
      make_device_blocks(device, /*block_count=*/2, /*offset=*/30.0);
  HostKVGroupLayout group_a;
  group_a.group_id = 1;
  group_a.host_roles.emplace(KVCacheTensorRole::KEY, host_a);
  group_a.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, layer_a_zero}}},
      HostKVLayerLayout{2, 2, {{KVCacheTensorRole::KEY, layer_a_two}}},
  };
  HostKVGroupLayout group_b;
  group_b.group_id = 2;
  group_b.host_roles.emplace(KVCacheTensorRole::KEY, host_b);
  group_b.layers = {
      HostKVLayerLayout{1, 1, {{KVCacheTensorRole::KEY, layer_b_one}}},
  };
  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/3,
      {std::move(group_a), std::move(group_b)},
      device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(layout,
                                        device,
                                        batch_memcpy,
                                        /*target_bytes=*/24);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);
  const HostKVRequest request_a{
      {HostKVMapping{1, 0, 0}, HostKVMapping{1, 1, 1}}};
  const HostKVRequest request_b{
      {HostKVMapping{2, 0, 1}, HostKVMapping{2, 1, 0}}};

  ASSERT_TRUE(compact_offload.execute(request_a, *compute_stream));
  ASSERT_TRUE(compact_offload.execute(request_b, *compute_stream));
  host_b.fill_(-1.0);
  ASSERT_TRUE(compact_offload.execute(request_b, *compute_stream));

  EXPECT_EQ(batch_memcpy.submit_count(), 6U);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 6U);
  const std::vector<int64_t> device_blocks = {1, 0};
  for (int64_t host_block = 0; host_block < 2; ++host_block) {
    EXPECT_TRUE(torch::equal(host_b[host_block][0],
                             torch::zeros_like(host_b[host_block][0])));
    EXPECT_TRUE(
        torch::equal(host_b[host_block][1],
                     layer_b_one[device_blocks[host_block]].to(torch::kCPU)));
    EXPECT_TRUE(torch::equal(host_b[host_block][2],
                             torch::zeros_like(host_b[host_block][2])));
  }
}

TEST(CompactOffloadTest,
     OffloadsCanonicalSingleSliceWithoutTouchingNeighborOrReplica) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Accelerator device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  constexpr int64_t kBlockCount = 3;
  const torch::TensorOptions host_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  const torch::TensorOptions device_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());

  // Canonical host: [blocks, layers=2, 8] float32 (32 bytes per layer).
  // Device block: [blocks, 4] float32 (16 bytes per layer).
  torch::Tensor host_key = torch::full({kBlockCount, 2, 8}, -1.0, host_options);
  torch::Tensor dev_key_l0 = torch::empty({kBlockCount, 4}, device_options);
  torch::Tensor dev_key_l1 = torch::empty({kBlockCount, 4}, device_options);
  for (int64_t b = 0; b < kBlockCount; ++b) {
    dev_key_l0[b].copy_(torch::tensor(
        {10.0F + b, 11.0F + b, 12.0F + b, 13.0F + b}, host_options));
    dev_key_l1[b].copy_(torch::tensor(
        {20.0F + b, 21.0F + b, 22.0F + b, 23.0F + b}, host_options));
  }

  HostKVGroupLayout group;
  group.group_id = 51;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, dev_key_l0}}},
      HostKVLayerLayout{1, 1, {{KVCacheTensorRole::KEY, dev_key_l1}}},
  };
  // First 8 bytes (2 floats) are writable at host offset 8B (floats [2, 4));
  // second 8 bytes are a non-writable replica at host offset 24B.
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{8, 0, 8, /*write_host=*/true, /*rows=*/1, 0},
      HostCacheCopyRegion{24, 8, 8, /*write_host=*/false, /*rows=*/1, 0},
  };

  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/2, {std::move(group)}, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(
      std::move(layout), device, batch_memcpy, /*target_bytes=*/1024);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  const HostKVRequest request{
      {HostKVMapping{51, 2, 0}, HostKVMapping{51, 0, 1}}};
  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));

  // SINGLE_SLICE_DIRECT: 2 mappings * 2 active layers = 4 descriptors.
  EXPECT_EQ(batch_memcpy.submit_count(), 1U);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 4U);

  for (const HostKVMapping& mapping : request.target_mappings) {
    EXPECT_TRUE(torch::equal(
        host_key[mapping.host_block_id][0].narrow(/*dim=*/0, 2, 2),
        dev_key_l0[mapping.device_block_id].narrow(/*dim=*/0, 0, 2).cpu()));
    EXPECT_TRUE(torch::equal(
        host_key[mapping.host_block_id][1].narrow(/*dim=*/0, 2, 2),
        dev_key_l1[mapping.device_block_id].narrow(/*dim=*/0, 0, 2).cpu()));
    // Neighbor bytes [0, 2) and replica/other bytes [4, 8) stay untouched.
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][0].narrow(/*dim=*/0, 0, 2),
                     torch::full({2}, -1.0, host_options)));
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][0].narrow(/*dim=*/0, 4, 4),
                     torch::full({4}, -1.0, host_options)));
  }
  EXPECT_TRUE(
      torch::equal(host_key[1], torch::full({2, 8}, -1.0, host_options)));
  compact_offload.drain();
}

TEST(CompactOffloadTest,
     OffloadsCanonicalStridedShardsAcrossTilesAndPreservesNeighbor) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Accelerator device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  constexpr int64_t kBlockCount = 5;
  constexpr int64_t kTokens = 4;
  constexpr int64_t kRowBytes = 8;
  const torch::TensorOptions host_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
  const torch::TensorOptions device_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device.unwrap());

  // Canonical host: [blocks, layers=2, tokens=4, tp=2, row_bytes=8].
  torch::Tensor host_key =
      torch::full({kBlockCount, 2, kTokens, 2, kRowBytes}, 255, host_options);
  torch::Tensor dev_l0 =
      torch::empty({kBlockCount, kTokens, kRowBytes}, device_options);
  torch::Tensor dev_l1 =
      torch::empty({kBlockCount, kTokens, kRowBytes}, device_options);
  for (int64_t b = 0; b < kBlockCount; ++b) {
    for (int64_t t = 0; t < kTokens; ++t) {
      dev_l0[b][t].fill_(static_cast<uint8_t>(b * 20 + t + 1));
      dev_l1[b][t].fill_(static_cast<uint8_t>(100 + b * 20 + t + 1));
    }
  }

  HostKVGroupLayout group;
  group.group_id = 53;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, dev_l0}}},
      HostKVLayerLayout{1, 1, {{KVCacheTensorRole::KEY, dev_l1}}},
  };
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{/*host_offset=*/kRowBytes,
                          /*device_offset=*/0,
                          /*bytes=*/kRowBytes,
                          /*write_host=*/true,
                          /*rows=*/kTokens,
                          /*host_stride=*/2 * kRowBytes}};

  // Per mapping packed bytes = 2 layers * 32B = 64B.
  // target_bytes = 128 => blocks_per_tile = 2 => 5 blocks -> 3 tiles (2+2+1).
  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/2, {std::move(group)}, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(
      std::move(layout), device, batch_memcpy, /*target_bytes=*/128);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  const HostKVRequest request{{
      HostKVMapping{53, 4, 0},
      HostKVMapping{53, 1, 2},
      HostKVMapping{53, 3, 4},
      HostKVMapping{53, 0, 1},
      HostKVMapping{53, 2, 3},
  }};
  ASSERT_TRUE(compact_offload.execute(request, *compute_stream));

  // All roles in this group are STAGED_REGIONS => 1 coalesced D2H descriptor
  // per tile across 3 tiles.
  EXPECT_EQ(batch_memcpy.submit_count(), 3U);
  EXPECT_EQ(batch_memcpy.descriptor_counts(),
            (std::vector<size_t>{1U, 1U, 1U}));

  for (const HostKVMapping& mapping : request.target_mappings) {
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][0].select(/*dim=*/1, 1),
                     dev_l0[mapping.device_block_id].cpu()));
    EXPECT_TRUE(
        torch::equal(host_key[mapping.host_block_id][1].select(/*dim=*/1, 1),
                     dev_l1[mapping.device_block_id].cpu()));
  }
  // TP rank 0 shard must remain untouched (all 255).
  EXPECT_TRUE(host_key.select(/*dim=*/3, 0).eq(255).all().item<bool>());
  compact_offload.drain();
}

TEST(CompactOffloadTest, OffloadsMixedModesAndSkipsReadOnlyRolesInOneGroup) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Accelerator device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  constexpr int64_t kBlockCount = 2;
  const torch::TensorOptions u8_host =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
  const torch::TensorOptions u8_dev =
      torch::TensorOptions().dtype(torch::kUInt8).device(device.unwrap());
  const torch::TensorOptions f32_host =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  const torch::TensorOptions f32_dev =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());

  // KEY: STAGED_REGIONS (2D strided, odd 3-byte rows to test alignment before
  // float32 INDEX).
  torch::Tensor host_key = torch::full({kBlockCount, 1, 2, 2, 3}, 255, u8_host);
  torch::Tensor dev_key = torch::full({kBlockCount, 2, 3}, 42, u8_dev);

  // VALUE: explicitly listed in offload_read_only_roles.
  torch::Tensor host_value = torch::full({kBlockCount, 1, 2}, -9.0, f32_host);
  torch::Tensor dev_value = torch::full({kBlockCount, 2}, 7.0, f32_dev);

  // INDEX: FULL_BLOCK_DIRECT.
  torch::Tensor host_index = torch::full({kBlockCount, 1, 2}, -5.0, f32_host);
  torch::Tensor dev_index = torch::full({kBlockCount, 2}, 19.0, f32_dev);

  // INDEX_SCALE: only write_host=false region (not in offload_read_only_roles).
  torch::Tensor host_scale = torch::full({kBlockCount, 1, 2}, -3.0, f32_host);
  torch::Tensor dev_scale = torch::full({kBlockCount, 2}, 88.0, f32_dev);

  HostKVGroupLayout group;
  group.group_id = 59;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.host_roles.emplace(KVCacheTensorRole::VALUE, host_value);
  group.host_roles.emplace(KVCacheTensorRole::INDEX, host_index);
  group.host_roles.emplace(KVCacheTensorRole::INDEX_SCALE, host_scale);
  group.layers = {
      HostKVLayerLayout{0,
                        0,
                        {{KVCacheTensorRole::KEY, dev_key},
                         {KVCacheTensorRole::VALUE, dev_value},
                         {KVCacheTensorRole::INDEX, dev_index},
                         {KVCacheTensorRole::INDEX_SCALE, dev_scale}}}};
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{3, 0, 3, /*write_host=*/true, /*rows=*/2, 6}};
  group.offload_read_only_roles.insert(KVCacheTensorRole::VALUE);
  group.role_block_regions[KVCacheTensorRole::INDEX] = {
      HostCacheCopyRegion{0, 0, 8, /*write_host=*/true, /*rows=*/1, 0}};
  group.role_block_regions[KVCacheTensorRole::INDEX_SCALE] = {
      HostCacheCopyRegion{0, 0, 8, /*write_host=*/false, /*rows=*/1, 0}};

  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/1, {std::move(group)}, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(
      std::move(layout), device, batch_memcpy, /*target_bytes=*/1024);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  ASSERT_TRUE(compact_offload.execute(HostKVRequest{{HostKVMapping{59, 1, 0}}},
                                      *compute_stream));
  // 1 descriptor for KEY (staged) + 1 descriptor for INDEX (full direct).
  EXPECT_EQ(batch_memcpy.submit_count(), 1U);
  EXPECT_EQ(batch_memcpy.descriptor_count(), 2U);

  EXPECT_TRUE(
      torch::equal(host_key[1][0].select(/*dim=*/1, 1), dev_key[0].cpu()));
  EXPECT_TRUE(host_key[1][0].select(/*dim=*/1, 0).eq(255).all().item<bool>());
  EXPECT_TRUE(torch::equal(host_index[1][0], dev_index[0].cpu()));
  // Read-only roles must remain untouched.
  EXPECT_TRUE(torch::equal(host_value, torch::full_like(host_value, -9.0)));
  EXPECT_TRUE(torch::equal(host_scale, torch::full_like(host_scale, -3.0)));
  compact_offload.drain();
}

TEST(CompactOffloadTest, SkipsOffloadWhenAllRolesAreReadOnly) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Accelerator device is required for compact D2H.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  torch::Tensor host_key =
      make_host_blocks(/*block_count=*/2, /*layer_count=*/1);
  torch::Tensor dev_key =
      make_device_blocks(device, /*block_count=*/2, /*offset=*/15.0);

  HostKVGroupLayout group;
  group.group_id = 61;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.layers = {HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, dev_key}}}};
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{0, 0, 8, /*write_host=*/false, /*rows=*/1, 0}};

  HostKVLayout layout = make_canonical_layout(
      /*num_layers=*/1, {std::move(group)}, device.unwrap());
  SynchronousD2HBatchMemcpy batch_memcpy;
  CompactOffloadHarness compact_offload(
      std::move(layout), device, batch_memcpy, /*target_bytes=*/1024);
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  ASSERT_TRUE(compact_offload.execute(HostKVRequest{{HostKVMapping{61, 0, 1}}},
                                      *compute_stream));
  EXPECT_EQ(batch_memcpy.submit_count(), 0U);
  EXPECT_TRUE(torch::equal(host_key, torch::full_like(host_key, -1.0)));
  compact_offload.drain();
}

TEST(CompactOffloadTest,
     RoundTripsCanonicalStridedShardsThroughCompactTransfer) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "Accelerator device is required for compact transfer.";
  }

  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  std::unique_ptr<Stream> compute_stream = device.current_stream();
  ASSERT_NE(compute_stream, nullptr);

  constexpr int64_t kBlockCount = 4;
  constexpr int64_t kTokens = 16;
  constexpr int64_t kRowBytes = 32;
  const torch::TensorOptions u8_host =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
  const torch::TensorOptions u8_dev =
      torch::TensorOptions().dtype(torch::kUInt8).device(device.unwrap());

  torch::Tensor host_key;
  HostPageAlignedRegion host_region;
  create_host_page_aligned_tensor({kBlockCount, 2, kTokens, 2, kRowBytes},
                                  torch::kUInt8,
                                  &host_key,
                                  &host_region);
  host_key.fill_(255);

  torch::Tensor dev_l0 =
      torch::zeros({kBlockCount, kTokens, kRowBytes}, u8_dev);
  torch::Tensor dev_l1 =
      torch::zeros({kBlockCount, kTokens, kRowBytes}, u8_dev);
  torch::Tensor expected_l0 = torch::arange(kTokens, u8_host)
                                  .view({kTokens, 1})
                                  .expand({kTokens, kRowBytes})
                                  .contiguous();
  torch::Tensor expected_l1 = (expected_l0 + 50);
  dev_l0[0].copy_(expected_l0.to(device.unwrap()));
  dev_l1[0].copy_(expected_l1.to(device.unwrap()));
  ASSERT_EQ(compute_stream->synchronize(), 0);

  HostKVGroupLayout group;
  group.group_id = 67;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, dev_l0}}},
      HostKVLayerLayout{1, 1, {{KVCacheTensorRole::KEY, dev_l1}}},
  };
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{/*host_offset=*/kRowBytes,
                          /*device_offset=*/0,
                          /*bytes=*/kRowBytes,
                          /*write_host=*/true,
                          /*rows=*/kTokens,
                          /*host_stride=*/2 * kRowBytes}};

  CompactHostKVTransfer transfer(
      make_canonical_layout(
          /*num_layers=*/2, {std::move(group)}, device.unwrap()),
      device,
      *compute_stream,
      /*layer_copy_batches=*/2);

  ASSERT_TRUE(transfer.offload(HostKVRequest{{HostKVMapping{67, 2, 0}}}));
  EXPECT_TRUE(torch::equal(host_key[2][0].select(/*dim=*/1, 1), expected_l0));
  EXPECT_TRUE(torch::equal(host_key[2][1].select(/*dim=*/1, 1), expected_l1));
  EXPECT_TRUE(host_key.select(/*dim=*/3, 0).eq(255).all().item<bool>());

  HostKVLoadHandle handle = transfer.prepare_load();
  ASSERT_NE(handle.synchronizer, nullptr);
  ASSERT_TRUE(transfer.load(HostKVRequest{{HostKVMapping{67, 2, 3}}}, handle));
  ASSERT_TRUE(handle.synchronizer->synchronize_layer(/*layer_index=*/0));
  ASSERT_TRUE(handle.synchronizer->synchronize_layer(/*layer_index=*/1));
  EXPECT_TRUE(torch::equal(dev_l0[3].cpu(), expected_l0));
  EXPECT_TRUE(torch::equal(dev_l1[3].cpu(), expected_l1));
  transfer.drain();
}

}  // namespace
}  // namespace xllm
