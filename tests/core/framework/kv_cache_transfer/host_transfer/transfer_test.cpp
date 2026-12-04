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

#include "framework/kv_cache_transfer/host_transfer/transfer.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "framework/kv_cache_transfer/host_transfer/layout.h"
#include "framework/kv_cache_transfer/host_transfer/transfer_utils.h"
#include "platform/device.h"
#include "platform/layer_synchronizer.h"

namespace xllm {
namespace {

class TestSynchronizer final : public LayerSynchronizer {
 public:
  explicit TestSynchronizer(uint32_t size) : size_(size) {}

  bool synchronize_layer(int64_t /*layer_index*/) override { return true; }
  bool record_stream(int64_t layer_index, Stream* /*stream*/) override {
    recorded_.emplace_back(layer_index);
    return true;
  }
  void abort() override { aborted_ = true; }
  uint32_t size() const override { return size_; }
  bool aborted() const { return aborted_; }
  const std::vector<int64_t>& recorded() const { return recorded_; }

 private:
  uint32_t size_ = 0;
  bool aborted_ = false;
  std::vector<int64_t> recorded_;
};

HostKVLayout make_layout() {
  std::vector<HostKVGroupLayout> groups;
  groups.reserve(2);
  for (int32_t group_id : {3, 7}) {
    HostKVGroupLayout group;
    group.group_id = group_id;
    torch::Tensor host =
        torch::zeros({2, 1, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    group.role_block_regions[KVCacheTensorRole::KEY] = {HostCacheCopyRegion{
        0, 0, static_cast<size_t>(host[0][0].nbytes()), true, 1, 0}};
    group.host_roles.emplace(KVCacheTensorRole::KEY, std::move(host));
    group.layers.emplace_back(HostKVLayerLayout{
        0,
        0,
        {{KVCacheTensorRole::KEY,
          torch::zeros({2, 2},
                       torch::TensorOptions().dtype(torch::kFloat32))}}});
    groups.emplace_back(std::move(group));
  }
  return HostKVLayout(
      /*num_layers=*/1, std::move(groups), torch::Device(torch::kCPU));
}

class TestHostKVTransfer final : public HostKVTransfer {
 public:
  TestHostKVTransfer() : HostKVTransfer(make_layout()) {}

  HostKVLoadHandle prepare_load(bool draft = false) override {
    return {std::make_shared<TestSynchronizer>(
                /*size=*/1 + static_cast<uint32_t>(draft)),
            /*layers_per_event=*/1};
  }

  void drain() override { drained_ = true; }

  uint32_t load_calls() const { return load_calls_; }
  uint32_t offload_calls() const { return offload_calls_; }
  bool drained() const { return drained_; }
  void fail_load() { load_success_ = false; }

 protected:
  uint32_t load_event_count() const override { return 1; }
  uint32_t layers_per_event() const override { return 1; }

  bool load_impl(const HostKVRequest& /*request*/,
                 const HostKVLoadHandle& /*handle*/) override {
    ++load_calls_;
    return load_success_;
  }

  bool offload_impl(const HostKVRequest& /*request*/) override {
    ++offload_calls_;
    return true;
  }

 private:
  uint32_t load_calls_ = 0;
  uint32_t offload_calls_ = 0;
  bool drained_ = false;
  bool load_success_ = true;
};

TEST(HostKVTransferTest, RejectsInvalidRequestsBeforeSubmission) {
  TestHostKVTransfer transfer;
  HostKVLoadHandle handle = transfer.prepare_load();

  EXPECT_FALSE(transfer.load(HostKVRequest{}, handle));
  EXPECT_FALSE(transfer.offload(HostKVRequest{}));
  EXPECT_FALSE(transfer.load(HostKVRequest{{HostKVMapping{99, 0, 0}}}, handle));
  EXPECT_FALSE(transfer.load(HostKVRequest{{HostKVMapping{3, -1, 0}}}, handle));
  EXPECT_FALSE(transfer.offload(HostKVRequest{{HostKVMapping{3, 0, -1}}}));
  EXPECT_FALSE(transfer.offload(HostKVRequest{{HostKVMapping{3, 2, 0}}}));
  EXPECT_FALSE(transfer.load(HostKVRequest{{HostKVMapping{3, 0, 2}}}, handle));
  EXPECT_EQ(transfer.load_calls(), 0U);
  EXPECT_EQ(transfer.offload_calls(), 0U);
}

TEST(HostKVTransferUtilsTest, GetsLayersPerEventForRequestedBatchCount) {
  EXPECT_EQ(get_layers_per_event(/*num_layers=*/7, /*requested_batches=*/0),
            7U);
  EXPECT_EQ(get_layers_per_event(/*num_layers=*/7, /*requested_batches=*/1),
            7U);
  EXPECT_EQ(get_layers_per_event(/*num_layers=*/7, /*requested_batches=*/3),
            2U);
  EXPECT_EQ(get_layers_per_event(/*num_layers=*/7, /*requested_batches=*/7),
            1U);
  EXPECT_EQ(get_layers_per_event(/*num_layers=*/7, /*requested_batches=*/9),
            1U);
  EXPECT_DEATH(get_layers_per_event(/*num_layers=*/0, /*requested_batches=*/1),
               "layer count must be positive");
}

TEST(HostKVTransferUtilsTest, BuildsRangesIncludingPartialTail) {
  const std::vector<LayerRange> ranges =
      build_layer_ranges(/*num_layers=*/7, /*layers_per_event=*/2);

  ASSERT_EQ(ranges.size(), 4U);
  EXPECT_EQ(ranges[0].begin, 0);
  EXPECT_EQ(ranges[0].end, 2);
  EXPECT_EQ(ranges[1].begin, 2);
  EXPECT_EQ(ranges[1].end, 4);
  EXPECT_EQ(ranges[2].begin, 4);
  EXPECT_EQ(ranges[2].end, 6);
  EXPECT_EQ(ranges[3].begin, 6);
  EXPECT_EQ(ranges[3].end, 7);
}

TEST(HostKVTransferUtilsTest, GroupsInOrderAndPreservesMappingOrder) {
  const HostKVRequest request{
      {HostKVMapping{7, 3, 1}, HostKVMapping{3, 4, 0}, HostKVMapping{7, 2, 0}}};

  const GroupedHostKVMappings grouped = group_mappings(request.target_mappings);

  ASSERT_EQ(grouped.size(), 2U);
  auto group_it = grouped.begin();
  EXPECT_EQ(group_it->first, 3);
  ASSERT_EQ(group_it->second.size(), 1U);
  EXPECT_EQ(group_it->second[0].host_block_id, 4);
  ++group_it;
  EXPECT_EQ(group_it->first, 7);
  ASSERT_EQ(group_it->second.size(), 2U);
  EXPECT_EQ(group_it->second[0].host_block_id, 3);
  EXPECT_EQ(group_it->second[1].host_block_id, 2);
}

TEST(HostKVTransferTest, EnforcesDirectionScopedDestinations) {
  TestHostKVTransfer transfer;
  HostKVLoadHandle handle = transfer.prepare_load();

  EXPECT_FALSE(transfer.load(
      HostKVRequest{{HostKVMapping{3, 0, 1}, HostKVMapping{3, 1, 1}}}, handle));
  EXPECT_FALSE(transfer.offload(
      HostKVRequest{{HostKVMapping{3, 1, 0}, HostKVMapping{3, 1, 1}}}));

  const HostKVRequest distinct_groups{{HostKVMapping{3, 0, 1}},
                                      {HostKVMapping{7, 0, 1}}};
  HostKVLoadHandle incomplete_handle = transfer.prepare_load();
  EXPECT_FALSE(transfer.load(distinct_groups, incomplete_handle));
  const std::shared_ptr<TestSynchronizer> incomplete_synchronizer =
      std::static_pointer_cast<TestSynchronizer>(
          incomplete_handle.synchronizer);
  EXPECT_TRUE(incomplete_synchronizer->aborted());

  HostKVLoadHandle composite_handle = transfer.prepare_load(/*draft=*/true);
  EXPECT_TRUE(transfer.load(distinct_groups, composite_handle));
  EXPECT_TRUE(transfer.offload(distinct_groups));
  EXPECT_EQ(transfer.load_calls(), 1U);
  EXPECT_EQ(transfer.offload_calls(), 1U);
}

TEST(HostKVTransferTest, RejectsInvalidLoadHandleAndAbortsIt) {
  TestHostKVTransfer transfer;
  const HostKVRequest request{{HostKVMapping{3, 0, 1}}};

  HostKVLoadHandle empty_handle;
  EXPECT_FALSE(transfer.load(request, empty_handle));

  auto wrong_size = std::make_shared<TestSynchronizer>(/*size=*/2);
  EXPECT_FALSE(transfer.load(request, {wrong_size, /*layers_per_event=*/1}));
  EXPECT_TRUE(wrong_size->aborted());

  auto wrong_granularity = std::make_shared<TestSynchronizer>(/*size=*/1);
  EXPECT_FALSE(
      transfer.load(request, {wrong_granularity, /*layers_per_event=*/2}));
  EXPECT_TRUE(wrong_granularity->aborted());
  EXPECT_EQ(transfer.load_calls(), 0U);
}

TEST(HostKVTransferTest, AbortsHandleWhenStrategySubmissionFails) {
  TestHostKVTransfer transfer;
  transfer.fail_load();
  auto synchronizer = std::make_shared<TestSynchronizer>(/*size=*/1);

  EXPECT_FALSE(transfer.load(HostKVRequest{{HostKVMapping{3, 0, 1}}},
                             {synchronizer, /*layers_per_event=*/1}));
  EXPECT_TRUE(synchronizer->aborted());
}

TEST(HostKVTransferUtilsTest, ClassifiesHostBlockAccessModes) {
  const std::vector<HostCacheCopyRegion> full_region = {
      HostCacheCopyRegion{0, 0, 64, /*write_host=*/true, /*rows=*/1, 0}};
  const HostBlockAccessPlan canonical_full = classify_host_block_access(
      /*host_layer_bytes=*/64,
      /*device_block_bytes=*/64,
      full_region,
      /*is_load=*/false);
  EXPECT_EQ(canonical_full.mode, HostBlockAccessMode::FULL_BLOCK_DIRECT);
  EXPECT_EQ(canonical_full.bytes, 64U);

  const std::vector<HostCacheCopyRegion> read_only_region = {
      HostCacheCopyRegion{0, 0, 64, /*write_host=*/false, /*rows=*/1, 0}};
  EXPECT_EQ(classify_host_block_access(64, 64, read_only_region, true).mode,
            HostBlockAccessMode::FULL_BLOCK_DIRECT);
  EXPECT_EQ(classify_host_block_access(64, 64, read_only_region, false).mode,
            HostBlockAccessMode::NONE);

  const std::vector<HostCacheCopyRegion> single_slice = {
      HostCacheCopyRegion{64, 0, 64, /*write_host=*/true, /*rows=*/1, 0}};
  const HostBlockAccessPlan slice_plan = classify_host_block_access(
      /*host_layer_bytes=*/128,
      /*device_block_bytes=*/64,
      single_slice,
      /*is_load=*/true);
  EXPECT_EQ(slice_plan.mode, HostBlockAccessMode::SINGLE_SLICE_DIRECT);
  EXPECT_EQ(slice_plan.host_offset, 64U);
  EXPECT_EQ(slice_plan.device_offset, 0U);
  EXPECT_EQ(slice_plan.bytes, 64U);

  const std::vector<HostCacheCopyRegion> partial_device_slice = {
      HostCacheCopyRegion{32, 16, 16, /*write_host=*/true, /*rows=*/1, 0}};
  EXPECT_EQ(
      classify_host_block_access(128, 32, partial_device_slice, true).mode,
      HostBlockAccessMode::STAGED_REGIONS);

  const std::vector<HostCacheCopyRegion> mixed_replica = {
      HostCacheCopyRegion{32, 0, 32, /*write_host=*/true, /*rows=*/1, 0},
      HostCacheCopyRegion{96, 32, 32, /*write_host=*/false, /*rows=*/1, 0},
  };
  EXPECT_EQ(classify_host_block_access(128, 64, mixed_replica, true).mode,
            HostBlockAccessMode::STAGED_REGIONS);
  const HostBlockAccessPlan offload_mixed =
      classify_host_block_access(128, 64, mixed_replica, false);
  EXPECT_EQ(offload_mixed.mode, HostBlockAccessMode::SINGLE_SLICE_DIRECT);
  EXPECT_EQ(offload_mixed.host_offset, 32U);
  EXPECT_EQ(offload_mixed.device_offset, 0U);
  EXPECT_EQ(offload_mixed.bytes, 32U);

  const std::vector<HostCacheCopyRegion> strided = {
      HostCacheCopyRegion{16, 0, 16, /*write_host=*/true, /*rows=*/4, 32}};
  EXPECT_EQ(classify_host_block_access(128, 64, strided, true).mode,
            HostBlockAccessMode::STAGED_REGIONS);
  EXPECT_EQ(classify_host_block_access(128, 64, strided, false).mode,
            HostBlockAccessMode::STAGED_REGIONS);
}

class RecordingChildTransfer final : public HostKVTransfer {
 public:
  RecordingChildTransfer(HostKVLayout layout,
                         uint32_t event_count,
                         uint32_t layers_per_event)
      : HostKVTransfer(std::move(layout)),
        event_count_(event_count),
        layers_per_event_(layers_per_event) {}

  HostKVLoadHandle prepare_load(bool draft = false) override {
    HostKVLoadHandle handle{std::make_shared<TestSynchronizer>(
                                event_count_ + static_cast<uint32_t>(draft)),
                            layers_per_event_};
    if (draft) {
      handle.draft_event_index = event_count_;
    }
    return handle;
  }

  void drain() override { drained_ = true; }

  uint32_t load_calls() const { return load_calls_; }
  uint32_t offload_calls() const { return offload_calls_; }
  bool drained() const { return drained_; }

 protected:
  uint32_t load_event_count() const override { return event_count_; }
  uint32_t layers_per_event() const override { return layers_per_event_; }

  bool load_impl(const HostKVRequest& request,
                 const HostKVLoadHandle& handle) override {
    ++load_calls_;
    for (uint32_t index = 0; index < event_count_; ++index) {
      if (!handle.synchronizer->record_stream(static_cast<int64_t>(index),
                                              /*stream=*/nullptr)) {
        return false;
      }
    }
    if (!request.draft_mappings.empty() &&
        !handle.synchronizer->record_stream(static_cast<int64_t>(event_count_),
                                            /*stream=*/nullptr)) {
      return false;
    }
    return true;
  }

  bool load_draft_impl(const std::vector<HostKVMapping>& /*draft_mappings*/,
                       const std::shared_ptr<LayerSynchronizer>& synchronizer,
                       uint32_t draft_event_index) override {
    ++load_calls_;
    return synchronizer->record_stream(static_cast<int64_t>(draft_event_index),
                                       /*stream=*/nullptr);
  }

  bool offload_impl(const HostKVRequest& /*request*/) override {
    ++offload_calls_;
    return true;
  }

 private:
  uint32_t event_count_ = 1;
  uint32_t layers_per_event_ = 1;
  uint32_t load_calls_ = 0;
  uint32_t offload_calls_ = 0;
  bool drained_ = false;
};

HostKVLayout make_single_group_cpu_layout(int32_t group_id,
                                          int64_t num_layers,
                                          torch::Tensor host_tensor,
                                          torch::Tensor device_tensor) {
  HostKVGroupLayout group;
  group.group_id = group_id;
  group.role_block_regions[KVCacheTensorRole::KEY] = {HostCacheCopyRegion{
      0, 0, static_cast<size_t>(host_tensor[0][0].nbytes()), true, 1, 0}};
  group.host_roles.emplace(KVCacheTensorRole::KEY, std::move(host_tensor));
  group.layers.reserve(static_cast<size_t>(num_layers));
  for (int64_t l = 0; l < num_layers; ++l) {
    group.layers.emplace_back(
        HostKVLayerLayout{l, l, {{KVCacheTensorRole::KEY, device_tensor}}});
  }
  return HostKVLayout(
      num_layers, {std::move(group)}, torch::Device(torch::kCPU));
}

TEST(HostToHostKVTransferTest,
     RoundTripsCanonicalShardAndRespectsRestoreOwner) {
  const torch::TensorOptions u8 =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
  torch::Tensor host_key = torch::full({2, 2, 2, 2, 4}, 255, u8);
  torch::Tensor dev_l0 = torch::zeros({2, 2, 4}, u8);
  torch::Tensor dev_l1 = torch::zeros({2, 2, 4}, u8);
  dev_l0[0].fill_(11);
  dev_l1[0].fill_(22);

  HostKVGroupLayout group;
  group.group_id = 10;
  group.host_roles.emplace(KVCacheTensorRole::KEY, host_key);
  group.layers = {
      HostKVLayerLayout{0, 0, {{KVCacheTensorRole::KEY, dev_l0}}},
      HostKVLayerLayout{1, 1, {{KVCacheTensorRole::KEY, dev_l1}}},
  };
  group.role_block_regions[KVCacheTensorRole::KEY] = {
      HostCacheCopyRegion{4, 0, 4, /*write_host=*/true, /*rows=*/2, 8}};

  Device cpu_device(torch::Device(torch::kCPU));
  std::unique_ptr<HostKVTransfer> owner_transfer =
      create_host_to_host_kv_transfer(
          HostKVLayout(/*num_layers=*/2, {group}, torch::Device(torch::kCPU)),
          cpu_device,
          /*restore_owner=*/true);

  ASSERT_TRUE(
      owner_transfer->offload(HostKVRequest{{HostKVMapping{10, 1, 0}}}));
  EXPECT_TRUE(host_key[1][0].select(/*dim=*/1, 1).eq(11).all().item<bool>());
  EXPECT_TRUE(host_key[1][1].select(/*dim=*/1, 1).eq(22).all().item<bool>());
  EXPECT_TRUE(host_key.select(/*dim=*/3, 0).eq(255).all().item<bool>());

  auto owner_sync = std::make_shared<TestSynchronizer>(/*size=*/1);
  ASSERT_TRUE(owner_transfer->load(HostKVRequest{{HostKVMapping{10, 1, 1}}},
                                   {owner_sync, /*layers_per_event=*/2}));
  EXPECT_EQ(owner_sync->recorded(), (std::vector<int64_t>{0}));
  EXPECT_TRUE(dev_l0[1].eq(11).all().item<bool>());
  EXPECT_TRUE(dev_l1[1].eq(22).all().item<bool>());

  dev_l0[1].zero_();
  dev_l1[1].zero_();
  std::unique_ptr<HostKVTransfer> non_owner_transfer =
      create_host_to_host_kv_transfer(
          HostKVLayout(/*num_layers=*/2, {group}, torch::Device(torch::kCPU)),
          cpu_device,
          /*restore_owner=*/false);
  auto non_owner_sync = std::make_shared<TestSynchronizer>(/*size=*/1);
  ASSERT_TRUE(
      non_owner_transfer->load(HostKVRequest{{HostKVMapping{10, 1, 1}}},
                               {non_owner_sync, /*layers_per_event=*/2}));
  EXPECT_EQ(non_owner_sync->recorded(), (std::vector<int64_t>{0}));
  EXPECT_TRUE(dev_l0[1].eq(0).all().item<bool>());
  EXPECT_TRUE(dev_l1[1].eq(0).all().item<bool>());
}

TEST(CompositeHostKVTransferTest, RoutesTargetAndDraftIndependently) {
  const torch::TensorOptions f32 =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  torch::Tensor target_host = torch::zeros({2, 4, 2}, f32);
  torch::Tensor target_dev = torch::full({2, 2}, 5.0F, f32);
  torch::Tensor draft_host = torch::zeros({2, 1, 2}, f32);
  torch::Tensor draft_dev = torch::full({2, 2}, 9.0F, f32);

  Device cpu_device(torch::Device(torch::kCPU));
  std::unique_ptr<HostKVTransfer> target = create_host_to_host_kv_transfer(
      make_single_group_cpu_layout(
          1, /*num_layers=*/4, target_host, target_dev),
      cpu_device,
      /*restore_owner=*/true);
  auto draft = std::make_unique<RecordingChildTransfer>(
      make_single_group_cpu_layout(2, /*num_layers=*/1, draft_host, draft_dev),
      /*event_count=*/3,
      /*layers_per_event=*/1);
  RecordingChildTransfer* draft_ptr = draft.get();

  std::unique_ptr<HostKVTransfer> composite =
      create_composite_host_kv_transfer(std::move(target), std::move(draft));

  // Rejects unknown group in draft before invoking either child.
  EXPECT_FALSE(composite->offload(
      HostKVRequest{{HostKVMapping{1, 0, 0}}, {HostKVMapping{99, 0, 0}}}));
  EXPECT_EQ(draft_ptr->offload_calls(), 0U);
  EXPECT_TRUE(target_host[0].eq(0.0F).all().item<bool>());

  // Offload routes target to H2H and draft to child transfer.
  ASSERT_TRUE(composite->offload(
      HostKVRequest{{HostKVMapping{1, 1, 0}}, {HostKVMapping{2, 0, 1}}}));
  EXPECT_TRUE(target_host[1].eq(5.0F).all().item<bool>());
  EXPECT_EQ(draft_ptr->offload_calls(), 1U);

  // Target + Draft load records target event 0 and draft event 1.
  target_dev[1].zero_();
  auto both_sync = std::make_shared<TestSynchronizer>(/*size=*/2);
  ASSERT_TRUE(composite->load(
      HostKVRequest{{HostKVMapping{1, 1, 1}}, {HostKVMapping{2, 0, 1}}},
      {both_sync, /*layers_per_event=*/4, /*draft_event_index=*/1U}));
  EXPECT_EQ(both_sync->recorded(), (std::vector<int64_t>{0, 1}));
  EXPECT_TRUE(target_dev[1].eq(5.0F).all().item<bool>());
  EXPECT_EQ(draft_ptr->load_calls(), 1U);

  // Target-only load does not invoke draft transfer.
  auto target_only_sync = std::make_shared<TestSynchronizer>(/*size=*/1);
  ASSERT_TRUE(composite->load(HostKVRequest{{HostKVMapping{1, 1, 1}}},
                              {target_only_sync, /*layers_per_event=*/4}));
  EXPECT_EQ(target_only_sync->recorded(), (std::vector<int64_t>{0}));
  EXPECT_EQ(draft_ptr->load_calls(), 1U);

  // Draft-only load still signals target event 0 and draft event 1.
  auto draft_only_sync = std::make_shared<TestSynchronizer>(/*size=*/2);
  ASSERT_TRUE(composite->load(
      HostKVRequest{{}, {HostKVMapping{2, 0, 1}}},
      {draft_only_sync, /*layers_per_event=*/4, /*draft_event_index=*/1U}));
  EXPECT_EQ(draft_only_sync->recorded(), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(draft_ptr->load_calls(), 2U);

  composite->drain();
  EXPECT_TRUE(draft_ptr->drained());
}

}  // namespace
}  // namespace xllm
