/* Copyright 2026 The xLLM Authors.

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

#include "framework/embedding_transfer/embedding_receive_pool.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/util/scope_guard.h"

namespace xllm {
namespace {

XXH3Key hash_key(uint8_t seed) {
  XXH3Key key;
  key.data[0] = seed;
  return key;
}

// Every fixture item is a single float32 column, so bytes determine rows.
constexpr int64_t kColumns = 1;
constexpr auto kDtype = torch::kFloat32;

EmbeddingReceiveItem embedding(int64_t bytes = 16, uint8_t seed = 0) {
  return {.mm_item_index = 0, .mm_hash = hash_key(seed), .rows = bytes / 4};
}

EmbeddingTargetReport succeeded(const std::string& request_uid,
                                uint32_t mm_item_index,
                                uint32_t rank = 0) {
  return {.identity = {request_uid, mm_item_index},
          .rank = rank,
          .write_state = EmbeddingTargetWriteState::SUCCEEDED};
}

EmbeddingTargetAck apply_report(EmbeddingReceivePool& receiver,
                                const EmbeddingTargetReport& report) {
  const std::span<const EmbeddingTargetReport> reports(&report, 1);
  return receiver.report_batch(reports).front();
}

class EmbeddingReceivePoolTest : public ::testing::Test {
 protected:
  // Any future wall-clock instant works: the pool only compares it against
  // "now" to decide whether a late Prepare is fenced.
  const int64_t deadline_ =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch() +
          std::chrono::seconds(15))
          .count();

  void prepare_readable(EmbeddingReceivePool& receiver,
                        const std::string& uid,
                        const std::vector<EmbeddingReceiveItem>& items,
                        EmbeddingReceivePreparation& prepared) {
    prepared = receiver.prepare(uid, /*attach_id=*/uid, deadline_, items);
    ASSERT_TRUE(prepared.status.ok());
    ASSERT_EQ(prepared.targets.size(), items.size());
    for (size_t index = 0; index < items.size(); ++index) {
      const uint32_t mm_item_index = items[index].mm_item_index;
      const auto source = torch::zeros({items[index].rows, kColumns}, kDtype);
      const auto& target = prepared.targets[index];
      ASSERT_EQ(source.nbytes(), target.length);
      std::memcpy(reinterpret_cast<void*>(target.address),
                  source.data_ptr(),
                  source.nbytes());
      const auto ack =
          apply_report(receiver, succeeded(uid, mm_item_index, target.rank));
      ASSERT_EQ(ack.write_state, EmbeddingTargetWriteState::SUCCEEDED);
    }
  }

  void expect_pool_full(EmbeddingReceivePool& receiver) {
    const auto rejected =
        receiver.prepare("probe", "probe", deadline_, {embedding(4)});
    EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_TRUE(rejected.targets.empty());
    if (rejected.status.ok()) {
      EXPECT_TRUE(
          receiver.finish("probe", deadline_, std::array<uint32_t, 1>{0}));
    }
  }
};

EmbeddingReceivePool::Options pool_options(int64_t bytes) {
  EmbeddingReceivePool::Options options;
  options.slab.capacity_bytes = bytes;
  options.open_memory = [](RegisteredSlabPool::Options& slab,
                           std::string& /*endpoint*/) {
    slab.register_memory = [](const torch::Tensor& storage) {
      return RegisteredSlabPool::RegistrationResult{
          .owner = std::make_shared<torch::Tensor>(storage)};
    };
    return true;
  };
  options.record_release_event = [] {
    return [] { return StreamEventQueryStatus::COMPLETE; };
  };
  return options;
}

std::vector<std::optional<torch::Tensor>> acquire(
    EmbeddingReceivePool& receiver,
    std::span<const EmbeddingReceivePool::Acquisition> acquisitions) {
  return receiver.acquire_received_embeddings(acquisitions);
}

TEST_F(EmbeddingReceivePoolTest, AcquiresBatchInRequestAndItemOrder) {
  EmbeddingReceivePool receiver(pool_options(256));
  ASSERT_TRUE(receiver.init(kColumns, kDtype));
  auto later_item = embedding(16, 2);
  later_item.mm_item_index = 7;
  const std::string first_uid = "prefill-request-17";
  const std::string second_uid = "prefill-request-18";
  EmbeddingReceivePreparation first, second;
  ASSERT_NO_FATAL_FAILURE(prepare_readable(
      receiver, first_uid, {embedding(16, 1), later_item}, first));
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, second_uid, {embedding(16, 3)}, second));
  EXPECT_NE(first.targets[0].address, second.targets[0].address);
  {
    const std::array acquisitions{
        EmbeddingReceivePool::Acquisition{second_uid, 0},
        EmbeddingReceivePool::Acquisition{first_uid, 7},
        EmbeddingReceivePool::Acquisition{first_uid, 0}};
    const auto tensors = receiver.acquire_received_embeddings(acquisitions);
    ASSERT_EQ(tensors.size(), 3u);
    ASSERT_TRUE(tensors[0].has_value());
    ASSERT_TRUE(tensors[1].has_value());
    ASSERT_TRUE(tensors[2].has_value());
    EXPECT_EQ(reinterpret_cast<uint64_t>(tensors[0]->data_ptr()),
              second.targets[0].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(tensors[1]->data_ptr()),
              first.targets[1].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(tensors[2]->data_ptr()),
              first.targets[0].address);
  }
  EXPECT_TRUE(receiver.finish(first_uid, deadline_, {}));
  EXPECT_TRUE(receiver.finish(first_uid, deadline_, {}));
  EXPECT_EQ(
      acquire(receiver,
              std::array{EmbeddingReceivePool::Acquisition{second_uid, 0}})
          .size(),
      1u);
  EXPECT_TRUE(receiver.finish(second_uid, deadline_, {}));
}

TEST_F(EmbeddingReceivePoolTest,
       FinalAliasWaitsForConsumerEventBeforeRangeReuse) {
  auto event_status = std::make_shared<std::atomic<StreamEventQueryStatus>>(
      StreamEventQueryStatus::PENDING);
  auto options = pool_options(16);
  options.record_release_event = [event_status] {
    return [event_status] { return event_status->load(); };
  };
  EmbeddingReceivePool receiver(std::move(options));
  ASSERT_TRUE(receiver.init(kColumns, kDtype));
  ScopeGuard complete(
      [&] { event_status->store(StreamEventQueryStatus::COMPLETE); });
  constexpr char kRequest[] = "prefill-request";
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kRequest, {embedding()}, prepared));
  const std::array acquisition{EmbeddingReceivePool::Acquisition{kRequest, 0}};
  auto acquired = acquire(receiver, acquisition);
  ASSERT_EQ(acquired.size(), 1u);
  ASSERT_TRUE(acquired.front().has_value());
  auto view = std::move(*acquired.front());
  ASSERT_TRUE(view.defined());
  auto alias = view.slice(0, 0, 4);
  EXPECT_EQ(reinterpret_cast<uint64_t>(view.data_ptr()),
            prepared.targets.front().address);
  EXPECT_TRUE(receiver.finish(kRequest, deadline_, {}));
  view = torch::Tensor();
  expect_pool_full(receiver);
  alias = torch::Tensor();
  expect_pool_full(receiver);
  event_status->store(StreamEventQueryStatus::COMPLETE);
  constexpr char kReused[] = "reused-prefill-request";
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kReused, {embedding()}, reused));
  EXPECT_EQ(reused.targets.front().address, prepared.targets.front().address);
  expect_pool_full(receiver);
  EXPECT_TRUE(receiver.finish(kReused, deadline_, {}));
  receiver.shutdown(std::chrono::seconds(3));
}

TEST_F(EmbeddingReceivePoolTest, FinishKeepsRangeUntilWriteEnds) {
  EmbeddingReceivePool receiver(pool_options(16));
  ASSERT_TRUE(receiver.init(kColumns, kDtype));
  const std::vector<EmbeddingReceiveItem> tensors = {
      {.mm_item_index = 0, .rows = 4}};
  const std::string first = "prefill-request-1";
  const std::string next = "prefill-request-2";

  ASSERT_TRUE(receiver.prepare(first, first, deadline_, tensors).status.ok());
  const bool pending = receiver.finish(first, deadline_, {});
  EXPECT_FALSE(pending);
  const auto rejected = receiver.prepare(next, next, deadline_, tensors);
  EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_FALSE(rejected.may_hold_allocation);

  const auto ack =
      apply_report(receiver, succeeded(first, /*mm_item_index=*/0));
  EXPECT_EQ(ack.write_state, EmbeddingTargetWriteState::SUCCEEDED);
  EXPECT_TRUE(receiver.finish(first, deadline_, {}));
  EXPECT_TRUE(receiver.prepare(next, next, deadline_, tensors).status.ok());
  EXPECT_TRUE(receiver.finish(next, deadline_, std::array<uint32_t, 1>{0}));
}

TEST_F(EmbeddingReceivePoolTest, InvalidManifestHoldsNoAllocation) {
  EmbeddingReceivePool receiver(pool_options(64));
  ASSERT_TRUE(receiver.init(kColumns, kDtype));
  const auto empty =
      receiver.prepare("empty-manifest", "empty-manifest", deadline_, {});
  EXPECT_EQ(empty.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(empty.may_hold_allocation);
  const auto duplicate = receiver.prepare("duplicate-index",
                                          "duplicate-index",
                                          deadline_,
                                          {embedding(), embedding()});
  EXPECT_EQ(duplicate.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(duplicate.may_hold_allocation);
}

}  // namespace
}  // namespace xllm
