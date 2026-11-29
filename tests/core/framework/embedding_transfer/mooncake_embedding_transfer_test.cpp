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

#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/platform/platform.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

TEST(MooncakeEmbeddingTransferTest, WriteWaitsForTerminalStatus) {
  using State = mooncake::TransferStatusEnum;
  using mooncake_embedding_internal::wait_for_writes;
  for (bool submitted : {true, false}) {
    SCOPED_TRACE(submitted);
    std::array<int32_t, 2> queries{};
    std::vector<std::pair<size_t, EmbeddingTargetWriteState>> results;
    size_t frees = 0;
    wait_for_writes(
        /*task_count=*/2,
        submitted,
        [&](size_t index) {
          // A rejected batch has no queryable completion.
          EXPECT_TRUE(submitted);
          EXPECT_EQ(frees, 0u);
          ++queries[index];
          if (index == 1) {
            return State::FAILED;
          }
          return queries[index] == 1 ? State::PENDING : State::COMPLETED;
        },
        [&](size_t index, EmbeddingTargetWriteState state) {
          EXPECT_EQ(frees, submitted && index == 0 ? 1u : 0u);
          results.emplace_back(index, state);
        },
        [&] {
          // A rejected batch completes every task before the release.
          EXPECT_EQ(results.size(), submitted ? 1u : 2u);
          ++frees;
          return true;
        });
    EXPECT_EQ(queries[0], submitted ? 2 : 0);
    EXPECT_EQ(queries[1], submitted ? 1 : 0);
    ASSERT_EQ(results.size(), 2u);
    if (submitted) {
      EXPECT_EQ(results[0],
                std::make_pair(size_t{1}, EmbeddingTargetWriteState::FAILED));
      EXPECT_EQ(
          results[1],
          std::make_pair(size_t{0}, EmbeddingTargetWriteState::SUCCEEDED));
    } else {
      EXPECT_EQ(results[0],
                std::make_pair(size_t{0}, EmbeddingTargetWriteState::FAILED));
      EXPECT_EQ(results[1],
                std::make_pair(size_t{1}, EmbeddingTargetWriteState::FAILED));
    }
    EXPECT_EQ(frees, 1u);
  }
}

TEST(MooncakeEmbeddingTransferTest, RegisteredStayPinnedWhileTransferLives) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto& core = MooncakeTransferEngineCore::get_instance();
  ScopeGuard shutdown([&core] { core.shutdown(); });
  const torch::Device device(Platform::type_torch(), /*device_index=*/0);
  auto transfer = MooncakeEmbeddingTransfer::open(/*listen_port=*/0, device);
  ASSERT_TRUE(transfer);
  auto slab = torch::empty({1024}, torch::dtype(torch::kUInt8).device(device));
  c10::weak_intrusive_ptr<c10::TensorImpl> storage(slab.getIntrusivePtr());
  auto registration = transfer->register_memory(slab);
  ASSERT_EQ(registration.error_code, 0);
  ASSERT_TRUE(registration.owner);

  // Peers may write into registered storage, so it outlives the slab tensor
  // until the transfer and every registration owner are gone.
  slab.reset();
  transfer.reset();
  EXPECT_FALSE(storage.expired());
  registration.owner.reset();
  EXPECT_TRUE(storage.expired());
}

}  // namespace
}  // namespace xllm
