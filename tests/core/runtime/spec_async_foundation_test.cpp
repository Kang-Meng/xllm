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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <limits>
#include <vector>

#include "core/framework/speculative/embedding_cache.h"
#include "core/runtime/draft_model_spec_worker_impl.h"
#include "core/runtime/executor_impl.h"

namespace xllm {
namespace {

class DraftModelSpecWorkerTestPeer : public DraftModelSpecWorkerImpl {
 public:
  using DraftModelSpecWorkerImpl::build_pending_batch_mapping;
  using DraftModelSpecWorkerImpl::dp_kv_block_headroom_sufficient;
  using DraftModelSpecWorkerImpl::dp_spec_async_flags_clear;
  using DraftModelSpecWorkerImpl::is_dp_spec_async_eligible;
  using DraftModelSpecWorkerImpl::PendingBatchMapping;
  using DraftModelSpecWorkerImpl::PriorStepDeviceState;
};

class DummyExecutorImpl final : public ExecutorImpl {
 public:
  ModelOutput run(const torch::Tensor& /*tokens*/,
                  const torch::Tensor& /*positions*/,
                  std::vector<KVCache>& /*kv_caches*/,
                  ModelParams& /*params*/) override {
    return {};
  }
};

ForwardInput make_decode_dp_input(std::vector<int32_t> token_counts,
                                  std::vector<int32_t> dp_is_decode,
                                  std::vector<int32_t> kv_max_seq_lens,
                                  std::vector<int32_t> headroom,
                                  std::vector<uint32_t> flags) {
  ForwardInput input;
  input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  input.input_params.meta.q_max_seq_len = 1;
  input.input_params.meta.num_sequences =
      token_counts.empty() ? 0 : token_counts[0];
  auto& parallel = input.input_params.parallel;
  parallel.dp_global_token_nums = token_counts;
  parallel.raw_dp_global_token_nums = std::move(token_counts);
  parallel.dp_is_decode = std::move(dp_is_decode);
  parallel.dp_global_kv_max_seq_lens = std::move(kv_max_seq_lens);
  parallel.dp_global_kv_block_headroom = std::move(headroom);
  parallel.dp_global_spec_async_flags = std::move(flags);
  return input;
}

TEST(SpecAsyncFoundationTest, DefaultExecutorCapabilityRequiresHostKvLengths) {
  DummyExecutorImpl executor;
  EXPECT_FALSE(executor.supports_device_only_decode_inputs());
  EXPECT_TRUE(executor.requires_host_kv_lengths());
}

TEST(SpecAsyncFoundationTest, MultiDpBitmaskAndHeadroomGuardsAreSymmetric) {
  const auto kMax = std::numeric_limits<int32_t>::max();
  // DP0 active decode, DP1 empty rank -> eligible when headroom >= 15.
  ForwardInput ok =
      make_decode_dp_input({2, 0},
                           {1, 1},
                           {100, 0},
                           {16, kMax},
                           {kSpecAsyncBlockNone, kSpecAsyncBlockNone});
  EXPECT_TRUE(DraftModelSpecWorkerTestPeer::is_dp_spec_async_eligible(
      ok, /*required_kv_headroom=*/15, /*max_position=*/4096, /*margin=*/16));

  // Insufficient headroom on DP1 blocks all ranks.
  ForwardInput low_headroom =
      make_decode_dp_input({2, 1},
                           {1, 1},
                           {100, 100},
                           {32, 14},
                           {kSpecAsyncBlockNone, kSpecAsyncBlockNone});
  EXPECT_FALSE(DraftModelSpecWorkerTestPeer::is_dp_spec_async_eligible(
      low_headroom,
      /*required_kv_headroom=*/15,
      /*max_position=*/4096,
      /*margin=*/16));

  // Any non-zero block flag on any DP rank blocks all ranks by default.
  ForwardInput json_blocked = make_decode_dp_input(
      {2, 1},
      {1, 1},
      {100, 100},
      {32, 32},
      {kSpecAsyncBlockNone, kSpecAsyncBlockJsonObjectActive});
  EXPECT_FALSE(
      DraftModelSpecWorkerTestPeer::dp_spec_async_flags_clear(json_blocked));
  EXPECT_FALSE(DraftModelSpecWorkerTestPeer::is_dp_spec_async_eligible(
      json_blocked,
      /*required_kv_headroom=*/15,
      /*max_position=*/4096,
      /*margin=*/16));
  // Explicit allowed_flags_mask can selectively opt in when supported.
  EXPECT_TRUE(DraftModelSpecWorkerTestPeer::dp_spec_async_flags_clear(
      json_blocked, kSpecAsyncBlockJsonObjectActive));
}

TEST(SpecAsyncFoundationTest,
     BuildPendingBatchMappingHandlesThreeSequenceStates) {
  EmbeddingCache cache(/*total_nums=*/8);
  // Request C just finished prefill and wrote its first token into
  // EmbeddingCache.
  const std::vector<int64_t> prefill_tokens = {777};
  cache.write_prefill_target_context(
      /*embedding_ids=*/{3},
      /*request_ids=*/{"req-prefill"},
      /*next_tokens=*/Slice<int64_t>(prefill_tokens));

  DraftModelSpecWorkerTestPeer::PriorStepDeviceState prior;
  prior.request_ids = {"req-a", "req-b"};
  prior.embedding_ids = {1, 2};

  // Step N contains:
  //   row 0: req-b (State B: continuing decode, reordered from prior row 1)
  //   row 1: req-paused (State A: host token >= 0, paused & resumed)
  //   row 2: req-prefill (State C: token < 0, newly joined from prefill)
  ForwardInput step_n;
  step_n.input_params.meta.num_sequences = 3;
  step_n.input_params.embedding.request_ids = {
      "req-b", "req-paused", "req-prefill"};
  step_n.input_params.embedding.embedding_ids = {2, 4, 3};
  step_n.token_ids_host = torch::tensor({-1, 555, -1}, torch::kInt32);
  step_n.positions_host = torch::tensor({10, 20, 30}, torch::kInt32);
  step_n.input_params.attention.host.kv_seq_lens = {11, 21, 31};

  const auto mapping =
      DraftModelSpecWorkerTestPeer::build_pending_batch_mapping(
          step_n, prior, &cache);
  ASSERT_EQ(mapping.rows.size(), 3u);
  EXPECT_TRUE(mapping.has_pending_rows);
  // row 0 -> prior row 1; row 1 -> static slot 0 (index 2); row 2 -> static
  // slot 1 (index 3)
  EXPECT_EQ(mapping.rows, (std::vector<int64_t>{1, 2, 3}));
  EXPECT_EQ(mapping.static_anchor_tokens, (std::vector<int32_t>{555, 777}));
  EXPECT_EQ(mapping.static_positions, (std::vector<int32_t>{20, 30}));
  EXPECT_EQ(mapping.static_kv_seq_lens, (std::vector<int32_t>{21, 31}));

  // Unknown placeholder request without EmbeddingCache entry falls back
  // cleanly.
  ForwardInput bad = step_n.clone();
  bad.input_params.embedding.request_ids[2] = "req-missing";
  const auto empty_mapping =
      DraftModelSpecWorkerTestPeer::build_pending_batch_mapping(
          bad, prior, &cache);
  EXPECT_TRUE(empty_mapping.rows.empty());
}

}  // namespace
}  // namespace xllm
