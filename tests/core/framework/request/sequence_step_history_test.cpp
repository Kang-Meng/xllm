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

#include "core/framework/request/sequence_step_history.h"

#include <gtest/gtest.h>

namespace xllm {
namespace {

TEST(SequenceStepHistoryTest, AttributesDraftsToOriginalOverlappingBatch) {
  SequenceStepHistory history;
  history.record({.batch_id = 10});
  history.record({.batch_id = 11});
  history.add_speculative_tokens(11, 0, 3);
  history.reclaim(11, true);
  history.reclaim(10, true);
  history.add_speculative_tokens(10, 2, 3);
  history.add_speculative_tokens(10, 1, 2);
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), 2u);
  EXPECT_EQ(snapshot.steps[0].speculative_accepted, 3);
  EXPECT_EQ(snapshot.steps[0].speculative_proposed, 5);
  EXPECT_EQ(snapshot.steps[1].speculative_accepted, 0);
  EXPECT_EQ(snapshot.steps[1].speculative_proposed, 3);
}

TEST(SequenceStepHistoryTest, PreservesPrefillAndExceptionsThroughLongDecode) {
  SequenceStepHistory history;
  // Batch IDs differ from dispatch order to exercise chronology on snapshot.
  history.record({.batch_id = 10, .prefill = true});
  history.reclaim(10, true);
  history.record({.batch_id = 1, .prefill = true});
  history.reclaim(1, true);
  history.record({.batch_id = 2});
  history.record({.batch_id = 3, .scheduler_kv_tokens = 4});
  history.reclaim(3, true);
  history.reclaim(2, false);
  constexpr uint64_t kLastBatch = 512;
  for (uint64_t batch_id = 11; batch_id < kLastBatch; ++batch_id) {
    history.record({.batch_id = batch_id});
    history.reclaim(batch_id, true);
  }
  // A terminal snapshot can precede the final overlap reclaim.
  history.record({.batch_id = kLastBatch});
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), 4 + 32);
  EXPECT_EQ(snapshot.steps[0].batch_id, 10u);
  EXPECT_EQ(snapshot.steps[1].batch_id, 1u);
  EXPECT_EQ(snapshot.steps[2].batch_id, 2u);
  EXPECT_EQ(snapshot.steps[2].got_real_result, false);
  EXPECT_EQ(snapshot.steps[3].batch_id, 3u);
  EXPECT_EQ(snapshot.steps[4].batch_id, kLastBatch - 31);
  EXPECT_EQ(snapshot.steps.back().batch_id, kLastBatch);
  EXPECT_FALSE(snapshot.steps.back().got_real_result.has_value());
  EXPECT_EQ(snapshot.dropped_steps, (kLastBatch - 10) - 32);
  EXPECT_EQ(snapshot.dropped_prefill_steps, 0u);
  EXPECT_EQ(snapshot.dropped_exception_steps, 0u);
}

TEST(SequenceStepHistoryTest, KeepsDecodeTransitionWithinOrdinaryBudget) {
  SequenceStepHistory history;
  history.record({.batch_id = 1, .prefill = true, .scheduled_at_ns = 10});
  history.record({.batch_id = 2, .scheduled_at_ns = 15});
  history.reclaim(1, true, 20);
  history.reclaim(2, true, 18);
  for (uint64_t id = 3; id <= 80; ++id) {
    history.record({.batch_id = id});
    history.reclaim(id, true);
  }
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), 33u);
  EXPECT_EQ(snapshot.steps[1].batch_id, 2u);
  EXPECT_EQ(snapshot.steps[1].scheduled_at_ns, 15);
  EXPECT_EQ(snapshot.steps[0].batch_elapsed_ns, 20);
  EXPECT_EQ(snapshot.steps[2].batch_id, 50u);
  EXPECT_EQ(snapshot.dropped_steps, 47u);
}

TEST(SequenceStepHistoryTest, RetainsFirstRemoteDecodeWithoutLocalPrefill) {
  SequenceStepHistory history;
  history.record({.batch_id = 1, .receive_to_first_dispatch_ns = 0});
  history.reclaim(1, true);
  for (uint64_t batch_id = 2; batch_id <= 80; ++batch_id) {
    history.record({.batch_id = batch_id});
    history.reclaim(batch_id, true);
  }
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), SequenceStepHistory::kMaxOrdinaryDecodeRecords);
  EXPECT_EQ(snapshot.steps.front().batch_id, 1u);
  EXPECT_EQ(snapshot.steps.front().receive_to_first_dispatch_ns, 0);
  EXPECT_EQ(snapshot.steps[1].batch_id, 50u);
  EXPECT_EQ(snapshot.dropped_steps, 48u);
}

TEST(SequenceStepHistoryTest, PrefillCapAccountsForDisplacedDiagnostics) {
  SequenceStepHistory history;
  history.record({.batch_id = 1, .restart = true});
  history.reclaim(1, true);
  history.record({.batch_id = 2});
  history.reclaim(2, false);
  constexpr uint64_t kPrefillCount = SequenceStepHistory::kMaxRecords + 5;
  for (uint64_t index = 0; index < kPrefillCount; ++index) {
    history.record({.batch_id = index + 3, .prefill = true});
    history.reclaim(index + 3, true);
  }
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), SequenceStepHistory::kMaxRecords);
  EXPECT_EQ(snapshot.steps.front().batch_id, 8u);
  EXPECT_EQ(snapshot.steps.back().batch_id, kPrefillCount + 2);
  EXPECT_EQ(snapshot.dropped_steps, 7u);
  EXPECT_EQ(snapshot.dropped_prefill_steps, 5u);
  EXPECT_EQ(snapshot.dropped_exception_steps, 2u);
}

TEST(SequenceStepHistoryTest, NewMissedStepReplacesOldestRetainedException) {
  SequenceStepHistory history;
  constexpr uint64_t kOrdinaryWindow = 32;
  constexpr uint64_t kLastException = SequenceStepHistory::kMaxRecords;
  for (uint64_t batch_id = 1; batch_id <= kLastException; ++batch_id) {
    history.record({.batch_id = batch_id});
    history.reclaim(batch_id, false);
  }
  for (uint64_t index = 1; index <= kOrdinaryWindow; ++index) {
    const uint64_t batch_id = kLastException + index;
    history.record({.batch_id = batch_id});
    history.reclaim(batch_id, true);
  }
  const uint64_t newest = kLastException + kOrdinaryWindow + 1;
  history.record({.batch_id = newest});
  history.record({.batch_id = newest + 1});
  history.reclaim(newest, false);
  const auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), SequenceStepHistory::kMaxRecords);
  EXPECT_EQ(snapshot.steps.front().batch_id, 2u);
  EXPECT_EQ(snapshot.steps.back().batch_id, newest);
  EXPECT_EQ(snapshot.steps.back().got_real_result, false);
  EXPECT_EQ(snapshot.dropped_steps, kOrdinaryWindow + 2);
  EXPECT_EQ(snapshot.dropped_prefill_steps, 0u);
  EXPECT_EQ(snapshot.dropped_exception_steps, 1u);
}

TEST(SequenceStepHistoryTest, ReclaimDurationFollowsTheOriginalBatch) {
  SequenceStepHistory history;
  history.record({.batch_id = 1, .scheduled_at_ns = 0});
  history.record({.batch_id = 2, .scheduled_at_ns = 2'500'000});
  history.reclaim(2, true, 800'000);
  auto snapshot = history.snapshot();
  ASSERT_EQ(snapshot.steps.size(), 2u);
  EXPECT_EQ(snapshot.first_dispatch_at_ns, 0);
  EXPECT_FALSE(snapshot.steps[0].batch_elapsed_ns.has_value());
  EXPECT_EQ(snapshot.steps[1].batch_elapsed_ns, 800'000);

  history.reclaim(1, false, 3'500'000);
  history.reclaim(2, true, 900'000);
  snapshot = history.snapshot();
  EXPECT_EQ(snapshot.steps[0].batch_elapsed_ns, 3'500'000);
  EXPECT_EQ(snapshot.steps[1].batch_elapsed_ns, 800'000);
}

}  // namespace
}  // namespace xllm
