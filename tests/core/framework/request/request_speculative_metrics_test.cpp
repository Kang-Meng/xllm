/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/request/request_speculative_metrics.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace xllm {
namespace {

TEST(RequestSpeculativeMetricsTest, SummaryAggregatesVerifySteps) {
  RequestSpeculativeMetrics metrics(/*num_spec_tokens=*/2, /*detailed=*/false);
  metrics.record(SpeculativeTokenStats{2, 2});
  metrics.record(SpeculativeTokenStats{1, 2});
  metrics.record(SpeculativeTokenStats{0, 2});

  const RequestSpeculativeMetricsSnapshot snapshot = metrics.snapshot();
  EXPECT_EQ(snapshot.acceptance_histogram, (std::vector<int64_t>{1, 1, 1}));
  EXPECT_EQ(snapshot.num_spec_steps, 3);
  EXPECT_EQ(snapshot.num_accepted_draft_tokens, 3);
  EXPECT_EQ(snapshot.num_draft_tokens, 6);
  EXPECT_EQ(snapshot.num_verified_draft_tokens, 6);
  EXPECT_TRUE(snapshot.per_step_accepted.empty());
  EXPECT_TRUE(snapshot.per_step_drafted.empty());
  EXPECT_TRUE(snapshot.per_step_verified.empty());
}

TEST(RequestSpeculativeMetricsTest, DetailedRetainsVerifyOrder) {
  RequestSpeculativeMetrics metrics(/*num_spec_tokens=*/2, /*detailed=*/true);
  metrics.record(SpeculativeTokenStats{1, 2});
  metrics.record(SpeculativeTokenStats{0, 1});
  const RequestSpeculativeMetricsSnapshot snapshot = metrics.snapshot();

  EXPECT_EQ(snapshot.per_step_accepted, (std::vector<int64_t>{1, 0}));
  EXPECT_EQ(snapshot.per_step_drafted, (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(snapshot.per_step_verified, (std::vector<int64_t>{2, 1}));
}

TEST(RequestSpeculativeMetricsTest, ZeroRoundsKeepDenseHistogram) {
  RequestSpeculativeMetrics metrics(/*num_spec_tokens=*/3, /*detailed=*/true);
  const RequestSpeculativeMetricsSnapshot snapshot = metrics.snapshot();
  EXPECT_EQ(snapshot.num_spec_tokens, 3);
  EXPECT_EQ(snapshot.acceptance_histogram, (std::vector<int64_t>{0, 0, 0, 0}));
}

}  // namespace
}  // namespace xllm
