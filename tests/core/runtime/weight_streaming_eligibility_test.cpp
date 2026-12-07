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

#include "runtime/weight_streaming_eligibility.h"

#include <gtest/gtest.h>

namespace xllm {
namespace {

WeightStreamingRuntimeEligibility eligible_config() {
  WeightStreamingRuntimeEligibility config;
  config.target_requested = true;
  config.backend_available = true;
  config.python_model = true;
  config.generate_task = true;
  config.disaggregated_pd = true;
  config.total_layers = 78;
  config.resident_layers = 0;
  config.buffer_layers = 8;
  config.cp_size = 16;
  config.kv_split_size = 4;
  config.replicated_index = true;
  return config;
}

TEST(WeightStreamingRuntimeEligibilityTest, AcceptsPdCpKvSplit) {
  EXPECT_TRUE(eligible_config().supported());
}

TEST(WeightStreamingRuntimeEligibilityTest,
     IgnoresRuntimeFieldsWhenNotRequested) {
  auto config = eligible_config();
  config.target_requested = false;
  config.backend_available = false;
  config.disaggregated_pd = false;
  config.graph = true;
  config.cp_size = 16;
  config.kv_split_size = 3;
  EXPECT_TRUE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest,
     RejectsMissingBackendWhenRequested) {
  auto config = eligible_config();
  config.backend_available = false;
  EXPECT_FALSE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, RejectsNonDisaggregatedDeployment) {
  auto config = eligible_config();
  config.disaggregated_pd = false;
  EXPECT_FALSE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, StreamsTargetButNotDraft) {
  auto target = eligible_config();
  target.resident_layers = 2;
  EXPECT_TRUE(target.requested());
  EXPECT_TRUE(target.supported());

  auto draft = target;
  draft.draft_engine = true;
  // The target's resident prefix would be invalid for this smaller draft.
  draft.total_layers = 1;
  EXPECT_FALSE(draft.requested());
  EXPECT_TRUE(draft.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, RejectsGraphModes) {
  auto config = eligible_config();
  config.graph = true;
  EXPECT_FALSE(config.supported());

  config = eligible_config();
  config.static_kernel = true;
  EXPECT_FALSE(config.supported());

  config = eligible_config();
  config.piecewise_graph = true;
  EXPECT_FALSE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, RejectsLegacyRollingLoad) {
  auto config = eligible_config();
  config.rolling_load = true;
  EXPECT_FALSE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, ValidatesKvSplitTopology) {
  auto config = eligible_config();
  config.cp_size = 16;
  config.kv_split_size = 3;
  EXPECT_FALSE(config.supported());

  config = eligible_config();
  config.replicated_index = false;
  EXPECT_FALSE(config.supported());
}

TEST(WeightStreamingRuntimeEligibilityTest, ValidatesLayerBudgets) {
  auto config = eligible_config();
  config.resident_layers = config.total_layers;
  EXPECT_FALSE(config.supported());

  config = eligible_config();
  config.buffer_layers = 0;
  EXPECT_FALSE(config.supported());
}

}  // namespace
}  // namespace xllm
