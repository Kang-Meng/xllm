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

#include "kernels/mlu/bangc/include/rejection_sample.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <array>
#include <cmath>
#include <limits>
#include <mutex>

#include "core/framework/sampling/sampling_params.h"

namespace xllm::kernel::mlu::bangc {
namespace {

TEST(RejectionSampleTest, CommitsPrefixRecoveryAndBonus) {
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int32_t kVocab = 4097;
  auto target =
      torch::full({9, kVocab}, -std::numeric_limits<float>::infinity());
  const std::array<int32_t, 9> winners{17, 19, 11, 17, 23, 29, 31, 37, 41};
  for (size_t row = 0; row < winners.size(); ++row) {
    target[row][winners[row]] = 0;
  }
  target[0][kVocab - 1] = 0;
  const auto ids =
      torch::tensor({{17, 19}, {17, -1}, {0, 37}}, torch::kInt32).to(device);
  const auto draft = torch::zeros({3, 2, kVocab}).to(device);
  const auto mask = torch::tensor({false, true, false}).to(device);
  const auto logits = target.to(device, torch::kBFloat16);
  const auto expected =
      torch::tensor({{17, 19, 11}, {17, 23, -1}, {31, -1, -1}}, torch::kInt64);
  for (const auto& proposals : {draft, torch::Tensor()}) {
    const auto result =
        rejection_sample(logits, ids, proposals, SamplingMode::MIXED, mask);
    EXPECT_EQ(result.scalar_type(), torch::kInt64);
    EXPECT_EQ(result.device(), device);
    EXPECT_TRUE(torch::equal(result.cpu(), expected));
    EXPECT_TRUE(torch::equal(result,
                             rejection_sample(logits,
                                              ids.to(torch::kInt64),
                                              proposals,
                                              SamplingMode::MIXED,
                                              mask)));
  }
  const auto bonus_rows = logits.view({3, 3, kVocab}).select(1, 2);
  const auto bonus = rejection_sample(
      bonus_rows, ids.narrow(1, 0, 0), {}, SamplingMode::GREEDY, {});
  EXPECT_TRUE(torch::equal(bonus.cpu(),
                           torch::tensor({{11}, {29}, {41}}, torch::kInt64)));
  const auto half_target = logits.to(torch::kFloat16);
  const auto half_draft = draft.to(torch::kFloat16);
  EXPECT_DEATH(
      rejection_sample(half_target, ids, draft, SamplingMode::GREEDY, {}),
      "target_logits");
  EXPECT_DEATH(
      rejection_sample(logits, ids, half_draft, SamplingMode::GREEDY, {}),
      "draft_logits");
}

TEST(RejectionSampleTest, ReplaysDeviceGeneratorAndSkipsGreedyAndEmptyBatches) {
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int32_t kBatch = 32;
  const auto target = torch::zeros({kBatch * 2, 97}).to(device);
  const auto draft = torch::zeros({kBatch, 1, 97}).to(device);
  const auto ids =
      torch::arange(kBatch, torch::kInt32).view({kBatch, 1}).to(device);
  auto generator = at::globalContext().defaultGenerator(device);
  constexpr uint64_t kSeed = 7459;
  const auto reset_seed = [&generator](uint64_t seed) {
    std::lock_guard<std::mutex> lock(generator.mutex());
    generator.set_current_seed(seed);
  };
  const auto sample = [&](SamplingMode mode) {
    return rejection_sample(target, ids, draft, mode, {});
  };
  reset_seed(kSeed);
  const auto first = sample(SamplingMode::RANDOM);
  const auto second = sample(SamplingMode::RANDOM);
  EXPECT_FALSE(torch::equal(first, second));
  reset_seed(kSeed);
  EXPECT_TRUE(torch::equal(first, sample(SamplingMode::RANDOM)));
  sample(SamplingMode::GREEDY);
  const auto empty = rejection_sample(target.narrow(0, 0, 0),
                                      ids.narrow(0, 0, 0),
                                      {},
                                      SamplingMode::RANDOM,
                                      {});
  EXPECT_EQ(empty.sizes(), torch::IntArrayRef({0, 2}));
  EXPECT_TRUE(torch::equal(second, sample(SamplingMode::RANDOM)));
  reset_seed(kSeed ^ (uint64_t{1} << 32));
  EXPECT_FALSE(torch::equal(first, sample(SamplingMode::RANDOM)));
}

TEST(RejectionSampleTest, SamplesAcceptanceAndResidualDistribution) {
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int32_t kTrials = 8192;
  const auto p = torch::tensor({0.25f, 0.35f, 0.40f})
                     .log()
                     .repeat({kTrials * 2, 1})
                     .to(device);
  const auto q = torch::tensor({0.50f, 0.25f, 0.25f})
                     .log()
                     .expand({kTrials, 1, 3})
                     .to(device);
  const auto ids = torch::zeros({kTrials, 1}, torch::kInt32).to(device);
  for (const auto& draft : {q, torch::Tensor()}) {
    const auto out =
        rejection_sample(p, ids, draft, SamplingMode::RANDOM, {}).cpu();
    const auto first = out.select(1, 0);
    const auto accepted = out.select(1, 1).ge(0);
    EXPECT_TRUE(torch::equal(first.eq(0), accepted));
    const std::array<double, 3> probs =
        draft.defined() ? std::array<double, 3>{0.5, 0.2, 0.3}
                        : std::array<double, 3>{0.25, 0.35, 0.4};
    for (size_t token = 0; token < probs.size(); ++token) {
      const double prob = probs[token];
      EXPECT_NEAR(first.eq(static_cast<int64_t>(token)).sum().item<int64_t>(),
                  kTrials * prob,
                  6 * std::sqrt(kTrials * prob * (1 - prob)));
    }
  }
}
}  // namespace
}  // namespace xllm::kernel::mlu::bangc
