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

#include "kernels/mlu/bangc/include/random_sample.h"

#include <c10/core/StreamGuard.h>
#include <framework/core/MLUStream.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <vector>

namespace xllm::kernel::mlu::bangc {
namespace {

TEST(RandomSampleTest, MixedRowsUseGreedyTiesAndMaskedSupport) {
  const torch::Device device(torch::kPrivateUse1, 0);
  // A non-contiguous view with a tied maximum straddling vocabulary slices.
  auto backing =
      torch::full({3, 513, 2}, -std::numeric_limits<float>::infinity());
  auto scores = backing.select(2, 0);
  scores[0][17] = 1;
  scores[0][512] = 1;
  scores[1][512] = 1;
  scores[2][7] = 1;
  scores[2][500] = 1;
  const auto logits = backing.to(device).select(2, 0);
  const auto mask = torch::tensor({false, true, false}).to(device);
  const auto ids = random_sample(logits, mask);
  EXPECT_EQ(ids.scalar_type(), torch::kInt64);
  EXPECT_EQ(ids.device(), device);
  EXPECT_TRUE(
      torch::equal(ids.cpu(), torch::tensor({17, 512, 7}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(logits.cpu(), scores));
  EXPECT_TRUE(torch::equal(mask.cpu(), torch::tensor({false, true, false})));
  EXPECT_EQ(random_sample(logits.narrow(0, 0, 0), {}).numel(), 0);
}

TEST(RandomSampleTest, ReplaysAdvancingGeneratorAndSamplesSoftmax) {
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int64_t kTrials = 32768;
  const auto probabilities = torch::tensor({0.125f, 0.375f, 0.5f, 0.0f});
  const auto logits = probabilities.log().repeat({kTrials, 1}).to(device);
  auto generator = at::globalContext().defaultGenerator(device);
  const auto reset_seed = [&generator] {
    std::lock_guard<std::mutex> lock(generator.mutex());
    generator.set_current_seed(7459);
  };
  reset_seed();
  const auto first = random_sample(logits, {}).cpu();
  const auto second = random_sample(logits, {}).cpu();
  EXPECT_FALSE(torch::equal(first, second));
  reset_seed();
  EXPECT_TRUE(torch::equal(first, random_sample(logits, {}).cpu()));
  EXPECT_TRUE(torch::equal(second, random_sample(logits, {}).cpu()));
  EXPECT_EQ(first.numel(), kTrials);
  for (int64_t token = 0; token < probabilities.numel(); ++token) {
    const double p = probabilities[token].item<double>();
    EXPECT_NEAR(first.eq(token).sum().item<int64_t>(),
                kTrials * p,
                6 * std::sqrt(kTrials * p * (1 - p)));
  }
}

TEST(RandomSampleTest, SamplesDenseLargeVocabularyWithExpectedFrequency) {
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int64_t kBatch = 128;
  constexpr int64_t kVocab = 262144;
  constexpr int64_t kCalls = 225;
  constexpr int64_t kTrials = kCalls * kBatch;
  const auto logits = torch::zeros(
      {kBatch, kVocab}, torch::device(device).dtype(torch::kFloat32));
  // Token 1 has the same weight as all the remaining finite tokens combined.
  logits.select(1, 1).fill_(std::log(kVocab - 1));
  auto generator = at::globalContext().defaultGenerator(device);
  {
    std::lock_guard<std::mutex> lock(generator.mutex());
    generator.set_current_seed(7459);
  }
  std::vector<torch::Tensor> samples;
  samples.reserve(kCalls);
  for (int64_t i = 0; i < kCalls; ++i) {
    samples.emplace_back(random_sample(logits, {}));
  }
  const int64_t hits = torch::cat(samples).cpu().eq(1).sum().item<int64_t>();
  EXPECT_NEAR(hits, kTrials * 0.5, 6 * std::sqrt(kTrials * 0.25) + 1);
}

TEST(RandomSampleTest, SplitVocabularyReductionsAreIndependentAcrossStreams) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const std::array<torch_mlu::MLUStream, 2> streams{
      torch_mlu::getStreamFromPool(false, 0),
      torch_mlu::getStreamFromPool(false, 0)};
  // Exercise both the power-of-two and linear split reductions.
  for (const int64_t batch : {2, 3}) {
    std::array<torch::Tensor, 2> logits;
    std::array<std::vector<torch::Tensor>, 2> results;
    constexpr int32_t kCalls = 8;
    for (size_t lane = 0; lane < streams.size(); ++lane) {
      const c10::StreamGuard guard(streams[lane]);
      logits[lane] = torch::full({batch, 4097},
                                 -std::numeric_limits<float>::infinity(),
                                 torch::device(device));
      logits[lane].select(1, static_cast<int64_t>(lane) * 4096).fill_(0);
      results[lane].reserve(kCalls);
    }
    for (int32_t i = 0; i < kCalls; ++i) {
      for (size_t lane = 0; lane < streams.size(); ++lane) {
        const c10::StreamGuard guard(streams[lane]);
        results[lane].emplace_back(random_sample(logits[lane], {}));
      }
    }
    for (size_t lane = 0; lane < streams.size(); ++lane) {
      streams[lane].synchronize();
      const int64_t expected = static_cast<int64_t>(lane) * 4096;
      for (const auto& ids : results[lane]) {
        EXPECT_TRUE(ids.cpu().eq(expected).all().item<bool>());
      }
    }
  }
}
}  // namespace
}  // namespace xllm::kernel::mlu::bangc
