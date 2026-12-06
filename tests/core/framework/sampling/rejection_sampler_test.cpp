/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/speculative/rejection_sampler.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <limits>
#include <utility>

#include "core/framework/sampling/sampler.h"
#include "core/framework/speculative/spec_verify.h"
#include "core/platform/platform.h"
#include "core/runtime/forward_params.h"

namespace xllm {

TEST(RejectionSamplerTest, SyntheticAcceptanceUsesConfiguredRates) {
  const std::vector<double> conditional =
      unconditional_to_conditional_rates({0.8, 0.4, 0.0, 0.0});
  ASSERT_EQ(conditional.size(), 4);
  EXPECT_DOUBLE_EQ(conditional[0], 0.8);
  EXPECT_DOUBLE_EQ(conditional[1], 0.5);
  EXPECT_DOUBLE_EQ(conditional[2], 0.0);
  EXPECT_DOUBLE_EQ(conditional[3], 0.0);

  {
    SamplingParameters params;
    params.sampling_mode = SamplingMode::GREEDY;
    params.selected_token_idxes = torch::arange(/*end=*/3);
    params.sample_idxes = params.selected_token_idxes;
    const auto draft_token_ids =
        torch::tensor({{1, 2}}, /*options=*/torch::kInt64);
    const auto target_logits = torch::tensor({{9.0f, 0.0f, 0.0f, 0.0f},
                                              {0.0f, 0.0f, 0.0f, 9.0f},
                                              {0.0f, 0.0f, 9.0f, 0.0f}});
    const SampleOutput output = rejection_sample(params,
                                                 draft_token_ids,
                                                 /*draft_logits=*/{},
                                                 target_logits,
                                                 /*synthetic_acceptance_rates=*/
                                                 {1.0, 0.0});
    EXPECT_TRUE(
        torch::equal(output.next_tokens,
                     torch::tensor({{1, 3, -1}}, /*options=*/torch::kInt64)));
  }

  {
    SamplingParameters params;
    params.sampling_mode = SamplingMode::RANDOM;
    params.selected_token_idxes = torch::arange(/*end=*/2);
    params.sample_idxes = params.selected_token_idxes;
    const auto draft_token_ids =
        torch::zeros(/*size=*/{1, 1}, /*options=*/torch::kInt64);
    const auto draft_probs = torch::tensor({{{0.6f, 0.1f, 0.3f}}});
    const auto target_probs = torch::tensor({0.2f, 0.1f, 0.7f});
    const auto target_logits =
        torch::stack({target_probs.log(), target_probs.log()});
    const SampleOutput output = rejection_sample(params,
                                                 draft_token_ids,
                                                 draft_probs.log(),
                                                 target_logits,
                                                 /*synthetic_acceptance_rates=*/
                                                 {0.0});
    EXPECT_TRUE(
        torch::equal(output.next_tokens,
                     torch::tensor({{2, -1}}, /*options=*/torch::kInt64)));
  }
}

TEST(RejectionSamplerTest, LogitsOnlyVerifyMasksEachDraftAndBonusPosition) {
  SamplingParameters sampling_params;
  sampling_params.do_sample =
      torch::zeros(/*size=*/{2}, /*options=*/torch::kBool);

  sampling_params.sampling_mode = SamplingMode::GREEDY;

  SamplingParameters verify_sampling_params = sampling_params;
  verify_sampling_params.selected_token_idxes = torch::arange(/*end=*/6);
  verify_sampling_params.sample_idxes =
      verify_sampling_params.selected_token_idxes;
  const float blocked = -std::numeric_limits<float>::infinity();
  verify_sampling_params.filter_mask =
      torch::tensor({{0.0f, blocked, blocked, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, blocked, 0.0f, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, blocked, blocked, 0.0f}});

  ForwardOutput target_output;
  target_output.logits = torch::tensor({{0.0f, 1.0f, 9.0f, 0.0f},
                                        {0.0f, 1.0f, 9.0f, 0.0f},
                                        {0.0f, 1.0f, 9.0f, 0.0f},
                                        {0.0f, 1.0f, 9.0f, 0.0f},
                                        {0.0f, 1.0f, 9.0f, 0.0f},
                                        {0.0f, 1.0f, 9.0f, 0.0f}});
  const auto draft_token_ids =
      torch::tensor({{0, 2}, {2, 1}}, /*options=*/torch::kInt64);

  const SampleOutput output = run_rejection_sampling(
      verify_sampling_params, draft_token_ids, {}, target_output.logits, {});
  EXPECT_TRUE(torch::equal(
      output.next_tokens,
      torch::tensor({{0, 1, -1}, {2, 1, 3}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, UsesLogitsForAcceptanceRecoveryAndBonus) {
  const float blocked = -std::numeric_limits<float>::infinity();
  SamplingParameters params;

  params.sampling_mode = SamplingMode::RANDOM;
  params.logprobs = true;
  params.max_top_logprobs = 2;
  params.top_k = torch::ones(/*size=*/{6}, /*options=*/torch::kInt64);
  params.selected_token_idxes = torch::arange(/*end=*/6);
  params.sample_idxes = params.selected_token_idxes;
  const auto draft_token_ids =
      torch::tensor({{0, 1}, {2, 0}}, /*options=*/torch::kInt64);
  const auto draft_logits =
      torch::tensor({{{10.0f, blocked, blocked}, {blocked, 20.0f, blocked}},
                     {{blocked, blocked, 2.0f}, {1.0f, blocked, blocked}}});
  const auto target_logits = torch::tensor({{5.0f, 0.0f, 0.0f},
                                            {0.0f, 0.0f, 6.0f},
                                            {0.0f, 3.0f, 0.0f},
                                            {0.0f, 0.0f, 7.0f},
                                            {8.0f, 0.0f, 0.0f},
                                            {0.0f, 4.0f, 0.0f}});
  const auto output =
      rejection_sample(params, draft_token_ids, draft_logits, target_logits);
  EXPECT_TRUE(torch::equal(
      output.next_tokens,
      torch::tensor({{0, 2, -1}, {2, 0, 1}}, /*options=*/torch::kInt64)));
  EXPECT_TRUE(output.logprobs.eq(/*other=*/0).all().item<bool>());
  EXPECT_TRUE(torch::isneginf(output.top_logprobs.select(/*dim=*/-1,
                                                         /*index=*/1))
                  .all()
                  .item<bool>());
}

TEST(RejectionSamplerTest, ReturnsBonusWhenDraftIsEmpty) {
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;
  params.selected_token_idxes = torch::arange(/*end=*/2);
  params.sample_idxes = params.selected_token_idxes;
  const auto draft_token_ids =
      torch::empty(/*size=*/{2, 0}, /*options=*/torch::kInt64);
  const auto target_logits = torch::tensor({{0.0f, 1.0f}, {1.0f, 0.0f}});
  const auto output =
      rejection_sample(params, draft_token_ids, {}, target_logits);
  EXPECT_TRUE(
      torch::equal(output.next_tokens,
                   torch::tensor({{1}, {0}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, GrammarInvalidDraftUsesFullTargetDistribution) {
  SamplingParameters params;

  params.sampling_mode = SamplingMode::RANDOM;
  params.selected_token_idxes = torch::arange(/*end=*/2);
  params.sample_idxes = params.selected_token_idxes;
  const float blocked = -std::numeric_limits<float>::infinity();
  ForwardOutput target;
  target.logits = torch::tensor({{blocked, 10.0f}, {1.0f, blocked}});
  const auto draft_token_ids = torch::tensor({{-1}}, /*options=*/torch::kInt64);
  const auto draft_logits = torch::tensor({{{blocked, 3.0f}}});
  const auto output = run_rejection_sampling(
      params, draft_token_ids, draft_logits, target.logits, {});
  EXPECT_TRUE(torch::equal(
      output.next_tokens, torch::tensor({{1, -1}}, /*options=*/torch::kInt64)));
}

#if defined(USE_MUSA)
TEST(RejectionSamplerTest, NaNTilesKeepValidVocabularyTokens) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  for (const auto& [dtype, mode] :
       {std::pair{torch::kFloat32, SamplingMode::GREEDY},
        std::pair{torch::kFloat32, SamplingMode::RANDOM},
        std::pair{torch::kBFloat16, SamplingMode::MIXED}}) {
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    const auto target = torch::full(
        /*size=*/{4, 4097}, std::numeric_limits<float>::quiet_NaN(), options);
    target.select(/*dim=*/1, /*index=*/4096).fill_(/*value=*/0);
    const auto ids = torch::full(
        /*size=*/{2, 1}, /*fill_value=*/4096, options.dtype(torch::kInt64));
    const auto draft = target.narrow(/*dim=*/0, /*start=*/0, /*length=*/2)
                           .unsqueeze(/*dim=*/1);
    SamplingParameters params;
    params.do_sample = torch::tensor({true, false}).to(device);
    spec_verify::expand_verify_sampling_params(params, 2, 4, device);
    params.sampling_mode = mode;
    const auto output = rejection_sample(params, ids, draft, target);
    EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                             torch::tensor({{4096, 4096}, {4096, 4096}},
                                           /*options=*/torch::kInt64)));
    params.sampling_mode =
        mode == SamplingMode::MIXED ? mode : SamplingMode::RANDOM;
    params.do_sample =
        params.do_sample.repeat_interleave(/*repeats=*/2, /*dim=*/0);
    auto logits = target;
    const auto sampled = sample(logits, params);
    EXPECT_TRUE(sampled.next_tokens.eq(/*other=*/4096).all().item<bool>());
  }
}

TEST(RejectionSamplerTest, OutOfRangeDraftUsesFullTargetDistribution) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const float blocked = -std::numeric_limits<float>::infinity();
  const auto target = torch::full(/*size=*/{6, 2}, blocked, options);
  target.select(/*dim=*/1, /*index=*/1).fill_(/*value=*/0);
  const auto draft = torch::full(/*size=*/{3, 1, 2}, blocked, options);
  draft.select(/*dim=*/2, /*index=*/0).fill_(/*value=*/0);
  const auto ids =
      torch::tensor({{2}, {7}, {-1}}, /*options=*/torch::kInt64).to(device);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::MIXED;
  params.do_sample = torch::tensor({true, true, false}).to(device);
  spec_verify::expand_verify_sampling_params(params, 2, 6, device);
  const auto output = rejection_sample(params, ids, draft, target);
  EXPECT_TRUE(torch::equal(
      output.next_tokens.cpu(),
      torch::tensor({{1, -1}, {1, -1}, {1, -1}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, EmptyDistributionsKeepDefinedRecovery) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  for (const float blocked : {std::numeric_limits<float>::quiet_NaN(),
                              -std::numeric_limits<float>::infinity()}) {
    const auto target = torch::full(/*size=*/{4, 4097}, blocked, options);
    target.narrow(/*dim=*/0, /*start=*/0, /*length=*/2)
        .select(/*dim=*/1, /*index=*/4096)
        .fill_(/*value=*/0);
    const auto draft = torch::full(/*size=*/{2, 1, 4097}, blocked, options);
    const auto ids =
        torch::zeros(/*size=*/{2, 1}, options.dtype(torch::kInt64));
    SamplingParameters params;
    params.sampling_mode = SamplingMode::RANDOM;
    spec_verify::expand_verify_sampling_params(params, 2, 4, device);
    const auto output = rejection_sample(params, ids, draft, target);
    EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                             torch::tensor({{4096, -1}, {0, -1}},
                                           /*options=*/torch::kInt64)));
    SamplingParameters cpu_params;
    cpu_params.sampling_mode = SamplingMode::RANDOM;
    spec_verify::expand_verify_sampling_params(
        cpu_params, 2, 2, torch::Device(torch::kCPU));
    const auto reference = rejection_sample(cpu_params,
                                            ids.narrow(0, 1, 1).cpu(),
                                            draft.narrow(0, 1, 1).cpu(),
                                            target.narrow(0, 2, 2).cpu());
    EXPECT_TRUE(torch::equal(output.next_tokens.select(0, 1).cpu(),
                             reference.next_tokens.select(0, 0)));
  }
}
#endif

#if defined(USE_MLU) || defined(USE_MUSA)
TEST(RejectionSamplerTest, MixedVerifyReturnsTokensAndLogprobs) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::MIXED;
  params.do_sample = torch::tensor({true, false}).to(device);
  params.logprobs = true;
  params.max_top_logprobs = 2;
  spec_verify::expand_verify_sampling_params(params, 2, 4, device);
  const float blocked = -std::numeric_limits<float>::infinity();
  const auto target =
      torch::tensor(
          {{blocked, 0.f}, {0.f, blocked}, {0.f, 0.f}, {blocked, 0.f}})
          .to(device);
  const auto ids = torch::tensor({{-1}, {0}}, torch::kInt32).to(device);
  const auto hidden =
      torch::arange(12, torch::kFloat32).view({4, 3}).to(device);
  const auto output = run_rejection_sampling(params, ids, {}, target, hidden);
  EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                           torch::tensor({{1, -1}, {0, 1}}, torch::kInt64)));
  EXPECT_TRUE(
      torch::allclose(output.logprobs.cpu(),
                      torch::tensor({{0.f, 0.f}, {-std::log(2.f), 0.f}})));
  EXPECT_EQ(output.top_tokens.sizes(), torch::IntArrayRef({2, 2, 2}));
  EXPECT_TRUE(torch::equal(output.embeddings, hidden.view({2, 2, 3})));
}
#endif

}  // namespace xllm
