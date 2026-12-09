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

#include "models/dit/transformers/transformer_qwen_image_21.h"

namespace xllm::qwen_image_21 {
namespace {

TEST(QwenImage21Mlu, RotaryMatchesAdjacentPairsAndPreservesInput) {
  const auto device = torch::Device(torch::kPrivateUse1, 0);
  auto angle = torch::arange(17 * 64, torch::kFloat32)
                   .reshape({17, 64})
                   .mul(0.01)
                   .to(device);
  SequenceLayout layout;
  layout.rope_cos = angle.cos();
  layout.rope_sin = angle.sin();
  prepare_interleaved_rope_cache(layout);
  auto input = torch::randn({1, 17, 3, 2, 128})
                   .to(device, torch::kBFloat16)
                   .select(2, 1);
  auto saved = input.clone();
  auto pairs = saved.to(torch::kFloat32).reshape({1, 17, 2, 64, 2});
  auto even = pairs.select(-1, 0);
  auto odd = pairs.select(-1, 1);
  auto cos = layout.rope_cos.unsqueeze(1);
  auto sin = layout.rope_sin.unsqueeze(1);
  auto expected = torch::stack({even * cos - odd * sin, even * sin + odd * cos},
                               -1)
                      .flatten(-2)
                      .to(torch::kBFloat16);
  auto actual = apply_rotary(input, layout);
  EXPECT_TRUE(torch::allclose(actual, expected, 0.008, 1e-5));
  EXPECT_TRUE(torch::equal(input, saved));
}

TEST(QwenImage21Mlu, StridedQkRmsNormRoundsBeforeApplyingWeight) {
  torch::NoGradGuard guard;
  constexpr double eps = 1e-6;
  const auto options = torch::TensorOptions()
                           .device(torch::Device(torch::kPrivateUse1, 0))
                           .dtype(torch::kBFloat16);
  auto qkv = torch::arange(7 * 3 * 2 * 128, torch::kFloat32)
                 .sin()
                 .reshape({1, 7, 3, 2, 128})
                 .to(options);
  auto weight = torch::linspace(0.5, 1.5, 128).to(options);
  RmsNorm norm(128, eps, /*zero_centered=*/false, options);
  norm->named_parameters()["weight"].copy_(weight);
  for (int index = 0; index < 2; ++index) {
    auto input = qkv.select(2, index);
    ASSERT_FALSE(input.is_contiguous());
    auto fp32 = input.to(torch::kFloat32);
    auto expected =
        (fp32 * torch::rsqrt(fp32.square().mean(-1, true) + eps))
            .to(torch::kBFloat16) * weight;
    EXPECT_TRUE(torch::equal(norm->forward(input), expected));
  }
}

TEST(QwenImage21Mlu, PiecewisePrefillPreservesPrefixAndImageVisibility) {
  const torch::Device device(torch::kPrivateUse1, 0);
  auto prompt = torch::zeros({1, 2}, torch::kBool);
  auto layout = prepare_sequence_layout(prompt,
                                        {},
                                        {{1, 2, 2}},
                                        {2, 2, 4},
                                        device,
                                        /*causal_block=*/true,
                                        /*allow_piecewise=*/true);
  ASSERT_TRUE(layout.piecewise_prefill);
  ASSERT_FALSE(layout.allowed_attention.defined());
  ASSERT_EQ(layout.prefix_tokens, 2);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto qk = torch::zeros({1, 2, 6, 128}, options);
  auto values = torch::zeros_like(qk);
  values.select(2, 0).fill_(1);
  values.select(2, 1).fill_(3);
  auto actual = transformer_attention(qk,
                                      qk,
                                      values,
                                      layout.allowed_attention,
                                      /*query_offset=*/0,
                                      layout.prefix_tokens)
                    .cpu()
                    .to(torch::kFloat32);
  // Zero logits average all visible values. Prefix rows see one and two keys,
  // respectively. Each image row sees both prefix keys and four image keys.
  auto expected = torch::full_like(actual, 4.0 / 6);
  expected.select(2, 0).fill_(1);
  expected.select(2, 1).fill_(2);
  EXPECT_TRUE(torch::allclose(actual, expected, /*rtol=*/0.004, /*atol=*/0));
}

}  // namespace
}  // namespace xllm::qwen_image_21
