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

#include "kernels/mlu/bangc/include/shared_swiglu.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>

namespace xllm {
namespace {

TEST(SharedSwiGLUTest, SharedSwiGLUMatchesFloatReference) {
  torch::manual_seed(42);
  const torch::Device device(torch::kPrivateUse1, /*index=*/0);
  torch::DeviceGuard guard(device);
  for (int64_t rows : {0, 1, 7, 128, 1024}) {
    const torch::Tensor input =
        (torch::randn({rows, 4608}) * 12).to(torch::kBFloat16);
    const auto parts = input.to(torch::kFloat32).chunk(/*chunks=*/2, /*dim=*/1);
    const torch::Tensor gate = parts[0].clamp_max(/*max=*/10);
    const torch::Tensor expected =
        (gate * gate.sigmoid() * parts[1].clamp(/*min=*/-10, /*max=*/10))
            .to(torch::kBFloat16);
    const torch::Tensor output =
        kernel::mlu::bangc::shared_swiglu(input.to(device), /*limit=*/10);
    EXPECT_TRUE(torch::allclose(output.cpu().to(torch::kFloat32),
                                expected.to(torch::kFloat32),
                                /*rtol=*/0.008,
                                /*atol=*/0.001));
  }
}

TEST(SharedSwiGLUTest, SharedQuantPreservesTokenScalesAcrossWindowTail) {
  constexpr int64_t kRows = 32769;
  constexpr int64_t kWidth = 2304;
  constexpr double kLimit = 7.321;
  const torch::Device device(torch::kPrivateUse1, /*index=*/0);
  const torch::DeviceGuard guard(device);
  const auto opts =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto input = torch::zeros({kRows, 2 * kWidth}, opts);
  const auto row = torch::arange(kRows);
  const auto gates = (row.remainder(47) - 23).to(torch::kFloat32) * 0.5;
  const auto ups = (row.remainder(23) - 11).to(torch::kFloat32);
  input.select(1, 0).copy_(gates.to(opts));
  input.select(1, kWidth).copy_(ups.to(opts));
  const auto activated =
      torch::silu(gates.clamp_max(kLimit)) * ups.clamp(-kLimit, kLimit);
  for (const bool apply_smooth : {false, true}) {
    const double multiplier = apply_smooth ? -0.75 : 1.0;
    const std::optional<torch::Tensor> smooth =
        apply_smooth ? std::make_optional(torch::full(
                           {kWidth}, multiplier, opts.dtype(torch::kFloat32)))
                     : std::nullopt;
    const auto [quantized, scale] =
        kernel::mlu::bangc::shared_swiglu_quant(input, kLimit, smooth);
    const auto expected = activated * multiplier;
    EXPECT_TRUE(torch::allclose(
        scale.cpu(), expected.abs() / 127, /*rtol=*/1e-5, /*atol=*/1e-7));
    EXPECT_TRUE(torch::equal(quantized.select(1, 0).cpu(),
                             (expected.sign() * 127).to(torch::kInt8)));
    EXPECT_EQ(quantized.select(1, kWidth - 1).count_nonzero().item<int64_t>(),
              0);
  }
}

}  // namespace
}  // namespace xllm
