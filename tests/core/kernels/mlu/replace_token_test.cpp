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

#include "kernels/mlu/bangc/include/replace_token.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

namespace xllm::kernel::mlu::bangc {
namespace {

TEST(ReplaceTokenTest, ResolvesRepeatedPlaceholdersInPlace) {
  const torch::Device device(torch::kPrivateUse1, 0);
  auto dst = torch::tensor({17, -2, -1, -2}, torch::kInt32).to(device);
  const auto src = torch::tensor({42, 99}, torch::kInt64).to(device);
  const auto* storage = dst.const_data_ptr<int32_t>();
  replace_token(dst, src);
  EXPECT_EQ(dst.scalar_type(), torch::kInt32);
  EXPECT_EQ(dst.const_data_ptr<int32_t>(), storage);
  EXPECT_TRUE(torch::equal(dst.cpu(), torch::tensor({17, 99, 42, 99})));
}

TEST(ReplaceTokenTest, ResolvesStridedInt64TokensInPlace) {
  const torch::Device device(torch::kPrivateUse1, 0);
  // Include a token above INT32_MAX to catch narrowing on the int64 path.
  constexpr int64_t kToken = int64_t{1} << 32;
  auto storage = torch::tensor({-2, 7, -1, 8}, torch::kInt64).to(device);
  auto dst = storage.slice(0, 0, 4, 2);
  auto samples =
      torch::tensor({kToken, int64_t{0}, kToken + 1}, torch::kInt64).to(device);
  replace_token(dst, samples.slice(0, 0, 3, 2));
  EXPECT_TRUE(
      torch::equal(storage.cpu(),
                   torch::tensor({kToken + 1, int64_t{7}, kToken, int64_t{8}},
                                 torch::kInt64)));
}

TEST(ReplaceTokenTest, RetainsResolvedTokensWithNoSampleRows) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto src =
      torch::empty({0}, torch::dtype(torch::kInt64).device(device));
  auto dst = torch::tensor({0, 17, 42}, torch::kInt32).to(device);
  auto empty = dst.narrow(0, 0, 0);
  replace_token(empty, src);
  replace_token(dst, src);
  EXPECT_TRUE(torch::equal(dst.cpu(), torch::tensor({0, 17, 42})));
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
