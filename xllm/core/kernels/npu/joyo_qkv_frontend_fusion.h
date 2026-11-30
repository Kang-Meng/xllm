/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#if defined(USE_NPU)
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"

namespace xllm::joyo_v2 {

inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qkv_projection_rmsnorm_rope_gate(const torch::Tensor& input,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& q_weight,
                                 const torch::Tensor& k_weight,
                                 const torch::Tensor& freqs,
                                 int64_t q_heads,
                                 int64_t kv_heads) {
  CHECK_GT(q_heads, 0);
  CHECK_LE(q_heads, 127);
  CHECK_GT(kv_heads, 0);
  CHECK_EQ(q_heads % kv_heads, 0);
  CHECK(weight.is_contiguous());
  CHECK(weight.scalar_type() == torch::kBFloat16);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight.size(0), (q_heads + 2 * kv_heads) * 128 + q_heads);
  CHECK_EQ(weight.size(1), 6144);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input.size(0), 1);
  const int64_t rows = input.size(1);
  CHECK_GT(rows, 0);
  CHECK_LE(rows, std::numeric_limits<int32_t>::max());
  CHECK_EQ(input.size(2), 6144);
  CHECK(input.is_contiguous());
  CHECK(input.device() == weight.device());
  CHECK(input.scalar_type() == torch::kBFloat16);
  for (const auto& weight : {q_weight, k_weight}) {
    CHECK_EQ(weight.dim(), 1);
    CHECK_EQ(weight.numel(), 128);
    CHECK(weight.is_contiguous());
    CHECK(weight.scalar_type() == torch::kBFloat16);
    CHECK(weight.device() == input.device());
  }
  CHECK_EQ(freqs.dim(), 2);
  CHECK_EQ(freqs.size(0), rows);
  CHECK_EQ(freqs.size(1), 128);
  CHECK(freqs.is_contiguous());
  CHECK(freqs.scalar_type() == torch::kFloat);
  CHECK(freqs.device() == input.device());

  const int64_t k_shift = 1;
  auto q = torch::empty({rows, q_heads, 128}, input.options());
  auto k = torch::empty({rows, kv_heads, 128}, input.options());
  auto v = torch::empty_like(k);
  auto gate = torch::empty({1, rows, q_heads}, input.options());
  EXEC_NPU_CMD(aclnnQkvProjectionRmsnormRopeGate,
               input,
               weight,
               q_weight,
               k_weight,
               freqs,
               k_shift,
               q,
               k,
               v,
               gate);
  return {std::move(q), std::move(k), std::move(v), std::move(gate)};
}

}  // namespace xllm::joyo_v2
#endif
