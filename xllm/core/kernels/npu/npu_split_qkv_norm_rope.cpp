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

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/npu_ops_api.h"

namespace xllm::kernel::npu {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> split_qkv_norm_rope(
    const torch::Tensor& qkv,
    const torch::Tensor& q_gamma,
    const torch::Tensor& k_gamma,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double eps,
    bool gqa_expand,
    bool layout_bnsd,
    bool kv_interleaved) {
  CHECK(qkv.dim() == 3) << "qkv must be [B, S, stride].";
  CHECK(cos.dim() == 3 && sin.dim() == 3)
      << "cos/sin must be [B, S, rope_stride].";
  CHECK(qkv.numel() > 0) << "qkv must not be empty.";
  CHECK(num_q_heads > 0 && num_kv_heads > 0)
      << "Q/K head counts must be positive.";
  CHECK(num_q_heads % num_kv_heads == 0)
      << "num_q_heads must be divisible by num_kv_heads.";
  CHECK(q_gamma.dim() == 1 && k_gamma.dim() == 1)
      << "q_gamma/k_gamma must be 1D.";
  const int64_t head_dim = q_gamma.size(0);
  CHECK(head_dim == 128) << "SplitQkvNormRope supports head_dim == 128.";
  CHECK(k_gamma.size(0) == head_dim)
      << "q_gamma/k_gamma must have the same length.";
  // Kernel ([SQNR_MAX_HEADS, 64]) packs Q/K only; V heads always equal K.
  constexpr int64_t kMaxPackedQkHeads = 64;
  const int64_t num_v_heads = num_kv_heads;
  CHECK(num_q_heads <= kMaxPackedQkHeads)
      << "SplitQkvNormRope supports at most " << kMaxPackedQkHeads
      << " num_q_heads.";
  CHECK(num_kv_heads <= kMaxPackedQkHeads)
      << "SplitQkvNormRope supports at most " << kMaxPackedQkHeads
      << " num_kv_heads.";
  CHECK(num_q_heads + num_kv_heads <= kMaxPackedQkHeads)
      << "SplitQkvNormRope supports at most " << kMaxPackedQkHeads
      << " packed Q/K heads.";
  CHECK(qkv.size(-1) >= (num_q_heads + num_kv_heads + num_v_heads) * head_dim)
      << "qkv row stride is smaller than the packed Q/K/V width.";
  CHECK(cos.size(0) == qkv.size(0) && cos.size(1) == qkv.size(1) &&
        sin.size(0) == qkv.size(0) && sin.size(1) == qkv.size(1))
      << "cos/sin must match qkv's [B, S].";
  CHECK(cos.size(-1) >= head_dim / 2 && cos.size(-1) <= head_dim)
      << "cos/sin rope stride must be within [head_dim/2, head_dim].";
  CHECK(sin.size(-1) == cos.size(-1))
      << "cos/sin must have the same rope stride.";
  CHECK(q_gamma.scalar_type() == qkv.scalar_type() &&
        k_gamma.scalar_type() == qkv.scalar_type() &&
        cos.scalar_type() == qkv.scalar_type() &&
        sin.scalar_type() == qkv.scalar_type())
      << "qkv, gamma and cos/sin must share one dtype.";

  const int64_t batch = qkv.size(0);
  const int64_t seq = qkv.size(1);
  const int64_t kv_out_heads = gqa_expand ? num_q_heads : num_kv_heads;

  torch::Tensor q;
  torch::Tensor k;
  torch::Tensor v;
  if (layout_bnsd) {
    q = torch::empty({batch, num_q_heads, seq, head_dim}, qkv.options());
    k = torch::empty({batch, kv_out_heads, seq, head_dim}, qkv.options());
    v = torch::empty({batch, kv_out_heads, seq, head_dim}, qkv.options());
  } else {
    q = torch::empty({batch, seq, num_q_heads * head_dim}, qkv.options());
    k = torch::empty({batch, seq, kv_out_heads * head_dim}, qkv.options());
    v = torch::empty({batch, seq, kv_out_heads * head_dim}, qkv.options());
  }

  int64_t rope_dim = 0;  // Rotate the full head.
  EXEC_NPU_CMD(aclnnSplitQkvNormRope,
               qkv,
               q_gamma,
               k_gamma,
               cos,
               sin,
               num_q_heads,
               num_kv_heads,
               eps,
               gqa_expand,
               layout_bnsd,
               kv_interleaved,
               rope_dim,
               q,
               k,
               v);
  return {q, k, v};
}

}  // namespace xllm::kernel::npu
