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

// Registers torch.ops.xllm_ops for the MUSA dispatcher key. The device
// kernels live in this directory or in shared CUDA sources compiled into the
// MUSA library; this file only binds those kernel::musa entry points.

#include "core/kernels/musa/musa_ops_library.h"

#include <glog/logging.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <optional>
#include <tuple>
#include <utility>

#include "core/kernels/musa/all_reduce_norm.h"
#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/param.h"

namespace xllm {
namespace {

torch::Tensor rms_norm(const torch::Tensor& input,
                       const torch::Tensor& weight,
                       double eps) {
  auto output = torch::empty_like(input);
  auto rms_weight = weight;
  kernel::musa::rms_norm(output, input, rms_weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rms_norm(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  auto rms_weight = weight;
  kernel::musa::fused_add_rms_norm(input, residual, rms_weight, eps);
  return std::make_tuple(input, residual);
}

torch::Tensor silu_and_mul(const torch::Tensor& input) {
  auto sizes = input.sizes().vec();
  CHECK(!sizes.empty() && sizes.back() % 2 == 0)
      << "silu_and_mul: last dim must be even, got " << input.sizes();
  sizes.back() /= 2;
  auto output = torch::empty(sizes, input.options());
  kernel::musa::active(output, input, "silu", /*is_gated=*/true);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> moe_fused_topk(
    const torch::Tensor& gating_output,
    int64_t topk,
    bool renormalize,
    const std::string& scoring_func) {
  CHECK_EQ(gating_output.dim(), 2) << "MoE gating output must be a matrix";
  CHECK_GT(topk, 0) << "MoE topk must be positive";
  CHECK_LE(topk, gating_output.size(1)) << "MoE topk exceeds the expert count";
  auto logits = gating_output;
  return kernel::musa::moe_fused_topk(
      logits, topk, renormalize, std::nullopt, scoring_func);
}

torch::Tensor fused_qk_norm_rope(torch::Tensor& qkv,
                                 int64_t num_heads_q,
                                 int64_t num_heads_k,
                                 int64_t num_heads_v,
                                 int64_t head_dim,
                                 double eps,
                                 const torch::Tensor& q_weight,
                                 const torch::Tensor& k_weight,
                                 const torch::Tensor& cos_sin_cache,
                                 bool interleaved,
                                 const torch::Tensor& position_ids) {
  kernel::musa::fused_qk_norm_rope(qkv,
                                   num_heads_q,
                                   num_heads_k,
                                   num_heads_v,
                                   head_dim,
                                   eps,
                                   q_weight,
                                   k_weight,
                                   cos_sin_cache,
                                   interleaved,
                                   position_ids);
  return qkv;
}

torch::Tensor reshape_paged_cache_op(const torch::Tensor& slot_mapping,
                                     const torch::Tensor& keys,
                                     const torch::Tensor& values,
                                     torch::Tensor& key_cache,
                                     torch::Tensor& value_cache) {
  kernel::musa::reshape_paged_cache(
      slot_mapping, keys, values, key_cache, value_cache);
  return key_cache;
}

torch::Tensor causal_conv1d_decode_op(torch::Tensor x,
                                      torch::Tensor conv_state,
                                      torch::Tensor weight,
                                      torch::Tensor state_indices,
                                      torch::Tensor query_start_loc) {
  xllm::kernel::CausalConv1dUpdateParams params;
  params.x = std::move(x);
  params.conv_state = std::move(conv_state);
  params.weight = std::move(weight);
  params.conv_state_indices = std::move(state_indices);
  params.query_start_loc = std::move(query_start_loc);
  params.max_query_len = 1;
  CHECK_EQ(params.x.dim(), 2);
  CHECK_EQ(params.x.size(0), params.conv_state_indices->size(0));
  CHECK_EQ(params.query_start_loc->dim(), 1);
  CHECK_EQ(params.query_start_loc->numel(), params.x.size(0) + 1);
  // Providing output storage selects the native fused decode kernel instead
  // of the composed tensor reference path.
  torch::Tensor output = torch::empty(params.x.sizes(), params.x.options());
  return xllm::kernel::musa::causal_conv1d_update(params, output);
}

torch::Tensor causal_conv1d_prefill_op(const torch::Tensor& x,
                                       const torch::Tensor& weight,
                                       const torch::Tensor& conv_state,
                                       const torch::Tensor& state_indices,
                                       const torch::Tensor& has_initial_state,
                                       const torch::Tensor& cu_seqlens) {
  return kernel::musa::causal_conv1d_prefill(x,
                                             weight,
                                             conv_state,
                                             std::nullopt,
                                             cu_seqlens,
                                             state_indices,
                                             has_initial_state,
                                             /*silu_activation=*/true);
}

torch::Tensor rms_norm_gated_op(torch::Tensor x,
                                torch::Tensor weight,
                                torch::Tensor z,
                                double eps) {
  xllm::kernel::GatedLayerNormParams params;
  params.x = std::move(x);
  params.weight = std::move(weight);
  params.bias = torch::Tensor();
  params.eps = eps;
  params.z = std::move(z);
  params.group_size = -1;
  params.norm_before_gate = true;
  params.is_rms_norm = true;
  return xllm::kernel::musa::gated_layer_norm(params, std::nullopt);
}

torch::Tensor gemma_rms_norm_op(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                double eps) {
  torch::Tensor output = torch::empty_like(input);
  kernel::musa::gemma_rms_norm(output, input, weight, eps);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_gemma_rms_norm_op(
    torch::Tensor& input,
    torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps) {
  torch::Tensor rms_weight = weight;
  kernel::musa::fused_add_gemma_rms_norm(input, residual, rms_weight, eps);
  return {input, residual};
}

}  // namespace

void ensure_xllm_ops_registered() {}

}  // namespace xllm

TORCH_LIBRARY(xllm_ops, m) {
  m.def("gdn_gate_projection(Tensor input, Tensor weight) -> Tensor");
  m.def("tp_norm_signal_size() -> int");
  m.def(
      "tp_norm_staging_view(Tensor rank_data, int rank, int rows, "
      "int hidden, Device device) -> Tensor");
  m.def(
      "tp_all_reduce_gemma_rms_norm(Tensor rank_data, Tensor partial_pointers, "
      "Tensor signal_pointers, Tensor input, Tensor residual, Tensor weight, "
      "int staging_pointer, int rank, int world_size, float eps, "
      "bool quantized=False) -> (Tensor, Tensor, Tensor?)");
  m.def(
      "causal_conv1d_spec_verify(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor num_accepted_tokens) -> Tensor");
  m.def(
      "causal_conv1d_decode(Tensor x, Tensor(a!) conv_state, Tensor weight, "
      "Tensor state_indices, Tensor query_start_loc) -> "
      "Tensor");
  m.def(
      "causal_conv1d_prefill(Tensor x, Tensor weight, Tensor(a!) conv_state, "
      "Tensor state_indices, Tensor has_initial_state, Tensor cu_seqlens) -> "
      "Tensor");
  m.def(
      "gdn_prefill_conv_norm(Tensor input, Tensor weight, Tensor(a!) "
      "state, Tensor state_indices, Tensor has_initial_state, Tensor "
      "cu_seqlens, "
      "int key_heads) -> (Tensor, Tensor, Tensor)");
  m.def(
      "rms_norm_gated(Tensor x, Tensor weight, Tensor z, float eps) -> "
      "Tensor");
  m.def("gemma_rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "gemma_rms_norm_fp8(Tensor input, Tensor weight, float eps, "
      "Tensor(a!)? residual=None, bool keep_hidden=False) -> "
      "(Tensor, Tensor, Tensor?)");
  m.def(
      "fused_add_gemma_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");

  m.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  m.def(
      "fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor "
      "weight, float eps) -> (Tensor, Tensor)");
  m.def("silu_and_mul(Tensor input) -> Tensor");
  m.def(
      "moe_fused_topk(Tensor gating_output, int topk, bool renormalize, str "
      "scoring_func) -> (Tensor, Tensor)");
  m.def(
      "fused_qk_norm_rope(Tensor(a!) qkv, int num_heads_q, int num_heads_k, "
      "int num_heads_v, int head_dim, float eps, Tensor q_weight, Tensor "
      "k_weight, Tensor cos_sin_cache, bool interleaved, Tensor position_ids) "
      "-> Tensor");
  m.def(
      "reshape_paged_cache(Tensor slot_mapping, Tensor keys, Tensor values, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor");
}

TORCH_LIBRARY_IMPL(xllm_ops, PrivateUse1, m) {
  m.impl("gdn_gate_projection",
         TORCH_FN(xllm::kernel::musa::gdn_gate_projection));
  m.impl("tp_all_reduce_gemma_rms_norm",
         TORCH_FN(xllm::kernel::musa::tp_all_reduce_gemma_rms_norm));
  m.impl("causal_conv1d_spec_verify",
         TORCH_FN(xllm::kernel::musa::causal_conv1d_spec_verify));
  m.impl("causal_conv1d_decode", TORCH_FN(xllm::causal_conv1d_decode_op));
  m.impl("causal_conv1d_prefill", TORCH_FN(xllm::causal_conv1d_prefill_op));
  m.impl("gdn_prefill_conv_norm",
         TORCH_FN(xllm::kernel::musa::gdn_prefill_conv_norm));
  m.impl("rms_norm_gated", TORCH_FN(xllm::rms_norm_gated_op));
  m.impl("gemma_rms_norm", TORCH_FN(xllm::gemma_rms_norm_op));
  m.impl("gemma_rms_norm_fp8",
         TORCH_FN(xllm::kernel::musa::gemma_rms_norm_fp8));
  m.impl("fused_add_gemma_rms_norm",
         TORCH_FN(xllm::fused_add_gemma_rms_norm_op));

  m.impl("rms_norm", TORCH_FN(xllm::rms_norm));
  m.impl("fused_add_rms_norm", TORCH_FN(xllm::fused_add_rms_norm));
  m.impl("silu_and_mul", TORCH_FN(xllm::silu_and_mul));
  m.impl("moe_fused_topk", TORCH_FN(xllm::moe_fused_topk));
  m.impl("fused_qk_norm_rope", TORCH_FN(xllm::fused_qk_norm_rope));
  m.impl("reshape_paged_cache", TORCH_FN(xllm::reshape_paged_cache_op));
}

TORCH_LIBRARY_IMPL(xllm_ops, CompositeExplicitAutograd, m) {
  m.impl("tp_norm_staging_view",
         TORCH_FN(xllm::kernel::musa::tp_norm_staging_view));
  m.impl("tp_norm_signal_size",
         TORCH_FN(xllm::kernel::musa::tp_norm_signal_size));
}
