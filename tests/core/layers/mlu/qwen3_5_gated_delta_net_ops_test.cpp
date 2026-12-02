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

#include <framework/core/device.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <optional>
#include <vector>

#include "kernels/mlu/mlu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "util/net.h"

namespace xllm {
namespace layer {
namespace {

using xllm::kernel::mlu::causal_conv1d_fn;
using xllm::kernel::mlu::causal_conv1d_update_decode;
using xllm::kernel::mlu::fused_sigmoid_gating_delta_rule_update;

// ---------------------------------------------------------------------------
// Shared fixture: initializes a single MLU device and exposes seeded tensor
// helpers that match the conventions used by neighbouring MLU layer tests.
// ---------------------------------------------------------------------------

class Qwen3_5GatedDeltaNetOpsTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (Platform::device_count() == 0) {
      return;
    }
    torch::Device device(Platform::type_torch(), 0);
    Device xllm_device(device);
    xllm_device.set_seed(42);
    device_ = device;
  }

  void SetUp() override {
    if (Platform::device_count() == 0) {
      GTEST_SKIP() << "MLU device is required";
    }
  }

  // Seeded noise in [-stddev, +stddev) on the MLU device, bf16 by default.
  torch::Tensor MakeNoise(const std::string& key,
                          torch::IntArrayRef shape,
                          float stddev,
                          torch::ScalarType dtype = torch::kBFloat16) {
    auto raw = test::seeded_tensor(key, shape, dtype, device_);
    return (raw - 0.5f) * (std::sqrt(12.0f) * stddev);
  }

  torch::Tensor MakeOnes(torch::IntArrayRef shape, torch::ScalarType dtype) {
    return torch::ones(shape,
                       torch::TensorOptions().dtype(dtype).device(device_));
  }

  torch::Tensor Zeros(torch::IntArrayRef shape, torch::ScalarType dtype) {
    return torch::zeros(shape,
                        torch::TensorOptions().dtype(dtype).device(device_));
  }

  void Sync() {
    Device xllm_device(device_);
    xllm_device.synchronize_default_stream();
  }

  void check_causal_conv1d_fn_prefill();
  void check_causal_conv1d_update_decode();
  void check_causal_conv1d_update_decode_supports_defaults_and_no_activation();
  void check_causal_conv1d_update_decode_supports_varlen();
  void check_fused_sigmoid_gating_delta_rule_update_matches_reference();
  void
  check_fused_sigmoid_gating_delta_rule_update_supports_dense_kda_and_out_of_place_state();
  void
  check_fused_sigmoid_gating_delta_rule_update_common_api_passes_accepted_prefix();
  void check_causal_conv1d_update_uses_accepted_prefix(int64_t query_width);

  static torch::Device device_;
};

torch::Device Qwen3_5GatedDeltaNetOpsTest::device_ = torch::kCPU;

// Build the (batch, token_block_offset, tot) triple used by the MLU
// causal_conv1d_fn kernel. Mirrors the layout prepared by the Qwen3.5 model
// (block_size = 8, padded with pad_slot_id = -1).
struct ConvBatchMeta {
  torch::Tensor batch;
  torch::Tensor token_block_offset;
  int32_t tot = 0;
};

ConvBatchMeta MakeConvBatchMeta(const torch::Tensor& q_cu_seq_lens,
                                const torch::Device& device) {
  constexpr int32_t block_size = 64;
  constexpr int32_t pad_slot_id = -1;
  constexpr int64_t default_max_num_programs = 1024;

  auto seqlens = q_cu_seq_lens.diff();
  auto nums = (seqlens + block_size - 1) / block_size;
  nums = nums.to(torch::kLong);
  int32_t tot = nums.sum().item<int32_t>();
  torch::Tensor range_batch = torch::arange(nums.size(0), nums.options());
  torch::Tensor mlist_tensor = torch::repeat_interleave(range_batch, nums);
  int64_t mlist_len = mlist_tensor.size(0);
  int64_t max_num_programs = std::max(default_max_num_programs, mlist_len) * 2;

  auto opts = torch::dtype(torch::kInt32).device(device);
  torch::Tensor batch_ptr = torch::full({max_num_programs}, pad_slot_id, opts);
  torch::Tensor token_block_offset_ptr =
      torch::full({max_num_programs}, pad_slot_id, opts);

  std::vector<torch::Tensor> vec;
  vec.reserve(nums.size(0));
  for (int64_t i = 0; i < nums.size(0); ++i) {
    vec.emplace_back(torch::arange(nums[i].item<int64_t>(), nums.options()));
  }
  torch::Tensor offsetlist_tensor = torch::cat(vec, -1).to(torch::kInt32);
  batch_ptr.narrow(0, 0, mlist_len).copy_(mlist_tensor);
  token_block_offset_ptr.narrow(0, 0, mlist_len).copy_(offsetlist_tensor);

  return {batch_ptr, token_block_offset_ptr, tot};
}

torch::Tensor L2NormalizeLastDim(const torch::Tensor& x) {
  torch::Tensor x_float = x.to(torch::kFloat32);
  torch::Tensor square_sum =
      (x_float * x_float).sum(/*dim=*/-1, /*keepdim=*/true);
  torch::Tensor inv_norm = torch::rsqrt(square_sum + 1e-6);
  return (x_float * inv_norm).to(x.scalar_type());
}

torch::Tensor CausalConv1dUpdateRef(const torch::Tensor& x,
                                    torch::Tensor& conv_state,
                                    const torch::Tensor& weight,
                                    const std::optional<torch::Tensor>& bias,
                                    bool silu_activation) {
  torch::Tensor x_work = x;
  bool unsqueeze = x_work.dim() == 2;
  if (unsqueeze) {
    x_work = x_work.unsqueeze(/*dim=*/-1);
  }

  const int64_t seqlen = x_work.size(2);
  const int64_t width = weight.size(1);
  const int64_t state_len = conv_state.size(2);
  torch::Tensor x_new =
      torch::cat({conv_state, x_work}, /*dim=*/-1).to(weight.scalar_type());
  conv_state.copy_(x_new.slice(/*dim=*/2, -state_len));

  std::vector<torch::Tensor> outputs;
  outputs.reserve(seqlen);
  for (int64_t t = 0; t < seqlen; ++t) {
    torch::Tensor window = x_new.slice(/*dim=*/2, t, t + width);
    torch::Tensor out_t = (window * weight.unsqueeze(/*dim=*/0)).sum(/*dim=*/2);
    if (bias.has_value()) {
      out_t = out_t + bias.value().unsqueeze(/*dim=*/0);
    }
    outputs.emplace_back(out_t);
  }
  torch::Tensor out = torch::stack(outputs, /*dim=*/2);
  if (silu_activation) {
    out = torch::silu(out);
  }
  out = out.to(x.scalar_type());
  if (unsqueeze) {
    out = out.squeeze(/*dim=*/-1);
  }
  return out;
}

torch::Tensor causal_conv1d_update_spec_verify_ref(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& conv_state_indices,
    const torch::Tensor& num_accepted_tokens) {
  const int64_t batch_size = conv_state_indices.size(0);
  const int64_t width = weight.size(1);
  const int64_t state_len = conv_state.size(2);
  torch::Tensor out = torch::empty_like(x);

  for (int64_t i = 0; i < batch_size; ++i) {
    const int64_t query_start = query_start_loc.index({i}).item<int32_t>();
    const int64_t query_end = query_start_loc.index({i + 1}).item<int32_t>();
    const int64_t state_index = conv_state_indices.index({i}).item<int32_t>();
    const int64_t accepted_offset =
        num_accepted_tokens.index({i}).item<int32_t>() - 1;
    torch::Tensor old_state =
        conv_state.select(/*dim=*/0, /*index=*/state_index)
            .slice(/*dim=*/1,
                   /*start=*/accepted_offset,
                   /*end=*/accepted_offset + width - 1)
            .clone();
    torch::Tensor x_seq =
        x.select(/*dim=*/0, /*index=*/0)
            .slice(/*dim=*/1, /*start=*/query_start, /*end=*/query_end);
    torch::Tensor combined =
        torch::cat({old_state, x_seq}, /*dim=*/1).to(weight.scalar_type());

    for (int64_t t = 0; t < query_end - query_start; ++t) {
      torch::Tensor window =
          combined.slice(/*dim=*/1, /*start=*/t, /*end=*/t + width);
      torch::Tensor out_token =
          torch::silu((window * weight).sum(/*dim=*/1)).to(x.scalar_type());
      out.select(/*dim=*/0, /*index=*/0)
          .slice(/*dim=*/1,
                 /*start=*/query_start + t,
                 /*end=*/query_start + t + 1)
          .copy_(out_token.unsqueeze(/*dim=*/1));
    }

    torch::Tensor new_state =
        combined.slice(/*dim=*/1, /*start=*/1, /*end=*/1 + state_len);
    conv_state.select(/*dim=*/0, /*index=*/state_index)
        .copy_(new_state.to(conv_state.scalar_type()));
  }
  return out;
}

// ===========================================================================
// causal_conv1d_fn: prefill path. x is [channels, num_tokens].
// ===========================================================================
void Qwen3_5GatedDeltaNetOpsTest::check_causal_conv1d_fn_prefill() {
  // channels must be in the pre-compiled dim_to_algo_id set.
  const int64_t channels = 1024;
  const int64_t conv_kernel = 4;
  const int64_t state_len = conv_kernel - 1;
  const int64_t batch_size = 2;
  const int64_t seq_len = 8;
  const int64_t num_tokens = batch_size * seq_len;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device_);

  auto x = MakeNoise("conv1d_fn.x", {channels, num_tokens}, 0.02f);
  auto weight = MakeNoise("conv1d_fn.weight", {channels, conv_kernel}, 0.02f);
  // conv_states: [num_cache_lines, channels, state_len]
  auto conv_states = Zeros({batch_size, channels, state_len}, torch::kBFloat16);
  auto q_cu_seq_lens =
      torch::arange(0, (batch_size + 1) * seq_len, seq_len, opts_int);
  auto batch_meta = MakeConvBatchMeta(q_cu_seq_lens, device_);

  // cache_indices: per-batch conv-state slot; has_initial_states: false.
  auto cache_indices = torch::arange(0, batch_size, opts_int);
  auto has_initial_states = torch::zeros(
      {batch_size}, torch::TensorOptions().dtype(torch::kBool).device(device_));

  auto out = causal_conv1d_fn(x,
                              weight,
                              conv_states,
                              q_cu_seq_lens,
                              batch_meta.batch,
                              batch_meta.token_block_offset,
                              /*nt=*/static_cast<int32_t>(num_tokens),
                              /*bias=*/std::nullopt,
                              cache_indices,
                              has_initial_states,
                              /*initial_state_idx=*/std::nullopt,
                              /*num_accepted_tokens=*/std::nullopt,
                              /*inplace_final_state=*/true);
  Sync();

  EXPECT_EQ(out.sizes(), x.sizes());
  EXPECT_EQ(out.scalar_type(), x.scalar_type());
  auto out_cpu = out.flatten().to(torch::kFloat32).cpu();
  EXPECT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "conv1d_fn output must be finite";

  // Determinism with fresh conv_state (inplace_final_state mutates it).
  auto conv_states2 =
      Zeros({batch_size, channels, state_len}, torch::kBFloat16);
  auto out2 = causal_conv1d_fn(x,
                               weight,
                               conv_states2,
                               q_cu_seq_lens,
                               batch_meta.batch,
                               batch_meta.token_block_offset,
                               static_cast<int32_t>(num_tokens),
                               std::nullopt,
                               cache_indices,
                               has_initial_states,
                               std::nullopt,
                               std::nullopt,
                               true);
  Sync();
  EXPECT_TRUE(test::scaled_close(out, out2, /*rtol=*/1e-3, /*atol=*/1e-4))
      << "conv1d_fn should be deterministic for fixed inputs";
}

// ===========================================================================
// causal_conv1d_update_decode: decode path. x is [batch, dim, seqlen].
// ===========================================================================
void Qwen3_5GatedDeltaNetOpsTest::check_causal_conv1d_update_decode() {
  // dim must be in the pre-compiled dim_to_algo_id set.
  const int64_t dim = 1024;
  const int64_t width = 4;
  const int64_t state_len = width - 1;
  const int64_t batch_size = 4;
  const int64_t seqlen = 1;
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device_);

  auto x = MakeNoise("conv1d_update.x", {batch_size, dim, seqlen}, 0.02f);
  auto conv_state =
      MakeNoise("conv1d_update.state", {batch_size + 1, dim, state_len}, 0.02f);
  auto weight = MakeNoise("conv1d_update.weight", {dim, width}, 0.02f);
  auto conv_state_indices = torch::arange(1, batch_size + 1, opts_int);

  // The kernel shifts new tokens into conv_state in place, so capture the
  // pristine state before any run and feed a fresh clone to each run.
  auto conv_state_orig = conv_state.clone();
  auto conv_state_ref = conv_state_orig.index({conv_state_indices}).clone();
  auto out_ref = CausalConv1dUpdateRef(x,
                                       conv_state_ref,
                                       weight,
                                       /*bias=*/std::nullopt,
                                       /*silu_activation=*/true);
  auto conv_state_run1 = conv_state_orig.clone();
  auto out = causal_conv1d_update_decode(x,
                                         conv_state_run1,
                                         weight,
                                         /*bias=*/std::nullopt,
                                         conv_state_indices,
                                         /*activation=*/true,
                                         /*pad_slot_id=*/-1);
  Sync();

  EXPECT_EQ(out.sizes(), x.sizes());
  EXPECT_EQ(out.scalar_type(), x.scalar_type());
  auto out_cpu = out.flatten().to(torch::kFloat32).cpu();
  EXPECT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "conv1d_update_decode output must be finite";
  auto out_abs_diff =
      (out.to(torch::kFloat32) - out_ref.to(torch::kFloat32)).abs();
  auto state_abs_diff =
      (conv_state_run1.index({conv_state_indices}).to(torch::kFloat32) -
       conv_state_ref.to(torch::kFloat32))
          .abs();
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/5e-2))
      << "max out diff: " << out_abs_diff.max().item<float>()
      << ", mean out diff: " << out_abs_diff.mean().item<float>();
  EXPECT_TRUE(test::scaled_close(conv_state_run1.index({conv_state_indices}),
                                 conv_state_ref,
                                 /*rtol=*/1e-2,
                                 /*atol=*/5e-2))
      << "max state diff: " << state_abs_diff.max().item<float>()
      << ", mean state diff: " << state_abs_diff.mean().item<float>();

  // Determinism: rerun with a fresh clone of the pristine state.
  auto conv_state_run2 = conv_state_orig.clone();
  auto out2 = causal_conv1d_update_decode(x,
                                          conv_state_run2,
                                          weight,
                                          std::nullopt,
                                          conv_state_indices,
                                          /*activation=*/true,
                                          /*pad_slot_id=*/-1);
  Sync();
  EXPECT_TRUE(test::scaled_close(out, out2, /*rtol=*/1e-3, /*atol=*/1e-4))
      << "conv1d_update_decode should be deterministic for fixed inputs";
}

void Qwen3_5GatedDeltaNetOpsTest::
    check_causal_conv1d_update_decode_supports_defaults_and_no_activation() {
  const int64_t dim = 1024;
  const int64_t width = 4;
  const int64_t batch_size = 2;

  auto x = MakeNoise("conv1d_update.defaults.x", {batch_size, dim}, 0.02f);
  auto conv_state = MakeNoise(
      "conv1d_update.defaults.state", {batch_size, dim, width - 1}, 0.02f);
  auto weight = MakeNoise("conv1d_update.defaults.weight", {dim, width}, 0.02f);

  auto conv_state_ref = conv_state.clone();
  auto out_ref = CausalConv1dUpdateRef(x,
                                       conv_state_ref,
                                       weight,
                                       /*bias=*/std::nullopt,
                                       /*silu_activation=*/false);
  auto out =
      causal_conv1d_update_decode(x,
                                  conv_state,
                                  weight,
                                  /*bias=*/std::nullopt,
                                  /*conv_state_indices_opt=*/std::nullopt,
                                  /*activation=*/false,
                                  /*pad_slot_id=*/-1);
  Sync();

  EXPECT_EQ(out.sizes(), x.sizes());
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/5e-2));
  EXPECT_TRUE(test::scaled_close(conv_state,
                                 conv_state_ref,
                                 /*rtol=*/1e-2,
                                 /*atol=*/5e-2));
}

void Qwen3_5GatedDeltaNetOpsTest::
    check_causal_conv1d_update_decode_supports_varlen() {
  const int64_t dim = 1024;
  const int64_t width = 4;
  const int64_t batch_size = 2;
  const int64_t num_tokens = 2;
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device_);

  auto x = MakeNoise("conv1d_update.varlen.x", {num_tokens, dim}, 0.02f);
  auto conv_state = MakeNoise(
      "conv1d_update.varlen.state", {batch_size, dim, width - 1}, 0.02f);
  auto weight = MakeNoise("conv1d_update.varlen.weight", {dim, width}, 0.02f);
  auto conv_state_indices = torch::arange(0, batch_size, opts_int);
  auto query_start_loc = torch::tensor(std::vector<int32_t>{0, 1, 2}, opts_int);

  auto x_ref = x.view({batch_size, 1, dim})
                   .transpose(/*dim0=*/1, /*dim1=*/2)
                   .contiguous();
  auto conv_state_ref = conv_state.clone();
  auto out_ref = CausalConv1dUpdateRef(x_ref,
                                       conv_state_ref,
                                       weight,
                                       /*bias=*/std::nullopt,
                                       /*silu_activation=*/true)
                     .squeeze(/*dim=*/-1);
  auto out = causal_conv1d_update_decode(x,
                                         conv_state,
                                         weight,
                                         /*bias=*/std::nullopt,
                                         conv_state_indices,
                                         /*activation=*/true,
                                         /*pad_slot_id=*/-1,
                                         query_start_loc,
                                         /*max_query_len=*/1);
  Sync();

  EXPECT_EQ(out.sizes(), x.sizes());
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/5e-2));
  EXPECT_TRUE(test::scaled_close(conv_state,
                                 conv_state_ref,
                                 /*rtol=*/1e-2,
                                 /*atol=*/5e-2));
}

void run_causal_conv1d_update_spec_verify_test(
    const torch::Device& device,
    const std::string& key_prefix,
    int32_t q_max_seq_len,
    const std::vector<int32_t>& accepted_prefixes) {
  const int64_t dim = 384;
  const int64_t width = 4;
  const int64_t batch_size = static_cast<int64_t>(accepted_prefixes.size());
  const int64_t state_len = q_max_seq_len + 2;
  const int64_t total_tokens = batch_size * q_max_seq_len;
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device);

  auto x =
      (test::seeded_tensor(
           key_prefix + ".x", {total_tokens, dim}, torch::kBFloat16, device) -
       0.5f) *
      (std::sqrt(12.0f) * 0.02f);
  auto conv_state = (test::seeded_tensor(key_prefix + ".state",
                                         {batch_size + 1, dim, state_len},
                                         torch::kBFloat16,
                                         device) -
                     0.5f) *
                    (std::sqrt(12.0f) * 0.02f);
  auto weight =
      (test::seeded_tensor(
           key_prefix + ".weight", {dim, width}, torch::kBFloat16, device) -
       0.5f) *
      (std::sqrt(12.0f) * 0.02f);
  auto query_start_loc =
      torch::arange(0, total_tokens + 1, q_max_seq_len, opts_int);
  auto conv_state_indices = torch::arange(1, batch_size + 1, opts_int);
  auto num_accepted_tokens = torch::tensor(accepted_prefixes, opts_int);

  auto conv_state_orig = conv_state.clone();
  auto conv_state_ref = conv_state_orig.clone();
  torch::Tensor x_ref =
      x.transpose(/*dim0=*/0, /*dim1=*/1).unsqueeze(/*dim=*/0).contiguous();
  auto out_ref = causal_conv1d_update_spec_verify_ref(x_ref,
                                                      conv_state_ref,
                                                      weight,
                                                      query_start_loc,
                                                      conv_state_indices,
                                                      num_accepted_tokens)
                     .squeeze(/*dim=*/0)
                     .transpose(/*dim0=*/0, /*dim1=*/1)
                     .contiguous();

  auto conv_state_run = conv_state_orig.clone();
  auto out = causal_conv1d_update_decode(x,
                                         conv_state_run,
                                         weight,
                                         /*bias_opt=*/std::nullopt,
                                         conv_state_indices,
                                         /*activation=*/true,
                                         /*pad_slot_id=*/-1,
                                         query_start_loc,
                                         q_max_seq_len,
                                         num_accepted_tokens);
  Device xllm_device(device);
  xllm_device.synchronize_default_stream();

  EXPECT_EQ(out.sizes(), x.sizes());
  EXPECT_EQ(out.scalar_type(), x.scalar_type());
  auto out_abs_diff =
      (out.to(torch::kFloat32) - out_ref.to(torch::kFloat32)).abs();
  auto state_abs_diff =
      (conv_state_run.index({conv_state_indices}).to(torch::kFloat32) -
       conv_state_ref.index({conv_state_indices}).to(torch::kFloat32))
          .abs();
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/5e-2))
      << "max out diff: " << out_abs_diff.max().item<float>()
      << ", mean out diff: " << out_abs_diff.mean().item<float>();
  EXPECT_TRUE(test::scaled_close(conv_state_run.index({conv_state_indices}),
                                 conv_state_ref.index({conv_state_indices}),
                                 /*rtol=*/1e-2,
                                 /*atol=*/5e-2))
      << "max state diff: " << state_abs_diff.max().item<float>()
      << ", mean state diff: " << state_abs_diff.mean().item<float>();
}

void Qwen3_5GatedDeltaNetOpsTest::
    check_causal_conv1d_update_uses_accepted_prefix(int64_t query_width) {
  const int32_t q_max_seq_len = static_cast<int32_t>(query_width);
  const std::string key_prefix =
      "conv1d_spec_width" + std::to_string(q_max_seq_len);
  run_causal_conv1d_update_spec_verify_test(
      device_, key_prefix, q_max_seq_len, {1, q_max_seq_len});
}

// ===========================================================================
// fused_sigmoid_gating_delta_rule_update: fused gating + recurrent update.
// ===========================================================================
void Qwen3_5GatedDeltaNetOpsTest::
    check_fused_sigmoid_gating_delta_rule_update_matches_reference() {
  const int64_t num_k_heads = 16;
  const int64_t num_v_heads = 32;
  const int64_t head_k_dim = 128;
  const int64_t head_v_dim = 128;
  const int64_t batch_size = 1;
  const int64_t num_tokens = 4;
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device_);

  auto q = MakeNoise("sigmoid_update.q",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto k = MakeNoise("sigmoid_update.k",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto v = MakeNoise("sigmoid_update.v",
                     {batch_size, num_tokens, num_v_heads, head_v_dim},
                     0.02f);
  auto a = MakeNoise("sigmoid_update.a", {num_tokens, num_v_heads}, 0.02f);
  auto b = MakeNoise("sigmoid_update.b", {num_tokens, num_v_heads}, 0.02f);
  auto a_log = MakeNoise("sigmoid_update.A_log", {num_v_heads}, 0.02f);
  auto dt_bias = MakeNoise("sigmoid_update.dt_bias", {num_v_heads}, 0.02f);
  auto initial_state =
      MakeNoise("sigmoid_update.initial_state",
                {num_tokens + 1, num_v_heads, head_v_dim, head_k_dim},
                0.01f,
                torch::kFloat32);
  auto ssm_state_indices =
      torch::arange(1, num_tokens + 1, opts_int).unsqueeze(0);
  auto cu_seqlens = torch::tensor(
      std::vector<int32_t>{0, static_cast<int32_t>(num_tokens)}, opts_int);
  auto num_accepted_tokens = torch::ones({1}, opts_int);

  torch::Tensor g =
      (-torch::exp(a_log.to(torch::kFloat32)) *
       torch::nn::functional::softplus(
           a.to(torch::kFloat32) + dt_bias.to(torch::kFloat32),
           torch::nn::functional::SoftplusFuncOptions().beta(1.0).threshold(
               20.0)));
  torch::Tensor beta = torch::sigmoid(b.to(torch::kFloat32));
  double scale = 1.0 / std::sqrt(static_cast<double>(head_k_dim));
  torch::Tensor q_ref =
      L2NormalizeLastDim(q.squeeze(/*dim=*/0)).to(torch::kFloat32) * scale;
  torch::Tensor k_ref =
      L2NormalizeLastDim(k.squeeze(/*dim=*/0)).to(torch::kFloat32);
  torch::Tensor v_ref = v.squeeze(/*dim=*/0).to(torch::kFloat32);
  torch::Tensor out_ref = torch::empty_like(v);
  torch::Tensor final_state_ref = initial_state.clone();
  torch::Tensor running_state =
      final_state_ref.select(/*dim=*/0, /*index=*/1).clone();
  const int64_t kv_group = num_v_heads / num_k_heads;
  for (int64_t t = 0; t < num_tokens; ++t) {
    torch::Tensor out_token = torch::empty({num_v_heads, head_v_dim},
                                           v.options().dtype(torch::kFloat32));
    for (int64_t hv = 0; hv < num_v_heads; ++hv) {
      const int64_t h = hv / kv_group;
      torch::Tensor state_h = running_state.select(/*dim=*/0, hv);
      torch::Tensor k_t = k_ref.select(/*dim=*/0, t).select(/*dim=*/0, h);
      torch::Tensor q_t = q_ref.select(/*dim=*/0, t).select(/*dim=*/0, h);
      torch::Tensor v_t = v_ref.select(/*dim=*/0, t).select(/*dim=*/0, hv);
      state_h.mul_(torch::exp(g.select(/*dim=*/0, t).select(/*dim=*/0, hv)));
      torch::Tensor v_new =
          (v_t - (state_h * k_t.unsqueeze(/*dim=*/0)).sum(/*dim=*/-1)) *
          beta.select(/*dim=*/0, t).select(/*dim=*/0, hv);
      state_h.add_(v_new.unsqueeze(/*dim=*/1) * k_t.unsqueeze(/*dim=*/0));
      out_token.select(/*dim=*/0, hv)
          .copy_((state_h * q_t.unsqueeze(/*dim=*/0)).sum(/*dim=*/-1));
    }
    final_state_ref.select(/*dim=*/0, /*index=*/t + 1).copy_(running_state);
    out_ref.select(/*dim=*/0, /*index=*/0)
        .select(/*dim=*/0, t)
        .copy_(out_token.to(out_ref.scalar_type()));
  }

  auto update_state = initial_state.clone();
  auto [out, final_state] =
      fused_sigmoid_gating_delta_rule_update(a_log,
                                             a,
                                             b,
                                             dt_bias,
                                             q,
                                             k,
                                             v,
                                             update_state,
                                             ssm_state_indices,
                                             cu_seqlens,
                                             scale,
                                             /*use_qk_l2norm_in_kernel=*/true,
                                             /*softplus_beta=*/1.0f,
                                             /*softplus_threshold=*/20.0f,
                                             num_accepted_tokens);
  Sync();

  EXPECT_EQ(out.sizes(), out_ref.sizes());
  EXPECT_EQ(final_state.sizes(), final_state_ref.sizes());
  auto out_abs_diff =
      (out.to(torch::kFloat32) - out_ref.to(torch::kFloat32)).abs();
  auto state_abs_diff =
      (final_state.to(torch::kFloat32) - final_state_ref.to(torch::kFloat32))
          .abs();
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/1e-2))
      << "max out diff: " << out_abs_diff.max().item<float>()
      << ", mean out diff: " << out_abs_diff.mean().item<float>();
  EXPECT_TRUE(test::scaled_close(final_state,
                                 final_state_ref,
                                 /*rtol=*/1e-2,
                                 /*atol=*/1e-2))
      << "max state diff: " << state_abs_diff.max().item<float>()
      << ", mean state diff: " << state_abs_diff.mean().item<float>();
}

void Qwen3_5GatedDeltaNetOpsTest::
    check_fused_sigmoid_gating_delta_rule_update_supports_dense_kda_and_out_of_place_state() {
  const int64_t batch_size = 2;
  const int64_t num_tokens = 2;
  const int64_t num_k_heads = 1;
  const int64_t num_v_heads = 1;
  const int64_t head_k_dim = 128;
  const int64_t head_v_dim = 256;

  auto q = MakeNoise("sigmoid_update.kda.q",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto k = MakeNoise("sigmoid_update.kda.k",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto v = MakeNoise("sigmoid_update.kda.v",
                     {batch_size, num_tokens, num_v_heads, head_v_dim},
                     0.02f);
  auto a = MakeNoise("sigmoid_update.kda.a",
                     {batch_size * num_tokens, num_v_heads * head_k_dim},
                     0.02f);
  auto b = MakeNoise(
      "sigmoid_update.kda.b", {batch_size * num_tokens, num_v_heads}, 0.02f);
  auto a_log = MakeNoise("sigmoid_update.kda.A_log", {num_v_heads}, 0.02f);
  auto dt_bias = MakeNoise(
      "sigmoid_update.kda.dt_bias", {num_v_heads * head_k_dim}, 0.02f);
  auto initial_state =
      MakeNoise("sigmoid_update.kda.initial_state",
                {batch_size * num_tokens, num_v_heads, head_v_dim, head_k_dim},
                0.01f,
                torch::kFloat32);

  double scale = 1.0 / std::sqrt(static_cast<double>(head_k_dim));
  auto update_state = initial_state.clone();
  torch::Tensor q_ref = L2NormalizeLastDim(q).to(torch::kFloat32) * scale;
  torch::Tensor k_ref = L2NormalizeLastDim(k).to(torch::kFloat32);
  torch::Tensor v_ref = v.to(torch::kFloat32);
  torch::Tensor a_ref =
      a.view({batch_size, num_tokens, num_v_heads, head_k_dim});
  torch::Tensor b_ref = b.view({batch_size, num_tokens, num_v_heads});
  torch::Tensor dt_bias_ref =
      dt_bias.view({num_v_heads, head_k_dim}).to(torch::kFloat32);
  torch::Tensor out_ref = torch::empty_like(v);
  torch::Tensor final_state_ref = torch::empty_like(initial_state);
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    torch::Tensor running_state =
        initial_state.select(/*dim=*/0, batch * num_tokens).clone();
    for (int64_t token = 0; token < num_tokens; ++token) {
      for (int64_t hv = 0; hv < num_v_heads; ++hv) {
        torch::Tensor state_h = running_state.select(/*dim=*/0, hv);
        torch::Tensor decay = torch::exp(
            -torch::exp(a_log.select(/*dim=*/0, hv).to(torch::kFloat32)) *
            torch::nn::functional::softplus(
                a_ref.select(/*dim=*/0, batch)
                        .select(/*dim=*/0, token)
                        .select(/*dim=*/0, hv)
                        .to(torch::kFloat32) +
                    dt_bias_ref.select(/*dim=*/0, hv),
                torch::nn::functional::SoftplusFuncOptions()
                    .beta(1.0)
                    .threshold(20.0)));
        torch::Tensor q_token = q_ref.select(/*dim=*/0, batch)
                                    .select(/*dim=*/0, token)
                                    .select(/*dim=*/0, hv);
        torch::Tensor k_token = k_ref.select(/*dim=*/0, batch)
                                    .select(/*dim=*/0, token)
                                    .select(/*dim=*/0, hv);
        torch::Tensor v_token = v_ref.select(/*dim=*/0, batch)
                                    .select(/*dim=*/0, token)
                                    .select(/*dim=*/0, hv);
        state_h.mul_(decay.unsqueeze(/*dim=*/0));
        torch::Tensor beta = torch::sigmoid(b_ref.select(/*dim=*/0, batch)
                                                .select(/*dim=*/0, token)
                                                .select(/*dim=*/0, hv)
                                                .to(torch::kFloat32));
        torch::Tensor value_delta =
            (v_token -
             (state_h * k_token.unsqueeze(/*dim=*/0)).sum(/*dim=*/-1)) *
            beta;
        state_h.add_(value_delta.unsqueeze(/*dim=*/1) *
                     k_token.unsqueeze(/*dim=*/0));
        out_ref.select(/*dim=*/0, batch)
            .select(/*dim=*/0, token)
            .select(/*dim=*/0, hv)
            .copy_((state_h * q_token.unsqueeze(/*dim=*/0))
                       .sum(/*dim=*/-1)
                       .to(out_ref.scalar_type()));
      }
      final_state_ref.select(/*dim=*/0, batch * num_tokens + token)
          .copy_(running_state);
    }
  }

  torch::Tensor state_indices;
  torch::Tensor cu_seqlens;
  auto [out, final_state] = fused_sigmoid_gating_delta_rule_update(
      a_log,
      a,
      b,
      dt_bias,
      q,
      k,
      v,
      update_state,
      state_indices,
      cu_seqlens,
      scale,
      /*use_qk_l2norm_in_kernel=*/true,
      /*softplus_beta=*/1.0f,
      /*softplus_threshold=*/20.0f,
      /*num_accepted_tokens_opt=*/std::nullopt,
      /*inplace_final_state=*/false,
      /*is_kda=*/true);
  Sync();

  EXPECT_EQ(
      out.sizes(),
      torch::IntArrayRef({batch_size, num_tokens, num_v_heads, head_v_dim}));
  EXPECT_EQ(
      final_state.sizes(),
      torch::IntArrayRef(
          {batch_size * num_tokens, num_v_heads, head_v_dim, head_k_dim}));
  EXPECT_TRUE(test::scaled_close(out, out_ref, /*rtol=*/1e-2, /*atol=*/1e-2));
  EXPECT_TRUE(test::scaled_close(
      final_state, final_state_ref, /*rtol=*/1e-2, /*atol=*/1e-2));
}

void Qwen3_5GatedDeltaNetOpsTest::
    check_fused_sigmoid_gating_delta_rule_update_common_api_passes_accepted_prefix() {
  const int64_t num_k_heads = 16;
  const int64_t num_v_heads = 32;
  const int64_t head_k_dim = 128;
  const int64_t head_v_dim = 128;
  const int64_t batch_size = 1;
  const int64_t num_tokens = 4;
  auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(device_);

  auto q = MakeNoise("sigmoid_update_api.q",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto k = MakeNoise("sigmoid_update_api.k",
                     {batch_size, num_tokens, num_k_heads, head_k_dim},
                     0.02f);
  auto v = MakeNoise("sigmoid_update_api.v",
                     {batch_size, num_tokens, num_v_heads, head_v_dim},
                     0.02f);
  auto a = MakeNoise("sigmoid_update_api.a", {num_tokens, num_v_heads}, 0.02f);
  auto b = MakeNoise("sigmoid_update_api.b", {num_tokens, num_v_heads}, 0.02f);
  auto a_log = MakeNoise("sigmoid_update_api.A_log", {num_v_heads}, 0.02f);
  auto dt_bias = MakeNoise("sigmoid_update_api.dt_bias", {num_v_heads}, 0.02f);
  auto initial_state =
      MakeNoise("sigmoid_update_api.initial_state",
                {num_tokens + 1, num_v_heads, head_v_dim, head_k_dim},
                0.01f,
                torch::kFloat32);
  auto ssm_state_indices =
      torch::arange(1, num_tokens + 1, opts_int).unsqueeze(0);
  auto cu_seqlens = torch::tensor(
      std::vector<int32_t>{0, static_cast<int32_t>(num_tokens)}, opts_int);
  auto num_accepted_tokens = torch::full({1}, /*value=*/3, opts_int);
  double scale = 1.0 / std::sqrt(static_cast<double>(head_k_dim));

  auto expected_state = initial_state.clone();
  auto [expected_out, expected_final_state] =
      fused_sigmoid_gating_delta_rule_update(a_log,
                                             a,
                                             b,
                                             dt_bias,
                                             q,
                                             k,
                                             v,
                                             expected_state,
                                             ssm_state_indices,
                                             cu_seqlens,
                                             scale,
                                             /*use_qk_l2norm_in_kernel=*/true,
                                             /*softplus_beta=*/1.0f,
                                             /*softplus_threshold=*/20.0f,
                                             num_accepted_tokens);
  Sync();

  xllm::kernel::FusedSigmoidGatingDeltaRuleUpdateParams params;
  params.A_log = a_log;
  params.a = a.clone();
  params.dt_bias = dt_bias;
  params.q = q.clone();
  params.k = k.clone();
  params.v = v.clone();
  params.b = b.clone();
  params.initial_state_source = initial_state.clone();
  params.initial_state_indices = ssm_state_indices;
  params.cu_seqlens = cu_seqlens;
  params.scale = static_cast<float>(scale);
  params.use_qk_l2norm_in_kernel = true;
  params.softplus_beta = 1.0f;
  params.softplus_threshold = 20.0f;
  params.num_accepted_tokens = num_accepted_tokens;
  torch::Tensor out =
      xllm::kernel::fused_sigmoid_gating_delta_rule_update(params);
  Sync();

  EXPECT_EQ(out.sizes(), expected_out.sizes());
  EXPECT_TRUE(test::scaled_close(out,
                                 expected_out,
                                 /*rtol=*/1e-3,
                                 /*atol=*/1e-4));
  EXPECT_TRUE(test::scaled_close(params.initial_state_source,
                                 expected_final_state,
                                 /*rtol=*/1e-3,
                                 /*atol=*/1e-4));
}

TEST_F(Qwen3_5GatedDeltaNetOpsTest, ConvolutionPrefillDecodeAndVarlen) {
  {
    SCOPED_TRACE("CausalConv1dFnPrefill");
    ASSERT_NO_FATAL_FAILURE(check_causal_conv1d_fn_prefill());
  }
  {
    SCOPED_TRACE("CausalConv1dUpdateDecode");
    ASSERT_NO_FATAL_FAILURE(check_causal_conv1d_update_decode());
  }
  {
    SCOPED_TRACE("CausalConv1dUpdateDecodeSupportsDefaultsAndNoActivation");
    ASSERT_NO_FATAL_FAILURE(
        check_causal_conv1d_update_decode_supports_defaults_and_no_activation());
  }
  {
    SCOPED_TRACE("CausalConv1dUpdateDecodeSupportsVarlen");
    ASSERT_NO_FATAL_FAILURE(
        check_causal_conv1d_update_decode_supports_varlen());
  }
}

TEST_F(Qwen3_5GatedDeltaNetOpsTest,
       SigmoidUpdatePreservesStateAndAcceptedPrefix) {
  {
    SCOPED_TRACE("FusedSigmoidGatingDeltaRuleUpdateMatchesReference");
    ASSERT_NO_FATAL_FAILURE(
        check_fused_sigmoid_gating_delta_rule_update_matches_reference());
  }
  {
    SCOPED_TRACE(
        "FusedSigmoidGatingDeltaRuleUpdateSupportsDenseKdaAndOutOfPlaceState");
    ASSERT_NO_FATAL_FAILURE(
        check_fused_sigmoid_gating_delta_rule_update_supports_dense_kda_and_out_of_place_state());
  }
  {
    SCOPED_TRACE(
        "FusedSigmoidGatingDeltaRuleUpdateCommonApiPassesAcceptedPrefix");
    ASSERT_NO_FATAL_FAILURE(
        check_fused_sigmoid_gating_delta_rule_update_common_api_passes_accepted_prefix());
  }
}

TEST_F(Qwen3_5GatedDeltaNetOpsTest, VerifyWidthsPreserveAcceptedCheckpoints) {
  for (int64_t width : {2, 3, 4}) {
    SCOPED_TRACE(width);
    ASSERT_NO_FATAL_FAILURE(
        check_causal_conv1d_update_uses_accepted_prefix(width));
  }
}

}  // namespace
}  // namespace layer
}  // namespace xllm
