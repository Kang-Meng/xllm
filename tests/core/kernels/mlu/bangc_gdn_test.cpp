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

#include "kernels/mlu/bangc/include/bangc_gdn.h"

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr double kL2Eps = 1.0e-6;
constexpr double kSoftplusThreshold = 20.0;

inline double softplus_f64(double x) {
  return x > kSoftplusThreshold ? x : std::log1p(std::exp(x));
}

inline double sigmoid_f64(double x) {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

// Single-token FP64 reference step updating ssm_state [V, K] in place.
void gdn_step_ref_f64(const double* q_raw,
                      const double* k_raw,
                      const double* v_raw,
                      double a_val,
                      double b_val,
                      double a_log_val,
                      double dt_bias_val,
                      double scale,
                      bool normalize,
                      double* state_vk,
                      double* out_v) {
  double q[kHeadDim];
  double k[kHeadDim];
  if (normalize) {
    double q_sq = 0.0;
    double k_sq = 0.0;
    for (int64_t d = 0; d < kHeadDim; ++d) {
      q_sq += q_raw[d] * q_raw[d];
      k_sq += k_raw[d] * k_raw[d];
    }
    const double q_inv = 1.0 / std::sqrt(q_sq + kL2Eps);
    const double k_inv = 1.0 / std::sqrt(k_sq + kL2Eps);
    for (int64_t d = 0; d < kHeadDim; ++d) {
      q[d] = q_raw[d] * q_inv * scale;
      k[d] = k_raw[d] * k_inv;
    }
  } else {
    for (int64_t d = 0; d < kHeadDim; ++d) {
      q[d] = q_raw[d] * scale;
      k[d] = k_raw[d];
    }
  }

  const double g = -std::exp(a_log_val) * softplus_f64(a_val + dt_bias_val);
  const double decay = std::exp(g);
  const double beta = sigmoid_f64(b_val);

  for (int64_t v = 0; v < kHeadDim; ++v) {
    double* row = state_vk + v * kHeadDim;
    double kv_mem = 0.0;
    for (int64_t j = 0; j < kHeadDim; ++j) {
      row[j] *= decay;
      kv_mem += row[j] * k[j];
    }
    const double delta = (v_raw[v] - kv_mem) * beta;
    double acc = 0.0;
    for (int64_t j = 0; j < kHeadDim; ++j) {
      row[j] += delta * k[j];
      acc += row[j] * q[j];
    }
    out_v[v] = acc;
  }
}

std::tuple<torch::Tensor, torch::Tensor> prefill_reference(
    const torch::Tensor& packed_bf16,
    const torch::Tensor& a_bf16,
    const torch::Tensor& b_bf16,
    const torch::Tensor& a_log_bf16,
    const torch::Tensor& dt_bias_bf16,
    const torch::Tensor& cache_f32,
    const std::vector<int32_t>& slots,
    const std::vector<bool>& has_initial,
    const std::vector<int32_t>& cu_seqlens,
    int64_t key_heads,
    int64_t value_heads) {
  auto packed = packed_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a = a_bf16.cpu().to(torch::kFloat64).contiguous();
  auto b = b_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a_log = a_log_bf16.cpu().to(torch::kFloat64).contiguous();
  auto dt_bias = dt_bias_bf16.cpu().to(torch::kFloat64).contiguous();
  auto cache = cache_f32.cpu().to(torch::kFloat64).clone().contiguous();

  const int64_t tokens = packed.size(0);
  const int64_t qkv_stride = packed.size(1);
  const int64_t heads_per_q = value_heads / key_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  auto out = torch::zeros({1, tokens, value_heads, kHeadDim}, torch::kFloat64);
  const double* p_ptr = packed.data_ptr<double>();
  const double* a_ptr = a.data_ptr<double>();
  const double* b_ptr = b.data_ptr<double>();
  const double* alog_ptr = a_log.data_ptr<double>();
  const double* bias_ptr = dt_bias.data_ptr<double>();
  double* c_ptr = cache.data_ptr<double>();
  double* o_ptr = out.data_ptr<double>();

  const int64_t num_seqs = static_cast<int64_t>(slots.size());
  for (int64_t s = 0; s < num_seqs; ++s) {
    const int32_t slot = slots[s];
    const int32_t begin = cu_seqlens[s];
    const int32_t end = cu_seqlens[s + 1];
    if (slot <= 0) {
      continue;
    }
    for (int64_t vh = 0; vh < value_heads; ++vh) {
      const int64_t qh = vh / heads_per_q;
      double* st = c_ptr + (static_cast<int64_t>(slot) * value_heads + vh) *
                               kHeadDim * kHeadDim;
      if (!has_initial[s]) {
        std::fill(st, st + kHeadDim * kHeadDim, 0.0);
      }
      for (int32_t t = begin; t < end; ++t) {
        const double* tok = p_ptr + static_cast<int64_t>(t) * qkv_stride;
        const double* q = tok + qh * kHeadDim;
        const double* k = tok + (key_heads + qh) * kHeadDim;
        const double* v = tok + (2 * key_heads + vh) * kHeadDim;
        double* dst =
            o_ptr + (static_cast<int64_t>(t) * value_heads + vh) * kHeadDim;
        gdn_step_ref_f64(q,
                         k,
                         v,
                         a_ptr[static_cast<int64_t>(t) * value_heads + vh],
                         b_ptr[static_cast<int64_t>(t) * value_heads + vh],
                         alog_ptr[vh],
                         bias_ptr[vh],
                         scale,
                         /*normalize=*/true,
                         st,
                         dst);
      }
    }
  }
  return {out.to(torch::kFloat32), cache.to(torch::kFloat32)};
}

std::tuple<torch::Tensor, torch::Tensor> decode_reference(
    const torch::Tensor& packed_bf16,
    const torch::Tensor& a_bf16,
    const torch::Tensor& b_bf16,
    const torch::Tensor& a_log_bf16,
    const torch::Tensor& dt_bias_bf16,
    const torch::Tensor& cache_f32,
    const std::vector<int32_t>& slots,
    int64_t key_heads,
    int64_t value_heads,
    double scale) {
  auto packed = packed_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a = a_bf16.cpu().to(torch::kFloat64).contiguous();
  auto b = b_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a_log = a_log_bf16.cpu().to(torch::kFloat64).contiguous();
  auto dt_bias = dt_bias_bf16.cpu().to(torch::kFloat64).contiguous();
  auto cache = cache_f32.cpu().to(torch::kFloat64).clone().contiguous();

  const int64_t batch = static_cast<int64_t>(slots.size());
  const int64_t qkv_stride = packed.size(1);
  const int64_t heads_per_q = value_heads / key_heads;
  auto out = torch::zeros({batch, 1, value_heads, kHeadDim}, torch::kFloat64);

  const double* p_ptr = packed.data_ptr<double>();
  const double* a_ptr = a.data_ptr<double>();
  const double* b_ptr = b.data_ptr<double>();
  const double* alog_ptr = a_log.data_ptr<double>();
  const double* bias_ptr = dt_bias.data_ptr<double>();
  double* c_ptr = cache.data_ptr<double>();
  double* o_ptr = out.data_ptr<double>();

  for (int64_t i = 0; i < batch; ++i) {
    const int32_t slot = slots[i];
    if (slot <= 0) {
      continue;
    }
    const double* tok = p_ptr + i * qkv_stride;
    for (int64_t vh = 0; vh < value_heads; ++vh) {
      const int64_t qh = vh / heads_per_q;
      double* st = c_ptr + (static_cast<int64_t>(slot) * value_heads + vh) *
                               kHeadDim * kHeadDim;
      double* dst = o_ptr + (i * value_heads + vh) * kHeadDim;
      gdn_step_ref_f64(tok + qh * kHeadDim,
                       tok + (key_heads + qh) * kHeadDim,
                       tok + (2 * key_heads + vh) * kHeadDim,
                       a_ptr[i * value_heads + vh],
                       b_ptr[i * value_heads + vh],
                       alog_ptr[vh],
                       bias_ptr[vh],
                       scale,
                       /*normalize=*/true,
                       st,
                       dst);
    }
  }
  return {out.to(torch::kFloat32), cache.to(torch::kFloat32)};
}

std::tuple<torch::Tensor, torch::Tensor> spec_verify_reference(
    const torch::Tensor& packed_bf16,
    const torch::Tensor& a_bf16,
    const torch::Tensor& b_bf16,
    const torch::Tensor& a_log_bf16,
    const torch::Tensor& dt_bias_bf16,
    const torch::Tensor& cache_f32,
    const std::vector<std::vector<int32_t>>& slot_table,
    const std::vector<int32_t>& num_accepted,
    int64_t key_heads,
    int64_t value_heads,
    double scale) {
  auto packed = packed_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a = a_bf16.cpu().to(torch::kFloat64).contiguous();
  auto b = b_bf16.cpu().to(torch::kFloat64).contiguous();
  auto a_log = a_log_bf16.cpu().to(torch::kFloat64).contiguous();
  auto dt_bias = dt_bias_bf16.cpu().to(torch::kFloat64).contiguous();
  auto cache = cache_f32.cpu().to(torch::kFloat64).clone().contiguous();

  const int64_t batch = static_cast<int64_t>(slot_table.size());
  const int64_t width = static_cast<int64_t>(slot_table[0].size());
  const int64_t qkv_stride = packed.size(1);
  const int64_t heads_per_q = value_heads / key_heads;
  auto out =
      torch::zeros({batch * width, value_heads, kHeadDim}, torch::kFloat64);

  const double* p_ptr = packed.data_ptr<double>();
  const double* a_ptr = a.data_ptr<double>();
  const double* b_ptr = b.data_ptr<double>();
  const double* alog_ptr = a_log.data_ptr<double>();
  const double* bias_ptr = dt_bias.data_ptr<double>();
  double* c_ptr = cache.data_ptr<double>();
  double* o_ptr = out.data_ptr<double>();

  std::vector<double> work(kHeadDim * kHeadDim);
  for (int64_t s = 0; s < batch; ++s) {
    const int32_t init_idx = num_accepted[s] - 1;
    const int32_t src_slot = slot_table[s][init_idx];
    if (src_slot <= 0) {
      continue;
    }
    for (int64_t vh = 0; vh < value_heads; ++vh) {
      const int64_t qh = vh / heads_per_q;
      const double* init_st =
          c_ptr + (static_cast<int64_t>(src_slot) * value_heads + vh) *
                      kHeadDim * kHeadDim;
      std::copy(init_st, init_st + kHeadDim * kHeadDim, work.begin());

      for (int64_t w = 0; w < width; ++w) {
        const int64_t t = s * width + w;
        const double* tok = p_ptr + t * qkv_stride;
        double* dst = o_ptr + (t * value_heads + vh) * kHeadDim;
        gdn_step_ref_f64(tok + qh * kHeadDim,
                         tok + (key_heads + qh) * kHeadDim,
                         tok + (2 * key_heads + vh) * kHeadDim,
                         a_ptr[t * value_heads + vh],
                         b_ptr[t * value_heads + vh],
                         alog_ptr[vh],
                         bias_ptr[vh],
                         scale,
                         /*normalize=*/true,
                         work.data(),
                         dst);
        const int32_t dst_slot = slot_table[s][w];
        if (dst_slot > 0) {
          double* dst_st =
              c_ptr + (static_cast<int64_t>(dst_slot) * value_heads + vh) *
                          kHeadDim * kHeadDim;
          std::copy(work.begin(), work.end(), dst_st);
        }
      }
    }
  }
  return {out.to(torch::kFloat32), cache.to(torch::kFloat32)};
}

torch::Tensor make_chunk_indices(const std::vector<int32_t>& seqlens,
                                 const torch::Device& device) {
  std::vector<int32_t> flat;
  for (int32_t s = 0; s < static_cast<int32_t>(seqlens.size()); ++s) {
    const int32_t chunks = (seqlens[s] + 63) / 64;
    for (int32_t c = 0; c < chunks; ++c) {
      flat.push_back(s);
      flat.push_back(c);
    }
  }
  const int64_t total_chunks = static_cast<int64_t>(flat.size()) / 2;
  return torch::tensor(flat, torch::kInt32).view({total_chunks, 2}).to(device);
}

TEST(BangcGdnTest, PrefillMultiRatioVarlenAndDispatchPaths) {
  const torch::Device device(torch::kPrivateUse1, 0);
  torch::manual_seed(101);

  struct PrefillCase {
    int64_t key_heads;
    int64_t value_heads;
    std::vector<int32_t> seqlens;
    std::vector<bool> has_initial;
  };

  // Covers 1:1 (Qwen3.5-0.8B/2B), 2:1 (35B-A3B), 3:1 (27B/Qwen3.8-27B),
  // 4:1 (122B/397B), and 8:1 (Qwen3.8-2.4T), across short-context zero-ws,
  // multi-chunk non-64-aligned varlen, 2-stage BV=32/64/128, fused_paired,
  // and true-3:1 fused_triple paths.
  const std::vector<PrefillCase> cases = {
      {4, 4, {73, 19}, {true, false}},
      {8, 16, {64, 100}, {false, true}},
      {8, 16, {135, 65, 96, 128}, {true, false, true, false}},
      {16, 32, {64, 128}, {true, false}},
      {16, 48, {130, 70}, {true, false}},
      {8, 32, {80, 140}, {false, true}},
      {16, 64, {128, 64}, {true, true}},
      {2, 16, {192, 50}, {true, false}},
      {16, 128, {64}, {true}},
  };

  for (const auto& tc : cases) {
    const int64_t num_seqs = static_cast<int64_t>(tc.seqlens.size());
    std::vector<int32_t> cu_vec(num_seqs + 1, 0);
    for (int64_t i = 0; i < num_seqs; ++i) {
      cu_vec[i + 1] = cu_vec[i] + tc.seqlens[i];
    }
    const int64_t total_tokens = cu_vec.back();
    const int64_t qkv_dim = (2 * tc.key_heads + tc.value_heads) * kHeadDim;

    auto packed_cpu = (torch::randn({total_tokens, qkv_dim}) * 0.25f)
                          .to(torch::kBFloat16)
                          .contiguous();
    auto a_cpu = (torch::randn({total_tokens, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto b_cpu = (torch::randn({total_tokens, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto a_log_cpu = (torch::randn({tc.value_heads}) * 0.3f - 1.0f)
                         .to(torch::kBFloat16)
                         .contiguous();
    auto dt_bias_cpu = (torch::randn({tc.value_heads}) * 0.2f)
                           .to(torch::kBFloat16)
                           .contiguous();

    const int64_t num_slots = num_seqs + 2;
    auto cache_cpu =
        (torch::randn({num_slots, tc.value_heads, kHeadDim, kHeadDim}) * 0.1f)
            .to(torch::kFloat32)
            .contiguous();
    // Sentinel values on slot 0 to verify untouched slots remain bit-exact.
    cache_cpu.select(0, 0).fill_(3.25f);

    std::vector<int32_t> slots(num_seqs);
    for (int64_t i = 0; i < num_seqs; ++i) {
      slots[i] = static_cast<int32_t>(i + 1);
    }

    auto [ref_out, ref_cache] = prefill_reference(packed_cpu,
                                                  a_cpu,
                                                  b_cpu,
                                                  a_log_cpu,
                                                  dt_bias_cpu,
                                                  cache_cpu,
                                                  slots,
                                                  tc.has_initial,
                                                  cu_vec,
                                                  tc.key_heads,
                                                  tc.value_heads);

    auto cache_mlu = cache_cpu.to(device).contiguous();
    std::vector<uint8_t> has_init_u8(tc.has_initial.begin(),
                                     tc.has_initial.end());
    auto has_init_mlu =
        torch::tensor(has_init_u8, torch::kUInt8).to(torch::kBool).to(device);
    auto slots_mlu = torch::tensor(slots, torch::kInt32).to(device);
    auto cu_mlu = torch::tensor(cu_vec, torch::kInt32).to(device);
    auto ci_mlu = make_chunk_indices(tc.seqlens, device);

    auto out_mlu = gdn_prefill(packed_cpu.to(device),
                               a_cpu.to(device),
                               b_cpu.to(device),
                               a_log_cpu.to(device),
                               dt_bias_cpu.to(device),
                               cache_mlu,
                               slots_mlu,
                               has_init_mlu,
                               cu_mlu,
                               ci_mlu,
                               tc.key_heads);
    torch_mlu::synchronize();

    const double out_max_diff = (out_mlu.cpu().to(torch::kFloat32) - ref_out)
                                    .abs()
                                    .max()
                                    .item<double>();
    const double state_max_diff =
        (cache_mlu.cpu() - ref_cache).abs().max().item<double>();
    EXPECT_LT(out_max_diff, 1.5e-2)
        << "Prefill out mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads;
    EXPECT_LT(state_max_diff, 2.0e-2)
        << "Prefill state mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads;
    EXPECT_TRUE(
        torch::equal(cache_mlu.cpu().select(0, 0), cache_cpu.select(0, 0)));
  }
}

TEST(BangcGdnTest, DecodeMultiRatioDispatchAndPaddingProtection) {
  const torch::Device device(torch::kPrivateUse1, 0);
  torch::manual_seed(202);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  struct DecodeCase {
    int64_t key_heads;
    int64_t value_heads;
    int64_t batch;
  };

  // Exercises 1:1, 2:1, 3:1, 4:1, 8:1 across small-batch direct (<64 heads),
  // odd-wave single128, and large-batch paired paths.
  const std::vector<DecodeCase> cases = {
      {4, 4, 3},
      {8, 16, 2},
      {8, 16, 5},
      {16, 32, 4},
      {16, 48, 3},
      {8, 32, 3},
      {16, 64, 2},
      {2, 16, 5},
      {16, 128, 2},
  };

  for (const auto& tc : cases) {
    const int64_t batch = tc.batch + 1;  // Last row is a padded slot (-1).
    const int64_t qkv_dim = (2 * tc.key_heads + tc.value_heads) * kHeadDim;
    auto packed_cpu = (torch::randn({batch, qkv_dim}) * 0.25f)
                          .to(torch::kBFloat16)
                          .contiguous();
    auto a_cpu = (torch::randn({batch, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto b_cpu = (torch::randn({batch, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto a_log_cpu = (torch::randn({tc.value_heads}) * 0.3f - 1.0f)
                         .to(torch::kBFloat16)
                         .contiguous();
    auto dt_bias_cpu = (torch::randn({tc.value_heads}) * 0.2f)
                           .to(torch::kBFloat16)
                           .contiguous();

    auto cache_cpu =
        (torch::randn({tc.batch + 2, tc.value_heads, kHeadDim, kHeadDim}) *
         0.1f)
            .to(torch::kFloat32)
            .contiguous();
    cache_cpu.select(0, 0).fill_(5.5f);

    std::vector<int32_t> slots(batch);
    for (int64_t i = 0; i < tc.batch; ++i) {
      slots[i] = static_cast<int32_t>(i + 1);
    }
    slots[tc.batch] = -1;

    auto [ref_out, ref_cache] = decode_reference(packed_cpu,
                                                 a_cpu,
                                                 b_cpu,
                                                 a_log_cpu,
                                                 dt_bias_cpu,
                                                 cache_cpu,
                                                 slots,
                                                 tc.key_heads,
                                                 tc.value_heads,
                                                 scale);

    auto cache_mlu = cache_cpu.to(device).contiguous();
    auto slots_mlu = torch::tensor(slots, torch::kInt32).to(device);
    auto out_mlu = gdn_decode(packed_cpu.to(device),
                              a_cpu.to(device),
                              b_cpu.to(device),
                              a_log_cpu.to(device),
                              dt_bias_cpu.to(device),
                              cache_mlu,
                              slots_mlu,
                              tc.key_heads,
                              scale,
                              /*normalize=*/true);
    torch_mlu::synchronize();

    auto out_cpu = out_mlu.cpu().to(torch::kFloat32);
    const double out_max_diff = (out_cpu - ref_out).abs().max().item<double>();
    const double state_max_diff =
        (cache_mlu.cpu() - ref_cache).abs().max().item<double>();
    EXPECT_LT(out_max_diff, 5.0e-3)
        << "Decode out mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads << " B=" << tc.batch;
    EXPECT_LT(state_max_diff, 5.0e-3)
        << "Decode state mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads << " B=" << tc.batch;
    EXPECT_TRUE(torch::equal(out_cpu.select(0, tc.batch),
                             torch::zeros_like(out_cpu.select(0, tc.batch))));
    EXPECT_TRUE(
        torch::equal(cache_mlu.cpu().select(0, 0), cache_cpu.select(0, 0)));
  }
}

TEST(BangcGdnTest, SpecVerifyMultiRatioWidthsPartialAcceptAndPadding) {
  const torch::Device device(torch::kPrivateUse1, 0);
  torch::manual_seed(303);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  struct SpecCase {
    int64_t key_heads;
    int64_t value_heads;
    int64_t batch;
    int64_t width;
  };

  const std::vector<SpecCase> cases = {
      {4, 4, 2, 2},
      {8, 16, 3, 1},
      {8, 16, 4, 3},
      {16, 32, 3, 4},
      {16, 48, 2, 4},
      {8, 32, 3, 2},
      {16, 64, 2, 4},
      {4, 32, 2, 4},
  };

  for (const auto& tc : cases) {
    const int64_t batch = tc.batch + 1;  // Last sequence is padded (-1).
    const int64_t total_tokens = batch * tc.width;
    const int64_t qkv_dim = (2 * tc.key_heads + tc.value_heads) * kHeadDim;

    auto packed_cpu = (torch::randn({total_tokens, qkv_dim}) * 0.25f)
                          .to(torch::kBFloat16)
                          .contiguous();
    auto a_cpu = (torch::randn({total_tokens, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto b_cpu = (torch::randn({total_tokens, tc.value_heads}) * 0.5f)
                     .to(torch::kBFloat16)
                     .contiguous();
    auto a_log_cpu = (torch::randn({tc.value_heads}) * 0.3f - 1.0f)
                         .to(torch::kBFloat16)
                         .contiguous();
    auto dt_bias_cpu = (torch::randn({tc.value_heads}) * 0.2f)
                           .to(torch::kBFloat16)
                           .contiguous();

    const int64_t num_slots = tc.batch * tc.width + 2;
    auto cache_cpu =
        (torch::randn({num_slots, tc.value_heads, kHeadDim, kHeadDim}) * 0.1f)
            .to(torch::kFloat32)
            .contiguous();
    cache_cpu.select(0, 0).fill_(7.25f);

    std::vector<std::vector<int32_t>> slot_table(
        batch, std::vector<int32_t>(tc.width, -1));
    std::vector<int32_t> slot_flat;
    std::vector<int32_t> accepted(batch, 1);
    std::vector<int32_t> cu_vec(batch + 1, 0);
    for (int64_t s = 0; s < batch; ++s) {
      cu_vec[s + 1] = static_cast<int32_t>((s + 1) * tc.width);
      if (s < tc.batch) {
        accepted[s] = static_cast<int32_t>((s % tc.width) + 1);
        for (int64_t w = 0; w < tc.width; ++w) {
          slot_table[s][w] = static_cast<int32_t>(1 + s * tc.width + w);
        }
      }
      for (int64_t w = 0; w < tc.width; ++w) {
        slot_flat.push_back(slot_table[s][w]);
      }
    }

    auto [ref_out, ref_cache] = spec_verify_reference(packed_cpu,
                                                      a_cpu,
                                                      b_cpu,
                                                      a_log_cpu,
                                                      dt_bias_cpu,
                                                      cache_cpu,
                                                      slot_table,
                                                      accepted,
                                                      tc.key_heads,
                                                      tc.value_heads,
                                                      scale);

    auto cache_mlu = cache_cpu.to(device).contiguous();
    auto slot_table_mlu = torch::tensor(slot_flat, torch::kInt32)
                              .view({batch, tc.width})
                              .to(device);
    auto cu_mlu = torch::tensor(cu_vec, torch::kInt32).to(device);
    auto acc_mlu = torch::tensor(accepted, torch::kInt32).to(device);

    auto out_mlu = gdn_spec_verify(packed_cpu.to(device),
                                   a_cpu.to(device),
                                   b_cpu.to(device),
                                   a_log_cpu.to(device),
                                   dt_bias_cpu.to(device),
                                   cache_mlu,
                                   slot_table_mlu,
                                   cu_mlu,
                                   acc_mlu,
                                   tc.key_heads,
                                   scale,
                                   /*normalize=*/true);
    torch_mlu::synchronize();

    auto out_cpu = out_mlu.cpu().to(torch::kFloat32);
    const double out_max_diff = (out_cpu - ref_out).abs().max().item<double>();
    const double state_max_diff =
        (cache_mlu.cpu() - ref_cache).abs().max().item<double>();
    EXPECT_LT(out_max_diff, 5.0e-3)
        << "SpecVerify out mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads << " W=" << tc.width;
    EXPECT_LT(state_max_diff, 5.0e-3)
        << "SpecVerify state mismatch for H=" << tc.key_heads
        << " HV=" << tc.value_heads << " W=" << tc.width;
    EXPECT_TRUE(
        torch::equal(cache_mlu.cpu().select(0, 0), cache_cpu.select(0, 0)));
  }
}

TEST(BangcGdnTest, DecodeAndSpecVerifyMluGraphReplayBitExact) {
  const torch::Device device(torch::kPrivateUse1, 0);
  torch::manual_seed(404);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  // 1) Decode MLU Graph capture & replay (3:1, H=16, HV=48, B=5).
  {
    const int64_t H = 16;
    const int64_t HV = 48;
    const int64_t B = 5;
    const int64_t qkv_dim = (2 * H + HV) * kHeadDim;
    auto packed =
        (torch::randn({B, qkv_dim}) * 0.25f).to(torch::kBFloat16).to(device);
    auto a = (torch::randn({B, HV}) * 0.5f).to(torch::kBFloat16).to(device);
    auto b = (torch::randn({B, HV}) * 0.5f).to(torch::kBFloat16).to(device);
    auto a_log =
        (torch::randn({HV}) * 0.3f - 1.0f).to(torch::kBFloat16).to(device);
    auto dt_bias = (torch::randn({HV}) * 0.2f).to(torch::kBFloat16).to(device);
    auto cache_init = (torch::randn({B + 2, HV, kHeadDim, kHeadDim}) * 0.1f)
                          .to(torch::kFloat32)
                          .to(device);
    auto slots = torch::arange(1, B + 1, torch::kInt32).to(device);

    auto cache_eager = cache_init.clone();
    auto out_eager = gdn_decode(
        packed, a, b, a_log, dt_bias, cache_eager, slots, H, scale, true);
    torch_mlu::synchronize();

    auto cache_graph = cache_init.clone();
    torch::Tensor out_graph;
    {
      torch_mlu::mlu::MLUStreamGuard stream(
          torch_mlu::getStreamFromPool(false, 0));
      // Warmup on capture stream before beginning capture.
      gdn_decode(
          packed, a, b, a_log, dt_bias, cache_graph, slots, H, scale, true);
      torch_mlu::synchronize();

      torch_mlu::MLUGraph graph;
      cache_graph.copy_(cache_init);
      graph.capture_begin();
      out_graph = gdn_decode(
          packed, a, b, a_log, dt_bias, cache_graph, slots, H, scale, true);
      graph.capture_end();

      cache_graph.copy_(cache_init);
      graph.replay();
      torch_mlu::synchronize();
    }
    EXPECT_TRUE(torch::equal(out_graph.cpu(), out_eager.cpu()));
    EXPECT_TRUE(torch::equal(cache_graph.cpu(), cache_eager.cpu()));
  }

  // 2) SpecVerify MLU Graph capture & replay (4:1, H=16, HV=64, B=3, W=4).
  {
    const int64_t H = 16;
    const int64_t HV = 64;
    const int64_t B = 3;
    const int64_t W = 4;
    const int64_t ntok = B * W;
    const int64_t qkv_dim = (2 * H + HV) * kHeadDim;
    auto packed =
        (torch::randn({ntok, qkv_dim}) * 0.25f).to(torch::kBFloat16).to(device);
    auto a = (torch::randn({ntok, HV}) * 0.5f).to(torch::kBFloat16).to(device);
    auto b = (torch::randn({ntok, HV}) * 0.5f).to(torch::kBFloat16).to(device);
    auto a_log =
        (torch::randn({HV}) * 0.3f - 1.0f).to(torch::kBFloat16).to(device);
    auto dt_bias = (torch::randn({HV}) * 0.2f).to(torch::kBFloat16).to(device);
    auto cache_init = (torch::randn({ntok + 2, HV, kHeadDim, kHeadDim}) * 0.1f)
                          .to(torch::kFloat32)
                          .to(device);
    auto slot_table =
        torch::arange(1, ntok + 1, torch::kInt32).view({B, W}).to(device);
    auto cu = torch::arange(0, (B + 1) * W, W, torch::kInt32).to(device);
    auto acc = torch::tensor({1, 3, 4}, torch::kInt32).to(device);

    auto cache_eager = cache_init.clone();
    auto out_eager = gdn_spec_verify(packed,
                                     a,
                                     b,
                                     a_log,
                                     dt_bias,
                                     cache_eager,
                                     slot_table,
                                     cu,
                                     acc,
                                     H,
                                     scale,
                                     true);
    torch_mlu::synchronize();

    auto cache_graph = cache_init.clone();
    torch::Tensor out_graph;
    {
      torch_mlu::mlu::MLUStreamGuard stream(
          torch_mlu::getStreamFromPool(false, 0));
      gdn_spec_verify(packed,
                      a,
                      b,
                      a_log,
                      dt_bias,
                      cache_graph,
                      slot_table,
                      cu,
                      acc,
                      H,
                      scale,
                      true);
      torch_mlu::synchronize();

      torch_mlu::MLUGraph graph;
      cache_graph.copy_(cache_init);
      graph.capture_begin();
      out_graph = gdn_spec_verify(packed,
                                  a,
                                  b,
                                  a_log,
                                  dt_bias,
                                  cache_graph,
                                  slot_table,
                                  cu,
                                  acc,
                                  H,
                                  scale,
                                  true);
      graph.capture_end();

      cache_graph.copy_(cache_init);
      graph.replay();
      torch_mlu::synchronize();
    }
    EXPECT_TRUE(torch::equal(out_graph.cpu(), out_eager.cpu()));
    EXPECT_TRUE(torch::equal(cache_graph.cpu(), cache_eager.cpu()));
  }
}
TEST(BangcGdnTest, PrefillPrescaledHighHeadsAndOmittedChunkIndices) {
  torch::manual_seed(20261130);
  const torch::Device device(torch::kPrivateUse1, 0);
  EXPECT_TRUE(gdn_is_supported(device));
  EXPECT_FALSE(gdn_is_supported(torch::kCPU));

  // Regression #1 & #2: H=64, HV=64, L=256 forces stage1_wu_prescaled +
  // stage2_prescaled_128 with HV > 32 and multi-chunk prefetch.
  // Verify both explicit chunk_indices (#1: no B-overwrites-A prefetch overlap)
  // and omitted/empty chunk_indices (#2: cu_seqlens chunk derivation).
  const std::vector<std::tuple<int64_t, int64_t, std::vector<int32_t>>> cases =
      {
          {64, 64, {256}},
          {64, 64, {192, 130}},
      };
  for (const auto& [H, HV, seq_lens] : cases) {
    const int64_t n = static_cast<int64_t>(seq_lens.size());
    std::vector<int32_t> cu_vec = {0};
    for (int32_t l : seq_lens) {
      cu_vec.push_back(cu_vec.back() + l);
    }
    const int64_t tokens = cu_vec.back();
    const int64_t qkv_dim = (2 * H + HV) * kHeadDim;

    auto packed_cpu =
        (torch::randn({tokens, qkv_dim}) * 0.25f).to(torch::kBFloat16);
    auto a_cpu = (torch::randn({tokens, HV}) * 0.5f).to(torch::kBFloat16);
    auto b_cpu = (torch::randn({tokens, HV}) * 0.5f).to(torch::kBFloat16);
    auto a_log_cpu = (torch::randn({HV}) * 0.3f - 1.0f).to(torch::kBFloat16);
    auto dt_bias_cpu = (torch::randn({HV}) * 0.2f).to(torch::kBFloat16);
    auto cache_init_cpu = (torch::randn({n + 2, HV, kHeadDim, kHeadDim}) * 0.1f)
                              .to(torch::kFloat32);

    std::vector<int32_t> slots_vec;
    std::vector<bool> has_init_vec;
    for (int64_t s = 0; s < n; ++s) {
      slots_vec.push_back(static_cast<int32_t>(s + 1));
      has_init_vec.push_back((s % 2) == 0);
    }
    auto [ref_out, ref_cache] = prefill_reference(packed_cpu,
                                                  a_cpu,
                                                  b_cpu,
                                                  a_log_cpu,
                                                  dt_bias_cpu,
                                                  cache_init_cpu,
                                                  slots_vec,
                                                  has_init_vec,
                                                  cu_vec,
                                                  H,
                                                  HV);

    auto packed_mlu = packed_cpu.to(device);
    auto a_mlu = a_cpu.to(device);
    auto b_mlu = b_cpu.to(device);
    auto a_log_mlu = a_log_cpu.to(device);
    auto dt_bias_mlu = dt_bias_cpu.to(device);
    auto slots_mlu = torch::tensor(slots_vec, torch::kInt32).to(device);
    auto has_init_mlu = torch::empty({n}, torch::kBool);
    for (int64_t s = 0; s < n; ++s) {
      has_init_mlu[s] = static_cast<bool>(has_init_vec[s]);
    }
    has_init_mlu = has_init_mlu.to(device);
    auto cu_mlu = torch::tensor(cu_vec, torch::kInt32).to(device);

    // Build explicit chunk_indices [total_chunks, 2].
    std::vector<int32_t> ci_flat;
    for (int64_t s = 0; s < n; ++s) {
      const int32_t nc = (seq_lens[s] + 63) / 64;
      for (int32_t c = 0; c < nc; ++c) {
        ci_flat.push_back(static_cast<int32_t>(s));
        ci_flat.push_back(c);
      }
    }
    auto ci_mlu = torch::tensor(ci_flat, torch::kInt32)
                      .view({static_cast<int64_t>(ci_flat.size() / 2), 2})
                      .to(device);

    // 1) Explicit chunk_indices (#1)
    auto cache_explicit = cache_init_cpu.to(device);
    auto out_explicit = gdn_prefill(packed_mlu,
                                    a_mlu,
                                    b_mlu,
                                    a_log_mlu,
                                    dt_bias_mlu,
                                    cache_explicit,
                                    slots_mlu,
                                    has_init_mlu,
                                    cu_mlu,
                                    ci_mlu,
                                    H);
    torch_mlu::synchronize();
    const float explicit_out_err =
        (out_explicit.cpu().to(torch::kFloat32) - ref_out)
            .abs()
            .max()
            .item<float>();
    const float explicit_st_err =
        (cache_explicit.cpu() - ref_cache).abs().max().item<float>();
    EXPECT_LT(explicit_out_err, 0.02f)
        << "prescaled explicit chunk_indices out_err H=" << H << " HV=" << HV;
    EXPECT_LT(explicit_st_err, 0.02f)
        << "prescaled explicit chunk_indices state_err H=" << H << " HV=" << HV;

    // 2) Omitted chunk_indices (#2)
    auto cache_omitted = cache_init_cpu.to(device);
    auto out_omitted = gdn_prefill(packed_mlu,
                                   a_mlu,
                                   b_mlu,
                                   a_log_mlu,
                                   dt_bias_mlu,
                                   cache_omitted,
                                   slots_mlu,
                                   has_init_mlu,
                                   cu_mlu,
                                   torch::Tensor(),
                                   H);
    torch_mlu::synchronize();
    const float omitted_out_err =
        (out_omitted.cpu().to(torch::kFloat32) - ref_out)
            .abs()
            .max()
            .item<float>();
    const float omitted_st_err =
        (cache_omitted.cpu() - ref_cache).abs().max().item<float>();
    EXPECT_LT(omitted_out_err, 0.02f)
        << "prescaled omitted chunk_indices out_err H=" << H << " HV=" << HV;
    EXPECT_LT(omitted_st_err, 0.02f)
        << "prescaled omitted chunk_indices state_err H=" << H << " HV=" << HV;
    EXPECT_TRUE(torch::equal(out_omitted.cpu(), out_explicit.cpu()));
    EXPECT_TRUE(torch::equal(cache_omitted.cpu(), cache_explicit.cpu()));
  }
}

TEST(BangcGdnTest, PrefillHighHeadsPerQExceeds16) {
  torch::manual_seed(20261131);
  const torch::Device device(torch::kPrivateUse1, 0);

  // Regression #3: heads_per_q > 16 must not overflow a_t[kBT*16]/b_t[kBT*16].
  // Case 1 (H=1, HV=24, B=1, nhv=24) exercises stage1_wu (shared Q/K);
  // Case 2 (H=1, HV=21, B=3, nhv=63, odd HV) exercises stage1_wu_prescaled.
  struct HighRatioCase {
    int64_t H;
    int64_t HV;
    std::vector<int32_t> seq_lens;
  };
  const std::vector<HighRatioCase> cases = {
      {1, 24, {256}},
      {1, 21, {256, 256, 256}},
  };
  for (const auto& c : cases) {
    const int64_t H = c.H;
    const int64_t HV = c.HV;
    const auto& seq_lens = c.seq_lens;
    const int64_t n = static_cast<int64_t>(seq_lens.size());
    std::vector<int32_t> cu_vec = {0};
    for (int32_t l : seq_lens) {
      cu_vec.push_back(cu_vec.back() + l);
    }
    const int64_t tokens = cu_vec.back();
    const int64_t qkv_dim = (2 * H + HV) * kHeadDim;

    auto packed_cpu =
        (torch::randn({tokens, qkv_dim}) * 0.25f).to(torch::kBFloat16);
    auto a_cpu = (torch::randn({tokens, HV}) * 0.5f).to(torch::kBFloat16);
    auto b_cpu = (torch::randn({tokens, HV}) * 0.5f).to(torch::kBFloat16);
    auto a_log_cpu = (torch::randn({HV}) * 0.3f - 1.0f).to(torch::kBFloat16);
    auto dt_bias_cpu = (torch::randn({HV}) * 0.2f).to(torch::kBFloat16);
    auto cache_init_cpu = (torch::randn({n + 2, HV, kHeadDim, kHeadDim}) * 0.1f)
                              .to(torch::kFloat32);

    std::vector<int32_t> slots_vec;
    std::vector<bool> has_init_vec;
    for (int64_t s = 0; s < n; ++s) {
      slots_vec.push_back(static_cast<int32_t>(s + 1));
      has_init_vec.push_back(true);
    }
    auto [ref_out, ref_cache] = prefill_reference(packed_cpu,
                                                  a_cpu,
                                                  b_cpu,
                                                  a_log_cpu,
                                                  dt_bias_cpu,
                                                  cache_init_cpu,
                                                  slots_vec,
                                                  has_init_vec,
                                                  cu_vec,
                                                  H,
                                                  HV);

    auto cache_mlu = cache_init_cpu.to(device);
    auto slots_mlu = torch::tensor(slots_vec, torch::kInt32).to(device);
    auto has_init_mlu = torch::ones({n}, torch::kBool).to(device);
    auto cu_mlu = torch::tensor(cu_vec, torch::kInt32).to(device);
    auto out_mlu = gdn_prefill(packed_cpu.to(device),
                               a_cpu.to(device),
                               b_cpu.to(device),
                               a_log_cpu.to(device),
                               dt_bias_cpu.to(device),
                               cache_mlu,
                               slots_mlu,
                               has_init_mlu,
                               cu_mlu,
                               torch::Tensor(),
                               H);
    torch_mlu::synchronize();

    const float out_err =
        (out_mlu.cpu().to(torch::kFloat32) - ref_out).abs().max().item<float>();
    const float st_err =
        (cache_mlu.cpu() - ref_cache).abs().max().item<float>();
    EXPECT_LT(out_err, 0.02f) << "heads_per_q=24 n=" << n;
    EXPECT_LT(st_err, 0.02f) << "heads_per_q=24 n=" << n;
  }
}

TEST(BangcGdnTest, PrefillPaddingSlotsUntouchedAndZeroOutput) {
  torch::manual_seed(20261132);
  const torch::Device device(torch::kPrivateUse1, 0);

  // Regression #7: Exercise all 5 prefill kernel paths with both slot == 0
  // (reserved padding row) and slot < 0 (negative padding slot).
  struct PadCase {
    const char* name;
    int64_t H;
    int64_t HV;
    std::vector<int32_t> seq_lens;
    std::vector<int32_t> slots;
  };
  const std::vector<PadCase> cases = {
      {"fused_tile", 4, 8, {64, 32, 48}, {0, 1, -1}},
      {"fused_paired", 8, 16, {192, 96, 64, 130}, {1, 0, -1, 2}},
      {"fused_triple", 8, 24, {128, 192, 70}, {0, 1, -1}},
      {"stage2_recurrence_o", 4, 8, {256, 192, 256}, {0, 1, -1}},
      {"stage2_prescaled_128", 64, 64, {192, 130, 64}, {0, 1, -1}},
  };

  for (const auto& tc : cases) {
    const int64_t n = static_cast<int64_t>(tc.seq_lens.size());
    std::vector<int32_t> cu_vec = {0};
    for (int32_t l : tc.seq_lens) {
      cu_vec.push_back(cu_vec.back() + l);
    }
    const int64_t tokens = cu_vec.back();
    const int64_t qkv_dim = (2 * tc.H + tc.HV) * kHeadDim;

    auto packed_cpu =
        (torch::randn({tokens, qkv_dim}) * 0.25f).to(torch::kBFloat16);
    auto a_cpu = (torch::randn({tokens, tc.HV}) * 0.5f).to(torch::kBFloat16);
    auto b_cpu = (torch::randn({tokens, tc.HV}) * 0.5f).to(torch::kBFloat16);
    auto a_log_cpu = (torch::randn({tc.HV}) * 0.3f - 1.0f).to(torch::kBFloat16);
    auto dt_bias_cpu = (torch::randn({tc.HV}) * 0.2f).to(torch::kBFloat16);
    auto cache_init_cpu =
        (torch::randn({n + 2, tc.HV, kHeadDim, kHeadDim}) * 0.1f)
            .to(torch::kFloat32);
    // Sentinel in reserved padding row cache[0] must never be modified.
    cache_init_cpu[0].fill_(123.0f);

    std::vector<bool> has_init_vec(static_cast<size_t>(n), true);
    auto [ref_out, ref_cache] = prefill_reference(packed_cpu,
                                                  a_cpu,
                                                  b_cpu,
                                                  a_log_cpu,
                                                  dt_bias_cpu,
                                                  cache_init_cpu,
                                                  tc.slots,
                                                  has_init_vec,
                                                  cu_vec,
                                                  tc.H,
                                                  tc.HV);

    auto cache_mlu = cache_init_cpu.to(device);
    auto slots_mlu = torch::tensor(tc.slots, torch::kInt32).to(device);
    auto has_init_mlu = torch::ones({n}, torch::kBool).to(device);
    auto cu_mlu = torch::tensor(cu_vec, torch::kInt32).to(device);
    auto out_mlu = gdn_prefill(packed_cpu.to(device),
                               a_cpu.to(device),
                               b_cpu.to(device),
                               a_log_cpu.to(device),
                               dt_bias_cpu.to(device),
                               cache_mlu,
                               slots_mlu,
                               has_init_mlu,
                               cu_mlu,
                               torch::Tensor(),
                               tc.H);
    torch_mlu::synchronize();

    auto out_cpu = out_mlu.cpu().to(torch::kFloat32);
    auto cache_cpu = cache_mlu.cpu();

    // Padding row 0 must remain bit-exact equal to sentinel 123.0f.
    EXPECT_TRUE(torch::equal(cache_cpu[0], cache_init_cpu[0]))
        << "cache[0] modified on path " << tc.name;

    // Padding sequences must emit exact zeros.
    for (int64_t s = 0; s < n; ++s) {
      if (tc.slots[s] <= 0) {
        auto pad_out = out_cpu.narrow(1, cu_vec[s], cu_vec[s + 1] - cu_vec[s]);
        EXPECT_EQ(pad_out.abs().max().item<float>(), 0.0f)
            << "non-zero padding output on path " << tc.name << " seq=" << s;
      }
    }

    const float out_err = (out_cpu - ref_out).abs().max().item<float>();
    const float st_err = (cache_cpu - ref_cache).abs().max().item<float>();
    EXPECT_LT(out_err, 0.02f) << "out_err on path " << tc.name;
    EXPECT_LT(st_err, 0.02f) << "state_err on path " << tc.name;
  }
}

TEST(BangcGdnTest, RejectsInvalidTensorShapes) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const int64_t H = 8;
  const int64_t HV = 16;
  const int64_t n = 2;
  const int64_t qkv_dim = (2 * H + HV) * kHeadDim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);
  auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(device);

  auto packed = torch::zeros({n, qkv_dim}, bf16_opts);
  auto a = torch::zeros({n, HV}, bf16_opts);
  auto b = torch::zeros({n, HV}, bf16_opts);
  auto a_log = torch::zeros({HV}, bf16_opts);
  auto dt_bias = torch::zeros({HV}, bf16_opts);
  auto slots = torch::tensor({1, 2}, i32_opts);
  auto bad_cache = torch::zeros({4, HV / 2, kHeadDim, kHeadDim}, f32_opts);
  auto good_cache = torch::zeros({4, HV, kHeadDim, kHeadDim}, f32_opts);
  auto bad_a = torch::zeros({n, HV / 2}, bf16_opts);

  auto expect_torch_error = [](auto&& fn, const char* substr) {
    try {
      fn();
      FAIL() << "Expected c10::Error containing: " << substr;
    } catch (const c10::Error& e) {
      EXPECT_NE(std::string(e.what()).find(substr), std::string::npos)
          << "Actual error: " << e.what();
    }
  };

  // Regression #4: decode must reject wrong ssm_cache heads and wrong gate
  // shapes.
  expect_torch_error(
      [&]() {
        gdn_decode(
            packed, a, b, a_log, dt_bias, bad_cache, slots, H, scale, true);
      },
      "ssm_cache value_heads mismatch");
  expect_torch_error(
      [&]() {
        gdn_decode(packed,
                   bad_a,
                   b,
                   a_log,
                   dt_bias,
                   good_cache,
                   slots,
                   H,
                   scale,
                   true);
      },
      "expects a shape");

  // Regression #4: spec_verify must reject wrong ssm_cache heads and cu_seqlens
  // len.
  auto slot_table = torch::tensor({{1, 2}, {3, 4}}, i32_opts);
  auto good_cu = torch::tensor({0, 1, 2}, i32_opts);
  auto bad_cu = torch::tensor({0, 2}, i32_opts);
  auto acc = torch::tensor({1, 1}, i32_opts);
  expect_torch_error(
      [&]() {
        gdn_spec_verify(packed,
                        a,
                        b,
                        a_log,
                        dt_bias,
                        bad_cache,
                        slot_table,
                        good_cu,
                        acc,
                        H,
                        scale,
                        true);
      },
      "ssm_cache value_heads mismatch");
  expect_torch_error(
      [&]() {
        gdn_spec_verify(packed,
                        a,
                        b,
                        a_log,
                        dt_bias,
                        good_cache,
                        slot_table,
                        bad_cu,
                        acc,
                        H,
                        scale,
                        true);
      },
      "cu_seqlens length mismatch");

  // Regression #4: spec_verify must reject width > 4, tokens > n*width, and
  // n == 0 with tokens > 0.
  auto wide_slot_table = torch::ones({n, 5}, i32_opts);
  expect_torch_error(
      [&]() {
        gdn_spec_verify(packed,
                        a,
                        b,
                        a_log,
                        dt_bias,
                        good_cache,
                        wide_slot_table,
                        good_cu,
                        acc,
                        H,
                        scale,
                        true);
      },
      "width in [1, 4]");
  auto packed_5 = torch::zeros({5, qkv_dim}, bf16_opts);
  auto a_5 = torch::zeros({5, HV}, bf16_opts);
  auto b_5 = torch::zeros({5, HV}, bf16_opts);
  expect_torch_error(
      [&]() {
        gdn_spec_verify(packed_5,
                        a_5,
                        b_5,
                        a_log,
                        dt_bias,
                        good_cache,
                        slot_table,
                        good_cu,
                        acc,
                        H,
                        scale,
                        true);
      },
      "exceeds");
  auto empty_slots_2d = torch::zeros({0, 2}, i32_opts);
  auto empty_cu = torch::zeros({1}, i32_opts);
  auto empty_acc = torch::zeros({0}, i32_opts);
  expect_torch_error(
      [&]() {
        gdn_spec_verify(packed,
                        a,
                        b,
                        a_log,
                        dt_bias,
                        good_cache,
                        empty_slots_2d,
                        empty_cu,
                        empty_acc,
                        H,
                        scale,
                        true);
      },
      "tokens == 0");

  // Regression #4: prefill must reject wrong has_initial / cu_seqlens / gate
  // shapes, n == 0 with tokens > 0, and undersized chunk_indices.
  auto bad_has_init = torch::ones({n + 1}, bool_opts);
  expect_torch_error(
      [&]() {
        gdn_prefill(packed,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    good_cache,
                    slots,
                    bad_has_init,
                    good_cu,
                    torch::Tensor(),
                    H);
      },
      "has_initial length mismatch");
  auto empty_slots_1d = torch::zeros({0}, i32_opts);
  auto empty_has_init = torch::zeros({0}, bool_opts);
  expect_torch_error(
      [&]() {
        gdn_prefill(packed,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    good_cache,
                    empty_slots_1d,
                    empty_has_init,
                    empty_cu,
                    torch::Tensor(),
                    H);
      },
      "tokens == 0");
  auto packed_256 = torch::zeros({256, qkv_dim}, bf16_opts);
  auto a_256 = torch::zeros({256, HV}, bf16_opts);
  auto b_256 = torch::zeros({256, HV}, bf16_opts);
  auto slots_1 = torch::tensor({1}, i32_opts);
  auto has_init_1 = torch::ones({1}, bool_opts);
  auto cu_256 = torch::tensor({0, 256}, i32_opts);
  auto undersized_ci = torch::tensor({{0, 0}, {0, 1}, {0, 2}}, i32_opts);
  expect_torch_error(
      [&]() {
        gdn_prefill(packed_256,
                    a_256,
                    b_256,
                    a_log,
                    dt_bias,
                    good_cache,
                    slots_1,
                    has_init_1,
                    cu_256,
                    undersized_ci,
                    H);
      },
      "smaller than ceil(tokens/64)");
}

TEST(BangcGdnTest, OutOfBoundsSlotsAndEmptyPrefillAreSafe) {
  torch::manual_seed(20261133);
  const torch::Device device(torch::kPrivateUse1, 0);
  const int64_t H = 4;
  const int64_t HV = 8;
  const int64_t num_slots = 4;
  const int64_t qkv_dim = (2 * H + HV) * kHeadDim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);
  auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(device);

  auto a_log =
      (torch::randn({HV}, f32_opts) * 0.2f - 1.0f).to(torch::kBFloat16);
  auto dt_bias = (torch::randn({HV}, f32_opts) * 0.1f).to(torch::kBFloat16);

  // 1) Positive OOB slot == num_slots in decode must emit zeros & leave cache
  // untouched.
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 7.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({2, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({2, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({2, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto slots = torch::tensor({static_cast<int32_t>(num_slots), 1}, i32_opts);
    auto out =
        gdn_decode(packed, a, b, a_log, dt_bias, cache, slots, H, scale, true);
    torch_mlu::synchronize();
    EXPECT_EQ(out.cpu()[0].to(torch::kFloat32).abs().max().item<float>(), 0.0f);
    EXPECT_TRUE(torch::equal(cache.cpu()[0], cache_before.cpu()[0]));
    EXPECT_TRUE(torch::equal(cache.cpu()[2], cache_before.cpu()[2]));
    EXPECT_TRUE(torch::equal(cache.cpu()[3], cache_before.cpu()[3]));
  }

  // 2) Positive OOB slot == num_slots in prefill must emit zeros & leave other
  // slots untouched.
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 9.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({128, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({128, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({128, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto slots = torch::tensor({static_cast<int32_t>(num_slots), 1}, i32_opts);
    auto has_init = torch::ones({2}, bool_opts);
    auto cu = torch::tensor({0, 64, 128}, i32_opts);
    auto out = gdn_prefill(packed,
                           a,
                           b,
                           a_log,
                           dt_bias,
                           cache,
                           slots,
                           has_init,
                           cu,
                           torch::Tensor(),
                           H);
    torch_mlu::synchronize();
    EXPECT_EQ(out.cpu()
                  .narrow(1, 0, 64)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
    EXPECT_TRUE(torch::equal(cache.cpu()[0], cache_before.cpu()[0]));
    EXPECT_TRUE(torch::equal(cache.cpu()[2], cache_before.cpu()[2]));
    EXPECT_TRUE(torch::equal(cache.cpu()[3], cache_before.cpu()[3]));
  }

  // 3) Spec verify with OOB slot AND per-row count > width (cu=[0, 5, 8],
  // width=4) must stay within NRAM and cache bounds without corrupting
  // cache[0].
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 5.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({8, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({8, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({8, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto slot_table =
        torch::tensor({{1, 2, 3, static_cast<int32_t>(num_slots)},
                       {static_cast<int32_t>(num_slots), 2, 3, 1}},
                      i32_opts);
    auto cu = torch::tensor({0, 5, 8}, i32_opts);
    auto acc = torch::tensor({1, 1}, i32_opts);
    auto out = gdn_spec_verify(packed,
                               a,
                               b,
                               a_log,
                               dt_bias,
                               cache,
                               slot_table,
                               cu,
                               acc,
                               H,
                               scale,
                               true);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(cache.cpu()[0], cache_before.cpu()[0]));
    EXPECT_EQ(out.sizes(), torch::IntArrayRef({8, HV, kHeadDim}));
    // Skipped over-wide row 0 (tokens [0, 5)) must emit deterministic zeros.
    EXPECT_EQ(
        out.cpu().narrow(0, 0, 5).to(torch::kFloat32).abs().max().item<float>(),
        0.0f);
  }

  // 3b) Spec verify with valid width=1 but invalid absolute endpoints cu=[1, 2]
  // on tokens=1.
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 6.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({1, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({1, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({1, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto slot_table = torch::tensor({{1}}, i32_opts);
    auto cu = torch::tensor({1, 2}, i32_opts);
    auto acc = torch::tensor({1}, i32_opts);
    auto out = gdn_spec_verify(packed,
                               a,
                               b,
                               a_log,
                               dt_bias,
                               cache,
                               slot_table,
                               cu,
                               acc,
                               H,
                               scale,
                               true);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(cache.cpu(), cache_before.cpu()));
    EXPECT_EQ(out.cpu().to(torch::kFloat32).abs().max().item<float>(), 0.0f);
  }

  // 3c) Prefill with malformed chunk_indices (OOB seq / negative chunk) & OOB
  // cu endpoints.
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 8.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({256, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({256, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({256, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto slots = torch::tensor({1}, i32_opts);
    auto has_init = torch::ones({1}, bool_opts);
    auto cu = torch::tensor({0, 300}, i32_opts);
    auto bad_ci = torch::tensor({{0, 0}, {5, 0}, {0, -1}, {0, 10}}, i32_opts);
    auto out = gdn_prefill(
        packed, a, b, a_log, dt_bias, cache, slots, has_init, cu, bad_ci, H);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(cache.cpu(), cache_before.cpu()));
    EXPECT_EQ(out.sizes(), torch::IntArrayRef({1, 256, HV, kHeadDim}));
    EXPECT_EQ(out.cpu().to(torch::kFloat32).abs().max().item<float>(), 0.0f);

    // Valid cu=[0,256] with bad explicit chunk_indices must still match omitted
    // chunk_indices.
    auto cache_ok = cache_before.clone();
    auto cache_ref = cache_before.clone();
    auto cu_ok = torch::tensor({0, 256}, i32_opts);
    auto out_bad_ci = gdn_prefill(packed,
                                  a,
                                  b,
                                  a_log,
                                  dt_bias,
                                  cache_ok,
                                  slots,
                                  has_init,
                                  cu_ok,
                                  bad_ci,
                                  H);
    auto out_omitted = gdn_prefill(packed,
                                   a,
                                   b,
                                   a_log,
                                   dt_bias,
                                   cache_ref,
                                   slots,
                                   has_init,
                                   cu_ok,
                                   torch::Tensor(),
                                   H);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(out_bad_ci.cpu(), out_omitted.cpu()));
    EXPECT_TRUE(torch::equal(cache_ok.cpu(), cache_ref.cpu()));
  }

  // 3d) Wide int64 slot (2^32 + 1) must not wrap to valid slot 1 on direct
  // BangC decode.
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 4.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed =
        (torch::randn({1, qkv_dim}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto a = (torch::randn({1, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto b = (torch::randn({1, HV}, f32_opts) * 0.2f).to(torch::kBFloat16);
    auto wide_slots = torch::tensor(
        {static_cast<int64_t>((1LL << 32) + 1)},
        torch::TensorOptions().dtype(torch::kInt64).device(device));
    auto out = gdn_decode(
        packed, a, b, a_log, dt_bias, cache, wide_slots, H, scale, true);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(cache.cpu(), cache_before.cpu()));
    EXPECT_EQ(out.cpu().to(torch::kFloat32).abs().max().item<float>(), 0.0f);
  }

  // 4) All-empty prefill (n > 0, tokens == 0) must still reset !has_initial
  // positive slots, including when an OOB slot (4 == num_slots) accompanies the
  // last valid slot (3).
  {
    auto cache =
        torch::full({num_slots, HV, kHeadDim, kHeadDim}, 11.0f, f32_opts);
    auto cache_before = cache.clone();
    auto packed = torch::empty({0, qkv_dim}, bf16_opts);
    auto a = torch::empty({0, HV}, bf16_opts);
    auto b = torch::empty({0, HV}, bf16_opts);
    auto slots =
        torch::tensor({1, 2, 0, 3, static_cast<int32_t>(num_slots)}, i32_opts);
    auto has_init =
        torch::tensor({false, true, false, false, false}, bool_opts);
    auto cu = torch::tensor({0, 0, 0, 0, 0, 0}, i32_opts);
    auto out = gdn_prefill(packed,
                           a,
                           b,
                           a_log,
                           dt_bias,
                           cache,
                           slots,
                           has_init,
                           cu,
                           torch::Tensor(),
                           H);
    torch_mlu::synchronize();
    EXPECT_EQ(out.sizes(), torch::IntArrayRef({1, 0, HV, kHeadDim}));
    EXPECT_EQ(cache.cpu()[1].abs().max().item<float>(), 0.0f);
    EXPECT_EQ(cache.cpu()[3].abs().max().item<float>(), 0.0f);
    EXPECT_TRUE(torch::equal(cache.cpu()[2], cache_before.cpu()[2]));
    EXPECT_TRUE(torch::equal(cache.cpu()[0], cache_before.cpu()[0]));
  }
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
