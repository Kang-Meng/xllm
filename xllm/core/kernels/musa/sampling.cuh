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

#pragma once

#include <glog/logging.h>
#include <murand_kernel.h>
#include <torch/types.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <torch_musa/csrc/aten/musa/MUSAGraphsUtils.muh>

#include "core/kernels/musa/norm_utils.cuh"

namespace xllm::kernel::musa {
namespace sampling_detail {

constexpr int32_t kSamplingThreads = 256;
constexpr int32_t kSamplingTile = 4096;
constexpr int64_t kMaxGridY = 65535;
constexpr float kNegLog2 = -0.6931471805599453f;

inline void check_sampling_logits(const torch::Tensor& logits) {
  CHECK(logits.defined() && logits.device().is_privateuseone());
  CHECK_EQ(logits.dim(), 2);
  CHECK_GT(logits.size(1), 0);
  CHECK(logits.scalar_type() == torch::kFloat32 ||
        logits.scalar_type() == torch::kFloat16 ||
        logits.scalar_type() == torch::kBFloat16)
      << "MUSA sampling requires FP32, FP16 or BF16 logits";
}

inline void check_sampling_mask(const torch::Tensor& mask,
                                int64_t rows,
                                const torch::Device& device) {
  if (mask.defined()) {
    CHECK_EQ(mask.device(), device);
    CHECK_EQ(mask.scalar_type(), torch::kBool);
    CHECK_EQ(mask.sizes(), torch::IntArrayRef({rows}));
  }
}

inline at::PhiloxMusaState sampling_rng(const torch::Device& device,
                                        uint64_t draws_per_thread) {
  auto* generator = at::check_generator<at::MUSAGeneratorImpl>(
      at::musa::detail::getDefaultMUSAGenerator(device.index()));
  std::lock_guard<std::mutex> lock(generator->mutex_);
  // Allow four Philox values per murand draw.
  return generator->philox_musa_state(4 * draws_per_thread);
}

__device__ __forceinline__ void init_sampling_rng(
    at::PhiloxMusaState philox,
    murand_state_philox4x32_10& rng) {
  const auto seeds = at::musa::philox::unpack(philox);
  const uint64_t sequence =
      (static_cast<uint64_t>(blockIdx.x) * gridDim.y + blockIdx.y) *
          blockDim.x +
      threadIdx.x;
  murand_init(std::get<0>(seeds), sequence, std::get<1>(seeds), &rng);
}

__device__ __forceinline__ float sampling_open_uniform(float value) {
  return fmaxf(FLT_MIN, fminf(value, 0x1.fffffep-1f));
}

__device__ __forceinline__ float sampling_gumbel(float value) {
  return -__logf(-__logf(sampling_open_uniform(value)));
}

__device__ __forceinline__ float4
sampling_gumbel4(murand_state_philox4x32_10& rng) {
  const float4 values = murand_uniform4(&rng);
  return make_float4(sampling_gumbel(values.x),
                     sampling_gumbel(values.y),
                     sampling_gumbel(values.z),
                     sampling_gumbel(values.w));
}

__device__ __forceinline__ float sampling_log1mexp(float value) {
  if (value < kNegLog2) {
    return __logf(1.0f - __expf(value));
  }
  // Avoid cancellation in log(1 - exp(value)) near zero.
  float polynomial = 1.0f / 3628800.0f;
  polynomial = fmaf(polynomial, value, 1.0f / 362880.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 40320.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 5040.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 720.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 120.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 24.0f);
  polynomial = fmaf(polynomial, value, 1.0f / 6.0f);
  polynomial = fmaf(polynomial, value, 0.5f);
  polynomial = fmaf(polynomial, value, 1.0f);
  return __logf(-value * polynomial);
}

__device__ __forceinline__ float sampling_sum(float value, float* scratch) {
  const int32_t thread = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = thread % 32;
  const int32_t warp = thread / 32;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffff, value, offset, 32);
    value += other;
  }
  if (lane == 0) {
    scratch[warp] = value;
  }
  block_sync();
  if (warp == 0) {
    value = lane < kSamplingThreads / 32 ? scratch[lane] : 0.0f;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffff, value, offset, 32);
      value += other;
    }
    if (lane == 0) {
      scratch[0] = value;
    }
  }
  block_sync();
  const float result = scratch[0];
  block_sync();
  return result;
}

__device__ __forceinline__ void sampling_warp_argmax(float& score,
                                                     int64_t& token) {
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffff, score, offset, 32);
    const int64_t other_token = __shfl_down_sync(0xffffffff, token, offset, 32);
    if (other > score || (other == score && other_token < token)) {
      score = other;
      token = other_token;
    }
  }
}

__device__ __forceinline__ int64_t sampling_argmax(float score,
                                                   int64_t token,
                                                   float* scores,
                                                   int64_t* tokens) {
  const int32_t thread = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = thread % 32;
  const int32_t warp = thread / 32;
  sampling_warp_argmax(score, token);
  if (lane == 0) {
    scores[warp] = score;
    tokens[warp] = token;
  }
  block_sync();
  if (warp == 0) {
    score = lane < kSamplingThreads / 32 ? scores[lane] : -INFINITY;
    token = lane < kSamplingThreads / 32 ? tokens[lane] : INT64_MAX;
    sampling_warp_argmax(score, token);
    if (lane == 0) {
      scores[0] = score;
      tokens[0] = token;
    }
  }
  block_sync();
  const int64_t result = tokens[0];
  block_sync();
  return result;
}

template <typename ScoreFn>
__device__ __forceinline__ int64_t
tile_gumbel_argmax(int64_t begin,
                   int64_t end,
                   murand_state_philox4x32_10& rng,
                   bool random,
                   ScoreFn score_fn,
                   float* scores,
                   int64_t* tokens) {
  float best_score = -INFINITY;
  int64_t best_token = begin;
  for (int64_t base = begin + threadIdx.x; base < end;
       base += 4 * kSamplingThreads) {
    const float4 noise = random ? sampling_gumbel4(rng) : float4{};
    const float values[4] = {noise.x, noise.y, noise.z, noise.w};
#pragma unroll
    for (int32_t lane = 0; lane < 4; ++lane) {
      const int64_t token = base + lane * kSamplingThreads;
      if (token >= end) {
        continue;
      }
      const float score = fmaxf(score_fn(token) + values[lane], -INFINITY);
      if (score > best_score || (score == best_score && token < best_token)) {
        best_score = score;
        best_token = token;
      }
    }
  }
  return sampling_argmax(best_score, best_token, scores, tokens);
}

template <bool HasPositions>
__global__ void merge_sampling_tiles(const float* tile_scores,
                                     const int64_t* tile_tokens,
                                     int64_t tiles,
                                     const int64_t* positions,
                                     int64_t width,
                                     int64_t* output) {
  const int64_t row = blockIdx.x;
  const int64_t position = HasPositions ? positions[row] : 0;
  if (position < 0) {
    return;
  }
  float best_score = -INFINITY;
  int64_t best_token = INT64_MAX;
  for (int64_t tile = threadIdx.x; tile < tiles; tile += kSamplingThreads) {
    const float score = tile_scores[row * tiles + tile];
    const int64_t token = tile_tokens[row * tiles + tile];
    if (score > best_score || (score == best_score && token < best_token)) {
      best_score = score;
      best_token = token;
    }
  }
  __shared__ float scores[kSamplingThreads];
  __shared__ int64_t tokens[kSamplingThreads];
  const int64_t selected =
      sampling_argmax(best_score, best_token, scores, tokens);
  if (threadIdx.x == 0) {
    output[row * width + position] = selected;
  }
}

}  // namespace sampling_detail
}  // namespace xllm::kernel::musa
