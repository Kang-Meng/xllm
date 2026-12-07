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

#include <cuda_runtime.h>

#include <cstdint>

namespace xllm::kernel::musa {

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float fp8_group_amax(float maximum) {
  // Each 128-element group has 16 active lanes, including a half-full warp.
  const uint32_t group_mask = 0xffffu
                              << (static_cast<uint32_t>(threadIdx.x) & 16u);
#pragma unroll
  for (int32_t offset = 8; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(group_mask, maximum, offset, 16));
  }
  return maximum;
}

__device__ __forceinline__ void block_sync() {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  __syncthreads_lm();
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ float block_sum(float value, float* warp_sums) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t num_warps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset, 32);
  }
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  block_sync();
  value = tid < num_warps ? warp_sums[lane] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffff, value, offset, 32);
    }
    if (lane == 0) {
      warp_sums[0] = value;
    }
  }
  block_sync();
  return warp_sums[0];
}

__device__ __forceinline__ float fast_rsqrt(float value) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  const float half_value = 0.5f * value;
  float y = __frsqrt_rn(value);
  y = y * (1.5f - half_value * y * y);
  return y;
#else
  return rsqrtf(value);
#endif
}

}  // namespace xllm::kernel::musa
