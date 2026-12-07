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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kPack = 8;

class alignas(16) Bf16Packet final {
 public:
  __mt_bfloat16 values[kPack];
};

class alignas(32) FloatPacket final {
 public:
  float values[kPack];
};

class alignas(8) Fp8Packet final {
 public:
  __mt_fp8_e4m3 values[kPack];
};

__device__ __forceinline__ Bf16Packet
load_residual_input(const __mt_bfloat16* input, int32_t index) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  uint4 raw;
  const __mt_bfloat16* address = input + index * kPack;
  asm volatile(
      "LSU.LD.B128 %0, %1, _, 16, 1, 1, inner_persist=0, outer_persist=2, "
      "chrnt=l2_l3, slc=byp, persist=0, stride_add_first=0"
      : "=R"(raw)
      : "R"(address));
  Bf16Packet result;
  *reinterpret_cast<uint4*>(&result) = raw;
  return result;
#else
  return reinterpret_cast<const Bf16Packet*>(input)[index];
#endif
}

__device__ __forceinline__ float block_sum(float value, float* warp_sums) {
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t warps = blockDim.x / 32;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset, 32);
  }
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads_lm();
  value = tid < warps ? warp_sums[lane] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffff, value, offset, 32);
    }
    if (lane == 0) {
      warp_sums[0] = value;
    }
  }
  __syncthreads_lm();
  return warp_sums[0];
}

__device__ __forceinline__ float norm_rsqrt(float value) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  const float half_value = 0.5f * value;
  float inverse = __frsqrt_rn(value);
  inverse = inverse * (1.5f - half_value * inverse * inverse);
  return inverse;
#else
  return rsqrtf(value);
#endif
}

template <bool AddResidual, int32_t PacketsPerThread>
__global__ void __launch_bounds__(1024, 1)
    gemma_norm_fp8_kernel(const __mt_bfloat16* input,
                          __mt_bfloat16* residual,
                          const __mt_bfloat16* weight,
                          __mt_fp8_e4m3* output,
                          float* scales,
                          __mt_bfloat16* hidden_output,
                          int32_t hidden,
                          float eps) {
  extern __shared__ __align__(16) float smem[];
  float* warp_sums = smem + (AddResidual ? hidden : 0);
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t packets = hidden / kPack;
  float sum = 0.0f;
  FloatPacket saved[PacketsPerThread];
#pragma unroll
  for (int32_t step = 0; step < PacketsPerThread; ++step) {
    const int32_t packet = tid + step * blockDim.x;
    if (packet >= packets) {
      continue;
    }
    const int32_t index = row * packets + packet;
    Bf16Packet x;
    Bf16Packet skip;
    if constexpr (AddResidual) {
      x = load_residual_input(input, index);
      skip = load_residual_input(residual, index);
    } else {
      x = reinterpret_cast<const Bf16Packet*>(input)[index];
    }
    FloatPacket values;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      float value = __bfloat162float(x.values[element]);
      if constexpr (AddResidual) {
        value += __bfloat162float(skip.values[element]);
        skip.values[element] = __float2bfloat16_rn(value);
      }
      sum += value * value;
      values.values[element] = value;
    }
    if constexpr (AddResidual) {
      reinterpret_cast<Bf16Packet*>(residual)[index] = skip;
    }
    if constexpr (AddResidual) {
      reinterpret_cast<FloatPacket*>(smem)[packet] = values;
    } else {
      saved[step] = values;
    }
  }
  sum = block_sum(sum, warp_sums);
  const float inverse_hidden = 1.0f / static_cast<float>(hidden);
  const float inverse = norm_rsqrt(sum * inverse_hidden + eps);
#pragma unroll
  for (int32_t step = 0; step < PacketsPerThread; ++step) {
    const int32_t packet = tid + step * blockDim.x;
    if (packet >= packets) {
      continue;
    }
    const int32_t index = row * packets + packet;
    FloatPacket values;
    if constexpr (AddResidual) {
      values = reinterpret_cast<const FloatPacket*>(smem)[packet];
    } else {
      values = saved[step];
    }
    const Bf16Packet gamma =
        reinterpret_cast<const Bf16Packet*>(weight)[packet];
    Bf16Packet rounded;
    float maximum = 1e-10f;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      const float weight_value = __bfloat162float(gamma.values[element]) + 1.0f;
      rounded.values[element] =
          __float2bfloat16_rn(values.values[element] * inverse * weight_value);
      maximum =
          fmaxf(maximum, fabsf(__bfloat162float(rounded.values[element])));
    }
    if (hidden_output != nullptr) {
      reinterpret_cast<Bf16Packet*>(hidden_output)[index] = rounded;
    }
#pragma unroll
    for (int32_t offset = 8; offset > 0; offset >>= 1) {
      maximum =
          fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset, 32));
    }
    const float scale = maximum / 448.0f;
    if ((packet & 15) == 0) {
      scales[row * (hidden / 128) + packet / 16] = scale;
    }
    const float inverse_scale = __fdividef(1.0f, scale);
    Fp8Packet quantized;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      const float value =
          __bfloat162float(rounded.values[element]) * inverse_scale;
      quantized.values[element] =
          static_cast<__mt_fp8_e4m3>(fminf(448.0f, fmaxf(-448.0f, value)));
    }
    reinterpret_cast<Fp8Packet*>(output)[index] = quantized;
  }
}

int32_t norm_threads(int32_t rows, int32_t hidden, bool add_residual) {
  const int32_t packed_threads = ((hidden / kPack + 31) / 32) * 32;
  if (add_residual) {
    return packed_threads;
  }
  if (hidden <= 512) {
    return 64;
  }
  if (hidden <= 4096) {
    const int32_t limit = rows <= 16 ? 512 : (rows <= 256 ? 256 : 128);
    return std::min(packed_threads, limit);
  }
  return std::min(packed_threads, 512);
}

template <bool AddResidual>
void launch_gemma_norm_fp8(const __mt_bfloat16* input,
                           __mt_bfloat16* residual,
                           const __mt_bfloat16* weight,
                           __mt_fp8_e4m3* output,
                           float* scales,
                           __mt_bfloat16* hidden_output,
                           int32_t rows,
                           int32_t hidden,
                           float eps,
                           musaStream_t stream) {
  const int32_t threads = norm_threads(rows, hidden, AddResidual);
  const int32_t shared_bytes =
      ((AddResidual ? hidden : 0) + threads / 32) * sizeof(float);
  const int32_t steps = (hidden / kPack + threads - 1) / threads;
  if (steps == 1) {
    gemma_norm_fp8_kernel<AddResidual,
                          1><<<rows, threads, shared_bytes, stream>>>(
        input, residual, weight, output, scales, hidden_output, hidden, eps);
  } else if (steps == 2) {
    gemma_norm_fp8_kernel<AddResidual,
                          2><<<rows, threads, shared_bytes, stream>>>(
        input, residual, weight, output, scales, hidden_output, hidden, eps);
  } else {
    CHECK_LE(steps, 4);
    gemma_norm_fp8_kernel<AddResidual,
                          4><<<rows, threads, shared_bytes, stream>>>(
        input, residual, weight, output, scales, hidden_output, hidden, eps);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>
gemma_norm_fp8(const torch::Tensor& input,
               const torch::Tensor& weight,
               double eps,
               const std::optional<torch::Tensor>& residual,
               bool keep_hidden) {
  CHECK(input.dim() == 2 && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.size(1) > 0 && input.size(1) <= 8192 && input.size(1) % 128 == 0);
  CHECK(input.size(0) > 0 && input.size(0) <= INT32_MAX / input.size(1));
  CHECK(weight.dim() == 1 && weight.size(0) == input.size(1));
  CHECK(weight.scalar_type() == input.scalar_type() && weight.is_contiguous());
  CHECK(weight.device() == input.device());
  if (residual.has_value()) {
    CHECK(residual->sizes() == input.sizes() && residual->is_contiguous());
    CHECK(residual->scalar_type() == input.scalar_type());
    CHECK(residual->device() == input.device());
  }
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t hidden = static_cast<int32_t>(input.size(1));
  torch::Tensor output =
      torch::empty(input.sizes(), input.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor scales = torch::empty({rows, hidden / 128},
                                      input.options().dtype(torch::kFloat32));
  std::optional<torch::Tensor> hidden_output =
      keep_hidden ? std::optional<torch::Tensor>(torch::empty_like(input))
                  : std::nullopt;
  __mt_bfloat16* skip = residual.has_value()
                            ? static_cast<__mt_bfloat16*>(residual->data_ptr())
                            : nullptr;
  __mt_bfloat16* bf16_output =
      hidden_output.has_value()
          ? static_cast<__mt_bfloat16*>(hidden_output->data_ptr())
          : nullptr;
  const c10::cuda::CUDAGuard device_guard{
      static_cast<char>(input.get_device())};
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const __mt_bfloat16* x = static_cast<const __mt_bfloat16*>(input.data_ptr());
  const __mt_bfloat16* gamma =
      static_cast<const __mt_bfloat16*>(weight.data_ptr());
  __mt_fp8_e4m3* quantized = static_cast<__mt_fp8_e4m3*>(output.data_ptr());
  float* scale = scales.data_ptr<float>();
  if (residual.has_value()) {
    launch_gemma_norm_fp8<true>(x,
                                skip,
                                gamma,
                                quantized,
                                scale,
                                bf16_output,
                                rows,
                                hidden,
                                static_cast<float>(eps),
                                stream);
  } else {
    launch_gemma_norm_fp8<false>(x,
                                 skip,
                                 gamma,
                                 quantized,
                                 scale,
                                 bf16_output,
                                 rows,
                                 hidden,
                                 static_cast<float>(eps),
                                 stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, scales, hidden_output};
}

}  // namespace xllm::kernel::musa
