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
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

#include "core/kernels/musa/gdn_ops.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kPack = 8;
constexpr int32_t kHidden = 5120;
constexpr int32_t kThreads = 128;
static_assert(kThreads % 32 == 0);

// Preserve the reference kernel's eight FP32 FMA chains and reduction order.
template <int32_t Columns>
__global__ void gdn_gate_projection_kernel(const __mt_bfloat16* input,
                                           const __mt_bfloat16* weight,
                                           __mt_bfloat16* output) {
  static_assert(Columns % (kThreads / 32) == 0);
  const int32_t lane = threadIdx.x % 32;
  const int32_t index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int32_t row = index / Columns;
  const int32_t column = index % Columns;
  float accumulators[kPack] = {};
  for (int32_t start = lane * kPack; start < kHidden; start += 32 * kPack) {
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      const int32_t offset = start + element;
      accumulators[element] =
          __fmaf_rn(__bfloat162float(input[row * kHidden + offset]),
                    __bfloat162float(weight[column * kHidden + offset]),
                    accumulators[element]);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int32_t element = 0; element < kPack; ++element) {
    sum += accumulators[element];
  }
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, offset, 32);
  }
  if (lane == 0) {
    output[index] = __float2bfloat16_rn(sum);
  }
}

}  // namespace

torch::Tensor gdn_gate_projection(const torch::Tensor& input,
                                  const torch::Tensor& weight) {
  CHECK(input.dim() == 2 && weight.dim() == 2);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.device() == weight.device());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(weight.scalar_type() == input.scalar_type());
  CHECK(input.is_contiguous() && weight.is_contiguous());
  CHECK(input.size(0) > 0 && input.size(0) <= 128);
  CHECK_EQ(input.size(1), kHidden);
  CHECK((weight.size(0) == 24 || weight.size(0) == 48) &&
        weight.size(1) == kHidden);
  const at::cuda::CUDAGuard device_guard(input.device());
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t columns = static_cast<int32_t>(weight.size(0));
  torch::Tensor output = torch::empty({rows, columns}, input.options());
  const int32_t blocks = rows * columns / (kThreads / 32);
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const auto* x = static_cast<const __mt_bfloat16*>(input.data_ptr());
  const auto* w = static_cast<const __mt_bfloat16*>(weight.data_ptr());
  auto* y = static_cast<__mt_bfloat16*>(output.data_ptr());
  if (columns == 24) {
    gdn_gate_projection_kernel<24><<<blocks, kThreads, 0, stream>>>(x, w, y);
  } else {
    gdn_gate_projection_kernel<48><<<blocks, kThreads, 0, stream>>>(x, w, y);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

}  // namespace xllm::kernel::musa
