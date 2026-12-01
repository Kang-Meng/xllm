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

#include "kernels/mlu/bangc/include/shared_swiglu.h"

#include <ATen/DeviceGuard.h>
#include <cnrt.h>
#include <glog/logging.h>

#include <cmath>
#include <limits>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/shared_swiglu/launcher.h"

namespace xllm::kernel::mlu::bangc {

torch::Tensor shared_swiglu(const torch::Tensor& input, double limit) {
  CHECK(input.defined());
  CHECK(input.device().is_privateuseone());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(input.size(1), 4608);
  CHECK(input.is_contiguous());
  CHECK(std::isfinite(limit));
  CHECK_GT(limit, 0.0);
  CHECK_LE(limit, std::numeric_limits<float>::max());
  CHECK_LE(input.size(0), std::numeric_limits<int32_t>::max());
  const torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty({input.size(0), 2304}, input.options());
  if (input.size(0) == 0) {
    return output;
  }
  const cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  shared_swiglu_bf16_launch(static_cast<void*>(queue),
                            input.data_ptr(),
                            output.data_ptr(),
                            static_cast<int32_t>(input.size(0)),
                            static_cast<float>(limit));
  CHECK_EQ(cnrtSuccess, cnrtGetLastError());
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> shared_swiglu_quant(
    const torch::Tensor& input,
    double limit,
    const std::optional<torch::Tensor>& smooth) {
  CHECK(input.device().is_privateuseone());
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16 ||
        input.scalar_type() == torch::kFloat32);
  CHECK(input.is_contiguous());
  CHECK_EQ(input.dim(), 2);
  CHECK_GT(input.size(1), 0);
  CHECK_EQ(input.size(1) % 2, 0);
  CHECK(std::isfinite(limit) && limit > 0 &&
        limit <= std::numeric_limits<float>::max());
  const int64_t rows = input.size(0);
  const int64_t width = input.size(1) / 2;
  CHECK_LE(width, std::numeric_limits<int32_t>::max());
  CHECK_LE(rows, std::numeric_limits<int32_t>::max());
  if (smooth.has_value()) {
    CHECK_EQ(smooth->device(), input.device());
    CHECK_EQ(smooth->scalar_type(), torch::kFloat32);
    CHECK(smooth->is_contiguous() && smooth->dim() == 1 &&
          smooth->numel() == width);
  }
  const torch::DeviceGuard guard(input.device());
  torch::Tensor output =
      torch::empty({rows, width}, input.options().dtype(torch::kInt8));
  torch::Tensor scale =
      torch::empty({rows}, input.options().dtype(torch::kFloat32));
  if (rows != 0) {
    const auto dtype =
        input.scalar_type() == torch::kBFloat16  ? SharedSwiGLUInputType::BF16
        : input.scalar_type() == torch::kFloat16 ? SharedSwiGLUInputType::FP16
                                                 : SharedSwiGLUInputType::FP32;
    shared_swiglu_quant_launch(torch_mlu::getCurMLUStream(),
                               input.data_ptr(),
                               dtype,
                               smooth ? smooth->data_ptr<float>() : nullptr,
                               output.data_ptr<int8_t>(),
                               scale.data_ptr<float>(),
                               static_cast<int32_t>(rows),
                               static_cast<int32_t>(width),
                               static_cast<float>(limit));
    CHECK_EQ(cnrtSuccess, cnrtGetLastError());
  }
  return {std::move(output), std::move(scale)};
}

}  // namespace xllm::kernel::mlu::bangc
