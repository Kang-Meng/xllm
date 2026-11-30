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

#include <cmath>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/npu_ops_api.h"

namespace xllm::kernel::npu {

torch::Tensor rms_norm_channels(const torch::Tensor& value,
                                const torch::Tensor& gamma,
                                double eps) {
  CHECK(value.dim() == 5) << "value must be a rank-5 [B, C, T, H, W] tensor.";
  CHECK(value.is_contiguous()) << "value must be contiguous.";
  CHECK(gamma.dim() == 1) << "gamma must be 1D.";
  CHECK(gamma.size(0) == value.size(1))
      << "gamma numel must match the channel dimension.";
  CHECK(gamma.scalar_type() == value.scalar_type())
      << "value and gamma must have the same dtype.";
  CHECK(std::isfinite(eps) && eps >= 0.0)
      << "eps must be finite and non-negative.";

  torch::Tensor output = torch::empty(value.sizes(), value.options());
  EXEC_NPU_CMD(aclnnRmsNormChannels, value, gamma, eps, output);
  return output;
}

}  // namespace xllm::kernel::npu
