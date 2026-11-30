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

constexpr int64_t kAdaRmsNormMaxHiddenSize = 8192;

torch::Tensor fused_adarmsnorm(const torch::Tensor& input,
                               const torch::Tensor& scale,
                               const torch::Tensor& shift,
                               std::optional<torch::Tensor> weight,
                               double eps) {
  CHECK(input.dim() == 2 || input.dim() == 3)
      << "Input tensor must be 2D [N, H] or 3D [B, S, H].";
  CHECK(input.numel() > 0) << "Input tensor should not be empty.";
  CHECK(input.size(-1) <= kAdaRmsNormMaxHiddenSize)
      << "AdaRmsNorm supports hidden size up to 8192.";
  CHECK(scale.dim() >= 1 && scale.dim() <= 3)
      << "Scale tensor dim must be between 1 and 3.";
  CHECK(shift.dim() >= 1 && shift.dim() <= 3)
      << "Shift tensor dim must be between 1 and 3.";
  CHECK(scale.size(-1) == input.size(-1))
      << "Scale last dim must equal input last dim.";
  CHECK(shift.size(-1) == input.size(-1))
      << "Shift last dim must equal input last dim.";
  CHECK(scale.scalar_type() == input.scalar_type() &&
        shift.scalar_type() == input.scalar_type())
      << "Input, scale and shift must have the same dtype.";
  if (weight.has_value()) {
    CHECK(weight.value().dim() == 1 && weight.value().size(0) == input.size(-1))
        << "Weight must be 1D with size equal to input last dim.";
    CHECK(weight.value().scalar_type() == input.scalar_type())
        << "Weight must have the same dtype as input.";
  }

  torch::Tensor output = torch::empty(input.sizes(), input.options());
  EXEC_NPU_CMD(aclnnAdaRmsNorm, input, scale, shift, weight, eps, output);
  return output;
}

}  // namespace xllm::kernel::npu
