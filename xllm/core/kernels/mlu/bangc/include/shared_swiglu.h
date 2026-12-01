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

#pragma once

#include <torch/types.h>

namespace xllm::kernel::mlu::bangc {

// Clamped SwiGLU with BF16 output. Input is contiguous
// [rows, 4608] BF16 on MLU; gate has only an upper clamp, up is clamped both
// ways. Enqueues on the current device stream and supports Graph capture.
torch::Tensor shared_swiglu(const torch::Tensor& input, double limit);

// Quantizes each activated row with an optional per-channel FP32 multiplier.
std::tuple<torch::Tensor, torch::Tensor> shared_swiglu_quant(
    const torch::Tensor& input,
    double limit,
    const std::optional<torch::Tensor>& smooth);

}  // namespace xllm::kernel::mlu::bangc
