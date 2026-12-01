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

// Replaces negative placeholders in dst in place on the current MLU stream.
// dst holds int32 or int64 token IDs; src holds int64 samples from the last
// step.
void replace_token(torch::Tensor& dst, const torch::Tensor& src);

}  // namespace xllm::kernel::mlu::bangc
