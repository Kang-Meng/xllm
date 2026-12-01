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

#include <cnrt.h>

#include <cstdint>

namespace xllm::kernel::mlu::bangc {

constexpr int64_t kRandomSampleWorkspaceBytes = 32 * 64;

void launch_random_sample(const float* logits,
                          const uint8_t* mask,
                          int64_t* out,
                          int64_t B,
                          int64_t V,
                          uint64_t seed,
                          uint64_t offset,
                          void* workspace,
                          cnrtQueue_t queue);

}  // namespace xllm::kernel::mlu::bangc
