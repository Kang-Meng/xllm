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
// Contiguous device views. Checked by the public wrapper before conversion.
constexpr int32_t kUnionSlotStride = 8 * 128;

struct VerifyInputs {
  const float* target;
  const int32_t* tokens;
  const float* draft;
  const bool* do_sample;
  uint64_t seed;
  uint64_t offset;
  int32_t* output;
  int32_t* workspace;
  int64_t batch;
  int32_t width;
  int32_t vocab;
  int64_t mode;
};

void prepare_verify_ids(const void* ids,
                        bool wide_ids,
                        int32_t* narrowed_ids,
                        int64_t count,
                        int32_t vocab,
                        cnrtQueue_t queue);

bool launch_verify(const VerifyInputs& inputs, cnrtQueue_t queue);
}  // namespace xllm::kernel::mlu::bangc
