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

#include <cstdint>

extern "C" void shared_swiglu_bf16_launch(void* queue,
                                          const void* input,
                                          void* output,
                                          int32_t rows,
                                          float limit);

enum class SharedSwiGLUInputType : int32_t { BF16, FP16, FP32 };

extern "C" void shared_swiglu_quant_launch(void* queue,
                                           const void* input,
                                           SharedSwiGLUInputType dtype,
                                           const float* smooth,
                                           int8_t* output,
                                           float* scales,
                                           int32_t rows,
                                           int32_t width,
                                           float limit);
