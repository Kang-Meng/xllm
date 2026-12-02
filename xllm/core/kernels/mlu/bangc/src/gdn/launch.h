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

extern "C" {

int32_t bangc_gdn_prefill(void* queue,
                          const void* packed,
                          const void* a,
                          const void* b,
                          const void* a_log,
                          const void* dt_bias,
                          float* cache,
                          const int32_t* slots,
                          const bool* has_initial,
                          const int32_t* cu_seqlens,
                          const int32_t* chunk_indices,
                          void* out,
                          void* ws_ptr,
                          int32_t total_chunks,
                          int32_t n,
                          int32_t h,
                          int32_t hv,
                          int32_t tokens,
                          int32_t num_slots);

int32_t bangc_gdn_decode(void* queue,
                         const void* packed,
                         const void* a,
                         const void* b,
                         const void* a_log,
                         const void* dt_bias,
                         float* cache,
                         void* out,
                         const int32_t* slots,
                         int32_t n,
                         int32_t h,
                         int32_t hv,
                         float scale,
                         bool normalize,
                         int32_t num_slots);

int32_t bangc_gdn_spec(void* queue,
                       const void* packed,
                       const void* a,
                       const void* b,
                       const void* a_log,
                       const void* dt_bias,
                       float* cache,
                       void* out,
                       const int32_t* slots,
                       const int32_t* cu_seqlens,
                       const int32_t* accepted,
                       int32_t width,
                       int32_t n,
                       int32_t h,
                       int32_t hv,
                       float scale,
                       bool normalize,
                       int32_t tokens,
                       int32_t num_slots);

}  // extern "C"
