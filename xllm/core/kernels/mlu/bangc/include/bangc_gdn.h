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

#include <cstdint>

namespace xllm::kernel::mlu::bangc {

// Returns true if the given MLU device supports the mtp_592 Union8 BangC GDN
// kernels.
bool gdn_is_supported(const torch::Device& device);

// Host-only checks shared with callers that update convolution state before
// GDN.
bool gdn_supports_heads(int64_t key_heads,
                        int64_t value_heads,
                        int64_t key_dim,
                        int64_t value_dim);
void check_gdn_cache(const torch::Tensor& ssm_cache,
                     const torch::Device& device,
                     int64_t value_heads);
void check_gdn_prefill_metadata(const torch::Tensor& packed_qkv,
                                int64_t requests,
                                const torch::Tensor& has_initial,
                                const torch::Tensor& cu_seqlens,
                                const torch::Tensor& chunk_indices);
void check_gdn_spec_metadata(const torch::Tensor& packed_qkv,
                             int64_t requests,
                             int64_t width,
                             const torch::Tensor& cu_seqlens,
                             const torch::Tensor& num_accepted);

// Fused BangC GDN chunk prefill (post-conv packed QKV -> output + in-place
// FP32 ssm_cache update). Supports head_dim=128, value_heads<=128,
// value_heads % key_heads == 0 (including 1:1, 2:1, 3:1, 4:1, 8:1).
// Padding slots (slot <= 0) leave ssm_cache untouched and emit zeros.
torch::Tensor gdn_prefill(const torch::Tensor& packed_qkv,
                          const torch::Tensor& a,
                          const torch::Tensor& b,
                          const torch::Tensor& a_log,
                          const torch::Tensor& dt_bias,
                          torch::Tensor ssm_cache,
                          const torch::Tensor& slots,
                          const torch::Tensor& has_initial,
                          const torch::Tensor& cu_seqlens,
                          const torch::Tensor& chunk_indices,
                          int64_t key_heads);

// Fused BangC GDN packed decode (MTP=0, in-place FP32 ssm_cache update).
// Padding slots (slot <= 0) leave ssm_cache untouched and emit zeros.
torch::Tensor gdn_decode(const torch::Tensor& packed_qkv,
                         const torch::Tensor& a,
                         const torch::Tensor& b,
                         const torch::Tensor& a_log,
                         const torch::Tensor& dt_bias,
                         torch::Tensor ssm_cache,
                         const torch::Tensor& slots,
                         int64_t key_heads,
                         double scale,
                         bool normalize = true);

// Fused BangC GDN speculative verify (MTP=1..3, in-place FP32 checkpoint
// updates across [N, width] slot_table). Padding rows (slot <= 0) leave
// ssm_cache untouched and emit zeros.
torch::Tensor gdn_spec_verify(const torch::Tensor& packed_qkv,
                              const torch::Tensor& a,
                              const torch::Tensor& b,
                              const torch::Tensor& a_log,
                              const torch::Tensor& dt_bias,
                              torch::Tensor ssm_cache,
                              const torch::Tensor& slot_table,
                              const torch::Tensor& cu_seqlens,
                              const torch::Tensor& num_accepted,
                              int64_t key_heads,
                              double scale,
                              bool normalize = true);

}  // namespace xllm::kernel::mlu::bangc
