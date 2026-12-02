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

#include "kernels/mlu/bangc/include/bangc_gdn.h"

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(xllm_mlu, m) {
  m.def(
      "gdn_prefill(Tensor packed_qkv, Tensor a, Tensor b, Tensor a_log, "
      "Tensor dt_bias, Tensor(a!) ssm_cache, Tensor slots, Tensor has_initial, "
      "Tensor cu_seqlens, Tensor chunk_indices, int key_heads) -> Tensor");
  m.def(
      "gdn_decode(Tensor packed_qkv, Tensor a, Tensor b, Tensor a_log, "
      "Tensor dt_bias, Tensor(a!) ssm_cache, Tensor slots, int key_heads, "
      "float scale, bool normalize=True) -> Tensor");
  m.def(
      "gdn_spec_verify(Tensor packed_qkv, Tensor a, Tensor b, Tensor a_log, "
      "Tensor dt_bias, Tensor(a!) ssm_cache, Tensor slot_table, "
      "Tensor cu_seqlens, Tensor num_accepted, int key_heads, float scale, "
      "bool normalize=True) -> Tensor");
}

TORCH_LIBRARY_IMPL(xllm_mlu, PrivateUse1, m) {
  m.impl("gdn_prefill", TORCH_FN(xllm::kernel::mlu::bangc::gdn_prefill));
  m.impl("gdn_decode", TORCH_FN(xllm::kernel::mlu::bangc::gdn_decode));
  m.impl("gdn_spec_verify",
         TORCH_FN(xllm::kernel::mlu::bangc::gdn_spec_verify));
}
