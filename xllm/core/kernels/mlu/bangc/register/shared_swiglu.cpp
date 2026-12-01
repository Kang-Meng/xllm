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

#include "kernels/mlu/bangc/include/shared_swiglu.h"

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(xllm_mlu, m) {
  m.def(
      "shared_swiglu_quant(Tensor input, float limit, Tensor? smooth=None) -> "
      "(Tensor, Tensor)");
  m.def("shared_swiglu(Tensor input, float limit) -> Tensor");
}

TORCH_LIBRARY_IMPL(xllm_mlu, PrivateUse1, m) {
  m.impl("shared_swiglu_quant",
         TORCH_FN(xllm::kernel::mlu::bangc::shared_swiglu_quant));
  m.impl("shared_swiglu", TORCH_FN(xllm::kernel::mlu::bangc::shared_swiglu));
}
