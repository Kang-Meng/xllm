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

#include "kernels/mlu/bangc/include/replace_token.h"

#include <ATen/DeviceGuard.h>
#include <glog/logging.h>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/replace_token/launcher.h"

namespace xllm::kernel::mlu::bangc {

void replace_token(torch::Tensor& dst, const torch::Tensor& src) {
  CHECK(dst.device().is_privateuseone());
  CHECK_EQ(src.device(), dst.device());
  const bool dst_is_int64 = dst.scalar_type() == torch::kInt64;
  CHECK(dst_is_int64 || dst.scalar_type() == torch::kInt32);
  CHECK_EQ(src.scalar_type(), torch::kInt64);
  CHECK_EQ(dst.dim(), 1);
  CHECK_EQ(src.dim(), 1);
  if (dst.numel() == 0) {
    return;
  }
  const torch::DeviceGuard guard(dst.device());
  launch_replace_token(dst.mutable_data_ptr(),
                       dst_is_int64,
                       src.const_data_ptr<int64_t>(),
                       dst.numel(),
                       src.numel(),
                       dst.stride(0),
                       src.stride(0),
                       torch_mlu::getCurMLUStream());
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
}

}  // namespace xllm::kernel::mlu::bangc
