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

#include "kernels/mlu/bangc/include/random_sample.h"

#include <ATen/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <mutex>

#include "framework/core/MLUStream.h"
#include "framework/generator/generator_impl.h"
#include "kernels/mlu/bangc/src/random_sample/launcher.h"

namespace xllm::kernel::mlu::bangc {
torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample) {
  CHECK(logits.defined() && logits.device().is_privateuseone());
  CHECK_EQ(logits.dim(), 2);
  CHECK_EQ(logits.scalar_type(), torch::kFloat32) << "logits must be FP32";
  const int64_t batch = logits.size(0);
  const int64_t vocab = logits.size(1);
  CHECK_GT(vocab, 0);
  if (do_sample.defined()) {
    CHECK_EQ(do_sample.device(), logits.device());
    CHECK_EQ(do_sample.scalar_type(), torch::kBool);
    CHECK(do_sample.sizes() == torch::IntArrayRef({batch}));
  }
  const torch::DeviceGuard guard(logits.device());
  auto output = torch::empty({batch}, logits.options().dtype(torch::kInt64));
  auto generator = torch_mlu::getDefaultMLUGenerator(logits.device().index());
  auto* impl = at::check_generator<torch_mlu::MLUGeneratorImpl>(generator);
  std::pair<uint64_t, uint64_t> philox;
  {
    std::lock_guard<std::mutex> lock(impl->mutex_);
    const uint64_t elements = static_cast<uint64_t>(logits.numel());
    philox = impl->philox_engine_inputs(
        std::max<uint64_t>(4, (elements + 3) & ~uint64_t{3}));
  }
  if (batch == 0) {
    return output;
  }
  const auto scores = logits.contiguous();
  const auto mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  auto workspace = torch::empty({kRandomSampleWorkspaceBytes},
                                logits.options().dtype(torch::kUInt8));
  launch_random_sample(scores.const_data_ptr<float>(),
                       mask.defined() ? reinterpret_cast<const uint8_t*>(
                                            mask.const_data_ptr<bool>())
                                      : nullptr,
                       output.mutable_data_ptr<int64_t>(),
                       batch,
                       vocab,
                       philox.first,
                       philox.second,
                       workspace.mutable_data_ptr(),
                       torch_mlu::getCurMLUStream());
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return output;
}
}  // namespace xllm::kernel::mlu::bangc
