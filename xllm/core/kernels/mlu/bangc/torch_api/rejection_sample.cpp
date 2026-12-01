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

#include "kernels/mlu/bangc/include/rejection_sample.h"

#include <ATen/DeviceGuard.h>
#include <glog/logging.h>

#include <limits>
#include <mutex>
#include <utility>

#include "core/framework/sampling/sampling_params.h"
#include "framework/core/MLUStream.h"
#include "framework/generator/generator_impl.h"
#include "kernels/mlu/bangc/src/rejection_sample/launcher.h"

namespace xllm::kernel::mlu::bangc {
torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample) {
  CHECK(target_logits.defined() && target_logits.device().is_privateuseone());
  const torch::Device device = target_logits.device();
  const auto check_logits = [&](const torch::Tensor& logits, const char* name) {
    CHECK_EQ(logits.device(), device) << name;
    CHECK(logits.scalar_type() == torch::kFloat32 ||
          logits.scalar_type() == torch::kBFloat16)
        << name << " must be FP32 or BF16";
  };
  check_logits(target_logits, "target_logits");
  CHECK_EQ(target_logits.dim(), 2);
  CHECK(draft_token_ids.defined());
  CHECK_EQ(draft_token_ids.device(), device);
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK(draft_token_ids.scalar_type() == torch::kInt32 ||
        draft_token_ids.scalar_type() == torch::kInt64);
  const int64_t batch = draft_token_ids.size(0);
  const int64_t width = draft_token_ids.size(1);
  const int64_t vocab = target_logits.size(1);
  CHECK_GT(vocab, 0);
  CHECK_LE(vocab, std::numeric_limits<int32_t>::max());
  CHECK_LT(width, std::numeric_limits<int32_t>::max());
  CHECK_EQ(target_logits.size(0), batch * (width + 1));
  if (draft_logits.defined()) {
    check_logits(draft_logits, "draft_logits");
    CHECK(draft_logits.sizes() == torch::IntArrayRef({batch, width, vocab}));
  }
  CHECK(mode == SamplingMode::GREEDY || mode == SamplingMode::RANDOM ||
        mode == SamplingMode::MIXED);
  if (mode == SamplingMode::MIXED || do_sample.defined()) {
    CHECK(do_sample.defined());
    CHECK_EQ(do_sample.device(), device);
    CHECK_EQ(do_sample.scalar_type(), torch::kBool);
    CHECK(do_sample.sizes() == torch::IntArrayRef({batch}));
  }
  const torch::DeviceGuard guard(device);
  const auto target = target_logits.to(torch::kFloat32).contiguous();
  const auto draft = draft_logits.defined()
                         ? draft_logits.to(torch::kFloat32).contiguous()
                         : torch::Tensor();
  const auto ids = draft_token_ids.contiguous();
  const bool wide_ids = ids.scalar_type() == torch::kInt64;
  auto tokens =
      wide_ids ? torch::empty(ids.sizes(), ids.options().dtype(torch::kInt32))
               : ids;
  const auto mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  auto output = torch::empty({batch, width + 1}, tokens.options());

  // Union kernels exchange partial reductions across clusters; smaller cluster
  // launches use a zero-initialized atomic counter for dynamic row assignment.
  torch::Tensor workspace;
  if (mode != SamplingMode::GREEDY && batch <= 4 && vocab >= 4096) {
    workspace = torch::empty({batch * 2 * kUnionSlotStride}, tokens.options());
  } else if (batch > 8 && batch <= (mode == SamplingMode::GREEDY ? 16 : 128)) {
    workspace = torch::zeros({1}, tokens.options());
  }
  const cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  prepare_verify_ids(ids.const_data_ptr(),
                     wide_ids,
                     wide_ids ? tokens.mutable_data_ptr<int32_t>() : nullptr,
                     ids.numel(),
                     static_cast<int32_t>(vocab),
                     queue);
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  std::pair<uint64_t, uint64_t> philox{};
  if (batch > 0 && mode != SamplingMode::GREEDY) {
    auto generator = torch_mlu::getDefaultMLUGenerator(device.index());
    auto* impl = at::check_generator<torch_mlu::MLUGeneratorImpl>(generator);
    // Each logical row derives all of its draws from one reserved offset.
    const uint64_t increment =
        (static_cast<uint64_t>(batch) + 3) & ~uint64_t{3};
    std::lock_guard<std::mutex> lock(impl->mutex_);
    philox = impl->philox_engine_inputs(increment);
  }
  const VerifyInputs inputs{
      target.const_data_ptr<float>(),
      tokens.const_data_ptr<int32_t>(),
      draft.defined() ? draft.const_data_ptr<float>() : nullptr,
      mask.defined() ? mask.const_data_ptr<bool>() : nullptr,
      philox.first,
      philox.second,
      output.mutable_data_ptr<int32_t>(),
      workspace.defined() ? workspace.mutable_data_ptr<int32_t>() : nullptr,
      batch,
      static_cast<int32_t>(width),
      static_cast<int32_t>(vocab),
      static_cast<int64_t>(mode)};
  CHECK(launch_verify(inputs, queue)) << "MLU rejection sampling launch failed";
  return output.to(torch::kInt64);
}
}  // namespace xllm::kernel::mlu::bangc
