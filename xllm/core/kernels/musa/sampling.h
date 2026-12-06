/* Copyright 2026 The xLLM Authors.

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

namespace xllm {
enum class SamplingMode : int8_t;
}

namespace xllm::kernel::musa {

torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample);

// Target rows include the bonus position. Missing draft logits mean
// deterministic proposals. Invalid IDs or empty draft distributions use
// target-only recovery; an entirely masked target keeps the first-token argmax
// tie break.
torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample);

}  // namespace xllm::kernel::musa
