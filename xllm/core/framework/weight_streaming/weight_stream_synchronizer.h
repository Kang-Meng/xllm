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

#include <cstdint>

namespace xllm {

// Model-facing weight-streaming synchronization contract.
// The loader owns H2D scheduling; models wait for weights and publish progress.
class WeightStreamSynchronizer {
 public:
  virtual ~WeightStreamSynchronizer() = default;
  virtual void wait_layer(int32_t layer_id) = 0;
  virtual void record_layer(int32_t layer_id) = 0;
};

}  // namespace xllm
