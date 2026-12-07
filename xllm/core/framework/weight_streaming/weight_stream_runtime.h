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

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/weight_streaming/weight_stream_synchronizer.h"

namespace xllm {
class WeightForwardContext;

// Native owner; Python supplies model-finalized tensors, never checkpoint
// policy.
class WeightStreamRuntime final {
 public:
  WeightStreamRuntime(torch::Device device,
                      int32_t total_layers,
                      int32_t resident_layers,
                      int32_t buffer_layers);
  ~WeightStreamRuntime();
  static bool supports_device(c10::DeviceType device_type);
  WeightStreamRuntime(const WeightStreamRuntime&) = delete;
  WeightStreamRuntime& operator=(const WeightStreamRuntime&) = delete;
  void append_layer(int32_t layer_id,
                    const std::vector<torch::Tensor>& weights);
  void seal_and_allocate_buffers();
  std::vector<torch::Tensor> layer_weights(int32_t layer_id);
  std::shared_ptr<WeightForwardContext> begin();
  // The execution owner must stop Host model submission before closing.
  void close();

 private:
  class Impl;
  std::shared_ptr<Impl> impl_;
  friend class WeightForwardContext;
};

// Per-forward resource dependencies; transfer submission belongs to the
// Runtime loader thread, never to model progress callbacks.
class WeightForwardContext final : public WeightStreamSynchronizer {
 public:
  ~WeightForwardContext() override;
  WeightForwardContext(const WeightForwardContext&) = delete;
  WeightForwardContext& operator=(const WeightForwardContext&) = delete;
  void wait_layer(int32_t layer_id) override;
  void record_layer(int32_t layer_id) override;
  // Stop scheduling more groups for this forward. Already submitted device
  // work remains in flight; this is not a retirement or a stream drain.
  void cancel_pending_copies();
  void finish(bool success);

 private:
  class Impl;
  explicit WeightForwardContext(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
  friend class WeightStreamRuntime;
};
}  // namespace xllm
