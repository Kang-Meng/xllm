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

#include <c10/core/Stream.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace xllm {

class WeightStreamEvent {
 public:
  virtual ~WeightStreamEvent() = default;
  virtual bool query() const = 0;
  virtual void synchronize() const = 0;
};

struct WeightStreamMemoryUsage final {
  uint64_t resident_bytes;
  uint64_t pinned_bytes;
  uint64_t slot_bytes;
};

// A backend owns the storage and copy stream. The runtime addresses packed
// groups and reusable slots by index, never by device pointer or layout.
// Events are used only with the backend that recorded them. The runtime keeps
// them alive until work depending on them has retired.
class WeightStreamBackend {
 public:
  virtual ~WeightStreamBackend() = default;
  virtual void register_resident_layer(
      const std::vector<torch::Tensor>& weights) = 0;
  // The framework supplies each group boundary. The backend is free to
  // stage incrementally or pack at the boundary for its own layout.
  virtual void stage_layer(const std::vector<torch::Tensor>& weights,
                           bool group_complete) = 0;
  // Capacity of the reusable-slot ring for this backend, fixed per runtime.
  virtual size_t slot_count() const = 0;
  virtual WeightStreamMemoryUsage allocate_slots() = 0;
  virtual std::vector<torch::Tensor> bind_layer(size_t layer, size_t slot) = 0;
  virtual void release_storage() = 0;

  virtual void enter_copy_context() = 0;
  virtual c10::Stream current_compute_stream() const = 0;
  // Copies and markers return an already submitted event, not a completed one.
  // Both waits install a device dependency without waiting on the host.
  virtual std::shared_ptr<WeightStreamEvent> copy_group_async(size_t group,
                                                              size_t slot) = 0;
  virtual std::shared_ptr<WeightStreamEvent> record_copy_event() = 0;
  virtual std::shared_ptr<WeightStreamEvent> record_compute_event(
      c10::Stream stream) = 0;
  virtual void wait_on_copy(const WeightStreamEvent& event) = 0;
  virtual void wait_on_compute(c10::Stream stream,
                               const WeightStreamEvent& event) = 0;
  virtual void synchronize_copy() = 0;
};

std::unique_ptr<WeightStreamBackend> make_weight_stream_backend(
    const torch::Device& device);

}  // namespace xllm
