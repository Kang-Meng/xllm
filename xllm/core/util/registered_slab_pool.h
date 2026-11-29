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
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace xllm {

// Callers own write draining and consumer fencing. Callbacks run outside the
// pool lock.
class RegisteredSlabPool final {
 private:
  class State;

 public:
  static constexpr uint64_t kAlignment = 64;

  struct Range {
    int64_t offset;
    int64_t length;
  };

  struct RegistrationResult {
    int32_t error_code = 0;
    std::shared_ptr<const void> owner;
  };

  using RegisterMemory =
      std::function<RegistrationResult(const torch::Tensor&)>;
  using ReleaseRange = std::function<void(int64_t, int64_t)>;

  struct Options {
    int64_t capacity_bytes = 0;
    torch::Device device = torch::kCPU;
    RegisterMemory register_memory;
    std::shared_ptr<const void> owner = nullptr;
  };

  class Allocation final : public std::enable_shared_from_this<Allocation> {
   public:
    ~Allocation();
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    int64_t length() const { return range_.length; }
    uint64_t address() const;
    // The dense view must fit in the allocation and use the slab device;
    // callers validate their descriptors.
    torch::Tensor tensor(torch::IntArrayRef sizes,
                         const torch::TensorOptions& options);

    // Install while holding the allocation, before any alias can release it.
    // The callback must eventually release the range or retain the pool. It
    // must not throw.
    void defer_release(ReleaseRange release);

   private:
    friend class RegisteredSlabPool;
    Allocation(std::shared_ptr<State> state, Range range);
    std::shared_ptr<State> state_;
    Range range_;
    ReleaseRange release_;
  };

  explicit RegisteredSlabPool(Options options);
  // Atomic multi-range allocation; returned owners roll back on early exit.
  // Each allocation length must be positive.
  std::optional<std::vector<std::shared_ptr<Allocation>>> allocate(
      const std::vector<int64_t>& lengths);
  void release(int64_t offset, int64_t length);

 private:
  std::shared_ptr<State> state_;
};

}  // namespace xllm
