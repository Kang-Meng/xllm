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

#pragma once

#include <cnrt.h>
#include <glog/logging.h>
#include <torch/types.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>

namespace xllm::kernel::mlu::bangc::detail {

// Both fused MoE kernels use an eight-cluster Union8 launch on MTP 592.
[[nodiscard]] inline bool supports_mtp592_union8(torch::Device device) {
  if (!device.is_privateuseone()) {
    return false;
  }
  const int32_t dev_idx = device.index();
  constexpr int32_t kMaxCachedDevices = 64;
  struct CachedFlag {
    std::atomic<int8_t> value{-1};
  };
  static std::array<CachedFlag, kMaxCachedDevices> cache;
  if (dev_idx >= 0 && dev_idx < kMaxCachedDevices) {
    const int8_t cached = cache[dev_idx].value.load(std::memory_order_relaxed);
    if (cached >= 0) {
      return cached == 1;
    }
  }
  int32_t isa = 0;
  int32_t clusters = 0;
  CHECK_EQ(cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, dev_idx),
           cnrtSuccess);
  CHECK_EQ(cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, dev_idx),
           cnrtSuccess);
  const bool supported = (isa == 592 && clusters >= 8);
  if (dev_idx >= 0 && dev_idx < kMaxCachedDevices) {
    cache[dev_idx].value.store(supported ? 1 : 0, std::memory_order_relaxed);
  }
  return supported;
}

// Shape, supported dtype sets and kernel-specific strides belong to the caller.
[[nodiscard]] inline bool check_tensor(
    const torch::Tensor& tensor,
    std::optional<torch::ScalarType> dtype = std::nullopt,
    std::optional<torch::Device> device = std::nullopt,
    bool require_contiguous = true) {
  return tensor.defined() && tensor.device().is_privateuseone() &&
         (!dtype.has_value() || tensor.scalar_type() == *dtype) &&
         (!device.has_value() || tensor.device() == *device) &&
         (!require_contiguous || tensor.is_contiguous());
}

}  // namespace xllm::kernel::mlu::bangc::detail
