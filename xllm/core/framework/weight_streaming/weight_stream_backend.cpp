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

#include "core/framework/weight_streaming/weight_stream_backend.h"

#include <stdexcept>

#include "core/framework/weight_streaming/weight_stream_runtime.h"

namespace xllm {
#if defined(USE_NPU)
std::unique_ptr<WeightStreamBackend> make_npu_weight_stream_backend(
    const torch::Device& device);
#endif

namespace {

using BackendCreator =
    std::unique_ptr<WeightStreamBackend> (*)(const torch::Device& device);

BackendCreator select_backend(c10::DeviceType device_type) {
  switch (device_type) {
#if defined(USE_NPU)
    case torch::kPrivateUse1:
      return &make_npu_weight_stream_backend;
#endif
    default:
      return nullptr;
  }
}

}  // namespace

bool WeightStreamRuntime::supports_device(c10::DeviceType device_type) {
  return select_backend(device_type) != nullptr;
}

std::unique_ptr<WeightStreamBackend> make_weight_stream_backend(
    const torch::Device& device) {
  const BackendCreator create = select_backend(device.type());
  if (create == nullptr) {
    throw std::invalid_argument("No weight streaming backend for device " +
                                device.str());
  }
  return create(device);
}

}  // namespace xllm
