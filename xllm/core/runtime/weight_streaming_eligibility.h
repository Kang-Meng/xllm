/* Copyright 2025-2026 The xLLM Authors.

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

#include <c10/core/DeviceType.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xllm {
class LoadConfig;
namespace runtime {
class Options;
}

// Framework-owned eligibility for Python decoder weight streaming. The model
// separately declares its implementation capability; this object validates the
// deployment and execution conditions before model construction.
struct WeightStreamingRuntimeEligibility final {
  bool target_requested = false;
  bool backend_available = false;
  bool python_model = false;
  bool generate_task = false;
  bool disaggregated_pd = false;
  bool draft_engine = false;
  bool graph = false;
  bool static_kernel = false;
  bool piecewise_graph = false;
  bool rolling_load = false;
  int32_t total_layers = 0;
  int32_t resident_layers = 0;
  int32_t buffer_layers = 0;
  int32_t cp_size = 1;
  int32_t kv_split_size = 1;
  bool replicated_index = false;

  // The public load options opt in only the target. Draft workers do not
  // inherit the target's weight streaming request.
  bool requested() const { return target_requested && !draft_engine; }

  bool supported() const { return !error().has_value(); }

  std::optional<std::string> error() const {
    if (!requested()) {
      return std::nullopt;
    }
    if (!backend_available) {
      return "No weight streaming backend registered for this device.";
    }
    if (!python_model) {
      return "Weight streaming requires model_impl=python.";
    }
    if (!generate_task) {
      return "Weight streaming requires task=generate.";
    }
    if (!disaggregated_pd) {
      return "Weight streaming requires enable_disagg_pd=true.";
    }
    if (graph) {
      return "Weight streaming requires graph execution to be disabled.";
    }
    if (static_kernel) {
      return "Weight streaming requires the static kernel to be disabled.";
    }
    if (piecewise_graph) {
      return "Weight streaming does not support piecewise prefill graphs.";
    }
    if (rolling_load) {
      return "Weight streaming cannot be combined with enable_rolling_load.";
    }
    if (total_layers <= 0) {
      return "Weight streaming requires at least one decoder layer.";
    }
    if (resident_layers < 0 || resident_layers >= total_layers) {
      return "Weight streaming requires 0 <= resident layers < total layers.";
    }
    if (buffer_layers < 1) {
      return "Weight streaming requires buffer_layers >= 1.";
    }
    if (cp_size < 1 || kv_split_size < 1 || cp_size % kv_split_size != 0) {
      return "Weight streaming requires a positive KV split size that divides "
             "CP size.";
    }
    if (kv_split_size > 1 && !replicated_index) {
      return "Weight streaming with KV split requires replicated Index writes.";
    }
    return std::nullopt;
  }
};

WeightStreamingRuntimeEligibility build_weight_streaming_runtime_eligibility(
    const runtime::Options& options,
    const LoadConfig& load_config,
    c10::DeviceType device_type,
    std::string_view model_impl,
    int32_t total_layers,
    int32_t cp_size,
    int32_t kv_split_size);

}  // namespace xllm
