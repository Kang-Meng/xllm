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

#include "runtime/weight_streaming_eligibility.h"

#include "core/framework/config/execution_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/kv_cache_transfer/kv_cache_transfer.h"
#include "core/framework/weight_streaming/weight_stream_runtime.h"
#include "runtime/options.h"

namespace xllm {

WeightStreamingRuntimeEligibility build_weight_streaming_runtime_eligibility(
    const runtime::Options& options,
    const LoadConfig& load_config,
    c10::DeviceType device_type,
    std::string_view model_impl,
    int32_t total_layers,
    int32_t cp_size,
    int32_t kv_split_size) {
  WeightStreamingRuntimeEligibility eligibility;
  eligibility.target_requested = load_config.enable_weight_streaming();
  eligibility.backend_available =
      WeightStreamRuntime::supports_device(device_type);
  eligibility.python_model = ModelConfig::is_python_model_impl(model_impl) &&
                             !ModelConfig::is_python_v2_model_impl(model_impl);
  eligibility.generate_task = options.task_type() == "generate";
  eligibility.disaggregated_pd = options.enable_disagg_pd();
  eligibility.draft_engine = options.is_draft_engine();
  const auto& execution = ExecutionConfig::get_instance();
  eligibility.graph = execution.enable_graph();
  eligibility.static_kernel = execution.enable_static_kernel();
  eligibility.piecewise_graph = execution.enable_prefill_piecewise_graph();
  eligibility.rolling_load = load_config.enable_rolling_load();
  eligibility.total_layers = total_layers;
  eligibility.resident_layers =
      load_config.weight_streaming_resident_prefix_layers();
  eligibility.buffer_layers = load_config.weight_streaming_buffer_layers();
  eligibility.cp_size = cp_size;
  eligibility.kv_split_size = kv_split_size;
  eligibility.replicated_index =
      kv_split_size > 1 &&
      declared_cp_index_write_mode() == kCpIndexWriteModeReplicated;
  return eligibility;
}

}  // namespace xllm
