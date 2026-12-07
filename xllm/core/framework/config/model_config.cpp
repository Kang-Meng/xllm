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

#include "core/framework/config/model_config.h"

#include <glog/logging.h>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/speculative_config.h"
#include "core/util/utils.h"

DEFINE_string(model_id, "", "hf model name.");

DEFINE_string(model, "", "Name or path of the huggingface model to use.");

DEFINE_string(python_model_path,
              "",
              "Filesystem directory that contains the 'xllm' package, "
              "prepended to sys.path so the embedded interpreter can import "
              "the 'xllm.python' model executor subpackage. Falls back to the "
              "XLLM_PYTHON_MODEL_PATH env var when empty.");

DEFINE_string(
    backend,
    "",
    "Choose the backend model type. 'llm' for text-only, "
    "'vlm' for multimodal (text and images), 'dit' for diffusion models.");

DEFINE_string(
    model_impl,
    "native",
    "Model executor implementation. 'native' uses the built-in C++ "
    "model; 'python' runs the graph via the legacy embedded Python "
    "executor; 'python_v2' runs the graph via the python_v2 executor.");

DEFINE_string(task,
              "generate",
              "The task to use the model for(e.g. generate, embed, mm_embed).");

DEFINE_int32(capture_hidden_state_layer,
             -1,
             "For embedding (VLM) workers: which hidden state layer to "
             "return. -1 (default) uses the final hidden state and keeps the "
             "legacy behavior; >=0 captures that layer's aux_hidden_states.");

DEFINE_string(reasoning_parser,
              "",
              "Specify the reasoning parser for handling reasoning "
              "interactions(e.g. auto, glm45, glm47, glm5, qwen3, qwen35, "
              "deepseek-r1).");

DEFINE_string(tool_call_parser,
              "",
              "Specify the parser for handling tool-call interactions(e.g. "
              "auto, qwen25, qwen3, qwen35, qwen3_coder, kimi_k2, "
              "deepseekv3, deepseekv32, deepseekv4, glm45, glm47, glm5).");

DEFINE_bool(enable_qwen3_reranker, false, "Whether to enable qwen3 reranker.");

DEFINE_bool(
    enable_swa_bounded_replay,
    false,
    "Enable lossy DeepSeek-V4.1 SWA bounded replay during prefill. "
    "Experimental approximate prefill optimization; disabled by default.");

DEFINE_int32(flashinfer_workspace_buffer_size,
             128 * 1024 * 1024,
             "The user reserved workspace buffer used to store intermediate "
             "attention results in split-k algorithm for flashinfer.");

DEFINE_string(engram_config,
              "{}",
              "Engram configuration as a JSON object. Native MLU accepts "
              "placement (cpu/device), replication (none/per_node), "
              "communication (allreduce/reduce_scatter_allgather), and "
              "prefill_hash (cpu/device), e.g. "
              "'{\"placement\":\"cpu\",\"replication\":\"per_node\"}', "
              "defaulting to cpu/per_node/reduce_scatter_allgather/device "
              "(device placement defaults to replication=none). "
              "Communication selection applies to non-shared tables with "
              "active CP. prefill_hash applies to host-table eager prefill "
              "with device tokens; decode and graph replay keep CPU hashes. "
              "The Python NPU executor accepts cpu_offload and "
              "dp_shared_memory, both disabled by default.");

// NOTE: This is an experimental flag,
//       it needs to be removed after the function is stable.
DEFINE_bool(
    use_cpp_chat_template,
    true,
    "Use native C++ chat template for supported models "
    "(e.g. deepseek_v32, deepseek_v4, deepseek_v41, kimi_k3) instead of "
    "Jinja. Set to false to fallback to Jinja for debugging.");

namespace xllm {
namespace {

bool is_cpp_chat_template_supported_model(const std::string& model_type) {
  return model_type == "deepseek_v32" || model_type == "deepseek_v4" ||
         model_type == util::kDeepseekV41ModelType ||
         model_type == util::kKimiK3ModelType;
}

bool is_qwen3_5_model_type(std::string_view model_type) {
  return model_type == "qwen3_5" || model_type == "qwen3_5_moe" ||
         model_type == "qwen3_5_text" || model_type == "qwen3_5_moe_text" ||
         model_type.rfind("qwen3_5_", 0) == 0;
}

}  // namespace

void ModelConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(model_id);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(model);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(model_impl);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(python_model_path);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(backend);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(task);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(capture_hidden_state_layer);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(reasoning_parser);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(tool_call_parser);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_qwen3_reranker);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(engram_config);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_swa_bounded_replay);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(flashinfer_workspace_buffer_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_cpp_chat_template);
}

bool ModelConfig::is_python_model_impl(std::string_view model_impl) {
  // Single place that tolerates the "py" alias for "python". All callers route
  // their model_impl comparison through here, so the raw config value is never
  // normalized: no separate canonicalization step is needed.
  return model_impl == "python" || model_impl == "py" ||
         is_python_v2_model_impl(model_impl);
}

bool ModelConfig::is_python_v2_model_impl(std::string_view model_impl) {
  return model_impl == "python_v2";
}

std::optional<std::string> ModelConfig::normalize_model_impl(
    std::string_view model_impl) {
  // Owner of the accepted aliases and of the canonical values stored in this
  // config: every writer (Master constructor, spawn worker argv parsing,
  // pybind entry points) funnels through here so the aliases, the default and
  // the error surface cannot drift apart.
  if (model_impl.empty() || model_impl == "native") {
    return std::string("native");
  }
  if (is_python_model_impl(model_impl)) {
    return std::string(is_python_v2_model_impl(model_impl) ? "python_v2"
                                                           : "python");
  }
  return std::nullopt;
}

std::optional<std::string> ModelConfig::validate_python_speculative_decode(
    std::string_view model_impl,
    std::string_view model_type,
    std::string_view speculative_algorithm,
    int32_t num_speculative_tokens) {
  if (!is_python_model_impl(model_impl) || num_speculative_tokens == 0 ||
      !is_qwen3_5_model_type(model_type)) {
    return std::nullopt;
  }
#if defined(USE_NPU)
  if (SpeculativeConfig::is_mtp_algorithm(speculative_algorithm) ||
      SpeculativeConfig::is_block_diffusion_algorithm(speculative_algorithm)) {
    return std::nullopt;
  }
  return "Qwen3.5 Python model executor does not support speculative decoding; "
         "use speculative_algorithm=DSpark, MTP, DFlash, or DFlash2, set "
         "num_speculative_tokens=0, or "
         "use the native model executor";
#else
#if defined(USE_MUSA)
  if (is_python_v2_model_impl(model_impl) &&
      (model_type == "qwen3_5" || model_type == "qwen3_5_text") &&
      (SpeculativeConfig::is_mtp_algorithm(speculative_algorithm) ||
       SpeculativeConfig::is_dflash2_algorithm(speculative_algorithm))) {
    return std::nullopt;
  }
#endif
  (void)speculative_algorithm;
  return "Qwen3.5 Python model executor does not support speculative decoding; "
         "set num_speculative_tokens=0 or use the native model executor";
#endif
}

void ModelConfig::normalize_cpp_chat_template(const std::string& model_type) {
  if (!use_cpp_chat_template()) {
    return;
  }

  if (is_cpp_chat_template_supported_model(model_type)) {
    return;
  }

  use_cpp_chat_template(false);
  LOG(WARNING) << "use_cpp_chat_template is not supported for model_type="
               << model_type << ", forcing use_cpp_chat_template=false.";
}

void ModelConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(model_id);
  XLLM_CONFIG_ASSIGN_FROM_JSON(model_impl);
  XLLM_CONFIG_ASSIGN_FROM_JSON(backend);
  XLLM_CONFIG_ASSIGN_FROM_JSON(task);
  XLLM_CONFIG_ASSIGN_FROM_JSON(capture_hidden_state_layer);
  XLLM_CONFIG_ASSIGN_FROM_JSON(reasoning_parser);
  XLLM_CONFIG_ASSIGN_FROM_JSON(tool_call_parser);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_qwen3_reranker);
  XLLM_CONFIG_ASSIGN_FROM_JSON(engram_config);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_swa_bounded_replay);
  XLLM_CONFIG_ASSIGN_FROM_JSON(flashinfer_workspace_buffer_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_cpp_chat_template);
}

void ModelConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const ModelConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, model_id);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, model_impl);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, backend);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, task);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, capture_hidden_state_layer);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, reasoning_parser);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, tool_call_parser);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_qwen3_reranker);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, engram_config);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_swa_bounded_replay);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, flashinfer_workspace_buffer_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, use_cpp_chat_template);
}

ModelConfig& ModelConfig::get_instance() {
  static ModelConfig config;
  return config;
}

void ModelConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
}

}  // namespace xllm
