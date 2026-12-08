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

#include "api_service/utils.h"
#include "core/framework/request/request_params.h"

namespace xllm::api_service {

// Tool dialects need the original special tokens during response parsing.
inline void preserve_special_tokens_for_tool_parser(
    RequestParams& params,
    const std::string& parser_format) {
  if (should_run_tool_call_parser(params.tools, parser_format)) {
    params.skip_special_tokens = false;
  }
}

}  // namespace xllm::api_service
