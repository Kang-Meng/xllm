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

#include <functional>
#include <memory>
#include <string>

#include "api_service/stream_output_parser.h"

namespace xllm::api_service {

// Check for unstreamed tool arguments and send them using the provided sender
// This is shared between Chat API and Anthropic API implementations
using SendFunc = std::function<bool(const std::string&, int)>;

inline function_call::BaseFormatDetector* get_tool_call_detector(
    StreamOutputParser* stream_parser,
    size_t index) {
  if (stream_parser == nullptr) {
    return nullptr;
  }
  auto* parser = stream_parser->get_tool_call_parser(index);
  return parser == nullptr ? nullptr : parser->get_detector();
}

inline std::string take_pending_tool_parser_text(
    StreamOutputParser* stream_parser,
    size_t index) {
  auto* detector = get_tool_call_detector(stream_parser, index);
  return detector == nullptr ? "" : detector->finish_pending_text();
}

inline bool check_for_unstreamed_tool_args(
    std::shared_ptr<StreamOutputParser> stream_parser,
    size_t index,
    SendFunc send_func) {
  auto* detector = get_tool_call_detector(stream_parser.get(), index);
  if (!detector) {
    return true;
  }

  if (!detector->prev_tool_call_arr_.empty() &&
      !detector->streamed_args_for_tool_.empty()) {
    size_t tool_index = detector->prev_tool_call_arr_.size() - 1;
    if (tool_index < detector->streamed_args_for_tool_.size()) {
      const auto& expected_args = detector->prev_tool_call_arr_[tool_index];
      const std::string& actual_args =
          detector->streamed_args_for_tool_[tool_index];

      if (expected_args.find("arguments") != expected_args.end()) {
        const std::string& expected_call = expected_args.at("arguments");

        if (expected_call.length() > actual_args.length()) {
          std::string remaining_call =
              expected_call.substr(actual_args.length());

          if (!remaining_call.empty()) {
            return send_func(remaining_call, static_cast<int>(tool_index));
          }
        }
      }
    }
  }

  return true;
}

// Emit the finish-branch output in protocol order: unstreamed tool arguments
// first, then any text the detector still holds, so a trailing tool delta can
// never be overtaken by a normal text chunk.
inline bool flush_tool_output_before_pending_text(
    const std::shared_ptr<StreamOutputParser>& stream_parser,
    size_t index,
    const SendFunc& send_tool_args,
    const SendFunc& send_text) {
  if (stream_parser && stream_parser->get_has_tool_call(index) &&
      !check_for_unstreamed_tool_args(stream_parser, index, send_tool_args)) {
    return false;
  }

  const std::string pending_text =
      take_pending_tool_parser_text(stream_parser.get(), index);
  if (pending_text.empty()) {
    return true;
  }
  return send_text(pending_text, static_cast<int>(index));
}

}  // namespace xllm::api_service
