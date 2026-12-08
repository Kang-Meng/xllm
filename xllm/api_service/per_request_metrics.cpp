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

#include "api_service/per_request_metrics.h"

#include <glog/logging.h>

#include <utility>

#include "api_service/stream_output_parser.h"
#include "chat.pb.h"
#include "common.pb.h"
#include "completion.pb.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request_metrics.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/request_timing.h"

namespace xllm {
namespace api_service {
namespace {

template <typename ResponseType>
bool set_response_metrics(ResponseType* response,
                          const RequestOutput& output,
                          bool include_timing,
                          std::optional<std::chrono::steady_clock::time_point>
                              first_content_token_time) {
  CHECK(response != nullptr);
  proto::PerRequestMetrics metrics;
  if (!populate_request_metrics(
          &metrics, output, include_timing, first_content_token_time)) {
    return false;
  }
  *response->mutable_metrics() = std::move(metrics);
  return true;
}

template <typename ResponseType>
bool attach_response_metrics_if_enabled(
    ResponseType* response,
    const RequestOutput& output,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time) {
  CHECK(response != nullptr);
  const bool include_timing =
      ServiceConfig::get_instance().enable_per_request_metrics();
  const bool include_speculative =
      ServiceConfig::get_instance().per_request_spec_decode_metrics() != "none";
  if (!include_timing && !include_speculative) {
    return false;
  }
  return set_response_metrics(
      response, output, include_timing, first_content_token_time);
}

}  // namespace

void observe_first_visible_content(
    const RequestOutput& output,
    const std::shared_ptr<RequestTiming>& timing,
    StreamOutputParser* parser,
    std::optional<std::chrono::steady_clock::time_point> content_time) {
  CHECK(timing != nullptr);
  if (timing->first_content_time().has_value()) {
    return;
  }

  if (parser != nullptr && !output.outputs.empty()) {
    parser->check_resize_for_index(output.outputs.size() - 1);
  }
  for (const SequenceOutput& sequence_output : output.outputs) {
    std::string content = sequence_output.text;
    if (content.empty()) {
      continue;
    }
    if (parser != nullptr && parser->is_reasoning()) {
      ReasoningParser* reasoning =
          parser->get_reasoning_parser(sequence_output.index);
      CHECK(reasoning != nullptr);
      const ReasoningResult parsed = reasoning->parse_stream_chunk(content);
      content = parsed.normal_text.value_or("");
    }
    if (content.empty()) {
      continue;
    }
    if (parser != nullptr && parser->is_tool_call()) {
      function_call::FunctionCallParser* tool_parser =
          parser->get_tool_call_parser(sequence_output.index);
      CHECK(tool_parser != nullptr);
      content = tool_parser->parse_streaming_increment(content).normal_text;
    }
    if (content.empty()) {
      continue;
    }
    timing->record_first_content_token(
        content_time.value_or(sequence_output.core_output_time.value_or(
            RequestTiming::Clock::now())));
    return;
  }
}

void prepare_stream_output_metrics(const RequestOutput& output,
                                   const std::shared_ptr<RequestTiming>& timing,
                                   StreamOutputParser* parser,
                                   RequestOutput* routed_output) {
  CHECK(timing != nullptr);
  CHECK(routed_output != nullptr);

  observe_first_visible_content(output, timing, parser);
  routed_output->first_content_token_time = timing->first_content_time();
  // Request output construction owns the core-output candidate. Copy that
  // authoritative value instead of rescanning the same deltas here.
  routed_output->first_content_candidate_ms = output.first_content_candidate_ms;
}

bool attach_per_request_metrics(
    proto::ChatResponse* response,
    const RequestOutput& output,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time) {
  return attach_response_metrics_if_enabled(
      response, output, first_content_token_time);
}

bool attach_per_request_metrics(
    proto::CompletionResponse* response,
    const RequestOutput& output,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time) {
  return attach_response_metrics_if_enabled(
      response, output, first_content_token_time);
}

}  // namespace api_service
}  // namespace xllm
