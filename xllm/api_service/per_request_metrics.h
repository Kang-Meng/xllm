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

#include <chrono>
#include <memory>
#include <optional>

namespace xllm {

struct RequestOutput;
class RequestTiming;
class StreamOutputParser;

namespace proto {
class ChatResponse;
class CompletionResponse;
}  // namespace proto

namespace api_service {

// Record the first ordinary visible content from a streaming output. Chat
// callers provide the same parser used by the HTTP response so reasoning and
// tool-call deltas do not become the content boundary. Completion callers omit
// the parser because completion text has no reasoning/content split.
void observe_first_visible_content(
    const RequestOutput& output,
    const std::shared_ptr<RequestTiming>& timing,
    StreamOutputParser* parser = nullptr,
    std::optional<std::chrono::steady_clock::time_point> content_time =
        std::nullopt);

// Observe the Engine-parser fallback used by older Services and preserve the
// Request-owned duration candidate consumed by a Service that owns final
// response parsing. Only invoke this for a metrics-enabled streaming request.
void prepare_stream_output_metrics(const RequestOutput& output,
                                   const std::shared_ptr<RequestTiming>& timing,
                                   StreamOutputParser* parser,
                                   RequestOutput* routed_output);

// Attach metrics using the Engine's current service configuration. The
// response object stays unchanged when both timing and speculative metrics are
// disabled, or when the output has no valid metric family to publish.
bool attach_per_request_metrics(
    proto::ChatResponse* response,
    const RequestOutput& output,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time = std::nullopt);

bool attach_per_request_metrics(
    proto::CompletionResponse* response,
    const RequestOutput& output,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time = std::nullopt);

}  // namespace api_service
}  // namespace xllm
