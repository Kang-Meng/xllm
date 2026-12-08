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
#include <optional>

namespace xllm {

struct RequestOutput;

namespace proto {
class PerRequestMetrics;
}  // namespace proto

// Populate one terminal request sample. `include_timing` gates every timing and
// first-content field; speculative metrics remain independently selectable by
// the presence of their snapshot. The optional timestamp carries a
// frontend-observed first content event; PD imports instead rely on the
// same-clock duration already stored in RequestOutput. Callers own service
// config lookup so this mapper remains deterministic and testable.
bool populate_request_metrics(
    proto::PerRequestMetrics* metrics,
    const RequestOutput& output,
    bool include_timing,
    std::optional<std::chrono::steady_clock::time_point>
        first_content_token_time = std::nullopt);

}  // namespace xllm
