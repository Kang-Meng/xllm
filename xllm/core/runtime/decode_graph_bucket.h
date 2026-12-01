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

#include <cstdint>
#include <vector>

#include "core/platform/platform.h"

namespace xllm::runtime {

class Options;

// Decode graph warmup parameters supplied by the owning engine. A verify
// step uses num_speculative_tokens + 1 token rows per request.
struct DecodeGraphWarmupConfig {
  int32_t num_speculative_tokens = 0;
  bool enable_graph_mode_decode_no_padding = false;
  int32_t max_graph_batch_size = 0;
  std::vector<int32_t> graph_capture_sizes;
  std::vector<int64_t> global_warmup_batch_sizes;
  GraphCaptureSizeUnit capture_size_unit = Platform::graph_capture_size_unit();
};

std::vector<int32_t> get_decode_graph_request_buckets(int32_t max_requests,
                                                      bool speculative);

std::vector<int32_t> normalize_decode_graph_capture_sizes(
    const std::vector<int32_t>& raw_sizes,
    int64_t query_width,
    int64_t max_tokens,
    int32_t max_sequences);

std::vector<int32_t> get_decode_graph_capture_sizes(const Options& options,
                                                    int64_t query_width);

// Token-row fallback used when no request bucket covers the input.
inline int64_t padded_decode_graph_bucket(int64_t num_tokens) {
  constexpr int64_t kGraphTokenStep = 16;
  if (num_tokens <= 1) {
    return 1;
  }
  if (num_tokens <= 2) {
    return 2;
  }
  if (num_tokens <= 4) {
    return 4;
  }
  if (num_tokens <= 8) {
    return 8;
  }

  return ((num_tokens + kGraphTokenStep - 1) / kGraphTokenStep) *
         kGraphTokenStep;
}

int64_t get_dsa_decode_selection_rows(const Options& options);

int64_t get_decode_graph_token_bucket(int64_t num_tokens,
                                      bool enable_no_padding);

int64_t get_decode_graph_token_bucket(
    int64_t num_tokens,
    bool enable_no_padding,
    const std::vector<int32_t>& capture_sizes);

std::vector<int32_t> get_decode_graph_dp_token_counts(
    const std::vector<int32_t>& token_counts,
    int32_t graph_token_count);

int64_t get_decode_graph_dp_layout_token_count(int32_t dp_size,
                                               int32_t graph_token_count);

}  // namespace xllm::runtime
