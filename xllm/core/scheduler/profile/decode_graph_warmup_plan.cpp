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

#include "scheduler/profile/decode_graph_warmup_plan.h"

#include <glog/logging.h>

#include <algorithm>

#include "core/framework/config/speculative_config.h"
#include "runtime/acl_graph_bucket_policy.h"

namespace xllm {
namespace {

std::vector<int32_t> get_balanced_warmup_batches(int32_t configured_limit,
                                                 int32_t capacity,
                                                 int32_t dp_size,
                                                 bool speculative) {
  auto batches = runtime::get_decode_graph_request_buckets(
      configured_limit / dp_size, speculative);
  batches.erase(
      std::upper_bound(batches.begin(), batches.end(), capacity / dp_size),
      batches.end());
  for (int32_t& batch : batches) {
    batch *= dp_size;
  }
  return batches;
}

// Compatibility warmup uses global batch sizes and includes the capacity tail.
std::vector<int32_t> get_compatibility_warmup_batches(int32_t capacity,
                                                      int32_t dp_size) {
  std::vector<int32_t> batches;
  for (int64_t size = dp_size; size <= capacity;) {
    const int64_t batch =
        std::min<int64_t>(capacity,
                          runtime::get_decode_graph_token_bucket(
                              size, /*enable_no_padding=*/false));
    batches.emplace_back(static_cast<int32_t>(batch));
    size = batch + 1;
  }
  return batches;
}

std::vector<int32_t> get_padded_token_warmup_batches(int32_t capacity,
                                                     int32_t dp_size,
                                                     int64_t verify_width) {
  std::vector<int32_t> batches;
  const int32_t max_local_requests = capacity / dp_size;
  int64_t last_bucket = 0;
  for (int64_t requests = 1; requests <= max_local_requests;) {
    last_bucket = runtime::get_decode_graph_token_bucket(
        requests * verify_width, /*enable_no_padding=*/false);
    const int64_t last_requests =
        std::min<int64_t>(last_bucket / verify_width, max_local_requests);
    batches.emplace_back(static_cast<int32_t>(last_requests * dp_size));
    requests = last_requests + 1;
  }
  // A partial DP batch can reach one more token bucket than a balanced batch.
  if (capacity % dp_size != 0 &&
      runtime::get_decode_graph_token_bucket(
          (static_cast<int64_t>(max_local_requests) + 1) * verify_width,
          /*enable_no_padding=*/false) != last_bucket) {
    batches.emplace_back(capacity);
  }
  return batches;
}

}  // namespace

DecodeGraphWarmupPlan build_decode_graph_warmup_plan(
    const runtime::DecodeGraphWarmupConfig& warmup_config,
    int32_t configured_max_global_batch_size,
    int32_t dp_size,
    int32_t allocatable_sequences) {
  const int32_t max_global_batch_size =
      std::min(configured_max_global_batch_size, allocatable_sequences);
  DecodeGraphWarmupPlan plan;
  plan.warmup_config = warmup_config;
  const auto& global_sizes = warmup_config.global_warmup_batch_sizes;
  if (!global_sizes.empty()) {
    plan.batch_sizes.reserve(global_sizes.size());
    for (int64_t batch_size : global_sizes) {
      if (batch_size <= 0 || batch_size > max_global_batch_size) {
        LOG(WARNING) << "Skipping decode warmup batch_size=" << batch_size
                     << ", available_global_requests=" << max_global_batch_size;
        continue;
      }
      plan.batch_sizes.emplace_back(static_cast<int32_t>(batch_size));
    }
    return plan;
  }
  const int64_t verify_width = SpeculativeConfig::num_decode_tokens_per_req(
      warmup_config.num_speculative_tokens);
  if (!warmup_config.graph_capture_sizes.empty()) {
    if (max_global_batch_size <= 0 || dp_size <= 0) {
      return plan;
    }
    int64_t max_local_batch_size =
        (static_cast<int64_t>(max_global_batch_size) + dp_size - 1) / dp_size;
    if (warmup_config.max_graph_batch_size > 0) {
      max_local_batch_size = std::min<int64_t>(
          max_local_batch_size, warmup_config.max_graph_batch_size);
    }
    plan.batch_sizes.reserve(warmup_config.graph_capture_sizes.size());
    for (int32_t capture_size : warmup_config.graph_capture_sizes) {
      // Synthetic warmup constructs real sequences, not arbitrary tensors.
      // The engine supplies normalized shapes divisible by this query width,
      // so division is exact before the local batch capacity is applied.
      // Use the largest reachable batch selecting this effective token shape.
      const int64_t local_batch_size =
          std::min(max_local_batch_size, capture_size / verify_width);
      if (local_batch_size <= 0 ||
          runtime::get_decode_graph_token_bucket(
              local_batch_size * verify_width,
              false,
              warmup_config.graph_capture_sizes) != capture_size) {
        continue;
      }
      plan.batch_sizes.emplace_back(static_cast<int32_t>(std::min<int64_t>(
          local_batch_size * dp_size, max_global_batch_size)));
    }
    return plan;
  }

  if (dp_size <= 0 || max_global_batch_size < dp_size) {
    return plan;
  }

  const bool no_padding = warmup_config.enable_graph_mode_decode_no_padding;
  const bool speculative = verify_width > 1;
  int32_t configured_limit = configured_max_global_batch_size;
  if (warmup_config.max_graph_batch_size > 0) {
    configured_limit = static_cast<int32_t>(std::min<int64_t>(
        configured_limit,
        static_cast<int64_t>(warmup_config.max_graph_batch_size) * dp_size));
  }
  switch (warmup_config.capture_size_unit) {
    case GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK: {
      plan.batch_sizes = get_balanced_warmup_batches(
          no_padding ? max_global_batch_size : configured_limit,
          max_global_batch_size,
          dp_size,
          speculative && !no_padding);
      // A partial DP batch can reach a larger flat decode graph on the busiest
      // rank.
      const int32_t capacity =
          std::min(configured_limit, max_global_batch_size);
      if (!no_padding && !speculative && capacity % dp_size != 0) {
        plan.batch_sizes.emplace_back(capacity);
      }
      return plan;
    }
    case GraphCaptureSizeUnit::UNSUPPORTED:
      plan.batch_sizes =
          get_compatibility_warmup_batches(max_global_batch_size, dp_size);
      return plan;
    case GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK:
      break;
  }
  if (!no_padding) {
    plan.batch_sizes = get_padded_token_warmup_batches(
        std::min(configured_limit, max_global_batch_size),
        dp_size,
        verify_width);
    return plan;
  }

  plan.batch_sizes =
      get_compatibility_warmup_batches(max_global_batch_size, dp_size);
  if (!speculative || warmup_config.max_graph_batch_size <= 0) {
    return plan;
  }

  // Keep the existing exact token-row warmup for no-padding ACL graphs.
  const int32_t max_local_batch_size = std::min(
      max_global_batch_size / dp_size, warmup_config.max_graph_batch_size);
  const int64_t max_graph_token_count = max_local_batch_size * verify_width;
  for (int64_t local_batch_size = 1; local_batch_size <= max_local_batch_size;
       ++local_batch_size) {
    const int64_t num_tokens = local_batch_size * verify_width;
    if (npu::is_acl_graph_compatibility_batch_size(
            static_cast<uint64_t>(num_tokens),
            static_cast<uint64_t>(max_graph_token_count))) {
      plan.batch_sizes.emplace_back(
          static_cast<int32_t>(local_batch_size * dp_size));
    }
  }
  std::sort(plan.batch_sizes.begin(), plan.batch_sizes.end());
  plan.batch_sizes.erase(
      std::unique(plan.batch_sizes.begin(), plan.batch_sizes.end()),
      plan.batch_sizes.end());
  return plan;
}

}  // namespace xllm
