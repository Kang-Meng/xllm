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

#include <absl/container/flat_hash_set.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/common/rate_limiter.h"
#include "core/common/types.h"

namespace xllm::api_service_internal {

// Call only after is_limited() rejects the request; it already holds no slot.
Status rate_limiter_rejection_status(const RateLimiter& rate_limiter);

// Shared rejection for an unknown model name across all API services.
Status model_not_supported_status();

Status validate_text_prompt(bool has_multimodal_prompt);

// Acquires one slot for a text-only call or completes the call with an error.
template <typename Call>
bool admit_text_call(Call& call, RateLimiter& rate_limiter) {
  if (rate_limiter.is_limited()) {
    call.finish_with_error(rate_limiter_rejection_status(rate_limiter));
    return false;
  }

  const Status status =
      validate_text_prompt(call.request().has_multimodal_prompt());
  if (!status.ok()) {
    rate_limiter.decrease_one_request();
    call.finish_with_error(status);
    return false;
  }
  return true;
}

// Validates model, batch budget, then current occupancy. Callers must validate
// request shape and supply a positive count. A batch larger than the total
// budget is a non-retryable parameter error; contention remains retryable.
// Include the observation UID in admission failures when available.
Status admit_rpc_request(const std::string& model,
                         const absl::flat_hash_set<std::string>& models,
                         RateLimiter* rate_limiter,
                         bool supports_lora = false,
                         int64_t num_requests = 1,
                         const std::string& request_uid = "");

// Resolves the static adapter list before acquiring an admission slot.
Status admit_dit_request(const std::string& model,
                         const std::string& base_model,
                         const absl::flat_hash_set<std::string>& models,
                         RateLimiter* rate_limiter,
                         std::vector<uint64_t>& adapter_ids);

}  // namespace xllm::api_service_internal
