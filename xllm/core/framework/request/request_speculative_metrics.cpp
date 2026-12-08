/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/request/request_speculative_metrics.h"

#include <glog/logging.h>

#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"

namespace xllm {

RequestSpeculativeMetrics::RequestSpeculativeMetrics(int32_t num_spec_tokens,
                                                     bool detailed)
    : detailed_(detailed) {
  CHECK_GE(num_spec_tokens, 0);
  acceptance_histogram_.resize(static_cast<size_t>(num_spec_tokens) + 1, 0);
}

void RequestSpeculativeMetrics::record(const SpeculativeTokenStats& stats) {
  CHECK_GE(stats.accepted_tokens, 0);
  CHECK_LE(stats.accepted_tokens, stats.proposed_tokens);
  CHECK_LT(stats.proposed_tokens,
           static_cast<int64_t>(acceptance_histogram_.size()));
  CHECK_LT(stats.accepted_tokens,
           static_cast<int64_t>(acceptance_histogram_.size()));

  std::lock_guard<std::mutex> lock(mutex_);
  ++acceptance_histogram_[static_cast<size_t>(stats.accepted_tokens)];
  ++num_spec_steps_;
  num_accepted_draft_tokens_ += stats.accepted_tokens;
  num_draft_tokens_ += stats.proposed_tokens;
  // Current xLLM speculative engines verify the complete proposal set. Derive
  // the vLLM-compatible verified fields until a backend reports differently.
  num_verified_draft_tokens_ += stats.proposed_tokens;
  if (detailed_) {
    per_step_accepted_.push_back(stats.accepted_tokens);
    per_step_drafted_.push_back(stats.proposed_tokens);
    per_step_verified_.push_back(stats.proposed_tokens);
  }
}

RequestSpeculativeMetricsSnapshot RequestSpeculativeMetrics::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  RequestSpeculativeMetricsSnapshot result;
  result.num_spec_tokens =
      static_cast<int32_t>(acceptance_histogram_.size() - 1);
  result.acceptance_histogram = acceptance_histogram_;
  result.num_spec_steps = num_spec_steps_;
  result.num_accepted_draft_tokens = num_accepted_draft_tokens_;
  result.num_draft_tokens = num_draft_tokens_;
  result.num_verified_draft_tokens = num_verified_draft_tokens_;
  result.per_step_accepted = per_step_accepted_;
  result.per_step_drafted = per_step_drafted_;
  result.per_step_verified = per_step_verified_;
  return result;
}

std::shared_ptr<RequestSpeculativeMetrics>
make_speculative_metrics(size_t n, size_t best_of, int32_t beam_width) {
  const std::string& mode =
      ServiceConfig::get_instance().per_request_spec_decode_metrics();
  if (mode == "none" || n != 1 || best_of != 1 || beam_width > 1) {
    return nullptr;
  }
  const SpeculativeConfig& config = SpeculativeConfig::get_instance();
  if (!SpeculativeConfig::uses_ssm_engine(config.draft_model(),
                                          config.speculative_algorithm(),
                                          config.num_speculative_tokens())) {
    return nullptr;
  }
  return std::make_shared<RequestSpeculativeMetrics>(
      config.num_speculative_tokens(), mode == "detailed");
}

}  // namespace xllm
