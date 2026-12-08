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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "core/framework/sampling/sampling_params.h"

namespace xllm {

struct RequestSpeculativeMetricsSnapshot {
  int32_t num_spec_tokens = 0;
  std::vector<int64_t> acceptance_histogram;
  int64_t num_spec_steps = 0;
  int64_t num_accepted_draft_tokens = 0;
  int64_t num_draft_tokens = 0;
  int64_t num_verified_draft_tokens = 0;
  std::vector<int64_t> per_step_accepted;
  std::vector<int64_t> per_step_drafted;
  std::vector<int64_t> per_step_verified;
};

// Collects one verify round per record call. The histogram is dense over the
// configured draft width, so a request with no verify rounds still serializes
// an all-zero histogram. Detailed arrays are retained in verify order only
// when explicitly enabled; summary mode keeps the response bounded.
class RequestSpeculativeMetrics final {
 public:
  RequestSpeculativeMetrics(int32_t num_spec_tokens, bool detailed);

  void record(const SpeculativeTokenStats& stats);
  RequestSpeculativeMetricsSnapshot snapshot() const;

 private:
  mutable std::mutex mutex_;
  std::vector<int64_t> acceptance_histogram_;
  std::vector<int64_t> per_step_accepted_;
  std::vector<int64_t> per_step_drafted_;
  std::vector<int64_t> per_step_verified_;
  int64_t num_spec_steps_ = 0;
  int64_t num_accepted_draft_tokens_ = 0;
  int64_t num_draft_tokens_ = 0;
  int64_t num_verified_draft_tokens_ = 0;
  bool detailed_ = false;
};

// Build the optional response-only collector shared by the normal API factory
// and P/D Decode request reconstruction. Eligibility and construction stay in
// this module so both paths apply identical response-cohort rules.
std::shared_ptr<RequestSpeculativeMetrics>
make_speculative_metrics(size_t n, size_t best_of, int32_t beam_width);

}  // namespace xllm
