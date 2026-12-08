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

#include "core/framework/request/request_metrics.h"

#include <glog/logging.h>

#include <chrono>
#include <cstdint>

#include "common.pb.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/request_speculative_metrics.h"
#include "core/framework/request/request_timing.h"

namespace xllm {
namespace {

using ContentTokenTime = std::chrono::steady_clock::time_point;

bool set_timing_metrics(proto::PerRequestMetrics* metrics,
                        const RequestOutput& output) {
  CHECK(metrics != nullptr);
  CHECK(output.timing.has_value());
  const RequestTimingSnapshot& snapshot = *output.timing;
  const uint64_t generated_tokens =
      static_cast<uint64_t>(output.usage->num_generated_tokens);
  using MetricsSetter = void (proto::PerRequestMetrics::*)(double);
  bool any = false;
  const auto set_sample = [metrics, &any](const RequestTimingSample& sample,
                                          MetricsSetter setter) {
    if (sample.valid && !sample.partial && sample.milliseconds.has_value()) {
      (metrics->*setter)(*sample.milliseconds);
      any = true;
    }
  };

  set_sample(snapshot.queued_time,
             &proto::PerRequestMetrics::set_queue_time_ms);
  set_sample(snapshot.prefill_time,
             &proto::PerRequestMetrics::set_time_to_first_token_ms);
  const RequestTimingSample& generation_time =
      snapshot.pd_local && snapshot.pd_imported ? snapshot.pd_decode_time
                                                : snapshot.decode_time;
  const RequestTimingSample itl_sample =
      snapshot.pd_local && snapshot.pd_imported
          ? request_pd_tpot_sample(snapshot, generated_tokens)
          : request_tpot_sample(snapshot, generated_tokens);
  set_sample(generation_time,
             &proto::PerRequestMetrics::set_generation_time_ms);
  if (generated_tokens > 1) {
    set_sample(itl_sample, &proto::PerRequestMetrics::set_mean_itl_ms);
  }

  // vLLM defines output throughput over scheduling-to-last-output. In xLLM
  // that interval is Prefill + Decode, not a partial sum or total frontend E2E.
  const bool generation_time_valid = generation_time.valid &&
                                     !generation_time.partial &&
                                     generation_time.milliseconds.has_value();
  if (snapshot.prefill_time.valid && generation_time_valid &&
      generated_tokens > 0 && snapshot.prefill_time.milliseconds.has_value()) {
    const double inference_ms =
        *snapshot.prefill_time.milliseconds + *generation_time.milliseconds;
    if (inference_ms > 0.0) {
      metrics->set_tokens_per_second(static_cast<double>(generated_tokens) /
                                     inference_ms * 1000.0);
      any = true;
    }
  }
  return any;
}

void set_speculative_metrics(
    proto::SpeculativeDecodingMetrics* metrics,
    const RequestSpeculativeMetricsSnapshot& snapshot) {
  CHECK(metrics != nullptr);
  CHECK_GE(snapshot.num_spec_tokens, 0);
  CHECK_EQ(snapshot.acceptance_histogram.size(),
           static_cast<size_t>(snapshot.num_spec_tokens) + 1);
  CHECK_LE(snapshot.num_accepted_draft_tokens,
           snapshot.num_verified_draft_tokens);
  CHECK_LE(snapshot.num_verified_draft_tokens, snapshot.num_draft_tokens);

  metrics->set_num_spec_tokens(snapshot.num_spec_tokens);
  metrics->mutable_acceptance_histogram()->Assign(
      snapshot.acceptance_histogram.begin(),
      snapshot.acceptance_histogram.end());
  metrics->set_num_spec_steps(snapshot.num_spec_steps);
  metrics->set_num_accepted_draft_tokens(snapshot.num_accepted_draft_tokens);
  metrics->set_num_draft_tokens(snapshot.num_draft_tokens);
  metrics->set_num_verified_draft_tokens(snapshot.num_verified_draft_tokens);
  metrics->set_mean_acceptance_length(
      snapshot.num_spec_steps == 0
          ? 1.0
          : 1.0 + static_cast<double>(snapshot.num_accepted_draft_tokens) /
                      static_cast<double>(snapshot.num_spec_steps));
  metrics->set_draft_acceptance_rate(
      snapshot.num_draft_tokens == 0
          ? 0.0
          : static_cast<double>(snapshot.num_accepted_draft_tokens) /
                static_cast<double>(snapshot.num_draft_tokens));
  if (!snapshot.per_step_accepted.empty()) {
    CHECK_EQ(snapshot.per_step_accepted.size(),
             snapshot.per_step_drafted.size());
    CHECK_EQ(snapshot.per_step_accepted.size(),
             snapshot.per_step_verified.size());
    metrics->mutable_per_step_accepted()->Assign(
        snapshot.per_step_accepted.begin(), snapshot.per_step_accepted.end());
    metrics->mutable_per_step_drafted()->Assign(
        snapshot.per_step_drafted.begin(), snapshot.per_step_drafted.end());
    metrics->mutable_per_step_verified()->Assign(
        snapshot.per_step_verified.begin(), snapshot.per_step_verified.end());
  }
}

// Add the streaming-only first-content span when it is known as a duration.
// Local callers provide a same-clock timestamp. PD callers provide either a
// complete Prefill duration or Decode's receipt-to-content span. Non-streaming
// and no-visible-content callers omit both forms and therefore omit the field.
bool set_first_content_token_metric(
    proto::PerRequestMetrics* metrics,
    const RequestOutput& output,
    std::optional<ContentTokenTime> first_content_token_time) {
  CHECK(metrics != nullptr);
  if (!output.timing.has_value() ||
      !output.timing->scheduled_time.has_value()) {
    return false;
  }
  if (!first_content_token_time.has_value()) {
    first_content_token_time = output.first_content_token_time;
  }
  if (!first_content_token_time.has_value()) {
    const RequestTimingSample& imported = output.timing->first_content_time_ms;
    if (imported.valid && !imported.partial &&
        imported.reason == RequestTimingReason::COMPLETE &&
        imported.milliseconds.has_value()) {
      metrics->set_time_to_first_content_token_ms(*imported.milliseconds);
      return true;
    }
    first_content_token_time = output.timing->first_content_time;
  }
  if (!first_content_token_time.has_value()) {
    return false;
  }
  if (*first_content_token_time < *output.timing->scheduled_time) {
    return false;
  }
  const double content_ttft_ms =
      std::chrono::duration<double, std::milli>(*first_content_token_time -
                                                *output.timing->scheduled_time)
          .count();
  metrics->set_time_to_first_content_token_ms(content_ttft_ms);
  return true;
}

}  // namespace

bool populate_request_metrics(
    proto::PerRequestMetrics* metrics,
    const RequestOutput& output,
    bool include_timing,
    std::optional<ContentTokenTime> first_content_token_time) {
  CHECK(metrics != nullptr);
  if (!output.usage.has_value() || output.usage->num_generated_tokens < 0 ||
      output.outputs.size() != 1) {
    return false;
  }

  bool any = false;
  if (include_timing && output.timing.has_value()) {
    any = set_timing_metrics(metrics, output) || any;
    any = set_first_content_token_metric(
              metrics, output, first_content_token_time) ||
          any;
  }
  if (output.speculative_metrics.has_value()) {
    set_speculative_metrics(metrics->mutable_speculative_decoding(),
                            *output.speculative_metrics);
    any = true;
  }
  return any;
}

}  // namespace xllm
