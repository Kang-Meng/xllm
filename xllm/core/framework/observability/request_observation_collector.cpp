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

#include "core/framework/observability/request_observation_collector.h"

#include <brpc/controller.h>

#include <algorithm>
#include <charconv>
#include <sstream>

#include "core/framework/observability/batch_observation.h"
#include "core/framework/request/request_timing.h"
#include "core/util/uuid.h"

namespace xllm {
namespace {

constexpr uint32_t kRequestObservationSchemaVersion = 1;

// Extract the 32-character trace ID from a version 00 traceparent.
std::optional<std::string> trace_id_from_traceparent(
    const std::string& traceparent) {
  constexpr size_t kBaseTraceparentLength = 55;
  if (traceparent.size() < kBaseTraceparentLength ||
      traceparent[2] != '-' || traceparent[35] != '-') {
    return std::nullopt;
  }
  const std::string trace_id = traceparent.substr(3, 32);
  for (char character : trace_id) {
    const bool is_hex_digit =
        (character >= '0' && character <= '9') ||
        (character >= 'a' && character <= 'f') ||
        (character >= 'A' && character <= 'F');
    if (!is_hex_digit) {
      return std::nullopt;
    }
  }
  // All-zero trace-id is explicitly invalid per the W3C spec.
  if (trace_id.find_first_not_of('0') == std::string::npos) {
    return std::nullopt;
  }
  return trace_id;
}

std::string generate_opaque_id() {
  thread_local ShortUUID short_uuid;
  return short_uuid.random();
}

std::optional<std::string> header_value(const brpc::Controller* controller,
                                        const char* name) {
  if (controller == nullptr) {
    return std::nullopt;
  }
  const std::string* value = controller->http_request().GetHeader(name);
  if (value == nullptr || value->empty()) {
    return std::nullopt;
  }
  return *value;
}

// Strict full-string parse: a value like "2abc" must not be read as 2.
std::optional<uint32_t> parse_uint32(const std::string& text) {
  if (text.empty()) {
    return std::nullopt;
  }
  uint32_t value = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc() || ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

}  // namespace

std::shared_ptr<RequestObservationCollector> RequestObservationCollector::resolve(
    std::optional<proto::RequestObservationContext> wire_context,
    const brpc::Controller* controller,
    bool trust_wire_context,
    uint32_t max_trace_level) {
  auto collector = std::make_shared<RequestObservationCollector>();
  if (trust_wire_context && wire_context.has_value()) {
    // Preserve the upstream request identity across retries and P/D handoff.
    // Only a version we understand can enable request trace collection or
    // disclosure. An older or newer sender can still run the request normally.
    collector->context_ = std::move(*wire_context);
    if (collector->context_.schema_version() !=
        kRequestObservationSchemaVersion) {
      collector->context_.clear_trace_level();
      collector->context_.clear_return_trace();
    }
    return collector;
  }

  // Generate local identity for direct HTTP clients and cap requested detail.
  uint32_t requested_trace_level = 0;
  bool return_trace = false;
  if (wire_context.has_value()) {
    requested_trace_level = wire_context->trace_level();
    return_trace = wire_context->return_trace();
  }
  auto header_level = header_value(controller, "X-Trace-Level");
  if (!header_level.has_value()) {
    header_level = header_value(controller, "X-Debug-Level");
  }
  if (header_level.has_value()) {
    if (const std::optional<uint32_t> parsed = parse_uint32(*header_level)) {
      requested_trace_level = std::max(requested_trace_level, *parsed);
    }
  }
  if (const auto value = header_value(controller, "X-Return-Trace")) {
    return_trace = *value == "true" || *value == "1";
  }

  proto::RequestCorrelation* correlation =
      collector->context_.mutable_correlation();
  // W3C traceparent is the one identity input trusted from a direct client:
  // it is the standard header xllm_service itself derives its trace_id from.
  if (const std::optional<std::string> traceparent =
          header_value(controller, "traceparent")) {
    collector->context_.mutable_trace()->set_traceparent(*traceparent);
    if (const std::optional<std::string> trace_id =
            trace_id_from_traceparent(*traceparent)) {
      correlation->set_trace_id(*trace_id);
      correlation->set_trace_id_source(proto::CORRELATION_ID_SOURCE_UPSTREAM);
    }
  }
  if (correlation->trace_id().empty()) {
    correlation->set_trace_id(generate_opaque_id());
    correlation->set_trace_id_source(
        proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
  }
  correlation->set_global_request_id(generate_opaque_id());
  correlation->set_global_request_id_source(
      proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
  correlation->set_request_uid(generate_opaque_id());
  collector->context_.set_schema_version(kRequestObservationSchemaVersion);
  // The trusted branch returned above, so this only ever applies to a client
  // that connected directly. Cap it: 0 keeps the client at identity-only,
  // matching the proto contract that trace_level must not enable extra
  // collection unless the deployment allows it.
  collector->context_.set_trace_level(
      std::min(requested_trace_level, max_trace_level));
  collector->context_.set_return_trace(return_trace);
  return collector;
}

void RequestObservationCollector::record_batch_participation(
    const BatchObservation& batch,
    int64_t request_tokens,
    bool any_prefill_sequence) {
  batch_steps_.fetch_add(1, std::memory_order_relaxed);
  if (any_prefill_sequence) {
    prefill_steps_.fetch_add(1, std::memory_order_relaxed);
  }
  batch_tokens_total_.fetch_add(
      request_tokens > 0 ? static_cast<uint64_t>(request_tokens) : 0,
      std::memory_order_relaxed);
  const uint64_t sequences =
      batch.sequence_count > 0 ? static_cast<uint64_t>(batch.sequence_count) : 0;
  batch_sequence_sum_.fetch_add(sequences, std::memory_order_relaxed);
  // max is monotonic per request; a compare-exchange keeps it lock-free.
  uint64_t observed = max_batch_sequences_.load(std::memory_order_relaxed);
  while (sequences > observed &&
         !max_batch_sequences_.compare_exchange_weak(observed,
                                                     sequences,
                                                     std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
  }
  last_batch_id_.store(batch.batch_id, std::memory_order_relaxed);
  last_batch_dp_rank_.store(batch.dp_rank, std::memory_order_relaxed);
  last_batch_sequences_.store(sequences, std::memory_order_relaxed);
  last_batch_stage_.store(static_cast<int32_t>(batch.stage),
                          std::memory_order_relaxed);
}

void RequestObservationCollector::record_batch_completion(int64_t elapsed_ns,
                                                          int64_t reclaimed,
                                                          int64_t missed) {
  batch_completions_.fetch_add(1, std::memory_order_relaxed);
  if (elapsed_ns > 0) {
    batch_elapsed_total_ns_.fetch_add(static_cast<uint64_t>(elapsed_ns),
                                      std::memory_order_relaxed);
  }
  if (reclaimed > 0) {
    reclaimed_results_.fetch_add(static_cast<uint64_t>(reclaimed),
                                 std::memory_order_relaxed);
  }
  if (missed > 0) {
    missed_results_.fetch_add(static_cast<uint64_t>(missed),
                              std::memory_order_relaxed);
  }
}

proto::EngineBatchSummary RequestObservationCollector::snapshot_batch_summary()
    const {
  proto::EngineBatchSummary summary;
  const uint64_t batch_steps = batch_steps_.load(std::memory_order_relaxed);
  summary.set_steps(batch_steps);
  if (batch_steps > 0) {
    summary.set_avg_sequences(
        static_cast<double>(
            batch_sequence_sum_.load(std::memory_order_relaxed)) /
        static_cast<double>(batch_steps));
  }
  summary.set_max_sequences(
      max_batch_sequences_.load(std::memory_order_relaxed));
  summary.set_prefill_steps(prefill_steps_.load(std::memory_order_relaxed));
  summary.set_scheduled_tokens(
      batch_tokens_total_.load(std::memory_order_relaxed));
  summary.set_completions(
      batch_completions_.load(std::memory_order_relaxed));
  summary.set_elapsed_sum_ms(static_cast<double>(batch_elapsed_total_ns_.load(
                                 std::memory_order_relaxed)) /
                             1'000'000.0);
  summary.set_reclaimed_results(
      reclaimed_results_.load(std::memory_order_relaxed));
  summary.set_missed_results(missed_results_.load(std::memory_order_relaxed));
  return summary;
}

std::string RequestObservationCollector::format_summary(
    const RequestTimingSnapshot& timing,
    const SequenceScheduleSummary& schedule) const {
  const auto milliseconds_or = [](const RequestTimingSample& sample) {
    return sample.valid && sample.milliseconds.has_value()
               ? *sample.milliseconds
               : -1.0;
  };
  std::ostringstream stream;
  stream << "record_type: request_observation_summary"
         << ", request_uid: " << context_.correlation().request_uid()
         << ", trace_id: " << context_.correlation().trace_id()
         << ", global_request_id: "
         << context_.correlation().global_request_id();
  stream << ", debug_level: " << context_.trace_level();
  stream << ", queued_time_ms: " << milliseconds_or(timing.queued_time)
         << ", prefill_time_ms: " << milliseconds_or(timing.prefill_time)
         << ", decode_time_ms: " << milliseconds_or(timing.decode_time)
         << ", sequence_count: " << schedule.sequence_count
         << ", schedule_steps_total: " << schedule.steps_total
         << ", schedule_steps_min: " << schedule.steps_min
         << ", schedule_steps_max: " << schedule.steps_max
         << ", schedule_steps_prefill: " << schedule.steps_prefill
         << ", schedule_steps_chunked_prefill: "
         << schedule.steps_chunked_prefill
         << ", schedule_steps_decode: " << schedule.steps_decode
         << ", reschedules: " << schedule.reschedules
         << ", reschedules_pause: " << schedule.reschedules_pause
         << ", reschedules_kv_capacity: " << schedule.reschedules_kv_capacity
         << ", reschedules_beam_allocate_failed: "
         << schedule.reschedules_beam_allocate_failed
         << ", reschedules_kv_lost: " << schedule.reschedules_kv_lost
         << ", speculative_accepted_total: "
         << schedule.speculative_accepted_total
         << ", speculative_proposed_total: "
         << schedule.speculative_proposed_total
         << ", prompt_tokens: " << schedule.prompt_tokens
         << ", max_tokens: " << schedule.max_tokens
         << ", stream: " << (schedule.stream ? 1 : 0)
         << ", preemptions: " << schedule.preemptions
         << ", prefix_cache_tokens_total: "
         << schedule.prefix_cache_tokens_total
         << ", prefix_cache_tokens_max: "
         << schedule.prefix_cache_tokens_max;
  const auto summary = snapshot_batch_summary();
  stream << ", batch_summary: {steps: " << summary.steps();
  if (summary.has_avg_sequences()) {
    stream << ", avg_sequences: " << summary.avg_sequences();
  }
  stream << ", max_sequences: " << summary.max_sequences()
         << ", prefill_steps: " << summary.prefill_steps()
         << ", scheduled_tokens: " << summary.scheduled_tokens()
         << ", last_batch_id: "
         << last_batch_id_.load(std::memory_order_relaxed) << ", last_dp_rank: "
         << last_batch_dp_rank_.load(std::memory_order_relaxed)
         << ", last_sequences: "
         << last_batch_sequences_.load(std::memory_order_relaxed)
         << ", last_stage: "
         << batch_stage_name(static_cast<BatchStage>(
                last_batch_stage_.load(std::memory_order_relaxed)))
         << ", completions: " << summary.completions()
         << ", elapsed_sum_ms: " << summary.elapsed_sum_ms()
         << ", reclaimed_results: " << summary.reclaimed_results()
         << ", missed_results: " << summary.missed_results() << "}";
  if (!schedule.recent_steps.empty()) {
    stream << ", recent_steps: [" << schedule.recent_steps << "]";
  }
  return stream.str();
}

}  // namespace xllm
