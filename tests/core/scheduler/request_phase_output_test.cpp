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

#include <butil/iobuf.h>
#include <butil/strings/string_piece.h>

// This BRPC builtin header requires butil declarations first.
#include <brpc/builtin/prometheus_metrics_service.h>
#include <brpc/channel.h>
#include <brpc/controller.h>
#include <brpc/server.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/batch/batch.h"
#include "core/framework/config/service_config.h"
#include "core/framework/observability/batch_observation.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/framework/request/request.h"
#include "core/scheduler/async_response_processor.h"

namespace xllm {
namespace {

using MetricCounts = std::array<int64_t, 5>;

RequestTiming::TimePoint at_ms(int64_t milliseconds) {
  return RequestTiming::TimePoint(std::chrono::milliseconds(milliseconds));
}

MetricCounts local_counts() {
  return {HISTOGRAM_xllm_request_ttft_microseconds.count(),
          HISTOGRAM_xllm_request_queue_microseconds.count(),
          HISTOGRAM_xllm_request_prefill_microseconds.count(),
          HISTOGRAM_xllm_request_decode_microseconds.count(),
          HISTOGRAM_xllm_request_tpot_microseconds.count()};
}

MetricCounts pd_counts() {
  const auto count = [](bvar::MultiDimension<bvar::LatencyRecorder>& recorder,
                        const char* role) {
    return recorder.get_stats({role})->count();
  };
  return {
      count(MULTI_HISTOGRAM_xllm_pd_request_queue_microseconds, "prefill"),
      count(MULTI_HISTOGRAM_xllm_pd_request_prefill_microseconds, "prefill"),
      count(MULTI_HISTOGRAM_xllm_pd_request_queue_microseconds, "decode"),
      count(MULTI_HISTOGRAM_xllm_pd_request_decode_microseconds, "decode"),
      count(MULTI_HISTOGRAM_xllm_pd_request_tpot_microseconds, "decode")};
}

void expect_delta(const MetricCounts& before,
                  const MetricCounts& after,
                  const MetricCounts& delta) {
  for (size_t index = 0; index < before.size(); ++index) {
    EXPECT_EQ(after[index], before[index] + delta[index]) << "metric " << index;
  }
}

bvar::Adder<int64_t>& skipped_count(const char* phase, const char* reason) {
  return *MULTI_COUNTER_xllm_request_phase_skipped_total.get_stats(
      {phase, reason});
}

class PhaseTokenizer final : public Tokenizer {
 public:
  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    return std::string(ids.size(), 'A');
  }
  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<PhaseTokenizer>();
  }
};

class PerRequestMetricsConfigGuard final {
 public:
  explicit PerRequestMetricsConfigGuard(bool enabled = true)
      : previous_(ServiceConfig::get_instance().enable_per_request_metrics()) {
    ServiceConfig::get_instance().enable_per_request_metrics(enabled);
  }

  ~PerRequestMetricsConfigGuard() {
    ServiceConfig::get_instance().enable_per_request_metrics(previous_);
  }

 private:
  bool previous_ = false;
};

std::shared_ptr<Request> make_request(
    int32_t max_tokens = 2,
    bool stream = false,
    bool overlap = false,
    const std::string& service_request_id = "",
    std::shared_ptr<RequestObservationCollector> observation = nullptr) {
  RequestState state;
  state.prompt = "A";
  state.prompt_tokens = {1};
  state.seq_capacity = 8;
  state.n = state.best_of = 1;
  state.logprobs = false;
  state.stream = stream;
  state.enable_schedule_overlap = overlap;
  state.stopping_checker.set_max_generated_tokens(max_tokens);
  state.output_func = [](const RequestOutput&) { return true; };
  auto request = std::make_shared<Request>("phase-output",
                                           "",
                                           "",
                                           std::move(state),
                                           service_request_id,
                                           /*source_xservice_addr=*/"",
                                           /*rate_limiter=*/nullptr,
                                           std::move(observation));
  request->state().timing =
      RequestTiming::start_ingress(request->state().timing, at_ms(0));
  request->state().timing->record_queued(at_ms(10));
  request->mark_first_scheduled(at_ms(20));
  request->sequences().front()->kv_state().set_kv_cache_tokens_num(1);
  return request;
}

void commit_token(Request& request, int32_t token, int64_t milliseconds) {
  request.sequences().front()->append_token(Token(token));
  request.state().timing->record_core_output(at_ms(milliseconds));
  request.sequences().front()->record_core_output_time(at_ms(milliseconds));
}

std::shared_ptr<RequestObservationCollector> returned_trace_context() {
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.set_return_trace(true);
  context.mutable_correlation()->set_request_uid("phase-trace-uid");
  return RequestObservationCollector::resolve(
      context, nullptr, /*trust_wire_context=*/true);
}

TEST(RequestPhaseOutputTest, ClientTraceCarriesTerminalTimingAndBatchSummary) {
  const auto collector = returned_trace_context();
  auto request = make_request(2, false, false, "", collector);
  commit_token(*request, /*token=*/65, /*milliseconds=*/30);
  commit_token(*request, /*token=*/66, /*milliseconds=*/50);
  ASSERT_TRUE(request->finished());

  // Simulate one completed and one still-unreclaimed batch at the terminal
  // callback boundary. The summary is independent of retained step history.
  BatchObservation batch;
  batch.sequence_count = 2;
  collector->record_batch_participation(
      batch, 1, /*any_prefill_sequence=*/true);
  collector->record_batch_participation(
      batch, 1, /*any_prefill_sequence=*/false);
  collector->record_batch_completion(4'000'000, /*reclaimed=*/1, /*missed=*/0);

  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   InstanceRole::DEFAULT,
                                   /*enable_service_routing=*/false,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  std::optional<proto::EngineRequestTrace> received;
  request->state().output_func = [&received](const RequestOutput& output) {
    received = output.engine_trace;
    return true;
  };
  processor.process_completed_request(request);
  processor.wait_completion();

  ASSERT_TRUE(received.has_value());
  const auto& timing = received->timing_summary();
  EXPECT_EQ(timing.ttft_ms(), 30.0);
  EXPECT_EQ(timing.tpot_ms(), 20.0);
  EXPECT_EQ(timing.ingress_queue_ms(), 10.0);
  EXPECT_TRUE(timing.has_total_ms());
  EXPECT_GE(timing.total_ms(), 0.0);
  EXPECT_FALSE(timing.has_decode_queue_ms());
  const auto& summary = received->mix().batch_summary();
  EXPECT_EQ(summary.steps(), 2u);
  EXPECT_EQ(summary.completions(), 1u);
  EXPECT_EQ(summary.scheduled_tokens(), 2u);
  EXPECT_EQ(summary.committed_output_tokens(), 2u);
  EXPECT_EQ(summary.elapsed_sum_ms(), 4.0);
  EXPECT_TRUE(summary.has_missed_results());
  EXPECT_EQ(summary.missed_results(), 0u);
}

TEST(RequestPhaseOutputTest,
     DecodeLocalCountExcludesInheritedPrefixAndPendingToken) {
  auto request = make_request(5, false, true, "", returned_trace_context());
  auto& original = *request->sequences().front();
  original.append_token(Token(-1));
  original.update_last_step_token(Token(65));
  original.mark_imported_output_tokens();
  Sequence fork(original, 1);
  fork.append_token(Token(-1));
  EXPECT_EQ(fork.num_locally_committed_output_tokens(), 0u);
  fork.update_last_step_token(Token(66));
  EXPECT_EQ(fork.num_locally_committed_output_tokens(), 1u);
  EXPECT_EQ(original.num_locally_committed_output_tokens(), 0u);
}

TEST(RequestPhaseOutputTest,
     VisitReportsEffectiveSchedulingAndDecodeAdmission) {
  for (bool overlap : {false, true}) {
    auto request =
        make_request(2, false, overlap, "", returned_trace_context());
    const std::string expected_mode = overlap ? "overlap" : "sequential";
    const auto mix = request->snapshot_engine_trace(InstanceRole::DEFAULT);
    ASSERT_TRUE(mix.has_value());
    EXPECT_EQ(mix->mix().scheduling_mode(), expected_mode);
    EXPECT_FALSE(mix->mix().has_admission_cached_tokens());

    const auto prefill = request->snapshot_engine_trace(InstanceRole::PREFILL);
    ASSERT_TRUE(prefill.has_value());
    EXPECT_FALSE(prefill->prefill().has_scheduling_mode());
    EXPECT_FALSE(prefill->prefill().has_admission_cached_tokens());

    const auto unsampled = request->snapshot_engine_trace(InstanceRole::DECODE);
    ASSERT_TRUE(unsampled.has_value());
    EXPECT_FALSE(unsampled->decode().has_admission_cached_tokens());
    for (int32_t hits : {0, 1}) {
      request->record_pd_prefix_cache_tokens(0, hits);
      const auto trace = request->snapshot_engine_trace(InstanceRole::DECODE);
      ASSERT_TRUE(trace.has_value());
      EXPECT_EQ(trace->decode().scheduling_mode(), expected_mode);
      ASSERT_TRUE(trace->decode().has_admission_cached_tokens());
      EXPECT_EQ(trace->decode().admission_cached_tokens(), hits);
    }
  }
}

TEST(RequestPhaseOutputTest, SpeculativeSummaryUsesModeAndAllOutputRows) {
  const auto collector = returned_trace_context();
  auto request = make_request(2, false, false, "", collector);
  BatchObservation batch;
  collector->record_batch_participation(batch, 1, false);
  for (InstanceRole role : {InstanceRole::DEFAULT, InstanceRole::DECODE}) {
    const auto trace = request->snapshot_engine_trace(role);
    ASSERT_TRUE(trace.has_value());
    const auto& summary = role == InstanceRole::DECODE
                              ? trace->decode().batch_summary()
                              : trace->mix().batch_summary();
    EXPECT_FALSE(summary.has_draft_accepted());
    EXPECT_FALSE(summary.has_draft_proposed());
  }
  const auto empty = request->snapshot_engine_trace(InstanceRole::DECODE, true);
  ASSERT_TRUE(empty.has_value());
  const auto& zero = empty->decode().batch_summary();
  EXPECT_TRUE(zero.has_draft_accepted());
  EXPECT_TRUE(zero.has_draft_proposed());
  EXPECT_EQ(zero.draft_accepted(), 0);
  EXPECT_EQ(zero.draft_proposed(), 0);
  auto& seq = *request->sequences().front();
  seq.record_speculative_token_stats(1, {0, 3});
  seq.record_speculative_token_stats(2, {2, 3});
  const auto decode =
      request->snapshot_engine_trace(InstanceRole::DECODE, true);
  ASSERT_TRUE(decode.has_value());
  EXPECT_EQ(decode->decode().batch_summary().draft_accepted(), 2);
  EXPECT_EQ(decode->decode().batch_summary().draft_proposed(), 6);
  const auto prefill =
      request->snapshot_engine_trace(InstanceRole::PREFILL, true);
  ASSERT_TRUE(prefill.has_value());
  EXPECT_FALSE(prefill->prefill().batch_summary().has_draft_accepted());
  EXPECT_FALSE(prefill->prefill().batch_summary().has_draft_proposed());
}

TEST(RequestPhaseOutputTest, PushTraceOmitsKvReadyInterval) {
  auto decode = make_request(2, false, false, "", returned_trace_context());
  decode->state().decode_handoff.emplace(RequestState::DecodeHandoffObservation{
      at_ms(100), at_ms(102), "first-generation", "PUSH", at_ms(100)});
  const auto trace = decode->snapshot_engine_trace(InstanceRole::DECODE);
  ASSERT_TRUE(trace.has_value());
  ASSERT_TRUE(trace->has_decode_handoff());
  const auto& handoff = trace->decode_handoff();
  EXPECT_EQ(handoff.transfer_mode(), "PUSH");
  EXPECT_EQ(handoff.receive_to_enqueue_start_ms(), 2.0);
  EXPECT_FALSE(handoff.has_receive_to_kv_ready_ms());
  EXPECT_FALSE(handoff.has_receive_to_pull_start_ms());
  EXPECT_FALSE(handoff.has_pull_call_ms());
}

TEST(RequestPhaseOutputTest, CompactRequestCountTracksBatchMembership) {
  auto request = make_request(2, false, false, "", returned_trace_context());
  auto& sequence = *request->sequences().front();
  sequence.record_step(
      {.batch_id = 1,
       .batch_footprint = SequenceStepBatchFootprint{5, 5, 5, 0, 5, 0, 5}});
  sequence.record_step(
      {.batch_id = 2,
       .batch_footprint = SequenceStepBatchFootprint{4, 4, 1, 0, 4, 0, 4}});
  sequence.record_step({.batch_id = 3});

  const auto trace = request->snapshot_engine_trace(InstanceRole::DEFAULT);
  ASSERT_TRUE(trace.has_value());
  ASSERT_EQ(trace->mix().sequences_size(), 1);
  const auto& steps = trace->mix().sequences(0).steps();
  ASSERT_EQ(steps.size(), 3);
  EXPECT_EQ(steps[0].sequence_count(), 5);
  EXPECT_FALSE(steps[0].has_request_count());
  EXPECT_EQ(steps[1].sequence_count(), 4);
  ASSERT_TRUE(steps[1].has_request_count());
  EXPECT_EQ(steps[1].request_count(), 1);
  EXPECT_FALSE(steps[2].has_sequence_count());
  EXPECT_FALSE(steps[2].has_request_count());
}

TEST(RequestPhaseOutputTest, ClientTraceKeepsPdTimingBoundaries) {
  auto prefill = make_request(2, false, false, "", returned_trace_context());
  prefill->state().timing->mark_pd_local();
  // Overflow the Prefill budget. The P/D wire must carry the truncation,
  // explicit zero, divergent KV and reclaim outcomes with the original TTFT.
  constexpr uint64_t kDispatchedSteps = SequenceStepHistory::kMaxRecords + 3;
  auto& history = *prefill->sequences().front();
  for (uint64_t batch_id = 1; batch_id <= kDispatchedSteps; ++batch_id) {
    SequenceStepRecord step;
    step.batch_id = batch_id;
    step.tokens = 1;
    step.device_kv_tokens = 2;
    step.scheduler_kv_tokens = 2;
    step.prefill = true;
    step.scheduled_at_ns = static_cast<int64_t>(batch_id) * 1'000'000;
    step.batch_footprint = SequenceStepBatchFootprint{9, 2, 2, 1, 1, 8, 1};
    if (batch_id == kDispatchedSteps - 2) {
      step.tokens = 0;
      step.scheduler_kv_tokens = 5;
    }
    history.record_step(step);
  }
  history.record_step_reclaim(kDispatchedSteps - 1, true, 4'500'000);
  history.record_step_reclaim(kDispatchedSteps - 2, false, 0);
  history.record_step_reclaim(1, true);
  commit_token(*prefill, /*token=*/65, /*milliseconds=*/30);
  const auto upstream = prefill->snapshot_engine_trace(InstanceRole::PREFILL);
  ASSERT_TRUE(upstream.has_value());
  EXPECT_EQ(upstream->prefill().timing().ttft_ms(), 30.0);
  EXPECT_FALSE(upstream->has_timing_summary());

  auto decode = make_request(2, false, false, "", returned_trace_context());
  auto& clock = *decode->state().timing;
  clock.restore_pd(prefill->state().timing->snapshot());
  decode->import_prefill_engine_trace(&*upstream);
  decode->state().pd_reservation_id = "reservation-2";
  decode->state().decode_handoff.emplace(
      RequestState::DecodeHandoffObservation{at_ms(98),
                                             at_ms(110),
                                             "first-generation-2",
                                             "PULL",
                                             at_ms(107),
                                             at_ms(103)});
  auto& decode_sequence = *decode->sequences().front();
  decode_sequence.record_step(
      {.batch_id = 17,
       .batch_footprint = SequenceStepBatchFootprint{2, 2, 2, 0, 2, 0, 2},
       .receive_to_first_dispatch_ns = 30'000'000});
  decode_sequence.record_step(
      {.batch_id = 18,
       .prefill = true,
       .batch_footprint = SequenceStepBatchFootprint{9, 2, 2, 1, 1, 8, 1}});
  decode_sequence.record_step(
      {.batch_id = 19,
       .prefill = true,
       .batch_footprint = SequenceStepBatchFootprint{8, 1, 1, 1, 0, 8, 0}});
  commit_token(*decode, /*token=*/65, /*milliseconds=*/100);
  decode_sequence.mark_imported_output_tokens();
  clock.record_pd_decode_start(1, at_ms(100));
  const auto imported = decode->snapshot_engine_trace(InstanceRole::DECODE);
  ASSERT_TRUE(imported.has_value());
  ASSERT_TRUE(imported->decode().batch_summary().has_committed_output_tokens());
  EXPECT_TRUE(imported->decode().batch_summary().has_scheduled_tokens());
  EXPECT_EQ(imported->decode().batch_summary().scheduled_tokens(), 0u);
  EXPECT_EQ(imported->decode().batch_summary().committed_output_tokens(), 0u);
  EXPECT_FALSE(
      imported->decode().timing().has_receive_to_first_decode_token_ms());
  clock.record_queued(at_ms(110));
  decode->mark_first_scheduled(at_ms(130));
  commit_token(*decode, /*token=*/66, /*milliseconds=*/180);
  ASSERT_TRUE(decode->finished());
  decode->update_timing_after_execution(/*generation_terminal=*/true);

  const auto returned = decode->snapshot_engine_trace(InstanceRole::DECODE);
  ASSERT_TRUE(returned.has_value());
  ASSERT_TRUE(returned->has_prefill());
  EXPECT_EQ(returned->prefill().batch_summary().committed_output_tokens(), 1u);
  EXPECT_EQ(returned->decode().batch_summary().committed_output_tokens(), 1u);
  ASSERT_EQ(returned->prefill().sequences_size(), 1);
  EXPECT_EQ(returned->prefill().batch_producer_id(),
            upstream->prefill().batch_producer_id());
  ASSERT_NE(batch_log_producer_id(), 0u);
  EXPECT_EQ(returned->decode().batch_producer_id(),
            std::to_string(batch_log_producer_id()));
  ASSERT_TRUE(returned->has_decode_handoff());
  EXPECT_EQ(returned->decode_handoff().rpc_attempt_id(), "first-generation-2");
  EXPECT_EQ(returned->decode_handoff().reservation_id(), "reservation-2");
  EXPECT_EQ(returned->decode_handoff().transfer_mode(), "PULL");
  EXPECT_EQ(returned->decode_handoff().receive_to_kv_ready_ms(), 9.0);
  EXPECT_EQ(returned->decode_handoff().receive_to_pull_start_ms(), 5.0);
  EXPECT_EQ(returned->decode_handoff().pull_call_ms(), 4.0);
  EXPECT_EQ(returned->decode_handoff().receive_to_enqueue_start_ms(), 12.0);
  ASSERT_EQ(returned->decode().sequences_size(), 1);
  ASSERT_EQ(returned->decode().sequences(0).steps_size(), 3);
  EXPECT_EQ(returned->mode(), "pd-disagg");
  EXPECT_FALSE(returned->has_mix());
  const auto& decode_steps = returned->decode().sequences(0).steps();
  EXPECT_TRUE(decode_steps[0].stage().empty());
  EXPECT_FALSE(decode_steps[0].has_decode_tokens());
  EXPECT_EQ(decode_steps[0].total_tokens(), 2);
  EXPECT_EQ(decode_steps[1].stage(), "mixed");
  EXPECT_TRUE(decode_steps[1].prefill());
  EXPECT_EQ(decode_steps[1].prefill_tokens(), 8);
  EXPECT_EQ(decode_steps[1].decode_tokens(), 1);
  EXPECT_EQ(decode_steps[2].stage(), "prefill");
  EXPECT_TRUE(decode_steps[2].has_decode_tokens());
  EXPECT_EQ(decode_steps[2].decode_tokens(), 0);
  EXPECT_EQ(
      returned->decode().sequences(0).steps(0).receive_to_first_dispatch_ms(),
      30.0);
  const auto& prefill_sequence = returned->prefill().sequences(0);
  EXPECT_EQ(prefill_sequence.step_format(), "compact_v1");
  EXPECT_EQ(prefill_sequence.step_defaults().tokens(), 1);
  EXPECT_EQ(prefill_sequence.step_defaults().result(),
            proto::EngineSequenceTraceStep::PROCESSED);
  EXPECT_EQ(prefill_sequence.dropped_steps(),
            kDispatchedSteps - SequenceStepHistory::kMaxRecords);
  EXPECT_EQ(prefill_sequence.dropped_prefill_steps(),
            prefill_sequence.dropped_steps());
  EXPECT_EQ(prefill_sequence.dropped_exception_steps(), 0u);
  const int32_t step_count = prefill_sequence.steps_size();
  ASSERT_EQ(step_count, 128);
  EXPECT_EQ(prefill_sequence.steps(0).batch_id(),
            prefill_sequence.dropped_steps() + 1);
  EXPECT_EQ(prefill_sequence.steps(0).dispatch_offset_ms(), 3.0);
  const auto& missed = prefill_sequence.steps(step_count - 3);
  EXPECT_EQ(missed.batch_id(), kDispatchedSteps - 2);
  EXPECT_EQ(missed.result(), proto::EngineSequenceTraceStep::MISSED);
  EXPECT_TRUE(missed.has_tokens());
  EXPECT_EQ(missed.tokens(), 0);
  EXPECT_FALSE(missed.has_prefill());
  EXPECT_EQ(missed.device_kv_tokens(), 2);
  EXPECT_EQ(missed.scheduler_kv_tokens(), 5);
  EXPECT_EQ(missed.total_tokens(), 9);
  EXPECT_TRUE(missed.stage().empty());
  EXPECT_FALSE(missed.has_decode_sequences());
  EXPECT_FALSE(missed.has_request_count());
  EXPECT_EQ(missed.prefill_tokens(), 8);
  EXPECT_FALSE(missed.has_decode_tokens());
  EXPECT_EQ(missed.prefill_sequences(), 1);
  EXPECT_EQ(missed.sequence_count(), 2);
  EXPECT_TRUE(missed.has_elapsed_ms());
  EXPECT_EQ(missed.elapsed_ms(), 0.0);
  const auto& processed = prefill_sequence.steps(step_count - 2);
  EXPECT_EQ(processed.result(),
            proto::EngineSequenceTraceStep::RESULT_UNSPECIFIED);
  EXPECT_FALSE(processed.has_tokens());
  EXPECT_FALSE(processed.has_scheduler_kv_tokens());
  EXPECT_EQ(processed.elapsed_ms(), 4.5);
  const auto& pending = prefill_sequence.steps(step_count - 1);
  EXPECT_EQ(pending.batch_id(), kDispatchedSteps);
  EXPECT_EQ(pending.result(), proto::EngineSequenceTraceStep::PENDING);
  EXPECT_EQ(pending.dispatch_offset_ms(), 130.0);
  EXPECT_EQ(pending.total_tokens(), 9);
  EXPECT_EQ(pending.sequence_count(), 2);
  EXPECT_FALSE(pending.has_elapsed_ms());
  EXPECT_EQ(returned->prefill().timing().ttft_ms(), 30.0);
  EXPECT_EQ(returned->timing_summary().ttft_ms(), 30.0);
  EXPECT_EQ(returned->timing_summary().ingress_queue_ms(), 10.0);
  EXPECT_EQ(returned->decode().timing().queue_ms(), 20.0);
  EXPECT_EQ(returned->timing_summary().decode_queue_ms(), 20.0);
  EXPECT_EQ(returned->decode().timing().receive_to_first_decode_token_ms(),
            82.0);
  EXPECT_EQ(returned->timing_summary().tpot_ms(), 80.0);
}

TEST(RequestPhaseOutputTest, PropagatesEngineUsagePublishDecision) {
  PhaseTokenizer tokenizer;
  auto request = make_request(/*max_tokens=*/2, /*stream=*/true);
  request->sequences().front()->finish();

  request->state().publish_usage = true;
  RequestOutput published = request->generate_output(tokenizer);
  ASSERT_TRUE(published.publish_usage.has_value());
  EXPECT_TRUE(*published.publish_usage);

  request->state().publish_usage = false;
  RequestOutput omitted = request->generate_output(tokenizer);
  ASSERT_TRUE(omitted.publish_usage.has_value());
  EXPECT_FALSE(*omitted.publish_usage);

  request->state().publish_usage.reset();
  RequestOutput unknown = request->generate_output(tokenizer);
  EXPECT_FALSE(unknown.publish_usage.has_value());
}

void publish_concurrently(const std::shared_ptr<Request>& request,
                          bool terminal) {
  std::vector<std::thread> callbacks;
  callbacks.reserve(4);
  for (int32_t index = 0; index < 4; ++index) {
    callbacks.emplace_back([request, terminal] {
      if (terminal) {
        request->record_server_first_token(at_ms(40));
      }
      request->update_timing_after_execution(terminal);
    });
  }
  for (auto& callback : callbacks) {
    callback.join();
  }
}

TEST(RequestPhaseOutputTest,
     SingleTokenCompletionDistinguishesPrefillPhaseFromTerminal) {
  for (const bool service_routing : {false, true}) {
    for (const bool terminal : {false, true}) {
      SCOPED_TRACE(std::to_string(service_routing) + ":" +
                   std::to_string(terminal));
      PhaseTokenizer tokenizer;
      AsyncResponseProcessor processor(&tokenizer,
                                       InstanceRole::PREFILL,
                                       service_routing,
                                       /*disable_log_stats=*/true,
                                       [](std::shared_ptr<Request>) {});
      auto request = make_request(/*max_tokens=*/1);
      const double ok_before = COUNTER_VALUE(request_status_total_ok);
      const int64_t inflight_before =
          COUNTER_engine_inflight_requests.get_value();
      const int64_t output_samples_before =
          HISTOGRAM_num_generated_tokens_per_request.count();
      request->begin_inflight();
      request->begin_inflight();
      request->record_token_admission();
      EXPECT_EQ(COUNTER_engine_inflight_requests.get_value(),
                inflight_before + 1);
      commit_token(*request, /*token=*/65, /*milliseconds=*/30);
      ASSERT_TRUE(request->finished());
      std::vector<RequestOutput> received;
      request->state().output_func = [&received](const RequestOutput& output) {
        output.log_request_status();
        received.emplace_back(output);
        return true;
      };
      if (terminal) {
        // Non-PD callers use the default terminal completion, even when the
        // processor's role is PREFILL and no Decode instance exists.
        processor.process_completed_request(request);
      } else {
        processor.process_completed_request(request, /*terminal=*/false);
      }
      processor.wait_completion();
      ASSERT_EQ(received.size(), 1u);
      EXPECT_EQ(received.front().finished_on_prefill_instance, !terminal);
      EXPECT_EQ(received.front().finished, terminal);
      EXPECT_EQ(request->has_terminal_outcome(), terminal);
      EXPECT_EQ(COUNTER_VALUE(request_status_total_ok),
                ok_before + (terminal ? 1 : 0));
      EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(),
                output_samples_before + (terminal ? 1 : 0));
      EXPECT_EQ(COUNTER_engine_inflight_requests.get_value(),
                inflight_before + (terminal ? 0 : 1));
      if (terminal) {
        processor.process_completed_request(request);
        processor.wait_completion();
      }
      EXPECT_EQ(COUNTER_VALUE(request_status_total_ok),
                ok_before + (terminal ? 1 : 0));
      request->end_inflight();
      request->end_inflight();
      EXPECT_EQ(COUNTER_engine_inflight_requests.get_value(), inflight_before);
      ASSERT_EQ(received.front().outputs.size(), 1u);
      EXPECT_EQ(received.front().outputs.front().text, "A");
    }
  }
}

TEST(RequestPhaseOutputTest, TerminalCompletionDoesNotOvertakeBatchedStream) {
  const int64_t samples_before =
      HISTOGRAM_num_generated_tokens_per_request.count();
  PhaseTokenizer tokenizer;
  std::promise<void> stream_started;
  std::future<void> started = stream_started.get_future();
  std::promise<void> release_stream;
  std::future<void> release = release_stream.get_future();
  std::promise<void> terminal_delivered;
  std::future<void> terminal = terminal_delivered.get_future();
  std::atomic<bool> stream_delivered{false};
  AsyncResponseProcessor processor(&tokenizer,
                                   InstanceRole::PREFILL,
                                   /*enable_service_routing=*/true,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/1,
                              /*stream=*/true,
                              /*overlap=*/false,
                              "service-phase-output");
  request->record_token_admission();
  commit_token(*request, /*token=*/65, /*milliseconds=*/30);
  request->state().outputs_func =
      [&](const std::vector<RequestOutput>& outputs) {
        EXPECT_EQ(outputs.size(), 1u);
        EXPECT_EQ(outputs.front().outputs.front().text, "A");
        stream_started.set_value();
        EXPECT_EQ(release.wait_for(std::chrono::seconds(5)),
                  std::future_status::ready);
        stream_delivered.store(true);
        return std::vector<bool>{true};
      };
  request->state().output_func = [&](const RequestOutput& output) {
    EXPECT_TRUE(stream_delivered.load());
    EXPECT_TRUE(output.finished);
    terminal_delivered.set_value();
    return true;
  };
  std::vector<std::shared_ptr<Request>> requests{request};
  processor.process_stream_requests(requests);
  ASSERT_EQ(started.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  // While the RPC worker is blocked by the first stream, queue another
  // stream and evict it. Its pending output must never reach the callback.
  auto evicted = make_request(/*max_tokens=*/2,
                              /*stream=*/true,
                              /*overlap=*/false,
                              "evicted");
  commit_token(*evicted, /*token=*/66, /*milliseconds=*/30);
  evicted->state().outputs_func =
      [](const std::vector<RequestOutput>& outputs) {
        ADD_FAILURE() << "Preempted Decode output reached the RPC callback";
        return std::vector<bool>(outputs.size(), true);
      };
  requests = {evicted};
  processor.process_stream_requests(requests);
  EXPECT_TRUE(evicted->mark_pd_decode_preempted());
  EXPECT_TRUE(evicted->sequences().front()->error_status().has_value());
  processor.process_completed_request(request);
  EXPECT_EQ(terminal.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  release_stream.set_value();
  processor.wait_completion();
  EXPECT_EQ(terminal.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(request->confirmed_output_tokens(), 1u);
  EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(),
            samples_before + 1);
}

TEST(RequestPhaseOutputTest, StreamOutputCarriesCoreTimeToApiParser) {
  PerRequestMetricsConfigGuard metrics_config;
  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/false,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/2, /*stream=*/true);
  RequestOutput observed;
  request->state().output_func = [&](const RequestOutput& output) {
    observed = output;
    return true;
  };
  commit_token(*request, /*token=*/65, /*milliseconds=*/30);

  processor.process_stream_request(request);
  processor.wait_completion();

  const auto snapshot = request->state().timing->snapshot();
  EXPECT_FALSE(snapshot.first_content_time.has_value());
  EXPECT_FALSE(snapshot.first_content_time_ms.valid);
  ASSERT_EQ(observed.outputs.size(), 1u);
  EXPECT_EQ(observed.outputs.front().core_output_time, at_ms(30));
}

TEST(RequestPhaseOutputTest,
     StreamOutputSkipsUnusedCoreTimeWhenMetricsAreDisabled) {
  PerRequestMetricsConfigGuard metrics_config(/*enabled=*/false);
  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/false,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/2, /*stream=*/true);
  RequestOutput observed;
  request->state().output_func = [&](const RequestOutput& output) {
    observed = output;
    return true;
  };
  commit_token(*request, /*token=*/65, /*milliseconds=*/30);

  processor.process_stream_request(request);
  processor.wait_completion();

  ASSERT_EQ(observed.outputs.size(), 1u);
  EXPECT_FALSE(observed.outputs.front().core_output_time.has_value());
}

TEST(RequestPhaseOutputTest, PdStreamOutputCarriesDecodeCandidateForService) {
  PerRequestMetricsConfigGuard metrics_config;
  PhaseTokenizer tokenizer;
  auto request = make_request(/*max_tokens=*/2,
                              /*stream=*/true,
                              /*overlap=*/false,
                              "pd-first-content");
  request->state().timing->restore_pd(RequestTimingSnapshot{});
  request->state().timing->record_queued(at_ms(100));
  commit_token(*request, /*token=*/65, /*milliseconds=*/150);

  const RequestOutput output = request->generate_output(tokenizer);

  ASSERT_TRUE(output.first_content_candidate_ms.has_value());
  EXPECT_DOUBLE_EQ(*output.first_content_candidate_ms, 50.0);
}

TEST(RequestPhaseOutputTest,
     PdStreamingCallbackCarriesDecodeCandidateBeforeWireEncoding) {
  PerRequestMetricsConfigGuard metrics_config;
  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/false,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/2,
                              /*stream=*/true,
                              /*overlap=*/false,
                              "pd-stream-first-content");
  request->state().timing->restore_pd(RequestTimingSnapshot{});
  request->state().timing->record_queued(at_ms(100));
  RequestOutput observed;
  request->state().output_func = [&](const RequestOutput& output) {
    observed = output;
    return true;
  };
  commit_token(*request, /*token=*/65, /*milliseconds=*/150);

  processor.process_stream_request(request);
  processor.wait_completion();

  ASSERT_TRUE(observed.first_content_candidate_ms.has_value());
  EXPECT_DOUBLE_EQ(*observed.first_content_candidate_ms, 50.0);
}

TEST(RequestPhaseOutputTest, EmptyStreamDeltaDoesNotRecordFirstContentToken) {
  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/false,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/2, /*stream=*/true);

  processor.process_stream_request(request);
  processor.wait_completion();

  const auto snapshot = request->state().timing->snapshot();
  EXPECT_FALSE(snapshot.first_content_time.has_value());
  EXPECT_FALSE(snapshot.first_content_time_ms.valid);
}

TEST(RequestPhaseOutputTest, BatchedStreamOutputCarriesCoreTimeToApiParser) {
  PerRequestMetricsConfigGuard metrics_config;
  PhaseTokenizer tokenizer;
  AsyncResponseProcessor processor(&tokenizer,
                                   std::nullopt,
                                   /*enable_service_routing=*/true,
                                   /*disable_log_stats=*/true,
                                   [](std::shared_ptr<Request>) {});
  auto request = make_request(/*max_tokens=*/2,
                              /*stream=*/true,
                              /*overlap=*/false,
                              "service-first-content");
  request->state().outputs_func =
      [](const std::vector<RequestOutput>& outputs) {
        EXPECT_EQ(outputs.size(), 1u);
        EXPECT_EQ(outputs.front().outputs.size(), 1u);
        EXPECT_EQ(outputs.front().outputs.front().text, "A");
        EXPECT_EQ(outputs.front().outputs.front().core_output_time, at_ms(30));
        return std::vector<bool>{true};
      };
  commit_token(*request, /*token=*/65, /*milliseconds=*/30);

  std::vector<std::shared_ptr<Request>> requests{request};
  processor.process_stream_requests(requests);
  processor.wait_completion();

  const auto snapshot = request->state().timing->snapshot();
  EXPECT_FALSE(snapshot.first_content_time.has_value());
  EXPECT_FALSE(snapshot.first_content_time_ms.valid);
}

TEST(RequestPhaseOutputTest, ConcurrentOfflineTerminalLengthPublishesOnce) {
  for (const bool stream : {false, true}) {
    SCOPED_TRACE(std::string("stream:") + std::to_string(stream));
    auto request = make_request(/*max_tokens=*/2, stream, /*overlap=*/true);
    request->state().scheduler_param.offline = true;
    request->record_token_admission();
    commit_token(*request, /*token=*/65, /*milliseconds=*/30);
    commit_token(*request, /*token=*/66, /*milliseconds=*/50);
    request->sequences().front()->append_token(Token(-1));
    ASSERT_TRUE(request->finished());
    ASSERT_FALSE(request->confirmed_output_tokens().has_value());
    ASSERT_EQ(request->claim_terminal_outcome(std::nullopt),
              RequestTerminalOutcome::SUCCESS);

    RequestOutput output;
    output.finished = true;
    if (!stream) {
      output.outputs.resize(1);
      output.outputs.front().generated_token_count = 2;
    }
    // Streaming completion may carry neither deltas nor usage.
    ASSERT_FALSE(output.usage.has_value());
    const int64_t samples = HISTOGRAM_num_generated_tokens_per_request.count();
    const double output_tokens = COUNTER_VALUE(request_output_tokens_total);
    std::promise<void> release;
    std::shared_future<void> ready = release.get_future().share();
    std::vector<std::thread> callbacks;
    callbacks.reserve(8);
    for (int32_t index = 0; index < 8; ++index) {
      callbacks.emplace_back([&request, &output, ready] {
        ready.wait();
        request->record_token_output(output, /*submitted=*/true);
      });
    }
    release.set_value();
    for (auto& callback : callbacks) {
      callback.join();
    }
    EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(), samples + 1);
    EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total), output_tokens);
  }
}

TEST(RequestPhaseOutputTest, LocalMetricsPrecedeResponseAndPublishOnce) {
  for (const bool stream : {false, true}) {
    SCOPED_TRACE(std::string("offline:") + std::to_string(stream));
    PhaseTokenizer tokenizer;
    AsyncResponseProcessor processor(&tokenizer,
                                     std::nullopt,
                                     /*enable_service_routing=*/false,
                                     /*disable_log_stats=*/true,
                                     [](std::shared_ptr<Request>) {});
    auto request = make_request(/*max_tokens=*/2, stream, /*overlap=*/true);
    request->state().scheduler_param.offline = true;
    const int64_t input_samples =
        HISTOGRAM_num_prompt_tokens_per_request.count();
    const int64_t output_samples =
        HISTOGRAM_num_generated_tokens_per_request.count();
    const double input_tokens = COUNTER_VALUE(request_input_tokens_total);
    const double output_tokens = COUNTER_VALUE(request_output_tokens_total);
    const double ok_count = COUNTER_VALUE(request_status_total_ok);
    const int64_t inflight = COUNTER_engine_inflight_requests.get_value();
    request->begin_inflight();
    request->record_token_admission();
    request->reset();
    request->record_token_admission();
    request->sequences().front()->kv_state().set_kv_cache_tokens_num(
        request->state().prompt_tokens.size());
    EXPECT_EQ(HISTOGRAM_num_prompt_tokens_per_request.count(),
              input_samples + 1);
    EXPECT_FALSE(request->token_accounting_enabled());
    commit_token(*request, /*token=*/65, /*milliseconds=*/30);
    if (stream) {
      processor.process_stream_request(request);
      processor.wait_completion();
      EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(),
                output_samples);
    }
    commit_token(*request, /*token=*/66, /*milliseconds=*/50);
    request->sequences().front()->append_token(Token(-1));
    ASSERT_TRUE(request->finished());
    processor.process_completed_request(request);
    processor.wait_completion();
    processor.process_completed_request(request);
    processor.wait_completion();
    EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(),
              output_samples + 1);
    EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total), input_tokens);
    EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total), output_tokens);
    EXPECT_EQ(COUNTER_VALUE(request_status_total_ok), ok_count);
    EXPECT_EQ(COUNTER_engine_inflight_requests.get_value(), inflight);
  }
  for (const bool stream : {false, true}) {
    for (const int32_t tokens : {1, 2}) {
      SCOPED_TRACE(std::to_string(tokens) + ":" + std::to_string(stream));
      PhaseTokenizer tokenizer;
      AsyncResponseProcessor processor(&tokenizer,
                                       std::nullopt,
                                       /*enable_service_routing=*/false,
                                       /*disable_log_stats=*/stream,
                                       [](std::shared_ptr<Request>) {});
      auto request = make_request(tokens, stream, /*overlap=*/true);
      std::atomic<int32_t> responses{0};
      request->state().output_func = [&responses](const RequestOutput&) {
        ++responses;
        return true;
      };
      const auto before = local_counts();
      auto& decode_skipped = skipped_count("decode", "single_token");
      auto& tpot_skipped = skipped_count("tpot", "single_token");
      const int64_t decode_before = decode_skipped.get_value();
      const int64_t tpot_before = tpot_skipped.get_value();
      commit_token(*request, /*token=*/65, /*milliseconds=*/30);
      request->record_server_first_token(at_ms(40));
      expect_delta(before, local_counts(), {1, 0, 0, 0, 0});
      if (tokens == 2) {
        commit_token(*request, /*token=*/66, /*milliseconds=*/50);
      }
      request->sequences().front()->append_token(Token(-1));
      publish_concurrently(request, /*terminal=*/true);
      const auto completed = local_counts();
      expect_delta(before, completed, {1, 1, 1, tokens - 1, tokens - 1});
      EXPECT_EQ(decode_skipped.get_value(), decode_before + (tokens == 1));
      EXPECT_EQ(tpot_skipped.get_value(), tpot_before + (tokens == 1));
      EXPECT_EQ(request_tpot_sample(request->state().timing->snapshot(), tokens)
                    .milliseconds,
                tokens == 1 ? 0.0 : 20.0);
      EXPECT_EQ(responses.load(), 0);
      processor.process_completed_request(request);
      processor.process_completed_request(request);
      processor.wait_completion();
      EXPECT_EQ(responses.load(), 1);
      EXPECT_EQ(local_counts(), completed);
      EXPECT_EQ(decode_skipped.get_value(), decode_before + (tokens == 1));
      EXPECT_EQ(tpot_skipped.get_value(), tpot_before + (tokens == 1));
    }
  }
  for (const bool stream : {false, true}) {
    auto first = make_request(/*max_tokens=*/2, stream);
    auto second = make_request(/*max_tokens=*/2, stream);
    Batch first_batch(first->sequences().front().get());
    Batch second_batch(second->sequences().front().get());
    const auto observer = [first, second] {
      const RequestTiming::TimePoint now = RequestTiming::Clock::now();
      first->record_server_first_token(now);
      second->record_server_first_token(now);
    };
    first_batch.set_output_observer(observer);
    second_batch.set_output_observer(observer);
    // Pending tokens in another batch must not advance that request's TTFT.
    first->sequences().front()->append_token(Token(65));
    second->sequences().front()->append_token(Token(65));
    first_batch.record_core_output(at_ms(30));
    EXPECT_TRUE(first->state().timing->has_observed_token());
    EXPECT_FALSE(second->state().timing->has_observed_token());
    second_batch.record_core_output(at_ms(50));
    EXPECT_TRUE(second->state().timing->has_observed_token());
  }
}

TEST(RequestPhaseOutputTest, PdStagesPublishOnCorrectRoleOnce) {
  const auto local_before = local_counts();
  auto prefill = make_request();
  prefill->state().timing->mark_pd_local();
  commit_token(*prefill, /*token=*/65, /*milliseconds=*/30);
  const auto before_prefill = pd_counts();
  publish_concurrently(prefill, /*terminal=*/false);
  expect_delta(before_prefill, pd_counts(), {1, 1, 0, 0, 0});
  EXPECT_FALSE(prefill->state().timing->snapshot().terminal);

  auto decode =
      make_request(/*max_tokens=*/3, /*stream=*/true, /*overlap=*/true);
  auto& timing = *decode->state().timing;
  timing.restore_pd(prefill->state().timing->snapshot());
  decode->sequences().front()->append_token(Token(65));
  timing.record_pd_decode_start(/*num_generation_tokens=*/1, at_ms(10000));
  timing.record_queued(at_ms(10010));
  decode->mark_first_scheduled(at_ms(10030));
  commit_token(*decode, /*token=*/66, /*milliseconds=*/10050);
  commit_token(*decode, /*token=*/67, /*milliseconds=*/10100);
  decode->sequences().front()->append_token(Token(-1));
  const auto before_decode = pd_counts();
  publish_concurrently(decode, /*terminal=*/true);
  expect_delta(before_decode, pd_counts(), {0, 0, 1, 1, 1});
  const auto snapshot = timing.snapshot();
  EXPECT_EQ(snapshot.pd_queued_time.milliseconds, 20.0);
  EXPECT_EQ(snapshot.pd_decode_time.milliseconds, 100.0);
  EXPECT_EQ(request_pd_tpot_sample(
                snapshot,
                decode->sequences().front()->num_committed_generated_tokens())
                .milliseconds,
            50.0);
  EXPECT_FALSE(snapshot.decode_time.valid);
  const auto after = pd_counts();
  prefill->set_cancel();
  prefill->update_timing_after_execution(/*generation_terminal=*/false);
  decode->update_timing_after_execution(/*generation_terminal=*/true);
  EXPECT_EQ(pd_counts(), after);
  EXPECT_EQ(local_counts(), local_before);
}

TEST(RequestPhaseOutputTest, ExcludedOutputsDoNotPublish) {
  for (int32_t scenario = 0; scenario < 11; ++scenario) {
    SCOPED_TRACE(scenario);
    auto request = make_request();
    auto& timing = *request->state().timing;
    if (scenario < 4) {
      timing.restore_pd(RequestTimingSnapshot{});
      request->sequences().front()->append_token(Token(65));
      timing.record_pd_decode_start(/*num_generation_tokens=*/1, at_ms(100));
      timing.record_queued(at_ms(110));
      request->mark_first_scheduled(at_ms(120));
    }
    const auto before = local_counts();
    const auto pd_before = pd_counts();
    const char* phase = scenario < 4     ? "pd_decode"
                        : scenario == 10 ? "pd_prefill"
                                         : "decode";
    const char* reason = scenario == 0   ? "no_local_tokens"
                         : scenario == 2 ? "unknown_boundary"
                         : scenario == 3 ? "failed"
                         : scenario == 1 || scenario == 4 || scenario == 10
                             ? "cancelled"
                             : "unsupported_output";
    auto& skipped = skipped_count(phase, reason);
    const int64_t skipped_before = skipped.get_value();
    if (scenario != 0) {
      commit_token(*request, /*token=*/66, /*milliseconds=*/150);
    }
    switch (scenario) {
      case 1:
      case 4:
        request->set_cancel();
        break;
      case 2:
        timing.mark_generation_events_incomplete();
        break;
      case 3:
        request->sequences().front()->fail(
            Status(StatusCode::UNKNOWN, "failure"));
        break;
      case 5:
        request->state().best_of = 2;
        break;
      case 6:
        request->state().sampling_param.is_embeddings = true;
        break;
      case 7:
        request->state().is_graph_warmup = true;
        break;
      case 8:
        request->state().sample_slots.resize(1);
        break;
      case 9:
        request->state().n = 2;
        break;
      case 10:
        timing.mark_pd_local();
        request->set_cancel();
        break;
    }
    if (scenario == 1 || scenario == 4 || scenario == 10) {
      // Cancellation alone must publish, even if no later callback runs.
      EXPECT_EQ(skipped.get_value(), skipped_before + 1);
      request->set_cancel();
      request->record_timing_failure(Status(StatusCode::CANCELLED));
      EXPECT_EQ(skipped.get_value(), skipped_before + 1);
    }
    request->record_server_first_token(at_ms(160));
    request->sequences().front()->finish();
    if (scenario == 7) {
      const int64_t input_samples =
          HISTOGRAM_num_prompt_tokens_per_request.count();
      const int64_t output_samples =
          HISTOGRAM_num_generated_tokens_per_request.count();
      request->record_token_admission();
      PhaseTokenizer tokenizer;
      const RequestOutput output = request->generate_output(tokenizer);
      ASSERT_EQ(request->claim_terminal_outcome(output.status),
                RequestTerminalOutcome::SUCCESS);
      request->record_token_output(output, /*submitted=*/true);
      EXPECT_EQ(HISTOGRAM_num_prompt_tokens_per_request.count(), input_samples);
      EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(),
                output_samples);
    }
    request->update_timing_after_execution(/*generation_terminal=*/scenario !=
                                           10);
    EXPECT_EQ(local_counts(), before);
    EXPECT_EQ(pd_counts(), pd_before);
    EXPECT_EQ(skipped.get_value(), skipped_before + (scenario == 7 ? 0 : 1));
    publish_concurrently(request, /*terminal=*/scenario != 10);
    request->set_cancel();
    EXPECT_EQ(skipped.get_value(), skipped_before + (scenario == 7 ? 0 : 1));
    if (scenario == 1 || scenario == 4 || scenario == 10) {
      EXPECT_EQ(request->claim_terminal_outcome(std::nullopt),
                RequestTerminalOutcome::CANCELLED);
    } else if (scenario == 3) {
      EXPECT_EQ(request->claim_terminal_outcome(request->error_status()),
                RequestTerminalOutcome::FAILURE);
    }
  }
  // Rejected admission need not finish a Sequence to count a failed sample.
  auto rejected = make_request();
  auto& failed = skipped_count("queue", "failed");
  const int64_t before_failure = failed.get_value();
  rejected->record_timing_failure(Status(StatusCode::RESOURCE_EXHAUSTED));
  rejected->record_timing_failure(Status(StatusCode::RESOURCE_EXHAUSTED));
  EXPECT_EQ(failed.get_value(), before_failure + 1);
}

TEST(RequestPhaseOutputTest, RecorderRejectsIncompleteAndMalformedSamples) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  const std::array<RequestTimingSample, 9> samples{
      {{1.0, true, false, RequestTimingReason::COMPLETE},
       {1.0, true, true, RequestTimingReason::COMPLETE},
       {1.0, true, false, RequestTimingReason::INTERRUPTED},
       {1.0, true, false, RequestTimingReason::UNKNOWN_BOUNDARY},
       {std::nullopt, true, false, RequestTimingReason::COMPLETE},
       {nan, true, false, RequestTimingReason::COMPLETE},
       {infinity, true, false, RequestTimingReason::COMPLETE},
       {-1.0, true, false, RequestTimingReason::COMPLETE},
       {static_cast<double>(std::numeric_limits<int64_t>::max()),
        true,
        false,
        RequestTimingReason::COMPLETE}}};
  for (const auto& sample : samples) {
    RequestTimingSnapshot snapshot;
    snapshot.terminal = true;
    snapshot.server_ttft = snapshot.queued_time = snapshot.prefill_time =
        snapshot.decode_time = snapshot.pd_queued_time =
            snapshot.pd_decode_time = sample;
    snapshot.pd_decode_tokens_at_start = 1;
    const auto before = local_counts();
    const auto pd_before = pd_counts();
    const char* reason =
        sample.reason == RequestTimingReason::INTERRUPTED ? "interrupted"
        : sample.reason == RequestTimingReason::UNKNOWN_BOUNDARY
            ? "unknown_boundary"
            : "invalid_sample";
    auto& p_skipped = skipped_count("pd_prefill_queue", reason);
    auto& d_skipped = skipped_count("pd_decode_queue", reason);
    const int64_t p_before = p_skipped.get_value();
    const int64_t d_before = d_skipped.get_value();
    observe_request_ttft_metric(snapshot, /*single_output=*/true);
    observe_request_phase_metrics(
        snapshot, /*single_output=*/true, /*num_generation_tokens=*/2);
    snapshot.pd_local = true;
    // A complete queue must not bypass an invalid PD execution segment.
    snapshot.queued_time = snapshot.pd_queued_time = {
        1.0, true, false, RequestTimingReason::COMPLETE};
    observe_request_pd_prefill_metrics(snapshot, /*single_output=*/true);
    snapshot.pd_imported = true;
    observe_request_phase_metrics(
        snapshot, /*single_output=*/true, /*num_generation_tokens=*/1000000);
    const int64_t expected =
        static_cast<int64_t>(sample.valid && !sample.partial &&
                             sample.reason == RequestTimingReason::COMPLETE &&
                             sample.milliseconds == 1.0);
    const MetricCounts delta{expected, expected, expected, expected, expected};
    expect_delta(before, local_counts(), delta);
    expect_delta(pd_before, pd_counts(), delta);
    EXPECT_EQ(p_skipped.get_value(), p_before + 1 - expected);
    EXPECT_EQ(d_skipped.get_value(), d_before + 1 - expected);
  }
}

TEST(RequestPhaseOutputTest, MissingQueueDoesNotDiscardKnownLocalDecode) {
  RequestTimingSnapshot snapshot;
  snapshot.terminal = true;
  snapshot.decode_time = {20.0, true, false, RequestTimingReason::COMPLETE};
  const auto before = local_counts();
  auto& skipped = skipped_count("queue", "missing_start");
  const int64_t skipped_before = skipped.get_value();
  observe_request_phase_metrics(
      snapshot, /*single_output=*/true, /*num_generation_tokens=*/2);
  expect_delta(before, local_counts(), {0, 0, 0, 1, 1});
  EXPECT_EQ(skipped.get_value(), skipped_before + 1);
}

TEST(RequestPhaseOutputTest,
     HttpScrapesPreserveLatencyRecordersAndLegacyMetrics) {
  auto& failed = skipped_count("queue", "failed");
  // Default double formatting loses unit increments at million-scale counts.
  failed << 1000001;
  const int64_t expected_failed = failed.get_value();
  bvar::LatencyRecorder summary("rpc_server_t3_export_summary");
  summary << 10 << 20;
  bvar::MultiDimension<bvar::Status<double>> gauge("t3_export_labeled_gauge",
                                                   {"role"});
  gauge.get_stats({"prefill"})->set_value(1.0);
  gauge.get_stats({"decode"})->set_value(2.0);
  brpc::Server server;
  ASSERT_EQ(server.Start("127.0.0.1:0", /*options=*/nullptr), 0);
  brpc::ChannelOptions options;
  options.protocol = "http";
  brpc::Channel channel;
  ASSERT_EQ(channel.Init(server.listen_address(), &options), 0);
  const auto metrics = local_counts();
  const auto pd_metrics = pd_counts();
  const std::array<std::string, 5> phases{
      "ttft", "queue", "prefill", "decode", "tpot"};
  const std::array<std::string, 5> pd_phases{
      "queue", "prefill", "queue", "decode", "tpot"};
  for (int32_t scrape = 0; scrape < 3; ++scrape) {
    brpc::Controller controller;
    controller.http_request().uri() = "/brpc_metrics";
    channel.CallMethod(/*method=*/nullptr,
                       &controller,
                       /*request=*/nullptr,
                       /*response=*/nullptr,
                       /*done=*/nullptr);
    ASSERT_FALSE(controller.Failed()) << controller.ErrorText();
    ASSERT_EQ(controller.http_response().status_code(), 200);
    const std::string text = controller.response_attachment().to_string();
    const auto contains = [&text](const std::string& line) {
      EXPECT_NE(text.find(line), std::string::npos) << line;
    };
    contains(
        "xllm_request_phase_skipped_total{phase=\"queue\",reason=\"failed\"} " +
        std::to_string(expected_failed) + "\n");
    for (size_t index = 0; index < phases.size(); ++index) {
      const std::string local =
          "xllm_request_" + phases[index] + "_microseconds";
      const std::string pd =
          "xllm_pd_request_" + pd_phases[index] + "_microseconds";
      const std::string role = index < 2 ? "prefill" : "decode";
      for (const std::string& suffix : {"_latency", "_count"}) {
        contains("# TYPE " + local + suffix + " gauge\n");
        contains("# TYPE " + pd + suffix + " gauge\n");
      }
      contains("# TYPE " + local + "_latency_99 gauge\n");
      contains(pd + "_latency{role=\"" + role + "\",quantile=\"99\"} ");
      contains(local + "_count " + std::to_string(metrics[index]) + "\n");
      contains(pd + "_count{role=\"" + role + "\"} " +
               std::to_string(pd_metrics[index]) + "\n");
      EXPECT_EQ(text.find(local + "_bucket"), std::string::npos);
      EXPECT_EQ(text.find(pd + "_bucket"), std::string::npos);
    }
    contains("# TYPE rpc_server_t3_export_summary summary\n");
    contains("rpc_server_t3_export_summary_count 2\n");
    const std::string metadata = "# TYPE t3_export_labeled_gauge gauge\n";
    contains(metadata);
    EXPECT_EQ(text.find(metadata), text.rfind(metadata));
    contains("t3_export_labeled_gauge{role=\"decode\"} 2\n");
    contains("t3_export_labeled_gauge{role=\"prefill\"} 1\n");
    EXPECT_EQ(local_counts(), metrics);
    EXPECT_EQ(pd_counts(), pd_metrics);
  }
  server.Stop(/*timeout_ms=*/0);
  server.Join();
}

}  // namespace
}  // namespace xllm
