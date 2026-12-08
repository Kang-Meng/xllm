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

#include "core/framework/observability/batch_observation.h"
#include "core/framework/observability/request_observation_collector.h"

#include <brpc/controller.h>
#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "core/framework/request/request_timing.h"

namespace xllm {
namespace {

proto::RequestObservationContext make_wire_context() {
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.mutable_correlation()->set_request_uid("wire-request-uid");
  context.mutable_correlation()->set_trace_id("wire-trace-id");
  context.mutable_correlation()->set_global_request_id("wire-global-id");
  context.set_trace_level(3);
  return context;
}

TEST(RequestObservationCollectorTest, NativeWireContextIsPassedThroughVerbatim) {
  const proto::RequestObservationContext wire = make_wire_context();
  const auto collector = RequestObservationCollector::resolve(
      std::optional<proto::RequestObservationContext>(wire),
      /*controller=*/nullptr);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().correlation().request_uid(),
            "wire-request-uid");
  EXPECT_EQ(collector->context().correlation().trace_id(), "wire-trace-id");
  EXPECT_EQ(collector->context().correlation().global_request_id(),
            "wire-global-id");
  EXPECT_EQ(collector->context().trace_level(), 3);
}

TEST(RequestObservationCollectorTest,
     DirectHttpPathWithoutHeadersMintsCompleteIdentity) {
  brpc::Controller controller;
  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller);

  ASSERT_NE(collector, nullptr);
  const proto::RequestCorrelation& correlation =
      collector->context().correlation();
  EXPECT_FALSE(correlation.request_uid().empty());
  EXPECT_FALSE(correlation.trace_id().empty());
  EXPECT_FALSE(correlation.global_request_id().empty());
  EXPECT_EQ(correlation.trace_id_source(),
            proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
  EXPECT_EQ(correlation.global_request_id_source(),
            proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
}

TEST(RequestObservationCollectorTest, DirectHttpPathDerivesTraceIdFromTraceparent) {
  brpc::Controller controller;
  controller.http_request().SetHeader(
      "traceparent",
      "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01");

  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller);

  ASSERT_NE(collector, nullptr);
  const proto::RequestCorrelation& correlation =
      collector->context().correlation();
  EXPECT_EQ(correlation.trace_id(), "4bf92f3577b34da6a3ce929d0e0e4736");
  EXPECT_EQ(correlation.trace_id_source(),
            proto::CORRELATION_ID_SOURCE_UPSTREAM);
  ASSERT_TRUE(collector->context().has_trace());
  EXPECT_EQ(collector->context().trace().traceparent(),
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01");
  // Nothing else is inherited from upstream on the direct path.
  EXPECT_FALSE(correlation.request_uid().empty());
}

TEST(RequestObservationCollectorTest, AllZeroTraceparentTraceIdIsRejected) {
  brpc::Controller controller;
  controller.http_request().SetHeader(
      "traceparent",
      "00-00000000000000000000000000000000-00f067aa0ba902b7-01");

  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().correlation().trace_id_source(),
            proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
  EXPECT_NE(collector->context().correlation().trace_id(),
            "00000000000000000000000000000000");
}

TEST(RequestObservationCollectorTest, ClassifyBatchStageCoversAllBranches) {
  struct Case {
    int64_t prefill_sequences;
    int64_t decode_sequences;
    BatchStage expected;
  };
  const Case cases[] = {
      // Empty batch: nothing was dispatched, reported as decode like the
      // pre-existing default.
      {0, 0, BatchStage::DECODE},
      {0, 1, BatchStage::DECODE},
      {0, 32, BatchStage::DECODE},
      {1, 0, BatchStage::PREFILL},
      {512, 0, BatchStage::PREFILL},
      {1, 1, BatchStage::MIXED},
      {3, 7, BatchStage::MIXED},
  };
  for (const Case& one_case : cases) {
    EXPECT_EQ(classify_batch_stage(one_case.prefill_sequences,
                                   one_case.decode_sequences),
              one_case.expected)
        << "prefill=" << one_case.prefill_sequences
        << " decode=" << one_case.decode_sequences;
  }
}

TEST(RequestObservationCollectorTest,
     BatchObservationDispatchLineReportsFields) {
  BatchObservation observation;
  observation.batch_id = 77;
  observation.dp_rank = 3;
  observation.sequence_count = 16;
  observation.request_count = 9;
  observation.prefill_sequences = 4;
  observation.decode_sequences = 12;
  observation.prefill_tokens = 1024;
  observation.decode_tokens = 12;
  observation.prefix_cache_hit_tokens = 768;
  observation.stage = BatchStage::MIXED;
  observation.scheduled_at_ns = 1'000'000'000;

  const std::string line = observation.format_dispatch_line();
  EXPECT_NE(line.find("event=batch_step_dispatched producer_id="),
            std::string::npos)
      << line;
  EXPECT_NE(line.find("batch_id=77 dp_rank=3 stage=mixed"), std::string::npos)
      << line;
  EXPECT_NE(line.find("requests=9 sequences=16 scheduled_tokens=1036"),
            std::string::npos)
      << line;

  // Completion retains mixed-stage and cache counts from the dispatch
  // snapshot even when the immediate dispatch log is disabled.
  observation.dispatched_sequences.resize(16);
  const std::string completion = observation.format_completion_line(0);
  EXPECT_NE(completion.find("prefill_sequences=4 decode_sequences=12"),
            std::string::npos)
      << completion;
  EXPECT_NE(completion.find("prefill_tokens=1024 decode_tokens=12"),
            std::string::npos)
      << completion;
  EXPECT_NE(completion.find("prefix_cache_hit_tokens=768"), std::string::npos)
      << completion;
}

TEST(RequestObservationCollectorTest,
     BatchObservationCompletionLineReportsElapsed) {
  BatchObservation observation;
  observation.batch_id = 78;
  observation.dp_rank = 0;
  observation.sequence_count = 4;
  observation.request_count = 3;
  observation.decode_tokens = 4;
  observation.dispatched_sequences.resize(4);
  observation.scheduled_at_ns = 1'000'000'000;
  observation.finished_at_ns = 1'002'500'000;

  const std::string line =
      observation.format_completion_line(/*missed_sequences=*/1);
  EXPECT_NE(line.find("event=batch_step_completed producer_id="),
            std::string::npos)
      << line;
  EXPECT_NE(line.find("batch_id=78 dp_rank=0 stage=decode"), std::string::npos)
      << line;
  EXPECT_NE(
      line.find("requests=3 sequences=4 scheduled_tokens=4 elapsed_ms=2.500"),
      std::string::npos)
      << line;
  EXPECT_NE(line.find("missed_sequences=1"), std::string::npos) << line;
  EXPECT_EQ(line.find("prefill_tokens="), std::string::npos) << line;
  EXPECT_EQ(observation.format_completion_line(0).find("missed_sequences="),
            std::string::npos);
}

TEST(RequestObservationCollectorTest, TruncatedBatchPreservesFullCounts) {
  BatchObservation observation;
  observation.sequence_count = BatchObservation::kMaxLoggedMembers + 2;
  observation.dispatched_sequences.resize(BatchObservation::kMaxLoggedMembers);
  EXPECT_NE(observation.format_dispatch_line().find("omitted_members=2"),
            std::string::npos);
  const auto completion = observation.format_completion_line(1);
  EXPECT_NE(completion.find("sequences=34 "), std::string::npos);
  EXPECT_NE(completion.find("missed_displayed_sequences=1"), std::string::npos);
}

TEST(RequestObservationCollectorTest, AggregatesBatchParticipation) {
  brpc::Controller controller;
  const auto collector =
      RequestObservationCollector::resolve(std::nullopt, &controller);

  BatchObservation first;
  first.batch_id = 42;
  first.dp_rank = 0;
  first.sequence_count = 8;
  first.stage = BatchStage::DECODE;
  // Two sequences of this request landed in the same batch: one participation
  // is recorded for it, with both sequences' tokens folded into one entry.
  collector->record_batch_participation(first,
                                        /*request_tokens=*/12,
                                        /*any_prefill_sequence=*/false);

  BatchObservation second;
  second.batch_id = 43;
  second.dp_rank = 1;
  second.sequence_count = 4;
  second.stage = BatchStage::PREFILL;
  collector->record_batch_participation(second,
                                        /*request_tokens=*/128,
                                        /*any_prefill_sequence=*/true);

  // Completion side: this request had two sequences in the first batch (one
  // reclaimed, one missed) and one in the second, folded once per batch.
  collector->record_batch_completion(/*elapsed_ns=*/5'000'000,
                                     /*reclaimed=*/1,
                                     /*missed=*/1);
  collector->record_batch_completion(/*elapsed_ns=*/3'000'000,
                                     /*reclaimed=*/1,
                                     /*missed=*/0);

  const std::string summary = collector->format_summary(
      RequestTimingSnapshot(), SequenceScheduleSummary());

  EXPECT_NE(summary.find("batch_summary: {steps: 2"), std::string::npos) << summary;
  EXPECT_NE(summary.find("avg_sequences: 6"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("max_sequences: 8"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("prefill_steps: 1"), std::string::npos) << summary;
  EXPECT_NE(summary.find("scheduled_tokens: 140"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("last_batch_id: 43"), std::string::npos) << summary;
  EXPECT_NE(summary.find("last_dp_rank: 1"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("last_sequences: 4"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("last_stage: prefill"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("completions: 2"), std::string::npos) << summary;
  EXPECT_NE(summary.find("elapsed_sum_ms: 8"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("reclaimed_results: 2"), std::string::npos) << summary;
  EXPECT_NE(summary.find("missed_results: 1"), std::string::npos) << summary;
}

TEST(RequestObservationCollectorTest,
     FormatSummaryReportsPerSequenceScheduleCounts) {
  brpc::Controller controller;
  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller);

  // n=2 request whose sequences were scheduled a different number of times;
  // the aggregate must expose both the total and the spread.
  SequenceScheduleSummary schedule;
  schedule.sequence_count = 2;
  schedule.steps_total = 9;
  schedule.steps_min = 4;
  schedule.steps_max = 5;

  const std::string summary = collector->format_summary(
      RequestTimingSnapshot(), schedule);

  EXPECT_NE(summary.find("sequence_count: 2"), std::string::npos) << summary;
  EXPECT_NE(summary.find("schedule_steps_total: 9"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("schedule_steps_min: 4"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("schedule_steps_max: 5"), std::string::npos)
      << summary;
}

TEST(RequestObservationCollectorTest, DirectHttpPathDefaultsToDebugLevelZero) {
  brpc::Controller controller;
  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller, /*trust_wire_context=*/false);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().trace_level(), 0);
}

TEST(RequestObservationCollectorTest,
     DirectHttpPathCapsClientSuppliedDebugLevel) {
  // Direct clients parse their JSON body into a real ChatRequest, so the
  // observation_context here is client-controlled: it may ask for any level.
  proto::RequestObservationContext forged = make_wire_context();
  ASSERT_EQ(forged.trace_level(), 3);
  brpc::Controller controller;

  const auto collector = RequestObservationCollector::resolve(
      std::optional<proto::RequestObservationContext>(forged),
      &controller,
      /*trust_wire_context=*/false,
      /*max_trace_level=*/1);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().trace_level(), 1);

  // The header is honoured the same way: a higher value never beats the cap.
  brpc::Controller header_controller;
  header_controller.http_request().SetHeader("X-Debug-Level", "5");
  const auto from_header = RequestObservationCollector::resolve(
      std::nullopt,
      &header_controller,
      /*trust_wire_context=*/false,
      /*max_trace_level=*/2);
  ASSERT_NE(from_header, nullptr);
  EXPECT_EQ(from_header->context().trace_level(), 2);
}

TEST(RequestObservationCollectorTest, TraceReturnUsesIndependentClientOptIn) {
  brpc::Controller controller;
  controller.http_request().SetHeader("X-Debug-Level", "3");
  controller.http_request().SetHeader("X-Trace-Level", "2");
  controller.http_request().SetHeader("X-Return-Trace", "true");
  const auto opted_in = RequestObservationCollector::resolve(
      std::nullopt, &controller, /*trust_wire_context=*/false, 3);
  EXPECT_EQ(opted_in->context().trace_level(), 2u);
  EXPECT_TRUE(opted_in->context().return_trace());

  auto body = make_wire_context();
  body.set_return_trace(true);
  controller.http_request().SetHeader("X-Return-Trace", "false");
  const auto opted_out = RequestObservationCollector::resolve(
      body, &controller, /*trust_wire_context=*/false, 3);
  EXPECT_EQ(opted_out->context().trace_level(), 3u);
  EXPECT_FALSE(opted_out->context().return_trace());
}

TEST(RequestObservationCollectorTest, DirectHttpPathDiscardsClientSuppliedIds) {
  proto::RequestObservationContext forged = make_wire_context();
  brpc::Controller controller;

  const auto collector = RequestObservationCollector::resolve(
      std::optional<proto::RequestObservationContext>(forged),
      &controller,
      /*trust_wire_context=*/false,
      /*max_trace_level=*/0);

  ASSERT_NE(collector, nullptr);
  const proto::RequestCorrelation& correlation = collector->context().correlation();
  // A forged request_uid/trace_id would collide with other requests and poison
  // correlation, so none of the client's values survive.
  EXPECT_NE(correlation.request_uid(), "wire-request-uid");
  EXPECT_FALSE(correlation.request_uid().empty());
  EXPECT_NE(correlation.trace_id(), "wire-trace-id");
  EXPECT_FALSE(correlation.trace_id().empty());
  EXPECT_NE(correlation.global_request_id(), "wire-global-id");
  EXPECT_FALSE(correlation.global_request_id().empty());
  EXPECT_EQ(correlation.trace_id_source(),
            proto::CORRELATION_ID_SOURCE_SERVICE_GENERATED);
  // schema_version is still stamped, so downstream consumers see a valid
  // context even though every identity field was regenerated.
  EXPECT_EQ(collector->context().schema_version(), 1);
}

TEST(RequestObservationCollectorTest, MalformedDebugLevelHeaderIsIgnored) {
  brpc::Controller controller;
  // Strict full-string parse: "2abc" must not be read as 2.
  controller.http_request().SetHeader("X-Debug-Level", "2abc");

  const auto collector = RequestObservationCollector::resolve(
      std::nullopt,
      &controller,
      /*trust_wire_context=*/false,
      /*max_trace_level=*/3);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().trace_level(), 0);
}

TEST(RequestObservationCollectorTest,
     TrustedWireContextIgnoresDeploymentCap) {
  proto::RequestObservationContext wire = make_wire_context();
  ASSERT_EQ(wire.trace_level(), 3);
  wire.set_trace_level(1);

  // The deployment cap only bounds direct clients. xllm_service already
  // applied its own cap before dispatch, so its resolved level is final.
  const auto collector = RequestObservationCollector::resolve(
      std::optional<proto::RequestObservationContext>(wire),
      /*controller=*/nullptr,
      /*trust_wire_context=*/true,
      /*max_trace_level=*/0);

  ASSERT_NE(collector, nullptr);
  EXPECT_EQ(collector->context().trace_level(), 1);
  EXPECT_EQ(collector->context().correlation().request_uid(), "wire-request-uid");
}

TEST(RequestObservationCollectorTest,
     UnsupportedTrustedSchemaDisablesTraceWithoutLosingIdentity) {
  auto wire = make_wire_context();
  wire.set_return_trace(true);
  wire.mutable_correlation()->set_attempt_seq(7);
  for (uint32_t version : {0u, 2u}) {
    wire.set_schema_version(version);
    const auto collector =
        RequestObservationCollector::resolve(wire,
                                             nullptr,
                                             /*trust_wire_context=*/true);
    EXPECT_EQ(collector->context().correlation().request_uid(),
              "wire-request-uid");
    EXPECT_EQ(collector->context().correlation().attempt_seq(), 7u);
    EXPECT_EQ(collector->context().trace_level(), 0u);
    EXPECT_FALSE(collector->context().return_trace());
  }
}

TEST(RequestObservationCollectorTest,
     FormatSummaryReportsReschedulesAndRecentSteps) {
  brpc::Controller controller;
  const auto collector = RequestObservationCollector::resolve(
      std::nullopt, &controller);

  SequenceScheduleSummary schedule;
  schedule.sequence_count = 1;
  schedule.steps_total = 12;
  schedule.steps_min = 12;
  schedule.steps_max = 12;
  schedule.reschedules = 2;
  schedule.reschedules_pause = 1;
  schedule.reschedules_kv_capacity = 1;
  schedule.steps_prefill = 4;
  schedule.steps_chunked_prefill = 3;
  schedule.steps_decode = 5;
  schedule.preemptions = 3;
  schedule.speculative_accepted_total = 12;
  schedule.speculative_proposed_total = 20;
  schedule.prompt_tokens = 513;
  schedule.max_tokens = 256;
  schedule.stream = true;
  schedule.prefix_cache_tokens_total = 384;
  schedule.prefix_cache_tokens_max = 384;
  schedule.recent_steps = "s0/b7/d0/P/t512/c0/p384; s0/b9/d0/D/t1/c513/p384/R";

  const std::string summary =
      collector->format_summary(RequestTimingSnapshot(), schedule);

  EXPECT_NE(summary.find("reschedules: 2"), std::string::npos) << summary;
  EXPECT_NE(summary.find("schedule_steps_prefill: 4"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("schedule_steps_chunked_prefill: 3"),
            std::string::npos)
      << summary;
  EXPECT_NE(summary.find("schedule_steps_decode: 5"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("reschedules_pause: 1"), std::string::npos) << summary;
  EXPECT_NE(summary.find("reschedules_kv_capacity: 1"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("reschedules_kv_lost: 0"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("reschedules_beam_allocate_failed: 0"),
            std::string::npos)
      << summary;
  EXPECT_NE(summary.find("preemptions: 3"), std::string::npos) << summary;
  EXPECT_NE(summary.find("speculative_accepted_total: 12"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("speculative_proposed_total: 20"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("prompt_tokens: 513"), std::string::npos) << summary;
  EXPECT_NE(summary.find("max_tokens: 256"), std::string::npos) << summary;
  EXPECT_NE(summary.find("stream: 1"), std::string::npos) << summary;
  EXPECT_NE(summary.find("prefix_cache_tokens_total: 384"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("prefix_cache_tokens_max: 384"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("recent_steps: ["), std::string::npos) << summary;
  EXPECT_NE(summary.find("p384"), std::string::npos) << summary;
  EXPECT_NE(summary.find("c513/p384/R"), std::string::npos) << summary;
}

TEST(RequestObservationCollectorTest, FormatSummaryIncludesIdentityAndTiming) {
  proto::RequestObservationContext wire = make_wire_context();
  const auto collector = RequestObservationCollector::resolve(
      std::optional<proto::RequestObservationContext>(wire),
      /*controller=*/nullptr);

  RequestTimingSnapshot timing;
  timing.prefill_time.milliseconds = 12.5;
  timing.prefill_time.valid = true;
  timing.decode_time.milliseconds = 34.0;
  timing.decode_time.valid = true;
  // queued_time is left invalid on purpose: it must render as -1.0.

  const std::string summary =
      collector->format_summary(timing, SequenceScheduleSummary());

  EXPECT_NE(summary.find("record_type: request_observation_summary"),
            std::string::npos)
      << summary;
  EXPECT_NE(summary.find("request_uid: wire-request-uid"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("trace_id: wire-trace-id"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("debug_level: 3"), std::string::npos) << summary;
  EXPECT_NE(summary.find("queued_time_ms: -1"), std::string::npos) << summary;
  EXPECT_NE(summary.find("prefill_time_ms: 12.5"), std::string::npos)
      << summary;
  EXPECT_NE(summary.find("decode_time_ms: 34"), std::string::npos) << summary;
}

}  // namespace
}  // namespace xllm
