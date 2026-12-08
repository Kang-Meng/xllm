/* Copyright 2025-2026 The xLLM Authors.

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

#include <brpc/channel.h>
#include <brpc/server.h>
#include <gtest/gtest.h>
#include <json2pb/pb_to_json.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "api_service/per_request_metrics.h"
#include "api_service/stream_call.h"
#include "api_service/stream_output_parser.h"
#include "api_service/utils.h"
#include "chat.pb.h"
#include "completion.pb.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request_metrics.h"
#include "core/framework/request/request_timing.h"
#include "xllm_service.pb.h"

namespace xllm {
namespace {

std::vector<JsonTool> make_test_tools() {
  return {JsonTool("function",
                   JsonFunction("get_weather",
                                "Get the weather",
                                nlohmann::json{{"type", "object"}}))};
}

class EmptyChoicesStreamService final : public proto::XllmAPIService {
 public:
  void CompletionsHttp(google::protobuf::RpcController* controller,
                       const proto::HttpRequest* /*request*/,
                       proto::HttpResponse* /*response*/,
                       google::protobuf::Closure* done) override {
    write_empty_choices<proto::CompletionRequest, proto::CompletionResponse>(
        static_cast<brpc::Controller*>(controller), done, "cmpl_usage");
  }

  void ChatCompletionsHttp(google::protobuf::RpcController* controller,
                           const proto::HttpRequest* /*request*/,
                           proto::HttpResponse* /*response*/,
                           google::protobuf::Closure* done) override {
    write_empty_choices<proto::ChatRequest, proto::ChatResponse>(
        static_cast<brpc::Controller*>(controller), done, "chatcmpl_usage");
  }

 private:
  template <typename Request, typename Response>
  static void write_empty_choices(brpc::Controller* controller,
                                  google::protobuf::Closure* done,
                                  const std::string& id) {
    Request request;
    request.set_stream(true);
    Response response;
    response.set_id(id);
    Usage usage;
    usage.num_prompt_tokens = 11;
    usage.num_generated_tokens = 2;
    usage.num_total_tokens = 13;
    usage.num_cached_tokens = 5;
    api_service::set_proto_usage(response.mutable_usage(), usage);
    RequestOutput output;
    output.usage = usage;
    output.engine_trace.emplace();
    api_service::set_response_trace(response.mutable_xllm_trace(), output);
    StreamCall<Request, Response> call(controller,
                                       done,
                                       &request,
                                       &response,
                                       /*use_arena=*/true,
                                       /*is_http_request=*/true);
    EXPECT_TRUE(call.write(response, /*empty_array_field=*/"choices"));
    EXPECT_TRUE(call.finish());
  }
};

class EmptyChoicesStreamTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(server_.AddService(&service_,
                                 brpc::SERVER_DOESNT_OWN_SERVICE,
                                 "v1/completions => CompletionsHttp, "
                                 "v1/chat/completions => ChatCompletionsHttp"),
              0);
    ASSERT_EQ(server_.Start("127.0.0.1:0", nullptr), 0);

    brpc::ChannelOptions options;
    options.protocol = brpc::PROTOCOL_HTTP;
    options.timeout_ms = 5000;
    options.max_retry = 0;
    const std::string address =
        "127.0.0.1:" + std::to_string(server_.listen_address().port);
    ASSERT_EQ(channel_.Init(address.c_str(), &options), 0);
  }

  void TearDown() override {
    server_.Stop(0);
    server_.Join();
  }

  void expect_empty_choices_event(const std::string& path,
                                  const std::string& expected_id) {
    brpc::Controller controller;
    controller.http_request().uri() = path;
    controller.http_request().set_method(brpc::HTTP_METHOD_POST);
    channel_.CallMethod(nullptr, &controller, nullptr, nullptr, nullptr);

    ASSERT_FALSE(controller.Failed()) << controller.ErrorText();
    const std::string body = controller.response_attachment().to_string();
    const size_t event_end = body.find("\n\n");
    ASSERT_NE(event_end, std::string::npos);
    const std::string event = body.substr(0, event_end + 2);
    ASSERT_GE(event.size(), 8);
    EXPECT_EQ(event.substr(0, 6), "data: ");
    EXPECT_EQ(event.substr(event.size() - 2), "\n\n");

    const nlohmann::json payload =
        nlohmann::json::parse(event.substr(6, event.size() - 8));
    EXPECT_EQ(payload["id"], expected_id);
    ASSERT_TRUE(payload.contains("usage"));
    ASSERT_TRUE(payload["usage"].is_object());
    EXPECT_EQ(payload["usage"]["prompt_tokens"], 11);
    EXPECT_EQ(payload["usage"]["completion_tokens"], 2);
    EXPECT_EQ(payload["usage"]["total_tokens"], 13);
    ASSERT_TRUE(payload.contains("xllm_trace"));
    EXPECT_EQ(payload.at("xllm_trace").at("usage"), payload.at("usage"));
    ASSERT_TRUE(payload["usage"].contains("prompt_tokens_details"));
    EXPECT_EQ(payload["usage"]["prompt_tokens_details"]["cached_tokens"], 5);
    ASSERT_TRUE(payload.contains("choices"));
    ASSERT_TRUE(payload["choices"].is_array());
    EXPECT_TRUE(payload["choices"].empty());
    EXPECT_EQ(body.substr(event_end + 2), "data: [DONE]\n\n");
  }

 private:
  EmptyChoicesStreamService service_;
  brpc::Server server_;
  brpc::Channel channel_;
};

TEST(UsageJsonTest, ChatUsageSerializesOpenAICachedTokensField) {
  Usage usage;
  usage.num_prompt_tokens = 1024;
  usage.num_generated_tokens = 50;
  usage.num_total_tokens = 1074;
  usage.num_cached_tokens = 896;

  proto::ChatResponse response;
  api_service::set_proto_usage(response.mutable_usage(), usage);

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  options.always_print_primitive_fields = true;

  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;

  nlohmann::json json = nlohmann::json::parse(json_text);
  ASSERT_TRUE(json.contains("usage"));
  EXPECT_EQ(json["usage"]["prompt_tokens"], 1024);
  EXPECT_EQ(json["usage"]["completion_tokens"], 50);
  EXPECT_EQ(json["usage"]["total_tokens"], 1074);
  ASSERT_TRUE(json["usage"].contains("prompt_tokens_details"));
  EXPECT_EQ(json["usage"]["prompt_tokens_details"]["cached_tokens"], 896);
  EXPECT_EQ(json["usage"]["prompt_tokens_details"]["audio_tokens"], 0);
  ASSERT_TRUE(json["usage"].contains("completion_tokens_details"));
  EXPECT_EQ(json["usage"]["completion_tokens_details"]["reasoning_tokens"], 0);
  EXPECT_EQ(json["usage"]["completion_tokens_details"]["audio_tokens"], 0);
  EXPECT_EQ(json["usage"]["completion_tokens_details"].size(), 2);
}

TEST(UsageJsonTest, ChatUsagePrintsZeroCachedTokens) {
  Usage usage;
  usage.num_prompt_tokens = 12;
  usage.num_generated_tokens = 3;
  usage.num_total_tokens = 15;
  usage.num_cached_tokens = 0;

  proto::ChatResponse response;
  api_service::set_proto_usage(response.mutable_usage(), usage);

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  options.always_print_primitive_fields = true;

  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;

  nlohmann::json json = nlohmann::json::parse(json_text);
  ASSERT_TRUE(json["usage"].contains("prompt_tokens_details"));
  EXPECT_EQ(json["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
  EXPECT_EQ(json["usage"]["prompt_tokens_details"]["audio_tokens"], 0);
  ASSERT_TRUE(json["usage"].contains("completion_tokens_details"));
  EXPECT_EQ(json["usage"]["completion_tokens_details"]["reasoning_tokens"], 0);
  EXPECT_EQ(json["usage"]["completion_tokens_details"]["audio_tokens"], 0);
  EXPECT_EQ(json["usage"]["completion_tokens_details"].size(), 2);
}

class PerRequestMetricsJsonTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_enabled_ =
        ServiceConfig::get_instance().enable_per_request_metrics();
    ServiceConfig::get_instance().enable_per_request_metrics(true);
  }

  void TearDown() override {
    ServiceConfig::get_instance().enable_per_request_metrics(previous_enabled_);
  }

 private:
  bool previous_enabled_ = false;
};

RequestTimingSnapshot make_complete_timing_snapshot() {
  RequestTimingSnapshot snapshot;
  snapshot.queued_time = {15.0, true, false, RequestTimingReason::COMPLETE};
  snapshot.prefill_time = {35.0, true, false, RequestTimingReason::COMPLETE};
  snapshot.decode_time = {70.0, true, false, RequestTimingReason::COMPLETE};
  return snapshot;
}

RequestTimingSnapshot make_pd_imported_timing_snapshot() {
  RequestTimingSnapshot snapshot;
  snapshot.pd_local = true;
  snapshot.pd_imported = true;
  snapshot.queued_time = {15.0, true, false, RequestTimingReason::COMPLETE};
  snapshot.prefill_time = {35.0, true, false, RequestTimingReason::COMPLETE};
  snapshot.decode_time = {
      100.0, false, true, RequestTimingReason::UNKNOWN_BOUNDARY};
  snapshot.pd_decode_time = {100.0, true, false, RequestTimingReason::COMPLETE};
  snapshot.pd_decode_tokens_at_start = 3;
  return snapshot;
}

void expect_metrics_fields(const nlohmann::json& metrics,
                           bool enabled,
                           bool complete) {
  ASSERT_TRUE(metrics.is_object());
  if (!enabled || !complete) {
    EXPECT_FALSE(metrics.contains("queue_time_ms"));
    EXPECT_FALSE(metrics.contains("time_to_first_token_ms"));
    EXPECT_FALSE(metrics.contains("generation_time_ms"));
    EXPECT_FALSE(metrics.contains("mean_itl_ms"));
    return;
  }
  EXPECT_EQ(metrics["queue_time_ms"], 15.0);
  EXPECT_EQ(metrics["time_to_first_token_ms"], 35.0);
  EXPECT_EQ(metrics["generation_time_ms"], 70.0);
  EXPECT_EQ(metrics["mean_itl_ms"], 35.0);
}

RequestOutput make_metrics_output(size_t output_count = 1,
                                  int32_t generated_tokens = 3) {
  RequestOutput output;
  output.outputs.resize(output_count);
  output.usage = Usage{};
  output.usage->num_prompt_tokens = 11;
  output.usage->num_generated_tokens = generated_tokens;
  output.usage->num_total_tokens =
      output.usage->num_prompt_tokens + generated_tokens;
  output.timing = make_complete_timing_snapshot();
  return output;
}

RequestTiming::TimePoint content_at_ms(int64_t milliseconds) {
  return RequestTiming::TimePoint(std::chrono::milliseconds(milliseconds));
}

template <typename ResponseType>
bool populate_response_metrics_for_test(
    ResponseType* response,
    const RequestOutput& output,
    bool include_timing,
    std::optional<RequestTiming::TimePoint> first_content_token_time =
        std::nullopt) {
  proto::PerRequestMetrics metrics;
  if (!populate_request_metrics(
          &metrics, output, include_timing, first_content_token_time)) {
    return false;
  }
  *response->mutable_metrics() = metrics;
  return true;
}

class DisabledRequestMetricsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_enabled_ =
        ServiceConfig::get_instance().enable_per_request_metrics();
    previous_speculative_ =
        ServiceConfig::get_instance().per_request_spec_decode_metrics();
    ServiceConfig::get_instance().enable_per_request_metrics(false);
    ServiceConfig::get_instance().per_request_spec_decode_metrics("none");
  }

  void TearDown() override {
    ServiceConfig::get_instance().enable_per_request_metrics(previous_enabled_);
    ServiceConfig::get_instance().per_request_spec_decode_metrics(
        previous_speculative_);
  }

 private:
  bool previous_enabled_ = false;
  std::string previous_speculative_;
};

class ForceIncludeUsageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_enabled_ =
        ServiceConfig::get_instance().enable_force_include_usage();
    ServiceConfig::get_instance().enable_force_include_usage(false);
  }

  void TearDown() override {
    ServiceConfig::get_instance().enable_force_include_usage(previous_enabled_);
  }

 private:
  bool previous_enabled_ = false;
};

TEST(ServiceConfigDefaultTest, ServiceConfigDefaultsToDisabled) {
  const ServiceConfig config;
  EXPECT_FALSE(config.enable_per_request_metrics());
}

TEST_F(DisabledRequestMetricsTest, AttachSkipsDisabledRequestMetrics) {
  const RequestOutput output = make_metrics_output();
  proto::ChatResponse chat_response;
  proto::CompletionResponse completion_response;

  EXPECT_FALSE(api_service::attach_per_request_metrics(&chat_response, output));
  EXPECT_FALSE(
      api_service::attach_per_request_metrics(&completion_response, output));
  EXPECT_FALSE(chat_response.has_metrics());
  EXPECT_FALSE(completion_response.has_metrics());
}

TEST_F(ForceIncludeUsageTest, DefaultsToRequestStreamOption) {
  proto::ChatRequest chat_request;
  proto::CompletionRequest completion_request;
  EXPECT_FALSE(api_service::should_include_usage(chat_request));
  EXPECT_FALSE(api_service::should_include_usage(completion_request));

  chat_request.mutable_stream_options()->set_include_usage(true);
  completion_request.mutable_stream_options()->set_include_usage(true);
  EXPECT_TRUE(api_service::should_include_usage(chat_request));
  EXPECT_TRUE(api_service::should_include_usage(completion_request));
}

TEST_F(ForceIncludeUsageTest, ServerPolicyOverridesRequestValue) {
  ServiceConfig::get_instance().enable_force_include_usage(true);
  proto::ChatRequest chat_request;
  proto::CompletionRequest completion_request;
  EXPECT_TRUE(api_service::should_include_usage(chat_request));
  EXPECT_TRUE(api_service::should_include_usage(completion_request));

  chat_request.mutable_stream_options()->set_include_usage(false);
  completion_request.mutable_stream_options()->set_include_usage(false);
  EXPECT_TRUE(api_service::should_include_usage(chat_request));
  EXPECT_TRUE(api_service::should_include_usage(completion_request));
}

TEST_F(PerRequestMetricsJsonTest, CompleteOutputConvertsAllVllmMetrics) {
  proto::PerRequestMetrics metrics;
  const RequestOutput output = make_metrics_output();
  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));

  EXPECT_DOUBLE_EQ(metrics.queue_time_ms(), 15.0);
  EXPECT_DOUBLE_EQ(metrics.time_to_first_token_ms(), 35.0);
  EXPECT_DOUBLE_EQ(metrics.generation_time_ms(), 70.0);
  EXPECT_DOUBLE_EQ(metrics.mean_itl_ms(), 35.0);
  EXPECT_DOUBLE_EQ(metrics.tokens_per_second(), 3000.0 / 105.0);
  EXPECT_FALSE(metrics.has_time_to_first_content_token_ms());
}

TEST_F(PerRequestMetricsJsonTest, AttachWritesConfiguredResponseMetrics) {
  const RequestOutput output = make_metrics_output();
  proto::ChatResponse chat_response;
  proto::CompletionResponse completion_response;

  ASSERT_TRUE(api_service::attach_per_request_metrics(&chat_response, output));
  ASSERT_TRUE(
      api_service::attach_per_request_metrics(&completion_response, output));
  ASSERT_TRUE(chat_response.has_metrics());
  ASSERT_TRUE(completion_response.has_metrics());
  EXPECT_DOUBLE_EQ(chat_response.metrics().queue_time_ms(), 15.0);
  EXPECT_DOUBLE_EQ(completion_response.metrics().queue_time_ms(), 15.0);
}

TEST_F(PerRequestMetricsJsonTest,
       FirstVisibleContentIgnoresReasoningAndToolCalls) {
  auto reasoning_timing = std::make_shared<RequestTiming>();
  StreamOutputParser reasoning_parser(
      /*tools=*/{},
      /*tool_call_parser_format=*/"",
      "qwen3",
      /*force_reasoning=*/true);
  RequestOutput output;
  output.outputs.resize(1);
  output.outputs.front().index = 0;
  output.outputs.front().text = "thinking</think>";
  api_service::observe_first_visible_content(
      output, reasoning_timing, &reasoning_parser);
  EXPECT_FALSE(reasoning_timing->first_content_time().has_value());

  output.outputs.front().text = "answer";
  api_service::observe_first_visible_content(
      output, reasoning_timing, &reasoning_parser);
  EXPECT_TRUE(reasoning_timing->first_content_time().has_value());

  auto tool_timing = std::make_shared<RequestTiming>();
  StreamOutputParser tool_parser(
      make_test_tools(), "qwen25", /*reasoning_parser_format=*/"");
  output.outputs.front().text =
      "<tool_call>\n"
      R"({"name":"get_weather","arguments":{}})"
      "\n</tool_call>";
  api_service::observe_first_visible_content(output, tool_timing, &tool_parser);
  EXPECT_TRUE(tool_parser.is_tool_call());
  EXPECT_FALSE(tool_timing->first_content_time().has_value());
}

TEST_F(PerRequestMetricsJsonTest,
       ServiceReusesRequestCandidateAndParserTimestamp) {
  auto timing = std::make_shared<RequestTiming>();
  timing->record_arrival(content_at_ms(0));
  timing->record_queued(content_at_ms(10));
  timing->record_scheduled(content_at_ms(20));
  RequestOutput output;
  output.outputs.resize(1);
  output.outputs.front().index = 0;
  output.outputs.front().text = "answer";
  output.outputs.front().core_output_time = content_at_ms(70);
  output.first_content_candidate_ms = 42.5;
  RequestOutput routed_output;

  api_service::prepare_stream_output_metrics(
      output, timing, /*parser=*/nullptr, &routed_output);

  EXPECT_EQ(routed_output.first_content_token_time, content_at_ms(70));
  ASSERT_TRUE(routed_output.first_content_candidate_ms.has_value());
  EXPECT_DOUBLE_EQ(*routed_output.first_content_candidate_ms, 42.5);
}

TEST_F(PerRequestMetricsJsonTest, PdImportedTimingUsesDecodeRoleSpan) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output(/*output_count=*/1,
                                             /*generated_tokens=*/7);
  output.timing = make_pd_imported_timing_snapshot();
  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));

  EXPECT_DOUBLE_EQ(metrics.queue_time_ms(), 15.0);
  EXPECT_DOUBLE_EQ(metrics.time_to_first_token_ms(), 35.0);
  EXPECT_DOUBLE_EQ(metrics.generation_time_ms(), 100.0);
  EXPECT_DOUBLE_EQ(metrics.mean_itl_ms(), 25.0);
  EXPECT_DOUBLE_EQ(metrics.tokens_per_second(), 7000.0 / 135.0);
}

TEST_F(PerRequestMetricsJsonTest, PdPartialDecodeOmitsDerivedMetrics) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output(/*output_count=*/1,
                                             /*generated_tokens=*/7);
  output.timing = make_pd_imported_timing_snapshot();
  output.timing->pd_decode_time = {
      100.0, false, true, RequestTimingReason::INTERRUPTED};
  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));

  EXPECT_DOUBLE_EQ(metrics.queue_time_ms(), 15.0);
  EXPECT_DOUBLE_EQ(metrics.time_to_first_token_ms(), 35.0);
  EXPECT_FALSE(metrics.has_generation_time_ms());
  EXPECT_FALSE(metrics.has_mean_itl_ms());
  EXPECT_FALSE(metrics.has_tokens_per_second());
}

TEST_F(PerRequestMetricsJsonTest, PdImportedFirstContentDurationIsPublished) {
  RequestOutput output = make_metrics_output();
  output.timing = RequestTimingSnapshot{};
  output.timing->scheduled_time = content_at_ms(20);
  output.timing->first_content_time_ms = {
      45.0, true, false, RequestTimingReason::COMPLETE};
  proto::ChatResponse response;
  EXPECT_TRUE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true));
  EXPECT_DOUBLE_EQ(response.metrics().time_to_first_content_token_ms(), 45.0);
}

TEST_F(PerRequestMetricsJsonTest,
       ConfirmedVisibleContentOverridesRawEngineBoundary) {
  RequestOutput output = make_metrics_output();
  output.timing = RequestTimingSnapshot{};
  output.timing->scheduled_time = content_at_ms(20);
  output.timing->first_content_time_ms = {
      10.0, true, false, RequestTimingReason::COMPLETE};
  output.first_content_token_time = content_at_ms(70);
  proto::ChatResponse response;

  EXPECT_TRUE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true));
  EXPECT_DOUBLE_EQ(response.metrics().time_to_first_content_token_ms(), 50.0);
}

TEST_F(PerRequestMetricsJsonTest, FirstContentTokenMetricRequiresBoundaries) {
  RequestOutput output = make_metrics_output();
  output.timing = RequestTimingSnapshot{};
  output.timing->scheduled_time = content_at_ms(20);
  proto::ChatResponse response;

  EXPECT_FALSE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true));
  EXPECT_FALSE(response.has_metrics());

  EXPECT_TRUE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true, content_at_ms(70)));
  EXPECT_DOUBLE_EQ(response.metrics().time_to_first_content_token_ms(), 50.0);

  response.Clear();
  output.timing->scheduled_time.reset();
  EXPECT_FALSE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true, content_at_ms(70)));
  EXPECT_FALSE(response.has_metrics());

  output.timing->scheduled_time = content_at_ms(80);
  EXPECT_FALSE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true, content_at_ms(70)));
  EXPECT_FALSE(response.has_metrics());
}

TEST_F(PerRequestMetricsJsonTest, SingleTokenOmitsMeanItl) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output(/*output_count=*/1,
                                             /*generated_tokens=*/1);
  output.timing->decode_time = {
      0.0, true, false, RequestTimingReason::COMPLETE};
  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));

  EXPECT_EQ(metrics.time_to_first_token_ms(), 35.0);
  EXPECT_EQ(metrics.generation_time_ms(), 0.0);
  EXPECT_FALSE(metrics.has_mean_itl_ms());
  EXPECT_DOUBLE_EQ(metrics.tokens_per_second(), 1000.0 / 35.0);
}

TEST_F(PerRequestMetricsJsonTest, PartialSamplesAreOmitted) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output();
  output.timing->queued_time = {
      10.0, false, true, RequestTimingReason::WAITING_END};
  output.timing->decode_time = {
      70.0, false, true, RequestTimingReason::MISSING_END};
  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));

  EXPECT_FALSE(metrics.has_queue_time_ms());
  EXPECT_EQ(metrics.time_to_first_token_ms(), 35.0);
  EXPECT_FALSE(metrics.has_generation_time_ms());
  EXPECT_FALSE(metrics.has_mean_itl_ms());
  EXPECT_FALSE(metrics.has_tokens_per_second());
}

TEST_F(PerRequestMetricsJsonTest, MultipleOutputsAreSuppressed) {
  proto::PerRequestMetrics metrics;
  const RequestOutput output = make_metrics_output(/*output_count=*/2);
  EXPECT_FALSE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));
  EXPECT_FALSE(metrics.has_queue_time_ms());
  EXPECT_FALSE(metrics.has_tokens_per_second());
}

TEST_F(PerRequestMetricsJsonTest, MissingTimingIsSuppressed) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output();
  output.timing.reset();
  EXPECT_FALSE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));
  EXPECT_EQ(metrics.ByteSizeLong(), 0);

  proto::ChatResponse chat_response;
  EXPECT_FALSE(populate_response_metrics_for_test(
      &chat_response, output, /*include_timing=*/true));
  EXPECT_FALSE(chat_response.has_metrics());

  proto::CompletionResponse completion_response;
  EXPECT_FALSE(populate_response_metrics_for_test(
      &completion_response, output, /*include_timing=*/true));
  EXPECT_FALSE(completion_response.has_metrics());
}

TEST_F(PerRequestMetricsJsonTest, TimingAndSpeculativeMetricsCoexist) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output();
  output.speculative_metrics = RequestSpeculativeMetricsSnapshot{};
  output.speculative_metrics->num_spec_tokens = 0;
  output.speculative_metrics->acceptance_histogram = {0};

  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));
  EXPECT_EQ(metrics.queue_time_ms(), 15.0);
  ASSERT_TRUE(metrics.has_speculative_decoding());
  EXPECT_DOUBLE_EQ(metrics.speculative_decoding().mean_acceptance_length(),
                   1.0);
  EXPECT_DOUBLE_EQ(metrics.speculative_decoding().draft_acceptance_rate(), 0.0);
}

TEST_F(PerRequestMetricsJsonTest,
       TimingSwitchIsIndependentFromSpeculativeMetrics) {
  proto::PerRequestMetrics speculative_only;
  RequestOutput output = make_metrics_output();
  output.speculative_metrics = RequestSpeculativeMetricsSnapshot{};
  output.speculative_metrics->num_spec_tokens = 0;
  output.speculative_metrics->acceptance_histogram = {0};
  ASSERT_TRUE(populate_request_metrics(
      &speculative_only, output, /*include_timing=*/false));
  EXPECT_FALSE(speculative_only.has_queue_time_ms());
  EXPECT_FALSE(speculative_only.has_time_to_first_token_ms());
  EXPECT_FALSE(speculative_only.has_generation_time_ms());
  EXPECT_FALSE(speculative_only.has_mean_itl_ms());
  EXPECT_FALSE(speculative_only.has_tokens_per_second());
  EXPECT_TRUE(speculative_only.has_speculative_decoding());

  output.speculative_metrics.reset();
  proto::PerRequestMetrics disabled;
  EXPECT_FALSE(
      populate_request_metrics(&disabled, output, /*include_timing=*/false));
  EXPECT_EQ(disabled.ByteSizeLong(), 0);
}

TEST_F(PerRequestMetricsJsonTest, SpeculativeMetricsWorkWithoutTiming) {
  proto::PerRequestMetrics metrics;
  RequestOutput output = make_metrics_output();
  output.timing.reset();
  output.speculative_metrics = RequestSpeculativeMetricsSnapshot{};
  output.speculative_metrics->num_spec_tokens = 3;
  output.speculative_metrics->acceptance_histogram = {39, 1, 0, 3};
  output.speculative_metrics->num_spec_steps = 43;
  output.speculative_metrics->num_accepted_draft_tokens = 10;
  output.speculative_metrics->num_draft_tokens = 129;
  output.speculative_metrics->num_verified_draft_tokens = 97;

  ASSERT_TRUE(
      populate_request_metrics(&metrics, output, /*include_timing=*/true));
  EXPECT_FALSE(metrics.has_queue_time_ms());
  ASSERT_TRUE(metrics.has_speculative_decoding());
  const auto& speculative = metrics.speculative_decoding();
  EXPECT_DOUBLE_EQ(speculative.mean_acceptance_length(), 1.0 + 10.0 / 43.0);
  EXPECT_DOUBLE_EQ(speculative.draft_acceptance_rate(), 10.0 / 129.0);
  EXPECT_EQ(speculative.num_spec_tokens(), 3);
  EXPECT_EQ(speculative.num_verified_draft_tokens(), 97);
}

TEST_F(PerRequestMetricsJsonTest, SpeculativeJsonUsesVllmFieldNames) {
  proto::ChatResponse response;
  RequestOutput output = make_metrics_output();
  output.speculative_metrics = RequestSpeculativeMetricsSnapshot{};
  output.speculative_metrics->num_spec_tokens = 1;
  output.speculative_metrics->acceptance_histogram = {1, 2};
  output.speculative_metrics->num_spec_steps = 3;
  output.speculative_metrics->num_accepted_draft_tokens = 2;
  output.speculative_metrics->num_draft_tokens = 3;
  output.speculative_metrics->num_verified_draft_tokens = 3;
  output.speculative_metrics->per_step_accepted = {0, 1, 1};
  output.speculative_metrics->per_step_drafted = {1, 1, 1};
  output.speculative_metrics->per_step_verified = {1, 1, 1};
  ASSERT_TRUE(populate_response_metrics_for_test(
      &response, output, /*include_timing=*/true));

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;
  const auto metrics = nlohmann::json::parse(json_text)["metrics"];
  const auto& speculative = metrics["speculative_decoding"];
  EXPECT_EQ(speculative["acceptance_histogram"], nlohmann::json({1, 2}));
  EXPECT_EQ(speculative["per_step_accepted"], nlohmann::json({0, 1, 1}));
  EXPECT_EQ(speculative["per_step_drafted"], nlohmann::json({1, 1, 1}));
  EXPECT_EQ(speculative["per_step_verified"], nlohmann::json({1, 1, 1}));
}

TEST_F(PerRequestMetricsJsonTest, ChatSerializesValidTimingSamples) {
  proto::ChatResponse response;
  auto* metrics = response.mutable_metrics();
  const RequestTimingSnapshot snapshot = make_complete_timing_snapshot();
  const RequestTimingSample tpot = request_tpot_sample(snapshot, 3);
  metrics->set_queue_time_ms(*snapshot.queued_time.milliseconds);
  metrics->set_time_to_first_token_ms(*snapshot.prefill_time.milliseconds);
  metrics->set_generation_time_ms(*snapshot.decode_time.milliseconds);
  metrics->set_mean_itl_ms(*tpot.milliseconds);

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;
  expect_metrics_fields(nlohmann::json::parse(json_text)["metrics"],
                        /*enabled=*/true,
                        /*complete=*/true);
}

TEST_F(PerRequestMetricsJsonTest, CompletionSerializesValidTimingSamples) {
  proto::CompletionResponse response;
  auto* metrics = response.mutable_metrics();
  const RequestTimingSnapshot snapshot = make_complete_timing_snapshot();
  metrics->set_queue_time_ms(*snapshot.queued_time.milliseconds);
  metrics->set_time_to_first_token_ms(*snapshot.prefill_time.milliseconds);
  metrics->set_generation_time_ms(*snapshot.decode_time.milliseconds);
  metrics->set_mean_itl_ms(35.0);

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;
  expect_metrics_fields(nlohmann::json::parse(json_text)["metrics"],
                        /*enabled=*/true,
                        /*complete=*/true);
}

TEST_F(PerRequestMetricsJsonTest, InvalidTimingSamplesAreOmitted) {
  proto::ChatResponse response;
  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = true;
  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;
  const nlohmann::json json = nlohmann::json::parse(json_text);
  EXPECT_FALSE(json.contains("metrics"));
}

TEST_F(EmptyChoicesStreamTest, CompletionWriteEmitsEmptyChoicesSseEvent) {
  expect_empty_choices_event("/v1/completions", "cmpl_usage");
}

TEST_F(EmptyChoicesStreamTest, ChatWriteEmitsEmptyChoicesSseEvent) {
  expect_empty_choices_event("/v1/chat/completions", "chatcmpl_usage");
}

TEST(ToolCallResultTest, KeepsNormalTextWhenNoToolCallMarkerExists) {
  const std::string text = "The weather is sunny.";

  const auto result =
      api_service::process_tool_calls(text, make_test_tools(), "glm45", "stop");

  EXPECT_FALSE(result.tool_calls.has_value());
  EXPECT_EQ(result.text, text);
  EXPECT_EQ(result.finish_reason, "stop");
}

TEST(ToolCallResultTest, KeepsNormalTextWhenMarkerDoesNotParse) {
  const std::string text =
      "The weather is sunny. <tool_call>unknown_tool\n"
      "<arg_key>location</arg_key>\n"
      "<arg_value>Beijing</arg_value>\n"
      "</tool_call>";

  const auto result =
      api_service::process_tool_calls(text, make_test_tools(), "glm45", "stop");

  EXPECT_FALSE(result.tool_calls.has_value());
  EXPECT_EQ(result.text, text);
  EXPECT_EQ(result.finish_reason, "stop");
}

TEST(ToolCallResultTest, PreservesParsedToolCall) {
  const auto result = api_service::process_tool_calls(
      "I will check. <tool_call>get_weather\n"
      "<arg_key>location</arg_key>\n"
      "<arg_value>Beijing</arg_value>\n"
      "</tool_call>",
      make_test_tools(),
      "glm45",
      "stop");

  ASSERT_TRUE(result.tool_calls.has_value());
  ASSERT_EQ(result.tool_calls->size(), 1);
  EXPECT_EQ(result.tool_calls->at(0).function().name(), "get_weather");
  EXPECT_EQ(result.finish_reason, "tool_calls");
}

TEST(ChatResponseJsonTest, OmitsEmptyToolCallsForNormalText) {
  auto* request = new proto::ChatRequest();
  request->set_stream(false);
  auto* response = new proto::ChatResponse();
  auto* choice = response->add_choices();
  auto* message = choice->mutable_message();
  message->set_role("assistant");
  message->set_content("The weather is sunny.");

  brpc::Controller controller;
  {
    StreamCall<proto::ChatRequest, proto::ChatResponse> call(
        &controller, brpc::DoNothing(), request, response);
    ASSERT_TRUE(call.write_and_finish(*response));
  }

  const nlohmann::json json =
      nlohmann::json::parse(controller.response_attachment().to_string());
  ASSERT_TRUE(json["choices"][0].contains("message"));
  EXPECT_FALSE(json["choices"][0]["message"].contains("tool_calls"));
}

TEST(ChatResponseJsonTest, KeepsNonEmptyToolCalls) {
  proto::ChatResponse response;
  auto* choice = response.add_choices();
  auto* message = choice->mutable_message();
  message->set_role("assistant");
  auto* tool_call = message->add_tool_calls();
  tool_call->set_id("call_test");
  tool_call->set_type("function");
  tool_call->mutable_function()->set_name("get_weather");
  tool_call->mutable_function()->set_arguments("{\"location\":\"Beijing\"}");

  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  options.jsonify_empty_array = false;

  std::string json_text;
  std::string error_message;
  ASSERT_TRUE(json2pb::ProtoMessageToJson(
      response, &json_text, options, &error_message))
      << error_message;

  const nlohmann::json json = nlohmann::json::parse(json_text);
  const auto& tool_calls = json["choices"][0]["message"]["tool_calls"];
  ASSERT_TRUE(tool_calls.is_array());
  ASSERT_EQ(tool_calls.size(), 1);
  EXPECT_EQ(tool_calls[0]["function"]["name"], "get_weather");
}

TEST(AnthropicCallJsonTest, KeepsEmptyContentArray) {
  auto* request = new proto::AnthropicMessagesRequest();
  request->set_stream(false);
  auto* response = new proto::AnthropicMessagesResponse();

  brpc::Controller controller;
  {
    AnthropicCall call(&controller, brpc::DoNothing(), request, response);
    ASSERT_TRUE(call.write_and_finish(*response));
  }

  const nlohmann::json json =
      nlohmann::json::parse(controller.response_attachment().to_string());
  ASSERT_TRUE(json.contains("content"));
  EXPECT_TRUE(json["content"].is_array());
  EXPECT_TRUE(json["content"].empty());
}

}  // namespace
}  // namespace xllm
