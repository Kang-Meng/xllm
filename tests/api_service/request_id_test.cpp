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

#include "api_service/request_id.h"

#include <brpc/channel.h>
#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/details/controller_private_accessor.h>
#include <brpc/server.h>
#include <butil/fd_guard.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "anthropic.pb.h"
#include "api_service/api_service_impl.h"
#include "api_service/non_stream_call.h"
#include "api_service/rpc_request_metrics.h"
#include "api_service/stream_call.h"
#include "api_service/utils.h"
#include "chat.pb.h"
#include "completion.pb.h"
#include "core/common/metrics.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request.h"
#include "core/runtime/xservice_client.h"
#include "core/util/closure_guard.h"
#include "core/util/scope_guard.h"
#include "xllm_service.pb.h"
#include "xservice.pb.h"

namespace xllm {
namespace {

class NoopClosure final : public google::protobuf::Closure {
 public:
  void Run() override {}
};

using CompletionCallForTest =
    NonStreamCall<proto::CompletionRequest, proto::CompletionResponse>;

class CountingClosure final : public google::protobuf::Closure {
 public:
  explicit CountingClosure(int32_t* count) : count_(count) {}

  void Run() override { ++*count_; }

 private:
  int32_t* count_;
};

class GenerationReceiver final : public xllm_service::proto::XllmRpcService {
 public:
  void Generations(google::protobuf::RpcController* /*unused*/,
                   const proto::DisaggStreamGenerations* request,
                   proto::StatusSet* response,
                   google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    received = *request;
    for (int32_t index = 0; index < request->gens_size(); ++index) {
      response->add_all_status()->set_ok(true);
    }
  }

  proto::DisaggStreamGenerations received;
};

TEST(PublicErrorWireTest, SenderUsesSamePublicErrorAsDirectHttp) {
  GenerationReceiver receiver;
  brpc::Server server;
  ASSERT_EQ(server.AddService(&receiver, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);
  const std::vector<Status> statuses = {
      Status::invalid_parameter("invalid value", "temperature"),
      Status::invalid_parameter("", "temperature"),
      Status(StatusCode::INVALID_ARGUMENT),
      Status(StatusCode::INVALID_ARGUMENT, "invalid request"),
      Status(StatusCode::UNKNOWN, "private model detail"),
      Status(StatusCode::UNAVAILABLE),
      Status(StatusCode::DEADLINE_EXCEEDED),
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "",
             FailureReason::TEMPORARY_OVERLOAD),
      Status(StatusCode::RESOURCE_EXHAUSTED,
             "",
             FailureReason::CONCURRENCY_LIMIT_REACHED),
      Status(StatusCode::INVALID_ARGUMENT, "", FailureReason::PROMPT_TOO_LONG),
      Status(StatusCode::INVALID_ARGUMENT, "", FailureReason::MODEL_NOT_FOUND),
      Status(StatusCode::UNKNOWN, "", FailureReason::UNAUTHENTICATED),
      Status(StatusCode::UNKNOWN, "", FailureReason::PERMISSION_DENIED),
      Status(StatusCode::CANCELLED, "", FailureReason::UNSPECIFIED, ""),
      Status()};
  std::vector<RequestOutput> outputs;
  outputs.reserve(statuses.size() + 1);
  for (const Status& status : statuses) {
    RequestOutput output;
    output.target_xservice_addr = address;
    output.status = status;
    outputs.emplace_back(std::move(output));
  }
  RequestOutput token;
  token.target_xservice_addr = address;
  outputs.emplace_back(std::move(token));
  EXPECT_EQ(XServiceClient::get_instance()->generations(outputs),
            std::vector<bool>(outputs.size(), true));
  ASSERT_EQ(receiver.received.gens_size(), outputs.size());
  for (size_t index = 0; index < statuses.size(); ++index) {
    const Status& status = statuses[index];
    const auto& wire = receiver.received.gens(index).gen_status();
    EXPECT_EQ(wire.status_code(), static_cast<int32_t>(status.code()));
    EXPECT_EQ(wire.status_msg(), status.message());
    EXPECT_EQ(wire.has_failure_reason(),
              status.reason() != FailureReason::UNSPECIFIED);
    EXPECT_EQ(wire.failure_reason(), static_cast<int32_t>(status.reason()));
    EXPECT_EQ(wire.has_param(), status.param().has_value());
    EXPECT_EQ(wire.param(), status.param().value_or(""));
    ASSERT_EQ(wire.has_error(), !status.ok());
    if (status.ok()) {
      continue;
    }
    const PublicHttpError error = public_error_from_status(status);
    EXPECT_EQ(wire.error().http_status_code(), error.status_code);
    EXPECT_EQ(wire.error().type(), error.type);
    EXPECT_EQ(wire.error().code(), error.code);
    EXPECT_EQ(wire.error().message(), error.message);
    EXPECT_EQ(wire.error().retryable(), error.retryable);
    EXPECT_EQ(wire.error().has_param(), error.param.has_value());
    EXPECT_EQ(wire.error().param(), error.param.value_or(""));
    brpc::Controller controller;
    api_service::write_http_error(&controller, status);
    EXPECT_EQ(controller.http_response().status_code(),
              wire.error().http_status_code());
    EXPECT_EQ(
        nlohmann::json::parse(controller.response_attachment().to_string()),
        api_service::openai_error_payload(error));
  }
  EXPECT_FALSE(receiver.received.gens(statuses.size()).has_gen_status());
  server.Stop(0);
  server.Join();
}

template <typename CallType>
class PayloadService final : public APIServiceImpl<CallType> {
 public:
  PayloadService() : APIServiceImpl<CallType>({"test"}) {}

  void process_async_impl(std::shared_ptr<CallType> /*call*/) override {
    ++processed_;
  }

  int32_t processed() const { return processed_; }

 private:
  int32_t processed_ = 0;
};

TEST(RequestPayloadTest, InvalidLengthHeadersReturnHttp400WithoutDispatch) {
  struct InvalidHeaderCase {
    std::string infer_length;
    std::string content_length;
    std::string param;
  };
  const std::vector<InvalidHeaderCase> cases = {
      {"nonnumeric", "6", "Infer-Content-Length"},
      {"2x", "6", "Infer-Content-Length"},
      {"-1", "6", "Infer-Content-Length"},
      {"184467440737095516160", "6", "Infer-Content-Length"},
      {"7", "6", "Infer-Content-Length"},
      {"2", "7", "Content-Length"},
      {"2", "bad", "Content-Length"}};
  for (const InvalidHeaderCase& test_case : cases) {
    SCOPED_TRACE(test_case.infer_length + "/" + test_case.content_length);
    brpc::Controller controller;
    controller.http_request().SetHeader("Infer-Content-Length",
                                        test_case.infer_length);
    controller.http_request().SetHeader("Content-Length",
                                        test_case.content_length);
    controller.request_attachment().append("ab1234");
    proto::CompletionRequest request;
    proto::CompletionResponse response;
    int32_t done_count = 0;
    CountingClosure done(&done_count);
    PayloadService<CompletionCallForTest> service;

    {
      std::shared_ptr<CompletionCallForTest> call =
          std::make_shared<CompletionCallForTest>(&controller,
                                                  &done,
                                                  &request,
                                                  &response,
                                                  /*use_arena=*/true,
                                                  /*is_http_request=*/true);
      service.process_async(call);
      EXPECT_EQ(service.processed(), 0);
      EXPECT_EQ(controller.http_response().status_code(), 400);
      const nlohmann::json payload =
          nlohmann::json::parse(controller.response_attachment().to_string());
      EXPECT_EQ(payload["error"]["type"], "invalid_request_error");
      EXPECT_EQ(payload["error"]["code"], "invalid_parameter");
      EXPECT_EQ(payload["error"]["param"], test_case.param);
      EXPECT_EQ(done_count, 0);
    }
    EXPECT_EQ(done_count, 1);
  }
}

TEST(RequestPayloadTest, HttpAndTypedRpcPreserveBinaryPayload) {
  for (const bool is_http : {false, true}) {
    brpc::Controller controller;
    controller.http_request().SetHeader("Infer-Content-Length", "2");
    controller.http_request().SetHeader("Content-Length", "6");
    controller.request_attachment().append("ab1234");
    proto::CompletionRequest request;
    proto::CompletionResponse response;
    NoopClosure done;

    CompletionCallForTest call(&controller,
                               &done,
                               &request,
                               &response,
                               /*use_arena=*/true,
                               is_http);
    EXPECT_TRUE(call.request_payload_status().ok());
    EXPECT_EQ(call.take_request_iobuf().to_string(), "1234");
  }
}

TEST(RequestIdTest, HttpTraceLevelCapAppliesToHeaderAndTerminalTrace) {
  auto& config = ServiceConfig::get_instance();
  const auto previous = config.max_trace_level();
  SCOPE_GUARD([&] { config.max_trace_level(previous); });
  config.max_trace_level(2);
  brpc::Controller controller;
  controller.http_request().SetHeader("X-Trace-Level", "5");
  controller.http_request().SetHeader("X-Return-Trace", "true");
  proto::CompletionRequest input;
  proto::CompletionResponse output;
  NoopClosure done;
  CompletionCallForTest call(&controller,
                             &done,
                             &input,
                             &output,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);
  const auto* level = controller.http_response().GetHeader("X-Trace-Level");
  ASSERT_NE(level, nullptr);
  EXPECT_EQ(*level, "2");
  ASSERT_TRUE(call.observation_collector()->context().return_trace());
  RequestState state;
  state.prompt_tokens = {1};
  state.seq_capacity = 8;
  Request request("capped",
                  "",
                  "",
                  std::move(state),
                  "",
                  "",
                  nullptr,
                  call.observation_collector());
  EXPECT_FALSE(request.snapshot_engine_trace().has_value());
}

TEST(RequestIdTest, HeaderTakesPrecedenceOverBody) {
  brpc::Controller controller;
  controller.http_request().SetHeader("x-request-id", "header-id");
  proto::CompletionRequest request;
  request.set_x_request_id("body-id");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id(), "header-id");
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"), "header-id");
}

TEST(RequestIdTest, BodyIsUsedWhenHeaderIsMissing) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  request.set_x_request_id("body-id");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id(), "body-id");
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"), "body-id");

  proto::ChatRequest chat_request;
  chat_request.set_x_request_id("chat-body-id");
  EXPECT_EQ(request_body_x_request_id(&chat_request), "chat-body-id");

  proto::AnthropicMessagesRequest anthropic_request;
  anthropic_request.set_x_request_id("anthropic-body-id");
  EXPECT_EQ(request_body_x_request_id(&anthropic_request), "anthropic-body-id");
}

TEST(RequestIdTest, InvalidPrimaryHeaderFallsBackToSecondaryHeader) {
  brpc::Controller controller;
  controller.http_request().SetHeader("x-request-id", "invalid\r\nid");
  controller.http_request().SetHeader("x-ms-client-request-id", "fallback-id");
  proto::CompletionRequest request;
  request.set_x_request_id("body-id");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id(), "fallback-id");
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"),
            "fallback-id");
}

TEST(RequestIdTest, InvalidHeadersAreReplacedBeforeResponseHeader) {
  brpc::Controller controller;
  const std::string invalid_primary_id = "invalid\r\nprimary";
  const std::string invalid_secondary_id = "invalid\nsecondary";
  controller.http_request().SetHeader("x-request-id", invalid_primary_id);
  controller.http_request().SetHeader("x-ms-client-request-id",
                                      invalid_secondary_id);
  proto::CompletionRequest request;
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id().find("req-"), 0);
  EXPECT_NE(call.get_x_request_id(), invalid_primary_id);
  EXPECT_NE(call.get_x_request_id(), invalid_secondary_id);
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"),
            call.get_x_request_id());
}

TEST(RequestIdTest, BodyOverridesIdGeneratedBeforeParsing) {
  brpc::Controller controller;
  const std::string early_x_request_id =
      api_service::ensure_http_x_request_id(&controller);
  proto::CompletionRequest request;
  request.set_x_request_id("body-id");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_NE(early_x_request_id, "body-id");
  EXPECT_EQ(call.get_x_request_id(), "body-id");
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"), "body-id");
}

TEST(RequestIdTest, MissingIdIsGeneratedAndReturned) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id().find("req-"), 0);
  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"),
            call.get_x_request_id());
}

TEST(RequestIdTest, InvalidBodyIdIsReplacedBeforeResponseHeader) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  request.set_x_request_id("body-id\r\nx-injected: true");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true,
                             /*is_http_request=*/true);

  EXPECT_EQ(call.get_x_request_id().find("req-"), 0);
  EXPECT_EQ(call.get_x_request_id().find('\r'), std::string::npos);
  EXPECT_EQ(call.get_x_request_id().find('\n'), std::string::npos);
}

TEST(RequestIdTest, EnforcesLengthLimit) {
  EXPECT_TRUE(api_service::is_valid_x_request_id(std::string(256, 'a')));
  EXPECT_FALSE(api_service::is_valid_x_request_id(std::string(257, 'a')));
}

TEST(RequestIdTest, TypedCallUsesBodyIdWithoutHttpResponseHeader) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  request.set_x_request_id("typed-body-id");
  proto::CompletionResponse response;
  NoopClosure done;

  CompletionCallForTest call(&controller,
                             &done,
                             &request,
                             &response,
                             /*use_arena=*/true);

  EXPECT_EQ(call.get_x_request_id(), "typed-body-id");
  EXPECT_EQ(controller.http_response().GetHeader("x-request-id"), nullptr);
}

TEST(RequestIdTest, EarlyHttpIdSurvivesSetFailed) {
  brpc::Controller controller;
  const std::string x_request_id =
      api_service::ensure_http_x_request_id(&controller);

  controller.SetFailed("request failed before parsing");

  ASSERT_NE(controller.http_response().GetHeader("x-request-id"), nullptr);
  EXPECT_EQ(*controller.http_response().GetHeader("x-request-id"),
            x_request_id);
}

using CompletionStreamCall =
    StreamCall<proto::CompletionRequest, proto::CompletionResponse>;

class BufferedAttachment final : public brpc::ProgressiveAttachment {
 public:
  explicit BufferedAttachment(brpc::SocketUniquePtr& socket)
      : brpc::ProgressiveAttachment(socket, /*before_http_1_1=*/false) {}

  // Test-only brpc implementation dependency: force real Write() failure on
  // this socketless attachment. Revisit when upgrading brpc; no public
  // failure-injection hook is exposed by ProgressiveAttachment.
  void fail_writes() { _pause_from_mark_rpc_as_done = true; }
};

class TestableCompletionStreamCall final : public CompletionStreamCall {
 public:
  using CompletionStreamCall::abort_token_submission;
  using CompletionStreamCall::CompletionStreamCall;
  using CompletionStreamCall::start_stream;

  void use_buffered_stream() {
    // Accept real Write calls without requiring a live client socket.
    brpc::SocketUniquePtr socket;
    pa_.reset(new BufferedAttachment(socket));
    stream_started_ = true;
  }

  void fail_writes() {
    static_cast<BufferedAttachment*>(pa_.get())->fail_writes();
  }
};

class CallbackClosure final : public google::protobuf::Closure {
 public:
  explicit CallbackClosure(std::function<void()> callback)
      : callback_(std::move(callback)) {}

  void Run() override { callback_(); }

 private:
  std::function<void()> callback_;
};

class BlockingCancelController final : public brpc::Controller {
 public:
  bool IsCanceled() const override {
    std::unique_lock<std::mutex> lock(mutex_);
    checking_ = true;
    condition_.notify_all();
    condition_.wait(lock, [this] { return released_; });
    return false;
  }

  bool wait_for_check() {
    std::unique_lock<std::mutex> lock(mutex_);
    return condition_.wait_for(
        lock, std::chrono::seconds(5), [this] { return checking_; });
  }

  void release_check() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    condition_.notify_all();
  }

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable condition_;
  mutable bool checking_ = false;
  bool released_ = false;
};

void attach_http_socket(brpc::Controller& controller) {
  // These lifecycle tests do not dispatch through a server. Supply the HTTP
  // receiving socket that CreateProgressiveAttachment requires, using brpc's
  // protocol accessor only in the fixture; no production fallback is needed.
  brpc::SocketId id;
  ASSERT_EQ(brpc::Socket::Create(brpc::SocketOptions{}, &id), 0);
  brpc::SocketUniquePtr socket;
  ASSERT_EQ(brpc::Socket::Address(id, &socket), 0);
  brpc::ControllerPrivateAccessor accessor(&controller);
  accessor.set_request_protocol(brpc::PROTOCOL_HTTP).set_peer_id(id);
  accessor.move_in_server_receiving_sock(socket);
}

TEST(StreamCallTest, StreamStartWaitsForInFlightDisconnectCheck) {
  BlockingCancelController controller;
  attach_http_socket(controller);
  proto::CompletionRequest request;
  request.set_stream(true);
  proto::CompletionResponse response;
  std::promise<void> done_called;
  auto done_future = done_called.get_future();
  CallbackClosure done([&done_called] { done_called.set_value(); });
  TestableCompletionStreamCall call(&controller,
                                    &done,
                                    &request,
                                    &response,
                                    /*use_arena=*/true,
                                    /*is_http_request=*/true);

  bool disconnected = true;
  std::thread checker([&] { disconnected = call.is_disconnected(); });
  const bool checking = controller.wait_for_check();
  if (!checking) {
    controller.release_check();
    checker.join();
    FAIL() << "Disconnect check did not enter IsCanceled";
  }
  std::promise<void> starting;
  auto starting_future = starting.get_future();
  std::thread writer([&] {
    starting.set_value();
    // No SSE writes are needed to test the handoff synchronization.
    call.start_stream();
  });
  EXPECT_EQ(starting_future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_EQ(done_future.wait_for(std::chrono::milliseconds(100)),
            std::future_status::timeout);
  controller.release_check();
  checker.join();
  writer.join();

  EXPECT_FALSE(disconnected);
  EXPECT_EQ(done_future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  EXPECT_FALSE(call.is_disconnected());
}

TEST(StreamCallTest, DoneCanReleaseControllerAndReenterDisconnectCheck) {
  std::unique_ptr<brpc::Controller> controller =
      std::make_unique<brpc::Controller>();
  attach_http_socket(*controller);
  proto::CompletionRequest request;
  request.set_stream(true);
  proto::CompletionResponse response;
  TestableCompletionStreamCall* active_call = nullptr;
  int32_t done_count = 0;
  CallbackClosure done([&] {
    controller.reset();
    ++done_count;
    EXPECT_FALSE(active_call->is_disconnected());
  });
  {
    TestableCompletionStreamCall call(controller.get(),
                                      &done,
                                      &request,
                                      &response,
                                      /*use_arena=*/true,
                                      /*is_http_request=*/true);
    active_call = &call;
    call.start_stream();
    EXPECT_EQ(controller, nullptr);
    EXPECT_FALSE(call.is_disconnected());
    call.start_stream();
  }
  EXPECT_EQ(done_count, 1);
}

TEST(TokenSubmissionTest, AbortedAndFailedDeltasNeverLeak) {
  class ConnectedController final : public brpc::Controller {
   public:
    bool IsCanceled() const override { return false; }
  } controller;
  int32_t done_count = 0;
  CountingClosure done(&done_count);
  proto::CompletionRequest request;
  request.set_stream(true);
  proto::CompletionResponse response;
  {
    CompletionStreamCall call(&controller,
                              &done,
                              &request,
                              &response,
                              /*use_arena=*/true,
                              /*is_http_request=*/true);
    {
      auto submission = call.token_submission();
      response.add_choices()->set_text("partial-token-event");
      EXPECT_TRUE(call.write(response));
      EXPECT_TRUE(call.write(response));
    }
    auto empty = call.token_submission();
    EXPECT_TRUE(empty.commit());
    EXPECT_EQ(done_count, 0);
    auto submission = call.token_submission();
    EXPECT_TRUE(call.write(response));
    EXPECT_TRUE(call.finish_with_error(
        Status::invalid_parameter("invalid", "temperature")));
    EXPECT_FALSE(submission.commit());
    EXPECT_EQ(done_count, 0);
    EXPECT_EQ(controller.response_attachment().to_string().find(
                  "partial-token-event"),
              std::string::npos);
  }
  EXPECT_EQ(done_count, 1);
}

TEST(TokenSubmissionTest, ConfirmedDeltasSurviveALaterSequenceFailure) {
  for (const bool empty_text : {false, true}) {
    brpc::Controller controller;
    NoopClosure done;
    proto::CompletionRequest http_request;
    http_request.set_stream(true);
    proto::CompletionResponse response;
    TestableCompletionStreamCall call(&controller,
                                      &done,
                                      &http_request,
                                      &response,
                                      /*use_arena=*/true);
    call.use_buffered_stream();
    // The first delta may contain only confirmed tokens held back by decoding.
    RequestOutput output;
    output.outputs.resize(2);
    output.outputs[0].generated_token_count = 3;
    output.outputs[1].index = 1;
    output.outputs[1].generated_token_count = 2;
    OutputCallback callback = [&](const RequestOutput& delta) {
      delta.token_submission_tracked = true;
      for (const SequenceOutput& sequence : delta.outputs) {
        auto submission = call.token_submission();
        response.Clear();
        response.add_choices()->set_index(sequence.index);
        response.mutable_choices(0)->set_text("confirmed-token");
        if ((!empty_text || sequence.index != 0) && !call.write(response)) {
          return false;
        }
        if (!submission.commit()) {
          return false;
        }
        sequence.token_submission_confirmed = true;
        call.fail_writes();
      }
      return true;
    };
    RequestState state;
    state.prompt_tokens = {1};
    state.seq_capacity = 8;
    state.n = state.best_of = 2;
    state.logprobs = false;
    state.stream = true;
    state.output_func = callback;
    Request request("partial", "", "", std::move(state), "");
    request.record_token_admission();
    const double before = COUNTER_VALUE(request_output_tokens_total);
    const bool submitted = request.state().output_func(output);
    EXPECT_FALSE(submitted);
    EXPECT_TRUE(output.token_submission_tracked);
    EXPECT_TRUE(output.outputs[0].token_submission_confirmed);
    EXPECT_FALSE(output.outputs[1].token_submission_confirmed);
    request.record_token_output(output, submitted);
    EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total) - before, 3);
  }
}

TEST(TokenSubmissionTest, AbortedOwnerCannotAffectNewSubmission) {
  for (const bool commit_aborted : {false, true}) {
    SCOPED_TRACE(commit_aborted);
    brpc::Controller controller;
    NoopClosure done;
    proto::CompletionRequest request;
    request.set_stream(true);
    proto::CompletionResponse response;
    TestableCompletionStreamCall call(&controller,
                                      &done,
                                      &request,
                                      &response,
                                      /*use_arena=*/true);
    call.use_buffered_stream();
    std::optional<CompletionStreamCall::TokenSubmission> aborted;
    aborted.emplace(call);
    call.abort_token_submission();
    auto current = call.token_submission();
    response.add_choices()->set_text("new-submission");
    EXPECT_TRUE(call.write(response));
    if (commit_aborted) {
      EXPECT_FALSE(aborted->commit());
    }
    aborted.reset();
    call.fail_writes();
    // The new delta must still attempt Write, rather than accept an empty
    // buffer that the old owner's destructor or commit silently cleared.
    EXPECT_FALSE(current.commit());
    EXPECT_TRUE(call.is_disconnected());
  }
}

TEST(StreamCallTest, InvalidPayloadLengthRejectsBeforeOpeningSse) {
  brpc::Controller controller;
  controller.http_request().SetHeader("Infer-Content-Length", "not-a-number");
  controller.http_request().SetHeader("Content-Length", "2");
  controller.request_attachment().append("{}");
  int32_t done_count = 0;
  CountingClosure done(&done_count);
  proto::CompletionRequest request;
  request.set_stream(true);
  proto::CompletionResponse response;
  PayloadService<CompletionStreamCall> service;

  {
    std::shared_ptr<CompletionStreamCall> call =
        std::make_shared<CompletionStreamCall>(&controller,
                                               &done,
                                               &request,
                                               &response,
                                               /*use_arena=*/true,
                                               /*is_http_request=*/true);
    service.process_async(call);
    EXPECT_EQ(service.processed(), 0);
    EXPECT_EQ(controller.http_response().status_code(), 400);
    EXPECT_EQ(controller.http_response().content_type(),
              "application/json; charset=utf-8");
    const nlohmann::json payload =
        nlohmann::json::parse(controller.response_attachment().to_string());
    EXPECT_EQ(payload["error"]["param"], "Infer-Content-Length");
    EXPECT_EQ(done_count, 0);
  }

  EXPECT_EQ(done_count, 1);
}

class StreamTestService final : public proto::XllmAPIService {
 public:
  bool wait_held() {
    std::unique_lock<std::mutex> lock(mutex_);
    return changed_.wait_for(lock, std::chrono::seconds(5), [this] {
      return held_call_ != nullptr;
    });
  }

  bool observe_disconnect() {
    std::lock_guard<std::mutex> lock(mutex_);
    return held_call_ != nullptr && held_call_->is_disconnected();
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    changed_.notify_all();
  }

  void CompletionsHttp(google::protobuf::RpcController* controller,
                       const proto::HttpRequest* /*request*/,
                       proto::HttpResponse* /*response*/,
                       google::protobuf::Closure* done) override {
    brpc::ClosureGuard done_guard(done);
    auto* http_controller = static_cast<brpc::Controller*>(controller);
    const std::string mode = http_controller->request_attachment().to_string();
    if (mode == "usage") {
      write_usage<proto::CompletionRequest, proto::CompletionResponse>(
          http_controller, done_guard.release());
      return;
    }
    std::unique_ptr<proto::CompletionRequest> request =
        std::make_unique<proto::CompletionRequest>();
    request->set_stream(true);
    std::unique_ptr<proto::CompletionResponse> response =
        std::make_unique<proto::CompletionResponse>();
    StreamCall<proto::CompletionRequest, proto::CompletionResponse> call(
        http_controller,
        done_guard.release(),
        request.release(),
        response.release(),
        /*use_arena=*/false,
        /*is_http_request=*/true);

    const Status rejected =
        Status::invalid_parameter("invalid value", "temperature");
    if (mode == "hold" || mode == "hold_started") {
      if (mode == "hold_started") {
        proto::CompletionResponse chunk;
        chunk.set_id("held-chunk");
        EXPECT_TRUE(call.write(chunk));
      }
      {
        std::unique_lock<std::mutex> lock(mutex_);
        held_call_ = &call;
        changed_.notify_all();
        // No writes occur while held: disconnect polling must be independent
        // of the next model delta or SSE Write failure.
        changed_.wait(lock, [this] { return released_; });
        held_call_ = nullptr;
      }
      call.finish_with_error(StatusCode::CANCELLED, "Client disconnected.");
      return;
    }
    if (mode == "before") {
      call.finish_with_error(rejected);
      return;
    }
    if (mode == "concurrent") {
      std::atomic<bool> polling{true};
      bool disconnected = false;
      std::promise<void> checked;
      auto checked_future = checked.get_future();
      std::thread checker([&] {
        disconnected = call.is_disconnected();
        checked.set_value();
        while (polling.load(std::memory_order_acquire)) {
          disconnected = call.is_disconnected() || disconnected;
        }
      });
      EXPECT_EQ(checked_future.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
      proto::CompletionResponse chunk;
      chunk.set_id("concurrent-chunk");
      for (int32_t index = 0; index < 128; ++index) {
        EXPECT_TRUE(call.write(chunk));
      }
      EXPECT_TRUE(call.finish());
      polling.store(false, std::memory_order_release);
      checker.join();
      EXPECT_FALSE(disconnected);
      return;
    }
    proto::CompletionResponse chunk;
    chunk.set_id("test-chunk");
    if (call.write(chunk)) {
      if (mode == "after") {
        call.finish_with_error(rejected);
        EXPECT_FALSE(call.write(chunk));
        EXPECT_FALSE(call.finish_with_error(rejected));
        call.finish();
      } else {
        call.finish();
        call.finish();
        EXPECT_FALSE(call.write(chunk));
        EXPECT_FALSE(call.finish_with_error(rejected));
      }
    }
  }

  void ChatCompletionsHttp(google::protobuf::RpcController* controller,
                           const proto::HttpRequest* /*request*/,
                           proto::HttpResponse* /*response*/,
                           google::protobuf::Closure* done) override {
    write_usage<proto::ChatRequest, proto::ChatResponse>(
        static_cast<brpc::Controller*>(controller), done);
  }

 private:
  template <typename Request, typename Response>
  static void write_usage(brpc::Controller* controller,
                          google::protobuf::Closure* done) {
    constexpr bool kChat = std::is_same_v<Request, proto::ChatRequest>;
    Request request;
    request.set_stream(true);
    Response response;
    response.set_id(kChat ? "chatcmpl_usage" : "cmpl_usage");
    response.set_object(kChat ? "chat.completion.chunk" : "text_completion");
    response.set_created(kChat ? 456 : 123);
    response.set_model("test_model");
    Usage usage;
    usage.num_prompt_tokens = kChat ? 64 : 1024;
    usage.num_generated_tokens = kChat ? 8 : 32;
    usage.num_total_tokens = kChat ? 72 : 1056;
    usage.num_cached_tokens = kChat ? 0 : 512;
    api_service::set_proto_usage(response.mutable_usage(), usage);
    StreamCall<Request, Response> call(controller,
                                       done,
                                       &request,
                                       &response,
                                       /*use_arena=*/true,
                                       /*is_http_request=*/true);
    EXPECT_TRUE(call.write(response));
    EXPECT_TRUE(call.write(response, /*empty_array_field=*/"choices"));
    EXPECT_TRUE(call.finish());
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  CompletionStreamCall* held_call_ = nullptr;  // Guarded by mutex_.
  bool released_ = false;
};

class StreamHttpTest : public ::testing::Test {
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
    service_.release();
    server_.Stop(0);
    server_.Join();
  }

  void send(brpc::Controller* controller,
            const std::string& path = "/v1/completions") {
    controller->http_request().uri() = path;
    controller->http_request().set_method(brpc::HTTP_METHOD_POST);
    channel_.CallMethod(nullptr, controller, nullptr, nullptr, nullptr);
  }

  void check_socket_disconnect(bool started, bool reset) {
    butil::fd_guard client(socket(AF_INET, SOCK_STREAM, 0));
    ASSERT_GE(static_cast<int32_t>(client), 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(server_.listen_address().port);
    ASSERT_EQ(
        connect(client, reinterpret_cast<sockaddr*>(&address), sizeof(address)),
        0);
    const std::string body = started ? "hold_started" : "hold";
    const std::string wire =
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    ASSERT_EQ(::send(client, wire.data(), wire.size(), MSG_NOSIGNAL),
              static_cast<ssize_t>(wire.size()));
    ASSERT_TRUE(service_.wait_held());
    pollfd readable{client, POLLIN, 0};
    if (started) {
      ASSERT_EQ(poll(&readable, /*nfds=*/1, /*timeout=*/5000), 1);
      char buffer[4096];
      const ssize_t size = recv(client, buffer, sizeof(buffer), 0);
      ASSERT_GT(size, 0);
      EXPECT_NE(
          std::string(buffer, static_cast<size_t>(size)).find("HTTP/1.1 200"),
          std::string::npos);
    } else {
      EXPECT_EQ(poll(&readable, /*nfds=*/1, /*timeout=*/0), 0);
    }
    EXPECT_FALSE(service_.observe_disconnect());
    if (reset) {
      linger reset_option{1, 0};
      ASSERT_EQ(setsockopt(client,
                           SOL_SOCKET,
                           SO_LINGER,
                           &reset_option,
                           sizeof(reset_option)),
                0);
    } else {
      ASSERT_EQ(shutdown(client, SHUT_RDWR), 0);
    }
    client.reset(-1);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool disconnected = service_.observe_disconnect();
    while (!disconnected && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      disconnected = service_.observe_disconnect();
    }
    EXPECT_TRUE(disconnected);
    // Idempotent polling before releasing the held call; still no SSE writes.
    EXPECT_TRUE(service_.observe_disconnect());
  }

  void expect_usage_frames(const brpc::Controller& controller,
                           const nlohmann::json& expected) {
    ASSERT_FALSE(controller.Failed()) << controller.ErrorText();
    ASSERT_EQ(controller.http_response().status_code(), 200);
    EXPECT_EQ(controller.http_response().content_type(),
              "text/event-stream; charset=utf-8");
    std::string body = controller.response_attachment().to_string();
    std::vector<nlohmann::json> frames;
    frames.reserve(2);
    for (int32_t index = 0; index < 2; ++index) {
      ASSERT_EQ(body.find("data: "), 0u);
      const size_t end = body.find("\n\n");
      ASSERT_NE(end, std::string::npos);
      frames.emplace_back(nlohmann::json::parse(body.substr(6, end - 6)));
      body.erase(0, end + 2);
    }
    EXPECT_EQ(body, "data: [DONE]\n\n");
    EXPECT_EQ(frames.front(), expected);
    nlohmann::json with_choices = expected;
    with_choices["choices"] = nlohmann::json::array();
    EXPECT_EQ(frames.back(), with_choices);
  }

 private:
  StreamTestService service_;
  brpc::Server server_;
  brpc::Channel channel_;
};

TEST_F(StreamHttpTest, CompletionUsageChunkKeepsEmptyChoices) {
  brpc::Controller controller;
  controller.request_attachment().append("usage");
  send(&controller);
  expect_usage_frames(controller,
                      {{"id", "cmpl_usage"},
                       {"object", "text_completion"},
                       {"created", 123},
                       {"model", "test_model"},
                       {"usage",
                        {{"prompt_tokens", 1024},
                         {"completion_tokens", 32},
                         {"total_tokens", 1056},
                         {"prompt_tokens_details",
                          {{"cached_tokens", 512}, {"audio_tokens", 0}}},
                         {"completion_tokens_details",
                          {{"reasoning_tokens", 0}, {"audio_tokens", 0}}}}}});
}

TEST_F(StreamHttpTest, ChatUsageChunkKeepsEmptyChoices) {
  brpc::Controller controller;
  send(&controller, "/v1/chat/completions");
  expect_usage_frames(
      controller,
      {{"id", "chatcmpl_usage"},
       {"object", "chat.completion.chunk"},
       {"created", 456},
       {"model", "test_model"},
       {"usage",
        {{"prompt_tokens", 64},
         {"completion_tokens", 8},
         {"total_tokens", 72},
         {"prompt_tokens_details", {{"cached_tokens", 0}, {"audio_tokens", 0}}},
         {"completion_tokens_details",
          {{"reasoning_tokens", 0}, {"audio_tokens", 0}}}}}});
}

TEST_F(StreamHttpTest, SocketCloseBeforeSseIsDetectedWithoutWrites) {
  check_socket_disconnect(/*started=*/false, /*reset=*/false);
}

TEST_F(StreamHttpTest, SocketCloseAfterSseIsDetectedWithoutWrites) {
  check_socket_disconnect(/*started=*/true, /*reset=*/false);
}

TEST_F(StreamHttpTest, SocketResetBeforeSseIsDetectedWithoutWrites) {
  check_socket_disconnect(/*started=*/false, /*reset=*/true);
}

TEST_F(StreamHttpTest, SocketResetAfterSseIsDetectedWithoutWrites) {
  check_socket_disconnect(/*started=*/true, /*reset=*/true);
}

TEST_F(StreamHttpTest, SuccessfulStreamStillEndsWithDone) {
  const double successes = COUNTER_VALUE(server_request_total_ok);
  const double failures = COUNTER_VALUE(server_request_total_fail);
  const double terminal_successes = MULTI_COUNTER_api_request_terminal_total
                                        .get_stats(/*labels=*/{"success"})
                                        ->get_value();
  brpc::Controller controller;
  send(&controller);

  EXPECT_EQ(controller.http_response().status_code(), 200);
  EXPECT_EQ(controller.http_response().content_type(),
            "text/event-stream; charset=utf-8");
  const std::string body = controller.response_attachment().to_string();
  EXPECT_NE(body.find("\"test-chunk\""), std::string::npos);
  EXPECT_NE(body.find("data: [DONE]\n\n"), std::string::npos);
  EXPECT_EQ(body.find("data: [DONE]\n\n"), body.rfind("data: [DONE]\n\n"));
  EXPECT_EQ(body.find("rate_limit_exceeded"), std::string::npos);
  EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes + 1);
  EXPECT_EQ(COUNTER_VALUE(server_request_total_fail), failures);
  EXPECT_EQ(MULTI_COUNTER_api_request_terminal_total
                .get_stats(/*labels=*/{"success"})
                ->get_value(),
            terminal_successes + 1);
}

TEST_F(StreamHttpTest, DisconnectPollingCanOverlapStreamWrites) {
  brpc::Controller controller;
  controller.request_attachment().append("concurrent");
  send(&controller);

  EXPECT_FALSE(controller.Failed());
  EXPECT_EQ(controller.http_response().status_code(), 200);
  EXPECT_EQ(controller.http_response().content_type(),
            "text/event-stream; charset=utf-8");
  const std::string body = controller.response_attachment().to_string();
  EXPECT_NE(body.find("\"concurrent-chunk\""), std::string::npos);
  EXPECT_NE(body.find("data: [DONE]\n\n"), std::string::npos);
}

TEST_F(StreamHttpTest, ErrorPreservesResponseCommitState) {
  for (const std::string& mode : {"before", "after"}) {
    const double successes = COUNTER_VALUE(server_request_total_ok);
    const double failures = COUNTER_VALUE(server_request_total_fail);
    const double invalid_requests =
        MULTI_COUNTER_api_request_terminal_total
            .get_stats(/*labels=*/{"invalid_request"})
            ->get_value();
    brpc::Controller controller;
    controller.request_attachment().append(mode);
    send(&controller);
    const bool started = mode == "after";
    EXPECT_EQ(controller.http_response().status_code(), started ? 200 : 400);
    const std::string body = controller.response_attachment().to_string();
    EXPECT_NE(body.find("invalid_parameter"), std::string::npos);
    EXPECT_EQ(body.find("invalid_parameter"), body.rfind("invalid_parameter"));
    EXPECT_NE(body.find("temperature"), std::string::npos);
    EXPECT_EQ(body.find("data: [DONE]") != std::string::npos, started);
    EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes);
    EXPECT_EQ(COUNTER_VALUE(server_request_total_fail), failures + 1);
    EXPECT_EQ(MULTI_COUNTER_api_request_terminal_total
                  .get_stats(/*labels=*/{"invalid_request"})
                  ->get_value(),
              invalid_requests + 1);
  }
}

TEST(RequestMetricsTest, HandoffDoesNotCountAsCompletion) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  proto::CompletionResponse response;
  NoopClosure done;
  const double successes = COUNTER_VALUE(server_request_total_ok);
  const double failures = COUNTER_VALUE(server_request_total_fail);
  const double unavailable = MULTI_COUNTER_api_request_terminal_total
                                 .get_stats(/*labels=*/{"unavailable"})
                                 ->get_value();
  {
    ClosureGuard guard(
        &done,
        [](void* /*unused*/) { request_in_metric("test"); },
        [&controller](void*) { request_out_metric(&controller); });
    CompletionCallForTest call(&controller,
                               guard.release(),
                               &request,
                               &response,
                               /*use_arena=*/true,
                               /*is_http_request=*/true);
    EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes);
    call.finish_with_error(StatusCode::UNAVAILABLE, "backend unavailable");
  }
  EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes);
  EXPECT_EQ(COUNTER_VALUE(server_request_total_fail), failures + 1);
  EXPECT_EQ(MULTI_COUNTER_api_request_terminal_total
                .get_stats(/*labels=*/{"unavailable"})
                ->get_value(),
            unavailable + 1);
}

TEST(RequestMetricsTest, EarlyHttpErrorIsNotSuccessful) {
  brpc::Controller controller;
  NoopClosure done;
  const double successes = COUNTER_VALUE(server_request_total_ok);
  const double failures = COUNTER_VALUE(server_request_total_fail);
  {
    ClosureGuard guard(
        &done,
        [](void* /*unused*/) { request_in_metric("test"); },
        [&controller](void*) { request_out_metric(&controller); });
    api_service::write_bad_request(&controller, "invalid request");
  }
  EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes);
  EXPECT_EQ(COUNTER_VALUE(server_request_total_fail), failures + 1);
}

TEST(RequestMetricsTest, UnfinishedResponseIsNotSuccessful) {
  brpc::Controller controller;
  proto::CompletionRequest request;
  proto::CompletionResponse response;
  NoopClosure done;
  const double successes = COUNTER_VALUE(server_request_total_ok);
  const double failures = COUNTER_VALUE(server_request_total_fail);
  {
    CompletionCallForTest call(&controller,
                               &done,
                               &request,
                               &response,
                               /*use_arena=*/true,
                               /*is_http_request=*/true);
  }
  EXPECT_EQ(COUNTER_VALUE(server_request_total_ok), successes);
  EXPECT_EQ(COUNTER_VALUE(server_request_total_fail), failures + 1);
}

}  // namespace
}  // namespace xllm
