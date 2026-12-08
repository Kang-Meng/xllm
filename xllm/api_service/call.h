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

#pragma once

#include <brpc/controller.h>
#include <butil/iobuf.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "core/common/types.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/framework/request/request_timing.h"
#include "observability.pb.h"

namespace xllm {

template <typename Request>
std::string request_body_x_request_id(const Request* request) {
  if constexpr (requires(const Request& value) {
                  value.has_x_request_id();
                  value.x_request_id();
                }) {
    if (request != nullptr && request->has_x_request_id()) {
      return request->x_request_id();
    }
  }
  return "";
}

// The same request proto carries trusted Service context or untrusted HTTP
// input. The ingress path selects the trust policy.
template <typename Request>
std::optional<proto::RequestObservationContext>
request_body_observation_context(const Request* request) {
  if constexpr (requires(const Request& value) {
                  value.has_observation_context();
                  value.observation_context();
                }) {
    if (request != nullptr && request->has_observation_context()) {
      return request->observation_context();
    }
  }
  return std::nullopt;
}

// Resolve and count a request once at its API ingress. Internal P/D handoff
// uses the collector's plain resolve() and does not count another ingress.
std::shared_ptr<RequestObservationCollector> resolve_ingress_observation(
    std::optional<proto::RequestObservationContext> wire_context,
    const brpc::Controller* controller,
    bool trust_wire_context = true,
    uint32_t max_trace_level = 2);

class Call {
 public:
  Call(brpc::Controller* controller,
       std::string body_x_request_id = "",
       bool is_http_request = false,
       std::optional<proto::RequestObservationContext>
           wire_observation_context = std::nullopt);
  virtual ~Call() = default;

  const std::string& get_x_request_id() const { return x_request_id_; }
  const std::string& get_x_request_time() const { return x_request_time_; }
  const std::shared_ptr<RequestTiming>& request_timing() const {
    return request_timing_;
  }
  const std::shared_ptr<RequestObservationCollector>& observation_collector()
      const {
    return observation_collector_;
  }
  void note_first_content_token(
      RequestTiming::TimePoint content_time = RequestTiming::Clock::now()) {
    request_timing_->record_first_content_token(content_time);
  }
  std::optional<RequestTiming::TimePoint> first_content_token_time() const {
    return request_timing_->first_content_time();
  }
  const Status& request_payload_status() const {
    return request_payload_status_;
  }

  butil::IOBuf take_request_iobuf() {
    return butil::IOBuf(request_payload_.movable());
  }
  void init_request_payload();

  // Sets the payload for handlers.
  void set_request_payload(butil::IOBuf payload) {
    request_payload_ = std::move(payload);
  }

  virtual bool is_disconnected() const = 0;

  bool has_response_error() const { return error_status_.has_value(); }

 protected:
  void init(
      std::string body_x_request_id,
      bool is_http_request,
      std::optional<proto::RequestObservationContext> wire_observation_context);
  void record_result(bool connected,
                     bool stream_disconnected = false,
                     bool controller_released = false) const;
  void record_error(Status status);

 protected:
  brpc::Controller* controller_;

  bool is_http_request_ = false;
  bool response_complete_ = false;

  std::string x_request_id_;
  std::string x_request_time_;

  butil::IOBuf request_payload_;
  Status request_payload_status_;
  std::optional<Status> error_status_;
  std::shared_ptr<RequestTiming> request_timing_ =
      std::make_shared<RequestTiming>();
  std::shared_ptr<RequestObservationCollector> observation_collector_;
};

}  // namespace xllm
