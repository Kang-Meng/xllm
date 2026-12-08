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

#include "api_service/call.h"

#include <utility>

#include "api_service/http_request_body.h"
#include "api_service/request_id.h"
#include "api_service/rpc_request_metrics.h"
#include "core/common/constants.h"
#include "core/common/metrics.h"
#include "core/framework/config/service_config.h"
#include "core/util/verbose_trace_logger.h"

namespace xllm {

std::shared_ptr<RequestObservationCollector> resolve_ingress_observation(
    std::optional<proto::RequestObservationContext> wire_context,
    const brpc::Controller* controller,
    bool trust_wire_context,
    uint32_t max_trace_level) {
  auto collector = RequestObservationCollector::resolve(
      std::move(wire_context), controller, trust_wire_context, max_trace_level);
  record_request_observation_debug_level(collector->context().trace_level());
  return collector;
}

void Call::record_error(Status status) {
  request_timing_->update_from_finished_request(/*generation_complete=*/false);
  response_complete_ = false;
  error_status_ = std::move(status);
  // RateLimiter counts admission rejections; rendering the error must not
  // count the same request again.
}

void Call::record_result(bool connected,
                         bool stream_disconnected,
                         bool controller_released) const {
  // Only the shared RequestTiming is updated; Call's members remain unchanged.
  // API validation failures and disconnects may never reach a Request. A
  // successful PD-prefill response, however, is not generation completion.
  if (!response_complete_ || !connected || stream_disconnected) {
    request_timing_->update_from_finished_request(
        /*generation_complete=*/false);
  }
  if (response_complete_ && connected) {
    COUNTER_INC(server_request_total_ok);
  } else {
    COUNTER_INC(server_request_total_fail);
  }
  record_api_request_terminal(
      controller_,
      response_complete_ && connected,
      error_status_ ? &*error_status_ : nullptr,
      stream_disconnected,
      x_request_id_,
      controller_released,
      // The join key back to request_received and to the request-level
      // summary; both are written by different sinks, so the uid is what ties
      // them together.
      observation_collector_ != nullptr
          ? observation_collector_->context().correlation().request_uid()
          : std::string{});
}

Call::Call(brpc::Controller* controller,
           std::string body_x_request_id,
           bool is_http_request,
           std::optional<proto::RequestObservationContext>
               wire_observation_context)
    : controller_(controller) {
  init(std::move(body_x_request_id),
       is_http_request,
       std::move(wire_observation_context));
}

void Call::init(std::string body_x_request_id,
                bool is_http_request,
                std::optional<proto::RequestObservationContext>
                    wire_observation_context) {
  is_http_request_ = is_http_request;
  if (controller_->http_request().GetHeader("x-request-time")) {
    x_request_time_ = *controller_->http_request().GetHeader("x-request-time");
  } else if (controller_->http_request().GetHeader("x-request-timems")) {
    x_request_time_ =
        *controller_->http_request().GetHeader("x-request-timems");
  }

  x_request_id_ =
      api_service::resolve_x_request_id(controller_, body_x_request_id);
  // Trust the Service RPC context. Direct HTTP bodies are client-controlled.
  observation_collector_ = resolve_ingress_observation(
      std::move(wire_observation_context),
      controller_,
      /*trust_wire_context=*/!is_http_request,
      /*max_trace_level=*/ServiceConfig::get_instance().max_trace_level());
  if (is_http_request) {
    controller_->http_response().SetHeader("x-request-id", x_request_id_);
    controller_->http_response().SetHeader(
        "x-request-uid",
        observation_collector_->context().correlation().request_uid());
    controller_->http_response().SetHeader(
        "X-Debug-Level",
        std::to_string(observation_collector_->context().trace_level()));
    controller_->http_response().SetHeader(
        "X-Trace-Level",
        std::to_string(observation_collector_->context().trace_level()));
  }

  // request_uid/trace_id make this line joinable with the batch step traces
  // and with the request-level summary; without them the chain could only be
  // rebuilt from the response headers.
  XLLM_VERBOSE_TRACE()
      << "event=request_received x-request-id=" << TraceLogField{x_request_id_}
      << " request_uid="
      << TraceLogField{observation_collector_->context()
                           .correlation()
                           .request_uid()}
      << " trace_id="
      << TraceLogField{observation_collector_->context()
                           .correlation()
                           .trace_id()}
      << " trace_level="
      << static_cast<uint64_t>(observation_collector_->context().trace_level())
      << " path=" << TraceLogField{controller_->http_request().uri().path()};

  init_request_payload();
  // Payload parsing runs after the received event above, so its failure needs
  // its own line; otherwise the request just stops appearing in the trace.
  if (!request_payload_status_.ok()) {
    XLLM_VERBOSE_TRACE() << "event=request_payload_failed x-request-id="
                         << TraceLogField{x_request_id_} << " request_uid="
                         << TraceLogField{observation_collector_->context()
                                              .correlation()
                                              .request_uid()}
                         << " error="
                         << TraceLogField{request_payload_status_.message()};
  }
}

void Call::init_request_payload() {
  request_payload_.clear();
  auto [status, json_size] = api_service::http_json_body_length(*controller_);
  request_payload_status_ = std::move(status);
  if (!request_payload_status_.ok()) {
    return;
  }
  const size_t payload_size =
      controller_->request_attachment().size() - json_size;
  const size_t appended = controller_->request_attachment().append_to(
      &request_payload_, payload_size, json_size);
  if (appended != payload_size) {
    request_payload_.clear();
    request_payload_status_ = Status::invalid_parameter(
        "Failed to read the binary request payload.", kInferContentLength);
  }
}

}  // namespace xllm
