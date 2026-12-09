/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "api_service/chat_service_impl.h"

#include <absl/strings/escaping.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>
#include <google/protobuf/util/json_util.h>
#include <torch/torch.h>

#include <boost/algorithm/string.hpp>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_set>

#include "api_service/mm_service_utils.h"
#include "api_service/per_request_metrics.h"
#include "api_service/request_admission.h"
#include "api_service/serving_mode.h"
#include "api_service/stream_output_parser.h"
#include "api_service/tool_parser_request_params.h"
#include "api_service/utils.h"
#include "core/common/instance_name.h"
#include "core/common/types.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/service_config.h"
#include "core/framework/lora/lora_runtime.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/request_params.h"
#include "core/framework/request/request_timing.h"
#include "core/runtime/xservice_client.h"
#include "core/util/binary_payload.h"
#include "core/util/scope_guard.h"
#include "core/util/utils.h"
#include "core/util/uuid.h"

#ifdef unlikely
#undef unlikely
#endif
#define unlikely(x) __builtin_expect(!!(x), 0)

namespace xllm {
namespace {

void set_logprobs(proto::ChatChoice* choice,
                  const std::optional<std::vector<LogProb>>& logprobs) {
  if (!logprobs.has_value() || logprobs.value().empty()) {
    return;
  }

  auto* proto_logprobs = choice->mutable_logprobs();
  proto_logprobs->mutable_content()->Reserve(logprobs.value().size());
  for (const auto& logprob : logprobs.value()) {
    auto* logprob_proto = proto_logprobs->add_content();
    logprob_proto->set_token(logprob.token);
    logprob_proto->set_token_id(logprob.token_id);
    logprob_proto->set_logprob(logprob.logprob);

    if (logprob.top_logprobs.has_value()) {
      for (const auto& top_logprob : logprob.top_logprobs.value()) {
        auto* top_logprob_proto = logprob_proto->add_top_logprobs();
        top_logprob_proto->set_token(top_logprob.token);
        top_logprob_proto->set_token_id(top_logprob.token_id);
        top_logprob_proto->set_logprob(top_logprob.logprob);
      }
    }
  }
}

template <typename ChatCall>
bool send_tool_call_chunk(std::shared_ptr<ChatCall> call,
                          size_t index,
                          const std::string& tool_call_id,
                          const std::string& function_name,
                          const std::string& arguments,
                          int tool_index,
                          const std::string& request_id,
                          int64_t created_time,
                          const std::string& model) {
  auto& response = call->response();
  response.Clear();
  response.set_object("chat.completion.chunk");
  response.set_id(request_id);
  response.set_created(created_time);
  response.set_model(model);

  auto* choice = response.add_choices();
  choice->set_index(index);
  auto* delta = choice->mutable_delta();

  auto* tool_call = delta->add_tool_calls();
  if (!tool_call_id.empty()) {
    tool_call->set_id(tool_call_id);
  }
  tool_call->set_index(tool_index);
  tool_call->set_type("function");

  auto* function = tool_call->mutable_function();
  if (!function_name.empty()) {
    function->set_name(function_name);
  }
  if (!arguments.empty()) {
    function->set_arguments(arguments);
  }

  return call->write(response);
}

template <typename ChatCall>
bool send_normal_text_chunk(
    std::shared_ptr<ChatCall> call,
    size_t index,
    const std::string& content,
    const std::string& request_id,
    int64_t created_time,
    const std::string& model,
    const std::optional<std::vector<LogProb>>& logprobs = std::nullopt) {
  auto& response = call->response();
  response.Clear();
  response.set_object("chat.completion.chunk");
  response.set_id(request_id);
  response.set_created(created_time);
  response.set_model(model);

  auto* choice = response.add_choices();
  choice->set_index(index);
  auto* delta = choice->mutable_delta();
  delta->set_content(content);
  set_logprobs(choice, logprobs);

  return call->write(response);
}

template <typename ChatCall>
bool send_reasoning_text_chunk(std::shared_ptr<ChatCall> call,
                               size_t index,
                               const std::string& content,
                               const std::string& request_id,
                               int64_t created_time,
                               const std::string& model) {
  auto& response = call->response();
  response.Clear();
  response.set_object("chat.completion.chunk");
  response.set_id(request_id);
  response.set_created(created_time);
  response.set_model(model);

  auto* choice = response.add_choices();
  choice->set_index(index);
  auto* delta = choice->mutable_delta();
  delta->set_reasoning_content(content);

  return call->write(response);
}

template <typename ChatCall>
bool process_tool_call_stream(std::shared_ptr<ChatCall> call,
                              std::shared_ptr<StreamOutputParser> stream_parser,
                              size_t index,
                              const std::string& delta,
                              RequestTiming::TimePoint content_time,
                              const std::string& request_id,
                              int64_t created_time,
                              const std::string& model) {
  auto* parser = stream_parser->get_tool_call_parser(index);
  if (!parser) {
    return true;
  }

  auto parse_result = parser->parse_streaming_increment(delta);

  if (!parse_result.normal_text.empty()) {
    call->note_first_content_token(content_time);
    if (!send_normal_text_chunk(call,
                                index,
                                parse_result.normal_text,
                                request_id,
                                created_time,
                                model)) {
      return false;
    }
  }

  for (const auto& call_item : parse_result.calls) {
    stream_parser->set_has_tool_call(index, true);

    std::string tool_call_id;
    std::string function_name;

    if (call_item.name.has_value()) {
      tool_call_id = function_call::utils::generate_tool_call_id();
      function_name = call_item.name.value();
    }

    if (!send_tool_call_chunk(call,
                              index,
                              tool_call_id,
                              function_name,
                              call_item.parameters,
                              call_item.tool_index,
                              request_id,
                              created_time,
                              model)) {
      return false;
    }
  }

  return true;
}

template <typename ChatCall>
bool send_delta_to_client_brpc(
    std::shared_ptr<ChatCall> call,
    bool include_usage,
    std::unordered_set<size_t>* first_message_sent,
    const std::string& request_id,
    int64_t created_time,
    const std::string& model,
    const RequestOutput& output,
    std::shared_ptr<StreamOutputParser> stream_parser = nullptr) {
  auto& response = call->response();
  output.token_submission_tracked = true;

  if (stream_parser && output.outputs.size() > 0) {
    stream_parser->check_resize_for_index(output.outputs.size() - 1);
  }
  // send delta to client
  for (const auto& seq_output : output.outputs) {
    auto submission = call->token_submission();
    // Writes stage SSE here; checks still catch serialization/closed-stream
    // failures. Transport submission is acknowledged only by commit().
    const auto& index = seq_output.index;
    std::string cur_text = seq_output.text;

    if (first_message_sent->find(index) == first_message_sent->end()) {
      response.Clear();
      response.set_object("chat.completion.chunk");
      response.set_id(request_id);
      response.set_created(created_time);
      response.set_model(model);
      auto* choice = response.add_choices();
      choice->set_index(index);
      auto* message = choice->mutable_delta();
      message->set_role("assistant");
      message->set_content("");
      first_message_sent->insert(index);
      if (!call->write(response)) {
        return false;
      }
    }

    // Handle reasoning text
    if (!cur_text.empty()) {
      if (stream_parser && stream_parser->is_reasoning()) {
        auto parser = stream_parser->get_reasoning_parser(index);
        auto result = parser->parse_stream_chunk(cur_text);
        if (result.normal_text.has_value()) {
          cur_text = result.normal_text.value();
        } else {
          cur_text = "";
        }
        if (result.reasoning_text.has_value()) {
          if (!send_reasoning_text_chunk(call,
                                         index,
                                         result.reasoning_text.value(),
                                         request_id,
                                         created_time,
                                         model)) {
            return false;
          }
        }
      }
    }

    if (!cur_text.empty()) {
      // Handle tool call text
      if (stream_parser && stream_parser->is_tool_call()) {
        if (!process_tool_call_stream(call,
                                      stream_parser,
                                      index,
                                      cur_text,
                                      seq_output.core_output_time.value_or(
                                          RequestTiming::Clock::now()),
                                      request_id,
                                      created_time,
                                      model)) {
          return false;
        }
      } else {
        call->note_first_content_token(
            seq_output.core_output_time.value_or(RequestTiming::Clock::now()));
        if (!send_normal_text_chunk(call,
                                    index,
                                    cur_text,
                                    request_id,
                                    created_time,
                                    model,
                                    seq_output.logprobs)) {
          return false;
        }
      }
    }

    // Token metadata is independent of decoded/parser-visible text. Emit it
    // even while byte fallback, stop suppression or a parser buffers text.
    if (seq_output.logprobs.has_value() && !seq_output.logprobs->empty() &&
        (cur_text.empty() ||
         (stream_parser && stream_parser->is_tool_call()))) {
      if (!send_normal_text_chunk(call,
                                  index,
                                  /*content=*/"",
                                  request_id,
                                  created_time,
                                  model,
                                  seq_output.logprobs)) {
        return false;
      }
    }

    if (!submission.commit()) {
      return false;
    }
    seq_output.token_submission_confirmed = true;

    // Handle finish reason
    if (seq_output.finish_reason.has_value()) {
      auto send_tool_args = [&](const std::string& arguments, int tool_index) {
        return send_tool_call_chunk(call,
                                    index,
                                    "",
                                    "",
                                    arguments,
                                    tool_index,
                                    request_id,
                                    created_time,
                                    model);
      };
      auto send_text = [&](const std::string& text, int) {
        return send_normal_text_chunk(
            call, index, text, request_id, created_time, model);
      };
      if (!api_service::flush_tool_output_before_pending_text(
              stream_parser, index, send_tool_args, send_text)) {
        return false;
      }

      response.Clear();
      response.set_object("chat.completion.chunk");
      response.set_id(request_id);
      response.set_created(created_time);
      response.set_model(model);
      auto* choice = response.add_choices();
      choice->set_index(index);
      choice->mutable_delta();

      if (stream_parser && stream_parser->get_has_tool_call(index) &&
          seq_output.finish_reason.value() == "stop") {
        choice->set_finish_reason("tool_calls");
      } else {
        choice->set_finish_reason(std::move(seq_output.finish_reason.value()));
      }

      if (!call->write(response)) {
        return false;
      }
    }
  }

  const bool write_trace = output.finished && output.engine_trace.has_value();
  if ((include_usage && output.usage.has_value()) || write_trace) {
    response.Clear();
    response.set_object("chat.completion.chunk");
    response.set_id(request_id);
    response.set_created(created_time);
    response.set_model(model);
    if (include_usage && output.usage.has_value()) {
      api_service::set_proto_usage(response.mutable_usage(), *output.usage);
    }
    if (write_trace) {
      api_service::set_response_trace(response.mutable_xllm_trace(), output);
    }
    api_service::attach_per_request_metrics(
        &response, output, call->first_content_token_time());
    if (!call->write(response, /*empty_array_field=*/"choices")) {
      return false;
    }
  }

  if (output.finished || output.cancelled) {
    response.Clear();
    return call->finish();
  }
  return true;
}

template <typename ChatCall>
bool send_result_to_client_brpc(std::shared_ptr<ChatCall> call,
                                const std::string& request_id,
                                int64_t created_time,
                                const std::string& model,
                                const RequestOutput& req_output,
                                const std::string& tool_call_parser_format = "",
                                const std::string& reasoning_parser_format = "",
                                bool is_force_reasoning = false,
                                const std::vector<xllm::JsonTool>& tools = {}) {
  auto& response = call->response();
  response.set_object("chat.completion");
  response.set_id(request_id);
  response.set_created(created_time);
  response.set_model(model);

  response.mutable_choices()->Reserve(req_output.outputs.size());
  for (const auto& output : req_output.outputs) {
    auto* choice = response.add_choices();
    choice->set_index(output.index);
    set_logprobs(choice, output.logprobs);
    auto* message = choice->mutable_message();
    message->set_role("assistant");

    // handle reasoning output
    std::string cur_text = output.text;
    if (!reasoning_parser_format.empty()) {
      auto reasoning_parser = std::make_unique<ReasoningParser>(
          reasoning_parser_format, false, is_force_reasoning);
      auto result = reasoning_parser->parse_non_stream(cur_text);
      if (result.normal_text.has_value()) {
        cur_text = result.normal_text.value();
      } else {
        cur_text = "";
      }
      if (result.reasoning_text.has_value()) {
        message->set_reasoning_content(result.reasoning_text.value());
      }
    }

    // handle tool call output
    if (api_service::should_run_tool_call_parser(tools,
                                                 tool_call_parser_format) &&
        !cur_text.empty()) {
      auto* arena = response.GetArena();
      auto result =
          api_service::process_tool_calls(cur_text,
                                          tools,
                                          tool_call_parser_format,
                                          output.finish_reason.value_or(""),
                                          arena);

      message->mutable_content()->swap(result.text);

      if (result.tool_calls) {
        auto& source_tool_calls = *result.tool_calls;
        message->mutable_tool_calls()->Swap(&source_tool_calls);
      }

      if (!result.finish_reason.empty()) {
        choice->mutable_finish_reason()->swap(result.finish_reason);
      }
    } else {
      message->set_content(cur_text);
      if (output.finish_reason.has_value()) {
        choice->set_finish_reason(output.finish_reason.value());
      }
    }
  }

  if (req_output.usage.has_value()) {
    const auto& usage = req_output.usage.value();
    auto* proto_usage = response.mutable_usage();
    api_service::set_proto_usage(proto_usage, usage);
  }
  api_service::attach_per_request_metrics(&response, req_output);
  for (const auto& output : req_output.outputs) {
    if (output.text_ctc.has_value() || output.confidence_ctc.has_value()) {
      auto* parameters = response.mutable_external_data()->mutable_parameters();
      if (output.text_ctc.has_value()) {
        (*parameters)["text_ctc"].set_string_param(output.text_ctc.value());
      }
      if (output.confidence_ctc.has_value()) {
        (*parameters)["confidence_ctc"].set_double_param(
            output.confidence_ctc.value());
      }
      break;
    }
  }

  if (req_output.engine_trace.has_value()) {
    api_service::set_response_trace(response.mutable_xllm_trace(), req_output);
  }
  return call->write_and_finish(response);
}

std::vector<Message> chat_messages_from_proto(const proto::ChatRequest& request,
                                              ServingMode mode) {
  std::vector<Message> messages;
  messages.reserve(request.messages_size());
  for (const auto& message : request.messages()) {
    if (mode == ServingMode::VLM) {
      MMContentVec contents;
      contents.reserve(1);
      contents.emplace_back(/*type=*/"text", message.content());
      messages.emplace_back(message.role(), contents);
    } else {
      messages.emplace_back(message.role(), message.content());
    }
    auto& msg = messages.back();
    if (message.has_tool_call_id()) {
      msg.tool_call_id = message.tool_call_id();
    }
    if (message.has_reasoning_content()) {
      msg.reasoning_content = message.reasoning_content();
    }
    if (message.tool_calls_size() > 0) {
      Message::ToolCallVec tool_calls;
      tool_calls.reserve(message.tool_calls_size());
      for (const auto& tool_call : message.tool_calls()) {
        tool_calls.emplace_back();
        auto& converted = tool_calls.back();
        converted.id = tool_call.id();
        converted.type = tool_call.type();
        converted.function.name = tool_call.function().name();
        converted.function.arguments = tool_call.function().arguments();
      }
      msg.tool_calls = std::move(tool_calls);
    }
  }
  return messages;
}

struct ChatRpcMetricsContext final {
  bool timing_enabled = false;
  std::shared_ptr<StreamOutputParser> stream_parser;
};

// Both LLM and multimodal RPC ingress must use the same response parser so
// first-content visibility cannot drift between their metrics.
ChatRpcMetricsContext prepare_chat_rpc_metrics(
    const proto::ChatRequest& request,
    RequestParams* request_params,
    RequestTiming::TimePoint arrival_time,
    const std::string& tool_call_parser_format,
    const std::string& reasoning_parser_format) {
  CHECK(request_params != nullptr);
  request_params->observation = resolve_ingress_observation(
      request_body_observation_context(&request), /*controller=*/nullptr);
  request_params->timing = std::make_shared<RequestTiming>();
  request_params->timing->record_arrival(arrival_time);
  request_params->publish_usage = api_service::should_include_usage(request);

  ChatRpcMetricsContext context;
  context.timing_enabled =
      ServiceConfig::get_instance().enable_per_request_metrics();
  if (context.timing_enabled && request_params->streaming &&
      (!tool_call_parser_format.empty() || !reasoning_parser_format.empty())) {
    const bool is_force_reasoning =
        api_service::get_enable_thinking_from_request(
            request_params->chat_template_kwargs, reasoning_parser_format);
    context.stream_parser =
        std::make_shared<StreamOutputParser>(request_params->tools,
                                             tool_call_parser_format,
                                             reasoning_parser_format,
                                             is_force_reasoning);
  }
  return context;
}
}  // namespace

ChatServiceImpl::ChatServiceImpl(LLMMaster* master,
                                 const std::vector<std::string>& models)
    : APIServiceImpl(models),
      master_(master),
      tool_call_parser_format_(
          master_->options().tool_call_parser().value_or("")),
      reasoning_parser_format_(
          master_->options().reasoning_parser().value_or("")) {
  CHECK(master_ != nullptr);
  add_model_master(models[0], master);
}

void ChatServiceImpl::add_model_master(const std::string& model,
                                       LLMMaster* master) {
  CHECK(master != nullptr);
  std::unique_lock<std::shared_mutex> lock(llm_model_to_master_mutex_);
  llm_model_to_master_.insert_or_assign(model, master);
  models_.insert(model);
}

LLMMaster* ChatServiceImpl::get_model_master(const std::string& model) const {
  std::shared_lock<std::shared_mutex> lock(llm_model_to_master_mutex_);
  auto it = llm_model_to_master_.find(model);
  if (it == llm_model_to_master_.end()) {
    return nullptr;
  }
  return it->second;
}

// chat_async for brpc with xllm_serice
void ChatServiceImpl::process_async_rpc_impl(
    const proto::ChatRequest* request) {
  const RequestTiming::TimePoint arrival_time = RequestTiming::Clock::now();
  const auto& service_request_id = request->service_request_id();
  const auto& target_xservice_addr = request->source_xservice_addr();
  RequestParams request_params(*request, "", "");
  ChatRpcMetricsContext metrics_context =
      prepare_chat_rpc_metrics(*request,
                               &request_params,
                               arrival_time,
                               tool_call_parser_format_,
                               reasoning_parser_format_);
  OutputCallback callback = [master = master_,
                             timing = request_params.timing,
                             stream = request_params.streaming,
                             timing_enabled = metrics_context.timing_enabled,
                             stream_parser = metrics_context.stream_parser](
                                const RequestOutput& req_output) -> bool {
    req_output.log_request_status();
    if (stream && timing_enabled) {
      RequestOutput routed_output = req_output;
      api_service::prepare_stream_output_metrics(
          req_output, timing, stream_parser.get(), &routed_output);
      return master->handle_rpc_response(routed_output);
    }
    return master->handle_rpc_response(req_output);
  };
  std::vector<Message> messages =
      chat_messages_from_proto(*request, /*mode=*/ServingMode::LLM);

  Status validation_status = api_service_internal::validate_text_prompt(
      request->has_multimodal_prompt());
  if (!validation_status.ok()) {
    callback({std::move(validation_status),
              service_request_id,
              target_xservice_addr});
    return;
  }

  CHECK(master_ != nullptr);
  const auto& rpc_request = *request;
  const auto& model = rpc_request.model();
  Status admission_status = api_service_internal::admit_rpc_request(
      model,
      models_,
      master_->get_rate_limiter(),
      /*supports_lora=*/false,
      /*num_requests=*/1,
      request_params.observation->context().correlation().request_uid());
  if (unlikely(!admission_status.ok())) {
    callback({std::move(admission_status),
              service_request_id,
              target_xservice_addr});
    return;
  }

  std::optional<std::vector<int>> prompt_tokens = std::nullopt;
  if (rpc_request.has_routing()) {
    prompt_tokens = std::vector<int>{};
    prompt_tokens->reserve(rpc_request.token_ids_size());
    for (int i = 0; i < rpc_request.token_ids_size(); i++) {
      prompt_tokens->emplace_back(rpc_request.token_ids(i));
    }

    request_params.decode_address = rpc_request.routing().decode_name();
  }
  // Preserve parser-relevant special tokens in decoded output
  // so tool call detectors can match their control markers.
  // Aligns with vLLM parser adjust_request behavior.
  api_service::preserve_special_tokens_for_tool_parser(
      request_params, tool_call_parser_format_);

  master_->handle_request(std::move(messages),
                          std::move(prompt_tokens),
                          std::move(request_params),
                          std::nullopt,
                          callback);
}

// chat_async for brpc
void ChatServiceImpl::process_async_impl(std::shared_ptr<ChatCall> call) {
  // Include API message preparation, not only Master/worker preprocessing.
  call->request_timing()->record_arrival();
  const auto& rpc_request = call->request();
  const auto& model = rpc_request.model();

  // LoRA lookup: the `model` field may name a registered LoRA adapter
  // instead of a base model. If so, pin it (drain-safe) and resolve the
  // master via the adapter's base model. Base-model requests keep
  // adapter_id unset and the whole chain no-ops.
  //
  // Pin lifetime: the guard is a shared_ptr so it can travel with the
  // request. Every early return below destroys the local handle and
  // unpins; the dispatch path moves the handle into the response
  // callback, which lives in RequestState until the request is
  // destroyed -- so unload drains in-flight requests as designed.
  LoRAAdapterPinGuardPtr lora_pin_guard;
  std::optional<LoRARegistry::PinnedAdapter> lora_pinned;
  if (LoRARuntime::instance().enabled()) {
    lora_pinned = LoRARuntime::instance().registry().lookup_and_pin(model);
    if (lora_pinned.has_value()) {
      lora_pin_guard = std::make_shared<LoRAAdapterPinGuard>(
          LoRARuntime::instance().registry(), lora_pinned->int_id);
    }
  }
  LLMMaster* master =
      lora_pinned.has_value() && lora_pinned->req.base_model_name.empty()
          ? master_
          : get_model_master(lora_pinned.has_value()
                                 ? lora_pinned->req.base_model_name
                                 : model);
  if (unlikely(master == nullptr)) {
    call->finish_with_error(api_service_internal::model_not_supported_status());
    return;
  }
  if (!api_service_internal::admit_text_call(*call,
                                             *master->get_rate_limiter())) {
    return;
  }

  RequestParams request_params(
      rpc_request, call->get_x_request_id(), call->get_x_request_time());
  request_params.timing = call->request_timing();
  request_params.observation = call->observation_collector();
  if (lora_pinned.has_value()) {
    request_params.adapter_id = lora_pinned->int_id;
    request_params.adapter_name = lora_pinned->req.lora_name;
  }
  std::vector<Message> messages;
  messages.reserve(rpc_request.messages_size());
  for (const auto& message : rpc_request.messages()) {
    messages.emplace_back(message.role(), message.content());
    auto& msg = messages.back();

    if (message.has_tool_call_id()) {
      msg.tool_call_id = message.tool_call_id();
    }

    if (message.has_reasoning_content()) {
      msg.reasoning_content = message.reasoning_content();
    }

    if (message.tool_calls_size() > 0) {
      Message::ToolCallVec tool_calls;
      tool_calls.reserve(message.tool_calls_size());
      for (const auto& tool_call : message.tool_calls()) {
        tool_calls.emplace_back();
        auto& tc = tool_calls.back();
        tc.id = tool_call.id();
        tc.type = tool_call.type();
        tc.function.name = tool_call.function().name();
        tc.function.arguments = tool_call.function().arguments();
      }
      msg.tool_calls = std::move(tool_calls);
    }
  }

  const bool include_usage = api_service::should_include_usage(rpc_request);
  request_params.publish_usage = include_usage;
  std::optional<std::vector<int>> prompt_tokens = std::nullopt;
  if (rpc_request.has_routing()) {
    prompt_tokens = std::vector<int>{};
    prompt_tokens->reserve(rpc_request.token_ids_size());
    for (int i = 0; i < rpc_request.token_ids_size(); i++) {
      prompt_tokens->emplace_back(rpc_request.token_ids(i));
    }

    request_params.decode_address = rpc_request.routing().decode_name();
  }

  api_service::preserve_special_tokens_for_tool_parser(
      request_params, tool_call_parser_format_);

  const bool is_force_reasoning = api_service::get_enable_thinking_from_request(
      request_params.chat_template_kwargs, reasoning_parser_format_);

  std::shared_ptr<StreamOutputParser> stream_parser;
  if (request_params.streaming && (!tool_call_parser_format_.empty() ||
                                   !reasoning_parser_format_.empty())) {
    stream_parser =
        std::make_shared<StreamOutputParser>(request_params.tools,
                                             tool_call_parser_format_,
                                             reasoning_parser_format_,
                                             is_force_reasoning);
    CHECK(stream_parser != nullptr) << "create StreamOutputParser failed!";
  }

  auto saved_tools = request_params.tools;
  auto saved_streaming = request_params.streaming;
  auto saved_request_id = request_params.request_id;

  master->handle_request(
      std::move(messages),
      std::move(prompt_tokens),
      std::move(request_params),
      call.get(),
      [call,
       model,
       master = master,
       lora_pin_guard = std::move(lora_pin_guard),
       stream = std::move(saved_streaming),
       include_usage = include_usage,
       first_message_sent = std::unordered_set<size_t>(),
       request_id = std::move(saved_request_id),
       created_time = absl::ToUnixSeconds(absl::Now()),
       json_tools = std::move(saved_tools),
       tool_call_parser_format = tool_call_parser_format_,
       reasoning_parser_format = reasoning_parser_format_,
       is_force_reasoning = is_force_reasoning,
       stream_parser =
           stream_parser](const RequestOutput& req_output) mutable -> bool {
        req_output.log_request_status();
        if (req_output.status.has_value()) {
          const auto& status = req_output.status.value();
          if (!status.ok()) {
            return call->finish_with_error(status);
          }
        }

        if (stream) {
          return send_delta_to_client_brpc(call,
                                           include_usage,
                                           &first_message_sent,
                                           request_id,
                                           created_time,
                                           model,
                                           req_output,
                                           stream_parser);
        }
        return send_result_to_client_brpc(call,
                                          request_id,
                                          created_time,
                                          model,
                                          req_output,
                                          tool_call_parser_format,
                                          reasoning_parser_format,
                                          is_force_reasoning,
                                          json_tools);
      });
}

MMChatServiceImpl::MMChatServiceImpl(VLMMaster* master,
                                     const std::vector<std::string>& models)
    : APIServiceImpl(models),
      master_(master),
      tool_call_parser_format_(
          master_->options().tool_call_parser().value_or("")),
      reasoning_parser_format_(
          master_->options().reasoning_parser().value_or("")) {
  CHECK(master != nullptr);
}

void MMChatServiceImpl::process_async_impl(std::shared_ptr<MMChatCall> call) {
  process_chat_request(std::move(call));
}

void MMChatServiceImpl::process_async(std::shared_ptr<ChatCall> call) {
  if (!call->request_payload_status().ok()) {
    call->finish_with_error(call->request_payload_status());
    return;
  }
  process_chat_request(std::move(call));
}

void MMChatServiceImpl::process_async_rpc_impl(
    const proto::ChatRequest* request) {
  const RequestTiming::TimePoint arrival_time = RequestTiming::Clock::now();
  RequestParams request_params(*request, "", "");
  ChatRpcMetricsContext metrics_context =
      prepare_chat_rpc_metrics(*request,
                               &request_params,
                               arrival_time,
                               tool_call_parser_format_,
                               reasoning_parser_format_);
  auto callback = [timing = request_params.timing,
                   stream = request_params.streaming,
                   timing_enabled = metrics_context.timing_enabled,
                   stream_parser = metrics_context.stream_parser](
                      const RequestOutput& output) {
    output.log_request_status();
    if (stream && timing_enabled) {
      RequestOutput routed_output = output;
      api_service::prepare_stream_output_metrics(
          output, timing, stream_parser.get(), &routed_output);
      const auto accepted =
          XServiceClient::get_instance()->generations({routed_output});
      return accepted.size() == 1 && accepted.front();
    }
    const auto accepted = XServiceClient::get_instance()->generations({output});
    return accepted.size() == 1 && accepted.front();
  };
  // Resolved before admission (unlike this class's HTTP path, which already
  // has a Call and its collector before admission runs) so a rejection here
  // can still be tied to a request_uid; resolve() has no side effects, so
  // moving it ahead of the admission check is safe.
  const std::shared_ptr<RequestObservationCollector>& observation =
      request_params.observation;
  Status status = api_service_internal::admit_rpc_request(
      request->model(),
      models_,
      master_->get_rate_limiter(),
      /*supports_lora=*/false,
      /*num_requests=*/1,
      observation->context().correlation().request_uid());
  if (!status.ok()) {
    callback({std::move(status),
              request->service_request_id(),
              request->source_xservice_addr()});
    return;
  }
  ScopeGuard rate_limit_guard(
      [this] { master_->get_rate_limiter()->decrease_one_request(); });
  api_service::preserve_special_tokens_for_tool_parser(
      request_params, tool_call_parser_format_);
  if (request->has_multimodal_prompt()) {
    PreparedMultimodalInput input;
    Status prompt_status = mm_service_utils::decode_multimodal_prompt(
        *request, mm_service_utils::make_prompt_context(*master_), input);
    if (!prompt_status.ok()) {
      callback({std::move(prompt_status),
                request->service_request_id(),
                request->source_xservice_addr()});
      return;
    }
    rate_limit_guard.dismiss();
    master_->handle_request(std::move(input),
                            std::move(request_params),
                            std::nullopt,
                            std::move(callback),
                            /*is_chat=*/true);
    return;
  }
  // Only the legacy message path materializes Messages.
  std::vector<Message> messages =
      chat_messages_from_proto(*request, /*mode=*/ServingMode::VLM);
  if (request->token_ids_size() > 0) {
    request_params.prompt_tokens.emplace(request->token_ids().begin(),
                                         request->token_ids().end());
  }
  rate_limit_guard.dismiss();
  master_->handle_request(std::move(messages),
                          std::move(request_params),
                          BinaryPayload{},
                          std::nullopt,
                          std::move(callback));
}

template <typename ChatCallType>
void MMChatServiceImpl::process_chat_request(
    std::shared_ptr<ChatCallType> call) {
  call->request_timing()->record_arrival();
  const auto& rpc_request = call->request();
  const auto& model = rpc_request.model();
  const Status admission_status = api_service_internal::admit_rpc_request(
      model,
      models_,
      master_->get_rate_limiter(),
      /*supports_lora=*/false,
      /*num_requests=*/1,
      call->observation_collector()->context().correlation().request_uid());
  if (!admission_status.ok()) {
    call->finish_with_error(admission_status);
    return;
  }
  xllm::ScopeGuard rate_limit_guard(
      [this] { master_->get_rate_limiter()->decrease_one_request(); });

  std::vector<Message> messages;
  RequestParams request_params(
      rpc_request, call->get_x_request_id(), call->get_x_request_time());
  request_params.timing = call->request_timing();
  request_params.observation = call->observation_collector();
  BinaryPayload payload(call->take_request_iobuf());
  PreparedMultimodalInput input;
  if constexpr (std::is_same_v<ChatCallType, ChatCall>) {
    Status status;
    if (!rpc_request.has_multimodal_prompt()) {
      status = {StatusCode::INVALID_ARGUMENT,
                "VLM Chat ingress requires a multimodal prompt"};
    } else if (!payload.empty()) {
      status = {StatusCode::INVALID_ARGUMENT,
                "Multimodal prompt cannot include a legacy binary attachment"};
    } else {
      status = mm_service_utils::decode_multimodal_prompt(
          rpc_request, mm_service_utils::make_prompt_context(*master_), input);
    }
    call->clear_multimodal_prompt();
    if (!status.ok()) {
      call->finish_with_error(status);
      return;
    }
  } else {
    const Status status = mm_service_utils::build_messages(
        rpc_request.messages(), messages, master_->get_image_limit());
    if (!status.ok()) {
      call->finish_with_error(status);
      return;
    }
  }

  const bool include_usage = api_service::should_include_usage(rpc_request);
  request_params.publish_usage = include_usage;

  api_service::preserve_special_tokens_for_tool_parser(
      request_params, tool_call_parser_format_);

  const bool is_force_reasoning = api_service::get_enable_thinking_from_request(
      request_params.chat_template_kwargs, reasoning_parser_format_);

  std::shared_ptr<StreamOutputParser> stream_parser;
  if (request_params.streaming && (!tool_call_parser_format_.empty() ||
                                   !reasoning_parser_format_.empty())) {
    stream_parser =
        std::make_shared<StreamOutputParser>(request_params.tools,
                                             tool_call_parser_format_,
                                             reasoning_parser_format_,
                                             is_force_reasoning);
    CHECK(stream_parser != nullptr) << "create StreamOutputParser failed!";
  }

  auto saved_streaming = request_params.streaming;
  auto saved_request_id = request_params.request_id;
  auto saved_tools = request_params.tools;

  OutputCallback callback =
      [call,
       model,
       master = master_,
       stream = std::move(saved_streaming),
       include_usage = include_usage,
       first_message_sent = std::unordered_set<size_t>(),
       request_id = std::move(saved_request_id),
       created_time = absl::ToUnixSeconds(absl::Now()),
       json_tools = std::move(saved_tools),
       tool_call_parser_format = tool_call_parser_format_,
       reasoning_parser_format = reasoning_parser_format_,
       is_force_reasoning = is_force_reasoning,
       stream_parser =
           stream_parser](const RequestOutput& req_output) mutable -> bool {
    if (req_output.status.has_value()) {
      const auto& status = req_output.status.value();
      if (!status.ok()) {
        return call->finish_with_error(status);
      }
    }

    if (stream) {
      return send_delta_to_client_brpc(call,
                                       include_usage,
                                       &first_message_sent,
                                       request_id,
                                       created_time,
                                       model,
                                       req_output,
                                       stream_parser);
    }
    return send_result_to_client_brpc(call,
                                      request_id,
                                      created_time,
                                      model,
                                      req_output,
                                      tool_call_parser_format,
                                      reasoning_parser_format,
                                      is_force_reasoning,
                                      json_tools);
  };
  rate_limit_guard.dismiss();
  if constexpr (std::is_same_v<ChatCallType, ChatCall>) {
    master_->handle_request(std::move(input),
                            std::move(request_params),
                            call.get(),
                            std::move(callback),
                            /*is_chat=*/true);
  } else {
    master_->handle_request(std::move(messages),
                            std::move(request_params),
                            std::move(payload),
                            call.get(),
                            std::move(callback));
  }
}

}  // namespace xllm
