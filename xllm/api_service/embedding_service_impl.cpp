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

#include "api_service/embedding_service_impl.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include "api_service/embedding_output_builder.h"
#include "api_service/mm_service_utils.h"
#include "api_service/request_admission.h"
#include "core/common/instance_name.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/framework/config/model_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/request/request_params.h"
#include "core/runtime/xservice_client.h"
#include "core/util/binary_payload.h"
#include "core/util/closure_guard.h"
#include "core/util/hash_util.h"
#include "core/util/scope_guard.h"
#include "core/util/utils.h"
#include "core/util/uuid.h"

namespace xllm {
namespace {

bool finish_encoder_error(EncoderCall& call, const Status& status) {
  auto& response = call.response();
  response.set_code(encoder_status_to_proto(status));
  response.set_message(status.message());
  return call.finish_proto(status);
}

// Builds the single-item encode request. `media` carries the modality, and the
// legacy `image_url` is accepted while older Services still send it.
Status build_encoder_request_messages(const proto::EncoderRequest& request,
                                      std::vector<Message>& messages) {
  MMContent content(/*type=*/"image_url", std::string());
  if (request.has_media()) {
    Status status = decode_media_input(request.media(), content);
    if (!status.ok()) {
      return status;
    }
  } else {
    content = MMContent(/*type=*/"image_url", ImageURL{request.image_url()});
  }
  MMContentVec contents;
  contents.reserve(2);
  contents.emplace_back(std::move(content));
  contents.emplace_back(/*type=*/"text", std::string());

  messages.clear();
  messages.reserve(1);
  messages.emplace_back(/*role=*/"user", std::move(contents));
  return {};
}

template <typename EmbeddingCall>
bool send_result_to_client_brpc(std::shared_ptr<EmbeddingCall> call,
                                const std::string& request_id,
                                int64_t created_time,
                                const std::string& model,
                                const RequestOutput& req_output) {
  auto& response = call->response();
  response.set_object("list");
  response.set_id(request_id);
  response.set_created(created_time);
  response.set_model(model);

  response.mutable_data()->Reserve(req_output.outputs.size());
  std::string encoding_format = call->request().encoding_format();
  bool use_binary_format = encoding_format == "binary";
  EmbeddingOutputBuilder mm_embeddings_output_builder(use_binary_format, false);
  std::string binary_payload;
  for (const auto& output : req_output.outputs) {
    // add data into response
    auto* data = response.add_data();
    data->set_index(output.index);
    data->set_object("embedding");
    if (output.embeddings.has_value()) {
      data->mutable_embedding()->Add(
          output.embeddings->data(),
          output.embeddings->data() + output.embeddings->size());
    }
    if (output.mm_embeddings.has_value()) {
      call->set_bytes_to_base64(true);
      if (!mm_embeddings_output_builder.build_repeated_embedding_output(
              *output.mm_embeddings,
              *(data->mutable_mm_embeddings()),
              binary_payload)) {
        return call->finish_with_error(
            StatusCode::UNKNOWN, "Failed to serialize multimodal embeddings");
      }
    }
  }

  // add usage statistics
  if (req_output.usage.has_value()) {
    const auto& usage = req_output.usage.value();
    auto* proto_usage = response.mutable_usage();
    proto_usage->set_prompt_tokens(usage.num_prompt_tokens);
    proto_usage->set_completion_tokens(usage.num_generated_tokens);
    proto_usage->set_total_tokens(usage.num_total_tokens);
  }

  return call->write_and_finish(response, binary_payload);
}

}  // namespace

EmbeddingServiceImpl::EmbeddingServiceImpl(
    LLMMaster* master,
    const std::vector<std::string>& models)
    : APIServiceImpl(models), master_(master) {
  CHECK(master_ != nullptr);
}

// embedding_async for brpc
void EmbeddingServiceImpl::process_async_impl(
    std::shared_ptr<EmbeddingCall> call) {
  const auto& rpc_request = call->request();
  // check if model is supported
  const auto& model = rpc_request.model();
  if (!models_.contains(model)) {
    call->finish_with_error(api_service_internal::model_not_supported_status());
    return;
  }

  // create RequestParams for embeddings request
  // set is_embeddings and max_tokens = 1 to control engine step once.
  RequestParams request_params(
      rpc_request, call->get_x_request_id(), call->get_x_request_time());
  request_params.observation = call->observation_collector();

  // TODO only support input_str for now
  auto& input = rpc_request.input();

  auto saved_request_id = request_params.request_id;
  if (master_->get_rate_limiter()->is_limited()) {
    call->finish_with_error(api_service_internal::rate_limiter_rejection_status(
        *master_->get_rate_limiter()));
    return;
  }

  // schedule the request
  master_->handle_request(
      std::move(input),
      std::nullopt,
      std::move(request_params),
      call.get(),
      [call,
       model,
       request_id = std::move(saved_request_id),
       created_time = absl::ToUnixSeconds(absl::Now())](
          const RequestOutput& req_output) -> bool {
        if (req_output.status.has_value()) {
          const auto& status = req_output.status.value();
          if (!status.ok()) {
            return call->finish_with_error(status);
          }
        }

        return send_result_to_client_brpc<EmbeddingCall>(
            call, request_id, created_time, model, req_output);
      });
}

MMEmbeddingServiceImpl::MMEmbeddingServiceImpl(
    VLMMaster* master,
    const std::vector<std::string>& models)
    : APIServiceImpl(models), master_(master) {
  CHECK(master_ != nullptr);
}

void MMEmbeddingServiceImpl::process_async_impl(
    std::shared_ptr<MMEmbeddingCall> call) {
  const auto& rpc_request = call->request();
  // check if model is supported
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

  // create RequestParams for embeddings request
  // set is_embeddings and max_tokens = 1 to control engine step once.
  RequestParams request_params(
      rpc_request, call->get_x_request_id(), call->get_x_request_time());
  request_params.observation = call->observation_collector();

  auto& req_messages = rpc_request.messages();

  std::vector<Message> messages;
  const Status messages_status = mm_service_utils::build_messages(
      req_messages, messages, master_->get_image_limit());
  if (!messages_status.ok()) {
    call->finish_with_error(messages_status);
    return;
  }

  // mm_embed encodes multimodal inputs, so a text-only request is invalid.
  if (::xllm::ModelConfig::get_instance().task() == "mm_embed") {
    const bool has_multimodal_content =
        std::any_of(messages.begin(), messages.end(), [](Message& msg) {
          return msg.has_mm_content();
        });
    if (!has_multimodal_content) {
      call->finish_with_error(
          StatusCode::INVALID_ARGUMENT,
          "mm_embed request must contain multimodal content.");
      return;
    }
  }

  auto request_id = request_params.request_id;

  BinaryPayload payload(call->take_request_iobuf());

  // schedule the request
  master_->handle_request(
      std::move(messages),
      std::move(request_params),
      std::move(payload),
      call.get(),
      [call,
       model,
       request_id = request_id,
       created_time = absl::ToUnixSeconds(absl::Now())](
          const RequestOutput& req_output) -> bool {
        if (req_output.status.has_value()) {
          const auto& status = req_output.status.value();
          if (!status.ok()) {
            return call->finish_with_error(status);
          }
        }

        return send_result_to_client_brpc<MMEmbeddingCall>(
            call, request_id, created_time, model, req_output);
      });
  // VLMMaster owns the slot after synchronous rejection or successful enqueue.
  rate_limit_guard.dismiss();
}

std::chrono::steady_clock::time_point EncoderCall::request_deadline() const {
  if (!request().has_request_deadline_unix_ms()) {
    return Clock::time_point::max();
  }
  const auto wait =
      remaining_wait_unix_ms(request().request_deadline_unix_ms());
  if (!wait) {
    return Clock::now();
  }
  return Clock::now() + *wait;
}

void MMEmbeddingServiceImpl::process_async_impl(
    std::shared_ptr<EncoderCall> call) {
  if (!call->request_payload_status().ok()) {
    finish_encoder_error(*call, call->request_payload_status());
    return;
  }
  const auto& request = call->request();
  if (call->is_disconnected()) {
    finish_encoder_error(
        *call,
        {StatusCode::CANCELLED, "Encoder request expired or disconnected"});
    return;
  }
  const auto& model_revision = ModelConfig::get_instance().model_revision();
  if (master_->options().instance_role() != InstanceRole::ENCODER ||
      model_revision.empty()) {
    finish_encoder_error(
        *call, {StatusCode::UNAVAILABLE, "Encoder is not configured"});
    return;
  }
  if (request.request_uid().empty() ||
      (!request.has_media() && request.image_url().empty()) ||
      request.model_revision() != model_revision) {
    finish_encoder_error(*call,
                         {StatusCode::INVALID_ARGUMENT,
                          "Invalid encoder request media identity or model"});
    return;
  }
  if (request.has_expected_engine()) {
    const auto registered =
        XServiceClient::get_instance()->registered_provider_snapshot();
    const auto& expected = request.expected_engine();
    if (!registered ||
        registered->first.serving().role() != proto::ENGINE_ROLE_ENCODER ||
        registered->first.identity().provider_id() != expected.provider_id() ||
        registered->first.identity().engine_uid() != expected.engine_uid() ||
        registered->first.profile_digest() != expected.profile_digest() ||
        registered->second != expected.incarnation_id()) {
      finish_encoder_error(
          *call, {StatusCode::UNAVAILABLE, "Encoder target identity changed"});
      return;
    }
  }
  std::vector<Message> messages;
  if (const Status media_status =
          build_encoder_request_messages(request, messages);
      !media_status.ok()) {
    finish_encoder_error(*call, media_status);
    return;
  }
  if (master_->get_rate_limiter()->is_limited()) {
    finish_encoder_error(*call,
                         api_service_internal::rate_limiter_rejection_status(
                             *master_->get_rate_limiter()));
    return;
  }
  ScopeGuard rate_limit_guard(
      [this] { master_->get_rate_limiter()->decrease_one_request(); });

  RequestParams params;
  params.request_id = request.request_uid();
  params.x_request_id = call->get_x_request_id();
  params.x_request_time = call->get_x_request_time();
  params.timing = call->request_timing();
  params.max_tokens = 1;
  params.is_embeddings = true;
  std::optional<XXH3Key> media_key;
  if (!request.mm_hash().empty()) {
    if (request.mm_hash().size() != XXH3_128BITS_HASH_VALUE_LEN) {
      finish_encoder_error(
          *call,
          {StatusCode::INVALID_ARGUMENT, "Invalid encoder media hash length"});
      return;
    }
    media_key.emplace(
        reinterpret_cast<const uint8_t*>(request.mm_hash().data()));
  }
  master_->handle_encoder_request(
      std::move(messages),
      request.mm_item_index(),
      std::move(media_key),
      std::move(params),
      call.get(),
      [call](const RequestOutput& output) {
        if (call->is_disconnected() || output.cancelled) {
          return finish_encoder_error(
              *call, {StatusCode::CANCELLED, "Encoder request was cancelled"});
        }
        if (output.status && !output.status->ok()) {
          return finish_encoder_error(*call, *output.status);
        }
        CHECK(!output.outputs.empty() && output.outputs.front().encoder_result)
            << "Completed Encode request is missing its encoder result";
        const auto& encoder_result = *output.outputs.front().encoder_result;
        encoder_result_to_proto(encoder_result, &call->response());
        return call->finish_proto(encoder_result.status);
      });
  rate_limit_guard.dismiss();
}

}  // namespace xllm
