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

#include "api_service/rerank_service_impl.h"

#include <torch/torch.h>

#include <string>

#include "api_service/request_admission.h"
#include "core/common/instance_name.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/framework/request/request_params.h"
#include "core/util/utils.h"
#include "core/util/uuid.h"

namespace xllm {

std::vector<RequestParams> make_rerank_member_params(
    const RequestParams& parent,
    size_t member_count) {
  std::vector<RequestParams> members(member_count, parent);
  for (size_t i = 0; i < members.size(); ++i) {
    auto& member = members[i];
    member.request_id += "-" + std::to_string(i);
    if (parent.observation) {
      member.observation = RequestObservationCollector::resolve(
          parent.observation->context(), nullptr, /*trust_wire_context=*/true);
    }
  }
  return members;
}

void RerankContext::finalize() {
  // Group rejection is a request error, not a missing-score success. Validate
  // before indexing model outputs, which are empty on preprocessing failure.
  for (const auto& output : req_outputs) {
    if (output.status.has_value() && !output.status->ok()) {
      call->finish_with_error(*output.status);
      return;
    }
    if (output.outputs.empty()) {
      call->finish_with_error(StatusCode::UNKNOWN,
                              "Missing rerank item output");
      return;
    }
  }
  auto rerank_outputs = compute_scores(documents, req_outputs);

  if (rerank_outputs.empty()) {
    call->finish_with_error(StatusCode::UNKNOWN, "Failed to compute scores");
    return;
  }

  std::sort(rerank_outputs.begin(),
            rerank_outputs.end(),
            [](const RerankRequestOutput& a, const RerankRequestOutput& b) {
              return a.score > b.score;
            });

  auto& response = call->response();
  response.set_id(request_id);
  response.set_model(model);

  response.mutable_results()->Reserve(top_n);
  for (int32_t i = 0;
       i < top_n && i < static_cast<int32_t>(rerank_outputs.size());
       ++i) {
    auto* result = response.add_results();
    result->set_index(rerank_outputs[i].index);
    result->mutable_document()->set_text(rerank_outputs[i].document);
    result->set_relevance_score(rerank_outputs[i].score);
  }

  int32_t num_prompt_tokens = 0;
  int32_t num_generated_tokens = 0;
  int32_t num_total_tokens = 0;
  int32_t num_cached_tokens = 0;
  for (const auto& req_output : req_outputs) {
    if (req_output.usage.has_value()) {
      const auto& usage = req_output.usage.value();
      num_prompt_tokens += usage.num_prompt_tokens;
      num_generated_tokens += usage.num_generated_tokens;
      num_total_tokens += usage.num_total_tokens;
      num_cached_tokens += usage.num_cached_tokens;
    }
  }
  if (num_total_tokens > 0) {
    auto* proto_usage = response.mutable_usage();
    proto_usage->set_prompt_tokens(num_prompt_tokens);
    proto_usage->set_completion_tokens(num_generated_tokens);
    proto_usage->set_total_tokens(num_total_tokens);
    proto_usage->mutable_prompt_tokens_details()->set_cached_tokens(
        num_cached_tokens);
  }

  call->write_and_finish(response);
}

RerankServiceImpl::RerankServiceImpl(LLMMaster* master,
                                     const std::vector<std::string>& models)
    : APIServiceImpl(models), master_(master) {
  CHECK(master_ != nullptr);
}

void RerankServiceImpl::process_async_impl(std::shared_ptr<RerankCall> call) {
  const auto& rpc_request = call->request();
  const auto& model = rpc_request.model();
  if (rpc_request.documents().empty()) {
    // Keep model errors ahead of empty-input errors without reserving slots.
    const Status status =
        models_.contains(model)
            ? Status::invalid_parameter("documents must not be empty",
                                        "documents")
            : api_service_internal::model_not_supported_status();
    call->finish_with_error(status);
    return;
  }
  // Include the query Request and widen before adding one.
  const int64_t num_requests =
      static_cast<int64_t>(rpc_request.documents_size()) + 1;
  const Status admission =
      api_service_internal::admit_rpc_request(model,
                                              models_,
                                              master_->get_rate_limiter(),
                                              /*supports_lora=*/false,
                                              num_requests);
  if (!admission.ok()) {
    call->finish_with_error(admission);
    return;
  }

  std::vector<std::string> documents(rpc_request.documents().begin(),
                                     rpc_request.documents().end());
  documents.emplace_back(rpc_request.query());

  RequestParams request_params(
      rpc_request, call->get_x_request_id(), call->get_x_request_time());
  request_params.observation = call->observation_collector();
  auto sps = make_rerank_member_params(request_params, documents.size());
  auto request_id = request_params.request_id;

  int32_t top_n = static_cast<int32_t>(documents.size() - 1);
  if (rpc_request.has_top_n()) {
    top_n = std::min(top_n, rpc_request.top_n());
  }

  // Cosine similarity score computer for embedding-based rerank
  auto compute_scores = [](const std::vector<std::string>& documents,
                           const std::vector<RequestOutput>& req_outputs)
      -> std::vector<RerankRequestOutput> {
    size_t doc_size = documents.size() - 1;
    auto& query_output = req_outputs[doc_size];
    if (!query_output.outputs[0].embeddings.has_value()) {
      return {};
    }

    auto query_embed = query_output.outputs[0].embeddings.value();
    auto query_tensor =
        torch::from_blob(query_embed.data(),
                         {static_cast<int64_t>(query_embed.size())},
                         torch::kFloat32);

    std::vector<RerankRequestOutput> rerank_outputs;
    rerank_outputs.reserve(doc_size);
    for (size_t i = 0; i < doc_size; ++i) {
      if (req_outputs[i].outputs[0].embeddings.has_value()) {
        auto doc_embed = req_outputs[i].outputs[0].embeddings.value();
        auto doc_tensor =
            torch::from_blob(doc_embed.data(),
                             {static_cast<int64_t>(doc_embed.size())},
                             torch::kFloat32);
        auto score =
            torch::cosine_similarity(query_tensor, doc_tensor, 0).item<float>();
        rerank_outputs.emplace_back(i, documents[i], score);
      }
    }
    return rerank_outputs;
  };

  auto ctx = std::make_shared<RerankContext>(call,
                                             std::move(documents),
                                             model,
                                             request_id,
                                             top_n,
                                             sps.size(),
                                             compute_scores);

  auto batch_callback = [ctx](size_t index, RequestOutput output) -> bool {
    ctx->on_complete(index, std::move(output));
    return true;
  };

  master_->handle_batch_request(ctx->documents, std::move(sps), batch_callback);
}

}  // namespace xllm
