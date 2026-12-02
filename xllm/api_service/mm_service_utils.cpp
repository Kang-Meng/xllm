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

#include "api_service/mm_service_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>

#include "chat.pb.h"
#include "completion.pb.h"
#include "core/common/constants.h"
#include "core/common/instance_name.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "provider.pb.h"

namespace xllm::mm_service_utils {
namespace {

bool has_embedding_sources(const proto::MultimodalPrompt& prompt) {
  return std::any_of(
      prompt.sources().begin(), prompt.sources().end(), [](const auto& source) {
        return source.has_mm_item_index() || !source.endpoint().empty();
      });
}

template <typename Request>
Status validate_embedding_prompt(const Request& request) {
  const proto::MultimodalPrompt& prompt = request.multimodal_prompt();
  constexpr size_t kMaxEmbeddingPromptBytes = 256 * kBytesPerMiB;
  if (prompt.ByteSizeLong() > kMaxEmbeddingPromptBytes) {
    return {StatusCode::INVALID_ARGUMENT,
            "Multimodal prompt with embedding sources exceeds " +
                std::to_string(kMaxEmbeddingPromptBytes) + " bytes"};
  }
  if (!request.token_ids().empty() && !std::equal(request.token_ids().begin(),
                                                  request.token_ids().end(),
                                                  prompt.token_ids().begin(),
                                                  prompt.token_ids().end())) {
    return {StatusCode::INVALID_ARGUMENT,
            "Top-level tokens differ from the multimodal prompt tokens"};
  }
  return {};
}

template <typename Request>
Status decode_multimodal_prompt_impl(const Request& request,
                                     const MultimodalPromptContext& context,
                                     PreparedMultimodalInput& input) {
  const proto::MultimodalPrompt& prompt = request.multimodal_prompt();
  if (!has_embedding_sources(prompt)) {
    return decode_prepared_multimodal_input(prompt, input);
  }

  if (request.routing().prefill_name() != context.local_instance_name) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding sources must target the local instance"};
  }
  if (!context.can_receive_embeddings) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding sources require an engine that can receive remote "
            "encoder embeddings"};
  }
  if (!context.registered_model_revision) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding sources require the local instance to be registered"};
  }
  if (prompt.model_revision() != *context.registered_model_revision) {
    return {
        StatusCode::INVALID_ARGUMENT,
        "Embedding source model revision must match the registered provider"};
  }
  Status status = validate_embedding_prompt(request);
  if (!status.ok()) {
    return status;
  }
  const int32_t max_sources = std::max(context.image_limit, 0);
  if (prompt.sources_size() > max_sources) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding source count exceeds the limit of " +
                std::to_string(max_sources)};
  }
  auto data = proto_to_mmdata_entry(prompt.mm_data());
  if (!data) {
    return {StatusCode::INVALID_ARGUMENT,
            "Invalid multimodal metadata for embedding sources"};
  }
  // Also rejects non-item metadata and items without mm_item_index.
  std::vector<EmbeddingSpan> spans;
  status = data->collect_embedding_spans(
      static_cast<size_t>(prompt.token_ids_size()), spans);
  if (!status.ok()) {
    return status;
  }
  auto sources = std::make_shared<std::vector<EmbeddingReceiveSource>>();
  // Metadata outlives the lookups until `data` moves into `input`.
  std::unordered_map<uint32_t, const MMDataItem*> items_by_index;
  items_by_index.reserve(data->size());
  for (const auto& item : data->items<MMItemVec>()) {
    if (!items_by_index.emplace(*item.state().mm_item_index(), &item).second) {
      return {StatusCode::INVALID_ARGUMENT, "Duplicate mm_item_index"};
    }
  }
  sources->reserve(prompt.sources_size());
  for (const auto& source : prompt.sources()) {
    const auto item_spec = items_by_index.find(source.mm_item_index());
    if (source.has_media() || source.has_preprocessing_engine() ||
        source.endpoint().empty() || !source.has_mm_item_index() ||
        item_spec == items_by_index.end()) {
      return {StatusCode::INVALID_ARGUMENT,
              "Invalid embedding source or mm_item_index"};
    }

    EmbeddingReceiveSource decoded;
    // The item metadata owns the row count; columns and dtype belong to the
    // worker's model, so the source carries only rows.
    const auto& state = item_spec->second->state();
    if (state.mm_token_num() <= 0) {
      return {StatusCode::INVALID_ARGUMENT,
              "Embedding receive requires a known row count"};
    }
    decoded.rows = state.mm_token_num();
    decoded.mm_hash = state.schedule_data().key;
    decoded.endpoint = source.endpoint();
    decoded.mm_item_index = source.mm_item_index();
    sources->emplace_back(std::move(decoded));
    items_by_index.erase(item_spec);
  }
  if (!items_by_index.empty()) {
    return {StatusCode::INVALID_ARGUMENT,
            "Multimodal item has no embedding source"};
  }

  input = PreparedMultimodalInput{
      .token_ids = {prompt.token_ids().begin(), prompt.token_ids().end()},
      .metadata = std::move(*data),
      .embedding_receive = {.sources = std::move(sources),
                            .spans = std::move(spans)}};
  return {};
}

}  // namespace

MultimodalPromptContext make_prompt_context(const VLMMaster& master) {
  return MultimodalPromptContext{
      .local_instance_name = InstanceName::name()->get_name(),
      .image_limit = master.get_image_limit(),
      .registered_model_revision = master.registered_model_revision(),
      .can_receive_embeddings = master.can_receive_embeddings()};
}

Status decode_multimodal_prompt(const proto::ChatRequest& request,
                                const MultimodalPromptContext& context,
                                PreparedMultimodalInput& input) {
  return decode_multimodal_prompt_impl(request, context, input);
}

Status decode_multimodal_prompt(const proto::CompletionRequest& request,
                                const MultimodalPromptContext& context,
                                PreparedMultimodalInput& input) {
  return decode_multimodal_prompt_impl(request, context, input);
}

}  // namespace xllm::mm_service_utils
