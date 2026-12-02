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

#include "core/runtime/mm_embed_vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/metrics.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/runtime/options.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

struct EmbeddingOutputRowMapping {
  size_t output_row_count = 0;
  std::vector<std::vector<size_t>> output_rows_by_input;
};

EmbeddingOutputRowMapping build_embedding_output_row_mapping(
    const ForwardInput& input) {
  const auto& mm_inputs = input.input_params.multimodal.mm_data.mm_data_vec();
  EmbeddingOutputRowMapping mapping;
  // MMData slots are compressed; item seq_index remains the original batch
  // sequence. Sampling rows select flattened token positions, and their order
  // is the order consumed by Batch::output_targets_. Keep all three distinct.
  mapping.output_rows_by_input.resize(mm_inputs.size());
  if (input.token_ids.defined()) {
    const auto& sampling = input.sampling_params;
    if (sampling.selected_token_idxes.defined() &&
        sampling.sample_idxes.defined()) {
      const auto selected =
          sampling.selected_token_idxes.to(torch::kCPU, torch::kInt32);
      const auto sampled = sampling.sample_idxes.to(torch::kCPU, torch::kInt32);
      const auto& query_start_loc =
          input.input_params.execution_batch.query_start_loc;
      const auto selected_indices = selected.accessor<int32_t, 1>();
      const auto sampled_indices = sampled.accessor<int32_t, 1>();
      mapping.output_row_count = sampled.numel();
      for (size_t input_index = 0; input_index < mm_inputs.size();
           ++input_index) {
        const auto& items = mm_inputs[input_index].items<MMItemVec>();
        CHECK(!items.empty());
        const int32_t original_sequence_index =
            items.front().state().seq_index();
        CHECK_GE(original_sequence_index, 0);
        const size_t sequence_index =
            static_cast<size_t>(original_sequence_index);
        CHECK_LT(sequence_index + 1, query_start_loc.size());
        const int32_t begin = query_start_loc[sequence_index];
        const int32_t end = query_start_loc[sequence_index + 1];
        for (size_t output_row = 0; output_row < mapping.output_row_count;
             ++output_row) {
          const int32_t selected_index = sampled_indices[output_row];
          const int32_t token_index = selected_indices[selected_index];
          if (token_index >= begin && token_index < end) {
            mapping.output_rows_by_input[input_index].emplace_back(output_row);
          }
        }
      }
    }
  } else {
    // Preserve direct legacy worker callers without token/sampling metadata.
    mapping.output_row_count = mm_inputs.size();
    for (size_t input_index = 0; input_index < mm_inputs.size();
         ++input_index) {
      mapping.output_rows_by_input[input_index].emplace_back(input_index);
    }
  }
  return mapping;
}

}  // namespace

MMEmbedVLMWorkerImpl::MMEmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                                           const torch::Device& device,
                                           const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  const int64_t cache_bytes = options.max_encoder_cache_size() * kBytesPerMiB;
  // TP ranks must enter the same encoder collectives. A rank-local cache
  // can diverge, for example when the driver retains a cached staging input.
  const bool multi_rank_encoder =
      options.instance_role() == InstanceRole::ENCODER &&
      parallel_args.world_size() > 1;
  if (cache_bytes > 0 && !multi_rank_encoder) {
    encoder_cache_ = std::make_unique<EncoderCache>(cache_bytes);
  }
  // Keep execution synchronous even when the worker is created without
  // Master, which also disables overlap for the mm_embed scheduler.
  options_.enable_schedule_overlap(false);
}

MMEmbedVLMWorkerImpl::~MMEmbedVLMWorkerImpl() = default;

bool MMEmbedVLMWorkerImpl::init_embedding_resources() {
  std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
  if (!driver_ || options_.instance_role() != InstanceRole::ENCODER ||
      embedding_delivery_stopping_) {
    return false;
  }
  if (embedding_delivery_) {
    return true;
  }
  const int64_t encoder_cache_mib =
      encoder_cache_ ? options_.max_encoder_cache_size() : 0;
  const auto& mm_config = MultimodalConfig::get_instance();
  embedding_delivery_ = EmbeddingDeliveryManager::create(
      device_.unwrap(),
      options_,
      EmbeddingDeliveryManager::Options{
          .max_inflight_deliveries = static_cast<size_t>(
              mm_config.embedding_delivery_max_inflight_deliveries()),
          .encoder_cache_mib = encoder_cache_mib});
  return embedding_delivery_ != nullptr;
}

bool MMEmbedVLMWorkerImpl::shutdown_embedding_resources() {
  EmbeddingDeliveryManager* delivery = nullptr;
  {
    std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
    embedding_delivery_stopping_ = true;
    delivery = embedding_delivery_.get();
  }
  return delivery == nullptr || delivery->shutdown(kEmbeddingShutdownTimeout);
}

folly::SemiFuture<EmbeddingDeliveryAcceptance>
MMEmbedVLMWorkerImpl::accept_embedding_delivery_async(
    EmbeddingDeliveryPlan plan) {
  auto* delivery = embedding_delivery();
  if (!delivery) {
    return WorkerImpl::accept_embedding_delivery_async(std::move(plan));
  }
  auto promise =
      std::make_shared<folly::Promise<EmbeddingDeliveryAcceptance>>();
  auto future = promise->getSemiFuture();
  delivery->accept(std::move(plan),
                   [promise](EmbeddingDeliveryAcceptance result) {
                     promise->setValue(std::move(result));
                   });
  return future;
}

EmbeddingDeliveryManager* MMEmbedVLMWorkerImpl::embedding_delivery() {
  std::lock_guard<std::mutex> lock(embedding_delivery_mutex_);
  return embedding_delivery_.get();
}

bool MMEmbedVLMWorkerImpl::cancel_embedding_request(const std::string& uid,
                                                    int64_t deadline_unix_ms) {
  auto* manager = embedding_delivery();
  return manager != nullptr &&
         manager->cancel_embedding_request(uid, deadline_unix_ms);
}

bool MMEmbedVLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(true);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);

  return true;
}

void MMEmbedVLMWorkerImpl::prepare_work_before_execute(
    const ForwardInput& input,
    ForwardInput& processed_input) {
  if (input.input_host_buffer_has_layout) {
    CHECK(detail::unpack_from_input_host_buffer(
        input,
        torch::Device(torch::kCPU),
        dtype_,
        processed_input,
        /*materialize_device_buffer=*/false));
    return;
  }
  processed_input = input;
}

std::optional<ForwardOutput> MMEmbedVLMWorkerImpl::step(
    const ForwardInput& input) {
  torch::DeviceGuard device_guard(device_);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  Timer timer;
  CHECK(input.metadata_ready_event == nullptr ||
        input.metadata_ready_event->synchronize());
  CHECK(input.sampling_params.is_embeddings)
      << "Only mm embedding is supported.";

  const auto& mm_inputs = input.input_params.multimodal.mm_data.mm_data_vec();
  const auto output_mapping = build_embedding_output_row_mapping(input);
  const auto& output_rows_by_input = output_mapping.output_rows_by_input;
  ForwardOutput output;
  const bool is_disagg_encoder =
      options_.instance_role() == InstanceRole::ENCODER;
  if (!is_disagg_encoder) {
    output.sample_output.mm_embeddings.resize(output_mapping.output_row_count);
  } else if (driver_ || mm_inputs.empty()) {
    output.encoder_results.resize(output_mapping.output_row_count);
  }

  if (is_disagg_encoder && mm_inputs.empty()) {
    return output;
  }
  std::vector<EmbeddingDeliveryIdentity> delivery_ids;
  if (is_disagg_encoder) {
    const auto& request_ids = input.input_params.embedding.request_ids;
    CHECK_EQ(request_ids.size(), output_mapping.output_row_count);
    if (driver_) {
      delivery_ids.reserve(mm_inputs.size());
    }
    for (size_t input_index = 0; input_index < mm_inputs.size();
         ++input_index) {
      const auto& entry = mm_inputs[input_index];
      const auto& items = entry.items<MMItemVec>();
      CHECK_EQ(items.size(), 1);
      const auto& item_index = items.front().state().mm_item_index();
      CHECK(item_index.has_value());
      const auto& rows = output_rows_by_input[input_index];
      CHECK_EQ(rows.size(), 1u)
          << "Encoder input requires exactly one sampling target";
      const auto& request_id = request_ids[rows.front()];
      CHECK(!request_id.empty());
      if (driver_) {
        delivery_ids.emplace_back(
            request_id, *item_index, items.front().state().schedule_data().key);
      }
    }
  }

  ModelInputParams gathered = input.input_params;
  const auto wait_for_production = [&] {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "Encoder completion is unknown";
  };
  ScopeGuard finish_gather_on_error(wait_for_production);
  auto& mm_data = gathered.multimodal.mm_data;
  auto items_for_encode = std::move(mm_data).take_entries();
  const bool collect_embeddings = !is_disagg_encoder || driver_;
  std::vector<bool> cache_hits;
  for (auto& mm_input : items_for_encode) {
    for (auto& item : mm_input.items<MMItemVec>()) {
      auto cached =
          encoder_cache_ && item.type() != MMType::AUDIO
              ? encoder_cache_->lookup(item.state().schedule_data().key)
              : std::nullopt;
      if (collect_embeddings) {
        cache_hits.emplace_back(cached.has_value());
      }
      if (cached) {
        item.mutable_data().insert_or_assign(get_embedding_key(item.type()),
                                             std::move(*cached));
      }
    }
  }

  EncoderInputGatherVisitor gather;
  if (!mm_inputs.empty()) {
    gathered.meta.num_sequences = mm_inputs.size();
    mm_data.batch(std::move(items_for_encode), /*materialize_tensors=*/false);
    CHECK(mm_data.foreach (gather));
    CHECK(gather.finish(mm_data));
  }
  auto* model = dynamic_cast<CausalVLM*>(model_.get());
  CHECK(model != nullptr);
  ModelInputParams inputs;
  MMDict model_outputs;
  std::vector<torch::Tensor> embeddings;
  // Finish device work before the inputs and outputs go out of scope on error.
  ScopeGuard complete(wait_for_production);
  finish_gather_on_error.dismiss();
  inputs = gathered.to(device_.unwrap());
  if (!is_disagg_encoder || !gather.datas_.empty()) {
    model_outputs = model->encode(inputs);
  }
  auto& encoded = inputs.multimodal.mm_data;
  if (!mm_inputs.empty()) {
    EncoderOutputScatterVisitor scatter(model_outputs);
    CHECK(encoded.foreach (scatter));
    CHECK(scatter.finish());
  }

  size_t encoded_index = 0;
  embeddings.reserve(cache_hits.size());
  for (const auto& mm_output : encoded.mm_data_vec()) {
    for (const auto& item : mm_output.items<MMItemVec>()) {
      auto tensor = item.get<torch::Tensor>(get_embedding_key(item.type()));
      CHECK(tensor && tensor->defined());
      if (!collect_embeddings) {
        continue;
      }
      if (cache_hits.at(encoded_index++)) {
        embeddings.emplace_back(std::move(*tensor));
        continue;
      }
      std::optional<torch::Tensor> cached;
      if (encoder_cache_ && item.type() != MMType::AUDIO) {
        const auto& key = item.state().schedule_data().key;
        cached = is_disagg_encoder
                     ? encoder_cache_->insert_read_only(key, *tensor)
                     : encoder_cache_->insert(key, *tensor);
      }
      if (cached) {
        embeddings.emplace_back(std::move(*cached));
      } else if (is_disagg_encoder) {
        // Staging copies into contiguous storage and owns the source until
        // that copy completes.
        embeddings.emplace_back(std::move(*tensor));
      } else {
        embeddings.emplace_back(tensor->clone(torch::MemoryFormat::Contiguous));
      }
    }
  }
  if (!is_disagg_encoder) {
    wait_for_production();
    complete.dismiss();
    if (!driver_) {
      return std::nullopt;
    }
    size_t embedding_index = 0;
    for (size_t input_index = 0; input_index < mm_inputs.size();
         ++input_index) {
      const auto& items = mm_inputs[input_index].items<MMItemVec>();
      for (size_t item_index = 0; item_index < items.size(); ++item_index) {
        const auto& tensor = embeddings.at(embedding_index++);
        for (size_t row : output_rows_by_input[input_index]) {
          output.sample_output.mm_embeddings[row].emplace_back(tensor);
        }
      }
    }
    COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
    return output;
  }

  if (!collect_embeddings) {
    wait_for_production();
    complete.dismiss();
    return output;
  }

  auto* delivery = embedding_delivery();
  CHECK(delivery);
  auto producer_event = compute_stream_->record_event();
  const bool producer_pending = producer_event != nullptr;
  if (!producer_pending) {
    wait_for_production();
  }
  auto stage = delivery->stage_and_publish(std::move(delivery_ids),
                                           embeddings,
                                           mm_data,
                                           encoded,
                                           std::move(producer_event));
  if (producer_pending && !stage.retains_producer_inputs) {
    wait_for_production();
  }
  complete.dismiss();
  for (size_t input_index = 0; input_index < mm_inputs.size(); ++input_index) {
    const size_t row = output_rows_by_input[input_index].front();
    output.encoder_results[row] = std::move(stage.results[input_index]);
  }
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  return output;
}

}  // namespace xllm
