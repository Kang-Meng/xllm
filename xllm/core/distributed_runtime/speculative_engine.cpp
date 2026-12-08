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

#include "speculative_engine.h"

#include <glog/logging.h>

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

#include "common/metrics.h"
#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/runtime/prefill_layerwise_eligibility.h"
#include "llm_engine.h"
#include "util/utils.h"
#include "vlm_engine.h"

namespace xllm {

template <typename TargetEngine>
SpeculativeEngineBase<TargetEngine>::~SpeculativeEngineBase() = default;

template <typename TargetEngine>
SpeculativeEngineBase<TargetEngine>::SpeculativeEngineBase(
    const runtime::Options& options)
    : options_(options) {
  CHECK_GT(options.num_speculative_tokens(), /*value=*/0)
      << "speculative tokens should not be zero";

  runtime::Options dist_options = options;
  dist_options.enable_speculative_decode(true);
  dist_manager_ = std::make_shared<DistManager>(dist_options);

  engine_ = std::make_unique<TargetEngine>(options_, dist_manager_);

  if (!SpeculativeConfig::is_suffix_algorithm(
          options_.speculative_algorithm())) {
    // draft engine
    // In vlm mtp case, we'd like to use llm backend instead of vlm backend for
    // draft engine.
    runtime::Options draft_engine_options = build_draft_engine_options(
        options_,
        static_cast<int64_t>(dist_manager_->get_worker_clients().size()));
    draft_engine_ =
        std::make_unique<LLMEngine>(draft_engine_options, dist_manager_);
  }
}

template <typename TargetEngine>
runtime::DecodeGraphWarmupConfig
SpeculativeEngineBase<TargetEngine>::decode_graph_warmup_config() const {
  return engine_->decode_graph_warmup_config();
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::init(MasterStatus master_status) {
  if (!init_model(master_status)) {
    return false;
  }

  if (!allocate_kv_cache()) {
    return false;
  }

  return true;
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::init_model(
    MasterStatus master_status) {
  if (!engine_->init_model(master_status)) {
    return false;
  }

  model_args_ = engine_->model_args();

  if (draft_engine_ != nullptr) {
    if (!draft_engine_->init_model()) {
      return false;
    }

    // Draft tokens are detokenized by the target, so the draft engine needs no
    // tokenizer and no draft/target vocab-compatibility check (not universal;
    // see llm_engine.cpp).

    // check if the max context length are the same
    const auto& draft_model_args = draft_engine_->model_args();
    if (model_args_.max_position_embeddings() !=
        draft_model_args.max_position_embeddings()) {
      LOG(WARNING) << "draft and target models have different max context "
                      "lengths, draft max_position_embeddings: "
                   << draft_model_args.max_position_embeddings()
                   << ", target max_position_embeddings: "
                   << model_args_.max_position_embeddings()
                   << ", using the minimum between them";
      model_args_.max_position_embeddings() =
          std::min(model_args_.max_position_embeddings(),
                   draft_model_args.max_position_embeddings());
    }
  }

  if constexpr (std::is_same_v<TargetEngine, LLMEngine>) {
    engine_->init_eplb_manager();
  }
  return true;
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::allocate_kv_cache() {
  // Library callers may construct the engine without the master admission gate.
  if (util::is_deepseek_v41_model_type(model_args_.model_type())) {
    CHECK(SpeculativeConfig::is_dspark_algorithm(
        options_.speculative_algorithm()))
        << "DeepSeek-V4.1 speculative decoding requires DSpark.";
  }

  return engine_->initialize_kv_cache();
}

// TODO: support dp batches later
template <typename TargetEngine>
ForwardOutput SpeculativeEngineBase<TargetEngine>::step(
    std::vector<Batch>& batches) {
  return engine_->step(batches);
}

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::update_last_step_result(
    std::vector<Batch>& batch) {
  engine_->update_last_step_result(batch);
}

template <typename TargetEngine>
std::vector<int64_t>
SpeculativeEngineBase<TargetEngine>::get_active_activation_memory() const {
  return engine_->get_active_activation_memory();
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::can_receive_embeddings() const {
  return engine_->can_receive_embeddings();
}

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::start_embedding_receive(
    Request& consumer) {
  engine_->start_embedding_receive(consumer);
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::cancel_embedding_receive(
    std::string uid,
    int64_t deadline_unix_ms) {
  return engine_->cancel_embedding_receive(std::move(uid), deadline_unix_ms);
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::notify_embedding_timeout(
    std::string uid,
    uint32_t mm_item_index) {
  return engine_->notify_embedding_timeout(std::move(uid), mm_item_index);
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::report_embedding_delivery_async(
    std::vector<EmbeddingTargetReport> reports,
    std::function<void(std::vector<EmbeddingTargetAck>)> done) {
  return engine_->report_embedding_delivery_async(std::move(reports),
                                                  std::move(done));
}

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::accept_embedding_delivery_async(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  engine_->accept_embedding_delivery_async(std::move(plan), std::move(done));
}

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::set_embedding_report_endpoint(
    std::string endpoint) {
  engine_->set_embedding_report_endpoint(std::move(endpoint));
}

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::shutdown_embedding_resources() {
  engine_->shutdown_embedding_resources();
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::pull_kv_blocks(
    const int32_t src_dp_size,
    const int32_t src_dp_rank,
    const std::vector<uint64_t>& src_cluster_ids,
    const std::vector<std::string>& src_addrs,
    const int32_t dst_dp_rank,
    const std::vector<KVTransferMapping>& mappings,
    const std::string& rpc_attempt_id) {
  return engine_->pull_kv_blocks(src_dp_size,
                                 src_dp_rank,
                                 src_cluster_ids,
                                 src_addrs,
                                 dst_dp_rank,
                                 mappings,
                                 rpc_attempt_id);
};

template <typename TargetEngine>
void SpeculativeEngineBase<TargetEngine>::get_cache_info(
    std::vector<uint64_t>& cluster_ids,
    std::vector<std::string>& addrs,
    std::vector<uint16_t>& ports) {
  engine_->get_cache_info(cluster_ids, addrs, ports);
};

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::link_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    const int32_t src_dp_size,
    const int32_t src_kv_split_size) {
  return engine_->link_cluster(
      cluster_ids, addrs, ports, src_dp_size, src_kv_split_size);
};

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::unlink_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    const int32_t src_dp_size,
    const int32_t src_kv_split_size) {
  return engine_->unlink_cluster(
      cluster_ids, addrs, ports, src_dp_size, src_kv_split_size);
};

template class SpeculativeEngineBase<LLMEngine>;
template class SpeculativeEngineBase<VLMEngine>;

}  // namespace xllm
