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

    // Currently target and draft engines must use the same device list.
    if (options.devices() != options.draft_devices()) {
      LOG(FATAL) << "Current only support target and draft engine using the "
                    "same devices";
    }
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
  dtype_ = util::parse_dtype(model_args_.dtype(), options_.devices()[0]);
  return true;
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::allocate_kv_cache() {
  KVCacheCapacity target_kv_cache_cap = engine_->estimate_kv_cache_capacity();

  // Library callers may construct the engine without the master admission gate.
  if (util::is_deepseek_v41_model_type(model_args_.model_type())) {
    CHECK(SpeculativeConfig::is_dspark_algorithm(
        options_.speculative_algorithm()))
        << "DeepSeek-V4.1 speculative decoding requires DSpark.";
  }

  if (draft_engine_ == nullptr) {
    return engine_->allocate_kv_cache(target_kv_cache_cap);
  }

  KVCacheCapacity draft_kv_cache_cap =
      draft_engine_->estimate_kv_cache_capacity();

  const int32_t prefill_layerwise_num_buffers =
      KVCacheConfig::get_instance().prefill_layerwise_num_buffers();
  const PrefillLayerwiseEligibility layerwise_eligibility =
      build_prefill_layerwise_eligibility(
          options_,
          model_args_.model_type(),
          ModelConfig::get_instance().model_impl());
  // The target estimate already CHECKed this admission for LLM engines, so an
  // LLM target is always supported() here. The guard keeps a non-LLM target
  // (VLMEngine, whose estimate reserves no layerwise budget) on the ordinary
  // full-cache plan instead of entering the combined allocation.
  if (prefill_layerwise_num_buffers > 0 && layerwise_eligibility.supported()) {
    const int32_t replicated_block_pages =
        SpeculativeConfig::draft_replicated_block_pages(
            options_.speculative_algorithm(),
            ParallelConfig::get_instance().kv_split_size_effective());
    const PrefillLayerwiseSpecPlan plan = prefill_layerwise_blocks_with_draft(
        model_args_,
        target_kv_cache_cap,
        draft_kv_cache_cap,
        prefill_layerwise_num_buffers,
        replicated_block_pages,
        options_.enable_mtp_draft_body_tp1(),
        SpeculativeConfig::draft_manages_own_kv_shape(
            options_.speculative_algorithm()));
    CHECK_GT(plan.n_blocks, 0) << "no memory for target/draft kv cache";
    target_kv_cache_cap.n_blocks(plan.n_blocks)
        .cache_size_in_bytes(plan.budget_bytes);
    draft_kv_cache_cap.n_blocks(plan.n_blocks)
        .cache_size_in_bytes(plan.budget_bytes);
    return engine_->allocate_kv_cache(target_kv_cache_cap) &&
           draft_engine_->allocate_kv_cache(draft_kv_cache_cap);
  }

  if (target_kv_cache_cap.swa_count() > 0 ||
      draft_kv_cache_cap.swa_count() > 0) {
    draft_kv_cache_cap.n_blocks() = target_kv_cache_cap.n_blocks();
    return engine_->allocate_kv_cache(target_kv_cache_cap) &&
           draft_engine_->allocate_kv_cache(draft_kv_cache_cap);
  }

  if (target_kv_cache_cap.kpool_tail_slot_size() > 0 &&
      draft_kv_cache_cap.kpool_tail_slot_size() > 0) {
    const SharedKPoolPlan plan =
        plan_shared_kpool(std::move(target_kv_cache_cap),
                          std::move(draft_kv_cache_cap),
                          draft_engine_->model_args());
    return engine_->allocate_kv_cache(plan.target) &&
           draft_engine_->allocate_kv_cache(plan.draft);
  }

  const int64_t kv_cache_size =
      std::min(target_kv_cache_cap.cache_size_in_bytes(),
               draft_kv_cache_cap.cache_size_in_bytes());

  const int64_t n_blocks =
      calculate_kv_cache(target_kv_cache_cap, draft_kv_cache_cap);
  CHECK_GT(n_blocks, 0) << "no memory for kv cache";

  // allocate kv cache
  target_kv_cache_cap.n_blocks() = n_blocks;
  target_kv_cache_cap.cache_size_in_bytes() = kv_cache_size;
  draft_kv_cache_cap.n_blocks() = n_blocks;
  draft_kv_cache_cap.cache_size_in_bytes() = kv_cache_size;
  return engine_->allocate_kv_cache(target_kv_cache_cap) &&
         draft_engine_->allocate_kv_cache(draft_kv_cache_cap);
}

// TODO: support dp batches later
template <typename TargetEngine>
ForwardOutput SpeculativeEngineBase<TargetEngine>::step(
    std::vector<Batch>& batches) {
  return engine_->step(batches);
}

template <typename TargetEngine>
int64_t SpeculativeEngineBase<TargetEngine>::calculate_kv_cache(
    const KVCacheCapacity& target_kv_cache_cap,
    const KVCacheCapacity& draft_kv_cache_cap) const {
  CHECK_GT(target_kv_cache_cap.cache_size_in_bytes(), 0)
      << "no memory for target kv cache";
  CHECK_GT(draft_kv_cache_cap.cache_size_in_bytes(), 0)
      << "no memory for draft kv cache";
  CHECK_EQ(target_kv_cache_cap.block_size(), draft_kv_cache_cap.block_size())
      << "target and draft kv cache block size must be the same";

  const int64_t cache_size_in_bytes =
      std::min(target_kv_cache_cap.cache_size_in_bytes(),
               draft_kv_cache_cap.cache_size_in_bytes());
  const int64_t fixed_device_bytes =
      target_kv_cache_cap.linear_cache_size_in_bytes() +
      target_kv_cache_cap.decode_dsa_selection_bytes();
  CHECK_GT(cache_size_in_bytes, fixed_device_bytes)
      << "no memory left for speculative full-attention kv cache after "
         "reserving fixed target buffers, cache_size: "
      << cache_size_in_bytes << ", fixed_device_bytes: " << fixed_device_bytes;

  const SpeculativeFullAttentionBlockCost cost =
      estimate_speculative_full_attention_block_cost(
          target_kv_cache_cap,
          draft_kv_cache_cap,
          /*draft_body_uses_tp1=*/options_.enable_mtp_draft_body_tp1(),
          SpeculativeConfig::draft_manages_own_kv_shape(
              options_.speculative_algorithm()));
  // A standalone drafter replicates the whole context on every kv_split rank,
  // so one logical draft block costs that many physical pages. Kept in
  // lockstep with DraftModelSpecWorkerImpl::draft_replicated_block_pages()
  // through the same SpeculativeConfig predicate.
  const int32_t replicated_block_pages =
      SpeculativeConfig::draft_replicated_block_pages(
          options_.speculative_algorithm(),
          ParallelConfig::get_instance().kv_split_size_effective());
  const int64_t draft_full_attention_block_size_in_bytes =
      replicated_block_pages * cost.draft_full_attention_block_size_in_bytes;
  const int32_t layerwise_split_size =
      options_.is_draft_engine()
          ? 1
          : ParallelConfig::get_instance().layerwise_split_size();
  if (layerwise_split_size > 1) {
    return estimate_layerwise_split_block_count(
        model_args_,
        layerwise_split_size,
        target_kv_cache_cap,
        cache_size_in_bytes - fixed_device_bytes,
        draft_full_attention_block_size_in_bytes);
  }
  const int64_t full_attention_block_size_in_bytes =
      cost.target_full_attention_block_size_in_bytes +
      draft_full_attention_block_size_in_bytes;
  CHECK_GT(full_attention_block_size_in_bytes, 0)
      << "speculative kv cache block size in bytes must be greater than 0";

  const int64_t device_blocks = (cache_size_in_bytes - fixed_device_bytes) /
                                full_attention_block_size_in_bytes;
  const int64_t host_limit = target_kv_cache_cap.decode_dsa_host_block_limit();
  return host_limit > 0 ? std::min(device_blocks, host_limit) : device_blocks;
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
bool SpeculativeEngineBase<TargetEngine>::pull_kv_blocks(
    const int32_t src_dp_size,
    const int32_t src_dp_rank,
    const std::vector<uint64_t>& src_cluster_ids,
    const std::vector<std::string>& src_addrs,
    const int32_t dst_dp_rank,
    const std::vector<KVTransferMapping>& mappings) {
  return engine_->pull_kv_blocks(src_dp_size,
                                 src_dp_rank,
                                 src_cluster_ids,
                                 src_addrs,
                                 dst_dp_rank,
                                 mappings);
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
