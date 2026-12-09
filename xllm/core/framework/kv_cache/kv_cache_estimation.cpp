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

#include "framework/kv_cache/kv_cache_estimation.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "framework/block/block_utils.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/deepseek_v4_cache_layout.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "util/pretty_print.h"
#include "util/tensor_helper.h"
#include "util/utils.h"
#include "worker.pb.h"

namespace xllm {

namespace {

constexpr int32_t kNzAlignment = 16;

int64_t kpool_tail_element_bytes(const ModelArgs& args) {
  return uses_npu_compressed_kpool_tail(args) ? sizeof(float)
                                              : sizeof(uint16_t);
}

int64_t kv_cache_dtype_size(const std::string& kv_cache_dtype,
                            int64_t model_dtype_size) {
  if (kv_cache_dtype == "auto") {
    return model_dtype_size;
  }
  if (kv_cache_dtype == "int8") {
    return 1;
  }
  if (kv_cache_dtype == "fp8_e4m3" || kv_cache_dtype == "fp8_e5m2") {
    return 1;
  }
  return model_dtype_size;
}

int64_t kv_slot_size(const ModelArgs& model_args,
                     const KVCacheEstimateOptions& options,
                     int64_t cache_dtype_size) {
  if (model_args.enable_mla()) {
    // SFA C8 packed layout: one byte tensor holding [int8 nope] + [bf16 rope]
    // + [fp32 tile scale]; K == V so no separate value cache is counted. The
    // predicate carries its own build gate, so no #ifdef is needed here.
    if (util::enable_mla_packed_c8(options.kv_cache_dtype == "int8",
                                   model_args.model_type())) {
      const int64_t nope_bytes = model_args.kv_lora_rank();
      const int64_t rope_bytes =
          MlaPackedC8Layout::kRopeElementBytes * model_args.qk_rope_head_dim();
      const int64_t scale_bytes = MlaPackedC8Layout::kScaleElementBytes *
                                  (nope_bytes / MlaPackedC8Layout::kTileSize);
      return nope_bytes + rope_bytes + scale_bytes;
    }
#if defined(USE_NPU)
    if ((model_args.model_type() == "deepseek_v3" ||
         model_args.model_type() == "deepseek_v3_mtp") &&
        options.enable_prefix_cache) {
      return cache_dtype_size *
             ((model_args.kv_lora_rank() + kNzAlignment - 1) / kNzAlignment +
              (model_args.qk_rope_head_dim() + kNzAlignment - 1) /
                  kNzAlignment) *
             kNzAlignment;
    }
#endif
    return cache_dtype_size *
           (model_args.kv_lora_rank() + model_args.qk_rope_head_dim());
  }

  return 2 * cache_dtype_size * model_args.head_dim() *
         options.n_local_kv_heads;
}

struct IndexCacheFootprint {
  int64_t slot_size = 0;
  int64_t block_size = 0;
};

IndexCacheFootprint estimate_index_cache_footprint(
    const ModelArgs& model_args,
    bool enable_indexer_cache_quantization,
    int64_t dtype_size,
    int64_t block_size,
    KPoolCacheLayout kpool_layout) {
  if (model_args.index_n_heads() <= 0) {
    return {};
  }

  const int64_t index_n_head = 1;
  const bool uses_compressed_tail =
      kpool_layout == KPoolCacheLayout::COMPRESSED_WITH_TAIL &&
      model_args.index_kpool_compress();
  const bool uses_packed_kpool = kpool_layout == KPoolCacheLayout::PACKED &&
                                 model_args.index_kpool_compress();
  if (uses_compressed_tail || uses_packed_kpool) {
    CHECK(!enable_indexer_cache_quantization)
        << "KPool cache layouts do not support indexer_cache_dtype=\"int8\".";
    CHECK_GT(model_args.index_kpool(), 0) << "KPool requires index_kpool > 0.";
  }
  const int64_t replication_factor = indexer_pages_per_block();
  if (enable_indexer_cache_quantization) {
    // int8 index cache: one byte per element, plus an independent per-token
    // fp32 scale (kept separate from the main-KV scale_slot_size path).
    const int64_t slot_size =
        replication_factor * (static_cast<int64_t>(sizeof(int8_t)) *
                                  index_n_head * model_args.index_head_dim() +
                              static_cast<int64_t>(sizeof(float)));
    return {slot_size, slot_size * block_size};
  }
  if (uses_compressed_tail) {
    const int64_t pool_bytes = replication_factor * dtype_size * index_n_head *
                               model_args.index_head_dim();
    const int64_t slot_size =
        (pool_bytes + model_args.index_kpool() - 1) / model_args.index_kpool();
    CHECK_EQ(block_size % model_args.index_kpool(), 0);
    return {slot_size, block_size / model_args.index_kpool() * pool_bytes};
  }
  const int64_t index_width = uses_packed_kpool
                                  ? 2 * model_args.index_head_dim() + 1
                                  : model_args.index_head_dim();
  const int64_t slot_size =
      replication_factor * dtype_size * index_n_head * index_width;
  return {slot_size, slot_size * block_size};
}

int64_t scale_slot_size(const ModelArgs& model_args,
                        const KVCacheEstimateOptions& options) {
  if (options.kv_cache_dtype == "auto") {
    return 0;
  }
  if (model_args.enable_mla()) {
    // SFA C8 folds per-tile fp32 scales into the packed KV byte tensor
    // (kv_slot_size already counts them). Advertising an extra scale slot
    // here would double-book the memory. The predicate carries its own build
    // gate, so the estimator and shape stay symmetric on every backend: a
    // hypothetical fp8 KV path on a supported model must not short-circuit
    // here.
    if (util::enable_mla_packed_c8(options.kv_cache_dtype == "int8",
                                   model_args.model_type())) {
      return 0;
    }
    return sizeof(float);
  }
  return 2 * sizeof(float) * options.n_local_kv_heads;
}

int64_t standard_full_cache_block_size_in_bytes(
    const KVCacheCapacity& kv_cache_cap) {
  const int64_t full_attention_layers =
      std::max<int64_t>(kv_cache_cap.num_full_attention_layers(), 1);
  const int64_t indexer_layers = kv_cache_cap.num_indexer_layers();
  CHECK_GE(indexer_layers, 0) << "num_indexer_layers must be non-negative";
  CHECK_LE(indexer_layers, full_attention_layers)
      << "num_indexer_layers cannot exceed full-attention layers";
  const int64_t logical_block_bytes =
      kv_cache_cap.block_size() *
          (full_attention_layers *
           (kv_cache_cap.slot_size() + kv_cache_cap.scale_slot_size())) +
      indexer_layers * kv_cache_cap.index_block_size();
  CHECK_GT(logical_block_bytes, 0) << "logical block bytes must be positive";
  return logical_block_bytes;
}

int64_t layerwise_split_block_count(const ModelArgs& model_args,
                                    int32_t layerwise_split_size,
                                    const KVCacheCapacity& kv_cache_cap,
                                    int64_t available_bytes,
                                    int64_t additional_block_bytes) {
  const int64_t num_layers = kv_cache_cap.n_layers();
  const std::vector<bool> indexer_layer_mask =
      resolve_indexer_cache_enabled_layers(model_args, num_layers);

  std::vector<int64_t> layer_bytes(static_cast<size_t>(num_layers), 0);
  bool any_indexer_layer = false;
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    if (!is_full_attention_layer(model_args, layer_id)) {
      continue;
    }
    const bool has_indexer =
        kv_cache_cap.index_slot_size() > 0 &&
        (indexer_layer_mask.empty() ||
         indexer_layer_mask[static_cast<size_t>(layer_id)]);
    any_indexer_layer = any_indexer_layer || has_indexer;
    const int64_t bytes =
        kv_cache_cap.block_size() *
            (kv_cache_cap.slot_size() + kv_cache_cap.scale_slot_size()) +
        (has_indexer ? kv_cache_cap.index_block_size() : 0);
    layer_bytes[static_cast<size_t>(layer_id)] = bytes;
  }

  // Scratch matches an owned layer, including indexer when any layer has one.
  const int64_t scratch_bytes_per_block =
      kv_cache_cap.block_size() *
          (kv_cache_cap.slot_size() + kv_cache_cap.scale_slot_size()) +
      (any_indexer_layer ? kv_cache_cap.index_block_size() : 0);
  CHECK_GT(scratch_bytes_per_block, 0);

  int64_t common_block_count = std::numeric_limits<int64_t>::max();
  for (int32_t split_rank = 0; split_rank < layerwise_split_size;
       ++split_rank) {
    const LayerwiseSplitLayout layout(
        /*enabled=*/true, layerwise_split_size, split_rank);
    const std::vector<bool> layer_cache_owned =
        build_layer_cache_owned(model_args, layout, num_layers);
    int64_t owned_bytes = 0;
    for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
      if (layer_cache_owned[static_cast<size_t>(layer_id)]) {
        owned_bytes += layer_bytes[static_cast<size_t>(layer_id)];
      }
    }
    if (owned_bytes == 0) {
      continue;
    }
    const int64_t per_block_bytes =
        owned_bytes + scratch_bytes_per_block + additional_block_bytes;
    common_block_count =
        std::min(common_block_count, available_bytes / per_block_bytes);
  }

  CHECK_NE(common_block_count, std::numeric_limits<int64_t>::max())
      << "No layerwise split rank owns a model layer.";
  CHECK_GT(common_block_count, 0) << "No memory for one layerwise split block.";
  return common_block_count;
}

int64_t effective_num_speculative_tokens(
    const KVCacheEstimateOptions& options) {
  // The PD prefill side runs draft prefill without speculative decode state.
  if (options.enable_disagg_pd &&
      options.instance_role == InstanceRole::PREFILL) {
    return 0;
  }
  return options.num_speculative_tokens;
}

int64_t linear_cache_speculative_tokens(const ModelArgs& model_args,
                                        const KVCacheEstimateOptions& options) {
  const int64_t num_speculative_tokens =
      effective_num_speculative_tokens(options);
  if (num_speculative_tokens == 0 || options.is_draft_engine) {
    return 0;
  }
  return (model_args.model_type() == "qwen4_exp" ||
          is_qwen3_5_target_model_type(model_args.model_type()) ||
          model_args.model_type() == "glm5_next" ||
          model_args.model_type() == "glm5_next_text")
             ? num_speculative_tokens
             : 0;
}

struct LinearCacheGeometry {
  int64_t conv_state_len;
  int64_t ssm_checkpoint_stride;
  int64_t bytes_per_slot;
};

LinearCacheGeometry estimate_linear_cache_geometry(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options,
    int64_t dtype_size) {
  const int64_t num_speculative_tokens =
      linear_cache_speculative_tokens(model_args, options);
  LinearCacheGeometry geometry{
      .conv_state_len =
          model_args.linear_conv_kernel_dim() - 1 + num_speculative_tokens,
      .ssm_checkpoint_stride = num_speculative_tokens + 1,
      .bytes_per_slot = 0,
  };
  if (model_args.linear_num_value_heads() <= 0) {
    return geometry;
  }

  const int64_t head_k_dim = model_args.linear_key_head_dim();
  const int64_t head_v_dim = model_args.linear_value_head_dim();
  const int64_t ssm_dtype_size =
      resolve_ssm_dtype_size(model_args.mamba_ssm_dtype(), dtype_size);

  const int64_t linear_ssm_slot_size =
      ssm_dtype_size * options.n_local_linear_v_heads * head_k_dim * head_v_dim;
  const int64_t linear_conv_slot_size =
      dtype_size *
      (head_k_dim * options.n_local_linear_k_heads * 2 +
       head_v_dim * options.n_local_linear_v_heads) *
      geometry.conv_state_len;
  geometry.bytes_per_slot =
      linear_conv_slot_size +
      linear_ssm_slot_size * geometry.ssm_checkpoint_stride;
  return geometry;
}

int64_t max_linear_state_blocks(int64_t cache_size_in_bytes,
                                int64_t state_slot_bytes,
                                int64_t full_cache_block_size_in_bytes) {
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }

  CHECK_GT(cache_size_in_bytes, 0);
  CHECK_GT(full_cache_block_size_in_bytes, 0);
  CHECK_GT(state_slot_bytes, 0);

  int64_t max_linear_blocks = (cache_size_in_bytes - 1) / state_slot_bytes;
  const int64_t balanced_max_linear_blocks =
      (cache_size_in_bytes +
       kPaddingLinearStateBlocks * full_cache_block_size_in_bytes) /
      (state_slot_bytes + full_cache_block_size_in_bytes);
  max_linear_blocks = std::min(max_linear_blocks, balanced_max_linear_blocks);

  return std::max<int64_t>(max_linear_blocks, kPaddingLinearStateBlocks);
}

// ~47% of cache bytes (ratio 0.9 means linear fraction = 0.9 / 1.9), floored
// at the padding baseline and capped so one full-attention block still fits.
int64_t proportional_linear_state_blocks(
    int64_t cache_size_in_bytes,
    int64_t state_slot_bytes,
    int64_t full_cache_block_size_in_bytes) {
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }
  constexpr double kLinearStateFullKvMemoryRatio = 0.9;
  const double linear_memory_fraction =
      kLinearStateFullKvMemoryRatio / (1.0 + kLinearStateFullKvMemoryRatio);
  const double linear_memory_bytes =
      static_cast<double>(cache_size_in_bytes) * linear_memory_fraction;
  const int64_t auto_blocks = std::max<int64_t>(
      static_cast<int64_t>(linear_memory_bytes / state_slot_bytes),
      kPaddingLinearStateBlocks);
  const int64_t max_blocks = max_linear_state_blocks(
      cache_size_in_bytes, state_slot_bytes, full_cache_block_size_in_bytes);
  // Both bounds already sit at or above kPaddingLinearStateBlocks (auto_blocks
  // is floored above; max_blocks is floored in max_linear_state_blocks), so the
  // min of the two cannot drop below it.
  return std::min<int64_t>(auto_blocks, max_blocks);
}

int64_t calculate_linear_state_blocks(int64_t cache_size_in_bytes,
                                      int64_t state_slot_bytes,
                                      int64_t full_cache_block_size_in_bytes,
                                      int64_t max_linear_state_cache_slots) {
  CHECK_GE(max_linear_state_cache_slots, 0)
      << "max_linear_state_cache_slots must be greater than or equal to 0.";
  if (state_slot_bytes <= 0) {
    return kPaddingLinearStateBlocks;
  }
  const int64_t max_blocks = max_linear_state_blocks(
      cache_size_in_bytes, state_slot_bytes, full_cache_block_size_in_bytes);
  if (max_linear_state_cache_slots > 0) {
    const int64_t requested_blocks =
        max_linear_state_cache_slots + kPaddingLinearStateBlocks;
    CHECK_LE(requested_blocks, max_blocks)
        << "max_linear_state_cache_slots requires " << requested_blocks
        << " linear-state blocks, but only " << max_blocks
        << " fit in the configured KV cache budget.";
    return requested_blocks;
  }

  return proportional_linear_state_blocks(
      cache_size_in_bytes, state_slot_bytes, full_cache_block_size_in_bytes);
}

int64_t resolve_max_linear_state_cache_slots(
    const KVCacheEstimateOptions& options) {
  if (options.max_linear_state_cache_slots != 0) {
    return options.max_linear_state_cache_slots;
  }
  if (options.instance_role != InstanceRole::DECODE ||
      !options.enable_prefix_cache || options.max_seqs_per_batch <= 0) {
    return 0;
  }

  // Decode prefix-cache entries need a rolling LINEAR state slot per active
  // sequence, plus headroom for a checkpoint that is being offloaded.
  return (options.max_seqs_per_batch * 3 + 1) / 2;
}

// SWA ring sizing shared by every DSV4-family estimator: per-sequence window
// blocks, one prefill burst, one per-sequence tail block, and two guard
// blocks.
int64_t dsv4_swa_block_count(const ModelArgs& model_args,
                             const KVCacheEstimateOptions& options,
                             bool has_kv_cache) {
  const bool npu_dsv4 =
      !util::is_deepseek_v41_model_type(model_args.model_type()) &&
      Platform::is_npu();
  const int64_t block_size = dsv4_swa_block_size();
  const int64_t swa_blocks_per_seq =
      get_swa_blocks_per_seq(model_args.window_size(), block_size);
  const int64_t max_seqs =
      std::max(options.max_seqs_per_batch, static_cast<int64_t>(1));
  int64_t burst_budget =
      std::max(options.max_tokens_per_batch, static_cast<int64_t>(0));
  bool shrunk_to_per_group_share = false;
  if (options.enable_dp_fair_token_budget && options.dp_size > 1 &&
      options.instance_role == InstanceRole::PREFILL) {
    // The scheduler caps each DP group at max_tokens_per_batch / dp_size
    // tokens per scheduling round, floored at one prefill chunk, so the
    // prefill burst landing on any single rank is bounded by the same
    // expression. Keep this identical to the scheduler-side cap or the ring
    // under-reserves.
    int64_t per_group_cap =
        (burst_budget + options.dp_size - 1) / options.dp_size;
    if (options.enable_chunked_prefill) {
      per_group_cap =
          std::max(per_group_cap,
                   std::min<int64_t>(options.max_tokens_per_chunk_for_prefill,
                                     burst_budget));
    } else {
      per_group_cap = burst_budget;
    }
    burst_budget = per_group_cap;
    shrunk_to_per_group_share = true;
  }
  // The SWA ring backs two independent demands and has to be sized for both:
  //   (a) the live prefill burst, which the per-DP fair budget above bounds;
  //   (b) the rows of a published prefix-cache checkpoint, because the
  //       composite publishes prefix entries in logical KV blocks and a unit is
  //       only restorable while the SWA rows at that checkpoint are still
  //       resident (trim_swa_kv discards a checkpoint whose rows were
  //       recycled).
  // Sizing for (a) alone starves (b) as soon as the per-DP share drops below
  // one publish unit: the ring then recycles checkpoint rows before the next
  // request probes them, every cross-request prefix hit degrades to a miss,
  // and the request silently re-prefills its whole prompt. Keep at least one
  // publish unit worth of SWA rows alive whenever one can be published. The
  // unit is the number of SWA blocks covered by one logical KV checkpoint.
  int64_t publish_unit_blocks = 0;
  if (shrunk_to_per_group_share && options.enable_prefix_cache &&
      has_kv_cache) {
    const int64_t kv_block_size = dsv4_kv_block_size(npu_dsv4);
    CHECK_EQ(kv_block_size % block_size, 0);
    publish_unit_blocks = kv_block_size / block_size;
  }
  const int64_t burst_blocks =
      std::max(util::ceil_div(burst_budget, block_size), publish_unit_blocks);
  return swa_blocks_per_seq * max_seqs + burst_blocks + max_seqs + 2;
}

Dsv4KVCacheEstimateCost estimate_dsv4_family_kv_cache_cost(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options) {
  Dsv4CacheLayoutOptions layout_options;
  layout_options.head_dim = model_args.head_dim();
  layout_options.index_head_dim = model_args.index_head_dim();
  layout_options.dtype = options.dtype;
  layout_options.is_v41 =
      util::is_deepseek_v41_model_type(model_args.model_type());
  Dsv4KVCacheEstimateCost cache_cost;
  cache_cost.block_size =
      build_dsv4_layer_cache_layout(layout_options).block_size;
  const std::vector<int32_t>& ratios = model_args.compress_ratios();
  const std::vector<int32_t>& sources = model_args.kv_source_layer_ids();
  for (int64_t layer = 0; layer < model_args.n_layers(); ++layer) {
    const int32_t ratio = layer < static_cast<int64_t>(ratios.size())
                              ? ratios[static_cast<size_t>(layer)]
                              : 1;
    layout_options.compress_ratio = ratio;
    layout_options.is_kv_source_layer =
        std::find(sources.begin(), sources.end(), layer) != sources.end();
    const Dsv4LayerCacheLayout layout =
        build_dsv4_layer_cache_layout(layout_options);
    for (const CacheTensorAllocationSpec& spec : layout.tensors) {
      int64_t block_bytes =
          static_cast<int64_t>(torch::elementSize(spec.dtype));
      for (const int64_t dim : spec.block_shape) {
        CHECK_GT(dim, 0);
        CHECK_LE(block_bytes, std::numeric_limits<int64_t>::max() / dim);
        block_bytes *= dim;
      }
      if (spec.block_type == BlockType::KV) {
        cache_cost.token_unit_bytes += block_bytes;
      } else {
        CHECK(spec.block_type == BlockType::SWA);
        cache_cost.swa_bytes_per_block += block_bytes;
      }
    }
  }
  cache_cost.swa_count =
      std::max(dsv4_swa_block_count(
                   model_args, options, cache_cost.token_unit_bytes > 0),
               options.min_swa_blocks);
  cache_cost.constant_swa_bytes =
      cache_cost.swa_count * cache_cost.swa_bytes_per_block;
  return cache_cost;
}

void init_dsv4_counts(const ModelArgs& model_args,
                      const KVCacheEstimateOptions& options,
                      KVCacheCapacity* kv_cache_cap) {
  CHECK(kv_cache_cap != nullptr);
  const Dsv4KVCacheEstimateCost cache_cost =
      estimate_dsv4_family_kv_cache_cost(model_args, options);
  kv_cache_cap->block_size(cache_cost.block_size)
      .swa_block_size(dsv4_swa_block_size());
  CHECK_GE(kv_cache_cap->cache_size_in_bytes(), cache_cost.constant_swa_bytes)
      << "no memory for the minimum DSV4 SWA cache, required="
      << readable_size(cache_cost.constant_swa_bytes)
      << ", available=" << readable_size(kv_cache_cap->cache_size_in_bytes());
  int64_t token_mem =
      kv_cache_cap->cache_size_in_bytes() - cache_cost.constant_swa_bytes;
  if (options.draft_model_args != nullptr) {
    CHECK(options.draft_options != nullptr)
        << "DSV4 draft options must be provided with draft model args";
    CHECK(
        util::is_deepseek_v4_model_type(options.draft_model_args->model_type()))
        << "DSV4 speculative kv cache estimation only supports DeepSeek V4 "
           "draft";
    // The draft writes to physical SWA slots from the target's block table.
    KVCacheEstimateOptions draft_options = *options.draft_options;
    draft_options.min_swa_blocks =
        std::max(draft_options.min_swa_blocks, cache_cost.swa_count);
    const Dsv4KVCacheEstimateCost draft_cost =
        estimate_dsv4_family_kv_cache_cost(*options.draft_model_args,
                                           draft_options);
    const int64_t constant_bytes =
        cache_cost.constant_swa_bytes + draft_cost.constant_swa_bytes;
    CHECK_GE(kv_cache_cap->cache_size_in_bytes(), constant_bytes)
        << "no memory left for speculative target/draft fixed kv cache "
           "allocation";

    if (cache_cost.token_unit_bytes > 0 && draft_cost.token_unit_bytes > 0) {
      CHECK_EQ(cache_cost.block_size, draft_cost.block_size)
          << "Target/draft KV must share the block size.";
    }
    const int64_t target_common_unit_bytes = cache_cost.token_unit_bytes;
    const int64_t draft_common_unit_bytes = draft_cost.token_unit_bytes;
    const int64_t combined_unit_bytes =
        target_common_unit_bytes + draft_common_unit_bytes;
    const int64_t remaining_bytes =
        kv_cache_cap->cache_size_in_bytes() - constant_bytes;
    if (combined_unit_bytes > 0) {
      CHECK_GE(remaining_bytes, combined_unit_bytes)
          << "minimum DSV4 target/draft SWA caches leave insufficient memory "
             "for one compressed cache unit, swa_required="
          << readable_size(constant_bytes)
          << ", compressed_unit_required=" << readable_size(combined_unit_bytes)
          << ", available="
          << readable_size(kv_cache_cap->cache_size_in_bytes());
    }
    const int64_t token_unit_count =
        combined_unit_bytes > 0 ? remaining_bytes / combined_unit_bytes : 0;

    const int64_t adjusted_cache_size_in_bytes =
        cache_cost.constant_swa_bytes +
        token_unit_count * target_common_unit_bytes;
    CHECK_GT(adjusted_cache_size_in_bytes, 0)
        << "no memory left for speculative target/draft KV cache allocation";
    LOG(INFO) << "speculative kv cache capacity adjusted from "
              << readable_size(kv_cache_cap->cache_size_in_bytes()) << " to "
              << readable_size(adjusted_cache_size_in_bytes)
              << ", target_constant_bytes=" << cache_cost.constant_swa_bytes
              << ", draft_constant_bytes=" << draft_cost.constant_swa_bytes
              << ", target_common_unit_bytes=" << target_common_unit_bytes
              << ", draft_common_unit_bytes=" << draft_common_unit_bytes
              << ", token_unit_count=" << token_unit_count;
    kv_cache_cap->cache_size_in_bytes(adjusted_cache_size_in_bytes);
    token_mem = token_unit_count * target_common_unit_bytes;
  } else {
    CHECK(options.draft_options == nullptr)
        << "DSV4 draft options require draft model args";
    if (cache_cost.token_unit_bytes > 0) {
      CHECK_GE(token_mem, cache_cost.token_unit_bytes)
          << "minimum DSV4 SWA cache leaves insufficient memory for one "
             "compressed cache unit, swa_required="
          << readable_size(cache_cost.constant_swa_bytes)
          << ", compressed_unit_required="
          << readable_size(cache_cost.token_unit_bytes) << ", available="
          << readable_size(kv_cache_cap->cache_size_in_bytes());
    }
  }

  kv_cache_cap->swa_count(cache_cost.swa_count)
      .has_kv_cache(cache_cost.token_unit_bytes > 0);
  const int64_t kv_block_count = cache_cost.token_unit_bytes > 0
                                     ? token_mem / cache_cost.token_unit_bytes
                                     : 0;
  CHECK_GT(kv_cache_cap->swa_count(), 0) << "DSV4 swa_count must be > 0";
  if (cache_cost.token_unit_bytes > 0) {
    CHECK_GT(kv_block_count, 0)
        << "Declared KV tensors require a positive logical block count";
  }
  // Preserve the window-only estimator sentinel; speculative allocation
  // subsequently adopts the target count without creating KV tensors.
  kv_cache_cap->n_blocks(std::max<int64_t>(kv_block_count, 1));
}

void init_standard_counts(const ModelArgs& model_args,
                          const KVCacheEstimateOptions& options,
                          KVCacheCapacity* kv_cache_cap) {
  for (int64_t layer_id = 0; layer_id < kv_cache_cap->n_layers(); ++layer_id) {
    if (is_full_attention_layer(model_args, layer_id)) {
      ++kv_cache_cap->num_full_attention_layers();
    } else {
      ++kv_cache_cap->num_linear_attention_layers();
    }
  }

  if (kv_cache_cap->index_slot_size() > 0) {
    int64_t num_indexer_layers = kv_cache_cap->num_full_attention_layers();
    const std::vector<bool> indexer_layer_mask =
        resolve_indexer_cache_enabled_layers(model_args,
                                             kv_cache_cap->n_layers());
    if (!indexer_layer_mask.empty()) {
      num_indexer_layers = static_cast<int64_t>(std::count(
          indexer_layer_mask.begin(), indexer_layer_mask.end(), true));
    }
    kv_cache_cap->num_indexer_layers(num_indexer_layers);
  }

  const int64_t full_cache_block_size_in_bytes =
      standard_full_cache_block_size_in_bytes(*kv_cache_cap);
  const int64_t gdn_state_bytes = kv_cache_cap->num_linear_attention_layers() *
                                  kv_cache_cap->linear_slot_size();
  const int64_t kpool_state_bytes =
      kv_cache_cap->num_indexer_layers() * kv_cache_cap->kpool_tail_slot_size();
  int64_t request_state_bytes = 0;
  for (const auto& spec : model_request_state_specs(
           model_args, options.dtype, options.num_speculative_tokens)) {
    request_state_bytes += request_state_slot_bytes(spec);
  }
  const int64_t total_state_bytes =
      gdn_state_bytes + kpool_state_bytes + request_state_bytes;
  const bool auto_linear_state_slots =
      options.max_linear_state_cache_slots == 0;
  int64_t effective_max_linear_state_cache_slots =
      resolve_max_linear_state_cache_slots(options);
  // A positive value is a hard request inside calculate_linear_state_blocks.
  // Clamp a derived value before that call; an explicit flag still fails there.
  if (auto_linear_state_slots && effective_max_linear_state_cache_slots > 0 &&
      total_state_bytes > 0) {
    const int64_t budget_slots = std::max<int64_t>(
        max_linear_state_blocks(kv_cache_cap->cache_size_in_bytes(),
                                total_state_bytes,
                                full_cache_block_size_in_bytes) -
            kPaddingLinearStateBlocks,
        0);
    if (effective_max_linear_state_cache_slots > budget_slots) {
      LOG(WARNING) << "Derived linear-state cache slots "
                   << effective_max_linear_state_cache_slots
                   << " exceed the KV cache budget of " << budget_slots
                   << " slots; clamping to the budget.";
      effective_max_linear_state_cache_slots = budget_slots;
    }
  }
#if defined(USE_NPU)
  if (is_qwen3_5_target_model_type(model_args.model_type()) &&
      kv_cache_cap->num_linear_attention_layers() > 0) {
    constexpr int64_t kMegaGdnMaxLinearStateBlocks = 1024;
    const int64_t max_effective_slots =
        kMegaGdnMaxLinearStateBlocks - kPaddingLinearStateBlocks;
    if (auto_linear_state_slots &&
        effective_max_linear_state_cache_slots > max_effective_slots) {
      LOG(WARNING) << "Derived linear-state cache slots "
                   << effective_max_linear_state_cache_slots
                   << " exceed the Qwen3.5 MegaGdn limit of "
                   << max_effective_slots << " slots; clamping to the limit.";
      effective_max_linear_state_cache_slots = max_effective_slots;
    }
    CHECK_LE(effective_max_linear_state_cache_slots, max_effective_slots)
        << "Qwen3.5 MegaGdn supports at most " << kMegaGdnMaxLinearStateBlocks
        << " physical linear-state slots, "
        << "including " << kPaddingLinearStateBlocks << " padding slots.";
  }
#endif
  int64_t num_linear_state_blocks =
      calculate_linear_state_blocks(kv_cache_cap->cache_size_in_bytes(),
                                    total_state_bytes,
                                    full_cache_block_size_in_bytes,
                                    effective_max_linear_state_cache_slots);
  // Decode with prefix cache asks for ceil(1.5 * max_seqs_per_batch) live
  // slots. Keep that request only when it is smaller than the proportional
  // share of the KV cache; a large batch must not outgrow the ratio.
  if (auto_linear_state_slots &&
      options.instance_role == InstanceRole::DECODE &&
      options.enable_prefix_cache && options.max_seqs_per_batch > 0 &&
      total_state_bytes > 0) {
    const int64_t ratio_blocks =
        proportional_linear_state_blocks(kv_cache_cap->cache_size_in_bytes(),
                                         total_state_bytes,
                                         full_cache_block_size_in_bytes);
    num_linear_state_blocks = std::min(num_linear_state_blocks, ratio_blocks);
  }
#if defined(USE_NPU)
  if (is_qwen3_5_target_model_type(model_args.model_type()) &&
      kv_cache_cap->num_linear_attention_layers() > 0) {
    constexpr int64_t kMegaGdnMaxLinearStateBlocks = 1024;
    num_linear_state_blocks =
        std::min(num_linear_state_blocks, kMegaGdnMaxLinearStateBlocks);
  }
#endif
  kv_cache_cap->num_linear_state_blocks(num_linear_state_blocks);
  kv_cache_cap->linear_cache_size_in_bytes(
      kv_cache_cap->num_linear_state_blocks() * total_state_bytes);
  const int64_t available_full_cache_size_in_bytes =
      kv_cache_cap->cache_size_in_bytes() -
      kv_cache_cap->linear_cache_size_in_bytes();
  if (total_state_bytes > 0) {
    CHECK_GT(kv_cache_cap->cache_size_in_bytes(),
             kv_cache_cap->linear_cache_size_in_bytes())
        << "failed to reserve linear state cache for linear-attention "
           "layers: "
        << "max_seqs_per_batch (" << options.max_seqs_per_batch
        << ") is too large. Please reduce max_seqs_per_batch to less than "
        << kv_cache_cap->cache_size_in_bytes() / total_state_bytes - 2;
  }
  CHECK_GT(available_full_cache_size_in_bytes, 0)
      << "no memory left for full-attention kv cache after reserving linear "
         "state cache";
  if (options.prefill_layerwise_num_buffers > 0) {
    CHECK_EQ(kv_cache_cap->num_linear_attention_layers(), 0);
    CHECK_EQ(kv_cache_cap->kpool_tail_slot_size(), 0);
    const int64_t layers = kv_cache_cap->n_layers();
    const int32_t buffers = options.prefill_layerwise_num_buffers;
    CHECK_LE(buffers, layers);
    const int64_t device_block_bytes =
        prefill_layerwise_device_block_size_in_bytes(
            model_args, *kv_cache_cap, buffers);
    const int64_t device_blocks =
        available_full_cache_size_in_bytes / device_block_bytes;
    // Every layer, including resident layer 0, keeps a complete Host mirror.
    // Reserve one rounding unit for K, V, INDEX and INDEX_SCALE per layer.
    const int64_t alignment_headroom = layers * 4 * host_page_size();
    const int64_t host_cap = options.prefill_layerwise_host_memory_bytes;
    CHECK_GE(host_cap, 0);
    int64_t blocks = device_blocks;
    if (host_cap > 0) {
      CHECK_GT(host_cap, alignment_headroom)
          << "Prefill Host budget is too small: " << host_cap << " bytes for "
          << alignment_headroom << " bytes of alignment.";
      blocks = std::min(
          blocks,
          (host_cap - alignment_headroom) / full_cache_block_size_in_bytes);
    }
    kv_cache_cap->n_blocks(blocks);
  } else if (options.layerwise_split_size > 1) {
    kv_cache_cap->n_blocks(
        layerwise_split_block_count(model_args,
                                    options.layerwise_split_size,
                                    *kv_cache_cap,
                                    available_full_cache_size_in_bytes,
                                    /*additional_block_bytes=*/0));
  } else {
    kv_cache_cap->n_blocks(available_full_cache_size_in_bytes /
                           full_cache_block_size_in_bytes);
  }
  CHECK_GT(kv_cache_cap->n_blocks(), 0) << "no n_blocks for kv cache";
}

}  // namespace

CacheBlockCounts KVCacheCapacity::block_counts() const {
  CacheBlockCounts counts;
  if (has_kv_cache() && n_blocks() > 0) {
    counts.emplace(BlockType::KV, n_blocks());
  }
  if (swa_count() > 0) {
    counts.emplace(BlockType::SWA, swa_count());
  }
  // The estimator keeps padding slots even when the model has no state pool.
  if (linear_cache_size_in_bytes() > 0 && num_linear_state_blocks() > 0) {
    counts.emplace(BlockType::LINEAR, num_linear_state_blocks());
  }
  return counts;
}

bool KVCacheCapacity::set_block_counts(const CacheBlockCounts& counts) {
  const CacheBlockCounts limits = block_counts();
  if (counts.empty() || counts.size() != limits.size()) {
    return false;
  }
  for (const auto& [type, limit] : limits) {
    const auto count = counts.find(type);
    if (count == counts.end() || count->second <= 0 || count->second > limit) {
      return false;
    }
  }
  if (limits.contains(BlockType::KV)) {
    n_blocks(counts.at(BlockType::KV));
  }
  if (swa_count() > 0) {
    swa_count(counts.at(BlockType::SWA));
  }
  if (limits.contains(BlockType::LINEAR)) {
    num_linear_state_blocks(counts.at(BlockType::LINEAR));
  }
  return true;
}

void cache_block_counts_to_proto(const CacheBlockCounts& counts,
                                 proto::CacheBlockCounts* message) {
  message->clear_blocks();
  for (const auto& [type, count] : counts) {
    auto* entry = message->add_blocks();
    entry->set_block_type(static_cast<proto::BlockType>(type));
    entry->set_count(count);
  }
}

bool cache_block_counts_from_proto(const proto::CacheBlockCounts& message,
                                   CacheBlockCounts* counts) {
  CacheBlockCounts parsed;
  for (const auto& entry : message.blocks()) {
    if (!proto::BlockType_IsValid(entry.block_type()) || entry.count() <= 0 ||
        entry.count() > std::numeric_limits<int32_t>::max() ||
        !parsed
             .emplace(static_cast<BlockType>(entry.block_type()), entry.count())
             .second) {
      return false;
    }
  }
  *counts = std::move(parsed);
  return true;
}

SharedKPoolPlan plan_shared_kpool(KVCacheCapacity target_cap,
                                  KVCacheCapacity draft_cap,
                                  const ModelArgs& draft_args) {
  CHECK_EQ(target_cap.block_size(), draft_cap.block_size());
  CHECK_GT(target_cap.kpool_tail_slot_size(), 0);
  CHECK_GT(draft_cap.kpool_tail_slot_size(), 0);
  CHECK_EQ(draft_cap.num_linear_attention_layers(), 0);
  // Draft serves the target's requests and must retain the target's verify
  // window, even when its standalone estimate needs fewer slots or tokens.
  const int64_t draft_tail_len =
      std::max<int64_t>(target_cap.kpool_tail_len(), draft_args.index_kpool());
  const int64_t tail_element_bytes = kpool_tail_element_bytes(draft_args);
  const int64_t draft_slot_bytes =
      2 * tail_element_bytes * draft_tail_len * draft_args.index_head_dim();
  draft_cap.num_linear_state_blocks(target_cap.num_linear_state_blocks())
      .kpool_tail_len(draft_tail_len)
      .kpool_tail_slot_size(draft_slot_bytes)
      .linear_cache_size_in_bytes(draft_cap.num_indexer_layers() *
                                  target_cap.num_linear_state_blocks() *
                                  draft_slot_bytes);
  const int64_t state_bytes = target_cap.linear_cache_size_in_bytes() +
                              draft_cap.linear_cache_size_in_bytes();
  const int64_t budget = std::min(target_cap.cache_size_in_bytes(),
                                  draft_cap.cache_size_in_bytes());
  CHECK_GT(budget, state_bytes)
      << "no memory left after reserving target and draft KPool request state";
  const int64_t block_bytes =
      standard_full_cache_block_size_in_bytes(target_cap) +
      standard_full_cache_block_size_in_bytes(draft_cap);
  const int64_t n_blocks = (budget - state_bytes) / block_bytes;
  CHECK_GT(n_blocks, 0) << "no memory for a shared KPool block";
  target_cap.n_blocks(n_blocks).cache_size_in_bytes(budget);
  draft_cap.n_blocks(n_blocks).cache_size_in_bytes(budget);
  return {std::move(target_cap), std::move(draft_cap)};
}

std::vector<RequestStateSpec> model_request_state_specs(
    const ModelArgs& args,
    torch::ScalarType dtype,
    int64_t speculative_tokens) {
  std::vector<RequestStateSpec> specs;
  if (args.ple_layer_ids().empty()) {
    return specs;
  }
  CHECK_GE(speculative_tokens, 0);
  CHECK_GT(args.ngram_size(), 1);
  CHECK_GT(args.ple_conv_kernel_size(), 1);
  const int64_t checkpoints = speculative_tokens + 1;
  const int64_t history = (args.ple_conv_kernel_size() - 1) * args.ngram_size();
  const int64_t channels = args.hc_mult() * args.hidden_size();
  specs.reserve(args.ple_layer_ids().size() * 3);
  for (int64_t layer : args.ple_layer_ids()) {
    CHECK_GT(layer, 0);
    CHECK_LE(layer, args.n_layers());
    specs.emplace_back(RequestStateSpec{layer - 1,
                                        KVCacheTensorRole::PLE_TOKENS,
                                        {checkpoints, args.ngram_size() - 1},
                                        torch::kLong,
                                        args.eos_token_id()});
    specs.emplace_back(RequestStateSpec{layer - 1,
                                        KVCacheTensorRole::PLE_CONV,
                                        {checkpoints, history, channels},
                                        dtype,
                                        0});
    specs.emplace_back(RequestStateSpec{layer - 1,
                                        KVCacheTensorRole::PLE_LENGTH,
                                        {checkpoints},
                                        torch::kLong,
                                        -1});
  }
  return specs;
}

std::vector<bool> resolve_indexer_cache_enabled_layers(
    const ModelArgs& model_args,
    int64_t num_cache_layers) {
  if (!Platform::supports_dsa_indexer_cache_elision()) {
    return {};
  }
  std::vector<bool> layer_mask =
      layer::get_dsa_indexer_layer_mask(model_args, num_cache_layers);
  if (layer_mask.empty()) {
    return layer_mask;
  }
  for (int64_t layer_id = 0; layer_id < num_cache_layers; ++layer_id) {
    if (!is_full_attention_layer(model_args, layer_id)) {
      layer_mask[static_cast<size_t>(layer_id)] = false;
    }
  }
  return layer_mask;
}

std::vector<bool> build_layer_cache_owned(const ModelArgs& model_args,
                                          const LayerwiseSplitLayout& layout,
                                          int64_t num_layers) {
  std::vector<bool> layer_cache_owned;
  layer_cache_owned.reserve(static_cast<size_t>(num_layers));
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    layer_cache_owned.emplace_back(
        !is_full_attention_layer(model_args, layer_id) ||
        layout.owns(layer_id));
  }
  return layer_cache_owned;
}

int64_t estimate_layerwise_split_block_count(
    const ModelArgs& model_args,
    int32_t layerwise_split_size,
    const KVCacheCapacity& kv_cache_cap,
    int64_t available_bytes,
    int64_t additional_block_bytes) {
  return layerwise_split_block_count(model_args,
                                     layerwise_split_size,
                                     kv_cache_cap,
                                     available_bytes,
                                     additional_block_bytes);
}

KVCacheCapacity estimate_kv_cache_capacity(
    const ModelArgs& model_args,
    const KVCacheEstimateOptions& options) {
  KVCacheCapacity kv_cache_cap;
  kv_cache_cap
      .cache_size_in_bytes(
          std::max(options.cache_size_in_bytes, static_cast<int64_t>(0)))
      .block_size(options.block_size);
  CHECK_GT(kv_cache_cap.cache_size_in_bytes(), 0)
      << "Available kv cache size must be greater than 0";
  const bool enable_dsv4_estimation =
      util::is_deepseek_v4_model_type(model_args.model_type());
  if (options.draft_model_args != nullptr) {
    CHECK(enable_dsv4_estimation)
        << "DSV4 speculative kv cache estimation only supports DeepSeek V4 "
           "target";
  }

  const int64_t dtype_size = static_cast<int64_t>(
      torch::scalarTypeToTypeMeta(options.dtype).itemsize());
  const int64_t cache_dtype_size =
      kv_cache_dtype_size(options.kv_cache_dtype, dtype_size);
  const bool enable_indexer_cache_quantization =
      options.indexer_cache_dtype == "int8";
  KPoolCacheLayout kpool_layout = options.kpool_layout;
  if (Platform::is_npu()) {
    kpool_layout = uses_npu_compressed_kpool_tail(model_args)
                       ? KPoolCacheLayout::COMPRESSED_WITH_TAIL
                       : KPoolCacheLayout::PACKED;
  }
  // Estimation is the only site that also honors the runtime enable_mla
  // config bit (every other caller has already committed to MLA via model
  // wiring), so AND it in here rather than pushing it into the helper.
  const bool enable_mla_kv_cache_quantization =
      model_args.enable_mla() &&
      util::enable_mla_packed_c8(options.kv_cache_dtype == "int8",
                                 model_args.model_type());
  const IndexCacheFootprint index_cache =
      estimate_index_cache_footprint(model_args,
                                     enable_indexer_cache_quantization,
                                     dtype_size,
                                     options.block_size,
                                     kpool_layout);
  const LinearCacheGeometry linear_cache =
      estimate_linear_cache_geometry(model_args, options, dtype_size);

  kv_cache_cap.slot_size(kv_slot_size(model_args, options, cache_dtype_size))
      .index_cache_sizes(index_cache.slot_size, index_cache.block_size)
      .kpool_layout(kpool_layout)
      .enable_indexer_cache_quant(enable_indexer_cache_quantization)
      .enable_mla_kv_cache_quant(enable_mla_kv_cache_quantization)
      .scale_slot_size(scale_slot_size(model_args, options))
      .linear_slot_size(linear_cache.bytes_per_slot)
      .linear_conv_state_len(linear_cache.conv_state_len)
      .linear_ssm_checkpoint_stride(linear_cache.ssm_checkpoint_stride)
      .n_layers(model_args.n_layers())
      .block_size(options.block_size);
  if (options.is_draft_engine && model_args.num_nextn_predict_layers() > 0) {
    kv_cache_cap.n_layers(model_args.num_nextn_predict_layers());
  }

  if (model_args.index_kpool_compress() &&
      kpool_layout == KPoolCacheLayout::COMPRESSED_WITH_TAIL) {
    CHECK_EQ(options.layerwise_split_size, 1)
        << "Compressed KPool requires owned layer caches.";
    CHECK_EQ(options.dtype, torch::kBFloat16);
    CHECK_EQ(options.block_size % model_args.index_kpool(), 0);
    const int64_t num_speculative_tokens =
        effective_num_speculative_tokens(options);
    if (uses_npu_compressed_kpool_tail(model_args)) {
      // Preserve one complete pool plus speculative rows that may be rejected.
      // The verify base token advances the committed sequence and is already
      // covered by the regular pool tail.
      kv_cache_cap.kpool_tail_len(model_args.index_kpool() +
                                  num_speculative_tokens);
    } else {
      // Preserve the MLU asynchronous handoff window.
      const int64_t window =
          num_speculative_tokens > 0 ? 2 * (num_speculative_tokens + 1) : 0;
      kv_cache_cap.kpool_tail_len(model_args.index_kpool() + window);
    }
    const int64_t tail_element_bytes = kpool_tail_element_bytes(model_args);
    kv_cache_cap.kpool_tail_slot_size(2 * tail_element_bytes *
                                      kv_cache_cap.kpool_tail_len() *
                                      model_args.index_head_dim());
  }

  if (enable_dsv4_estimation) {
    init_dsv4_counts(model_args, options, &kv_cache_cap);
  } else {
    init_standard_counts(model_args, options, &kv_cache_cap);
  }
  return kv_cache_cap;
}

SpeculativeFullAttentionBlockCost
estimate_speculative_full_attention_block_cost(
    const KVCacheCapacity& target_kv_cache_cap,
    const KVCacheCapacity& draft_kv_cache_cap,
    bool draft_body_uses_tp1,
    bool draft_manages_own_kv_shape) {
  const int64_t block_size = target_kv_cache_cap.block_size();
  CHECK_GT(block_size, 0) << "kv cache block size must be greater than 0";

  const int64_t target_full_attention_slot_size =
      target_kv_cache_cap.slot_size() + target_kv_cache_cap.index_slot_size() +
      target_kv_cache_cap.scale_slot_size();
  const int64_t draft_full_attention_slot_size =
      draft_kv_cache_cap.slot_size() + draft_kv_cache_cap.index_slot_size() +
      draft_kv_cache_cap.scale_slot_size();
  // An MTP draft body running TP1 and an algorithm whose worker rebuilds the
  // draft cache from the draft ModelArgs
  // (SpeculativeConfig::draft_manages_own_kv_shape) are both sized by the
  // draft's own slot geometry; only workers that reuse the target
  // KVCacheShape require the draft slot to fit within the target's.
  const bool draft_uses_own_kv_shape =
      draft_body_uses_tp1 || draft_manages_own_kv_shape;
  if (!draft_uses_own_kv_shape) {
    CHECK_LE(draft_full_attention_slot_size, target_full_attention_slot_size)
        << "draft full-attention kv cache slot size must not exceed target "
           "slot size because the current speculative worker allocates draft "
           "KV tensors with the target KVCacheShape";
  }
  const int64_t draft_allocated_full_attention_slot_size =
      draft_uses_own_kv_shape ? draft_full_attention_slot_size
                              : target_full_attention_slot_size;
  CHECK_GT(target_full_attention_slot_size, 0)
      << "target full-attention kv cache slot size must be greater than 0";
  CHECK_GT(draft_allocated_full_attention_slot_size, 0)
      << "draft full-attention kv cache slot size must be greater than 0";

  const int64_t target_full_attention_layers =
      std::max<int64_t>(target_kv_cache_cap.num_full_attention_layers(), 1);
  // Draft model has no linear-attention layers in the current MTP/Eagle path.
  const int64_t draft_full_attention_layers = draft_kv_cache_cap.n_layers();

  SpeculativeFullAttentionBlockCost cost;
  // The index term uses index_block_size() (block units), matching
  // standard_full_cache_block_size_in_bytes and the pre-extraction engine
  // formula: in compressed-tail layouts the block value is
  // block_size/kpool*pool_bytes (floor) while block_size*index_slot_size()
  // folds in the ceiling-divided slot and overestimates, which would shrink
  // the estimated block count.
  cost.target_full_attention_block_size_in_bytes =
      block_size * target_full_attention_layers *
          (target_kv_cache_cap.slot_size() +
           target_kv_cache_cap.scale_slot_size()) +
      target_kv_cache_cap.num_indexer_layers() *
          target_kv_cache_cap.index_block_size();
  cost.draft_full_attention_block_size_in_bytes =
      draft_uses_own_kv_shape ? block_size * draft_full_attention_layers *
                                        (draft_kv_cache_cap.slot_size() +
                                         draft_kv_cache_cap.scale_slot_size()) +
                                    draft_kv_cache_cap.num_indexer_layers() *
                                        draft_kv_cache_cap.index_block_size()
                              : block_size * draft_full_attention_layers *
                                    draft_allocated_full_attention_slot_size;
  return cost;
}

void apply_decode_dsa_host_budget(KVCacheCapacity& capacity,
                                  int64_t host_budget_bytes,
                                  int64_t selection_rows) {
  constexpr int64_t kRopeLatentBytes = (512 + 64) * sizeof(uint16_t);
  constexpr int64_t kLatentSelectionBytesPerLayer =
      kDecodeDsaSelectionTokens * kRopeLatentBytes;
  constexpr char kSelectionBudgetError[] =
      "Decode DSA selection buffers exceed the available HBM budget.";
  const int64_t layers = capacity.num_full_attention_layers();
  const int64_t index_layers = capacity.num_indexer_layers();
  const int64_t hbm_budget_bytes = capacity.cache_size_in_bytes();
  CHECK_GT(layers, 0);
  CHECK_GT(index_layers, 0);
  CHECK_EQ(capacity.block_size(), 128);
  CHECK_EQ(capacity.slot_size(), kRopeLatentBytes);
  CHECK_EQ(capacity.linear_cache_size_in_bytes(), 0);
  CHECK_GT(selection_rows, 0);
  CHECK_GT(hbm_budget_bytes, 0) << kSelectionBudgetError;

  const int64_t selection_pages =
      kDecodeDsaSelectionTokens / capacity.block_size();
  const int64_t index_selection_bytes_per_layer =
      (6 * kDecodeDsaSelectionTokens + selection_pages + 2) * sizeof(int32_t);
  const int64_t max_selection_row_bytes =
      (hbm_budget_bytes - 1) / selection_rows;
  CHECK_LE(layers, max_selection_row_bytes / kLatentSelectionBytesPerLayer)
      << kSelectionBudgetError;
  const int64_t latent_selection_row_bytes =
      layers * kLatentSelectionBytesPerLayer;
  CHECK_LE(index_layers,
           (max_selection_row_bytes - latent_selection_row_bytes) /
               index_selection_bytes_per_layer)
      << kSelectionBudgetError;
  const int64_t selection_row_bytes =
      latent_selection_row_bytes +
      index_layers * index_selection_bytes_per_layer;
  const int64_t selection_bytes = selection_rows * selection_row_bytes;

  const int64_t host_block_bytes =
      layers * capacity.block_size() * kRopeLatentBytes;
  const int64_t host_padding = 4 * layers * (host_page_size() - 1);
  CHECK_GT(host_budget_bytes, host_padding);
  const int64_t host_blocks = std::min<int64_t>(
      (host_budget_bytes - host_padding) / host_block_bytes,
      std::numeric_limits<int32_t>::max() / capacity.block_size());
  const int64_t device_block_bytes = index_layers * capacity.index_block_size();
  CHECK_GT(device_block_bytes, 0);
  const int64_t hbm_blocks =
      (hbm_budget_bytes - selection_bytes) / device_block_bytes;
  const int64_t blocks = std::min(host_blocks, hbm_blocks);
  CHECK_GT(blocks, 1)
      << "Decode DSA budget must hold the padding and at least one live block: "
      << "host_blocks=" << host_blocks << ", hbm_blocks=" << hbm_blocks;
  capacity.decode_dsa_host_block_limit(host_blocks)
      .decode_dsa_selection_bytes(selection_bytes)
      .n_blocks(blocks)
      .slot_size(0);
  LOG(INFO) << "Decode DSA Host budget: per-rank bytes=" << host_budget_bytes
            << ", max_host_blocks=" << host_blocks
            << ", selection_rows=" << selection_rows
            << ", selection_bytes=" << selection_bytes
            << ", index_block_bytes=" << device_block_bytes;
}

int64_t prefill_layerwise_device_block_size_in_bytes(
    const ModelArgs& model_args,
    const KVCacheCapacity& kv_cache_cap,
    int32_t num_buffers) {
  CHECK_GT(num_buffers, 0) << "num_buffers=" << num_buffers;
  CHECK_GT(kv_cache_cap.block_size(), 0)
      << "block_size=" << kv_cache_cap.block_size();
  CHECK_GT(kv_cache_cap.slot_size(), 0)
      << "slot_size=" << kv_cache_cap.slot_size();
  const int64_t layers = kv_cache_cap.n_layers();
  CHECK_GT(layers, 0) << "n_layers=" << layers;
  const std::vector<bool> index_mask =
      resolve_indexer_cache_enabled_layers(model_args, layers);
  const std::vector<char> index_slots = prefill_layerwise_index_slots(
      layers, num_buffers, kv_cache_cap.index_slot_size() > 0, index_mask);
  const int64_t physical_index_buffers =
      std::count(index_slots.begin(), index_slots.end(), 1);
  // index_block_size() already includes quantized indexer scale bytes;
  // scale_slot_size() describes main-KV quantization, excluded by eligibility.
  const int64_t device_block_bytes =
      static_cast<int64_t>(index_slots.size()) * kv_cache_cap.block_size() *
          kv_cache_cap.slot_size() +
      physical_index_buffers * kv_cache_cap.index_block_size();
  CHECK_GT(device_block_bytes, 0)
      << "Prefill layerwise Device slot bytes must be positive.";
  return device_block_bytes;
}

PrefillLayerwiseSpecPlan prefill_layerwise_blocks_with_draft(
    const ModelArgs& target_model_args,
    const KVCacheCapacity& target_capacity,
    const KVCacheCapacity& draft_capacity,
    int32_t num_buffers,
    int32_t draft_replicated_block_pages,
    bool draft_body_uses_tp1,
    bool draft_manages_own_kv_shape) {
  CHECK_GT(target_capacity.n_blocks(), 0)
      << "target n_blocks=" << target_capacity.n_blocks();
  CHECK_GT(draft_capacity.n_blocks(), 0)
      << "draft n_blocks=" << draft_capacity.n_blocks();
  CHECK_GE(draft_replicated_block_pages, 1)
      << "draft_replicated_block_pages=" << draft_replicated_block_pages;
  const int64_t target_device_block_bytes =
      prefill_layerwise_device_block_size_in_bytes(
          target_model_args, target_capacity, num_buffers);
  const SpeculativeFullAttentionBlockCost cost =
      estimate_speculative_full_attention_block_cost(
          target_capacity,
          draft_capacity,
          draft_body_uses_tp1,
          draft_manages_own_kv_shape);
  const int64_t draft_device_block_bytes =
      static_cast<int64_t>(draft_replicated_block_pages) *
      cost.draft_full_attention_block_size_in_bytes;
  const int64_t combined_device_block_bytes =
      target_device_block_bytes + draft_device_block_bytes;
  CHECK_GT(combined_device_block_bytes, 0)
      << "target_device_block_bytes=" << target_device_block_bytes
      << ", draft_device_block_bytes=" << draft_device_block_bytes;
  const int64_t available_device_bytes =
      target_capacity.cache_size_in_bytes() -
      target_capacity.linear_cache_size_in_bytes();
  CHECK_GT(available_device_bytes, 0)
      << "No Device memory left for target/draft KV cache.";
  const int64_t n_blocks =
      std::min(target_capacity.n_blocks(),
               available_device_bytes / combined_device_block_bytes);
  return {n_blocks,
          target_capacity.linear_cache_size_in_bytes() +
              n_blocks * combined_device_block_bytes};
}

}  // namespace xllm
