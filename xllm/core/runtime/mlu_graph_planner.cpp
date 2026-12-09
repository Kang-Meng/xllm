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

#include "core/runtime/mlu_graph_planner.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "core/framework/config/speculative_config.h"
#include "core/framework/model/mtp_topk_state.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/util/utils.h"

namespace {
using xllm::BlockType;
using xllm::mlu::GraphLayout;

// Producer steps have no shared state and use the reserved empty schema. Reuse
// steps must satisfy the engine's fixed capability and this step's input
// contract; nullopt keeps an unsupported step on the eager path.
std::optional<std::vector<int64_t>> plan_topk_schema(
    const xllm::mlu::GraphStepMetadata& step,
    const xllm::mlu::GraphPlannerConfig& config) {
  const auto& state = step.params.mtp_topk_state;
  if (state == nullptr) {
    return std::vector<int64_t>{};
  }
  if (!config.options.is_draft_engine() ||
      !config.capabilities.supports_grouped_mtp_graph ||
      !config.capabilities.supports_native_index_share_for_iteration) {
    return std::nullopt;
  }
  const auto topk =
      std::dynamic_pointer_cast<const xllm::MtpTopkGraphState>(state);
  // Query lengths identify the graph attention input device; reuse state must
  // be on that device before graph-owned buffers are allocated or updated.
  const auto& q_seq_lens = step.params.attention.device.q_seq_lens;
  if (topk == nullptr || topk->num_rows() != step.tokens ||
      !q_seq_lens.defined() || topk->device() != q_seq_lens.device()) {
    return std::nullopt;
  }
  std::vector<int64_t> schema = topk->graph_schema();
  if (schema.empty()) {
    return std::nullopt;
  }
  return schema;
}

std::optional<int32_t> find_request_bucket(
    int64_t requests,
    const std::vector<int32_t>& buckets) {
  const auto bucket =
      std::lower_bound(buckets.begin(), buckets.end(), requests);
  if (bucket == buckets.end()) {
    return std::nullopt;
  }
  return *bucket;
}

bool has_zero_tokens(const std::vector<int32_t>& dp_token_nums) {
  return std::find(dp_token_nums.begin(), dp_token_nums.end(), 0) !=
         dp_token_nums.end();
}

bool dp_tokens_equal(const std::vector<int32_t>& dp_token_nums) {
  return dp_token_nums.empty() ||
         std::all_of(
             dp_token_nums.begin(),
             dp_token_nums.end(),
             [first_token_num = dp_token_nums.front()](int32_t token_num) {
               return token_num == first_token_num;
             });
}

bool is_dflash2_query(const xllm::runtime::Options& options,
                      const xllm::ModelInputParams& params) {
  return options.is_draft_engine() && options.dp_size() == 1 &&
         options.cp_size() == 1 && options.kv_cache_dtype() == "auto" &&
         xllm::SpeculativeConfig::is_dflash2_algorithm(
             options.speculative_algorithm()) &&
         params.meta.batch_forward_type.is_chunked_prefill() &&
         options.num_speculative_tokens() > 0 &&
         params.meta.q_max_seq_len == options.num_speculative_tokens() + 1;
}

bool allows_graph_mode(const xllm::runtime::Options& options,
                       const xllm::MtpModelCapabilities& capabilities,
                       const xllm::ModelInputParams& params) {
  if (options.is_draft_engine()) {
    return params.meta.batch_forward_type.is_decode() ||
           (capabilities.supports_grouped_mtp_graph &&
            is_dflash2_query(options, params));
  }
  const bool supports_target_verify =
      xllm::SpeculativeConfig::is_mtp_algorithm(
          options.speculative_algorithm()) ||
      (xllm::SpeculativeConfig::is_dflash2_algorithm(
           options.speculative_algorithm()) &&
       capabilities.replay_family == xllm::MtpReplayFamily::GLM5);
  if (options.enable_speculative_decode() && supports_target_verify &&
      capabilities.supports_grouped_mtp_graph) {
    return params.is_spec_verify &&
           params.meta.batch_forward_type.is_chunked_prefill();
  }
  return !params.is_spec_verify && params.meta.batch_forward_type.is_decode();
}

int32_t get_tp_size(const xllm::runtime::Options& options) {
  const int32_t world_size = options.world_size();
  const int32_t dp_size = options.dp_size();
  if (dp_size <= 1 || world_size < dp_size || world_size % dp_size != 0) {
    return 1;
  }
  return world_size / dp_size;
}

std::optional<int64_t> get_flat_verify_query_width(
    const xllm::mlu::GraphStepMetadata& step,
    const xllm::runtime::Options& options) {
  if (step.params.meta.num_speculative_tokens > 0) {
    return static_cast<int64_t>(step.params.meta.num_speculative_tokens) + 1;
  }
  // MTP flat verify carries its request widths in the execution batch.
  if (!options.enable_speculative_decode() ||
      options.enable_graph_mode_decode_no_padding()) {
    return 1;
  }
  const auto& batch = step.params.execution_batch;
  if (batch.num_reqs <= 0 || batch.num_tokens != step.tokens ||
      batch.num_scheduled_tokens.size() !=
          static_cast<size_t>(batch.num_reqs) ||
      step.tokens % batch.num_reqs != 0) {
    return std::nullopt;
  }
  const int64_t width = step.tokens / batch.num_reqs;
  if (!std::all_of(batch.num_scheduled_tokens.begin(),
                   batch.num_scheduled_tokens.end(),
                   [width](int32_t tokens) { return tokens == width; })) {
    return std::nullopt;
  }
  return width;
}

bool supports_ordinary_graph(const xllm::runtime::Options& options,
                             const xllm::ModelInputParams& params) {
  if (options.is_draft_engine() || params.is_spec_verify ||
      !params.meta.batch_forward_type.is_decode()) {
    return false;
  }
  if (params.meta.q_max_seq_len == 0 ||
      has_zero_tokens(params.parallel.dp_global_token_nums)) {
    return false;
  }
  const auto& token_nums = params.parallel.dp_global_token_nums;
  const auto& decode_flags = params.parallel.dp_is_decode;
  if (options.dp_size() > 1 &&
      token_nums.size() != static_cast<std::size_t>(options.dp_size())) {
    return false;
  }
  if (token_nums.size() <= 1) {
    return true;
  }
  if (decode_flags.size() != token_nums.size() ||
      std::find(decode_flags.begin(), decode_flags.end(), 0) !=
          decode_flags.end()) {
    return false;
  }
  return params.meta.q_max_seq_len == 1 || dp_tokens_equal(token_nums);
}

bool supports_grouped_graph(const xllm::runtime::Options& options,
                            const xllm::ModelInputParams& params,
                            bool cache_slots_required) {
  if (params.meta.q_max_seq_len <= 0 || params.meta.num_sequences <= 0 ||
      params.prefill_without_cache) {
    return false;
  }
  if (!dp_tokens_equal(params.parallel.dp_global_token_nums) ||
      has_zero_tokens(params.parallel.dp_global_token_nums)) {
    return false;
  }
  if (options.dp_size() > 1 &&
      (params.parallel.dp_global_token_nums.size() != options.dp_size() ||
       params.parallel.dp_is_decode.size() !=
           params.parallel.dp_global_token_nums.size() ||
       std::find(params.parallel.dp_is_decode.begin(),
                 params.parallel.dp_is_decode.end(),
                 0) != params.parallel.dp_is_decode.end())) {
    return false;
  }
  return (params.attention.device.block_tables.defined() ||
          params.has_swa_block_table()) &&
         params.attention.device.q_seq_lens.defined() &&
         params.attention.device.kv_seq_lens.defined() &&
         (cache_slots_required
              ? params.attention.device.new_cache_slots.defined()
              : params.has_swa_block_table());
}

std::optional<GraphLayout> get_input_layout(
    const xllm::mlu::GraphStepMetadata& step,
    const xllm::mlu::GraphPlannerConfig& config,
    bool grouped) {
  const auto& params = step.params;
  const int64_t tokens = step.tokens;
  const auto& offsets = params.attention.host.q_seq_lens;
  if (tokens <= 0 || offsets.size() < 2 || offsets.front() != 0 ||
      offsets.back() != tokens) {
    return std::nullopt;
  }
  const auto& spans = params.attention.host.kpool_query_lens;
  const int64_t tokens_per_request =
      grouped && params.meta.num_speculative_tokens > 0
          ? params.meta.num_speculative_tokens + 1
          : (spans.empty() ? offsets[1] : spans.front());
  if (tokens_per_request <= 0 || tokens % tokens_per_request != 0) {
    return std::nullopt;
  }
  GraphLayout layout;
  layout.tokens_per_request = tokens_per_request;
  layout.attention_row_query_len = offsets[1];
  if (layout.attention_row_query_len <= 0 ||
      params.meta.q_max_seq_len != layout.attention_row_query_len ||
      tokens_per_request % layout.attention_row_query_len != 0) {
    return std::nullopt;
  }
  for (std::size_t row = 1; row < offsets.size(); ++row) {
    if (offsets[row] - offsets[row - 1] != layout.attention_row_query_len) {
      return std::nullopt;
    }
  }
  layout.num_reqs = tokens / tokens_per_request;
  if (!spans.empty() &&
      (static_cast<int64_t>(spans.size()) != layout.num_reqs ||
       !std::all_of(
           spans.begin(), spans.end(), [tokens_per_request](int32_t span) {
             return span == tokens_per_request;
           }))) {
    return std::nullopt;
  }
  if (!grouped) {
    return layout;
  }
  if ((config.linear_state_required &&
       params.embedding.linear_state_ids.empty()) ||
      (!params.embedding.linear_state_ids.empty() &&
       params.embedding.linear_state_ids.size() != layout.num_reqs) ||
      (params.is_spec_verify &&
       (!params.num_accepted_tokens.defined() ||
        params.num_accepted_tokens.numel() != layout.num_reqs))) {
    return std::nullopt;
  }
  const auto& attention = params.attention.device;
  const int64_t attention_rows = tokens / layout.attention_row_query_len;
  bool paging_rows_match = true;
  if (!params.has_swa_block_table()) {
    paging_rows_match = attention.block_tables.defined() &&
                        attention.block_tables.size(0) == attention_rows;
  } else {
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      const torch::Tensor* table = params.host_block_tables.find(type);
      if (table != nullptr && (!table->defined() || table->dim() != 2 ||
                               table->size(0) != attention_rows)) {
        paging_rows_match = false;
        break;
      }
    }
  }
  if (attention.q_seq_lens.numel() != static_cast<int64_t>(offsets.size()) ||
      attention.kv_seq_lens.numel() != static_cast<int64_t>(offsets.size()) ||
      !paging_rows_match ||
      (config.capabilities.graph_requires_cache_slots &&
       attention.new_cache_slots.numel() != tokens) ||
      (params.embedding.linear_state_indices.defined() &&
       params.embedding.linear_state_indices.numel() != layout.num_reqs) ||
      (!params.linear_state_validity_mask.empty() &&
       params.linear_state_validity_mask.size() != layout.num_reqs)) {
    return std::nullopt;
  }
  return layout;
}

}  // namespace

namespace xllm::mlu {

std::size_t get_key_size(const GraphKey& key) {
  std::size_t size = 0;
  visit_graph_key(key, [&size](int64_t /*value*/) { ++size; });
  return size;
}

bool operator==(const GraphKey& lhs, const GraphKey& rhs) {
  return get_key_fields(lhs) == get_key_fields(rhs);
}

std::size_t GraphKeyHash::operator()(const GraphKey& key) const {
  std::size_t seed = 0;
  const auto hash_value = [&seed](int64_t value) {
    seed ^=
        std::hash<int64_t>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
  };
  visit_graph_key(key, hash_value);
  return seed;
}

MluGraphPlanner::MluGraphPlanner(GraphPlannerConfig config)
    : config_(std::move(config)) {
  const runtime::Options& options = config_.options;
  if (options.enable_graph_mode_decode_no_padding() || options.dp_size() <= 0) {
    return;
  }
  const int32_t max_local_requests =
      options.max_seqs_per_batch() / options.dp_size();
  decode_request_buckets_ = runtime::get_decode_graph_request_buckets(
      max_local_requests, /*speculative=*/false);
  speculative_request_buckets_ = runtime::get_decode_graph_request_buckets(
      max_local_requests, /*speculative=*/true);
}

// Grouped layouts count requests directly. Flat layouts count token rows and
// can use configured buckets only when the rows have a known request width.
int64_t MluGraphPlanner::select_graph_bucket(
    int64_t size,
    std::optional<int64_t> units_per_request,
    bool speculative) const {
  if (config_.options.enable_graph_mode_decode_no_padding()) {
    return size;
  }
  const int64_t width = units_per_request.value_or(1);
  if (size % width != 0) {
    return runtime::get_decode_graph_token_bucket(size,
                                                  /*enable_no_padding=*/false);
  }
  const int64_t requests = size / width;
  const auto& default_buckets =
      speculative || (config_.options.enable_speculative_decode() && width > 1)
          ? speculative_request_buckets_
          : decode_request_buckets_;
  const auto bucket = find_request_bucket(requests, default_buckets);
  const int64_t default_size = bucket ? *bucket * width
                                      : runtime::get_decode_graph_token_bucket(
                                            size, /*enable_no_padding=*/false);
  if (units_per_request && default_size != size) {
    const auto configured =
        find_request_bucket(requests, config_.configured_request_buckets);
    if (configured) {
      return std::min(default_size, *configured * width);
    }
  }
  return default_size;
}

std::optional<GraphLayout> MluGraphPlanner::get_graph_layout(
    const GraphStepMetadata& step,
    bool grouped,
    bool speculative) const {
  auto layout = get_input_layout(step, config_, grouped);
  if (!layout) {
    return std::nullopt;
  }

  const auto& options = config_.options;
  const int64_t tp = get_tp_size(options);
  if (grouped) {
    const int64_t requests = select_graph_bucket(
        layout->num_reqs, /*units_per_request=*/1, speculative);
    const int64_t alignment = tp / std::gcd(tp, layout->tokens_per_request);
    layout->padded_num_reqs = util::align_up(requests, alignment);
    layout->padded_num_tokens =
        layout->padded_num_reqs * layout->tokens_per_request;
    layout->cache_pad_slot = -1;
  } else {
    const auto& dp_tokens = step.params.parallel.dp_global_token_nums;
    const int64_t max_tokens =
        dp_tokens.size() > 1
            ? *std::max_element(dp_tokens.begin(), dp_tokens.end())
            : step.tokens;
    // Flat attention rows may describe individual tokens of a wider request.
    auto width = get_flat_verify_query_width(step, options);
    if (layout->tokens_per_request > width.value_or(1)) {
      width = layout->tokens_per_request;
    }
    const int64_t alignment = std::lcm(tp, layout->tokens_per_request);
    layout->padded_num_tokens = util::align_up(
        select_graph_bucket(max_tokens, width, speculative), alignment);
    if (layout->padded_num_tokens < step.tokens) {
      return std::nullopt;
    }
    layout->padded_num_reqs =
        layout->padded_num_tokens / layout->tokens_per_request;
    layout->cache_pad_slot = config_.capabilities.graph_cache_pad_slot;
  }
  return layout;
}

GraphDecision MluGraphPlanner::plan(const GraphStepMetadata& step) const {
  const ModelInputParams& params = step.params;
  const runtime::Options& options = config_.options;
  if (!allows_graph_mode(options, config_.capabilities, params)) {
    return EagerReason::NON_DECODE;
  }
  std::optional<std::vector<int64_t>> topk_schema =
      plan_topk_schema(step, config_);
  if (!topk_schema.has_value()) {
    return EagerReason::UNSUPPORTED_INPUT;
  }
  const bool speculative = options.is_draft_engine() || params.is_spec_verify ||
                           params.meta.num_speculative_tokens > 0;
  const bool grouped = config_.capabilities.supports_grouped_mtp_graph &&
                       (config_.state_required || speculative);
  if (grouped ? !supports_grouped_graph(
                    options,
                    params,
                    config_.capabilities.graph_requires_cache_slots)
              : !supports_ordinary_graph(options, params)) {
    return EagerReason::UNSUPPORTED_INPUT;
  }
  const auto layout = get_graph_layout(step, grouped, speculative);
  if (!layout) {
    return EagerReason::INVALID_LAYOUT;
  }
  if (layout->padded_num_tokens > config_.max_tokens) {
    return EagerReason::TOKEN_LIMIT;
  }
  GraphKey key;
  key.padded_num_tokens = layout->padded_num_tokens;
  key.padded_num_reqs = layout->padded_num_reqs;
  key.attention_row_query_len = layout->attention_row_query_len;
  key.has_input_embedding = params.embedding.input_embedding.defined();
  key.mtp_topk_schema = std::move(*topk_schema);
  if (params.has_swa_block_table()) {
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      const torch::Tensor* table = params.host_block_tables.find(type);
      if (table == nullptr) {
        continue;
      }
      CHECK_EQ(table->dim(), 2);
      key.multi_block_table_column_counts.push_back(
          config_.capabilities.graph_dynamic_multi_block_tables
              ? 0
              : table->size(1));
    }
  }
  if (get_key_size(key) > kMaxGraphKeyFields) {
    return EagerReason::UNSUPPORTED_INPUT;
  }
  return GraphPlan{*layout, std::move(key)};
}

}  // namespace xllm::mlu
