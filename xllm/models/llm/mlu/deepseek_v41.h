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

#pragma once

#include <algorithm>

#include "framework/config/scheduler_config.h"
#include "framework/kv_cache/deepseek_v4_cache_policy.h"
#include "framework/model/aux_hidden_capture.h"
#include "framework/model/causal_lm.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "layers/common/deepseek_v4_rotary_embedding.h"
#include "layers/common/word_embedding.h"
#include "layers/mlu/deepseek_v41/deepseek_v41_decoder_layer.h"
#include "layers/mlu/deepseek_v41/deepseek_v41_engram_inputs.h"
#include "layers/mlu/deepseek_v41/deepseek_v41_metadata.h"
#include "models/llm/deepseek_v41.h"
#include "models/llm/llm_model_base.h"

namespace xllm::mlu::model {
class DeepseekV41GraphState final : public ModelGraphMetadataState {
 public:
  void finish_input_consumption() override {
    if (engram_) {
      engram_->finish_consumption();
    }
  }

  layer::Csa2Context shared_;
  std::optional<ModelInputParams> verify_input_;
  // Created by the first metadata preparation of this bucket.
  std::unique_ptr<layer::DeepseekV41EngramInputs::GraphState> engram_;
};

class DeepseekV41ModelImpl : public torch::nn::Module {
 public:
  explicit DeepseekV41ModelImpl(const ModelContext& context)
      : DeepseekV41ModelImpl(context, "layers") {
    build_decoder_layers(context);
  }

 protected:
  DeepseekV41ModelImpl(const ModelContext& context, std::string layer_stack)
      : layer_stack_(std::move(layer_stack)),
        model_args_(context.get_model_args()),
        options_(context.get_tensor_options()),
        aux_capture_(context.get_model_args(),
                     context.get_tensor_options(),
                     SchedulerConfig::get_instance().max_tokens_per_batch()) {
    const auto& args = context.get_model_args();
    const auto& options = context.get_tensor_options();
    const auto rope_options = options.dtype(torch::kFloat32);
    const auto& parallel = context.get_parallel_args();
    cp_size_ = parallel.cp_size();
    cp_group_ = parallel.cp_group_;
    if (cp_size_ > 1) {
      CHECK_EQ(parallel.dp_size(), 1) << "V4.1 CP with DP is not supported";
      CHECK_EQ(parallel.kv_split_size_effective(), 1);
      CHECK_EQ(parallel.layerwise_split_size(), 1);
      CHECK_EQ(parallel.ep_size(), cp_size_ * parallel.tp_group_->world_size());
    }
    CHECK_LE(args.num_speculative_tokens() + 1, kDsv41CompressStateRows);
    embed_tokens_ =
        register_module("embed_tokens", layer::WordEmbedding(context));
    norm_ = register_module("norm", layer::RMSNorm(context));
    // The plain SWA layers do not use YaRN; every CSA2 layer does.
    layer::DeepseekV4RotaryEmbedding plain(args.qk_rope_head_dim(),
                                           args.max_position_embeddings(),
                                           true,
                                           args.rope_theta(),
                                           args.compress_rope_theta(),
                                           1,
                                           1,
                                           args.beta_fast(),
                                           args.beta_slow(),
                                           1,
                                           0,
                                           0,
                                           0,
                                           rope_options);
    layer::DeepseekV4RotaryEmbedding compressed(
        args.qk_rope_head_dim(),
        args.max_position_embeddings(),
        true,
        args.rope_theta(),
        args.compress_rope_theta(),
        args.factor(),
        1,
        args.beta_fast(),
        args.beta_slow(),
        1,
        0,
        0,
        args.rope_scaling_original_max_position_embeddings(),
        rope_options);
    plain_rope_ = plain.get_cos_sin_cache("default");
    compressed_rope_ = compressed.get_cos_sin_cache("c4");
  }

  void build_decoder_layers(const ModelContext& context) {
    CHECK(layers_.empty());
    layers_.reserve(model_args_.n_layers());
    for (int32_t id = 0; id < model_args_.n_layers(); ++id) {
      layers_.emplace_back(
          layer::DeepseekV41DecoderLayer(context, id, layer_stack_));
    }
    std::vector<layer::DeepseekV41Engram> engrams;
    engrams.reserve(layers_.size());
    for (const auto& layer : layers_) {
      engrams.emplace_back(layer->engram());
    }
    const auto& parallel = context.get_parallel_args();
    engram_inputs_ = std::make_unique<layer::DeepseekV41EngramInputs>(
        std::move(engrams),
        parallel.tp_group_ ? parallel.tp_group_->world_size() : 1);
  }

 public:
  torch::Tensor get_input_embeddings(torch::Tensor tokens) {
    return embed_tokens_(tokens);
  }
  layer::WordEmbedding get_word_embedding() { return embed_tokens_; }
  void set_word_embedding(layer::WordEmbedding& embedding) {
    embed_tokens_ = embedding;
  }

  void load_hash_state(const StateDict& state) {
    engram_inputs_->load_hash_state(state);
  }

  void load_state_dict(const StateDict& state) {
    embed_tokens_->load_state_dict(state.get_dict_with_prefix(
        std::vector<std::string>{"embed.", "embed_tokens."}));
    norm_->load_state_dict(state.get_dict_with_prefix("norm."));
    for (size_t id = 0; id < layers_.size(); ++id) {
      layers_[id]->load_state_dict(state.get_dict_with_prefix(
          layer_stack_ + "." + std::to_string(id) + "."));
    }
  }

  void verify_loaded_weights() const {
    CHECK(embed_tokens_->is_weight_loaded()) << "Missing weight embed.weight";
    norm_->verify_loaded_weights(/*prefix=*/"norm.");
    for (size_t id = 0; id < layers_.size(); ++id) {
      layers_[id]->verify_loaded_weights(layer_stack_ + "." +
                                         std::to_string(id) + ".");
    }
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& input) {
    graph_state_ = dynamic_cast<DeepseekV41GraphState*>(state);
    CHECK(graph_state_ != nullptr);
    CHECK(input.meta.batch_forward_type.is_decode());
    graph_state_->verify_input_.reset();
    const ModelInputParams* grouped = &input;
    if (has_verify_rows(input)) {
      graph_state_->verify_input_ = group_verify_input(input);
      grouped = &*graph_state_->verify_input_;
    }
    const auto& metadata = *grouped;

    if (!graph_state_->engram_) {
      graph_state_->engram_ = engram_inputs_->create_graph_state(
          positions.numel(), positions.numel() / metadata.meta.num_sequences);
    }
    layer::deepseek_v41::prepare_workspace(graph_state_->shared_,
                                           metadata,
                                           model_args_,
                                           positions.numel(),
                                           options_);
    layer::deepseek_v41::prepare_metadata(
        graph_state_->shared_,
        metadata,
        positions,
        metadata.meta.actual_num_sequences,
        input.graph.kv_seq_len_capacity > 0
            ? input.graph.kv_seq_len_capacity
            : model_args_.max_position_embeddings());
    engram_inputs_->prepare_graph(*graph_state_->engram_, metadata);
  }

  void prepare_graph_forward_inputs(ModelGraphMetadataState* state,
                                    const torch::Tensor& tokens,
                                    const ModelInputParams& input) {
    auto* graph = dynamic_cast<DeepseekV41GraphState*>(state);
    CHECK(graph != nullptr);
    CHECK(graph->engram_ != nullptr)
        << "Graph metadata must be prepared before graph inputs";
    engram_inputs_->prefetch_graph(*graph->engram_, tokens, input);
  }

  ModelOutput forward(torch::Tensor tokens,
                      torch::Tensor positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& raw_input) {
    torch::NoGradGuard guard;
    // All ranks use the configured idle width, matching WorkerImpl's dummy
    // input, so MoE derives identical communication sizes on every DP shard.
    // Preserve empty attention metadata so decoder layers skip cache writes.
    const int32_t dummy_token_count = model_args_.dummy_token_count();
    CHECK_GT(dummy_token_count, 0);
    std::optional<ModelInputParams> dp_input;
    const auto& counts = raw_input.parallel.dp_global_token_nums;
    if (tokens.numel() == 0 ||
        std::find(counts.begin(), counts.end(), 0) != counts.end()) {
      dp_input = raw_input;
      auto& padded_counts = dp_input->parallel.dp_global_token_nums;
      std::replace(
          padded_counts.begin(), padded_counts.end(), 0, dummy_token_count);
    }
    if (tokens.numel() == 0) {
      dp_input->meta.q_max_seq_len = 0;
      tokens = torch::zeros({dummy_token_count}, tokens.options());
      positions = torch::zeros({dummy_token_count}, positions.options());
    }
    const auto& prepared_input = dp_input ? *dp_input : raw_input;
    std::optional<ModelInputParams> grouped_input;
    if (!raw_input.enable_graph && has_verify_rows(raw_input) &&
        prepared_input.meta.q_max_seq_len > 0 &&
        prepared_input.meta.num_sequences > 0) {
      grouped_input = group_verify_input(prepared_input);
    }
    const auto& input = raw_input.enable_graph && graph_state_->verify_input_
                            ? *graph_state_->verify_input_
                            : (grouped_input ? *grouped_input : prepared_input);
    // Started before the stack so host-table lookups overlap with it.
    auto engram_step = engram_inputs_->begin(
        tokens,
        input,
        input.enable_graph ? graph_state_->engram_.get() : nullptr);
    std::optional<layer::mlu_v4_cp::DeepseekV4CpContext> cp_context;
    if (cp_size_ > 1 && !input.enable_graph &&
        !input.use_dflash_proposal_attention && !input.is_spec_verify &&
        input.meta.num_speculative_tokens == 0 &&
        input.meta.batch_forward_type.no_decode()) {
      cp_context = layer::mlu_v4_cp::build_cp_context(
          cp_size_,
          cp_group_->rank(),
          cp_group_,
          layer::mlu_v4_cp::query_lengths_from_cumulative(
              input.attention.host.q_seq_lens, positions.numel()),
          positions);
    }
    // V4 geometry inserts dummy rows for empty halves. Keep V4.1 on the
    // replicated path for those batches so no dummy enters expert routing.
    if (cp_context) {
      const auto& geometry = cp_context->geometry;
      for (const auto& rows : geometry.scatter_rows_by_rank) {
        if (std::find(rows.begin(), rows.end(), geometry.total_tokens) !=
            rows.end()) {
          cp_context.reset();
          break;
        }
      }
    }
    torch::Tensor local_tokens = tokens;
    if (cp_context) {
      engram_step.use_cp_context(*cp_context);
      local_tokens = layer::mlu_v4_cp::shard_rows(tokens, *cp_context);
      positions = cp_context->local_positions;
      VLOG(1) << "DeepSeek-V4.1 PCP active: cp_size=" << cp_size_
              << ", cp_rank=" << cp_group_->rank()
              << ", global_tokens=" << tokens.numel()
              << ", local_tokens=" << local_tokens.numel();
    }
    torch::Tensor inputs_embeds = input.embedding.input_embedding;
    if (inputs_embeds.defined() && cp_context) {
      inputs_embeds = layer::mlu_v4_cp::shard_rows(inputs_embeds, *cp_context);
    }
    if (!inputs_embeds.defined()) {
      inputs_embeds = embed_tokens_(local_tokens);
    }
    torch::Tensor hidden =
        inputs_embeds.unsqueeze(1).repeat({1, model_args_.hc_mult(), 1});
    torch::Tensor pre =
        torch::zeros({local_tokens.numel(), model_args_.hc_mult()},
                     hidden.options().dtype(torch::kFloat32));
    pre.select(1, 0).fill_(1);
    layer::Csa2Context eager_shared;
    auto& shared = input.enable_graph ? graph_state_->shared_ : eager_shared;
    if (!input.enable_graph) {
      layer::deepseek_v41::prepare_metadata(
          shared,
          input,
          cp_context ? cp_context->global_positions : positions,
          input.meta.num_sequences);
      layer::deepseek_v41::prepare_workspace(
          shared, input, model_args_, positions.numel(), options_);
      if (cp_context) {
        shared.query_requests = shared.query_requests.index_select(
            0, cp_context->local_row_indices);
        shared.num_valid_input_rows.fill_(positions.numel());
      }
    }
    std::optional<layer::PendingMHC> pending;
    for (size_t id = 0; id < layers_.size(); ++id) {
      if (!input.synchronize_layer(id)) {
        return ModelOutput();
      }
      torch::Tensor captured;
      const bool capture =
          aux_capture_.should_capture(static_cast<int32_t>(id));
      hidden = layers_[id]->forward(hidden,
                                    pre,
                                    tokens,
                                    positions,
                                    model_args_.compress_ratios()[id] == 0
                                        ? plain_rope_
                                        : compressed_rope_,
                                    caches,
                                    input,
                                    shared,
                                    pending,
                                    can_defer_post(id),
                                    engram_step.layer(id),
                                    cp_context ? &*cp_context : nullptr,
                                    capture ? &captured : nullptr);
      if (capture) {
        aux_capture_.capture_layer(
            static_cast<int32_t>(id), captured, std::nullopt);
      }
      if (!input.record_layer(id, hidden.device())) {
        return ModelOutput();
      }
    }
    CHECK(!pending.has_value());
    hidden = kernel::mlu::fused_mul_reduce_sum(hidden, pre);
    auto [output, residual] = norm_(hidden, std::nullopt);
    // Capture still uses local query rows. Restore both outputs before the
    // worker selects global rows or passes target features to the draft.
    ModelOutput result = aux_capture_.finalize(output, residual);
    if (cp_context) {
      result.hidden_states =
          layer::mlu_v4_cp::gather_restore(output, *cp_context);
      if (result.aux_hidden_states.defined()) {
        result.aux_hidden_states = layer::mlu_v4_cp::gather_restore(
            result.aux_hidden_states, *cp_context);
      }
    }
    return result;
  }

 private:
  // Layer `id` may leave its post to the next layer's fused delayed-pre
  // boundary only when both layers run the fused MHC kernels and the next
  // layer neither injects Engram nor captures its entering residual.
  bool can_defer_post(size_t id) const {
    if (id + 1 >= layers_.size()) {
      return false;
    }
    const auto& next = layers_[id + 1];
    return layers_[id]->uses_fused_mhc() && next->uses_fused_mhc() &&
           !next->has_engram() &&
           !aux_capture_.should_capture(static_cast<int32_t>(id + 1));
  }

  // Generic verify expands each request into independent decode rows. V4.1
  // compression and Engram need the original contiguous request chunks.
  static bool has_verify_rows(const ModelInputParams& input) {
    return input.meta.num_speculative_tokens > 0 ||
           (!input.use_dflash_proposal_attention &&
            input.meta.batch_forward_type.is_decode() &&
            input.meta.q_max_seq_len == 1 &&
            input.execution_batch.num_reqs > 0 &&
            input.execution_batch.num_tokens > input.execution_batch.num_reqs);
  }

  static ModelInputParams group_verify_input(const ModelInputParams& input) {
    ModelInputParams grouped = input;
    const auto& prefix = input.execution_batch.query_start_loc;
    const int32_t real = input.execution_batch.num_reqs;
    CHECK_EQ(prefix.size(), static_cast<size_t>(real) + 1);
    CHECK_EQ(prefix.front(), 0);
    CHECK_LE(prefix.back(), input.meta.num_sequences);
    const int32_t padding = input.meta.num_sequences - prefix.back();
    const int32_t width = input.meta.num_speculative_tokens + 1;
    grouped.meta.num_sequences = real + (padding + width - 1) / width;
    grouped.meta.actual_num_sequences = real;
    grouped.meta.q_max_seq_len = 1;
    grouped.is_spec_verify = true;
    auto& host = grouped.attention.host;
    host.q_seq_lens = prefix;
    host.q_seq_lens.resize(grouped.meta.num_sequences + 1, prefix.back());
    host.kv_seq_lens = {0};
    const int32_t first_width = real > 0 ? prefix[1] : 1;
    bool uniform_width = true;
    for (int32_t seq = 0; seq < real; ++seq) {
      const int32_t first = prefix[seq];
      const int32_t end = prefix[seq + 1];
      CHECK_GT(end, first);
      CHECK_LE(end - first, 6);
      grouped.meta.q_max_seq_len =
          std::max(grouped.meta.q_max_seq_len, end - first);
      uniform_width = uniform_width && end - first == first_width;
      host.kv_seq_lens.push_back(host.kv_seq_lens.back() +
                                 input.attention.host.kv_seq_lens.at(end) -
                                 input.attention.host.kv_seq_lens.at(end - 1));
    }
    host.kv_seq_lens.resize(grouped.meta.num_sequences + 1,
                            host.kv_seq_lens.back());
    host.q_cu_seq_lens = host.q_seq_lens;
    if (uniform_width) {
      for (auto& entry : grouped.host_block_tables) {
        if (entry.block_type == BlockType::SWA ||
            entry.block_type == BlockType::KV) {
          entry.table = entry.table.slice(
              /*dim=*/0, /*start=*/0, prefix.back(), first_width);
        }
      }
      return grouped;
    }
    const std::vector<int64_t> first_rows(prefix.begin(), prefix.end() - 1);
    auto indices = torch::tensor(first_rows, torch::kInt64);
    for (auto& entry : grouped.host_block_tables) {
      if (entry.block_type == BlockType::SWA ||
          entry.block_type == BlockType::KV) {
        indices = indices.to(entry.table.device());
        entry.table = entry.table.index_select(/*dim=*/0, indices);
      }
    }
    return grouped;
  }

  std::unique_ptr<layer::DeepseekV41EngramInputs> engram_inputs_;
  DeepseekV41GraphState* graph_state_ = nullptr;  // Owned by the active graph.
  int32_t cp_size_ = 1;
  ProcessGroup* cp_group_ = nullptr;

 protected:
  std::string layer_stack_;
  ModelArgs model_args_;
  torch::TensorOptions options_;
  layer::WordEmbedding embed_tokens_{nullptr};
  layer::RMSNorm norm_{nullptr};
  std::vector<layer::DeepseekV41DecoderLayer> layers_;
  AuxHiddenCapture aux_capture_;
  torch::Tensor plain_rope_, compressed_rope_;
};
TORCH_MODULE(DeepseekV41Model);

class DeepseekV41ForCausalLMImpl final
    : public LlmForCausalLMImplBase<DeepseekV41Model> {
 public:
  explicit DeepseekV41ForCausalLMImpl(const ModelContext& context)
      : LlmForCausalLMImplBase<DeepseekV41Model>(context) {}
  bool requires_graph_forward_metadata() { return true; }
  std::unique_ptr<ModelGraphMetadataState>
  create_graph_forward_metadata_state() {
    return std::make_unique<DeepseekV41GraphState>();
  }
  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& input) {
    model_->prepare_graph_forward_metadata(state, positions, input);
  }
  void prepare_graph_forward_inputs(ModelGraphMetadataState* state,
                                    const torch::Tensor& tokens,
                                    const ModelInputParams& input) {
    model_->prepare_graph_forward_inputs(state, tokens, input);
  }
  void load_model(std::unique_ptr<ModelLoader> loader,
                  std::string prefix = "model.") override {
    if (!loader->model_args().engram_layer_ids().empty()) {
      model_->load_hash_state(layer::build_deepseek_v41_hash_state(
          loader->model_args(),
          loader->model_weights_path() + "/tokenizer.json"));
    }
    for (const auto& state : loader->get_state_dicts()) {
      // Both released checkpoints and HF exports are supported by stripping
      // their optional model. prefix without altering layer parameter names.
      std::unordered_map<std::string, torch::Tensor> normalized;
      for (auto it = state->begin(); it != state->end(); ++it) {
        const std::string name = it->first.rfind(prefix, 0) == 0
                                     ? it->first.substr(prefix.size())
                                     : it->first;
        if (loader->quant_args().is_compressed_tensors_w8a8_dynamic() &&
            (name == "layers.0.attn.wq_b.weight" ||
             name == "layers.0.ffn.experts.0.w1.weight")) {
          const auto& args = loader->model_args();
          const bool expert = name == "layers.0.ffn.experts.0.w1.weight";
          const std::vector<int64_t> shape =
              expert ? std::vector<int64_t>{args.moe_intermediate_size(),
                                            args.hidden_size() / 2}
                     : std::vector<int64_t>{args.n_heads() * args.head_dim(),
                                            args.q_lora_rank()};
          CHECK(it->second.scalar_type() == torch::kInt8 &&
                it->second.sizes().vec() == shape)
              << "Expected packed MLU integer weight: " << name;
        }
        normalized.emplace(name, it->second);
      }
      StateDict weights(std::move(normalized));
      model_->load_state_dict(weights);
      if (!embedding_mode_) {
        lm_head_->load_state_dict(weights.get_dict_with_prefix(
            tie_word_embeddings
                ? std::vector<std::string>{"embed.", "embed_tokens."}
                : std::vector<std::string>{"head.", "lm_head."}));
      }
    }
    model_->verify_loaded_weights();
    if (!embedding_mode_) {
      CHECK(lm_head_->is_weight_loaded()) << "Missing weight head.weight";
    }
  }
};
TORCH_MODULE(DeepseekV41ForCausalLM);
const bool deepseek_v41_graph_capabilities_registered = []() {
  MtpModelCapabilities capabilities;
  capabilities.enable_piecewise_graph = true;
  capabilities.supports_grouped_mtp_graph = true;
  capabilities.graph_dynamic_multi_block_tables = true;
  capabilities.graph_requires_cache_slots = false;
  ModelRegistry::register_mtp_capabilities("deepseek_v41", capabilities);
  return true;
}();
REGISTER_CAUSAL_MODEL(deepseek_v41, DeepseekV41ForCausalLM);
}  // namespace xllm::mlu::model
