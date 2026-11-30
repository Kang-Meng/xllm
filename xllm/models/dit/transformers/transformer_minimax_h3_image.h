/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/dit/transformers/transformer_minimax_h3.h"
#if defined(USE_NPU)
#include "models/dit/utils/dit_block_weight_manager.h"
#endif
#include "models/dit/utils/dit_parallel_mixin.h"

namespace xllm::minimax_h3 {

inline constexpr int64_t kImageSamplingSteps = 6;

class MiniMaxH3ImageTransformerImpl final : public torch::nn::Module,
                                            public dit::SequenceParallelMixin {
 public:
  MiniMaxH3ImageTransformerImpl(const DiTModelContext& context,
                                bool use_rolling_load)
      : dit::SequenceParallelMixin(context.get_parallel_args().dit_sp_group_) {
    const ParallelArgs& parallel = context.get_parallel_args();
    CHECK(parallel.tp_size() == 1 || parallel.dit_tp_group_ != nullptr);
    CHECK(parallel.sp_size() == 1 || parallel.dit_sp_group_ != nullptr);
    const ModelArgs& args = context.get_model_args("transformer");
    CHECK_EQ(args.n_heads() % (parallel.tp_size() * parallel.sp_size()), 0)
        << "MiniMax-H3-Image attention heads must be divisible by TP times SP";
    const torch::Device device = context.get_tensor_options().device();
    const ModelContext block_context(
        parallel,
        args,
        context.get_quant_args("transformer"),
        torch::dtype(torch::kBFloat16).device(device));
    const auto& patch = args.wan_patch_size();
    CHECK_EQ(patch.size(), 3);
    CHECK_EQ(patch[0], 1);
    CHECK_GT(patch[1], 0);
    CHECK_GT(patch[2], 0);
    const int64_t patch_dim = args.in_channels() * patch[1] * patch[2];
    const int64_t hidden_size = args.hidden_size();
    freq_dim_ = args.time_freq_dim();

    proj_in_ =
        register_module("proj_in", torch::nn::Linear(patch_dim, hidden_size));
    context_embedder_ = register_module(
        "context_embedder", torch::nn::Linear(args.text_dim(), hidden_size));
    time_embedder_ = register_module(
        "time_embedder",
        H3TimestepEmbedding(
            freq_dim_, args.time_embed_hidden_dim(), args.time_embed_dim()));
    rope_ = register_module(
        "rope", H3RotaryPosEmbed(args.rope_freq_dim(), args.rope_theta()));
    token_refiner_ = register_module("token_refiner",
                                     H3TokenRefiner(hidden_size,
                                                    args.n_heads(),
                                                    args.head_dim(),
                                                    args.ffn_dim(),
                                                    args.num_refiner_layers(),
                                                    args.norm_eps(),
                                                    args.qk_norm_eps(),
                                                    args.final_norm_eps(),
                                                    block_context));
    blocks_ = register_module("transformer_blocks", torch::nn::ModuleList());
    const torch::Device block_device =
        use_rolling_load ? torch::Device(torch::kCPU) : device;
    for (int64_t index = 0; index < args.num_layers(); ++index) {
      H3TransformerBlock block(hidden_size,
                               args.n_heads(),
                               args.head_dim(),
                               args.ffn_dim(),
                               args.time_embed_dim(),
                               args.norm_eps(),
                               args.qk_norm_eps(),
                               block_context,
                               parallel.dit_sp_group_);
      // Park each rolling block before allocating the next one.
      block->to(block_device, torch::kBFloat16);
      blocks_->push_back(std::move(block));
    }
    norm_out_ = register_module(
        "norm_out",
        H3AdaLayerNormOut(
            hidden_size, args.time_embed_dim(), args.final_norm_eps()));
    heads_ = register_module("pdd_proj_out", torch::nn::ModuleList());
    for (int64_t index = 0; index < kImageSamplingSteps; ++index) {
      heads_->push_back(torch::nn::Linear(hidden_size, patch_dim));
    }

    proj_in_->to(device, torch::kFloat32);
    context_embedder_->to(device, torch::kBFloat16);
    time_embedder_->to(device, torch::kFloat32);
    token_refiner_->to(device, torch::kBFloat16);
    norm_out_->to(device, torch::kBFloat16);
    heads_->to(device, torch::kFloat32);
  }

#if defined(USE_NPU)
  // The block modules own these loaders for the lifetime of the transformer.
  std::vector<dit::BlockWeightLoader*> prepare_for_rolling_load() {
    std::vector<dit::BlockWeightLoader*> loaders;
    loaders.reserve(blocks_->size());
    for (const auto& module : *blocks_) {
      auto* block = module->as<H3TransformerBlock>();
      block->build_weight_loader();
      loaders.push_back(&block->weight_loader());
    }
    return loaders;
  }
#endif

  H3PreparedInputs prepare(const torch::Tensor& prompt,
                           const torch::Tensor& positions) {
    const torch::Tensor& weight = context_embedder_->weight;
    return {token_refiner_->forward(context_embedder_->forward(
                prompt.to(weight.device(), weight.scalar_type()))),
            rope_->forward(positions)};
  }

  torch::Tensor forward(const torch::Tensor& image_rows,
                        const H3PreparedInputs& prepared,
                        const torch::Tensor& timesteps,
                        const torch::Tensor& timestep_indices,
                        const torch::Tensor& token_tags,
                        int64_t num_generated_rows,
                        int64_t step,
                        const std::function<void(int32_t)>& before_layer,
                        const std::function<void(int32_t)>& after_layer) {
    const torch::Tensor& text = prepared.text_embeds;
    torch::Tensor image = proj_in_->forward(image_rows.to(torch::kFloat32));
    // Image packs [text | references | target], so each stream occupies a
    // contiguous range and can be concatenated directly.
    torch::Tensor packed =
        torch::cat({text, image.to(text.scalar_type())}, /*dim=*/1);
    torch::Tensor projected_time =
        h3_timestep_embedding(timesteps,
                              freq_dim_,
                              /*flip_sin_to_cos=*/true,
                              /*downscale_freq_shift=*/0.0);
    torch::Tensor temb = time_embedder_->forward(projected_time);
    const torch::Tensor adaln_indices = timestep_indices * 3 + token_tags;
    const auto& rotary = prepared.rotary;
    // H3Attention uses the packed key to remove padding after its all-to-all
    // and attend over the original sequence and RoPE coordinates.
    const auto output = sequence_parallel_forward(
        {{kPackedSequenceTensorName, {packed, /*dim=*/1}},
         {"adaln_indices", {adaln_indices, /*dim=*/0}},
         {"timestep_indices", {timestep_indices, /*dim=*/0}}},
        [this,
         &temb,
         &rotary,
         num_generated_rows,
         step,
         &before_layer,
         &after_layer](const dit::SequenceParallelTensorMap& inputs) {
          torch::Tensor local = inputs.at(kPackedSequenceTensorName).first;
          const torch::Tensor& local_adaln = inputs.at("adaln_indices").first;
          torch::Tensor local_timesteps = inputs.at("timestep_indices").first;
          for (size_t index = 0; index < blocks_->size(); ++index) {
            const int32_t layer_index = static_cast<int32_t>(index);
            if (before_layer) {
              before_layer(layer_index);
            }
            local = blocks_->at<H3TransformerBlockImpl>(index).forward(
                local, temb, local_adaln, rotary.first, rotary.second);
            if (after_layer) {
              after_layer(layer_index);
            }
          }
          if (process_group_ == nullptr || process_group_->world_size() == 1) {
            const int64_t start = local.size(1) - num_generated_rows;
            local = local.slice(/*dim=*/1, start);
            local_timesteps = local_timesteps.slice(/*dim=*/0, start);
          }
          local = norm_out_->forward(local, temb, local_timesteps);
          torch::Tensor prediction =
              heads_->at<torch::nn::LinearImpl>(step).forward(
                  local.to(torch::kFloat32));
          return dit::SequenceParallelTensorMap{
              {kPackedSequenceTensorName, {prediction, /*dim=*/1}}};
        });
    const torch::Tensor& prediction =
        output.at(kPackedSequenceTensorName).first;
    return prediction.slice(/*dim=*/1, prediction.size(1) - num_generated_rows);
  }

  void load_model(std::unique_ptr<DiTFolderLoader> loader) {
    CHECK_EQ(
        loader->component_config().value("num_pdd_heads", kImageSamplingSteps),
        kImageSamplingSteps);
    bool input_weight = false;
    bool input_bias = false;
    bool context_weight = false;
    bool context_bias = false;
    std::array<bool, kImageSamplingSteps> head_weights{};
    std::array<bool, kImageSamplingSteps> head_biases{};
    for (const auto& shard : loader->get_state_dicts()) {
      weight::load_weight(
          *shard, "proj_in.weight", proj_in_->weight, input_weight);
      weight::load_weight(*shard, "proj_in.bias", proj_in_->bias, input_bias);
      weight::load_weight(*shard,
                          "context_embedder.weight",
                          context_embedder_->weight,
                          context_weight);
      weight::load_weight(*shard,
                          "context_embedder.bias",
                          context_embedder_->bias,
                          context_bias);
      time_embedder_->load_state_dict(
          shard->get_dict_with_prefix("time_embedder."));
      token_refiner_->load_state_dict(
          shard->get_dict_with_prefix("token_refiner."));
      norm_out_->load_state_dict(shard->get_dict_with_prefix("norm_out."));
      for (size_t index = 0; index < blocks_->size(); ++index) {
        blocks_->at<H3TransformerBlockImpl>(index).load_state_dict(
            shard->get_dict_with_prefix("transformer_blocks." +
                                        std::to_string(index) + "."));
      }
      for (size_t index = 0; index < heads_->size(); ++index) {
        const std::string prefix =
            "pdd_proj_out." + std::to_string(index) + ".";
        auto& head = heads_->at<torch::nn::LinearImpl>(index);
        weight::load_weight(
            *shard, prefix + "weight", head.weight, head_weights[index]);
        weight::load_weight(
            *shard, prefix + "bias", head.bias, head_biases[index]);
      }
    }
    CHECK(input_weight && input_bias) << "Missing H3 Image input projection";
    CHECK(context_weight && context_bias)
        << "Missing H3 Image context projection";
    time_embedder_->verify_loaded_weights("time_embedder.");
    token_refiner_->verify_loaded_weights("token_refiner.");
    norm_out_->verify_loaded_weights("norm_out.");
    for (size_t index = 0; index < blocks_->size(); ++index) {
      blocks_->at<H3TransformerBlockImpl>(index).verify_loaded_weights(
          "transformer_blocks." + std::to_string(index) + ".");
    }
    for (size_t index = 0; index < heads_->size(); ++index) {
      CHECK(head_weights[index] && head_biases[index])
          << "Missing PDD head " << index;
    }
  }

 private:
  int64_t freq_dim_ = 0;
  torch::nn::Linear proj_in_{nullptr};
  torch::nn::Linear context_embedder_{nullptr};
  H3TimestepEmbedding time_embedder_{nullptr};
  H3RotaryPosEmbed rope_{nullptr};
  H3TokenRefiner token_refiner_{nullptr};
  torch::nn::ModuleList blocks_{nullptr};
  H3AdaLayerNormOut norm_out_{nullptr};
  torch::nn::ModuleList heads_{nullptr};
};
TORCH_MODULE(MiniMaxH3ImageTransformer);

}  // namespace xllm::minimax_h3
