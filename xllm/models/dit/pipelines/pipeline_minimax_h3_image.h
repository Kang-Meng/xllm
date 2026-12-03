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

#include <glog/logging.h>
#include <torch/torch.h>
#if defined(USE_NPU)
#include <acl/acl.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common/message.h"
#include "core/framework/chat_template/jinja_chat_template.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/dit_model_context.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model_context.h"
#include "core/framework/model_loader.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/request/dit_input_sources.h"
#if defined(USE_NPU)
#include "core/layers/npu/loader/rolling_weight_buffer.h"
#endif
#include "core/runtime/dit_forward_params.h"
#include "models/dit/autoencoders/autoencoder_kl_minimax_h3_image.h"
#include "models/dit/schedulers/minimax_h3_scheduler.h"
#include "models/dit/transformers/transformer_minimax_h3_image.h"
#if defined(USE_NPU)
#include "models/dit/utils/dit_block_weight_manager.h"
#endif
#include "models/vlm/mposition/mposition.h"
#include "models/vlm/qwen3_vl.h"
#include "processors/multimodal_processor.h"

namespace xllm {
namespace minimax_h3 {

class MiniMaxH3ImagePipelineImpl final : public torch::nn::Module {
 public:
  explicit MiniMaxH3ImagePipelineImpl(const DiTModelContext& context)
      : device_(context.get_tensor_options().device()),
        world_group_(context.get_parallel_args().process_group_),
        text_encoder_group_(
            context.get_parallel_args().dit_text_encoder_tp_group_),
        output_rank_(context.get_parallel_args().rank() == 0) {
    const ParallelArgs& parallel = context.get_parallel_args();
#if defined(USE_NPU)
    use_rolling_load_ = LoadConfig::get_instance().enable_rolling_load() &&
                        parallel.tp_size() == 1 && device_.is_privateuseone();
#endif
    const int32_t vae_size = parallel.vae_size();
    CHECK_GT(vae_size, 0);
    if (vae_size > 1) {
      CHECK(parallel.dit_vae_group_ != nullptr);
      CHECK_EQ(parallel.dit_vae_group_->world_size(), vae_size);
      const auto layout = parallel.python_group_layouts_.find("dit_vae");
      CHECK(layout != parallel.python_group_layouts_.end());
      // `rank_per_group` lists a group's members by group-local rank, so the
      // decode root is rank 0 of the group that holds the output rank. Only
      // that group builds a decoder; the others are left without one.
      const auto& groups = layout->second;
      const auto output_group = std::find_if(
          groups.begin(), groups.end(), [](const std::vector<int32_t>& ranks) {
            return !ranks.empty() && ranks.front() == 0;
          });
      CHECK(output_group != groups.end())
          << "dit_vae groups must be ordered by group-local rank and the group "
             "holding the output rank must start with it";
      if (std::find(output_group->begin(),
                    output_group->end(),
                    parallel.rank()) != output_group->end()) {
        vae_group_ = parallel.dit_vae_group_;
      }
      CHECK_EQ(output_rank_, vae_group_ != nullptr && vae_group_->rank() == 0)
          << "the output rank must be the decode root of its VAE group";
    }
    CHECK(context.get_dit_config().selected_policy == PolicyType::None);
    const int32_t dit_ranks = parallel.tp_size() * parallel.sp_size();
    CHECK(dit_ranks == 1 || world_group_ != nullptr);
    if (world_group_ != nullptr) {
      CHECK_EQ(world_group_->world_size(), dit_ranks);
    }
    if (DiTConfig::get_instance().dit_enable_text_encoder()) {
      CHECK(text_encoder_group_ != nullptr)
          << "MiniMax-H3-Image in-process encoder requires a text encoder TP "
             "group";
      CHECK_EQ(text_encoder_group_->world_size(), dit_ranks)
          << "Set text_encoder_tp_size to the world size for the in-process "
             "encoder";
    }

    const ModelArgs& transformer_args = context.get_model_args("transformer");
    const ModelArgs& vae_args = context.get_model_args("vae");
    const auto& patch = transformer_args.wan_patch_size();
    CHECK_EQ(patch.size(), 3);
    patch_height_ = patch[1];
    patch_width_ = patch[2];
    channels_ = transformer_args.in_channels();
    text_dim_ = transformer_args.text_dim();
    CHECK_EQ(channels_, vae_args.latent_channels());
    const auto& downsample = vae_args.spatial_downsample_factors();
    spatial_ratio_ = std::accumulate(
        downsample.begin(), downsample.end(), int64_t{1}, std::multiplies<>());
    transformer_ = register_module(
        "transformer", MiniMaxH3ImageTransformer(context, use_rolling_load_));
    if (output_rank_ || vae_group_ != nullptr) {
      vae_ = register_module(
          "vae",
          MiniMaxH3ImageVae(vae_args, device_, spatial_ratio_, output_rank_));
    }
    if (output_rank_) {
      const auto options = torch::dtype(torch::kFloat32).device(device_);
      pixel_mean_ =
          torch::tensor({0.485f, 0.456f, 0.406f}, options).view({1, 3, 1, 1});
      pixel_std_ =
          torch::tensor({0.229f, 0.224f, 0.225f}, options).view({1, 3, 1, 1});
    }
  }

#if defined(USE_NPU)
  ~MiniMaxH3ImagePipelineImpl() override {
    if (use_rolling_load_) {
      // Tail refills can outlive the last forward call.
      torch::DeviceGuard guard(device_);
      const aclError result = aclrtSynchronizeDevice();
      if (result != ACL_SUCCESS) {
        LOG(ERROR)
            << "Failed to synchronize MiniMax-H3-Image rolling load, result="
            << result;
      }
    }
  }
#endif

  void load_model(std::unique_ptr<DiTModelLoader> loader) {
    const auto path =
        std::filesystem::path(loader->model_root_path()) / "pdd_config.json";
    std::ifstream file(path);
    CHECK(file.good()) << "Cannot open " << path;
    const nlohmann::json config = nlohmann::json::parse(file, nullptr, false);
    CHECK(config.is_object()) << "Invalid PDD config: " << path;
    const auto steps = config.find("num_inference_steps");
    CHECK(steps != config.end() && steps->is_number_integer() &&
          *steps == kImageSamplingSteps)
        << "Expected six PDD steps: " << path;
    const auto sigmas = config.find("sigmas");
    CHECK(sigmas != config.end() && sigmas->is_array() &&
          sigmas->size() == kImageSamplingSteps + 1)
        << "Expected seven PDD sigmas: " << path;
    double previous = 2.0;
    std::vector<float> timesteps;
    timesteps.reserve(kImageSamplingSteps + 1);
    for (const auto& sigma : *sigmas) {
      CHECK(sigma.is_number()) << "Non-numeric PDD sigma: " << path;
      const double value = sigma.get<double>();
      CHECK(std::isfinite(value) && value >= 0.0 && value <= 1.0 &&
            value < previous)
          << "Expected strictly descending PDD sigmas in [0, 1]: " << path;
      previous = value;
      const float timestep = static_cast<float>(1.0 - value);
      CHECK(timesteps.empty() || timestep > timesteps.back())
          << "PDD timesteps must be distinct in float32: " << path;
      timesteps.emplace_back(timestep);
    }
    CHECK_EQ(sigmas->front().get<double>(), 1.0);
    CHECK_EQ(previous, 0.0);
    // The reference sampler stores its sigma grid after an FP32 1-t round trip.
    sigmas_ = 1.0 - torch::tensor(timesteps);
    transformer_->load_model(loader->take_component_loader("transformer"));
#if defined(USE_NPU)
    if (use_rolling_load_) {
      init_rolling_transformer();
    }
#endif
    if (vae_) {
      vae_->load_model(loader->take_component_loader("vae"));
    }
    if (DiTConfig::get_instance().dit_enable_text_encoder()) {
      CHECK(loader->has_component("text_encoder"));
      const auto encoder_loader = loader->take_component_loader("text_encoder");
      load_text_encoder(
          ModelLoader::create(encoder_loader->model_weights_path()));
    }
  }

  DiTForwardOutput forward(const DiTForwardInput& input) {
    torch::NoGradGuard no_grad;
    const auto& params = input.generation_params;
    CHECK_EQ(input.batch_size, 1);
    CHECK_EQ(params.num_images_per_prompt, 1);
    CHECK_EQ(params.num_inference_steps, kImageSamplingSteps);
    CHECK_GT(params.width, 0);
    CHECK_GT(params.height, 0);

    validate_references(input.media_sources);
    const auto embedding =
        input.tensor_sources.get_named_tensor("prompt_embed");
    std::optional<NamedTensor> encoded_prompt;
    if (!embedding.has_value()) {
      CHECK(!text_encoder_.is_empty())
          << "Provide prompt_embed or enable the in-process encoder";
      CHECK_EQ(input.prompts.size(), 1);
      encoded_prompt =
          encode_prompt(input.prompts.front(), input.media_sources);
    }
    const NamedTensor& prompt =
        embedding.has_value() ? embedding->get() : *encoded_prompt;
    CHECK(prompt.tensor.defined() && prompt.tensor.is_floating_point());
    CHECK_EQ(prompt.tensor.dim(), 3);
    CHECK_EQ(prompt.tensor.size(0), 1);
    const int64_t text_count = prompt.tensor.size(1);
    CHECK_GT(text_count, 0);
    CHECK_EQ(prompt.tensor.size(2), text_dim_);
    const auto* prompt_tags = get_tensor_parameter<std::vector<int64_t>>(
        prompt.parameters, "prompt_token_tags");
    CHECK(prompt_tags != nullptr)
        << "MiniMax-H3-Image requires prompt_token_tags";
    const auto& tags = *prompt_tags;
    CHECK_EQ(tags.size(), static_cast<size_t>(text_count));
    CHECK(std::all_of(tags.begin(), tags.end(), [](int64_t tag) {
      return tag == 0 || tag == 1;
    })) << "MiniMax-H3-Image requires binary modality tags";
    const bool has_vision_tags =
        std::find(tags.begin(), tags.end(), 0) != tags.end();
    CHECK_EQ(has_vision_tags, !input.media_sources.empty())
        << "MiniMax-H3-Image prompt_embed must encode the supplied reference "
           "images";

    const auto options = torch::dtype(torch::kFloat32).device(device_);
    const auto index_options = options.dtype(torch::kInt64);
    const double canvas_scale = std::max(
        1.0,
        std::sqrt(kMinGenerationArea /
                  (static_cast<double>(params.height) * params.width)));
    const int64_t height =
        align(params.height * canvas_scale, spatial_ratio_ * patch_height_) /
        spatial_ratio_;
    const int64_t width =
        align(params.width * canvas_scale, spatial_ratio_ * patch_width_) /
        spatial_ratio_;

    torch::Generator generator =
        torch::make_generator<torch::CPUGeneratorImpl>();
    generator.set_current_seed(params.seed);
    std::vector<torch::Tensor> positions;
    positions.reserve(input.media_sources.size() + 2);
    torch::Tensor text_positions =
        torch::zeros({text_count, 3}, torch::kFloat32);
    text_positions.select(1, 0).copy_(
        torch::arange(text_count, torch::kFloat32));
    positions.emplace_back(std::move(text_positions));

    std::vector<torch::Tensor> references;
    references.reserve(input.media_sources.size());
    int64_t reference_count = 0;
    int64_t frame_position = text_count;
    for (const MediaNamedTensor& media : input.media_sources.entries()) {
      const int64_t input_h = media.tensor.size(2);
      const int64_t input_w = media.tensor.size(3);
      const int64_t short_edge = std::min(input_h, input_w);
      const double scale = static_cast<double>(std::clamp(
                               short_edge, int64_t{1024}, int64_t{2048})) /
                           static_cast<double>(short_edge);
      const int64_t resized_h =
          scale == 1.0 ? input_h
                       : align(input_h * scale, spatial_ratio_ * patch_height_);
      const int64_t resized_w =
          scale == 1.0 ? input_w
                       : align(input_w * scale, spatial_ratio_ * patch_width_);
      const int64_t latent_h =
          resized_h / spatial_ratio_ / patch_height_ * patch_height_;
      const int64_t latent_w =
          resized_w / spatial_ratio_ / patch_width_ * patch_width_;
      positions.emplace_back(
          frame_positions(latent_h, latent_w, frame_position++));
      reference_count += positions.back().size(0);
      if (output_rank_) {
        torch::Tensor pixels =
            resize(
                media.tensor.to(device_, torch::kFloat32), resized_h, resized_w)
                .slice(2, 0, resized_h / spatial_ratio_ * spatial_ratio_)
                .slice(3, 0, resized_w / spatial_ratio_ * spatial_ratio_);
        pixels = ((pixels.round().clamp(0.0, 255.0).div(255.0) - pixel_mean_) /
                  pixel_std_)
                     .unsqueeze(2);
        references.emplace_back(vae_->encode(pixels, generator)
                                    .slice(3, 0, latent_h)
                                    .slice(4, 0, latent_w));
      }
    }
    positions.emplace_back(frame_positions(height, width, frame_position));
    const int64_t target_count = positions.back().size(0);
    const int64_t row_count = text_count + reference_count + target_count;
    H3PreparedInputs prepared = transformer_->prepare(
        prompt.tensor, torch::cat(positions, /*dim=*/0).to(device_));
    torch::Tensor token_tags = torch::zeros({row_count}, index_options);
    token_tags.slice(0, 0, text_count)
        .copy_(torch::tensor(tags, torch::kInt64).to(device_));
    torch::Tensor timestep_indices = torch::zeros_like(token_tags);
    timestep_indices.narrow(0, text_count, reference_count).fill_(1);
    torch::Tensor reference_t = torch::full({1}, kReferenceTime, options);

    const int64_t row_width = channels_ * patch_height_ * patch_width_;
    torch::Tensor image_rows =
        torch::empty({1, reference_count + target_count, row_width}, options);
    torch::Tensor generated = image_rows.slice(1, reference_count);
    MiniMaxH3Scheduler scheduler;
    scheduler.set_sigmas(sigmas_, device_);
    if (output_rank_) {
      generated.copy_(pack(torch::randn({1, channels_, 1, height, width},
                                        generator,
                                        torch::dtype(torch::kFloat32))
                               .to(device_)));
      int64_t cursor = 0;
      for (const torch::Tensor& latent : references) {
        torch::Tensor noise =
            torch::randn(
                latent.sizes(), generator, torch::dtype(torch::kFloat32))
                .to(device_);
        torch::Tensor rows =
            pack(scheduler.scale_noise(latent, reference_t, noise));
        image_rows.narrow(1, cursor, rows.size(1)).copy_(rows);
        cursor += rows.size(1);
      }
    }
    if (world_group_ != nullptr && world_group_->world_size() > 1) {
      world_group_->broadcast(image_rows, /*root_rank=*/0);
    }
    std::function<void(int32_t)> before_layer;
    std::function<void(int32_t)> after_layer;
#if defined(USE_NPU)
    if (use_rolling_load_) {
      before_layer = [this](int32_t index) {
        rolling_transformer_.wait_h2d(index);
      };
      after_layer = [this](int32_t index) {
        rolling_transformer_.schedule_next_h2d(index);
      };
    }
#endif
    for (int64_t step = 0; step < kImageSamplingSteps; ++step) {
      torch::Tensor timestep = scheduler.timesteps()[step];
      torch::Tensor times = timestep.reshape({1});
      if (reference_count > 0) {
        times = torch::cat({times, reference_t});
      }
      torch::Tensor prediction = transformer_->forward(image_rows,
                                                       prepared,
                                                       times,
                                                       timestep_indices,
                                                       token_tags,
                                                       target_count,
                                                       step,
                                                       before_layer,
                                                       after_layer);
      generated.copy_(scheduler.step(prediction, timestep, generated));
    }

    DiTForwardOutput output;
    if (vae_) {
      torch::Tensor latent;
      if (output_rank_) {
        latent = generated
                     .reshape({1,
                               height / patch_height_,
                               width / patch_width_,
                               channels_,
                               patch_height_,
                               patch_width_})
                     .permute({0, 3, 1, 4, 2, 5})
                     .reshape({1, channels_, 1, height, width});
      } else {
        latent = torch::empty({1, channels_, 1, height, width}, options);
      }
      if (vae_group_ != nullptr) {
        latent = latent.contiguous();
        vae_group_->broadcast(latent, /*root_rank=*/0);
      }
      torch::Tensor decoded = vae_->decode(latent, vae_group_);
      if (output_rank_) {
        decoded =
            (decoded.squeeze(2) * pixel_std_ + pixel_mean_).clamp(0.0, 1.0);
        decoded = resize((decoded * 255.0).floor(), params.height, params.width)
                      .round()
                      .clamp(0.0, 255.0)
                      .div(255.0);
        output.tensors.emplace_back(std::move(decoded));
      }
    }
    if (world_group_ != nullptr && world_group_->world_size() > 1) {
      torch::Tensor barrier = torch::zeros({1}, options);
      world_group_->allreduce(barrier);
    }
    return output;
  }

 private:
  static constexpr double kMinGenerationArea = 2048.0 * 2048.0;
  static constexpr int64_t kMinReferenceEdge = 32;
  static constexpr float kReferenceTime = 0.999f;

#if defined(USE_NPU)
  void init_rolling_transformer() {
    torch::DeviceGuard guard(device_);
    auto loaders = transformer_->prepare_for_rolling_load();
    size_t slot_bytes = 0;
    for (const dit::BlockWeightLoader* loader : loaders) {
      slot_bytes = std::max(slot_bytes, loader->storage_size());
    }

    constexpr int32_t kMinRollingSlots = 2;
    const int32_t num_slots =
        std::max(LoadConfig::get_instance().rolling_load_num_rolling_slots(),
                 kMinRollingSlots);
    LOG(INFO) << "MiniMax-H3-Image rolling load enabled: blocks="
              << loaders.size() << ", slots=" << num_slots
              << ", slot_bytes=" << slot_bytes;
    auto buffer =
        std::make_shared<layer::RollingWeightBuffer>(num_slots, slot_bytes);
    rolling_transformer_.init(std::move(loaders), std::move(buffer), num_slots);
    rolling_transformer_.preload();
  }
#endif

  void load_text_encoder(std::unique_ptr<ModelLoader> loader) {
    ProcessGroup& group = *text_encoder_group_;
    CHECK(loader != nullptr);
    const int32_t max_tokens =
        SchedulerConfig::get_instance().max_tokens_per_batch();
    CHECK_GT(max_tokens, 0);
    const ModelArgs& model_args = loader->model_args();
    const TokenizerArgs& tokenizer_args = loader->tokenizer_args();
    std::shared_ptr<Tokenizer> tokenizer = loader->tokenizer();
    CHECK_EQ(model_args.model_type(), "qwen3_vl");
    CHECK_EQ(model_args.dtype(), "bfloat16");
    CHECK_GT(model_args.n_layers(), kTextEncoderCaptureLayer);
    CHECK(!tokenizer_args.chat_template().empty())
        << "MiniMax-H3-Image encoder requires its checkpoint chat template";
    CHECK(tokenizer != nullptr);

    text_encoder_max_tokens_ = max_tokens;
    text_encoder_model_args_ = model_args;
    text_encoder_model_args_.layers_to_capture({kTextEncoderCaptureLayer});
    text_encoder_model_args_.encoder_embedding_mode(/*value=*/false);
    text_encoder_model_args_.embedding_mode(/*value=*/true);
    ParallelArgs parallel_args(group.rank(), group.world_size(), &group);
    parallel_args.tp_size(group.world_size());
    parallel_args.tp_group_ = &group;
    const ModelContext context(
        parallel_args,
        text_encoder_model_args_,
        loader->quant_args(),
        torch::TensorOptions().device(device_).dtype(torch::kBFloat16));
    text_encoder_ = Qwen3_VLForConditionalGeneration(context);
    text_encoder_empty_kv_caches_.resize(
        static_cast<size_t>(text_encoder_model_args_.n_layers()));
    text_encoder_chat_template_ =
        std::make_unique<JinjaChatTemplate>(tokenizer_args);
    text_encoder_processor_ =
        create_multimodal_processor(text_encoder_model_args_,
                                    std::move(tokenizer),
                                    /*max_cache_items=*/0,
                                    tokenizer_args);
    CHECK(text_encoder_processor_ != nullptr);
    text_encoder_->load_model(std::move(loader));
    text_encoder_->eval();
    LOG(INFO) << "MiniMax-H3-Image in-process encoder loaded: TP="
              << group.world_size()
              << " capture_layer=" << kTextEncoderCaptureLayer;
  }

  NamedTensor encode_prompt(const std::string& prompt,
                            const DiTMediaSources& media_sources) {
    CHECK(!prompt.empty()) << "MiniMax-H3-Image requires a prompt";
    MMContentVec content;
    content.reserve(media_sources.size() * 2 + 1);
    MMInput mm_input;
    std::vector<MMInputItem> items;
    items.reserve(media_sources.size());
    size_t image_index = 0;
    for (const MediaNamedTensor& source : media_sources.entries()) {
      content.emplace_back(/*type=*/"text",
                           "Picture " + std::to_string(++image_index) + ": ");
      content.emplace_back(/*type=*/"image_url", ImageURL{});
      MMInputItem item;
      item.type = MMType::IMAGE;
      item.decode_image = prepare_vision_image(source.tensor);
      items.emplace_back(std::move(item));
    }
    mm_input.insert(items);
    content.emplace_back(/*type=*/"text", prompt);
    ChatMessages messages;
    messages.reserve(/*new_cap=*/1);
    messages.emplace_back(/*role=*/"user", content);
    std::optional<std::string> chat_prompt =
        text_encoder_chat_template_->apply(messages);
    CHECK(chat_prompt.has_value()) << "MiniMax-H3-Image chat template failed";
    MMData mm_data;
    if (!items.empty()) {
      CHECK(text_encoder_processor_->process_multimodal(mm_input, mm_data))
          << "MiniMax-H3-Image encoder media preprocessing failed";
    }
    std::vector<int32_t> token_ids;
    CHECK(text_encoder_processor_->process_prompt(
        *chat_prompt, mm_data, token_ids))
        << "MiniMax-H3-Image encoder prompt processing failed";
    CHECK(!token_ids.empty());
    CHECK_LE(token_ids.size(), static_cast<size_t>(text_encoder_max_tokens_))
        << "MiniMax-H3-Image encoder prompt exceeds max_tokens_per_batch";
    if (mm_data.valid()) {
      UpdateMMItemScheduleStateVisitor schedule_visitor(
          /*computed_token_num=*/0,
          static_cast<int32_t>(token_ids.size()),
          /*seq_idx=*/0);
      CHECK(mm_data.foreach (schedule_visitor))
          << "MiniMax-H3-Image failed to schedule encoder multimodal inputs";
    }
    auto [positions, position_delta] =
        text_encoder_position_generator_.generate(
            token_ids, mm_data, text_encoder_model_args_);
    static_cast<void>(position_delta);
    const torch::Tensor tokens =
        torch::tensor(token_ids, torch::TensorOptions().dtype(torch::kInt32))
            .to(device_);
    ModelInputParams params = build_text_encoder_input(tokens, mm_data);
    const ModelOutput output = text_encoder_->forward(
        tokens, positions.to(device_), text_encoder_empty_kv_caches_, params);
    return build_text_encoder_output(output.aux_hidden_states, token_ids);
  }

  NamedTensor build_text_encoder_output(
      const torch::Tensor& hidden_states,
      const std::vector<int32_t>& token_ids) const {
    CHECK(hidden_states.defined());
    CHECK_EQ(hidden_states.dim(), 2);
    CHECK_EQ(hidden_states.size(0), static_cast<int64_t>(token_ids.size()));
    CHECK_EQ(hidden_states.size(1), text_encoder_model_args_.hidden_size());

    std::vector<int64_t> token_tags;
    token_tags.reserve(token_ids.size());
    for (const int32_t token_id : token_ids) {
      const bool is_visual =
          token_id == text_encoder_model_args_.vision_start_token_id() ||
          token_id == text_encoder_model_args_.vision_end_token_id() ||
          token_id == text_encoder_model_args_.image_token_id();
      token_tags.emplace_back(is_visual ? 0 : 1);
    }
    return NamedTensor{
        .name = "prompt_embed",
        .tensor = hidden_states.unsqueeze(/*dim=*/0),
        .parameters = {{"prompt_token_tags", std::move(token_tags)}}};
  }

  ModelInputParams build_text_encoder_input(const torch::Tensor& tokens,
                                            const MMData& mm_data) {
    const int32_t length = static_cast<int32_t>(tokens.numel());
    ModelInputParams params;
    params.meta.num_sequences = 1;
    params.meta.actual_num_sequences = 1;
    params.meta.q_max_seq_len = length;
    params.meta.kv_max_seq_len = length;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.prefill_without_cache = true;
    params.attention.host.q_seq_lens = {length};
    params.attention.host.kv_seq_lens = {length};
#if defined(USE_NPU)
    params.attention.host.q_cu_seq_lens = {length};
#else
    params.attention.host.q_cu_seq_lens = {0, length};
#endif
    const torch::TensorOptions int_options =
        torch::TensorOptions().dtype(torch::kInt32).device(device_);
    params.attention.device.q_seq_lens = torch::tensor({length}, int_options);
    params.attention.device.kv_seq_lens = torch::tensor({length}, int_options);
    params.attention.device.q_cu_seq_lens =
        torch::tensor(params.attention.host.q_cu_seq_lens, int_options);
    if (!mm_data.valid()) {
      params.embedding.input_embedding =
          text_encoder_->get_input_embeddings(tokens, params);
      return params;
    }
    MMBatchData mm_batch(std::vector<MMData>{mm_data});
    EncoderInputGatherVisitor input_gather;
    CHECK(mm_batch.foreach (input_gather) && input_gather.finish(mm_batch))
        << "MiniMax-H3-Image encoder input gathering failed";
    mm_batch.to(device_);
    ModelInputParams multimodal_params;
    multimodal_params.multimodal.mm_data = mm_batch;
    const MMDict embeddings =
        text_encoder_->get_multimodal_embeddings(multimodal_params);
    EncoderOutputScatterVisitor output_scatter(embeddings);
    CHECK(mm_batch.foreach (output_scatter) && output_scatter.finish())
        << "MiniMax-H3-Image encoder output scattering failed";
    EncoderEmbeddingGatherVisitor embedding_gather(
        /*num_computed_tokens=*/{0}, /*num_scheduled_tokens=*/{length});
    CHECK(mm_batch.foreach (embedding_gather) &&
          embedding_gather.finish(mm_batch))
        << "MiniMax-H3-Image encoder embedding gathering failed";
    params.multimodal.mm_data = std::move(mm_batch);
    params.embedding.input_embedding =
        text_encoder_->get_input_embeddings(tokens, params);
    return params;
  }

  static torch::Tensor prepare_vision_image(const torch::Tensor& image) {
    constexpr int64_t kVisionShortEdge = 1024;
    constexpr int64_t kVisionAlignment = 32;
    const int64_t height = image.size(2);
    const int64_t width = image.size(3);
    const int64_t short_edge = std::min(height, width);
    torch::Tensor pixels = image.to(torch::kCPU);
    if (short_edge != kVisionShortEdge) {
      const double scale = static_cast<double>(kVisionShortEdge) /
                           static_cast<double>(short_edge);
      const auto aligned = [scale](int64_t size) {
        return static_cast<int64_t>(
                   std::nearbyint(size * scale / kVisionAlignment)) *
               kVisionAlignment;
      };
      // Match the client-side vision size while giving the VAE the original.
      pixels =
          torch::nn::functional::interpolate(
              pixels.to(torch::kFloat32),
              torch::nn::functional::InterpolateFuncOptions()
                  .size(std::vector<int64_t>{aligned(height), aligned(width)})
                  .mode(torch::kBicubic)
                  .align_corners(false)
                  .antialias(true))
              .round()
              .clamp(0.0, 255.0)
              .to(torch::kUInt8);
    }
    return pixels.squeeze(/*dim=*/0).contiguous();
  }

  // Diffusers hidden_states[50] is the output of decoder block 49.
  static constexpr int32_t kTextEncoderCaptureLayer = 49;

  static void validate_references(const DiTMediaSources& sources) {
    for (const MediaNamedTensor& media : sources.entries()) {
      CHECK_EQ(media.modality, "image");
      CHECK(media.tensor.defined());
      CHECK_EQ(media.tensor.dim(), 4);
      CHECK_EQ(media.tensor.size(0), 1);
      CHECK_EQ(media.tensor.size(1), 3);
      CHECK_GE(std::min(media.tensor.size(2), media.tensor.size(3)),
               kMinReferenceEdge);
    }
  }

  static int64_t align(double pixels, int64_t multiple) {
    return std::max(
        multiple,
        static_cast<int64_t>(std::nearbyint(pixels / multiple)) * multiple);
  }

  static torch::Tensor resize(const torch::Tensor& image,
                              int64_t height,
                              int64_t width) {
    if (image.size(2) == height && image.size(3) == width) {
      return image;
    }
    return torch::nn::functional::interpolate(
        image,
        torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{height, width})
            .mode(torch::kBicubic)
            .align_corners(false));
  }

  torch::Tensor pack(const torch::Tensor& latent) const {
    return latent
        .reshape({1,
                  channels_,
                  latent.size(3) / patch_height_,
                  patch_height_,
                  latent.size(4) / patch_width_,
                  patch_width_})
        .permute({0, 2, 4, 1, 3, 5})
        .reshape({1, -1, channels_ * patch_height_ * patch_width_});
  }

  torch::Tensor frame_positions(int64_t height,
                                int64_t width,
                                int64_t time) const {
    const double extent = std::sqrt(static_cast<double>(height) * width);
    const int64_t rows = height / patch_height_;
    const int64_t columns = width / patch_width_;
    // Generate fractional spatial positions in FP64 on CPU before NPU transfer.
    const torch::Tensor y =
        (torch::arange(rows, torch::kFloat64) * (patch_height_ / extent) +
         (1.0 - height / extent) * 0.5) *
        32.0;
    const torch::Tensor x =
        (torch::arange(columns, torch::kFloat64) * (patch_width_ / extent) +
         (1.0 - width / extent) * 0.5) *
        32.0;
    return torch::stack({torch::full({rows, columns}, time, torch::kFloat64),
                         y.view({rows, 1}).expand({rows, columns}),
                         x.view({1, columns}).expand({rows, columns})},
                        /*dim=*/-1)
        .reshape({-1, 3})
        .to(torch::kFloat32);
  }

  torch::Device device_;
  // The DiT runtime owns the groups for the lifetime of the pipeline.
  ProcessGroup* world_group_;
  ProcessGroup* text_encoder_group_;
  ProcessGroup* vae_group_ = nullptr;
  bool output_rank_;
  bool use_rolling_load_ = false;
  int64_t patch_height_ = 0;
  int64_t patch_width_ = 0;
  int64_t channels_ = 0;
  int64_t text_dim_ = 0;
  int64_t spatial_ratio_ = 0;
  MiniMaxH3ImageTransformer transformer_{nullptr};
  MiniMaxH3ImageVae vae_{nullptr};
  int32_t text_encoder_max_tokens_ = 0;
  ModelArgs text_encoder_model_args_;
  Qwen3_VLForConditionalGeneration text_encoder_{nullptr};
  std::vector<KVCache> text_encoder_empty_kv_caches_;
  std::unique_ptr<JinjaChatTemplate> text_encoder_chat_template_;
  std::unique_ptr<MultimodalProcessorBase> text_encoder_processor_;
  Qwen3VLMPositionGenerator text_encoder_position_generator_;
  torch::Tensor sigmas_;
  torch::Tensor pixel_mean_;
  torch::Tensor pixel_std_;
#if defined(USE_NPU)
  dit::DitRollingLoadManager rolling_transformer_;
#endif
};
TORCH_MODULE(MiniMaxH3ImagePipeline);

}  // namespace minimax_h3

REGISTER_DIT_MODEL(MiniMaxH3ImagePipeline, minimax_h3::MiniMaxH3ImagePipeline);

}  // namespace xllm
