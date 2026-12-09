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
#include <torch_npu/csrc/aten/CustomFunctions.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/config/dit_config.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/framework/state_dict/utils.h"
#if defined(USE_NPU)
#include "core/kernels/npu/npu_ops_api.h"
#else
#include "models/dit/transformers/transformer_minimax_h3.h"
#endif
#include "models/dit/utils/minimax_h3_vae_tile.h"
#include "models/model_registry.h"

namespace xllm {
namespace minimax_h3_video {

class Conv3d1x1Impl final : public torch::nn::Module {
 public:
  Conv3d1x1Impl(int64_t in_channels, int64_t out_channels) {
    weight_ = register_parameter(
        "weight", torch::empty({out_channels, in_channels, 1, 1, 1}));
    bias_ = register_parameter("bias", torch::empty({out_channels}));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) const {
    return torch::conv3d(hidden_states,
                         weight_,
                         bias_,
                         /*stride=*/{1, 1, 1},
                         /*padding=*/{0, 0, 0},
                         /*dilation=*/{1, 1, 1},
                         /*groups=*/1);
  }

  void load_state_dict(const StateDict& state_dict) {
    weight::load_weight(state_dict, "weight", weight_, is_weight_loaded_);
    weight::load_weight(state_dict, "bias", bias_, is_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_weight_loaded_)
        << "weight is not loaded for " << prefix + "weight";
    CHECK(is_bias_loaded_) << "bias is not loaded for " << prefix + "bias";
  }

 private:
  torch::Tensor weight_;
  torch::Tensor bias_;
  bool is_weight_loaded_ = false;
  bool is_bias_loaded_ = false;
};
TORCH_MODULE(Conv3d1x1);

class CausalConv3dImpl final : public torch::nn::Module {
 public:
  CausalConv3dImpl(int64_t in_channels,
                   int64_t out_channels,
                   std::vector<int64_t> kernel_size,
                   std::vector<int64_t> stride,
                   int64_t spatial_padding,
                   int64_t temporal_padding,
                   bool reflect_spatial_padding)
      : spatial_padding_(spatial_padding),
        temporal_padding_(temporal_padding),
        reflect_spatial_padding_(reflect_spatial_padding) {
    conv_ = register_module(
        "conv",
        torch::nn::Conv3d(
            torch::nn::Conv3dOptions(in_channels, out_channels, kernel_size)
                .stride(stride)
                .padding({0, 0, 0})));
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    if (spatial_padding_ > 0) {
      auto options = torch::nn::functional::PadFuncOptions({spatial_padding_,
                                                            spatial_padding_,
                                                            spatial_padding_,
                                                            spatial_padding_,
                                                            0,
                                                            0});
      if (reflect_spatial_padding_) {
        options = options.mode(torch::kReflect);
      } else {
        options = options.mode(torch::kConstant);
      }
      hidden_states = torch::nn::functional::pad(hidden_states, options);
    }
    if (temporal_padding_ > 0) {
      hidden_states =
          torch::nn::functional::pad(hidden_states,
                                     torch::nn::functional::PadFuncOptions(
                                         {0, 0, 0, 0, temporal_padding_, 0})
                                         .mode(torch::kConstant));
    }
    return conv_->forward(hidden_states);
  }

  void load_state_dict(const StateDict& state_dict) {
    weight::load_weight(state_dict, "weight", conv_->weight, is_weight_loaded_);
    weight::load_weight(state_dict, "bias", conv_->bias, is_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_weight_loaded_)
        << "weight is not loaded for " << prefix + "weight";
    CHECK(is_bias_loaded_) << "bias is not loaded for " << prefix + "bias";
  }

 private:
  int64_t spatial_padding_ = 0;
  int64_t temporal_padding_ = 0;
  bool reflect_spatial_padding_ = true;
  torch::nn::Conv3d conv_{nullptr};
  bool is_weight_loaded_ = false;
  bool is_bias_loaded_ = false;
};
TORCH_MODULE(CausalConv3d);

class IsolatedGroupNormImpl final : public torch::nn::Module {
 public:
  IsolatedGroupNormImpl(int64_t groups, int64_t channels, double eps) {
    norm_ = register_module(
        "norm",
        torch::nn::GroupNorm(torch::nn::GroupNormOptions(groups, channels)
                                 .eps(eps)
                                 .affine(true)));
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    const int64_t batch_size = hidden_states.size(0);
    const int64_t channels = hidden_states.size(1);
    const int64_t frames = hidden_states.size(2);
    const int64_t height = hidden_states.size(3);
    const int64_t width = hidden_states.size(4);
    hidden_states = hidden_states.permute({0, 2, 1, 3, 4}).contiguous();
    hidden_states =
        hidden_states.view({batch_size * frames, channels, 1, height, width});
    hidden_states = norm_->forward(hidden_states);
    hidden_states =
        hidden_states.view({batch_size, frames, channels, height, width});
    return hidden_states.permute({0, 2, 1, 3, 4}).contiguous();
  }

  void load_state_dict(const StateDict& state_dict) {
    weight::load_weight(state_dict, "weight", norm_->weight, is_weight_loaded_);
    weight::load_weight(state_dict, "bias", norm_->bias, is_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_weight_loaded_)
        << "weight is not loaded for " << prefix + "weight";
    CHECK(is_bias_loaded_) << "bias is not loaded for " << prefix + "bias";
  }

 private:
  torch::nn::GroupNorm norm_{nullptr};
  bool is_weight_loaded_ = false;
  bool is_bias_loaded_ = false;
};
TORCH_MODULE(IsolatedGroupNorm);

class ResnetBlock3dImpl final : public torch::nn::Module {
 public:
  ResnetBlock3dImpl(int64_t in_channels,
                    int64_t out_channels,
                    int64_t groups,
                    double eps) {
    norm1_ =
        register_module("norm1", IsolatedGroupNorm(groups, in_channels, eps));
    conv1_ = register_module("conv1",
                             CausalConv3d(in_channels,
                                          out_channels,
                                          std::vector<int64_t>{3, 3, 3},
                                          std::vector<int64_t>{1, 1, 1},
                                          /*spatial_padding=*/1,
                                          /*temporal_padding=*/2,
                                          /*reflect_spatial_padding=*/true));
    norm2_ =
        register_module("norm2", IsolatedGroupNorm(groups, out_channels, eps));
    conv2_ = register_module("conv2",
                             CausalConv3d(out_channels,
                                          out_channels,
                                          std::vector<int64_t>{3, 3, 3},
                                          std::vector<int64_t>{1, 1, 1},
                                          /*spatial_padding=*/1,
                                          /*temporal_padding=*/2,
                                          /*reflect_spatial_padding=*/true));
    if (in_channels != out_channels) {
      has_shortcut_ = true;
      conv_shortcut_ =
          register_module("conv_shortcut",
                          CausalConv3d(in_channels,
                                       out_channels,
                                       std::vector<int64_t>{1, 1, 1},
                                       std::vector<int64_t>{1, 1, 1},
                                       /*spatial_padding=*/0,
                                       /*temporal_padding=*/0,
                                       /*reflect_spatial_padding=*/true));
    }
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    torch::Tensor residual = hidden_states;
    hidden_states =
        conv1_->forward(torch::silu(norm1_->forward(hidden_states)));
    hidden_states =
        conv2_->forward(torch::silu(norm2_->forward(hidden_states)));
    if (has_shortcut_) {
      residual = conv_shortcut_->forward(residual);
    }
    return residual + hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) {
    norm1_->load_state_dict(state_dict.get_dict_with_prefix("norm1."));
    conv1_->load_state_dict(state_dict.get_dict_with_prefix("conv1."));
    norm2_->load_state_dict(state_dict.get_dict_with_prefix("norm2."));
    conv2_->load_state_dict(state_dict.get_dict_with_prefix("conv2."));
    if (has_shortcut_) {
      conv_shortcut_->load_state_dict(
          state_dict.get_dict_with_prefix("conv_shortcut."));
    }
  }

  void verify_loaded_weights(const std::string& prefix) {
    norm1_->verify_loaded_weights(prefix + "norm1.");
    conv1_->verify_loaded_weights(prefix + "conv1.");
    norm2_->verify_loaded_weights(prefix + "norm2.");
    conv2_->verify_loaded_weights(prefix + "conv2.");
    if (has_shortcut_) {
      conv_shortcut_->verify_loaded_weights(prefix + "conv_shortcut.");
    }
  }

 private:
  IsolatedGroupNorm norm1_{nullptr};
  CausalConv3d conv1_{nullptr};
  IsolatedGroupNorm norm2_{nullptr};
  CausalConv3d conv2_{nullptr};
  bool has_shortcut_ = false;
  CausalConv3d conv_shortcut_{nullptr};
};
TORCH_MODULE(ResnetBlock3d);

class Downsample3dImpl final : public torch::nn::Module {
 public:
  Downsample3dImpl(int64_t channels,
                   int64_t temporal_stride,
                   int64_t spatial_stride)
      : spatial_stride_(spatial_stride) {
    conv_ = register_module(
        "conv",
        CausalConv3d(channels,
                     channels,
                     std::vector<int64_t>{3, 3, 3},
                     std::vector<int64_t>{
                         temporal_stride, spatial_stride, spatial_stride},
                     /*spatial_padding=*/0,
                     /*temporal_padding=*/2,
                     /*reflect_spatial_padding=*/true));
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    if (spatial_stride_ == 2) {
      hidden_states = torch::nn::functional::pad(
          hidden_states,
          torch::nn::functional::PadFuncOptions({0, 1, 0, 1, 0, 0})
              .mode(torch::kReflect));
    }
    return conv_->forward(hidden_states);
  }

  void load_state_dict(const StateDict& state_dict) {
    conv_->load_state_dict(state_dict.get_dict_with_prefix("conv."));
  }

  void verify_loaded_weights(const std::string& prefix) {
    conv_->verify_loaded_weights(prefix + "conv.");
  }

 private:
  int64_t spatial_stride_ = 1;
  CausalConv3d conv_{nullptr};
};
TORCH_MODULE(Downsample3d);

class DownBlock3dImpl final : public torch::nn::Module {
 public:
  DownBlock3dImpl(int64_t in_channels,
                  int64_t out_channels,
                  int64_t num_layers,
                  int64_t temporal_downsample_factor,
                  int64_t spatial_downsample_factor,
                  int64_t groups,
                  double eps) {
    resnets_ = register_module("resnets", torch::nn::ModuleList());
    for (int64_t layer = 0; layer < num_layers; ++layer) {
      resnets_->push_back(ResnetBlock3d(
          layer == 0 ? in_channels : out_channels, out_channels, groups, eps));
    }
    if (temporal_downsample_factor * spatial_downsample_factor > 1) {
      has_downsamplers_ = true;
      downsamplers_ = register_module("downsamplers", torch::nn::ModuleList());
      downsamplers_->push_back(Downsample3d(
          out_channels, temporal_downsample_factor, spatial_downsample_factor));
    }
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    for (const auto& module : *resnets_) {
      hidden_states = module->as<ResnetBlock3d>()->forward(hidden_states);
    }
    if (has_downsamplers_) {
      for (const auto& module : *downsamplers_) {
        hidden_states = module->as<Downsample3d>()->forward(hidden_states);
      }
    }
    return hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) {
    for (size_t index = 0; index < resnets_->size(); ++index) {
      resnets_[index]->as<ResnetBlock3d>()->load_state_dict(
          state_dict.get_dict_with_prefix("resnets." + std::to_string(index) +
                                          "."));
    }
    if (has_downsamplers_) {
      downsamplers_[0]->as<Downsample3d>()->load_state_dict(
          state_dict.get_dict_with_prefix("downsamplers.0."));
    }
  }

  void verify_loaded_weights(const std::string& prefix) {
    for (size_t index = 0; index < resnets_->size(); ++index) {
      resnets_[index]->as<ResnetBlock3d>()->verify_loaded_weights(
          prefix + "resnets." + std::to_string(index) + ".");
    }
    if (has_downsamplers_) {
      downsamplers_[0]->as<Downsample3d>()->verify_loaded_weights(
          prefix + "downsamplers.0.");
    }
  }

 private:
  torch::nn::ModuleList resnets_{nullptr};
  bool has_downsamplers_ = false;
  torch::nn::ModuleList downsamplers_{nullptr};
};
TORCH_MODULE(DownBlock3d);

class Encoder3dImpl final : public torch::nn::Module {
 public:
  explicit Encoder3dImpl(const ModelArgs& args) {
    const std::vector<int64_t>& channels = args.block_out_channels();
    const std::vector<int64_t>& spatial = args.spatial_downsample_factors();
    const std::vector<int64_t>& temporal = args.temporal_downsample_factors();
    CHECK(!channels.empty())
        << "MiniMax-H3 video VAE block_out_channels must not be empty";
    CHECK_EQ(spatial.size(), channels.size());
    CHECK_EQ(temporal.size(), channels.size());
    CHECK_GT(args.in_channels(), 0);
    CHECK_GT(args.latent_channels(), 0);
    CHECK_GT(args.layers_per_block(), 0);
    CHECK_GT(args.norm_num_groups(), 0);
    const bool reflect_spatial_padding =
        args.spatial_padding_mode() == "reflect";
    CHECK(reflect_spatial_padding || args.spatial_padding_mode() == "constant")
        << "MiniMax-H3 video VAE supports reflect or constant spatial padding";
    conv_in_ = register_module("conv_in",
                               CausalConv3d(args.in_channels(),
                                            channels[0],
                                            std::vector<int64_t>{3, 3, 3},
                                            std::vector<int64_t>{1, 1, 1},
                                            /*spatial_padding=*/1,
                                            /*temporal_padding=*/2,
                                            reflect_spatial_padding));
    down_blocks_ = register_module("down_blocks", torch::nn::ModuleList());
    for (size_t index = 0; index < channels.size(); ++index) {
      const int64_t in_channels =
          index == 0 ? channels[0] : channels[index - 1];
      down_blocks_->push_back(DownBlock3d(in_channels,
                                          channels[index],
                                          args.layers_per_block(),
                                          temporal[index],
                                          spatial[index],
                                          args.norm_num_groups(),
                                          args.norm_eps()));
    }
    norm_out_ = register_module(
        "norm_out",
        IsolatedGroupNorm(
            args.norm_num_groups(), channels.back(), args.norm_eps()));
    conv_out_ = register_module("conv_out",
                                CausalConv3d(channels.back(),
                                             2 * args.latent_channels(),
                                             std::vector<int64_t>{3, 3, 3},
                                             std::vector<int64_t>{1, 1, 1},
                                             /*spatial_padding=*/1,
                                             /*temporal_padding=*/2,
                                             reflect_spatial_padding));
  }

  torch::Tensor forward(torch::Tensor hidden_states) {
    hidden_states = conv_in_->forward(hidden_states);
    for (const auto& module : *down_blocks_) {
      hidden_states = module->as<DownBlock3d>()->forward(hidden_states);
    }
    hidden_states = torch::silu(norm_out_->forward(hidden_states));
    return conv_out_->forward(hidden_states);
  }

  void load_state_dict(const StateDict& state_dict) {
    conv_in_->load_state_dict(state_dict.get_dict_with_prefix("conv_in."));
    for (size_t index = 0; index < down_blocks_->size(); ++index) {
      down_blocks_[index]->as<DownBlock3d>()->load_state_dict(
          state_dict.get_dict_with_prefix("down_blocks." +
                                          std::to_string(index) + "."));
    }
    norm_out_->load_state_dict(state_dict.get_dict_with_prefix("norm_out."));
    conv_out_->load_state_dict(state_dict.get_dict_with_prefix("conv_out."));
  }

  void verify_loaded_weights(const std::string& prefix) {
    conv_in_->verify_loaded_weights(prefix + "conv_in.");
    for (size_t index = 0; index < down_blocks_->size(); ++index) {
      down_blocks_[index]->as<DownBlock3d>()->verify_loaded_weights(
          prefix + "down_blocks." + std::to_string(index) + ".");
    }
    norm_out_->verify_loaded_weights(prefix + "norm_out.");
    conv_out_->verify_loaded_weights(prefix + "conv_out.");
  }

 private:
  CausalConv3d conv_in_{nullptr};
  torch::nn::ModuleList down_blocks_{nullptr};
  IsolatedGroupNorm norm_out_{nullptr};
  CausalConv3d conv_out_{nullptr};
};
TORCH_MODULE(Encoder3d);

class RotaryPosEmbedImpl final : public torch::nn::Module {
 public:
  RotaryPosEmbedImpl(int64_t dim, double theta) : dim_(dim), theta_(theta) {
    CHECK_EQ(dim_ % 6, 0) << "MiniMax-H3 video RoPE dim must be divisible by 6";
  }

  std::pair<torch::Tensor, torch::Tensor> forward(
      const torch::Tensor& position_ids) const {
    torch::Tensor exponent = torch::arange(0,
                                           dim_,
                                           6,
                                           torch::TensorOptions()
                                               .dtype(torch::kFloat32)
                                               .device(position_ids.device()));
    exponent = exponent / static_cast<double>(dim_);
    torch::Tensor inv_freq =
        torch::pow(torch::full_like(exponent, theta_), -exponent);
    torch::Tensor angles = 2.0 * std::numbers::pi * position_ids.unsqueeze(-1) *
                           inv_freq.view({1, 1, 1, -1});
    angles = angles.flatten(/*start_dim=*/2, /*end_dim=*/3);
    angles = torch::cat({angles, angles}, -1).unsqueeze(2);
    return {torch::cos(angles), torch::sin(angles)};
  }

 private:
  int64_t dim_;
  double theta_;
};
TORCH_MODULE(RotaryPosEmbed);

inline torch::Tensor apply_rotary(const torch::Tensor& hidden_states,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin) {
  const int64_t rotary_dim = cos.size(-1);
  torch::Tensor rotary = hidden_states.slice(-1, 0, rotary_dim);
  torch::Tensor pass = hidden_states.slice(-1, rotary_dim);
  std::vector<torch::Tensor> chunks = rotary.chunk(2, -1);
  torch::Tensor rotated = torch::cat({-chunks[1], chunks[0]}, -1);
  rotary = rotary * cos.to(hidden_states.scalar_type()) +
           rotated * sin.to(hidden_states.scalar_type());
  return torch::cat({rotary, pass}, -1).contiguous();
}

class AttentionImpl final : public torch::nn::Module {
 public:
  AttentionImpl(int64_t hidden_size,
                int64_t heads,
                int64_t head_dim,
                double norm_eps)
      : heads_(heads), head_dim_(head_dim), norm_eps_(norm_eps) {
    const int64_t inner_dim = heads_ * head_dim_;
    to_qkv_ = register_module(
        "to_qkv",
        torch::nn::Linear(
            torch::nn::LinearOptions(hidden_size, 3 * inner_dim).bias(true)));
#if defined(USE_NPU)
    qk_norm_weight_ =
        register_buffer("qk_norm_weight", torch::ones({head_dim_}));
#endif
    to_out_ = register_module(
        "to_out",
        torch::nn::Linear(
            torch::nn::LinearOptions(inner_dim, hidden_size).bias(true)));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin) {
    const int64_t batch_size = hidden_states.size(0);
    const int64_t sequence_length = hidden_states.size(1);
    std::vector<torch::Tensor> qkv =
        to_qkv_->forward(hidden_states).chunk(/*chunks=*/3, /*dim=*/-1);
    torch::Tensor query =
        qkv[0].view({batch_size, sequence_length, heads_, head_dim_});
    torch::Tensor key =
        qkv[1].view({batch_size, sequence_length, heads_, head_dim_});
    torch::Tensor value =
        qkv[2].view({batch_size, sequence_length, heads_, head_dim_});
#if defined(USE_NPU)
    query = kernel::npu::rms_norm(
        query.contiguous(), qk_norm_weight_, norm_eps_, /*mode=*/"rmsnorm");
    key = kernel::npu::rms_norm(
        key.contiguous(), qk_norm_weight_, norm_eps_, /*mode=*/"rmsnorm");
#else
    query =
        minimax_h3::H3RMSNormImpl::rms_norm(query, torch::Tensor(), norm_eps_);
    key = minimax_h3::H3RMSNormImpl::rms_norm(key, torch::Tensor(), norm_eps_);
#endif
    query = apply_rotary(query, cos, sin);
    key = apply_rotary(key, cos, sin);
    query = query.permute({0, 2, 1, 3}).contiguous();
    key = key.permute({0, 2, 1, 3}).contiguous();
    value = value.permute({0, 2, 1, 3}).contiguous();
#if defined(USE_NPU)
    const auto results = at_npu::native::custom_ops::npu_fusion_attention(
        query,
        key,
        value,
        heads_,
        /*input_layout=*/"BNSD",
        /*pse=*/torch::nullopt,
        /*padding_mask=*/torch::nullopt,
        /*atten_mask=*/torch::nullopt,
        /*scale=*/1.0 / std::sqrt(static_cast<double>(head_dim_)),
        /*keep_prob=*/1.0,
        /*pre_tockens=*/sequence_length,
        /*next_tockens=*/sequence_length);
    torch::Tensor output = std::get<0>(results);
#else
    torch::Tensor output = torch::scaled_dot_product_attention(
        query, key, value, torch::nullopt, 0.0, false);
#endif
    output = output.permute({0, 2, 1, 3}).contiguous();
    output = output.view({batch_size, sequence_length, heads_ * head_dim_});
    output = to_out_->forward(output);
    return output;
  }

  void load_state_dict(const StateDict& state_dict) {
    const int64_t inner_dim = heads_ * head_dim_;
    // Copy each checkpoint tensor into its slice so shards can arrive
    // separately.
    const auto load_projection = [&](const std::string& name,
                                     int64_t offset,
                                     bool& weight_loaded,
                                     bool& bias_loaded) {
      torch::Tensor weight_slice =
          to_qkv_->weight.narrow(/*dim=*/0, offset, inner_dim);
      torch::Tensor bias_slice =
          to_qkv_->bias.narrow(/*dim=*/0, offset, inner_dim);
      weight::load_weight(
          state_dict, name + ".weight", weight_slice, weight_loaded);
      weight::load_weight(state_dict, name + ".bias", bias_slice, bias_loaded);
    };
    load_projection(
        "to_q", /*offset=*/0, is_to_q_weight_loaded_, is_to_q_bias_loaded_);
    load_projection(
        "to_k", inner_dim, is_to_k_weight_loaded_, is_to_k_bias_loaded_);
    load_projection(
        "to_v", 2 * inner_dim, is_to_v_weight_loaded_, is_to_v_bias_loaded_);
    weight::load_weight(state_dict,
                        "to_out.0.weight",
                        to_out_->weight,
                        is_to_out_weight_loaded_);
    weight::load_weight(
        state_dict, "to_out.0.bias", to_out_->bias, is_to_out_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_to_q_weight_loaded_)
        << "weight is not loaded for " << prefix + "to_q.weight";
    CHECK(is_to_q_bias_loaded_)
        << "bias is not loaded for " << prefix + "to_q.bias";
    CHECK(is_to_k_weight_loaded_)
        << "weight is not loaded for " << prefix + "to_k.weight";
    CHECK(is_to_k_bias_loaded_)
        << "bias is not loaded for " << prefix + "to_k.bias";
    CHECK(is_to_v_weight_loaded_)
        << "weight is not loaded for " << prefix + "to_v.weight";
    CHECK(is_to_v_bias_loaded_)
        << "bias is not loaded for " << prefix + "to_v.bias";
    CHECK(is_to_out_weight_loaded_)
        << "weight is not loaded for " << prefix + "to_out.0.weight";
    CHECK(is_to_out_bias_loaded_)
        << "bias is not loaded for " << prefix + "to_out.0.bias";
  }

 private:
  int64_t heads_;
  int64_t head_dim_;
  double norm_eps_;
  torch::nn::Linear to_qkv_{nullptr};
#if defined(USE_NPU)
  torch::Tensor qk_norm_weight_;
#endif
  torch::nn::Linear to_out_{nullptr};
  bool is_to_q_weight_loaded_ = false;
  bool is_to_q_bias_loaded_ = false;
  bool is_to_k_weight_loaded_ = false;
  bool is_to_k_bias_loaded_ = false;
  bool is_to_v_weight_loaded_ = false;
  bool is_to_v_bias_loaded_ = false;
  bool is_to_out_weight_loaded_ = false;
  bool is_to_out_bias_loaded_ = false;
};
TORCH_MODULE(Attention);

class FeedForwardImpl final : public torch::nn::Module {
 public:
  FeedForwardImpl(int64_t hidden_size, int64_t ffn_dim) {
    proj_in_ = register_module(
        "proj_in",
        torch::nn::Linear(
            torch::nn::LinearOptions(hidden_size, 2 * ffn_dim).bias(true)));
    proj_out_ = register_module(
        "proj_out",
        torch::nn::Linear(
            torch::nn::LinearOptions(ffn_dim, hidden_size).bias(true)));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states) {
    torch::Tensor fused = proj_in_->forward(hidden_states);
#if defined(USE_NPU)
    torch::Tensor activated = kernel::npu::active(fused, /*act_mode=*/"swiglu");
#else
    std::vector<torch::Tensor> chunks = fused.chunk(2, -1);
    torch::Tensor activated = chunks[0] * torch::silu(chunks[1]);
#endif
    return proj_out_->forward(activated);
  }

  void load_state_dict(const StateDict& state_dict) {
#if defined(USE_NPU)
    // NPU SwiGLU expects [gate, up]; reorder both weight and bias from [up,
    // gate].
    const StateDict proj_in_state = state_dict.get_dict_with_prefix(
        "net.0.proj.",
        [](const std::string& name,
           const torch::Tensor& tensor) -> torch::Tensor {
          if (name != "weight" && name != "bias") {
            return tensor;
          }
          const std::vector<torch::Tensor> chunks =
              tensor.chunk(/*chunks=*/2, /*dim=*/0);
          return torch::cat({chunks[1], chunks[0]}, /*dim=*/0);
        });
#else
    const StateDict proj_in_state =
        state_dict.get_dict_with_prefix("net.0.proj.");
#endif
    weight::load_weight(
        proj_in_state, "weight", proj_in_->weight, is_proj_in_weight_loaded_);
    weight::load_weight(
        proj_in_state, "bias", proj_in_->bias, is_proj_in_bias_loaded_);
    weight::load_weight(state_dict,
                        "net.2.weight",
                        proj_out_->weight,
                        is_proj_out_weight_loaded_);
    weight::load_weight(
        state_dict, "net.2.bias", proj_out_->bias, is_proj_out_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_proj_in_weight_loaded_)
        << "weight is not loaded for " << prefix + "net.0.proj.weight";
    CHECK(is_proj_in_bias_loaded_)
        << "bias is not loaded for " << prefix + "net.0.proj.bias";
    CHECK(is_proj_out_weight_loaded_)
        << "weight is not loaded for " << prefix + "net.2.weight";
    CHECK(is_proj_out_bias_loaded_)
        << "bias is not loaded for " << prefix + "net.2.bias";
  }

 private:
  torch::nn::Linear proj_in_{nullptr};
  torch::nn::Linear proj_out_{nullptr};
  bool is_proj_in_weight_loaded_ = false;
  bool is_proj_in_bias_loaded_ = false;
  bool is_proj_out_weight_loaded_ = false;
  bool is_proj_out_bias_loaded_ = false;
};
TORCH_MODULE(FeedForward);

class TransformerBlockImpl final : public torch::nn::Module {
 public:
  TransformerBlockImpl(int64_t hidden_size,
                       int64_t heads,
                       int64_t head_dim,
                       int64_t ffn_dim,
                       double norm_eps)
      : norm_eps_(norm_eps) {
    norm1_weight_ =
        register_parameter("norm1_weight", torch::ones({hidden_size}));
    attention_ = register_module(
        "attn", Attention(hidden_size, heads, head_dim, norm_eps));
    scale1_ = register_parameter("scale1", torch::zeros({hidden_size}));
    norm2_weight_ =
        register_parameter("norm2_weight", torch::ones({hidden_size}));
    feed_forward_ = register_module("ff", FeedForward(hidden_size, ffn_dim));
    scale2_ = register_parameter("scale2", torch::zeros({hidden_size}));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin) {
#if defined(USE_NPU)
    torch::Tensor normalized = kernel::npu::rms_norm(
        hidden_states, norm1_weight_, norm_eps_, /*mode=*/"rmsnorm");
#else
    torch::Tensor normalized = minimax_h3::H3RMSNormImpl::rms_norm(
        hidden_states, norm1_weight_, norm_eps_);
#endif
    torch::Tensor output =
        hidden_states + attention_->forward(normalized, cos, sin) * scale1_;
#if defined(USE_NPU)
    normalized = kernel::npu::rms_norm(
        output, norm2_weight_, norm_eps_, /*mode=*/"rmsnorm");
#else
    normalized =
        minimax_h3::H3RMSNormImpl::rms_norm(output, norm2_weight_, norm_eps_);
#endif
    output = output + feed_forward_->forward(normalized) * scale2_;
    return output;
  }

  void load_state_dict(const StateDict& state_dict) {
    weight::load_weight(state_dict.get_dict_with_prefix("norm1."),
                        "weight",
                        norm1_weight_,
                        is_norm1_weight_loaded_);
    attention_->load_state_dict(state_dict.get_dict_with_prefix("attn."));
    weight::load_weight(state_dict, "scale1", scale1_, is_scale1_loaded_);
    weight::load_weight(state_dict.get_dict_with_prefix("norm2."),
                        "weight",
                        norm2_weight_,
                        is_norm2_weight_loaded_);
    feed_forward_->load_state_dict(state_dict.get_dict_with_prefix("ff."));
    weight::load_weight(state_dict, "scale2", scale2_, is_scale2_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_norm1_weight_loaded_)
        << "weight is not loaded for " << prefix + "norm1.weight";
    attention_->verify_loaded_weights(prefix + "attn.");
    CHECK(is_scale1_loaded_) << "scale is not loaded for " << prefix + "scale1";
    CHECK(is_norm2_weight_loaded_)
        << "weight is not loaded for " << prefix + "norm2.weight";
    feed_forward_->verify_loaded_weights(prefix + "ff.");
    CHECK(is_scale2_loaded_) << "scale is not loaded for " << prefix + "scale2";
  }

 private:
  double norm_eps_;
  torch::Tensor norm1_weight_;
  Attention attention_{nullptr};
  torch::Tensor scale1_;
  torch::Tensor norm2_weight_;
  FeedForward feed_forward_{nullptr};
  torch::Tensor scale2_;
  bool is_norm1_weight_loaded_ = false;
  bool is_scale1_loaded_ = false;
  bool is_norm2_weight_loaded_ = false;
  bool is_scale2_loaded_ = false;
};
TORCH_MODULE(TransformerBlock);

class ViTDecoder3dImpl final : public torch::nn::Module {
 public:
  explicit ViTDecoder3dImpl(const ModelArgs& args) {
    latent_channels_ = args.latent_channels();
    output_channels_ = args.out_channels();
    patch_t_ = product_or_one(args.temporal_downsample_factors());
    patch_h_ = product_or_one(args.spatial_downsample_factors());
    patch_w_ = patch_h_;
    layers_ = args.decoder_num_blocks();
    heads_ = args.decoder_n_heads();
    head_dim_ = args.decoder_head_dim();
    hidden_size_ = heads_ * head_dim_;
    ffn_dim_ = hidden_size_ * args.decoder_ffn_mult();
    register_tokens_count_ = args.decoder_num_register_tokens();
    rope_dim_ = static_cast<int64_t>(
        std::llround(head_dim_ * args.decoder_rope_dim_ratio()));
    rope_theta_ = args.decoder_rope_theta();
    norm_eps_ = args.decoder_norm_eps();
    CHECK_GT(latent_channels_, 0);
    CHECK_GT(output_channels_, 0);
    CHECK_GT(patch_t_, 0);
    CHECK_GT(patch_h_, 0);
    CHECK_GT(patch_w_, 0);
    CHECK_GT(layers_, 0);
    CHECK_GT(heads_, 0);
    CHECK_GT(head_dim_, 0);
    CHECK_GT(hidden_size_, 0);
    CHECK_GT(ffn_dim_, 0);
    CHECK_GT(register_tokens_count_, 0);
    CHECK_GT(rope_dim_, 0);
    rope_ = register_module("rope", RotaryPosEmbed(rope_dim_, rope_theta_));
    proj_in_ =
        register_module("proj_in",
                        torch::nn::Linear(torch::nn::LinearOptions(
                                              latent_channels_, hidden_size_)
                                              .bias(true)));
    register_tokens_ = register_parameter(
        "register_tokens",
        torch::zeros({1, register_tokens_count_, hidden_size_}));
    blocks_ = register_module("transformer_blocks", torch::nn::ModuleList());
    for (int64_t layer = 0; layer < layers_; ++layer) {
      blocks_->push_back(TransformerBlock(
          hidden_size_, heads_, head_dim_, ffn_dim_, norm_eps_));
    }
    norm_out_ = register_module(
        "norm_out",
        torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({hidden_size_}).eps(norm_eps_)));
    proj_out_ = register_module(
        "proj_out",
        torch::nn::Linear(
            torch::nn::LinearOptions(
                hidden_size_, output_channels_ * patch_t_ * patch_h_ * patch_w_)
                .bias(true)));
  }

  torch::Tensor forward(const torch::Tensor& latent) {
    const int64_t batch_size = latent.size(0);
    const int64_t num_frames = latent.size(2);
    const int64_t height = latent.size(3);
    const int64_t width = latent.size(4);
    torch::Tensor hidden_states =
        latent.permute({0, 2, 3, 4, 1})
            .reshape(
                {batch_size, num_frames * height * width, latent_channels_});
    hidden_states = proj_in_->forward(hidden_states);
    const int64_t num_patches = hidden_states.size(1);
    torch::Tensor register_tokens =
        register_tokens_.expand({batch_size, -1, -1});
    torch::Tensor class_token = torch::zeros_like(hidden_states.slice(1, 0, 1));
    hidden_states =
        torch::cat({hidden_states, register_tokens, class_token}, 1);

    const std::array<int64_t, 5> rotary_shape = {
        batch_size, latent_channels_, num_frames, height, width};
    if (!rotary_cos_.defined() || rotary_shape_ != rotary_shape ||
        rotary_cos_.device() != latent.device() ||
        rotary_dtype_ != latent.scalar_type()) {
      torch::NoGradGuard no_grad;
      torch::TensorOptions position_options =
          torch::TensorOptions().dtype(torch::kFloat32).device(latent.device());
      torch::Tensor grid_t =
          2.0 * (torch::arange(0.5,
                               static_cast<double>(num_frames),
                               1.0,
                               position_options) /
                 static_cast<double>(num_frames)) -
          1.0;
      torch::Tensor grid_h =
          2.0 * (torch::arange(
                     0.5, static_cast<double>(height), 1.0, position_options) /
                 static_cast<double>(height)) -
          1.0;
      torch::Tensor grid_w =
          2.0 * (torch::arange(
                     0.5, static_cast<double>(width), 1.0, position_options) /
                 static_cast<double>(width)) -
          1.0;
      torch::Tensor position_ids = torch::stack(
          {grid_t.view({num_frames, 1, 1}).expand({num_frames, height, width}),
           grid_h.view({1, height, 1}).expand({num_frames, height, width}),
           grid_w.view({1, 1, width}).expand({num_frames, height, width})},
          -1);
      position_ids = position_ids.reshape({1, num_patches, 3})
                         .expand({batch_size, -1, -1});
      torch::Tensor suffix = torch::zeros(
          {batch_size, register_tokens_count_ + 1, 3}, position_options);
      position_ids = torch::cat({position_ids, suffix}, 1);
      std::tie(rotary_cos_, rotary_sin_) = rope_->forward(position_ids);
      rotary_shape_ = rotary_shape;
      rotary_dtype_ = latent.scalar_type();
    }
    for (size_t layer = 0; layer < blocks_->size(); ++layer) {
      hidden_states = blocks_[layer]->as<TransformerBlock>()->forward(
          hidden_states, rotary_cos_, rotary_sin_);
    }
    hidden_states = norm_out_->forward(hidden_states);
    hidden_states = proj_out_->forward(hidden_states);
    hidden_states = hidden_states.slice(1, 0, num_patches);
    hidden_states = hidden_states.view({batch_size,
                                        num_frames,
                                        height,
                                        width,
                                        output_channels_,
                                        patch_t_,
                                        patch_h_,
                                        patch_w_});
    hidden_states =
        hidden_states.permute({0, 4, 1, 5, 2, 6, 3, 7}).contiguous();
    hidden_states = hidden_states.reshape({batch_size,
                                           output_channels_,
                                           num_frames * patch_t_,
                                           height * patch_h_,
                                           width * patch_w_});
    return hidden_states;
  }

  void load_state_dict(const StateDict& state_dict) {
    rotary_cos_ = torch::Tensor();
    rotary_sin_ = torch::Tensor();
    weight::load_weight(state_dict,
                        "proj_in.weight",
                        proj_in_->weight,
                        is_proj_in_weight_loaded_);
    weight::load_weight(
        state_dict, "proj_in.bias", proj_in_->bias, is_proj_in_bias_loaded_);
    weight::load_weight(state_dict,
                        "register_tokens",
                        register_tokens_,
                        is_register_tokens_loaded_);
    for (size_t layer = 0; layer < blocks_->size(); ++layer) {
      blocks_[layer]->as<TransformerBlock>()->load_state_dict(
          state_dict.get_dict_with_prefix("transformer_blocks." +
                                          std::to_string(layer) + "."));
    }
    weight::load_weight(state_dict,
                        "norm_out.weight",
                        norm_out_->weight,
                        is_norm_out_weight_loaded_);
    weight::load_weight(
        state_dict, "norm_out.bias", norm_out_->bias, is_norm_out_bias_loaded_);
    weight::load_weight(state_dict,
                        "proj_out.weight",
                        proj_out_->weight,
                        is_proj_out_weight_loaded_);
    weight::load_weight(
        state_dict, "proj_out.bias", proj_out_->bias, is_proj_out_bias_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) {
    CHECK(is_proj_in_weight_loaded_)
        << "weight is not loaded for " << prefix + "proj_in.weight";
    CHECK(is_proj_in_bias_loaded_)
        << "bias is not loaded for " << prefix + "proj_in.bias";
    CHECK(is_register_tokens_loaded_)
        << "parameter is not loaded for " << prefix + "register_tokens";
    for (size_t layer = 0; layer < blocks_->size(); ++layer) {
      blocks_[layer]->as<TransformerBlock>()->verify_loaded_weights(
          prefix + "transformer_blocks." + std::to_string(layer) + ".");
    }
    CHECK(is_norm_out_weight_loaded_)
        << "weight is not loaded for " << prefix + "norm_out.weight";
    CHECK(is_norm_out_bias_loaded_)
        << "bias is not loaded for " << prefix + "norm_out.bias";
    CHECK(is_proj_out_weight_loaded_)
        << "weight is not loaded for " << prefix + "proj_out.weight";
    CHECK(is_proj_out_bias_loaded_)
        << "bias is not loaded for " << prefix + "proj_out.bias";
  }

 private:
  static int64_t product_or_one(const std::vector<int64_t>& values) {
    int64_t product = 1;
    for (int64_t value : values) {
      product *= value;
    }
    return product;
  }

  int64_t latent_channels_ = 0;
  int64_t output_channels_ = 0;
  int64_t patch_t_ = 0;
  int64_t patch_h_ = 0;
  int64_t patch_w_ = 0;
  int64_t layers_ = 0;
  int64_t heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t hidden_size_ = 0;
  int64_t ffn_dim_ = 0;
  int64_t register_tokens_count_ = 0;
  int64_t rope_dim_ = 0;
  double rope_theta_ = 100.0;
  double norm_eps_ = 1e-5;
  RotaryPosEmbed rope_{nullptr};
  std::array<int64_t, 5> rotary_shape_{};
  torch::ScalarType rotary_dtype_ = torch::kFloat32;
  torch::Tensor rotary_cos_;
  torch::Tensor rotary_sin_;
  torch::nn::Linear proj_in_{nullptr};
  torch::Tensor register_tokens_;
  torch::nn::ModuleList blocks_{nullptr};
  torch::nn::LayerNorm norm_out_{nullptr};
  torch::nn::Linear proj_out_{nullptr};
  bool is_proj_in_weight_loaded_ = false;
  bool is_proj_in_bias_loaded_ = false;
  bool is_register_tokens_loaded_ = false;
  bool is_norm_out_weight_loaded_ = false;
  bool is_norm_out_bias_loaded_ = false;
  bool is_proj_out_weight_loaded_ = false;
  bool is_proj_out_bias_loaded_ = false;
};
TORCH_MODULE(ViTDecoder3d);

}  // namespace minimax_h3_video

class AutoencoderKLMiniMaxH3Impl final : public torch::nn::Module {
 public:
  explicit AutoencoderKLMiniMaxH3Impl(const ModelContext& context)
      : vae_group_(context.get_parallel_args().dit_vae_group_) {
    const ModelArgs& args = context.get_model_args();
    const int32_t vae_size = context.get_parallel_args().vae_size();
    CHECK_GT(vae_size, 0);
    CHECK(vae_size == 1 || vae_group_ != nullptr)
        << "MiniMax-H3 video VAE requires a group when vae_size > 1";
    if (vae_group_ != nullptr) {
      CHECK_EQ(vae_size, vae_group_->world_size());
    }
    latent_channels_ = args.latent_channels();
    temporal_ratio_ = product_or_one(args.temporal_downsample_factors());
    spatial_ratio_ = product_or_one(args.spatial_downsample_factors());
    clip_length_ = args.clip_length();
    token_drop_ = args.token_drop();
    latents_mean_ = args.latents_mean();
    latents_std_ = args.latents_std();
    CHECK_GT(latent_channels_, 0);
    CHECK_GT(temporal_ratio_, 0);
    CHECK_GT(spatial_ratio_, 0);
    CHECK_GT(clip_length_, 0);
    CHECK_GE(token_drop_, 0);
    CHECK_EQ(latents_mean_.size(), static_cast<size_t>(latent_channels_));
    CHECK_EQ(latents_std_.size(), static_cast<size_t>(latent_channels_));
    const auto& dit_config = DiTConfig::get_instance();
    decode_options_.max_window_clips = dit_config.dit_h3_vae_max_window_clips();
    CHECK_GT(decode_options_.max_window_clips, 0)
        << "--dit_h3_vae_max_window_clips must be positive";

    encoder_ = register_module("encoder", minimax_h3_video::Encoder3d(args));
    quant_conv_ =
        register_module("quant_conv",
                        minimax_h3_video::Conv3d1x1(2 * latent_channels_,
                                                    2 * latent_channels_));
    post_quant_conv_ = register_module(
        "post_quant_conv",
        minimax_h3_video::Conv3d1x1(latent_channels_, latent_channels_));
    decoder_ = register_module("decoder", minimax_h3_video::ViTDecoder3d(args));
  }

  torch::Tensor encode_keyframe_condition(const torch::Tensor& pixels) {
    CHECK_EQ(pixels.size(2), 1)
        << "MiniMax-H3 keyframe VAE expects exactly one frame";
    return encode_reference_condition(pixels);
  }

  torch::Tensor encode_reference_condition(const torch::Tensor& pixels) {
    CHECK_EQ(pixels.dim(), 5)
        << "MiniMax-H3 reference VAE expects [B,3,T,H,W] pixels";
    CHECK_EQ(pixels.size(0), 1);
    CHECK_EQ(pixels.size(1), 3);
    CHECK_GT(pixels.size(2), 0);
    prepare_normalization_tensors(pixels.device());
    torch::Tensor normalized_pixels =
        (pixels.to(torch::kFloat32) / 255.0 - pixel_mean_tensor_) /
        pixel_std_tensor_;
    torch::Tensor moments = encode_moments(normalized_pixels);
    std::vector<torch::Tensor> chunks = moments.chunk(/*chunks=*/2, /*dim=*/1);
    torch::Tensor mean = chunks[0];
    torch::Tensor logvar = torch::clamp(chunks[1], -30.0, 20.0);
    torch::Generator generator =
        torch::make_generator<torch::CPUGeneratorImpl>();
    generator.set_current_seed(keyframe_encode_seed_);
    torch::Tensor noise =
        torch::randn(
            mean.sizes(),
            generator,
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
            .to(mean.device());
    torch::Tensor latent = mean + torch::exp(0.5 * logvar) * noise;
    latent = latent.to(torch::kFloat16).to(torch::kFloat32);
    return ((latent - latents_mean_tensor_) / latents_std_tensor_).contiguous();
  }

  torch::Tensor decode(const torch::Tensor& latent) {
    CHECK_EQ(latent.dim(), 5)
        << "MiniMax-H3 video VAE expects [B,C,F,H,W] latents";
    CHECK_EQ(latent.size(1), latent_channels_)
        << "MiniMax-H3 video VAE latent channel mismatch";
    const int64_t num_tokens = latent.size(2) + token_drop_;
    const int64_t pad_tokens =
        (tokens_chunk_size_ - num_tokens % tokens_chunk_size_) %
        tokens_chunk_size_;
    const int64_t num_chunks =
        (num_tokens + pad_tokens) / tokens_chunk_size_ - 1;
    torch::Tensor padded = latent;
    if (pad_tokens > 0) {
      padded = torch::cat({padded,
                           padded.slice(2, padded.size(2) - 1)
                               .repeat({1, 1, pad_tokens, 1, 1})},
                          2);
    }

    std::vector<torch::Tensor> decoded_chunks;
    decoded_chunks.reserve(static_cast<size_t>(num_chunks + 1));
    torch::Tensor overlap;
    const int64_t decoded_frame_count =
        (tokens_chunk_size_ + token_overlap_) * temporal_ratio_;
    const auto frame_selection = minimax_h3_video::retained_frames(
        decoded_frame_count, chunk_num_frames_, frame_pre_padding_);
    const auto consume_clip =
        [this, &decoded_chunks, &overlap, &frame_selection](
            const torch::Tensor& clip, bool frames_packed) {
          append_decoded_clip(
              clip, frames_packed, frame_selection, decoded_chunks, overlap);
        };
    const bool global_tiles_decoded = try_decode_clip_windows(
        padded, num_chunks, frame_selection, decode_options_, consume_clip);
    if (!global_tiles_decoded) {
      for (int64_t chunk_index = 0; chunk_index < num_chunks; ++chunk_index) {
        const int64_t start = chunk_index * tokens_chunk_size_;
        torch::Tensor clip = decode_clip(padded.slice(
            /*dim=*/2, start, start + tokens_chunk_size_ + token_overlap_));
        consume_clip(clip, /*frames_packed=*/false);
      }
    }
    if (overlap.defined()) {
      decoded_chunks.emplace_back(overlap);
    }
    torch::Tensor decoded = torch::cat(decoded_chunks, 2);
    if (pad_tokens > 0) {
      int64_t pad_frames = 0;
      const int64_t num_tokens_before_pad = padded.size(2) - pad_tokens;
      for (int64_t index = 0; index < pad_tokens; ++index) {
        pad_frames +=
            ((num_tokens_before_pad + index) % tokens_chunk_size_ == 0)
                ? clip_length_ % temporal_ratio_
                : temporal_ratio_;
      }
      decoded = decoded.slice(2, 0, decoded.size(2) - pad_frames);
    }
    return decoded;
  }

  void load_model(std::unique_ptr<DiTFolderLoader> loader) {
    CHECK(loader != nullptr) << "MiniMax-H3 video VAE loader must not be null";
    pixel_mean_tensor_ = torch::Tensor();
    pixel_std_tensor_ = torch::Tensor();
    latents_mean_tensor_ = torch::Tensor();
    latents_std_tensor_ = torch::Tensor();
    load_config(loader->model_weights_path() + "/config.json");
    for (const auto& state_dict : loader->get_state_dicts()) {
      encoder_->load_state_dict(state_dict->get_dict_with_prefix("encoder."));
      quant_conv_->load_state_dict(
          state_dict->get_dict_with_prefix("quant_conv."));
      post_quant_conv_->load_state_dict(
          state_dict->get_dict_with_prefix("post_quant_conv."));
      decoder_->load_state_dict(state_dict->get_dict_with_prefix("decoder."));
    }
    verify_loaded_weights("");
  }

  void verify_loaded_weights(const std::string& prefix) {
    encoder_->verify_loaded_weights(prefix + "encoder.");
    quant_conv_->verify_loaded_weights(prefix + "quant_conv.");
    post_quant_conv_->verify_loaded_weights(prefix + "post_quant_conv.");
    decoder_->verify_loaded_weights(prefix + "decoder.");
  }

  const std::vector<double>& latents_mean() const { return latents_mean_; }
  const std::vector<double>& latents_std() const { return latents_std_; }
  int64_t latent_channels() const { return latent_channels_; }
  int64_t temporal_ratio() const { return temporal_ratio_; }
  int64_t spatial_ratio() const { return spatial_ratio_; }
  int64_t clip_length() const { return clip_length_; }
  int64_t token_drop() const { return token_drop_; }

 private:
  static constexpr int64_t kEncodeTileBatchSize = 2;
  static constexpr int64_t kDecodeTileBatchSize = 2;

  void prepare_normalization_tensors(const torch::Device& device) {
    if (pixel_mean_tensor_.defined() && pixel_mean_tensor_.device() == device) {
      return;
    }
    pixel_mean_tensor_ =
        torch::tensor(
            std::vector<float>(pixel_mean_.begin(), pixel_mean_.end()),
            torch::TensorOptions().dtype(torch::kFloat32).device(device))
            .view({1, 3, 1, 1, 1});
    pixel_std_tensor_ =
        torch::tensor(
            std::vector<float>(pixel_std_.begin(), pixel_std_.end()),
            torch::TensorOptions().dtype(torch::kFloat32).device(device))
            .view({1, 3, 1, 1, 1});
    latents_mean_tensor_ =
        torch::tensor(
            latents_mean_,
            torch::TensorOptions().dtype(torch::kFloat32).device(device))
            .view({1, -1, 1, 1, 1});
    latents_std_tensor_ =
        torch::tensor(
            latents_std_,
            torch::TensorOptions().dtype(torch::kFloat32).device(device))
            .view({1, -1, 1, 1, 1});
  }

  torch::Tensor encode_moments(const torch::Tensor& pixels) {
    if (pixels.size(2) == 1) {
      return encode_clip(pixels);
    }
    torch::Tensor padded = pixels;
    const int64_t pad_frames =
        (clip_length_ - pixels.size(2) % clip_length_) % clip_length_;
    if (pad_frames > 0) {
      padded = torch::cat({padded,
                           padded.slice(2, padded.size(2) - 1)
                               .repeat({1, 1, pad_frames, 1, 1})},
                          2);
    }
    std::vector<torch::Tensor> clips;
    const int64_t num_clips = padded.size(2) / clip_length_;
    clips.reserve(static_cast<size_t>(num_clips));
    for (int64_t index = 0; index < num_clips; ++index) {
      clips.emplace_back(encode_clip(
          padded.slice(2, index * clip_length_, (index + 1) * clip_length_)));
    }
    torch::Tensor moments = torch::cat(clips, 2);
    if (token_drop_ > 0) {
      moments = moments.slice(2, 0, moments.size(2) - token_drop_);
    }
    return moments;
  }

  torch::Tensor encode_clip(const torch::Tensor& pixels) {
    const int64_t height = pixels.size(3);
    const int64_t width = pixels.size(4);
    if (height <= tile_sample_height_ && width <= tile_sample_width_) {
      return quant_conv_->forward(encoder_->forward(pixels));
    }
    const auto height_layout =
        minimax_h3_vae_tile::plan_tile_axis_layout(height,
                                                   tile_sample_height_,
                                                   tile_sample_overlap_height_,
                                                   spatial_ratio_);
    const auto width_layout = minimax_h3_vae_tile::plan_tile_axis_layout(
        width, tile_sample_width_, tile_sample_overlap_width_, spatial_ratio_);
    const minimax_h3_vae_tile::TileGrid tiles =
        minimax_h3_vae_tile::forward_tile_grid(
            height_layout.starts.size(),
            width_layout.starts.size(),
            {.tile_batch_size = kEncodeTileBatchSize},
            vae_group_,
            [&](size_t row, size_t column) {
              return pixels
                  .slice(/*dim=*/3,
                         height_layout.starts[row],
                         height_layout.starts[row] + height_layout.lengths[row])
                  .slice(
                      /*dim=*/4,
                      width_layout.starts[column],
                      width_layout.starts[column] +
                          width_layout.lengths[column]);
            },
            [this](const torch::Tensor& batch) {
              return quant_conv_->forward(encoder_->forward(batch));
            });
    std::vector<int64_t> latent_height_overlaps;
    latent_height_overlaps.reserve(height_layout.overlaps.size());
    for (int64_t overlap : height_layout.overlaps) {
      latent_height_overlaps.emplace_back(overlap / spatial_ratio_);
    }
    std::vector<int64_t> latent_width_overlaps;
    latent_width_overlaps.reserve(width_layout.overlaps.size());
    for (int64_t overlap : width_layout.overlaps) {
      latent_width_overlaps.emplace_back(overlap / spatial_ratio_);
    }
    return minimax_h3_vae_tile::stitch_spatial_tiles(
        tiles, latent_height_overlaps, latent_width_overlaps);
  }

  torch::Tensor slice_decode_tile(
      const torch::Tensor& latent,
      const minimax_h3_vae_tile::TileAxisLayout& height_layout,
      const minimax_h3_vae_tile::TileAxisLayout& width_layout,
      size_t row,
      size_t column) const {
    const int64_t y_start = height_layout.starts[row] / spatial_ratio_;
    const int64_t y_length = height_layout.lengths[row] / spatial_ratio_;
    const int64_t x_start = width_layout.starts[column] / spatial_ratio_;
    const int64_t x_length = width_layout.lengths[column] / spatial_ratio_;
    return latent.slice(/*dim=*/3, y_start, y_start + y_length)
        .slice(/*dim=*/4, x_start, x_start + x_length);
  }

  torch::Tensor decode_clip(const torch::Tensor& latent) {
    const int64_t sample_height = latent.size(3) * spatial_ratio_;
    const int64_t sample_width = latent.size(4) * spatial_ratio_;
    if (sample_height <= tile_sample_height_ &&
        sample_width <= tile_sample_width_) {
      return decode_latent_batch(latent);
    }
    const auto height_layout =
        minimax_h3_vae_tile::plan_tile_axis_layout(sample_height,
                                                   tile_sample_height_,
                                                   tile_sample_overlap_height_,
                                                   spatial_ratio_);
    const auto width_layout =
        minimax_h3_vae_tile::plan_tile_axis_layout(sample_width,
                                                   tile_sample_width_,
                                                   tile_sample_overlap_width_,
                                                   spatial_ratio_);
    const minimax_h3_vae_tile::TileGrid tiles =
        minimax_h3_vae_tile::forward_tile_grid(
            height_layout.starts.size(),
            width_layout.starts.size(),
            {.tile_batch_size = kDecodeTileBatchSize},
            vae_group_,
            [&](size_t row, size_t column) {
              return slice_decode_tile(
                  latent, height_layout, width_layout, row, column);
            },
            [this](const torch::Tensor& batch) {
              return decode_latent_batch(batch);
            });
    return minimax_h3_vae_tile::stitch_spatial_tiles(
        tiles, height_layout.overlaps, width_layout.overlaps);
  }

  torch::Tensor decode_latent_batch(const torch::Tensor& latent) {
    return decoder_->forward(post_quant_conv_->forward(latent));
  }

  // The full and packed paths share the original temporal assembly order.
  void append_decoded_clip(
      const torch::Tensor& clip,
      bool frames_packed,
      const minimax_h3_video::FrameSelection& frame_selection,
      std::vector<torch::Tensor>& decoded_chunks,
      torch::Tensor& overlap) {
    for (int64_t section = 0; section < 2; ++section) {
      torch::Tensor chunk;
      if (frames_packed) {
        const int64_t begin = section == 0 ? 0 : frame_selection.first_count;
        const int64_t count = section == 0 ? frame_selection.first_count
                                           : frame_selection.second_count;
        chunk = clip.narrow(/*dim=*/2, begin, count);
      } else {
        const int64_t frame_start = section * chunk_num_frames_;
        torch::Tensor section_frames = clip.slice(
            /*dim=*/2, frame_start, frame_start + chunk_num_frames_);
        chunk = section_frames.slice(/*dim=*/2, frame_pre_padding_);
      }
      if (section == 0) {
        if (overlap.defined()) {
          chunk = minimax_h3_vae_tile::blend_overlap(
              overlap, chunk, frame_overlap_, /*dimension=*/2);
        }
        decoded_chunks.emplace_back(chunk);
      } else {
        overlap = chunk;
      }
    }
  }

  template <typename ConsumeClip>
  bool try_decode_clip_windows(
      const torch::Tensor& padded_latent,
      int64_t clip_count,
      const minimax_h3_video::FrameSelection& frame_selection,
      const minimax_h3_video::VideoDecodeOptions& options,
      const ConsumeClip& consume_clip) {
    if (clip_count <= 0 || vae_group_ == nullptr ||
        vae_group_->world_size() <= 1) {
      return false;
    }
    const int64_t world_size = static_cast<int64_t>(vae_group_->world_size());
    const int64_t rank = static_cast<int64_t>(vae_group_->rank());
    const int64_t tokens_per_clip = tokens_chunk_size_ + token_overlap_;
    if ((clip_count - 1) * tokens_chunk_size_ + tokens_per_clip >
        padded_latent.size(/*dim=*/2)) {
      return false;
    }
    const auto heights = minimax_h3_vae_tile::plan_tile_axis_layout(
        padded_latent.size(/*dim=*/3) * spatial_ratio_,
        tile_sample_height_,
        tile_sample_overlap_height_,
        spatial_ratio_);
    const auto widths = minimax_h3_vae_tile::plan_tile_axis_layout(
        padded_latent.size(/*dim=*/4) * spatial_ratio_,
        tile_sample_width_,
        tile_sample_overlap_width_,
        spatial_ratio_);
    const int64_t column_count = static_cast<int64_t>(widths.starts.size());
    const int64_t tiles_per_clip =
        static_cast<int64_t>(heights.starts.size()) * column_count;
    if (tiles_per_clip < world_size) {
      return false;
    }
    const auto get_tile = [this,
                           &padded_latent,
                           &heights,
                           &widths,
                           column_count,
                           tokens_per_clip](int64_t clip_index,
                                            int64_t tile_index) {
      const size_t row = static_cast<size_t>(tile_index / column_count);
      const size_t column = static_cast<size_t>(tile_index % column_count);
      const int64_t first_token_index = clip_index * tokens_chunk_size_;
      torch::Tensor clip_latent =
          padded_latent.narrow(/*dim=*/2, first_token_index, tokens_per_clip);
      return slice_decode_tile(clip_latent, heights, widths, row, column);
    };
    const auto gather_tiles = [this](const torch::Tensor& local_tiles) {
      return vae_group_->allgather_base_sync(local_tiles);
    };
    const auto assemble_clip =
        [&heights, &widths, &consume_clip, column_count, tiles_per_clip](
            int64_t /*clip_index*/,
            const std::vector<torch::Tensor>& tiles_in_order) {
          minimax_h3_vae_tile::TileGrid tiles(heights.starts.size());
          for (std::vector<torch::Tensor>& tile_row : tiles) {
            tile_row.resize(widths.starts.size());
          }
          for (int64_t tile_index = 0; tile_index < tiles_per_clip;
               ++tile_index) {
            tiles[static_cast<size_t>(tile_index / column_count)]
                 [static_cast<size_t>(tile_index % column_count)] =
                     tiles_in_order[static_cast<size_t>(tile_index)];
          }
          consume_clip(minimax_h3_vae_tile::stitch_spatial_tiles(
                           tiles, heights.overlaps, widths.overlaps),
                       /*frames_packed=*/true);
        };
    minimax_h3_video::decode_tile_windows(clip_count,
                                          tiles_per_clip,
                                          world_size,
                                          rank,
                                          frame_selection,
                                          options,
                                          get_tile,
                                          gather_tiles,
                                          assemble_clip,
                                          kDecodeTileBatchSize,
                                          [this](const torch::Tensor& batch) {
                                            return decode_latent_batch(batch);
                                          });
    return true;
  }

  void load_config(const std::string& path) {
    std::ifstream input(path);
    CHECK(input.good()) << "MiniMax-H3 video VAE config not found: " << path;
    nlohmann::json config;
    input >> config;
    CHECK_EQ(config.at("latent_channels").get<int64_t>(), latent_channels_);
    CHECK_EQ(config.at("clip_length").get<int64_t>(), clip_length_);
    CHECK_EQ(config.at("token_drop").get<int64_t>(), token_drop_);
    CHECK_EQ(latents_mean_.size(), static_cast<size_t>(latent_channels_));
    CHECK_EQ(latents_std_.size(), static_cast<size_t>(latent_channels_));
  }

  static int64_t product_or_one(const std::vector<int64_t>& values) {
    int64_t product = 1;
    for (int64_t value : values) {
      product *= value;
    }
    return product;
  }

  int64_t keyframe_encode_seed_ = 42;
  int64_t tokens_chunk_size_ = 5;
  int64_t token_overlap_ = 2;
  int64_t frame_pre_padding_ = 3;
  int64_t frame_overlap_ = 5;
  int64_t chunk_num_frames_ = 20;
  int64_t tile_sample_height_ = 256;
  int64_t tile_sample_width_ = 256;
  int64_t tile_sample_overlap_height_ = 64;
  int64_t tile_sample_overlap_width_ = 64;
  std::array<float, 3> pixel_mean_ = {0.485f, 0.456f, 0.406f};
  std::array<float, 3> pixel_std_ = {0.229f, 0.224f, 0.225f};

  // Non-owning; ParallelArgs owns the process group.
  ProcessGroup* vae_group_ = nullptr;
  minimax_h3_video::VideoDecodeOptions decode_options_{};
  minimax_h3_video::Encoder3d encoder_{nullptr};
  minimax_h3_video::Conv3d1x1 quant_conv_{nullptr};
  minimax_h3_video::Conv3d1x1 post_quant_conv_{nullptr};
  minimax_h3_video::ViTDecoder3d decoder_{nullptr};
  int64_t latent_channels_ = 0;
  int64_t temporal_ratio_ = 0;
  int64_t spatial_ratio_ = 0;
  int64_t clip_length_ = 0;
  int64_t token_drop_ = 0;
  std::vector<double> latents_mean_;
  std::vector<double> latents_std_;
  torch::Tensor pixel_mean_tensor_;
  torch::Tensor pixel_std_tensor_;
  torch::Tensor latents_mean_tensor_;
  torch::Tensor latents_std_tensor_;
};
TORCH_MODULE(AutoencoderKLMiniMaxH3);

REGISTER_MODEL_ARGS(AutoencoderKLMiniMaxH3, [&] {
  LOAD_ARG_OR(in_channels, "in_channels", 3);
  LOAD_ARG_OR(out_channels, "out_channels", 3);
  LOAD_ARG_OR(latent_channels, "latent_channels", 24);
  LOAD_ARG_OR(block_out_channels,
              "block_out_channels",
              (std::vector<int64_t>{128, 256, 256, 512, 512, 1024}));
  LOAD_ARG_OR(layers_per_block, "layers_per_block", 2);
  LOAD_ARG_OR(spatial_downsample_factors,
              "spatial_downsample_factors",
              (std::vector<int64_t>{2, 2, 2, 2, 1, 1}));
  LOAD_ARG_OR(temporal_downsample_factors,
              "temporal_downsample_factors",
              (std::vector<int64_t>{1, 2, 2, 1, 1, 1}));
  LOAD_ARG_OR(norm_num_groups, "norm_num_groups", 32);
  LOAD_ARG_OR(norm_eps, "norm_eps", 1e-6f);
  LOAD_ARG_OR(spatial_padding_mode, "spatial_padding_mode", "reflect");
  LOAD_ARG_OR(decoder_num_blocks, "decoder_num_layers", 36);
  LOAD_ARG_OR(decoder_n_heads, "decoder_num_attention_heads", 32);
  LOAD_ARG_OR(decoder_head_dim, "decoder_attention_head_dim", 64);
  LOAD_ARG_OR(decoder_num_register_tokens, "decoder_num_register_tokens", 4);
  LOAD_ARG_OR(decoder_ffn_mult, "decoder_ffn_mult", 4);
  LOAD_ARG_OR(decoder_rope_theta, "decoder_rope_theta", 100.0f);
  LOAD_ARG_OR(decoder_rope_dim_ratio, "decoder_rope_dim_ratio", 0.75f);
  LOAD_ARG_OR(decoder_norm_eps, "decoder_norm_eps", 1e-5f);
  LOAD_ARG_OR(clip_length, "clip_length", 17);
  LOAD_ARG_OR(token_drop, "token_drop", 3);
  LOAD_ARG_OR(latents_mean, "latents_mean", (std::vector<double>(24, 0.0)));
  LOAD_ARG_OR(latents_std, "latents_std", (std::vector<double>(24, 1.0)));
});

}  // namespace xllm
