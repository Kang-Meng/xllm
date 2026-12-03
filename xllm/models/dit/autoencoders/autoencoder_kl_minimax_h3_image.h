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
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/dit_model_loader.h"
#include "core/framework/model/model_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/framework/state_dict/utils.h"
#if defined(USE_NPU)
#include "core/kernels/npu/npu_ops_api.h"
#endif
#include "models/dit/transformers/transformer_minimax_h3.h"
#include "models/dit/utils/minimax_h3_vae_tile_window.h"
#include "models/model_registry.h"

namespace xllm::minimax_h3_image_vae {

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

struct TileLayout {
  std::vector<int64_t> starts;
  std::vector<int64_t> lengths;
  std::vector<int64_t> overlaps;
};

inline TileLayout split_tiles(int64_t length,
                              int64_t tile_size,
                              int64_t minimum_overlap,
                              int64_t spatial_ratio) {
  if (tile_size >= length) {
    return {{0}, {length}, {}};
  }
  int64_t tile_count = (length + tile_size - 1) / tile_size;
  while (tile_size * tile_count - minimum_overlap * (tile_count - 1) - length <
         0) {
    ++tile_count;
  }
  std::vector<int64_t> overlaps(static_cast<size_t>(tile_count - 1),
                                minimum_overlap);
  const int64_t remaining =
      tile_size * tile_count - minimum_overlap * (tile_count - 1) - length;
  for (int64_t unit = 0; unit < remaining / spatial_ratio; ++unit) {
    overlaps[static_cast<size_t>(unit % (tile_count - 1))] += spatial_ratio;
  }
  std::vector<int64_t> starts;
  starts.reserve(static_cast<size_t>(tile_count));
  starts.emplace_back(0);
  for (int64_t tile = 0; tile < tile_count - 1; ++tile) {
    starts.emplace_back(starts.back() + tile_size -
                        overlaps[static_cast<size_t>(tile)]);
  }
  return {std::move(starts),
          std::vector<int64_t>(static_cast<size_t>(tile_count), tile_size),
          std::move(overlaps)};
}

inline torch::Tensor blend(const torch::Tensor& left,
                           const torch::Tensor& right,
                           int64_t extent,
                           int64_t dimension) {
  const int64_t blend_extent =
      std::min({left.size(dimension), right.size(dimension), extent});
  torch::Tensor positions = torch::arange(blend_extent, right.options());
  std::vector<int64_t> shape(static_cast<size_t>(right.dim()), 1);
  shape[static_cast<size_t>(dimension)] = blend_extent;
  torch::Tensor left_weight =
      (1.0 - positions / static_cast<double>(blend_extent)).view(shape);
  torch::Tensor right_weight =
      (positions / static_cast<double>(blend_extent)).view(shape);
  torch::Tensor left_tail =
      left.slice(dimension, left.size(dimension) - blend_extent)
          .to(right.scalar_type());
  torch::Tensor right_head = right.slice(dimension, 0, blend_extent);
  torch::Tensor blended = left_tail * left_weight + right_head * right_weight;
  if (blend_extent == right.size(dimension)) {
    return blended;
  }
  return torch::cat({blended, right.slice(dimension, blend_extent)}, dimension);
}

inline torch::Tensor stitch_tiles(
    std::vector<std::vector<torch::Tensor>>& tiles,
    const std::vector<int64_t>& height_overlaps,
    const std::vector<int64_t>& width_overlaps) {
  std::vector<torch::Tensor> result_rows;
  result_rows.reserve(tiles.size());
  for (size_t row = 0; row < tiles.size(); ++row) {
    std::vector<torch::Tensor> result_row;
    result_row.reserve(tiles[row].size());
    for (size_t column = 0; column < tiles[row].size(); ++column) {
      torch::Tensor tile = tiles[row][column].to(torch::kFloat32);
      if (row > 0) {
        tile = blend(tiles[row - 1][column],
                     tile,
                     height_overlaps[row - 1],
                     /*dimension=*/3);
      }
      if (column > 0) {
        tile = blend(tiles[row][column - 1],
                     tile,
                     width_overlaps[column - 1],
                     /*dimension=*/4);
      }
      if (row + 1 < tiles.size()) {
        tile = tile.slice(3, 0, tile.size(3) - height_overlaps[row]);
      }
      if (column + 1 < tiles[row].size()) {
        tile = tile.slice(4, 0, tile.size(4) - width_overlaps[column]);
      }
      result_row.emplace_back(tile);
    }
    result_rows.emplace_back(torch::cat(result_row, 4));
  }
  return torch::cat(result_rows, 3);
}

inline void load_vae_args(const JsonReader& json, ModelArgs* args) {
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
  LOAD_ARG_OR(latents_mean, "latents_mean", (std::vector<double>(24, 0.0)));
  LOAD_ARG_OR(latents_std, "latents_std", (std::vector<double>(24, 1.0)));
}

}  // namespace xllm::minimax_h3_image_vae

namespace xllm::minimax_h3 {

class ImageDecoderBlockImpl final : public torch::nn::Module {
 public:
  ImageDecoderBlockImpl(int64_t hidden_size,
                        int64_t heads,
                        int64_t head_dim,
                        int64_t ffn_dim,
                        double norm_eps)
      : norm_eps_(norm_eps) {
    norm1_weight_ =
        register_parameter("norm1_weight", torch::ones({hidden_size}));
    attention_ = register_module("attn",
                                 minimax_h3_image_vae::Attention(
                                     hidden_size, heads, head_dim, norm_eps));
    scale1_ = register_parameter("scale1", torch::zeros({hidden_size}));
    norm2_weight_ =
        register_parameter("norm2_weight", torch::ones({hidden_size}));
    feed_forward_ = register_module(
        "ff", minimax_h3_image_vae::FeedForward(hidden_size, ffn_dim));
    scale2_ = register_parameter("scale2", torch::zeros({hidden_size}));
  }

  void keep_normalization_fp32() {
    norm1_weight_.set_data(norm1_weight_.to(torch::kFloat32));
    norm2_weight_.set_data(norm2_weight_.to(torch::kFloat32));
    scale1_.set_data(scale1_.to(torch::kFloat32));
    scale2_.set_data(scale2_.to(torch::kFloat32));
  }

  torch::Tensor forward(const torch::Tensor& hidden_states,
                        const torch::Tensor& cos,
                        const torch::Tensor& sin) {
    torch::Tensor residual = hidden_states.to(torch::kFloat32);
    const torch::Tensor norm1 =
        H3RMSNormImpl::rms_norm(residual, norm1_weight_, norm_eps_);
    residual =
        residual +
        attention_->forward(norm1.to(torch::kBFloat16), cos, sin) * scale1_;
    const torch::Tensor norm2 =
        H3RMSNormImpl::rms_norm(residual, norm2_weight_, norm_eps_);
    return residual +
           feed_forward_->forward(norm2.to(torch::kBFloat16)) * scale2_;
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
  minimax_h3_image_vae::Attention attention_{nullptr};
  torch::Tensor scale1_;
  torch::Tensor norm2_weight_;
  minimax_h3_image_vae::FeedForward feed_forward_{nullptr};
  torch::Tensor scale2_;
  bool is_norm1_weight_loaded_ = false;
  bool is_scale1_loaded_ = false;
  bool is_norm2_weight_loaded_ = false;
  bool is_scale2_loaded_ = false;
};
TORCH_MODULE(ImageDecoderBlock);

class ImageViTDecoderImpl final : public torch::nn::Module {
 public:
  ImageViTDecoderImpl(const ModelArgs& args, int64_t patch_size)
      : patch_size_(patch_size),
        out_channels_(args.out_channels()),
        register_token_count_(args.decoder_num_register_tokens()),
        rope_dim_(static_cast<int64_t>(std::llround(
            args.decoder_head_dim() * args.decoder_rope_dim_ratio()))),
        rope_theta_(args.decoder_rope_theta()) {
    CHECK_GT(rope_dim_, 0);
    CHECK_EQ(rope_dim_ % kRotaryStride, 0);
    const int64_t heads = args.decoder_n_heads();
    const int64_t head_dim = args.decoder_head_dim();
    const int64_t hidden_size = heads * head_dim;
    const int64_t ffn_size = hidden_size * args.decoder_ffn_mult();
    const double eps = args.decoder_norm_eps();

    proj_in_ = register_module(
        "proj_in", torch::nn::Linear(args.latent_channels(), hidden_size));
    register_tokens_ = register_parameter(
        "register_tokens",
        torch::zeros({1, register_token_count_, hidden_size}));
    blocks_ = register_module("transformer_blocks", torch::nn::ModuleList());
    for (int64_t layer = 0; layer < args.decoder_num_blocks(); ++layer) {
      blocks_->push_back(
          ImageDecoderBlock(hidden_size, heads, head_dim, ffn_size, eps));
    }
    norm_out_ = register_module(
        "norm_out",
        torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({hidden_size}).eps(eps)));
    proj_out_ = register_module(
        "proj_out",
        torch::nn::Linear(hidden_size,
                          out_channels_ * patch_size_ * patch_size_));
  }

  void to_device(const torch::Device& device) {
    to(device, torch::kBFloat16);
    norm_out_->to(device, torch::kFloat32);
    for (const auto& block : *blocks_) {
      block->as<ImageDecoderBlock>()->keep_normalization_fp32();
    }
  }

  torch::Tensor forward(const torch::Tensor& latent) {
    const int64_t batch = latent.size(0);
    const int64_t height = latent.size(2);
    const int64_t width = latent.size(3);
    const int64_t patches = height * width;
    torch::Tensor hidden_states = proj_in_->forward(
        latent.permute({0, 2, 3, 1}).reshape({batch, patches, latent.size(1)}));
    hidden_states = torch::cat({hidden_states,
                                register_tokens_.expand({batch, -1, -1}),
                                torch::zeros_like(hidden_states.slice(
                                    /*dim=*/1, /*start=*/0, /*end=*/1))},
                               /*dim=*/1);
    update_rotary(height, width, latent.device());
    for (const auto& block : *blocks_) {
      hidden_states = block->as<ImageDecoderBlock>()->forward(
          hidden_states, rotary_cos_, rotary_sin_);
    }
    hidden_states = norm_out_->forward(hidden_states.to(torch::kFloat32));
    hidden_states = proj_out_->forward(hidden_states.to(torch::kBFloat16))
                        .slice(/*dim=*/1, /*start=*/0, patches);
    return hidden_states
        .reshape(
            {batch, height, width, out_channels_, patch_size_, patch_size_})
        .permute({0, 3, 1, 4, 2, 5})
        .reshape(
            {batch, out_channels_, height * patch_size_, width * patch_size_});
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
      blocks_[layer]->as<ImageDecoderBlock>()->load_state_dict(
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
      blocks_[layer]->as<ImageDecoderBlock>()->verify_loaded_weights(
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
  // Two coordinate axes, each duplicated by the rotate-half convention.
  static constexpr int64_t kRotaryStride = 4;

  void update_rotary(int64_t height,
                     int64_t width,
                     const torch::Device& device) {
    if (rotary_cos_.defined() && rotary_height_ == height &&
        rotary_width_ == width && rotary_cos_.device() == device) {
      return;
    }
    const auto options = torch::dtype(torch::kFloat32).device(device);
    const auto axis = [&options](int64_t size) {
      return 2.0 *
                 (torch::arange(0.5, static_cast<double>(size), 1.0, options) /
                  static_cast<double>(size)) -
             1.0;
    };
    const torch::Tensor y =
        axis(height).view({height, 1}).expand({height, width});
    const torch::Tensor x =
        axis(width).view({1, width}).expand({height, width});
    torch::Tensor positions =
        torch::stack({y, x}, /*dim=*/-1).reshape({1, height * width, 2});
    positions = torch::cat(
        {positions, torch::zeros({1, register_token_count_ + 1, 2}, options)},
        /*dim=*/1);
    torch::Tensor exponent =
        torch::arange(0, rope_dim_, kRotaryStride, options) /
        static_cast<double>(rope_dim_);
    const torch::Tensor inv_freq =
        torch::pow(torch::full_like(exponent, rope_theta_), -exponent);
    torch::Tensor angles = 2.0 * std::numbers::pi * positions.unsqueeze(-1) *
                           inv_freq.view({1, 1, 1, -1});
    angles = angles.flatten(/*start_dim=*/2, /*end_dim=*/3);
    angles = torch::cat({angles, angles}, /*dim=*/-1).unsqueeze(2);
    rotary_cos_ = torch::cos(angles);
    rotary_sin_ = torch::sin(angles);
    rotary_height_ = height;
    rotary_width_ = width;
  }

  int64_t patch_size_;
  int64_t out_channels_;
  int64_t register_token_count_;
  int64_t rope_dim_;
  double rope_theta_;
  int64_t rotary_height_ = 0;
  int64_t rotary_width_ = 0;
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
TORCH_MODULE(ImageViTDecoder);

class MiniMaxH3ImageVaeImpl final : public torch::nn::Module {
 public:
  MiniMaxH3ImageVaeImpl(const ModelArgs& args,
                        const torch::Device& device,
                        int64_t spatial_ratio,
                        bool load_encoder)
      : spatial_ratio_(spatial_ratio), channels_(args.latent_channels()) {
    if (load_encoder) {
      encoder_ =
          register_module("encoder", minimax_h3_image_vae::Encoder3d(args));
      quant_conv_ = register_module(
          "quant_conv",
          minimax_h3_image_vae::Conv3d1x1(2 * channels_, 2 * channels_));
      encoder_->to(device, torch::kFloat32);
      quant_conv_->to(device, torch::kFloat32);
    }
    post_quant_conv_ =
        register_module("post_quant_conv",
                        minimax_h3_image_vae::Conv3d1x1(channels_, channels_));
    decoder_ =
        register_module("decoder", ImageViTDecoder(args, spatial_ratio_));
    post_quant_conv_->to(device, torch::kBFloat16);
    decoder_->to_device(device);
    const torch::TensorOptions options =
        torch::dtype(torch::kFloat32).device(device);
    latent_mean_ = torch::tensor(args.latents_mean(), options)
                       .view({1, channels_, 1, 1, 1});
    latent_std_ = torch::tensor(args.latents_std(), options)
                      .view({1, channels_, 1, 1, 1});
  }

  torch::Tensor encode(const torch::Tensor& pixels,
                       torch::Generator& generator) {
    CHECK(encoder_)
        << "MiniMax-H3 image VAE encoder is only loaded on the output rank";
    torch::Tensor moments = tiled_forward(
        pixels, spatial_ratio_, [this](const torch::Tensor& tile) {
          return quant_conv_->forward(encoder_->forward(tile))
              .slice(/*dim=*/2, /*start=*/-1);
        });
    const std::vector<torch::Tensor> stats =
        moments.chunk(/*chunks=*/2, /*dim=*/1);
    torch::Tensor noise =
        torch::randn(stats[0].sizes(), generator, torch::dtype(torch::kFloat32))
            .to(pixels.device());
    torch::Tensor sample =
        stats[0] + torch::exp(stats[1].clamp(-30.0, 20.0) * 0.5) * noise;
    return (sample.to(torch::kFloat16).to(torch::kFloat32) - latent_mean_) /
           latent_std_;
  }

  // With a VAE group, only its root returns the stitched image; the other
  // members return an empty tensor with numel() == 0.
  torch::Tensor decode(const torch::Tensor& latents, ProcessGroup* vae_group) {
    torch::Tensor denormalized = latents * latent_std_ + latent_mean_;
    return tiled_forward(
        denormalized,
        /*output_divisor=*/1,
        [this](const torch::Tensor& tile) {
          torch::Tensor projected =
              post_quant_conv_->forward(tile.to(torch::kBFloat16)).squeeze(2);
          return decoder_->forward(projected).unsqueeze(2);
        },
        spatial_ratio_,
        vae_group);
  }

  void load_model(std::unique_ptr<DiTFolderLoader> loader) {
    for (const auto& shard : loader->get_state_dicts()) {
      if (encoder_) {
        encoder_->load_state_dict(shard->get_dict_with_prefix("encoder."));
        quant_conv_->load_state_dict(
            shard->get_dict_with_prefix("quant_conv."));
      }
      // The image checkpoint stores a 2D 1x1 kernel. The shared 3D helper
      // operates on a singleton frame and uses the identical channel matrix.
      post_quant_conv_->load_state_dict(shard->get_dict_with_prefix(
          "post_quant_conv.",
          [](const std::string& /*name*/, const torch::Tensor& tensor) {
            return tensor.dim() == 4 ? tensor.unsqueeze(/*dim=*/2) : tensor;
          }));
      decoder_->load_state_dict(shard->get_dict_with_prefix("decoder."));
    }
    if (encoder_) {
      encoder_->verify_loaded_weights("encoder.");
      quant_conv_->verify_loaded_weights("quant_conv.");
    }
    post_quant_conv_->verify_loaded_weights("post_quant_conv.");
    decoder_->verify_loaded_weights("decoder.");
  }

 private:
  template <typename RunTile>
  torch::Tensor tiled_forward(const torch::Tensor& input,
                              int64_t output_divisor,
                              const RunTile& run_tile,
                              int64_t input_divisor = 1,
                              ProcessGroup* vae_group = nullptr) const {
    constexpr int64_t kTileSize = 256;
    constexpr int64_t kTileOverlap = 64;
    auto height = minimax_h3_image_vae::split_tiles(
        input.size(3) * input_divisor, kTileSize, kTileOverlap, spatial_ratio_);
    auto width = minimax_h3_image_vae::split_tiles(
        input.size(4) * input_divisor, kTileSize, kTileOverlap, spatial_ratio_);
    const int64_t row_count = static_cast<int64_t>(height.starts.size());
    const int64_t column_count = static_cast<int64_t>(width.starts.size());
    const auto produce_tile = [&](int64_t tile_index) {
      const size_t row = static_cast<size_t>(tile_index / column_count);
      const size_t column = static_cast<size_t>(tile_index % column_count);
      torch::Tensor tile = input
                               .narrow(/*dim=*/3,
                                       height.starts[row] / input_divisor,
                                       height.lengths[row] / input_divisor)
                               .narrow(/*dim=*/4,
                                       width.starts[column] / input_divisor,
                                       width.lengths[column] / input_divisor);
      return run_tile(tile);
    };

    torch::Tensor gathered;
    if (vae_group != nullptr) {
      const int64_t tile_count = row_count * column_count;
      const int64_t world_size = vae_group->world_size();
      const int64_t rank = vae_group->rank();
      // Every rank joins the same gather. A grid smaller than the group pads
      // the task list with repeated tiles, which are never read, so whether a
      // collective runs here never depends on the requested image size.
      const int64_t task_count = std::max(tile_count, world_size);
      const int64_t local_capacity =
          minimax_h3_video::rank_major_tile_capacity(task_count, world_size);
      const auto padded_tile = [&produce_tile, tile_count](int64_t tile_index) {
        return produce_tile(std::min(tile_index, tile_count - 1));
      };
      const auto select_frames = [](const torch::Tensor& tile) {
        return minimax_h3_video::FrameSelection{.first_count =
                                                    tile.size(/*dim=*/2)};
      };
      const auto gather_tiles = [vae_group](const torch::Tensor& local_tiles) {
        return vae_group->allgather_base_sync(local_tiles);
      };
      gathered = minimax_h3_video::gather_rank_major_tiles(task_count,
                                                           local_capacity,
                                                           world_size,
                                                           rank,
                                                           padded_tile,
                                                           select_frames,
                                                           gather_tiles);
      if (rank != 0) {
        return torch::empty({0}, input.options());
      }
    }

    std::vector<std::vector<torch::Tensor>> tiles;
    tiles.reserve(height.starts.size());
    for (int64_t row = 0; row < row_count; ++row) {
      auto& tile_row = tiles.emplace_back();
      tile_row.reserve(width.starts.size());
      for (int64_t column = 0; column < column_count; ++column) {
        const int64_t tile_index = row * column_count + column;
        tile_row.emplace_back(
            gathered.defined()
                ? minimax_h3_video::rank_major_tile(gathered, tile_index)
                : produce_tile(tile_index));
      }
    }
    for (int64_t& overlap : height.overlaps) {
      overlap /= output_divisor;
    }
    for (int64_t& overlap : width.overlaps) {
      overlap /= output_divisor;
    }
    return minimax_h3_image_vae::stitch_tiles(
        tiles, height.overlaps, width.overlaps);
  }

  int64_t spatial_ratio_;
  int64_t channels_;
  torch::Tensor latent_mean_;
  torch::Tensor latent_std_;
  minimax_h3_image_vae::Encoder3d encoder_{nullptr};
  minimax_h3_image_vae::Conv3d1x1 quant_conv_{nullptr};
  minimax_h3_image_vae::Conv3d1x1 post_quant_conv_{nullptr};
  ImageViTDecoder decoder_{nullptr};
};
TORCH_MODULE(MiniMaxH3ImageVae);

}  // namespace xllm::minimax_h3

namespace xllm {

REGISTER_MODEL_ARGS(MiniMaxH3ImageVAE,
                    [&] { minimax_h3_image_vae::load_vae_args(json, args); });

}  // namespace xllm
