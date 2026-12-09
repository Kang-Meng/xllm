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

#include "fused_moe.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "common/global_flags.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_context.h"
#include "core/layers/common/quant_utils.h"
#include "core/runtime/decode_graph_bucket.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/dp_utils.h"
#include "platform/model_stream_registry.h"
#include "util/tensor_helper.h"
#include "util/utils.h"

namespace xllm {
namespace layer {

namespace {

struct TokenShard {
  int64_t offset;
  int64_t valid_rows;
  int64_t padded_rows;
};

// DeepEP needs at least one dispatch row per rank, including idle ranks.
TokenShard tp_token_shard(int64_t rows, int32_t size, int32_t rank) {
  const int64_t width = std::max<int64_t>(1, (rows + size - 1) / size);
  const int64_t offset = std::min(rows, rank * width);
  return {offset, std::min(width, rows - offset), width};
}

TokenShard tp_token_shard(int64_t rows, ProcessGroup* group) {
  return tp_token_shard(
      rows, group ? group->world_size() : 1, group ? group->rank() : 0);
}

QuantArgs resolve_expert_args(const QuantArgs& args,
                              const std::string& prefix,
                              int64_t num_experts) {
  if (args.compressed_groups().empty()) {
    return args;
  }
  CHECK(!prefix.empty() ||
        std::all_of(args.compressed_groups().begin(),
                    args.compressed_groups().end(),
                    [](const CompressedQuantGroup& group) {
                      return group.targets ==
                             std::vector<std::string>{"Linear"};
                    }))
      << "Compressed-tensors MoE requires a module prefix";
  const auto resolved = args.for_module(prefix + ".experts.0.gate_proj");
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    for (const std::string& projection :
         {"gate_proj", "up_proj", "down_proj"}) {
      const std::string module =
          prefix + ".experts." + std::to_string(expert) + "." + projection;
      const auto local = args.for_module(module);
      CHECK(local.quant_method() == resolved.quant_method() &&
            local.bits() == resolved.bits() &&
            local.group_size() == resolved.group_size() &&
            local.preserve_smooth() == resolved.preserve_smooth())
          << "Incompatible compressed-tensors schemes within fused MoE: "
          << module;
    }
  }
  return resolved;
}

}  // namespace

bool is_decode_all2all_batch(const ModelInputParams& input, int32_t dp_size) {
  const auto& flags = input.parallel.dp_is_decode;
  if (dp_size == 1) {
    return input.meta.batch_forward_type.is_decode() ||
           has_device_rewritten_tokens(input) ||
           (!flags.empty() && flags.front() == 1);
  }
  // Use the same scheduler vote on every EP rank, including idle ranks.
  // Draft and verify inputs inherit it even when attention uses chunked
  // prefill.
  const auto& rows = input.parallel.raw_dp_global_token_nums.empty()
                         ? input.parallel.dp_global_token_nums
                         : input.parallel.raw_dp_global_token_nums;
  if (flags.size() != static_cast<size_t>(dp_size) ||
      rows.size() != flags.size()) {
    return false;
  }
  bool any_decode = false;
  for (size_t rank = 0; rank < flags.size(); ++rank) {
    if (rows[rank] > 0) {
      if (flags[rank] != 1) {
        return false;
      }
      any_decode = true;
    }
  }
  return any_decode;
}

FusedMoEImpl::FusedMoEImpl(const ModelContext& context,
                           const FusedMoEArgs& moe_args)
    : FusedMoEImpl(
          context.get_model_args(),
          moe_args,
          context.get_quant_args(),
          context.get_parallel_args(),
          context.get_tensor_options(),
          context.stream_registry()->get(ExecutionStreamRole::COMMUNICATION),
          context.stream_registry()->get(
              ExecutionStreamRole::AUXILIARY_COMPUTE)) {}

FusedMoEImpl::FusedMoEImpl(const ModelArgs& model_args,
                           const FusedMoEArgs& moe_args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options,
                           const std::shared_ptr<Stream>& routed_comm_stream,
                           const std::shared_ptr<Stream>& shared_compute_stream,
                           InputLayout layout)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      hidden_size_(model_args.hidden_size()),
      intermediate_size_(model_args.moe_intermediate_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      is_gated_(moe_args.is_gated),
      enable_result_reduction_(moe_args.enable_result_reduction),
      hidden_act_(model_args.hidden_act()),
      swiglu_limit_(model_args.model_type() == "deepseek_v4" ||
                            model_args.model_type() == "deepseek_v41" ||
                            util::is_deepseek_v41_dspark_model_type(
                                model_args.model_type()) ||
                            model_args.model_type() == "glm5_next"
                        ? std::make_optional(model_args.swiglu_limit())
                        : std::nullopt),
      use_hash_(moe_args.use_hash),
      quant_args_(resolve_expert_args(quant_args,
                                      moe_args.module_prefix,
                                      model_args.n_routed_experts())),
      parallel_args_(parallel_args),
      options_(options),
      device_(options.device()) {
  CHECK(routed_comm_stream != nullptr)
      << "FusedMoE requires a model-scoped communication stream";
  CHECK(shared_compute_stream != nullptr)
      << "FusedMoE requires a model-scoped auxiliary compute stream";
  routed_stream_ = routed_comm_stream;
  shared_stream_ = shared_compute_stream;

  const int64_t num_experts = num_total_experts_;
  int64_t ep_size = parallel_args.ep_size();
  int64_t ep_rank = 0;
  tp_pg_ = parallel_args.tp_group_;
  if (ep_size > 1) {
    ep_rank = parallel_args.moe_ep_group_->rank();
    tp_pg_ = parallel_args.moe_tp_group_;
  }

  moe_weight_bits_ = quant_args_.moe_weight_bits();
  weight_pack_factor_ = (moe_weight_bits_ == 4 ? 2 : 1);

  // A8 quantization supports SmoothQuant and compressed-tensors with
  // dynamic A8 activations and expert W8/W4 weights.
  if (!quant_args_.quant_method().empty()) {
    const bool compressed_quant =
        quant_args_.is_compressed_tensors_w8a8_dynamic();
    CHECK((quant_args_.quant_method() == kQuantMethodSmoothquant ||
           compressed_quant) &&
          (compressed_quant || quant_args_.bits() == 8) &&
          quant_args_.activation_dynamic() &&
          (moe_weight_bits_ == 8 || moe_weight_bits_ == 4))
        << "FusedMoE requires dynamic A8 with W8 or W4 weights";
    use_a8_quant_ = true;
  } else {
    use_a8_quant_ = false;
  }

  const bool partitioned_ep = layout == InputLayout::PARTITIONABLE &&
                              ep_size > 1 &&
                              ep_size == parallel_args.world_size();
  const int32_t degree = EPLBConfig::get_instance().expert_parallel_degree();
  if ((degree == 2 && ep_size > 1) || (degree == 0 && partitioned_ep)) {
    init_decode_all2all();
  }

  if ((degree == 0 || degree == 2) && partitioned_ep &&
      parallel_args.cp_size() > 1) {
    const auto& scheduler = SchedulerConfig::get_instance();
    int64_t tokens = scheduler.max_tokens_per_batch();
    if (scheduler.enable_chunked_prefill() &&
        scheduler.max_tokens_per_chunk_for_prefill() > 0) {
      tokens = std::min<int64_t>(tokens,
                                 scheduler.max_tokens_per_chunk_for_prefill());
    }
    CHECK_GT(tokens, 0);
    // Size for one balanced CP chunk. Ragged ranks, multiple chunks or
    // expanded token rows run more rounds using the actual row counts.
    const int64_t rows = (tokens - 1) / parallel_args.cp_size() + 1;
    constexpr int64_t kMaxPrefillRowsPerRound = 4096;
    prefill_channel_ =
        make_all2all_channel(std::min(rows, kMaxPrefillRowsPerRound));
  }

  // calculate the number of experts per rank
  num_experts_per_rank_ = num_experts / ep_size;
  start_expert_id_ = ep_rank * num_experts_per_rank_;

  gate_ = register_module("gate",
                          MoEGate(model_args, quant_args, options, use_hash_));
  if (n_shared_experts_ > 0) {
    CHECK(parallel_args.single_rank_group_ != nullptr)
        << "shared experts require single_rank_group_";
    // Shared experts always run with full weights on the local rank. This
    // keeps the shared path independent from TP/EP sharding.
    shared_pg_ = parallel_args.single_rank_group_;
    shared_experts_ = register_module(
        "shared_experts",
        MluDenseMLP(hidden_size_,
                    intermediate_size_ * n_shared_experts_,
                    is_gated_,
                    false,
                    hidden_act_,
                    enable_result_reduction_,
                    quant_args,
                    shared_pg_,
                    options,
                    "",
                    static_cast<double>(swiglu_limit_.value_or(0.0f)),
                    /*apply_fc1_sequence_parallel=*/true,
                    /*shared_expert=*/true));
  }

  // create weight buffer
  const int64_t world_size = tp_pg_->world_size();
  int64_t local_intermediate_size = intermediate_size_ / world_size;
  const bool is_groupwise_scale = quant_args_.group_size() > 0;
  int64_t w13_scale_group_cols = 0;
  int64_t w2_scale_group_cols = 0;
  if (use_a8_quant_ && weight_pack_factor_ > 1) {
    CHECK_EQ(hidden_size_ % weight_pack_factor_, 0)
        << "hidden_size must be divisible by weight_pack_factor for W4 MoE. "
        << "hidden_size=" << hidden_size_
        << ", weight_pack_factor=" << weight_pack_factor_;
    CHECK_EQ(local_intermediate_size % weight_pack_factor_, 0)
        << "local_intermediate_size must be divisible by weight_pack_factor "
           "for W4 MoE. local_intermediate_size="
        << local_intermediate_size
        << ", weight_pack_factor=" << weight_pack_factor_;
  }
  if (use_a8_quant_ && is_groupwise_scale) {
    CHECK_GT(quant_args_.group_size(), 0)
        << "group_size must be positive for group-wise smoothquant.";
    CHECK_EQ(hidden_size_ % quant_args_.group_size(), 0)
        << "hidden_size must be divisible by group_size for group-wise "
           "smoothquant. hidden_size="
        << hidden_size_ << ", group_size=" << quant_args_.group_size();
    CHECK_EQ(local_intermediate_size % quant_args_.group_size(), 0)
        << "local_intermediate_size must be divisible by group_size for "
           "group-wise smoothquant. local_intermediate_size="
        << local_intermediate_size
        << ", group_size=" << quant_args_.group_size();
    w13_scale_group_cols = hidden_size_ / quant_args_.group_size();
    w2_scale_group_cols = local_intermediate_size / quant_args_.group_size();
  }
  if (use_a8_quant_) {
    // W4 expert qweight is stored as packed int4 in an int8 tensor container.
    auto quant_option = options_.dtype(torch::kInt8);
    auto fp_option = options_.dtype(torch::kFloat32);
    w13_ = register_parameter("w13",
                              torch::empty({num_experts_per_rank_,
                                            local_intermediate_size * 2,
                                            hidden_size_ / weight_pack_factor_},
                                           quant_option),
                              false);
    w13_scale_ = register_parameter(
        "w13_scale",
        is_groupwise_scale
            ? torch::empty({num_experts_per_rank_,
                            local_intermediate_size * 2,
                            w13_scale_group_cols},
                           fp_option)
            : torch::empty({num_experts_per_rank_, local_intermediate_size * 2},
                           fp_option),
        false);
    // Note: We do not check enable_deep_ep_ here, since smooth quantization
    // information may be needed even when deep EP mode is disabled. This allows
    // retrieving quantization parameters for any subset of experts as required.
    if (!quant_args_.is_compressed_tensors_w8a8_dynamic() ||
        quant_args_.preserve_smooth()) {
      input_smooth_ = register_parameter(
          "input_smooth",
          torch::empty({num_total_experts_, hidden_size_}, fp_option),
          false);
    }
    w2_ = register_parameter(
        "w2",
        torch::empty({num_experts_per_rank_,
                      hidden_size_,
                      local_intermediate_size / weight_pack_factor_},
                     quant_option),
        false);
    w2_scale_ = register_parameter(
        "w2_scale",
        is_groupwise_scale
            ? torch::empty(
                  {num_experts_per_rank_, hidden_size_, w2_scale_group_cols},
                  fp_option)
            : torch::empty({num_experts_per_rank_, hidden_size_}, fp_option),
        false);
    if (!quant_args_.is_compressed_tensors_w8a8_dynamic() ||
        quant_args_.preserve_smooth()) {
      act_smooth_ = register_parameter(
          "act_smooth",
          torch::empty({num_experts_per_rank_, local_intermediate_size},
                       fp_option),
          false);
    }

  } else {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size * 2, hidden_size_},
            options_),
        false);
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size},
            options_),
        false);
  }
}

void FusedMoEImpl::prepare_scale_layout() {
  if (scale_layout_prepared_) {
    return;
  }
  scale_layout_prepared_ = true;

  // Only the groupwise W4 path carries a 3D scale; the per-channel path keeps
  // a 2D scale with no per-group quant_flag, so it needs no permute.
  const bool needs_layout = use_a8_quant_ && moe_weight_bits_ == 4 &&
                            w13_scale_.defined() && w13_scale_.dim() == 3;
  if (!needs_layout) {
    return;
  }

  auto permute_in_place = [](torch::Tensor& scale) {
    scale.set_data(scale.permute({2, 0, 1}).contiguous());
  };
  permute_in_place(w13_scale_);
  permute_in_place(w2_scale_);
}

torch::Tensor FusedMoEImpl::create_group_gemm_output(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& group_list,
    torch::ScalarType dtype,
    torch::Tensor& workspace) {
  // unify shape logic: define the target shape once.
  bool is_3d_weight = (b.dim() != 2);
  int64_t num_tokens = a.size(0);
  int64_t out_dim = is_3d_weight ? b.size(1) : b.size(0);

  std::vector<int64_t> output_shape;
  int64_t required_elements = num_tokens * out_dim;

  if (is_3d_weight) {
    output_shape = {num_tokens, out_dim};
  } else {
    output_shape = {group_list.size(0), num_tokens, out_dim};
    required_elements *= group_list.size(0);
  }

  auto options = a.options().dtype(dtype);

  // Without A8 quantization: direct allocation
  if (!use_a8_quant_) {
    return torch::empty(output_shape, options);
  }

  // A8 quantization: managed workspace logic
  if (!workspace.defined()) {
    // Lazy initialization: allocate max buffer for the lifecycle
    // Note: accessing class members w13_ and w2_ directly for context
    int64_t max_width = std::max(w13_.size(1), w2_.size(1));
    workspace = torch::empty({num_tokens * max_width}, options);
  }

  // view construction
  CHECK(workspace.numel() >= required_elements)
      << "FusedMoE Workspace too small! Alloc: " << workspace.numel()
      << ", Req: " << required_elements;

  // utilize the pre-calculated output_shape
  return workspace.slice(0, 0, required_elements).view(output_shape);
}

torch::Tensor FusedMoEImpl::compute_routed_experts(
    torch::Tensor expand_hidden_states,
    torch::ScalarType hidden_states_dtype,
    int64_t group_gemm_max_dim,
    int64_t expert_size,
    SelectedExpertInfo& selected_expert_info) {
  if (fused_moe_ffn_) {
    CHECK_EQ(hidden_states_dtype, torch::kBFloat16);
    const auto input = view_as_dtype(expand_hidden_states, torch::kInt8);
    const auto scale = view_as_dtype(
        selected_expert_info.input_scale.value().flatten(), torch::kFloat32);
    auto output = fused_moe_ffn_->forward(
        input, scale, selected_expert_info.token_count_slice);
    selected_expert_info.input_scale.reset();
    return output;
  }
  torch::Tensor gemm_workspace;

  torch::Tensor gemm1_out =
      create_group_gemm_output(expand_hidden_states,
                               w13_,
                               selected_expert_info.token_count_slice,
                               hidden_states_dtype,
                               gemm_workspace);
  {
    xllm::kernel::GroupGemmParams group_gemm_params;
    torch::ScalarType a_dtype =
        use_a8_quant_ ? torch::kInt8 : hidden_states_dtype;
    group_gemm_params.a =
        view_as_dtype(expand_hidden_states, a_dtype).view({-1, hidden_size_});
    group_gemm_params.b = w13_;
    group_gemm_params.token_count = selected_expert_info.token_count_slice;
    if (use_a8_quant_) {
      torch::Tensor a_scale =
          selected_expert_info.input_scale.value().flatten();
      selected_expert_info.input_scale =
          view_as_dtype(a_scale, torch::kFloat32);
      group_gemm_params.a_scale = selected_expert_info.input_scale;
      group_gemm_params.b_scale = w13_scale_;
    }
    group_gemm_params.max_dim = group_gemm_max_dim;
    group_gemm_params.trans_a = false;
    group_gemm_params.trans_b = true;
    group_gemm_params.a_quant_bit = use_a8_quant_ ? 8 : -1;
    group_gemm_params.output = gemm1_out;
    gemm1_out = xllm::kernel::group_gemm(group_gemm_params);
  }

  if (swiglu_limit_.has_value()) {
    // Rows past the counted prefix hold no GEMM output; the deep-EP receive
    // buffer in particular is much larger than the routed tokens.
    kernel::mlu::fused_moe_clamp(gemm1_out,
                                 swiglu_limit_.value(),
                                 selected_expert_info.token_count_slice);
  }

  torch::Tensor act_out;
  torch::Tensor act_out_scale;
  if (use_a8_quant_) {
    int64_t slice_dim = gemm1_out.size(1);
    if (is_gated_) {
      slice_dim /= 2;
    }
    act_out = expand_hidden_states.slice(1, 0, slice_dim);
    act_out_scale =
        selected_expert_info.input_scale.value().slice(0, 0, gemm1_out.size(0));
    xllm::kernel::ScaledQuantizeParams scaled_quantize_params;
    scaled_quantize_params.x = gemm1_out;
    scaled_quantize_params.smooth = act_smooth_;
    scaled_quantize_params.token_count = selected_expert_info.token_count_slice;
    scaled_quantize_params.output = act_out;
    scaled_quantize_params.output_scale = act_out_scale;
    scaled_quantize_params.act_mode = hidden_act_;
    scaled_quantize_params.active_coef = 1.0;
    scaled_quantize_params.is_gated = is_gated_;
    scaled_quantize_params.quant_type = torch::kChar;
    std::tie(act_out, act_out_scale) =
        xllm::kernel::scaled_quantize(scaled_quantize_params);
  } else {
    act_out =
        is_gated_ ? gemm1_out.slice(1, 0, gemm1_out.size(1) / 2) : gemm1_out;
    xllm::kernel::ActivationParams activation_params;
    activation_params.input = gemm1_out;
    activation_params.output = act_out;
    activation_params.cusum_token_count =
        selected_expert_info.cusum_token_count;
    activation_params.act_mode = hidden_act_;
    activation_params.is_gated = is_gated_;
    activation_params.start_expert_id = start_expert_id_;
    activation_params.expert_size = expert_size;
    xllm::kernel::active(activation_params);
  }

  torch::Tensor gemm2_out =
      create_group_gemm_output(act_out,
                               w2_,
                               selected_expert_info.token_count_slice,
                               hidden_states_dtype,
                               gemm_workspace);
  {
    xllm::kernel::GroupGemmParams group_gemm_params;
    group_gemm_params.a = act_out;
    group_gemm_params.b = w2_;
    group_gemm_params.token_count = selected_expert_info.token_count_slice;
    if (use_a8_quant_) {
      group_gemm_params.a_scale = act_out_scale;
      group_gemm_params.b_scale = w2_scale_;
    }
    group_gemm_params.max_dim = group_gemm_max_dim;
    group_gemm_params.trans_a = false;
    group_gemm_params.trans_b = true;
    group_gemm_params.a_quant_bit = use_a8_quant_ ? 8 : -1;
    group_gemm_params.output = gemm2_out;
    gemm2_out = xllm::kernel::group_gemm(group_gemm_params);
  }

  expand_hidden_states = torch::Tensor();
  selected_expert_info.input_scale = std::nullopt;
  act_out = torch::Tensor();
  return gemm2_out;
}

FusedMoEImpl::RouteInfo FusedMoEImpl::prep_route(
    torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& input_ids) {
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});

  RouteInfo route_info;
  std::tie(route_info.reduce_weight, route_info.expert_id) =
      gate_->forward(hidden_states_2d, input_ids);
  return route_info;
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_shard(
    const torch::Tensor& rows,
    int64_t offset,
    int64_t count,
    const std::optional<torch::Tensor>& input_ids) {
  if (count == 0) {
    return {torch::empty({0, topk_}, rows.options().dtype(torch::kFloat32)),
            torch::empty({0, topk_}, rows.options().dtype(torch::kInt32))};
  }
  torch::Tensor local = rows.narrow(0, offset, count);
  std::optional<torch::Tensor> ids;
  if (input_ids.has_value()) {
    torch::Tensor flat = input_ids->reshape({-1});
    if (flat.numel() != rows.size(0)) {
      CHECK_GT(flat.numel(), 0);
      CHECK_EQ(rows.size(0) % flat.numel(), 0);
      flat = flat.repeat_interleave(rows.size(0) / flat.numel());
    }
    ids = flat.narrow(0, offset, count);
  }
  return prep_route(local, ids);
}

std::tuple<torch::Tensor, torch::Tensor> FusedMoEImpl::quantize_rows(
    const torch::Tensor& rows,
    const std::optional<torch::Tensor>& output,
    const std::optional<torch::Tensor>& scale) const {
  CHECK(shared_input_smooth_);
  kernel::ScaledQuantizeParams params;
  params.x = rows;
  if (input_smooth_.defined()) {
    params.smooth = input_smooth_.select(0, 0);
  }
  params.output = output;
  params.output_scale = scale;
  return kernel::scaled_quantize(params);
}

torch::Tensor FusedMoEImpl::pack_quantized_input(const torch::Tensor& rows,
                                                 ProcessGroup* replicas) const {
  CHECK(shared_input_smooth_);
  CHECK_EQ(rows.dim(), 2);
  CHECK_EQ(rows.size(1), hidden_size_);
  const auto [start, valid, width] = tp_token_shard(rows.size(0), replicas);
  const bool gather =
      replicas && replicas->world_size() > 1 && rows.size(0) > 0;
  auto packed =
      torch::empty({gather ? width : valid,
                    hidden_size_ + static_cast<int64_t>(sizeof(float))},
                   rows.options().dtype(torch::kInt8));
  if (valid > 0) {
    auto local = packed.narrow(0, 0, valid);
    std::optional<torch::Tensor> scale;
    if (hidden_size_ % sizeof(float) == 0) {
      scale = view_as_dtype(local, torch::kFloat32)
                  .select(1, hidden_size_ / sizeof(float));
    }
    auto [values, scales] =
        quantize_rows(rows.narrow(/*dim=*/0, start, valid),
                      local.narrow(/*dim=*/1, /*start=*/0, hidden_size_),
                      scale);
    if (!scale.has_value()) {
      local.slice(1, hidden_size_)
          .copy_(view_as_dtype(scales.reshape({valid, 1}), torch::kInt8));
    }
  }
  return gather ? replicas->allgather_base_sync(packed).flatten(0, 1).narrow(
                      0, 0, rows.size(0))
                : packed;
}

torch::Tensor FusedMoEImpl::forward_packed_input(
    const torch::Tensor& packed,
    const RouteInfo& route,
    torch::ScalarType output_dtype) {
  ensure_weights_verified();
  CHECK(shared_input_smooth_ && packed.scalar_type() == torch::kInt8);
  auto scales =
      view_as_dtype(
          packed.slice(1, hidden_size_).clone(torch::MemoryFormat::Contiguous),
          torch::kFloat32)
          .flatten();
  return forward_routed_experts_base(
      packed.narrow(1, 0, hidden_size_).contiguous(),
      route,
      output_dtype,
      scales);
}

torch::Tensor FusedMoEImpl::forward_quantized_rows(const torch::Tensor& rows,
                                                   const RouteInfo& route) {
  auto* replicas = replicated_group();
  if (replicas && replicas->world_size() > 1) {
    return forward_packed_input(
        pack_quantized_input(rows, replicas), route, rows.scalar_type());
  }
  ensure_weights_verified();
  auto [values, scales] = quantize_rows(rows);
  return forward_routed_experts_base(values, route, rows.scalar_type(), scales);
}

torch::Tensor FusedMoEImpl::pack_route(const RouteInfo& route) {
  // Reinterpret the IDs so the collective preserves every INT32 bit.
  return torch::cat(
      {route.reduce_weight,
       route.expert_id.to(torch::kInt32).contiguous().view(torch::kFloat32)},
      1);
}

FusedMoEImpl::RouteInfo FusedMoEImpl::unpack_route(
    const torch::Tensor& packed) {
  const int64_t topk = packed.size(1) / 2;
  return {packed.narrow(1, 0, topk).contiguous(),
          packed.narrow(1, topk, topk).contiguous().view(torch::kInt32)};
}

ProcessGroup* FusedMoEImpl::replicated_group() const {
  // Native MLU prefill CP is admitted with DP=1. Outside an active CP
  // shard the entire TP x CP domain holds the same token rows.
  if (parallel_args_.cp_size() > 1) {
    CHECK_EQ(parallel_args_.dp_size(), 1);
    return parallel_args_.process_group_;
  }
  return parallel_args_.tp_group_;
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_within_group(
    const torch::Tensor& rows,
    ProcessGroup* replicas,
    const std::optional<torch::Tensor>& input_ids) {
  const int64_t count = rows.size(0);
  const auto shard = tp_token_shard(count, replicas);
  RouteInfo route =
      route_shard(rows, shard.offset, shard.valid_rows, input_ids);
  if (!replicas || replicas->world_size() == 1 || count == 0) {
    return route;
  }
  torch::Tensor packed = pad_tokens(pack_route(route), shard.padded_rows).first;
  return unpack_route(
      replicas->allgather_base_sync(packed).flatten(0, 1).narrow(0, 0, count));
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_replicated(
    const torch::Tensor& rows,
    const std::optional<torch::Tensor>& input_ids) {
  return route_within_group(rows, replicated_group(), input_ids);
}

torch::Tensor FusedMoEImpl::forward_decode_shard(
    const torch::Tensor& rows,
    const std::optional<FusedMoEImpl::RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  return dispatch_and_gather(rows, replicated_group(), selected, input_ids);
}

torch::Tensor FusedMoEImpl::dispatch_and_gather(
    const torch::Tensor& rows,
    ProcessGroup* replicas,
    const std::optional<RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  const auto [start, valid, width] = tp_token_shard(rows.size(0), replicas);
  torch::Tensor shard = pad_tokens(rows.narrow(0, start, valid), width).first;
  FusedMoEImpl::RouteInfo route;
  if (selected.has_value()) {
    route = {selected->reduce_weight.narrow(0, start, valid),
             selected->expert_id.narrow(0, start, valid)};
  } else {
    route = route_shard(rows, start, valid, input_ids);
  }
  if (valid < width) {
    route.reduce_weight = pad_tokens(route.reduce_weight, width).first;
    route.expert_id = pad_tokens(route.expert_id, width).first;
    fill_padding_route(route, valid);
  }
  torch::Tensor output =
      forward_experts(shard, /*enable_all2all_communication=*/true, route);
  return parallel_state::gather(output, replicas, /*dim=*/0)
      .narrow(0, 0, rows.size(0));
}

torch::Tensor FusedMoEImpl::forward_shared(const torch::Tensor& hidden_states) {
  if (!shared_experts_) {
    return torch::Tensor();
  }
  return weight_shared_output(hidden_states, shared_experts_(hidden_states));
}

void FusedMoEImpl::check_route(const torch::Tensor& hidden_states_2d,
                               const RouteInfo& route_info) const {
  CHECK(route_info.reduce_weight.defined())
      << "route_info.reduce_weight must be defined";
  CHECK(route_info.expert_id.defined())
      << "route_info.expert_id must be defined";
  CHECK_EQ(route_info.reduce_weight.dim(), 2)
      << "route_info.reduce_weight must be 2D";
  CHECK_EQ(route_info.expert_id.dim(), 2) << "route_info.expert_id must be 2D";
  CHECK_EQ(route_info.reduce_weight.size(0), hidden_states_2d.size(0))
      << "route_info.reduce_weight token count mismatch";
  CHECK_EQ(route_info.expert_id.size(0), hidden_states_2d.size(0))
      << "route_info.expert_id token count mismatch";
  CHECK_EQ(route_info.reduce_weight.size(1), topk_)
      << "route_info.reduce_weight topk mismatch";
  CHECK_EQ(route_info.expert_id.size(1), topk_)
      << "route_info.expert_id topk mismatch";
  CHECK(route_info.reduce_weight.scalar_type() == torch::kFloat32)
      << "route_info.reduce_weight must be float32";
  CHECK(route_info.reduce_weight.device() == hidden_states_2d.device())
      << "route_info.reduce_weight device mismatch";
  CHECK(route_info.expert_id.device() == hidden_states_2d.device())
      << "route_info.expert_id device mismatch";
  auto expert_dtype = route_info.expert_id.scalar_type();
  CHECK(expert_dtype == torch::kInt || expert_dtype == torch::kLong)
      << "route_info.expert_id must be int32 or int64";
}

FusedMoEImpl::RouteInfo FusedMoEImpl::get_route(
    torch::Tensor& hidden_states_2d,
    bool /*enable_all2all_communication*/,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  if (!route_info.has_value()) {
    return prep_route(hidden_states_2d, input_ids);
  }

  check_route(hidden_states_2d, route_info.value());
  RouteInfo route = route_info.value();
  if (route.expert_id.scalar_type() != torch::kInt) {
    route.expert_id = route.expert_id.to(torch::kInt);
  }
  return route;
}

torch::Tensor FusedMoEImpl::forward_experts(
    const torch::Tensor& hidden_states,
    bool enable_all2all_communication,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  ensure_weights_verified();
  // Dispatcher: route to the appropriate path based on communication mode
  if (enable_all2all_communication) {
    return forward_experts_all2all(
        hidden_states, route_info, input_ids, decode_channel_);
  } else {
    return forward_experts_base(hidden_states, route_info, input_ids);
  }
}

bool FusedMoEImpl::use_decode_all2all(const ModelInputParams& input) const {
  return !decode_channel_.deep_ep.is_empty() &&
         is_decode_all2all_batch(input, parallel_args_.dp_size());
}

torch::Tensor FusedMoEImpl::forward(const torch::Tensor& hidden_states,
                                    const ModelInputParams& input_params) {
  torch::Tensor rows = hidden_states.reshape({-1, hidden_states.size(-1)});
  if (use_decode_all2all(input_params)) {
    return forward_decode_shard(rows, std::nullopt, std::nullopt)
        .reshape(hidden_states.sizes());
  }
  if (need_dp_moe_gather(parallel_args_, /*enable_moe_all2all=*/false)) {
    CHECK(enable_result_reduction_)
        << "DP MoE gather requires result reduction before slicing local rows";
    return forward_dp(hidden_states, input_params);
  }
  RouteInfo route = route_replicated(rows);
  if (shared_input_smooth_) {
    auto output = forward_quantized_rows(rows, route);
    if (enable_result_reduction_) {
      final_comm_allreduce(output, rows);
    }
    return output.reshape(hidden_states.sizes());
  }
  return forward_experts(rows, /*enable_all2all_communication=*/false, route)
      .reshape(hidden_states.sizes());
}

torch::Tensor FusedMoEImpl::forward_dp(
    const torch::Tensor& hidden_states,
    const ModelInputParams& input,
    const std::optional<RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  const auto dp_rows = moe_dp_row_counts(hidden_states, input, parallel_args_);
  auto rows = hidden_states.reshape({-1, hidden_states.size(-1)});
  if (selected.has_value()) {
    check_route(rows, *selected);
  }
  if (std::all_of(dp_rows.begin(), dp_rows.end(), [](int32_t count) {
        return count == 0;
      })) {
    return hidden_states;
  }
  auto* dp = parallel_args_.dp_local_process_group_;
  auto* tp = parallel_args_.tp_group_;
  const int32_t tp_size = tp ? tp->world_size() : 1;
  auto* group = tp_size == 1 ? dp : parallel_args_.process_group_;
  CHECK(group != nullptr);
  CHECK_EQ(group->world_size(), dp_rows.size() * tp_size);
  CHECK_EQ(group->rank(), dp->rank() * tp_size + (tp ? tp->rank() : 0));

  std::vector<int32_t> shard_rows;
  shard_rows.reserve(group->world_size());
  for (const int32_t row_count : dp_rows) {
    for (int32_t rank = 0; rank < tp_size; ++rank) {
      shard_rows.emplace_back(static_cast<int32_t>(
          tp_token_shard(row_count, tp_size, rank).valid_rows));
    }
  }
  ensure_weights_verified();
  const auto shard = tp_token_shard(rows.size(0), tp);
  auto local = rows.narrow(0, shard.offset, shard.valid_rows);
  const RouteInfo route =
      selected.has_value()
          ? RouteInfo{selected->reduce_weight.narrow(
                          0, shard.offset, shard.valid_rows),
                      selected->expert_id.narrow(
                          0, shard.offset, shard.valid_rows)}
          : route_shard(rows, shard.offset, shard.valid_rows, input_ids);
  auto payload = shared_input_smooth_ ? pack_quantized_input(local) : local;
  auto gathered = parallel_state::gather(payload, group, shard_rows);
  auto global_route = unpack_route(
      parallel_state::gather(pack_route(route), group, shard_rows));
  auto output =
      shared_input_smooth_
          ? forward_packed_input(gathered, global_route, rows.scalar_type())
          : forward_routed_experts_base(
                gathered, global_route, rows.scalar_type());
  if (shared_input_smooth_) {
    final_comm_allreduce(output, rows, dp_rows);
  } else {
    final_comm_allreduce(output, gathered);
    output =
        slice_selected_moe_output(std::move(output), dp_rows, parallel_args_);
  }
  return output.reshape(hidden_states.sizes());
}

namespace {

void check_ct_expert(const StateDict& projection_dict,
                     int64_t in_features,
                     int64_t out_features,
                     int64_t group_size) {
  const std::string module(projection_dict.prefix());
  torch::Tensor weight = projection_dict.get_tensor("weight");
  CHECK(!weight.defined() || weight.dim() == 2)
      << "W4A8 expert packed weight must be 2D: " << module;
  torch::Tensor scale = projection_dict.get_tensor("weight_scale");
  if (scale.defined()) {
    CHECK(scale.sizes() ==
          torch::IntArrayRef({out_features, in_features / group_size}))
        << "W4A8 expert group scale shape mismatch: " << module;
    CHECK(scale.is_floating_point())
        << "W4A8 scale must be floating point: " << module;
  }
}

// Keep both projections on CPU until all shards arrive and fusion is validated.
void load_ct_smooth(const StateDict& state_dict,
                    torch::Tensor& smooth,
                    std::vector<torch::Tensor>& tensors,
                    bool& is_loaded) {
  if (is_loaded) {
    return;
  }
  const int64_t num_experts = smooth.size(0);
  std::vector<std::string> prefixes;
  prefixes.reserve(num_experts * 2);
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    prefixes.emplace_back(std::to_string(expert) + ".gate_proj.");
    prefixes.emplace_back(std::to_string(expert) + ".up_proj.");
  }
  if (!weight::load_tensor_list(state_dict,
                                prefixes,
                                "smooth",
                                /*dim=*/-1,
                                /*rank=*/0,
                                /*world_size=*/1,
                                tensors)) {
    return;
  }
  const auto paired =
      torch::stack(tensors).view({num_experts, 2, smooth.size(1)});
  const auto gate_smooth = paired.select(/*dim=*/1, /*index=*/0);
  CHECK(torch::allclose(
      gate_smooth.to(torch::kFloat32),
      paired.select(/*dim=*/1, /*index=*/1).to(torch::kFloat32)))
      << "gate_proj and up_proj smooth must match: " << state_dict.prefix();
  smooth.copy_(gate_smooth);
  is_loaded = true;
  tensors.clear();
}

}  // namespace

void FusedMoEImpl::load_ct_experts(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  const bool w4 = moe_weight_bits_ == 4;
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  for (int64_t expert = 0; expert < num_total_experts_; ++expert) {
    const std::string prefix = std::to_string(expert) + ".";
    auto expert_dict = state_dict.get_dict_with_prefix(prefix);
    if (expert_dict.size() == 0) {
      continue;
    }

    for (const std::string& projection :
         {"gate_proj.", "up_proj.", "down_proj."}) {
      std::string module =
          std::string(state_dict.prefix()) + prefix + projection;
      module.pop_back();
      torch::Tensor weight = expert_dict.get_tensor(projection + "weight");
      CHECK(!weight.defined() || weight.scalar_type() == torch::kInt8)
          << "Compressed-tensors expert weight must be INT8: " << module;
      const bool down = projection == "down_proj.";
      if (w4) {
        check_ct_expert(expert_dict.get_dict_with_prefix(projection),
                        down ? intermediate_size_ : hidden_size_,
                        down ? hidden_size_ : intermediate_size_,
                        quant_args_.group_size());
      } else {
        check_ct_scale(expert_dict.get_tensor(projection + "weight_scale"),
                       module);
      }
      if (quant_args_.preserve_smooth()) {
        const auto smooth = expert_dict.get_tensor(projection + "smooth");
        CHECK(!smooth.defined() ||
              (smooth.is_floating_point() && smooth.dim() == 1 &&
               smooth.numel() == (down ? intermediate_size_ : hidden_size_)))
            << "Compressed-tensors expert smooth shape or dtype mismatch: "
            << module;
      }
    }
  }

  LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  LOAD_MOE_FUSED_WEIGHT("weight_scale", w1_scale, w3_scale, w13_scale);
  LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  LOAD_MOE_WEIGHT("down_proj.", "weight_scale", w2_scale, w4 ? 1 : -1);
  if (quant_args_.preserve_smooth()) {
    load_ct_smooth(
        state_dict, input_smooth_, input_smooth_list_, input_smooth_is_loaded_);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
  }
}

void FusedMoEImpl::load_experts(const StateDict& state_dict) {
  if (quant_args_.is_compressed_tensors_w8a8_dynamic()) {
    load_ct_experts(state_dict);
    return;
  }
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  const int64_t num_total_experts = num_total_experts_;
  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  if (use_a8_quant_) {
    LOAD_MOE_FUSED_WEIGHT("qweight", w1, w3, w13);
    LOAD_MOE_FUSED_WEIGHT("per_channel_scale", w1_scale, w3_scale, w13_scale);
    // When supporting DeepEP All2All mode,
    // we need to load the complete set of expert weights corresponding to
    // "up_proj.smooth". Note that even if deep EP mode is not enabled, it
    // remains possible to retrieve the smooth quantization information for a
    // subset of experts. Therefore, we intentionally do not check whether
    // deep_ep_ is enabled in this case.
    LOAD_MOE_ALL_EXPERT_WEIGHT("up_proj.", "smooth", input_smooth, -1);
    LOAD_MOE_WEIGHT("down_proj.", "qweight", w2, 1);
    // Group-wise down-projection scales follow the TP-sharded intermediate
    // dimension, unlike per-channel scales which remain [experts, hidden].
    LOAD_MOE_WEIGHT("down_proj.",
                    "per_channel_scale",
                    w2_scale,
                    quant_args_.group_size() > 0 ? 1 : -1);
    LOAD_MOE_WEIGHT("down_proj.", "smooth", act_smooth, 0);
  } else {
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
    LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  }
}

void FusedMoEImpl::init_decode_all2all() {
  const int64_t max_seqs =
      std::max<int64_t>(SchedulerConfig::get_instance().max_seqs_per_batch(),
                        parallel_args_.ep_size());
  const int64_t step_width =
      1 + static_cast<int64_t>(
              SpeculativeConfig::get_instance().num_speculative_tokens());
  int64_t capacity = max_seqs * step_width;
  const auto& execution = ExecutionConfig::get_instance();
  if (execution.enable_graph() &&
      !execution.enable_graph_mode_decode_no_padding()) {
    // Per-rank request buckets end at the local request limit. Also cover
    // fallback rounding of flat token rows or grouped requests.
    capacity =
        std::max(runtime::padded_decode_graph_bucket(capacity),
                 runtime::padded_decode_graph_bucket(max_seqs) * step_width);
  }
  decode_channel_ = make_all2all_channel(capacity);
}

void FusedMoEImpl::ensure_weights_verified() {
  if (quant_args_.is_compressed_tensors_w8a8_dynamic() && !ct_verified_) {
    verify_loaded_weights();
    ct_verified_ = true;
  }
}

void FusedMoEImpl::verify_loaded_weights() const {
  gate_->verify_loaded_weights();
  if (!use_a8_quant_) {
    return;
  }
  if (quant_args_.is_compressed_tensors_w8a8_dynamic()) {
    CHECK(w13_scale_is_loaded_ && w2_scale_is_loaded_)
        << "Missing compressed-tensors expert weight scales";
    if (quant_args_.preserve_smooth()) {
      CHECK(input_smooth_is_loaded_ && act_smooth_is_loaded_)
          << "Missing compressed-tensors expert smooth tensors";
    }
    CHECK(w13_is_loaded_)
        << "Compressed-tensors expert gate_proj/up_proj weight was not "
           "fully loaded.";
    CHECK(w2_is_loaded_)
        << "Compressed-tensors expert down_proj weight was not fully loaded.";
    return;
  }
  CHECK(w13_is_loaded_)
      << "SmoothQuant is enabled but expert gate_proj/up_proj qweight was not "
         "fully loaded. This usually means the checkpoint is missing required "
         "expert qweight tensors.";
  CHECK(w2_is_loaded_)
      << "SmoothQuant is enabled but expert down_proj qweight was not fully "
         "loaded. This usually means the checkpoint is missing required "
         "expert qweight tensors.";
}

void FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  if (n_shared_experts_ > 0) {
    shared_experts_->load_state_dict(
        state_dict.get_dict_with_prefix("shared_experts."));
  }
  gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));
  load_experts(state_dict.get_dict_with_prefix("experts."));
  prepare_expert_weights();
}

void FusedMoEImpl::prepare_expert_weights() {
  // Determine whether one quantized row is valid for every routed expert.
  // Every EP rank holds all experts' input smooth, so the decision is uniform.
  // Expert-specific smooth remains supported by quantizing after BF16 gather.
  if (use_a8_quant_ && !input_smooth_checked_ &&
      (!input_smooth_.defined() || input_smooth_is_loaded_)) {
    shared_input_smooth_ =
        !input_smooth_.defined() ||
        torch::equal(
            input_smooth_,
            input_smooth_.select(0, 0).unsqueeze(0).expand_as(input_smooth_));
    input_smooth_checked_ = true;
  }
  if (use_a8_quant_ && w13_scale_is_loaded_ && w2_scale_is_loaded_) {
    // This conversion reallocates registered scale tensors, so do it before
    // MLU graph capture begins and owns its temporary allocation pool.
    prepare_scale_layout();
    if (!fused_moe_ffn_ && w13_is_loaded_ && w2_is_loaded_ &&
        act_smooth_is_loaded_) {
      fused_moe_ffn_ = kernel::mlu::bangc::PackedMoeFfn::try_pack(
          {w13_, w2_, w13_scale_, w2_scale_, act_smooth_},
          {.weight_bits = moe_weight_bits_,
           .group_size = quant_args_.group_size(),
           .output_dtype = options_.dtype().toScalarType(),
           .is_gated = is_gated_,
           .activation = hidden_act_,
           .swiglu_limit = swiglu_limit_});
    }
  }
}

}  // namespace layer
}  // namespace xllm
