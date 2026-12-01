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

// FusedMoE Base path implementation (AllReduce communication mode)
// This file contains the Base path methods extracted from fused_moe.cpp

#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "framework/parallel_state/parallel_state.h"
#include "fused_moe.h"
#include "kernels/ops_api.h"
#include "util/tensor_helper.h"

namespace xllm {
namespace layer {

torch::Tensor FusedMoEImpl::select_experts_base(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& reduce_weight,
    const torch::Tensor& expert_id,
    SelectedExpertInfo& selected_expert_info,
    const std::optional<torch::Tensor>& input_scale) {
  int64_t expert_size = w13_.size(0);

  // Step 1: generate expert ids (gate / routing already done by MoEGate)
  torch::Tensor gather_idx;
  torch::Tensor combine_idx;
  torch::Tensor token_count;
  std::optional<torch::Tensor> cusum_token_count;
  {
    xllm::kernel::MoeGenIdxParams moe_gen_idx_params;
    moe_gen_idx_params.expert_id = expert_id;
    moe_gen_idx_params.expert_num = num_total_experts_;
    std::vector<torch::Tensor> output_vec =
        xllm::kernel::moe_gen_idx(moe_gen_idx_params);
    gather_idx = output_vec[0];
    combine_idx = output_vec[1];
    token_count = output_vec[2];
    // Base path uses cusum_token_count
    cusum_token_count = output_vec[3];
  }

  // Step 2: expand and quantize input if needed
  torch::Tensor expand_hidden_states;
  torch::Tensor hidden_states_scale;
  torch::Tensor token_count_slice;

  // Base path: slice the token count for local experts
  token_count_slice =
      token_count.slice(0, start_expert_id_, start_expert_id_ + expert_size);

  if (use_a8_quant_ && !input_scale.has_value()) {
    xllm::kernel::ScaledQuantizeParams scaled_quantize_params;
    scaled_quantize_params.x = hidden_states_2d;
    if (input_smooth_.defined()) {
      scaled_quantize_params.smooth = input_smooth_.slice(
          0, start_expert_id_, start_expert_id_ + expert_size);
    }
    scaled_quantize_params.gather_index_start_position =
        cusum_token_count.value().index({start_expert_id_}).unsqueeze(0);
    scaled_quantize_params.token_count = token_count_slice;
    scaled_quantize_params.gather_index = gather_idx;
    scaled_quantize_params.act_mode = "none";
    scaled_quantize_params.active_coef = 1.0;
    scaled_quantize_params.is_gated = false;
    scaled_quantize_params.quant_type = torch::kChar;
    std::tie(expand_hidden_states, hidden_states_scale) =
        xllm::kernel::scaled_quantize(scaled_quantize_params);
  } else {
    xllm::kernel::MoeExpandInputParams moe_expand_input_params;
    moe_expand_input_params.input = hidden_states_2d;
    moe_expand_input_params.gather_index = gather_idx;
    moe_expand_input_params.cusum_token_count = cusum_token_count;
    moe_expand_input_params.start_expert_id = start_expert_id_;
    moe_expand_input_params.expert_size = expert_size;
    expand_hidden_states =
        xllm::kernel::moe_expand_input(moe_expand_input_params);
    if (input_scale.has_value()) {
      CHECK(use_a8_quant_);
      CHECK_EQ(hidden_states_2d.scalar_type(), torch::kChar);
      // The width-one expand kernel stages a contiguous source in SRAM.
      // Metadata scales have a row stride, so compact them before expansion.
      moe_expand_input_params.input =
          input_scale.value().contiguous().unsqueeze(1);
      hidden_states_scale =
          xllm::kernel::moe_expand_input(moe_expand_input_params).flatten();
    }
  }

  // collect the selected tensor
  selected_expert_info.reduce_weight = reduce_weight;
  selected_expert_info.combine_idx = combine_idx;
  selected_expert_info.token_count_slice = token_count_slice;
  selected_expert_info.cusum_token_count = cusum_token_count;
  if (use_a8_quant_) {
    selected_expert_info.input_scale = hidden_states_scale;
  }

  return expand_hidden_states;
}

torch::Tensor FusedMoEImpl::forward_gathered_experts(
    const torch::Tensor& hidden_states,
    const std::vector<int32_t>& tokens_per_rank,
    const std::optional<torch::Tensor>& input_ids) {
  ensure_weights_verified();
  CHECK(!enable_result_reduction_)
      << "CP AllGather owns the expert output reduction";
  CHECK_EQ(hidden_states.dim(), 2);
  CHECK_EQ(hidden_states.size(1), hidden_size_);
  CHECK(hidden_states.is_floating_point());
  ProcessGroup* ep_group =
      parallel_args_.ep_size() > 1 ? parallel_args_.moe_ep_group_ : tp_pg_;
  CHECK(ep_group != nullptr);
  CHECK_EQ(tokens_per_rank.size(), ep_group->world_size());
  const int64_t local_rows = hidden_states.size(0);
  CHECK_EQ(local_rows, tokens_per_rank[ep_group->rank()]);
  int64_t total_rows = 0;
  int32_t max_rows = 0;
  for (int32_t count : tokens_per_rank) {
    CHECK_GE(count, 0);
    total_rows += count;
    max_rows = std::max(max_rows, count);
  }
  CHECK_LE(total_rows, std::numeric_limits<int32_t>::max());
  if (use_a8_quant_) {
    CHECK(cp_input_quantization_ready_)
        << "INT8 CP AllGather input smooth must be validated during weight "
           "loading";
  }
  if (total_rows == 0) {
    return hidden_states.clone();
  }

  // Preserve other supported input dtypes on the unquantized transport path.
  const bool use_int8_gather =
      cp_int8_gather_ && hidden_states.scalar_type() == torch::kBFloat16;

  // Pack routing metadata into one collective. Reinterpret IDs to preserve
  // every INT32 bit; the collective performs no floating-point arithmetic.
  const int64_t metadata_width = 2 * topk_ + (use_int8_gather ? 1 : 0);
  torch::Tensor metadata =
      torch::empty({local_rows, metadata_width},
                   hidden_states.options().dtype(torch::kFloat32));
  torch::Tensor local_hidden = hidden_states;
  torch::Tensor gathered_input = hidden_states;
  if (local_rows > 0) {
    RouteInfo route = prep_route(local_hidden, input_ids);
    metadata.slice(1, 0, topk_).copy_(route.reduce_weight);
    view_as_dtype(metadata, torch::kInt32)
        .slice(1, topk_, 2 * topk_)
        .copy_(route.expert_id);
    if (use_int8_gather) {
      kernel::ScaledQuantizeParams quantize_params;
      quantize_params.x = local_hidden;
      if (input_smooth_.defined()) {
        quantize_params.smooth = input_smooth_.select(0, 0);
      }
      quantize_params.act_mode = "none";
      quantize_params.active_coef = 1.0;
      quantize_params.is_gated = false;
      quantize_params.quant_type = torch::kChar;
      quantize_params.output_scale = metadata.select(1, 2 * topk_);
      gathered_input = std::get<0>(kernel::scaled_quantize(quantize_params));
    }
  } else if (use_int8_gather) {
    gathered_input = torch::empty({0, hidden_size_},
                                  hidden_states.options().dtype(torch::kChar));
  }

  auto pending_hidden =
      parallel_state::launch_gather(gathered_input, ep_group, tokens_per_rank);
  auto pending_metadata =
      parallel_state::launch_gather(metadata, ep_group, tokens_per_rank);
  torch::Tensor shared_out;
  if (local_rows > 0) {
    shared_out = forward_shared(hidden_states);
  }
  torch::Tensor global_hidden =
      parallel_state::finish_gather(std::move(pending_hidden));
  torch::Tensor global_metadata =
      parallel_state::finish_gather(std::move(pending_metadata));
  RouteInfo global_route;
  global_route.reduce_weight = global_metadata.slice(1, 0, topk_).contiguous();
  global_route.expert_id = view_as_dtype(global_metadata, torch::kInt32)
                               .slice(1, topk_, 2 * topk_)
                               .contiguous();
  std::optional<torch::Tensor> input_scale = std::nullopt;
  if (use_int8_gather) {
    input_scale = global_metadata.select(1, 2 * topk_);
  }
  torch::Tensor routed_out = forward_routed_experts_base(
      global_hidden, global_route, hidden_states.scalar_type(), input_scale);

  // Equal shards are already rank-major and ready for ReduceScatter. Ragged
  // shards need only one padded allocation, with no concatenation temporaries.
  torch::Tensor rs_input = routed_out;
  if (total_rows != static_cast<int64_t>(max_rows) * ep_group->world_size()) {
    rs_input = torch::zeros(
        {static_cast<int64_t>(max_rows) * ep_group->world_size(), hidden_size_},
        routed_out.options());
    int64_t offset = 0;
    for (int32_t rank = 0; rank < ep_group->world_size(); ++rank) {
      const int32_t count = tokens_per_rank[rank];
      if (count > 0) {
        rs_input.narrow(0, static_cast<int64_t>(rank) * max_rows, count)
            .copy_(routed_out.narrow(0, offset, count));
      }
      offset += count;
    }
  }
  torch::Tensor output = parallel_state::reduce_scatter(rs_input, ep_group)
                             .narrow(0, 0, local_rows);
  if (shared_out.defined()) {
    output.add_(shared_out);
  }
  return output;
}

void FusedMoEImpl::final_comm_allreduce(torch::Tensor& final_hidden_states,
                                        const torch::Tensor& hidden_states,
                                        torch::Tensor& shared_expert_output) {
  // Communication Step 3: AllReduce for non-all2all communication
  // shared experts can be parallelized with the final communication step
  // during moe computation.
  auto current_stream = device_.current_stream();
  routed_stream_->wait_stream(*current_stream);
  {
    torch::StreamGuard stream_guard = routed_stream_->set_stream_guard();
    if (tp_pg_->world_size() > 1) {
      final_hidden_states = parallel_state::reduce(final_hidden_states, tp_pg_);
    }
    if (parallel_args_.ep_size() > 1) {
      final_hidden_states = parallel_state::reduce(
          final_hidden_states, parallel_args_.moe_ep_group_);
    }
  }

  if (n_shared_experts_ > 0) {
    shared_stream_->wait_stream(*current_stream);
    torch::StreamGuard stream_guard = shared_stream_->set_stream_guard();
    // for non all2all, we compute the shared experts parallelized with the
    // final communication step
    shared_expert_output = shared_experts_(hidden_states);
    shared_expert_output =
        shared_expert_output.reshape({-1, shared_expert_output.size(-1)});
  }

  // join for parallelization
  current_stream->wait_stream(*routed_stream_);
  if (n_shared_experts_ > 0) {
    current_stream->wait_stream(*shared_stream_);
    final_hidden_states += shared_expert_output;
  }
}

torch::Tensor FusedMoEImpl::forward_routed_experts_base(
    const torch::Tensor& hidden_states_2d,
    const RouteInfo& route,
    torch::ScalarType hidden_states_dtype,
    const std::optional<torch::Tensor>& input_scale) {
  int64_t group_gemm_max_dim = hidden_states_2d.size(0);
  int64_t expert_size = w13_.size(0);

  SelectedExpertInfo selected_expert_info;
  torch::Tensor expand_hidden_states = select_experts_base(hidden_states_2d,
                                                           route.reduce_weight,
                                                           route.expert_id,
                                                           selected_expert_info,
                                                           input_scale);

  torch::Tensor gemm2_out =
      compute_routed_experts(std::move(expand_hidden_states),
                             hidden_states_dtype,
                             group_gemm_max_dim,
                             expert_size,
                             selected_expert_info);

  // Step 7: combine the intermediate results and get the final hidden states
  torch::Tensor final_hidden_states;
  // ensure the lifespan of these parameters via brace
  {
    xllm::kernel::MoeCombineResultParams moe_combine_result_params;
    moe_combine_result_params.input = gemm2_out;
    moe_combine_result_params.reduce_weight =
        selected_expert_info.reduce_weight;
    moe_combine_result_params.gather_ids = selected_expert_info.combine_idx;
    moe_combine_result_params.cusum_token_count =
        selected_expert_info.cusum_token_count;
    moe_combine_result_params.start_expert_id = start_expert_id_;
    moe_combine_result_params.expert_size = expert_size;
    moe_combine_result_params.bias = std::nullopt;

    final_hidden_states =
        xllm::kernel::moe_combine_result(moe_combine_result_params);
  }

  return final_hidden_states;
}

torch::Tensor FusedMoEImpl::forward_experts_base(
    const torch::Tensor& hidden_states,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  torch::IntArrayRef hidden_states_shape = hidden_states.sizes();
  torch::ScalarType hidden_states_dtype = hidden_states.dtype().toScalarType();
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});

  RouteInfo route = get_route(hidden_states_2d,
                              /*enable_all2all_communication=*/false,
                              route_info,
                              input_ids);

  torch::Tensor final_hidden_states =
      forward_routed_experts_base(hidden_states_2d, route, hidden_states_dtype);

  // reshape the final hidden states to the original shape
  final_hidden_states = final_hidden_states.reshape(hidden_states_shape);

  if (!enable_result_reduction_) {
    return final_hidden_states;
  }

  torch::Tensor shared_expert_output;
  final_comm_allreduce(
      final_hidden_states, hidden_states, shared_expert_output);

  return final_hidden_states;
}

}  // namespace layer
}  // namespace xllm
