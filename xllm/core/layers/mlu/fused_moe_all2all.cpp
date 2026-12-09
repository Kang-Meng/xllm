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

// FusedMoE All2All path implementation (DeepEP communication mode)
// This file contains the All2All path methods extracted from fused_moe.cpp

#include <glog/logging.h>

#include <algorithm>
#include <vector>

#include "kernels/ops_api.h"
#include "layers/mlu/fused_moe.h"
#include "util/tensor_helper.h"

namespace xllm {
namespace layer {

FusedMoEImpl::All2AllChannel FusedMoEImpl::make_all2all_channel(
    int64_t token_capacity) const {
  CHECK_GT(token_capacity, 0);
  CHECK_GT(topk_, 0);
  CHECK_LE(topk_, num_total_experts_);
  const int64_t combine_bytes =
      hidden_size_ * get_dtype_size(options_.dtype().toScalarType());
  const int64_t dispatch_bytes =
      use_a8_quant_ ? hidden_size_ + get_dtype_size(torch::kFloat32)
                    : combine_bytes;
  All2AllChannel channel;
  channel.deep_ep = DeepEPManager::get_instance(dispatch_bytes,
                                                combine_bytes,
                                                token_capacity * topk_,
                                                num_total_experts_,
                                                parallel_args_,
                                                options_);
  channel.buffer = channel.deep_ep->get_buffer();
  channel.params = channel.deep_ep->get_params();
  const int64_t rows = channel.params.max_num_tokens_recv;
  const int64_t token_bytes =
      hidden_size_ * get_dtype_size(use_a8_quant_
                                        ? torch::kInt8
                                        : options_.dtype().toScalarType());
  const int64_t head_bytes = rows * token_bytes;
  channel.recv_head =
      channel.buffer.combine_send_token_tensor.narrow(0, 0, head_bytes)
          .view({rows, token_bytes});
  if (use_a8_quant_) {
    channel.recv_tail =
        channel.buffer.combine_send_token_tensor
            .narrow(0, head_bytes, rows * get_dtype_size(torch::kFloat32))
            .view({rows, -1});
  }
  return channel;
}

void FusedMoEImpl::select_experts_all2all(
    const torch::Tensor& hidden_states_2d,
    const torch::Tensor& reduce_weight,
    const torch::Tensor& expert_id,
    SelectedExpertInfo& selected_expert_info,
    All2AllChannel& channel) {
  // Step 1: generate expert ids (gate / routing already done by MoEGate)
  torch::Tensor gather_idx;
  torch::Tensor combine_idx;
  torch::Tensor token_count;
  {
    xllm::kernel::MoeGenIdxParams moe_gen_idx_params;
    moe_gen_idx_params.expert_id = expert_id;
    moe_gen_idx_params.expert_num = num_total_experts_;
    std::vector<torch::Tensor> output_vec =
        xllm::kernel::moe_gen_idx(moe_gen_idx_params);
    gather_idx = output_vec[0];
    combine_idx = output_vec[1];
    token_count = output_vec[2];
    // All2All path does not need cusum_token_count
    selected_expert_info.cusum_token_count = std::nullopt;
  }

  // Step 2: expand and quantize input if needed
  torch::Tensor hidden_states_scale;

  // All2All path: use full token count (no slicing)
  selected_expert_info.token_count_slice = token_count;

  int64_t num_token_expand = hidden_states_2d.size(0) * topk_;
  CHECK_LE(num_token_expand, channel.params.max_num_tokens_per_rank);
  int64_t dispatch_bytes =
      num_token_expand * channel.params.dispatch_token_size;
  torch::Tensor dispatch_send_token_tensor =
      channel.buffer.dispatch_send_token_tensor.slice(0, 0, dispatch_bytes)
          .view({num_token_expand, channel.params.dispatch_token_size});

  if (shared_input_smooth_) {
    // Expand complete (INT8 row, scale) records directly into the DeepEP
    // buffer.
    kernel::MoeExpandInputParams expand;
    expand.input = pack_quantized_input(hidden_states_2d);
    expand.gather_index = gather_idx;
    expand.start_expert_id = 0;
    expand.expert_size = num_total_experts_;
    expand.output = view_as_dtype(dispatch_send_token_tensor, torch::kInt8);
    kernel::moe_expand_input(expand);
  } else if (use_a8_quant_) {
    xllm::kernel::ScaledQuantizeParams scaled_quantize_params;
    scaled_quantize_params.x = hidden_states_2d;
    // use dispatch_send_token_tensor buffer for input to reduce memory
    // footprint
    scaled_quantize_params.smooth = input_smooth_;
    scaled_quantize_params.output =
        dispatch_send_token_tensor.slice(1, 0, hidden_size_);
    scaled_quantize_params.token_count = selected_expert_info.token_count_slice;
    scaled_quantize_params.gather_index = gather_idx;
    scaled_quantize_params.act_mode = "none";
    scaled_quantize_params.active_coef = 1.0;
    scaled_quantize_params.is_gated = false;
    scaled_quantize_params.quant_type = torch::kChar;
    const bool direct_dispatch_scale = hidden_size_ % sizeof(float) == 0;
    if (direct_dispatch_scale) {
      // Write into the packed row tail instead of launching a scale copy.
      CHECK_EQ(channel.params.dispatch_token_size,
               hidden_size_ + static_cast<int64_t>(sizeof(float)));
      scaled_quantize_params.output_scale =
          view_as_dtype(dispatch_send_token_tensor, torch::kFloat32)
              .select(/*dim=*/1, hidden_size_ / sizeof(float));
    }
    std::tie(std::ignore, hidden_states_scale) =
        xllm::kernel::scaled_quantize(scaled_quantize_params);
    if (!direct_dispatch_scale) {
      // An unaligned row tail cannot be viewed as FP32.
      torch::Tensor dispatch_scale_slice =
          dispatch_send_token_tensor.slice(1, hidden_size_);
      torch::Tensor hidden_states_scale_bytes =
          view_as_dtype(hidden_states_scale, torch::kInt8)
              .view_as(dispatch_scale_slice);
      dispatch_scale_slice.copy_(hidden_states_scale_bytes);
    }
  } else {
    xllm::kernel::MoeExpandInputParams moe_expand_input_params;
    moe_expand_input_params.input = hidden_states_2d;
    moe_expand_input_params.gather_index = gather_idx;
    moe_expand_input_params.cusum_token_count = std::nullopt;
    moe_expand_input_params.start_expert_id = 0;
    moe_expand_input_params.expert_size = num_total_experts_;
    // Expand directly into the communication buffer to avoid a temporary
    // tensor and a second device copy.
    moe_expand_input_params.output = view_as_dtype(
        dispatch_send_token_tensor, hidden_states_2d.scalar_type());
    xllm::kernel::moe_expand_input(moe_expand_input_params);
  }

  // collect the selected tensor
  selected_expert_info.reduce_weight = reduce_weight;
  selected_expert_info.combine_idx = combine_idx;
}

FusedMoEImpl::CombineResult FusedMoEImpl::combine_step(
    const torch::Tensor& gemm2_out,
    const torch::Tensor& gather_by_rank_index,
    const torch::Tensor& token_sum,
    const torch::Tensor& shared_gate_up,
    const torch::Tensor& hidden_states,
    int64_t num_token_expand,
    All2AllChannel& channel) {
  // Delegate pack, layout generation and combine to DeepEP
  torch::Tensor combine_send_layout =
      channel.deep_ep->combine_step_pack(gemm2_out,
                                         gather_by_rank_index,
                                         token_sum,
                                         hidden_size_,
                                         hidden_states.scalar_type());

  // create a wait event for the current stream to finish computation
  auto current_stream = device_.current_stream();
  routed_stream_->wait_stream(*current_stream);

  // pure communication kernel: combine
  torch::Tensor output;
  {
    torch::StreamGuard stream_guard = routed_stream_->set_stream_guard();
    output = channel.deep_ep->combine_step_comm(combine_send_layout,
                                                num_token_expand,
                                                hidden_size_,
                                                hidden_states.scalar_type());
  }

  // pure computation kernel: shared experts
  torch::Tensor shared_expert_output;
  if (n_shared_experts_ > 0) {
    shared_stream_->wait_stream(*current_stream);
    torch::StreamGuard stream_guard = shared_stream_->set_stream_guard();
    shared_expert_output = weight_shared_output(
        hidden_states, shared_experts_->forward_down(shared_gate_up));
  }

  // join for parallelization
  current_stream->wait_stream(*routed_stream_);
  if (n_shared_experts_ > 0) {
    current_stream->wait_stream(*shared_stream_);
    shared_expert_output.record_stream(current_stream->get_stream()->unwrap());
  }

  return CombineResult{output, shared_expert_output};
}

torch::Tensor FusedMoEImpl::forward_experts_all2all(
    const torch::Tensor& hidden_states,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids,
    All2AllChannel& channel) {
  torch::Tensor shared_expert_output;
  torch::IntArrayRef hidden_states_shape = hidden_states.sizes();
  torch::ScalarType hidden_states_dtype = hidden_states.dtype().toScalarType();
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});

  RouteInfo route = get_route(hidden_states_2d,
                              /*enable_all2all_communication=*/true,
                              route_info,
                              input_ids);

  int64_t group_gemm_max_dim = channel.params.max_num_tokens_recv / topk_;
  int64_t expert_size = w13_.size(0);

  SelectedExpertInfo selected_expert_info;
  select_experts_all2all(hidden_states_2d,
                         route.reduce_weight,
                         route.expert_id,
                         selected_expert_info,
                         channel);

  torch::Tensor shared_gate_up;
  if (n_shared_experts_ > 0) {
    shared_stream_->wait_stream(*device_.current_stream());
    torch::StreamGuard stream_guard = shared_stream_->set_stream_guard();
    shared_gate_up = shared_experts_->forward_gate_up(hidden_states);
  }

  // Communication Step 1: Dispatch
  int64_t dispatch_token_num = hidden_states_2d.size(0) * topk_;

  // 1. Dispatch Step: Generate layout and send data
  channel.deep_ep->dispatch_step(dispatch_token_num,
                                 selected_expert_info.token_count_slice);

  // 2. Process Result: Generate indices and unpack to computation buffer
  // use the buffer during initialization for the output
  torch::Tensor expand_hidden_states = channel.recv_head;
  std::optional<torch::Tensor> output_tail = std::nullopt;
  if (use_a8_quant_) {
    output_tail = channel.recv_tail;
    // update selected_expert_info with the tail (input scale)
    selected_expert_info.input_scale = output_tail;
  }

  DeepEPMetaResult deep_ep_meta = channel.deep_ep->process_dispatch_result(
      num_experts_per_rank_, expand_hidden_states, output_tail);

  // Extract metadata for subsequent steps
  torch::Tensor gather_by_rank_index = deep_ep_meta.gather_rank_index;
  selected_expert_info.token_count_slice = deep_ep_meta.token_count_slice;
  torch::Tensor token_sum = deep_ep_meta.token_sum;

  torch::Tensor gemm2_out =
      compute_routed_experts(std::move(expand_hidden_states),
                             hidden_states_dtype,
                             group_gemm_max_dim,
                             expert_size,
                             selected_expert_info);

  // Communication Step 2: Combine
  int64_t num_token_expand = hidden_states_2d.size(0) * topk_;
  CombineResult combine_result = combine_step(gemm2_out,
                                              gather_by_rank_index,
                                              token_sum,
                                              shared_gate_up,
                                              hidden_states,
                                              num_token_expand,
                                              channel);
  gemm2_out = combine_result.output;
  shared_expert_output = combine_result.shared_expert_output;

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
    // if all2all communication is enabled and shared output is provided,
    // we will fused the add up to combine result
    if (n_shared_experts_ > 0) {
      moe_combine_result_params.residual =
          shared_expert_output.reshape({-1, shared_expert_output.size(-1)});
    }

    final_hidden_states =
        xllm::kernel::moe_combine_result(moe_combine_result_params);
  }

  // reshape the final hidden states to the original shape
  final_hidden_states = final_hidden_states.reshape(hidden_states_shape);

  return final_hidden_states;
}

void fill_padding_route(FusedMoEImpl::RouteInfo& route, int64_t valid_rows) {
  CHECK_EQ(route.expert_id.dim(), 2);
  CHECK_EQ(route.reduce_weight.sizes(), route.expert_id.sizes());
  CHECK_GE(valid_rows, 0);
  CHECK_LE(valid_rows, route.expert_id.size(0));
  const int64_t padding_rows = route.expert_id.size(0) - valid_rows;
  if (padding_rows == 0) {
    return;
  }
  route.reduce_weight.narrow(/*dim=*/0, valid_rows, padding_rows).zero_();
  route.expert_id.narrow(/*dim=*/0, valid_rows, padding_rows)
      .copy_(torch::arange(route.expert_id.size(1), route.expert_id.options()));
}

torch::Tensor FusedMoEImpl::forward_partitioned_experts(
    const torch::Tensor& hidden_states,
    const std::vector<int32_t>& rows_per_rank,
    const std::optional<torch::Tensor>& input_ids) {
  if (prefill_channel_.deep_ep.is_empty()) {
    return forward_gathered_experts(hidden_states, rows_per_rank, input_ids);
  }
  CHECK_EQ(rows_per_rank.size(), parallel_args_.ep_size());
  CHECK_EQ(rows_per_rank.at(parallel_args_.moe_ep_group_->rank()),
           hidden_states.size(0));
  return forward_prefill_all2all(
      hidden_states,
      *std::max_element(rows_per_rank.begin(), rows_per_rank.end()),
      input_ids);
}

torch::Tensor FusedMoEImpl::forward_prefill_all2all(
    const torch::Tensor& hidden_states,
    int64_t max_tokens_per_rank,
    const std::optional<torch::Tensor>& input_ids) {
  CHECK_EQ(hidden_states.dim(), 2);
  CHECK_EQ(hidden_states.size(1), hidden_size_);
  const int64_t local_tokens = hidden_states.size(0);
  CHECK_GE(max_tokens_per_rank, local_tokens);
  if (input_ids.has_value()) {
    CHECK_EQ(input_ids->numel(), local_tokens);
  }
  ensure_weights_verified();
  if (max_tokens_per_rank == 0) {
    return torch::empty_like(hidden_states);
  }
  const int64_t capacity =
      prefill_channel_.params.max_num_tokens_per_rank / topk_;
  CHECK_GT(capacity, 0);
  const int64_t rounds = (max_tokens_per_rank - 1) / capacity + 1;
  const int64_t round_rows = (std::max(local_tokens, rounds) - 1) / rounds + 1;
  const int64_t padded_rows = round_rows * rounds;
  torch::Tensor rows = hidden_states;
  RouteInfo route;
  if (local_tokens > 0) {
    route = prep_route(rows, input_ids);
    route.expert_id = route.expert_id.to(torch::kInt32);
  }
  const int64_t pad = padded_rows - local_tokens;
  if (pad > 0) {
    rows =
        torch::cat({rows, torch::zeros({pad, hidden_size_}, rows.options())});
    RouteInfo padding{
        torch::empty({pad, topk_}, rows.options().dtype(torch::kFloat32)),
        torch::empty({pad, topk_}, rows.options().dtype(torch::kInt32))};
    fill_padding_route(padding, /*valid_rows=*/0);
    route.reduce_weight =
        local_tokens > 0
            ? torch::cat({route.reduce_weight, padding.reduce_weight})
            : padding.reduce_weight;
    route.expert_id = local_tokens > 0
                          ? torch::cat({route.expert_id, padding.expert_id})
                          : padding.expert_id;
  }
  std::vector<torch::Tensor> outputs;
  outputs.reserve(static_cast<size_t>(rounds));
  for (int64_t round = 0; round < rounds; ++round) {
    const int64_t start = round * round_rows;
    const RouteInfo round_route{
        route.reduce_weight.narrow(0, start, round_rows),
        route.expert_id.narrow(0, start, round_rows)};
    outputs.emplace_back(
        forward_experts_all2all(rows.narrow(0, start, round_rows),
                                round_route,
                                /*input_ids=*/std::nullopt,
                                prefill_channel_));
  }
  torch::Tensor output =
      outputs.size() == 1 ? outputs.front() : torch::cat(outputs);
  return output.narrow(0, 0, local_tokens);
}

}  // namespace layer
}  // namespace xllm
