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

#include "core/layers/mlu/deepseek_v32/deepseek_v32_sparse_moe_block.h"

#include <algorithm>
#include <utility>

#include "common/global_flags.h"
#include "core/framework/config/eplb_config.h"
#include "framework/parallel_state/parallel_state.h"
#include "platform/device.h"

namespace xllm {
namespace layer {

DeepseekV32SparseMoEBlockImpl::DeepseekV32SparseMoEBlockImpl(
    const ModelArgs& model_args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    const std::shared_ptr<Stream>& routed_comm_stream,
    const std::shared_ptr<Stream>& shared_compute_stream,
    const std::string& module_prefix)
    : parallel_args_(parallel_args) {
  enable_deep_ep_ =
      ::xllm::EPLBConfig::get_instance().expert_parallel_degree() == 2 &&
      parallel_args_.ep_size() > 1;
  const FusedMoEArgs moe_args{.is_gated = true,
                              .enable_result_reduction = false,
                              .module_prefix = module_prefix};
  moe_ = register_module("moe",
                         FusedMoE(model_args,
                                  moe_args,
                                  quant_args,
                                  parallel_args,
                                  options,
                                  routed_comm_stream,
                                  shared_compute_stream));
}

void DeepseekV32SparseMoEBlockImpl::load_state_dict(
    const StateDict& state_dict) {
  moe_->load_state_dict(state_dict);
}

void DeepseekV32SparseMoEBlockImpl::verify_loaded_weights() const {
  moe_->verify_loaded_weights();
}

DeepseekV32SparseMoEBlockImpl::ExecCfg DeepseekV32SparseMoEBlockImpl::plan_exec(
    const ModelInputParams& input_params) const {
  return plan_exec(parallel_args_, enable_deep_ep_, input_params);
}

DeepseekV32SparseMoEBlockImpl::ExecCfg DeepseekV32SparseMoEBlockImpl::plan_exec(
    const ParallelArgs& parallel_args,
    bool enable_deep_ep,
    const ModelInputParams& input_params) {
  ExecCfg cfg;
  cfg.enable_all2all =
      enable_deep_ep &&
      is_decode_all2all_batch(input_params, parallel_args.dp_size());
  cfg.need_dp_gather = need_dp_moe_gather(parallel_args, cfg.enable_all2all);
  return cfg;
}

DeepseekV32SparseMoEBlockImpl::PrepOut DeepseekV32SparseMoEBlockImpl::prep_in(
    torch::Tensor x,
    const torch::Tensor& residual,
    const ModelInputParams& input_params,
    const ExecCfg& exec,
    PostAttnLayout attn_layout) const {
  PrepOut prep;
  if (exec.enable_all2all) {
    auto shard =
        shard_attn_out(x,
                       residual,
                       get_reduce_scatter_tokens(x.size(0), parallel_args_),
                       attn_layout);
    prep.ffn_in = shard.first;
    prep.skip_local = prep.ffn_in;
    prep.pad_info = shard.second;
    prep.need_tp_pad = true;
    return prep;
  }

  CHECK(exec.need_dp_gather)
      << "prep_in only supports sparse MoE special paths";
  auto shard = shard_attn_out(
      x,
      residual,
      get_dp_gather_tokens(input_params.parallel.dp_global_token_nums,
                           parallel_args_),
      attn_layout);
  prep.ffn_in = shard.first;
  prep.pad_info = shard.second;
  prep.need_dp_gather = true;

  torch::Tensor local_tokens = prep.ffn_in;
  if (parallel_args_.tp_group_ && parallel_args_.tp_group_->world_size() > 1) {
    local_tokens =
        parallel_state::gather(local_tokens, parallel_args_.tp_group_, 0);
  }

  CHECK(parallel_args_.dp_local_process_group_ != nullptr)
      << "dp gather prep requires dp_local_process_group_";
  const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
  CHECK_GE(dp_rank, 0) << "invalid dp rank " << dp_rank;
  CHECK_LT(
      dp_rank,
      static_cast<int64_t>(input_params.parallel.dp_global_token_nums.size()))
      << "dp rank " << dp_rank << " exceeds dp_global_token_nums size "
      << input_params.parallel.dp_global_token_nums.size();
  const int64_t local_token_num =
      input_params.parallel.dp_global_token_nums[dp_rank];
  prep.skip_local = local_tokens.slice(0, 0, local_token_num);
  return prep;
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::gather_in(
    const PrepOut& prep,
    const ModelInputParams& input_params) const {
  if (!prep.need_dp_gather) {
    return prep.ffn_in;
  }

  return gather_global_tokens(
      prep.ffn_in, input_params.parallel.dp_global_token_nums, parallel_args_);
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::valid_tp_rows(
    const PrepOut& prep) const {
  // The local TP shard can end in padding when DP ranks have uneven batches.
  const int64_t width = prep.ffn_in.size(0);
  const int64_t offset = parallel_args_.tp_group_->rank() * width;
  const int64_t valid =
      std::clamp(prep.skip_local.size(0) - offset, int64_t{0}, width);
  return prep.ffn_in.narrow(/*dim=*/0, /*start=*/0, valid);
}

FusedMoEImpl::RouteInfo DeepseekV32SparseMoEBlockImpl::route_input(
    const PrepOut& prep,
    const ModelInputParams& input_params) {
  if (!prep.need_dp_gather) {
    return moe_->route_replicated(prep.ffn_in);
  }
  const auto route =
      moe_->route_within_group(valid_tp_rows(prep), /*replicas=*/nullptr);
  torch::Tensor packed =
      pad_tokens(FusedMoEImpl::pack_route(route), prep.ffn_in.size(0)).first;
  return FusedMoEImpl::unpack_route(gather_global_tokens(
      packed, input_params.parallel.dp_global_token_nums, parallel_args_));
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::merge_out(
    torch::Tensor x,
    const PrepOut& prep,
    const ModelInputParams& input_params) const {
  if (prep.need_dp_gather) {
    x = get_dp_local_slice(x, input_params, parallel_args_);
    return x + prep.skip_local;
  }

  if (prep.need_tp_pad && parallel_args_.tp_group_ &&
      parallel_args_.tp_group_->world_size() > 1) {
    // Both tensors use the same token shard, so add before communicating.
    x = x + prep.skip_local;
    x = parallel_state::gather(x, parallel_args_.tp_group_, 0);
    return unpad_tokens(x, prep.pad_info);
  }

  return x + prep.skip_local;
}

std::pair<torch::Tensor, PaddingInfo>
DeepseekV32SparseMoEBlockImpl::shard_attn_out(
    torch::Tensor x,
    const torch::Tensor& residual,
    int64_t target_tokens,
    PostAttnLayout attn_layout) const {
  if (attn_layout == PostAttnLayout::TP_SHARD) {
    return reduce_scatter_attn_input(
        x, residual, target_tokens, parallel_args_);
  }

  CHECK(attn_layout == PostAttnLayout::REPLICATED)
      << "unexpected post-attention layout for sparse MoE shard path: "
      << static_cast<int>(attn_layout);
  x = x + residual;
  auto pad = pad_tokens(x, target_tokens);
  return {slice_tp_tokens(pad.first), pad.second};
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::slice_tp_tokens(
    torch::Tensor x) const {
  if (!parallel_args_.tp_group_ ||
      parallel_args_.tp_group_->world_size() <= 1) {
    return x;
  }

  int64_t tp_size = parallel_args_.tp_group_->world_size();
  CHECK_EQ(x.size(0) % tp_size, 0)
      << "token_num " << x.size(0) << " must be divisible by tp_size "
      << tp_size;
  int64_t shard_tokens = x.size(0) / tp_size;
  int64_t start = parallel_args_.tp_group_->rank() * shard_tokens;
  return x.slice(0, start, start + shard_tokens);
}

ProcessGroup* DeepseekV32SparseMoEBlockImpl::routed_pg() const {
  return parallel_args_.ep_size() > 1 ? parallel_args_.moe_ep_group_
                                      : parallel_args_.tp_group_;
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::forward_decode(
    const PrepOut& prep) {
  // Attention already scattered TP rows. Only orthogonal CP lanes can
  // still have copies; merge_out restores TP order after the residual add.
  ProcessGroup* replicas =
      parallel_args_.cp_size() > 1 &&
              parallel_args_.cp_group_ != parallel_args_.tp_group_
          ? parallel_args_.cp_group_
          : nullptr;
  return moe_->dispatch_and_gather(prep.ffn_in, replicas);
}

torch::Tensor DeepseekV32SparseMoEBlockImpl::forward_quantized_dp(
    const PrepOut& prep,
    const ModelInputParams& params,
    const FusedMoEImpl::RouteInfo& route) {
  const auto& rows = prep.ffn_in;
  auto packed =
      pad_tokens(moe_->pack_quantized_input(valid_tp_rows(prep)), rows.size(0))
          .first;
  auto global = gather_global_tokens(
      packed, params.parallel.dp_global_token_nums, parallel_args_);
  auto partial = moe_->forward_packed_input(global, route, rows.scalar_type());
  auto reduction =
      parallel_state::launch_reduce(std::move(partial), routed_pg());
  auto shared = moe_->forward_shared(rows);
  if (shared.defined()) {
    shared = parallel_state::gather(shared, parallel_args_.tp_group_, 0)
                 .narrow(0, 0, prep.skip_local.size(0));
  }
  auto local =
      get_dp_local_slice(parallel_state::finish_reduce(std::move(reduction)),
                         params,
                         parallel_args_);
  return shared.defined() ? local + shared : local;
}

DeepseekV32SparseMoEBlockImpl::ForwardResult
DeepseekV32SparseMoEBlockImpl::forward_prepared(const PrepOut& prep,
                                                const ModelInputParams& params,
                                                const CommFns& comm_fns) {
  if (prep.need_tp_pad) {
    return {forward_decode(prep), false};
  }
  auto route = route_input(prep, params);
  if (prep.need_dp_gather && moe_->has_shared_input_smooth()) {
    return {forward_quantized_dp(prep, params, route), true};
  }
  return forward(gather_in(prep, params), comm_fns, route);
}

DeepseekV32SparseMoEBlockImpl::ForwardResult
DeepseekV32SparseMoEBlockImpl::forward(
    torch::Tensor x,
    const CommFns& comm_fns,
    const std::optional<FusedMoEImpl::RouteInfo>& route) {
  ProcessGroup* routed_group = routed_pg();
  ProcessGroup* shared_group = moe_->shared_pg();
  const bool keep_local_output = comm_fns.can_keep_local(routed_group);

  const auto forward_routed = [this, &x, &route] {
    if (moe_->has_shared_input_smooth() && route.has_value()) {
      return moe_->forward_quantized_rows(x, *route);
    }
    return moe_->forward_experts(
        x, /*enable_all2all_communication=*/false, route);
  };
  const bool can_overlap_reduce = !keep_local_output && moe_->has_shared() &&
                                  static_cast<bool>(comm_fns.launch_reduce) &&
                                  static_cast<bool>(comm_fns.finish_reduce);
  if (can_overlap_reduce) {
    Stream* comm_stream = moe_->routed_stream();
    CHECK(comm_stream != nullptr) << "forward overlap requires routed stream";

    Device device(x.device());
    auto current_stream = device.current_stream();
    torch::Tensor routed_out = forward_routed();

    parallel_state::ReduceAsyncCtx reduce_handle;
    comm_stream->wait_stream(*current_stream);
    {
      torch::StreamGuard stream_guard = comm_stream->set_stream_guard();
      reduce_handle =
          comm_fns.launch_reduce(std::move(routed_out), routed_group);
    }

    torch::Tensor shared_out = moe_->forward_shared(x);
    current_stream->wait_stream(*comm_stream);
    x = comm_fns.finish_reduce(std::move(reduce_handle));
    if (shared_out.defined()) {
      x = x + shared_out;
    }
    return ForwardResult{
        .output = std::move(x),
        .keep_local_output = false,
    };
  }

  torch::Tensor shared_out = moe_->forward_shared(x);
  if (shared_out.defined() && keep_local_output) {
    // we assume that share experts use full weights for deepseek models
    // and relies on single rank process group, so there is no need to do all
    // reduce here.
    shared_out = comm_fns.comm(shared_out, shared_group);
  }

  x = forward_routed();
  x = keep_local_output ? comm_fns.comm(x, routed_group)
                        : comm_fns.reduce(x, routed_group);
  if (shared_out.defined()) {
    x = x + shared_out;
  }
  return ForwardResult{
      .output = std::move(x),
      .keep_local_output = keep_local_output,
  };
}

DeepseekV32SparseMoEBlockImpl::ForwardResult
DeepseekV32SparseMoEBlockImpl::forward_cp(
    torch::Tensor x,
    const v32_cp::DeepseekV32CPContext& cp_ctx,
    const CommFns& comm_fns,
    const ModelInputParams& params) {
  const auto exec = plan_exec(params);
  auto* tp = cp_ctx.process_group == parallel_args_.tp_group_
                 ? nullptr
                 : parallel_args_.tp_group_;
  if (exec.enable_all2all) {
    return {moe_->dispatch_and_gather(x, tp), true};
  }
  const auto local_route = moe_->route_within_group(x, tp);
  const auto route = FusedMoEImpl::unpack_route(v32_cp::all_gather_across_ranks(
      FusedMoEImpl::pack_route(local_route), cp_ctx));
  if (moe_->has_shared_input_smooth()) {
    auto packed = moe_->pack_quantized_input(x, tp);
    auto pending = v32_cp::launch_all_gather_across_ranks(packed, cp_ctx);
    auto shared = moe_->forward_shared(x);
    auto gathered = v32_cp::finish_all_gather_across_ranks(std::move(pending));
    auto routed = moe_->forward_packed_input(gathered, route, x.scalar_type());
    auto* group = routed_pg();
    auto local = comm_fns.can_keep_local(group)
                     ? comm_fns.comm(routed, group)
                     : v32_cp::slice_local_packed(
                           comm_fns.reduce(routed, group), cp_ctx);
    return {shared.defined() ? local + shared : local, true};
  }
  ProcessGroup* routed_group = routed_pg();
  const bool keep_local_output = comm_fns.can_keep_local(routed_group);
  if (!keep_local_output || !moe_->has_shared()) {
    auto gathered = v32_cp::finish_all_gather_across_ranks(
        v32_cp::launch_all_gather_across_ranks(x, cp_ctx));
    return forward(std::move(gathered), comm_fns, route);
  }

  Stream* comm_stream = moe_->shared_stream();
  CHECK(comm_stream != nullptr) << "forward_cp requires shared stream";

  Device device(x.device());
  auto current_stream = device.current_stream();
  comm_stream->wait_stream(*current_stream);

  v32_cp::PaddedGatherHandle gather_handle;
  {
    torch::StreamGuard stream_guard = comm_stream->set_stream_guard();
    gather_handle = v32_cp::launch_all_gather_across_ranks(x, cp_ctx);
  }

  torch::Tensor shared_out = moe_->forward_shared(x);

  current_stream->wait_stream(*comm_stream);
  auto gathered =
      v32_cp::finish_all_gather_across_ranks(std::move(gather_handle));
  torch::Tensor routed_out =
      moe_->forward_experts(std::move(gathered),
                            /*enable_all2all_communication=*/false,
                            route);
  routed_out = comm_fns.comm(std::move(routed_out), routed_group);
  return ForwardResult{
      .output = routed_out + shared_out,
      .keep_local_output = true,
  };
}

}  // namespace layer
}  // namespace xllm
