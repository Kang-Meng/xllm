/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "layers/mlu/sparse_moe_block.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <vector>

#include "framework/parallel_state/parallel_state.h"
#include "layers/common/dp_utils.h"
#include "util/tensor_helper.h"

namespace xllm {
namespace layer {
namespace {

torch::Tensor reshape_topk(const torch::Tensor& topk, int64_t hidden_rows) {
  const int64_t topk_size = topk.size(-1);
  return topk.reshape({hidden_rows, topk_size}).contiguous();
}

std::pair<int32_t, int32_t> split_range(int32_t size,
                                        int32_t parts,
                                        int32_t rank) {
  const int32_t base = size / parts;
  const int32_t remainder = size % parts;
  const int32_t count = base + (rank < remainder ? 1 : 0);
  const int32_t offset = rank * base + std::min(rank, remainder);
  return {offset, count};
}

// Restore the TP-replicated rows after either expert transport.
torch::Tensor gather_tp_shards(const torch::Tensor& output,
                               int32_t local_tokens,
                               ProcessGroup* tp_group) {
  if (local_tokens == 0) {
    return output;
  }
  const int32_t tp_size = tp_group->world_size();
  std::vector<int32_t> counts;
  counts.reserve(static_cast<size_t>(tp_size));
  for (int32_t rank = 0; rank < tp_size; ++rank) {
    counts.emplace_back(split_range(local_tokens, tp_size, rank).second);
  }
  return parallel_state::gather(output, tp_group, counts);
}

}  // namespace

SparseMoEBlockImpl::SparseMoEBlockImpl(
    const ModelArgs& model_args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    bool use_hash,
    const std::shared_ptr<Stream>& routed_comm_stream,
    const std::shared_ptr<Stream>& shared_compute_stream,
    const std::string& module_prefix)
    : parallel_args_(parallel_args),
      use_hash_(use_hash),
      topk_(model_args.num_experts_per_tok()) {
  const FusedMoEArgs moe_args{.is_gated = true,
                              .enable_result_reduction = false,
                              .use_hash = use_hash,
                              .module_prefix = module_prefix};
  moe_ = register_module("moe",
                         FusedMoE(model_args,
                                  moe_args,
                                  quant_args,
                                  parallel_args,
                                  options,
                                  routed_comm_stream,
                                  shared_compute_stream,
                                  FusedMoEImpl::InputLayout::PARTITIONABLE));
}

void SparseMoEBlockImpl::load_state_dict(const StateDict& state_dict) {
  moe_->load_state_dict(state_dict);
}

void SparseMoEBlockImpl::verify_loaded_weights() const {
  moe_->verify_loaded_weights();
}

FusedMoEImpl::RouteInfo SparseMoEBlockImpl::prep_route(
    torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& input_ids) {
  return moe_->prep_route(hidden_states, input_ids);
}

bool SparseMoEBlockImpl::use_decode_all2all(
    const ModelInputParams& input) const {
  if (!moe_->has_decode_all2all()) {
    return false;
  }
  const auto& flags = input.parallel.dp_is_decode;
  if (parallel_args_.dp_size() == 1) {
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
  if (flags.size() != static_cast<size_t>(parallel_args_.dp_size()) ||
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

bool SparseMoEBlockImpl::use_dp_shard(
    const ModelInputParams& input_params) const {
  if (use_hash_ || parallel_args_.dp_size() <= 1 ||
      parallel_args_.cp_size() != 1 || !moe_->has_shared()) {
    return false;
  }
  if (use_decode_all2all(input_params)) {
    return false;
  }
  ProcessGroup* ep_group = routed_pg();
  ProcessGroup* tp_group = parallel_args_.tp_group_;
  ProcessGroup* dp_group = parallel_args_.dp_local_process_group_;
  const int64_t world_size = parallel_args_.world_size();
  // Shard s = dp_rank * tp_size + tp_rank must equal the EP rank so that the
  // EP gather order and reduce-scatter order match the global row order.
  return ep_group != nullptr && tp_group != nullptr && dp_group != nullptr &&
         parallel_args_.ep_size() == world_size &&
         ep_group->world_size() == world_size &&
         ep_group->rank() == parallel_args_.rank() &&
         tp_group->world_size() * parallel_args_.dp_size() == world_size &&
         parallel_args_.rank() % tp_group->world_size() == tp_group->rank() &&
         dp_group->world_size() == parallel_args_.dp_size() &&
         dp_group->rank() == ep_group->rank() / tp_group->world_size();
}

torch::Tensor SparseMoEBlockImpl::forward_dp_shard(
    const torch::Tensor& hidden_rows,
    const ModelInputParams& input_params,
    const std::optional<torch::Tensor>& input_ids) {
  ProcessGroup* ep_group = routed_pg();
  ProcessGroup* tp_group = parallel_args_.tp_group_;
  const int64_t tp_size = tp_group->world_size();
  const int64_t hidden_size = hidden_rows.size(-1);
  const int64_t local_rows = hidden_rows.size(0);
  const std::vector<int32_t> row_tokens =
      get_row_dp_tokens(local_rows, input_params);
  int64_t shard_rows = 1;
  int64_t total_rows = 0;
  for (int32_t rows : row_tokens) {
    shard_rows = std::max(shard_rows, (rows + tp_size - 1) / tp_size);
    total_rows += rows;
  }
  if (total_rows == 0) {
    return hidden_rows;
  }
  const int64_t start = tp_group->rank() * shard_rows;
  const int64_t valid_rows =
      std::clamp(local_rows - start, int64_t{0}, shard_rows);

  // Pack this rank's unique shard as [hidden | weights | ids].
  CHECK_EQ(hidden_size % 2, 0);
  const int64_t hidden_words = hidden_size / 2;
  torch::Tensor packed =
      torch::empty({shard_rows, hidden_words + 2 * topk_},
                   hidden_rows.options().dtype(torch::kFloat32));
  torch::Tensor shard_hidden;
  if (valid_rows > 0) {
    shard_hidden = hidden_rows.narrow(/*dim=*/0, start, valid_rows);
    std::optional<torch::Tensor> shard_ids;
    if (input_ids.has_value()) {
      torch::Tensor row_ids = input_ids->reshape({-1});
      if (row_ids.numel() != local_rows) {
        const int32_t dp_rank = parallel_args_.dp_local_process_group_->rank();
        const int32_t local_tokens =
            input_params.parallel.dp_global_token_nums[dp_rank];
        CHECK_EQ(row_ids.numel(), local_tokens)
            << "input_ids must contain one ID per token or per hidden row";
        row_ids = row_ids.repeat_interleave(local_rows / local_tokens);
      }
      shard_ids = row_ids.narrow(/*dim=*/0, start, valid_rows);
    }
    torch::Tensor route_hidden = shard_hidden;
    FusedMoEImpl::RouteInfo local = prep_route(route_hidden, shard_ids);
    CHECK(local.reduce_weight.scalar_type() == torch::kFloat32)
        << "DP shard routing expects FP32 route weights";
    torch::Tensor valid_packed = packed.narrow(/*dim=*/0, 0, valid_rows);
    valid_packed.narrow(/*dim=*/1, 0, hidden_words)
        .copy_(view_as_dtype(shard_hidden.contiguous(), torch::kFloat32));
    valid_packed.narrow(/*dim=*/1, hidden_words, topk_)
        .copy_(local.reduce_weight);
    valid_packed.narrow(/*dim=*/1, hidden_words + topk_, topk_)
        .copy_(view_as_dtype(local.expert_id.to(torch::kInt32).contiguous(),
                             torch::kFloat32));
  }
  if (valid_rows < shard_rows) {
    packed.narrow(/*dim=*/0, valid_rows, shard_rows - valid_rows).zero_();
  }
  // One EP gather carries every token and its route.
  torch::Tensor gathered =
      ep_group->allgather_base_sync(packed).flatten(/*start_dim=*/0,
                                                    /*end_dim=*/1);
  const int64_t gathered_rows = gathered.size(0);
  const int64_t padded_dp_rows = tp_size * shard_rows;
  if (total_rows < gathered_rows) {
    // TP shards are contiguous within each DP rank, so its valid rows form
    // one prefix even when some of its TP shards are entirely padding.
    std::vector<torch::Tensor> prefixes;
    prefixes.reserve(row_tokens.size());
    int64_t offset = 0;
    for (int32_t rows : row_tokens) {
      prefixes.emplace_back(gathered.narrow(/*dim=*/0, offset, rows));
      offset += padded_dp_rows;
    }
    gathered = torch::cat(prefixes, /*dim=*/0);
  }
  torch::Tensor all_hidden =
      view_as_dtype(gathered.narrow(/*dim=*/1, 0, hidden_words).contiguous(),
                    hidden_rows.scalar_type());
  FusedMoEImpl::RouteInfo route;
  route.reduce_weight =
      gathered.narrow(/*dim=*/1, hidden_words, topk_).contiguous();
  route.expert_id = view_as_dtype(
      gathered.narrow(/*dim=*/1, hidden_words + topk_, topk_).contiguous(),
      torch::kInt32);

  torch::Tensor routed_out = moe_->forward_experts(
      all_hidden, /*enable_all2all_communication=*/false, route);
  if (total_rows < gathered_rows) {
    torch::Tensor padded_out =
        torch::zeros({gathered_rows, hidden_size}, routed_out.options());
    int64_t compact_offset = 0;
    int64_t padded_offset = 0;
    for (int32_t rows : row_tokens) {
      padded_out.narrow(/*dim=*/0, padded_offset, rows)
          .copy_(routed_out.narrow(/*dim=*/0, compact_offset, rows));
      compact_offset += rows;
      padded_offset += padded_dp_rows;
    }
    routed_out = std::move(padded_out);
  }
  if (valid_rows > 0) {
    // The shared expert runs once per token, on its owning shard, and enters
    // the reduction exactly once.
    torch::Tensor shared_out = moe_->forward_shared(shard_hidden);
    routed_out.narrow(/*dim=*/0, ep_group->rank() * shard_rows, valid_rows)
        .add_(shared_out);
  }
  torch::Tensor shard_out =
      parallel_state::reduce_scatter(routed_out, ep_group);
  if (tp_size > 1) {
    shard_out = tp_group->allgather_base_sync(shard_out).flatten(
        /*start_dim=*/0, /*end_dim=*/1);
  }
  return shard_out.narrow(/*dim=*/0, 0, local_rows);
}

torch::Tensor SparseMoEBlockImpl::forward(
    const torch::Tensor& hidden_states,
    const ModelInputParams& input_params,
    const std::optional<torch::Tensor>& input_ids) {
  const bool packed_hidden_supported =
      (hidden_states.scalar_type() == torch::kBFloat16 ||
       hidden_states.scalar_type() == torch::kFloat16) &&
      hidden_states.size(-1) % 2 == 0;
  if (packed_hidden_supported && use_dp_shard(input_params)) {
    torch::Tensor hidden_rows =
        hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
    return forward_dp_shard(hidden_rows, input_params, input_ids)
        .reshape(hidden_states.sizes());
  }
  torch::Tensor route_input = hidden_states;
  FusedMoEImpl::RouteInfo route = prep_route(route_input, input_ids);
  return forward_selected(
      hidden_states, route.reduce_weight, route.expert_id, input_params);
}

bool SparseMoEBlockImpl::need_gather() const {
  return need_selected_moe_dp_gather(parallel_args_);
}

ProcessGroup* SparseMoEBlockImpl::routed_pg() const {
  return parallel_args_.ep_size() > 1 ? parallel_args_.moe_ep_group_
                                      : parallel_args_.tp_group_;
}

FusedMoEImpl::RouteInfo SparseMoEBlockImpl::make_route(
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    int64_t hidden_rows) const {
  const int64_t topk = topk_weights.size(-1);
  CHECK_EQ(topk_ids.size(-1), topk)
      << "topk_ids last dim must match topk_weights last dim";

  FusedMoEImpl::RouteInfo route;
  route.reduce_weight = topk_weights.reshape({hidden_rows, topk});
  route.expert_id = topk_ids.reshape({hidden_rows, topk});
  if (route.expert_id.scalar_type() != torch::kInt) {
    route.expert_id = route.expert_id.to(torch::kInt);
  }
  return route;
}

std::vector<int32_t> SparseMoEBlockImpl::get_row_dp_tokens(
    int64_t hidden_rows,
    const ModelInputParams& input_params) const {
  const std::vector<int32_t>& token_nums =
      input_params.parallel.dp_global_token_nums;
  CHECK(!token_nums.empty()) << "dp_global_token_nums is empty";

  CHECK(parallel_args_.dp_local_process_group_ != nullptr)
      << "dp_local_process_group_ is not initialized";
  const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
  CHECK_GE(dp_rank, 0) << "invalid dp rank " << dp_rank;
  CHECK_LT(dp_rank, static_cast<int64_t>(token_nums.size()))
      << "dp rank " << dp_rank << " exceeds dp_global_token_nums size "
      << token_nums.size();
  const int32_t local_token_num = token_nums[dp_rank];
  CHECK_GT(local_token_num, 0)
      << "local dp token num must be positive for row-level conversion";
  CHECK_EQ(hidden_rows % local_token_num, 0)
      << "hidden rows " << hidden_rows
      << " must be divisible by local dp token num " << local_token_num;
  const int64_t row_factor = hidden_rows / local_token_num;

  std::vector<int32_t> row_token_nums;
  row_token_nums.reserve(token_nums.size());
  for (int32_t token_num : token_nums) {
    const int64_t row_token_num = static_cast<int64_t>(token_num) * row_factor;
    row_token_nums.emplace_back(static_cast<int32_t>(row_token_num));
  }
  return row_token_nums;
}

torch::Tensor SparseMoEBlockImpl::forward_selected(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const ModelInputParams& input_params) {
  std::vector<int64_t> hidden_shape = hidden_states.sizes().vec();
  torch::Tensor hidden_rows =
      hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
  const int64_t row_count = hidden_rows.size(0);
  torch::Tensor topk_weights_2d = reshape_topk(topk_weights, row_count);
  torch::Tensor topk_ids_2d = reshape_topk(topk_ids, row_count);

  if (use_decode_all2all(input_params)) {
    ProcessGroup* tp_group = parallel_args_.tp_group_;
    const int64_t tp_size = tp_group ? tp_group->world_size() : 1;
    PaddingInfo pad_info{row_count, row_count, false};
    int64_t valid_rows = row_count;
    if (tp_size > 1 || row_count == 0) {
      // Attention outputs are replicated within TP. Give DeepEP each row only
      // once, as in the DeepSeek V2 sparse MoE input preparation path.
      const int64_t padded_rows = std::max(
          tp_size, get_reduce_scatter_tokens(row_count, parallel_args_));
      auto padded_hidden = pad_tokens(hidden_rows, padded_rows);
      hidden_rows = padded_hidden.first;
      pad_info = padded_hidden.second;
      topk_weights_2d = pad_tokens(topk_weights_2d, padded_rows).first;
      topk_ids_2d = pad_tokens(topk_ids_2d, padded_rows).first;
      const int64_t shard_rows = padded_rows / tp_size;
      const int64_t offset = tp_size > 1 ? tp_group->rank() * shard_rows : 0;
      valid_rows = std::clamp(row_count - offset, int64_t{0}, shard_rows);
      hidden_rows = hidden_rows.narrow(/*dim=*/0, offset, shard_rows);
      topk_weights_2d = topk_weights_2d.narrow(/*dim=*/0, offset, shard_rows);
      topk_ids_2d = topk_ids_2d.narrow(/*dim=*/0, offset, shard_rows);
    }
    FusedMoEImpl::RouteInfo route =
        make_route(topk_weights_2d, topk_ids_2d, hidden_rows.size(0));
    fill_padding_route(route, valid_rows);
    torch::Tensor output = moe_->forward_experts(
        hidden_rows, /*enable_all2all_communication=*/true, route);
    if (tp_size > 1) {
      output = parallel_state::gather(output, tp_group, /*dim=*/0);
    }
    output = unpad_tokens(std::move(output), pad_info);
    return output.reshape(hidden_shape);
  }

  std::vector<int32_t> row_token_nums;
  if (need_gather()) {
    row_token_nums = get_row_dp_tokens(row_count, input_params);
  }

  SelectedMoeInputs moe_inputs = gather_selected_moe_inputs(hidden_rows,
                                                            topk_weights_2d,
                                                            topk_ids_2d,
                                                            row_token_nums,
                                                            parallel_args_);

  const int64_t gathered_rows = moe_inputs.hidden_states.size(0);
  FusedMoEImpl::RouteInfo route = make_route(moe_inputs.topk_weights,
                                             moe_inputs.topk_ids,
                                             /*hidden_rows=*/gathered_rows);
  torch::Tensor routed_out =
      moe_->forward_experts(moe_inputs.hidden_states,
                            /*enable_all2all_communication=*/false,
                            route);
  ProcessGroup* reduce_group = routed_pg();
  CHECK(reduce_group != nullptr) << "routed process group is not initialized";

  // CNCL owns the communication stream and its producer dependency. Defer the
  // consumer wait until shared computation is enqueued; the context retains the
  // routed tensor until communication rejoins the current stream. Single-rank
  // groups pass through without launching communication.
  auto reduction =
      parallel_state::launch_reduce(std::move(routed_out), reduce_group);
  torch::Tensor shared_out = moe_->forward_shared(moe_inputs.hidden_states);
  torch::Tensor output = parallel_state::finish_reduce(std::move(reduction));
  if (shared_out.defined()) {
    output.add_(shared_out);
  }
  if (moe_inputs.need_slice) {
    output = slice_selected_moe_output(
        std::move(output), row_token_nums, parallel_args_);
  }
  return output.reshape(hidden_shape);
}

torch::Tensor SparseMoEBlockImpl::forward_cp(
    const torch::Tensor& local_hidden_states,
    const std::optional<torch::Tensor>& local_input_ids,
    const std::vector<int32_t>& tokens_per_rank,
    ProcessGroup* cp_group) {
  ProcessGroup* ep_group = routed_pg();
  ProcessGroup* tp_group = parallel_args_.tp_group_;
  CHECK(ep_group != nullptr);
  CHECK(tp_group != nullptr);
  const int32_t tp_size = tp_group->world_size();
  const int32_t tp_rank = tp_group->rank();
  const int32_t ep_size = ep_group->world_size();
  CHECK_EQ(ep_size, cp_group->world_size() * tp_size)
      << "CP MoE requires ep_size == cp_group size * tp_group size "
         "with EP ranks ordered by CP rank, then TP rank.";

  const int32_t local_tokens =
      static_cast<int32_t>(local_hidden_states.size(0));
  const std::pair<int32_t, int32_t> local_range =
      split_range(local_tokens, tp_size, tp_rank);
  const int32_t local_offset = local_range.first;
  const int32_t local_unique_tokens = local_range.second;
  torch::Tensor unique_hidden = local_hidden_states.narrow(
      /*dim=*/0, local_offset, local_unique_tokens);

  std::vector<int32_t> unique_tokens_per_ep_rank;
  unique_tokens_per_ep_rank.reserve(static_cast<size_t>(ep_size));
  for (int32_t ep_rank = 0; ep_rank < ep_size; ++ep_rank) {
    const int32_t cp_rank = ep_rank / tp_size;
    const int32_t attention_tp_rank = ep_rank % tp_size;
    const int32_t cp_tokens = tokens_per_rank[static_cast<size_t>(cp_rank)];
    unique_tokens_per_ep_rank.emplace_back(
        split_range(cp_tokens, tp_size, attention_tp_rank).second);
  }

  const int32_t max_tokens = *std::max_element(
      unique_tokens_per_ep_rank.begin(), unique_tokens_per_ep_rank.end());
  if (max_tokens == 0) {
    return torch::empty_like(local_hidden_states);
  }
  int64_t rows_per_token = 1;
  for (int64_t dim = 1; dim + 1 < unique_hidden.dim(); ++dim) {
    rows_per_token *= unique_hidden.size(dim);
  }
  std::optional<torch::Tensor> unique_ids;
  if (local_input_ids.has_value()) {
    unique_ids = local_input_ids->narrow(0, local_offset, local_unique_tokens)
                     .reshape({-1});
    if (rows_per_token > 1 && unique_ids->numel() == local_unique_tokens) {
      unique_ids = unique_ids->repeat_interleave(rows_per_token);
    }
    CHECK_EQ(unique_ids->numel(), local_unique_tokens * rows_per_token);
  }
  const auto rows = unique_hidden.reshape({-1, unique_hidden.size(-1)});
  for (int32_t& count : unique_tokens_per_ep_rank) {
    const int64_t row_count = count * rows_per_token;
    CHECK_LE(row_count, std::numeric_limits<int32_t>::max());
    count = static_cast<int32_t>(row_count);
  }
  torch::Tensor output = moe_->forward_partitioned_experts(
      rows, unique_tokens_per_ep_rank, unique_ids);
  return gather_tp_shards(
      output.reshape(unique_hidden.sizes()), local_tokens, tp_group);
}

}  // namespace layer
}  // namespace xllm
