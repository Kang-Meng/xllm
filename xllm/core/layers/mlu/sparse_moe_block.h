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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/mlu/fused_moe.h"

namespace xllm {
namespace layer {

class SparseMoEBlockImpl final : public torch::nn::Module {
 public:
  SparseMoEBlockImpl() = default;
  SparseMoEBlockImpl(const ModelArgs& model_args,
                     const QuantArgs& quant_args,
                     const ParallelArgs& parallel_args,
                     const torch::TensorOptions& options,
                     bool use_hash,
                     const std::shared_ptr<Stream>& routed_comm_stream,
                     const std::shared_ptr<Stream>& shared_compute_stream,
                     const std::string& module_prefix = "");

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights() const;

  // Ordinary inputs contain the full token set replicated within TP.
  FusedMoEImpl::RouteInfo prep_route(
      torch::Tensor& hidden_states,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  // Select eligible local routing and DP sharding before computing the gate.
  torch::Tensor forward(
      const torch::Tensor& hidden_states,
      const ModelInputParams& input_params,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);
  // Inputs contain the full token set replicated within TP. Internal DP/TP/EP
  // communication preserves the input shape and row order. Routing weights
  // must be FP32; expert IDs may be INT32 or INT64.
  torch::Tensor forward_selected(const torch::Tensor& hidden_states,
                                 const torch::Tensor& topk_weights,
                                 const torch::Tensor& topk_ids,
                                 const ModelInputParams& input_params);
  // Inputs contain this CP rank's tokens, replicated within TP. EP ranks are
  // ordered by CP rank, then TP rank. Padding, sharding and communication are
  // internal; the output preserves the caller's local shape and row order.
  torch::Tensor forward_cp(const torch::Tensor& local_hidden_states,
                           const std::optional<torch::Tensor>& local_input_ids,
                           const std::vector<int32_t>& tokens_per_rank,
                           ProcessGroup* cp_group);

 private:
  bool use_decode_all2all(const ModelInputParams& input) const;
  // DP>1 sequence-parallel EP: each rank routes a unique token shard, one EP
  // AllGather carries tokens and routes, ReduceScatter returns the shard and a
  // TP AllGather restores the DP-local rows.
  bool use_dp_shard(const ModelInputParams& input_params) const;
  torch::Tensor forward_dp_shard(const torch::Tensor& hidden_rows,
                                 const ModelInputParams& input_params,
                                 const std::optional<torch::Tensor>& input_ids);
  bool need_gather() const;
  ProcessGroup* routed_pg() const;
  FusedMoEImpl::RouteInfo make_route(const torch::Tensor& topk_weights,
                                     const torch::Tensor& topk_ids,
                                     int64_t hidden_rows) const;
  std::vector<int32_t> get_row_dp_tokens(
      int64_t hidden_rows,
      const ModelInputParams& input_params) const;

  ParallelArgs parallel_args_;
  bool use_hash_ = false;
  int64_t topk_ = 0;
  FusedMoE moe_{nullptr};
};

TORCH_MODULE(SparseMoEBlock);

}  // namespace layer
}  // namespace xllm
