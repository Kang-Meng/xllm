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

#pragma once

#include <torch/torch.h>

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "core/layers/mlu/deepseek_v32/deepseek_v32_cp_context.h"
#include "core/layers/mlu/deepseek_v32/post_attn_layout.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/dp_utils.h"
#include "layers/mlu/fused_moe.h"
#include "platform/stream.h"

namespace xllm {
namespace layer {

class DeepseekV32SparseMoEBlockImpl : public torch::nn::Module {
 public:
  struct ExecCfg {
    bool enable_all2all = false;
    bool need_dp_gather = false;
  };

  struct PrepOut {
    torch::Tensor ffn_in;
    torch::Tensor skip_local;
    PaddingInfo pad_info;
    bool need_dp_gather = false;
    bool need_tp_pad = false;
  };

  struct CommFns {
    std::function<bool(ProcessGroup*)> can_keep_local;
    std::function<torch::Tensor(torch::Tensor, ProcessGroup*)> comm;
    std::function<torch::Tensor(torch::Tensor, ProcessGroup*)> reduce;
    std::function<parallel_state::ReduceAsyncCtx(torch::Tensor, ProcessGroup*)>
        launch_reduce;
    std::function<torch::Tensor(parallel_state::ReduceAsyncCtx)> finish_reduce;
  };

  struct ForwardResult {
    torch::Tensor output;
    bool keep_local_output = false;
  };

  DeepseekV32SparseMoEBlockImpl() = default;
  DeepseekV32SparseMoEBlockImpl(
      const ModelArgs& model_args,
      const QuantArgs& quant_args,
      const ParallelArgs& parallel_args,
      const torch::TensorOptions& options,
      const std::shared_ptr<Stream>& routed_comm_stream,
      const std::shared_ptr<Stream>& shared_compute_stream,
      const std::string& module_prefix = "");

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights() const;

  ExecCfg plan_exec(const ModelInputParams& input_params) const;
  // Compute execution policy without constructing MoE communication resources.
  static ExecCfg plan_exec(const ParallelArgs& parallel_args,
                           bool enable_deep_ep,
                           const ModelInputParams& input_params);
  PrepOut prep_in(torch::Tensor x,
                  const torch::Tensor& residual,
                  const ModelInputParams& input_params,
                  const ExecCfg& exec,
                  PostAttnLayout attn_layout) const;
  torch::Tensor gather_in(const PrepOut& prep,
                          const ModelInputParams& input_params) const;
  torch::Tensor merge_out(torch::Tensor x,
                          const PrepOut& prep,
                          const ModelInputParams& input_params) const;
  ForwardResult forward_prepared(const PrepOut& prep,
                                 const ModelInputParams& params,
                                 const CommFns& comm_fns);
  ForwardResult forward(
      torch::Tensor x,
      const CommFns& comm_fns,
      const std::optional<FusedMoEImpl::RouteInfo>& route = std::nullopt);
  ForwardResult forward_cp(torch::Tensor x,
                           const v32_cp::DeepseekV32CPContext& cp_ctx,
                           const CommFns& comm_fns,
                           const ModelInputParams& params);

 private:
  torch::Tensor valid_tp_rows(const PrepOut& prep) const;
  FusedMoEImpl::RouteInfo route_input(const PrepOut& prep,
                                      const ModelInputParams& input_params);
  torch::Tensor forward_quantized_dp(const PrepOut& prep,
                                     const ModelInputParams& params,
                                     const FusedMoEImpl::RouteInfo& route);
  torch::Tensor forward_decode(const PrepOut& prep);
  std::pair<torch::Tensor, PaddingInfo> shard_attn_out(
      torch::Tensor x,
      const torch::Tensor& residual,
      int64_t target_tokens,
      PostAttnLayout attn_layout) const;
  torch::Tensor slice_tp_tokens(torch::Tensor x) const;
  ProcessGroup* routed_pg() const;

  ParallelArgs parallel_args_;
  bool enable_deep_ep_ = false;
  FusedMoE moe_{nullptr};
};

TORCH_MODULE(DeepseekV32SparseMoEBlock);

}  // namespace layer
}  // namespace xllm
