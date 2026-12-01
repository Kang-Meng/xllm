/* Copyright 2026 The xLLM Authors.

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

#include <optional>

#include "core/layers/common/activation.h"
#include "core/layers/common/linear.h"
#include "core/layers/common/lora/lora_column_parallel_linear.h"
#include "core/layers/common/lora/lora_row_parallel_linear.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"

namespace xllm {
namespace layer {

class MluDenseMLPImpl final : public torch::nn::Module {
 public:
  MluDenseMLPImpl() = default;
  MluDenseMLPImpl(int64_t hidden_size,
                  int64_t intermediate_size,
                  bool is_gated,
                  bool has_bias,
                  const std::string& hidden_act,
                  bool enable_result_reduction,
                  const QuantArgs& quant_args,
                  ProcessGroup* process_group,
                  const torch::TensorOptions& options,
                  const std::string& module_prefix = "",
                  double swiglu_limit = 0.0,
                  bool apply_fc1_sequence_parallel = true,
                  bool shared_expert = false);

  torch::Tensor forward(const torch::Tensor& hidden_states);

  torch::Tensor forward_gate_up(const torch::Tensor& input);
  torch::Tensor forward_down(
      torch::Tensor gate_up,
      std::optional<RowParallelReduceMode> reduce_mode = std::nullopt);

  void load_state_dict(const StateDict& state_dict);
  void load_state_dict(const StateDict& state_dict,
                       const std::vector<std::string>& gate_up_name,
                       const std::string& down_name);

  void verify_loaded_weights(const std::string& prefix) const;

  // Get FP8 input scale from gate_up_proj for fused RMSNorm+FP8 quantization
  std::optional<torch::Tensor> get_fp8_input_scale() const;

 private:
  torch::Tensor forward_clamped_shared(torch::Tensor gate_up);
  void load_down_proj(const StateDict& state_dict);

  bool is_gated_;
  int64_t intermediate_size_;
  ProcessGroup* process_group_;
  LoRAColumnParallelLinear gate_up_proj_{nullptr};
  LoRARowParallelLinear down_proj_{nullptr};
  Activation act_{nullptr};
  bool is_smoothquant_;
  RowParallelLinear shared_down_proj_{nullptr};
  std::optional<float> clamp_limit_;
  bool apply_fc1_sequence_parallel_ = true;
  // gate/up are fused at runtime; retain their logical checkpoint presence so
  // a partial fused load reports the exact missing projection.
  bool gate_proj_weight_seen_ = false;
  bool up_proj_weight_seen_ = false;
};
TORCH_MODULE(MluDenseMLP);

}  // namespace layer
}  // namespace xllm
