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

#include <pybind11/pybind11.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>

#include "common/macros.h"
#include "core/runtime/py_multimodal_executor.h"
#include "executor_impl_factory.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/causal_lm.h"
#include "framework/model/model_input_params.h"
#include "runtime/executor_impl.h"
#include "runtime/options.h"

namespace xllm {

class PyCausalLM;

class __attribute__((visibility("hidden"))) PyExecutorImpl final
    : public ExecutorImpl {
 public:
  PyExecutorImpl(CausalLM* model,
                 const ModelArgs& args,
                 const torch::Device& device,
                 const runtime::Options& options);

  ~PyExecutorImpl() override;

  bool supports_device_only_decode_inputs() const override;
  void set_device_only_decode_inputs(bool enabled) override;

  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  const ModelInputParams& params) override;

  std::optional<bool> write_context_kv(const torch::Tensor& target_hidden,
                                       const torch::Tensor& positions,
                                       const torch::Tensor& slots,
                                       std::vector<KVCache>& kv_caches,
                                       const ModelInputParams& params) override;

 private:
  void bind_kv_caches(const std::vector<KVCache>& kv_caches);

  PyCausalLM* py_causal_lm_;
  ModelArgs args_;
  torch::Device device_;
  runtime::Options options_;
  bool enable_mla_ = false;

  pybind11::object py_executor_;
  pybind11::object py_model_output_type_;
  std::unique_ptr<PyMultimodalExecutor> multimodal_executor_;
  bool kv_bound_ = false;
  int64_t kv_layer_count_ = 0;
  int64_t decode_host_kv_blocks_ = 0;
};

REGISTER_EXECUTOR("python", PyExecutorImpl);

}  // namespace xllm
