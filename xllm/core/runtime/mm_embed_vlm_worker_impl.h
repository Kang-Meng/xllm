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

#include <folly/futures/Future.h>
#include <torch/torch.h>

#include <memory>
#include <mutex>
#include <string>

#include "core/framework/encoder_cache/encoder_cache.h"
#include "core/framework/encoder_result.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/quant_args.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/runtime/embedding_delivery_manager.h"
#include "core/runtime/executor.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_impl.h"

namespace xllm {

// TODO: Refactor the EPD encoder path around a stateless encoder engine. The
// encoder holds no KV cache or sequence state, yet it currently reuses the
// LLM request, scheduler and logical block pipeline, and this worker switches
// between local, disaggregated driver and non-driver modes. A dedicated
// engine and worker should encode each item and publish its embedding.
class MMEmbedVLMWorkerImpl : public WorkerImpl {
 public:
  MMEmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                       const torch::Device& device,
                       const runtime::Options& options);

  ~MMEmbedVLMWorkerImpl() override;

  bool init_model(ModelContext& context) override;

  bool init_embedding_resources() override;
  bool shutdown_embedding_resources() override;
  folly::SemiFuture<EmbeddingDeliveryAcceptance>
  accept_embedding_delivery_async(EmbeddingDeliveryPlan plan) override;
  bool cancel_embedding_request(const std::string& uid,
                                int64_t deadline_unix_ms) override;

  void prepare_work_before_execute(const ForwardInput& input,
                                   ForwardInput& processed_input) override;

  std::optional<ForwardOutput> step(const ForwardInput& input) override;

 private:
  EmbeddingDeliveryManager* embedding_delivery();

  std::unique_ptr<EncoderCache> encoder_cache_;
  std::mutex embedding_delivery_mutex_;
  // Once published, the delivery remains alive until worker destruction.
  std::unique_ptr<EmbeddingDeliveryManager> embedding_delivery_;
  bool embedding_delivery_stopping_ = false;
};

}  // namespace xllm
