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

#include "eagle3_worker_impl.h"

#include <glog/logging.h>

#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/speculative/draft_config.h"
#include "runtime/llm_worker_impl.h"

namespace xllm {

Eagle3WorkerImpl::Eagle3WorkerImpl(const ParallelArgs& parallel_args,
                                   const torch::Device& device,
                                   const runtime::Options& options,
                                   WorkerType worker_type)
    : MTPWorkerImpl(
          parallel_args,
          device,
          options,
          [&] {
            CHECK_LE(parallel_args.cp_size(), 1)
                << "Eagle3 requires a target that exposes auxiliary hidden "
                   "states.";
            auto draft = draft_options(options);
            draft.enable_graph(/*enable_graph=*/false)
                .enable_graph_mode_decode_no_padding(
                    /*enable_graph_mode_decode_no_padding=*/false)
                .enable_prefill_piecewise_graph(
                    /*enable_prefill_piecewise_graph=*/false);
            return draft;
          }(),
          worker_type) {}

void Eagle3WorkerImpl::apply_target_model_overrides(ModelArgs& args) const {
  MTPWorkerImpl::apply_target_model_overrides(args);
#if defined(USE_NPU)
  if (!args.layers_to_capture().empty()) {
    return;
  }
  std::vector<int32_t> capture_layer_ids;
  if (options_.draft_model_path().has_value()) {
    // Eagle3.1 pins capture layers in the draft config. Legacy drafts may
    // omit the field and use the target's default capture layers.
    capture_layer_ids = read_capture_layer_ids(*options_.draft_model_path(),
                                               /*required=*/false);
  }
  if (capture_layer_ids.empty()) {
    capture_layer_ids = AuxHiddenCapture::legacy_default_capture_layer_ids(
        static_cast<int32_t>(args.n_layers()));
  }
  args.layers_to_capture(std::move(capture_layer_ids));
#endif
}

int64_t Eagle3WorkerImpl::get_embedding_placeholder_size() const {
  return AuxHiddenCapture::aux_hidden_dim(context_.get_model_args());
}

void Eagle3WorkerImpl::check_draft_input_embedding(
    const torch::Tensor& embedding,
    const std::string& phase) const {
  if (!embedding.defined()) {
    CHECK_NE(phase, "prefill")
        << "Eagle3 prefill requires verifier aux hidden-state embeddings. "
        << "Check that the target model captures its aux hidden-state layers.";
    return;
  }

  const int64_t expected_hidden_size =
      AuxHiddenCapture::aux_hidden_dim(context_.get_model_args());
  const int64_t draft_hidden_size =
      draft_impl_ == nullptr ? 0 : draft_impl_->hidden_size();
  CHECK_EQ(embedding.dim(), 2)
      << "Eagle3 " << phase << " embedding must be a 2-D tensor, got dim "
      << embedding.dim();
  CHECK_GT(embedding.size(0), 0)
      << "Eagle3 " << phase << " embedding must contain at least one row.";
  if (phase == "decode" || phase == "decode extend") {
    CHECK(embedding.size(-1) == expected_hidden_size ||
          embedding.size(-1) == draft_hidden_size)
        << "Eagle3 " << phase
        << " embedding hidden size mismatch, expected target aux hidden size "
        << expected_hidden_size << " or draft hidden size " << draft_hidden_size
        << ", got " << embedding.size(-1);
    return;
  }

  CHECK_EQ(embedding.size(-1), expected_hidden_size)
      << "Eagle3 " << phase
      << " embedding hidden size mismatch, expected target aux hidden size "
      << expected_hidden_size << ", got " << embedding.size(-1)
      << ". Check that the target model captures its aux hidden-state layers "
         "for Eagle3.";
}

}  // namespace xllm
