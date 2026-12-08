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

#include <acl/acl.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/batch/batch.h"
#include "core/framework/block/block.h"
#include "core/framework/block/block_manager_impl.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/kv_cache/linear_state_restore.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model_loader.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"
#include "core/kernels/ops_api.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/expanded_decode_metadata_builder.h"
#include "core/layers/npu/npu_lm_head_impl.h"
#include "core/layers/npu/npu_word_embedding_impl.h"
#include "core/layers/npu_torch/attention.h"
#include "core/platform/npu/acl_graph_task_update_context.h"
#include "core/platform/stream.h"
#include "core/runtime/acl_graph_executor_impl.h"
#include "core/runtime/acl_graph_persistent_param.h"
#include "core/runtime/base_executor_impl.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/options.h"
#include "tests/npu_test_environment.h"

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#endif

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUEvent.h"
#include "torch_npu/csrc/core/npu/NPUGraph.h"

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

class AclGraphTaskUpdateTestEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    xllm::testing::init_npu_test_runtime();

    google::InitGoogleLogging("acl_graph_task_update_test");
    google::SetStderrLogging(google::INFO);
    int ret = aclrtSetDevice(0);
    if (ret != 0) {
      LOG(ERROR) << "ACL set device id: 0 failed, ret:" << ret;
    }
    torch_npu::init_npu("npu:0");
  }

  void TearDown() override {
    google::ShutdownGoogleLogging();
    torch_npu::finalize_npu();
    aclrtResetDevice(0);
    aclFinalize();

    xllm::testing::finalize_npu_test_runtime();
  }
};

::testing::Environment* const task_update_test_env =
    ::testing::AddGlobalTestEnvironment(new AclGraphTaskUpdateTestEnvironment);

namespace xllm {

namespace {

constexpr int64_t kConvKernelSize = 4;
constexpr int64_t kConvChannels = 2048;
constexpr int64_t kHiddenSize = 2048;
constexpr int64_t kMaxSeqLen = 256;
constexpr int64_t kVocabSize = 1000;
constexpr int64_t kNumBlocks = 100;
constexpr int64_t kBlockSize = 128;
constexpr int64_t kAttentionNumHeads = 8;
constexpr int64_t kAttentionNumKvHeads = 1;
constexpr int64_t kAttentionHeadDim = 256;
constexpr double kAttentionScale = 1.0 / 16.0;

constexpr torch::ScalarType kDtype = torch::kFloat16;

class MirroredDcpProcessGroup final : public ProcessGroup {
 public:
  explicit MirroredDcpProcessGroup(const torch::Device& device)
      : ProcessGroup(/*rank=*/1, /*world_size=*/2, device) {}

  torch::Tensor allgather_base_sync(const torch::Tensor& input) override {
    return torch::stack({input, input}, /*dim=*/0);
  }
};

}  // namespace

class HybridConv1dMockLM final : public CausalLM {
 public:
  HybridConv1dMockLM(const ModelArgs& args,
                     const torch::Device& device,
                     bool enable_fia_decode = true,
                     int32_t attention_repetitions = 1,
                     ProcessGroup* dcp_group = nullptr)
      : args_(args),
        device_(device),
        attention_repetitions_(attention_repetitions) {
    CHECK_GT(attention_repetitions_, 0);
    linear_ = register_module(
        "linear",
        torch::nn::Linear(torch::nn::LinearOptions(kHiddenSize, kHiddenSize)));

    conv_weight_ =
        register_parameter("conv_weight",
                           torch::randn({kConvKernelSize, kConvChannels},
                                        torch::dtype(kDtype).device(device)));

    token_embedding_table_ =
        register_parameter("token_embedding",
                           torch::randn({kVocabSize, kHiddenSize},
                                        torch::dtype(kDtype).device(device)));

    pos_embedding_table_ =
        register_parameter("pos_embedding",
                           torch::randn({kMaxSeqLen, kHiddenSize},
                                        torch::dtype(kDtype).device(device)));

    attention_ = register_module("attention",
                                 layer::Attention(kAttentionNumHeads,
                                                  kAttentionHeadDim,
                                                  kAttentionScale,
                                                  kAttentionNumKvHeads,
                                                  enable_fia_decode,
                                                  dcp_group));

    this->to(device, kDtype);
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& params) override {
    const int64_t num_tokens = tokens.size(0);
    auto token_emb = torch::embedding(token_embedding_table_, tokens);
    auto pos_emb = torch::embedding(pos_embedding_table_, positions);
    auto hidden = token_emb + pos_emb;

    auto graph_context = params.graph.acl_graph_task_update_context;
    const bool register_graph_task =
        graph_context != nullptr && graph_context->capturing;
    if (register_graph_task) {
      ++capture_forward_count_;
    }

    layer::AttentionMetadataBuildOptions metadata_build_options;
    metadata_build_options.materialize_linear_state_validity =
        !params.enable_graph;
    for (auto& kv_cache : kv_caches) {
      if (kv_cache.empty() || !kv_cache.get_conv_cache().defined()) {
        continue;
      }
      torch::Tensor conv_cache = kv_cache.get_conv_cache();
      torch::Tensor conv_input =
          hidden.slice(/*dim=*/1, 0, kConvChannels).contiguous();

      const bool is_spec_verify = params.is_spec_verify;
      const std::vector<int64_t> empty_host_args;
      const std::vector<int64_t> cache_indices(
          params.embedding.linear_state_ids.begin(),
          params.embedding.linear_state_ids.end());
      const auto& nat_ref =
          is_spec_verify ? params.num_accepted_tokens_host : empty_host_args;

      if (register_graph_task) {
        const auto branch = is_spec_verify
                                ? npu::CausalConv1dGraphBranch::kSpecVerify
                                : npu::CausalConv1dGraphBranch::kDecode;

        torch::Tensor conv_output = torch::empty_like(conv_input);
        c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
        auto event = std::make_shared<c10_npu::NPUEvent>(ACL_EVENT_EXTERNAL);
        event->block(stream);
        event->reset(stream);

        c10_npu::graph_task_group_begin(stream);
        xllm::kernel::causal_conv1d_out(
            conv_output,
            conv_input,
            conv_weight_,
            conv_cache,
            std::optional<torch::Tensor>(),
            torch::IntArrayRef(params.parallel.query_start_loc),
            torch::IntArrayRef(cache_indices),
            torch::IntArrayRef(empty_host_args),
            torch::IntArrayRef(nat_ref),
            /*activation_mode=*/npu::kCausalConv1dActivationSilu,
            /*pad_slot_id=*/npu::kCausalConv1dGraphPadSlotId,
            /*run_mode=*/npu::kCausalConv1dRunModeUpdate);
        c10_npu::NPUTaskGroupHandle handle =
            c10_npu::graph_task_group_end(stream);

        npu::CausalConv1dGraphTask task;
        task.output = conv_output;
        task.x = conv_input;
        task.weight = conv_weight_;
        task.conv_state = conv_cache;
        task.bias = std::nullopt;
        task.activation_mode = npu::kCausalConv1dActivationSilu;
        task.pad_slot_id = npu::kCausalConv1dGraphPadSlotId;
        task.run_mode = npu::kCausalConv1dRunModeUpdate;
        task.branch = branch;
        task.capture_order = graph_context->next_capture_order++;
        task.handle = handle;
        task.event = std::move(event);
        graph_context->causal_conv1d_tasks.emplace_back(std::move(task));

        auto conv_proj =
            torch::zeros({num_tokens, kHiddenSize}, conv_input.options());
        conv_proj.slice(/*dim=*/1, 0, kConvChannels).copy_(conv_output);
        hidden = hidden + conv_proj;
      } else {
        torch::Tensor conv_output = torch::empty_like(conv_input);
        xllm::kernel::causal_conv1d_out(
            conv_output,
            conv_input,
            conv_weight_,
            conv_cache,
            std::optional<torch::Tensor>(),
            torch::IntArrayRef(params.parallel.query_start_loc),
            torch::IntArrayRef(cache_indices),
            torch::IntArrayRef(empty_host_args),
            torch::IntArrayRef(nat_ref),
            /*activation_mode=*/npu::kCausalConv1dActivationSilu,
            /*pad_slot_id=*/npu::kCausalConv1dGraphPadSlotId,
            /*run_mode=*/npu::kCausalConv1dRunModeUpdate);

        auto conv_proj =
            torch::zeros({num_tokens, kHiddenSize}, conv_input.options());
        conv_proj.slice(/*dim=*/1, 0, kConvChannels).copy_(conv_output);
        hidden = hidden + conv_proj;
      }
      break;
    }

    for (auto& kv_cache : kv_caches) {
      if (!enable_mock_ssm_transition_ || kv_cache.empty() ||
          !kv_cache.get_ssm_cache().defined() ||
          !params.embedding.linear_state_indices.defined()) {
        continue;
      }

      torch::Tensor ssm_cache = kv_cache.get_ssm_cache();
      const int64_t num_sequences =
          params.embedding.linear_state_indices.numel();
      CHECK_EQ(params.attention.host.q_seq_lens.size(),
               static_cast<size_t>(num_sequences));
      torch::Tensor state_indices =
          params.embedding.linear_state_indices.to(torch::kLong);
      torch::Tensor old_state = ssm_cache.index_select(0, state_indices);
      torch::Tensor old_state_signal = old_state.flatten(1).select(1, 0);
      torch::Tensor transition_hidden;
      if (params.is_spec_verify) {
        CHECK_EQ(num_sequences, 1)
            << "The stateful spec-verify test uses one sequence.";
        CHECK_EQ(params.num_accepted_tokens_host.size(), 1);
        const int64_t accepted_tokens = params.num_accepted_tokens_host.front();
        CHECK_GT(accepted_tokens, 0);
        CHECK_LE(accepted_tokens, hidden.size(0));
        hidden = hidden + old_state_signal.expand({hidden.size(0)})
                              .unsqueeze(1)
                              .to(hidden.scalar_type());
        transition_hidden =
            hidden.select(/*dim=*/0, accepted_tokens - 1).unsqueeze(/*dim=*/0);
      } else {
        CHECK_EQ(hidden.size(0), num_sequences)
            << "The stateful decode test requires one token per sequence.";
        hidden =
            hidden + old_state_signal.unsqueeze(1).to(hidden.scalar_type());
        transition_hidden = hidden;
      }

      torch::Tensor transition_values = transition_hidden.mean(/*dim=*/1)
                                            .to(ssm_cache.scalar_type())
                                            .view({num_sequences, 1, 1, 1})
                                            .expand({num_sequences,
                                                     ssm_cache.size(1),
                                                     ssm_cache.size(2),
                                                     ssm_cache.size(3)});
      ssm_cache.index_add_(0, state_indices, transition_values);
      break;
    }

    for (auto& kv_cache : kv_caches) {
      if (kv_cache.empty() || !kv_cache.get_k_cache().defined()) {
        continue;
      }

      for (int32_t attention_index = 0;
           attention_index < attention_repetitions_;
           ++attention_index) {
        layer::AttentionMetadata attn_metadata =
            layer::AttentionMetadataBuilder::build(params,
                                                   /*enable_mla=*/false,
                                                   /*attn_mask=*/std::nullopt,
                                                   device_,
                                                   metadata_build_options);
        torch::Tensor query = hidden.to(torch::kBFloat16).contiguous();
        torch::Tensor key = query
                                .slice(/*dim=*/1,
                                       /*start=*/0,
                                       kAttentionNumKvHeads * kAttentionHeadDim)
                                .contiguous();
        torch::Tensor value = key.clone();
        torch::Tensor attention_output = std::get<0>(
            attention_->forward(attn_metadata, query, key, value, kv_cache));
        hidden = hidden + attention_output.to(hidden.scalar_type());
      }

      if (register_graph_task) {
        saw_causal_conv_graph_task_ |=
            !graph_context->causal_conv1d_tasks.empty();
        saw_fia_graph_task_ |=
            !graph_context->fused_infer_attention_tasks.empty();
        saw_paged_attention_graph_task_ |=
            !graph_context->paged_attention_tasks.empty();
        fia_graph_task_count_ =
            graph_context->fused_infer_attention_tasks.size();
        if (!graph_context->fused_infer_attention_tasks.empty()) {
          const npu::FusedInferAttentionGraphTask& first_task =
              graph_context->fused_infer_attention_tasks.front();
          captured_fia_batch_size_ =
              static_cast<uint32_t>(first_task.query.size(0));
        }
      }
      break;
    }

    hidden = linear_->forward(hidden);

    if (atb_workspace_ != nullptr) {
      // Request scratch through the production API. AclGraph::capture must
      // install the slot's workspace; this mock never creates a Scope.
      constexpr int64_t kMiB = 1024 * 1024;
      const int64_t scratch_bytes = num_tokens <= 8 ? kMiB : 2 * kMiB;
      const auto scratch_options =
          torch::TensorOptions().dtype(torch::kUInt8).device(device_);
      void* small_address = atb_workspace_->get_workspace_buffer(128);
      torch::Tensor small =
          torch::from_blob(small_address, {128}, scratch_options);
      small.fill_(7);
      hidden = hidden + small.select(0, 0).to(kDtype);
      void* large_address = atb_workspace_->get_workspace_buffer(scratch_bytes);
      torch::Tensor large =
          torch::from_blob(large_address, {scratch_bytes}, scratch_options);
      large.fill_(13);
      hidden = hidden + large.select(0, 0).to(kDtype);
      if (register_graph_task) {
        captured_scratch_.emplace_back(
            std::array<void*, 2>{small_address, large_address});
      }
    }

    return ModelOutput(hidden);
  }

  bool is_hybrid_linear_attention() override {
    return is_hybrid_linear_attention_;
  }

  void use_plain_attention() { is_hybrid_linear_attention_ = false; }

  const torch::TensorOptions& options() const override {
    static torch::TensorOptions opts = torch::dtype(kDtype).device(device_);
    return opts;
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) override {
    return torch::randn({hidden_states.size(0), kVocabSize},
                        torch::dtype(kDtype).device(device_));
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {}
  torch::Device device() const override { return device_; }
  bool saw_causal_conv_and_fia_graph_tasks() const {
    return saw_causal_conv_graph_task_ && saw_fia_graph_task_;
  }
  bool saw_causal_conv_graph_task() const {
    return saw_causal_conv_graph_task_;
  }
  bool saw_fia_graph_task() const { return saw_fia_graph_task_; }
  bool saw_paged_attention_graph_task() const {
    return saw_paged_attention_graph_task_;
  }
  uint32_t captured_fia_batch_size() const { return captured_fia_batch_size_; }
  size_t fia_graph_task_count() const { return fia_graph_task_count_; }
  void enable_mock_ssm_transition() { enable_mock_ssm_transition_ = true; }
  int32_t capture_forward_count() const { return capture_forward_count_; }
  void enable_atb_workspace() {
    atb_workspace_ = std::make_unique<AtbWorkspace>(device_);
    captured_scratch_.reserve(6);
  }
  const std::vector<std::array<void*, 2>>& captured_scratch() const {
    return captured_scratch_;
  }
  void prepare_expert_weight(int32_t, const std::vector<int32_t>&) override {}
  void update_expert_weight(int32_t) override {}
  layer::NpuLmHead get_npu_lm_head() override {
    return layer::NpuLmHead(nullptr);
  }
  layer::NpuWordEmbedding get_npu_word_embedding() override {
    return layer::NpuWordEmbedding(nullptr);
  }

 private:
  ModelArgs args_;
  torch::Device device_;
  torch::nn::Linear linear_{nullptr};
  layer::Attention attention_{nullptr};
  torch::Tensor conv_weight_;
  torch::Tensor token_embedding_table_;
  torch::Tensor pos_embedding_table_;
  int32_t attention_repetitions_ = 1;
  bool is_hybrid_linear_attention_ = true;
  bool saw_causal_conv_graph_task_ = false;
  bool saw_fia_graph_task_ = false;
  bool saw_paged_attention_graph_task_ = false;
  uint32_t captured_fia_batch_size_ = 0;
  size_t fia_graph_task_count_ = 0;
  bool enable_mock_ssm_transition_ = false;
  int32_t capture_forward_count_ = 0;
  std::unique_ptr<AtbWorkspace> atb_workspace_;
  std::vector<std::array<void*, 2>> captured_scratch_;
};

class AclGraphTaskUpdateTest : public ::testing::Test {
 protected:
  void SetUp() override {
    sequences_.reserve(100);

    auto& execution_config = ExecutionConfig::get_instance();
    original_enable_fia_decode_ = execution_config.enable_fia_decode();
    original_npu_kernel_backend_ =
        KernelConfig::get_instance().npu_kernel_backend();
    KernelConfig::get_instance().npu_kernel_backend("TORCH");
    original_enable_graph_ = execution_config.enable_graph();
    original_enable_graph_double_buffer_ =
        execution_config.enable_graph_double_buffer();
    original_enable_graph_mode_decode_no_padding_ =
        execution_config.enable_graph_mode_decode_no_padding();
    original_acl_graph_decode_batch_size_limit_ =
        execution_config.acl_graph_decode_batch_size_limit();
    execution_config.enable_graph(true);
    execution_config.enable_fia_decode(true);
    execution_config.enable_graph_double_buffer(false);
    execution_config.enable_graph_mode_decode_no_padding(false);
    execution_config.acl_graph_decode_batch_size_limit(32);

    model_args_.model_type("test_hybrid_model");
    model_args_.dtype("float16");
    model_args_.hidden_size(kHiddenSize);
    model_args_.max_position_embeddings(kMaxSeqLen);
    model_args_.vocab_size(kVocabSize);
    model_args_.n_layers(2);
    model_args_.n_heads(kAttentionNumHeads);
    model_args_.n_kv_heads(kAttentionNumKvHeads);
    model_args_.head_dim(kAttentionHeadDim);
    model_args_.layer_types({"linear_attention", "full_attention"});

    device_ = std::make_unique<torch::Device>("npu:0");

    options_.block_size(kBlockSize);
    options_.max_seqs_per_batch(32);

    model_ = std::make_unique<HybridConv1dMockLM>(model_args_, *device_);

    BlockManager::Options block_options;
    block_options.num_blocks(kNumBlocks).kv_block_size(kBlockSize);
    block_manager_ = std::make_unique<BlockManagerImpl>(block_options);

    sampling_param_.frequency_penalty = 0.0f;
    stopping_checker_.set_max_generated_tokens(20);

    seq_params_.seq_capacity = kMaxSeqLen;
    seq_params_.stopping_checker = &stopping_checker_;
    seq_params_.sampling_param = &sampling_param_;
    seq_params_.skip_special_tokens = true;
    seq_params_.echo = false;
    seq_params_.logprobs = false;
    seq_params_.enable_schedule_overlap = false;

    input_embedding_ =
        torch::zeros({1, kHiddenSize}, torch::dtype(kDtype).device(*device_));
    mm_data_ = MMData();
  }

  void TearDown() override {
    reset_sequences();
    auto& execution_config = ExecutionConfig::get_instance();
    execution_config.enable_fia_decode(original_enable_fia_decode_);
    KernelConfig::get_instance().npu_kernel_backend(
        original_npu_kernel_backend_);
    execution_config.enable_graph(original_enable_graph_);
    execution_config.enable_graph_double_buffer(
        original_enable_graph_double_buffer_);
    execution_config.enable_graph_mode_decode_no_padding(
        original_enable_graph_mode_decode_no_padding_);
    execution_config.acl_graph_decode_batch_size_limit(
        original_acl_graph_decode_batch_size_limit_);
  }

  void reset_sequences() {
    for (auto& sequence : sequences_) {
      auto kv_blocks = sequence.kv_state().take_blocks(BlockType::KV);
      if (!kv_blocks.empty()) {
        kv_blocks.clear();
      }
      auto linear_blocks = sequence.kv_state().take_blocks(BlockType::LINEAR);
      if (!linear_blocks.empty()) {
        linear_blocks.clear();
      }
    }
    sequences_.clear();
  }

  std::vector<KVCache> create_hybrid_kv_caches(
      int32_t num_speculative_tokens = 0) {
    std::vector<KVCache> kv_caches;
    auto conv_cache =
        torch::zeros({kNumBlocks,
                      kConvKernelSize - 1 + num_speculative_tokens,
                      kConvChannels},
                     torch::dtype(kDtype).device(*device_));
    auto ssm_cache = torch::zeros({kNumBlocks, 8, 64, 64},
                                  torch::dtype(kDtype).device(*device_));
    kv_caches.emplace_back(
        LinearAttentionKVCacheTensors{conv_cache, ssm_cache});

    auto k_cache = torch::zeros(
        {kNumBlocks, kBlockSize, kAttentionNumKvHeads, kAttentionHeadDim},
        torch::dtype(torch::kBFloat16).device(*device_));
    auto v_cache = torch::zeros_like(k_cache);
    kv_caches.emplace_back(KVCacheTensors{k_cache, v_cache});
    return kv_caches;
  }

  std::vector<KVCache> clone_kv_caches(const std::vector<KVCache>& src) {
    std::vector<KVCache> cloned;
    cloned.emplace_back(LinearAttentionKVCacheTensors{
        src[0].get_conv_cache().clone(), src[0].get_ssm_cache().clone()});
    cloned.emplace_back(KVCacheTensors{src[1].get_k_cache().clone(),
                                       src[1].get_v_cache().clone()});
    return cloned;
  }

  void populate_query_start_loc(ModelInputParams& params) {
    const auto& q_seq_lens = params.attention.host.q_seq_lens;
    params.parallel.query_start_loc.clear();
    params.parallel.query_start_loc.reserve(q_seq_lens.size() + 1);
    params.parallel.query_start_loc.push_back(0);
    for (auto len : q_seq_lens) {
      params.parallel.query_start_loc.push_back(
          params.parallel.query_start_loc.back() + len);
    }
  }

  std::unique_ptr<Batch> create_decode_batch(uint32_t batch_size,
                                             int32_t token_seed = 100) {
    auto batch = std::make_unique<Batch>();
    for (uint32_t i = 0; i < batch_size; ++i) {
      sequences_.emplace_back(i,
                              std::vector<int32_t>{1, 3, 5, 7},
                              input_embedding_,
                              mm_data_,
                              fake_decoder_,
                              seq_params_);
      auto& sequence = sequences_.back();

      auto linear_state_block = block_manager_->allocate(1);
      sequence.kv_state().add_blocks(BlockType::LINEAR,
                                     std::move(linear_state_block));
      sequence.kv_state().add_blocks(BlockType::KV,
                                     block_manager_->allocate(2));
      sequence.kv_state().incr_kv_cache_tokens_num(4);
      sequence.append_token(token_seed + static_cast<int32_t>(i));
      batch->add(&sequence);
    }
    return batch;
  }

  std::unique_ptr<Batch> create_decode_batch_with_prompts(
      const std::vector<std::vector<int32_t>>& prompts,
      int32_t token_seed = 100) {
    auto batch = std::make_unique<Batch>();
    for (size_t i = 0; i < prompts.size(); ++i) {
      const auto& prompt = prompts[i];
      int64_t prompt_len = static_cast<int64_t>(prompt.size());
      int64_t total_len = prompt_len + 1;
      int64_t num_kv_blocks = (total_len + kBlockSize - 1) / kBlockSize;

      sequences_.emplace_back(
          i, prompt, input_embedding_, mm_data_, fake_decoder_, seq_params_);
      auto& sequence = sequences_.back();

      auto linear_state_block = block_manager_->allocate(1);
      sequence.kv_state().add_blocks(BlockType::LINEAR,
                                     std::move(linear_state_block));
      sequence.kv_state().add_blocks(
          BlockType::KV,
          block_manager_->allocate(static_cast<size_t>(num_kv_blocks)));
      sequence.kv_state().incr_kv_cache_tokens_num(
          static_cast<size_t>(prompt_len));
      sequence.append_token(token_seed + static_cast<int32_t>(i));
      batch->add(&sequence);
    }
    return batch;
  }

  std::vector<std::vector<int32_t>> create_mixed_boundary_prompts(
      uint32_t batch_size,
      int32_t token_seed) {
    const std::vector<int64_t> prompt_lengths = {126, 127, 128};
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(batch_size);
    for (uint32_t batch_index = 0; batch_index < batch_size; ++batch_index) {
      const int64_t prompt_length =
          prompt_lengths[batch_index % prompt_lengths.size()];
      std::vector<int32_t> prompt;
      prompt.reserve(static_cast<size_t>(prompt_length));
      for (int64_t token_index = 0; token_index < prompt_length;
           ++token_index) {
        prompt.emplace_back((token_seed + static_cast<int32_t>(batch_index) +
                             static_cast<int32_t>(token_index)) %
                            kVocabSize);
      }
      prompts.emplace_back(std::move(prompt));
    }
    return prompts;
  }

  void expect_fia_padding_replay_matches_eager(uint32_t capture_batch_size,
                                               uint32_t replay_batch_size,
                                               uint32_t expected_bucket) {
    auto capture_prompts =
        create_mixed_boundary_prompts(capture_batch_size, /*token_seed=*/10);
    auto capture_batch =
        create_decode_batch_with_prompts(capture_prompts, /*token_seed=*/100);
    auto capture_fi = capture_batch->prepare_forward_input(
        options_.num_speculative_tokens() + 1,
        /*min_decoding_bach_size=*/0,
        model_args_);
    capture_fi = capture_fi.to(*device_, kDtype);
    populate_query_start_loc(capture_fi.input_params);

    auto kv_graph = create_hybrid_kv_caches();
    auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
        model_.get(), model_args_, *device_, options_);
    graph_exec->run({capture_fi.token_ids},
                    {capture_fi.positions},
                    kv_graph,
                    {capture_fi.input_params});
    ASSERT_TRUE(model_->saw_causal_conv_and_fia_graph_tasks());
    EXPECT_EQ(model_->captured_fia_batch_size(), expected_bucket);

    reset_sequences();
    auto replay_prompts =
        create_mixed_boundary_prompts(replay_batch_size, /*token_seed=*/200);
    auto replay_batch =
        create_decode_batch_with_prompts(replay_prompts, /*token_seed=*/300);
    auto replay_fi = replay_batch->prepare_forward_input(
        options_.num_speculative_tokens() + 1,
        /*min_decoding_bach_size=*/0,
        model_args_);
    replay_fi = replay_fi.to(*device_, kDtype);
    populate_query_start_loc(replay_fi.input_params);

    auto kv_eager = clone_kv_caches(kv_graph);
    auto graph_out = graph_exec->run({replay_fi.token_ids},
                                     {replay_fi.positions},
                                     kv_graph,
                                     {replay_fi.input_params});
    auto eager_out = model_->forward({replay_fi.token_ids},
                                     {replay_fi.positions},
                                     kv_eager,
                                     {replay_fi.input_params});

    const int64_t real_tokens = static_cast<int64_t>(replay_batch_size);
    ASSERT_EQ(graph_out.hidden_states.size(0), real_tokens);
    torch::Tensor graph_real =
        graph_out.hidden_states.slice(0, 0, real_tokens).to(torch::kFloat32);
    torch::Tensor eager_real =
        eager_out.hidden_states.slice(0, 0, real_tokens).to(torch::kFloat32);
    EXPECT_TRUE(torch::allclose(eager_real,
                                graph_real,
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2))
        << "FIA padding replay mismatch for capture_bs=" << capture_batch_size
        << ", replay_bs=" << replay_batch_size << ", bucket=" << expected_bucket
        << ", max_abs_diff="
        << (eager_real - graph_real).abs().max().item<float>();
  }

  void expect_capture_state_and_single_transition(
      bool double_buffer,
      bool spec_verify,
      const std::function<void(npu::AclGraphExecutorImpl&,
                               const SpecVerifyGraphTaskSignal&)>&
          before_first_run = {},
      int32_t accepted_tokens = 1) {
    ExecutionConfig::get_instance().enable_graph_double_buffer(double_buffer);
    ExecutionConfig::get_instance().enable_fia_decode(!spec_verify);
    model_ = std::make_unique<HybridConv1dMockLM>(
        model_args_, *device_, /*enable_fia_decode=*/!spec_verify);
    model_->enable_mock_ssm_transition();
    const int32_t num_sequences = spec_verify ? 1 : 3;
    constexpr int32_t kNumSpecTokens = 4;
    auto batch = create_decode_batch(/*batch_size=*/num_sequences);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    if (spec_verify) {
      setup_spec_verify_input(input, num_sequences, kNumSpecTokens);
      input.input_params.graph.input_tokens_override = input.token_ids;
      input.input_params.graph.spec_verify_source_addresses_stable = true;
      input.input_params.num_accepted_tokens_host = {accepted_tokens};
      input.input_params.num_accepted_tokens =
          torch::tensor(input.input_params.num_accepted_tokens_host,
                        torch::dtype(torch::kInt32).device(*device_));
    } else {
      populate_query_start_loc(input.input_params);
    }

    const auto original_ids = input.input_params.embedding.linear_state_ids;
    const auto original_validity =
        input.input_params.linear_state_validity_mask;
    torch::Tensor original_device_ids =
        input.input_params.embedding.linear_state_indices.clone();
    ASSERT_EQ(original_ids.size(), static_cast<size_t>(num_sequences));
    ASSERT_NE(original_ids.front(), kPaddingLinearStateId);

    auto kv_initial = create_hybrid_kv_caches();
    torch::manual_seed(20260911);
    kv_initial[0].get_conv_cache().copy_(
        torch::randn_like(kv_initial[0].get_conv_cache()));
    kv_initial[0].get_ssm_cache().copy_(
        torch::randn_like(kv_initial[0].get_ssm_cache()));
    auto kv_eager = clone_kv_caches(kv_initial);
    auto kv_graph = clone_kv_caches(kv_initial);
    torch::Tensor initial_conv = kv_initial[0].get_conv_cache().clone();
    torch::Tensor initial_ssm = kv_initial[0].get_ssm_cache().clone();

    auto eager_out = model_->forward(
        input.token_ids, input.positions, kv_eager, input.input_params);
    auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
        model_.get(), model_args_, *device_, options_);
    std::optional<SpecVerifyGraphTaskSignal> static_signal;
    if (spec_verify) {
      const auto& expanded = input.input_params.graph.expanded_kv_seq_lens_vec;
      ASSERT_FALSE(expanded.empty());
      static_signal = SpecVerifyGraphTaskSignal{
          .linear_state_id = original_ids.front(),
          .num_accepted_tokens =
              input.input_params.num_accepted_tokens_host.front(),
          .spec_width = kNumSpecTokens,
          .block_table_width =
              input.input_params.attention.device.block_tables.size(1),
          .base_kv_seq_len = expanded.front(),
          .max_kv_seq_len = expanded[kNumSpecTokens - 1],
      };
      if (before_first_run) {
        before_first_run(*graph_exec, static_signal.value());
      }
    }
    auto graph_out = graph_exec->run(
        input.token_ids, input.positions, kv_graph, input.input_params);

    EXPECT_EQ(input.input_params.embedding.linear_state_ids, original_ids);
    EXPECT_EQ(input.input_params.linear_state_validity_mask, original_validity);
    EXPECT_TRUE(torch::equal(input.input_params.embedding.linear_state_indices,
                             original_device_ids));
    ASSERT_EQ(model_->capture_forward_count(), 1);
    for (int64_t slot = 1; slot < kNumBlocks; ++slot) {
      const bool active =
          std::find(original_ids.begin(), original_ids.end(), slot) !=
          original_ids.end();
      if (active) {
        EXPECT_FALSE(torch::equal(kv_eager[0].get_conv_cache()[slot],
                                  initial_conv[slot]));
        EXPECT_FALSE(
            torch::equal(kv_eager[0].get_ssm_cache()[slot], initial_ssm[slot]));
        EXPECT_TRUE(torch::equal(kv_graph[0].get_conv_cache()[slot],
                                 kv_eager[0].get_conv_cache()[slot]));
        EXPECT_TRUE(torch::equal(kv_graph[0].get_ssm_cache()[slot],
                                 kv_eager[0].get_ssm_cache()[slot]));
      } else {
        EXPECT_TRUE(torch::equal(kv_graph[0].get_conv_cache()[slot],
                                 initial_conv[slot]));
        EXPECT_TRUE(
            torch::equal(kv_graph[0].get_ssm_cache()[slot], initial_ssm[slot]));
      }
    }
    EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                                graph_out.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));

    if (static_signal.has_value()) {
      EXPECT_TRUE(graph_exec->prepare_static_mtp_graph_tasks(
          static_signal.value(), Stream(*device_)));
    }

    auto kv_eager_next = clone_kv_caches(kv_eager);
    auto next_input = input;
    next_input.input_params.graph.spec_verify_static_graph_tasks_prepared =
        static_signal.has_value();
    next_input.token_ids.add_(1);
    next_input.positions.add_(1);
    auto eager_next = model_->forward(next_input.token_ids,
                                      next_input.positions,
                                      kv_eager_next,
                                      next_input.input_params);
    auto graph_next = graph_exec->run(next_input.token_ids,
                                      next_input.positions,
                                      kv_graph,
                                      next_input.input_params);
    EXPECT_TRUE(torch::allclose(eager_next.hidden_states.to(torch::kFloat32),
                                graph_next.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));
    for (int32_t slot : original_ids) {
      EXPECT_TRUE(torch::equal(kv_graph[0].get_conv_cache()[slot],
                               kv_eager_next[0].get_conv_cache()[slot]));
      EXPECT_TRUE(torch::equal(kv_graph[0].get_ssm_cache()[slot],
                               kv_eager_next[0].get_ssm_cache()[slot]));
    }

    if (double_buffer) {
      ASSERT_EQ(model_->capture_forward_count(), 2)
          << "The second run must lazily capture the second graph slot";
      auto kv_eager_prepared = clone_kv_caches(kv_eager_next);
      auto prepared_input = next_input;
      prepared_input.token_ids.add_(1);
      prepared_input.positions.add_(1);
      graph_exec->prepare_graph_input(prepared_input.token_ids,
                                      prepared_input.positions,
                                      kv_graph,
                                      prepared_input.input_params);
      auto eager_prepared = model_->forward(prepared_input.token_ids,
                                            prepared_input.positions,
                                            kv_eager_prepared,
                                            prepared_input.input_params);
      auto graph_prepared = graph_exec->run(prepared_input.token_ids,
                                            prepared_input.positions,
                                            kv_graph,
                                            prepared_input.input_params);
      EXPECT_EQ(model_->capture_forward_count(), 2)
          << "The prepared third run must replay the first graph slot";
      EXPECT_TRUE(
          torch::allclose(eager_prepared.hidden_states.to(torch::kFloat32),
                          graph_prepared.hidden_states.to(torch::kFloat32),
                          /*rtol=*/1e-2,
                          /*atol=*/1e-2));
      for (int32_t slot : original_ids) {
        EXPECT_TRUE(torch::equal(kv_graph[0].get_conv_cache()[slot],
                                 kv_eager_prepared[0].get_conv_cache()[slot]));
        EXPECT_TRUE(torch::equal(kv_graph[0].get_ssm_cache()[slot],
                                 kv_eager_prepared[0].get_ssm_cache()[slot]));
      }
    } else {
      EXPECT_EQ(model_->capture_forward_count(), 1);
    }
  }

  void setup_spec_verify_input(ForwardInput& fi,
                               int32_t num_sequences,
                               int32_t num_spec_tokens) {
    int32_t total_tokens = num_sequences * num_spec_tokens;

    fi.input_params.meta.batch_forward_type =
        BatchForwardType(BatchForwardType::CHUNKED_PREFILL);
    fi.input_params.meta.q_max_seq_len = num_spec_tokens;
    fi.input_params.meta.num_sequences = num_sequences;
    fi.input_params.is_spec_verify = true;

    fi.input_params.attention.host.q_seq_lens.assign(
        static_cast<size_t>(num_sequences), num_spec_tokens);
    fi.input_params.linear_state_validity_mask = build_linear_state_mask(
        fi.input_params.attention.host.kv_cache_tokens_nums, num_sequences);

    fi.input_params.num_accepted_tokens_host.assign(
        static_cast<size_t>(num_sequences), 1);
    fi.input_params.num_accepted_tokens = torch::ones(
        {num_sequences}, torch::dtype(torch::kInt32).device(*device_));

    std::vector<int32_t> token_ids_vec;
    std::vector<int32_t> positions_vec;
    token_ids_vec.reserve(static_cast<size_t>(total_tokens));
    positions_vec.reserve(static_cast<size_t>(total_tokens));
    for (int32_t s = 0; s < num_sequences; ++s) {
      int32_t kv_len =
          fi.input_params.attention.host.kv_seq_lens[static_cast<size_t>(s)];
      for (int32_t t = 0; t < num_spec_tokens; ++t) {
        token_ids_vec.push_back(50 + s * num_spec_tokens + t);
        positions_vec.push_back(kv_len + t);
      }
    }
    fi.token_ids = torch::tensor(token_ids_vec, torch::kInt32).to(*device_);
    fi.positions = torch::tensor(positions_vec, torch::kInt32).to(*device_);

    std::vector<int32_t> expanded_kv_vec;
    expanded_kv_vec.reserve(static_cast<size_t>(total_tokens));
    for (int32_t s = 0; s < num_sequences; ++s) {
      int32_t kv_len =
          fi.input_params.attention.host.kv_seq_lens[static_cast<size_t>(s)];
      for (int32_t t = 0; t < num_spec_tokens; ++t) {
        expanded_kv_vec.push_back(kv_len + t + 1);
      }
    }
    auto expanded_kv_seq_lens =
        torch::tensor(expanded_kv_vec, torch::kInt32).to(*device_);

    torch::Tensor host_block_tables =
        fi.input_params.attention.host.block_tables.contiguous();
    auto host_block_table_accessor = host_block_tables.accessor<int32_t, 2>();
    std::vector<int32_t> expanded_cache_slots;
    expanded_cache_slots.reserve(static_cast<size_t>(total_tokens));
    for (int32_t sequence_index = 0; sequence_index < num_sequences;
         ++sequence_index) {
      const int32_t kv_len =
          fi.input_params.attention.host
              .kv_seq_lens[static_cast<size_t>(sequence_index)];
      for (int32_t token_index = 0; token_index < num_spec_tokens;
           ++token_index) {
        const int32_t position = kv_len + token_index;
        const int32_t logical_block = position / kBlockSize;
        const int32_t block_offset = position % kBlockSize;
        const int32_t physical_block =
            host_block_table_accessor[sequence_index][logical_block];
        expanded_cache_slots.emplace_back(physical_block * kBlockSize +
                                          block_offset);
      }
    }
    fi.input_params.attention.host.new_cache_slots =
        std::move(expanded_cache_slots);

    auto block_tables = fi.input_params.attention.device.block_tables;
    int64_t block_table_stride = block_tables.size(1);
    auto expanded_bt =
        torch::zeros({static_cast<int64_t>(total_tokens), block_table_stride},
                     block_tables.options());
    for (int32_t s = 0; s < num_sequences; ++s) {
      for (int32_t t = 0; t < num_spec_tokens; ++t) {
        expanded_bt[s * num_spec_tokens + t] = block_tables[s];
      }
    }
    layer::ExpandedDecodeMetadataBuilder::populate_expanded_layout(
        fi.input_params,
        expanded_kv_seq_lens,
        expanded_bt,
        expanded_kv_vec,
        kBlockSize);

    std::vector<int32_t> q_cu_vec;
    q_cu_vec.reserve(static_cast<size_t>(num_sequences + 1));
    q_cu_vec.push_back(0);
    for (int32_t s = 0; s < num_sequences; ++s) {
      q_cu_vec.push_back(q_cu_vec.back() + num_spec_tokens);
    }
    fi.input_params.attention.host.q_cu_seq_lens = q_cu_vec;

    populate_query_start_loc(fi.input_params);

    fi.input_params.attention.rebuild_device_buffer(*device_);
  }

  ModelArgs model_args_;
  std::unique_ptr<torch::Device> device_;
  runtime::Options options_;
  std::unique_ptr<HybridConv1dMockLM> model_;
  std::unique_ptr<BlockManagerImpl> block_manager_;
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
  SequenceParams seq_params_;
  torch::Tensor input_embedding_;
  MMData mm_data_;
  std::vector<Sequence> sequences_;
  IncrementalDecoder fake_decoder_ = IncrementalDecoder("", 1, false, false);
  bool original_enable_graph_ = false;
  bool original_enable_fia_decode_ = false;
  std::string original_npu_kernel_backend_;
  bool original_enable_graph_double_buffer_ = true;
  bool original_enable_graph_mode_decode_no_padding_ = false;
  int32_t original_acl_graph_decode_batch_size_limit_ = 16;
};

TEST_F(AclGraphTaskUpdateTest,
       LazyDecodeCaptureUsesSlotZeroThenTransitionsLiveSlotsOnce) {
  expect_capture_state_and_single_transition(/*double_buffer=*/false,
                                             /*spec_verify=*/false);
}

TEST_F(AclGraphTaskUpdateTest,
       LazyMtpCaptureDefersStaticSignatureAtAcceptedBoundaries) {
  for (int32_t accepted_tokens : {1, 4}) {
    SCOPED_TRACE("accepted_tokens=" + std::to_string(accepted_tokens));
    reset_sequences();
    expect_capture_state_and_single_transition(
        /*double_buffer=*/false,
        /*spec_verify=*/true,
        [&](npu::AclGraphExecutorImpl& graph_exec,
            const SpecVerifyGraphTaskSignal& signal) {
          EXPECT_FALSE(graph_exec.prepare_static_mtp_graph_tasks(
              signal, Stream(*device_)));
        },
        accepted_tokens);
  }
}

TEST_F(AclGraphTaskUpdateTest,
       DoubleBufferedLazyDecodeCapturePreservesUnrelatedSlots) {
  expect_capture_state_and_single_transition(/*double_buffer=*/true,
                                             /*spec_verify=*/false);
}

TEST_F(AclGraphTaskUpdateTest, Qwen35DpPrepareRespectsDecodeGraphAdmission) {
  ExecutionConfig::get_instance().enable_graph_double_buffer(true);
  model_args_.model_type("qwen3_5");
  model_ = std::make_unique<HybridConv1dMockLM>(model_args_, *device_);

  constexpr int32_t kLocalBatchSize = 3;
  auto batch = create_decode_batch(/*batch_size=*/kLocalBatchSize);
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, kDtype);
  populate_query_start_loc(input.input_params);

  const auto set_dp_layout = [](ModelInputParams& params,
                                const std::vector<int32_t>& token_counts) {
    params.parallel.dp_global_token_nums = token_counts;
    params.parallel.raw_dp_global_token_nums = token_counts;
    params.parallel.dp_is_decode.assign(token_counts.size(), 1);
  };
  const std::vector<int32_t> balanced_token_counts = {kLocalBatchSize,
                                                      kLocalBatchSize};
  set_dp_layout(input.input_params, balanced_token_counts);

  auto kv_graph = create_hybrid_kv_caches();
  auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  (void)graph_exec->run(
      input.token_ids, input.positions, kv_graph, input.input_params);

  auto second_input = input;
  second_input.token_ids.add_(1);
  second_input.positions.add_(1);
  (void)graph_exec->run(second_input.token_ids,
                        second_input.positions,
                        kv_graph,
                        second_input.input_params);
  ASSERT_EQ(model_->capture_forward_count(), 2);

  auto prepared_input = second_input;
  prepared_input.token_ids.add_(1);
  prepared_input.positions.add_(1);
  for (const std::vector<int32_t>& unsupported_token_counts :
       {std::vector<int32_t>{kLocalBatchSize, -1},
        std::vector<int32_t>{0, 0}}) {
    SCOPED_TRACE(::testing::PrintToString(unsupported_token_counts));
    set_dp_layout(prepared_input.input_params, unsupported_token_counts);
    graph_exec->prepare_graph_input(prepared_input.token_ids,
                                    prepared_input.positions,
                                    kv_graph,
                                    prepared_input.input_params);
  }

  for (const std::vector<int32_t>& supported_token_counts :
       {balanced_token_counts,
        std::vector<int32_t>{kLocalBatchSize, kLocalBatchSize - 1},
        std::vector<int32_t>{kLocalBatchSize, 0}}) {
    SCOPED_TRACE(::testing::PrintToString(supported_token_counts));

    set_dp_layout(prepared_input.input_params, supported_token_counts);
    graph_exec->prepare_graph_input(prepared_input.token_ids,
                                    prepared_input.positions,
                                    kv_graph,
                                    prepared_input.input_params);

    (void)graph_exec->run(prepared_input.token_ids,
                          prepared_input.positions,
                          kv_graph,
                          prepared_input.input_params);

    EXPECT_EQ(model_->capture_forward_count(), 2);
  }
}

TEST_F(AclGraphTaskUpdateTest,
       PreparedDecodeReusesCurrentFiaAndConvHostParams) {
  ExecutionConfig::get_instance().enable_graph_double_buffer(true);
  auto kv_graph = create_hybrid_kv_caches();
  kv_graph[0].get_conv_cache().normal_(/*mean=*/0.0, /*std=*/0.01);
  kv_graph[1].get_k_cache().normal_(/*mean=*/0.0, /*std=*/0.1);
  kv_graph[1].get_v_cache().normal_(/*mean=*/0.0, /*std=*/0.1);
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);

  // Capture both slots for buckets 4 and 8 before exercising prepared replay.
  for (uint32_t batch_size : {3, 3, 5, 5}) {
    reset_sequences();
    auto batch = create_decode_batch(batch_size);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    populate_query_start_loc(input.input_params);
    executor.run(
        input.token_ids, input.positions, kv_graph, input.input_params);
  }
  ASSERT_EQ(model_->capture_forward_count(), 4);
  ASSERT_TRUE(model_->saw_causal_conv_and_fia_graph_tasks());

  int32_t step = 0;
  for (uint32_t batch_size : {3, 5, 4, 7, 3, 5}) {
    SCOPED_TRACE(step);
    reset_sequences();
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(batch_size);
    for (uint32_t row = 0; row < batch_size; ++row) {
      prompts.emplace_back(7 + step + row, 10 + step);
    }
    auto batch =
        create_decode_batch_with_prompts(prompts, /*token_seed=*/100 + step);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    populate_query_start_loc(input.input_params);
    input.input_params.meta.batch_id = 0;
    // Use different live conv-cache rows on every step, including when a graph
    // slot/bucket is reused. Row 0 remains reserved for graph padding.
    input.input_params.embedding.linear_state_ids.clear();
    for (uint32_t row = 0; row < batch_size; ++row) {
      input.input_params.embedding.linear_state_ids.emplace_back(
          1 + step * 8 + static_cast<int32_t>(row));
    }
    input.input_params.embedding.linear_state_indices =
        torch::tensor(input.input_params.embedding.linear_state_ids,
                      torch::dtype(torch::kInt32).device(*device_));
    input.input_params.graph.input_tokens_override = input.token_ids;

    auto kv_eager = clone_kv_caches(kv_graph);
    executor.prepare_graph_input(
        input.token_ids, input.positions, kv_graph, input.input_params);

    const auto expected = model_->forward(
        input.token_ids, input.positions, kv_eager, input.input_params);
    // Test-only discriminator: prepared replay must use the already copied
    // positions. A full update would read 255 and disagree with eager. Host
    // metadata stays unchanged, as in the production prepare-to-replay path.
    input.positions.fill_(kMaxSeqLen - 1);
    // This fixture has no Worker's metadata_ready_event producer stream.
    torch::npu::synchronize();
    const auto actual = executor.run(
        input.token_ids, input.positions, kv_graph, input.input_params);

    EXPECT_EQ(model_->capture_forward_count(), 4);
    EXPECT_TRUE(torch::allclose(expected.hidden_states.to(torch::kFloat32),
                                actual.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));
    // Wrong host cache indices can preserve the output shape while modifying
    // another request's state. Check all live and unrelated rows, excluding
    // the reserved padding row.
    EXPECT_TRUE(torch::equal(
        kv_eager[0].get_conv_cache().narrow(0, 1, kNumBlocks - 1),
        kv_graph[0].get_conv_cache().narrow(0, 1, kNumBlocks - 1)));
    ++step;
  }
}

TEST_F(AclGraphTaskUpdateTest, DcpReplayUpdatesZeroShardAcrossBlockBoundary) {
  options_.world_size(2).dp_size(1).node_rank(1);
  MirroredDcpProcessGroup dcp_group(*device_);
  model_ = std::make_unique<HybridConv1dMockLM>(model_args_,
                                                *device_,
                                                /*enable_fia_decode=*/true,
                                                /*attention_repetitions=*/1,
                                                &dcp_group);
  auto make_input = [&](size_t prompt_size, int32_t token_seed) {
    auto batch = create_decode_batch_with_prompts(
        {std::vector<int32_t>(prompt_size, token_seed)}, token_seed);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    populate_query_start_loc(input.input_params);
    return input;
  };

  auto capture_input = make_input(/*prompt_size=*/127, /*token_seed=*/200);
  auto kv_graph = create_hybrid_kv_caches();
  auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  graph_exec->run(capture_input.token_ids,
                  capture_input.positions,
                  kv_graph,
                  capture_input.input_params);

  reset_sequences();
  auto replay_input = make_input(/*prompt_size=*/128, /*token_seed=*/300);
  auto kv_eager = clone_kv_caches(kv_graph);
  const ModelOutput graph_output = graph_exec->run(replay_input.token_ids,
                                                   replay_input.positions,
                                                   kv_graph,
                                                   replay_input.input_params);
  const ModelOutput eager_output = model_->forward(replay_input.token_ids,
                                                   replay_input.positions,
                                                   kv_eager,
                                                   replay_input.input_params);

  EXPECT_TRUE(torch::allclose(eager_output.hidden_states.to(torch::kFloat32),
                              graph_output.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2))
      << "DCP graph replay did not refresh rank-local KV length at 128/129";
}

TEST_F(AclGraphTaskUpdateTest,
       MultipleFiaInvocationsReplayWithoutCorruptingOutputs) {
  auto shared_workspace_model =
      std::make_unique<HybridConv1dMockLM>(model_args_,
                                           *device_,
                                           /*enable_fia_decode=*/true,
                                           /*attention_repetitions=*/2);
  auto batch = create_decode_batch(/*batch_size=*/2);
  ASSERT_FALSE(batch->empty());

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, kDtype);
  populate_query_start_loc(forward_input.input_params);

  auto kv_eager = create_hybrid_kv_caches();
  auto eager_out =
      shared_workspace_model->forward({forward_input.token_ids},
                                      {forward_input.positions},
                                      kv_eager,
                                      {forward_input.input_params});

  auto kv_graph = create_hybrid_kv_caches();
  auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
      shared_workspace_model.get(), model_args_, *device_, options_);
  auto graph_out = graph_exec->run({forward_input.token_ids},
                                   {forward_input.positions},
                                   kv_graph,
                                   {forward_input.input_params});

  EXPECT_EQ(shared_workspace_model->fia_graph_task_count(), 2);
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                              graph_out.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2))
      << "Shared-workspace FIA capture/replay must match eager, max_abs_diff="
      << (eager_out.hidden_states.to(torch::kFloat32) -
          graph_out.hidden_states.to(torch::kFloat32))
             .abs()
             .max()
             .item<float>();
  // The second layer consumes the first layer's output. Refresh both tasks on
  // replay.
  forward_input.token_ids.add_(1);
  forward_input.positions.add_(1);
  kv_eager = clone_kv_caches(kv_graph);
  eager_out = shared_workspace_model->forward(forward_input.token_ids,
                                              forward_input.positions,
                                              kv_eager,
                                              forward_input.input_params);
  graph_out = graph_exec->run(forward_input.token_ids,
                              forward_input.positions,
                              kv_graph,
                              forward_input.input_params);
  EXPECT_EQ(shared_workspace_model->capture_forward_count(), 1);
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                              graph_out.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2));
}

TEST_F(AclGraphTaskUpdateTest,
       NonQwenDefaultAttentionKeepsPagedAttentionInEagerAndGraph) {
  ModelArgs non_qwen_args = model_args_;
  non_qwen_args.model_type("minimax_m2");
  non_qwen_args.dtype("bfloat16");
  auto non_qwen_model = std::make_unique<HybridConv1dMockLM>(
      non_qwen_args, *device_, /*enable_fia_decode=*/false);

  auto batch = create_decode_batch(/*batch_size=*/2);
  ASSERT_FALSE(batch->empty());
  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   non_qwen_args);
  forward_input = forward_input.to(*device_, kDtype);
  populate_query_start_loc(forward_input.input_params);

  auto kv_eager = create_hybrid_kv_caches();
  auto eager_out = non_qwen_model->forward({forward_input.token_ids},
                                           {forward_input.positions},
                                           kv_eager,
                                           {forward_input.input_params});

  auto kv_graph = create_hybrid_kv_caches();
  auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
      non_qwen_model.get(), non_qwen_args, *device_, options_);
  auto graph_out = graph_exec->run({forward_input.token_ids},
                                   {forward_input.positions},
                                   kv_graph,
                                   {forward_input.input_params});

  EXPECT_TRUE(non_qwen_model->saw_causal_conv_graph_task());
  EXPECT_FALSE(non_qwen_model->saw_fia_graph_task());
  EXPECT_EQ(eager_out.hidden_states.sizes(), graph_out.hidden_states.sizes());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                              graph_out.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2))
      << "Non-Qwen default Attention must keep PA eager/graph behavior, "
      << "max_abs_diff="
      << (eager_out.hidden_states.to(torch::kFloat32) -
          graph_out.hidden_states.to(torch::kFloat32))
             .abs()
             .max()
             .item<float>();
}

TEST_F(AclGraphTaskUpdateTest, PlainPagedAttentionReusesPreparedDecodeInputs) {
  for (const bool double_buffer : {false, true}) {
    ExecutionConfig::get_instance().enable_graph_double_buffer(double_buffer);
    ModelArgs plain_args = model_args_;
    plain_args.model_type("test_attention_model");
    plain_args.layer_types({"full_attention", "full_attention"});
    auto pa_model = std::make_unique<HybridConv1dMockLM>(
        plain_args, *device_, /*enable_fia_decode=*/false);
    pa_model->use_plain_attention();
    auto kv_eager = create_hybrid_kv_caches();
    auto kv_graph = create_hybrid_kv_caches();
    kv_eager[0] = KVCache();
    kv_graph[0] = KVCache();
    auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
        pa_model.get(), plain_args, *device_, options_);
    const int32_t slot_count = double_buffer ? 2 : 1;
    auto make_input = [&](uint32_t batch_size, int32_t context_length) {
      reset_sequences();
      auto batch = create_decode_batch(batch_size);
      ForwardInput input =
          batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                       /*min_decoding_bach_size=*/0,
                                       plain_args);
      input = input.to(*device_, kDtype);
      torch::Tensor blocks =
          input.input_params.attention.device.block_tables.to(torch::kCPU)
              .contiguous();
      std::vector<int32_t> lengths(batch_size);
      std::vector<int64_t> slots(batch_size);
      std::vector<int64_t> positions(batch_size);
      for (uint32_t row = 0; row < batch_size; ++row) {
        lengths[row] = context_length - static_cast<int32_t>(row % 2);
        positions[row] = lengths[row] - 1;
        slots[row] = blocks[row][positions[row] / kBlockSize].item<int32_t>() *
                         kBlockSize +
                     positions[row] % kBlockSize;
      }
      input.positions.copy_(
          torch::tensor(positions, torch::kInt64).to(*device_));
      input.input_params.attention.host.kv_seq_lens = lengths;
      input.input_params.attention.device.kv_seq_lens.copy_(
          torch::tensor(lengths, torch::kInt32).to(*device_));
      input.input_params.attention.device.new_cache_slots.copy_(
          torch::tensor(slots, torch::kInt64).to(*device_));
      input.input_params.meta.kv_max_seq_len = context_length;
      return input;
    };
    // Populate both slots and two token buckets, then replay with changing
    // real batch sizes, KV lengths and token data without another capture.
    for (const uint32_t batch_size : {3, 7}) {
      for (int32_t slot = 0; slot < slot_count; ++slot) {
        auto input = make_input(batch_size, /*context_length=*/16);
        (void)pa_model->forward(
            input.token_ids, input.positions, kv_eager, input.input_params);
        (void)graph_exec->run(
            input.token_ids, input.positions, kv_graph, input.input_params);
      }
    }
    int32_t step = 0;
    for (const uint32_t batch_size : {3, 4, 7, 8}) {
      const int32_t context_length = step % 2 == 0 ? 129 : 17;
      auto input = make_input(batch_size, context_length);
      torch::Tensor expected_positions = input.positions.clone();
      graph_exec->prepare_graph_input(
          input.token_ids, input.positions, kv_graph, input.input_params);
      ++step;

      if (double_buffer) {
        // Preparation takes a snapshot. Reusing the source after that copy
        // must not overwrite the persistent positions during replay.
        input.positions.add_(32);
      }
      input.input_params.graph.input_tokens_override = input.token_ids + 5;
      auto expected =
          pa_model->forward(input.input_params.graph.input_tokens_override,
                            expected_positions,
                            kv_eager,
                            input.input_params);
      auto actual = graph_exec->run(
          input.token_ids, input.positions, kv_graph, input.input_params);
      ASSERT_TRUE(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                                  expected.hidden_states.to(torch::kFloat32),
                                  /*rtol=*/1e-2,
                                  /*atol=*/1e-2))
          << "double_buffer=" << double_buffer << ", batch=" << batch_size
          << ", step=" << step;
      ASSERT_EQ(pa_model->capture_forward_count(), 2 * slot_count);
    }
    EXPECT_TRUE(pa_model->saw_paged_attention_graph_task());
    EXPECT_FALSE(pa_model->saw_causal_conv_graph_task());
    EXPECT_FALSE(pa_model->saw_fia_graph_task());
  }
}

TEST_F(AclGraphTaskUpdateTest,
       Qwen35OptOutKeepsPagedAttentionForExpandedSpecVerify) {
  constexpr int32_t kNumSequences = 2;
  constexpr int32_t kNumSpecTokens = 4;
  auto pa_model = std::make_unique<HybridConv1dMockLM>(
      model_args_, *device_, /*enable_fia_decode=*/false);

  auto batch = create_decode_batch(/*batch_size=*/kNumSequences);
  ASSERT_FALSE(batch->empty());
  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, kDtype);
  setup_spec_verify_input(forward_input, kNumSequences, kNumSpecTokens);

  auto kv_eager = create_hybrid_kv_caches();
  auto eager_out = pa_model->forward(forward_input.token_ids,
                                     forward_input.positions,
                                     kv_eager,
                                     forward_input.input_params);

  auto kv_graph = create_hybrid_kv_caches();
  auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
      pa_model.get(), model_args_, *device_, options_);
  auto graph_out = graph_exec->run(forward_input.token_ids,
                                   forward_input.positions,
                                   kv_graph,
                                   forward_input.input_params);

  EXPECT_TRUE(pa_model->saw_causal_conv_graph_task());
  EXPECT_FALSE(pa_model->saw_fia_graph_task());
  EXPECT_TRUE(pa_model->saw_paged_attention_graph_task());
  EXPECT_EQ(eager_out.hidden_states.sizes(), graph_out.hidden_states.sizes());
  EXPECT_TRUE(torch::isfinite(eager_out.hidden_states).all().item<bool>());
  EXPECT_TRUE(torch::isfinite(graph_out.hidden_states).all().item<bool>());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                              graph_out.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2));
}

TEST_F(AclGraphTaskUpdateTest, SpecVerifyTokenUpdateWritesEachSequence) {
  constexpr int32_t kNumSequences = 2;
  constexpr int32_t kFirstAnchor = 50;
  constexpr int32_t kSecondAnchor = 60;
  constexpr uint32_t kPaddingTokens = 2;
  const auto token_options = torch::dtype(torch::kInt32).device(*device_);
  const auto draft_options = torch::dtype(torch::kInt64).device(*device_);
  npu::GraphPersistentParam persistent_param(model_args_, *device_, options_);

  for (const int32_t spec_width : {3, 6}) {
    SCOPED_TRACE(spec_width);
    const bool has_specialization =
        kernel::npu::tilelang::has_spec_verify_token_update_specialization(
            spec_width);
    ASSERT_EQ(has_specialization, spec_width == 6);
    const uint32_t actual_num_tokens =
        static_cast<uint32_t>(kNumSequences * spec_width);
    const uint32_t padded_num_tokens = actual_num_tokens + kPaddingTokens;
    std::vector<int32_t> skeleton_tokens(actual_num_tokens, 0);
    skeleton_tokens[0] = kFirstAnchor;
    skeleton_tokens[spec_width] = kSecondAnchor;

    ModelInputParams params;
    params.is_spec_verify = true;
    params.meta.batch_forward_type =
        BatchForwardType(BatchForwardType::CHUNKED_PREFILL);
    params.meta.num_sequences = kNumSequences;
    params.meta.q_max_seq_len = spec_width;
    params.graph.input_tokens_override =
        torch::tensor(skeleton_tokens, token_options);
    auto& draft_tokens = params.graph.spec_verify_draft_token_sources;
    draft_tokens.reserve(spec_width - 1);

    std::vector<int32_t> expected_tokens = skeleton_tokens;
    expected_tokens.resize(padded_num_tokens, 0);
    for (int32_t column = 1; column < spec_width; ++column) {
      const int32_t first_proposal = 100 + column;
      const int32_t second_proposal = 200 + column;
      draft_tokens.emplace_back(
          torch::tensor({first_proposal, second_proposal}, draft_options));
      expected_tokens[column] = first_proposal;
      expected_tokens[spec_width + column] = second_proposal;
    }

    const auto graph_tokens =
        persistent_param.persistent_tokens(padded_num_tokens);
    graph_tokens.fill_(-1);
    persistent_param.update_tokens(params.graph.input_tokens_override,
                                   params,
                                   actual_num_tokens,
                                   padded_num_tokens);
    EXPECT_TRUE(torch::equal(graph_tokens.cpu(),
                             torch::tensor(expected_tokens, torch::kInt32)));
  }
}

TEST_F(AclGraphTaskUpdateTest,
       PagedAttentionSpecVerifyUpdatesLengthsWithoutRecapturing) {
  ExecutionConfig::get_instance().enable_fia_decode(false);
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(true);
  for (const int32_t spec_width : std::vector<int32_t>{3, 6}) {
    SCOPED_TRACE("spec_width=" + std::to_string(spec_width));
    reset_sequences();
    auto pa_model = std::make_unique<HybridConv1dMockLM>(
        model_args_, *device_, /*enable_fia_decode=*/false);
    auto batch = create_decode_batch(/*batch_size=*/1);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    input.input_params.attention.host.block_tables =
        torch::tensor({{0, 1}}, torch::kInt32);
    input.input_params.attention.device.block_tables =
        input.input_params.attention.host.block_tables.to(*device_);
    setup_spec_verify_input(input, /*num_sequences=*/1, spec_width);
    constexpr int32_t kAnchorToken = 50;
    input.token_ids.fill_(kAnchorToken);
    input.input_params.graph.input_tokens_override = input.token_ids;
    input.input_params.graph.spec_verify_source_addresses_stable = true;
    auto graph_cache = create_hybrid_kv_caches();
    auto executor = std::make_unique<npu::AclGraphExecutorImpl>(
        pa_model.get(), model_args_, *device_, options_);
    auto& params = input.input_params;
    const auto draft_options = torch::dtype(torch::kInt64).device(*device_);
    int32_t replay_index = 0;
    for (const int32_t context_length : {16, 127, 128, 129, 248, 16}) {
      SCOPED_TRACE("context_length=" + std::to_string(context_length));
      std::vector<int32_t> lengths;
      std::vector<int32_t> slots;
      std::vector<int32_t> positions;
      lengths.reserve(spec_width);
      slots.reserve(spec_width);
      positions.reserve(spec_width);
      for (int32_t token = 0; token < spec_width; ++token) {
        lengths.emplace_back(context_length + token + 1);
        slots.emplace_back(context_length + token);
        positions.emplace_back(context_length + token);
      }
      params.attention.host.kv_seq_lens = {context_length};
      params.attention.device.kv_seq_lens.copy_(
          torch::tensor({context_length}, torch::kInt32));
      params.meta.kv_max_seq_len = lengths.back();
      params.graph.expanded_kv_seq_lens_vec = lengths;
      params.graph.expanded_kv_seq_lens.copy_(
          torch::tensor(lengths, torch::kInt32));
      layer::ExpandedDecodeMetadataBuilder::populate_expanded_layout(
          params,
          params.graph.expanded_kv_seq_lens,
          params.graph.expanded_block_tables,
          lengths,
          kBlockSize);
      params.attention.host.new_cache_slots = slots;
      params.attention.device.new_cache_slots.copy_(
          torch::tensor(slots, torch::kInt32));
      input.positions.copy_(torch::tensor(positions, torch::kInt32));
      const int32_t accepted = context_length % 2 == 0 ? 1 : spec_width;
      params.num_accepted_tokens_host = {accepted};
      params.num_accepted_tokens.fill_(accepted);
      // The worker can leave proposal columns to be materialized by replay.
      // Keep the skeleton and source addresses stable but change the proposals.
      auto& draft_tokens = params.graph.spec_verify_draft_token_sources;
      draft_tokens.clear();
      draft_tokens.reserve(spec_width - 1);
      std::vector<int32_t> expected_tokens;
      expected_tokens.reserve(spec_width);
      expected_tokens.emplace_back(kAnchorToken);
      for (int32_t column = 1; column < spec_width; ++column) {
        const int32_t proposal = 100 + replay_index * spec_width + column;
        draft_tokens.emplace_back(torch::full({1}, proposal, draft_options));
        expected_tokens.emplace_back(proposal);
      }
      ++replay_index;
      // Both runs start with identical recurrent and KV states. Compare the
      // full attention output and accepted-token state transition together.
      auto eager_cache = clone_kv_caches(graph_cache);
      const auto actual =
          executor->run(input.token_ids, input.positions, graph_cache, params);
      const auto expected = pa_model->forward(
          torch::tensor(expected_tokens, input.token_ids.options()),
          input.positions,
          eager_cache,
          params);
      ASSERT_TRUE(pa_model->saw_paged_attention_graph_task());
      ASSERT_EQ(pa_model->capture_forward_count(), 1)
          << "KV length changes must update the PA task, not capture a variant";
      ASSERT_TRUE(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                                  expected.hidden_states.to(torch::kFloat32),
                                  /*rtol=*/1e-2,
                                  /*atol=*/1e-2));
      for (size_t layer = 0; layer < graph_cache.size(); ++layer) {
        const auto actual_states = graph_cache[layer].get_cache_tensors();
        const auto expected_states = eager_cache[layer].get_cache_tensors();
        ASSERT_EQ(actual_states.size(), expected_states.size());
        for (size_t state = 0; state < actual_states.size(); ++state) {
          ASSERT_TRUE(
              torch::allclose(actual_states[state].tensor.to(torch::kFloat32),
                              expected_states[state].tensor.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2))
              << "layer=" << layer << ", state=" << state;
        }
      }
    }
  }
}

TEST_F(AclGraphTaskUpdateTest, PaddingBatchDoesNotPolluteRealSequences) {
  expect_fia_padding_replay_matches_eager(
      /*capture_batch_size=*/4, /*replay_batch_size=*/3, /*expected_bucket=*/4);
}

TEST_F(AclGraphTaskUpdateTest, FiaPaddingReplaysAcrossBucketThirtyTwo) {
  expect_fia_padding_replay_matches_eager(/*capture_batch_size=*/17,
                                          /*replay_batch_size=*/17,
                                          /*expected_bucket=*/32);
}

TEST_F(AclGraphTaskUpdateTest,
       FiaSpecVerifyDeclinesStaticPrepareAndReplaysDynamically) {
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(true);

  for (const int32_t spec_width : std::vector<int32_t>{5}) {
    SCOPED_TRACE("spec_width=" + std::to_string(spec_width));
    reset_sequences();
    auto fia_model =
        std::make_unique<HybridConv1dMockLM>(model_args_, *device_);
    auto batch = create_decode_batch(/*batch_size=*/1);
    ASSERT_FALSE(batch->empty());

    auto forward_input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    forward_input = forward_input.to(*device_, kDtype);
    setup_spec_verify_input(forward_input, /*num_sequences=*/1, spec_width);
    forward_input.input_params.graph.input_tokens_override =
        forward_input.token_ids;
    forward_input.input_params.graph.spec_verify_source_addresses_stable = true;
    forward_input.input_params.meta.is_graph_warmup = true;

    auto kv_graph = create_hybrid_kv_caches();
    auto graph_exec = std::make_unique<npu::AclGraphExecutorImpl>(
        fia_model.get(), model_args_, *device_, options_);
    graph_exec->run(forward_input.token_ids,
                    forward_input.positions,
                    kv_graph,
                    forward_input.input_params);
    ASSERT_TRUE(fia_model->saw_causal_conv_and_fia_graph_tasks());

    auto kv_eager = clone_kv_caches(kv_graph);
    forward_input.input_params.meta.is_graph_warmup = false;
    const auto& expanded_kv_seq_lens =
        forward_input.input_params.graph.expanded_kv_seq_lens_vec;
    ASSERT_EQ(expanded_kv_seq_lens.size(), static_cast<size_t>(spec_width));
    const SpecVerifyGraphTaskSignal signal{
        .linear_state_id =
            forward_input.input_params.embedding.linear_state_ids.front(),
        .num_accepted_tokens =
            forward_input.input_params.num_accepted_tokens_host.front(),
        .spec_width = spec_width,
        .block_table_width =
            forward_input.input_params.attention.device.block_tables.size(1),
        .base_kv_seq_len = expanded_kv_seq_lens.front(),
        .max_kv_seq_len = expanded_kv_seq_lens.back(),
    };

    Stream signal_stream(*device_);
    EXPECT_FALSE(
        graph_exec->prepare_static_mtp_graph_tasks(signal, signal_stream));
    forward_input.token_ids.add_(1);
    auto graph_out = graph_exec->run(forward_input.token_ids,
                                     forward_input.positions,
                                     kv_graph,
                                     forward_input.input_params);
    auto eager_out = fia_model->forward(forward_input.token_ids,
                                        forward_input.positions,
                                        kv_eager,
                                        forward_input.input_params);

    EXPECT_EQ(eager_out.hidden_states.sizes(), graph_out.hidden_states.sizes());
    EXPECT_TRUE(torch::allclose(eager_out.hidden_states.to(torch::kFloat32),
                                graph_out.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2))
        << "Dynamic MTP FIA task update must match eager replay, max_abs_diff="
        << (eager_out.hidden_states.to(torch::kFloat32) -
            graph_out.hidden_states.to(torch::kFloat32))
               .abs()
               .max()
               .item<float>();
  }
}

TEST_F(AclGraphTaskUpdateTest,
       ReusesMtpGraphAcrossAcceptedLengthsAndStateSlots) {
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(true);
  ExecutionConfig::get_instance().enable_fia_decode(false);
  model_ = std::make_unique<HybridConv1dMockLM>(
      model_args_, *device_, /*enable_fia_decode=*/false);
  constexpr int32_t kSpecWidth = 5;
  auto batch = create_decode_batch(/*batch_size=*/1);
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, kDtype);
  setup_spec_verify_input(input, /*num_sequences=*/1, kSpecWidth);
  input.input_params.graph.input_tokens_override = input.token_ids;
  input.input_params.graph.spec_verify_source_addresses_stable = true;
  auto kv_graph = create_hybrid_kv_caches(/*num_speculative_tokens=*/4);
  auto executor = std::make_unique<npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  executor->run(input.token_ids, input.positions, kv_graph, input.input_params);
  ASSERT_EQ(model_->capture_forward_count(), 1);

  Stream signal_stream;
  for (int32_t iteration = 0; iteration < 4; ++iteration) {
    const int32_t state_id = 1 + iteration / 2;
    const int32_t accepted_tokens = iteration % 2 == 0 ? 1 : kSpecWidth;
    SCOPED_TRACE("iteration=" + std::to_string(iteration));
    input.token_ids.add_(1);
    input.input_params.embedding.linear_state_ids = {state_id};
    input.input_params.embedding.linear_state_read_ids = {state_id};
    input.input_params.embedding.linear_state_indices.fill_(state_id);
    input.input_params.embedding.linear_state_read_indices.fill_(state_id);
    input.input_params.num_accepted_tokens_host = {accepted_tokens};
    input.input_params.num_accepted_tokens.fill_(accepted_tokens);
    input.input_params.graph.spec_verify_static_graph_tasks_prepared = false;

    auto kv_eager = clone_kv_caches(kv_graph);
    auto output = executor->run(
        input.token_ids, input.positions, kv_graph, input.input_params);
    auto expected = model_->forward(
        input.token_ids, input.positions, kv_eager, input.input_params);
    ASSERT_TRUE(torch::allclose(output.hidden_states.to(torch::kFloat32),
                                expected.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));
    ASSERT_TRUE(
        torch::allclose(kv_graph[0].get_conv_cache().to(torch::kFloat32),
                        kv_eager[0].get_conv_cache().to(torch::kFloat32),
                        /*rtol=*/1e-2,
                        /*atol=*/1e-2));
    ASSERT_EQ(model_->capture_forward_count(), 1);

    const auto& lengths = input.input_params.graph.expanded_kv_seq_lens_vec;
    SpecVerifyGraphTaskSignal signal{
        .linear_state_id = state_id,
        .num_accepted_tokens = accepted_tokens,
        .spec_width = kSpecWidth,
        .block_table_width =
            input.input_params.attention.device.block_tables.size(1),
        .base_kv_seq_len = lengths.front(),
        .max_kv_seq_len = lengths.back(),
    };
    SpecVerifyGraphTaskSignal wrong_signal = signal;
    ++wrong_signal.num_accepted_tokens;
    EXPECT_FALSE(
        executor->prepare_static_mtp_graph_tasks(wrong_signal, signal_stream));
    wrong_signal = signal;
    ++wrong_signal.linear_state_id;
    EXPECT_FALSE(
        executor->prepare_static_mtp_graph_tasks(wrong_signal, signal_stream));
    ASSERT_TRUE(
        executor->prepare_static_mtp_graph_tasks(signal, signal_stream));
    input.input_params.graph.spec_verify_static_graph_tasks_prepared = true;
    kv_eager = clone_kv_caches(kv_graph);
    output = executor->run(
        input.token_ids, input.positions, kv_graph, input.input_params);
    expected = model_->forward(
        input.token_ids, input.positions, kv_eager, input.input_params);
    ASSERT_TRUE(torch::allclose(output.hidden_states.to(torch::kFloat32),
                                expected.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));
    ASSERT_TRUE(
        torch::allclose(kv_graph[0].get_conv_cache().to(torch::kFloat32),
                        kv_eager[0].get_conv_cache().to(torch::kFloat32),
                        /*rtol=*/1e-2,
                        /*atol=*/1e-2));
    ASSERT_EQ(model_->capture_forward_count(), 1);
  }
}

TEST_F(AclGraphTaskUpdateTest, StaticMtpPrepareRejectsUnsupportedWidth) {
  ExecutionConfig::get_instance().enable_fia_decode(false);
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(true);
  model_ = std::make_unique<HybridConv1dMockLM>(
      model_args_, *device_, /*enable_fia_decode=*/false);
  auto batch = create_decode_batch(/*batch_size=*/1);
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, kDtype);
  setup_spec_verify_input(input, /*num_sequences=*/1, /*num_spec_tokens=*/3);
  input.input_params.graph.input_tokens_override = input.token_ids;
  input.input_params.graph.spec_verify_source_addresses_stable = true;
  auto graph_cache = create_hybrid_kv_caches();
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);
  executor.run(
      input.token_ids, input.positions, graph_cache, input.input_params);
  ASSERT_EQ(model_->capture_forward_count(), 1);
  const auto& params = input.input_params;
  const SpecVerifyGraphTaskSignal signal{
      .linear_state_id = params.embedding.linear_state_ids.front(),
      .num_accepted_tokens = params.num_accepted_tokens_host.front(),
      .spec_width = 3,
      .block_table_width = params.attention.device.block_tables.size(1),
      .base_kv_seq_len = params.graph.expanded_kv_seq_lens_vec.front(),
      .max_kv_seq_len = params.graph.expanded_kv_seq_lens_vec.back(),
  };
  EXPECT_FALSE(
      executor.prepare_static_mtp_graph_tasks(signal, Stream(*device_)));
  input.token_ids.add_(1);
  auto eager_cache = clone_kv_caches(graph_cache);
  const auto actual =
      executor.run(input.token_ids, input.positions, graph_cache, params);
  const auto expected =
      model_->forward(input.token_ids, input.positions, eager_cache, params);
  EXPECT_TRUE(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                              expected.hidden_states.to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-2));
  EXPECT_EQ(model_->capture_forward_count(), 1);
}

TEST_F(AclGraphTaskUpdateTest, AtbWorkspaceReusesBucketsAndIsolatesSlots) {
  constexpr uint64_t kMiB = 1024 * 1024;
  ExecutionConfig::get_instance().enable_graph_double_buffer(true);
  model_->enable_atb_workspace();
  // Empty caches keep FIA workspace allocations out of this ATB scratch test.
  std::vector<KVCache> kv_graph;
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);

  // Capture buckets 4, 8 and 16 in both slots, then replay every live graph
  // after both slot workspaces have grown and eager scratch has been replaced.
  int32_t step = 0;
  for (uint32_t batch_size : {3, 3, 5, 5, 9, 9, 3, 3, 5, 5, 9, 9}) {
    SCOPED_TRACE(step);
    reset_sequences();
    auto batch = create_decode_batch(batch_size, /*token_seed=*/100 + step);
    auto input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    input = input.to(*device_, kDtype);
    populate_query_start_loc(input.input_params);
    std::vector<KVCache> kv_eager;
    const auto actual = executor.run(
        input.token_ids, input.positions, kv_graph, input.input_params);
    const auto expected = model_->forward(
        input.token_ids, input.positions, kv_eager, input.input_params);
    ASSERT_TRUE(torch::allclose(actual.hidden_states.to(torch::kFloat32),
                                expected.hidden_states.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/1e-2));
    ++step;
  }
  ASSERT_EQ(model_->capture_forward_count(), 6);
  const auto& scratch = model_->captured_scratch();
  ASSERT_EQ(scratch.size(), 6);
  for (size_t slot = 0; slot < 2; ++slot) {
    EXPECT_NE(scratch[slot][0], scratch[slot][1]);
    // Bucket 8 reuses the allocation made by bucket 4. Bucket 16 grows once,
    // while the smaller allocation stays alive for the earlier graphs.
    EXPECT_EQ(scratch[slot + 2][0], scratch[slot][1]);
    EXPECT_EQ(scratch[slot + 2][1], scratch[slot][1]);
    EXPECT_EQ(scratch[slot + 4][0], scratch[slot][1]);
    EXPECT_NE(scratch[slot + 4][1], scratch[slot][1]);
  }
  // Check every retained generation while graphs in both slots are alive.
  // Output equality alone cannot detect accidental sharing between slots.
  const std::array<std::array<void*, 3>, 2> slot_addresses = {{
      {scratch[0][0], scratch[0][1], scratch[4][1]},
      {scratch[1][0], scratch[1][1], scratch[5][1]},
  }};
  const std::array<uint64_t, 3> generation_bytes = {128, kMiB, 2 * kMiB};
  for (size_t first_generation = 0; first_generation < 3; ++first_generation) {
    const uintptr_t first =
        reinterpret_cast<uintptr_t>(slot_addresses[0][first_generation]);
    for (size_t second_generation = 0; second_generation < 3;
         ++second_generation) {
      const uintptr_t second =
          reinterpret_cast<uintptr_t>(slot_addresses[1][second_generation]);
      EXPECT_TRUE(first + generation_bytes[first_generation] <= second ||
                  second + generation_bytes[second_generation] <= first);
    }
  }
}

// Exercise real NPUGraph allocation/replay: growth within one capture must
// retain previous scratch, and a second graph/eager growth must not replace it.
TEST(AtbGraphWorkspaceTest, PreservesScratchAcrossGrowthAndSeparateGraphs) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);
  AtbWorkspace workspace(device);
  AtbGraphWorkspace first_workspace(device);
  AtbGraphWorkspace second_workspace(device);
  c10_npu::NPUGraph first_graph;
  c10_npu::NPUGraph second_graph;
  const auto original_stream = c10_npu::getCurrentNPUStream();
  const auto capture_stream =
      c10_npu::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  torch::Tensor first_output = torch::zeros({128}, options);
  torch::Tensor grown_output = torch::zeros({4096}, options);
  torch::Tensor second_output = torch::zeros({4096}, options);
  torch::npu::synchronize();
  c10_npu::setCurrentNPUStream(capture_stream);
  first_graph.capture_begin();
  {
    AtbGraphWorkspace::Scope scope(first_workspace);
    EXPECT_EQ(workspace.get_workspace_buffer(0), nullptr);
    torch::Tensor small =
        torch::from_blob(workspace.get_workspace_buffer(128), {128}, options);
    small.fill_(7);
    first_output.copy_(small);
    torch::Tensor large =
        torch::from_blob(workspace.get_workspace_buffer(4096), {4096}, options);
    large.fill_(13);
    grown_output.copy_(large);
    EXPECT_EQ(workspace.get_workspace_buffer(0), nullptr);
    EXPECT_EQ(workspace.get_workspace_buffer(4096), large.data_ptr());
  }
  first_graph.capture_end();
  second_graph.capture_begin();
  {
    AtbGraphWorkspace::Scope scope(second_workspace);
    torch::Tensor scratch =
        torch::from_blob(workspace.get_workspace_buffer(4096), {4096}, options);
    scratch.fill_(21);
    second_output.copy_(scratch);
  }
  second_graph.capture_end();
  ASSERT_EQ(aclrtSynchronizeStream(capture_stream.stream()), ACL_SUCCESS);
  // Allocate on the eager path after both captures, then replay both graphs.
  workspace.get_workspace_buffer(8192);
  first_output.zero_();
  grown_output.zero_();
  second_output.zero_();
  first_graph.replay();
  second_graph.replay();
  ASSERT_EQ(aclrtSynchronizeStream(capture_stream.stream()), ACL_SUCCESS);
  c10_npu::setCurrentNPUStream(original_stream);
  EXPECT_TRUE(
      torch::equal(first_output.cpu(), torch::full({128}, 7, torch::kUInt8)));
  EXPECT_TRUE(
      torch::equal(grown_output.cpu(), torch::full({4096}, 13, torch::kUInt8)));
  EXPECT_TRUE(torch::equal(second_output.cpu(),
                           torch::full({4096}, 21, torch::kUInt8)));
}

// Slowly increasing layer scratch must not retain one almost-identical
// allocation per layer. Measure actual allocator bytes, including its padding.
TEST(AtbGraphWorkspaceTest, BoundsRetainedMemoryForSmallGrowth) {
  constexpr int64_t kMiB = 1024 * 1024;
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);
  AtbWorkspace workspace(device);
  AtbGraphWorkspace graph_workspace(device);
  c10_npu::NPUGraph graph;
  const auto original_stream = c10_npu::getCurrentNPUStream();
  const auto capture_stream =
      c10_npu::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  torch::Tensor output = torch::zeros({1}, options);
  torch::npu::synchronize();
  c10_npu::setCurrentNPUStream(capture_stream);
  graph.capture_begin();
  const auto before = c10_npu::NPUCachingAllocator::getDeviceStats(0);
  {
    AtbGraphWorkspace::Scope scope(graph_workspace);
    void* address = nullptr;
    for (int64_t bytes = kMiB; bytes <= kMiB + 64; ++bytes) {
      address = workspace.get_workspace_buffer(bytes);
    }
    torch::Tensor scratch = torch::from_blob(address, {1}, options);
    scratch.fill_(17);
    output.copy_(scratch);
  }
  graph.capture_end();
  EXPECT_EQ(aclrtSynchronizeStream(capture_stream.stream()), ACL_SUCCESS);
  const auto after = c10_npu::NPUCachingAllocator::getDeviceStats(0);
  const size_t aggregate =
      static_cast<size_t>(c10_npu::NPUCachingAllocator::StatType::AGGREGATE);
  const int64_t retained_bytes = after.allocated_bytes[aggregate].current -
                                 before.allocated_bytes[aggregate].current;
  RecordProperty("retained_workspace_bytes", retained_bytes);
  // The largest request is about 1 MiB. Allow allocator padding, but reject
  // retaining about 65 MiB just because 65 layers requested slightly more.
  EXPECT_LE(retained_bytes, 8 * kMiB);
  graph.replay();
  EXPECT_EQ(aclrtSynchronizeStream(capture_stream.stream()), ACL_SUCCESS);
  c10_npu::setCurrentNPUStream(original_stream);
  EXPECT_TRUE(torch::equal(output.cpu(), torch::full({1}, 17, torch::kUInt8)));
}

}  // namespace xllm
