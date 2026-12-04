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

#include <acl/acl.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/block.h"
#include "core/framework/block/block_manager_impl.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/kv_cache/kv_cache_utils.h"
#include "core/framework/model/aux_hidden_capture.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model_context.h"
#include "core/framework/model_loader.h"
#include "core/framework/parallel_state/mapping_npu.h"
#include "core/framework/parallel_state/npu_dp_ep_padding.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/json_object_grammar.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/speculative/speculative_token_stats.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/npu/npu_lm_head_impl.h"
#include "core/layers/npu/npu_word_embedding_impl.h"
#include "core/layers/npu_torch/qwen3_next_attention.h"
#include "core/layers/npu_torch/qwen_dcp_attention.h"
#include "core/runtime/acl_graph_executor_impl.h"
#include "core/runtime/acl_graph_persistent_param.h"
#include "core/runtime/base_executor_impl.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/options.h"
#include "core/runtime/speculative_worker_impl.h"
#include "models/llm/deepseek_v4.h"
#include "tests/npu_test_environment.h"

// Global test environment for ACL graph executor tests
class AclGraphExecutorTestEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    xllm::testing::init_npu_test_runtime();

    // Initialize glog
    google::InitGoogleLogging("acl_graph_executor_test");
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
    LOG(INFO) << "AclGraphExecutorTestEnvironment TearDown completed.";

    xllm::testing::finalize_npu_test_runtime();
  }
};

// Register the global test environment
::testing::Environment* const test_env =
    ::testing::AddGlobalTestEnvironment(new AclGraphExecutorTestEnvironment);

#include "core/layers/npu/npu_deepseek_v2_decoder_layer_impl.h"

namespace xllm {

namespace {

// Drive both configured slots without inspecting the executor internals.
int32_t expected_graph_slot_count() {
  return ExecutionConfig::get_instance().enable_graph_double_buffer() ? 2 : 1;
}

class GraphConfigRestore final {
 public:
  GraphConfigRestore()
      : saved_(ExecutionConfig::get_instance()),
        saved_expert_parallel_degree_(
            EPLBConfig::get_instance().expert_parallel_degree()) {}
  ~GraphConfigRestore() {
    ExecutionConfig::get_instance() = saved_;
    EPLBConfig::get_instance().expert_parallel_degree(
        saved_expert_parallel_degree_);
  }

 private:
  ExecutionConfig saved_;
  int32_t saved_expert_parallel_degree_;
};

}  // namespace

TEST(DeepseekV4MetadataInputTest, KeepsOnlyDraftRegisteredBlockTables) {
  ModelInputParams target_input_params;
  target_input_params.multi_block_tables = {
      torch::tensor({{10}}, torch::kInt32),
      torch::tensor({{20}}, torch::kInt32)};

  ModelInputParams draft_input_params = target_input_params;
  deepseek_v4_clamp_multi_block_tables(
      draft_input_params, {{DSACacheType::SLIDING_WINDOW, 1, 128}});

  ASSERT_EQ(target_input_params.multi_block_tables.size(), 2);
  ASSERT_EQ(draft_input_params.multi_block_tables.size(), 1);
  EXPECT_TRUE(torch::equal(draft_input_params.multi_block_tables.front(),
                           target_input_params.multi_block_tables.front()));
  deepseek_v4_clamp_multi_block_tables(target_input_params,
                                       {{DSACacheType::SLIDING_WINDOW, 1, 128},
                                        {DSACacheType::TOKEN, 4, 512},
                                        {DSACacheType::TOKEN, 128, 16}});
  EXPECT_EQ(target_input_params.multi_block_tables[0].item<int32_t>(), 10);
  EXPECT_EQ(target_input_params.multi_block_tables[1].item<int32_t>(), 20);
}

TEST(QwenDcpAttentionMergeTest, IgnoresNonFiniteLseBeforeMax) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  const torch::Tensor partial_outputs =
      torch::tensor({nan, nan, infinity, -infinity, 3.0f, 9.0f})
          .reshape({3, 1, 1, 2});
  const torch::Tensor partial_lse =
      torch::tensor({nan, infinity, 1000.0f}).reshape({3, 1, 1, 1});

  const layer::detail::DcpAttentionResult result =
      layer::detail::merge_dcp_attention_shards(partial_outputs, partial_lse);

  EXPECT_TRUE(torch::equal(result.output,
                           torch::tensor({3.0f, 9.0f}).reshape({1, 1, 2})));
  EXPECT_TRUE(
      torch::equal(result.lse, torch::tensor({1000.0f}).reshape({1, 1})));
}

TEST(QwenDcpKvHeadReplicaTest, AcceptsCompatibleReplicaGroup) {
  EXPECT_FALSE(layer::validate_qwen_dcp_kv_head_replicas(
                   /*tp_size=*/4,
                   /*total_num_kv_heads=*/2,
                   /*num_kv_head_replicas=*/2,
                   /*dcp_size=*/2)
                   .has_value());
}

TEST(QwenDcpKvHeadReplicaTest, ReportsIncompatibleTopology) {
  const std::optional<std::string> error =
      layer::validate_qwen_dcp_kv_head_replicas(
          /*tp_size=*/4,
          /*total_num_kv_heads=*/4,
          /*num_kv_head_replicas=*/1,
          /*dcp_size=*/2);

  ASSERT_TRUE(error.has_value());
  EXPECT_EQ(*error,
            "Qwen DCP requires dcp_size to divide the replicated KV-head "
            "group (dcp_size=2, tp_size=4, total_num_kv_heads=4, "
            "num_kv_head_replicas=1)");
}

namespace {
const KVCache& first_full_attention_cache(
    const std::vector<KVCache>& kv_caches) {
  for (const auto& kv_cache : kv_caches) {
    if (!kv_cache.empty()) {
      auto k_cache = kv_cache.get_k_cache();
      if (k_cache.defined() && k_cache.numel() > 0) {
        return kv_cache;
      }
    }
  }
  LOG(FATAL) << "No full-attention KV cache found";
  std::abort();
}
}  // namespace

class SimpleCausalLM : public CausalLM {
 public:
  SimpleCausalLM(const ModelArgs& args, const torch::Device& device)
      : args_(args), device_(device) {
    // Initialize a simple linear layer for testing
    linear_ = register_module("linear",
                              torch::nn::Linear(torch::nn::LinearOptions(
                                  args.hidden_size(), args.hidden_size())));

    // Initialize token embedding table
    const int64_t vocab_size = std::max(args.vocab_size(), 1000L);
    token_embedding_table_ = register_parameter(
        "token_embedding",
        torch::randn({vocab_size, args.hidden_size()},
                     torch::dtype(torch::kFloat32).device(device)));

    // Initialize position embedding table
    const int64_t max_pos = args.max_position_embeddings();
    pos_embedding_table_ = register_parameter(
        "pos_embedding",
        torch::randn({max_pos, args.hidden_size()},
                     torch::dtype(torch::kFloat32).device(device)));
    block_size_ = torch::tensor(4L, torch::dtype(torch::kInt64).device(device));
    scalar_one_ = torch::tensor(1L, torch::dtype(torch::kInt64).device(device));

    // Initialize scalar tensors for computation
    // const tensors
    cache_scale_ =
        torch::tensor(0.005f, torch::dtype(torch::kFloat32).device(device));
    block_scale_ =
        torch::tensor(0.001f, torch::dtype(torch::kFloat32).device(device));

    // Move to device
    this->to(device);
  }

  torch::Tensor forward_impl(const torch::Tensor& tokens,
                             const torch::Tensor& positions,
                             std::vector<KVCache>& kv_caches,
                             const ModelInputParams& params) {
    // Simple computation: token embedding + position embedding + linear layer
    // This creates temporary tensors that NPUGraph mempool will manage
    LOG(INFO) << "SimpleCausalLM forward_impl, tokens: " << tokens.sizes()
              << ", positions: " << positions.sizes()
              << ", kv_caches: " << kv_caches.size()
              << ", params: " << params.meta.num_sequences;
    const int64_t num_tokens = tokens.size(0);
    const int64_t hidden_size = args_.hidden_size();

    // Create token embeddings using standard embedding lookup
    auto token_embeddings = torch::embedding(token_embedding_table_, tokens);

    // Create position embeddings using standard embedding lookup
    auto position_embeddings =
        torch::embedding(pos_embedding_table_, positions);

    // Combine embeddings
    auto combined = token_embeddings + position_embeddings;

    // Apply linear layer
    auto output = linear_->forward(combined);

    if (params.attention.device.new_cache_slots.defined()) {
      // Use new_cache_slots in computation
      auto cache_slots_sum =
          torch::sum(params.attention.device.new_cache_slots);
      output = output + cache_slots_sum * cache_scale_;
    }

    if (params.attention.device.block_tables.defined() && !kv_caches.empty()) {
      // Mask each sequence separately so padding rows (KV length 1) do not
      // contribute to the batch reduction.
      auto block_nums_per_seq =
          torch::ceil(params.attention.device.kv_seq_lens / block_size_);

      // Get kv_cache tensor from KVCache
      const auto& kv_cache_tensor =
          first_full_attention_cache(kv_caches).get_k_cache();

      // Create col_indices and mask
      int64_t block_table_len = params.attention.device.block_tables.size(1);
      auto col_indices = torch::arange(
          block_table_len, torch::dtype(torch::kInt64).device(device_));
      auto mask = col_indices.unsqueeze(/*dim=*/0) <
                  (block_nums_per_seq - scalar_one_).unsqueeze(/*dim=*/1);

      // Directly compute embedding
      auto kv_embeddings = torch::embedding(
          kv_cache_tensor, params.attention.device.block_tables);

      // Apply mask and sum
      auto kv_embeddings_masked = kv_embeddings * mask.unsqueeze(/*dim=*/-1);
      auto kv_embeddings_sum = torch::sum(kv_embeddings_masked);
      output = output + kv_embeddings_sum * block_scale_;
    }

    return output;
  }

  // Adapter method to match CausalLM base class interface
  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& parameters) override {
    ++forward_call_count_;
    last_forward_enabled_graph_ = parameters.enable_graph;
    last_forward_had_attn_metadata_ = parameters.attn_metadata != nullptr;
    auto hidden_states = forward_impl(tokens, positions, kv_caches, parameters);
    ModelOutput model_output(hidden_states);
    if (return_aux_hidden_states_) {
      model_output.aux_hidden_states =
          torch::cat({hidden_states, hidden_states}, /*dim=*/-1);
    }
    return model_output;
  }

  void set_return_aux_hidden_states(bool value) {
    return_aux_hidden_states_ = value;
  }

  const torch::TensorOptions& options() const override {
    static torch::TensorOptions opts =
        torch::dtype(torch::kFloat32).device(device_);
    return opts;
  }

  const ModelArgs& args() const { return args_; }

  bool last_forward_enabled_graph() const {
    return last_forward_enabled_graph_;
  }

  bool last_forward_had_attn_metadata() const {
    return last_forward_had_attn_metadata_;
  }

  int64_t forward_call_count() const { return forward_call_count_; }

  // Implement required virtual functions
  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& selected_idxes) override {
    // Simple logits computation
    const int64_t vocab_size = std::max(args_.vocab_size(), 1000L);
    return torch::randn({hidden_states.size(0), vocab_size},
                        torch::dtype(torch::kFloat32).device(device_));
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    // Simple implementation for testing
  }

  torch::Device device() const override { return device_; }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    // Simple implementation for testing
  }

  void update_expert_weight(int32_t layer_id) override {
    // Simple implementation for testing
  }

  layer::NpuLmHead get_npu_lm_head() override {
    // Simple implementation for testing
    return layer::NpuLmHead(nullptr);
  }

  layer::NpuWordEmbedding get_npu_word_embedding() override {
    // Simple implementation for testing
    return layer::NpuWordEmbedding(nullptr);
  }

 private:
  ModelArgs args_;
  torch::Device device_;
  torch::nn::Linear linear_{nullptr};
  torch::Tensor token_embedding_table_;
  torch::Tensor pos_embedding_table_;

  // Pre-allocated constant scalar tensors for computation
  torch::Tensor cache_scale_;
  torch::Tensor block_scale_;
  torch::Tensor block_size_;
  torch::Tensor scalar_one_;
  bool return_aux_hidden_states_ = false;
  bool last_forward_enabled_graph_ = false;
  bool last_forward_had_attn_metadata_ = false;
  int64_t forward_call_count_ = 0;
};

class AclGraphExecutorTest : public ::testing::Test {
 protected:
  AclGraphExecutorTest() = default;

  void SetUp() override {
    if (initialized_) {
      return;
    }
    initialized_ = true;
    sequences_.reserve(100);

    // Set up model args
    model_args_.model_type("test_model");
    model_args_.dtype("float32");
    model_args_.hidden_size(128);
    model_args_.max_position_embeddings(2048);
    model_args_.vocab_size(1000);  // Set a reasonable vocab size

    // Set up device
    device_ = std::make_unique<torch::Device>("npu:0");

    // Set up runtime options

    options_.block_size(4);

    // Create simple model
    model_ = std::make_unique<SimpleCausalLM>(model_args_, *device_);

    // Initialize block manager
    const uint32_t n_blocks = 1000;
    const uint32_t block_size = 4;
    BlockManager::Options block_options;
    block_options.num_blocks(n_blocks).block_size(block_size);
    block_manager_ = std::make_unique<BlockManagerImpl>(block_options);

    // Initialize sampling and stopping parameters
    sampling_param_.frequency_penalty = 0.1;
    stopping_checker_.set_max_generated_tokens(20);

    // Initialize sequence parameters
    seq_params_.seq_capacity = 100;
    seq_params_.stopping_checker = &stopping_checker_;
    seq_params_.sampling_param = &sampling_param_;
    seq_params_.skip_special_tokens = true;
    seq_params_.echo = false;
    seq_params_.logprobs = false;
    seq_params_.enable_schedule_overlap = false;

    // Initialize input embedding and mm_data
    input_embedding_ =
        torch::zeros({1, model_args_.hidden_size()},
                     torch::dtype(torch::kFloat32).device(*device_));
    mm_data_ = MMData();  // Default constructor creates empty MMData

    // Initialize KV caches
    kv_caches_.clear();
    const int64_t hidden_size = model_args_.hidden_size();

    // Create KV cache with shape [n_blocks, block_size, hidden_size]
    torch::Tensor kv_cache =
        torch::randn({n_blocks, block_size * hidden_size},
                     torch::dtype(torch::kFloat32).device(*device_));
    kv_caches_.emplace_back(KVCacheTensors{kv_cache, kv_cache});
  }

  void TearDown() override { return; }

  void reset() {
    for (auto& sequence : sequences_) {
      auto blocks = sequence.kv_state().take_blocks(BlockType::KV);
      if (!blocks.empty()) {
        blocks.clear();
      }
    }
  }

  // Helper function to create a simple batch
  std::unique_ptr<Batch> CreateTestBatch() {
    sequences_.emplace_back(0,
                            std::vector<int32_t>{1, 3, 5, 7, 5, 4, 3, 2, 1},
                            input_embedding_,
                            mm_data_,
                            fake_decoder_,
                            seq_params_);
    auto& sequence = sequences_.back();

    // Allocate blocks and configure sequence
    sequence.kv_state().add_blocks(BlockType::KV, block_manager_->allocate(3));
    // Set kv_cache_tokens_num to be >= num_prompt_tokens to move to decode
    // stage
    sequence.kv_state().incr_kv_cache_tokens_num(
        /*size=*/9);  // 9 prompt tokens
    sequence.append_token(100);

    // Create batch with pointer to sequence (batch doesn't own sequence)
    auto batch = std::make_unique<Batch>();
    batch->add(&sequence);

    return batch;
  }
  bool initialized_ = false;
  ModelArgs model_args_;
  std::unique_ptr<torch::Device> device_;
  runtime::Options options_;
  std::unique_ptr<CausalLM> model_;

  // Shared resources for all tests
  std::unique_ptr<BlockManagerImpl> block_manager_;
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
  SequenceParams seq_params_;
  torch::Tensor input_embedding_;
  MMData mm_data_;
  std::vector<KVCache> kv_caches_;

  // Sequences managed by test class
  std::vector<Sequence> sequences_;

  // Create a sequence in decode phase
  IncrementalDecoder fake_decoder_ = IncrementalDecoder("", 1, false, false);
};

// Test that ACL graph executor produces same results as eager execution
class ConfiguredBucketsTest : public AclGraphExecutorTest,
                              public ::testing::WithParamInterface<bool> {};

TEST_P(ConfiguredBucketsTest, ConfiguredBucketsCaptureReplayAndOverflow) {
  GraphConfigRestore config_restore;
  ExecutionConfig::get_instance().graph_capture_sizes({3, 6});
  ExecutionConfig::get_instance().enable_graph_double_buffer(GetParam());
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(false);
  options_.max_seqs_per_batch(6);
  // Padding block tables contain zero, but KV block zero is valid data.
  first_full_attention_cache(kv_caches_)
      .get_k_cache()
      .select(/*dim=*/0, /*index=*/0)
      .fill_(1.0f);
  npu::AclGraphExecutorImpl graph_executor(
      model_.get(), model_args_, *device_, options_);
  BaseExecutorImpl eager_executor(
      model_.get(), model_args_, *device_, options_);

  for (const int32_t sequence_count : {1, 2, 1, 4, 5, 4, 7, 1}) {
    SCOPED_TRACE(sequence_count);
    Batch batch;
    for (int32_t index = 0; index < sequence_count; ++index) {
      auto single_batch = CreateTestBatch();
      batch.add(single_batch->get_sequences().front());
    }
    ForwardInput input =
        batch.prepare_forward_input(options_.num_speculative_tokens() + 1,
                                    /*min_decoding_bach_size=*/0,
                                    model_args_);
    input = input.to(*device_, torch::kFloat32);
    input.token_ids = torch::arange(sequence_count, input.token_ids.options()) +
                      sequence_count;
    graph_executor.prepare_graph_input(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const ModelOutput expected = eager_executor.run(
        {input.token_ids}, {input.positions}, kv_caches_, {input.input_params});
    const ModelOutput actual = graph_executor.run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_EQ(actual.hidden_states.size(0), sequence_count);
    EXPECT_TRUE(torch::allclose(expected.hidden_states,
                                actual.hidden_states,
                                /*rtol=*/1e-5,
                                /*atol=*/1e-6));
    if (sequence_count == 7) {
      auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
      ASSERT_NE(simple_model, nullptr);
      EXPECT_FALSE(simple_model->last_forward_enabled_graph());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(BufferModes,
                         ConfiguredBucketsTest,
                         ::testing::Values(false, true));

TEST_F(AclGraphExecutorTest, PreservesAuxHiddenStatesAcrossGraphReplay) {
  auto batch = CreateTestBatch();
  ASSERT_FALSE(batch->empty());

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_batch_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, /*dtype=*/torch::kFloat32);

  SimpleCausalLM* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);
  simple_model->set_return_aux_hidden_states(/*value=*/true);
  options_.enable_graph_aux_hidden_states(/*value=*/true);

  ModelOutput eager_output = model_->forward({forward_input.token_ids},
                                             {forward_input.positions},
                                             kv_caches_,
                                             {forward_input.input_params});
  auto graph_executor = std::make_unique<::xllm::npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  const double eager_fallbacks_before =
      COUNTER_num_model_execution_total_eager.get_value();
  auto run_graph = [&]() {
    return graph_executor->run({forward_input.token_ids},
                               {forward_input.positions},
                               kv_caches_,
                               {forward_input.input_params});
  };
  ModelOutput capture_output = run_graph();
  for (int32_t slot_idx = 1; slot_idx < expected_graph_slot_count();
       ++slot_idx) {
    run_graph();
  }
  ModelOutput replay_output = run_graph();
  EXPECT_EQ(COUNTER_num_model_execution_total_eager.get_value(),
            eager_fallbacks_before)
      << "ACL graph aux-hidden test unexpectedly fell back to eager";

  ASSERT_TRUE(eager_output.aux_hidden_states.defined());
  ASSERT_TRUE(capture_output.aux_hidden_states.defined());
  ASSERT_TRUE(replay_output.aux_hidden_states.defined());
  EXPECT_EQ(capture_output.aux_hidden_states.size(/*dim=*/-1),
            model_args_.hidden_size() * 2);
  EXPECT_TRUE(torch::allclose(eager_output.aux_hidden_states,
                              capture_output.aux_hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
  EXPECT_TRUE(torch::allclose(eager_output.aux_hidden_states,
                              replay_output.aux_hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
}

// Test decode batch-size threshold fallback: ACL graph should fall back to
// eager when batch_size exceeds the configured limit (default: 16).
TEST_F(AclGraphExecutorTest, DecodeBatchSizeThresholdFallsBackToEager) {
  constexpr uint32_t batch_size = 17;
  sequences_.clear();
  auto batch = std::make_unique<Batch>();

  for (uint32_t i = 0; i < batch_size; ++i) {
    sequences_.emplace_back(i,
                            std::vector<int32_t>{static_cast<int32_t>(1 + i),
                                                 static_cast<int32_t>(3 + i),
                                                 static_cast<int32_t>(5 + i),
                                                 static_cast<int32_t>(7 + i)},
                            input_embedding_,
                            mm_data_,
                            fake_decoder_,
                            seq_params_);
    auto& sequence = sequences_.back();
    sequence.kv_state().add_blocks(BlockType::KV, block_manager_->allocate(2));
    sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
    sequence.append_token(100 + i);
    batch->add(&sequence);
  }

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, torch::kFloat32);

  auto npu_executor = std::make_unique<BaseExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  auto graph_executor = std::make_unique<::xllm::npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);

  auto eager_out = npu_executor->run({forward_input.token_ids},
                                     {forward_input.positions},
                                     kv_caches_,
                                     {forward_input.input_params});
  auto graph_out = graph_executor->run({forward_input.token_ids},
                                       {forward_input.positions},
                                       kv_caches_,
                                       {forward_input.input_params});

  EXPECT_EQ(graph_out.hidden_states.size(0),
            batch_size * (options_.num_speculative_tokens() + 1));
  EXPECT_EQ(graph_out.hidden_states.size(1), model_args_.hidden_size());
  auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states,
                              graph_out.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
}

TEST_F(AclGraphExecutorTest, NoPaddingBucketCapturesOnlyForWarmup) {
  constexpr uint32_t batch_size = 3;
  sequences_.clear();
  auto batch = std::make_unique<Batch>();

  for (uint32_t i = 0; i < batch_size; ++i) {
    sequences_.emplace_back(i,
                            std::vector<int32_t>{static_cast<int32_t>(1 + i),
                                                 static_cast<int32_t>(3 + i),
                                                 static_cast<int32_t>(5 + i),
                                                 static_cast<int32_t>(7 + i)},
                            input_embedding_,
                            mm_data_,
                            fake_decoder_,
                            seq_params_);
    auto& sequence = sequences_.back();
    sequence.kv_state().add_blocks(BlockType::KV, block_manager_->allocate(2));
    sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
    sequence.append_token(100 + i);
    batch->add(&sequence);
  }

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, torch::kFloat32);
  forward_input.input_params.enable_graph = true;
  forward_input.input_params.attn_metadata =
      std::make_shared<layer::AttentionMetadata>();

  ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const bool old_decode_no_padding =
      execution_config.enable_graph_mode_decode_no_padding();
  const int32_t old_decode_batch_size_limit =
      execution_config.acl_graph_decode_batch_size_limit();
  execution_config.enable_graph_mode_decode_no_padding(true);
  execution_config.acl_graph_decode_batch_size_limit(20);
  options_.max_seqs_per_batch(20)
      .dp_size(2)
      .enable_graph(true)
      .enable_speculative_decode(true);
  forward_input.input_params.parallel.dp_global_token_nums = {3, 2};
  forward_input.input_params.parallel.raw_dp_global_token_nums = {3, 2};
  forward_input.input_params.parallel.dp_is_decode = {1, 1};

  auto npu_executor = std::make_unique<BaseExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  auto graph_executor = std::make_unique<::xllm::npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);

  auto eager_out = npu_executor->run({forward_input.token_ids},
                                     {forward_input.positions},
                                     kv_caches_,
                                     {forward_input.input_params});
  auto graph_out = graph_executor->run({forward_input.token_ids},
                                       {forward_input.positions},
                                       kv_caches_,
                                       {forward_input.input_params});
  auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());
  EXPECT_FALSE(simple_model->last_forward_had_attn_metadata());

  forward_input.input_params.meta.is_graph_warmup = true;
  auto warmup_graph_out = graph_executor->run({forward_input.token_ids},
                                              {forward_input.positions},
                                              kv_caches_,
                                              {forward_input.input_params});

  // Populate every replay slot with this warmup-only, uneven DP shape.
  for (int32_t slot = 1; slot < expected_graph_slot_count(); ++slot) {
    graph_executor->run(forward_input.token_ids,
                        forward_input.positions,
                        kv_caches_,
                        forward_input.input_params);
  }

  EXPECT_TRUE(simple_model->last_forward_enabled_graph());
  forward_input.input_params.meta.is_graph_warmup = false;
  const int64_t eager_before =
      COUNTER_num_model_execution_total_eager.get_value();
  const ModelOutput runtime_output =
      graph_executor->run(forward_input.token_ids,
                          forward_input.positions,
                          kv_caches_,
                          forward_input.input_params);
  EXPECT_EQ(COUNTER_num_model_execution_total_eager.get_value(),
            eager_before + 1);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());
  EXPECT_FALSE(simple_model->last_forward_had_attn_metadata());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states,
                              runtime_output.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));

  execution_config.enable_graph_mode_decode_no_padding(old_decode_no_padding);
  execution_config.acl_graph_decode_batch_size_limit(
      old_decode_batch_size_limit);

  EXPECT_EQ(graph_out.hidden_states.size(0),
            batch_size * (options_.num_speculative_tokens() + 1));
  EXPECT_EQ(graph_out.hidden_states.size(1), model_args_.hidden_size());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states,
                              graph_out.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
  EXPECT_EQ(warmup_graph_out.hidden_states.size(0),
            batch_size * (options_.num_speculative_tokens() + 1));
  EXPECT_EQ(warmup_graph_out.hidden_states.size(1), model_args_.hidden_size());
  EXPECT_TRUE(torch::allclose(eager_out.hidden_states,
                              warmup_graph_out.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
}

TEST_F(AclGraphExecutorTest, ReplaysWarmupOnlySingleDpDecodeGraph) {
  GraphConfigRestore restore;
  constexpr uint32_t batch_size = 12;
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(true);
  ExecutionConfig::get_instance().acl_graph_decode_batch_size_limit(16);
  options_.max_seqs_per_batch(16)
      .dp_size(1)
      .enable_graph(true)
      .enable_speculative_decode(false);
  sequences_.clear();
  auto batch = std::make_unique<Batch>();
  for (uint32_t i = 0; i < batch_size; ++i) {
    sequences_.emplace_back(i,
                            std::vector<int32_t>{1, 3, 5, 7},
                            input_embedding_,
                            mm_data_,
                            fake_decoder_,
                            seq_params_);
    auto& sequence = sequences_.back();
    sequence.kv_state().add_blocks(BlockType::KV, block_manager_->allocate(2));
    sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
    sequence.append_token(100 + i);
    batch->add(&sequence);
  }
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, torch::kFloat32);
  input.input_params.enable_graph = true;
  auto graph_executor = std::make_unique<npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);

  // A cold, non-admitted shape still runs eager instead of capturing a graph.
  graph_executor->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);

  EXPECT_FALSE(simple_model->last_forward_enabled_graph());

  input.input_params.meta.is_graph_warmup = true;
  for (int32_t slot = 0; slot < expected_graph_slot_count(); ++slot) {
    graph_executor->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
  }

  input.input_params.meta.is_graph_warmup = false;
  input.token_ids.add_(1);
  const int64_t calls_before_replay = simple_model->forward_call_count();
  const int64_t eager_before =
      COUNTER_num_model_execution_total_eager.get_value();
  const ModelOutput actual = graph_executor->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_EQ(simple_model->forward_call_count(), calls_before_replay);
  EXPECT_EQ(COUNTER_num_model_execution_total_eager.get_value(), eager_before);
  BaseExecutorImpl eager_executor(
      model_.get(), model_args_, *device_, options_);
  const ModelOutput expected = eager_executor.run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_TRUE(torch::allclose(expected.hidden_states,
                              actual.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
}

TEST_F(AclGraphExecutorTest, BatchInputCarriesLinearStateIds) {
  model_args_.layer_types({"linear_attention", "full_attention"});
  auto batch = CreateTestBatch();
  ASSERT_FALSE(batch->empty());
  ASSERT_FALSE(sequences_.empty());

  // embedding_ids come from the EMBEDDING slot, while linear_state_ids come
  // from the dedicated LINEAR slot; the two are decoupled and carry
  // independent ids through transport.
  auto& seq = sequences_.back();
  auto embedding_block = block_manager_->allocate(1);
  ASSERT_EQ(embedding_block.size(), 1);
  const int32_t expected_embedding_id = embedding_block[0].id();
  seq.kv_state().add_blocks(BlockType::EMBEDDING, std::move(embedding_block));

  auto linear_state_slot = block_manager_->allocate(1);
  ASSERT_EQ(linear_state_slot.size(), 1);
  const int32_t expected_linear_state_id = linear_state_slot[0].id();
  seq.kv_state().add_blocks(BlockType::LINEAR, std::move(linear_state_slot));
  ASSERT_NE(expected_embedding_id, expected_linear_state_id);

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  ASSERT_EQ(forward_input.input_params.meta.num_sequences, 1);
  ASSERT_EQ(forward_input.input_params.embedding.linear_state_ids.size(), 1);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids[0],
            expected_linear_state_id);
  ASSERT_EQ(forward_input.input_params.embedding.embedding_ids.size(), 1);
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids[0],
            expected_embedding_id);

  forward_input.input_params.linear_state_validity_mask = {1};
  forward_input = forward_input.to(*device_, torch::kFloat32);
  npu::GraphPersistentParam persistent_param(model_args_, *device_, options_);
  std::optional<ModelInputParams> params_for_capture = persistent_param.update(
      forward_input.token_ids,
      first_full_attention_cache(kv_caches_).get_k_cache(),
      first_full_attention_cache(kv_caches_).get_v_cache(),
      forward_input.positions,
      forward_input.input_params,
      /*padded_num_tokens=*/2,
      /*return_capture_params=*/true);
  ASSERT_TRUE(params_for_capture.has_value());
  EXPECT_EQ(params_for_capture->meta.num_sequences, 2);
  EXPECT_EQ(
      params_for_capture->embedding.linear_state_ids,
      std::vector<int32_t>({expected_linear_state_id, kPaddingLinearStateId}));
  ASSERT_EQ(params_for_capture->linear_state_validity_mask.size(), 2);
  EXPECT_EQ(params_for_capture->linear_state_validity_mask[0], 1);
  EXPECT_EQ(params_for_capture->linear_state_validity_mask[1], 0);
}

TEST_F(AclGraphExecutorTest,
       HybridPreparedDecodeInputsFollowCurrentGeneration) {
  class HybridSimpleCausalLM final : public SimpleCausalLM {
   public:
    using SimpleCausalLM::SimpleCausalLM;
    bool is_hybrid_linear_attention() override { return true; }
  };

  auto batch = CreateTestBatch();
  auto input = batch->prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, model_args_);
  input = input.to(*device_, torch::kFloat32);
  HybridSimpleCausalLM model(model_args_, *device_);
  ExecutionConfig& config = ExecutionConfig::get_instance();
  const bool original_double_buffer = config.enable_graph_double_buffer();
  config.enable_graph_double_buffer(/*value=*/true);
  npu::AclGraphExecutorImpl executor(&model, model_args_, *device_, options_);

  // Capture both slots before testing prepared replay. The toy graph reads
  // tokens, positions, KV lengths, cache slots and block tables; this verifies
  // current device inputs. PreparedDecodeReusesCurrentFiaAndConvHostParams in
  // acl_graph_task_update_test covers the real FIA/conv host-argument
  // consumers.
  for (int32_t slot = 0; slot < 2; ++slot) {
    executor.run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
  }
  for (int32_t step = 0; step < 6; ++step) {
    SCOPED_TRACE(step);
    // Production can reuse the default batch id across decode steps.
    // Exercise fresh metadata with id zero and retain mismatch fallbacks.
    input.input_params.meta.batch_id = 0;
    input.token_ids.fill_(100 + step);
    input.positions.fill_(10 + step);
    const int32_t kv_length = 9 + step % 3;
    input.input_params.meta.kv_max_seq_len = kv_length;
    input.input_params.attention.host.kv_seq_lens = {kv_length};
    input.input_params.attention.device.kv_seq_lens.fill_(kv_length);
    input.input_params.attention.device.new_cache_slots.fill_(20 + step);
    input.input_params.attention.device.block_tables.fill_(1 + step);
    input.input_params.graph.input_tokens_override = input.token_ids;
    executor.prepare_graph_input(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    // Simulate a discarded prepared generation on two iterations. Replay must
    // use its supported full update when either batch or token storage moves.
    if (step == 2) {
      ++input.input_params.meta.batch_id;
      input.input_params.attention.device.new_cache_slots.fill_(/*value=*/40);
    }
    if (step == 4) {
      input.token_ids = input.token_ids.clone();
      input.token_ids.fill_(/*value=*/111);
      input.input_params.graph.input_tokens_override = input.token_ids;
      input.input_params.attention.device.block_tables.fill_(/*value=*/9);
    }
    // Production waits for metadata_ready_event before replay; synchronize
    // explicitly here because this fixture has no WorkerImpl producer stream.
    torch::npu::synchronize();
    const auto expected = model.forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const auto actual = executor.run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::allclose(expected.hidden_states,
                                actual.hidden_states,
                                /*rtol=*/1e-5,
                                /*atol=*/1e-6));
  }
  config.enable_graph_double_buffer(original_double_buffer);
}

TEST(MlaGraphCapabilityTest, DeepseekV2DecodePathRequiresKvBucketing) {
  for (const std::string model_type :
       {"deepseek_v3", "kimi_k25", "deepseek_v2", "deepseek_v32", "kimi_k2"}) {
    SCOPED_TRACE(model_type);
    ModelArgs args;
    args.model_type(model_type).enable_mla(true);
    EXPECT_EQ(layer::NpuDeepseekV2DecoderLayerImpl::uses_mla_graph(args),
              model_type == "deepseek_v3" || model_type == "kimi_k25");
    args.enable_mla(false);
    EXPECT_FALSE(layer::NpuDeepseekV2DecoderLayerImpl::uses_mla_graph(args));
  }
}

class DpDecodeGraphVariantTest : public AclGraphExecutorTest,
                                 public ::testing::WithParamInterface<bool> {};

TEST_P(DpDecodeGraphVariantTest, BoundsVariantsAndRecapturesEvictedShapes) {
  GraphConfigRestore config_restore;
  ExecutionConfig::get_instance().graph_capture_sizes({4});
  ExecutionConfig::get_instance().enable_graph_double_buffer(GetParam());
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(false);
  options_.world_size(4)
      .dp_size(4)
      .enable_graph(true)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(16);
  auto batch = CreateTestBatch();
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, torch::kFloat32);
  input.input_params.parallel.dp_global_token_nums.assign(4, 4);
  input.input_params.parallel.dp_is_decode.assign(4, 1);
  input.input_params.parallel.dp_ep_padding_data.attn_padding_idx(
      torch::zeros({1}, torch::kInt32));
  first_full_attention_cache(kv_caches_).get_k_cache().select(0, 0).zero_();
  const auto expected = model_->forward(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  const auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);
  const int32_t slots = expected_graph_slot_count();
  constexpr int32_t kVariantLimit = 16;
  // Hold the padded bucket/local input fixed while varying global raw shapes.
  // This exercises the actual capture/replay/destruction path, not a mock LRU.
  auto run_variant = [&](int32_t variant) {
    SCOPED_TRACE(variant);
    input.input_params.parallel.raw_dp_global_token_nums = {
        1, variant % 4, (variant / 4) % 4, variant / 16};
    for (int32_t slot = 0; slot < slots; ++slot) {
      const auto output = executor.run(
          input.token_ids, input.positions, kv_caches_, input.input_params);
      EXPECT_TRUE(torch::allclose(expected.hidden_states,
                                  output.hidden_states,
                                  /*rtol=*/1e-5,
                                  /*atol=*/1e-6));
    }
  };
  for (int32_t variant = 0; variant < kVariantLimit; ++variant) {
    run_variant(variant);
  }
  const int64_t calls_at_capacity = simple_model->forward_call_count();
  run_variant(0);  // Refresh the oldest key in every slot.
  EXPECT_EQ(simple_model->forward_call_count(), calls_at_capacity);
  run_variant(
      kVariantLimit);  // Evict key 1 rather than the recently used key 0.
  EXPECT_GT(simple_model->forward_call_count(), calls_at_capacity);

  const int64_t calls_after_eviction = simple_model->forward_call_count();
  run_variant(0);
  EXPECT_EQ(simple_model->forward_call_count(), calls_after_eviction);
  run_variant(1);  // Evicted shapes must be captured again with correct output.
  EXPECT_GT(simple_model->forward_call_count(), calls_after_eviction);
}

INSTANTIATE_TEST_SUITE_P(BufferModes,
                         DpDecodeGraphVariantTest,
                         ::testing::Bool());

TEST_F(AclGraphExecutorTest, DpDecodeGraphReplayIgnoresRankLocalPaddingShape) {
  GraphConfigRestore config_restore;
  ExecutionConfig::get_instance().graph_capture_sizes({4});
  ExecutionConfig::get_instance().enable_graph_double_buffer(false);
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(false);
  options_.world_size(2)
      .dp_size(2)
      .enable_graph(true)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(16);

  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);
  const auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);

  for (size_t runs = 0; const int32_t local_rows : {1, 3, 1}) {
    Batch batch;
    for (int32_t row = 0; row < local_rows; ++row) {
      auto single_batch = CreateTestBatch();
      batch.add(single_batch->get_sequences().front());
    }
    ForwardInput input =
        batch.prepare_forward_input(options_.num_speculative_tokens() + 1,
                                    /*min_decoding_bach_size=*/0,
                                    model_args_);
    input = input.to(*device_, torch::kFloat32);
    input.input_params.parallel.dp_global_token_nums = {4, 4};
    input.input_params.parallel.raw_dp_global_token_nums = {1, 3};
    input.input_params.parallel.dp_is_decode = {1, 1};
    input.input_params.parallel.dp_ep_padding_data.attn_padding_idx(
        torch::arange(local_rows, input.token_ids.options()));

    const auto expected = model_->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const int64_t calls_before_run = simple_model->forward_call_count();
    const auto actual = executor.run(
        input.token_ids, input.positions, kv_caches_, input.input_params);

    EXPECT_TRUE(torch::allclose(expected.hidden_states,
                                actual.hidden_states,
                                /*rtol=*/1e-5,
                                /*atol=*/1e-6));
    if (runs++ != 0) {
      EXPECT_EQ(simple_model->forward_call_count(), calls_before_run);
    }
  }
}

TEST_F(AclGraphExecutorTest, DpDecodeGraphRejectsInvalidRawTokenCounts) {
  GraphConfigRestore config_restore;
  ExecutionConfig::get_instance().graph_capture_sizes({4});
  ExecutionConfig::get_instance().enable_graph_double_buffer(false);
  ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(false);
  options_.world_size(2)
      .dp_size(2)
      .enable_graph(true)
      .max_seqs_per_batch(4)
      .max_tokens_per_batch(16);
  auto batch = CreateTestBatch();
  ForwardInput input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, torch::kFloat32);
  input.input_params.parallel.dp_global_token_nums = {4, 4};
  input.input_params.parallel.dp_is_decode = {1, 1};
  input.input_params.parallel.dp_ep_padding_data.attn_padding_idx(
      torch::zeros({1}, torch::kInt32));
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const std::vector<int32_t>& counts :
       std::vector<std::vector<int32_t>>{{}, {3}, {0, 3, 1}}) {
    input.input_params.parallel.raw_dp_global_token_nums = counts;
    EXPECT_DEATH(
        static_cast<void>(executor.run(
            input.token_ids, input.positions, kv_caches_, input.input_params)),
        "DP decode graph requires complete global raw token counts");
  }
  input.input_params.parallel.raw_dp_global_token_nums = {0, -1};
  EXPECT_DEATH(
      static_cast<void>(executor.run(
          input.token_ids, input.positions, kv_caches_, input.input_params)),
      "Global raw DP token counts must be nonnegative");
}

TEST_F(AclGraphExecutorTest, Qwen35DpDecodeGraphAdmission) {
  GraphConfigRestore config_restore;
  ExecutionConfig::get_instance().graph_capture_sizes({});
  ExecutionConfig::get_instance().enable_graph_double_buffer(false);
  model_args_.model_type("qwen3_5");
  options_.world_size(2).dp_size(2);
  options_.max_seqs_per_batch(4).max_tokens_per_batch(16);
  auto batch = CreateTestBatch();
  auto input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  input = input.to(*device_, torch::kFloat32);
  input.input_params.parallel.dp_is_decode = {1, 1};
  first_full_attention_cache(kv_caches_).get_k_cache().select(0, 0).zero_();
  const auto expected = model_->forward(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  npu::AclGraphExecutorImpl executor(
      model_.get(), model_args_, *device_, options_);
  ExecutionConfig::get_instance().graph_capture_sizes({3});
  npu::AclGraphExecutorImpl configured_executor(
      model_.get(), model_args_, *device_, options_);
  const auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
  ASSERT_NE(simple_model, nullptr);

  const std::vector<std::vector<int32_t>> distributions = {
      {1, 0}, {1, 3}, {1, 2}, {1, 0}};
  for (const auto& distribution : distributions) {
    input.input_params.parallel.dp_global_token_nums = distribution;
    input.input_params.parallel.raw_dp_global_token_nums = distribution;
    for (auto* active_executor : {&executor, &configured_executor}) {
      const auto output = active_executor->run(
          input.token_ids, input.positions, kv_caches_, input.input_params);
      EXPECT_TRUE(simple_model->last_forward_enabled_graph());
      EXPECT_TRUE(torch::allclose(
          expected.hidden_states, output.hidden_states, 1e-5, 1e-6));
    }
  }

  input.input_params.parallel.dp_global_token_nums = {1, 4};
  input.input_params.parallel.raw_dp_global_token_nums = {1, 4};
  configured_executor.run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());

  input.input_params.parallel.dp_global_token_nums = {1, 3};
  input.input_params.parallel.raw_dp_global_token_nums = {1, 3};
  input.input_params.parallel.dp_is_decode = {1, 0};
  executor.run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());

  options_.enable_graph_mode_decode_no_padding(true);
  ExecutionConfig::get_instance().graph_capture_sizes({});
  input.input_params.parallel.dp_global_token_nums = {1, 0};
  input.input_params.parallel.raw_dp_global_token_nums = {1, 0};
  input.input_params.parallel.dp_is_decode = {1, 1};
  npu::AclGraphExecutorImpl no_padding_executor(
      model_.get(), model_args_, *device_, options_);
  no_padding_executor.run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_FALSE(simple_model->last_forward_enabled_graph());
}

class Qwen35DecodeMaskTest : public ::testing::Test {
 protected:
  void SetUp() override {
    original_enable_fia_decode_ =
        ExecutionConfig::get_instance().enable_fia_decode();
    original_kernel_backend_ =
        KernelConfig::get_instance().npu_kernel_backend();
    original_kv_split_size_ = ParallelConfig::get_instance().kv_split_size();
  }

  void TearDown() override {
    ExecutionConfig::get_instance().enable_fia_decode(
        original_enable_fia_decode_);
    KernelConfig::get_instance().npu_kernel_backend(original_kernel_backend_);
    ParallelConfig::get_instance().kv_split_size(original_kv_split_size_);
  }

 private:
  bool original_enable_fia_decode_ = false;
  std::string original_kernel_backend_;
  int32_t original_kv_split_size_ = 1;
};

TEST_F(Qwen35DecodeMaskTest, KvLengthsRefreshAcrossBucketReuse) {
  ExecutionConfig::get_instance().enable_fia_decode(true);
  KernelConfig::get_instance().npu_kernel_backend("TORCH");
  ParallelConfig::get_instance().kv_split_size(1);
  const torch::Device device("npu:0");
  const torch::TensorOptions int_options =
      torch::dtype(torch::kInt32).device(device);
  ModelArgs args;
  args.model_type("qwen3_5_moe").dtype("float32");
  args.hidden_size(8).n_heads(2).head_dim(4).max_position_embeddings(64);
  runtime::Options options;
  options.block_size(4).max_seqs_per_batch(16).max_tokens_per_batch(16);

  npu::GraphPersistentParam persistent_param(args, device, options, true, true);
  int32_t step = 0;
  for (int32_t batch_size : {12, 1, 16}) {
    SCOPED_TRACE(batch_size);
    ++step;
    const uint32_t padded_tokens =
        static_cast<uint32_t>(batch_size <= 8 ? batch_size : 16);
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.num_sequences = batch_size;
    params.meta.q_max_seq_len = 1;
    params.meta.kv_max_seq_len = 64;
    params.attention.host.q_seq_lens.assign(batch_size, 1);
    params.attention.host.kv_seq_lens.reserve(batch_size);
    for (int32_t row = 0; row < batch_size; ++row) {
      params.attention.host.kv_seq_lens.emplace_back(10 + step + row);
    }
    params.attention.device.q_seq_lens = torch::ones({batch_size}, int_options);
    params.attention.device.kv_seq_lens =
        torch::arange(batch_size, int_options) + 10 + step;
    params.attention.device.new_cache_slots =
        torch::arange(batch_size, int_options);
    params.attention.device.block_tables =
        torch::zeros({batch_size, 16}, int_options);
    const auto capture =
        persistent_param.update(torch::ones({batch_size}, int_options),
                                torch::Tensor(),
                                torch::Tensor(),
                                torch::zeros({batch_size}, int_options),
                                params,
                                padded_tokens,
                                /*return_capture_params=*/true,
                                /*skip_token_update=*/false,
                                /*for_capture=*/false,
                                /*update_paged_attention_plan=*/false);
    ASSERT_TRUE(capture.has_value());
    EXPECT_TRUE(torch::equal(
        capture->attention.device.kv_seq_lens.narrow(0, 0, batch_size),
        params.attention.device.kv_seq_lens));
    if (padded_tokens > static_cast<uint32_t>(batch_size)) {
      EXPECT_TRUE(capture->attention.device.kv_seq_lens
                      .narrow(0, batch_size, padded_tokens - batch_size)
                      .eq(1)
                      .all()
                      .item<bool>());
    }
    const auto metadata =
        layer::AttentionMetadataBuilder::build(*capture, false);
    EXPECT_FALSE(metadata.attn_mask.defined());
    EXPECT_FALSE(metadata.fia_attn_mask.defined());
  }
}

TEST(AclGraphPersistentParamTest, Qwen35DpDecodeClearsInactiveRankState) {
  ModelArgs args;
  args.model_type("qwen3_5");
  args.dtype("float32");
  args.hidden_size(8);
  args.max_position_embeddings(32);
  runtime::Options options;
  options.world_size(2).block_size(4).dp_size(2).max_seqs_per_batch(4);
  options.max_tokens_per_batch(/*value=*/16);
  const torch::Device device("npu:0");
  const torch::TensorOptions int_options =
      torch::dtype(torch::kInt).device(device);
  npu::GraphPersistentParam persistent_param(
      args,
      device,
      options,
      /*need_update_attn_mask=*/true,
      /*is_hybrid_linear_attention=*/true);
  const torch::Tensor tokens = torch::ones({1}, int_options);
  const torch::Tensor positions = torch::zeros({1}, int_options);
  ModelInputParams active;
  active.meta.batch_forward_type = BatchForwardType::DECODE;
  active.meta.num_sequences = 1;
  active.meta.q_max_seq_len = 1;
  active.meta.kv_max_seq_len = 8;
  active.attention.host.q_seq_lens = {1};
  active.attention.host.kv_seq_lens = {8};
  active.attention.device.q_seq_lens = torch::ones({1}, int_options);
  active.attention.device.kv_seq_lens = torch::full({1}, 8, int_options);
  active.attention.device.new_cache_slots = torch::full({1}, 7, int_options);
  active.attention.device.block_tables = torch::ones({1, 2}, int_options);
  active.embedding.linear_state_ids = {3};
  active.embedding.linear_state_indices = torch::full({1}, 3, int_options);
  active.embedding.linear_state_read_ids = {2};
  active.embedding.linear_state_read_indices = torch::full({1}, 2, int_options);
  active.linear_state_validity_mask = {1};
  active.parallel.dp_global_token_nums = {1, 0};
  active.parallel.raw_dp_global_token_nums = {1, 0};
  active.parallel.dp_is_decode = {1, 1};

  ModelInputParams inactive;
  inactive.meta.batch_forward_type = BatchForwardType::DECODE;
  inactive.parallel.dp_global_token_nums = {0, 1};
  inactive.parallel.raw_dp_global_token_nums = {0, 1};
  inactive.parallel.dp_is_decode = {1, 1};

  for (const ModelInputParams* params : {&active, &inactive, &active}) {
    const auto capture = persistent_param.update(
        tokens, torch::Tensor(), torch::Tensor(), positions, *params, 2, true);
    ASSERT_TRUE(capture.has_value());
    const bool is_active = params->meta.num_sequences > 0;
    if (!is_active) {
      EXPECT_EQ(capture->graph.attn_mask.count_nonzero().item<int64_t>(), 0);
    }
    const std::vector<int32_t> expected_write_ids = {
        is_active ? 3 : kPaddingLinearStateId, kPaddingLinearStateId};
    const std::vector<int32_t> expected_read_ids = {
        is_active ? 2 : kPaddingLinearStateId, kPaddingLinearStateId};
    EXPECT_EQ(capture->meta.actual_num_sequences, is_active ? 1 : 0);
    EXPECT_EQ(capture->meta.num_sequences, 2);
    EXPECT_EQ(capture->meta.q_max_seq_len, 1);
    EXPECT_EQ(capture->meta.kv_max_seq_len, is_active ? 8 : 1);
    EXPECT_EQ(capture->parallel.dp_global_token_nums,
              std::vector<int32_t>({2, 2}));
    EXPECT_EQ(capture->parallel.raw_dp_global_token_nums,
              params->parallel.raw_dp_global_token_nums);
    EXPECT_EQ(capture->embedding.linear_state_ids, expected_write_ids);
    EXPECT_EQ(capture->embedding.linear_state_read_ids, expected_read_ids);
    EXPECT_TRUE(torch::equal(capture->embedding.linear_state_indices.cpu(),
                             torch::tensor(expected_write_ids, torch::kInt)));
    EXPECT_TRUE(torch::equal(capture->embedding.linear_state_read_indices.cpu(),
                             torch::tensor(expected_read_ids, torch::kInt)));
    EXPECT_EQ(capture->linear_state_validity_mask,
              std::vector<int64_t>({is_active ? 1 : 0, 0}));
    const std::vector<int32_t> expected_cache_slots = {is_active ? 7 : 0, 0};
    EXPECT_TRUE(torch::equal(capture->attention.device.new_cache_slots.cpu(),
                             torch::tensor(expected_cache_slots, torch::kInt)));
    const auto metadata =
        layer::AttentionMetadataBuilder::build(*capture, false);
    EXPECT_FALSE(metadata.is_dummy);
    EXPECT_EQ(metadata.slot_mapping.numel(), 2);
    EXPECT_EQ(metadata.kv_seq_lens.numel(), 2);
    EXPECT_EQ(metadata.block_table.size(0), 2);
  }
}

TEST(AclGraphPersistentParamTest, EmptyDpDecodePadsCumulativeQueryLengths) {
  for (const char* model_type : {"deepseek_v32", "glm_moe_dsa"}) {
    SCOPED_TRACE(model_type);
    const torch::Device device(torch::kCPU);
    const auto int_options = torch::TensorOptions().dtype(torch::kInt);
    ModelArgs args;
    args.model_type(model_type)
        .dtype("float32")
        .hidden_size(8)
        .head_dim(0)
        .max_position_embeddings(32);
    runtime::Options options;
    options.world_size(2)
        .dp_size(2)
        .enable_graph(true)
        .block_size(4)
        .max_seqs_per_batch(4)
        .max_tokens_per_batch(/*max_tokens_per_batch=*/4);
    npu::GraphPersistentParam persistent_param(
        args, device, options, /*need_update_attn_mask=*/false);
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.parallel.dp_global_token_nums = {0, 1};
    params.parallel.raw_dp_global_token_nums = {0, 1};
    params.parallel.dp_is_decode = {1, 1};
    // Empty batches can carry either an undefined or an empty query tensor.
    for (const bool defined_q_cu : {false, true}) {
      SCOPED_TRACE(defined_q_cu);
      params.attention.device.q_cu_seq_lens =
          defined_q_cu ? torch::empty({0}, int_options) : torch::Tensor();
      for (const uint32_t bucket : {1, 2, 4}) {
        SCOPED_TRACE(bucket);
        const auto capture =
            persistent_param.update(torch::ones({1}, int_options),
                                    torch::Tensor(),
                                    torch::Tensor(),
                                    torch::zeros({1}, int_options),
                                    params,
                                    bucket,
                                    /*return_capture_params=*/true,
                                    /*skip_token_update=*/false,
                                    /*for_capture=*/true,
                                    /*update_paged_attention_plan=*/false);
        ASSERT_TRUE(capture.has_value());
        EXPECT_TRUE(capture->enable_graph);
        EXPECT_FALSE(params.enable_graph);
        EXPECT_EQ(capture->meta.actual_num_sequences, 0);
        EXPECT_EQ(capture->meta.num_sequences, bucket);
        ASSERT_TRUE(capture->attention.device.q_cu_seq_lens.defined());
        EXPECT_TRUE(torch::equal(
            capture->attention.device.q_cu_seq_lens,
            torch::arange(1, static_cast<int64_t>(bucket) + 1, int_options)));
        EXPECT_EQ(capture->attention.device.kv_seq_lens.numel(), bucket);
      }
    }
  }
}

TEST(AclGraphPersistentParamTest, SpecVerifyMetadataUsesTokenCapacity) {
  ModelArgs args;
  args.model_type("deepseek_v4");
  args.dtype("float32");
  args.hidden_size(8);
  args.max_position_embeddings(32);

  runtime::Options options;
  options.block_size(4);
  options.max_seqs_per_batch(10);
  options.max_tokens_per_batch(64);
  options.num_speculative_tokens(/*num_speculative_tokens=*/2);
  options.enable_speculative_decode(true);
  options.is_draft_engine(false);

  const torch::Device device("npu:0");
  ::xllm::npu::GraphPersistentParam persistent_param(
      args,
      device,
      options,
      /*need_update_attn_mask=*/false,
      /*is_hybrid_linear_attention=*/false);
  constexpr int64_t kValidateRows = 12;
  const torch::TensorOptions int_options =
      torch::dtype(torch::kInt).device(device);
  const torch::Tensor tokens = torch::arange(kValidateRows, int_options);
  const torch::Tensor positions = torch::arange(kValidateRows, int_options);
  ModelInputParams params;
  params.is_spec_verify = true;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = kValidateRows;
  params.attention.host.q_seq_lens.assign(kValidateRows, 1);
  params.attention.host.kv_seq_lens.assign(kValidateRows, 8);
  params.attention.device.q_seq_lens =
      torch::ones({kValidateRows}, int_options);
  params.attention.device.kv_seq_lens =
      torch::arange(kValidateRows, int_options) + 8;
  params.attention.device.new_cache_slots =
      torch::zeros({kValidateRows}, int_options);
  params.attention.device.block_tables =
      torch::zeros({kValidateRows, 2}, int_options);

  std::optional<ModelInputParams> capture_params;
  EXPECT_NO_THROW(capture_params = persistent_param.update(
                      tokens,
                      torch::Tensor(),
                      torch::Tensor(),
                      positions,
                      params,
                      /*padded_num_tokens=*/kValidateRows,
                      /*return_capture_params=*/true));
  ASSERT_TRUE(capture_params.has_value());
  {
    EXPECT_TRUE(torch::equal(capture_params->attention.device.q_seq_lens,
                             params.attention.device.q_seq_lens));
    EXPECT_TRUE(torch::equal(capture_params->attention.device.kv_seq_lens,
                             params.attention.device.kv_seq_lens));
    EXPECT_EQ(capture_params->attention.device.block_tables.size(0),
              kValidateRows);
  }
}

class HybridSpecVerifyPaddingTest : public ::testing::TestWithParam<int32_t> {};

TEST_P(HybridSpecVerifyPaddingTest, MetadataCoversBucketPadding) {
  ModelArgs args;
  args.model_type("qwen3_5_text");
  args.dtype("float32");
  args.hidden_size(8);
  args.max_position_embeddings(32);

  constexpr int64_t kNumSequences = 4;
  const int32_t kSpecWidth = GetParam();
  const int64_t kActualNumTokens = kNumSequences * kSpecWidth;
  const int64_t kBucketNumTokens =
      runtime::get_decode_graph_token_bucket(kActualNumTokens, false);
  const int64_t kMetadataRows =
      (kBucketNumTokens + kSpecWidth - 1) / kSpecWidth;

  runtime::Options options;
  options.block_size(4);
  options.max_seqs_per_batch(4);
  options.max_tokens_per_batch(64);
  options.num_speculative_tokens(kSpecWidth - 1);
  options.enable_speculative_decode(true);
  options.is_draft_engine(false);

  const torch::Device device("npu:0");
  ::xllm::npu::GraphPersistentParam persistent_param(
      args,
      device,
      options,
      /*need_update_attn_mask=*/false,
      /*is_hybrid_linear_attention=*/true);
  const torch::TensorOptions int_options =
      torch::dtype(torch::kInt).device(device);
  const torch::Tensor tokens = torch::arange(kActualNumTokens, int_options);
  const torch::Tensor positions = torch::arange(kActualNumTokens, int_options);
  ModelInputParams params;
  params.is_spec_verify = true;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.meta.num_sequences = kNumSequences;
  params.meta.q_max_seq_len = kSpecWidth;
  params.attention.host.q_seq_lens.assign(kNumSequences, kSpecWidth);
  params.attention.host.kv_seq_lens.assign(kNumSequences, 8);
  params.attention.device.q_seq_lens =
      torch::full({kNumSequences}, kSpecWidth, int_options);
  params.attention.device.kv_seq_lens =
      torch::full({kNumSequences}, 8, int_options);
  params.attention.device.new_cache_slots =
      torch::zeros({kActualNumTokens}, int_options);
  params.attention.device.block_tables =
      torch::zeros({kNumSequences, 2}, int_options);
  params.embedding.linear_state_ids = {1, 2, 3, 4};
  params.embedding.linear_state_indices =
      torch::tensor(params.embedding.linear_state_ids, int_options);
  params.embedding.linear_state_read_ids = {5, 6, 7, 8};
  params.embedding.linear_state_read_indices =
      torch::tensor(params.embedding.linear_state_read_ids, int_options);
  params.linear_state_validity_mask.assign(kNumSequences, 1);
  // Hybrid spec verify consumes token-wise expanded metadata: one row per
  // (sequence, draft token) with kv_seq_lens growing inside each sequence.
  params.graph.use_expanded_decode_for_spec_verify_attention = true;
  constexpr int64_t kKvLen = 20;
  std::vector<int32_t> expanded_kv_seq_lens_vec;
  expanded_kv_seq_lens_vec.reserve(kActualNumTokens);
  for (int64_t seq = 0; seq < kNumSequences; ++seq) {
    for (int64_t token = 0; token < kSpecWidth; ++token) {
      expanded_kv_seq_lens_vec.emplace_back(
          static_cast<int32_t>(kKvLen - kSpecWidth + token + 1));
    }
  }
  params.graph.expanded_kv_seq_lens =
      torch::tensor(expanded_kv_seq_lens_vec, int_options);
  params.graph.expanded_kv_seq_lens_vec = expanded_kv_seq_lens_vec;
  params.graph.expanded_block_tables =
      torch::zeros({kActualNumTokens, 2}, int_options);

  std::optional<ModelInputParams> capture_params;
  EXPECT_NO_THROW(capture_params = persistent_param.update(
                      tokens,
                      torch::Tensor(),
                      torch::Tensor(),
                      positions,
                      params,
                      /*padded_num_tokens=*/kBucketNumTokens,
                      /*return_capture_params=*/true));
  ASSERT_TRUE(capture_params.has_value());
  std::vector<int32_t> expected_state_ids = {1, 2, 3, 4};
  expected_state_ids.resize(static_cast<size_t>(kMetadataRows), 0);
  std::vector<int64_t> expected_validity = {1, 1, 1, 1};
  expected_validity.resize(static_cast<size_t>(kMetadataRows), 0);
  std::vector<int32_t> expected_query_lengths(
      static_cast<size_t>(kMetadataRows), kSpecWidth);
  expected_query_lengths.back() =
      static_cast<int32_t>(kBucketNumTokens - (kMetadataRows - 1) * kSpecWidth);
  EXPECT_EQ(capture_params->embedding.linear_state_ids, expected_state_ids);
  EXPECT_EQ(capture_params->linear_state_validity_mask, expected_validity);
  EXPECT_TRUE(torch::equal(capture_params->embedding.linear_state_indices.cpu(),
                           torch::tensor(expected_state_ids, torch::kInt32)));
  std::vector<int32_t> expected_read_ids = {5, 6, 7, 8};
  expected_read_ids.resize(static_cast<size_t>(kMetadataRows),
                           kPaddingLinearStateId);
  EXPECT_TRUE(
      torch::equal(capture_params->embedding.linear_state_read_indices.cpu(),
                   torch::tensor(expected_read_ids, torch::kInt32)));
  EXPECT_EQ(capture_params->attention.host.q_seq_lens, expected_query_lengths);
  EXPECT_TRUE(
      torch::equal(capture_params->attention.device.q_seq_lens.cpu(),
                   torch::tensor(expected_query_lengths, torch::kInt32)));
}

INSTANTIATE_TEST_SUITE_P(VerifyWidths,
                         HybridSpecVerifyPaddingTest,
                         ::testing::Values(3, 5));

TEST(AclGraphPersistentParamTest, ConfiguredDpEpPaddingFitsParallelAlignment) {
  GraphConfigRestore config_restore;
  const torch::Device device(torch::kCPU);
  const auto tensor_options = torch::TensorOptions().dtype(torch::kInt32);
  for (int32_t ep_size : {1, 16}) {
    SCOPED_TRACE(ep_size);
    const bool is_moe = ep_size > 1;
    EPLBConfig::get_instance().expert_parallel_degree(is_moe ? 2 : 0);
    ModelArgs args;
    args.model_type(is_moe ? "deepseek_v2" : "qwen3_5")
        .hidden_size(16)
        .head_dim(0)
        .max_position_embeddings(64)
        .dtype("float32")
        .num_experts_per_tok(is_moe ? 3 : 0);
    runtime::Options options;
    options.world_size(16)
        .dp_size(2)
        .ep_size(ep_size)
        .max_seqs_per_batch(16)
        .max_tokens_per_batch(64)
        .block_size(4);
    MappingNPU::Options mapping_options;
    mapping_options.dp_size(2)
        .tp_size(8)
        .moe_tp_size(16 / ep_size)
        .moe_ep_size(ep_size)
        .pp_size(1)
        .sp_size(1);
    MappingNPU mapping(
        /*rank_table_file=*/"", /*world_size=*/16, /*rank=*/0, mapping_options);
    DpEpPadding padding(
        torch::tensor({1, 1}, tensor_options),
        is_moe ? torch::tensor({1, 1}, tensor_options) : torch::Tensor(),
        args.num_experts_per_tok(),
        mapping.to_json(),
        device,
        torch::kFloat32,
        /*is_prefill=*/false);
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.num_sequences = 1;
    params.meta.q_max_seq_len = 1;
    params.attention.host.q_seq_lens = {1};
    params.attention.host.kv_seq_lens = {8};
    params.parallel.dp_global_token_nums = {1, 1};
    params.parallel.dp_ep_padding_data = padding.build();
    ASSERT_EQ(params.parallel.dp_ep_padding_data.ffn_padding_idx().size(0),
              is_moe ? 1 : 16);
    if (is_moe) {
      ASSERT_EQ(params.parallel.dp_ep_padding_data.moe_idx().size(0), 32);
      ASSERT_EQ(params.parallel.dp_ep_padding_data.expert_array().size(0), 32);
    }
    npu::GraphPersistentParam persistent(
        args,
        device,
        options,
        /*need_update_attn_mask=*/false,
        /*is_hybrid_linear_attention=*/!is_moe,
        /*supports_mla_graph_kv_bucketing=*/false,
        /*graph_capture_sizes=*/{1});
    const auto captured =
        persistent.update(torch::tensor({1}, tensor_options),
                          torch::Tensor(),
                          torch::Tensor(),
                          torch::tensor({7}, tensor_options),
                          params,
                          /*padded_num_tokens=*/1,
                          /*return_capture_params=*/true,
                          /*skip_token_update=*/false,
                          /*for_capture=*/true,
                          /*update_paged_attention_plan=*/false);
    ASSERT_TRUE(captured.has_value());
    EXPECT_TRUE(
        torch::equal(captured->parallel.dp_ep_padding_data.ffn_padding_idx(),
                     params.parallel.dp_ep_padding_data.ffn_padding_idx()));
    if (is_moe) {
      EXPECT_TRUE(torch::equal(captured->parallel.dp_ep_padding_data.moe_idx(),
                               params.parallel.dp_ep_padding_data.moe_idx()));
      EXPECT_TRUE(
          torch::equal(captured->parallel.dp_ep_padding_data.expert_array(),
                       params.parallel.dp_ep_padding_data.expert_array()));
    }
  }
}

TEST_F(AclGraphExecutorTest, ConfiguredEpOnlyIndicesMatchGraphWidth) {
  model_args_.model_type("deepseek_v4");
  options_.max_seqs_per_batch(20).max_tokens_per_batch(64).dp_size(1).ep_size(
      2);
  npu::GraphPersistentParam persistent(
      model_args_,
      *device_,
      options_,
      /*need_update_attn_mask=*/true,
      /*is_hybrid_linear_attention=*/false,
      /*supports_mla_graph_kv_bucketing=*/false,
      /*graph_capture_sizes=*/{17});
  for (int32_t rows : {17, 3}) {
    Batch batch;
    for (int32_t index = 0; index < rows; ++index) {
      auto single_batch = CreateTestBatch();
      batch.add(single_batch->get_sequences().front());
    }
    ForwardInput input = batch.prepare_forward_input(
        /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, model_args_);
    input = input.to(*device_, torch::kFloat32);
    auto& data = input.input_params.parallel.dp_ep_padding_data;
    data.attn_padding_idx(torch::arange(rows, input.token_ids.options()));
    const torch::Tensor indices =
        torch::arange(rows, input.token_ids.options());
    data.lm_head_skip_padding_token_indices(indices);
    auto captured = persistent.update(input.token_ids,
                                      torch::Tensor(),
                                      torch::Tensor(),
                                      input.positions,
                                      input.input_params,
                                      /*padded_num_tokens=*/17,
                                      /*return_capture_params=*/true,
                                      /*skip_token_update=*/false,
                                      /*for_capture=*/true,
                                      /*update_paged_attention_plan=*/false);
    ASSERT_TRUE(captured.has_value());
    const torch::Tensor& actual = captured->parallel.dp_ep_padding_data
                                      .lm_head_skip_padding_token_indices();
    EXPECT_EQ(actual.size(0), 17);
    EXPECT_TRUE(torch::equal(actual.slice(/*dim=*/0, /*start=*/0, /*end=*/rows),
                             indices));
    EXPECT_EQ(actual.slice(/*dim=*/0, /*start=*/rows, /*end=*/17)
                  .count_nonzero()
                  .item<int64_t>(),
              0);
  }
}

TEST(AuxHiddenCaptureTest, PreservesConfiguredLayerOrderAndResidual) {
  ModelArgs args;
  args.hidden_size(2).layers_to_capture({2, 0});
  AuxHiddenCapture capture(
      args, torch::TensorOptions().dtype(torch::kFloat32), 3);

  capture.capture_layer(
      /*layer_idx=*/0, torch::full({3, 2}, 10.0f), std::nullopt);
  capture.capture_layer(
      /*layer_idx=*/2, torch::full({3, 2}, 20.0f), torch::ones({3, 2}));
  const torch::Tensor hidden_states = torch::zeros({3, 2});
  const torch::Tensor residual = torch::ones({3, 2});
  const ModelOutput output = capture.finalize(hidden_states, residual);

  EXPECT_TRUE(torch::equal(output.residual, residual));
  EXPECT_TRUE(torch::equal(output.aux_hidden_states.slice(1, 0, 2),
                           torch::full({3, 2}, 21.0f)));
  EXPECT_TRUE(torch::equal(output.aux_hidden_states.slice(1, 2, 4),
                           torch::full({3, 2}, 10.0f)));
}

TEST(DSparkWorkerInputTest, ScalesPaddedAndRawDpTokenCountsTogether) {
  ModelInputParams params;
  params.parallel.dp_global_token_nums = {2, 0, 4};
  params.parallel.raw_dp_global_token_nums = {1, 0, 3};

  scale_speculative_parallel_token_counts(params, /*multiplier=*/5);

  EXPECT_EQ(params.parallel.dp_global_token_nums,
            (std::vector<int32_t>{10, 0, 20}));
  EXPECT_EQ(params.parallel.raw_dp_global_token_nums,
            (std::vector<int32_t>{5, 0, 15}));
}

TEST(SpeculativeOutputMetricsTest, CountsCommittedAndAcceptedTokensFromOutput) {
  // Row 0 accepts two draft tokens; row 1 accepts all five.
  const torch::Tensor tokens = torch::tensor(
      {{10, 11, 12, -1, -1, -1}, {20, 21, 22, 23, 24, 25}}, torch::kInt32);
  const auto stats = calculate_speculative_output_stats(tokens);

  EXPECT_EQ(stats.committed_tokens, 9);
  EXPECT_EQ(stats.accepted_per_position, (std::vector<int64_t>{2, 2, 1, 1, 1}));
}

TEST(SpeculativeWorkerDispatchTest, DecodeRequiresEveryDpRankToDecode) {
  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.parallel.dp_global_token_nums = {1, 1};
  params.parallel.dp_is_decode = {1, 1};
  EXPECT_TRUE(should_run_speculative_decode(params));

  params.parallel.dp_global_token_nums = {1};
  params.parallel.dp_is_decode = {1};
  EXPECT_TRUE(should_run_speculative_decode(params));

  params.parallel.dp_global_token_nums = {1, 8095};
  params.parallel.dp_is_decode = {1, 0};
  EXPECT_FALSE(should_run_speculative_decode(params));
  params.parallel.dp_global_token_nums.clear();
  params.parallel.dp_is_decode.clear();
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  EXPECT_FALSE(should_run_speculative_decode(params));
}

TEST(AclGraphPersistentParamTest, DecodeUpdatesEplbMaskWithoutSpecAttention) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .dtype("float32")
      .hidden_size(4)
      .max_position_embeddings(16)
      .head_dim(0);
  runtime::Options options;
  options.max_tokens_per_batch(/*value=*/8)
      .max_seqs_per_batch(/*value=*/4)
      .block_size(/*value=*/4)
      .dp_size(/*value=*/1);
  npu::GraphPersistentParam persistent_params(
      args, torch::Device(torch::kCPU), options);

  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 2;
  params.attention.host.q_seq_lens = {1, 1};
  params.attention.host.kv_seq_lens = {1, 1};
  params.expert.eplb_decode_token_mask =
      torch::tensor({true, false}, torch::kBool);
  torch::Tensor tokens = torch::tensor({1, 2}, torch::kInt);
  torch::Tensor positions = torch::tensor({0, 1}, torch::kInt);

  std::optional<ModelInputParams> capture_params =
      persistent_params.update(tokens,
                               torch::Tensor(),
                               torch::Tensor(),
                               positions,
                               params,
                               /*padded_num_tokens=*/4,
                               /*return_capture_params=*/true);

  ASSERT_TRUE(capture_params.has_value());
  EXPECT_TRUE(
      torch::equal(capture_params->expert.eplb_decode_token_mask,
                   torch::tensor({true, false, false, false}, torch::kBool)));

  params.meta.num_sequences = 1;
  params.attention.host.q_seq_lens = {1};
  params.attention.host.kv_seq_lens = {1};
  params.expert.eplb_decode_token_mask = torch::tensor({false}, torch::kBool);
  tokens = torch::tensor({3}, torch::kInt);
  positions = torch::tensor({2}, torch::kInt);
  capture_params = persistent_params.update(tokens,
                                            torch::Tensor(),
                                            torch::Tensor(),
                                            positions,
                                            params,
                                            /*padded_num_tokens=*/4,
                                            /*return_capture_params=*/true);
  ASSERT_TRUE(capture_params.has_value());
  EXPECT_TRUE(torch::equal(capture_params->expert.eplb_decode_token_mask,
                           torch::zeros({4}, torch::kBool)));
}

TEST(AclGraphPersistentParamTest, DecodePadsEachDpRankEplbMaskIndependently) {
  ModelArgs args;
  args.model_type("deepseek_v4")
      .dtype("float32")
      .hidden_size(4)
      .max_position_embeddings(16)
      .head_dim(0);
  runtime::Options options;
  options.max_tokens_per_batch(/*value=*/8)
      .max_seqs_per_batch(/*value=*/4)
      .block_size(/*value=*/4)
      .dp_size(/*value=*/2);
  npu::GraphPersistentParam persistent_params(
      args, torch::Device(torch::kCPU), options);

  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  params.meta.num_sequences = 3;
  params.attention.host.q_seq_lens = {1, 1, 1};
  params.attention.host.kv_seq_lens = {1, 1, 1};
  params.parallel.dp_global_token_nums = {1, 2};
  params.expert.eplb_decode_token_mask =
      torch::tensor({true, false, true}, torch::kBool);
  torch::Tensor tokens = torch::tensor({1, 2, 3}, torch::kInt);
  torch::Tensor positions = torch::tensor({0, 1, 2}, torch::kInt);

  std::optional<ModelInputParams> capture_params =
      persistent_params.update(tokens,
                               torch::Tensor(),
                               torch::Tensor(),
                               positions,
                               params,
                               /*padded_num_tokens=*/4,
                               /*return_capture_params=*/true);

  ASSERT_TRUE(capture_params.has_value());
  EXPECT_TRUE(torch::equal(
      capture_params->expert.eplb_decode_token_mask,
      torch::tensor({true, false, false, false, false, true, false, false},
                    torch::kBool)));
}

TEST_F(AclGraphExecutorTest, GraphExecutorUsesFirstFullAttentionKvCache) {
  auto batch = CreateTestBatch();
  ASSERT_FALSE(batch->empty());

  auto forward_input =
      batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                   /*min_decoding_bach_size=*/0,
                                   model_args_);
  forward_input = forward_input.to(*device_, torch::kFloat32);

  auto conv_cache =
      torch::zeros({4, 32, 3}, torch::dtype(torch::kFloat32).device(*device_));
  auto ssm_cache = torch::zeros({4, 8, 64, 64},
                                torch::dtype(torch::kFloat32).device(*device_));
  auto full_k = torch::randn({1000, 4 * model_args_.hidden_size()},
                             torch::dtype(torch::kFloat32).device(*device_));
  auto full_v = full_k.clone();

  std::vector<KVCache> hybrid_kv_caches;
  hybrid_kv_caches.emplace_back(
      LinearAttentionKVCacheTensors{conv_cache, ssm_cache});
  hybrid_kv_caches.emplace_back(KVCacheTensors{full_k, full_v});

  auto eager_model_output = model_->forward({forward_input.token_ids},
                                            {forward_input.positions},
                                            hybrid_kv_caches,
                                            {forward_input.input_params});
  auto graph_executor = std::make_unique<::xllm::npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);
  auto graph_model_output = graph_executor->run({forward_input.token_ids},
                                                {forward_input.positions},
                                                hybrid_kv_caches,
                                                {forward_input.input_params});

  EXPECT_TRUE(torch::allclose(eager_model_output.hidden_states,
                              graph_model_output.hidden_states,
                              /*rtol=*/1e-5,
                              /*atol=*/1e-6));
}

TEST_F(AclGraphExecutorTest, GraphReplaySamplingRespectsConstraintMask) {
  // The graph executors capture only the model forward; the LM-head
  // projection and the constrained sampler run eagerly on the replayed
  // output (llm_worker_impl computes logits and samples
  // after the replay). This pins the composition end to end: the mask the
  // batch builder installs constrains tokens sampled from graph-produced
  // logits, a replayed step with an advanced state rebuilds the mask and
  // keeps constraining, and the unconstrained row is untouched by the mask.
  constexpr uint32_t batch_size = 2;
  sequences_.clear();
  auto batch = std::make_unique<Batch>();

  std::vector<std::string> pieces(model_args_.vocab_size(), "x");
  pieces[static_cast<size_t>('{')] = "{";
  pieces[static_cast<size_t>('}')] = "}";
  // Stop tokens: a real grammar derives them from the tokenizer; any id
  // outside the structural pair keeps the toy grammar terminal-simple.
  const std::unordered_set<int32_t> stop_ids{2};

  SequenceParams constrained_params = seq_params_;
  constrained_params.request_id = "req-graph-constrained";
  constrained_params.json_object_grammar =
      std::make_shared<const JsonObjectGrammar>(pieces, stop_ids);
  SequenceParams plain_params = seq_params_;
  plain_params.request_id = "req-graph-plain";

  for (uint32_t i = 0; i < batch_size; ++i) {
    const bool constrained = (i == 0);
    sequences_.emplace_back(i,
                            std::vector<int32_t>{1, 3, 5, 7},
                            input_embedding_,
                            mm_data_,
                            fake_decoder_,
                            constrained ? constrained_params : plain_params);
    auto& sequence = sequences_.back();
    sequence.kv_state().add_blocks(BlockType::KV, block_manager_->allocate(2));
    sequence.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
    // The setup commit must stay inside the grammar or the sequence fails
    // at batch time; the plain row has no such constraint.
    sequence.append_token(constrained ? static_cast<int64_t>('{') : 100 + i);
    batch->add(&sequence);
  }

  // Fixed eager LM-head projection [hidden, vocab]: the graph replay
  // reproduces the captured hidden states, so a fixed projection gives
  // deterministic logits per step, like a tied-embedding model.
  torch::manual_seed(7);
  const torch::Tensor lm_head = torch::randn(
      {model_args_.hidden_size(), model_args_.vocab_size()},
      torch::TensorOptions().dtype(torch::kFloat32).device(*device_));

  auto graph_executor = std::make_unique<::xllm::npu::AclGraphExecutorImpl>(
      model_.get(), model_args_, *device_, options_);

  for (int32_t step = 0; step < 2; ++step) {
    auto forward_input =
        batch->prepare_forward_input(options_.num_speculative_tokens() + 1,
                                     /*min_decoding_bach_size=*/0,
                                     model_args_);
    ASSERT_TRUE(forward_input.sampling_params.filter_bitmask.defined())
        << "the batch builder must install the constraint mask";
    forward_input = forward_input.to(*device_, torch::kFloat32);
    forward_input.input_params.enable_graph = true;
    forward_input.input_params.attn_metadata =
        std::make_shared<layer::AttentionMetadata>();

    auto graph_model_output = graph_executor->run({forward_input.token_ids},
                                                  {forward_input.positions},
                                                  kv_caches_,
                                                  {forward_input.input_params});
    ASSERT_TRUE(graph_model_output.hidden_states.defined());
    // Pin that this step actually went through the ACL graph capture (the
    // executor silently falls back to eager on several shapes; a fallback
    // would still sample the masked logits, so only this assertion
    // distinguishes the graph-replay composition).
    auto* simple_model = dynamic_cast<SimpleCausalLM*>(model_.get());
    ASSERT_NE(simple_model, nullptr);
    EXPECT_TRUE(simple_model->last_forward_enabled_graph())
        << "the graph path must engage, not fall back to eager";

    // Eager post-replay pipeline: LM-head projection then the constrained
    // sampler, both on the replayed output.
    torch::Tensor logits = graph_model_output.hidden_states.matmul(lm_head);
    // The mask application writes the masked logits in place (add_-inf on
    // forbidden columns), so the mask-free reference must draw on a clone
    // taken before the constrained pass - otherwise the reference sees the
    // already-masked logits and the redirect check degenerates.
    torch::Tensor bare_logits = logits.clone();
    SampleOutput sample_output = sample(logits, forward_input.sampling_params);
    const torch::Tensor tokens = sample_output.next_tokens.to(torch::kCPU);

    // Row 0: the mask must keep the sample inside the live grammar's
    // allowed set (the random LM head's argmax over a 1000-wide vocab lands
    // in the two structural tokens only by a freak accident, so membership
    // proves the mask did the constraining).
    ASSERT_EQ(tokens.size(0), 2);
    const auto* live_state = sequences_[0].json_object_state();
    ASSERT_NE(live_state, nullptr);
    const auto allowed = live_state->grammar()->allowed_token_ids(*live_state);
    const int32_t sampled = tokens[0].item<int32_t>();
    EXPECT_NE(std::find(allowed.begin(), allowed.end(), sampled), allowed.end())
        << "the masked sample must stay inside the grammar";

    // Row 1: the unconstrained row's all-allow mask must not change the
    // sample, so it matches a mask-free reference draw; and the reference
    // row 0 shows the bare argmax the mask redirected away from.
    SamplingParameters reference = forward_input.sampling_params;
    reference.filter_bitmask = torch::Tensor();
    SampleOutput reference_output = sample(bare_logits, reference);
    const torch::Tensor reference_tokens =
        reference_output.next_tokens.to(torch::kCPU);
    EXPECT_EQ(tokens[1].item<int32_t>(), reference_tokens[1].item<int32_t>())
        << "the all-allow mask row must not perturb the plain row";
    const int32_t bare_row0 = reference_tokens[0].item<int32_t>();
    if (std::find(allowed.begin(), allowed.end(), bare_row0) == allowed.end()) {
      EXPECT_NE(sampled, bare_row0)
          << "the mask must redirect a grammar-violating argmax";
    }

    // Commit the constrained token so the next step replays with an
    // advanced grammar state and a rebuilt mask. append_token runs the
    // grammar commit path; a mask-violating token would fail the sequence
    // instead of advancing the state.
    const int32_t committed = tokens[0].item<int32_t>();
    const size_t committed_before = live_state->snapshot().token_ids.size();
    sequences_[0].append_token(committed);
    const auto* state_after = sequences_[0].json_object_state();
    ASSERT_NE(state_after, nullptr);
    EXPECT_EQ(state_after->snapshot().token_ids.size(), committed_before + 1)
        << "the grammar state must advance exactly once per commit";
    // The builder consumes the processed tokens into the KV count, so both
    // rows must commit their sampled token to have work at the next step.
    sequences_[1].append_token(tokens[1].item<int32_t>());
  }
}

}  // namespace xllm
