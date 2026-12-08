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

#include <framework/core/device.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "base_executor_impl.h"
#include "core/common/constants.h"
#include "core/framework/batch/batch.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/graph_eager_context.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/common/attention_metadata_builder.h"
#include "core/layers/common/word_embedding.h"
#include "core/layers/mlu/attention.h"
#include "core/util/scope_guard.h"
#include "mlu_graph_executor_impl.h"
#include "models/llm/mlu/glm5_next_graph.h"
#include "models/llm/mlu/mtp_topk_state.h"
#include "models/model_registry.h"
#include "platform/device.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/options.h"
#include "tests/core/layers/mlu/tests_utils.h"

namespace xllm {
namespace {

class ScopedConfigSnapshot final {
 public:
  ScopedConfigSnapshot()
      : max_tokens_for_graph_mode_(
            ExecutionConfig::get_instance().max_tokens_for_graph_mode()),
        enable_graph_mode_decode_no_padding_(
            ExecutionConfig::get_instance()
                .enable_graph_mode_decode_no_padding()) {}

  ~ScopedConfigSnapshot() {
    ExecutionConfig::get_instance().max_tokens_for_graph_mode(
        max_tokens_for_graph_mode_);
    ExecutionConfig::get_instance().enable_graph_mode_decode_no_padding(
        enable_graph_mode_decode_no_padding_);
  }

 private:
  int32_t max_tokens_for_graph_mode_;
  bool enable_graph_mode_decode_no_padding_;
};

TEST(DecodeGraphBucketTest, MapsTokenBucketsWithAndWithoutPadding) {
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/1, /*enable_no_padding=*/false),
            1);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/2, /*enable_no_padding=*/false),
            2);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/3, /*enable_no_padding=*/false),
            4);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/8, /*enable_no_padding=*/false),
            8);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/9, /*enable_no_padding=*/false),
            16);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/17, /*enable_no_padding=*/false),
            32);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/17, /*enable_no_padding=*/true),
            17);
}

}  // namespace

class MockCausalLM : public CausalLM {
 public:
  MockCausalLM(const torch::TensorOptions& options) : options_(options) {
    auto weight = torch::randn({1024, 1024}, options_) * 0.02;
    weight_ = register_parameter("weight", weight, false);
  }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& params) override {
    (void)tokens;
    (void)positions;
    (void)kv_caches;
    ++forward_cnt_;
    last_tokens_size_ = tokens.size(0);
    last_dp_token_nums_ = params.parallel.dp_global_token_nums;
    last_kv_max_seq_len_ = params.meta.kv_max_seq_len;
    last_block_table_width_ = params.attention.device.block_tables.defined()
                                  ? params.attention.device.block_tables.size(1)
                                  : 0;
    auto hidden_states = params.embedding.input_embedding.matmul(weight_);
    ModelOutput output(hidden_states);
    if (return_aux_hidden_states_) {
      output.aux_hidden_states = hidden_states + 1;
    }
    output.mtp_topk_state = mtp_topk_state_;
    return output;
  }
  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    (void)seleted_idxes;
    return hidden_states;
  }
  int32_t forward_cnt() const { return forward_cnt_; }
  int64_t last_tokens_size() const { return last_tokens_size_; }
  const std::vector<int32_t>& last_dp_token_nums() const {
    return last_dp_token_nums_;
  }
  int64_t last_kv_max_seq_len() const { return last_kv_max_seq_len_; }
  int64_t last_block_table_width() const { return last_block_table_width_; }
  void return_aux_hidden_states(bool value) {
    return_aux_hidden_states_ = value;
  }
  void set_mtp_topk_state(MtpTopkStatePtr state) {
    mtp_topk_state_ = std::move(state);
  }
  void load_model(std::unique_ptr<ModelLoader> loader) override {}
  torch::Device device() const override { return options_.device(); }
  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {}
  void update_expert_weight(int32_t layer_id) override {}
  const torch::TensorOptions& options() const override { return options_; }

 private:
  torch::Tensor input_;
  torch::Tensor weight_;
  MtpTopkStatePtr mtp_topk_state_;
  torch::TensorOptions options_;
  bool return_aux_hidden_states_ = false;
  int32_t forward_cnt_ = 0;
  int64_t last_tokens_size_ = 0;
  int64_t last_kv_max_seq_len_ = 0;
  int64_t last_block_table_width_ = 0;
  std::vector<int32_t> last_dp_token_nums_;
};

namespace {
class BlockTableModel final : public MockCausalLM {
 public:
  explicit BlockTableModel(const torch::TensorOptions& options)
      : MockCausalLM(options) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ModelOutput output =
        MockCausalLM::forward(tokens, positions, caches, params);
    const auto metadata =
        layer::AttentionMetadataBuilder::build(params, /*enable_mla=*/false);
    const auto table = metadata.block_table.to(torch::kFloat32);
    const auto columns = torch::arange(
        /*start=*/1, table.size(1) + 1, table.options());
    output.hidden_states = output.hidden_states.to(torch::kFloat32) +
                           (table * columns).sum(1, /*keepdim=*/true);
    return output;
  }
};

class DecodeAttentionModel final : public MockCausalLM {
 public:
  explicit DecodeAttentionModel(const torch::TensorOptions& options,
                                int64_t required_capacity = 0)
      : MockCausalLM(options),
        required_capacity_(required_capacity),
        attention_(/*num_heads=*/2,
                   /*head_size=*/128,
                   /*scale=*/0.08838835f,
                   /*num_kv_heads=*/1,
                   /*sliding_window=*/-1) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ++calls_;
    const auto metadata =
        layer::AttentionMetadataBuilder::build(params, /*enable_mla=*/false);
    // A positive captured maximum must cover every supported replay length.
    EXPECT_TRUE(metadata.max_seq_len <= 0 ||
                metadata.max_seq_len >= required_capacity_)
        << "Captured maximum " << metadata.max_seq_len
        << " does not cover replay capacity " << required_capacity_;
    auto query = torch::zeros({tokens.size(0), 256},
                              params.embedding.input_embedding.options());
    auto output = torch::empty_like(query);
    std::optional<torch::Tensor> lse;
    attention_->decoder_forward(query,
                                output,
                                lse,
                                caches[0].get_k_cache(),
                                caches[0].get_v_cache(),
                                metadata);
    return ModelOutput(output.reshape({tokens.size(0), 256}));
  }

  int32_t calls() const { return calls_; }

 private:
  int64_t required_capacity_;
  layer::Attention attention_;
  int32_t calls_ = 0;
};
}  // namespace

// An input-dependent producer and consumer make missing graph output copies,
// stale input addresses, and accidental producer replay observable.
class MtpSelectionModel final : public MockCausalLM {
 public:
  explicit MtpSelectionModel(const torch::TensorOptions& options)
      : MockCausalLM(options) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ModelOutput output =
        MockCausalLM::forward(tokens, positions, caches, params);
    auto state = std::dynamic_pointer_cast<const mlu::model::MluMtpTopkState>(
        params.mtp_topk_state);
    if (state == nullptr) {
      mlu::model::MluMtpTopkState::LayerStates layers;
      layers.reserve(1);
      layers.emplace_back(layer::DsaTopkState(
          tokens.to(torch::kInt32).unsqueeze(1).repeat({1, 2}),
          torch::ones_like(tokens, tokens.options().dtype(torch::kInt32))));
      state = std::make_shared<mlu::model::MluMtpTopkState>(std::move(layers));
    }
    output.hidden_states =
        state->layer_states()[0]->block_tables().to(torch::kFloat32) +
        positions.to(torch::kFloat32).unsqueeze(1);
    output.mtp_topk_state = state;
    return output;
  }
};

// Make optional-input branches and block-table refresh observable in replay.
class GraphInputsModel final : public MockCausalLM {
 public:
  explicit GraphInputsModel(const torch::TensorOptions& options)
      : MockCausalLM(options) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ModelOutput output =
        MockCausalLM::forward(tokens, positions, caches, params);
    if (params.linear_state_validity_mask_tensor.defined()) {
      output.hidden_states +=
          params.linear_state_validity_mask_tensor.unsqueeze(1);
    }
    for (const auto& entry : params.host_block_tables) {
      if (entry.block_type == BlockType::SWA ||
          entry.block_type == BlockType::KV) {
        output.hidden_states += entry.table.sum(1, /*keepdim=*/true);
      }
    }
    return output;
  }
};

// A replay must refresh request metadata and clear unused table rows/columns.
class ReplayInputModel final : public MockCausalLM {
 public:
  using MockCausalLM::MockCausalLM;

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    ModelOutput output =
        MockCausalLM::forward(tokens, positions, caches, params);
    const auto ints = tokens.options().dtype(torch::kInt32);
    const torch::Tensor state_ids =
        params.embedding.linear_state_indices.defined()
            ? params.embedding.linear_state_indices
            : torch::tensor(params.embedding.linear_state_ids, ints);
    const torch::Tensor mask =
        params.linear_state_validity_mask_tensor.defined()
            ? params.linear_state_validity_mask_tensor
            : torch::tensor(params.linear_state_validity_mask, ints);
    torch::Tensor values = output.hidden_states.to(torch::kFloat32);
    values += state_ids.to(torch::kFloat32).unsqueeze(1);
    values += mask.to(torch::kFloat32).unsqueeze(1);
    values += params.num_accepted_tokens.to(torch::kFloat32).unsqueeze(1);
    values += params.attention.device.block_tables.sum().to(torch::kFloat32);
    for (const auto& entry : params.host_block_tables) {
      if (entry.block_type == BlockType::SWA ||
          entry.block_type == BlockType::KV) {
        values += entry.table.sum().to(torch::kFloat32);
      }
    }
    output.hidden_states = values;
    return output;
  }
};

// Make mode, input format, and history changes observable without depending
// on a particular layer's weights or kernel numerical tolerance.
class GraphContractModel final : public MockCausalLM {
 public:
  explicit GraphContractModel(const torch::TensorOptions& options,
                              bool dual_input = false)
      : MockCausalLM(options),
        group_(
            std::make_unique<layer::test::MockProcessGroup>(options.device())),
        embedding_(make_embedding(options)),
        dual_input_(dual_input) {}

  layer::WordEmbedding get_word_embedding() override { return embedding_; }

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*caches*/,
                      const ModelInputParams& params) override {
    ++calls_;
    torch::Tensor token_embedding;
    if (dual_input_ || !params.embedding.input_embedding.defined()) {
      token_embedding = embedding_(tokens);
    }
    torch::Tensor embedding = params.embedding.input_embedding.defined()
                                  ? params.embedding.input_embedding
                                  : token_embedding;
    torch::Tensor values = embedding.sum(1).to(torch::kFloat32);
    if (dual_input_) {
      values += token_embedding.sum(1).to(torch::kFloat32);
    }
    values = values + (positions.dim() == 2 ? positions.sum(0) : positions);
    if (params.is_spec_verify) {
      values = values + params.num_accepted_tokens;
    }
    if (params.meta.batch_forward_type.is_chunked_prefill()) {
      values = values + 100;
    }
    values = values + params.meta.q_max_seq_len;
    return ModelOutput(values.unsqueeze(1));
  }

  int32_t calls() const { return calls_; }

  void set_token_weights(const torch::TensorOptions& options) {
    auto weights = torch::full({1024, 1024}, 0.01, options);
    for (int32_t token = 1; token <= 16; ++token) {
      weights.select(0, token).fill_(token * 0.01f);
    }
    embedding_->load_state_dict(StateDict({{"weight", weights}}));
  }

 private:
  layer::WordEmbedding make_embedding(const torch::TensorOptions& options) {
    ParallelArgs args(0, 1, group_.get());
    args.tp_group_ = group_.get();
    layer::WordEmbedding embedding(1024, 1024, args, options);
    embedding->load_state_dict(
        StateDict({{"weight", torch::full({1024, 1024}, 0.01, options)}}));
    return embedding;
  }

  std::unique_ptr<layer::test::MockProcessGroup> group_;
  layer::WordEmbedding embedding_{nullptr};
  bool dual_input_;
  int32_t calls_ = 0;
};

class PositionEchoModel final : public MockCausalLM {
 public:
  explicit PositionEchoModel(const torch::TensorOptions& options)
      : MockCausalLM(options) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*caches*/,
                      const ModelInputParams& /*params*/) override {
    ++calls_;
    torch::Tensor values = tokens.to(torch::kFloat32) * 1000 +
                           positions.select(0, 0).to(torch::kFloat32) +
                           positions.select(0, 1).to(torch::kFloat32) * 10 +
                           positions.select(0, 2).to(torch::kFloat32) * 100;
    return ModelOutput(values.unsqueeze(1));
  }

  int32_t calls() const { return calls_; }

 private:
  int32_t calls_ = 0;
};

namespace {

// Exercise the production GLM metadata through real executor capture/replay.
// Reading a page payload through KPool's table makes stale page IDs observable.
class GlmGraphMetadataModel final : public MockCausalLM {
 public:
  explicit GlmGraphMetadataModel(const torch::TensorOptions& options)
      : MockCausalLM(options),
        pages_(torch::arange(256, options.dtype(torch::kInt32)) * 7) {}

  bool requires_graph_forward_metadata() override { return true; }

  std::unique_ptr<ModelGraphMetadataState> create_graph_forward_metadata_state()
      override {
    return std::make_unique<mlu::model::Glm5NextGraphMetadataState>();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& params) override {
    mlu::model::Glm5NextGraphMetadata::prepare(state, positions, params);
  }

  ModelOutput forward(const torch::Tensor& /*tokens*/,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelInputParams& params) override {
    ++capture_count_;
    const auto& metadata = *params.attn_metadata;
    const auto& batch = *metadata.kpool_batch_metadata;
    CHECK_EQ(batch.row_batch.numel(), positions.numel());
    CHECK_EQ(batch.tail_indices.numel(), positions.numel());
    auto block_ids = batch.block_table.select(1, 0).to(torch::kInt64);
    auto values = pages_.index_select(0, block_ids) + metadata.kv_seq_lens +
                  batch.tail_indices;
    return ModelOutput(values.unsqueeze(1).expand({positions.numel(), 1024}));
  }

  int32_t capture_count() const { return capture_count_; }

 private:
  torch::Tensor pages_;
  int32_t capture_count_ = 0;
};

class HostMetadataState final : public ModelGraphMetadataState {
 public:
  torch::Tensor payload;
};

// A graph-owned scalar makes host Engram history and dynamic page-table data
// observable in actual replay, instead of inspecting persistent params fields.
class HostMetadataModel final : public MockCausalLM {
 public:
  using MockCausalLM::MockCausalLM;
  bool requires_graph_forward_metadata() override { return true; }
  std::unique_ptr<ModelGraphMetadataState> create_graph_forward_metadata_state()
      override {
    return std::make_unique<HostMetadataState>();
  }
  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& /*positions*/,
                                      ModelInputParams& params) override {
    auto& storage = static_cast<HostMetadataState*>(state)->payload;
    if (!storage.defined()) {
      storage = torch::zeros(
          {1},
          params.embedding.input_embedding.options().dtype(torch::kFloat32));
    }
    const float history = static_cast<float>(
        std::accumulate(params.embedding.engram_lookback_token_ids.begin(),
                        params.embedding.engram_lookback_token_ids.end(),
                        int64_t{0}));
    storage.fill_(
        history +
        params.host_block_tables.at(BlockType::SWA).sum().item<float>());
    payload_ = storage;
  }
  ModelOutput forward(const torch::Tensor& /*tokens*/,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& /*caches*/,
                      const ModelInputParams& params) override {
    ++calls_;
    auto values =
        params.embedding.input_embedding.to(torch::kFloat32).sum(1) + payload_;
    return ModelOutput(values.unsqueeze(1).expand({-1, 1024}).contiguous());
  }
  int32_t calls() const { return calls_; }

 private:
  torch::Tensor payload_;
  int32_t calls_ = 0;
};

// No production model name is used: graph dispatch follows the input contract.
class GroupedCausalLM : public MockCausalLM {
 public:
  explicit GroupedCausalLM(const torch::TensorOptions& options)
      : MockCausalLM(options) {}

  bool requires_graph_forward_metadata() override { return true; }

  std::unique_ptr<ModelGraphMetadataState> create_graph_forward_metadata_state()
      override {
    return std::make_unique<mlu::model::Glm5NextGraphMetadataState>();
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState* state,
                                      const torch::Tensor& positions,
                                      ModelInputParams& params) override {
    mlu::model::Glm5NextGraphMetadata::prepare(state, positions, params);
  }
};

class GroupedBlockTableModel final : public GroupedCausalLM {
 public:
  using GroupedCausalLM::GroupedCausalLM;

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& params) override {
    MockCausalLM::forward(tokens, positions, kv_caches, params);
    const auto& batch = *params.attn_metadata->kpool_batch_metadata;
    return ModelOutput(batch.block_table.index_select(0, batch.row_batch)
                           .select(1, 0)
                           .reshape({-1, 1}));
  }
};

class RequestSlotsModel final : public GroupedCausalLM {
 public:
  using GroupedCausalLM::GroupedCausalLM;
  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& caches,
                      const ModelInputParams& params) override {
    MockCausalLM::forward(tokens, positions, caches, params);
    const auto& batch = *params.attn_metadata->kpool_batch_metadata;
    return ModelOutput(
        params.embedding.linear_state_indices.index_select(0, batch.row_batch)
            .reshape({-1, 1}));
  }
};

class StatefulVerifyModel final : public GroupedCausalLM {
 public:
  explicit StatefulVerifyModel(const torch::TensorOptions& options,
                               bool with_aux = false)
      : GroupedCausalLM(options),
        with_aux_(with_aux),
        state_(torch::zeros({64}, options.dtype(torch::kFloat32))) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelInputParams& params) override {
    ++calls_;
    const int64_t batch = params.meta.num_sequences;
    const auto ids = params.embedding.linear_state_indices.to(torch::kInt64);
    auto value = tokens.to(torch::kFloat32).view({batch, -1}) +
                 positions.to(torch::kFloat32).view({batch, -1}) +
                 params.attention.device.new_cache_slots.view({batch, -1});
    const auto metadata = params.attn_metadata
                              ? params.attn_metadata
                              : std::make_shared<layer::AttentionMetadata>(
                                    layer::AttentionMetadataBuilder::build(
                                        params,
                                        /*enable_mla=*/true,
                                        /*compute_dtype=*/"half",
                                        std::nullopt,
                                        tokens.device()));
    auto history = metadata->kv_seq_lens;
    if (metadata->has_initial_states.defined()) {
      history = history + metadata->has_initial_states;
    }
    auto next = state_.index_select(0, ids) + params.num_accepted_tokens +
                history + params.attention.device.block_tables.sum(1);
    state_.index_copy_(
        0, ids, torch::where(ids > 0, next + 1, state_.index_select(0, ids)));
    ModelOutput output((value + next.unsqueeze(1)).reshape({-1, 1}));
    if (with_aux_) {
      output.aux_hidden_states = output.hidden_states * 2 + 7;
    }
    return output;
  }

  int32_t calls() const { return calls_; }
  const torch::Tensor& state() const { return state_; }

 private:
  bool with_aux_ = false;
  torch::Tensor state_;
  int32_t calls_ = 0;
};

void check_replays_updated_inputs_and_advances_state_exactly_once() {
  const torch::NoGradGuard no_grad;
  const torch::Device device("mlu:0");
  const auto floats =
      torch::TensorOptions().device(device).dtype(torch::kFloat32);
  const auto ints = floats.dtype(torch::kInt32);
  StatefulVerifyModel graph_model(floats);
  StatefulVerifyModel eager_model(floats);
  ModelArgs args;
  args.index_kpool(4).index_kpool_compress(true);
  args.model_type("glm5_next")
      .dtype("float32")
      .hidden_size(1)
      .max_position_embeddings(4096);
  runtime::Options options;
  options.block_size(16)
      .block_table_token_span(/*value=*/64)
      .num_speculative_tokens(/*num_speculative_tokens=*/3)
      .dp_size(1)
      .cp_size(4)
      .world_size(8)
      .enable_speculative_decode(true)
      .speculative_algorithm("MTP")
      .is_draft_engine(false);
  mlu::MluGraphExecutorImpl executor(&graph_model, args, device, options);
  std::vector<KVCache> caches;
  caches.emplace_back(
      LinearAttentionKVCacheTensors{torch::Tensor(), graph_model.state()});
  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.is_spec_verify = true;
  for (int32_t width : {2, 3}) {
    params.meta.q_max_seq_len = width;
    int32_t calls_after_capture = 0;
    for (int32_t round = 0; round < 4; ++round) {
      const int32_t requests = round == 1 ? 11 : 12;
      params.meta.num_sequences = requests;
      const int32_t histories[] = {46, 64, 65, 46};
      params.meta.kv_max_seq_len = histories[round];
      params.attention.host.q_seq_lens.resize(requests + 1);
      for (int32_t i = 0; i <= requests; ++i) {
        params.attention.host.q_seq_lens[i] = i * width;
      }
      params.attention.device.q_seq_lens =
          torch::tensor(params.attention.host.q_seq_lens, ints);
      auto tokens = torch::arange(requests * width, ints) + round;
      auto positions = tokens + 12;
      params.embedding.linear_state_ids.resize(requests);
      std::iota(params.embedding.linear_state_ids.begin(),
                params.embedding.linear_state_ids.end(),
                round + 1);
      params.embedding.linear_state_indices =
          torch::tensor(params.embedding.linear_state_ids, ints);
      params.linear_state_validity_mask.assign(requests, round % 2);
      params.num_accepted_tokens =
          torch::full({requests}, round % width + 1, ints);
      params.attention.device.kv_seq_lens =
          torch::arange(requests + 1, ints) * histories[round];
      params.attention.device.new_cache_slots = tokens + 32 * round;
      params.attention.device.block_tables =
          torch::full({requests, round == 2 ? 2 : 1}, round + 1, ints);
      // Both sources are legal. When supplied, the device mask must win even
      // when its values differ from the host mask used for metadata shape.
      params.linear_state_validity_mask_tensor =
          round % 2 == 0 ? torch::full({requests}, 1, ints.dtype(torch::kBool))
                         : torch::Tensor();
      auto expected = eager_model.forward(tokens, positions, caches, params);
      if (round % 2 == 1) {
        params.embedding.linear_state_indices = torch::Tensor();
      }
      auto actual = executor.run(tokens, positions, caches, params);
      Device(device).synchronize_default_stream();
      EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
      EXPECT_TRUE(torch::equal(graph_model.state(), eager_model.state()));
      if (round == 0) {
        calls_after_capture = graph_model.calls();
      } else {
        EXPECT_EQ(graph_model.calls(), calls_after_capture);
      }
    }
  }
}

void check_dflash2_refreshes_accepted_state_and_aux_at64k() {
  const torch::NoGradGuard no_grad;
  const torch::Device device("mlu:0");
  const auto floats =
      torch::TensorOptions().device(device).dtype(torch::kFloat32);
  const auto ints = floats.dtype(torch::kInt32);
  StatefulVerifyModel graph_model(floats, /*with_aux=*/true);
  StatefulVerifyModel eager_model(floats, /*with_aux=*/true);
  ModelArgs args;
  args.index_kpool(4).index_kpool_compress(true);
  args.model_type("glm5_next")
      .dtype("float32")
      .hidden_size(1)
      .max_position_embeddings(73728);
  runtime::Options options;
  options.block_size(16)
      .num_speculative_tokens(/*num_speculative_tokens=*/3)
      .dp_size(1)
      .cp_size(4)
      .world_size(8)
      .enable_speculative_decode(true)
      .speculative_algorithm("DFlash2")
      .enable_graph_aux_hidden_states(true)
      .is_draft_engine(false);
  mlu::MluGraphExecutorImpl executor(&graph_model, args, device, options);
  std::vector<KVCache> caches;
  caches.emplace_back(
      LinearAttentionKVCacheTensors{torch::Tensor(), graph_model.state()});
  ModelInputParams params;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.is_spec_verify = true;
  params.meta.q_max_seq_len = 4;
  int32_t calls_after_capture = 0;
  for (int32_t round = 0; round < 4; ++round) {
    const int32_t requests = round == 2 ? 13 : 14;
    params.meta.num_sequences = requests;
    params.meta.kv_max_seq_len = 65536 + round * 4;
    params.attention.host.q_seq_lens.resize(requests + 1);
    for (int32_t row = 0; row <= requests; ++row) {
      params.attention.host.q_seq_lens[row] = row * 4;
    }
    params.attention.host.kpool_query_lens.assign(requests, 4);
    params.attention.device.q_seq_lens =
        torch::tensor(params.attention.host.q_seq_lens, ints);
    params.attention.device.kv_seq_lens =
        torch::arange(requests + 1, ints) * (65536 + round * 4);
    params.attention.device.block_tables =
        torch::full({requests, 4098}, round + 1, ints);
    auto tokens = torch::arange(requests * 4, ints) + round;
    auto positions = tokens + 65536;
    params.attention.device.new_cache_slots = tokens + round * 64;
    params.embedding.linear_state_ids.resize(requests);
    std::iota(params.embedding.linear_state_ids.begin(),
              params.embedding.linear_state_ids.end(),
              1);
    params.embedding.linear_state_indices =
        torch::tensor(params.embedding.linear_state_ids, ints);
    params.linear_state_validity_mask.assign(requests, 1);
    params.num_accepted_tokens =
        (torch::arange(requests, ints) + round).remainder(4) + 1;
    const ModelOutput expected =
        eager_model.forward(tokens, positions, caches, params);
    const ModelOutput actual = executor.run(tokens, positions, caches, params);
    Device(device).synchronize_default_stream();
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_TRUE(torch::equal(graph_model.state(), eager_model.state()));
    ASSERT_TRUE(actual.aux_hidden_states.defined());
    EXPECT_EQ(actual.aux_hidden_states.size(0), requests * 4);
    EXPECT_TRUE(
        torch::equal(actual.aux_hidden_states, expected.aux_hidden_states));
    if (round == 0) {
      calls_after_capture = graph_model.calls();
    } else {
      EXPECT_EQ(graph_model.calls(), calls_after_capture);
    }
  }
}

void check_ordinary_stateful_decode_advances_once_per_run() {
  const torch::NoGradGuard no_grad;
  const torch::Device device("mlu:0");
  const auto floats =
      torch::TensorOptions().device(device).dtype(torch::kFloat32);
  const auto ints = floats.dtype(torch::kInt32);
  StatefulVerifyModel graph_model(floats);
  StatefulVerifyModel eager_model(floats);
  ModelArgs args;
  args.dtype("float32").hidden_size(1).max_position_embeddings(128);
  runtime::Options options;
  options.block_size(16).dp_size(1).cp_size(1);
  mlu::MluGraphExecutorImpl executor(&graph_model, args, device, options);
  std::vector<KVCache> caches;
  caches.emplace_back(
      LinearAttentionKVCacheTensors{torch::Tensor(), graph_model.state()});
  for (int32_t requests : {3, 4, 3, 5, 3}) {
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::DECODE;
    params.meta.num_sequences = requests;
    params.meta.q_max_seq_len = 1;
    params.meta.kv_max_seq_len = 16;
    params.attention.host.q_seq_lens.resize(requests + 1);
    std::iota(params.attention.host.q_seq_lens.begin(),
              params.attention.host.q_seq_lens.end(),
              0);
    params.attention.device.q_seq_lens = torch::arange(requests + 1, ints);
    params.attention.device.kv_seq_lens =
        torch::arange(requests + 1, ints) * 16;
    params.attention.device.new_cache_slots = torch::arange(requests, ints);
    params.attention.device.block_tables = torch::ones({requests, 1}, ints);
    params.embedding.linear_state_ids.resize(requests);
    std::iota(params.embedding.linear_state_ids.begin(),
              params.embedding.linear_state_ids.end(),
              1);
    params.num_accepted_tokens = torch::ones({requests}, ints);
    params.linear_state_validity_mask.assign(requests, 1);
    // The eager reference consumes the same public device metadata contract.
    params.embedding.linear_state_indices =
        torch::tensor(params.embedding.linear_state_ids, ints);
    auto tokens = torch::arange(requests, ints);
    auto expected = eager_model.forward(tokens, tokens, caches, params);
    auto actual = executor.run(tokens, tokens, caches, params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_TRUE(torch::equal(graph_model.state(), eager_model.state()));
  }
  EXPECT_EQ(graph_model.calls(), 4);
}

TEST(MluSpecVerifyGraphTest, VerifyAndDecodeAdvanceStateExactlyOnce) {
  {
    SCOPED_TRACE("ReplaysUpdatedInputsAndAdvancesStateExactlyOnce");
    ASSERT_NO_FATAL_FAILURE(
        check_replays_updated_inputs_and_advances_state_exactly_once());
  }
  {
    SCOPED_TRACE("Dflash2RefreshesAcceptedStateAndAuxAt64k");
    ASSERT_NO_FATAL_FAILURE(
        check_dflash2_refreshes_accepted_state_and_aux_at64k());
  }
  {
    SCOPED_TRACE("OrdinaryStatefulDecodeAdvancesOncePerRun");
    ASSERT_NO_FATAL_FAILURE(
        check_ordinary_stateful_decode_advances_once_per_run());
  }
}

}  // namespace

class MluGraphExecutorTest : public ::testing::Test {
 protected:
  MluGraphExecutorTest() = default;

  void SetUp() override {
    torch::Device device("mlu:0");
    tensor_options_ = torch::TensorOptions(torch::kBFloat16).device(device);

    model_args_.model_type("test_model");
    model_args_.dtype("bfloat16");
    model_args_.hidden_size(1024);
    model_args_.max_position_embeddings(2048);

    const uint32_t block_size = 16;

    options_.block_size(block_size);

    model_ = std::make_unique<MockCausalLM>(tensor_options_);
    rebuild_impl();
  }

  ForwardInput prepare_inputs(int32_t batch_size, uint64_t seed) {
    Device device(tensor_options_.device());
    device.set_seed(seed);
    const int64_t max_seq_len = model_args_.max_position_embeddings();
    const int64_t token_span = options_.block_table_token_span() > 0
                                   ? options_.block_table_token_span()
                                   : options_.block_size();
    const auto capabilities =
        ModelRegistry::get_mtp_capabilities(model_args_.model_type());
    const int64_t num_blocks_per_req =
        (max_seq_len + token_span - 1) / token_span +
        capabilities.graph_block_table_extra_columns;
    auto int_tensor_options = tensor_options_.dtype(torch::kInt32);
    auto token_ids = torch::full({batch_size}, 1, int_tensor_options);
    auto positions = torch::full({batch_size}, 1, int_tensor_options);
    auto new_cache_slots =
        torch::randint(0, 10, {batch_size}, int_tensor_options);
    auto block_table = torch::randint(
        0, 10, {batch_size, num_blocks_per_req}, int_tensor_options);
    std::vector<int32_t> q_seq_lens_vec(batch_size + 1, 0);
    std::vector<int32_t> kv_seq_lens_vec(batch_size + 1, 0);
    for (int32_t i = 0; i < batch_size; ++i) {
      q_seq_lens_vec[i + 1] = q_seq_lens_vec[i] + 1;
      kv_seq_lens_vec[i + 1] = kv_seq_lens_vec[i] + 1;
    }
    auto q_seq_lens = torch::tensor(q_seq_lens_vec, int_tensor_options);
    auto kv_seq_lens = torch::tensor(kv_seq_lens_vec, int_tensor_options);
    auto input_embedding =
        torch::randn({batch_size, model_args_.hidden_size()}, tensor_options_) *
        0.1;
    ModelInputParams input_params;
    input_params.meta.batch_forward_type = BatchForwardType::DECODE;
    input_params.meta.num_sequences = batch_size;
    input_params.meta.kv_max_seq_len = 1;
    input_params.meta.q_max_seq_len = 1;
    input_params.parallel.dp_global_token_nums = {1};
    input_params.parallel.dp_is_decode = {1};
    input_params.attention.device.new_cache_slots = new_cache_slots;
    input_params.attention.device.block_tables = block_table;
    input_params.attention.device.q_seq_lens = q_seq_lens;
    input_params.attention.device.kv_seq_lens = kv_seq_lens;
    input_params.attention.host.q_seq_lens = q_seq_lens_vec;
    input_params.attention.host.kv_seq_lens = kv_seq_lens_vec;
    input_params.embedding.input_embedding = input_embedding;

    kv_caches_.resize(batch_size);
    if (model_args_.index_kpool_compress()) {
      kv_caches_[0] = KVCache(LinearAttentionKVCacheTensors{
          torch::Tensor(), torch::zeros({1}, tensor_options_)});
    }
    ForwardInput input;
    input.token_ids = token_ids;
    input.positions = positions;
    input.input_params = input_params;
    return input;
  }

  void rebuild_impl() {
    if (model_->requires_graph_forward_metadata() &&
        model_args_.index_kpool() > 0) {
      MtpModelCapabilities capabilities;
      capabilities.supports_grouped_mtp_graph = true;
      capabilities.graph_block_table_extra_columns = 0;
      ModelRegistry::register_mtp_capabilities("test_grouped_model",
                                               capabilities);
      model_args_.model_type("test_grouped_model");
    }
    const torch::Device device("mlu:0");
    impl_ = std::make_unique<::xllm::mlu::MluGraphExecutorImpl>(
        model_.get(), model_args_, device, options_);
    base_impl_ = std::make_unique<BaseExecutorImpl>(
        model_.get(), model_args_, device, options_);
  }

  // Each scenario owns fresh executors and buffers while sharing process setup.
  void reset_scenario() {
    impl_.reset();
    base_impl_.reset();
    model_.reset();
    kv_caches_.clear();
    model_args_ = ModelArgs();
    options_ = runtime::Options();
    SetUp();
  }

  void check_different_batch_sizes();
  void check_mlu_graph_executor_vs_base_executor_impl_multiple_runs();
  void check_prefill_then_decode_captures_and_replays();
  void check_glm_metadata_replays_page_remaps_and_padded_buckets();
  void check_reuses_graph_across_source_strides_and_rows();
  void check_separates_block_table_layouts_and_refreshes_masks();
  void check_replays_shrunk_rows_and_clears_table_tails();
  void check_kv_split_decode_replays_across_logical_blocks();
  void check_unsupported_verify_uses_eager_and_decode_captures();
  void check_ordinary_target_only_replays_decode_at_same_shape();
  void check_mtp_target_only_replays_verify_prefill_at_same_shape();
  void check_mtp_draft_only_replays_decode_at_same_shape();
  void check_glm_mtp_draft_captures_both_modes_and_replays_new_rows();
  void check_target_graph_caches_both_embedding_shapes();
  void check_qwen_mtp_graph_keeps_token_and_hidden_inputs_separate();
  void check_dual_embeddings_and_mrope_survive_bucket_revisit();
  void check_external_embedding_can_capture_after_token_input();
  void check_fixed_input_formats_capture_once_per_deployment();
  void check_qwen_mrope_graph_refreshes_all_axes();
  void check_qwen_verify_pads_whole_requests_and_replays();
  void check_qwen_draft_reuses_request_bucket_across_row_counts();
  void check_padded_draft_keeps_whole_requests_across_stages();
  void check_padded_request_limit_honors_no_padding_option();
  void check_request_padding_aligns_tokens_to_tp_size();
  void check_padded_draft_separates_equal_token_counts();
  void check_dp_decode_pads_equal_and_uneven_counts_to_tp_graph_size();
  void check_padded_draft_graph_replays_fresh_embeddings();
  void check_padded_decode_graph_reuses_shape_across_request_changes();
  void check_padded_graph_keeps_request_groups_and_refreshes_blocks();
  void check_padded_graph_returns_fresh_auxiliary_hidden_states();
  void check_padded_graph_omits_disabled_auxiliary_hidden_states();
  void check_qwen_history_within_context_reuses_one_graph();
  void check_decode_attention_replays_growing_history_and_page_remaps();
  void check_piecewise_replay_refreshes_history_and_preserves_order();
  void check_multilayer_piecewise_replay_preserves_dependencies();

  ModelArgs model_args_;
  torch::TensorOptions tensor_options_;
  runtime::Options options_;
  std::unique_ptr<MockCausalLM> model_;
  std::vector<KVCache> kv_caches_;
  std::unique_ptr<::xllm::mlu::MluGraphExecutorImpl> impl_;
  std::unique_ptr<BaseExecutorImpl> base_impl_;
};

void MluGraphExecutorTest::
    check_glm_metadata_replays_page_remaps_and_padded_buckets() {
  options_.enable_graph_mode_decode_no_padding(false);
  auto model = std::make_unique<GlmGraphMetadataModel>(tensor_options_);
  mlu::MluGraphExecutorImpl executor(
      model.get(), model_args_, tensor_options_.device(), options_);

  // Revisit the four-token graph after capturing a different bucket, then
  // change request count within that bucket and change only physical page IDs.
  const std::vector<int32_t> batch_sizes = {3, 3, 2, 4, 3, 3};
  for (size_t step = 0; step < batch_sizes.size(); ++step) {
    const int32_t rows = batch_sizes[step];
    auto input = prepare_inputs(rows, /*seed=*/97);
    const int32_t page_id = static_cast<int32_t>(step) + 1;
    const int32_t state_id = page_id + 10;
    auto& params = input.input_params;
    params.attention.device.block_tables.fill_(page_id);
    params.embedding.linear_state_ids.assign(rows, state_id);
    params.embedding.linear_state_indices =
        torch::full({rows}, state_id, tensor_options_.dtype(torch::kInt32));
    for (int32_t row = 0; row <= rows; ++row) {
      params.attention.host.kv_seq_lens[row] = row * page_id;
    }
    params.attention.device.kv_seq_lens =
        torch::tensor(params.attention.host.kv_seq_lens,
                      tensor_options_.dtype(torch::kInt32));
    params.meta.kv_max_seq_len = page_id;

    auto output =
        executor.run(input.token_ids, input.positions, kv_caches_, params);
    torch_mlu::synchronize();
    auto expected =
        torch::full({rows, 1024}, page_id * 8 + state_id, tensor_options_);
    EXPECT_TRUE(torch::equal(output.hidden_states, expected)) << step;
  }
  EXPECT_EQ(model->capture_count(), 2);
}

// Test graph creation and execution with different batch sizes
void MluGraphExecutorTest::check_reuses_graph_across_source_strides_and_rows() {
  model_ = std::make_unique<GraphInputsModel>(tensor_options_);
  rebuild_impl();
  for (int32_t round = 0; round < 4; ++round) {
    const int32_t rows = round % 2 == 0 ? 5 : 7;
    auto input = prepare_inputs(rows, /*seed=*/101 + round);
    auto& params = input.input_params;
    params.linear_state_validity_mask_tensor =
        torch::ones({rows}, tensor_options_.dtype(torch::kBool));
    params.host_block_tables.set(
        BlockType::SWA,
        torch::full(
            {rows, 3}, round + 1, tensor_options_.dtype(torch::kInt32)));
    const auto strided = [](const torch::Tensor& tensor) {
      auto shape = tensor.sizes().vec();
      shape.back() *= 2;
      torch::Tensor storage = torch::zeros(shape, tensor.options());
      torch::Tensor view = storage.slice(
          tensor.dim() - 1, /*start=*/0, shape.back(), /*step=*/2);
      view.copy_(tensor);
      return view;
    };
    // Capture from non-contiguous inputs, then alternate with contiguous ones.
    if (round % 2 == 0) {
      input.token_ids = strided(input.token_ids);
      input.positions = strided(input.positions);
      params.embedding.input_embedding =
          strided(params.embedding.input_embedding);
      params.attention.device.q_seq_lens =
          strided(params.attention.device.q_seq_lens);
      params.attention.device.kv_seq_lens =
          strided(params.attention.device.kv_seq_lens);
      params.attention.device.new_cache_slots =
          strided(params.attention.device.new_cache_slots);
      params.linear_state_validity_mask_tensor =
          strided(params.linear_state_validity_mask_tensor);
      params.host_block_tables.set(
          BlockType::SWA, strided(params.host_block_tables.at(BlockType::SWA)));
    }
    auto expected =
        model_->forward(input.token_ids, input.positions, kv_caches_, params);
    auto actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    EXPECT_TRUE(torch::equal(expected.hidden_states, actual.hidden_states));
    // Stateless capture calls forward once; replay does not call it again.
    EXPECT_EQ(model_->forward_cnt(), round + 2);
  }
}

void MluGraphExecutorTest::
    check_separates_block_table_layouts_and_refreshes_masks() {
  model_ = std::make_unique<GraphInputsModel>(tensor_options_);
  rebuild_impl();
  for (int32_t round = 0; round < 8; ++round) {
    auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/105 + round);
    auto& params = input.input_params;
    const int32_t variant = round % 4;
    // A deployed model has fixed mask requirements. Values change on replay;
    // manager count, column count and order change the captured table layout.
    params.linear_state_validity_mask_tensor =
        torch::full({2}, round / 4, tensor_options_.dtype(torch::kBool));
    const int32_t columns = variant == 2 ? 4 : 3;
    params.host_block_tables.set(
        BlockType::SWA,
        torch::full(
            {2, columns}, round + 1, tensor_options_.dtype(torch::kInt32)));
    if (variant == 1 || variant == 3) {
      params.host_block_tables.set(
          BlockType::KV,
          torch::full({2, 1}, round + 2, tensor_options_.dtype(torch::kInt32)));
    }
    if (variant == 1) {
      const torch::Tensor swa_t = params.host_block_tables.at(BlockType::SWA);
      const torch::Tensor kv_t = params.host_block_tables.at(BlockType::KV);
      params.host_block_tables.set(BlockType::SWA, kv_t);
      params.host_block_tables.set(BlockType::KV, swa_t);
    }
    auto expected =
        model_->forward(input.token_ids, input.positions, kv_caches_, params);
    auto actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    EXPECT_TRUE(torch::equal(expected.hidden_states, actual.hidden_states));
    EXPECT_EQ(model_->forward_cnt(), round + 1 + std::min(round + 1, 4));
  }
}

void MluGraphExecutorTest::check_replays_shrunk_rows_and_clears_table_tails() {
  model_ = std::make_unique<ReplayInputModel>(tensor_options_);
  rebuild_impl();
  const auto ints = tensor_options_.dtype(torch::kInt32);
  const std::vector<int32_t> rows_by_step = {7, 5, 7, 6};
  const std::vector<int32_t> columns_by_step = {6, 2, 4, 1};
  std::vector<torch::Tensor> saved_outputs;
  saved_outputs.reserve(rows_by_step.size());

  for (std::size_t step = 0; step < rows_by_step.size(); ++step) {
    const int32_t rows = rows_by_step[step];
    auto input = prepare_inputs(rows, /*seed=*/180 + step);
    auto& params = input.input_params;
    const int32_t value = static_cast<int32_t>(step) + 1;
    params.attention.device.block_tables =
        torch::full({rows, columns_by_step[step]}, value * 2, ints);
    params.host_block_tables.set(BlockType::SWA,
                                 torch::full({rows, 2}, value * 3, ints));
    params.host_block_tables.set(BlockType::KV,
                                 torch::full({rows, 3}, value * 5, ints));
    params.embedding.linear_state_ids.resize(rows);
    std::iota(params.embedding.linear_state_ids.begin(),
              params.embedding.linear_state_ids.end(),
              value);
    params.linear_state_validity_mask.assign(rows, value % 2);
    params.num_accepted_tokens = torch::full({rows}, value + 1, ints);
    if (step % 2 == 0) {
      params.embedding.linear_state_indices =
          torch::tensor(params.embedding.linear_state_ids, ints);
      params.linear_state_validity_mask_tensor =
          torch::full({rows}, value % 2, ints.dtype(torch::kBool));
    } else {
      params.embedding.linear_state_indices = torch::Tensor();
      params.linear_state_validity_mask_tensor = torch::Tensor();
    }

    const torch::Tensor expected =
        model_->forward(input.token_ids, input.positions, kv_caches_, params)
            .hidden_states.clone();
    const int32_t calls_before_run = model_->forward_cnt();
    const torch::Tensor actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params)
            .hidden_states.clone();
    torch_mlu::synchronize();
    EXPECT_EQ(actual.size(0), rows);
    EXPECT_TRUE(torch::equal(actual, expected)) << step;
    EXPECT_EQ(model_->forward_cnt(), calls_before_run + (step == 0 ? 1 : 0));
    saved_outputs.emplace_back(actual);
  }
  EXPECT_FALSE(torch::equal(saved_outputs[0], saved_outputs[2]));
}

namespace {
class MetadataContractState final : public ModelGraphMetadataState {
 public:
  explicit MetadataContractState(int32_t* finishes) : finishes_(finishes) {}

  void finish_input_consumption() override { ++(*finishes_); }

 private:
  int32_t* finishes_ = nullptr;
};

class MetadataContractModel final : public MockCausalLM {
 public:
  MetadataContractModel(const torch::TensorOptions& options, bool metadata)
      : MockCausalLM(options), metadata_(metadata) {}

  bool requires_graph_forward_metadata() override { return metadata_; }

  std::unique_ptr<ModelGraphMetadataState> create_graph_forward_metadata_state()
      override {
    if (!metadata_) {
      return nullptr;
    }
    return std::make_unique<MetadataContractState>(&finishes_);
  }

  void prepare_graph_forward_metadata(ModelGraphMetadataState*,
                                      const torch::Tensor&,
                                      ModelInputParams& params) override {
    ++prepares_;
    read_ids_ = params.embedding.linear_state_read_ids;
  }

  int32_t prepares() const { return prepares_; }
  int32_t finishes() const { return finishes_; }
  const std::vector<int32_t>& read_ids() const { return read_ids_; }

 private:
  bool metadata_;
  int32_t prepares_ = 0;
  int32_t finishes_ = 0;
  std::vector<int32_t> read_ids_;
};
}  // namespace

TEST_F(MluGraphExecutorTest, MetadataAndStateSlotRequirementsAreIndependent) {
  options_.is_draft_engine(true);
  for (bool metadata : {false, true}) {
    for (bool slots_required : {false, true}) {
      MtpModelCapabilities capabilities;
      capabilities.supports_grouped_mtp_graph = true;
      ModelRegistry::register_mtp_capabilities("test_metadata_contract",
                                               capabilities);
      model_args_.model_type("test_metadata_contract");
      model_args_.layer_types(slots_required
                                  ? std::vector<std::string>{"linear_attention"}
                                  : std::vector<std::string>{"full_attention"});
      MetadataContractModel model(tensor_options_, metadata);
      mlu::MluGraphExecutorImpl executor(
          &model, model_args_, tensor_options_.device(), options_);
      for (int32_t step = 0; step < 3; ++step) {
        auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/401 + step);
        input.input_params.embedding.linear_state_read_ids = {step + 3,
                                                              step + 4};
        const auto actual = executor.run(
            input.token_ids, input.positions, kv_caches_, input.input_params);
        EXPECT_EQ(actual.hidden_states.size(0), 2);
        const bool graph_allowed = !slots_required;
        EXPECT_EQ(model.finishes(), metadata && graph_allowed ? step + 1 : 0);
        if (metadata && graph_allowed) {
          EXPECT_EQ(model.read_ids(),
                    input.input_params.embedding.linear_state_read_ids);
        }
      }
      const bool graph_allowed = !slots_required;
      EXPECT_EQ(model.forward_cnt(), graph_allowed ? 1 : 3);
      EXPECT_EQ(model.prepares(), metadata && graph_allowed ? 3 : 0);
    }
  }
}

TEST_F(MluGraphExecutorTest, PersistentInputsClearShrunkTailsAndDefaults) {
  auto full = prepare_inputs(/*batch_size=*/4, /*seed=*/114);
  const auto ints = tensor_options_.dtype(torch::kInt32);
  full.positions =
      torch::tensor({{1, 2, 3, 4}, {11, 12, 13, 14}, {21, 22, 23, 24}}, ints);
  auto& full_params = full.input_params;
  full_params.attention.device.new_cache_slots = torch::full({4}, 8, ints);
  full_params.attention.device.block_tables = torch::full({4, 5}, 9, ints);
  full_params.embedding.input_embedding =
      torch::full({4, 1024}, 7, tensor_options_);
  full_params.embedding.linear_state_ids = {1, 2, 3, 4};
  full_params.embedding.linear_state_indices =
      torch::tensor({1, 2, 3, 4}, ints);
  full_params.num_accepted_tokens = torch::full({4}, 8, ints);
  full_params.linear_state_validity_mask = {1, 1, 1, 1};
  full_params.linear_state_validity_mask_tensor =
      torch::ones({4}, ints.dtype(torch::kBool));
  full_params.host_block_tables.set(BlockType::SWA,
                                    torch::full({4, 2}, 8, ints));
  full_params.host_block_tables.set(BlockType::KV,
                                    torch::full({4, 3}, 9, ints));
  mlu::GraphLayout layout;
  layout.num_reqs = 4;
  layout.padded_num_reqs = 4;
  layout.padded_num_tokens = 4;
  layout.cache_pad_slot = -7;
  mlu::GraphPersistentParam buffers(full.token_ids,
                                    full.positions,
                                    full_params,
                                    layout,
                                    /*main_block_table_columns=*/5);
  buffers.update_input_buffer(
      full.token_ids, full.positions, full_params, layout);

  auto short_input = prepare_inputs(/*batch_size=*/2, /*seed=*/115);
  short_input.token_ids = torch::tensor({21, 22}, ints);
  short_input.positions = torch::tensor({{5, 6}, {15, 16}, {25, 26}}, ints);
  auto& short_params = short_input.input_params;
  short_params.attention.host.kv_seq_lens = {0, 4, 8};
  short_params.attention.device.kv_seq_lens = torch::tensor({0, 2, 4}, ints);
  short_params.attention.device.new_cache_slots = torch::tensor({31, 32}, ints);
  short_params.attention.device.block_tables = torch::full({2, 2}, 3, ints);
  short_params.embedding.linear_state_ids = {11, 12};
  short_params.embedding.linear_state_read_ids = {8, 9};
  short_params.embedding.linear_state_indices = torch::Tensor();
  short_params.num_accepted_tokens = torch::tensor({4, 5}, ints);
  short_params.linear_state_validity_mask = {1, 0};
  short_params.linear_state_validity_mask_tensor = torch::Tensor();
  short_params.host_block_tables.set(BlockType::SWA,
                                     torch::full({2, 2}, 4, ints));
  short_params.host_block_tables.set(BlockType::KV,
                                     torch::full({2, 3}, 5, ints));
  short_params.embedding.input_embedding =
      torch::full({2, 1024}, 2, tensor_options_);
  layout.num_reqs = 2;
  buffers.update_input_buffer(
      short_input.token_ids, short_input.positions, short_params, layout);
  torch_mlu::synchronize();

  EXPECT_TRUE(
      torch::equal(buffers.tokens_, torch::tensor({21, 22, 0, 0}, ints)));
  EXPECT_TRUE(torch::equal(
      buffers.positions_,
      torch::tensor({{5, 6, 0, 0}, {15, 16, 0, 0}, {25, 26, 0, 0}}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.attention.device.new_cache_slots,
                           torch::tensor({31, 32, -7, -7}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.attention.device.q_seq_lens,
                           torch::tensor({0, 1, 2, 3, 4}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.attention.device.kv_seq_lens,
                           torch::tensor({0, 2, 4, 9, 10}, ints)));
  EXPECT_TRUE(torch::equal(
      buffers.params_.attention.device.block_tables,
      torch::tensor(
          {{3, 3, 0, 0, 0}, {3, 3, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}},
          ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_indices,
                           torch::tensor({11, 12, 0, 0}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_read_indices,
                           torch::tensor({8, 9, 0, 0}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.num_accepted_tokens,
                           torch::tensor({4, 5, 1, 1}, ints)));
  EXPECT_TRUE(torch::equal(
      buffers.params_.linear_state_validity_mask_tensor,
      torch::tensor({true, false, false, false}, ints.dtype(torch::kBool))));
  EXPECT_TRUE(
      torch::equal(buffers.params_.embedding.input_embedding,
                   torch::cat({short_params.embedding.input_embedding,
                               torch::zeros({2, 1024}, tensor_options_)})));
  EXPECT_TRUE(torch::equal(
      buffers.params_.host_block_tables.at(BlockType::SWA),
      torch::cat({short_params.host_block_tables.at(BlockType::SWA),
                  torch::zeros({2, 2}, ints)})));
  EXPECT_TRUE(torch::equal(
      buffers.params_.host_block_tables.at(BlockType::KV),
      torch::cat({short_params.host_block_tables.at(BlockType::KV),
                  torch::zeros({2, 3}, ints)})));

  short_params.embedding.linear_state_indices = torch::tensor({13, 14}, ints);
  short_params.embedding.linear_state_read_indices =
      torch::tensor({3, 4}, ints);
  short_params.num_accepted_tokens = torch::Tensor();
  short_params.num_accepted_tokens_host = {9, 9};
  short_params.linear_state_validity_mask_tensor =
      torch::tensor({false, true}, ints.dtype(torch::kBool));
  buffers.update_input_buffer(
      short_input.token_ids, short_input.positions, short_params, layout);
  torch_mlu::synchronize();
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_indices,
                           torch::tensor({13, 14, 0, 0}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_read_indices,
                           torch::tensor({3, 4, 0, 0}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.num_accepted_tokens,
                           torch::ones({4}, ints)));
  EXPECT_TRUE(torch::equal(
      buffers.params_.linear_state_validity_mask_tensor,
      torch::tensor({false, true, false, false}, ints.dtype(torch::kBool))));
  EXPECT_TRUE(
      torch::equal(buffers.params_.embedding.input_embedding,
                   torch::cat({short_params.embedding.input_embedding,
                               torch::zeros({2, 1024}, tensor_options_)})));

  short_params.attention.device.block_tables = torch::full({2, 7}, 6, ints);
  torch_mlu::synchronize();
  EXPECT_DEATH(
      buffers.update_input_buffer(
          short_input.token_ids, short_input.positions, short_params, layout),
      "block_tables graph input exceeds column capacity");
  short_params.attention.device.block_tables = torch::full({2, 5}, 6, ints);
  short_params.embedding.linear_state_indices = torch::Tensor();
  short_params.embedding.linear_state_read_indices = torch::Tensor();
  short_params.embedding.linear_state_read_ids.clear();
  short_params.embedding.linear_state_ids.clear();
  short_params.linear_state_validity_mask_tensor = torch::Tensor();
  short_params.linear_state_validity_mask.clear();
  buffers.update_input_buffer(
      short_input.token_ids, short_input.positions, short_params, layout);
  torch_mlu::synchronize();
  EXPECT_TRUE(torch::equal(
      buffers.params_.attention.device.block_tables,
      torch::tensor(
          {{6, 6, 6, 6, 6}, {6, 6, 6, 6, 6}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}},
          ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_indices,
                           torch::zeros({4}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.embedding.linear_state_read_indices,
                           torch::zeros({4}, ints)));
  EXPECT_TRUE(torch::equal(buffers.params_.linear_state_validity_mask_tensor,
                           torch::zeros({4}, ints.dtype(torch::kBool))));
}

TEST_F(MluGraphExecutorTest, RejectsHostEmbeddingAtExecutorBoundary) {
  auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/272);
  input.input_params.embedding.input_embedding = torch::ones({2, 1024});
  torch_mlu::synchronize();
  EXPECT_DEATH(
      impl_->run(
          input.token_ids, input.positions, kv_caches_, input.input_params),
      "input_embedding graph input device changed");
}

TEST_F(MluGraphExecutorTest,
       EagerPageTablesAndEngramHistoryRefreshAcrossReplay) {
  MtpModelCapabilities capabilities;
  capabilities.supports_grouped_mtp_graph = true;
  capabilities.enable_piecewise_graph = true;
  capabilities.graph_dynamic_multi_block_tables = true;
  capabilities.graph_block_table_extra_columns = 0;
  ModelRegistry::register_mtp_capabilities("test_host_metadata", capabilities);
  model_args_.model_type("test_host_metadata");
  auto model = std::make_unique<HostMetadataModel>(tensor_options_);
  mlu::MluGraphExecutorImpl executor(
      model.get(), model_args_, tensor_options_.device(), options_);
  int32_t calls_after_capture = 0;
  for (int32_t step = 0; step < 3; ++step) {
    const int32_t rows = step == 1 ? 4 : 3;
    auto input = prepare_inputs(rows, /*seed=*/114 + step);
    auto& params = input.input_params;
    params.embedding.engram_lookback_token_ids.assign(rows, step + 1);
    params.host_block_tables.set(
        BlockType::SWA,
        torch::full({rows, step == 1 ? 256 : 1},
                    step + 7,
                    tensor_options_.dtype(torch::kInt32)));
    const float payload =
        static_cast<float>(rows * (step + 1)) +
        params.host_block_tables.at(BlockType::SWA).sum().item<float>();
    auto expected =
        (params.embedding.input_embedding.to(torch::kFloat32).sum(1) + payload)
            .unsqueeze(1)
            .expand({rows, 1024});
    const auto output =
        executor.run(input.token_ids, input.positions, kv_caches_, params);
    EXPECT_TRUE(torch::equal(output.hidden_states, expected));
    if (step == 0) {
      calls_after_capture = model->calls();
    } else {
      EXPECT_EQ(model->calls(), calls_after_capture);
    }
  }
}

void MluGraphExecutorTest::check_different_batch_sizes() {
  // Test with different batch sizes to ensure graph creation works
  const std::vector<uint32_t> batch_sizes = {1, 3, 65};
  for (auto batch_size : batch_sizes) {
    auto forward_input = prepare_inputs(batch_size, 1);
    auto eager_model_output = base_impl_->run({forward_input.token_ids},
                                              {forward_input.positions},
                                              kv_caches_,
                                              {forward_input.input_params});
    auto eager_output = eager_model_output.hidden_states;
    const int32_t calls_after_eager = model_->forward_cnt();

    auto graph_model_output = impl_->run({forward_input.token_ids},
                                         {forward_input.positions},
                                         kv_caches_,
                                         {forward_input.input_params});
    auto graph_output = graph_model_output.hidden_states;
    EXPECT_EQ(model_->forward_cnt(), calls_after_eager + 1);

    auto replay_model_output = impl_->run({forward_input.token_ids},
                                          {forward_input.positions},
                                          kv_caches_,
                                          {forward_input.input_params});
    auto replay_output = replay_model_output.hidden_states;
    EXPECT_EQ(model_->forward_cnt(), calls_after_eager + 1);

    CHECK_EQ(eager_output.sizes(), graph_output.sizes());
    CHECK_EQ(eager_output.sizes(), replay_output.sizes());
    // Compare outputs - should be identical
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::allclose(eager_output, graph_output, 1e-5, 1e-6));
    EXPECT_TRUE(torch::allclose(eager_output, replay_output, 1e-5, 1e-6));
  }
}

// Test multiple runs to verify consistency across different execution modes
void MluGraphExecutorTest::
    check_mlu_graph_executor_vs_base_executor_impl_multiple_runs() {
  int32_t batch_size = 5;
  int32_t seed = 42;
  auto forward_input = prepare_inputs(batch_size, seed);
  auto eager_model_output = base_impl_->run({forward_input.token_ids},
                                            {forward_input.positions},
                                            kv_caches_,
                                            {forward_input.input_params});
  auto eager_output = eager_model_output.hidden_states;

  auto graph_model_output = impl_->run({forward_input.token_ids},
                                       {forward_input.positions},
                                       kv_caches_,
                                       {forward_input.input_params});
  auto graph_output = graph_model_output.hidden_states;

  CHECK_EQ(eager_output.sizes(), graph_output.sizes());
  // Compare outputs - should be identical
  torch_mlu::synchronize();
  EXPECT_TRUE(torch::allclose(eager_output, graph_output, 1e-5, 1e-6));

  // Run multiple times and compare results
  const int32_t num_runs = 2;
  auto base_forward_input = prepare_inputs(batch_size + 1, seed);
  auto replay_forward_input = prepare_inputs(batch_size + 1, seed);
  EXPECT_TRUE(torch::allclose(
      base_forward_input.input_params.embedding.input_embedding,
      replay_forward_input.input_params.embedding.input_embedding,
      1e-5,
      1e-6));

  for (int i = 0; i < num_runs; ++i) {
    auto base_model_output = base_impl_->run({base_forward_input.token_ids},
                                             {base_forward_input.positions},
                                             kv_caches_,
                                             {base_forward_input.input_params});
    auto base_output = base_model_output.hidden_states;

    auto replay_model_output = impl_->run({replay_forward_input.token_ids},
                                          {replay_forward_input.positions},
                                          kv_caches_,
                                          {replay_forward_input.input_params});
    auto replay_output = replay_model_output.hidden_states;
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::allclose(base_output, replay_output, 1e-5, 1e-6));
    base_forward_input.input_params.embedding.input_embedding = base_output;
    replay_forward_input.input_params.embedding.input_embedding = replay_output;
    CHECK_EQ(base_output.sizes(), replay_output.sizes());
  }

  torch_mlu::synchronize();
  EXPECT_TRUE(torch::allclose(
      base_forward_input.input_params.embedding.input_embedding,
      replay_forward_input.input_params.embedding.input_embedding,
      1e-5,
      1e-6));
}

TEST_F(MluGraphExecutorTest, DraftEagerPreservesTypedTopkWhenAuxIsDisabled) {
  mlu::model::MluMtpTopkState::LayerStates expected_layers;
  expected_layers.emplace_back(layer::DsaTopkState(
      torch::tensor({{1, 2}, {3, 4}}, tensor_options_.dtype(torch::kInt32)),
      torch::tensor({5, 6}, tensor_options_.dtype(torch::kInt32))));
  const MtpTopkStatePtr expected_state =
      std::make_shared<mlu::model::MluMtpTopkState>(std::move(expected_layers));
  model_->return_aux_hidden_states(true);
  model_->set_mtp_topk_state(expected_state);
  model_args_.model_type("test_mtp");
  model_args_.index_share_for_mtp_iteration(true);
  model_args_.index_n_heads(1);
  model_args_.index_head_dim(1);
  model_args_.index_topk(1);
  options_.is_draft_engine(true);
  options_.enable_graph_aux_hidden_states(false);
  rebuild_impl();

  const int32_t batch_size = 2;
  const uint64_t seed = 23;
  auto forward_input = prepare_inputs(batch_size, seed);

  ModelOutput output = impl_->run({forward_input.token_ids},
                                  {forward_input.positions},
                                  kv_caches_,
                                  {forward_input.input_params});

  const auto native =
      std::dynamic_pointer_cast<const mlu::model::MluMtpTopkState>(
          output.mtp_topk_state);
  ASSERT_NE(native, nullptr);
  EXPECT_TRUE(torch::equal(
      native->layer_states()[0]->block_tables(),
      torch::tensor({{1, 2}, {3, 4}}, tensor_options_.dtype(torch::kInt32))));
  EXPECT_TRUE(torch::equal(
      native->layer_states()[0]->context_lens(),
      torch::tensor({5, 6}, tensor_options_.dtype(torch::kInt32))));
  EXPECT_FALSE(output.aux_hidden_states.defined());
  EXPECT_EQ(model_->forward_cnt(), 1);
}

void MluGraphExecutorTest::
    check_kv_split_decode_replays_across_logical_blocks() {
  model_ = std::make_unique<BlockTableModel>(tensor_options_);
  model_args_.model_type("glm_moe_dsa");
  options_.block_table_token_span(/*value=*/64)
      .is_draft_engine(/*value=*/false);
  rebuild_impl();
  const std::vector<int32_t> histories = {46, 64, 65, 129, 129, 46};
  for (std::size_t step = 0; step < histories.size(); ++step) {
    auto input = prepare_inputs(/*batch_size=*/3, 41 + step);
    input.input_params.meta.kv_max_seq_len = histories[step];
    input.input_params.attention.device.block_tables =
        torch::full({3, (histories[step] + 63) / 64},
                    static_cast<int64_t>(step + 1),
                    tensor_options_.dtype(torch::kInt32));
    auto actual = impl_
                      ->run(input.token_ids,
                            input.positions,
                            kv_caches_,
                            input.input_params)
                      .hidden_states.clone();
    EXPECT_EQ(model_->forward_cnt(), step + 1);
    if (step == 0) {
      EXPECT_EQ(model_->last_kv_max_seq_len(), 46);
      EXPECT_EQ(model_->last_block_table_width(), 33);
    }
    auto expected = model_->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(actual, expected.hidden_states));
  }
}

void MluGraphExecutorTest::
    check_unsupported_verify_uses_eager_and_decode_captures() {
  options_.is_draft_engine(false);
  rebuild_impl();

  const int32_t batch_size = 5;
  auto spec_input = prepare_inputs(batch_size, /*seed=*/13);
  spec_input.input_params.is_spec_verify = true;
  spec_input.input_params.num_accepted_tokens =
      torch::ones({batch_size}, tensor_options_.dtype(torch::kInt32));

  const auto expected_spec = base_impl_->run(spec_input.token_ids,
                                             spec_input.positions,
                                             kv_caches_,
                                             spec_input.input_params);
  const int32_t start_cnt = model_->forward_cnt();
  auto first_spec_output = impl_
                               ->run({spec_input.token_ids},
                                     {spec_input.positions},
                                     kv_caches_,
                                     {spec_input.input_params})
                               .hidden_states;
  auto second_spec_output = impl_
                                ->run({spec_input.token_ids},
                                      {spec_input.positions},
                                      kv_caches_,
                                      {spec_input.input_params})
                                .hidden_states;

  torch_mlu::synchronize();
  EXPECT_TRUE(torch::allclose(
      first_spec_output, expected_spec.hidden_states, 1e-5, 1e-6));
  EXPECT_TRUE(torch::allclose(
      second_spec_output, expected_spec.hidden_states, 1e-5, 1e-6));
  EXPECT_EQ(model_->forward_cnt(), start_cnt + 2);

  auto decode_input = prepare_inputs(batch_size, /*seed=*/14);
  const auto expected_decode = base_impl_->run(decode_input.token_ids,
                                               decode_input.positions,
                                               kv_caches_,
                                               decode_input.input_params);
  const int32_t calls_before_capture = model_->forward_cnt();
  auto first_decode_output = impl_
                                 ->run({decode_input.token_ids},
                                       {decode_input.positions},
                                       kv_caches_,
                                       {decode_input.input_params})
                                 .hidden_states;
  auto second_decode_output = impl_
                                  ->run({decode_input.token_ids},
                                        {decode_input.positions},
                                        kv_caches_,
                                        {decode_input.input_params})
                                  .hidden_states;

  torch_mlu::synchronize();
  EXPECT_TRUE(torch::allclose(
      first_decode_output, expected_decode.hidden_states, 1e-5, 1e-6));
  EXPECT_TRUE(torch::allclose(
      second_decode_output, expected_decode.hidden_states, 1e-5, 1e-6));
  EXPECT_EQ(model_->forward_cnt(), calls_before_capture + 1);
}

void MluGraphExecutorTest::
    check_ordinary_target_only_replays_decode_at_same_shape() {
  model_args_.model_type("qwen3_5_text");
  auto model = std::make_unique<GraphContractModel>(tensor_options_);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();
  for (int32_t step = 0; step < 4; ++step) {
    auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/210 + step);
    auto& params = input.input_params;
    params.embedding.input_embedding = torch::Tensor();
    params.is_spec_verify = step == 1 || step == 2;
    if (params.is_spec_verify) {
      params.num_accepted_tokens =
          torch::ones({3}, tensor_options_.dtype(torch::kInt32));
    }
    ModelOutput expected =
        contract->forward(input.token_ids, input.positions, kv_caches_, params);
    const int32_t before = contract->calls();
    ModelOutput actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (step != 3 ? 1 : 0));
  }
}

void MluGraphExecutorTest::
    check_mtp_target_only_replays_verify_prefill_at_same_shape() {
  model_args_.model_type("qwen3_5_text");
  options_.enable_speculative_decode(true)
      .speculative_algorithm("MTP")
      .is_draft_engine(false);
  auto model = std::make_unique<GraphContractModel>(tensor_options_);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();

  for (int32_t step = 0; step < 6; ++step) {
    auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/220 + step);
    auto& params = input.input_params;
    params.is_spec_verify = step < 3 || step == 5;
    params.meta.batch_forward_type = step == 0 || step == 5
                                         ? BatchForwardType::CHUNKED_PREFILL
                                         : BatchForwardType::DECODE;
    if (params.is_spec_verify) {
      params.num_accepted_tokens =
          torch::ones({3}, tensor_options_.dtype(torch::kInt32));
    }
    ModelOutput expected =
        contract->forward(input.token_ids, input.positions, kv_caches_, params);
    const int32_t before = contract->calls();
    ModelOutput actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (step != 5 ? 1 : 0));
  }
}

void MluGraphExecutorTest::check_mtp_draft_only_replays_decode_at_same_shape() {
  model_args_.model_type("qwen3_5_mtp");
  options_.enable_speculative_decode(true)
      .speculative_algorithm("MTP")
      .is_draft_engine(true);
  auto model = std::make_unique<GraphContractModel>(tensor_options_);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();

  for (int32_t step = 0; step < 4; ++step) {
    auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/230 + step);
    auto& params = input.input_params;
    params.meta.batch_forward_type = step == 1 || step == 2
                                         ? BatchForwardType::CHUNKED_PREFILL
                                         : BatchForwardType::DECODE;
    ModelOutput expected =
        contract->forward(input.token_ids, input.positions, kv_caches_, params);
    const int32_t before = contract->calls();
    ModelOutput actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (step != 3 ? 1 : 0));
  }
}

void MluGraphExecutorTest::check_target_graph_caches_both_embedding_shapes() {
  auto model = std::make_unique<GraphContractModel>(tensor_options_);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/3, 240 + round);
    if (round == 1) {
      input.input_params.embedding.input_embedding = torch::Tensor();
    }
    ModelOutput expected = contract->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const int32_t before = contract->calls();
    ModelOutput actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (round < 2 ? 1 : 0));
  }
}

void MluGraphExecutorTest::
    check_qwen_mtp_graph_keeps_token_and_hidden_inputs_separate() {
  auto model = std::make_unique<GraphContractModel>(tensor_options_,
                                                    /*dual_input=*/true);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();
  for (int32_t round = 0; round < 4; ++round) {
    auto input = prepare_inputs(/*batch_size=*/3, 250 + round);
    if (round % 2 == 0) {
      input.input_params.embedding.input_embedding = torch::Tensor();
    }
    ModelOutput expected = contract->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const int32_t before = contract->calls();
    ModelOutput actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (round < 2 ? 1 : 0));
  }
}

void MluGraphExecutorTest::
    check_dual_embeddings_and_mrope_survive_bucket_revisit() {
  auto model = std::make_unique<GraphContractModel>(tensor_options_,
                                                    /*dual_input=*/true);
  model->set_token_weights(tensor_options_);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();
  const auto ints = tensor_options_.dtype(torch::kInt32);
  const std::vector<int32_t> rows_by_step = {7, 5, 7, 6};
  std::vector<torch::Tensor> saved_outputs;
  saved_outputs.reserve(rows_by_step.size());

  for (std::size_t step = 0; step < rows_by_step.size(); ++step) {
    const int32_t rows = rows_by_step[step];
    const int32_t value = static_cast<int32_t>(step) + 1;
    auto input = prepare_inputs(rows, /*seed=*/190 + step);
    input.token_ids = torch::arange(1, rows + 1, ints) + value;
    input.positions = torch::stack({torch::arange(rows, ints) + value,
                                    torch::arange(rows, ints) + value + 10,
                                    torch::arange(rows, ints) + value + 20});
    input.input_params.embedding.input_embedding =
        torch::full({rows, model_args_.hidden_size()},
                    static_cast<float>(step + 1) * 0.02f,
                    tensor_options_);

    const torch::Tensor expected = contract
                                       ->forward(input.token_ids,
                                                 input.positions,
                                                 kv_caches_,
                                                 input.input_params)
                                       .hidden_states.clone();
    const int32_t calls_before_run = contract->calls();
    const torch::Tensor actual = impl_
                                     ->run(input.token_ids,
                                           input.positions,
                                           kv_caches_,
                                           input.input_params)
                                     .hidden_states.clone();
    torch_mlu::synchronize();
    EXPECT_EQ(actual.size(0), rows);
    EXPECT_TRUE(torch::equal(actual, expected)) << step;
    EXPECT_EQ(contract->calls(), calls_before_run + (step == 0 ? 1 : 0));
    saved_outputs.emplace_back(actual);
  }
  EXPECT_FALSE(torch::equal(saved_outputs[0], saved_outputs[2]));
}

void MluGraphExecutorTest::
    check_external_embedding_can_capture_after_token_input() {
  auto model = std::make_unique<GraphContractModel>(tensor_options_,
                                                    /*dual_input=*/false);
  GraphContractModel* contract = model.get();
  model_ = std::move(model);
  rebuild_impl();
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/3, 260 + round);
    if (round != 1) {
      input.input_params.embedding.input_embedding = torch::Tensor();
    }
    ModelOutput expected = contract->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const int32_t before = contract->calls();
    ModelOutput actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
    EXPECT_EQ(contract->calls(), before + (round < 2 ? 1 : 0));
  }
}

// Input formats are fixed within a deployment. Different executors may use
// different formats; they do not need entries in a shared graph cache.
void MluGraphExecutorTest::
    check_fixed_input_formats_capture_once_per_deployment() {
  for (const char* model_type : {"test_model", "qwen3_5_text"}) {
    for (int32_t format = 0; format < 4; ++format) {
      model_args_.model_type(model_type);
      auto model = std::make_unique<GraphContractModel>(tensor_options_);
      GraphContractModel* contract = model.get();
      model_ = std::move(model);
      rebuild_impl();
      for (int32_t round = 0; round < 3; ++round) {
        auto input = prepare_inputs(/*batch_size=*/3, 220 + round);
        if (format == 1) {
          input.token_ids = input.token_ids.to(torch::kInt64);
        } else if (format == 2) {
          input.positions = input.positions.to(torch::kInt64);
        } else if (format == 3) {
          input.positions = input.positions.unsqueeze(0).repeat({3, 1});
        }
        input.positions.add_(round);
        auto expected = contract->forward(
            input.token_ids, input.positions, kv_caches_, input.input_params);
        const int32_t before = contract->calls();
        auto actual = impl_->run(
            input.token_ids, input.positions, kv_caches_, input.input_params);
        EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
        EXPECT_EQ(contract->calls(), before + (round == 0 ? 1 : 0));
      }
    }
  }
}

void MluGraphExecutorTest::
    check_qwen_history_within_context_reuses_one_graph() {
  model_ = std::make_unique<BlockTableModel>(tensor_options_);
  model_args_.model_type("qwen3_5_text").max_position_embeddings(8192);
  rebuild_impl();
  const std::vector<int32_t> histories = {
      1024, 1025, 2048, 4096, 4097, 8192, 1024};
  for (size_t i = 0; i < histories.size(); ++i) {
    auto input = prepare_inputs(/*batch_size=*/3, 230 + i);
    input.input_params.meta.kv_max_seq_len = histories[i];
    const int64_t columns = (histories[i] + 15) / 16 + 1;
    input.input_params.attention.device.block_tables =
        torch::arange(columns, tensor_options_.dtype(torch::kInt32))
            .repeat({3, 1}) +
        static_cast<int64_t>(i + 1);
    input.input_params.attention.device.kv_seq_lens =
        torch::arange(4, tensor_options_.dtype(torch::kInt32)) * histories[i];
    auto actual = impl_
                      ->run(input.token_ids,
                            input.positions,
                            kv_caches_,
                            input.input_params)
                      .hidden_states.clone();
    EXPECT_EQ(model_->forward_cnt(), 1 + static_cast<int32_t>(i));
    if (i == 0) {
      EXPECT_EQ(model_->last_kv_max_seq_len(), histories[0]);
      EXPECT_EQ(model_->last_block_table_width(), 513);
    }
    auto expected = model_->forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(actual, expected.hidden_states));
  }
}

TEST_F(MluGraphExecutorTest, QwenRequiresPositiveDeclaredContext) {
  model_args_.model_type("qwen3_5_text").max_position_embeddings(0);
  EXPECT_DEATH(rebuild_impl(), "positive max_position_embeddings");
}

void MluGraphExecutorTest::
    check_decode_attention_replays_growing_history_and_page_remaps() {
  const torch::NoGradGuard no_grad;
  model_args_.model_type("qwen3_5_text").max_position_embeddings(8192);
  options_.is_draft_engine(false).enable_graph_mode_decode_no_padding(false);
  auto model =
      std::make_unique<DecodeAttentionModel>(tensor_options_,
                                             /*required_capacity=*/8192);
  DecodeAttentionModel* attention_model = model.get();
  DecodeAttentionModel eager_model(tensor_options_);
  model_ = std::move(model);
  rebuild_impl();

  const auto cpu_options =
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
  const auto page_values = torch::arange(544, cpu_options).remainder(23) / 8;
  const auto k_cache = torch::zeros({544, 1, 16, 128}, tensor_options_);
  const auto v_cache = page_values.to(tensor_options_)
                           .reshape({544, 1, 1, 1})
                           .expand({544, 1, 16, 128})
                           .contiguous();
  const std::vector<int32_t> histories = {16, 17, 1025, 4097, 8192, 17, 16};
  for (std::size_t step = 0; step < histories.size(); ++step) {
    SCOPED_TRACE(step);
    auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/313);
    const int32_t history = histories[step];
    const int64_t columns = (history + 15) / 16;
    auto table = torch::arange(columns, cpu_options.dtype(torch::kInt64))
                     .repeat({3, 1}) +
                 1;
    // Remap the final page even when history and table shape repeat.
    table.select(/*dim=*/1, columns - 1)
        .copy_(torch::arange(3, table.options()) + 513 +
               static_cast<int64_t>(step) * 3);
    input.input_params.meta.kv_max_seq_len = history;
    input.input_params.attention.device.block_tables =
        table.to(tensor_options_.dtype(torch::kInt32));
    input.input_params.attention.host.kv_seq_lens = {
        0, history, 2 * history, 3 * history};
    input.input_params.attention.device.kv_seq_lens =
        torch::tensor(input.input_params.attention.host.kv_seq_lens,
                      tensor_options_.dtype(torch::kInt32));
    kv_caches_[0] = KVCache(KVCacheTensors{k_cache, v_cache});
    const auto expected = eager_model.forward(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::allclose(
        actual.hidden_states, expected.hidden_states, 0.01, 0.01));
    // Zero queries/keys give uniform attention over the addressed tokens.
    const auto reference = page_values.index_select(0, table.reshape({-1}))
                               .reshape({3, columns})
                               .repeat_interleave(/*repeats=*/16, /*dim=*/1)
                               .narrow(/*dim=*/1, /*start=*/0, history)
                               .mean(/*dim=*/1, /*keepdim=*/true)
                               .expand({3, 256});
    EXPECT_TRUE(torch::allclose(
        actual.hidden_states.to(cpu_options), reference, 0.01, 0.01));
    EXPECT_EQ(attention_model->calls(), 1);
  }
}

void MluGraphExecutorTest::check_qwen_verify_pads_whole_requests_and_replays() {
  model_args_.model_type("qwen3_5_moe");
  options_.enable_speculative_decode(true)
      .speculative_algorithm("MTP")
      .is_draft_engine(false);
  rebuild_impl();

  auto input = prepare_inputs(/*batch_size=*/11, /*seed=*/113);
  input.input_params.is_spec_verify = true;
  input.input_params.meta.batch_forward_type =
      BatchForwardType::CHUNKED_PREFILL;
  input.input_params.num_accepted_tokens =
      torch::ones({11}, tensor_options_.dtype(torch::kInt32));
  const int32_t start_cnt = model_->forward_cnt();

  torch::Tensor first = impl_
                            ->run({input.token_ids},
                                  {input.positions},
                                  kv_caches_,
                                  {input.input_params})
                            .hidden_states;
  torch::Tensor second = impl_
                             ->run({input.token_ids},
                                   {input.positions},
                                   kv_caches_,
                                   {input.input_params})
                             .hidden_states;
  torch_mlu::synchronize();

  EXPECT_TRUE(torch::allclose(first, second, 1e-5, 1e-6));
  EXPECT_EQ(first.size(0), 11);
  EXPECT_EQ(model_->last_tokens_size(), 12);
  EXPECT_EQ(model_->forward_cnt(), start_cnt + 1);
}

void MluGraphExecutorTest::
    check_qwen_draft_reuses_request_bucket_across_row_counts() {
  model_args_.model_type("qwen3_5_mtp");
  options_.is_draft_engine(true);
  rebuild_impl();

  auto short_input = prepare_inputs(/*batch_size=*/27, /*seed=*/117);
  short_input.input_params.attention.host.kpool_query_lens.assign(/*count=*/9,
                                                                  /*value=*/3);
  auto long_input = prepare_inputs(/*batch_size=*/30, /*seed=*/119);
  long_input.input_params.attention.host.kpool_query_lens.assign(/*count=*/10,
                                                                 /*value=*/3);
  const int32_t start_cnt = model_->forward_cnt();

  torch::Tensor first = impl_
                            ->run({short_input.token_ids},
                                  {short_input.positions},
                                  kv_caches_,
                                  {short_input.input_params})
                            .hidden_states;
  torch_mlu::synchronize();
  first = first.clone();
  torch::Tensor second = impl_
                             ->run({long_input.token_ids},
                                   {long_input.positions},
                                   kv_caches_,
                                   {long_input.input_params})
                             .hidden_states;
  torch_mlu::synchronize();

  EXPECT_EQ(first.size(0), 27);
  EXPECT_EQ(second.size(0), 30);
  EXPECT_EQ(model_->last_tokens_size(), 30);
  EXPECT_EQ(model_->forward_cnt(), start_cnt + 1);
  EXPECT_FALSE(torch::allclose(first, second.narrow(0, 0, 27)));
}

void MluGraphExecutorTest::check_qwen_mrope_graph_refreshes_all_axes() {
  model_args_.model_type("qwen3_5_text");
  auto model = std::make_unique<PositionEchoModel>(tensor_options_);
  PositionEchoModel* echo = model.get();
  model_ = std::move(model);
  options_.is_draft_engine(false);
  rebuild_impl();

  auto input = prepare_inputs(/*batch_size=*/5, /*seed=*/121);
  const auto ints = tensor_options_.dtype(torch::kInt32);
  input.positions = torch::tensor(
      {{1, 2, 3, 4, 5}, {11, 12, 13, 14, 15}, {21, 22, 23, 24, 25}}, ints);
  torch::Tensor first = impl_
                            ->run({input.token_ids},
                                  {input.positions},
                                  kv_caches_,
                                  {input.input_params})
                            .hidden_states.clone();

  torch::Tensor second_positions = torch::tensor(
      {{2, 3, 4, 5, 6}, {12, 13, 14, 15, 16}, {22, 23, 24, 25, 26}}, ints);
  torch::Tensor second = impl_
                             ->run({input.token_ids},
                                   {second_positions},
                                   kv_caches_,
                                   {input.input_params})
                             .hidden_states.clone();
  torch::Tensor again = impl_
                            ->run({input.token_ids},
                                  {input.positions},
                                  kv_caches_,
                                  {input.input_params})
                            .hidden_states;
  torch_mlu::synchronize();

  EXPECT_TRUE(torch::equal(
      first,
      torch::tensor({{3211.0f}, {3322.0f}, {3433.0f}, {3544.0f}, {3655.0f}},
                    tensor_options_.dtype(torch::kFloat32))));
  EXPECT_TRUE(torch::equal(
      second,
      torch::tensor({{3322.0f}, {3433.0f}, {3544.0f}, {3655.0f}, {3766.0f}},
                    tensor_options_.dtype(torch::kFloat32))));
  EXPECT_TRUE(torch::equal(first, again));
  EXPECT_EQ(echo->calls(), 1);
}

TEST(MluMtpContractTest, QwenAdapterKeepsOnlyDraftLayers) {
  ModelArgs args;
  args.model_type("qwen3_5_text");
  args.n_layers(24);
  args.num_nextn_predict_layers(2);
  args.full_attention_interval(4);
  ModelRegistry::configure_mtp_args(
      args, "MTP", /*is_draft_engine=*/true, /*is_python_model=*/false);

  EXPECT_EQ(args.n_layers(), 2);
  EXPECT_EQ(args.layer_types(),
            std::vector<std::string>({"full_attention", "full_attention"}));
  EXPECT_EQ(args.full_attention_interval(), 1);
}

TEST_F(MluGraphExecutorTest, OverConfiguredTokenLimitFallsBackToEager) {
  ScopedConfigSnapshot config_snapshot;
  ExecutionConfig::get_instance().max_tokens_for_graph_mode(33);
  options_.is_draft_engine(false);
  options_.max_seqs_per_batch(32);
  rebuild_impl();

  const int32_t batch_size = 33;
  const uint64_t seed = 79;
  auto forward_input = prepare_inputs(batch_size, seed);
  const auto expected = base_impl_->run(forward_input.token_ids,
                                        forward_input.positions,
                                        kv_caches_,
                                        forward_input.input_params);
  const int32_t start_cnt = model_->forward_cnt();

  auto first_output = impl_
                          ->run({forward_input.token_ids},
                                {forward_input.positions},
                                kv_caches_,
                                {forward_input.input_params})
                          .hidden_states;
  auto second_output = impl_
                           ->run({forward_input.token_ids},
                                 {forward_input.positions},
                                 kv_caches_,
                                 {forward_input.input_params})
                           .hidden_states;

  torch_mlu::synchronize();
  EXPECT_TRUE(
      torch::allclose(first_output, expected.hidden_states, 1e-5, 1e-6));
  EXPECT_TRUE(
      torch::allclose(second_output, expected.hidden_states, 1e-5, 1e-6));
  EXPECT_EQ(model_->forward_cnt(), start_cnt + 2);
  EXPECT_EQ(model_->last_tokens_size(), batch_size);
}

TEST_F(MluGraphExecutorTest, PersistentTensorBytesIncludeLazyAux) {
  auto input = prepare_inputs(/*batch_size=*/4, /*seed=*/83);
  input.input_params.parallel.dp_global_token_nums = {4};
  mlu::GraphLayout layout;
  layout.num_reqs = 4;
  layout.padded_num_reqs = 4;
  layout.padded_num_tokens = 4;
  auto buffers = std::make_unique<mlu::GraphPersistentParam>(
      input.token_ids,
      input.positions,
      input.input_params,
      layout,
      /*main_block_table_columns=*/256);
  mlu::MluGraph graph(std::move(buffers));
  graph.update_input_buffer(model_.get(),
                            input.token_ids,
                            input.positions,
                            input.input_params,
                            layout);
  const std::size_t base_bytes = graph.owned_persistent_tensor_bytes();
  model_->return_aux_hidden_states(true);
  runtime::Options options = options_;
  options.enable_graph_aux_hidden_states(true);
  const ModelOutput output = graph.capture(
      model_.get(),
      kv_caches_,
      torch_mlu::graph_pool_handle(),
      torch_mlu::getStreamFromPool(/*isHighPriority=*/false,
                                   tensor_options_.device().index()),
      options);
  ASSERT_TRUE(output.aux_hidden_states.defined());
  const std::size_t output_bytes =
      output.hidden_states.numel() * output.hidden_states.element_size();
  const std::size_t aux_bytes = output.aux_hidden_states.numel() *
                                output.aux_hidden_states.element_size();
  EXPECT_EQ(graph.owned_persistent_tensor_bytes(),
            base_bytes + output_bytes + aux_bytes);
  graph.replay();
  torch_mlu::synchronize();
  EXPECT_EQ(graph.owned_persistent_tensor_bytes(),
            base_bytes + output_bytes + aux_bytes);
}

void MluGraphExecutorTest::check_prefill_then_decode_captures_and_replays() {
  options_.is_draft_engine(false);
  rebuild_impl();

  const int32_t batch_size = 5;
  const uint64_t prefill_seed = 23;
  auto prefill_input = prepare_inputs(batch_size, prefill_seed);
  prefill_input.input_params.meta.batch_forward_type =
      BatchForwardType::PREFILL;

  const auto expected_prefill = base_impl_->run(prefill_input.token_ids,
                                                prefill_input.positions,
                                                kv_caches_,
                                                prefill_input.input_params);
  const int32_t before = model_->forward_cnt();
  ModelOutput prefill_output = impl_->run({prefill_input.token_ids},
                                          {prefill_input.positions},
                                          kv_caches_,
                                          {prefill_input.input_params});

  const uint64_t decode_seed = 29;
  auto decode_input = prepare_inputs(batch_size, decode_seed);
  auto first_decode_output = impl_
                                 ->run({decode_input.token_ids},
                                       {decode_input.positions},
                                       kv_caches_,
                                       {decode_input.input_params})
                                 .hidden_states;
  auto second_decode_output = impl_
                                  ->run({decode_input.token_ids},
                                        {decode_input.positions},
                                        kv_caches_,
                                        {decode_input.input_params})
                                  .hidden_states;

  torch_mlu::synchronize();
  EXPECT_TRUE(torch::allclose(prefill_output.hidden_states,
                              expected_prefill.hidden_states,
                              1e-5,
                              1e-6));
  EXPECT_TRUE(
      torch::allclose(first_decode_output, second_decode_output, 1e-5, 1e-6));
  EXPECT_EQ(model_->forward_cnt(), before + 2);
}

void MluGraphExecutorTest::
    check_dp_decode_pads_equal_and_uneven_counts_to_tp_graph_size() {
  options_.is_draft_engine(false);
  options_.world_size(8);
  options_.dp_size(2);
  rebuild_impl();

  for (const std::vector<int32_t>& token_nums :
       {std::vector<int32_t>{2, 2}, std::vector<int32_t>{1, 2}}) {
    auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/61);
    input.input_params.parallel.dp_global_token_nums = token_nums;
    input.input_params.parallel.dp_is_decode = {1, 1};
    const torch::Tensor first = impl_
                                    ->run(input.token_ids,
                                          input.positions,
                                          kv_caches_,
                                          input.input_params)
                                    .hidden_states.clone();
    const torch::Tensor second = impl_
                                     ->run(input.token_ids,
                                           input.positions,
                                           kv_caches_,
                                           input.input_params)
                                     .hidden_states;
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(first, second));
    EXPECT_EQ(model_->forward_cnt(), 1);
    EXPECT_EQ(model_->last_tokens_size(), 4);
    EXPECT_EQ(model_->last_dp_token_nums(), std::vector<int32_t>({4, 4}));
  }
}

TEST_F(MluGraphExecutorTest, MetadataOnlyDraftReplaysWithoutLinearStateSlots) {
  options_.is_draft_engine(true);
  model_args_.index_kpool(4).index_kpool_compress(false).layer_types(
      {"full_attention"});
  model_ = std::make_unique<GroupedCausalLM>(tensor_options_);
  rebuild_impl();
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/4, /*seed=*/71 + round);
    input.input_params.clear_linear_attention_state();
    kv_caches_.clear();
    auto expected = base_impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    const int32_t before = model_->forward_cnt();
    auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    EXPECT_TRUE(torch::equal(expected.hidden_states, actual.hidden_states));
    EXPECT_EQ(model_->forward_cnt(), before + (round == 0 ? 1 : 0));
  }
}

void MluGraphExecutorTest::check_padded_draft_graph_replays_fresh_embeddings() {
  options_.is_draft_engine(true);
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<GroupedCausalLM>(tensor_options_);
  rebuild_impl();
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/4, /*seed=*/31 + round);
    input.input_params.embedding.linear_state_ids = {1, 2};
    input.input_params.embedding.linear_state_indices = torch::tensor(
        {1 + round, 2 + round}, tensor_options_.dtype(torch::kInt32));
    input.input_params.attention.host.kpool_query_lens = {2, 2};
    auto expected = base_impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(expected.hidden_states, actual.hidden_states));
    EXPECT_EQ(model_->forward_cnt(), round + 3);
  }
}

void MluGraphExecutorTest::
    check_padded_decode_graph_reuses_shape_across_request_changes() {
  options_.is_draft_engine(false);
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<RequestSlotsModel>(tensor_options_);
  rebuild_impl();
  const auto ints = tensor_options_.dtype(torch::kInt32);
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/51 + round);
    input.input_params.embedding.linear_state_ids = {1, 2};
    input.input_params.embedding.linear_state_indices =
        torch::tensor({1 + round, 2 + round}, ints);
    const torch::Tensor expected =
        input.input_params.embedding.linear_state_indices.reshape({2, 1});
    auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(expected, actual.hidden_states));
    EXPECT_EQ(model_->forward_cnt(), 2);
  }
}

void MluGraphExecutorTest::
    check_padded_graph_keeps_request_groups_and_refreshes_blocks() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<GroupedBlockTableModel>(tensor_options_);
  options_.is_draft_engine(true);
  rebuild_impl();
  auto input = prepare_inputs(/*batch_size=*/4, /*seed=*/77);
  input.input_params.embedding.linear_state_ids = {1, 2, 3, 4};
  const auto ints = tensor_options_.dtype(torch::kInt32);
  // Keep tensor shapes, token count and state slots fixed. Only the model's
  // request grouping changes; returning to an earlier group must reuse its
  // graph and refresh the block table materialized by the metadata hook.
  // The final two rounds also remap pages consecutively at the same shape.
  for (int32_t round = 0; round < 4; ++round) {
    const bool grouped = round != 1;
    input.input_params.embedding.linear_state_ids =
        grouped ? std::vector<int32_t>{1, 2} : std::vector<int32_t>{1, 2, 3, 4};
    input.input_params.attention.host.kpool_query_lens =
        grouped ? std::vector<int32_t>{2, 2} : std::vector<int32_t>{1, 1, 1, 1};
    input.input_params.attention.device.block_tables =
        (torch::arange(4, ints) + round * 10).reshape({4, 1});
    auto expected =
        (grouped ? torch::tensor({0, 0, 2, 2}, ints) : torch::arange(4, ints)) +
        round * 10;
    auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(expected.reshape({4, 1}), actual.hidden_states));
  }
  EXPECT_EQ(model_->forward_cnt(), 4);
}

void MluGraphExecutorTest::
    check_padded_graph_returns_fresh_auxiliary_hidden_states() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<GroupedCausalLM>(tensor_options_);
  model_->return_aux_hidden_states(true);
  options_.enable_graph_aux_hidden_states(true);
  rebuild_impl();
  for (int32_t round = 0; round < 3; ++round) {
    auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/83 + round);
    input.input_params.embedding.linear_state_ids = {1, 2, 3};
    auto expected = base_impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    auto actual = impl_->run(
        input.token_ids, input.positions, kv_caches_, input.input_params);
    torch_mlu::synchronize();
    ASSERT_TRUE(actual.aux_hidden_states.defined());
    EXPECT_EQ(actual.hidden_states.size(0), 3);
    EXPECT_EQ(actual.aux_hidden_states.size(0), 3);
    EXPECT_TRUE(torch::equal(expected.hidden_states, actual.hidden_states));
    EXPECT_TRUE(
        torch::equal(expected.aux_hidden_states, actual.aux_hidden_states));
    EXPECT_EQ(model_->forward_cnt(), round + 3);
  }
}

void MluGraphExecutorTest::
    check_padded_graph_omits_disabled_auxiliary_hidden_states() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<GroupedCausalLM>(tensor_options_);
  model_->return_aux_hidden_states(true);
  options_.enable_graph_aux_hidden_states(false);
  rebuild_impl();
  auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/87);
  input.input_params.embedding.linear_state_ids = {1, 2, 3};
  const ModelOutput expected = base_impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);

  const ModelOutput first = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  const torch::Tensor first_hidden = first.hidden_states.clone();
  const int32_t calls_after_capture = model_->forward_cnt();
  const ModelOutput replay = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  torch_mlu::synchronize();

  EXPECT_EQ(first.hidden_states.size(0), 3);
  EXPECT_EQ(replay.hidden_states.size(0), 3);
  EXPECT_TRUE(torch::equal(first_hidden, expected.hidden_states));
  EXPECT_TRUE(torch::equal(replay.hidden_states, expected.hidden_states));
  EXPECT_FALSE(first.aux_hidden_states.defined());
  EXPECT_FALSE(replay.aux_hidden_states.defined());
  EXPECT_EQ(model_->forward_cnt(), calls_after_capture);
}

void MluGraphExecutorTest::
    check_padded_draft_keeps_whole_requests_across_stages() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<RequestSlotsModel>(tensor_options_);
  options_.is_draft_engine(true);
  rebuild_impl();
  const auto ints = tensor_options_.dtype(torch::kInt32);
  for (int32_t width : {2, 3, 4, 5}) {
    for (int32_t requests : {12, 11, 12}) {
      auto input = prepare_inputs(requests * width, /*seed=*/93);
      auto& params = input.input_params;
      params.attention.host.kpool_query_lens.assign(requests, width);
      params.embedding.linear_state_ids.resize(requests);
      std::iota(params.embedding.linear_state_ids.begin(),
                params.embedding.linear_state_ids.end(),
                requests);
      params.embedding.linear_state_indices =
          torch::tensor(params.embedding.linear_state_ids, ints);
      const auto result =
          impl_->run(input.token_ids, input.positions, kv_caches_, params);
      auto expected = torch::tensor(params.embedding.linear_state_ids, ints)
                          .unsqueeze(1)
                          .expand({requests, width})
                          .reshape({-1, 1});
      EXPECT_TRUE(torch::equal(result.hidden_states, expected));
      EXPECT_EQ(model_->last_tokens_size(), 12 * width);
    }
  }
}

void MluGraphExecutorTest::
    check_padded_request_limit_honors_no_padding_option() {
  ScopedConfigSnapshot config_snapshot;
  ExecutionConfig::get_instance().max_tokens_for_graph_mode(33);
  model_args_.index_kpool(4).index_kpool_compress(true);
  options_.is_draft_engine(true).max_seqs_per_batch(16);
  for (bool no_padding : {false, true}) {
    options_.enable_graph_mode_decode_no_padding(no_padding);
    model_ = std::make_unique<GroupedCausalLM>(tensor_options_);
    rebuild_impl();
    auto input = prepare_inputs(/*batch_size=*/33, /*seed=*/95);
    input.input_params.attention.host.kpool_query_lens.assign(/*count=*/11,
                                                              /*value=*/3);
    auto& state_ids = input.input_params.embedding.linear_state_ids;
    state_ids.resize(11);
    std::iota(state_ids.begin(), state_ids.end(), 1);
    for (int32_t round = 0; round < 3; ++round) {
      const auto expected = base_impl_->run(
          input.token_ids, input.positions, kv_caches_, input.input_params);
      const int32_t before = model_->forward_cnt();
      auto actual = impl_->run(
          input.token_ids, input.positions, kv_caches_, input.input_params);
      EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
      EXPECT_EQ(actual.hidden_states.size(0), 33);
      if (round > 0) {
        EXPECT_EQ(model_->forward_cnt(), before + (no_padding ? 0 : 1));
      }
    }
    EXPECT_EQ(model_->last_tokens_size(), 33);
  }
}

void MluGraphExecutorTest::check_request_padding_aligns_tokens_to_tp_size() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<RequestSlotsModel>(tensor_options_);
  options_.is_draft_engine(true).dp_size(2).world_size(12);
  rebuild_impl();
  auto input = prepare_inputs(/*batch_size=*/36, /*seed=*/94);
  auto& params = input.input_params;
  params.parallel.dp_global_token_nums = {36, 36};
  params.parallel.dp_is_decode = {1, 1};
  params.attention.host.kpool_query_lens.assign(/*count=*/9, /*value=*/4);
  params.embedding.linear_state_ids.resize(9);
  std::iota(params.embedding.linear_state_ids.begin(),
            params.embedding.linear_state_ids.end(),
            1);
  const auto ints = tensor_options_.dtype(torch::kInt32);
  auto expected = torch::tensor(params.embedding.linear_state_ids, ints)
                      .unsqueeze(1)
                      .expand({9, 4})
                      .reshape({36, 1});
  for (int32_t round = 0; round < 2; ++round) {
    auto actual =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected));
    EXPECT_EQ(model_->last_tokens_size(), 48);
  }
  EXPECT_EQ(model_->forward_cnt(), 2);
}

void MluGraphExecutorTest::check_padded_draft_separates_equal_token_counts() {
  model_args_.index_kpool(4).index_kpool_compress(true);
  model_ = std::make_unique<RequestSlotsModel>(tensor_options_);
  options_.is_draft_engine(true);
  rebuild_impl();
  const auto ints = tensor_options_.dtype(torch::kInt32);
  const std::vector<int32_t> widths = {4, 1, 4, 1};
  for (std::size_t step = 0; step < widths.size(); ++step) {
    const int32_t width = widths[step];
    auto input = prepare_inputs(/*batch_size=*/16, /*seed=*/94);
    const int32_t requests = 16 / width;
    auto& params = input.input_params;
    params.attention.host.kpool_query_lens.assign(requests, width);
    params.embedding.linear_state_ids.resize(requests);
    std::iota(params.embedding.linear_state_ids.begin(),
              params.embedding.linear_state_ids.end(),
              1);
    auto result =
        impl_->run(input.token_ids, input.positions, kv_caches_, params);
    auto expected = torch::tensor(params.embedding.linear_state_ids, ints)
                        .unsqueeze(1)
                        .expand({requests, width})
                        .reshape({-1, 1});
    EXPECT_TRUE(torch::equal(result.hidden_states, expected));
    EXPECT_EQ(model_->forward_cnt(), step < 2 ? (step + 1) * 2 : 4);
  }
}

void MluGraphExecutorTest::
    check_glm_mtp_draft_captures_both_modes_and_replays_new_rows() {
  model_args_.model_type("glm_moe_dsa_mtp").index_share_for_mtp_iteration(true);
  options_.is_draft_engine(true);
  model_ = std::make_unique<MtpSelectionModel>(tensor_options_);
  rebuild_impl();
  auto input = prepare_inputs(/*batch_size=*/3, /*seed=*/29);
  input.token_ids = torch::tensor({11, 22, 33}, input.token_ids.options());
  auto first = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  ASSERT_NE(first.mtp_topk_state, nullptr);
  EXPECT_EQ(first.mtp_topk_state->num_rows(), 3);
  auto first_native =
      std::dynamic_pointer_cast<const mlu::model::MluMtpTopkState>(
          first.mtp_topk_state);
  ASSERT_NE(first_native, nullptr);
  const torch::Tensor first_selection =
      first_native->layer_states()[0]->block_tables().clone();
  EXPECT_TRUE(torch::equal(first_selection,
                           input.token_ids.unsqueeze(1).repeat({1, 2})));
  EXPECT_TRUE(
      torch::equal(first.hidden_states,
                   first_selection.to(torch::kFloat32) +
                       input.positions.to(torch::kFloat32).unsqueeze(1)));
  const torch::Tensor reorder =
      torch::tensor({2, 0, 1}, input.token_ids.options().dtype(torch::kLong));
  input.input_params.mtp_topk_state =
      first.mtp_topk_state->index_select_rows(reorder);
  input.positions.fill_(7);
  auto reuse = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_TRUE(torch::equal(
      reuse.hidden_states,
      first_selection.index_select(0, reorder).to(torch::kFloat32) + 7));
  // A reuse step hands the caller's selection back without copying it.
  EXPECT_EQ(reuse.mtp_topk_state.get(),
            input.input_params.mtp_topk_state.get());
  const int32_t expected_calls = 2;
  EXPECT_EQ(model_->forward_cnt(), expected_calls);

  // Refresh input state within the same bucket, keeping the old returned
  // selection alive across subsequent producer and consumer replays.
  input.input_params.mtp_topk_state.reset();
  input.token_ids.add_(100);
  auto next = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_TRUE(torch::equal(next.hidden_states,
                           first_selection.to(torch::kFloat32) + 107));
  input.input_params.mtp_topk_state = next.mtp_topk_state;
  input.positions.fill_(9);
  auto next_reuse = impl_->run(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_TRUE(torch::equal(next_reuse.hidden_states,
                           first_selection.to(torch::kFloat32) + 109));
  EXPECT_TRUE(torch::equal(first_native->layer_states()[0]->block_tables(),
                           first_selection));
  EXPECT_EQ(model_->forward_cnt(), expected_calls);
  kv_caches_.clear();
}

TEST_F(MluGraphExecutorTest, EmptySelectionClearsAllGraphBufferRows) {
  using mlu::model::MluMtpTopkState;
  MluMtpTopkState::LayerStates layers;
  layers.reserve(1);
  const auto ints = tensor_options_.dtype(torch::kInt32);
  layers.emplace_back(layer::DsaTopkState(torch::full({3, 2}, 17, ints),
                                          torch::full({3}, 2, ints)));
  const auto source = std::make_shared<MluMtpTopkState>(std::move(layers));
  const auto buffer = source->make_graph_buffer(/*rows=*/4);
  buffer->update(*source);
  const auto view =
      std::dynamic_pointer_cast<const MluMtpTopkState>(buffer->state());
  ASSERT_NE(view, nullptr);
  const void* address = view->layer_states()[0]->block_tables().data_ptr();
  const auto empty =
      source->index_select_rows(torch::empty({0}, ints.dtype(torch::kLong)));
  ASSERT_EQ(empty->num_rows(), 0);
  buffer->update(*empty);
  EXPECT_EQ(view->layer_states()[0]->block_tables().data_ptr(), address);
  EXPECT_TRUE(torch::equal(view->layer_states()[0]->block_tables(),
                           torch::full({4, 2}, -1, ints)));
  EXPECT_TRUE(torch::equal(view->layer_states()[0]->context_lens(),
                           torch::zeros({4}, ints)));
}

TEST_F(MluGraphExecutorTest,
       SharedSelectionBuffersClearPaddedRowsWithoutMovingAddresses) {
  using mlu::model::MluMtpTopkState;
  MluMtpTopkState::LayerStates layers;
  layers.reserve(2);
  layers.emplace_back(layer::DsaTopkState(
      torch::full({3, 2}, 17, tensor_options_.dtype(torch::kInt32)),
      torch::full({3}, 2, tensor_options_.dtype(torch::kInt32))));
  layers.emplace_back(std::nullopt);
  const auto source = std::make_shared<MluMtpTopkState>(std::move(layers));
  const auto buffer = source->make_graph_buffer(/*rows=*/4);
  buffer->update(*source);
  const auto view =
      std::dynamic_pointer_cast<const MluMtpTopkState>(buffer->state());
  ASSERT_NE(view, nullptr);
  const void* address = view->layer_states()[0]->block_tables().data_ptr();
  EXPECT_EQ(buffer->tensor_bytes(), 4 * (2 + 1) * sizeof(int32_t));
  auto small = std::dynamic_pointer_cast<const MluMtpTopkState>(
      source->index_select_rows(
          torch::tensor({2}, tensor_options_.dtype(torch::kLong))));
  buffer->update(*small);
  EXPECT_EQ(address, view->layer_states()[0]->block_tables().data_ptr());
  EXPECT_TRUE(torch::equal(
      view->layer_states()[0]->block_tables().slice(0, 1),
      torch::full({3, 2}, -1, tensor_options_.dtype(torch::kInt32))));
  EXPECT_TRUE(torch::equal(
      view->layer_states()[0]->context_lens(),
      torch::tensor({2, 0, 0, 0}, tensor_options_.dtype(torch::kInt32))));
  EXPECT_FALSE(view->layer_states()[1].has_value());
  EXPECT_TRUE(torch::equal(
      source->layer_states()[0]->block_tables(),
      torch::full({3, 2}, 17, tensor_options_.dtype(torch::kInt32))));
  EXPECT_EQ(buffer->tensor_bytes(), 4 * (2 + 1) * sizeof(int32_t));

  // A snapshot keeps the leading rows after the buffer is overwritten.
  const auto snapshot = std::dynamic_pointer_cast<const MluMtpTopkState>(
      buffer->snapshot(/*rows=*/1));
  ASSERT_NE(snapshot, nullptr);
  MluMtpTopkState::LayerStates next_layers;
  next_layers.reserve(2);
  next_layers.emplace_back(layer::DsaTopkState(
      torch::full({2, 2}, 5, tensor_options_.dtype(torch::kInt32)),
      torch::full({2}, 3, tensor_options_.dtype(torch::kInt32))));
  next_layers.emplace_back(std::nullopt);
  const MluMtpTopkState next_state(std::move(next_layers));
  buffer->update(next_state);
  EXPECT_EQ(snapshot->num_rows(), 1);
  EXPECT_TRUE(torch::equal(
      snapshot->layer_states()[0]->block_tables(),
      torch::full({1, 2}, 17, tensor_options_.dtype(torch::kInt32))));
  EXPECT_FALSE(snapshot->layer_states()[1].has_value());
}

namespace {
class PiecewiseHistoryModel final : public MockCausalLM {
 public:
  explicit PiecewiseHistoryModel(const torch::TensorOptions& options,
                                 int32_t num_layers = 1)
      : MockCausalLM(options), num_layers_(num_layers) {}

  ModelOutput forward(const torch::Tensor& /*tokens*/,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelInputParams& params) override {
    ++calls_;
    torch::Tensor hidden = params.embedding.input_embedding.to(torch::kFloat32);
    for (int32_t layer = 0; layer < num_layers_; ++layer) {
      torch::Tensor projected = hidden * 2;
      torch::Tensor selected = torch::empty_like(projected);
      auto selection =
          [this, projected, selected, layer](int64_t kv_max_seq_len) mutable {
            EXPECT_EQ(eager_calls_ % num_layers_, layer);
            ++eager_calls_;
            // The eager workspace changes shape across replays of the same
            // graph.
            auto workspace = torch::ones({kv_max_seq_len}, projected.options());
            selected.copy_(projected + workspace.sum());
          };
      if (params.graph.eager_context != nullptr) {
        params.graph.eager_context->run_eager(std::move(selection));
      } else {
        selection(params.meta.kv_max_seq_len);
      }
      hidden = selected * 3;
    }
    return ModelOutput(hidden);
  }

  int32_t calls() const { return calls_; }
  int32_t eager_calls() const { return eager_calls_; }

 private:
  int32_t calls_ = 0;
  int32_t eager_calls_ = 0;
  int32_t num_layers_;
};
}  // namespace

void MluGraphExecutorTest::
    check_piecewise_replay_refreshes_history_and_preserves_order() {
  MtpModelCapabilities capabilities;
  capabilities.graph_block_table_extra_columns = 0;
  capabilities.enable_piecewise_graph = true;
  capabilities.graph_requires_cache_slots = false;
  ModelRegistry::register_mtp_capabilities("test_piecewise_history",
                                           capabilities);
  model_args_.model_type("test_piecewise_history")
      .max_position_embeddings(8192);
  auto model = std::make_unique<PiecewiseHistoryModel>(tensor_options_);
  options_.enable_graph_mode_decode_no_padding(false);
  mlu::MluGraphExecutorImpl executor(
      model.get(), model_args_, tensor_options_.device(), options_);
  const std::vector<int32_t> histories = {16, 2047, 2049, 4097, 8192, 16};
  const std::vector<int32_t> batches = {3, 2, 4, 3, 2, 4};
  for (std::size_t i = 0; i < histories.size(); ++i) {
    auto input = prepare_inputs(batches[i], 300 + i);
    auto& params = input.input_params;
    params.meta.kv_max_seq_len = histories[i];
    // Slot input presence may vary; this model owns its cache addressing.
    if (i % 2 == 0) {
      params.attention.device.new_cache_slots = torch::Tensor();
    } else {
      params.attention.device.new_cache_slots =
          torch::empty({0}, input.token_ids.options());
    }
    auto expected = (params.embedding.input_embedding.to(torch::kFloat32) * 2 +
                     histories[i]) *
                    3;
    auto actual =
        executor.run(input.token_ids, input.positions, kv_caches_, params);
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected)) << i;
    // Eager callbacks run exactly once per request, including first capture.
    EXPECT_EQ(model->eager_calls(), i + 1);
  }
  EXPECT_EQ(model->calls(), 2);
}

void MluGraphExecutorTest::
    check_multilayer_piecewise_replay_preserves_dependencies() {
  constexpr int32_t kNumLayers = 2;
  PiecewiseHistoryModel model(tensor_options_, kNumLayers);
  auto input = prepare_inputs(/*batch_size=*/2, /*seed=*/317);
  mlu::GraphLayout layout;
  layout.num_reqs = 2;
  layout.padded_num_reqs = 2;
  layout.padded_num_tokens = 2;
  auto persistent = std::make_unique<mlu::GraphPersistentParam>(
      input.token_ids,
      input.positions,
      input.input_params,
      layout,
      input.input_params.attention.device.block_tables.size(1));
  mlu::MluGraph graph(std::move(persistent), /*piecewise=*/true);
  const auto pool = torch_mlu::graph_pool_handle();
  const auto capture_stream = torch_mlu::getStreamFromPool(
      /*isHighPriority=*/false, tensor_options_.device().index());
  const std::vector<int32_t> histories = {16, 63, 17};
  for (std::size_t step = 0; step < histories.size(); ++step) {
    input.input_params.meta.kv_max_seq_len = histories[step];
    input.input_params.embedding.input_embedding.fill_(step + 1);
    graph.update_input_buffer(
        &model, input.token_ids, input.positions, input.input_params, layout);
    const ModelOutput actual =
        step == 0
            ? graph.capture(&model, kv_caches_, pool, capture_stream, options_)
            : graph.replay();
    torch::Tensor expected =
        input.input_params.embedding.input_embedding.to(torch::kFloat32);
    for (int32_t layer = 0; layer < kNumLayers; ++layer) {
      expected = (expected * 2 + histories[step]) * 3;
    }
    EXPECT_TRUE(torch::equal(actual.hidden_states, expected)) << step;
    EXPECT_GT(graph.num_graphs(), 0);
    EXPECT_EQ(model.eager_calls(), (step + 1) * kNumLayers);
    EXPECT_EQ(model.calls(), 1);
  }
}

namespace {
constexpr int32_t kMaxIndexerRequests = 10;

// Run the real indexer through the executor so graph boundaries, live metadata,
// padded requests, and the first stateful capture are checked together.
class GlmPiecewiseIndexerModel final : public GroupedCausalLM {
 public:
  GlmPiecewiseIndexerModel(const ModelArgs& args,
                           const torch::TensorOptions& options)
      : GroupedCausalLM(options),
        indexer_(args,
                 QuantArgs(),
                 ParallelArgs(/*rank=*/0, /*world_size=*/1, nullptr),
                 nullptr,
                 options) {
    Device(options.device()).set_seed(/*seed=*/20261015);
    for (auto& parameter : indexer_->named_parameters()) {
      parameter.value().normal_(0.0, 0.1);
    }
    const int64_t pages = args.max_position_embeddings() / 16;
    index_cache_ = torch::randn(
        {kMaxIndexerRequests * pages + 1, 1, 4, args.index_head_dim()},
        options);
    tail_ = torch::zeros({kMaxIndexerRequests + 1, 2, 8, args.index_head_dim()},
                         options);
    steps_ = torch::zeros({1}, options.dtype(torch::kInt32));
  }

  void copy_from(const GlmPiecewiseIndexerModel& source) {
    const auto source_parameters = source.indexer_->named_parameters();
    for (auto& parameter : indexer_->named_parameters()) {
      parameter.value().copy_(source_parameters[parameter.key()]);
    }
    index_cache_.copy_(source.index_cache_);
    tail_.copy_(source.tail_);
    steps_.copy_(source.steps_);
  }

  ModelOutput forward(const torch::Tensor& /*tokens*/,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& /*caches*/,
                      const ModelInputParams& params) override {
    ++calls_;
    const auto metadata = params.attn_metadata
                              ? params.attn_metadata
                              : std::make_shared<layer::AttentionMetadata>(
                                    layer::AttentionMetadataBuilder::build(
                                        params, /*enable_mla=*/true));
    const auto& hidden = params.embedding.input_embedding;
    auto [slots, lengths] = indexer_->forward(
        hidden, hidden, positions, index_cache_, tail_, *metadata);
    // A second state mutation after selection exposes capture-time execution
    // or duplicate first-request replay even when a tail overwrite is
    // idempotent.
    steps_.add_(1);
    return ModelOutput(torch::cat(
        {slots.to(torch::kInt64), lengths.unsqueeze(1).to(torch::kInt64)}, 1));
  }

  const torch::Tensor& index_cache() const { return index_cache_; }
  const torch::Tensor& tail() const { return tail_; }
  const torch::Tensor& steps() const { return steps_; }
  int32_t calls() const { return calls_; }

 private:
  layer::Glm5NextKPoolIndexer indexer_;
  torch::Tensor index_cache_;
  torch::Tensor tail_;
  torch::Tensor steps_;
  int32_t calls_ = 0;
};
}  // namespace

TEST(MluSpecVerifyGraphTest,
     GlmPiecewiseIndexerCrosses32KAnd64KWithoutRecapture) {
  const torch::NoGradGuard no_grad;
  // The legacy fixed-workspace limit must no longer bound GLM graph replay.
  ScopedConfigSnapshot config_snapshot;
  ExecutionConfig::get_instance().max_tokens_for_graph_mode(64);
  const int64_t old_block_size = KVCacheConfig::get_instance().block_size();
  KVCacheConfig::get_instance().block_size(16);
  const torch::Device device("mlu:0");
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  const auto ints = options.dtype(torch::kInt32);
  constexpr int64_t kCapacity = 65552;
  constexpr int64_t kPages = kCapacity / 16;
  for (int32_t stage = 0; stage < 3; ++stage) {
    SCOPED_TRACE(stage);
    const bool verify = stage == 1;
    const bool draft = stage == 2;
    const int32_t width = verify ? 4 : 1;
    ModelArgs args;
    args.model_type(draft ? "glm5_next_mtp" : "glm5_next")
        .hidden_size(128)
        .q_lora_rank(128)
        .index_n_heads(32)
        .index_head_dim(128)
        .qk_rope_head_dim(0)
        .index_topk(2048)
        .index_kpool(4)
        .index_kpool_compress(true)
        .index_kpool_always_select_tail(true)
        .max_position_embeddings(kCapacity);
    GlmPiecewiseIndexerModel graph_model(args, options);
    GlmPiecewiseIndexerModel eager_model(args, options);
    eager_model.copy_from(graph_model);
    runtime::Options runtime_options;
    runtime_options.block_size(16)
        .num_speculative_tokens(width - 1)
        .enable_graph_mode_decode_no_padding(false)
        .enable_speculative_decode(verify || draft)
        .speculative_algorithm("MTP")
        .is_draft_engine(draft);
    mlu::MluGraphExecutorImpl executor(
        &graph_model, args, device, runtime_options);
    std::vector<KVCache> caches;
    caches.emplace_back(
        LinearAttentionKVCacheTensors{torch::Tensor(), graph_model.steps()});
    const std::vector<int32_t> histories{16, 32768, 32769, 65536, 65537, 16};
    for (std::size_t step = 0; step < histories.size(); ++step) {
      SCOPED_TRACE(step);
      const int32_t request_bucket = verify || draft ? kMaxIndexerRequests : 4;
      const int32_t requests = request_bucket - (step % 2 == 0 ? 1 : 0);
      const int32_t history = histories[step];
      const int64_t columns = (history + 15) / 16;
      ModelInputParams params;
      params.meta.batch_forward_type =
          verify ? BatchForwardType::CHUNKED_PREFILL : BatchForwardType::DECODE;
      params.is_spec_verify = verify;
      params.meta.num_sequences = requests;
      params.meta.q_max_seq_len = width;
      params.meta.kv_max_seq_len = history;
      params.attention.host.q_seq_lens.resize(requests + 1);
      params.attention.host.kv_seq_lens.resize(requests + 1);
      for (int32_t row = 0; row <= requests; ++row) {
        params.attention.host.q_seq_lens[row] = row * width;
        params.attention.host.kv_seq_lens[row] = row * history;
      }
      params.attention.device.q_seq_lens =
          torch::tensor(params.attention.host.q_seq_lens, ints);
      params.attention.device.kv_seq_lens =
          torch::tensor(params.attention.host.kv_seq_lens, ints);
      auto table = torch::arange(columns, ints).repeat({requests, 1}) +
                   torch::arange(requests, ints).unsqueeze(1) * kPages + 1;
      params.attention.device.block_tables =
          step >= 3 ? table.flip({1}) : table;
      params.attention.device.new_cache_slots =
          torch::ones({requests * width}, ints);
      params.embedding.linear_state_ids.resize(requests);
      std::iota(params.embedding.linear_state_ids.begin(),
                params.embedding.linear_state_ids.end(),
                1);
      params.embedding.linear_state_indices =
          torch::tensor(params.embedding.linear_state_ids, ints);
      params.embedding.input_embedding =
          torch::randn({requests * width, 128}, options);
      params.linear_state_validity_mask.assign(requests, 1);
      if (verify) {
        params.num_accepted_tokens = torch::ones({requests}, ints);
      }
      auto tokens = torch::zeros({requests * width}, ints);
      auto positions =
          (torch::arange(width, ints) + history - width).repeat({requests});
      const auto expected =
          eager_model.forward(tokens, positions, caches, params);
      const auto actual = executor.run(tokens, positions, caches, params);
      EXPECT_TRUE(torch::equal(actual.hidden_states, expected.hidden_states));
      EXPECT_TRUE(torch::equal(graph_model.tail(), eager_model.tail()));
      EXPECT_TRUE(torch::allclose(graph_model.index_cache(),
                                  eager_model.index_cache(),
                                  0.015625,
                                  0.015625));
      EXPECT_TRUE(torch::equal(graph_model.steps(), eager_model.steps()));
      EXPECT_EQ(graph_model.tail()[0].count_nonzero().item<int64_t>(), 0);
    }
    // One request bucket: warmup advances state once, capture records once,
    // and every later request replays across changing history lengths.
    EXPECT_EQ(graph_model.calls(), 2);
  }
  KVCacheConfig::get_instance().block_size(old_block_size);
}

TEST_F(MluGraphExecutorTest, AdmissionLimitWarmupReplaysSequenceBucket) {
  ServiceConfig& service = ServiceConfig::get_instance();
  const int32_t previous_limit = service.max_concurrent_requests();
  const ScopeGuard restore([&service, previous_limit] {
    service.max_concurrent_requests(previous_limit);
  });
  service.max_concurrent_requests(13);
  options_.max_seqs_per_batch(64);
  rebuild_impl();

  auto input = prepare_inputs(/*batch_size=*/13, /*seed=*/29);
  input.input_params.meta.is_graph_warmup = true;
  impl_->run(input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_EQ(model_->last_tokens_size(), 16);
  const int32_t calls_after_capture = model_->forward_cnt();
  input.input_params.meta.is_graph_warmup = false;
  impl_->run(input.token_ids, input.positions, kv_caches_, input.input_params);
  EXPECT_EQ(model_->forward_cnt(), calls_after_capture);
}

TEST_F(MluGraphExecutorTest, CaptureAndReplay) {
  {
    SCOPED_TRACE("DifferentBatchSizes");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_different_batch_sizes());
  }
  {
    SCOPED_TRACE("MluGraphExecutorVsBaseExecutorImplMultipleRuns");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_mlu_graph_executor_vs_base_executor_impl_multiple_runs());
  }
  {
    SCOPED_TRACE("PrefillThenDecodeCapturesAndReplays");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_prefill_then_decode_captures_and_replays());
  }
}

TEST_F(MluGraphExecutorTest, LayoutsAndPersistentInputs) {
  {
    SCOPED_TRACE("GlmMetadataReplaysPageRemapsAndPaddedBuckets");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_glm_metadata_replays_page_remaps_and_padded_buckets());
  }
  {
    SCOPED_TRACE("ReusesGraphAcrossSourceStridesAndRows");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_reuses_graph_across_source_strides_and_rows());
  }
  {
    SCOPED_TRACE("SeparatesBlockTableLayoutsAndRefreshesMasks");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_separates_block_table_layouts_and_refreshes_masks());
  }
  {
    SCOPED_TRACE("ReplaysShrunkRowsAndClearsTableTails");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_replays_shrunk_rows_and_clears_table_tails());
  }
  {
    SCOPED_TRACE("KvSplitDecodeReplaysAcrossLogicalBlocks");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_kv_split_decode_replays_across_logical_blocks());
  }
}

TEST_F(MluGraphExecutorTest, FallbackAndCacheRecovery) {
  {
    SCOPED_TRACE("UnsupportedVerifyUsesEagerAndDecodeCaptures");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_unsupported_verify_uses_eager_and_decode_captures());
  }
}

TEST_F(MluGraphExecutorTest, TargetAndDraftModes) {
  {
    SCOPED_TRACE("OrdinaryTargetOnlyReplaysDecodeAtSameShape");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_ordinary_target_only_replays_decode_at_same_shape());
  }
  {
    SCOPED_TRACE("MtpTargetOnlyReplaysVerifyPrefillAtSameShape");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_mtp_target_only_replays_verify_prefill_at_same_shape());
  }
  {
    SCOPED_TRACE("MtpDraftOnlyReplaysDecodeAtSameShape");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_mtp_draft_only_replays_decode_at_same_shape());
  }
  {
    SCOPED_TRACE("GlmMtpDraftCapturesBothModesAndReplaysNewRows");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_glm_mtp_draft_captures_both_modes_and_replays_new_rows());
  }
}

TEST_F(MluGraphExecutorTest, EmbeddingsAndPositions) {
  {
    SCOPED_TRACE("TargetGraphCachesBothEmbeddingShapes");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_target_graph_caches_both_embedding_shapes());
  }
  {
    SCOPED_TRACE("QwenMtpGraphKeepsTokenAndHiddenInputsSeparate");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_qwen_mtp_graph_keeps_token_and_hidden_inputs_separate());
  }
  {
    SCOPED_TRACE("DualEmbeddingsAndMropeSurviveBucketRevisit");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_dual_embeddings_and_mrope_survive_bucket_revisit());
  }
  {
    SCOPED_TRACE("ExternalEmbeddingCanCaptureAfterTokenInput");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_external_embedding_can_capture_after_token_input());
  }
  {
    SCOPED_TRACE("FixedInputFormatsCaptureOncePerDeployment");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_fixed_input_formats_capture_once_per_deployment());
  }
  {
    SCOPED_TRACE("QwenMropeGraphRefreshesAllAxes");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_qwen_mrope_graph_refreshes_all_axes());
  }
}

TEST_F(MluGraphExecutorTest, WholeRequestPadding) {
  {
    SCOPED_TRACE("QwenVerifyPadsWholeRequestsAndReplays");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_qwen_verify_pads_whole_requests_and_replays());
  }
  {
    SCOPED_TRACE("QwenDraftReusesRequestBucketAcrossRowCounts");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_qwen_draft_reuses_request_bucket_across_row_counts());
  }
  {
    SCOPED_TRACE("PaddedDraftKeepsWholeRequestsAcrossStages");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_draft_keeps_whole_requests_across_stages());
  }
  {
    SCOPED_TRACE("PaddedRequestLimitHonorsNoPaddingOption");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_request_limit_honors_no_padding_option());
  }
  {
    SCOPED_TRACE("RequestPaddingAlignsTokensToTpSize");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_request_padding_aligns_tokens_to_tp_size());
  }
  {
    SCOPED_TRACE("PaddedDraftSeparatesEqualTokenCounts");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(check_padded_draft_separates_equal_token_counts());
  }
}

TEST_F(MluGraphExecutorTest, PaddedStateAndCapacity) {
  {
    SCOPED_TRACE("DpDecodePadsEqualAndUnevenCountsToTpGraphSize");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_dp_decode_pads_equal_and_uneven_counts_to_tp_graph_size());
  }
  {
    SCOPED_TRACE("PaddedDraftGraphReplaysFreshEmbeddings");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_draft_graph_replays_fresh_embeddings());
  }
  {
    SCOPED_TRACE("PaddedDecodeGraphReusesShapeAcrossRequestChanges");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_decode_graph_reuses_shape_across_request_changes());
  }
  {
    SCOPED_TRACE("PaddedGraphKeepsRequestGroupsAndRefreshesBlocks");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_graph_keeps_request_groups_and_refreshes_blocks());
  }
  {
    SCOPED_TRACE("PaddedGraphReturnsFreshAuxiliaryHiddenStates");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_graph_returns_fresh_auxiliary_hidden_states());
  }
  {
    SCOPED_TRACE("PaddedGraphOmitsDisabledAuxiliaryHiddenStates");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_padded_graph_omits_disabled_auxiliary_hidden_states());
  }
}

TEST_F(MluGraphExecutorTest, HistoryAndPiecewiseReplay) {
  {
    SCOPED_TRACE("QwenHistoryWithinContextReusesOneGraph");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_qwen_history_within_context_reuses_one_graph());
  }
  {
    SCOPED_TRACE("DecodeAttentionReplaysGrowingHistoryAndPageRemaps");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_decode_attention_replays_growing_history_and_page_remaps());
  }
  {
    SCOPED_TRACE("PiecewiseReplayRefreshesHistoryAndPreservesOrder");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_piecewise_replay_refreshes_history_and_preserves_order());
  }
  {
    SCOPED_TRACE("MultilayerPiecewiseReplayPreservesDependencies");
    reset_scenario();
    ASSERT_NO_FATAL_FAILURE(
        check_multilayer_piecewise_replay_preserves_dependencies());
  }
}

}  // namespace xllm
