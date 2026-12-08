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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/model/causal_vlm.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/layers/common/dp_utils.h"
#include "core/runtime/executor.h"
#include "core/runtime/mlu_graph_executor_impl.h"
#include "core/runtime/options.h"
#include "models/llm/mlu/mtp_topk_state.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "scheduler/profile/decode_graph_warmup_plan.h"
#include "util/net.h"

namespace xllm::mlu {
namespace {

constexpr int32_t kWorldSize = 2;
constexpr int32_t kHiddenSize = 16;
constexpr int32_t kSkip = 77;
constexpr std::chrono::seconds kChildTimeout{120};

enum class Scenario : int8_t {
  ALL_SUPPORTED,
  ONE_REJECTED,
  PLAN_MISMATCH,
  CONTEXT_DIFFERENCE,
  EMBEDDING_MISMATCH,
  PARTIAL_HIT,
  MTP_MODE_MISMATCH,
  MTP_SCHEMA_MISMATCH,
  MTP_FIELD_BOUNDARY_MISMATCH,
  MTP_PARTIAL_HIT,
  CONFIGURED_DECODE_BUCKETS,
  PARTIAL_DECODE_WARMUP,
  DSPARK_REQUEST_BUCKETS,
  VLM_ALL_SUPPORTED,
  VLM_ONE_REJECTED,
  VLM_PARTIAL_HIT,
};

enum class ChildOutcome : int8_t { PASSED, SKIPPED, FAILED };

class CountingModel final : public CausalVLM {
 public:
  explicit CountingModel(const torch::TensorOptions& options,
                         bool share_topk = false,
                         const ParallelArgs* expert_parallel = nullptr)
      : options_(options),
        share_topk_(share_topk),
        expert_parallel_(expert_parallel) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& /*positions*/,
                      std::vector<KVCache>& /*kv_caches*/,
                      const ModelInputParams& params) override {
    ++forward_count_;
    last_graph_rows_ = params.enable_graph ? tokens.size(0) : 0;
    torch::Tensor input =
        params.embedding.input_embedding.defined()
            ? params.embedding.input_embedding
            : torch::zeros({params.meta.num_sequences, kHiddenSize}, options_);
    if (expert_parallel_ != nullptr) {
      // Route each row to one expert rank, combine the contributions and
      // return the local slice using the same gather layout as native MoE.
      auto gathered = layer::gather_dp_tokens(input, params, *expert_parallel_);
      auto owner = gathered.select(/*dim=*/1, /*index=*/0)
                       .to(torch::kInt32)
                       .remainder(expert_parallel_->ep_size());
      auto contribution =
          gathered * owner.eq(expert_parallel_->rank()).unsqueeze(1);
      expert_parallel_->moe_ep_group_->allreduce(contribution);
      input =
          layer::get_dp_local_slice(contribution, params, *expert_parallel_);
    }
    if (!share_topk_) {
      return ModelOutput(input + 1);
    }
    auto state = std::dynamic_pointer_cast<const model::MluMtpTopkState>(
        params.mtp_topk_state);
    if (state == nullptr) {
      model::MluMtpTopkState::LayerStates layers;
      layers.reserve(1);
      layers.emplace_back(layer::DsaTopkState(
          tokens.to(torch::kInt32).unsqueeze(1).repeat({1, 2}),
          torch::ones_like(tokens, tokens.options().dtype(torch::kInt32))));
      state = std::make_shared<model::MluMtpTopkState>(std::move(layers));
    }
    ModelOutput output(input + state->layer_states()[0]
                                   ->block_tables()
                                   .select(1, 0)
                                   .to(input.scalar_type())
                                   .unsqueeze(1));
    output.mtp_topk_state = std::move(state);
    return output;
  }

  MMDict encode(const ModelInputParams& /*params*/) override { return {}; }

  torch::Tensor get_input_embeddings(
      const torch::Tensor& input_ids,
      const ModelInputParams& /*params*/) override {
    return torch::zeros({input_ids.size(0), kHiddenSize}, options_);
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& /*selected_idxes*/) override {
    return hidden_states;
  }

  void load_model(std::unique_ptr<ModelLoader> /*loader*/) override {}
  torch::Device device() const override { return options_.device(); }
  void prepare_expert_weight(
      int32_t /*layer_id*/,
      const std::vector<int32_t>& /*expert_ids*/) override {}
  void update_expert_weight(int32_t /*layer_id*/) override {}
  const torch::TensorOptions& options() const override { return options_; }
  int32_t forward_count() const { return forward_count_; }
  int64_t last_graph_rows() const { return last_graph_rows_; }

 private:
  torch::TensorOptions options_;
  int32_t forward_count_ = 0;
  int64_t last_graph_rows_ = 0;
  bool share_topk_ = false;
  const ParallelArgs* expert_parallel_;
};

struct StepInput {
  torch::Tensor tokens;
  torch::Tensor positions;
  ModelInputParams params;
  std::vector<KVCache> kv_caches;
};

StepInput make_input(int32_t rank,
                     const torch::Device& device,
                     int32_t batch_size) {
  const auto ints = torch::TensorOptions().dtype(torch::kInt32).device(device);
  const auto hidden =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  std::vector<int32_t> offsets(batch_size + 1);
  std::iota(offsets.begin(), offsets.end(), 0);

  StepInput input;
  input.tokens = torch::ones({batch_size}, ints);
  input.positions = torch::ones({batch_size}, ints);
  input.params.meta.batch_forward_type = BatchForwardType::DECODE;
  input.params.meta.num_sequences = batch_size;
  input.params.meta.q_max_seq_len = 1;
  input.params.meta.kv_max_seq_len = 1;
  input.params.parallel.dp_global_token_nums = {batch_size, batch_size};
  input.params.parallel.dp_is_decode = {1, 1};
  input.params.attention.host.q_seq_lens = offsets;
  input.params.attention.host.kv_seq_lens = offsets;
  input.params.attention.device.q_seq_lens = torch::tensor(offsets, ints);
  input.params.attention.device.kv_seq_lens = torch::tensor(offsets, ints);
  input.params.attention.device.new_cache_slots =
      torch::arange(batch_size, ints);
  input.params.attention.device.block_tables =
      torch::zeros({batch_size, 513}, ints);
  input.params.embedding.input_embedding = torch::full(
      {batch_size, kHiddenSize}, static_cast<float>(rank + 1), hidden);
  input.kv_caches.resize(batch_size);
  return input;
}

void set_embedding(StepInput& input, int32_t rank, int32_t step) {
  input.params.embedding.input_embedding.fill_(
      static_cast<float>(rank + step + 1));
}

void run_step(MluGraphExecutorImpl& executor, StepInput& input) {
  const torch::Tensor output =
      executor.run(input.tokens, input.positions, input.kv_caches, input.params)
          .hidden_states.clone();
  const torch::Tensor expected =
      input.params.embedding.input_embedding.defined()
          ? input.params.embedding.input_embedding + 1
          : torch::ones(
                {input.tokens.size(0), kHiddenSize},
                input.params.attention.device.q_seq_lens.options().dtype(
                    torch::kBFloat16));
  CHECK(torch::equal(output.to(torch::kCPU), expected.to(torch::kCPU)))
      << "Graph/eager output differs from the current rank input";
}

void run_vlm_step(Executor& executor, StepInput& input) {
  const torch::Tensor output =
      executor
          .forward(input.tokens, input.positions, input.kv_caches, input.params)
          .hidden_states.clone();
  const torch::Tensor expected = input.params.embedding.input_embedding + 1;
  CHECK(torch::equal(output.to(torch::kCPU), expected.to(torch::kCPU)))
      << "VLM graph/eager output differs from the current rank input";
}

void prove_local_vlm_graph(Executor& executor,
                           CountingModel& model,
                           StepInput& input,
                           int32_t rank) {
  run_vlm_step(executor, input);
  CHECK_EQ(model.forward_count(), 1);
  set_embedding(input, rank, /*step=*/1);
  run_vlm_step(executor, input);
  CHECK_EQ(model.forward_count(), 1)
      << "Updated VLM output without a second forward proves local replay";
}

void prove_local_graph(MluGraphExecutorImpl& executor,
                       CountingModel& model,
                       StepInput& input,
                       int32_t rank) {
  run_step(executor, input);
  CHECK_EQ(model.forward_count(), 1);
  set_embedding(input, rank, /*step=*/1);
  run_step(executor, input);
  CHECK_EQ(model.forward_count(), 1)
      << "Updated output without a second model forward proves local replay";
}

void verify_group(ProcessGroup& group,
                  int32_t rank,
                  const torch::Device& device) {
  const auto ints = torch::TensorOptions().dtype(torch::kInt64).device(device);
  const torch::Tensor local = torch::full({1}, rank, ints);
  const torch::Tensor gathered = group.allgather_base_sync(local)
                                     .to(torch::kCPU)
                                     .reshape({group.world_size()});
  CHECK(torch::equal(gathered,
                     torch::arange(group.world_size(), gathered.options())));
}

void set_topk_input(StepInput& input,
                    int32_t rank,
                    int32_t step,
                    bool reuse,
                    const std::vector<int64_t>& schema) {
  set_embedding(input, rank, step);
  input.tokens.fill_(rank + step + 10);
  input.params.mtp_topk_state.reset();
  if (!reuse) {
    return;
  }
  model::MluMtpTopkState::LayerStates layers;
  layers.reserve(schema.size());
  for (int64_t columns : schema) {
    layers.emplace_back(
        layer::DsaTopkState(torch::full({input.tokens.size(0), columns},
                                        rank + step + 20,
                                        input.tokens.options()),
                            torch::ones_like(input.tokens)));
  }
  input.params.mtp_topk_state =
      std::make_shared<model::MluMtpTopkState>(std::move(layers));
}

void run_topk_step(MluGraphExecutorImpl& executor, StepInput& input) {
  const auto source = std::dynamic_pointer_cast<const model::MluMtpTopkState>(
      input.params.mtp_topk_state);
  const torch::Tensor selection =
      source == nullptr ? input.tokens.unsqueeze(1).repeat({1, 2})
                        : source->layer_states()[0]->block_tables();
  const ModelOutput output = executor.run(
      input.tokens, input.positions, input.kv_caches, input.params);
  const torch::Tensor expected =
      input.params.embedding.input_embedding +
      selection.select(1, 0).to(torch::kBFloat16).unsqueeze(1);
  CHECK(torch::equal(output.hidden_states.to(torch::kCPU),
                     expected.to(torch::kCPU)))
      << "MTP graph/eager must consume this rank's current selection";
  const auto result = std::dynamic_pointer_cast<const model::MluMtpTopkState>(
      output.mtp_topk_state);
  CHECK(result != nullptr);
  CHECK(torch::equal(result->layer_states()[0]->block_tables().to(torch::kCPU),
                     selection.to(torch::kCPU)))
      << "MTP graph/eager must return this rank's current selection";
}

void run_topk_scenario(Scenario scenario,
                       int32_t rank,
                       const torch::Device& device,
                       ProcessGroup& group) {
  const auto hidden =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  CountingModel model(hidden, /*share_topk=*/true);
  MtpModelCapabilities capabilities;
  capabilities.supports_grouped_mtp_graph = true;
  capabilities.supports_native_index_share_for_iteration = true;
  ModelRegistry::register_mtp_capabilities("test_dp_shared_selection",
                                           capabilities);
  ModelArgs args;
  args.model_type("test_dp_shared_selection")
      .dtype("bfloat16")
      .hidden_size(kHiddenSize)
      .max_position_embeddings(8192);
  runtime::Options options;
  options.block_size(16)
      .dp_size(kWorldSize)
      .world_size(kWorldSize)
      .is_draft_engine(true);
  MluGraphExecutorImpl executor(&model, args, device, options);
  StepInput input = make_input(rank, device, /*batch_size=*/3);
  const bool reuse = scenario != Scenario::MTP_MODE_MISMATCH || rank != 0;
  std::vector<int64_t> schema{
      scenario == Scenario::MTP_SCHEMA_MISMATCH && rank == 1 ? 4 : 2};
  if (scenario == Scenario::MTP_FIELD_BOUNDARY_MISMATCH) {
    // Flattened payload values match across ranks, but their field boundaries
    // describe distinct multi-table and selection layouts.
    schema = rank == 0 ? std::vector<int64_t>{3, 4} : std::vector<int64_t>{4};
    input.params.host_block_tables.set(
        BlockType::SWA, torch::zeros({3, 2}, input.tokens.options()));
    if (rank == 1) {
      input.params.host_block_tables.set(
          BlockType::KV, torch::zeros({3, 3}, input.tokens.options()));
    }
  }
  const bool partial_hit = scenario == Scenario::MTP_PARTIAL_HIT;
  // Prove each mismatching layout works locally. For partial hits only rank 0
  // owns a graph before attaching the real two-rank agreement group.
  if (!partial_hit || rank == 0) {
    set_topk_input(input, rank, /*step=*/0, reuse, schema);
    run_topk_step(executor, input);
    set_topk_input(input, rank, /*step=*/1, reuse, schema);
    run_topk_step(executor, input);
    CHECK_EQ(model.forward_count(), 1) << "Local MTP replay must work first";
  }
  executor.set_dp_process_group(&group);
  for (int32_t step = 2; step <= 3; ++step) {
    set_topk_input(input, rank, step, reuse, schema);
    run_topk_step(executor, input);
    const int32_t expected_calls = partial_hit ? (rank == 0 ? 2 : 1) : step;
    CHECK_EQ(model.forward_count(), expected_calls)
        << "Mismatched ranks must stay eager; partial hits must capture "
           "together then replay";
  }
}

void run_decode_request_buckets(Scenario scenario,
                                int32_t rank,
                                const torch::Device& device,
                                ProcessGroup& group) {
  const int32_t size = group.world_size();
  auto& config = ExecutionConfig::get_instance();
  const bool partial = scenario == Scenario::PARTIAL_DECODE_WARMUP;
  config.enable_graph(true).graph_capture_sizes(
      partial ? std::vector<int32_t>{} : std::vector<int32_t>{10, 12, 24, 32});
  runtime::Options options;
  options.block_size(16)
      .max_seqs_per_batch(256)
      .dp_size(size)
      .ep_size(size)
      .world_size(size)
      .enable_graph(true);
  ParallelArgs parallel(rank, size, &group, &group, size);
  parallel.ep_size(size);
  parallel.moe_ep_group_ = &group;
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .dtype("bfloat16")
      .hidden_size(kHiddenSize)
      .max_position_embeddings(8192);
  const auto hidden =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);

  for (bool skip_warmup : {false, true}) {
    config.disable_graph_warmup(skip_warmup);
    CountingModel model(hidden, /*share_topk=*/false, &parallel);
    MluGraphExecutorImpl executor(&model, args, device, options);
    executor.set_dp_process_group(&group);
    if (!skip_warmup) {
      const auto plan = build_decode_graph_warmup_plan(
          build_decode_graph_warmup_config(options),
          /*configured_max_global_batch_size=*/200,
          size,
          /*allocatable_sequences=*/partial ? 70 : 200);
      const std::vector<int32_t> expected =
          partial ? std::vector<int32_t>{8, 16, 32, 64, 70}
                  : std::vector<int32_t>{80, 96, 192};
      CHECK(plan.batch_sizes == expected);
      for (auto iter = plan.batch_sizes.rbegin();
           iter != plan.batch_sizes.rend();
           ++iter) {
        // ProfileManager distributes synthetic requests round-robin.
        std::vector<int32_t> counts(size, *iter / size);
        std::fill_n(counts.begin(), *iter % size, counts.front() + 1);
        StepInput input = make_input(rank, device, counts[rank]);
        input.params.meta.is_graph_warmup = true;
        input.params.parallel.dp_global_token_nums = counts;
        input.params.parallel.dp_is_decode.assign(size, /*value=*/1);
        run_step(executor, input);
        CHECK_EQ(model.last_graph_rows(),
                 *iter % size == 0 ? counts.front() : 12);
      }
    }
    std::vector<int32_t> requests = {3, 4, 5, 5, 6, 6, 7, 9};
    StepInput live = make_input(rank, device, requests[rank]);
    live.params.parallel.dp_global_token_nums = requests;
    live.params.parallel.dp_is_decode.assign(size, /*value=*/1);
    const int32_t warmup_captures = partial ? 5 : 3;
    const int32_t expected_captures = skip_warmup ? 1 : warmup_captures;
    run_step(executor, live);
    CHECK_EQ(model.forward_count(), expected_captures);
    if (skip_warmup) {
      CHECK_EQ(model.last_graph_rows(), partial ? 12 : 10);
    }
    set_embedding(live, rank, /*step=*/1);
    run_step(executor, live);
    CHECK_EQ(model.forward_count(), expected_captures);
    if (partial) {
      continue;
    }
    // Above the configured request buckets, the existing token policy
    // still captures a 48-row graph and reuses it on the next decode step.
    requests.back() = 33;
    StepInput larger = make_input(rank, device, requests[rank]);
    larger.params.parallel.dp_global_token_nums = requests;
    larger.params.parallel.dp_is_decode.assign(size, /*value=*/1);
    run_step(executor, larger);
    CHECK_EQ(model.last_graph_rows(), 48);
    set_embedding(larger, rank, /*step=*/1);
    run_step(executor, larger);
    CHECK_EQ(model.forward_count(), skip_warmup ? 2 : 4);
  }
}

void run_dspark_request_buckets(int32_t rank,
                                const torch::Device& device,
                                ProcessGroup& group) {
  const int32_t size = group.world_size();
  auto& config = ExecutionConfig::get_instance();
  config.enable_graph(true);
  MtpModelCapabilities capabilities;
  capabilities.supports_grouped_mtp_graph = true;
  ModelRegistry::register_mtp_capabilities("test_dspark_buckets", capabilities);
  ModelArgs args;
  args.model_type("test_dspark_buckets")
      .dtype("bfloat16")
      .hidden_size(kHiddenSize)
      .max_position_embeddings(8192);
  runtime::Options options;
  options.block_size(16)
      .dp_size(size)
      .ep_size(size)
      .world_size(size)
      .enable_graph(true)
      .enable_speculative_decode(true)
      .speculative_algorithm("DSpark")
      .num_speculative_tokens(5)
      .max_seqs_per_batch(200);
  ParallelArgs parallel(rank, size, &group, &group, size);
  parallel.ep_size(size);
  parallel.moe_ep_group_ = &group;
  for (bool draft : {true, false}) {
    options.is_draft_engine(draft);
    const int32_t width = draft ? 5 : 6;
    CountingModel model(
        torch::TensorOptions().dtype(torch::kBFloat16).device(device),
        /*share_topk=*/false,
        &parallel);
    const auto step = [rank, &device, size, width, draft](
                          MluGraphExecutorImpl& executor,
                          int32_t requests,
                          bool warmup) {
      const int32_t rows = requests * width;
      StepInput input = make_input(rank, device, rows);
      input.params.parallel.dp_global_token_nums.assign(size, rows);
      input.params.parallel.dp_is_decode.assign(size, /*value=*/1);
      input.params.meta.is_graph_warmup = warmup;
      if (draft) {
        input.params.meta.num_sequences = requests;
        input.params.meta.q_max_seq_len = width;
        auto& attention = input.params.attention;
        auto& offsets = attention.host.q_seq_lens;
        offsets.resize(requests + 1);
        for (int32_t i = 0; i <= requests; ++i) {
          offsets[i] = i * width;
        }
        attention.host.kv_seq_lens = offsets;
        attention.device.q_seq_lens =
            torch::tensor(offsets, input.tokens.options());
        attention.device.kv_seq_lens = attention.device.q_seq_lens.clone();
        attention.device.block_tables = attention.device.block_tables.narrow(
            /*dim=*/0, /*start=*/0, requests);
      } else {
        // Flat verify carries one attention row per token.
        input.params.meta.num_speculative_tokens = width - 1;
      }
      if (!warmup) {
        set_embedding(input, rank, /*step=*/1);
      }
      run_step(executor, input);
    };
    config.graph_capture_sizes({});
    MluGraphExecutorImpl executor(&model, args, device, options);
    executor.set_dp_process_group(&group);
    const auto plan = build_decode_graph_warmup_plan(
        build_decode_graph_warmup_config(options),
        options.max_seqs_per_batch(),
        size);
    CHECK_EQ(plan.batch_sizes.size(), 17);
    CHECK_EQ(plan.batch_sizes.back(), 25 * size);
    for (auto bucket = plan.batch_sizes.rbegin();
         bucket != plan.batch_sizes.rend();
         ++bucket) {
      const int32_t requests = *bucket / size;
      step(executor, requests, /*warmup=*/true);
      CHECK_EQ(model.last_graph_rows(), requests * width);
    }
    const int32_t captures = model.forward_count();
    CHECK_EQ(captures, 17);
    step(executor, /*requests=*/11, /*warmup=*/false);
    CHECK_EQ(model.forward_count(), captures);
    step(executor, /*requests=*/26, /*warmup=*/false);
    CHECK_EQ(model.last_graph_rows(), 32 * width);
    CHECK_EQ(model.forward_count(), captures + 1);
    step(executor, /*requests=*/26, /*warmup=*/false);
    CHECK_EQ(model.forward_count(), captures + 1);

    config.graph_capture_sizes({11, 27});
    MluGraphExecutorImpl explicit_buckets(&model, args, device, options);
    explicit_buckets.set_dp_process_group(&group);
    for (int32_t requests : {11, 27}) {
      step(explicit_buckets, requests, /*warmup=*/false);
      CHECK_EQ(model.last_graph_rows(), requests * width);
      const int32_t count = model.forward_count();
      step(explicit_buckets, requests, /*warmup=*/false);
      CHECK_EQ(model.forward_count(), count);
    }
  }
}

int32_t run_device_scenario(Scenario scenario,
                            int32_t rank,
                            const torch::Device& device,
                            ProcessGroup& group) {
  if (scenario == Scenario::DSPARK_REQUEST_BUCKETS) {
    run_dspark_request_buckets(rank, device, group);
    return 0;
  }
  if (scenario == Scenario::CONFIGURED_DECODE_BUCKETS ||
      scenario == Scenario::PARTIAL_DECODE_WARMUP) {
    run_decode_request_buckets(scenario, rank, device, group);
    return 0;
  }
  if (scenario == Scenario::MTP_MODE_MISMATCH ||
      scenario == Scenario::MTP_SCHEMA_MISMATCH ||
      scenario == Scenario::MTP_FIELD_BOUNDARY_MISMATCH ||
      scenario == Scenario::MTP_PARTIAL_HIT) {
    run_topk_scenario(scenario, rank, device, group);
    return 0;
  }

  const auto hidden =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  CountingModel model(hidden);
  ModelArgs args;
  args.model_type("qwen3_5_text")
      .dtype("bfloat16")
      .hidden_size(kHiddenSize)
      .max_position_embeddings(
          scenario == Scenario::CONTEXT_DIFFERENCE ? 8192 + rank * 16 : 8192);
  runtime::Options options;
  options.block_size(16).dp_size(kWorldSize).world_size(kWorldSize);
  if (scenario == Scenario::VLM_ALL_SUPPORTED ||
      scenario == Scenario::VLM_ONE_REJECTED ||
      scenario == Scenario::VLM_PARTIAL_HIT) {
    ExecutionConfig::get_instance().enable_graph(true);
    options.backend("vlm").enable_graph(true);
    Executor executor(&model, args, device, options);
    StepInput input = make_input(rank, device, /*batch_size=*/3);
    if (scenario == Scenario::VLM_ONE_REJECTED) {
      if (rank == 1) {
        // Keep the VLM pure-decode path, but reject this rank in the graph
        // planner before the DP action is agreed.
        input.params.meta.q_max_seq_len = 0;
      } else {
        prove_local_vlm_graph(executor, model, input, rank);
      }
      executor.set_dp_process_group(&group);
      set_embedding(input, rank, /*step=*/2);
      run_vlm_step(executor, input);
      CHECK_EQ(model.forward_count(), rank == 0 ? 2 : 1)
          << "VLM ranks must run eager when one rank rejects graph";
      set_embedding(input, rank, /*step=*/3);
      run_vlm_step(executor, input);
      CHECK_EQ(model.forward_count(), rank == 0 ? 3 : 2)
          << "VLM ranks must keep agreeing on eager";
      return 0;
    }
    if (scenario == Scenario::VLM_PARTIAL_HIT && rank == 0) {
      prove_local_vlm_graph(executor, model, input, rank);
    }
    executor.set_dp_process_group(&group);
    set_embedding(input, rank, /*step=*/2);
    run_vlm_step(executor, input);
    CHECK_EQ(model.forward_count(),
             scenario == Scenario::VLM_PARTIAL_HIT && rank == 0 ? 2 : 1)
        << "VLM ranks must capture together";
    set_embedding(input, rank, /*step=*/3);
    run_vlm_step(executor, input);
    CHECK_EQ(model.forward_count(),
             scenario == Scenario::VLM_PARTIAL_HIT && rank == 0 ? 2 : 1)
        << "VLM ranks must replay together";
    return 0;
  }
  MluGraphExecutorImpl executor(&model, args, device, options);
  StepInput input = make_input(rank, device, /*batch_size=*/3);

  if (scenario == Scenario::ONE_REJECTED) {
    if (rank == 1) {
      input.params.meta.batch_forward_type = BatchForwardType::PREFILL;
    } else {
      prove_local_graph(executor, model, input, rank);
    }
    executor.set_dp_process_group(&group);
    set_embedding(input, rank, /*step=*/2);
    run_step(executor, input);
    CHECK_EQ(model.forward_count(), rank == 0 ? 2 : 1)
        << "Both ranks must take eager when one rank rejects graph";
    set_embedding(input, rank, /*step=*/3);
    run_step(executor, input);
    CHECK_EQ(model.forward_count(), rank == 0 ? 3 : 2)
        << "Repeated one-sided rejection must remain eager on both ranks";
    return 0;
  }

  if (scenario == Scenario::PLAN_MISMATCH) {
    if (rank == 1) {
      const auto ints =
          torch::TensorOptions().dtype(torch::kInt32).device(device);
      input.params.host_block_tables.set(BlockType::SWA,
                                         torch::zeros({3, 2}, ints));
    }
    // Both plans capture and replay locally before their different
    // multi-table layouts are compared through the real DP group.
    prove_local_graph(executor, model, input, rank);
    executor.set_dp_process_group(&group);
    set_embedding(input, rank, /*step=*/2);
    run_step(executor, input);
    CHECK_EQ(model.forward_count(), 2)
        << "Both ranks must take eager for incompatible graph packets";
    return 0;
  }

  if (scenario == Scenario::EMBEDDING_MISMATCH) {
    prove_local_graph(executor, model, input, rank);
    executor.set_dp_process_group(&group);
    if (rank == 1) {
      input.params.embedding.input_embedding = torch::Tensor();
    } else {
      set_embedding(input, rank, /*step=*/2);
    }
    run_step(executor, input);
    CHECK_EQ(model.forward_count(), 2)
        << "Both ranks must run eager for different embedding presence";
    return 0;
  }

  if (scenario == Scenario::PARTIAL_HIT && rank == 0) {
    prove_local_graph(executor, model, input, rank);
  }
  executor.set_dp_process_group(&group);
  set_embedding(input, rank, /*step=*/2);
  run_step(executor, input);
  CHECK_EQ(model.forward_count(),
           scenario == Scenario::PARTIAL_HIT && rank == 0 ? 2 : 1)
      << "All ranks must capture when any compatible rank misses";
  set_embedding(input, rank, /*step=*/3);
  run_step(executor, input);
  CHECK_EQ(model.forward_count(),
           scenario == Scenario::PARTIAL_HIT && rank == 0 ? 2 : 1)
      << "All ranks must replay after coordinated capture";
  return 0;
}

int32_t run_child(const std::vector<Scenario>& scenarios,
                  int32_t rank,
                  int32_t port,
                  int32_t world_size) {
  try {
    if (Platform::device_count() < world_size) {
      return kSkip;
    }
    Device xllm_device(rank);
    xllm_device.set_device();
    const torch::Device device = xllm_device.unwrap();
    auto group =
        create_process_group(rank,
                             world_size,
                             world_size,
                             port,
                             /*trans=*/false,
                             /*host=*/"127.0.0.1",
                             /*group_name=*/"mlu_graph_dp_collective_test",
                             device);
    CHECK(group);
    verify_group(*group, rank, device);
    for (Scenario scenario : scenarios) {
      LOG(INFO) << "DP graph scenario=" << static_cast<int32_t>(scenario)
                << " rank=" << rank;
      CHECK_EQ(run_device_scenario(scenario, rank, device, *group), 0);
      CHECK_EQ(xllm_device.synchronize_default_stream(), 0);
      verify_group(*group, rank, device);
    }
    return 0;
  } catch (const std::exception& error) {
    LOG(ERROR) << "DP graph collective rank " << rank
               << " failed: " << error.what();
    return 1;
  }
}

ChildOutcome wait_children(const std::vector<pid_t>& pids) {
  const int32_t world_size = static_cast<int32_t>(pids.size());
  std::vector<bool> finished(world_size);
  int32_t remaining = world_size;
  int32_t skipped = 0;
  bool failed = false;
  const auto deadline = std::chrono::steady_clock::now() + kChildTimeout;
  while (remaining > 0 && !failed &&
         std::chrono::steady_clock::now() < deadline) {
    for (int32_t rank = 0; rank < world_size; ++rank) {
      if (finished[rank]) {
        continue;
      }
      int status = 0;
      const pid_t result = ::waitpid(pids[rank], &status, WNOHANG);
      if (result == 0) {
        continue;
      }
      finished[rank] = true;
      --remaining;
      if (result > 0 && WIFEXITED(status) && WEXITSTATUS(status) == kSkip) {
        ++skipped;
      } else if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        failed = true;
        LOG(ERROR) << "DP graph collective rank " << rank
                   << " exited abnormally, status=" << status;
      }
    }
    if (remaining > 0 && !failed) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  for (int32_t rank = 0; rank < world_size; ++rank) {
    if (finished[rank]) {
      continue;
    }
    failed = true;
    LOG(ERROR) << "Stopping stalled DP graph collective rank " << rank;
    if (::kill(pids[rank], SIGKILL) != 0 && errno != ESRCH) {
      LOG(ERROR) << "Failed to kill rank " << rank << ": "
                 << std::strerror(errno);
    }
    int status = 0;
    ::waitpid(pids[rank], &status, 0);
  }
  if (failed || (skipped != 0 && skipped != world_size)) {
    return ChildOutcome::FAILED;
  }
  return skipped == world_size ? ChildOutcome::SKIPPED : ChildOutcome::PASSED;
}

void run_scenarios(const std::vector<Scenario>& scenarios,
                   int32_t world_size = kWorldSize) {
  const int32_t port = net::get_local_free_port();
  ASSERT_GT(port, 0);
  std::vector<pid_t> pids;
  pids.reserve(world_size);
  for (int32_t rank = 0; rank < world_size; ++rank) {
    const pid_t pid = ::fork();
    if (pid == 0) {
      _exit(run_child(scenarios, rank, port, world_size));
    }
    if (pid < 0) {
      for (const pid_t child : pids) {
        ::kill(child, SIGKILL);
        int status = 0;
        ::waitpid(child, &status, 0);
      }
      FAIL() << "Failed to fork DP graph collective rank " << rank;
      return;
    }
    pids.emplace_back(pid);
  }
  const ChildOutcome outcome = wait_children(pids);
  if (outcome == ChildOutcome::SKIPPED) {
    GTEST_SKIP() << "Requires " << world_size << " visible MLU devices";
  }
  EXPECT_EQ(outcome, ChildOutcome::PASSED);
}

TEST(MluGraphDpCollectiveTest, DecodeRanksAgreeOnCaptureReplayAndFallback) {
  run_scenarios({Scenario::ALL_SUPPORTED,
                 Scenario::ONE_REJECTED,
                 Scenario::PLAN_MISMATCH,
                 Scenario::CONTEXT_DIFFERENCE,
                 Scenario::EMBEDDING_MISMATCH,
                 Scenario::PARTIAL_HIT});
}

TEST(MluGraphDpCollectiveTest, MtpRanksAgreeOnSchemaAndCacheActions) {
  run_scenarios({Scenario::MTP_MODE_MISMATCH,
                 Scenario::MTP_SCHEMA_MISMATCH,
                 Scenario::MTP_FIELD_BOUNDARY_MISMATCH,
                 Scenario::MTP_PARTIAL_HIT});
}

TEST(MluGraphDpCollectiveTest, EightRanksReplayConfiguredDecodeRequestBuckets) {
  run_scenarios({Scenario::CONFIGURED_DECODE_BUCKETS}, /*world_size=*/8);
}

TEST(MluGraphDpCollectiveTest, EightRanksReplayPartialDecodeWarmup) {
  run_scenarios({Scenario::PARTIAL_DECODE_WARMUP}, /*world_size=*/8);
}

TEST(MluGraphDpCollectiveTest, EightRanksReplayDsparkRequestBuckets) {
  run_scenarios({Scenario::DSPARK_REQUEST_BUCKETS}, /*world_size=*/8);
}

TEST(MluGraphDpCollectiveTest, VlmRanksAgreeOnCaptureReplayAndFallback) {
  run_scenarios({Scenario::VLM_ALL_SUPPORTED,
                 Scenario::VLM_ONE_REJECTED,
                 Scenario::VLM_PARTIAL_HIT});
}

}  // namespace
}  // namespace xllm::mlu
