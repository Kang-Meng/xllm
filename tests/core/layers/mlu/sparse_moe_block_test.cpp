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

#include "layers/mlu/sparse_moe_block.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/config/eplb_config.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/mlu/fused_moe.h"
#include "layers/mlu/tests_utils.h"
#include "platform/model_stream_registry.h"
#include "platform/platform.h"

namespace xllm {
namespace layer {
namespace {

class RecordingProcessGroup final : public test::MockProcessGroup {
 public:
  RecordingProcessGroup(const torch::Device& device,
                        int64_t rank = 0,
                        int64_t world_size = 1)
      : test::MockProcessGroup(device, rank, world_size) {}

  void allreduce(torch::Tensor& input,
                 c10d::ReduceOp op = c10d::ReduceOp::SUM) override {
    ++allreduce_calls_;
    test::MockProcessGroup::allreduce(input, op);
  }

  c10::intrusive_ptr<c10d::Work> allgather_base_async(
      const torch::Tensor& input,
      torch::Tensor& output) override {
    allgather_input_rows_.push_back(input.size(0));
    return test::MockProcessGroup::allgather_base_async(input, output);
  }

  int32_t allreduce_calls() const { return allreduce_calls_; }

  const std::vector<int64_t>& allgather_input_rows() const {
    return allgather_input_rows_;
  }

 private:
  int32_t allreduce_calls_ = 0;
  std::vector<int64_t> allgather_input_rows_;
};

}  // namespace

class SparseMoEBlockTest : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    // This fixture records AllGather/AllReduce calls with a single mock rank.
    saved_degree_ = EPLBConfig::get_instance().expert_parallel_degree();
    EPLBConfig::get_instance().expert_parallel_degree(1);
    options_ = torch::TensorOptions()
                   .dtype(torch::kBFloat16)
                   .device(Platform::type_torch(), 0)
                   .requires_grad(false);
    stream_registry_ = std::make_shared<ModelStreamRegistry>(options_.device());
    model_args_ = test::create_default_model_args();
    model_args_.model_type() = GetParam();
    model_args_.hidden_size() = 256;
    model_args_.moe_intermediate_size() = 128;
    model_args_.n_routed_experts() = 4;
    model_args_.num_experts_per_tok() = 2;
    model_args_.n_group() = 2;
    model_args_.topk_group() = 2;
    model_args_.routed_scaling_factor() = 1.0f;
    model_args_.norm_topk_prob() = true;
    model_args_.n_shared_experts() = 1;
    model_args_.hidden_act() = "silu";
    model_args_.scoring_func() = "sqrtsoftplus";
    model_args_.topk_method() = "noaux_tc";
    model_args_.swiglu_limit() = 10.0f;
    if (GetParam() == "glm5_next") {
      model_args_.n_group() = 1;
      model_args_.topk_group() = 1;
      model_args_.scoring_func() = "sigmoid";
    }
    set_tp_ctx(/*world_size=*/1, /*ep_size=*/1);
  }

  void TearDown() override {
    EPLBConfig::get_instance().expert_parallel_degree(saved_degree_);
  }
  int32_t saved_degree_ = 0;

  void set_tp_ctx(int64_t world_size, int64_t ep_size) {
    global_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, world_size);
    tp_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, world_size);
    ep_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, ep_size);
    single_rank_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, /*world_size=*/1);
    dp_pg_.reset();

    parallel_args_ =
        ParallelArgs(/*rank=*/0, world_size, /*dp_size=*/1, global_pg_.get());
    parallel_args_.process_group_ = global_pg_.get();
    parallel_args_.tp_group_ = tp_pg_.get();
    parallel_args_.single_rank_group_ = single_rank_pg_.get();
    parallel_args_.cp_group_ = tp_pg_.get();
    parallel_args_.ep_size_ = ep_size;
    parallel_args_.moe_ep_group_ = ep_pg_.get();
    parallel_args_.moe_tp_group_ = tp_pg_.get();
  }

  void set_dp_ep_ctx(int64_t dp_size,
                     bool with_dp_group,
                     int64_t ep_size = 2,
                     int64_t dp_rank = 0,
                     int64_t tp_size = 1) {
    const int64_t world_size = dp_size * tp_size;
    global_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, world_size);
    tp_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, tp_size);
    ep_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, ep_size);
    single_rank_pg_ = std::make_unique<RecordingProcessGroup>(
        options_.device(), /*rank=*/0, /*world_size=*/1);
    if (with_dp_group) {
      dp_pg_ = std::make_unique<RecordingProcessGroup>(
          options_.device(), dp_rank, dp_size);
    } else {
      dp_pg_.reset();
    }

    parallel_args_ =
        ParallelArgs(/*rank=*/0, world_size, dp_size, global_pg_.get());
    parallel_args_.process_group_ = global_pg_.get();
    parallel_args_.tp_group_ = tp_pg_.get();
    parallel_args_.single_rank_group_ = single_rank_pg_.get();
    parallel_args_.cp_group_ = tp_pg_.get();
    parallel_args_.dp_local_process_group_ =
        with_dp_group ? dp_pg_.get() : nullptr;
    parallel_args_.ep_size_ = ep_size;
    parallel_args_.moe_ep_group_ = ep_pg_.get();
    parallel_args_.tp_size_ = tp_size;
    parallel_args_.moe_tp_group_ = single_rank_pg_.get();
  }

  std::unordered_map<std::string, torch::Tensor> create_fp_weights() const {
    std::unordered_map<std::string, torch::Tensor> weight_dict;
    const int64_t num_experts = model_args_.n_routed_experts();
    const int64_t hidden_size = model_args_.hidden_size();
    const int64_t inter_size = model_args_.moe_intermediate_size();

    for (int64_t expert_id = 0; expert_id < num_experts; ++expert_id) {
      const std::string prefix = "experts." + std::to_string(expert_id) + ".";
      const std::string seed_prefix =
          "sparse_moe_block.expert_" + std::to_string(expert_id);
      weight_dict[prefix + "gate_proj.weight"] =
          test::seeded_tensor(seed_prefix + ".gate_proj",
                              {inter_size, hidden_size},
                              torch::kBFloat16,
                              options_.device());
      weight_dict[prefix + "up_proj.weight"] =
          test::seeded_tensor(seed_prefix + ".up_proj",
                              {inter_size, hidden_size},
                              torch::kBFloat16,
                              options_.device());
      weight_dict[prefix + "down_proj.weight"] =
          test::seeded_tensor(seed_prefix + ".down_proj",
                              {hidden_size, inter_size},
                              torch::kBFloat16,
                              options_.device());
    }

    weight_dict["gate.weight"] = test::seeded_tensor("sparse_moe_block.gate",
                                                     {num_experts, hidden_size},
                                                     torch::kBFloat16,
                                                     options_.device());
    weight_dict["gate.bias"] = test::seeded_tensor("sparse_moe_block.gate.bias",
                                                   {num_experts},
                                                   torch::kFloat32,
                                                   options_.device());
    weight_dict["gate.e_score_correction_bias"] =
        test::seeded_tensor("sparse_moe_block.gate.e_score_correction_bias",
                            {num_experts},
                            torch::kBFloat16,
                            options_.device());
    const int64_t shared_size = inter_size * model_args_.n_shared_experts();
    weight_dict["shared_experts.gate_proj.weight"] =
        test::seeded_tensor("sparse_moe_block.shared.gate_proj",
                            {shared_size, hidden_size},
                            torch::kBFloat16,
                            options_.device());
    weight_dict["shared_experts.up_proj.weight"] =
        test::seeded_tensor("sparse_moe_block.shared.up_proj",
                            {shared_size, hidden_size},
                            torch::kBFloat16,
                            options_.device());
    weight_dict["shared_experts.down_proj.weight"] =
        test::seeded_tensor("sparse_moe_block.shared.down_proj",
                            {hidden_size, shared_size},
                            torch::kBFloat16,
                            options_.device());
    return weight_dict;
  }

  SparseMoEBlock create_block(bool use_hash = false) const {
    return SparseMoEBlock(
        model_args_,
        quant_args_,
        parallel_args_,
        options_,
        use_hash,
        stream_registry_->get(ExecutionStreamRole::COMMUNICATION),
        stream_registry_->get(ExecutionStreamRole::AUXILIARY_COMPUTE));
  }

  FusedMoE create_raw_moe(bool enable_result_reduction = true) const {
    const FusedMoEArgs moe_args{
        .is_gated = true,
        .enable_result_reduction = enable_result_reduction,
        .use_hash = false};
    return FusedMoE(
        model_args_,
        moe_args,
        quant_args_,
        parallel_args_,
        options_,
        stream_registry_->get(ExecutionStreamRole::COMMUNICATION),
        stream_registry_->get(ExecutionStreamRole::AUXILIARY_COMPUTE));
  }

  FusedMoEImpl::RouteInfo route_for(FusedMoE moe,
                                    torch::Tensor hidden_states) const {
    torch::Tensor rows =
        hidden_states.reshape({-1, hidden_states.size(-1)}).contiguous();
    return moe->prep_route(rows);
  }

  torch::Tensor make_hidden(const std::vector<int64_t>& shape) const {
    const int64_t numel = std::accumulate(
        shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
    return test::seeded_tensor("sparse_moe_block.hidden",
                               {numel},
                               torch::kFloat32,
                               options_.device())
        .reshape(shape)
        .to(options_.dtype());
  }

  void sync_dev() const {
    xllm::Device(options_.device()).synchronize_default_stream();
  }

  ModelArgs model_args_;
  QuantArgs quant_args_;
  ParallelArgs parallel_args_{0, 1, nullptr};
  torch::TensorOptions options_;
  std::shared_ptr<ModelStreamRegistry> stream_registry_;
  std::unique_ptr<RecordingProcessGroup> global_pg_;
  std::unique_ptr<RecordingProcessGroup> dp_pg_;
  std::unique_ptr<RecordingProcessGroup> tp_pg_;
  std::unique_ptr<RecordingProcessGroup> ep_pg_;
  std::unique_ptr<RecordingProcessGroup> single_rank_pg_;
};

TEST_P(SparseMoEBlockTest, ReplicatedRouterGathersOnlyOwnedRoutes) {
  set_tp_ctx(/*world_size=*/2, /*ep_size=*/2);
  FusedMoE moe = create_raw_moe();
  moe->load_state_dict(StateDict(create_fp_weights()));
  const auto hidden = make_hidden({3, model_args_.hidden_size()});
  auto local = hidden.narrow(0, 0, 2);
  const auto local_route = moe->prep_route(local);
  // The mock peer returns rank zero's two routes. Only its first row is valid.
  const auto actual = moe->route_replicated(hidden);
  EXPECT_TRUE(
      torch::equal(actual.expert_id,
                   torch::cat({local_route.expert_id,
                               local_route.expert_id.narrow(0, 0, 1)})));
  EXPECT_TRUE(
      torch::equal(actual.reduce_weight,
                   torch::cat({local_route.reduce_weight,
                               local_route.reduce_weight.narrow(0, 0, 1)})));
  EXPECT_EQ(tp_pg_->allgather_input_rows(), std::vector<int64_t>({2}));
}

TEST_P(SparseMoEBlockTest, DpPrefillGathersOwnedRoutesDirectly) {
  set_dp_ep_ctx(/*dp_size=*/2,
                /*with_dp_group=*/true,
                /*ep_size=*/4,
                /*dp_rank=*/0,
                /*tp_size=*/2);
  FusedMoE moe = create_raw_moe();
  moe->load_state_dict(StateDict(create_fp_weights()));
  ModelInputParams batch;
  batch.meta.batch_forward_type = BatchForwardType::PREFILL;
  batch.parallel.dp_global_token_nums = {4, 4};
  const auto rows = make_hidden({4, model_args_.hidden_size()});
  EXPECT_EQ(moe->forward(rows, batch).sizes(), rows.sizes());
  EXPECT_TRUE(tp_pg_->allgather_input_rows().empty());
  EXPECT_EQ(global_pg_->allgather_input_rows(), std::vector<int64_t>({2, 2}));
}

TEST_P(SparseMoEBlockTest, CpPrefillUsesAllGatherAtDegreeOne) {
  set_tp_ctx(/*world_size=*/2, /*ep_size=*/2);
  parallel_args_.cp_size_ = 2;
  parallel_args_.tp_size_ = 1;
  parallel_args_.tp_group_ = single_rank_pg_.get();
  parallel_args_.moe_tp_group_ = single_rank_pg_.get();
  SparseMoEBlock block = create_block();
  block->load_state_dict(StateDict(create_fp_weights()));

  const torch::Tensor hidden = make_hidden({2, model_args_.hidden_size()});
  const torch::Tensor output =
      block->forward_cp(hidden, std::nullopt, {2, 2}, parallel_args_.cp_group_);
  sync_dev();
  EXPECT_EQ(output.sizes(), hidden.sizes());
  EXPECT_FALSE(ep_pg_->allgather_input_rows().empty());
}

TEST_P(SparseMoEBlockTest, SelectedRouteReducesOverTheRoutedGroup) {
  auto run_selected = [&] {
    SparseMoEBlock block = create_block();
    block->load_state_dict(StateDict(create_fp_weights()));

    torch::Tensor hidden_states = make_hidden({2, model_args_.hidden_size()});
    torch::Tensor topk_weights =
        torch::ones({2, 2}, options_.dtype(torch::kFloat32));
    torch::Tensor topk_ids =
        torch::zeros({2, 2}, options_.dtype(torch::kInt64));
    torch::Tensor output = block->forward_selected(
        hidden_states, topk_weights, topk_ids, ModelInputParams());

    sync_dev();
    EXPECT_EQ(output.sizes(), hidden_states.sizes());
  };

  set_tp_ctx(/*world_size=*/2, /*ep_size=*/2);
  run_selected();
  EXPECT_EQ(ep_pg_->allreduce_calls(), 1);
  EXPECT_EQ(tp_pg_->allreduce_calls(), 0);

  set_tp_ctx(/*world_size=*/2, /*ep_size=*/1);
  run_selected();
  EXPECT_EQ(tp_pg_->allreduce_calls(), 1);
  EXPECT_EQ(ep_pg_->allreduce_calls(), 0);
}

TEST_P(SparseMoEBlockTest, SelectedRouteGathersAndConvertsRowsOnlyForDpEp) {
  set_dp_ep_ctx(/*dp_size=*/2,
                /*with_dp_group=*/true,
                /*ep_size=*/2,
                /*dp_rank=*/1);
  {
    SparseMoEBlock block = create_block();
    block->load_state_dict(StateDict(create_fp_weights()));

    // This rank owns one model token expanded to two rows; the other rank's
    // three model tokens therefore require six gathered rows.
    torch::Tensor hidden_states =
        make_hidden({1, 2, model_args_.hidden_size()});
    torch::Tensor topk_weights =
        torch::ones({1, 2, 2}, options_.dtype(torch::kFloat32));
    torch::Tensor topk_ids =
        torch::zeros({1, 2, 2}, options_.dtype(torch::kInt64));
    ModelInputParams input_params;
    input_params.parallel.dp_global_token_nums = {3, 1};

    torch::Tensor output = block->forward_selected(
        hidden_states, topk_weights, topk_ids, input_params);
    sync_dev();

    EXPECT_EQ(output.sizes(), hidden_states.sizes());
    EXPECT_EQ(dp_pg_->allgather_input_rows(), std::vector<int64_t>({6, 6}));
  }

  // DP without EP must keep local rows and must not require DP token metadata.
  set_dp_ep_ctx(/*dp_size=*/2,
                /*with_dp_group=*/true,
                /*ep_size=*/1);
  {
    SparseMoEBlock block = create_block();
    block->load_state_dict(StateDict(create_fp_weights()));

    torch::Tensor hidden_states = make_hidden({2, model_args_.hidden_size()});
    torch::Tensor topk_weights =
        torch::ones({2, 2}, options_.dtype(torch::kFloat32));
    torch::Tensor topk_ids =
        torch::zeros({2, 2}, options_.dtype(torch::kInt64));
    torch::Tensor output = block->forward_selected(
        hidden_states, topk_weights, topk_ids, ModelInputParams());
    sync_dev();

    EXPECT_EQ(output.sizes(), hidden_states.sizes());
    EXPECT_TRUE(dp_pg_->allgather_input_rows().empty());
  }
}

TEST_P(SparseMoEBlockTest, DpSelectedRoutePreservesBatchedTokens) {
  set_dp_ep_ctx(/*dp_size=*/2, /*with_dp_group=*/true, /*ep_size=*/2);
  SparseMoEBlock block = create_block();
  block->load_state_dict(StateDict(create_fp_weights()));
  ModelInputParams input;
  input.parallel.dp_global_token_nums = {2, 3};
  auto rows = make_hidden({2, model_args_.hidden_size()});
  const auto route = block->prep_route(rows);
  const auto expected = block->forward_selected(
      rows, route.reduce_weight, route.expert_id, input);

  const auto batched = rows.unsqueeze(0);
  const auto output = block->forward_selected(
      batched, route.reduce_weight, route.expert_id, input);
  sync_dev();
  test::verify_tensor_close(output, expected.unsqueeze(0));
}

TEST_P(SparseMoEBlockTest, SelectedRouteMergesSharedAndRouted) {
  SparseMoEBlock block = create_block();
  FusedMoE raw_moe = create_raw_moe(/*enable_result_reduction=*/false);
  StateDict state_dict(create_fp_weights());
  ASSERT_TRUE(state_dict.has("experts.0.gate_proj.weight"));
  ASSERT_FALSE(state_dict.has("moe.experts.0.gate_proj.weight"));
  block->load_state_dict(state_dict);
  raw_moe->load_state_dict(state_dict);

  torch::Tensor hidden_states = make_hidden({4, model_args_.hidden_size()});
  FusedMoEImpl::RouteInfo expected_route = route_for(raw_moe, hidden_states);
  FusedMoEImpl::RouteInfo route = block->prep_route(hidden_states);
  EXPECT_TRUE(torch::equal(route.expert_id, expected_route.expert_id));
  test::verify_tensor_close(
      route.reduce_weight, expected_route.reduce_weight, 1e-3, 1e-4);
  torch::Tensor actual = block->forward_selected(
      hidden_states, route.reduce_weight, route.expert_id, ModelInputParams());
  torch::Tensor routed = raw_moe->forward_experts(
      hidden_states, /*enable_all2all_communication=*/false, expected_route);
  torch::Tensor shared = raw_moe->forward_shared(hidden_states);
  ASSERT_TRUE(shared.defined());
  torch::Tensor expected = routed + shared;

  sync_dev();
  EXPECT_EQ(actual.sizes(), hidden_states.sizes());
  test::verify_tensor_close(actual, expected, 1e-3, 1e-4);
}

TEST_P(SparseMoEBlockTest, SelectedRouteRestores3DShape) {
  SparseMoEBlock block = create_block();
  FusedMoE raw_moe = create_raw_moe();
  StateDict state_dict(create_fp_weights());
  block->load_state_dict(state_dict);
  raw_moe->load_state_dict(state_dict);

  const int64_t token_num = 2;
  const int64_t hc_mult = 3;
  torch::Tensor hidden_states =
      make_hidden({token_num, hc_mult, model_args_.hidden_size()});
  FusedMoEImpl::RouteInfo route = route_for(raw_moe, hidden_states);
  torch::Tensor topk_weights =
      route.reduce_weight.reshape({token_num, hc_mult, -1});
  torch::Tensor topk_ids = route.expert_id.reshape({token_num, hc_mult, -1});

  torch::Tensor actual = block->forward_selected(
      hidden_states, topk_weights, topk_ids, ModelInputParams());

  torch::Tensor expected = raw_moe->forward_experts(
      hidden_states.reshape({-1, model_args_.hidden_size()}),
      /*enable_all2all_communication=*/false,
      route);

  sync_dev();
  EXPECT_EQ(actual.sizes(), hidden_states.sizes());
  test::verify_tensor_close(
      actual, expected.reshape(hidden_states.sizes()), 1e-3, 1e-4);
}

TEST_P(SparseMoEBlockTest, SelectedRouteRejectsInvalidTopkShape) {
  SparseMoEBlock block = create_block();
  torch::Tensor hidden_states = make_hidden({3, model_args_.hidden_size()});
  torch::Tensor topk_weights = torch::ones({2, 2}, options_);
  torch::Tensor topk_ids = torch::zeros({3, 2}, options_.dtype(torch::kInt64));

  EXPECT_ANY_THROW(block->forward_selected(
      hidden_states, topk_weights, topk_ids, ModelInputParams()));
}

TEST_P(SparseMoEBlockTest, SelectedRouteRequiresDpCountsAndGroupForGather) {
  set_dp_ep_ctx(/*dp_size=*/2, /*with_dp_group=*/true);
  SparseMoEBlock block = create_block();
  torch::Tensor hidden_states = make_hidden({2, model_args_.hidden_size()});
  torch::Tensor topk_weights =
      torch::ones({2, 2}, options_.dtype(torch::kFloat32));
  torch::Tensor topk_ids = torch::zeros({2, 2}, options_.dtype(torch::kInt64));

  EXPECT_DEATH(block->forward_selected(
                   hidden_states, topk_weights, topk_ids, ModelInputParams()),
               "dp_global_token_nums is empty");

  parallel_args_.dp_local_process_group_ = nullptr;
  SparseMoEBlock block_without_dp = create_block();
  ModelInputParams batch;
  batch.parallel.dp_global_token_nums = {2, 2};
  EXPECT_DEATH(block_without_dp->forward_selected(
                   hidden_states, topk_weights, topk_ids, batch),
               "dp_local_process_group_ is not initialized");
}

INSTANTIATE_TEST_SUITE_P(ModelConfigs,
                         SparseMoEBlockTest,
                         ::testing::Values(std::string("deepseek_v4"),
                                           std::string("glm5_next")),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                           return info.param;
                         });

}  // namespace layer
}  // namespace xllm
