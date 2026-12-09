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

// FusedMoE All2All path unit tests
// Tests for the DeepEP communication mode with multi-device setup

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "kernels/ops_api.h"
#include "layers/mlu/deepseek_v32/deepseek_v32_sparse_moe_block.h"
#include "layers/mlu/fused_moe.h"
#include "layers/mlu/sparse_moe_block.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/model_stream_registry.h"
#include "platform/platform.h"
#include "tests/core/forked_rank_session.h"
#include "tests/core/layers/mlu/deepseek_v32/multi_device_test_utils.h"
#include "util/net.h"
#include "util/tensor_helper.h"

#if defined(USE_MLU)
#include "framework/parallel_state/mlu_process_group.h"
#elif defined(USE_CUDA)
#include "framework/parallel_state/cuda_process_group.h"
#endif

namespace xllm {
namespace layer {
namespace test {

// Special exit code definition for skipping test
constexpr int32_t EXIT_CODE_SKIP = 77;

namespace {
thread_local std::unique_ptr<xllm::ProcessGroup> rank_process_group;

// Helper function to create ProcessGroup
xllm::ProcessGroup* create_test_process_group(int32_t rank,
                                              int32_t world_size,
                                              int32_t port,
                                              const std::string& host,
                                              const torch::Device& device) {
  if (!rank_process_group) {
    rank_process_group =
        xllm::create_process_group(rank,
                                   world_size,
                                   world_size,
                                   port,
                                   false,
                                   host,
                                   "fused_moe_all2all_test_group",
                                   device);
  }
  return rank_process_group.get();
}

struct All2AllTestParams {
  int32_t rank;
  int32_t world_size;
  int32_t port;
  std::string host;
  int32_t device_index;
  // Model parameters
  int64_t hidden_size;
  int64_t intermediate_size;
  int64_t num_experts;
  int64_t top_k;
  int64_t batch_size;
  int64_t seq_len;
  bool is_smoothquant;
  int64_t moe_weight_bits = 8;
  int64_t group_size = 0;
  bool shared_smooth = false;
};

// Helper to create model args
ModelArgs create_model_args(const All2AllTestParams& params) {
  ModelArgs args;
  args.n_routed_experts() = static_cast<int32_t>(params.num_experts);
  args.num_experts_per_tok() = static_cast<int32_t>(params.top_k);
  args.n_group() = 1;
  args.topk_group() = 1;
  args.routed_scaling_factor() = 1.0f;
  args.hidden_size() = params.hidden_size;
  args.moe_intermediate_size() = static_cast<int32_t>(params.intermediate_size);
  args.n_shared_experts() = 0;
  args.norm_topk_prob() = true;
  args.hidden_act() = "silu";
  args.scoring_func() = "softmax";
  args.topk_method() = "greedy";
  return args;
}

// Helper to create quant args
QuantArgs create_quant_args(const All2AllTestParams& params) {
  QuantArgs args;
  if (params.is_smoothquant) {
    args.quant_method() = "smoothquant";
    args.bits() = 8;
    args.activation_dynamic() = true;
    args.moe_weight_bits() = params.moe_weight_bits;
    args.group_size() = params.group_size;
  }
  return args;
}

// Helper to create test weights for All2All MoE using seeded tensors
std::unordered_map<std::string, torch::Tensor> create_all2all_test_weights(
    int64_t num_experts,
    int64_t hidden_size,
    int64_t intermediate_size,
    bool is_smoothquant,
    int64_t moe_weight_bits,
    int64_t group_size,
    int64_t world_size,
    const torch::Device& device) {
  std::unordered_map<std::string, torch::Tensor> weight_dict;

  for (size_t expert_id = 0; expert_id < num_experts; ++expert_id) {
    std::string expert_prefix = "experts." + std::to_string(expert_id) + ".";
    std::string seed_prefix =
        "fused_moe_all2all_tests.expert_" + std::to_string(expert_id);

    if (is_smoothquant && moe_weight_bits == 4) {
      CHECK_GT(group_size, 0);
      CHECK_EQ(intermediate_size % world_size, 0);
      const int64_t local_intermediate_size = intermediate_size / world_size;
      test::append_w4a8_expert_weights(weight_dict,
                                       expert_prefix,
                                       seed_prefix,
                                       hidden_size,
                                       intermediate_size,
                                       intermediate_size,
                                       local_intermediate_size,
                                       group_size,
                                       device);
    } else if (is_smoothquant) {
      // Create quantized weights using seeded tensors
      auto gate_weight_fp =
          test::seeded_tensor(seed_prefix + ".gate_proj",
                              {intermediate_size, hidden_size},
                              torch::kBFloat16,
                              device);
      auto gate_qweight = gate_weight_fp.to(torch::kInt8);
      auto gate_scale = test::seeded_tensor(seed_prefix + ".gate_proj.scale",
                                            {intermediate_size},
                                            torch::kFloat32,
                                            device);
      auto gate_smooth = test::seeded_tensor(seed_prefix + ".gate_proj.smooth",
                                             {hidden_size},
                                             torch::kFloat32,
                                             device);

      auto up_weight_fp = test::seeded_tensor(seed_prefix + ".up_proj",
                                              {intermediate_size, hidden_size},
                                              torch::kBFloat16,
                                              device);
      auto up_qweight = up_weight_fp.to(torch::kInt8);
      auto up_scale = test::seeded_tensor(seed_prefix + ".up_proj.scale",
                                          {intermediate_size},
                                          torch::kFloat32,
                                          device);

      auto down_weight_fp =
          test::seeded_tensor(seed_prefix + ".down_proj",
                              {hidden_size, intermediate_size},
                              torch::kBFloat16,
                              device);
      auto down_qweight = down_weight_fp.to(torch::kInt8);
      auto down_scale = test::seeded_tensor(seed_prefix + ".down_proj.scale",
                                            {hidden_size},
                                            torch::kFloat32,
                                            device);
      auto down_smooth = test::seeded_tensor(seed_prefix + ".down_proj.smooth",
                                             {intermediate_size},
                                             torch::kFloat32,
                                             device);

      weight_dict[expert_prefix + "gate_proj.qweight"] = gate_qweight;
      weight_dict[expert_prefix + "gate_proj.per_channel_scale"] = gate_scale;
      weight_dict[expert_prefix + "gate_proj.smooth"] = gate_smooth;

      weight_dict[expert_prefix + "up_proj.qweight"] = up_qweight;
      weight_dict[expert_prefix + "up_proj.per_channel_scale"] = up_scale;
      weight_dict[expert_prefix + "up_proj.smooth"] = gate_smooth;

      weight_dict[expert_prefix + "down_proj.qweight"] = down_qweight;
      weight_dict[expert_prefix + "down_proj.per_channel_scale"] = down_scale;
      weight_dict[expert_prefix + "down_proj.smooth"] = down_smooth;
    } else {
      // Create BF16 weights using seeded tensors
      auto gate_weight = test::seeded_tensor(seed_prefix + ".gate_proj.weight",
                                             {intermediate_size, hidden_size},
                                             torch::kBFloat16,
                                             device);
      auto up_weight = test::seeded_tensor(seed_prefix + ".up_proj.weight",
                                           {intermediate_size, hidden_size},
                                           torch::kBFloat16,
                                           device);
      auto down_weight = test::seeded_tensor(seed_prefix + ".down_proj.weight",
                                             {hidden_size, intermediate_size},
                                             torch::kBFloat16,
                                             device);

      weight_dict[expert_prefix + "gate_proj.weight"] = gate_weight;
      weight_dict[expert_prefix + "up_proj.weight"] = up_weight;
      weight_dict[expert_prefix + "down_proj.weight"] = down_weight;
    }
  }

  // Gate weights (router)
  auto gate_weight = test::seeded_tensor("fused_moe_all2all_tests.gate.weight",
                                         {num_experts, hidden_size},
                                         torch::kBFloat16,
                                         device);
  weight_dict["gate.weight"] = gate_weight;

  return weight_dict;
}

void set_shared_smooth(
    std::unordered_map<std::string, torch::Tensor>& weight_dict,
    const All2AllTestParams& params,
    const torch::TensorOptions& options) {
  const auto smooth = torch::linspace(
      0.5, 2.0, params.hidden_size, options.dtype(torch::kFloat32));
  for (int32_t expert = 0; expert < params.num_experts; ++expert) {
    const std::string prefix = "experts." + std::to_string(expert);
    weight_dict[prefix + ".gate_proj.smooth"] = smooth;
    weight_dict[prefix + ".up_proj.smooth"] = smooth;
  }
}

// Exercise the original per-expert gather-and-quantize kernel as the oracle,
// including when the checkpoint happens to have identical input smooth rows.
class ReferenceMoE final : public FusedMoEImpl {
 public:
  using FusedMoEImpl::forward_routed_experts_base;
  using FusedMoEImpl::FusedMoEImpl;
};

// No EP/TP sharding or collective in this reference: it runs every expert.
// It validates distributed routing/orchestration, not independent GEMM math.
torch::Tensor reference_ep_one(const ModelArgs& model_args,
                               const QuantArgs& quant_args,
                               const torch::TensorOptions& options,
                               const StateDict& weights,
                               const torch::Tensor& input,
                               ModelStreamRegistry& streams) {
  ProcessGroup single(0, 1, options.device());
  ParallelArgs args(0, 1, &single);
  args.tp_group_ = &single;
  args.single_rank_group_ = &single;
  ReferenceMoE reference(
      model_args,
      FusedMoEArgs{.is_gated = true, .enable_result_reduction = false},
      quant_args,
      args,
      options,
      streams.get(ExecutionStreamRole::COMMUNICATION),
      streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
  reference.load_state_dict(weights);
  auto rows = input;
  const auto route = reference.prep_route(rows);
  auto output =
      reference.forward_routed_experts_base(rows, route, rows.scalar_type());
  if (reference.has_shared()) {
    output.add_(reference.forward_shared(rows));
  }
  Device(options.device()).synchronize_default_stream();
  return output;
}

// Child process test function for basic All2All test
int32_t run_all2all_basic_test_child(All2AllTestParams params) {
  try {
    // 0. Set expert_parallel_degree to enable DeepEP
    // This is required for All2All path to work
    EPLBConfig::get_instance().expert_parallel_degree(2);

    // 1. Check devices
    int32_t dev_count = xllm::Platform::device_count();
    if (dev_count < params.world_size) {
      LOG(WARNING) << "Rank " << params.rank
                   << ": Insufficient devices. Skipping.";
      return EXIT_CODE_SKIP;
    }
    params.device_index = params.rank % dev_count;

    // 2. Set device
    xllm::Device xllm_device(params.device_index);
    xllm_device.set_device();
    torch::Device device = xllm_device.unwrap();

    // 3. Create ProcessGroup
    auto process_group = create_test_process_group(
        params.rank, params.world_size, params.port, params.host, device);

    CHECK(process_group) << "Rank " << params.rank
                         << ": Failed to create ProcessGroup";

    // 4. Create ParallelArgs with EP mode
    ProcessGroup single_rank(0, 1, device);
    ParallelArgs parallel_args(
        params.rank, params.world_size, params.world_size, process_group);
    parallel_args.dp_local_process_group_ = process_group;
    parallel_args.tp_group_ = &single_rank;
    parallel_args.single_rank_group_ = &single_rank;
    parallel_args.moe_ep_group_ = process_group;
    parallel_args.ep_size_ = params.world_size;
    parallel_args.moe_tp_group_ = &single_rank;

    // 5. Create tensor options
    // Note: smoothquant mode still uses BF16 for input/output, with int8 for
    // internal quantized computation. Using float32 would cause CNNL GroupGemm
    // to fail with "Data type mismatch" error.
    auto options = torch::TensorOptions()
                       .dtype(torch::kBFloat16)
                       .device(device)
                       .requires_grad(false);

    // 6. Create model args and quant args
    ModelArgs model_args = create_model_args(params);
    QuantArgs quant_args = create_quant_args(params);
    ModelStreamRegistry stream_registry(device);

    // 7. Create FusedMoE
    FusedMoE fused_moe(FusedMoEImpl(
        model_args,
        FusedMoEArgs{.is_gated = true},
        quant_args,
        parallel_args,
        options,
        stream_registry.get(ExecutionStreamRole::COMMUNICATION),
        stream_registry.get(ExecutionStreamRole::AUXILIARY_COMPUTE)));

    // 8. Create and load weights using seeded tensors
    auto weight_dict = create_all2all_test_weights(params.num_experts,
                                                   params.hidden_size,
                                                   params.intermediate_size,
                                                   params.is_smoothquant,
                                                   params.moe_weight_bits,
                                                   params.group_size,
                                                   /*tp_size=*/1,
                                                   device);
    if (params.shared_smooth) {
      set_shared_smooth(weight_dict, params, options);
    }
    StateDict state_dict(weight_dict);
    fused_moe->load_state_dict(state_dict);

    LOG(INFO) << "Rank " << params.rank << ": FusedMoE created and loaded";

    // 9. Create input tensor using seeded tensor for determinism
    int64_t num_tokens = params.batch_size * params.seq_len;
    std::string seed_prefix = params.is_smoothquant
                                  ? "fused_moe_all2all_tests.smoothquant"
                                  : "fused_moe_all2all_tests.basic";
    auto hidden_states = test::seeded_tensor(seed_prefix + ".hidden_states",
                                             {num_tokens, params.hidden_size},
                                             torch::kBFloat16,
                                             device);

    // 10. Run forward with All2All enabled
    auto output =
        fused_moe->forward_experts(hidden_states,
                                   /*enable_all2all_communication=*/true);

    // 11. Verify output
    xllm_device.synchronize_default_stream();

    CHECK_EQ(output.sizes().size(), 2) << "Output should be 2D tensor";
    CHECK_EQ(output.size(0), num_tokens) << "Token count should match";
    CHECK_EQ(output.size(1), params.hidden_size) << "Hidden size should match";

    const auto expected = reference_ep_one(model_args,
                                           quant_args,
                                           options,
                                           state_dict,
                                           hidden_states,
                                           stream_registry);
    CHECK(torch::isfinite(output).all().item<bool>());
    CHECK_GT(expected.abs().max().item<float>(), 1e-4);
    CHECK(torch::allclose(output, expected, 0.02, 2e-4))
        << "All2All output differs from the unsharded reference";

    if (params.shared_smooth) {
      CHECK(fused_moe->has_shared_input_smooth());
      // Uneven DP AllGather must preserve each token's individual scale.
      const int64_t count = num_tokens - params.rank;
      auto rows = hidden_states.narrow(0, 0, count) * (params.rank + 1);
      ModelInputParams batch;
      batch.meta.batch_forward_type = BatchForwardType::PREFILL;
      batch.parallel.dp_global_token_nums = {
          static_cast<int32_t>(num_tokens),
          static_cast<int32_t>(num_tokens - 1)};
      auto dp_result = fused_moe->forward(rows, batch);
      // EP reduces BF16 partial expert sums. Use the same rank partition in
      // the oracle to isolate the input quantization and transport exactly.
      ReferenceMoE legacy(
          model_args,
          FusedMoEArgs{.is_gated = true, .enable_result_reduction = false},
          quant_args,
          parallel_args,
          options,
          stream_registry.get(ExecutionStreamRole::COMMUNICATION),
          stream_registry.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
      legacy.load_state_dict(state_dict);
      auto global_rows = parallel_state::gather(
          rows, process_group, batch.parallel.dp_global_token_nums);
      auto global_route = legacy.prep_route(global_rows);
      auto legacy_partial = legacy.forward_routed_experts_base(
          global_rows, global_route, rows.scalar_type());
      auto dp_expected = get_dp_local_slice(
          parallel_state::reduce(legacy_partial, process_group),
          batch,
          parallel_args);
      CHECK(torch::allclose(dp_result, dp_expected, 1e-3, 1e-4))
          << "max error " << (dp_result - dp_expected).abs().max().item<float>()
          << ", reference max " << dp_expected.abs().max().item<float>();
      // The V3/JoyAI block receives attention shards on its DP path and packed
      // local rows on its CP path. Both must restore the original local rows.
      DeepseekV32SparseMoEBlock block(
          model_args,
          quant_args,
          parallel_args,
          options,
          stream_registry.get(ExecutionStreamRole::COMMUNICATION),
          stream_registry.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
      block->load_state_dict(state_dict);
      auto prep = block->prep_in(rows,
                                 torch::zeros_like(rows),
                                 batch,
                                 {.need_dp_gather = true},
                                 PostAttnLayout::REPLICATED);
      auto dp_output = block->forward_prepared(prep, batch, {});
      CHECK(dp_output.keep_local_output);
      CHECK(torch::allclose(dp_output.output, dp_expected, 0.02, 2e-4));
      v32_cp::DeepseekV32CPContext cp;
      cp.rank = params.rank;
      cp.process_group = process_group;
      cp.comm_plan.tokens_per_rank = batch.parallel.dp_global_token_nums;
      cp.comm_plan.token_num_offset = params.rank == 0 ? 0 : num_tokens;
      auto result = block->forward_cp(
          rows,
          cp,
          {.can_keep_local = [](ProcessGroup*) { return false; },
           .reduce =
               [](torch::Tensor x, ProcessGroup* pg) {
                 return parallel_state::reduce(x, pg);
               }},
          batch);
      CHECK(result.keep_local_output);
      CHECK(torch::allclose(result.output, dp_expected, 1e-3, 1e-4));
      auto ag_rs = legacy.forward_partitioned_experts(
          rows, batch.parallel.dp_global_token_nums);
      CHECK(torch::allclose(ag_rs, dp_expected, 1e-3, 1e-4));
      // Compare the actual transport record byte-for-byte against standalone
      // per-token quantization, including the FP32 row scale at its tail.
      auto packet = fused_moe->pack_quantized_input(rows);
      kernel::ScaledQuantizeParams quant;
      quant.x = rows;
      quant.smooth = weight_dict.at("experts.0.up_proj.smooth");
      quant.act_mode = "none";
      quant.quant_type = torch::kChar;
      quant.active_coef = 1.0;
      quant.is_gated = false;
      auto [values, scales] = kernel::scaled_quantize(quant);
      CHECK(torch::equal(
          packet,
          torch::cat(
              {values, view_as_dtype(scales.reshape({count, 1}), torch::kInt8)},
              1)));
      // In a replicated TP batch, only the owner holds the right values.
      // Include a single row so one rank participates with an empty shard.
      for (const int64_t total : {int64_t{1}, num_tokens - 1}) {
        auto replicated = hidden_states.narrow(0, 0, total);
        auto owner = torch::zeros_like(replicated);
        const int64_t width = (total + 1) / 2;
        const int64_t start = std::min(total, params.rank * width);
        const int64_t valid = std::min(width, total - start);
        owner.narrow(0, start, valid).copy_(replicated.narrow(0, start, valid));
        CHECK(
            torch::equal(fused_moe->pack_quantized_input(owner, process_group),
                         fused_moe->pack_quantized_input(replicated)));
      }
    }

    return 0;

  } catch (const std::exception& e) {
    LOG(ERROR) << "Rank " << params.rank << ": Exception: " << e.what();
    return 1;
  }
}

// Child process test function for SmoothQuant All2All test
int32_t run_all2all_smoothquant_test_child(All2AllTestParams params) {
  params.is_smoothquant = true;
  return run_all2all_basic_test_child(params);
}

int32_t run_all2all_selected_route_test_child(All2AllTestParams params) {
  try {
    EPLBConfig::get_instance().expert_parallel_degree(2);

    int32_t dev_count = xllm::Platform::device_count();
    if (dev_count < params.world_size) {
      LOG(WARNING) << "Rank " << params.rank
                   << ": Insufficient devices. Skipping.";
      return EXIT_CODE_SKIP;
    }
    params.device_index = params.rank % dev_count;

    xllm::Device xllm_device(params.device_index);
    xllm_device.set_device();
    torch::Device device = xllm_device.unwrap();

    auto process_group = create_test_process_group(
        params.rank, params.world_size, params.port, params.host, device);
    CHECK(process_group) << "Rank " << params.rank
                         << ": Failed to create ProcessGroup";

    ProcessGroup single_rank(0, 1, device);
    ParallelArgs parallel_args(
        params.rank, params.world_size, params.world_size, process_group);
    parallel_args.tp_group_ = &single_rank;
    parallel_args.single_rank_group_ = &single_rank;
    parallel_args.moe_ep_group_ = process_group;
    parallel_args.ep_size_ = params.world_size;
    parallel_args.moe_tp_group_ = &single_rank;

    auto options = torch::TensorOptions()
                       .dtype(torch::kBFloat16)
                       .device(device)
                       .requires_grad(false);

    ModelArgs model_args = create_model_args(params);
    QuantArgs quant_args = create_quant_args(params);
    ModelStreamRegistry stream_registry(device);
    FusedMoE fused_moe(FusedMoEImpl(
        model_args,
        FusedMoEArgs{.is_gated = true},
        quant_args,
        parallel_args,
        options,
        stream_registry.get(ExecutionStreamRole::COMMUNICATION),
        stream_registry.get(ExecutionStreamRole::AUXILIARY_COMPUTE)));

    auto weight_dict = create_all2all_test_weights(params.num_experts,
                                                   params.hidden_size,
                                                   params.intermediate_size,
                                                   params.is_smoothquant,
                                                   params.moe_weight_bits,
                                                   params.group_size,
                                                   /*tp_size=*/1,
                                                   device);
    StateDict state_dict(weight_dict);
    fused_moe->load_state_dict(state_dict);

    int64_t num_tokens = params.batch_size * params.seq_len;
    auto hidden_states =
        test::seeded_tensor("fused_moe_all2all_tests.selected.hidden_states",
                            {num_tokens, params.hidden_size},
                            torch::kBFloat16,
                            device);
    FusedMoEImpl::RouteInfo route_info = fused_moe->prep_route(hidden_states);
    route_info.expert_id = route_info.expert_id.to(torch::kLong);
    torch::Tensor expected =
        fused_moe->forward_experts(hidden_states,
                                   /*enable_all2all_communication=*/true);
    torch::Tensor actual =
        fused_moe->forward_experts(hidden_states,
                                   /*enable_all2all_communication=*/true,
                                   route_info);

    xllm_device.synchronize_default_stream();
    const auto unsharded = reference_ep_one(model_args,
                                            quant_args,
                                            options,
                                            state_dict,
                                            hidden_states,
                                            stream_registry);
    CHECK(torch::allclose(actual, unsharded, 0.02, 2e-4));
    CHECK(torch::allclose(actual, expected, /*rtol=*/1e-3, /*atol=*/1e-4))
        << "Selected MoE route all2all output mismatch";
    return 0;
  } catch (const std::exception& e) {
    LOG(ERROR) << "Rank " << params.rank << ": Exception: " << e.what();
    return 1;
  }
}

std::vector<::xllm::test::ForkedRankSession::Case> all2all_cases() {
  return {

      {"UnquantizedAll2AllMatchesEpOne",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         All2AllTestParams params = ([]() {
           All2AllTestParams params{};
           params.device_index = -1;
           params.hidden_size = 512;
           params.intermediate_size = 256;
           params.num_experts = 4;
           params.top_k = 2;
           params.batch_size = 2;
           params.seq_len = 4;
           params.is_smoothquant = false;
           return params;
         })();
         params.rank = rank;
         params.world_size = 2;
         params.port = port;
         params.host = "127.0.0.1";
         return run_all2all_basic_test_child(params);
       }},
      {"SmoothQuantAll2AllMatchesEpOne",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         All2AllTestParams params = ([]() {
           All2AllTestParams params{};
           params.device_index = -1;
           params.hidden_size = 512;
           params.intermediate_size = 256;
           params.num_experts = 4;
           params.top_k = 2;
           params.batch_size = 2;
           params.seq_len = 4;
           params.is_smoothquant = true;
           return params;
         })();
         params.rank = rank;
         params.world_size = 2;
         params.port = port;
         params.host = "127.0.0.1";
         return run_all2all_smoothquant_test_child(params);
       }},
      {"W4A8All2AllMatchesEpOne",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         All2AllTestParams params = ([]() {
           All2AllTestParams params{};
           params.device_index = -1;
           params.hidden_size = 512;
           params.intermediate_size = 256;
           params.num_experts = 4;
           params.top_k = 2;
           params.batch_size = 2;
           params.seq_len = 4;
           params.is_smoothquant = true;
           params.moe_weight_bits = 4;
           params.group_size = 128;
           return params;
         })();
         params.rank = rank;
         params.world_size = 2;
         params.port = port;
         params.host = "127.0.0.1";
         return run_all2all_smoothquant_test_child(params);
       }},
      {"SharedSmoothW8A8",
       [](int32_t rank, int32_t port) {
         All2AllTestParams params{.rank = rank,
                                  .world_size = 2,
                                  .port = port,
                                  .host = "127.0.0.1",
                                  .hidden_size = 512,
                                  .intermediate_size = 256,
                                  .num_experts = 4,
                                  .top_k = 3,
                                  .batch_size = 2,
                                  .seq_len = 4,
                                  .is_smoothquant = true,
                                  .shared_smooth = true};
         return run_all2all_basic_test_child(params);
       }},
      {"SharedSmoothW4A8",
       [](int32_t rank, int32_t port) {
         All2AllTestParams params{.rank = rank,
                                  .world_size = 2,
                                  .port = port,
                                  .host = "127.0.0.1",
                                  .hidden_size = 512,
                                  .intermediate_size = 256,
                                  .num_experts = 4,
                                  .top_k = 3,
                                  .batch_size = 2,
                                  .seq_len = 4,
                                  .is_smoothquant = true,
                                  .moe_weight_bits = 4,
                                  .group_size = 128,
                                  .shared_smooth = true};
         return run_all2all_basic_test_child(params);
       }},
      {"SelectedRouteMatchesGateRouteAll2All",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         All2AllTestParams params = ([]() {
           All2AllTestParams params{};
           params.device_index = -1;
           params.hidden_size = 512;
           params.intermediate_size = 256;
           params.num_experts = 4;
           params.top_k = 2;
           params.batch_size = 2;
           params.seq_len = 4;
           params.is_smoothquant = false;
           return params;
         })();
         params.rank = rank;
         params.world_size = 2;
         params.port = port;
         params.host = "127.0.0.1";
         return run_all2all_selected_route_test_child(params);
       }},
  };
}
}  // namespace

class FusedMoEAll2AllMultiDeviceTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const int32_t port = net::get_local_free_port();
    ASSERT_GT(port, 0);
    session_ = std::make_unique<::xllm::test::ForkedRankSession>(
        2, port, all2all_cases(), [] { rank_process_group.reset(); });
  }
  static void TearDownTestSuite() {
    if (session_) {
      ::xllm::test::expect_rank_result(session_->close());
      session_.reset();
    }
  }
  void run_case(const std::string& name) {
    ::xllm::test::expect_rank_result(session_->run(name));
  }

 private:
  inline static std::unique_ptr<::xllm::test::ForkedRankSession> session_;
};

TEST(QuantizedMoEGatherTest, PrefillRestoresDpTpAndCpTpRows) {
  ::xllm::test::run_multi_device(/*ranks=*/4, [](int32_t rank, int32_t port) {
    torch::InferenceMode inference_mode;
    Device device(rank);
    device.set_device();
    EPLBConfig::get_instance().expert_parallel_degree(1);
    auto world = create_process_group(
        rank, 4, 4, port, false, "127.0.0.1", "ag_rs_ep", device.unwrap());
    auto tp = create_process_group(rank,
                                   4,
                                   2,
                                   port + 1 + rank / 2,
                                   false,
                                   "127.0.0.1",
                                   "ag_rs_tp",
                                   device.unwrap());
    auto peers = create_process_group(rank,
                                      4,
                                      2,
                                      port + 3 + rank % 2,
                                      true,
                                      "127.0.0.1",
                                      "ag_rs_outer",
                                      device.unwrap());
    ProcessGroup single(0, 1, device.unwrap());
    ModelStreamRegistry streams(device.unwrap());
    auto options =
        torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
    All2AllTestParams params{.hidden_size = 512,
                             .intermediate_size = 256,
                             .num_experts = 4,
                             .top_k = 3,
                             .is_smoothquant = true};
    auto model = create_model_args(params);
    model.n_shared_experts() = 1;
    auto quant = create_quant_args(params);
    auto weights = create_all2all_test_weights(params.num_experts,
                                               params.hidden_size,
                                               params.intermediate_size,
                                               params.is_smoothquant,
                                               params.moe_weight_bits,
                                               params.group_size,
                                               /*world_size=*/1,
                                               device.unwrap());
    set_shared_smooth(weights, params, options);
    for (const std::string proj : {"gate_proj.", "up_proj.", "down_proj."}) {
      for (const std::string suffix :
           {"qweight", "smooth", "per_channel_scale"}) {
        weights["shared_experts." + proj + suffix] =
            weights.at("experts.0." + proj + suffix);
      }
    }
    StateDict checkpoint(weights);
    ModelInputParams batch;
    batch.meta.batch_forward_type = BatchForwardType::PREFILL;
    const std::vector<int32_t> counts{5, 1};
    batch.parallel.dp_global_token_nums = counts;
    auto rows = seeded_tensor("ag_rs.rows",
                              {counts.at(peers->rank()), 512},
                              torch::kBFloat16,
                              device.unwrap()) *
                (1 + peers->rank());
    auto expected =
        reference_ep_one(model, quant, options, checkpoint, rows, streams);
    for (const bool cp : {false, true}) {
      ParallelArgs args(rank, 4, cp ? 1 : 2, cp ? 2 : 1, world.get(), 4);
      args.tp_group_ = tp.get();
      args.tp_size_ = 2;
      args.moe_tp_group_ = &single;
      args.moe_ep_group_ = world.get();
      args.single_rank_group_ = &single;
      args.cp_group_ = cp ? peers.get() : &single;
      args.dp_local_process_group_ = cp ? &single : peers.get();
      SparseMoEBlock block(model,
                           quant,
                           args,
                           options,
                           false,
                           streams.get(ExecutionStreamRole::COMMUNICATION),
                           streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
      block->load_state_dict(checkpoint);
      auto out = cp ? block->forward_cp(rows, std::nullopt, counts, peers.get())
                    : block->forward(rows, batch);
      ASSERT_TRUE(torch::allclose(out, expected, 0.02, 2e-4)) << "CP=" << cp;
    }
  });
}

TEST_F(FusedMoEAll2AllMultiDeviceTest, UnquantizedAll2AllMatchesEpOne) {
  run_case("UnquantizedAll2AllMatchesEpOne");
}

TEST_F(FusedMoEAll2AllMultiDeviceTest, SmoothQuantAll2AllMatchesEpOne) {
  run_case("SmoothQuantAll2AllMatchesEpOne");
}

TEST_F(FusedMoEAll2AllMultiDeviceTest, W4A8All2AllMatchesEpOne) {
  run_case("W4A8All2AllMatchesEpOne");
}

TEST_F(FusedMoEAll2AllMultiDeviceTest, SharedSmoothW8A8) {
  run_case("SharedSmoothW8A8");
}
TEST_F(FusedMoEAll2AllMultiDeviceTest, SharedSmoothW4A8) {
  run_case("SharedSmoothW4A8");
}

TEST_F(FusedMoEAll2AllMultiDeviceTest, SelectedRouteMatchesGateRouteAll2All) {
  run_case("SelectedRouteMatchesGateRouteAll2All");
}

}  // namespace test
}  // namespace layer
}  // namespace xllm
