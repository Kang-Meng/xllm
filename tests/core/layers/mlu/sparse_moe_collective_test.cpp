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

#include <framework/core/device.h>
#include <framework/graphs/MLUGraph.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/config/eplb_config.h"
#include "framework/config/execution_config.h"
#include "framework/config/scheduler_config.h"
#include "framework/config/speculative_config.h"
#include "framework/parallel_state/process_group.h"
#include "framework/state_dict/state_dict.h"
#include "layers/mlu/deepseek_v32/deepseek_v32_sparse_moe_block.h"
#include "layers/mlu/glm5_next/glm5_next_pcp_context.h"
#include "layers/mlu/qwen3_5/qwen3_5_fused_moe.h"
#include "layers/mlu/sparse_moe_block.h"
#include "platform/device.h"
#include "platform/model_stream_registry.h"
#include "platform/platform.h"
#include "tests/core/forked_rank_session.h"
#include "tests/core/layers/mlu/deepseek_v32/multi_device_test_utils.h"
#include "util/net.h"

namespace xllm::layer {
namespace {

constexpr int32_t kExitCodeSkip = 77;

ModelArgs make_model_args(bool with_shared) {
  ModelArgs args;
  args.model_type() = "glm5_next";
  args.hidden_size() = 256;
  args.moe_intermediate_size() = 256;
  args.n_routed_experts() = 4;
  args.num_experts_per_tok() = 2;
  args.n_shared_experts() = with_shared ? 1 : 0;
  args.n_group() = 1;
  args.topk_group() = 1;
  args.routed_scaling_factor() = 1.0f;
  args.norm_topk_prob() = true;
  args.hidden_act() = "silu";
  args.scoring_func() = "softmax";
  args.topk_method() = "greedy";
  args.swiglu_limit() = 10.0f;
  return args;
}

torch::Tensor make_values(int64_t rows,
                          int64_t columns,
                          float phase,
                          const torch::TensorOptions& options) {
  // Construct on CPU so every rank receives identical full weights and inputs.
  // Positive values avoid cancellation amplifying BF16 shard-rounding error
  // when TP partial sums are compared with a single unsharded GEMM.
  return (torch::arange(rows * columns, torch::kFloat32) * 0.17f + phase)
      .sin()
      .add(1.5f)
      .reshape({rows, columns})
      .mul(0.02f)
      .to(options);
}

StateDict make_weights(const ModelArgs& args,
                       const torch::TensorOptions& options,
                       bool qwen_shared_gate = false) {
  std::unordered_map<std::string, torch::Tensor> weights;
  const int64_t hidden = args.hidden_size();
  const int64_t intermediate = args.moe_intermediate_size();
  const auto add_expert = [&](const std::string& prefix, float phase) {
    weights.emplace(prefix + "gate_proj.weight",
                    make_values(intermediate, hidden, phase, options));
    weights.emplace(prefix + "up_proj.weight",
                    make_values(intermediate, hidden, phase + 0.7f, options));
    weights.emplace(prefix + "down_proj.weight",
                    make_values(hidden, intermediate, phase + 1.3f, options));
  };
  for (int32_t expert = 0; expert < args.n_routed_experts(); ++expert) {
    add_expert("experts." + std::to_string(expert) + ".",
               static_cast<float>(expert));
  }
  if (args.n_shared_experts() > 0) {
    add_expert(qwen_shared_gate ? "shared_expert." : "shared_experts.", 5.0f);
    if (qwen_shared_gate) {
      weights.emplace("shared_expert_gate.weight",
                      torch::zeros({1, hidden}, options));
    }
  }
  weights.emplace("gate.weight",
                  make_values(args.n_routed_experts(), hidden, 0.0f, options));
  return StateDict(std::move(weights));
}

ParallelArgs make_parallel_args(int32_t rank,
                                int32_t world_size,
                                bool use_ep,
                                ProcessGroup* collective,
                                ProcessGroup* single_rank) {
  ParallelArgs args(rank, world_size, collective);
  args.tp_size_ = world_size;
  args.tp_group_ = collective;
  args.single_rank_group_ = single_rank;
  args.moe_ep_group_ = use_ep ? collective : single_rank;
  args.moe_tp_group_ = use_ep ? single_rank : collective;
  args.ep_size_ = use_ep ? world_size : 1;
  return args;
}

void check_output(const torch::Tensor& actual, const torch::Tensor& expected) {
  CHECK_EQ(actual.sizes(), expected.sizes());
  CHECK(torch::isfinite(actual).all().item<bool>());
  if (expected.numel() == 0) {
    return;
  }
  CHECK_GT(expected.abs().max().item<float>(), 1e-4f);
  CHECK(torch::allclose(actual, expected, /*rtol=*/0.02, /*atol=*/2e-4))
      << "Selected MoE differs from the unsharded reference; maximum error: "
      << (actual - expected).abs().max().item<float>();
}

template <typename Forward, typename Expected, typename Update>
void check_selected(Device& device,
                    bool graph_replay,
                    const Forward& selected,
                    const Expected& expected,
                    const Update& update_inputs) {
  // Warm the real communicator and kernels before capture on a nondefault
  // stream.
  for (int32_t iteration = 0; iteration < 3; ++iteration) {
    check_output(selected(), expected());
  }
  torch_mlu::synchronize();
  if (!graph_replay) {
    return;
  }

  auto capture_stream = device.get_stream_from_pool();
  torch_mlu::MLUGraph graph;
  torch::Tensor captured;
  {
    auto guard = capture_stream->set_stream_guard();
    graph.capture_begin();
    captured = selected();
    graph.capture_end();
  }
  for (int32_t iteration = 0; iteration < 3; ++iteration) {
    update_inputs(iteration);
    graph.replay();
    check_output(captured, expected());
  }
  torch_mlu::synchronize();
}

thread_local std::unique_ptr<ProcessGroup> rank_collective;

int32_t run_rank(int32_t rank,
                 int32_t world_size,
                 int32_t port,
                 bool use_ep,
                 bool with_shared,
                 bool graph_replay,
                 bool use_cp = false,
                 bool use_deep_ep = false,
                 bool use_dp = false,
                 bool use_dp_shard = false,
                 int32_t cp_round_tokens = 0,
                 const std::vector<std::vector<int32_t>>& dp_counts = {{1, 1},
                                                                       {3, 5},
                                                                       {1, 9},
                                                                       {9, 1}},
                 int32_t attention_tp_size = 1) {
  if (Platform::device_count() < world_size) {
    return kExitCodeSkip;
  }
  torch::InferenceMode inference_mode;
  Device device(rank);
  device.set_device();
  EPLBConfig::get_instance().expert_parallel_degree(use_deep_ep ? 0 : 1);
  // Exercise bounded CP rounds through the scheduler's real prefill budget.
  SchedulerConfig::get_instance().enable_chunked_prefill(true);
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(
      cp_round_tokens > 0 ? world_size * cp_round_tokens : -1);
  // Different prefill capacities create distinct DeepEP handles cached by the
  // EP group. Release those handles when their topology test ends.
  std::unique_ptr<ProcessGroup> prefill_group;
  auto& group = use_cp && use_deep_ep ? prefill_group : rank_collective;
  if (!group) {
    group = create_process_group(rank,
                                 world_size,
                                 world_size,
                                 port,
                                 /*trans=*/false,
                                 "127.0.0.1",
                                 "selected_moe_collective_test",
                                 device.unwrap());
  }
  ProcessGroup* collective = group.get();
  ProcessGroup single_rank(/*rank=*/0, /*world_size=*/1, device.unwrap());
  ParallelArgs parallel_args =
      make_parallel_args(rank, world_size, use_ep, collective, &single_rank);
  std::unique_ptr<ProcessGroup> tp_pair;
  std::unique_ptr<ProcessGroup> outer_pair;
  ProcessGroup* tp = &single_rank;
  ProcessGroup* outer = collective;
  if (attention_tp_size > 1) {
    tp_pair = create_process_group(rank,
                                   world_size,
                                   attention_tp_size,
                                   port + 1 + rank / attention_tp_size,
                                   false,
                                   "127.0.0.1",
                                   "router_tp",
                                   device.unwrap());
    outer_pair =
        create_process_group(rank,
                             world_size,
                             world_size / attention_tp_size,
                             port + 1 + world_size + rank % attention_tp_size,
                             true,
                             "127.0.0.1",
                             "router_outer",
                             device.unwrap());
    tp = tp_pair.get();
    outer = outer_pair.get();
  }
  if (use_cp || use_dp) {
    parallel_args.tp_size_ = attention_tp_size;
    parallel_args.tp_group_ = tp;
  }
  if (use_cp) {
    parallel_args.cp_size_ = outer->world_size();
    parallel_args.cp_group_ = outer;
  }
  if (use_dp) {
    parallel_args.dp_size_ = outer->world_size();
    parallel_args.dp_local_process_group_ = outer;
  }
  const ParallelArgs reference_args = make_parallel_args(
      /*rank=*/0,
      /*world_size=*/1,
      /*use_ep=*/false,
      &single_rank,
      &single_rank);
  const auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  ModelArgs model_args = make_model_args(with_shared);
  model_args.n_routed_experts() =
      std::max(model_args.n_routed_experts(), world_size);
  ModelStreamRegistry streams(device.unwrap());
  SparseMoEBlock block(model_args,
                       QuantArgs(),
                       parallel_args,
                       options,
                       /*use_hash=*/false,
                       streams.get(ExecutionStreamRole::COMMUNICATION),
                       streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
  // No sharding or collective in this reference: all experts run on each rank.
  FusedMoE reference(
      model_args,
      FusedMoEArgs{.is_gated = true, .enable_result_reduction = false},
      QuantArgs(),
      reference_args,
      options,
      streams.get(ExecutionStreamRole::COMMUNICATION),
      streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
  const StateDict weights = make_weights(model_args, options);
  block->load_state_dict(weights);
  reference->load_state_dict(weights);

  if (use_dp) {
    FusedMoE replicated(model_args,
                        FusedMoEArgs{},
                        QuantArgs(),
                        parallel_args,
                        options,
                        streams.get(ExecutionStreamRole::COMMUNICATION),
                        streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
    replicated->load_state_dict(weights);
    const int32_t dp_rank = outer->rank();
    for (const auto& counts : dp_counts) {
      // A count of one also represents V4.1's empty-rank collective row.
      // The ragged case also checks hyper-connection rows: DP metadata counts
      // tokens, while selected expert execution and slicing operate on rows.
      const int64_t row_factor = counts[0] == 3 ? 2 : 1;
      torch::Tensor local_rows = make_values(counts[dp_rank] * row_factor,
                                             model_args.hidden_size(),
                                             0.5f + static_cast<float>(dp_rank),
                                             options)
                                     .mul(1.0f + static_cast<float>(dp_rank));
      torch::Tensor local =
          row_factor == 1
              ? local_rows
              : local_rows.reshape(
                    {counts[dp_rank], row_factor, model_args.hidden_size()});
      ModelInputParams input;
      input.meta.batch_forward_type = counts[0] == 3
                                          ? BatchForwardType::CHUNKED_PREFILL
                                          : BatchForwardType::PREFILL;
      input.parallel.dp_global_token_nums = counts;
      input.parallel.dp_is_decode.assign(counts.size(), 0);
      if (use_deep_ep) {
        input.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
        input.is_spec_verify = true;
        input.parallel.raw_dp_global_token_nums = {
            counts[0] == 1 ? 0 : counts[0], counts[1]};
        input.parallel.dp_is_decode = {counts[0] == 1 ? 0 : 1, 1};
      }
      std::optional<torch::Tensor> input_ids;
      if (use_dp_shard && !use_deep_ep && row_factor > 1) {
        input_ids =
            torch::arange(counts[dp_rank], options.dtype(torch::kInt32));
      }
      const auto selected = [&]() {
        if (use_dp_shard) {
          return block->forward(local, input, input_ids);
        }
        const auto route = block->prep_route(local_rows);
        return block->forward_selected(
            local, route.reduce_weight, route.expert_id, input);
      };
      const auto expected = [&]() {
        const auto reference_route =
            reference->prep_route(local_rows, std::nullopt);
        torch::Tensor output =
            reference->forward_experts(local_rows,
                                       /*enable_all2all_communication=*/false,
                                       reference_route);
        const torch::Tensor shared = reference->forward_shared(local_rows);
        if (shared.defined()) {
          output.add_(shared);
        }
        return output.reshape(local.sizes());
      };
      const auto update_inputs = [&](int32_t /*unused*/) {
        local.mul_(/*other=*/0.8f);
      };
      check_selected(device, graph_replay, selected, expected, update_inputs);
      if (!use_deep_ep && (!use_dp_shard || attention_tp_size > 1)) {
        check_selected(
            device,
            graph_replay,
            [attention_tp_size, tp, &local_rows, &local, &replicated, &input] {
              const int64_t width =
                  (local_rows.size(0) + attention_tp_size - 1) /
                  attention_tp_size;
              const int64_t start =
                  std::min(local_rows.size(0), tp->rank() * width);
              const int64_t valid = std::min(width, local_rows.size(0) - start);
              auto owned = torch::zeros_like(local_rows);
              owned.narrow(0, start, valid)
                  .copy_(local_rows.narrow(0, start, valid));
              return replicated->forward(owned.reshape(local.sizes()), input);
            },
            expected,
            update_inputs);
      }
    }
    torch_mlu::synchronize();
    return 0;
  }

  if (use_deep_ep && !use_cp) {
    for (int64_t row_count : {8, 3, 1, 0}) {
      torch::Tensor hidden =
          make_values(row_count, model_args.hidden_size(), 0.5f, options)
              .mul(10.0f)
              .reshape({1, row_count, model_args.hidden_size()});
      torch::Tensor ids =
          torch::arange(row_count * 2, options.dtype(torch::kInt32))
              .reshape({row_count, 2})
              .remainder(model_args.n_routed_experts());
      torch::Tensor routing_weights =
          torch::tensor({0.25f, 0.75f}, options.dtype(torch::kFloat32))
              .repeat({row_count, 1});
      ModelInputParams input_params;
      input_params.meta.batch_forward_type =
          row_count == 3 || row_count == 8 ? BatchForwardType::CHUNKED_PREFILL
                                           : BatchForwardType::DECODE;
      input_params.is_spec_verify = row_count == 3;
      input_params.use_dflash_proposal_attention = row_count == 8;
      const auto selected = [&]() {
        return block->forward_selected(
            hidden, routing_weights, ids, input_params);
      };
      const auto expected = [&]() {
        if (row_count == 0) {
          return torch::empty_like(hidden);
        }
        FusedMoEImpl::RouteInfo route;
        route.expert_id = ids;
        route.reduce_weight = routing_weights;
        torch::Tensor output = reference->forward_experts(
            hidden.reshape({row_count, model_args.hidden_size()}),
            /*enable_all2all_communication=*/false,
            route);
        const torch::Tensor shared = reference->forward_shared(
            hidden.reshape({row_count, model_args.hidden_size()}));
        if (shared.defined()) {
          output.add_(shared);
        }
        return output.reshape(hidden.sizes());
      };
      const auto update_inputs = [&](int32_t /*unused*/) {
        hidden.mul_(/*other=*/0.8f);
        ids.add_(/*other=*/1).remainder_(model_args.n_routed_experts());
        routing_weights.mul_(/*other=*/0.9f);
      };
      check_selected(device, graph_replay, selected, expected, update_inputs);
      // Only the owning TP shard contains the reference input. Routing or
      // dispatching another rank's rows changes the result.
      const auto partitioned =
          [row_count, world_size, rank, &hidden, &block, &input_params]() {
            const int64_t width = (row_count + world_size - 1) / world_size;
            const int64_t start = std::min(row_count, rank * width);
            const int64_t count = std::min(width, row_count - start);
            torch::Tensor owned = torch::zeros_like(hidden);
            owned.narrow(1, start, count).copy_(hidden.narrow(1, start, count));
            return block->forward(owned, input_params);
          };
      const auto routed_reference =
          [row_count, &hidden, &model_args, &reference]() {
            if (row_count == 0) {
              return torch::empty_like(hidden);
            }
            auto rows = hidden.reshape({row_count, model_args.hidden_size()});
            auto output = reference->forward_experts(
                rows, /*enable_all2all_communication=*/false);
            auto shared = reference->forward_shared(rows);
            if (shared.defined()) {
              output.add_(shared);
            }
            return output.reshape(hidden.sizes());
          };
      check_selected(
          device, graph_replay, partitioned, routed_reference, update_inputs);
    }
    return 0;
  }

  if (use_cp) {
    const int32_t cp_rank = outer->rank();
    if (attention_tp_size > 1) {
      // Outside active CP prefill, all CP x TP ranks hold the same rows.
      // Poison the other replicas so duplicated full-input routing is visible.
      FusedMoE router(model_args,
                      FusedMoEArgs{},
                      QuantArgs(),
                      parallel_args,
                      options,
                      streams.get(ExecutionStreamRole::COMMUNICATION),
                      streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE));
      router->load_state_dict(weights);
      for (int64_t count : {1, 7}) {
        auto rows = make_values(count, model_args.hidden_size(), 0.5f, options);
        const int64_t width = (count + world_size - 1) / world_size;
        const int64_t start = std::min(count, rank * width);
        const int64_t valid = std::min(width, count - start);
        auto owned = torch::zeros_like(rows);
        owned.narrow(0, start, valid).copy_(rows.narrow(0, start, valid));
        const auto route = router->route_replicated(owned);
        const auto expected = reference->prep_route(rows);
        CHECK(torch::equal(route.expert_id, expected.expert_id));
        CHECK(torch::allclose(route.reduce_weight, expected.reduce_weight));
      }
    }
    for (const std::vector<int32_t>& lengths :
         {std::vector<int32_t>{128}, {129}, {65, 129}, {1, 0, 7}}) {
      const auto context = glm5_next_pcp::build_context(
          lengths, cp_rank, outer, /*chunk_size=*/64, device.unwrap());
      const torch::Tensor full =
          make_values(context.geometry.total_tokens, 16, 0.5f, options);
      const torch::Tensor local = glm5_next_pcp::shard_rows(full, context);
      CHECK(torch::equal(glm5_next_pcp::gather_restore(local, context), full));
    }
    for (const std::vector<int32_t>& lengths : {std::vector<int32_t>{3, 5},
                                                {0, 1},
                                                {1, 0},
                                                {0, 5},
                                                {5, 0},
                                                {0, 0},
                                                {7, 2}}) {
      const int64_t offset = cp_rank == 0 ? 0 : lengths[0];
      const torch::Tensor full =
          make_values(
              lengths[0] + lengths[1], model_args.hidden_size(), 0.5f, options)
              .mul(10.0f);
      torch::Tensor local = full.narrow(0, offset, lengths[cp_rank]);
      const torch::Tensor actual =
          block->forward_cp(local, std::nullopt, lengths, outer);
      {
        const torch::Tensor batched = local.unsqueeze(1).repeat({1, 2, 1});
        check_output(
            block->forward_cp(
                batched,
                torch::arange(lengths[cp_rank], options.dtype(torch::kInt32)),
                lengths,
                outer),
            actual.unsqueeze(1).repeat({1, 2, 1}));
      }
      if (local.size(0) == 0) {
        CHECK_EQ(actual.sizes(), local.sizes());
        continue;
      }
      const auto route = reference->prep_route(local, std::nullopt);
      torch::Tensor expected = reference->forward_experts(
          local, /*enable_all2all_communication=*/false, route);
      const torch::Tensor shared = reference->forward_shared(local);
      if (shared.defined()) {
        expected.add_(shared);
      }
      check_output(actual, expected);
    }
    torch_mlu::synchronize();
    return 0;
  }

  torch::Tensor hidden =
      make_values(/*rows=*/8, model_args.hidden_size(), 0.5f, options)
          .mul(10.0f)
          .reshape({2, 4, model_args.hidden_size()});
  torch::Tensor ids =
      torch::tensor({0, 2}, options.dtype(torch::kInt32)).repeat({8, 1});
  torch::Tensor routing_weights =
      torch::tensor({0.25f, 0.75f}, options.dtype(torch::kFloat32))
          .repeat({8, 1});
  const auto selected = [&]() {
    return block->forward_selected(
        hidden, routing_weights, ids, ModelInputParams());
  };
  const auto expected = [&]() {
    const torch::Tensor rows = hidden.reshape({-1, model_args.hidden_size()});
    FusedMoEImpl::RouteInfo route;
    route.expert_id = ids;
    route.reduce_weight = routing_weights;
    torch::Tensor output = reference->forward_experts(
        rows, /*enable_all2all_communication=*/false, route);
    const torch::Tensor shared = reference->forward_shared(rows);
    if (shared.defined()) {
      output.add_(shared);
    }
    return output.reshape(hidden.sizes());
  };

  const auto update_inputs = [&](int32_t iteration) {
    hidden.mul_(/*other=*/0.8f);
    ids.fill_(iteration % model_args.n_routed_experts());
  };
  check_selected(device, graph_replay, selected, expected, update_inputs);
  return 0;
}

std::vector<::xllm::test::ForkedRankSession::Case> collective_cases() {
  return {
      {"CpAll2AllCapacityOne",
       [](int32_t rank, int32_t port) {
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/false,
                         /*use_cp=*/true,
                         /*use_deep_ep=*/true,
                         /*use_dp=*/false,
                         /*use_dp_shard=*/false,
                         /*cp_round_tokens=*/1);
       }},
      {"CpAll2AllMultipleRounds",
       [](int32_t rank, int32_t port) {
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/false,
                         /*graph_replay=*/false,
                         /*use_cp=*/true,
                         /*use_deep_ep=*/true,
                         /*use_dp=*/false,
                         /*use_dp_shard=*/false,
                         /*cp_round_tokens=*/2);
       }},
      {"DpEpPreservesUnevenAndDummyRows",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/false,
                         /*use_cp=*/false,
                         /*use_deep_ep=*/false,
                         /*use_dp=*/true);
       }},
      {"DpVerifyIncludesIdleRankInAll2All",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/true,
                         /*use_cp=*/false,
                         /*use_deep_ep=*/true,
                         /*use_dp=*/true,
                         /*use_dp_shard=*/true);
       }},
      {"DpShardGraphPreservesTinyUnevenRows",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/true,
                         /*use_cp=*/false,
                         /*use_deep_ep=*/false,
                         /*use_dp=*/true,
                         /*use_dp_shard=*/true);
       }},
      {"EpSharedMatchesUnshardedReference",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/false);
       }},
      {"DeepEpTpShardPreservesSelectedRows",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/false,
                         /*graph_replay=*/false,
                         /*use_cp=*/false,
                         /*use_deep_ep=*/true);
       }},
      {"DeepEpTpShardSharedGraphPreservesRows",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/true,
                         /*use_cp=*/false,
                         /*use_deep_ep=*/true);
       }},
      {"CpSharedPreservesRaggedAndEmptyRanks",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/false,
                         /*use_cp=*/true);
       }},
      {"CpWithoutSharedPreservesRaggedRanks",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/false,
                         /*graph_replay=*/false,
                         /*use_cp=*/true);
       }},
      {"TpSharedMatchesUnshardedReference",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/false,
                         /*with_shared=*/true,
                         /*graph_replay=*/false);
       }},
      {"EpWithoutSharedMatchesUnshardedReference",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/false,
                         /*graph_replay=*/false);
       }},
      {"SingleRankWithoutSharedPreservesOutput",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/1,
                         port,
                         /*use_ep=*/false,
                         /*with_shared=*/false,
                         /*graph_replay=*/false);
       }},
      {"EpSharedGraphUsesUpdatedInputsAndRoutes",
       [](int32_t rank, int32_t port) {
         torch::manual_seed(0);
         return run_rank(rank,
                         /*world_size=*/2,
                         port,
                         /*use_ep=*/true,
                         /*with_shared=*/true,
                         /*graph_replay=*/true);
       }},
  };
}
}  // namespace

class SparseMoECollectiveTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    failed_ = false;
    start_session();
  }
  static void start_session() {
    const int32_t port = net::get_local_free_port();
    ASSERT_GT(port, 0);
    session_ = std::make_unique<::xllm::test::ForkedRankSession>(
        2, port, collective_cases(), [] { rank_collective.reset(); });
  }
  static void release_session() {
    if (session_) {
      ::xllm::test::expect_rank_result(session_->close());
      session_.reset();
    }
  }
  static void TearDownTestSuite() { release_session(); }
  void run_case(const std::string& name, bool single_rank = false) {
    if (failed_) {
      GTEST_SKIP() << "Earlier rank failure in this suite";
    }
    if (single_rank) {
      const auto closed = session_->close();
      if (closed.status != ::xllm::test::ForkedRankSession::Status::PASSED) {
        failed_ = true;
        ::xllm::test::expect_rank_result(closed);
        return;
      }
      ::xllm::test::ForkedRankSession fresh(
          1, net::get_local_free_port(), collective_cases(), [] {
            rank_collective.reset();
          });
      const auto result = fresh.run(name);
      failed_ =
          result.status == ::xllm::test::ForkedRankSession::Status::FAILED;
      ::xllm::test::expect_rank_result(result);
      const auto closed_fresh = fresh.close();
      failed_ |= closed_fresh.status ==
                 ::xllm::test::ForkedRankSession::Status::FAILED;
      ::xllm::test::expect_rank_result(closed_fresh);
      // The single-rank case may run first under GTest shuffle. Recreate the
      // shared session rather than leaving later cases with a closed channel.
      session_.reset();
      if (!failed_) {
        start_session();
      }
    } else {
      const auto result = session_->run(name);
      failed_ =
          result.status == ::xllm::test::ForkedRankSession::Status::FAILED;
      ::xllm::test::expect_rank_result(result);
    }
  }

 private:
  inline static std::unique_ptr<::xllm::test::ForkedRankSession> session_;
  inline static bool failed_ = false;
};

TEST_F(SparseMoECollectiveTest, CpAll2AllCapacityOne) {
  run_case("CpAll2AllCapacityOne");
}

TEST_F(SparseMoECollectiveTest, CpAll2AllMultipleRounds) {
  run_case("CpAll2AllMultipleRounds");
}

TEST_F(SparseMoECollectiveTest, DpEpPreservesUnevenAndDummyRows) {
  run_case("DpEpPreservesUnevenAndDummyRows");
}

TEST_F(SparseMoECollectiveTest, DpVerifyIncludesIdleRankInAll2All) {
  run_case("DpVerifyIncludesIdleRankInAll2All");
}

TEST_F(SparseMoECollectiveTest, DpShardGraphPreservesTinyUnevenRows) {
  run_case("DpShardGraphPreservesTinyUnevenRows");
}

TEST_F(SparseMoECollectiveTest, PrefillWithTpInsideDpAndCp) {
  // Release the two-rank communicator before binding the four-rank topology.
  release_session();
  start_session();  // Workers start lazily on the next run_case().
  // Wait for every rank to release the DP stores before creating CP groups.
  for (const bool cp : {false, true}) {
    ::xllm::test::run_multi_device(
        /*ranks=*/4, [cp](int32_t rank, int32_t port) {
          const int32_t status = run_rank(rank,
                                          /*world_size=*/4,
                                          port,
                                          /*use_ep=*/true,
                                          /*with_shared=*/true,
                                          /*graph_replay=*/false,
                                          cp,
                                          /*use_deep_ep=*/false,
                                          /*use_dp=*/!cp,
                                          /*use_dp_shard=*/true,
                                          /*cp_round_tokens=*/0,
                                          /*dp_counts=*/{{3, 5}, {1, 9}},
                                          /*attention_tp_size=*/2);
          ASSERT_EQ(status, 0);
          rank_collective.reset();
        });
  }
}

TEST_F(SparseMoECollectiveTest, QwenTpSendsEachDecodeRowOnce) {
  release_session();
  start_session();
  ::xllm::test::run_multi_device(/*ranks=*/2, [](int32_t rank, int32_t port) {
    torch::InferenceMode inference_mode;
    Device device(rank);
    device.set_device();
    EPLBConfig::get_instance().expert_parallel_degree(2);
    SchedulerConfig::get_instance().max_seqs_per_batch(4);
    ExecutionConfig::get_instance().enable_graph(false);
    SpeculativeConfig::get_instance().num_speculative_tokens(0);
    auto world = create_process_group(
        rank, 2, 2, port, false, "127.0.0.1", "qwen_dispatch", device.unwrap());
    ProcessGroup single(0, 1, device.unwrap());
    ParallelArgs parallel = make_parallel_args(
        rank, /*world_size=*/2, /*use_ep=*/true, world.get(), &single);
    const auto options =
        torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
    ModelStreamRegistry streams(device.unwrap());
    const auto comm = streams.get(ExecutionStreamRole::COMMUNICATION);
    const auto compute = streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE);
    auto args = make_model_args(/*with_shared=*/true);
    args.model_type() = "qwen3_5_moe";
    FusedMoE ref(args,
                 FusedMoEArgs{.enable_result_reduction = false},
                 QuantArgs(),
                 make_parallel_args(0, 1, false, &single, &single),
                 options,
                 comm,
                 compute);
    ref->load_state_dict(make_weights(args, options));
    Qwen3_5FusedMoE qwen(
        args, FusedMoEArgs{}, QuantArgs(), parallel, options, comm, compute);
    qwen->load_state_dict(
        make_weights(args, options, /*qwen_shared_gate=*/true));
    ModelInputParams batch;
    batch.meta.batch_forward_type = BatchForwardType::DECODE;
    // Seven real rows exceed the four-row per-sender buffer. Only the owner
    // has the correct input. A zero shared gate weight gives sigmoid(0)=0.5.
    for (int64_t count : {7, 1}) {
      auto rows = make_values(count, args.hidden_size(), 0.5f, options);
      auto owned = torch::zeros_like(rows);
      const int64_t width = (count + 1) / 2;
      const int64_t start = std::min(count, rank * width);
      const int64_t valid = std::min(width, count - start);
      owned.narrow(0, start, valid).copy_(rows.narrow(0, start, valid));
      auto expected =
          ref->forward_experts(rows, false) + 0.5 * ref->forward_shared(rows);
      check_output(qwen->forward(owned, batch), expected);
    }
  });
}

TEST_F(SparseMoECollectiveTest, DecodeDispatchPreservesTpAndCpRowOwnership) {
  release_session();
  start_session();
  ::xllm::test::run_multi_device(/*ranks=*/4, [](int32_t rank, int32_t port) {
    torch::InferenceMode inference_mode;
    Device device(rank);
    device.set_device();
    EPLBConfig::get_instance().expert_parallel_degree(2);
    SchedulerConfig::get_instance().max_seqs_per_batch(4);
    ExecutionConfig::get_instance().enable_graph(false);
    SpeculativeConfig::get_instance().num_speculative_tokens(0);
    auto world = create_process_group(
        rank, 4, 4, port, false, "127.0.0.1", "dispatch_ep", device.unwrap());
    auto tp = create_process_group(rank,
                                   4,
                                   2,
                                   port + 1 + rank / 2,
                                   false,
                                   "127.0.0.1",
                                   "dispatch_tp",
                                   device.unwrap());
    auto cp = create_process_group(rank,
                                   4,
                                   2,
                                   port + 3 + rank % 2,
                                   true,
                                   "127.0.0.1",
                                   "dispatch_cp",
                                   device.unwrap());
    ProcessGroup single(0, 1, device.unwrap());
    auto parallel = make_parallel_args(
        rank, /*world_size=*/4, /*use_ep=*/true, world.get(), &single);
    parallel.tp_group_ = tp.get();
    parallel.tp_size_ = parallel.cp_size_ = 2;
    parallel.cp_group_ = cp.get();
    const auto options =
        torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
    ModelStreamRegistry streams(device.unwrap());
    auto args = make_model_args(/*with_shared=*/true);
    args.model_type() = "deepseek_v3";
    const auto comm = streams.get(ExecutionStreamRole::COMMUNICATION);
    const auto compute = streams.get(ExecutionStreamRole::AUXILIARY_COMPUTE);
    DeepseekV32SparseMoEBlock block(
        args, QuantArgs(), parallel, options, comm, compute);
    FusedMoE ref(args,
                 FusedMoEArgs{.enable_result_reduction = false},
                 QuantArgs(),
                 make_parallel_args(0, 1, false, &single, &single),
                 options,
                 comm,
                 compute);
    const auto weights = make_weights(args, options);
    block->load_state_dict(weights);
    ref->load_state_dict(weights);
    // Fifteen rows become two eight-row TP shards. Each CP lane can send
    // at most four. Check the actual residual/gather/unpad path as well.
    auto rows = make_values(15, args.hidden_size(), 0.5f, options);
    auto prep = block->prep_in(
        rows,
        torch::zeros_like(rows),
        ModelInputParams{},
        DeepseekV32SparseMoEBlockImpl::ExecCfg{.enable_all2all = true},
        PostAttnLayout::REPLICATED);
    auto owned = torch::zeros_like(prep.ffn_in);
    const int64_t offset = 4 * cp->rank();
    owned.narrow(0, offset, 4).copy_(prep.ffn_in.narrow(0, offset, 4));
    prep.ffn_in = owned;
    auto actual = block->merge_out(
        block->forward_prepared(prep, ModelInputParams{}, {}).output,
        prep,
        ModelInputParams{});
    auto expected =
        ref->forward_experts(rows, false) + ref->forward_shared(rows) + rows;
    check_output(actual, expected);

    // CP-packed verify rows are distinct across CP and replicated within TP.
    ModelInputParams verify;
    verify.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
    verify.is_spec_verify = true;
    v32_cp::DeepseekV32CPContext cp_ctx;
    cp_ctx.process_group = cp.get();
    cp_ctx.rank = cp->rank();
    cp_ctx.comm_plan.tokens_per_rank = {8, 7};
    cp_ctx.comm_plan.token_num_offset = cp_ctx.rank == 0 ? 0 : 8;
    auto local = v32_cp::slice_local_packed(rows, cp_ctx);
    auto result = block->forward_cp(local, cp_ctx, {}, verify);
    ASSERT_TRUE(result.keep_local_output);
    check_output(result.output + local,
                 v32_cp::slice_local_packed(expected, cp_ctx));
  });
}

TEST(SparseMoEDpShardTest, RestoresRowsAroundALongMiddleShard) {
  const auto run = [](int32_t rank, int32_t port) {
    return run_rank(rank,
                    /*world_size=*/8,
                    port,
                    /*use_ep=*/true,
                    /*with_shared=*/true,
                    /*graph_replay=*/false,
                    /*use_cp=*/false,
                    /*use_deep_ep=*/false,
                    /*use_dp=*/true,
                    /*use_dp_shard=*/true,
                    /*cp_round_tokens=*/0,
                    /*dp_counts=*/{{1, 1, 1, 4096, 1, 1, 1, 1}});
  };
  ::xllm::test::ForkedRankSession session(
      8, net::get_local_free_port(), {{"dp_shard", run}}, [] {
        rank_collective.reset();
      });
  ::xllm::test::expect_rank_result(session.run("dp_shard"));
  ::xllm::test::expect_rank_result(session.close());
}

TEST_F(SparseMoECollectiveTest, EpSharedMatchesUnshardedReference) {
  run_case("EpSharedMatchesUnshardedReference");
}

TEST_F(SparseMoECollectiveTest, DeepEpTpShardPreservesSelectedRows) {
  run_case("DeepEpTpShardPreservesSelectedRows");
}

TEST_F(SparseMoECollectiveTest, DeepEpTpShardSharedGraphPreservesRows) {
  run_case("DeepEpTpShardSharedGraphPreservesRows");
}

TEST_F(SparseMoECollectiveTest, CpSharedPreservesRaggedAndEmptyRanks) {
  run_case("CpSharedPreservesRaggedAndEmptyRanks");
}

TEST_F(SparseMoECollectiveTest, CpWithoutSharedPreservesRaggedRanks) {
  run_case("CpWithoutSharedPreservesRaggedRanks");
}

TEST_F(SparseMoECollectiveTest, TpSharedMatchesUnshardedReference) {
  run_case("TpSharedMatchesUnshardedReference");
}

TEST_F(SparseMoECollectiveTest, EpWithoutSharedMatchesUnshardedReference) {
  run_case("EpWithoutSharedMatchesUnshardedReference");
}

TEST_F(SparseMoECollectiveTest, EpSharedGraphUsesUpdatedInputsAndRoutes) {
  run_case("EpSharedGraphUsesUpdatedInputsAndRoutes");
}

TEST_F(SparseMoECollectiveTest, SingleRankWithoutSharedPreservesOutput) {
  run_case("SingleRankWithoutSharedPreservesOutput", /*single_rank=*/true);
}

}  // namespace xllm::layer
