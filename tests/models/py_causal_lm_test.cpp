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

#include "models/llm/py_causal_lm.h"

#include <gtest/gtest.h>
#include <pybind11/eval.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/framework/config/eplb_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model_context.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/quant_args.h"
#include "core/util/scope_guard.h"
#include "models/py_model_helper.h"

namespace py = pybind11;

namespace xllm::detail {
namespace {

constexpr const char* kBridgeTestModelType = "py_causal_lm_bridge_test";
constexpr const char* kBridgeTestModule = "xllm_py_causal_lm_bridge_test";
void register_bridge_test_model() {
  py::module_ module_type = py::module_::import("types");
  py::object module = module_type.attr("ModuleType")(kBridgeTestModule);
  py::dict module_dict =
      py::reinterpret_borrow<py::dict>(module.attr("__dict__"));
  py::exec(/*expr=*/R"(
class BridgeTestModel:
    def __init__(self, config):
        pass

    def eval(self):
        return self

)",
           module_dict);

  py::module_::import("sys").attr("modules")[kBridgeTestModule] = module;
  py::module_ registry = py::module_::import("xllm.python.registry");
  registry.attr("register_model")(kBridgeTestModelType)(
      module.attr("BridgeTestModel"));

  py::dict support;
  support["cpu"] = true;
  support["cuda"] = true;
  support["npu"] = true;
  py::module_::import("xllm.python.model_platform_support")
      .attr("MODEL_PLATFORM_SUPPORT")[kBridgeTestModule] = support;
}

TEST(PyCausalLMMegaMoeCapacityTest, DecodeCoversGraphAndEagerFallbackLayouts) {
  // Single rank: no DP dummy rows, cap == global_rows.
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_speculative_tokens=*/0,
                /*dp_size=*/1),
            16);
  // dp=16: the balanced graph gather needs only 16 rows, but a per-batch
  // fallback to eager gathers 16 real rows plus up to 15 empty-rank dummy
  // rows. The single startup cap must cover the larger eager bound so the
  // fallback never overflows the fixed HCCL AllToAll buffer.
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_speculative_tokens=*/0,
                /*dp_size=*/16),
            31);
  // global_rows=17 across dp=16: the eager bound (17 + 15 = 32) matches the
  // rounded-up graph bound here, and the unified formula still covers both.
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/17,
                /*num_speculative_tokens=*/0,
                /*dp_size=*/16),
            32);
}

TEST(PyCausalLMMegaMoeCapacityTest, SpeculativeDecodeScalesRowsBySpecWidth) {
  // spec width = num_speculative_tokens + 1 = 4, global_rows = 16 * 4 = 64;
  // eager bound = 64 + (16 - 1) = 79.
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/16,
                /*num_speculative_tokens=*/3,
                /*dp_size=*/16),
            79);
  // global_rows = 17 * 4 = 68; eager bound = 68 + 15 = 83, which dominates the
  // rounded-up graph bound (80).
  EXPECT_EQ(python_mega_moe_max_num_tokens_per_rank(
                /*max_seqs_per_batch=*/17,
                /*num_speculative_tokens=*/3,
                /*dp_size=*/16),
            83);
}

TEST(PyCausalLMMegaMoeCapacityTest,
     Qwen35CoversPrefillAndSpeculativeDecodeWithoutDpGather) {
  EXPECT_EQ(python_qwen3_5_mega_moe_max_num_tokens_per_rank(
                /*max_tokens_per_batch=*/4096,
                /*max_seqs_per_batch=*/256,
                /*num_speculative_tokens=*/3),
            4096);
  EXPECT_EQ(python_qwen3_5_mega_moe_max_num_tokens_per_rank(
                /*max_tokens_per_batch=*/1024,
                /*max_seqs_per_batch=*/512,
                /*num_speculative_tokens=*/4),
            2560);
}

#if defined(USE_NPU)
TEST(PyCausalLMMtpConfigTest, ForwardsGlmDraftEpDegreeWithoutTargetEplb) {
  auto& eplb_config = EPLBConfig::get_instance();
  const int32_t previous_degree = eplb_config.expert_parallel_degree();
  const bool previous_eplb = eplb_config.enable_eplb();
  const ScopeGuard config_guard(
      [&eplb_config, previous_degree, previous_eplb]() {
        eplb_config.expert_parallel_degree(previous_degree)
            .enable_eplb(previous_eplb);
      });
  eplb_config.expert_parallel_degree(2).enable_eplb(false);

  ensure_python_interpreter();
  py::gil_scoped_acquire gil;
  register_bridge_test_model();
  py::object model_patch =
      py::module_::import("unittest.mock")
          .attr("patch")(
              "xllm.python.registry.get_model_class",
              py::arg("return_value") = py::module_::import(kBridgeTestModule)
                                            .attr("BridgeTestModel"));
  model_patch.attr("__enter__")();
  const ScopeGuard patch_guard([model_patch]() {
    model_patch.attr("__exit__")(py::none(), py::none(), py::none());
  });

  ProcessGroup process_group(
      /*rank=*/0, /*world_size=*/1, torch::Device(torch::kCPU));
  ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/1, &process_group);
  parallel_args.tp_group_ = &process_group;
  parallel_args.moe_tp_group_ = &process_group;
  parallel_args.python_rendezvous_host_ = "127.0.0.1";
  parallel_args.python_rendezvous_port_ = 1;
  ModelArgs model_args;
  model_args.model_type("glm_moe_dsa_mtp");
  ModelContext context(
      parallel_args,
      model_args,
      QuantArgs(),
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32),
      /*context=*/nullptr);
  PyCausalLM model(context, /*is_vlm=*/false);
  const py::dict config = model.config_dict();
  EXPECT_EQ(config["expert_parallel_degree"].cast<int32_t>(), 2);
  EXPECT_FALSE(config["enable_eplb"].cast<bool>());
}
#endif

TEST(PyCausalLMTpBridgeTest, InitializesPythonTpWithinEachDpReplica) {
  py::gil_scoped_acquire gil;
  register_bridge_test_model();
  py::object init_patch =
      py::module_::import("unittest.mock")
          .attr("patch")("xllm.python.distributed.init_process_group");
  py::object init_mock = init_patch.attr("__enter__")();
  py::dict config;
  try {
    ProcessGroup world_group(/*rank=*/3,
                             /*world_size=*/4,
                             torch::Device(torch::kCPU));
    ProcessGroup dp_group(/*rank=*/1,
                          /*world_size=*/2,
                          torch::Device(torch::kCPU));
    ProcessGroup tp_group(/*rank=*/1,
                          /*world_size=*/2,
                          torch::Device(torch::kCPU));
    ProcessGroup moe_tp_group(/*rank=*/0,
                              /*world_size=*/1,
                              torch::Device(torch::kCPU));
    ParallelArgs parallel_args(/*rank=*/3, /*world_size=*/4, &world_group);
    parallel_args.tp_size(2).dp_size(2);
    parallel_args.tp_group_ = &tp_group;
    parallel_args.dp_local_process_group_ = &dp_group;
    parallel_args.moe_tp_group_ = &moe_tp_group;
    parallel_args.python_rendezvous_host_ = "127.0.0.1";
    parallel_args.python_rendezvous_port_ = 1;

    ModelArgs model_args;
    model_args.model_type(kBridgeTestModelType);
    ModelContext context(
        parallel_args,
        model_args,
        QuantArgs(),
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32),
        /*context=*/nullptr);
    PyCausalLM model(context, /*is_vlm=*/false);
    config = model.config_dict();
  } catch (...) {
    init_patch.attr("__exit__")(py::none(), py::none(), py::none());
    throw;
  }
  init_patch.attr("__exit__")(py::none(), py::none(), py::none());

  EXPECT_EQ(config["tp_size"].cast<int32_t>(), 2);
  EXPECT_EQ(config["tp_rank"].cast<int32_t>(), 1);
  EXPECT_EQ(config["dp_size"].cast<int32_t>(), 2);
  py::list calls = init_mock.attr("call_args_list");
  ASSERT_EQ(py::len(calls), 2);
  py::tuple tp_args = calls[0].attr("args").cast<py::tuple>();
  EXPECT_EQ(tp_args[0].cast<std::string>(), "tp");
  EXPECT_EQ(tp_args[3].cast<int32_t>(), 1);
  EXPECT_EQ(tp_args[4].cast<int32_t>(), 2);
  EXPECT_EQ(tp_args[6].cast<int32_t>(), 3);
  EXPECT_EQ(tp_args[7].cast<int32_t>(), 4);
  EXPECT_EQ(tp_args[8].cast<int32_t>(), 1);
}

TEST(PyCausalLMTpBridgeTest, RejectsMissingBackboneTpAtInitialization) {
  ParallelArgs parallel_args(
      /*rank=*/0, /*world_size=*/2, /*process_group=*/nullptr);
  parallel_args.tp_size(2);
  ModelContext context(
      parallel_args,
      ModelArgs(),
      QuantArgs(),
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32),
      /*context=*/nullptr);

  EXPECT_THROW(PyCausalLM(context, /*is_vlm=*/false), std::invalid_argument);
}

}  // namespace
}  // namespace xllm::detail
