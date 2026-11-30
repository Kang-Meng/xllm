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

#include "core/runtime/py_runtime_module.h"

#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "core/framework/model/model_sampling_input.h"
#include "core/framework/sampling/sampler.h"
#include "core/framework/weight_streaming/weight_stream_runtime.h"
#include "core/framework/weight_streaming/weight_stream_synchronizer.h"
#include "core/platform/platform.h"
#include "core/runtime/py_attention_metadata.h"
#include "core/runtime/py_input_batch.h"
#include "core/util/pybind_helper.h"
#include "models/llm/py_causal_lm.h"
#include "platform/layer_synchronizer.h"

#if defined(USE_MUSA)
#include <torch_musa/csrc/core/MUSAStream.h>

#include <shared_mutex>

#include "core/platform/cuda/device_capture_lock.h"
#include "core/platform/musa/musa_layer_synchronizer.h"
#endif

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/utils.h"
#include "platform/npu/device_capture_lock.h"
#include "platform/npu/npu_layer_synchronizer.h"
#endif

namespace py = pybind11;

namespace xllm {
namespace {

#if defined(USE_NPU) || defined(USE_MUSA)
class DeviceCaptureGuard final {
 public:
  explicit DeviceCaptureGuard(c10::DeviceIndex device_index)
#if defined(USE_NPU)
      : lock_(npu::DeviceCaptureLock::get_instance().get_lock(device_index),
#else
      : lock_(cuda::DeviceCaptureLock::get_instance().get_write_lock(
                  device_index),
#endif
              std::defer_lock) {
  }

  void acquire() { lock_.lock(); }
  void release() { lock_.unlock(); }

 private:
#if defined(USE_NPU)
  std::unique_lock<std::mutex> lock_;
#else
  std::unique_lock<std::shared_mutex> lock_;
#endif
};
#endif

bool is_unconstrained_greedy(const ModelSamplingInput& input) {
  const auto& sampling = input.parameters;
  return sampling.sampling_mode == SamplingMode::GREEDY &&
         !input.return_draft_logits && !sampling.unique_token_ids.defined() &&
         !sampling.frequency_penalties.defined() &&
         !sampling.presence_penalties.defined() &&
         !sampling.repetition_penalties.defined() &&
         !sampling.filter_mask.defined() && !sampling.filter_bitmask.defined();
}

void register_xllm_runtime_module(py::module_& m) {
  m.attr("platform") = Platform::type_str();
  py::class_<WeightStreamRuntime, std::shared_ptr<WeightStreamRuntime>>(
      m, "WeightStreamRuntime")
      .def("append_layer", &WeightStreamRuntime::append_layer)
      .def("layer_weights", &WeightStreamRuntime::layer_weights);
  py::class_<WeightStreamSynchronizer,
             std::shared_ptr<WeightStreamSynchronizer>>(
      m, "WeightStreamSynchronizer")
      .def("wait_layer",
           &WeightStreamSynchronizer::wait_layer,
           py::call_guard<py::gil_scoped_release>())
      .def("record_layer",
           &WeightStreamSynchronizer::record_layer,
           py::call_guard<py::gil_scoped_release>());
  py::class_<SamplingParameters>(m, "SamplingParameters")
      .def_property_readonly(/*name=*/"sampling_mode",
                             [](const SamplingParameters& params) {
                               return static_cast<int>(params.sampling_mode);
                             })
      .def_readonly("do_sample", &SamplingParameters::do_sample)
      .def_readonly("temperatures", &SamplingParameters::temperatures)
      .def_readwrite("selected_token_idxes",
                     &SamplingParameters::selected_token_idxes)
      .def_readwrite("sample_idxes", &SamplingParameters::sample_idxes)
      .def_readwrite("logprobs", &SamplingParameters::logprobs)
      .def_readwrite("max_top_logprobs", &SamplingParameters::max_top_logprobs)
      .def_readwrite("use_beam_search", &SamplingParameters::use_beam_search);
  py::class_<ModelSamplingInput, std::shared_ptr<ModelSamplingInput>>(
      m, "ModelSamplingInput")
      .def(py::init<const ModelSamplingInput&>())
      .def_readwrite("parameters", &ModelSamplingInput::parameters)
      .def_readonly("return_confidence", &ModelSamplingInput::return_confidence)
      .def_readonly("gumbel_noise", &ModelSamplingInput::gumbel_noise)
      .def_readonly(/*name=*/"return_draft_logits",
                    &ModelSamplingInput::return_draft_logits)
      .def_property_readonly("is_unconstrained_greedy",
                             &is_unconstrained_greedy);
  m.def("sampling_parameters_to",
        [](const SamplingParameters& parameters, const torch::Tensor& logits) {
          return parameters.to(logits.device(), logits.scalar_type());
        });
  m.def("sample_logits",
        [](torch::Tensor logits, const ModelSamplingInput& input) -> py::tuple {
          SampleOutput output;
          {
            py::gil_scoped_release release;
            if (is_unconstrained_greedy(input)) {
              output.next_tokens =
                  greedy_sample(logits).to(/*dtype=*/torch::kLong);
            } else {
              auto sampling = input.parameters;
              sampling.filter_mask = torch::Tensor();
              sampling.filter_bitmask = torch::Tensor();
              output = sample(logits, sampling);
            }
          }
          return py::make_tuple(
              output.next_tokens,
              optional_tensor(input.return_draft_logits ? logits
                                                        : torch::Tensor()));
        });
  register_attention_metadata_views(m);
  register_input_batch_metadata_view(m);
  py::class_<LayerSynchronizer, std::shared_ptr<LayerSynchronizer>>(
      m, "LayerLoadSynchronizer")
      .def(
          "synchronize_layer",
          [](LayerSynchronizer& self, int64_t event_index) {
            CHECK_GE(event_index, 0);
            CHECK_LT(static_cast<uint64_t>(event_index), self.size());
            return self.synchronize_layer(event_index);
          },
          py::call_guard<py::gil_scoped_release>())
      .def("size", &LayerSynchronizer::size);

  // Every collective below returns `None` when no PyCausalLM instance owns the
  // calling thread, so the Python layer can fall back to its explicitly
  // initialized process group. Returning the input tensor instead would make a
  // collective that never ran look like a successful result.
  m.def("tp_all_reduce", [](torch::Tensor tensor) -> py::object {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return py::none();
    }
    py_causal_lm->tp_all_reduce(tensor);
    return py::cast(tensor);
  });
  m.def("tp_all_gather", [](torch::Tensor tensor, int64_t dim) -> py::object {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return py::none();
    }
    return py::cast(py_causal_lm->tp_all_gather(tensor, dim));
  });
  m.def("tp_all_to_all",
        [](const torch::Tensor& tensor, int64_t world_size) -> py::object {
          PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
          if (py_causal_lm == nullptr) {
            // No native group is owned by this thread. Let Python select its
            // explicitly initialized process group without attempting an
            // exchange.
            return py::none();
          }
          return py::cast(py_causal_lm->tp_all_to_all(tensor, world_size));
        });
  m.def("dp_all_gather",
        [](torch::Tensor tensor,
           const std::vector<int32_t>& execution_token_counts) -> py::object {
          PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
          if (py_causal_lm == nullptr) {
            return py::none();
          }
          return py::cast(
              py_causal_lm->dp_all_gather(tensor, execution_token_counts));
        });
  m.def("moe_tp_all_reduce", [](torch::Tensor tensor) -> py::object {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return py::none();
    }
    py_causal_lm->moe_tp_all_reduce(tensor);
    return py::cast(tensor);
  });
  m.def("moe_ep_all_reduce", [](torch::Tensor tensor) -> py::object {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return py::none();
    }
    py_causal_lm->moe_ep_all_reduce(tensor);
    return py::cast(tensor);
  });
  // The C++ side owns the MoE EP process group on the V4-family Python path
  // (they manage their own TP/moe_tp/EP splits), so expose its HCCL
  // communicator name for the MC2 guard. An empty string means unavailable.
  m.def("moe_ep_comm_name", []() {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return std::string();
    }
    return py_causal_lm->moe_ep_comm_name();
  });
  // The MC2 dispatch/combine kernels take this rank as ``ep_rank_id``. The
  // V4-family Python models own their EP split in C++, so expose the native
  // rank; a host without an active instance reads as the single-replica 0.
  m.def("moe_ep_rank", []() -> int64_t {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    if (py_causal_lm == nullptr) {
      return 0;
    }
    return py_causal_lm->moe_ep_rank();
  });
  m.def("eplb_batch_isend_irecv",
        [](py::list operation_types, py::list tensors, py::list remote_ranks) {
          PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
          CHECK(py_causal_lm != nullptr)
              << "EPLB P2P transfer requires an active PyCausalLM.";
          py_causal_lm->eplb_batch_isend_irecv(
              operation_types, tensors, remote_ranks);
        });
  m.def("eplb_wait_batch_isend_irecv", []() {
    PyCausalLM* py_causal_lm = PyCausalLM::active_instance();
    CHECK(py_causal_lm != nullptr)
        << "EPLB P2P transfer requires an active PyCausalLM.";
    py_causal_lm->eplb_wait_batch_isend_irecv();
  });

#if defined(USE_NPU) || defined(USE_MUSA)
  py::class_<DeviceCaptureGuard>(m, "DeviceCaptureGuard")
      .def(py::init<c10::DeviceIndex>())
      .def("__enter__",
           &DeviceCaptureGuard::acquire,
           py::call_guard<py::gil_scoped_release>())
      .def("__exit__",
           [](DeviceCaptureGuard& guard,
              const py::object&,
              const py::object&,
              const py::object&) { guard.release(); });
#endif
#if defined(USE_NPU)
  m.def("is_ascend_a3", &kernel::npu::is_ascend_a3);
  m.def("supports_expert_bmm_nz", [] {
    using kernel::npu::aclnn::detail::get_op_api_func_addr;
    return kernel::npu::is_ascend_a3() &&
           get_op_api_func_addr("aclnnBatchMatMulWeightNzGetWorkspaceSize") &&
           get_op_api_func_addr("aclnnBatchMatMulWeightNz");
  });
  py::class_<NPULayerSynchronizerImpl,
             std::shared_ptr<NPULayerSynchronizerImpl>>(m, "LayerSynchronizer")
      .def("record_event",
           [](NPULayerSynchronizerImpl& self, int64_t layer_id) {
             int32_t device_id = static_cast<int32_t>(
                 c10_npu::getCurrentNPUStream().device_index());
             return self.record_event(layer_id, device_id);
           });
#elif defined(USE_MUSA)
  py::class_<MUSALayerSynchronizer, std::shared_ptr<MUSALayerSynchronizer>>(
      m, "LayerSynchronizer")
      .def("record_event", [](MUSALayerSynchronizer& self, int64_t layer_id) {
        const int32_t device_id = static_cast<int32_t>(
            c10::musa::getCurrentMUSAStream().device_index());
        return self.record_current(layer_id, device_id);
      });
#endif
}

}  // namespace

void ensure_xllm_runtime_module() {
  CHECK(Py_IsInitialized())
      << "Python must be initialized before binding xllm_runtime";
  py::gil_scoped_acquire gil;
  py::dict modules = py::module_::import("sys").attr("modules");
  const py::str module_name("xllm_runtime");
  if (modules.contains(module_name)) {
    return;
  }

  py::object module_object =
      py::module_::import("types").attr("ModuleType")(module_name);
  py::module_ module = py::reinterpret_borrow<py::module_>(module_object);
  register_xllm_runtime_module(module);
  modules[module_name] = module;
}

}  // namespace xllm
