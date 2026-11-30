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

#include "dit_collective_communicator.h"

#include "mapping_npu.h"

#if defined(USE_NPU)
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>

#include "npu_process_group.h"
#elif defined(USE_MLU)
#include "mlu_process_group.h"
#elif defined(USE_CUDA) || defined(USE_DCU)
#include "cuda_process_group.h"
#elif defined(USE_ILU)
#include "ilu_process_group.h"
#elif defined(USE_MUSA)
#include "musa_process_group.h"
#endif
#include "common/global_flags.h"
#include "parallel_args.h"
#include "platform/device.h"
#include "process_group.h"
#include "util/net.h"
namespace xllm {

#if defined(USE_NPU)
c10::intrusive_ptr<c10d::Store> dit_subgroup_store(
    const c10::intrusive_ptr<c10d::Store>& world_store,
    const std::string& group_type,
    int32_t group_id) {
  return c10::make_intrusive<c10d::PrefixStore>(
      "dit/" + group_type + "/" + std::to_string(group_id), world_store);
}
#endif

DiTCollectiveCommunicator::DiTCollectiveCommunicator(
    int32_t global_rank,
    int32_t world_size,
    int32_t dit_dp_size,
    int32_t dit_tp_size,
    int32_t dit_sp_size,
    int32_t dit_cfg_size,
    int32_t dit_vae_size,
    int32_t dit_text_encoder_tp_size,
    int32_t ep_size)
    : CollectiveCommunicatorBase(global_rank, world_size) {
  // An omitted cfg size arrives as -1 and means 1. Resolve it here so that
  // ParallelArgs and DiTMapping observe the same value; any other size is
  // validated by DiTMapping.
  const int32_t cfg_size = dit_cfg_size == -1 ? 1 : dit_cfg_size;
  parallel_args_ = std::make_unique<ParallelArgs>(global_rank,
                                                  world_size,
                                                  dit_dp_size,
                                                  dit_tp_size,
                                                  dit_sp_size,
                                                  cfg_size,
                                                  dit_vae_size,
                                                  dit_text_encoder_tp_size,
                                                  /*process_group=*/nullptr);
  parallel_args_->ep_size(ep_size);
  DiTMapping::Options dit_mapping_options;
  dit_mapping_options.dit_tp_size(dit_tp_size)
      .dit_sp_size(dit_sp_size)
      .dit_cfg_size(cfg_size)
      .dit_dp_size(dit_dp_size)
      .dit_vae_size(dit_vae_size)
      .dit_text_encoder_tp_size(dit_text_encoder_tp_size)
      .dit_ep_size(ep_size);
  dit_mapping_ = std::make_unique<DiTMapping>(
      world_size, global_rank, dit_mapping_options);
}

void DiTCollectiveCommunicator::create_process_groups(
    const std::string& master_addr,
    const torch::Device& device) {
  Device device_(device);
  device_.set_device();
  net::parse_host_port_from_addr(master_addr, host_, port_);

  ++port_;
#if defined(USE_NPU)
  world_store_ = create_tcp_store(host_, port_, global_rank_);
  process_group_ = std::make_unique<ProcessGroupImpl>(world_store_,
                                                      global_rank_,
                                                      world_size_,
                                                      std::vector<int32_t>{},
                                                      "world_group",
                                                      device);
#else
  process_group_ = create_process_group(global_rank_,
                                        world_size_,
                                        world_size_,
                                        port_,
                                        false,
                                        host_,
                                        "world_group",
                                        device);
#endif
  parallel_args_->process_group_ = process_group_.get();
  parallel_args_->python_rendezvous_host_ = host_;
  parallel_args_->python_rendezvous_port_ = port_;
  parallel_args_->dit_tp_group_ =
      create_process_group_by_type("tp", dit_tp_group_, device);
  parallel_args_->dit_sp_group_ =
      create_process_group_by_type("sp", dit_sp_group_, device);
  parallel_args_->dit_cfg_group_ =
      create_process_group_by_type("cfg", dit_cfg_group_, device);
  parallel_args_->dit_dp_group_ =
      create_process_group_by_type("dp", dit_dp_group_, device);
  parallel_args_->dit_vae_group_ =
      create_process_group_by_type("vae", dit_vae_group_, device);
  parallel_args_->dit_text_encoder_tp_group_ = create_process_group_by_type(
      "text_encoder_tp", dit_text_encoder_tp_group_, device);
  const auto& moe_tp_layout =
      dit_mapping_->get_parallel_info("moe_tp").rank_per_group();
  if (moe_tp_layout == dit_mapping_->get_parallel_info("tp").rank_per_group()) {
    parallel_args_->python_group_layouts_["dit_moe_tp"] = moe_tp_layout;
    parallel_args_->moe_tp_group_ = dit_tp_group_.get();
  } else {
    parallel_args_->moe_tp_group_ =
        create_process_group_by_type("moe_tp", dit_moe_tp_group_, device);
  }
  parallel_args_->dit_ep_group_ =
      create_process_group_by_type("ep", dit_ep_group_, device);
}

ProcessGroup* DiTCollectiveCommunicator::create_process_group_by_type(
    const std::string& group_type,
    std::unique_ptr<ProcessGroup>& member_group,
    const torch::Device& device) {
  if (dit_mapping_) {
    const auto& parallel_info = dit_mapping_->get_parallel_info(group_type);
    auto group_id = parallel_info.current_group_id();
    auto local_rank = parallel_info.rank();
    auto& rank_per_group = parallel_info.rank_per_group()[group_id];
    // Record singleton layouts too: an explicitly configured size-one group
    // must be distinguishable from missing communication metadata in Python.
    parallel_args_->python_group_layouts_["dit_" + group_type] =
        parallel_info.rank_per_group();
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
#if defined(USE_NPU)
    member_group = std::make_unique<ProcessGroupImpl>(
        dit_subgroup_store(world_store_, group_type, group_id),
        local_rank,
        world_size_,
        rank_per_group,
        group_type + "_group",
        device);
#else
    const auto group_size = parallel_info.group_size();
    const auto num_group = parallel_info.num_group();
    const int port_offset = group_id + 1;
    member_group = std::move(create_process_group(global_rank_,
                                                  local_rank,
                                                  rank_per_group,
                                                  world_size_,
                                                  group_size,
                                                  port_ + port_offset,
                                                  host_,
                                                  group_type + "_group",
                                                  device));
    port_ += num_group;
#endif
#else
    LOG(FATAL)
        << "create_process_group function is used by DiT models, since "
           "the DiT communication group "
        << "info have already been calculated by rank_generator, we only "
           "need to pass the "
        << "info to create the process groups. For any device that want "
           "to reuse the "
        << "function and dit process groups, please implement the "
           "corresponding "
        << "ProcessGroupImpl construct function. ";
#endif
  }
  return member_group.get();
}

const ParallelArgs* DiTCollectiveCommunicator::parallel_args() {
  return parallel_args_.get();
}

}  // namespace xllm
