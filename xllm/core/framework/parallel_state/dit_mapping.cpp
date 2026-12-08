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

#include "dit_mapping.h"

#include <glog/logging.h>

namespace xllm {

DiTMapping::DiTMapping(const int32_t world_size,
                       const int32_t rank,
                       const Options& options)
    : rank_(rank), options_(options), world_size_(world_size) {
  tp_.backend("hccl");
  sp_.backend("hccl");
  cfg_.backend("hccl");
  dp_.backend("hccl");
  vae_.backend("hccl");
  text_encoder_tp_.backend("hccl");
  ep_.backend("hccl");
  moe_tp_.backend("hccl");
  parse_parallel_info();
  validate();
  RankGenerator rank_generator(world_size);
  std::vector<int32_t> group_ranks = {
      tp_.group_size(), sp_.group_size(), cfg_.group_size(), dp_.group_size()};
  std::vector<std::string> group_order = {"tp", "sp", "cfg", "dp"};
  auto ranks_mapping =
      rank_generator.get_ranks_mapping(group_ranks, group_order);

  set_group_by_type(tp_, "tp", ranks_mapping.at("tp"));
  set_group_by_type(sp_, "sp", ranks_mapping.at("sp"));
  set_group_by_type(cfg_, "cfg", ranks_mapping.at("cfg"));
  set_group_by_type(dp_, "dp", ranks_mapping.at("dp"));

  std::vector<int32_t> vae_group_ranks = {vae_.group_size()};
  std::vector<std::string> vae_group_order = {"vae"};
  auto ranks_mapping_vae =
      rank_generator.get_ranks_mapping(vae_group_ranks, vae_group_order);
  set_group_by_type(vae_, "vae", ranks_mapping_vae.at("vae"));

  std::vector<int32_t> text_encoder_tp_group_ranks = {
      text_encoder_tp_.group_size()};
  std::vector<std::string> text_encoder_tp_group_order = {"text_encoder_tp"};
  auto ranks_mapping_text_encoder_tp = rank_generator.get_ranks_mapping(
      text_encoder_tp_group_ranks, text_encoder_tp_group_order);
  set_group_by_type(text_encoder_tp_,
                    "text_encoder_tp",
                    ranks_mapping_text_encoder_tp.at("text_encoder_tp"));

  // MoE TP and EP partition each CFG group independently of attention TP/SP.
  // Pure SP and data parallelism with EP=1 keep complete expert weights.
  const int32_t ep_size = ep_.group_size();
  const int32_t cfg_size = cfg_.group_size();
  const bool pure_sp = ep_size == 1 && tp_.group_size() == 1 &&
                       sp_.group_size() > 1 && dp_.group_size() == 1;
  if ((ep_size > 1 || dp_.group_size() == 1) && !pure_sp) {
    CHECK_EQ(world_size_ % (cfg_size * ep_size), 0)
        << "world_size must be divisible by cfg * ep_size. world_size="
        << world_size_ << " cfg=" << cfg_size << " ep_size=" << ep_size;
    const int32_t moe_tp_size = world_size_ / cfg_size / ep_size;
    moe_tp_.group_size(moe_tp_size);
    std::vector<int32_t> moe_ranks = {moe_tp_size, ep_size, cfg_size};
    std::vector<std::string> moe_order = {"moe_tp", "ep", "cfg"};
    auto moe_mapping = rank_generator.get_ranks_mapping(moe_ranks, moe_order);
    set_group_by_type(moe_tp_, "moe_tp", moe_mapping.at("moe_tp"));
    set_group_by_type(ep_, "ep", moe_mapping.at("ep"));
    CHECK(moe_mapping.at("cfg") == cfg_.rank_per_group())
        << "MoE cfg axis does not match dit_cfg. dp must be 1 so both cfg "
           "strides equal world/cfg.";
    LOG(INFO) << "DiT MoE mesh cfg=" << cfg_size << " ep=" << ep_size
              << " moe_tp=" << moe_tp_size;
  } else {
    moe_tp_.group_size(1);
    std::vector<int32_t> moe_tp_ranks = {1};
    std::vector<std::string> moe_tp_order = {"moe_tp"};
    auto moe_tp_mapping =
        rank_generator.get_ranks_mapping(moe_tp_ranks, moe_tp_order);
    std::vector<int32_t> ep_ranks = {1};
    std::vector<std::string> ep_order = {"ep"};
    auto ep_mapping = rank_generator.get_ranks_mapping(ep_ranks, ep_order);
    set_group_by_type(moe_tp_, "moe_tp", moe_tp_mapping.at("moe_tp"));
    set_group_by_type(ep_, "ep", ep_mapping.at("ep"));
  }
}

void DiTMapping::parse_parallel_info() {
  if (options_.dit_tp_size() != -1) {
    tp_.group_size(options_.dit_tp_size());
  }
  if (options_.dit_sp_size() != -1) {
    sp_.group_size(options_.dit_sp_size());
  }
  if (options_.dit_cfg_size() != -1) {
    cfg_.group_size(options_.dit_cfg_size());
  }
  if (options_.dit_dp_size() != -1) {
    dp_.group_size(options_.dit_dp_size());
  }
  if (options_.dit_vae_size() != -1) {
    vae_.group_size(options_.dit_vae_size());
  }
  if (options_.dit_text_encoder_tp_size() != -1) {
    text_encoder_tp_.group_size(options_.dit_text_encoder_tp_size());
  }
  if (options_.dit_ep_size() != -1) {
    ep_.group_size(options_.dit_ep_size());
  }
}

void DiTMapping::validate() {
  CHECK(cfg_.group_size() * tp_.group_size() * sp_.group_size() *
            dp_.group_size() ==
        world_size_)
      << "World size must equal to cfg_size * tp_size * sp_size. "
         "cfg_size is " +
             std::to_string(cfg_.group_size()) +
             ". "
             "tp_size is " +
             std::to_string(tp_.group_size()) +
             ". "
             "sp_size is " +
             std::to_string(sp_.group_size()) +
             ". "
             "dp_size is " +
             std::to_string(dp_.group_size()) +
             ". "
             "world_size is " +
             std::to_string(world_size_) +
             ". "
             "Please check `cfg`, `tp`, `sp`, `dp` and `world_size`.";

  CHECK(cfg_.group_size() == 1 || cfg_.group_size() == 2)
      << "cfg_size must be 1 or 2, got " << cfg_.group_size();

  CHECK(ep_.group_size() >= 1)
      << "ep_size must be >= 1, got " << ep_.group_size();

  CHECK(vae_.group_size() <= world_size_)
      << "vae_size could not greater than world_size. "
         "vae_size is " +
             std::to_string(vae_.group_size()) + ", world_size is " +
             std::to_string(world_size_) +
             ". Please check `vae` and 'world_size'.";

  CHECK(world_size_ % vae_.group_size() == 0)
      << "world_size could not be divided by vae_size. "
         "vae_size is " +
             std::to_string(vae_.group_size()) + ", world_size is " +
             std::to_string(world_size_) +
             ". Please check `vae` and 'world_size'.";

  CHECK(text_encoder_tp_.group_size() >= 1 &&
        text_encoder_tp_.group_size() <= world_size_)
      << "text_encoder_tp_size must be between 1 and world_size. "
         "text_encoder_tp_size is " +
             std::to_string(text_encoder_tp_.group_size()) +
             ", world_size is " + std::to_string(world_size_) +
             ". Please check `text_encoder_tp_size` and 'world_size'.";

  CHECK(world_size_ % text_encoder_tp_.group_size() == 0)
      << "world_size could not be divided by text_encoder_tp_size. "
         "text_encoder_tp_size is " +
             std::to_string(text_encoder_tp_.group_size()) +
             ", world_size is " + std::to_string(world_size_) +
             ". Please check `text_encoder_tp_size` and 'world_size'.";
}

void DiTMapping::set_group_by_type(
    ParallelInfo& parallel_info,
    const std::string& group_type,
    const std::vector<std::vector<int32_t>>& rank_per_group) {
  parallel_info.rank_per_group(rank_per_group);
  auto group_size = rank_per_group[0].size();
  parallel_info.num_group(world_size_ / group_size);
  auto [current_group_id, local_rank] =
      get_current_group_id(rank_per_group, rank_);
  CHECK(current_group_id >= 0 && local_rank >= 0)
      << "Failed to get current group id : " << current_group_id
      << " local_rank " << local_rank;
  parallel_info.current_group_id(current_group_id);
  parallel_info.rank(local_rank);
}

std::tuple<int32_t, int32_t> DiTMapping::get_current_group_id(
    const std::vector<std::vector<int32_t>>& rank_per_group,
    int32_t target_rank_id) {
  for (int32_t idx = 0; idx < rank_per_group.size(); ++idx) {
    const auto& group = rank_per_group[idx];
    auto it = std::find(group.begin(), group.end(), target_rank_id);
    if (it != group.end()) {
      return std::make_tuple(idx, std::distance(group.begin(), it));
    }
  }
  return std::make_tuple(-1, -1);
}

const ParallelInfo& DiTMapping::get_parallel_info(
    const std::string& group_type) const {
  if (group_type == "tp") {
    return tp_;
  } else if (group_type == "sp") {
    return sp_;
  } else if (group_type == "cfg") {
    return cfg_;
  } else if (group_type == "dp") {
    return dp_;
  } else if (group_type == "vae") {
    return vae_;
  } else if (group_type == "text_encoder_tp") {
    return text_encoder_tp_;
  } else if (group_type == "ep") {
    return ep_;
  } else if (group_type == "moe_tp") {
    return moe_tp_;
  } else {
    LOG(FATAL) << "get unexpected group_type: " << group_type;
  }
}

nlohmann::json DiTMapping::to_json() {
  nlohmann::json data;

  data["sp_size"] = options_.dit_sp_size();
  data["tp_size"] = options_.dit_tp_size();
  data["cfg_size"] = options_.dit_cfg_size();
  data["text_encoder_tp_size"] = options_.dit_text_encoder_tp_size();
  data["world_size"] = world_size_;
  data["rank"] = rank_;
  data["sp"] = sp_.to_json();
  data["tp"] = tp_.to_json();
  data["cfg"] = cfg_.to_json();
  data["dp"] = dp_.to_json();
  data["vae"] = vae_.to_json();
  data["text_encoder_tp"] = text_encoder_tp_.to_json();
  data["ep_size"] = ep_.group_size();
  data["moe_tp_size"] = moe_tp_.group_size();
  data["ep"] = ep_.to_json();
  data["moe_tp"] = moe_tp_.to_json();
  return data;
}

}  // namespace xllm
