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

#include "collective_service.h"

#include <brpc/closure_guard.h>
#include <glog/logging.h>

#include <chrono>
#include <sstream>
#include <vector>

#include "core/framework/config/service_config.h"
namespace xllm {

CollectiveService::CollectiveService(int dp_group_num,
                                     int total_num,
                                     int device_idx,
                                     int32_t host_cache_dp_size)
    : total_num_(total_num), host_cache_dp_size_(host_cache_dp_size) {
#if defined(USE_NPU)
  root_infos_.reserve(dp_group_num + 1);
  for (size_t i = 0; i < (dp_group_num + 1); ++i) {
    HcclRootInfo root_info;
    auto error = aclrtSetDevice(device_idx);
    CHECK_EQ(error, ACL_SUCCESS)
        << "ACL set device id " << device_idx << " failed. Error : " << error;
    auto status = HcclGetRootInfo(&root_info);
    CHECK_EQ(status, HCCL_SUCCESS) << "HCCL get root info failed.";
    root_infos_.push_back(root_info);
  }
#endif
}

void CollectiveService::Sync(::google::protobuf::RpcController* /*controller*/,
                             const proto::AddressInfo* request,
                             proto::CommUniqueIdList* response,
                             ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  const int32_t global_rank = request->global_rank();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (startup_error_.empty()) {
      if (global_rank < 0 || global_rank >= total_num_ ||
          request->address().empty()) {
        startup_error_ = "Invalid worker registration for rank " +
                         std::to_string(global_rank);
      } else if (host_cache_dp_size_ > 0) {
        const std::string& domain = request->host_cache_shm_domain();
        const size_t separator = domain.find(':');
        if (separator == std::string::npos || separator == 0) {
          startup_error_ = "Invalid Host cache placement for rank " +
                           std::to_string(global_rank);
        } else {
          const auto rank_entry =
              host_cache_domains_by_rank_.try_emplace(global_rank, domain)
                  .first;
          const auto boot_entry =
              host_cache_domains_by_boot_id_
                  .try_emplace(domain.substr(0, separator), domain)
                  .first;
          if (rank_entry->second != domain || boot_entry->second != domain) {
            startup_error_ =
                "Host cache ranks on the same physical machine "
                "must share the same /dev/shm";
          }
        }
      }
    }
    if (!startup_error_.empty()) {
      response->set_startup_error(startup_error_);
      registration_changed_.notify_all();
      return;
    }
    const auto entry =
        addrs_map_.try_emplace(global_rank, request->address()).first;
    if (entry->second != request->address()) {
      startup_error_ = "Conflicting worker registration for rank " +
                       std::to_string(global_rank);
      response->set_startup_error(startup_error_);
      registration_changed_.notify_all();
      return;
    }
    const bool ready = addrs_map_.size() == total_num_;
    if (ready && host_cache_dp_size_ > 0 && host_cache_machines_.empty()) {
      const int32_t dp_width = total_num_ / host_cache_dp_size_;
      CHECK_GT(dp_width, 0);
      CHECK_EQ(total_num_ % host_cache_dp_size_, 0);
      for (int32_t rank = 0; rank < total_num_; ++rank) {
        if (host_cache_domains_by_rank_.at(rank) !=
            host_cache_domains_by_rank_.at(rank / dp_width * dp_width)) {
          startup_error_ = "Shared Host cache requires each DP on one machine";
          response->set_startup_error(startup_error_);
          registration_changed_.notify_all();
          return;
        }
      }
      std::unordered_map<std::string, int32_t> machine_by_domain;
      host_cache_machines_.reserve(total_num_);
      for (int32_t rank = 0; rank < total_num_; ++rank) {
        const auto entry =
            machine_by_domain
                .try_emplace(host_cache_domains_by_rank_.at(rank),
                             machine_by_domain.size())
                .first;
        host_cache_machines_.emplace_back(entry->second);
      }
    }
    response->set_host_cache_topology_ready(ready);
    if (ready) {
      registration_changed_.notify_all();
    }
  }
#if defined(USE_NPU)
  to_proto_list(root_infos_, response);
#endif
}

std::unordered_map<int32_t, std::string> CollectiveService::wait() {
  return wait(std::chrono::steady_clock::now() +
              ServiceConfig::get_instance().worker_startup_timeout());
}

std::unordered_map<int32_t, std::string> CollectiveService::wait(
    std::chrono::steady_clock::time_point deadline) {
  std::unique_lock<std::mutex> lock(mutex_);
  const bool finished =
      registration_changed_.wait_until(lock, deadline, [this]() {
        return addrs_map_.size() == total_num_ || !startup_error_.empty();
      });
  CHECK(startup_error_.empty()) << startup_error_;
  if (!finished) {
    std::ostringstream missing;
    for (int32_t rank = 0; rank < total_num_; ++rank) {
      if (!addrs_map_.contains(rank)) {
        missing << ' ' << rank;
      }
    }
    LOG(FATAL) << "Worker registration timed out. Missing global ranks:"
               << missing.str();
  }
  return addrs_map_;
}

std::vector<int32_t> CollectiveService::host_cache_machines() {
  std::lock_guard<std::mutex> lock(mutex_);
  return host_cache_machines_;
}

#if defined(USE_NPU)
void CollectiveService::to_proto_list(const std::vector<HcclRootInfo>& src,
                                      proto::CommUniqueIdList* dst) {
  for (const auto& id : src) {
    proto::CommUniqueId* protoId = dst->add_comm_unique_ids();
    protoId->set_comm_unique_id(id.internal, sizeof(id.internal));
  }
}

void CollectiveService::from_proto_list(const proto::CommUniqueIdList& src,
                                        std::vector<HcclRootInfo>* dst) {
  dst->clear();
  for (const auto& protoId : src.comm_unique_ids()) {
    HcclRootInfo id;
    std::memcpy(
        id.internal, protoId.comm_unique_id().data(), sizeof(id.internal));
    dst->push_back(id);
  }
}
#endif

}  // namespace xllm
