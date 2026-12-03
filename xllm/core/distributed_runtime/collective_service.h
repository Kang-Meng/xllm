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

#pragma once

#if defined(USE_NPU)
#include <hccl/hccl.h>
#endif

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/macros.h"
#include "worker.pb.h"

namespace xllm {

class CollectiveService : public proto::Collective {
 public:
  CollectiveService(int dp_group_num,
                    int total_num,
                    int device_idx,
                    int32_t host_cache_dp_size = 0);
  virtual ~CollectiveService() = default;

  void Sync(::google::protobuf::RpcController* controller,
            const proto::AddressInfo* request,
            proto::CommUniqueIdList* response,
            ::google::protobuf::Closure* done) override;

  // wait all worker connected
  std::unordered_map<int32_t, std::string> wait();
  std::unordered_map<int32_t, std::string> wait(
      std::chrono::steady_clock::time_point deadline);

  std::vector<int32_t> host_cache_machines();

 private:
  DISALLOW_COPY_AND_ASSIGN(CollectiveService);

#if defined(USE_NPU)
  void to_proto_list(const std::vector<HcclRootInfo>& src,
                     proto::CommUniqueIdList* dst);
  void from_proto_list(const proto::CommUniqueIdList& src,
                       std::vector<HcclRootInfo>* dst);
#endif

 private:
  int32_t total_num_ = 0;
  int32_t host_cache_dp_size_ = 0;
#if defined(USE_NPU)
  std::vector<HcclRootInfo> root_infos_;
#endif
  std::mutex mutex_;
  std::condition_variable registration_changed_;
  std::unordered_map<int32_t, std::string> addrs_map_;
  std::unordered_map<int32_t, std::string> host_cache_domains_by_rank_;
  std::unordered_map<std::string, std::string> host_cache_domains_by_boot_id_;
  std::vector<int32_t> host_cache_machines_;
  std::string startup_error_;
};

}  // namespace xllm
