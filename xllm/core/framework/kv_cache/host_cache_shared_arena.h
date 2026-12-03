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

#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xllm {

class HostCacheSharedArena final {
 public:
  HostCacheSharedArena(std::string instance_key,
                       int32_t local_rank,
                       int32_t local_world_size,
                       size_t bytes,
                       std::string layout_signature);
  ~HostCacheSharedArena();

  HostCacheSharedArena(const HostCacheSharedArena&) = delete;
  HostCacheSharedArena& operator=(const HostCacheSharedArena&) = delete;

  static size_t allocation_bytes(const std::vector<int64_t>& dims,
                                 torch::ScalarType dtype);
  // Returns SIZE_MAX if the product or its page alignment overflows.
  static size_t allocation_bytes(size_t bytes_per_block, size_t blocks);
  static size_t tensor_bytes(const std::vector<int64_t>& dims,
                             torch::ScalarType dtype);
  size_t payload_bytes() const noexcept { return payload_bytes_; }
  torch::Tensor allocate(const std::vector<int64_t>& dims,
                         torch::ScalarType dtype);

 private:
  std::string shm_name_;
  int32_t local_rank_ = 0;
  size_t payload_bytes_ = 0;
  size_t offset_ = 0;
  size_t mapping_bytes_ = 0;
  int fd_ = -1;
  void* mapping_ = nullptr;
  void* payload_ = nullptr;
};

}  // namespace xllm
