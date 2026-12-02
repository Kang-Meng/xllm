# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(cc_library)
cc_library(
  NAME embedding_transfer
  HDRS embedding_transfer.h
  SRCS embedding_transfer.cpp
  DEPS :common :encoder_result :util torch absl::hash absl::time glog::glog proto::xllm_proto
)

cc_library(
  NAME embedding_receive_pool
  HDRS embedding_receive_pool.h
  SRCS embedding_receive_pool.cpp
  DEPS torch :encoder_result :embedding_transfer :platform :util glog::glog Threads::Threads absl::time
)

cc_library(
  NAME embedding_send_pool
  HDRS embedding_send_pool.h
  SRCS embedding_send_pool.cpp
  DEPS :encoder_result :multimodal :platform :util Folly::folly torch glog::glog
)

if(USE_NPU)
  cc_library(
    NAME mooncake_embedding_transfer
    HDRS mooncake_embedding_transfer.h
    SRCS mooncake_embedding_transfer.cpp
    DEPS
      :embedding_transfer
      :kv_cache_transfer
      transfer_engine
      torch_npu
  )
endif()

cc_library(
  NAME embedding_receive_state
  HDRS embedding_receive_state.h
  SRCS embedding_receive_state.cpp
  DEPS :common glog::glog
)
