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

include(cc_test)

cc_test(
  NAME embedding_receive_pool_test
  TIMEOUT 60
  CPU_ONLY
  SRCS embedding_receive_pool_test.cpp
  DEPS :embedding_receive_pool :platform :util torch GTest::gtest_main
)

cc_test(
  NAME embedding_transfer_proto_test
  TIMEOUT 60
  CPU_ONLY
  SRCS embedding_transfer_proto_test.cpp
  DEPS :embedding_transfer :platform :util torch GTest::gtest_main
)

if(USE_NPU)
  cc_test(
    NAME mooncake_embedding_transfer_test
    TIMEOUT 60
    SRCS mooncake_embedding_transfer_test.cpp
    DEPS :mooncake_embedding_transfer :platform :util :xllm_server GTest::gtest_main
  )
  if(TARGET mooncake_embedding_transfer_test)
    # The shared engine also links the KV transfer targets.
    target_link_libraries(mooncake_embedding_transfer_test PRIVATE
      "$<LINK_GROUP:RESCAN,xllm_server>")
  endif()
endif()
