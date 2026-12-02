include(cc_test)

cc_test(
  NAME
    worker_prefetch_session_test
  CPU_ONLY
  SRCS
    worker_prefetch_session_test.cpp
  DEPS
    :worker_prefetch_session
    GTest::gtest_main
)

cc_test(
  NAME
    spawn_worker_protocol_test
  CPU_ONLY
  SRCS
    spawn_worker_protocol_test.cpp
  DEPS
    :config
    GTest::gtest_main
)

if(USE_NPU)
  cc_test(
    NAME
      worker_service_test
    SRCS
      worker_service_test.cpp
    DEPS
      :worker_service
      :runtime
      GTest::gtest_main
  )
  target_link_libraries(worker_service_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(worker_service_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")
endif()

cc_test(
  NAME llm_engine_host_transfer_test
  SRCS llm_engine_host_transfer_test.cpp comm_channel_failure_test.cpp
  DEPS :distributed_runtime :xllm_server :batch :block GTest::gtest_main
)
target_link_libraries(llm_engine_host_transfer_test PRIVATE
  :xllm_server :batch :block)

# Pins the decode admission failure status: only a structured-output
# constraint rebuild failure reports the permanent 422, every other nullptr
# path stays a generic 500. CPU_ONLY: no device or NPU runtime is needed; the
# shared registry fixture serves the etcd RPC boundary so the process-global
# XServiceClient can initialize without an external registry.
cc_test(
  NAME disagg_pd_service_impl_test
  CPU_ONLY
  SRCS disagg_pd_service_impl_test.cpp
  DEPS :distributed_runtime :scheduler :xllm_server :block :config
       etcd_registry_fixture GTest::gtest_main
)
target_link_libraries(disagg_pd_service_impl_test PRIVATE Python::Python)

cc_test(
  NAME vlm_engine_test
  CPU_ONLY
  SRCS vlm_engine_test.cpp
  DEPS :distributed_runtime :block :kv_cache :kv_cache_estimation :config
       GTest::gtest_main
)

cc_test(
  NAME embedding_receive_coordinator_test
  TIMEOUT 60
  CPU_ONLY
  SRCS embedding_receive_coordinator_test.cpp
  DEPS :distributed_runtime :runtime :worker_service :embedding_transfer :embedding_receive_pool :platform :util brpc torch GTest::gtest_main
)
