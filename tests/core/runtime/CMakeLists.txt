include(cc_test)

if(USE_MUSA)
  cc_test(
    NAME musa_graph_executor_test
    SRCS musa_graph_executor_test.cpp
    DEPS :runtime :cuda_kernels :platform :config torch_musa GTest::gtest_main glog::glog
    RUN_SERIAL
  )
  target_link_libraries(musa_graph_executor_test PRIVATE
    "$<LINK_GROUP:RESCAN,platform,config,util>")
endif()

# The host descriptor codec and admission classification need no device setup.
# Keep their regressions separate from process-global NPU test initialization.
cc_test(
  NAME constraint_snapshot_transport_test
  CPU_ONLY
  SRCS constraint_snapshot_transport_test.cpp
  DEPS :runtime :scheduler :config GTest::gtest_main
)
target_link_libraries(constraint_snapshot_transport_test PRIVATE
  Python::Python
  $<$<BOOL:${USE_NPU}>:torch_npu>
  $<$<BOOL:${USE_NPU}>:torch_python>
  $<$<BOOL:${USE_NPU}>:ascendcl>
  $<$<BOOL:${USE_NPU}>:hccl>
  $<$<BOOL:${USE_NPU}>:c_sec>
  $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME xservice_client_test
  CPU_ONLY
  SRCS xservice_client_test.cpp
  DEPS :runtime :config etcd_registry_fixture GTest::gtest_main
)
target_link_libraries(xservice_client_test PRIVATE
  Python::Python
  $<$<BOOL:${USE_NPU}>:torch_npu>
  $<$<BOOL:${USE_NPU}>:ascendcl>
  $<$<BOOL:${USE_NPU}>:hccl>
  $<$<BOOL:${USE_NPU}>:c_sec>
  $<$<BOOL:${USE_NPU}>:nnopbase>)

cc_test(
  NAME prefill_layerwise_eligibility_test
  CPU_ONLY
  SRCS prefill_layerwise_eligibility_test.cpp
  DEPS :runtime GTest::gtest_main
)

cc_test(
  NAME weight_streaming_eligibility_test
  CPU_ONLY
  SRCS weight_streaming_eligibility_test.cpp
  DEPS GTest::gtest_main
)
target_link_libraries(prefill_layerwise_eligibility_test PRIVATE
  Python::Python
  $<$<BOOL:${USE_NPU}>:torch_npu>
  $<$<BOOL:${USE_NPU}>:torch_python>
  $<$<BOOL:${USE_NPU}>:ascendcl>
  $<$<BOOL:${USE_NPU}>:hccl>
  $<$<BOOL:${USE_NPU}>:c_sec>
  $<$<BOOL:${USE_NPU}>:nnopbase>)

if(USE_NPU)
  cc_test(
    NAME py_runtime_module_test
    CPU_ONLY
    SRCS py_runtime_module_test.cpp
    DEPS :runtime :models :state_dict torch_python Python::Python GTest::gtest_main
    ENVIRONMENT "TORCH_DEVICE_BACKEND_AUTOLOAD=0;PYTHONPATH=${PROJECT_SOURCE_DIR}:$ENV{PYTHONPATH}"
  )
  target_link_libraries(py_runtime_module_test PRIVATE
    torch_npu ascendcl hccl c_sec nnopbase)
  target_link_options(py_runtime_module_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")
endif()

cc_test(
  NAME
    dit_executor_test
  CPU_ONLY
  SRCS
    dit_executor_test.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/runtime/dit_executor.cpp
  DEPS
    :batch
    :common
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    encoder_executor_test
  TIMEOUT 60
  CPU_ONLY
  SRCS
    encoder_executor_test.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/runtime/encoder_executor.cpp
  DEPS
    :request
    :multimodal
    :encoder_cache
    :platform
    :util
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    draft_model_config_test
  CPU_ONLY
  SRCS
    draft_model_config_test.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/framework/speculative/draft_config.cpp
  DEPS
    :util
    :platform
    :config
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    dflash_context_positions_test
  CPU_ONLY
  SRCS
    dflash_context_positions_test.cpp
  DEPS
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    forward_output_test
  CPU_ONLY
  SRCS
    forward_output_test.cpp
  DEPS
    torch
    proto::xllm_proto
    GTest::gtest_main
)

cc_test(
  NAME
    acl_graph_bucket_policy_test
  CPU_ONLY
  SRCS
    acl_graph_bucket_policy_test.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/runtime/decode_graph_bucket.cpp
    ${PROJECT_SOURCE_DIR}/xllm/core/scheduler/profile/decode_graph_warmup_plan.cpp
  DEPS
    :config
    :platform
    GTest::gtest_main
)

if(USE_NPU OR USE_MUSA)
  cc_test(
    NAME llm_worker_output_test
    SRCS llm_worker_output_test.cpp
    DEPS :runtime :models :batch :block :platform GTest::gtest_main
  )
  if(USE_NPU)
    target_link_libraries(llm_worker_output_test PRIVATE
      torch_npu torch_python Python::Python ascendcl hccl c_sec nnopbase)
    target_link_options(llm_worker_output_test PRIVATE
      "-Wl,--whole-archive"
      "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
      "-Wl,--no-whole-archive")
  endif()
endif()

if(USE_NPU)
  cc_test(
    NAME dspark_decode_step_test
    SRCS dspark_decode_step_test.cpp
    DEPS :runtime :models :batch :block :platform GTest::gtest_main
  )
  target_compile_definitions(dspark_decode_step_test PRIVATE
    XLLM_RUNTIME_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(dspark_decode_step_test PRIVATE
    torch_npu torch_python Python::Python ascendcl hccl c_sec nnopbase)
  target_link_options(dspark_decode_step_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME dflash2_prelaunch_lifecycle_test
    RUN_SERIAL
    SRCS dflash2_prelaunch_lifecycle_test.cpp
    DEPS :runtime :models :batch :block :platform GTest::gtest_main
  )
  target_link_libraries(dflash2_prelaunch_lifecycle_test PRIVATE
    torch_npu torch_python Python::Python ascendcl hccl c_sec nnopbase)
  target_link_options(dflash2_prelaunch_lifecycle_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  # Isolate process-wide execution counters and the NPU worker lifecycle.
  cc_test(
    NAME vlm_execution_metrics_test
    SRCS vlm_execution_metrics_test.cpp
    DEPS :runtime :models :batch :block :platform GTest::gtest_main
  )
  target_link_libraries(vlm_execution_metrics_test PRIVATE
    torch_npu torch_python Python::Python ascendcl hccl c_sec nnopbase)
  target_link_options(vlm_execution_metrics_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      npu_linear_state_lifecycle_test
    SRCS
      npu_linear_state_lifecycle_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
  )
  target_link_libraries(npu_linear_state_lifecycle_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(npu_linear_state_lifecycle_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  cc_test(
    NAME
      acl_graph_executor_test
    SRCS
      acl_graph_executor_test.cpp
    DEPS
      :xllm_server
      :runtime
      :model_loader
      :batch
      :block
      :model
      :models
      :sampler
      :kv_cache
      GTest::gtest_main
      torch_npu
      atb_customize
  )
  target_link_libraries(acl_graph_executor_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(acl_graph_executor_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")

  # Every case in this target initializes logical NPU 0 in global SetUp.
  # Run each case alone so unrelated NPU tests do not compete for its context.
  cc_test(
    NAME
      acl_graph_task_update_test
    RUN_SERIAL
    SRCS
      acl_graph_task_update_test.cpp
    DEPS
      :xllm_server
      :runtime
      :model_loader
      :batch
      :block
      :model
      :models
      :sampler
      :kv_cache
      GTest::gtest_main
      torch_npu
      atb_customize
  )
  target_link_libraries(acl_graph_task_update_test
                        PRIVATE
                        torch_npu
                        ascendcl
                        hccl
                        c_sec
                        nnopbase)
  target_link_options(acl_graph_task_update_test PRIVATE
    "-Wl,--whole-archive"
    "${CMAKE_BINARY_DIR}/third_party/spdlog/libspdlog.a"
    "-Wl,--no-whole-archive")
endif()

cc_test(
  NAME
    worker_json_object_overlap_test
  CPU_ONLY
  SRCS
    worker_json_object_overlap_test.cpp
  DEPS
    :constraint
    GTest::gtest_main
)

if(USE_NPU OR USE_MLU)
  cc_test(
    NAME
      worker_hierarchy_kv_cache_transfer_test
    SRCS
      worker_hierarchy_kv_cache_transfer_test.cpp
    DEPS
      :runtime
      :kv_cache
      :platform
      GTest::gtest_main
  )
endif()

if(USE_MLU)
  # Fork before device initialization to test sampling on orthogonal TP/CP groups.
  cc_test(
    NAME vlm_worker_sampling_test
    SRCS vlm_worker_sampling_test.cpp
    DEPS :runtime :model_loader :platform :util :parallel_state
         GTest::gtest_main torch_mlu glog::glog
  )
  set_tests_properties(
    VlmWorkerSamplingTest.OverlapTokensAgreeAcrossTpAndCpAfterRngDiverges
    PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  # Fork ranks before device initialization to exercise real TP/DP/EP groups.
  cc_test(
    NAME
      deepseek_v41_dp_decode_test
    SRCS
      deepseek_v41_dp_decode_test.cpp
    DEPS
      :runtime
      :model_loader
      :platform
      :util
      :parallel_state
      GTest::gtest_main
      torch_mlu
      glog::glog
  )

  cc_test(
    NAME deepseek_v41_vlm_graph_test
    SRCS deepseek_v41_vlm_graph_test.cpp
    DEPS :runtime :model_loader :tests_utils :platform
         GTest::gtest_main torch_mlu
  )
  cc_test(
    NAME
      deepseek_v41_dspark_graph_test
    SRCS
      deepseek_v41_dspark_graph_test.cpp
    DEPS
      :runtime
      :model_loader
      :tests_utils
      :platform
      GTest::gtest_main
      torch_mlu
  )

  cc_test(
    NAME
      mlu_dflash2_sampling_test
    SRCS
      mlu_dflash2_sampling_test.cpp
    DEPS
      :runtime
      :platform
      GTest::gtest_main
      torch_mlu
  )

  cc_test(
    NAME
      mlu_graph_executor_test
    SRCS
      mlu_graph_executor_test.cpp
      mlu_graph_planner_test.cpp
      mlu_linear_state_restore_worker_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
      torch_mlu
  )

  # Forked ranks select separate logical MLUs before creating a real CNCL group.
  cc_test(
    NAME
      mlu_graph_dp_collective_test
    SRCS
      mlu_graph_dp_collective_test.cpp
    DEPS
      :profile
      :distributed_runtime
      :runtime
      :parallel_state
      :model_loader
      :batch
      :kv_cache
      :platform
      :util
      GTest::gtest_main
      torch_mlu
      glog::glog
  )
  set_tests_properties(
    MluGraphDpCollectiveTest.DecodeRanksAgreeOnCaptureReplayAndFallback
    MluGraphDpCollectiveTest.MtpRanksAgreeOnSchemaAndCacheActions
    MluGraphDpCollectiveTest.EightRanksReplayConfiguredDecodeRequestBuckets
    MluGraphDpCollectiveTest.EightRanksReplayDsparkRequestBuckets
    MluGraphDpCollectiveTest.VlmRanksAgreeOnCaptureReplayAndFallback
    PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
endif()

if(USE_NPU OR USE_MLU)
  cc_test(
    NAME
      mtp_host_offload_test
    SRCS
      mtp_host_offload_test.cpp
    DEPS
      :runtime
      :model_loader
      :batch
      :kv_cache
      :platform
      GTest::gtest_main
  )
  if(USE_MLU)
    target_link_libraries(mtp_host_offload_test PRIVATE torch_mlu)
  endif()
endif()

if(USE_CUDA)
  cc_test(
    NAME
      cuda_graph_executor_test
    SRCS
      cuda_graph_executor_test.cpp
    DEPS
      :config
      :runtime
      :cuda_layers
      :batch
      :block
      :kv_cache
      :kernels
      GTest::gtest_main
      torch
  )
endif()

if(USE_DCU)
  cc_test(
    NAME
      dcu_graph_executor_test
    SRCS
      dcu_graph_executor_test.cpp
    DEPS
      :runtime
      :batch
      :block
      :kv_cache
      :kernels
      GTest::gtest_main
      torch
      hip::host
  )
endif()

cc_test(
  NAME provider_contract_test
  CPU_ONLY
  SRCS provider_contract_test.cpp
  DEPS :provider_contract :block :config :runtime GTest::gtest_main
)

cc_test(
  NAME embedding_delivery_manager_test
  TIMEOUT 60
  CPU_ONLY
  SRCS embedding_delivery_manager_test.cpp
  DEPS :embedding_delivery_manager :platform :util brpc torch GTest::gtest_main
)
