include(cc_test)
if(USE_NPU)
  cc_test(
    NAME weight_stream_runtime_test
    SRCS weight_stream_runtime_test.cpp
    DEPS :weight_stream_runtime torch_npu GTest::gtest_main
    RUN_SERIAL
  )
endif()
