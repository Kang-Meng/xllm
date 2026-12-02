include(cc_test)

add_subdirectory(dcp)

cc_test(
  NAME replace_token_test
  SRCS replace_token_test.cpp
  DEPS xllm::mlu_ops torch GTest::gtest_main
)

cc_test(
  NAME random_sample_test
  SRCS random_sample_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt GTest::gtest_main
)

cc_test(
  NAME rejection_sample_test
  SRCS rejection_sample_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu GTest::gtest_main
)

get_filename_component(_xllm_build_import_root
  "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}" DIRECTORY)

cc_test(
  NAME
    causal_conv1d_prefill_state_test
  SRCS
    causal_conv1d_prefill_state_test.cpp
  DEPS
    :mlu_kernels
    :platform
    glog::glog
    torch
    GTest::gtest_main
  ENVIRONMENT
    "PYTHONPATH=${_xllm_build_import_root}:$ENV{PYTHONPATH}"
)

cc_test(
  NAME
    pack_cache_blocks_test
  SRCS
    pack_cache_blocks_test.cpp
  DEPS
    :mlu_kernels
    torch
    GTest::gtest_main
)

cc_test(
  NAME
    fused_moe_clamp_mlu_test
  SRCS
    fused_moe_clamp_test.cpp
  DEPS
    :mlu_kernels
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME fused_mhc_pre_mlu_test
  SRCS fused_mhc_pre_test.cpp
  DEPS :mlu_kernels torch glog::glog GTest::gtest_main
)

cc_test(
  NAME
    fused_mhc_delayed_pre_mlu_test
  SRCS
    fused_mhc_delayed_pre_test.cpp
  DEPS
    :mlu_kernels
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    scaled_quantize_mlu_test
  SRCS
    scaled_quantize_test.cpp
  DEPS
    :mlu_kernels
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME
    triton_jit_ops_test
  RUN_SERIAL
  SRCS
    causal_conv1d_update_decode_test.cpp
    chunk_kda_test.cpp
    fused_sigmoid_update_regression_test.cpp
  DEPS
    :triton_jit
    :mlu_kernels
    torch
    glog::glog
    GTest::gtest_main
  ENVIRONMENT
    "PYTHONPATH=${_xllm_build_import_root}:$ENV{PYTHONPATH};OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

add_subdirectory(kpool)

# The BangC library is built from the imported MLU sources, with no gen/ ELF.
cc_test(
  NAME
    qwen4_ple_bangc_test
  SRCS
    qwen4_ple_bangc_test.cpp
  DEPS
    xllm_mlu_ops
    torch
    glog::glog
    GTest::gtest_main
)

cc_test(
  NAME fused_paged_sparsed_attention_test
  RUN_SERIAL
  SRCS fused_paged_sparsed_attention_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

cc_test(
  NAME fused_dsa_index_score_select_test
  RUN_SERIAL
  SRCS fused_dsa_index_score_select_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

cc_test(
  NAME fused_indexer_k_mlu_test
  RUN_SERIAL
  SRCS fused_indexer_k_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)

cc_test(
  NAME fused_indexer_q_mlu_test
  RUN_SERIAL
  SRCS fused_indexer_q_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=4;MKL_NUM_THREADS=4"
)

cc_test(
  NAME fused_dsa_qb_mlu_test
  RUN_SERIAL
  SRCS fused_dsa_qb_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=4;MKL_NUM_THREADS=4"
)

cc_test(
  NAME fused_dsa_attention_projection_mlu_test
  RUN_SERIAL
  SRCS fused_dsa_attention_projection_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=4;MKL_NUM_THREADS=4"
)

cc_test(
  NAME fused_dsa_output_projection_mlu_test
  RUN_SERIAL
  SRCS fused_dsa_output_projection_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=4;MKL_NUM_THREADS=4"
)

cc_test(
  NAME fused_compress_kv_cache_mlu_test
  RUN_SERIAL
  SRCS fused_compress_kv_cache_test.cpp fused_compress_kv_cache_placement_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=4;MKL_NUM_THREADS=4"
)

cc_test(
  NAME engram_gate_test
  SRCS engram_gate_test.cpp
  DEPS xllm_mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
)

cc_test(
  NAME engram_dequantize_test
  SRCS engram_dequantize_test.cpp
  DEPS xllm_mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
)

cc_test(
  NAME engram_gather_dequantize_test
  SRCS engram_gather_dequantize_test.cpp
  DEPS xllm_mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
)

cc_test(
  NAME engram_hash_test
  SRCS engram_hash_test.cpp
  DEPS xllm_mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
)

cc_test(
  NAME shared_swiglu_mlu_test
  SRCS shared_swiglu_test.cpp
  DEPS :mlu_kernels xllm_mlu_ops torch glog::glog GTest::gtest_main
)

cc_test(
  NAME bangc_gdn_mlu_test
  RUN_SERIAL
  SRCS bangc_gdn_test.cpp
  DEPS xllm::mlu_ops torch torch_mlu cnrt glog::glog GTest::gtest_main
  ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1"
)
