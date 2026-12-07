include(cc_library)
cc_library(
  NAME weight_stream_runtime
  HDRS weight_stream_runtime.h weight_stream_synchronizer.h weight_stream_backend.h
  SRCS weight_stream_runtime.cpp weight_stream_backend.cpp
  DEPS :util torch glog::glog
)
if(USE_NPU)
  target_sources(weight_stream_runtime PRIVATE weight_stream_backend_npu.cpp)
  target_link_libraries(weight_stream_runtime PRIVATE torch_npu ascendcl)
endif()
