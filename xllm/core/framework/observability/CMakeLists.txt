include(cc_library)

cc_library(
  NAME
    observability
  HDRS
    batch_observation.h
    request_observation_collector.h
  SRCS
    batch_observation.cpp
    request_observation_collector.cpp
  DEPS
    # Only RequestTimingSnapshot (a plain struct, fully defined in
    # request_timing.h) is used here -- no RequestTiming:: method is called,
    # so no link-time dependency on :request_timing is needed. That target
    # lives in framework/request/, whose own library depends on :observability
    # (Request stores a RequestObservationCollector), so depending back on
    # :request_timing here would be a subdirectory-processing-order cycle.
    :util
    brpc
    glog::glog
    proto::xllm_proto
)
