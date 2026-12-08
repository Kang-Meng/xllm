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

#include <chrono>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

class ServiceConfig final {
 public:
  ServiceConfig() = default;
  ~ServiceConfig() = default;

  static ServiceConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();
  void validate() const;

  bool use_xgrammar() const {
    return structured_output_backend() == "xgrammar";
  }

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "SERVICE OPTIONS",
        {"host",
         "port",
         "rpc_idle_timeout_s",
         "rpc_channel_timeout_ms",
         "max_reconnect_count",
         "num_threads",
         "max_concurrent_requests",
         "api_key",
         "num_request_handling_threads",
         "num_response_handling_threads",
         "health_check_interval_ms",
         "enable_json_object_output",
         "enable_per_request_metrics",
         "enable_force_include_usage",
         "per_request_spec_decode_metrics",
         "structured_output_backend",
         "xgrammar_cache_max_memory_bytes",
         "enable_verbose_trace_log",
         "verbose_trace_log_path",
         "verbose_trace_log_max_size_mb",
         "verbose_trace_log_max_files",
         "batch_log_max_batches_per_sec",
         "max_trace_level"}};
    return kOptionCategory;
  }

  PROPERTY(std::string, host);

  PROPERTY(int32_t, port) = 8010;

  PROPERTY(int32_t, rpc_idle_timeout_s) = -1;

  PROPERTY(int32_t, rpc_channel_timeout_ms) = -1;

  PROPERTY(int32_t, max_reconnect_count) = 40;

  std::chrono::seconds worker_startup_timeout() const {
    return std::chrono::seconds{3} * max_reconnect_count();
  }

  PROPERTY(int32_t, num_threads) = 8;

  PROPERTY(int32_t, max_concurrent_requests) = 200;

  // Used only by public HTTP endpoints. Never include this secret in a
  // startup-config dump or send it to worker nodes.
  PROPERTY(std::string, api_key);

  PROPERTY(int32_t, num_request_handling_threads) = 4;

  PROPERTY(int32_t, num_response_handling_threads) = 4;

  PROPERTY(int32_t, health_check_interval_ms) = 3000;

  PROPERTY(bool, enable_json_object_output) = true;

  // Return request-level timing metrics in the public response body. Keep
  // this disabled by default for wire compatibility with existing clients.
  PROPERTY(bool, enable_per_request_metrics) = false;

  // Always emit the final streaming usage chunk, matching vLLM's
  // --enable-force-include-usage behavior. Per-request metrics ride on this
  // chunk when enabled independently.
  PROPERTY(bool, enable_force_include_usage) = false;

  // Response speculative-decoding metric level: none, summary, or detailed.
  // This is independent of timing metrics and matches the vLLM option shape.
  PROPERTY(std::string, per_request_spec_decode_metrics) = "none";

  PROPERTY(std::string, structured_output_backend) = "builtin";

  PROPERTY(int64_t, xgrammar_cache_max_memory_bytes) = 64 * 1024 * 1024;

  PROPERTY(bool, enable_verbose_trace_log) = false;

  PROPERTY(std::string, verbose_trace_log_path);

  PROPERTY(int32_t, verbose_trace_log_max_size_mb) = 1024;

  PROPERTY(int32_t, verbose_trace_log_max_files) = 1000;
  PROPERTY(uint32_t, batch_log_max_batches_per_sec) = 0;

  // Cap trace detail for direct HTTP clients. Service RPCs carry their
  // already capped level. Zero disables additional direct-client detail.
  PROPERTY(uint32_t, max_trace_level) = 2;
};

}  // namespace xllm
