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

#include "core/framework/config/service_config.h"

#include <glog/logging.h>

#include <cstdlib>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_string(host, "", "Host name for brpc server.");

DEFINE_int32(port, 8010, "Port for brpc server.");

DEFINE_int32(
    rpc_idle_timeout_s,
    -1,
    "Connection will be closed if there is no read/write operations "
    "during the last `rpc_idle_timeout_s`. -1 means wait indefinitely.");

DEFINE_int32(rpc_channel_timeout_ms,
             -1,
             "Max duration of bRPC Channel. -1 means wait indefinitely.");

DEFINE_int32(max_reconnect_count,
             40,
             "The max count for worker try to connect to server.");

DEFINE_int32(num_threads, 8, "Number of threads to process requests.");

DEFINE_int32(max_concurrent_requests,
             200,
             "Maximum number of concurrent requests the xllm service can "
             "handle. If set to 0, there is no limit.");

DEFINE_string(api_key,
              "",
              "Optional Bearer API key for public HTTP endpoints. An empty key "
              "disables authentication. XLLM_API_KEY is also supported.");

DEFINE_int32(num_request_handling_threads,
             4,
             "Number of threads for handling input requests.");

DEFINE_int32(num_response_handling_threads,
             4,
             "Number of threads for handling responses.");

DEFINE_int32(health_check_interval_ms,
             3000,
             "Worker health check interval in milliseconds.");

DEFINE_bool(enable_json_object_output,
            true,
            "Enable response_format json_object constrained decoding. When "
            "disabled, builtin accepts json_object requests without "
            "constraints; xgrammar rejects them.");

DEFINE_bool(enable_per_request_metrics,
            false,
            "Return request-level timing metrics in public response bodies. "
            "Timing fields are omitted when their source sample is missing, "
            "partial, or unsupported.");

DEFINE_bool(enable_force_include_usage,
            false,
            "Always emit the final streaming usage chunk, including when the "
            "client omits stream_options.include_usage.");

DEFINE_string(per_request_spec_decode_metrics,
              "none",
              "Per-request speculative-decoding response metrics: none, "
              "summary, or detailed. Requires speculative decoding to be "
              "enabled.");

DEFINE_string(
    structured_output_backend,
    "builtin",
    "Structured output backend: builtin (json_object only) or xgrammar "
    "(json_object, json_schema and regex; requires USE_XGRAMMAR, NPU, and "
    "the native or Python model implementation).");

DEFINE_int64(xgrammar_cache_max_memory_bytes,
             64 * 1024 * 1024,
             "XGrammar compiler cache capacity in bytes; -1 means unlimited, "
             "0 disables cache retention. Used only with xgrammar backend.");

DEFINE_bool(enable_verbose_trace_log,
            false,
            "Enable asynchronous verbose request-trace logging to a file. When "
            "enabled, request and response trace events are "
            "written off the serving hot path by a background thread.");

DEFINE_string(
    verbose_trace_log_path,
    "log/verbose_trace.log",
    "Base file path for the verbose request-trace log. When nnodes is greater "
    "than 1, _rank_<node_rank> is inserted before the final extension (for "
    "example, log/verbose_trace_rank_2.log). Single-rank serving uses this "
    "path "
    "unchanged. Used only when verbose trace logging is enabled. Defaults to "
    "log/verbose_trace.log, so it sits alongside node_<rank>.log.");

DEFINE_int32(verbose_trace_log_max_size_mb,
             1024,
             "Max size in MiB of a single verbose request-trace log file "
             "before it is rotated. Defaults to 1024 (1 GiB).");

DEFINE_int32(
    verbose_trace_log_max_files,
    1000,
    "Max number of verbose request-trace log files to keep per rank, including "
    "the active file. Each rank rotates independently and removes its oldest "
    "file once this many exist; this is not a deployment-wide limit. Defaults "
    "to 1000.");

DEFINE_uint32(batch_log_max_batches_per_sec,
              0,
              "Maximum physical batches logged per second by this Engine; 0 "
              "disables batch logs.");

DEFINE_uint32(
    max_trace_level,
    2,
    "Deployment cap on the per-request X-Trace-Level header for clients "
    "connecting to this Engine directly (bypassing xllm_service). Does not "
    "affect the via-service path, where xllm_service applies its own cap "
    "before forwarding. 0 disables direct-client opt-in.");

namespace xllm {

void ServiceConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(host);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(port);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(rpc_idle_timeout_s);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(rpc_channel_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_reconnect_count);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(num_threads);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_concurrent_requests);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(api_key);
  if (api_key().empty()) {
    const char* key_from_env = std::getenv("XLLM_API_KEY");
    if (key_from_env != nullptr) {
      api_key(key_from_env);
    }
  }
  XLLM_CONFIG_ASSIGN_FROM_FLAG(num_request_handling_threads);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(num_response_handling_threads);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(health_check_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_json_object_output);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_per_request_metrics);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_force_include_usage);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(per_request_spec_decode_metrics);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(structured_output_backend);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(xgrammar_cache_max_memory_bytes);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_verbose_trace_log);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(verbose_trace_log_path);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(verbose_trace_log_max_size_mb);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(verbose_trace_log_max_files);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(batch_log_max_batches_per_sec);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_trace_level);
}

void ServiceConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(host);
  // don't read rank-related config
  // XLLM_CONFIG_ASSIGN_FROM_JSON(port);
  XLLM_CONFIG_ASSIGN_FROM_JSON(rpc_idle_timeout_s);
  XLLM_CONFIG_ASSIGN_FROM_JSON(rpc_channel_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_reconnect_count);
  XLLM_CONFIG_ASSIGN_FROM_JSON(num_threads);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_concurrent_requests);
  // Deliberately do not accept secrets from the shared JSON config: it is
  // propagated to workers and may be exported for diagnostics.
  XLLM_CONFIG_ASSIGN_FROM_JSON(num_request_handling_threads);
  XLLM_CONFIG_ASSIGN_FROM_JSON(num_response_handling_threads);
  XLLM_CONFIG_ASSIGN_FROM_JSON(health_check_interval_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_json_object_output);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_per_request_metrics);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_force_include_usage);
  XLLM_CONFIG_ASSIGN_FROM_JSON(per_request_spec_decode_metrics);
  XLLM_CONFIG_ASSIGN_FROM_JSON(structured_output_backend);
  XLLM_CONFIG_ASSIGN_FROM_JSON(xgrammar_cache_max_memory_bytes);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_verbose_trace_log);
  XLLM_CONFIG_ASSIGN_FROM_JSON(verbose_trace_log_path);
  XLLM_CONFIG_ASSIGN_FROM_JSON(verbose_trace_log_max_size_mb);
  XLLM_CONFIG_ASSIGN_FROM_JSON(verbose_trace_log_max_files);
  XLLM_CONFIG_ASSIGN_FROM_JSON(batch_log_max_batches_per_sec);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_trace_level);
}

void ServiceConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const ServiceConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, host);
  // only dump rank-0 port
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, port);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, rpc_idle_timeout_s);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, rpc_channel_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_reconnect_count);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, num_threads);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_concurrent_requests);
  // Do not persist api_key in startup-config dumps.
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, num_request_handling_threads);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, num_response_handling_threads);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, health_check_interval_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_json_object_output);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_per_request_metrics);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_force_include_usage);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, per_request_spec_decode_metrics);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, structured_output_backend);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, xgrammar_cache_max_memory_bytes);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_verbose_trace_log);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, verbose_trace_log_path);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, verbose_trace_log_max_size_mb);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, verbose_trace_log_max_files);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, batch_log_max_batches_per_sec);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_trace_level);
}

ServiceConfig& ServiceConfig::get_instance() {
  static ServiceConfig config;
  return config;
}

void ServiceConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  validate();
}

void ServiceConfig::validate() const {
  const std::string& metrics_level = per_request_spec_decode_metrics();
  CHECK(metrics_level == "none" || metrics_level == "summary" ||
        metrics_level == "detailed")
      << "per_request_spec_decode_metrics must be none, summary, or detailed; "
         "current value='"
      << metrics_level << "'";
}

}  // namespace xllm
