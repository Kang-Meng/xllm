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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/platform/platform.h"

namespace xllm {
namespace {

TEST(DiTConfigTest, PreservesExplicitVaeDtypeAcrossWorkerStartup) {
  for (const std::string dtype : {"auto", "bfloat16", "float16"}) {
    SCOPED_TRACE(dtype);
    nlohmann::ordered_json payload = nlohmann::ordered_json::object();
    {
      google::FlagSaver parent_flags;
      DiTConfig parent;
      if (dtype == "bfloat16") {
        google::SetCommandLineOption("dit_vae_dtype", dtype.c_str());
      }
      parent.from_flags();
      if (dtype == "float16") {
        parent.from_json(
            config::parse_json_string(R"({"dit_vae_dtype":"float16"})"));
      }
      parent.append_config_json(payload);
    }
    EXPECT_EQ(payload.contains("dit_vae_dtype"), dtype != "auto");
    google::FlagSaver worker_flags;
    DiTConfig worker;
    worker.from_flags();
    worker.from_json(config::parse_json_string(payload.dump()));
    EXPECT_EQ(worker.dit_vae_dtype(), dtype);
  }
}

TEST(GraphCaptureConfigTest, DefaultAndFlagParsing) {
  google::FlagSaver flag_saver;
  EXPECT_TRUE(ExecutionConfig().graph_capture_sizes().empty());
  const auto& names = ExecutionConfig::option_category().option_names;
  EXPECT_NE(std::find(names.begin(), names.end(), "graph_capture_sizes"),
            names.end());
  google::SetCommandLineOption("graph_capture_sizes", "10, 3,7,3");
  ExecutionConfig config;
  config.from_flags();
  EXPECT_EQ(config.graph_capture_sizes(), (std::vector<int32_t>{3, 7, 10}));
}

TEST(GraphCaptureConfigTest, JsonRoundTripAndFlagWriteback) {
  google::FlagSaver flag_saver;
  ExecutionConfig config;
  config.from_json(config::parse_json_string(
      R"json({"graph_capture_sizes":[10,3,7,3]})json"));
  EXPECT_EQ(config.graph_capture_sizes(), (std::vector<int32_t>{3, 7, 10}));
  EXPECT_EQ(FLAGS_graph_capture_sizes, "3,7,10");
  nlohmann::ordered_json output;
  config.append_config_json(output);
  EXPECT_EQ(output.at("graph_capture_sizes"), nlohmann::json({3, 7, 10}));
  ExecutionConfig round_trip;
  round_trip.from_flags();
  round_trip.from_json(config::parse_json_string(output.dump()));
  EXPECT_EQ(round_trip.graph_capture_sizes(), config.graph_capture_sizes());
}

TEST(GraphCaptureConfigTest, ExplicitCliOverridesJsonIncludingEmptyList) {
  for (const std::string value : {"3,7", ""}) {
    SCOPED_TRACE(value);
    google::FlagSaver flag_saver;
    google::SetCommandLineOption("graph_capture_sizes", value.c_str());
    ExecutionConfig config;
    config.from_flags();
    config.from_json(config::parse_json_string(
        R"json({"graph_capture_sizes":[1,2,4]})json"));
    EXPECT_EQ(
        config.graph_capture_sizes(),
        value.empty() ? std::vector<int32_t>{} : (std::vector<int32_t>{3, 7}));
  }
}

TEST(GraphCaptureConfigTest, RejectsInvalidJsonAndMalformedFlags) {
  google::FlagSaver flag_saver;
  for (const std::string value : {"[]", "4", "[0]", "[1.5]", "[2147483648]"}) {
    SCOPED_TRACE(value);
    const JsonReader json =
        config::parse_json_string("{\"graph_capture_sizes\":" + value + "}");
    ExecutionConfig config;
    EXPECT_DEATH(config.from_json(json), "graph_capture_sizes must");
  }
  for (const std::string value : {"1,,4", "foo"}) {
    SCOPED_TRACE(value);
    google::SetCommandLineOption("graph_capture_sizes", value.c_str());
    ExecutionConfig config;
    EXPECT_DEATH(config.from_flags(), "graph_capture_sizes must");
  }
}

TEST(GraphCaptureConfigTest, ValidatesConfiguredSizesForPlatform) {
  ExecutionConfig config;
  config.graph_capture_sizes({3, 7, 10});
  if (Platform::graph_capture_size_unit() ==
      GraphCaptureSizeUnit::UNSUPPORTED) {
    EXPECT_DEATH(config.validate(), "graph_capture_sizes is unsupported");
    return;
  }
  EXPECT_DEATH(config.validate(), "requires enable_graph=true");
  config.enable_graph(true);
  EXPECT_NO_FATAL_FAILURE(config.validate());
  config.enable_graph_mode_decode_no_padding(true);
  EXPECT_DEATH(config.validate(), "cannot be combined");
}

TEST(ModelConfigJsonTest, SwaBoundedReplayFlagAndHelp) {
  google::FlagSaver flag_saver;
  EXPECT_FALSE(ModelConfig().enable_swa_bounded_replay());
  google::SetCommandLineOption("enable_swa_bounded_replay", "true");
  ModelConfig enabled;
  enabled.from_flags();
  EXPECT_TRUE(enabled.enable_swa_bounded_replay());
  google::SetCommandLineOption("enable_swa_bounded_replay", "false");
  ModelConfig disabled;
  disabled.from_flags();
  EXPECT_FALSE(disabled.enable_swa_bounded_replay());
  const auto& names = ModelConfig::option_category().option_names;
  EXPECT_NE(std::find(names.begin(), names.end(), "enable_swa_bounded_replay"),
            names.end());
}

TEST(ModelConfigJsonTest, SwaBoundedReplayIsExplicitOptIn) {
  google::FlagSaver flag_saver;
  EXPECT_FALSE(ModelConfig().enable_swa_bounded_replay());
  {
    google::FlagSaver enabled_flag_saver;
    ModelConfig enabled;
    enabled.from_json(config::parse_json_string(
        R"json({"enable_swa_bounded_replay":true})json"));
    EXPECT_TRUE(enabled.enable_swa_bounded_replay());
    nlohmann::ordered_json output;
    enabled.append_config_json(output);
    EXPECT_TRUE(output.at("enable_swa_bounded_replay").get<bool>());
  }
  ModelConfig disabled;
  disabled.from_json(config::parse_json_string(
      R"json({"enable_swa_bounded_replay":false})json"));
  EXPECT_FALSE(disabled.enable_swa_bounded_replay());
}

TEST(SpeculativeConfigValidationTest, AcceptsSupportedAlgorithms) {
  for (const std::string algorithm :
       {"MTP", "DFlash", "DFlash2", "DSpark", "Eagle3", "Suffix"}) {
    SCOPED_TRACE(algorithm);
    SpeculativeConfig config;
    config.speculative_algorithm(algorithm);
    EXPECT_NO_FATAL_FAILURE(config.validate());
  }
}

TEST(ServiceConfigValidationTest, AcceptsSpeculativeMetricModes) {
  ServiceConfig config;
  for (const std::string mode : {"none", "summary", "detailed"}) {
    SCOPED_TRACE(mode);
    config.per_request_spec_decode_metrics(mode);
    EXPECT_NO_FATAL_FAILURE(config.validate());
  }
  config.per_request_spec_decode_metrics("invalid");
  EXPECT_DEATH(config.validate(), "per_request_spec_decode_metrics must");
}

TEST(ServiceConfigForceIncludeUsageTest, FlagAndJsonRoundTrip) {
  google::FlagSaver flag_saver;
  EXPECT_FALSE(ServiceConfig().enable_force_include_usage());
  const auto& names = ServiceConfig::option_category().option_names;
  EXPECT_NE(std::find(names.begin(), names.end(), "enable_force_include_usage"),
            names.end());

  ServiceConfig from_json;
  from_json.from_json(config::parse_json_string(
      R"json({"enable_force_include_usage":true})json"));
  EXPECT_TRUE(from_json.enable_force_include_usage());
  nlohmann::ordered_json output;
  from_json.append_config_json(output);
  EXPECT_TRUE(output.at("enable_force_include_usage").get<bool>());

  google::SetCommandLineOption("enable_force_include_usage", "true");
  ServiceConfig from_flag;
  from_flag.from_flags();
  EXPECT_TRUE(from_flag.enable_force_include_usage());
}

TEST(SpeculativeConfigValidationTest,
     AllowsProbabilisticSamplingForSupportedAlgorithms) {
  for (const std::string algorithm : {"MTP", "DFlash2", "Eagle3", "DSpark"}) {
    SCOPED_TRACE(algorithm);
    SpeculativeConfig config;
    config.speculative_algorithm(algorithm);
    config.enable_probabilistic_draft(/*enable_probabilistic_draft=*/true);
    EXPECT_NO_FATAL_FAILURE(config.validate());
  }
}

TEST(SpeculativeConfigSyntheticTest, ParsesRatesAndResolvesAcceptanceLength) {
  {
    google::FlagSaver flag_saver;
    SpeculativeConfig config;
    config.from_json(config::parse_json_string(R"json({
      "num_speculative_tokens": 3,
      "acceptance_rate_per_pos": [0.9, 0.5, 0.2]
    })json"));
    EXPECT_EQ(config.acceptance_rate_per_pos(),
              (std::vector<double>{0.9, 0.5, 0.2}));
    EXPECT_NO_FATAL_FAILURE(config.validate());
    nlohmann::ordered_json output;
    config.append_config_json(output);
    EXPECT_EQ(output.at("acceptance_rate_per_pos"),
              nlohmann::json({0.9, 0.5, 0.2}));
    EXPECT_EQ(FLAGS_acceptance_rate_per_pos, "0.9,0.5,0.2");
  }
  {
    google::FlagSaver flag_saver;
    google::SetCommandLineOption("num_speculative_tokens", "3");
    google::SetCommandLineOption("acceptance_length", "2.5");
    SpeculativeConfig config;
    EXPECT_NO_FATAL_FAILURE(config.initialize());
    EXPECT_EQ(config.acceptance_rate_per_pos(),
              (std::vector<double>{1.0, 0.5, 0.0}));
    EXPECT_EQ(config.acceptance_length(), -1.0);
  }
}

TEST(SpeculativeConfigSyntheticDeathTest, RejectsInvalidCombinations) {
  SpeculativeConfig config;
  config.num_speculative_tokens(3).acceptance_rate_per_pos({0.5, 0.6, 0.1});
  EXPECT_DEATH(config.validate(), "must be non-increasing");
  config.acceptance_rate_per_pos({0.5, 0.4});
  EXPECT_DEATH(config.validate(), "length must equal");
  config.acceptance_rate_per_pos({0.5, 0.4, 0.1}).acceptance_length(2.0);
  EXPECT_DEATH(config.validate(), "mutually exclusive");
  config.acceptance_rate_per_pos({}).acceptance_length(-1.0);
  EXPECT_NO_FATAL_FAILURE(config.validate());
}

inline constexpr std::string_view kInlineConfig = R"json({
  "block_size": 16,
  "max_memory_utilization": 0.5,
  "enable_prefix_cache": false,
  "max_tokens_per_batch": 8192,
  "max_seqs_per_batch": 64,
  "model_impl": "py",
  "disable_graph_warmup": true,
  "enable_graph": true,
  "enable_fia_decode": true
})json";

inline constexpr std::string_view kUpdatedConfig = R"json({
  "block_size": 32,
  "max_tokens_per_batch": 4096
})json";

inline constexpr std::string_view kMalformedConfig = R"json({
  "block_size":
})json";

#if defined(USE_NPU)
TEST(KernelConfigTest, QuantizedAllReduceJsonRoundTripAndValidation) {
  google::FlagSaver flag_saver;
  KernelConfig kernel_config;
  EXPECT_FALSE(kernel_config.enable_quantized_all_reduce());
  EXPECT_EQ(kernel_config.quantized_all_reduce_min_numel(), 16777216);

  kernel_config.from_json(config::parse_json_string(
      R"json({"enable_quantized_all_reduce":true,"quantized_all_reduce_min_numel":1024})json"));
  EXPECT_TRUE(kernel_config.enable_quantized_all_reduce());
  EXPECT_EQ(kernel_config.quantized_all_reduce_min_numel(), 1024);
  nlohmann::ordered_json output = nlohmann::ordered_json::object();
  kernel_config.append_config_json(output);
  EXPECT_TRUE(output.at("enable_quantized_all_reduce").get<bool>());
  EXPECT_EQ(output.at("quantized_all_reduce_min_numel").get<int64_t>(), 1024);
  const auto& option_names = KernelConfig::option_category().option_names;
  EXPECT_NE(std::find(option_names.begin(),
                      option_names.end(),
                      "enable_quantized_all_reduce"),
            option_names.end());
  EXPECT_NE(std::find(option_names.begin(),
                      option_names.end(),
                      "quantized_all_reduce_min_numel"),
            option_names.end());

  google::SetCommandLineOption("quantized_all_reduce_min_numel", "0");
  KernelConfig invalid_config;
  EXPECT_DEATH(invalid_config.initialize(),
               "quantized_all_reduce_min_numel must be positive");
}

TEST(KernelConfigTest, DsaCpJsonRoundTrip) {
  KernelConfig kernel_config;
  EXPECT_FALSE(kernel_config.enable_dsa_cp());
  JsonReader json_config =
      config::parse_json_string(R"json({"enable_dsa_cp":true})json");
  kernel_config.from_json(json_config);
  EXPECT_TRUE(kernel_config.enable_dsa_cp());
  nlohmann::ordered_json output = nlohmann::ordered_json::object();
  kernel_config.append_config_json(output);
  EXPECT_TRUE(output.at("enable_dsa_cp").get<bool>());
  const auto& option_names = KernelConfig::option_category().option_names;
  EXPECT_NE(
      std::find(option_names.begin(), option_names.end(), "enable_dsa_cp"),
      option_names.end());
}
#else
TEST(KernelConfigTest, RejectsNpuOnlyDsaCp) {
  JsonReader json_config =
      config::parse_json_string(R"json({"enable_dsa_cp":true})json");
  KernelConfig kernel_config;
  EXPECT_DEATH(kernel_config.from_json(json_config),
               "enable_dsa_cp is only supported on NPU");
}
TEST(KernelConfigTest, RejectsNpuOnlyQuantizedAllReduce) {
  JsonReader json_config = config::parse_json_string(
      R"json({"enable_quantized_all_reduce":true})json");
  KernelConfig kernel_config;
  EXPECT_DEATH(kernel_config.from_json(json_config),
               "enable_quantized_all_reduce is only supported on NPU");
}
#endif

TEST(ParallelConfigTest, DiTParallelOptionsRoundTrip) {
  google::FlagSaver flag_saver;
  ParallelConfig defaults;
  EXPECT_EQ(defaults.sp_mode(), "ulysses");
  const JsonReader json = config::parse_json_string(
      R"json({"ep_size":4,"sp_size":4,"sp_mode":"kv_allgather"})json");
  ParallelConfig configured;
  {
    // Each startup begins with fresh flags; JSON loading writes them back.
    google::FlagSaver startup_flags;
    configured.from_json(json);
  }
  EXPECT_EQ(configured.ep_size(), 4);
  EXPECT_EQ(configured.sp_mode(), "kv_allgather");
  nlohmann::ordered_json dumped;
  configured.append_config_json(dumped);
  EXPECT_EQ(dumped["sp_mode"], "kv_allgather");
  ParallelConfig restored;
  restored.from_json(config::parse_json_string(dumped.dump()));
  EXPECT_EQ(restored.sp_mode(), configured.sp_mode());
}

TEST(ParallelConfigTest, DiTSpModeFlagAcceptsBothModes) {
  google::FlagSaver flag_saver;
  ParallelConfig configured;
  for (const char* mode : {"ulysses", "kv_allgather"}) {
    ASSERT_FALSE(google::SetCommandLineOption("sp_mode", mode).empty());
    configured.from_flags();
    EXPECT_EQ(configured.sp_mode(), mode);
  }
}

TEST(ParallelConfigTest, DiTParallelCommandLineOverridesJson) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("sp_mode", "ulysses");
  ParallelConfig configured;
  configured.from_flags();
  EXPECT_EQ(configured.sp_mode(), "ulysses");
  configured.from_json(
      config::parse_json_string(R"json({"sp_mode":"kv_allgather"})json"));
  EXPECT_EQ(configured.sp_mode(), "ulysses");
}

TEST(ParallelConfigTest, RejectsInvalidDiTParallelOptions) {
  ParallelConfig configured;
  EXPECT_DEATH(configured.from_json(config::parse_json_string(
                   R"json({"sp_mode":"all_gather"})json")),
               "sp_mode must be");
  EXPECT_DEATH(configured.from_json(config::parse_json_string(
                   R"json({"sp_mode":"ulysses+kv_allgather"})json")),
               "sp_mode must be");
}

class ConfigJsonFileFlagGuard final {
 public:
  explicit ConfigJsonFileFlagGuard(const std::string& config_json_file)
      : old_config_json_file_(FLAGS_config_json_file) {
    FLAGS_config_json_file = config_json_file;
  }

  ~ConfigJsonFileFlagGuard() { FLAGS_config_json_file = old_config_json_file_; }

 private:
  std::string old_config_json_file_;
};

class DumpConfigJsonFlagGuard final {
 public:
  explicit DumpConfigJsonFlagGuard(const std::string& dump_config_json_file)
      : old_enable_dump_config_json_(FLAGS_enable_dump_config_json),
        old_dump_config_json_file_(FLAGS_dump_config_json_file) {
    FLAGS_dump_config_json_file = dump_config_json_file;
  }

  ~DumpConfigJsonFlagGuard() {
    FLAGS_enable_dump_config_json = old_enable_dump_config_json_;
    FLAGS_dump_config_json_file = old_dump_config_json_file_;
  }

 private:
  bool old_enable_dump_config_json_;
  std::string old_dump_config_json_file_;
};

class ConfigFlagGuard final {
 public:
  ConfigFlagGuard()
      : old_block_size_(FLAGS_block_size),
        old_max_memory_utilization_(FLAGS_max_memory_utilization),
        old_enable_prefix_cache_(FLAGS_enable_prefix_cache),
        old_max_tokens_per_batch_(FLAGS_max_tokens_per_batch),
        old_max_seqs_per_batch_(FLAGS_max_seqs_per_batch),
        old_model_impl_(FLAGS_model_impl),
        old_python_model_path_(FLAGS_python_model_path),
        old_disable_graph_warmup_(FLAGS_disable_graph_warmup),
        old_enable_graph_(FLAGS_enable_graph),
        old_enable_fia_decode_(FLAGS_enable_fia_decode) {}

  ~ConfigFlagGuard() {
    FLAGS_block_size = old_block_size_;
    FLAGS_max_memory_utilization = old_max_memory_utilization_;
    FLAGS_enable_prefix_cache = old_enable_prefix_cache_;
    FLAGS_max_tokens_per_batch = old_max_tokens_per_batch_;
    FLAGS_max_seqs_per_batch = old_max_seqs_per_batch_;
    FLAGS_model_impl = old_model_impl_;
    FLAGS_python_model_path = old_python_model_path_;
    FLAGS_disable_graph_warmup = old_disable_graph_warmup_;
    FLAGS_enable_graph = old_enable_graph_;
    FLAGS_enable_fia_decode = old_enable_fia_decode_;
  }

 private:
  int32_t old_block_size_;
  double old_max_memory_utilization_;
  bool old_enable_prefix_cache_;
  int32_t old_max_tokens_per_batch_;
  int32_t old_max_seqs_per_batch_;
  std::string old_model_impl_;
  std::string old_python_model_path_;
  bool old_disable_graph_warmup_;
  bool old_enable_graph_;
  bool old_enable_fia_decode_;
};

class StartupConfigGuard final {
 public:
  StartupConfigGuard()
      : model_config_(ModelConfig::get_instance()),
        execution_config_(ExecutionConfig::get_instance()),
        kv_cache_config_(KVCacheConfig::get_instance()),
        scheduler_config_(SchedulerConfig::get_instance()),
        old_model_impl_(model_config_.model_impl()),
        old_python_model_path_(model_config_.python_model_path()),
        old_enable_graph_(execution_config_.enable_graph()),
        old_enable_fia_decode_(execution_config_.enable_fia_decode()),
        old_block_size_(kv_cache_config_.block_size()),
        old_enable_prefix_cache_(kv_cache_config_.enable_prefix_cache()),
        old_max_tokens_per_batch_(scheduler_config_.max_tokens_per_batch()),
        old_max_seqs_per_batch_(scheduler_config_.max_seqs_per_batch()),
        old_enable_chunked_prefill_(
            scheduler_config_.enable_chunked_prefill()) {}

  ~StartupConfigGuard() {
    model_config_.model_impl(old_model_impl_)
        .python_model_path(old_python_model_path_);
    execution_config_.enable_graph(old_enable_graph_)
        .enable_fia_decode(old_enable_fia_decode_);
    kv_cache_config_.block_size(old_block_size_)
        .enable_prefix_cache(old_enable_prefix_cache_);
    scheduler_config_.max_tokens_per_batch(old_max_tokens_per_batch_)
        .max_seqs_per_batch(old_max_seqs_per_batch_)
        .enable_chunked_prefill(old_enable_chunked_prefill_);
  }

 private:
  ModelConfig& model_config_;
  ExecutionConfig& execution_config_;
  KVCacheConfig& kv_cache_config_;
  SchedulerConfig& scheduler_config_;
  std::string old_model_impl_;
  std::string old_python_model_path_;
  bool old_enable_graph_;
  bool old_enable_fia_decode_;
  int32_t old_block_size_;
  bool old_enable_prefix_cache_;
  int32_t old_max_tokens_per_batch_;
  int32_t old_max_seqs_per_batch_;
  bool old_enable_chunked_prefill_;
};

void write_config_file(const std::filesystem::path& config_path,
                       std::string_view config_json) {
  std::ofstream config_file(config_path);
  config_file << config_json;
}

nlohmann::ordered_json read_json_file(const std::filesystem::path& file_path) {
  std::ifstream input_file(file_path);
  EXPECT_TRUE(input_file.is_open()) << file_path;
  return nlohmann::ordered_json::parse(input_file);
}

std::filesystem::path config_test_file_path() {
  const std::filesystem::path source_config_path =
      std::filesystem::path(__FILE__).parent_path() / "config_test.json";
  if (std::filesystem::exists(source_config_path)) {
    return source_config_path;
  }

  const std::filesystem::path copied_config_path = "config_test.json";
  if (std::filesystem::exists(copied_config_path)) {
    return copied_config_path;
  }

  return std::filesystem::path("tests/core/framework/config/config_test.json");
}

TEST(ModelConfigValidationTest,
     RejectsUnsupportedQwen35PythonSpeculativeDecode) {
  const std::optional<std::string> error =
      ModelConfig::validate_python_speculative_decode(
          "python", "qwen3_5_moe_text", "Eagle3", 4);

  ASSERT_TRUE(error.has_value());
  EXPECT_NE(error->find("does not support speculative decoding"),
            std::string::npos);
  EXPECT_TRUE(ModelConfig::validate_python_speculative_decode(
                  "py", "qwen3_5_text", "Eagle3", 1)
                  .has_value());
}

TEST(ModelConfigValidationTest, AcceptsSupportedPythonExecutionModes) {
#if defined(USE_NPU)
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "python", "qwen3_5_moe_text", "MTP", 3)
                   .has_value());
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "py", "qwen3_5_text", "MTP", 3)
                   .has_value());
#else
  EXPECT_TRUE(ModelConfig::validate_python_speculative_decode(
                  "python", "qwen3_5_text", "MTP", 3)
                  .has_value());
#endif
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "python", "qwen3_5_text", "MTP", 0)
                   .has_value());
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "native", "qwen3_5_text", "MTP", 4)
                   .has_value());
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "python", "qwen3", "MTP", 4)
                   .has_value());
#if defined(USE_NPU)
  EXPECT_FALSE(ModelConfig::validate_python_speculative_decode(
                   "python", "qwen3_5_text", "DSpark", 4)
                   .has_value());
#else
  EXPECT_TRUE(ModelConfig::validate_python_speculative_decode(
                  "python", "qwen3_5_text", "DSpark", 4)
                  .has_value());
#endif
}

TEST(ModelConfigValidationTest, NormalizesPythonModelImplementations) {
  EXPECT_EQ(ModelConfig::normalize_model_impl(""), std::string("native"));
  EXPECT_EQ(ModelConfig::normalize_model_impl("native"), std::string("native"));
  EXPECT_EQ(ModelConfig::normalize_model_impl("python"), std::string("python"));
  EXPECT_EQ(ModelConfig::normalize_model_impl("py"), std::string("python"));
  EXPECT_EQ(ModelConfig::normalize_model_impl("python_v2"),
            std::string("python_v2"));
  EXPECT_FALSE(ModelConfig::normalize_model_impl("unknown").has_value());

  EXPECT_TRUE(ModelConfig::is_python_model_impl("python"));
  EXPECT_TRUE(ModelConfig::is_python_model_impl("py"));
  EXPECT_TRUE(ModelConfig::is_python_model_impl("python_v2"));
  EXPECT_FALSE(ModelConfig::is_python_model_impl("native"));
  EXPECT_TRUE(ModelConfig::is_python_v2_model_impl("python_v2"));
  EXPECT_FALSE(ModelConfig::is_python_v2_model_impl("python"));
}

TEST(ModelConfigValidationTest, Qwen35PythonDFlashFollowsBackendSupport) {
  for (const std::string& model_type : {"qwen3_5_text", "qwen3_5_moe_text"}) {
    for (const std::string& model_impl : {"python", "py", "python_v2"}) {
      for (const std::string& algorithm :
           {"DFlash", "DFlash2", "dflash2", "DFLASH2", "dspark", "mtp"}) {
        const std::optional<std::string> error =
            ModelConfig::validate_python_speculative_decode(
                model_impl,
                model_type,
                algorithm,
                /*num_speculative_tokens=*/7);
#if defined(USE_NPU)
        EXPECT_FALSE(error.has_value());
#elif defined(USE_MUSA)
        const bool supported =
            model_impl == "python_v2" && model_type == "qwen3_5_text" &&
            (SpeculativeConfig::is_mtp_algorithm(algorithm) ||
             SpeculativeConfig::is_dflash2_algorithm(algorithm));
        EXPECT_EQ(error.has_value(), !supported);
#else
        EXPECT_TRUE(error.has_value());
#endif
      }
    }
  }
}

TEST(SpeculativeConfigTest, AdmitsOnlyQwen35MtpOrDFlash2ForVlmPd) {
  for (const std::string& algorithm : {"MTP", "mtp", "DFlash2", "dflash2"}) {
    SCOPED_TRACE(algorithm);
    EXPECT_TRUE(
        SpeculativeConfig::is_qwen3_5_mtp_or_dflash2("qwen3_5", algorithm));
  }

  EXPECT_FALSE(
      SpeculativeConfig::is_qwen3_5_mtp_or_dflash2("qwen3_5", "DSpark"));
  EXPECT_FALSE(
      SpeculativeConfig::is_qwen3_5_mtp_or_dflash2("qwen3_5_mtp", "MTP"));
  EXPECT_FALSE(
      SpeculativeConfig::is_qwen3_5_mtp_or_dflash2("qwen3_vl", "DFlash2"));
}

TEST(SpeculativeConfigTest, MatchesQwen35DsparkPairing) {
  for (const std::string& model_type : {"qwen3_5", "qwen3_5_moe"}) {
    SCOPED_TRACE(model_type);
    EXPECT_TRUE(SpeculativeConfig::is_qwen3_5_dspark(model_type, "DSpark"));
    EXPECT_TRUE(SpeculativeConfig::is_qwen3_5_dspark(model_type, "dspark"));
    EXPECT_FALSE(SpeculativeConfig::is_qwen3_5_dspark(model_type, "MTP"));
  }
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_5_dspark("qwen3_vl", "DSpark"));
}

TEST(SpeculativeConfigTest, MatchesQwen35PythonDflashPairing) {
  EXPECT_TRUE(SpeculativeConfig::is_qwen3_5_python_dflash(
      "qwen3_5", "DFlash", "python"));
  EXPECT_TRUE(
      SpeculativeConfig::is_qwen3_5_python_dflash("qwen3_5", "dflash", "py"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_5_python_dflash(
      "qwen3_5", "DFlash", "native"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_5_python_dflash(
      "qwen3_5_moe", "DFlash", "python"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_5_python_dflash(
      "qwen3_5", "DFlash2", "python"));
}

TEST(SpeculativeConfigTest, MatchesJoyaiAsrSuffixPairing) {
  EXPECT_TRUE(SpeculativeConfig::is_joyai_asr_suffix("joyai_asr", "Suffix"));
  EXPECT_FALSE(SpeculativeConfig::is_joyai_asr_suffix("joyai_asr", "suffix"));
  EXPECT_FALSE(SpeculativeConfig::is_joyai_asr_suffix("qwen3_vl", "Suffix"));
  EXPECT_FALSE(SpeculativeConfig::is_joyai_asr_suffix("joyai_asr", "MTP"));
}

TEST(SpeculativeConfigTest, MatchesOxygenvlmMtpAndDflash2Pairing) {
  for (const std::string& model_type :
       {"oxygenvlm", "oxygenvlm_text", "oxygenvlm_moe"}) {
    SCOPED_TRACE(model_type);
    EXPECT_TRUE(
        SpeculativeConfig::is_oxygenvlm_mtp_or_dflash2(model_type, "MTP"));
    EXPECT_TRUE(
        SpeculativeConfig::is_oxygenvlm_mtp_or_dflash2(model_type, "DFlash2"));
    EXPECT_FALSE(
        SpeculativeConfig::is_oxygenvlm_mtp_or_dflash2(model_type, "DSpark"));
  }
  EXPECT_FALSE(
      SpeculativeConfig::is_oxygenvlm_mtp_or_dflash2("qwen3_5", "MTP"));
  EXPECT_FALSE(
      SpeculativeConfig::is_oxygenvlm_mtp_or_dflash2("glm5_next", "DFlash2"));
}

TEST(SpeculativeConfigTest, MatchesOxygenvlmDsparkPairing) {
  EXPECT_TRUE(SpeculativeConfig::is_oxygenvlm_dspark("oxygenvlm", "DSpark"));
  EXPECT_TRUE(
      SpeculativeConfig::is_oxygenvlm_dspark("oxygenvlm_text", "dspark"));
  EXPECT_FALSE(SpeculativeConfig::is_oxygenvlm_dspark("oxygenvlm", "MTP"));
  EXPECT_FALSE(SpeculativeConfig::is_oxygenvlm_dspark("qwen3_5", "DSpark"));
}

TEST(SpeculativeConfigTest, MatchesQwen3VlEagle3Pairing) {
  EXPECT_TRUE(SpeculativeConfig::is_qwen3_vl_eagle3("qwen3_vl", "Eagle3"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_vl_eagle3("qwen3_vl", "eagle3"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_vl_eagle3("qwen3_5", "Eagle3"));
  EXPECT_FALSE(SpeculativeConfig::is_qwen3_vl_eagle3("qwen3_vl", "MTP"));
}

TEST(ConfigJsonTest, FromJsonUsesParsedOverrides) {
  const JsonReader json = config::parse_json_string(kInlineConfig);
  ConfigFlagGuard flag_guard;
  const std::string old_python_model_path = FLAGS_python_model_path;

  ModelConfig model_config;
  model_config.from_json(json);

  ExecutionConfig execution_config;
  execution_config.from_json(json);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.5);
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);
  // model_impl is no longer canonicalized: the raw "py" alias is preserved and
  // recognized via is_python_model_impl(). from_json still mirrors it into the
  // matching gflag.
  EXPECT_EQ(model_config.model_impl(), "py");
  EXPECT_TRUE(ModelConfig::is_python_model_impl(model_config.model_impl()));
  // model and python_model_path are command-line-only: from_json neither reads
  // them nor touches their gflags, so both keep their pre-call values.
  EXPECT_EQ(model_config.python_model_path(), "");
  EXPECT_TRUE(execution_config.disable_graph_warmup());
  EXPECT_TRUE(execution_config.enable_graph());
  EXPECT_TRUE(execution_config.enable_fia_decode());

  EXPECT_EQ(FLAGS_model_impl, "py");
  EXPECT_EQ(FLAGS_python_model_path, old_python_model_path);
  EXPECT_TRUE(FLAGS_disable_graph_warmup);
  EXPECT_TRUE(FLAGS_enable_graph);
  EXPECT_TRUE(FLAGS_enable_fia_decode);

  EXPECT_EQ(kv_cache_config.kv_cache_dtype(), "auto");
  EXPECT_EQ(kv_cache_config.indexer_cache_dtype(), "auto");
  EXPECT_EQ(scheduler_config.max_decode_token_per_sequence(), 256);
}

TEST(ExecutionConfigTest, GraphWarmupIsEnabledByDefault) {
  const ExecutionConfig execution_config;

  EXPECT_FALSE(execution_config.disable_graph_warmup());
}

TEST(ExecutionConfigTest, RemovedPythonGraphBackendWarnsWithoutEnablingGraphs) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("logtostderr", "true");
  ExecutionConfig execution_config;
  const JsonReader json = config::parse_json_string(
      R"json({"python_graph_backend":"cudagraphs"})json");

  testing::internal::CaptureStderr();
  execution_config.from_json(json);
  const std::string warning = testing::internal::GetCapturedStderr();

  EXPECT_FALSE(execution_config.enable_graph());
  EXPECT_NE(
      warning.find("python_graph_backend has been removed and is ignored"),
      std::string::npos);
  EXPECT_NE(warning.find("enable_graph=true"), std::string::npos);
}

TEST(ExecutionConfigTest, RemovedPythonGraphBackendDoesNotOverrideEnableGraph) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("logtostderr", "true");
  ExecutionConfig execution_config;
  const JsonReader json = config::parse_json_string(
      R"json({"python_graph_backend":"off","enable_graph":true})json");

  testing::internal::CaptureStderr();
  execution_config.from_json(json);
  const std::string warning = testing::internal::GetCapturedStderr();

  EXPECT_TRUE(execution_config.enable_graph());
  EXPECT_NE(
      warning.find("python_graph_backend has been removed and is ignored"),
      std::string::npos);
}

TEST(ExecutionConfigTest, EnableGraphWithoutRemovedBackendDoesNotWarn) {
  google::FlagSaver flag_saver;
  google::SetCommandLineOption("logtostderr", "true");
  ExecutionConfig execution_config;
  const JsonReader json =
      config::parse_json_string(R"json({"enable_graph":true})json");

  testing::internal::CaptureStderr();
  execution_config.from_json(json);
  const std::string warning = testing::internal::GetCapturedStderr();

  EXPECT_TRUE(execution_config.enable_graph());
  EXPECT_TRUE(warning.empty());
}

TEST(KVCacheConfigValidationTest, AcceptsSupportedIndexerCacheDtypes) {
  KVCacheConfig config;

  config.indexer_cache_dtype("auto");
  config.validate();

  config.indexer_cache_dtype("int8");
  config.validate();
}

TEST(KVCacheConfigValidationTest, RejectsUnsupportedIndexerCacheDtypes) {
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype("fp8");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype("INT8");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
  EXPECT_DEATH(
      {
        KVCacheConfig config;
        config.indexer_cache_dtype(" int8 ");
        config.validate();
      },
      "indexer_cache_dtype.*auto.*int8");
}

TEST(KVCacheConfigValidationTest, ValidatesDecodeHostBudgetByteRange) {
  constexpr double kFirstOverflowingGiB = 8589934592.0;
  KVCacheConfig config;
  config.decode_dsa_host_memory_gb(std::nextafter(kFirstOverflowingGiB, 0.0));
  config.validate();
  EXPECT_EQ(config.decode_dsa_host_memory_bytes(),
            std::numeric_limits<int64_t>::max() - 1023);

  config.decode_dsa_host_memory_gb(kFirstOverflowingGiB);
  EXPECT_DEATH(config.validate(), "Decode DSA Host budget.*int64 byte count");
}

TEST(ConfigJsonTest, ParallelConfigHandlesKvSplitSize) {
  // from_json writes the resolved value back into FLAGS_kv_split_size, and a
  // direct FLAGS_ assignment cannot restore gflags' is_default bit. Scope a
  // FlagSaver around each parse so every case starts with both the value and
  // the bit restored, and no state leaks to sibling tests.
  {
    google::FlagSaver flag_saver;
    const JsonReader json = config::parse_json_string(
        R"json({"cp_size": 1, "kv_split_size": 2})json");
    ParallelConfig parallel_config;
    parallel_config.from_json(json);

    EXPECT_EQ(parallel_config.cp_size(), 1);
    EXPECT_EQ(parallel_config.kv_split_size(), 2);
    EXPECT_EQ(parallel_config.kv_split_size_effective(), 2);
  }

  // kv_split_size=0 inherits cp_size. The layerwise admission reads this
  // effective width, so lock the inherited values that decide whether CP>1 is
  // rejected as a sharded layout.
  {
    google::FlagSaver flag_saver;
    const JsonReader inherit_json = config::parse_json_string(
        R"json({"cp_size": 4, "kv_split_size": 0})json");
    ParallelConfig inherit_config;
    inherit_config.from_json(inherit_json);
    EXPECT_EQ(inherit_config.cp_size(), 4);
    EXPECT_EQ(inherit_config.kv_split_size(), 0);
    EXPECT_EQ(inherit_config.kv_split_size_effective(), 4);
  }

  {
    google::FlagSaver flag_saver;
    const JsonReader single_json = config::parse_json_string(
        R"json({"cp_size": 1, "kv_split_size": 0})json");
    ParallelConfig single_config;
    single_config.from_json(single_json);
    EXPECT_EQ(single_config.kv_split_size_effective(), 1);
  }
}

TEST(KVCacheStoreConfigTest, ReadsAndExportsRdmaDevices) {
  KVCacheStoreConfig default_config;
  EXPECT_TRUE(default_config.store_rdma_devices().empty());
  const std::vector<std::string>& option_names =
      KVCacheStoreConfig::option_category().option_names;
  EXPECT_NE(
      std::find(option_names.begin(), option_names.end(), "store_rdma_devices"),
      option_names.end());

  JsonReader json_config = config::parse_json_string(
      R"json({"store_rdma_devices":"mlx5_0,mlx5_1"})json");
  KVCacheStoreConfig config;
  config.from_json(json_config);
  EXPECT_EQ(config.store_rdma_devices(), "mlx5_0,mlx5_1");

  nlohmann::ordered_json exported;
  config.append_config_json(exported);
  EXPECT_EQ(exported.at("store_rdma_devices").get<std::string>(),
            "mlx5_0,mlx5_1");
}

TEST(KVCacheStoreConfigTest, DecodeStoreMemoryOnlyIsOptIn) {
  KVCacheStoreConfig config;
  EXPECT_FALSE(config.decode_store_memory_only());
  const JsonReader reader =
      config::parse_json_string(R"json({"decode_store_memory_only":true})json");
  config.from_json(reader);
  EXPECT_TRUE(config.decode_store_memory_only());
  nlohmann::ordered_json json = nlohmann::ordered_json::object();
  config.append_config_json(json);
  EXPECT_EQ(json.at("decode_store_memory_only"), true);
  google::CommandLineFlagInfo info;
  EXPECT_TRUE(
      google::GetCommandLineFlagInfo("decode_store_memory_only", &info));
}

TEST(ConfigJsonTest, RegistersContextParallelCommandLineOptions) {
  google::CommandLineFlagInfo flag_info;
  EXPECT_TRUE(google::GetCommandLineFlagInfo("cp_size", &flag_info));
  EXPECT_EQ(flag_info.default_value, "1");
  EXPECT_TRUE(google::GetCommandLineFlagInfo("kv_split_size", &flag_info));
  EXPECT_EQ(flag_info.default_value, "1");

  const std::string removed_flag = std::string("enable_") + "prefill_sp";
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo(removed_flag.c_str(), &flag_info));
}

TEST(ConfigJsonTest, RegistersExplicitFiaDecodeCommandLineOption) {
  google::CommandLineFlagInfo flag_info;
  EXPECT_TRUE(google::GetCommandLineFlagInfo("enable_fia_decode", &flag_info));
  EXPECT_EQ(flag_info.default_value, "false");
  EXPECT_FALSE(
      google::GetCommandLineFlagInfo("disable_fia_decode", &flag_info));

  const ExecutionConfig execution_config;
  EXPECT_FALSE(execution_config.enable_fia_decode());
}

TEST(ConfigJsonTest, LoadJsonFileReadsConfigFixture) {
  // The fixture sets more keys than ConfigFlagGuard restores, and from_json
  // writes every resolved value back into its FLAGS_ global. FlagSaver reverts
  // all of those writes so this fixture cannot leak flag state (values or the
  // is_default bit) into later tests when GoogleTest shuffles the order.
  google::FlagSaver flag_saver;
  ConfigFlagGuard flag_guard;
  const std::filesystem::path config_path = config_test_file_path();
  ASSERT_TRUE(std::filesystem::exists(config_path)) << config_path;

  const JsonReader json = config::load_json_file(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_EQ(kv_cache_config.block_size(), 24);
  EXPECT_EQ(kv_cache_config.max_cache_size(), 1048576);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.65);
  EXPECT_EQ(kv_cache_config.kv_cache_dtype(), "int8");
  EXPECT_EQ(kv_cache_config.indexer_cache_dtype(), "int8");
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(kv_cache_config.xxh3_128bits_seed(), 2048);
  EXPECT_EQ(kv_cache_config.phy_page_granularity_size(), 4096);

  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 2048);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 32);
  EXPECT_TRUE(scheduler_config.enable_schedule_overlap());
  EXPECT_DOUBLE_EQ(scheduler_config.prefill_scheduling_memory_usage_threshold(),
                   0.75);
  EXPECT_EQ(scheduler_config.decode_reserved_tokens_per_request(), 256);
  EXPECT_FALSE(scheduler_config.enable_chunked_prefill());
  EXPECT_EQ(scheduler_config.max_tokens_per_chunk_for_prefill(), 512);
  EXPECT_EQ(scheduler_config.chunked_match_frequency(), 3);
  EXPECT_TRUE(scheduler_config.use_zero_evict());
  EXPECT_EQ(scheduler_config.max_decode_token_per_sequence(), 128);
  EXPECT_EQ(scheduler_config.priority_strategy(), "priority");
  EXPECT_FALSE(scheduler_config.enable_online_preempt_offline());
  EXPECT_DOUBLE_EQ(scheduler_config.aggressive_coeff(), 1.5);
  EXPECT_DOUBLE_EQ(scheduler_config.starve_threshold(), 2.0);
  EXPECT_FALSE(scheduler_config.enable_starve_prevent());
}

TEST(ConfigJsonTest, InitializeLoadsConfigJsonFileFromFlag) {
  ConfigFlagGuard config_flag_guard;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() / "xllm_config_json_test.json";
  write_config_file(config_path, kInlineConfig);

  ConfigJsonFileFlagGuard flag_guard(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize();

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, InitializeReusesCachedConfigJsonForSameFile) {
  ConfigFlagGuard config_flag_guard;
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_cached.json";
  write_config_file(config_path, kInlineConfig);

  ConfigJsonFileFlagGuard flag_guard(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize();

  write_config_file(config_path, kUpdatedConfig);

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, MalformedJsonFileKeepsFlagDefaults) {
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_malformed.json";
  write_config_file(config_path, kMalformedConfig);

  ConfigJsonFileFlagGuard flag_guard(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize();

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 128);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 10240);

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, MissingJsonFileKeepsFlagDefaults) {
  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_json_test_missing.json";
  std::filesystem::remove(config_path);

  ConfigJsonFileFlagGuard flag_guard(config_path.string());

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize();

  KVCacheStoreConfig kv_cache_store_config;
  kv_cache_store_config.initialize();

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 128);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.8);
  EXPECT_EQ(kv_cache_store_config.prefetch_timeout(), 120000u);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 10240);
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 200);
}

TEST(ConfigPrecedenceTest, CommandLineFlagOverridesJson) {
  // FlagSaver restores both flag values and their is_default bit, so the
  // simulated command-line flags below do not leak into other tests.
  google::FlagSaver flag_saver;

  // Simulate `--block_size=64 --max_tokens_per_batch=2048 --model_impl=native`.
  google::SetCommandLineOption("block_size", "64");
  google::SetCommandLineOption("max_tokens_per_batch", "2048");
  google::SetCommandLineOption("model_impl", "native");

  // kInlineConfig sets block_size=16, compressed block tokens=4096,
  // max_tokens_per_batch=8192,
  // model_impl="py": all conflict with the command-line values above.
  const JsonReader json = config::parse_json_string(kInlineConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  ModelConfig model_config;
  model_config.from_flags();
  model_config.from_json(json);

  // CLI > Config: the command-line value wins over the JSON entry.
  EXPECT_EQ(kv_cache_config.block_size(), 64);
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 2048);
  EXPECT_EQ(model_config.model_impl(), "native");

  // The FLAGS_ writeback must not clobber the command-line value either.
  EXPECT_EQ(FLAGS_block_size, 64);
  EXPECT_EQ(FLAGS_max_tokens_per_batch, 2048);
  EXPECT_EQ(FLAGS_model_impl, "native");
}

TEST(ConfigPrecedenceTest, JsonOverridesDefaultWhenFlagUnspecified) {
  google::FlagSaver flag_saver;

  // None of these flags are specified on the command line, so JSON must win
  // over the compiled-in defaults.
  ASSERT_FALSE(config::is_flag_specified("block_size"));
  ASSERT_FALSE(config::is_flag_specified("enable_prefix_cache"));
  ASSERT_FALSE(config::is_flag_specified("max_seqs_per_batch"));

  const JsonReader json = config::parse_json_string(kInlineConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  // Config > Defaults.
  EXPECT_EQ(kv_cache_config.block_size(), 16);
  EXPECT_DOUBLE_EQ(kv_cache_config.max_memory_utilization(), 0.5);
  EXPECT_FALSE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);
}

TEST(ConfigPrecedenceTest, KeepsDefaultWhenNeitherCliNorJson) {
  google::FlagSaver flag_saver;

  // Config flags are process-global; pin the flags asserted below to their
  // DEFINE_ defaults so this test is self-contained regardless of sibling
  // tests. FlagSaver reverts these resets when the test ends.
  FLAGS_enable_prefix_cache = true;
  FLAGS_max_seqs_per_batch = 200;
  FLAGS_priority_strategy = "fcfs";

  // kUpdatedConfig only carries block_size and max_tokens_per_batch, so
  // unrelated properties fall back to their defaults.
  const JsonReader json = config::parse_json_string(kUpdatedConfig);

  KVCacheConfig kv_cache_config;
  kv_cache_config.from_flags();
  kv_cache_config.from_json(json);

  SchedulerConfig scheduler_config;
  scheduler_config.from_flags();
  scheduler_config.from_json(json);

  EXPECT_TRUE(kv_cache_config.enable_prefix_cache());
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 200);
  EXPECT_EQ(scheduler_config.priority_strategy(), "fcfs");
}

TEST(ConfigPrecedenceTest, InitializeAppliesCliOverConfigOverDefault) {
  google::FlagSaver flag_saver;

  // Pin the default-asserted flag so this test is self-contained regardless of
  // sibling tests; FlagSaver reverts it on exit.
  FLAGS_max_decode_token_per_sequence = 256;

  const std::filesystem::path config_path =
      std::filesystem::temp_directory_path() /
      "xllm_config_precedence_test.json";
  write_config_file(config_path, kInlineConfig);

  // Command line overrides block_size; JSON still supplies the rest.
  google::SetCommandLineOption("block_size", "64");
  FLAGS_config_json_file = config_path.string();

  KVCacheConfig kv_cache_config;
  kv_cache_config.initialize();

  SchedulerConfig scheduler_config;
  scheduler_config.initialize();

  EXPECT_EQ(kv_cache_config.block_size(), 64);               // CLI    > Config
  EXPECT_EQ(scheduler_config.max_tokens_per_batch(), 8192);  // Config > Default
  EXPECT_EQ(scheduler_config.max_seqs_per_batch(), 64);      // Config > Default
  EXPECT_EQ(scheduler_config.max_decode_token_per_sequence(),
            256);  // Default

  std::filesystem::remove(config_path);
}

TEST(ConfigJsonTest, DumpStartupConfigSkipsWhenDisabled) {
  const std::filesystem::path dump_path =
      std::filesystem::temp_directory_path() /
      "xllm_dump_config_json_test_disabled.json";
  std::filesystem::remove(dump_path);
  DumpConfigJsonFlagGuard flag_guard(dump_path.string());
  FLAGS_enable_dump_config_json = false;

  config::dump_startup_config();

  EXPECT_FALSE(std::filesystem::exists(dump_path));
}

TEST(ConfigJsonTest, DumpStartupConfigWritesNonDefaultValuesOnly) {
  const std::filesystem::path dump_path =
      std::filesystem::temp_directory_path() /
      "xllm_dump_config_json_test_non_default.json";
  std::filesystem::remove(dump_path);
  DumpConfigJsonFlagGuard flag_guard(dump_path.string());
  StartupConfigGuard startup_config_guard;

  ModelConfig::get_instance().model_impl("python").python_model_path(
      "/tmp/xllm-python-model");
  ExecutionConfig::get_instance().enable_graph(true).enable_fia_decode(true);
  KVCacheConfig::get_instance().block_size(256).enable_prefix_cache(false);
  SchedulerConfig::get_instance()
      .max_tokens_per_batch(2048)
      .max_seqs_per_batch(128)
      .enable_chunked_prefill(false);
  FLAGS_enable_dump_config_json = true;

  config::dump_startup_config();

  ASSERT_TRUE(std::filesystem::exists(dump_path));
  const nlohmann::ordered_json config_json = read_json_file(dump_path);
  EXPECT_EQ(config_json.at("model_impl").get<std::string>(), "python");
  EXPECT_TRUE(config_json.at("enable_graph").get<bool>());
  EXPECT_TRUE(config_json.at("enable_fia_decode").get<bool>());
  EXPECT_EQ(config_json.at("block_size").get<int32_t>(), 256);
  EXPECT_FALSE(config_json.at("enable_prefix_cache").get<bool>());
  EXPECT_EQ(config_json.at("max_tokens_per_batch").get<int32_t>(), 2048);
  EXPECT_EQ(config_json.at("max_seqs_per_batch").get<int32_t>(), 128);
  EXPECT_FALSE(config_json.at("enable_chunked_prefill").get<bool>());

  // model and python_model_path are command-line-only: never dumped, even when
  // set to a non-default value.
  EXPECT_FALSE(config_json.contains("model"));
  EXPECT_FALSE(config_json.contains("python_model_path"));
  EXPECT_FALSE(config_json.contains("max_cache_size"));
  EXPECT_FALSE(config_json.contains("kv_cache_dtype"));
  EXPECT_FALSE(config_json.contains("indexer_cache_dtype"));
  EXPECT_FALSE(config_json.contains("priority_strategy"));

  std::filesystem::remove(dump_path);
}

}  // namespace
TEST(SchedulerRoutingConfigTest, ReadsCacheAwareOptions) {
  google::FlagSaver flag_saver;
  SchedulerConfig defaults;
  EXPECT_EQ(defaults.dp_balance_abs_threshold(), 10);
  EXPECT_DOUBLE_EQ(defaults.dp_balance_rel_threshold(), 1.5);
  EXPECT_DOUBLE_EQ(defaults.dp_cache_threshold(), 0.5);
  SchedulerConfig configured;
  configured.from_json(config::parse_json_string(
      R"json({"dp_balance_abs_threshold":7,
              "dp_balance_rel_threshold":1.25,"dp_cache_threshold":0.75})json"));
  EXPECT_EQ(configured.dp_balance_abs_threshold(), 7);
  EXPECT_DOUBLE_EQ(configured.dp_balance_rel_threshold(), 1.25);
  EXPECT_DOUBLE_EQ(configured.dp_cache_threshold(), 0.75);
  nlohmann::ordered_json output;
  configured.append_config_json(output);
  EXPECT_FALSE(output.contains("dp_routing_policy"));
  EXPECT_EQ(output.at("dp_balance_abs_threshold"), 7);
}

}  // namespace xllm
