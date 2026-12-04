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

#include "core/framework/config/speculative_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_string(draft_model, "", "draft hf model path to the model file.");

DEFINE_int32(num_speculative_tokens, 0, "Number of speculative tokens.");

DEFINE_string(speculative_algorithm,
              "MTP",
              "Speculative decoding algorithm. Supported options: MTP, Eagle3, "
              "Suffix, DFlash, DFlash2 (NPU/MLU), DSpark. Default is MTP.");

DEFINE_int32(speculative_suffix_cache_max_depth,
             64,
             "Maximum suffix tree depth for suffix speculative decoding.");

DEFINE_int32(speculative_suffix_max_cached_requests,
             -1,
             "Maximum globally cached requests for suffix speculation (-1 "
             "unlimited, 0 disabled).");

DEFINE_bool(enable_probabilistic_draft,
            false,
            "Drafts sample from their distribution (emitting q for rejection "
            "sampling); the default is greedy argmax.");

DEFINE_string(
    acceptance_rate_per_pos,
    "",
    "Comma-separated per-position unconditional acceptance rates for "
    "synthetic rejection sampling, for example 0.9,0.6,0.3. The number of "
    "rates must equal num_speculative_tokens and values must be in [0,1] "
    "and non-increasing. JSON uses a numeric array.");

DEFINE_double(
    acceptance_length,
    -1.0,
    "Target mean committed-token length for synthetic rejection sampling, "
    "in [1, num_speculative_tokens + 1]. Mutually exclusive with "
    "acceptance_rate_per_pos; -1 means unset.");

DEFINE_bool(enable_mtp_draft_body_tp1,
            false,
            "Whether to run the MTP draft body with tensor-parallel size 1 "
            "while keeping the draft LMHead on the target TP group.");

namespace xllm {
namespace {

std::vector<double> parse_acceptance_rate_per_pos(const nlohmann::json& value) {
  CHECK(value.is_array() && !value.empty())
      << "acceptance_rate_per_pos must be a nonempty numeric array";
  std::vector<double> rates;
  rates.reserve(value.size());
  for (const auto& rate : value) {
    CHECK(rate.is_number())
        << "acceptance_rate_per_pos must contain only numeric values";
    rates.emplace_back(rate.get<double>());
  }
  return rates;
}

std::vector<double> acceptance_length_to_rates(double length,
                                               int32_t num_draft_tokens) {
  const double expected_accepted_drafts = length - 1.0;
  const int32_t full_drafts =
      static_cast<int32_t>(std::floor(expected_accepted_drafts));
  std::vector<double> rates(static_cast<size_t>(num_draft_tokens), 0.0);
  for (int32_t i = 0; i < std::min(full_drafts, num_draft_tokens); ++i) {
    rates[static_cast<size_t>(i)] = 1.0;
  }
  if (full_drafts < num_draft_tokens) {
    rates[static_cast<size_t>(full_drafts)] =
        expected_accepted_drafts - full_drafts;
  }
  return rates;
}

std::string serialize_rates(const std::vector<double>& rates) {
  const std::string serialized = nlohmann::json(rates).dump();
  return serialized.substr(1, serialized.size() - 2);
}

}  // namespace

bool SpeculativeConfig::is_eagle3_algorithm(std::string_view algorithm) {
  return boost::iequals(algorithm, /*Input=*/"Eagle3");
}

bool SpeculativeConfig::is_suffix_algorithm(std::string_view algorithm) {
  return boost::iequals(algorithm, /*Input=*/"Suffix");
}

std::size_t SpeculativeConfig::num_lookahead_tokens(
    int32_t num_speculative_tokens,
    std::string_view algorithm,
    bool is_draft_engine) {
  return !is_draft_engine && num_speculative_tokens > 0 &&
                 is_eagle_family(algorithm)
             ? 1
             : 0;
}

bool SpeculativeConfig::drives_constraint_channel(std::string_view algorithm) {
  return is_mtp_algorithm(algorithm) ||
         is_block_diffusion_algorithm(algorithm) ||
         is_suffix_algorithm(algorithm);
}

bool SpeculativeConfig::uses_ssm_engine(std::string_view draft_model_path,
                                        std::string_view algorithm,
                                        int32_t num_speculative_tokens) {
  return !draft_model_path.empty() ||
         (is_suffix_algorithm(algorithm) && num_speculative_tokens > 0);
}

bool SpeculativeConfig::requires_aux_hidden_capture(
    std::string_view algorithm) {
  return is_eagle3_algorithm(algorithm) ||
         is_block_diffusion_algorithm(algorithm);
}

bool SpeculativeConfig::is_dflash_family(std::string_view algorithm) {
  return is_dflash_algorithm(algorithm) || is_dflash2_algorithm(algorithm);
}

bool SpeculativeConfig::is_block_diffusion_algorithm(
    std::string_view algorithm) {
  return is_dflash_family(algorithm) || is_dspark_algorithm(algorithm);
}

int64_t SpeculativeConfig::num_decode_tokens_per_req(
    int32_t num_speculative_tokens,
    std::string_view algorithm,
    bool is_draft_engine) {
  if (is_draft_engine) {
    if (is_dspark_algorithm(algorithm)) {
      return num_speculative_tokens;
    }
    if (!is_dflash_family(algorithm)) {
      return 1;
    }
  }
  return static_cast<int64_t>(num_speculative_tokens) + 1;
}

bool SpeculativeConfig::owns_replicated_kv_cache(std::string_view algorithm) {
  return is_dflash_family(algorithm);
}

bool SpeculativeConfig::is_eagle_family(std::string_view algorithm) {
  return is_mtp_algorithm(algorithm) || is_eagle3_algorithm(algorithm);
}

bool SpeculativeConfig::supports_host_kv_cache(std::string_view algorithm) {
  return is_eagle_family(algorithm) || is_block_diffusion_algorithm(algorithm);
}

const OptionCategory& SpeculativeConfig::option_category() {
  static const OptionCategory kOptionCategory = {
      "SPECULATIVE OPTIONS",
      {"draft_model",
       "num_speculative_tokens",
       "speculative_algorithm",
       "speculative_suffix_cache_max_depth",
       "speculative_suffix_max_cached_requests",
       "enable_probabilistic_draft",
       "acceptance_rate_per_pos",
       "acceptance_length",
       "enable_mtp_draft_body_tp1"}};
  return kOptionCategory;
}

void SpeculativeConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(draft_model);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(num_speculative_tokens);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_algorithm);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_suffix_cache_max_depth);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(speculative_suffix_max_cached_requests);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_probabilistic_draft);
  if (FLAGS_acceptance_rate_per_pos.empty()) {
    acceptance_rate_per_pos({});
  } else {
    acceptance_rate_per_pos(parse_acceptance_rate_per_pos(
        nlohmann::json::parse("[" + FLAGS_acceptance_rate_per_pos + "]",
                              nullptr,
                              /*allow_exceptions=*/false)));
  }
  XLLM_CONFIG_ASSIGN_FROM_FLAG(acceptance_length);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_mtp_draft_body_tp1);
}

void SpeculativeConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(draft_model);
  XLLM_CONFIG_ASSIGN_FROM_JSON(num_speculative_tokens);
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_algorithm);
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_suffix_cache_max_depth);
  XLLM_CONFIG_ASSIGN_FROM_JSON(speculative_suffix_max_cached_requests);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_probabilistic_draft);
  if (!config::is_flag_specified("acceptance_rate_per_pos") &&
      json.contains("acceptance_rate_per_pos")) {
    acceptance_rate_per_pos(parse_acceptance_rate_per_pos(
        *json.resolve("acceptance_rate_per_pos")));
    FLAGS_acceptance_rate_per_pos = serialize_rates(acceptance_rate_per_pos());
  }
  XLLM_CONFIG_ASSIGN_FROM_JSON(acceptance_length);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_mtp_draft_body_tp1);
}

void SpeculativeConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const SpeculativeConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, draft_model);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, num_speculative_tokens);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_algorithm);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_suffix_cache_max_depth);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, speculative_suffix_max_cached_requests);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_probabilistic_draft);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, acceptance_rate_per_pos);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, acceptance_length);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_mtp_draft_body_tp1);
}

SpeculativeConfig& SpeculativeConfig::get_instance() {
  static SpeculativeConfig config;
  return config;
}

void SpeculativeConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  validate();
  if (acceptance_rate_per_pos().empty() && acceptance_length() != -1.0) {
    acceptance_rate_per_pos(acceptance_length_to_rates(
        acceptance_length(), num_speculative_tokens()));
    acceptance_length(-1.0);
    FLAGS_acceptance_rate_per_pos = serialize_rates(acceptance_rate_per_pos());
    FLAGS_acceptance_length = -1.0;
  }
}

void SpeculativeConfig::validate() const {
  CHECK_LT(num_speculative_tokens(), std::numeric_limits<int32_t>::max())
      << "speculative verification width exceeds int32 range";
  if (enable_probabilistic_draft()) {
    const std::string& algorithm = speculative_algorithm();
    CHECK(is_mtp_algorithm(algorithm) || is_eagle3_algorithm(algorithm) ||
          is_dspark_algorithm(algorithm) || is_dflash2_algorithm(algorithm))
        << algorithm
        << " does not support enable_probabilistic_draft. Supported: MTP, "
           "DSpark, DFlash2, Eagle3.";
  }

  const bool has_rates = !acceptance_rate_per_pos().empty();
  const bool has_length = acceptance_length() != -1.0;
  if (!has_rates && !has_length) {
    return;
  }

  CHECK_GT(num_speculative_tokens(), 0)
      << "synthetic rejection sampling requires num_speculative_tokens > 0";
  CHECK(has_rates != has_length)
      << "acceptance_rate_per_pos and acceptance_length are mutually "
         "exclusive";
  if (has_length) {
    CHECK(std::isfinite(acceptance_length()) && acceptance_length() >= 1.0 &&
          acceptance_length() <= num_speculative_tokens() + 1.0)
        << "acceptance_length must be in [1, " << num_speculative_tokens() + 1
        << "], got " << acceptance_length();
    return;
  }

  const std::vector<double>& rates = acceptance_rate_per_pos();
  CHECK_EQ(rates.size(), static_cast<size_t>(num_speculative_tokens()))
      << "acceptance_rate_per_pos length must equal num_speculative_tokens";
  for (size_t i = 0; i < rates.size(); ++i) {
    CHECK(std::isfinite(rates[i]) && rates[i] >= 0.0 && rates[i] <= 1.0)
        << "acceptance_rate_per_pos entries must be in [0, 1], got " << rates[i]
        << " at position " << i;
    if (i > 0) {
      CHECK_LE(rates[i], rates[i - 1])
          << "acceptance_rate_per_pos must be non-increasing";
    }
  }
}

}  // namespace xllm
