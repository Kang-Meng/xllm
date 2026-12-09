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

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

class SchedulerConfig final {
 public:
  SchedulerConfig() = default;
  ~SchedulerConfig() = default;

  static SchedulerConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void append_config_json(nlohmann::ordered_json& config_json) const;
  void initialize();

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "SCHEDULER OPTIONS",
        {"max_tokens_per_batch",
         "max_seqs_per_batch",
         "request_queue_size",
         "enable_schedule_overlap",
         "prefill_scheduling_memory_usage_threshold",
         "decode_reserved_tokens_per_request",
         "enable_chunked_prefill",
         "max_tokens_per_chunk_for_prefill",
         "linear_checkpoint_align_size",
         "chunked_match_frequency",
         "use_zero_evict",
         "max_decode_token_per_sequence",
         "priority_strategy",
         "enable_mix_batch",
         "enable_online_preempt_offline",
         "aggressive_coeff",
         "starve_threshold",
         "enable_starve_prevent",
         "enable_dp_fair_token_budget",
         "dp_balance_abs_threshold",
         "dp_balance_rel_threshold",
         "dp_cache_threshold"}};
    return kOptionCategory;
  }

  PROPERTY(int32_t, dp_balance_abs_threshold) = 10;
  PROPERTY(double, dp_balance_rel_threshold) = 1.5;
  PROPERTY(double, dp_cache_threshold) = 0.5;

  PROPERTY(int32_t, max_tokens_per_batch) = 10240;

  PROPERTY(int32_t, max_seqs_per_batch) = 200;

  PROPERTY(bool, enable_schedule_overlap) = false;

  PROPERTY(double, prefill_scheduling_memory_usage_threshold) = 0.95;

  // PD DECODE only. Tokens of growth kept free per admitted decode request
  // when admitting new requests or restoring preempted ones; 0 disables it.
  // Linear-state and embedding slots are not counted.
  PROPERTY(int32_t, decode_reserved_tokens_per_request) = 512;

  PROPERTY(bool, enable_chunked_prefill) = true;

  PROPERTY(int32_t, max_tokens_per_chunk_for_prefill) = -1;

  // Token multiple used to align LINEAR prompt-tail checkpoints across
  // heterogeneous kv_split instances sharing a Store. 0 uses the local folded
  // kv_block_size; non-zero must be >= folded kv_block_size and a multiple of
  // it.
  PROPERTY(int32_t, linear_checkpoint_align_size) = 0;

  size_t resolve_linear_checkpoint_align_size(size_t kv_block_size) const;

  PROPERTY(int32_t, chunked_match_frequency) = 2;

  PROPERTY(int32_t, request_queue_size) = 100000;

  PROPERTY(bool, use_zero_evict) = false;

  PROPERTY(int32_t, max_decode_token_per_sequence) = 256;

  PROPERTY(std::string, priority_strategy) = "fcfs";

  PROPERTY(bool, enable_mix_batch) = true;

  PROPERTY(bool, enable_online_preempt_offline) = true;

  PROPERTY(double, aggressive_coeff) = 1.0;

  PROPERTY(double, starve_threshold) = 1.0;

  PROPERTY(bool, enable_starve_prevent) = true;

  // Fair per-DP-group token budget for prefill scheduling on disagg PD
  // PREFILL instances. Each DP group can receive at most
  // max_tokens_per_batch / dp_size tokens per scheduling round (floored at
  // one prefill chunk), which also bounds the DSV4 SWA burst on any single
  // rank to the per-group share.
  PROPERTY(bool, enable_dp_fair_token_budget) = true;
};

}  // namespace xllm
