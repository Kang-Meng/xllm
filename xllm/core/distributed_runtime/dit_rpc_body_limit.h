/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#include "core/platform/platform.h"

namespace xllm {

// BRPC checks the receiving process's limit, including its protocol envelope.
class DiTRpcBodyLimit final {
 public:
  explicit DiTRpcBodyLimit(const std::string& model_type)
      : applies_(Platform::is_mlu() && model_type == "QwenImage21Pipeline") {
    if (!applies_) {
      return;
    }
    std::lock_guard lock(mutex_);
    if (++active_engines_ == 1) {
      const auto flag = gflags::GetCommandLineFlagInfoOrDie("max_body_size");
      // One 2048x2048 FP32 RGBA tensor already occupies the default 64 MiB.
      if (flag.is_default && std::stoull(flag.current_value) < kMinBodyBytes) {
        previous_default_ = flag.default_value;
        set_default(std::to_string(kMinBodyBytes));
      }
    }
  }

  ~DiTRpcBodyLimit() {
    if (!applies_) {
      return;
    }
    std::lock_guard lock(mutex_);
    if (--active_engines_ == 0 && !previous_default_.empty()) {
      // SET_FLAGS_DEFAULT preserves any explicit value set during inference.
      set_default(previous_default_);
      previous_default_.clear();
    }
  }

  DiTRpcBodyLimit(const DiTRpcBodyLimit&) = delete;
  DiTRpcBodyLimit& operator=(const DiTRpcBodyLimit&) = delete;

 private:
  static void set_default(const std::string& value) {
    CHECK(!gflags::SetCommandLineOptionWithMode(
               "max_body_size", value.c_str(), gflags::SET_FLAGS_DEFAULT)
               .empty());
  }

  static constexpr uint64_t kMinBodyBytes = 128ULL * 1024 * 1024;
  inline static std::mutex mutex_;
  inline static size_t active_engines_ = 0;
  inline static std::string previous_default_;
  const bool applies_;
};

}  // namespace xllm
