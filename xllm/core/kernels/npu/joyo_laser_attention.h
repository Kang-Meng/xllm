/* Copyright 2026 The xLLM Authors.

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

#if defined(USE_NPU)
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/utils.h"

namespace xllm::joyo_v2 {

inline constexpr int64_t kLaserMaxRows = 147456;

inline constexpr double kLaserInputScale = 256.0;
inline constexpr int64_t kLaserMinSequenceLength = 8192;

inline torch::Tensor laser_bnsd(const torch::Tensor& query,
                                const torch::Tensor& key,
                                const torch::Tensor& value,
                                double input_scale) {
  const auto q_rows = query.size(2);
  const auto kv_rows = key.size(2);
  auto pad_rows = [](const torch::Tensor& input, int64_t rows) {
    const int64_t padded_rows = ((rows + 255) / 256) * 256;

    if (padded_rows == rows) {
      return input.contiguous();
    }
    auto tail = torch::zeros(
        {input.size(0), input.size(1), padded_rows - rows, input.size(3)},
        input.options());
    return torch::cat({input, tail}, /*dim=*/2).contiguous();
  };
  auto q = pad_rows(input_scale == 1.0 ? query : query / input_scale, q_rows);
  auto k = pad_rows(input_scale == 1.0 ? key : key / input_scale, kv_rows);
  auto scaled_value = input_scale == 1.0 ? value : value / input_scale;
  auto v = pad_rows(scaled_value.to(torch::kHalf), kv_rows);
  const int64_t padded_kv_rows = v.size(2);
  int64_t pre_tokens = 2147483647;
  if (kv_rows % 256 != 0) {
    pre_tokens = padded_kv_rows - kv_rows;
  }
  const int64_t next_tokens = 1;
  // The BF16 Laser variant writes BF16 output, while the FP16 variant writes
  // FP32 output. Both variants keep FP32 softmax statistics.
  const torch::ScalarType output_type = query.scalar_type() == torch::kBFloat16
                                            ? torch::kBFloat16
                                            : torch::kFloat;
  auto output = torch::empty(q.sizes(), q.options().dtype(output_type));
  auto softmax = torch::empty({q.size(0), q.size(1), q.size(2)},
                              q.options().dtype(torch::kFloat));
  const std::optional<torch::Tensor> no_mask;
  const double scale = input_scale * input_scale / std::sqrt(128.0);
  const int64_t heads = q.size(1);
  char layout[] = "BNSD";
  const double keep_probability = 1.0;
  const bool high_precision = true;
  EXEC_NPU_CMD(aclnnLaserAttention,
               q,
               k,
               v,
               no_mask,
               no_mask,
               no_mask,
               scale,
               heads,
               layout,
               keep_probability,
               pre_tokens,
               next_tokens,
               high_precision,
               softmax,
               output);
  auto cropped =
      output.narrow(/*dim=*/2, /*start=*/0, /*length=*/q_rows).contiguous();
  return input_scale == 1.0 ? cropped : cropped * input_scale;
}

// Packed self-attention can run FA once for all samples. SP all-gather
// provides local queries and full KV, so dispatch those rectangles separately.
inline torch::Tensor laser_attention_tnd(const torch::Tensor& query,
                                         const torch::Tensor& key,
                                         const torch::Tensor& value,
                                         at::IntArrayRef query_ends,
                                         at::OptionalIntArrayRef kv_ends) {
  const bool rectangular = kv_ends.has_value();
  const auto keys = kv_ends.value_or(query_ends);
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3 &&
              key.sizes() == value.sizes());
  TORCH_CHECK(!rectangular || (query.is_contiguous() && key.is_contiguous() &&
                               value.is_contiguous()));
  TORCH_CHECK(query.device() == key.device() && key.device() == value.device());
  TORCH_CHECK(query.scalar_type() == key.scalar_type() &&
              key.scalar_type() == value.scalar_type());
  TORCH_CHECK(query.scalar_type() == torch::kBFloat16 ||
              (rectangular && query.scalar_type() == torch::kHalf));
  TORCH_CHECK(query.size(2) > 0 && query.size(2) == key.size(2) &&
              key.size(1) > 0 && query.size(1) > 0 &&
              query.size(1) % key.size(1) == 0);
  TORCH_CHECK(query_ends.size() >= 2 && query_ends.size() == keys.size() &&
              query_ends.front() == 0 && keys.front() == 0 &&
              query_ends.back() == query.size(0) &&
              keys.back() == key.size(0) &&
              std::is_sorted(query_ends.begin(), query_ends.end()) &&
              std::is_sorted(keys.begin(), keys.end()));
  const bool laser_device = query.size(2) == 128 && kernel::npu::is_ascend_a3();
  auto can_use_laser = [&](int64_t q, int64_t kv) {
    return laser_device && q > 0 && q <= kLaserMaxRows &&
           kv >= kLaserMinSequenceLength && kv <= kLaserMaxRows;
  };
  // The FP16 variant is served by Laser only, because the fused-attention
  // fallback below is BF16. Every attended segment must pass the Laser
  // limits, so reject the call before any segment is launched.
  const bool fp16 = query.scalar_type() == torch::kHalf;
  if (fp16) {
    for (size_t i = 1; i < keys.size(); ++i) {
      const int64_t q_rows = query_ends[i] - query_ends[i - 1];
      const int64_t kv_rows = keys[i] - keys[i - 1];
      TORCH_CHECK(q_rows == 0 || kv_rows == 0 || can_use_laser(q_rows, kv_rows),
                  "FP16 LaserAttention needs head dimension 128 on "
                  "Ascend910_93 with at most ",
                  kLaserMaxRows,
                  " query rows and between ",
                  kLaserMinSequenceLength,
                  " and ",
                  kLaserMaxRows,
                  " key rows per attended segment; use BF16 for the "
                  "fused-attention fallback");
    }
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(query.size(2)));
  auto flash = [&](const torch::Tensor& q,
                   const torch::Tensor& k,
                   const torch::Tensor& v,
                   c10::string_view layout,
                   at::OptionalIntArrayRef ends = std::nullopt) {
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16,
                "FA fallback requires BF16");
    return std::get<0>(at_npu::native::custom_ops::npu_fusion_attention(
        q,
        k,
        v,
        q.size(1),
        layout,
        {},
        {},
        {},
        scale,
        1.0,
        /*pre_tockens=*/2147483647,
        /*next_tockens=*/2147483647,
        /*inner_precise=*/0,
        /*prefix=*/std::nullopt,
        ends,
        ends));
  };
  if (!rectangular) {
    bool any_laser = false;
    for (size_t i = 1; i < keys.size(); ++i) {
      const auto rows = keys[i] - keys[i - 1];
      any_laser |= can_use_laser(rows, rows);
    }
    if (!any_laser) {
      return flash(query, key, value, "TND", keys.slice(1));
    }
  }
  std::vector<torch::Tensor> outputs;
  for (size_t i = 1; i < keys.size(); ++i) {
    const auto q_rows = query_ends[i] - query_ends[i - 1];
    const auto kv_rows = keys[i] - keys[i - 1];
    if (q_rows == 0) continue;
    auto q = query.narrow(0, query_ends[i - 1], q_rows);
    if (kv_rows == 0) {
      // Segments without keys return zeros in the output dtype, so that the
      // FP16 result stays one FP32 tensor.
      outputs.push_back(torch::zeros(
          q.sizes(),
          q.options().dtype(fp16 ? torch::kFloat : q.scalar_type())));
      continue;
    }
    auto k = key.narrow(0, keys[i - 1], kv_rows);
    auto v = value.narrow(0, keys[i - 1], kv_rows);
    TORCH_CHECK(!rectangular || query.size(2) == 128,
                "Rectangular LaserAttention expects head dimension 128");
    const bool laser = can_use_laser(q_rows, kv_rows);
    if (!rectangular && !laser) {
      outputs.push_back(flash(q, k, v, "TND", at::IntArrayRef(&q_rows, 1)));
      continue;
    }
    q = q.transpose(0, 1).unsqueeze(0).contiguous();
    k = k.transpose(0, 1).unsqueeze(0).contiguous();
    v = v.transpose(0, 1).unsqueeze(0).contiguous();
    auto out =
        laser ? laser_bnsd(q, k, v, kLaserInputScale) : flash(q, k, v, "BNSD");
    outputs.push_back(out.squeeze(0).transpose(0, 1).contiguous());
  }
  TORCH_CHECK(!outputs.empty(),
              "LaserAttention requires at least one query row");
  return outputs.size() == 1 ? outputs.front() : torch::cat(outputs, 0);
}

}  // namespace xllm::joyo_v2
#endif
