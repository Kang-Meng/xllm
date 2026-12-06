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

#include <ATen/Dispatch.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/musa/sampling.cuh"
#include "core/kernels/musa/sampling.h"

namespace xllm::kernel::musa {

using sampling_detail::check_sampling_logits;
using sampling_detail::check_sampling_mask;
using sampling_detail::init_sampling_rng;
using sampling_detail::kMaxGridY;
using sampling_detail::kSamplingThreads;
using sampling_detail::kSamplingTile;
using sampling_detail::merge_sampling_tiles;
using sampling_detail::sampling_argmax;
using sampling_detail::sampling_log1mexp;
using sampling_detail::sampling_open_uniform;
using sampling_detail::sampling_rng;
using sampling_detail::sampling_sum;
using sampling_detail::tile_gumbel_argmax;

namespace {

template <typename T>
__device__ __forceinline__ void compute_tile_stats(const T* logits,
                                                   int64_t vocab,
                                                   int64_t tile,
                                                   bool greedy,
                                                   float* stats,
                                                   int64_t* tile_token,
                                                   float* scores,
                                                   int64_t* tokens) {
  const int64_t begin = tile * kSamplingTile;
  const int64_t end =
      begin + kSamplingTile < vocab ? begin + kSamplingTile : vocab;
  float best_score = -INFINITY;
  int64_t best_token = begin;
  for (int64_t token = begin + threadIdx.x; token < end;
       token += kSamplingThreads) {
    const float score = fmaxf(static_cast<float>(logits[token]), -INFINITY);
    if (score > best_score || (score == best_score && token < best_token)) {
      best_score = score;
      best_token = token;
    }
  }
  const int64_t selected =
      sampling_argmax(best_score, best_token, scores, tokens);
  const float maximum = scores[0];
  float sum = 0.0f;
  if (!greedy) {
    if (maximum != -INFINITY) {
      for (int64_t token = begin + threadIdx.x; token < end;
           token += kSamplingThreads) {
        sum += __expf(fmaxf(static_cast<float>(logits[token]), -INFINITY) -
                      maximum);
      }
    }
    sum = sampling_sum(sum, scores);
  }
  if (threadIdx.x == 0) {
    stats[0] = maximum;
    stats[1] = sum;
    *tile_token = selected;
  }
}

template <typename Target, typename Draft>
__global__ void rejection_stats_kernel(const Target* target,
                                       const Draft* draft,
                                       int64_t target_rows,
                                       int64_t vocab,
                                       int64_t tiles,
                                       bool greedy,
                                       float* stats,
                                       int64_t* tokens) {
  const int64_t row = blockIdx.x;
  const int64_t tile = blockIdx.y;
  stats += (row * tiles + tile) * 2;
  tokens += row * tiles + tile;
  __shared__ float scores[kSamplingThreads];
  __shared__ int64_t scratch_tokens[kSamplingThreads];
  if (row < target_rows) {
    compute_tile_stats(target + row * vocab,
                       vocab,
                       tile,
                       greedy,
                       stats,
                       tokens,
                       scores,
                       scratch_tokens);
  } else {
    compute_tile_stats(draft + (row - target_rows) * vocab,
                       vocab,
                       tile,
                       greedy,
                       stats,
                       tokens,
                       scores,
                       scratch_tokens);
  }
}

__device__ __forceinline__ float row_logsumexp(const float* stats,
                                               int64_t tiles) {
  float maximum = -INFINITY;
  for (int64_t tile = 0; tile < tiles; ++tile) {
    maximum = fmaxf(maximum, stats[tile * 2]);
  }
  if (maximum == -INFINITY) {
    return maximum;
  }
  float sum = 0.0f;
  for (int64_t tile = 0; tile < tiles; ++tile) {
    sum += stats[tile * 2 + 1] * __expf(stats[tile * 2] - maximum);
  }
  return maximum + __logf(sum);
}

__device__ __forceinline__ int64_t select_greedy_tile(const float* stats,
                                                      const int64_t* tokens,
                                                      int64_t tiles) {
  float best_score = -INFINITY;
  int64_t best_token = INT64_MAX;
  for (int64_t tile = 0; tile < tiles; ++tile) {
    const float score = stats[tile * 2];
    const int64_t token = tokens[tile];
    if (score > best_score || (score == best_score && token < best_token)) {
      best_score = score;
      best_token = token;
    }
  }
  return best_token;
}

template <typename Target, typename Draft>
__global__ void rejection_accept_kernel(const Target* target_logits,
                                        const int64_t* draft_token_ids,
                                        const Draft* draft_logits,
                                        const float* stats,
                                        const int64_t* tile_tokens,
                                        const bool* do_sample,
                                        bool greedy,
                                        int32_t requests,
                                        int32_t draft_width,
                                        int32_t target_rows,
                                        int32_t vocab,
                                        int32_t tiles,
                                        at::PhiloxMusaState philox,
                                        int64_t* positions,
                                        float* normalizers,
                                        int64_t* output) {
  const int64_t request =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (request >= requests) {
    return;
  }
  const int64_t width = draft_width + 1;
  const bool random = !greedy && (do_sample == nullptr || do_sample[request]);
  output += request * width;
  for (int64_t step = 0; step < width; ++step) {
    output[step] = -1;
  }
  positions[request] = -1;
  murand_state_philox4x32_10 rng;
  if (random) {
    init_sampling_rng(philox, rng);
  }
  float4 uniforms{};
  for (int64_t step = 0; step < draft_width; ++step) {
    const int64_t target_row = request * width + step;
    const int64_t draft_row = request * draft_width + step;
    const int64_t draft_token = draft_token_ids[draft_row];
    const bool valid_draft = draft_token >= 0 && draft_token < vocab;
    const float* target_stats = stats + target_row * tiles * 2;
    if (!random) {
      const int64_t selected = select_greedy_tile(
          target_stats, tile_tokens + target_row * tiles, tiles);
      output[step] = selected;
      if (selected != draft_token) {
        return;
      }
      continue;
    }
    const float target_lse = row_logsumexp(target_stats, tiles);
    const float draft_lse =
        draft_logits == nullptr
            ? 0.0f
            : row_logsumexp(stats + (target_rows + draft_row) * tiles * 2,
                            tiles);
    const int32_t lane = static_cast<int32_t>(step % 4);
    if (lane == 0) {
      uniforms = murand_uniform4(&rng);
    }
    const float uniform =
        lane == 0
            ? uniforms.x
            : (lane == 1 ? uniforms.y : (lane == 2 ? uniforms.z : uniforms.w));
    const float log_uniform = __logf(sampling_open_uniform(uniform));
    float log_acceptance = -INFINITY;
    if (valid_draft && target_lse != -INFINITY &&
        (draft_logits == nullptr || draft_lse != -INFINITY)) {
      log_acceptance =
          fmaxf(static_cast<float>(
                    target_logits[target_row * vocab + draft_token]),
                -INFINITY) -
          target_lse;
      if (draft_logits != nullptr) {
        log_acceptance -=
            fmaxf(static_cast<float>(
                      draft_logits[draft_row * vocab + draft_token]),
                  -INFINITY) -
            draft_lse;
      }
    }
    if (valid_draft && log_uniform < log_acceptance) {
      output[step] = draft_token;
    } else {
      positions[request] = step;
      normalizers[request * 2] = target_lse;
      normalizers[request * 2 + 1] = draft_lse;
      return;
    }
  }
  if (random) {
    positions[request] = draft_width;
  } else {
    const int64_t bonus_row = request * width + draft_width;
    output[draft_width] = select_greedy_tile(
        stats + bonus_row * tiles * 2, tile_tokens + bonus_row * tiles, tiles);
  }
}

template <typename Target, typename Draft>
__global__ void rejection_recover_kernel(const Target* target_logits,
                                         const int64_t* draft_token_ids,
                                         const Draft* draft_logits,
                                         const int64_t* positions,
                                         const float* normalizers,
                                         int64_t draft_width,
                                         int64_t vocab,
                                         int64_t tiles,
                                         at::PhiloxMusaState philox,
                                         float* tile_scores,
                                         int64_t* tile_tokens) {
  const int64_t request = blockIdx.x;
  const int64_t tile = blockIdx.y;
  const int64_t position = positions[request];
  if (position < 0) {
    return;
  }
  target_logits += (request * (draft_width + 1) + position) * vocab;
  const int64_t draft_token =
      position < draft_width ? draft_token_ids[request * draft_width + position]
                             : -1;
  const bool residual =
      draft_token >= 0 && draft_token < vocab &&
      (draft_logits == nullptr || normalizers[request * 2 + 1] != -INFINITY);
  if (residual && draft_logits != nullptr) {
    draft_logits += (request * draft_width + position) * vocab;
  }
  murand_state_philox4x32_10 rng;
  init_sampling_rng(philox, rng);
  const int64_t begin = tile * kSamplingTile;
  const int64_t end =
      begin + kSamplingTile < vocab ? begin + kSamplingTile : vocab;
  const auto score_fn = [=](int64_t token) -> float {
    float log_residual =
        fmaxf(static_cast<float>(target_logits[token]), -INFINITY);
    if (residual && draft_logits != nullptr) {
      const float log_p = log_residual - normalizers[request * 2];
      const float log_q =
          fmaxf(static_cast<float>(draft_logits[token]), -INFINITY) -
          normalizers[request * 2 + 1];
      log_residual =
          log_p > log_q ? log_p + sampling_log1mexp(log_q - log_p) : -INFINITY;
    } else if (residual && token == draft_token) {
      log_residual = -INFINITY;
    }
    return log_residual;
  };
  __shared__ float scores[kSamplingThreads];
  __shared__ int64_t tokens[kSamplingThreads];
  const int64_t selected = tile_gumbel_argmax(
      begin, end, rng, /*random=*/true, score_fn, scores, tokens);
  if (threadIdx.x == 0) {
    tile_scores[request * tiles + tile] = scores[0];
    tile_tokens[request * tiles + tile] = selected;
  }
}

}  // namespace

torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample) {
  check_sampling_logits(target_logits);
  CHECK(draft_token_ids.defined());
  CHECK_EQ(draft_token_ids.device(), target_logits.device());
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK(draft_token_ids.scalar_type() == torch::kInt32 ||
        draft_token_ids.scalar_type() == torch::kInt64);
  const int64_t requests = draft_token_ids.size(0);
  const int64_t draft_width = draft_token_ids.size(1);
  const int64_t vocab = target_logits.size(1);
  const int64_t target_rows = requests * (draft_width + 1);
  CHECK_EQ(target_logits.size(0), target_rows);
  CHECK(mode == SamplingMode::GREEDY || mode == SamplingMode::RANDOM ||
        mode == SamplingMode::MIXED);
  if (mode == SamplingMode::MIXED) {
    CHECK(do_sample.defined());
  }
  check_sampling_mask(do_sample, requests, target_logits.device());
  if (draft_logits.defined()) {
    CHECK_EQ(draft_logits.device(), target_logits.device());
    CHECK_EQ(draft_logits.sizes(),
             torch::IntArrayRef({requests, draft_width, vocab}));
    CHECK(draft_logits.scalar_type() == torch::kFloat32 ||
          draft_logits.scalar_type() == torch::kFloat16 ||
          draft_logits.scalar_type() == torch::kBFloat16);
  }
  const torch::DeviceGuard guard(target_logits.device());
  auto output = torch::empty({requests, draft_width + 1},
                             target_logits.options().dtype(torch::kInt64));
  if (requests == 0) {
    return output;
  }
  if (draft_width == 0) {
    return (mode == SamplingMode::GREEDY
                ? target_logits.argmax(/*dim=*/-1)
                : random_sample(target_logits,
                                mode == SamplingMode::MIXED ? do_sample
                                                            : torch::Tensor()))
        .view({requests, 1});
  }
  const auto target = target_logits.contiguous();
  const auto ids = draft_token_ids.to(/*dtype=*/torch::kInt64).contiguous();
  const auto draft = draft_logits.defined() && mode != SamplingMode::GREEDY
                         ? draft_logits.contiguous()
                         : torch::Tensor();
  const auto mask =
      mode == SamplingMode::MIXED ? do_sample.contiguous() : torch::Tensor();
  const int64_t tiles = (vocab + kSamplingTile - 1) / kSamplingTile;
  const int64_t stats_rows =
      target_rows + (draft.defined() ? requests * draft_width : 0);
  CHECK_LE(stats_rows, INT32_MAX);
  CHECK_LE(vocab, INT32_MAX);
  CHECK_LE(tiles, kMaxGridY);
  const dim3 stats_grid(static_cast<uint32_t>(stats_rows),
                        static_cast<uint32_t>(tiles));
  const dim3 recover_grid(static_cast<uint32_t>(requests),
                          static_cast<uint32_t>(tiles));
  const auto float_options = target.options().dtype(torch::kFloat32);
  const auto stats = torch::empty({stats_rows, tiles, 2}, float_options);
  const auto stats_tokens = torch::empty({stats_rows, tiles}, output.options());
  const auto positions = torch::empty({requests}, output.options());
  const bool recovery = mode != SamplingMode::GREEDY;
  const auto normalizers =
      recovery ? torch::empty({requests, 2}, float_options) : torch::Tensor();
  const auto tile_scores = recovery
                               ? torch::empty({requests, tiles}, float_options)
                               : torch::Tensor();
  const auto tile_tokens =
      recovery ? torch::empty({requests, tiles}, output.options())
               : torch::Tensor();
  const auto accept_philox =
      mode == SamplingMode::GREEDY
          ? at::PhiloxMusaState(/*seed=*/0, /*offset=*/0)
          : sampling_rng(target_logits.device(),
                         static_cast<uint64_t>(draft_width));
  const auto recover_philox =
      mode == SamplingMode::GREEDY
          ? at::PhiloxMusaState(/*seed=*/0, /*offset=*/0)
          : sampling_rng(target_logits.device(),
                         (static_cast<uint64_t>(std::min(
                              vocab, static_cast<int64_t>(kSamplingTile))) +
                          kSamplingThreads - 1) /
                             kSamplingThreads);
  const musaStream_t stream =
      c10::musa::getCurrentMUSAStream(target_logits.device().index()).stream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      target.scalar_type(),
      "musa_rejection_target",
      [&] {
        using Target = scalar_t;
        const auto launch = [&](const auto* draft_pointer) {
          using Draft =
              std::remove_cv_t<std::remove_pointer_t<decltype(draft_pointer)>>;
          rejection_stats_kernel<Target, Draft>
              <<<stats_grid, kSamplingThreads, 0, stream>>>(
                  target.const_data_ptr<Target>(),
                  draft_pointer,
                  target_rows,
                  vocab,
                  tiles,
                  mode == SamplingMode::GREEDY,
                  stats.mutable_data_ptr<float>(),
                  stats_tokens.mutable_data_ptr<int64_t>());
          rejection_accept_kernel<Target, Draft>
              <<<(requests + kSamplingThreads - 1) / kSamplingThreads,
                 kSamplingThreads,
                 0,
                 stream>>>(
                  target.const_data_ptr<Target>(),
                  ids.const_data_ptr<int64_t>(),
                  draft_pointer,
                  stats.const_data_ptr<float>(),
                  stats_tokens.const_data_ptr<int64_t>(),
                  mask.defined() ? mask.const_data_ptr<bool>() : nullptr,
                  mode == SamplingMode::GREEDY,
                  static_cast<int32_t>(requests),
                  static_cast<int32_t>(draft_width),
                  static_cast<int32_t>(target_rows),
                  static_cast<int32_t>(vocab),
                  static_cast<int32_t>(tiles),
                  accept_philox,
                  positions.mutable_data_ptr<int64_t>(),
                  recovery ? normalizers.mutable_data_ptr<float>() : nullptr,
                  output.mutable_data_ptr<int64_t>());
          if (recovery) {
            rejection_recover_kernel<Target, Draft>
                <<<recover_grid, kSamplingThreads, 0, stream>>>(
                    target.const_data_ptr<Target>(),
                    ids.const_data_ptr<int64_t>(),
                    draft_pointer,
                    positions.const_data_ptr<int64_t>(),
                    normalizers.const_data_ptr<float>(),
                    draft_width,
                    vocab,
                    tiles,
                    recover_philox,
                    tile_scores.mutable_data_ptr<float>(),
                    tile_tokens.mutable_data_ptr<int64_t>());
          }
        };
        if (draft.defined()) {
          AT_DISPATCH_FLOATING_TYPES_AND2(
              torch::kHalf,
              torch::kBFloat16,
              draft.scalar_type(),
              "musa_rejection_draft",
              [&] { launch(draft.const_data_ptr<scalar_t>()); });
        } else {
          launch(static_cast<const Target*>(nullptr));
        }
      });
  if (recovery) {
    merge_sampling_tiles<true><<<requests, kSamplingThreads, 0, stream>>>(
        tile_scores.const_data_ptr<float>(),
        tile_tokens.const_data_ptr<int64_t>(),
        tiles,
        positions.const_data_ptr<int64_t>(),
        draft_width + 1,
        output.mutable_data_ptr<int64_t>());
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

}  // namespace xllm::kernel::musa
