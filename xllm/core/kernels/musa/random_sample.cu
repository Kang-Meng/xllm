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
using sampling_detail::sampling_rng;
using sampling_detail::tile_gumbel_argmax;

namespace {

template <typename T>
__global__ void random_sample_kernel(const T* logits,
                                     const bool* do_sample,
                                     int64_t vocab,
                                     int64_t tiles,
                                     at::PhiloxMusaState philox,
                                     float* tile_scores,
                                     int64_t* output) {
  const int64_t row = blockIdx.x;
  const int64_t tile = blockIdx.y;
  const bool random = do_sample == nullptr || do_sample[row];
  murand_state_philox4x32_10 rng;
  if (random) {
    init_sampling_rng(philox, rng);
  }
  const int64_t begin = tile * kSamplingTile;
  const int64_t end =
      begin + kSamplingTile < vocab ? begin + kSamplingTile : vocab;
  const auto score_fn = [=](int64_t token) -> float {
    return static_cast<float>(logits[row * vocab + token]);
  };
  __shared__ float scores[kSamplingThreads];
  __shared__ int64_t tokens[kSamplingThreads];
  const int64_t selected =
      tile_gumbel_argmax(begin, end, rng, random, score_fn, scores, tokens);
  if (threadIdx.x == 0) {
    output[row * tiles + tile] = selected;
    if (tile_scores != nullptr) {
      tile_scores[row * tiles + tile] = scores[0];
    }
  }
}

}  // namespace

torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample) {
  check_sampling_logits(logits);
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  check_sampling_mask(do_sample, rows, logits.device());
  const torch::DeviceGuard guard(logits.device());
  auto output = torch::empty({rows}, logits.options().dtype(torch::kInt64));
  if (rows == 0) {
    return output;
  }
  const auto scores = logits.contiguous();
  const auto mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  const int64_t tiles = (vocab + kSamplingTile - 1) / kSamplingTile;
  CHECK_LE(rows, INT32_MAX);
  CHECK_LE(tiles, kMaxGridY);
  const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(tiles));
  const auto tile_scores =
      tiles > 1
          ? torch::empty({rows, tiles}, logits.options().dtype(torch::kFloat32))
          : torch::Tensor();
  const auto tile_tokens =
      tiles > 1 ? torch::empty({rows, tiles}, output.options()) : output;
  const auto philox =
      sampling_rng(logits.device(),
                   (static_cast<uint64_t>(
                        std::min(vocab, static_cast<int64_t>(kSamplingTile))) +
                    kSamplingThreads - 1) /
                       kSamplingThreads);
  const musaStream_t stream =
      c10::musa::getCurrentMUSAStream(logits.device().index()).stream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf,
      torch::kBFloat16,
      scores.scalar_type(),
      "musa_random_sample",
      [&] {
        random_sample_kernel<scalar_t><<<grid, kSamplingThreads, 0, stream>>>(
            scores.const_data_ptr<scalar_t>(),
            mask.defined() ? mask.const_data_ptr<bool>() : nullptr,
            vocab,
            tiles,
            philox,
            tile_scores.defined() ? tile_scores.mutable_data_ptr<float>()
                                  : nullptr,
            tile_tokens.mutable_data_ptr<int64_t>());
      });
  if (tiles > 1) {
    merge_sampling_tiles<false><<<rows, kSamplingThreads, 0, stream>>>(
        tile_scores.const_data_ptr<float>(),
        tile_tokens.const_data_ptr<int64_t>(),
        tiles,
        /*positions=*/nullptr,
        /*width=*/1,
        output.mutable_data_ptr<int64_t>());
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

}  // namespace xllm::kernel::musa
