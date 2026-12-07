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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include "core/kernels/musa/gdn_ops.h"

namespace xllm::kernel::musa {
namespace {

using Bf16Pack = uint16_t __attribute__((ext_vector_type(4)));

struct GdnConvPrefillParams {
  const uint16_t* input;
  const Bf16Pack* weight;
  uint16_t* state;
  uint16_t* query;
  uint16_t* key;
  uint16_t* value;
  const int32_t* starts;
  const int32_t* slots;
  const bool* has_initial_state;
  int32_t channels;
  int32_t key_channels;
  int64_t input_stride;
  int64_t state_batch_stride;
  int64_t state_channel_stride;
  int64_t state_history_stride;
};

__device__ __forceinline__ float _unpack_bf16(uint16_t value) {
  return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t _pack_bf16(float value) {
  return static_cast<torch::BFloat16>(value).x;
}

template <int32_t BlockTokens>
__global__ void _gdn_conv_prefill_kernel(GdnConvPrefillParams params) {
  const int32_t sequence = static_cast<int32_t>(blockIdx.x);
  const int32_t offset = static_cast<int32_t>(blockIdx.y) * BlockTokens;
  const int32_t channel =
      4 * (static_cast<int32_t>(blockIdx.z) * static_cast<int32_t>(blockDim.x) +
           static_cast<int32_t>(threadIdx.x));
  const int32_t start = params.starts[sequence];
  const int32_t length = params.starts[sequence + 1] - start;
  if (channel >= params.channels || offset >= length) {
    return;
  }

  uint16_t* target =
      channel < params.key_channels
          ? params.query
          : (channel < params.key_channels * 2 ? params.key : params.value);
  const int32_t output_width = channel < params.key_channels * 2
                                   ? params.key_channels
                                   : params.channels - params.key_channels * 2;
  const int32_t output_channel =
      channel < params.key_channels ? channel
                                    : (channel < params.key_channels * 2
                                           ? channel - params.key_channels
                                           : channel - params.key_channels * 2);
  uint16_t* output = target +
                     static_cast<int64_t>(start + offset) * output_width +
                     output_channel;
  const int32_t segment_length = min(BlockTokens, length - offset);
  const int32_t slot = params.slots[sequence];
  if (slot < 0) {
    // Padding rows have no state owner; make their dense outputs inert.
    for (int32_t token = 0; token < segment_length; ++token) {
      *reinterpret_cast<Bf16Pack*>(output + static_cast<int64_t>(token) *
                                                output_width) = Bf16Pack{};
    }
    return;
  }

  const uint16_t* row_base = params.input +
                             static_cast<int64_t>(start) * params.input_stride +
                             channel;
  auto load_row = [&](int32_t token) {
    return *reinterpret_cast<const Bf16Pack*>(
        row_base + static_cast<int64_t>(token) * params.input_stride);
  };
  Bf16Pack history0{};
  Bf16Pack history1{};
  Bf16Pack history2{};
  uint16_t* state =
      params.state + static_cast<int64_t>(slot) * params.state_batch_stride;
  if (offset == 0) {
    if (params.has_initial_state[sequence]) {
#pragma unroll
      for (int32_t element = 0; element < 4; ++element) {
        const uint16_t* channel_state =
            state + (channel + element) * params.state_channel_stride;
        history0[element] = channel_state[0];
        history1[element] = channel_state[params.state_history_stride];
        history2[element] = channel_state[2 * params.state_history_stride];
      }
    }
    const Bf16Pack tail0 = length >= 3 ? load_row(length - 3)
                                       : (length == 2 ? history2 : history1);
    const Bf16Pack tail1 = length >= 2 ? load_row(length - 2) : history2;
    const Bf16Pack tail2 = load_row(length - 1);
#pragma unroll
    for (int32_t element = 0; element < 4; ++element) {
      uint16_t* channel_state =
          state + (channel + element) * params.state_channel_stride;
      channel_state[0] = tail0[element];
      channel_state[params.state_history_stride] = tail1[element];
      channel_state[2 * params.state_history_stride] = tail2[element];
    }
  } else {
    history0 = load_row(offset - 3);
    history1 = load_row(offset - 2);
    history2 = load_row(offset - 1);
  }

  Bf16Pack taps[4];
#pragma unroll
  for (int32_t element = 0; element < 4; ++element) {
    taps[element] = params.weight[channel + element];
  }
  const bool normalize_head = channel < params.key_channels * 2;
#pragma unroll 1
  for (int32_t token = 0; token < segment_length; ++token) {
    const Bf16Pack row = load_row(offset + token);
    Bf16Pack rounded;
#pragma unroll
    for (int32_t element = 0; element < 4; ++element) {
      // Preserve native convolution's association, expf and BF16 boundary.
      float value =
          0.0f +
          _unpack_bf16(history0[element]) * _unpack_bf16(taps[element][0]) +
          _unpack_bf16(history1[element]) * _unpack_bf16(taps[element][1]) +
          _unpack_bf16(history2[element]) * _unpack_bf16(taps[element][2]) +
          _unpack_bf16(row[element]) * _unpack_bf16(taps[element][3]);
      value = value / (1.0f + expf(-value));
      rounded[element] = _pack_bf16(value);
    }
    if (normalize_head) {
      // One warp owns a 128-wide head. Each eight-lane group reconstructs
      // the same 32 serial products as local packing, then XOR 2/1 across
      // its four partial sums (XOR 16/8 in this pack4 lane layout).
      const int32_t chunk_base = (static_cast<int32_t>(threadIdx.x) & 31) & ~7;
      float sum = 0.0f;
#pragma unroll
      for (int32_t source = 0; source < 8; ++source) {
#pragma unroll
        for (int32_t element = 0; element < 4; ++element) {
          const float value = __shfl_sync(0xffffffffu,
                                          _unpack_bf16(rounded[element]),
                                          chunk_base + source,
                                          32);
          sum += value * value;
        }
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 16, 32);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8, 32);
      const float inverse_norm = rsqrtf(sum + 1e-6f);
#pragma unroll
      for (int32_t element = 0; element < 4; ++element) {
        rounded[element] =
            _pack_bf16(_unpack_bf16(rounded[element]) * inverse_norm);
      }
    }
    *reinterpret_cast<Bf16Pack*>(output + static_cast<int64_t>(token) *
                                              output_width) = rounded;
    history0 = history1;
    history1 = history2;
    history2 = row;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gdn_prefill_conv_norm(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& state,
    const torch::Tensor& slots,
    const torch::Tensor& has_initial_state,
    const torch::Tensor& starts,
    int64_t key_heads) {
  CHECK(input.dim() == 2 && input.stride(1) == 1 && input.stride(0) % 4 == 0);
  CHECK(input.storage_offset() % 4 == 0);
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous());
  CHECK(weight.dim() == 2 && weight.size(0) == input.size(1) &&
        weight.size(1) == 4);
  CHECK(state.dim() == 3 && state.size(1) >= 3 &&
        state.size(2) == input.size(1));
  CHECK(state.scalar_type() == torch::kBFloat16);
  CHECK(starts.dim() == 1 && starts.numel() >= 1 && starts.is_contiguous());
  CHECK(slots.dim() == 1 && slots.is_contiguous());
  CHECK(has_initial_state.dim() == 1 && has_initial_state.is_contiguous());
  CHECK(starts.scalar_type() == torch::kInt32 &&
        slots.scalar_type() == torch::kInt32 &&
        has_initial_state.scalar_type() == torch::kBool);
  CHECK(slots.numel() == starts.numel() - 1 &&
        has_initial_state.numel() == slots.numel());
  CHECK(key_heads > 0 && input.size(1) > key_heads * 256 &&
        input.size(1) % 128 == 0);
  for (const torch::Tensor& tensor :
       {weight, state, slots, has_initial_state, starts}) {
    CHECK(tensor.device() == input.device());
  }

  const int32_t channels = static_cast<int32_t>(input.size(1));
  const int32_t key_channels = static_cast<int32_t>(key_heads * 128);
  torch::Tensor query =
      torch::empty({input.size(0), key_heads, 128}, input.options());
  torch::Tensor key = torch::empty_like(query);
  torch::Tensor value =
      torch::empty({input.size(0), (channels - key_channels * 2) / 128, 128},
                   input.options());
  if (input.size(0) == 0 || slots.numel() == 0) {
    return {query, key, value};
  }
  const GdnConvPrefillParams params{
      static_cast<const uint16_t*>(input.data_ptr()),
      static_cast<const Bf16Pack*>(weight.data_ptr()),
      static_cast<uint16_t*>(state.data_ptr()),
      static_cast<uint16_t*>(query.data_ptr()),
      static_cast<uint16_t*>(key.data_ptr()),
      static_cast<uint16_t*>(value.data_ptr()),
      starts.data_ptr<int32_t>(),
      slots.data_ptr<int32_t>(),
      has_initial_state.data_ptr<bool>(),
      channels,
      key_channels,
      input.stride(0),
      state.stride(0),
      state.stride(2),
      state.stride(1)};
  constexpr int32_t kBlockTokens = 8;
  constexpr int32_t kThreads = 128;
  const dim3 grid(
      static_cast<uint32_t>(slots.numel()),
      static_cast<uint32_t>((input.size(0) + kBlockTokens - 1) / kBlockTokens),
      static_cast<uint32_t>((channels + 4 * kThreads - 1) / (4 * kThreads)));
  const c10::cuda::CUDAGuard device_guard{
      static_cast<char>(input.get_device())};
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  _gdn_conv_prefill_kernel<kBlockTokens><<<grid, kThreads, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {query, key, value};
}

}  // namespace xllm::kernel::musa
