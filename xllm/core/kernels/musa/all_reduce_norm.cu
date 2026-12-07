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

// IPC counter barriers and packed row reduction are adapted from SGLang's
// MUSA custom_all_reduce_rmsnorm.mu (Apache-2.0), based on vLLM custom AR.
// Copyright contributors to the vLLM and SGLang projects.

#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <torch/cuda.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "core/kernels/musa/all_reduce_norm.h"
#include "core/kernels/musa/norm_utils.cuh"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kMaxRanks = 8;
constexpr int32_t kMaxBlocks = 120;
constexpr int32_t kTp2NormBlocks = 56;
constexpr int32_t kTp4NormBlocks = 40;
static_assert(kTp2NormBlocks <= kMaxBlocks && kTp4NormBlocks <= kMaxBlocks);
constexpr int32_t kPack = 8;

struct alignas(128) Signal final {
  alignas(128) uint32_t self_counter[kMaxBlocks][kMaxRanks];
  alignas(128) uint32_t peer_counter[2][kMaxBlocks][kMaxRanks];
};

struct alignas(16) RankData final {
  const __mt_bfloat16* pointers[kMaxRanks];
};

struct alignas(16) RankSignals final {
  Signal* pointers[kMaxRanks];
};

struct alignas(16) Packet final {
  __mt_bfloat16 values[kPack];
};

struct alignas(8) Fp8Packet final {
  __mt_fp8_e4m3 values[kPack];
};

struct Fp8Output final {
  __mt_fp8_e4m3* values;
  float* scales;
};

struct alignas(32) FloatPacket final {
  float values[kPack];
};

struct alignas(16) RankPartials final {
  float* pointers[kMaxRanks];
};

template <int32_t Ranks, bool Start>
__device__ __forceinline__ void barrier(const RankSignals& signals,
                                        Signal* self,
                                        int32_t rank) {
  if constexpr (!Start) {
    // All reads of peer inputs must finish before a peer may overwrite them.
    __syncthreads_lm();
  }
  if (threadIdx.x < Ranks) {
    const uint32_t flag =
        atomicAdd(&self->self_counter[blockIdx.x][threadIdx.x], 1) + 1;
    uint32_t* peer = &signals.pointers[threadIdx.x]
                          ->peer_counter[flag & 1][blockIdx.x][rank];
    uint32_t* local = &self->peer_counter[flag & 1][blockIdx.x][threadIdx.x];
    atomicExch(peer, flag);
    while (atomicAdd(local, 0) != flag) {
    }
  }
  if constexpr (Start) {
    __syncthreads_lm();
  }
}

template <int32_t Ranks>
__global__ void __launch_bounds__(256)
    reduce_scatter_kernel(RankData data,
                          const RankData* registered_data,
                          RankPartials partials,
                          RankSignals signals,
                          Signal* self,
                          int32_t rank,
                          int32_t rows,
                          int32_t packed_hidden) {
  if (registered_data != nullptr) {
    data = *registered_data;
  }
  barrier<Ranks, true>(signals, self, rank);
  const int32_t shard_rows = (rows + Ranks - 1 - rank) / Ranks;
  const int32_t packets = shard_rows * packed_hidden;
  for (int32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < packets;
       index += gridDim.x * blockDim.x) {
    const int32_t row = (index / packed_hidden) * Ranks + rank;
    const int32_t source = row * packed_hidden + index % packed_hidden;
    FloatPacket sum{};
#pragma unroll
    for (int32_t peer = 0; peer < Ranks; ++peer) {
      const Packet input =
          reinterpret_cast<const Packet*>(data.pointers[peer])[source];
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        sum.values[element] += __bfloat162float(input.values[element]);
      }
    }
    reinterpret_cast<FloatPacket*>(partials.pointers[rank])[index] = sum;
  }
  // Publish every thread's shard writes before peers can gather them.
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  barrier<Ranks, false>(signals, self, rank);
}

template <int32_t Ranks, bool Sharded, typename Output>
__global__ void __launch_bounds__(1024, 1)
    all_reduce_norm_kernel(RankData data,
                           const RankData* registered_data,
                           RankPartials partials,
                           RankSignals signals,
                           Signal* self,
                           const __mt_bfloat16* residual,
                           __mt_bfloat16* residual_out,
                           Output normalized,
                           const __mt_bfloat16* weight,
                           int32_t rank,
                           int32_t rows,
                           int32_t hidden,
                           float eps) {
  if (registered_data != nullptr) {
    data = *registered_data;
  }
  __shared__ float warp_sums[32];
  const int32_t tid = threadIdx.x;
  const int32_t packed_hidden = hidden / kPack;
  if constexpr (!Sharded) {
    barrier<Ranks, true>(signals, self, rank);
  }

  for (int32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float values[kPack] = {};
    float square_sum = 0.0f;
    const int32_t index = row * packed_hidden + tid;
    Packet result;
    if (tid < packed_hidden) {
      if constexpr (Sharded) {
        const FloatPacket sum = reinterpret_cast<const FloatPacket*>(
            partials
                .pointers[row % Ranks])[(row / Ranks) * packed_hidden + tid];
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          values[element] = sum.values[element];
        }
      } else {
#pragma unroll
        for (int32_t peer = 0; peer < Ranks; ++peer) {
          const Packet input =
              reinterpret_cast<const Packet*>(data.pointers[peer])[index];
#pragma unroll
          for (int32_t element = 0; element < kPack; ++element) {
            values[element] += __bfloat162float(input.values[element]);
          }
        }
      }
      const Packet skip = reinterpret_cast<const Packet*>(residual)[index];
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        // Match the BF16 all-reduce result before adding the residual.
        values[element] = __bfloat162float(__float2bfloat16(values[element]));
        values[element] += __bfloat162float(skip.values[element]);
        result.values[element] = __float2bfloat16(values[element]);
        square_sum += values[element] * values[element];
      }
    }
    square_sum = block_sum(square_sum, warp_sums);
    const float inv_rms = fast_rsqrt(square_sum * (1.0f / hidden) + eps);
    if (tid < packed_hidden) {
      reinterpret_cast<Packet*>(residual_out)[index] = result;
      const Packet gamma = reinterpret_cast<const Packet*>(weight)[tid];
      Packet output;
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        output.values[element] =
            __float2bfloat16(values[element] * inv_rms *
                             (__bfloat162float(gamma.values[element]) + 1.0f));
      }
      if constexpr (std::is_same_v<Output, Fp8Output>) {
        // Keep the existing BF16 normalization rounding before quantization.
        float maximum = 1e-10f;
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          values[element] = __bfloat162float(output.values[element]);
          maximum = fmaxf(maximum, fabsf(values[element]));
        }
        maximum = fp8_group_amax(maximum);
        const float scale = maximum / kFp8E4M3Max;
        if ((tid & 15) == 0) {
          normalized.scales[row * (hidden / 128) + tid / 16] = scale;
        }
        const float inverse_scale = __fdividef(1.0f, scale);
        Fp8Packet quantized_output;
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          const float value =
              fminf(kFp8E4M3Max,
                    fmaxf(-kFp8E4M3Max, values[element] * inverse_scale));
          quantized_output.values[element] = static_cast<__mt_fp8_e4m3>(value);
        }
        reinterpret_cast<Fp8Packet*>(normalized.values)[index] =
            quantized_output;
      } else {
        reinterpret_cast<Packet*>(normalized)[index] = output;
      }
    }
    __syncthreads_lm();
  }
  if constexpr (!Sharded) {
    barrier<Ranks, false>(signals, self, rank);
  }
}

}  // namespace

int64_t tp_norm_signal_size() { return sizeof(Signal); }

torch::Tensor tp_norm_staging_view(const torch::Tensor& rank_data,
                                   int64_t rank,
                                   int64_t rows,
                                   int64_t hidden,
                                   torch::Device device) {
  CHECK(rank_data.device().type() == torch::kCPU &&
        rank_data.scalar_type() == torch::kInt64);
  CHECK(rank_data.is_contiguous() && rank_data.numel() == kMaxRanks);
  CHECK(rank >= 0 && rank < kMaxRanks);
  CHECK(hidden > 0 && hidden <= 8192 && hidden % kPack == 0);
  CHECK(rows > 0 && rows <= INT32_MAX / hidden);
  CHECK(device.type() == torch::kPrivateUse1 && device.has_index());
  const int64_t pointer = rank_data.data_ptr<int64_t>()[rank];
  CHECK(pointer != 0 && pointer % 16 == 0);
  // The cached communicator owns the IPC allocation for the worker lifetime.
  return torch::from_blob(
      reinterpret_cast<void*>(pointer),
      {rows, hidden},
      torch::TensorOptions().dtype(torch::kBFloat16).device(device));
}

namespace {

template <bool Quantized>
void launch_tp_norm(const torch::Tensor& rank_data,
                    const torch::Tensor& partial_pointers,
                    const torch::Tensor& signal_pointers,
                    const torch::Tensor& input,
                    const torch::Tensor& residual,
                    torch::Tensor& residual_out,
                    torch::Tensor& output,
                    const std::optional<torch::Tensor>& scales,
                    const torch::Tensor& weight,
                    int64_t staging_pointer,
                    int64_t rank,
                    int64_t world_size,
                    double eps) {
  RankData data{};
  const RankData* registered_data = nullptr;
  CHECK_EQ(rank_data.numel(), kMaxRanks);
  CHECK(rank_data.is_contiguous());
  CHECK_EQ(rank_data.scalar_type(), torch::kInt64);
  if (staging_pointer == 0) {
    CHECK_NE(rank_data.device().type(), torch::kCPU);
    CHECK_EQ(rank_data.device().type(), input.device().type());
    CHECK_EQ(rank_data.get_device(), input.get_device());
    registered_data = static_cast<const RankData*>(rank_data.data_ptr());
  } else {
    CHECK_EQ(rank_data.device().type(), torch::kCPU);
    const int64_t* input_pointers =
        static_cast<const int64_t*>(rank_data.data_ptr());
    for (int32_t peer = 0; peer < world_size; ++peer) {
      data.pointers[peer] =
          reinterpret_cast<const __mt_bfloat16*>(input_pointers[peer]);
    }
  }
  RankPartials partials{};
  CHECK_EQ(partial_pointers.device().type(), torch::kCPU);
  const int64_t* shard_pointers =
      static_cast<const int64_t*>(partial_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    partials.pointers[peer] = reinterpret_cast<float*>(shard_pointers[peer]);
  }
  RankSignals signals{};
  const int64_t* pointers =
      static_cast<const int64_t*>(signal_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    signals.pointers[peer] = reinterpret_cast<Signal*>(pointers[peer]);
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const size_t bytes = static_cast<size_t>(input.size(0) * input.size(1)) * 2;
  if (staging_pointer != 0 &&
      input.data_ptr() != reinterpret_cast<void*>(staging_pointer)) {
    CHECK_EQ(musaMemcpyAsync(reinterpret_cast<void*>(staging_pointer),
                             input.data_ptr(),
                             bytes,
                             musaMemcpyDeviceToDevice,
                             stream),
             musaSuccess);
  }
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t hidden = static_cast<int32_t>(input.size(1));
  const int32_t threads = ((hidden / kPack + 31) / 32) * 32;
  const int32_t blocks =
      world_size == 4 && rows > 1024
          ? rows
          : std::min<int32_t>(world_size == 2 ? kTp2NormBlocks : kTp4NormBlocks,
                              rows);
  // Sharded gather does not access Signal; only barrier grids are bounded.
  if (blocks == 0) {
    return;
  }
  using Output = std::conditional_t<Quantized, Fp8Output, __mt_bfloat16*>;
  Output destination;
  if constexpr (Quantized) {
    destination = {static_cast<__mt_fp8_e4m3*>(output.data_ptr()),
                   scales->data_ptr<float>()};
  } else {
    destination = static_cast<__mt_bfloat16*>(output.data_ptr());
  }
#define XLLM_LAUNCH_AR_NORM(ranks, sharded)                       \
  all_reduce_norm_kernel<ranks, sharded, Output>                  \
      <<<blocks, threads, 0, stream>>>(                           \
          data,                                                   \
          registered_data,                                        \
          partials,                                               \
          signals,                                                \
          signals.pointers[rank],                                 \
          static_cast<const __mt_bfloat16*>(residual.data_ptr()), \
          static_cast<__mt_bfloat16*>(residual_out.data_ptr()),   \
          destination,                                            \
          static_cast<const __mt_bfloat16*>(weight.data_ptr()),   \
          static_cast<int32_t>(rank),                             \
          rows,                                                   \
          hidden,                                                 \
          static_cast<float>(eps))
  if (world_size == 2) {
    XLLM_LAUNCH_AR_NORM(2, false);
  } else if (rows > 1024) {
    const int32_t shard_blocks = std::min<int32_t>(
        kMaxBlocks, (((rows + 3) / 4) * (hidden / kPack) + 255) / 256);
    reduce_scatter_kernel<4>
        <<<shard_blocks, 256, 0, stream>>>(data,
                                           registered_data,
                                           partials,
                                           signals,
                                           signals.pointers[rank],
                                           static_cast<int32_t>(rank),
                                           rows,
                                           hidden / kPack);
    XLLM_LAUNCH_AR_NORM(4, true);
    // The next call's start barrier cannot publish on a rank until this
    // stream has finished all gather CTAs. Every peer must reach that barrier
    // before overwriting any partials. Gather reads only partials, so staging
    // the next input before the barrier is safe; no separate end kernel is
    // needed. This also holds when the next call changes its row count.
  } else {
    XLLM_LAUNCH_AR_NORM(4, false);
  }
#undef XLLM_LAUNCH_AR_NORM
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>
tp_all_reduce_gemma_rms_norm(const torch::Tensor& rank_data,
                             const torch::Tensor& partial_pointers,
                             const torch::Tensor& signal_pointers,
                             const torch::Tensor& input,
                             const torch::Tensor& residual,
                             const torch::Tensor& weight,
                             int64_t staging_pointer,
                             int64_t rank,
                             int64_t world_size,
                             double eps,
                             bool quantized) {
  CHECK(world_size == 2 || world_size == 4);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.dim() == 2 && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(input.size(1) > 0 && input.size(1) <= 8192 &&
        input.size(1) % kPack == 0);
  CHECK(input.size(0) > 0 && input.size(0) <= INT32_MAX / input.size(1));
  CHECK(residual.sizes() == input.sizes() && residual.is_contiguous());
  CHECK(residual.device() == input.device() &&
        residual.scalar_type() == input.scalar_type());
  CHECK(weight.dim() == 1 && weight.size(0) == input.size(1) &&
        weight.is_contiguous());
  CHECK(weight.device() == input.device() &&
        weight.scalar_type() == input.scalar_type());
  CHECK(!quantized || input.size(1) % 128 == 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  for (const torch::Tensor& pointers : {partial_pointers, signal_pointers}) {
    CHECK(pointers.device().type() == torch::kCPU &&
          pointers.scalar_type() == torch::kInt64);
    CHECK(pointers.is_contiguous() && pointers.numel() == kMaxRanks);
  }
  torch::Tensor output =
      torch::empty(input.sizes(),
                   input.options().dtype(quantized ? torch::kFloat8_e4m3fn
                                                   : torch::kBFloat16));
  torch::Tensor residual_out = torch::empty_like(input);
  std::optional<torch::Tensor> scales =
      quantized ? std::optional<torch::Tensor>(
                      torch::empty({input.size(0), input.size(1) / 128},
                                   input.options().dtype(torch::kFloat32)))
                : std::nullopt;
  if (quantized) {
    launch_tp_norm<true>(rank_data,
                         partial_pointers,
                         signal_pointers,
                         input,
                         residual,
                         residual_out,
                         output,
                         scales,
                         weight,
                         staging_pointer,
                         rank,
                         world_size,
                         eps);
  } else {
    launch_tp_norm<false>(rank_data,
                          partial_pointers,
                          signal_pointers,
                          input,
                          residual,
                          residual_out,
                          output,
                          scales,
                          weight,
                          staging_pointer,
                          rank,
                          world_size,
                          eps);
  }
  return {output, residual_out, scales};
}

}  // namespace xllm::kernel::musa
