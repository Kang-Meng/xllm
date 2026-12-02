/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "kernels/mlu/bangc/include/bangc_gdn.h"

#include <framework/core/MLUStream.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>

#include "kernels/mlu/bangc/src/gdn/launch.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMaxValueHeads = 128;
constexpr int64_t kMaxSharedWorkspaceBytes = 512LL << 20;

torch::Tensor as_contiguous(const torch::Tensor& tensor,
                            torch::ScalarType dtype) {
  if (tensor.scalar_type() == dtype && tensor.is_contiguous()) {
    return tensor;
  }
  return tensor.to(dtype).contiguous();
}

torch::Tensor normalize_slots_to_int32(const torch::Tensor& slots,
                                       int64_t num_slots) {
  if (slots.scalar_type() == torch::kInt32) {
    return slots.is_contiguous() ? slots : slots.contiguous();
  }
  auto valid = (slots > 0) & (slots < num_slots);
  auto zero = torch::zeros_like(slots);
  return torch::where(valid, slots, zero).to(torch::kInt32).contiguous();
}

torch::Tensor normalize_range_to_int32(const torch::Tensor& tensor,
                                       int64_t lo_inclusive,
                                       int64_t hi_inclusive,
                                       int64_t invalid_val) {
  if (tensor.scalar_type() == torch::kInt32) {
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
  }
  auto valid = (tensor >= lo_inclusive) & (tensor <= hi_inclusive);
  return torch::where(valid, tensor, torch::full_like(tensor, invalid_val))
      .to(torch::kInt32)
      .contiguous();
}

void check_ssm_cache_shape(const torch::Tensor& ssm_cache, int64_t hv) {
  TORCH_CHECK(
      ssm_cache.dim() == 4,
      "BangC GDN expects 4D ssm_cache [num_slots, hv, 128, 128], got dim=",
      ssm_cache.dim());
  TORCH_CHECK(ssm_cache.size(1) == hv,
              "BangC GDN ssm_cache value_heads mismatch: got ",
              ssm_cache.size(1),
              ", expected ",
              hv);
  TORCH_CHECK(ssm_cache.size(2) == kHeadDim,
              "BangC GDN ssm_cache head_v_dim mismatch: got ",
              ssm_cache.size(2),
              ", expected ",
              kHeadDim);
  TORCH_CHECK(ssm_cache.size(3) == kHeadDim,
              "BangC GDN ssm_cache head_k_dim mismatch: got ",
              ssm_cache.size(3),
              ", expected ",
              kHeadDim);
}

void check_index_tensor(const torch::Tensor& tensor,
                        const torch::Device& device,
                        int64_t rank,
                        const char* name) {
  TORCH_CHECK(tensor.dim() == rank, "BangC GDN expects ", rank, "D ", name);
  TORCH_CHECK(
      tensor.device() == device && (tensor.scalar_type() == torch::kInt32 ||
                                    tensor.scalar_type() == torch::kInt64),
      "BangC GDN expects int32 or int64 ",
      name,
      " on ",
      device);
}

void check_index_vector(const torch::Tensor& tensor,
                        const torch::Device& device,
                        int64_t length,
                        const char* name) {
  check_index_tensor(tensor, device, /*rank=*/1, name);
  TORCH_CHECK(tensor.size(0) == length,
              "BangC GDN ",
              name,
              " length mismatch: expected ",
              length);
}

void check_packed_qkv(const torch::Tensor& packed_qkv,
                      int64_t key_heads,
                      int64_t value_heads) {
  TORCH_CHECK(gdn_supports_heads(key_heads, value_heads, kHeadDim, kHeadDim),
              "BangC GDN invalid head config h=",
              key_heads,
              ", hv=",
              value_heads);
  TORCH_CHECK(packed_qkv.dim() == 2, "BangC GDN expects 2D packed_qkv");
  TORCH_CHECK(packed_qkv.size(1) == (2 * key_heads + value_heads) * kHeadDim,
              "BangC GDN packed_qkv width mismatch");
}

void check_gate_tensors(const torch::Tensor& a,
                        const torch::Tensor& b,
                        const torch::Tensor& a_log,
                        const torch::Tensor& dt_bias,
                        const torch::Device& device,
                        int32_t rows,
                        int32_t hv) {
  CHECK(a.device() == device && b.device() == device &&
        a_log.device() == device && dt_bias.device() == device)
      << "BangC GDN expects gate tensors on " << device;
  TORCH_CHECK(a.dim() == 2 && a.size(0) == rows && a.size(1) == hv,
              "BangC GDN expects a shape [",
              rows,
              ", ",
              hv,
              "], got ",
              a.sizes());
  TORCH_CHECK(b.dim() == 2 && b.size(0) == rows && b.size(1) == hv,
              "BangC GDN expects b shape [",
              rows,
              ", ",
              hv,
              "], got ",
              b.sizes());
  TORCH_CHECK(
      a_log.dim() == 1, "BangC GDN expects 1D a_log, got dim=", a_log.dim());
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.numel() == hv,
              "BangC GDN expects 1D dt_bias of length ",
              hv,
              ", got ",
              dt_bias.sizes());
}

}  // namespace

bool gdn_is_supported(const torch::Device& device) {
  return detail::supports_mtp592_union8(device);
}

bool gdn_supports_heads(int64_t key_heads,
                        int64_t value_heads,
                        int64_t key_dim,
                        int64_t value_dim) {
  return key_dim == kHeadDim && value_dim == kHeadDim && key_heads > 0 &&
         value_heads > 0 && value_heads <= kMaxValueHeads &&
         value_heads % key_heads == 0;
}

void check_gdn_cache(const torch::Tensor& ssm_cache,
                     const torch::Device& device,
                     int64_t value_heads) {
  CHECK(ssm_cache.defined() && ssm_cache.device() == device)
      << "BangC GDN requires ssm_cache on " << device;
  CHECK_EQ(ssm_cache.scalar_type(), torch::kFloat32)
      << "BangC GDN requires float32 ssm_cache";
  CHECK(ssm_cache.is_contiguous()) << "BangC GDN requires contiguous ssm_cache";
  check_ssm_cache_shape(ssm_cache, value_heads);
}

void check_gdn_prefill_metadata(const torch::Tensor& packed_qkv,
                                int64_t requests,
                                const torch::Tensor& has_initial,
                                const torch::Tensor& cu_seqlens,
                                const torch::Tensor& chunk_indices) {
  const auto device = packed_qkv.device();
  const int64_t tokens = packed_qkv.size(0);
  TORCH_CHECK(has_initial.defined() && has_initial.dim() == 1,
              "gdn_prefill expects 1D has_initial");
  TORCH_CHECK(has_initial.size(0) == requests,
              "gdn_prefill has_initial length mismatch");
  CHECK(has_initial.device() == device &&
        has_initial.scalar_type() == torch::kBool)
      << "gdn_prefill expects bool has_initial on " << device;
  check_index_vector(cu_seqlens, device, requests + 1, "cu_seqlens");
  TORCH_CHECK(requests != 0 || tokens == 0,
              "gdn_prefill expects tokens == 0 when slots is empty");
  if (chunk_indices.defined() && chunk_indices.numel() > 0) {
    TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2,
                "gdn_prefill expects chunk_indices shape [num_chunks, 2]");
    TORCH_CHECK(
        chunk_indices.size(0) >= (tokens + 63) / 64,
        "gdn_prefill chunk_indices length is smaller than ceil(tokens/64)");
  }
}

void check_gdn_spec_metadata(const torch::Tensor& packed_qkv,
                             int64_t requests,
                             int64_t width,
                             const torch::Tensor& cu_seqlens,
                             const torch::Tensor& num_accepted) {
  const int64_t tokens = packed_qkv.size(0);
  if (requests == 0) {
    TORCH_CHECK(tokens == 0,
                "gdn_spec_verify expects tokens == 0 when slot_table is empty");
  } else {
    TORCH_CHECK(width >= 1 && width <= 4,
                "gdn_spec_verify supports slot_table width in [1, 4], got ",
                width);
    TORCH_CHECK(tokens <= requests * width,
                "gdn_spec_verify packed token count exceeds requests * width");
  }
  check_index_vector(
      cu_seqlens, packed_qkv.device(), requests + 1, "cu_seqlens");
  check_index_vector(
      num_accepted, packed_qkv.device(), requests, "num_accepted");
}

torch::Tensor gdn_prefill(const torch::Tensor& packed_qkv,
                          const torch::Tensor& a,
                          const torch::Tensor& b,
                          const torch::Tensor& a_log,
                          const torch::Tensor& dt_bias,
                          torch::Tensor ssm_cache,
                          const torch::Tensor& slots,
                          const torch::Tensor& has_initial,
                          const torch::Tensor& cu_seqlens,
                          const torch::Tensor& chunk_indices,
                          int64_t key_heads) {
  const torch::Device device = packed_qkv.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  torch::DeviceGuard guard(device);

  check_packed_qkv(packed_qkv, key_heads, a_log.numel());
  const int32_t hv = static_cast<int32_t>(a_log.numel());
  const int32_t h = static_cast<int32_t>(key_heads);
  const int32_t tokens = static_cast<int32_t>(packed_qkv.size(0));
  check_gdn_cache(ssm_cache, device, hv);
  check_gate_tensors(a, b, a_log, dt_bias, device, tokens, hv);
  check_index_tensor(slots, device, /*rank=*/1, "slots");
  const int32_t n = static_cast<int32_t>(slots.size(0));
  const torch::Tensor has_init_c = as_contiguous(has_initial, torch::kBool);
  check_gdn_prefill_metadata(packed_qkv,
                             n,
                             has_init_c,
                             cu_seqlens,
                             tokens > 0 ? chunk_indices : torch::Tensor());

  const torch::Tensor packed_c = as_contiguous(packed_qkv, torch::kBFloat16);
  const torch::Tensor a_c = as_contiguous(a, torch::kBFloat16);
  const torch::Tensor b_c = as_contiguous(b, torch::kBFloat16);
  const torch::Tensor a_log_c = as_contiguous(a_log, torch::kBFloat16);
  const torch::Tensor dt_bias_c = as_contiguous(dt_bias, torch::kBFloat16);
  const torch::Tensor slots_c =
      normalize_slots_to_int32(slots, ssm_cache.size(0));
  const torch::Tensor cu_c =
      normalize_range_to_int32(cu_seqlens, 0, tokens, -1);

  torch::Tensor out =
      torch::empty({1, tokens, hv, kHeadDim}, packed_c.options());
  if (n == 0) {
    return out;
  }
  if (tokens == 0) {
    if (ssm_cache.size(0) > 0) {
      auto valid_reset = (slots_c > 0) & (slots_c < ssm_cache.size(0)) &
                         has_init_c.logical_not();
      auto safe_idx =
          torch::where(valid_reset, slots_c, torch::zeros_like(slots_c))
              .to(torch::kInt64);
      auto orig = ssm_cache.index_select(0, safe_idx);
      auto updated = torch::where(
          valid_reset.view({n, 1, 1, 1}), torch::zeros_like(orig), orig);
      ssm_cache.index_copy_(0, safe_idx, updated);
    }
    return out;
  }

  const int32_t min_chunks_bound = (tokens + 63) / 64;
  const int32_t max_chunks_bound = min_chunks_bound + n;
  const int32_t* ci_ptr = nullptr;
  int32_t total_chunks = 0;
  if (chunk_indices.defined() && chunk_indices.numel() > 0) {
    const int64_t raw_chunks = chunk_indices.size(0);
    // Clamp the 64-bit row count before narrowing to int32 and skip copying
    // chunk_indices since Stage 1/2 derive authoritative spans from cu_seqlens.
    total_chunks = static_cast<int32_t>(
        std::min<int64_t>(raw_chunks, static_cast<int64_t>(max_chunks_bound)));
    ci_ptr = nullptr;
  } else {
    // Upper bound for workspace sizing when caller omits chunk_indices.
    total_chunks = max_chunks_bound;
  }
  // Size workspaces using max_chunks_bound so stage 2 (which derives chunk
  // counts from cu_seqlens) can never read past workspace bounds even if an
  // explicit chunk_indices table under-counts sequences.
  const int32_t ws_chunks = max_chunks_bound;

  const int64_t nh = static_cast<int64_t>(n) * h;
  const int64_t nhv = static_cast<int64_t>(n) * hv;
  const int64_t npairs = nhv >> 1;
  const int64_t p_per_seq = hv >> 1;
  const int64_t full_pairs = (npairs / 32) * 32;
  const int64_t rem_pairs = npairs - full_pairs;
  const int64_t n_ch = static_cast<int64_t>(ws_chunks) * hv;
  const int64_t n_cq = static_cast<int64_t>(ws_chunks) * h;
  const int64_t shared_ws_bytes =
      n_ch * (2 * 64 * 128 * 2 + 64 * 64 * 2 + 128 * 4) +
      n_cq * (2 * 64 * 128 * 2) + 128;

  const bool is_even_pair_ratio =
      ((hv % (2 * h)) == 0) && (hv <= kMaxValueHeads);
  const bool short_ctx = (total_chunks <= 2 * n) && (hv <= kMaxValueHeads);
  const bool use_fused_paired =
      is_even_pair_ratio && (npairs >= 25 || (short_ctx && npairs >= 17));
  const bool use_fused_3to1 = (hv == 3 * h && hv <= kMaxValueHeads && nh >= 22);
  const bool use_fused_single =
      (!use_fused_paired && !use_fused_3to1) &&
      (hv <= kMaxValueHeads && (nhv == 32 || short_ctx));
  const bool use_hybrid_2stage_tail =
      use_fused_paired && (full_pairs >= 32) &&
      (p_per_seq > 0 && (32 % p_per_seq == 0)) &&
      (rem_pairs >= 1 && rem_pairs <= 8) && (total_chunks >= 4 * n) &&
      (shared_ws_bytes <= kMaxSharedWorkspaceBytes);
  const int64_t full_nh_3 = (nh / 32) * 32;
  const int64_t rem_nh_3 = nh - full_nh_3;
  const bool use_3to1_hybrid_tail =
      use_fused_3to1 && (rem_nh_3 >= 11 && rem_nh_3 <= 16) &&
      (full_nh_3 % h == 0) && (total_chunks >= 4 * n) &&
      (shared_ws_bytes <= kMaxSharedWorkspaceBytes);
  const bool use_fused = (use_fused_paired && !use_hybrid_2stage_tail) ||
                         (use_fused_3to1 && !use_3to1_hybrid_tail) ||
                         use_fused_single;

  torch::Tensor ws;
  void* ws_ptr = nullptr;
  if (!use_fused) {
    const int64_t w128 = ((nhv + 31) / 32) * 128;
    const int64_t w64 = ((nhv * 2 + 31) / 32) * 64;
    const bool use_shared_qk = use_hybrid_2stage_tail || use_3to1_hybrid_tail ||
                               (nhv <= 16) || (nhv <= 60 && w64 <= w128);
    const int64_t ws_bytes =
        use_shared_qk ? shared_ws_bytes
                      : (n_ch * (4 * 64 * 128 * 2 + 64 * 64 * 2 + 4) + 128);
    ws = torch::empty({ws_bytes}, packed_c.options().dtype(torch::kUInt8));
    ws_ptr = ws.mutable_data_ptr();
  }

  void* queue = static_cast<void*>(torch_mlu::getCurMLUStream());
  const int32_t rc = bangc_gdn_prefill(queue,
                                       packed_c.const_data_ptr(),
                                       a_c.const_data_ptr(),
                                       b_c.const_data_ptr(),
                                       a_log_c.const_data_ptr(),
                                       dt_bias_c.const_data_ptr(),
                                       ssm_cache.mutable_data_ptr<float>(),
                                       slots_c.const_data_ptr<int32_t>(),
                                       has_init_c.const_data_ptr<bool>(),
                                       cu_c.const_data_ptr<int32_t>(),
                                       ci_ptr,
                                       out.mutable_data_ptr(),
                                       ws_ptr,
                                       total_chunks,
                                       n,
                                       h,
                                       hv,
                                       tokens,
                                       static_cast<int32_t>(ssm_cache.size(0)));
  CHECK_EQ(rc, 0) << "bangc_gdn_prefill failed with rc=" << rc;
  return out;
}

torch::Tensor gdn_decode(const torch::Tensor& packed_qkv,
                         const torch::Tensor& a,
                         const torch::Tensor& b,
                         const torch::Tensor& a_log,
                         const torch::Tensor& dt_bias,
                         torch::Tensor ssm_cache,
                         const torch::Tensor& slots,
                         int64_t key_heads,
                         double scale,
                         bool normalize) {
  const torch::Device device = packed_qkv.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  torch::DeviceGuard guard(device);

  check_packed_qkv(packed_qkv, key_heads, a_log.numel());
  const int32_t hv = static_cast<int32_t>(a_log.numel());
  const int32_t h = static_cast<int32_t>(key_heads);
  const int32_t n = static_cast<int32_t>(packed_qkv.size(0));
  check_gdn_cache(ssm_cache, device, hv);
  check_gate_tensors(a, b, a_log, dt_bias, device, n, hv);
  check_index_vector(slots, device, packed_qkv.size(0), "slots");

  const torch::Tensor packed_c = as_contiguous(packed_qkv, torch::kBFloat16);
  const torch::Tensor a_c = as_contiguous(a, torch::kBFloat16);
  const torch::Tensor b_c = as_contiguous(b, torch::kBFloat16);
  const torch::Tensor a_log_c = as_contiguous(a_log, torch::kBFloat16);
  const torch::Tensor dt_bias_c = as_contiguous(dt_bias, torch::kBFloat16);
  const torch::Tensor slots_c =
      normalize_slots_to_int32(slots, ssm_cache.size(0));

  torch::Tensor out = torch::empty({n, 1, hv, kHeadDim}, packed_c.options());
  if (n == 0) {
    return out;
  }

  void* queue = static_cast<void*>(torch_mlu::getCurMLUStream());
  const int32_t rc = bangc_gdn_decode(queue,
                                      packed_c.const_data_ptr(),
                                      a_c.const_data_ptr(),
                                      b_c.const_data_ptr(),
                                      a_log_c.const_data_ptr(),
                                      dt_bias_c.const_data_ptr(),
                                      ssm_cache.mutable_data_ptr<float>(),
                                      out.mutable_data_ptr(),
                                      slots_c.const_data_ptr<int32_t>(),
                                      n,
                                      h,
                                      hv,
                                      static_cast<float>(scale),
                                      normalize,
                                      static_cast<int32_t>(ssm_cache.size(0)));
  CHECK_EQ(rc, 0) << "bangc_gdn_decode failed with rc=" << rc;
  return out;
}

torch::Tensor gdn_spec_verify(const torch::Tensor& packed_qkv,
                              const torch::Tensor& a,
                              const torch::Tensor& b,
                              const torch::Tensor& a_log,
                              const torch::Tensor& dt_bias,
                              torch::Tensor ssm_cache,
                              const torch::Tensor& slot_table,
                              const torch::Tensor& cu_seqlens,
                              const torch::Tensor& num_accepted,
                              int64_t key_heads,
                              double scale,
                              bool normalize) {
  const torch::Device device = packed_qkv.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  torch::DeviceGuard guard(device);

  check_packed_qkv(packed_qkv, key_heads, a_log.numel());
  const int32_t hv = static_cast<int32_t>(a_log.numel());
  const int32_t h = static_cast<int32_t>(key_heads);
  const int32_t tokens = static_cast<int32_t>(packed_qkv.size(0));
  check_gdn_cache(ssm_cache, device, hv);
  check_gate_tensors(a, b, a_log, dt_bias, device, tokens, hv);
  check_index_tensor(slot_table, device, /*rank=*/2, "slot_table");
  const int32_t n = static_cast<int32_t>(slot_table.size(0));
  const int32_t width = static_cast<int32_t>(slot_table.size(1));
  check_gdn_spec_metadata(packed_qkv, n, width, cu_seqlens, num_accepted);

  const torch::Tensor packed_c = as_contiguous(packed_qkv, torch::kBFloat16);
  const torch::Tensor a_c = as_contiguous(a, torch::kBFloat16);
  const torch::Tensor b_c = as_contiguous(b, torch::kBFloat16);
  const torch::Tensor a_log_c = as_contiguous(a_log, torch::kBFloat16);
  const torch::Tensor dt_bias_c = as_contiguous(dt_bias, torch::kBFloat16);
  const torch::Tensor slots_c =
      normalize_slots_to_int32(slot_table, ssm_cache.size(0));
  const torch::Tensor cu_c =
      normalize_range_to_int32(cu_seqlens, 0, tokens, -1);
  const torch::Tensor accepted_c =
      normalize_range_to_int32(num_accepted, 1, width, 0);

  torch::Tensor out = torch::empty({tokens, hv, kHeadDim}, packed_c.options());
  if (tokens == 0 || n == 0) {
    return out;
  }

  void* queue = static_cast<void*>(torch_mlu::getCurMLUStream());
  const int32_t rc = bangc_gdn_spec(queue,
                                    packed_c.const_data_ptr(),
                                    a_c.const_data_ptr(),
                                    b_c.const_data_ptr(),
                                    a_log_c.const_data_ptr(),
                                    dt_bias_c.const_data_ptr(),
                                    ssm_cache.mutable_data_ptr<float>(),
                                    out.mutable_data_ptr(),
                                    slots_c.const_data_ptr<int32_t>(),
                                    cu_c.const_data_ptr<int32_t>(),
                                    accepted_c.const_data_ptr<int32_t>(),
                                    width,
                                    n,
                                    h,
                                    hv,
                                    static_cast<float>(scale),
                                    normalize,
                                    tokens,
                                    static_cast<int32_t>(ssm_cache.size(0)));
  CHECK_EQ(rc, 0) << "bangc_gdn_spec failed with rc=" << rc;
  return out;
}

}  // namespace xllm::kernel::mlu::bangc
