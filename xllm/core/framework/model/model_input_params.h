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

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <variant>

#include "common/types.h"
#include "framework/block/block.h"
#include "framework/eplb/eplb_info.h"
#include "platform/layer_synchronizer.h"
#if defined(USE_NPU)
#include "platform/npu/npu_layer_synchronizer.h"
#endif
#if defined(USE_MLU)
#include "platform/mlu/mlu_layer_synchronizer.h"
#endif
#if defined(USE_DCU)
#include "platform/dcu/dcu_layer_synchronizer.h"
#endif
#if defined(USE_MUSA)
#include "platform/musa/musa_layer_synchronizer.h"
#endif

#include "core/framework/model/model_sampling_input.h"
#include "core/framework/model/mtp_topk_state.h"
#include "core/framework/model/typed_block_tables.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/platform/platform.h"
#include "framework/batch/batch_forward_type.h"
#include "framework/parallel_state/npu_cp_plan.h"
#include "framework/parallel_state/npu_dp_ep_padding.h"
#include "runtime/dit_forward_params.h"
#include "util/hash_util.h"
#include "util/tensor_helper.h"

namespace xllm {
class GraphEagerContext;
struct HostBackedKVRestore;
namespace npu {
struct AclGraphTaskUpdateContext;
}  // namespace npu
namespace layer {
struct AttentionMetadata;
}  // namespace layer

struct AttentionHostInput {
  // Worker-local CPU positions for the current forward, before graph padding
  // or CP sharding. Undefined for inputs produced only on the device.
  torch::Tensor positions;
  // Worker-local request spans retained when MTP expands attention into token
  // rows. Generated after transport; normal scheduler inputs leave this empty.
  std::vector<int32_t> kpool_query_lens;
  std::vector<int32_t> q_seq_lens;
  std::vector<int32_t> q_cu_seq_lens;
  std::vector<int32_t> kv_seq_lens;
  std::vector<int32_t> kv_cu_seq_lens;
  std::vector<int32_t> new_cache_slots;
  std::vector<int32_t> kv_cache_tokens_nums;
  std::vector<int32_t> ring_cur_seqlen;
  std::vector<int32_t> ring_cache_seqlen;
  torch::Tensor block_tables;
  torch::Tensor paged_kv_indptr;
  torch::Tensor paged_kv_indices;
  torch::Tensor paged_kv_last_page_len;

  const int32_t* graph_q_seq_lens_data = nullptr;
  const int32_t* graph_kv_seq_lens_data = nullptr;
};

struct AttentionDeviceInput {
  torch::Tensor q_seq_lens;
  torch::Tensor kv_seq_lens;
  torch::Tensor q_cu_seq_lens;

  torch::Tensor new_cache_slots;
  torch::Tensor block_tables;

  torch::Tensor paged_kv_indptr;
  torch::Tensor paged_kv_indices;
  torch::Tensor paged_kv_last_page_len;

  torch::Tensor new_cache_slot_offsets;
  torch::Tensor kv_cache_start_offsets;

  torch::Tensor kv_cache_tokens_nums;
  torch::Tensor history_compressed_kv;
  torch::Tensor history_k_rope;
  torch::Tensor ring_cur_seqlen;
  torch::Tensor ring_cache_seqlen;

  // Per-rank prefix slot indices for KV-split prefix AllGather. NpuCpPlan
  // supplies this graph input with the rest of the CP attention metadata.
  torch::Tensor in_prefix_slots;

  AttentionDeviceInput to(const torch::Device& device) const {
    AttentionDeviceInput out;
    out.q_seq_lens = safe_to(q_seq_lens, device, true);
    out.kv_seq_lens = safe_to(kv_seq_lens, device, true);
    if constexpr (Platform::is_cuda() || Platform::is_musa()) {
      out.q_cu_seq_lens = q_cu_seq_lens;
    } else {
      out.q_cu_seq_lens = safe_to(q_cu_seq_lens, device, true);
    }
    out.new_cache_slots = safe_to(new_cache_slots, device, true);
    out.block_tables = safe_to(block_tables, device, true);
    out.paged_kv_indptr = safe_to(paged_kv_indptr, device);
    out.paged_kv_indices = safe_to(paged_kv_indices, device);
    out.paged_kv_last_page_len = safe_to(paged_kv_last_page_len, device);
    out.new_cache_slot_offsets = safe_to(new_cache_slot_offsets, device);
    out.kv_cache_start_offsets = safe_to(kv_cache_start_offsets, device);
    out.kv_cache_tokens_nums = safe_to(kv_cache_tokens_nums, device);
    out.history_compressed_kv = safe_to(history_compressed_kv, device);
    out.history_k_rope = safe_to(history_k_rope, device);
    out.ring_cur_seqlen = safe_to(ring_cur_seqlen, device);
    out.ring_cache_seqlen = safe_to(ring_cache_seqlen, device);
    out.in_prefix_slots = safe_to(in_prefix_slots, device, true);
    return out;
  }
};

struct AttentionInput {
  enum class BufferReusePolicy {
    COPY_ON_WRITE,
    GROWABLE,
    FIXED_CAPACITY,
  };

  struct PackedIntInput {
    const std::vector<int32_t>* values = nullptr;
    torch::Tensor* host_view = nullptr;
    torch::Tensor* device_view = nullptr;
  };

  AttentionHostInput host;
  AttentionDeviceInput device;
  torch::Tensor attention_host_buffer;
  torch::Tensor attention_device_buffer;
  uint64_t attention_buffer_bytes = 0;
  uint64_t attention_buffer_capacity = 0;
  std::shared_ptr<int> attention_buffer_owner = std::make_shared<int>(0);

  AttentionInput to(const torch::Device& target_device) const {
    AttentionInput out;
    out.host = host;
    out.device = device.to(target_device);
    out.attention_host_buffer = attention_host_buffer;
    out.attention_device_buffer = attention_device_buffer;
    out.attention_buffer_bytes = attention_buffer_bytes;
    out.attention_buffer_capacity = attention_buffer_capacity;
    out.attention_buffer_owner = attention_buffer_owner;
    return out;
  }

  bool rebuild_device_buffer(
      const torch::Device& target_device,
      const std::vector<PackedIntInput>& extra_int_inputs = {},
      BufferReusePolicy reuse_policy = BufferReusePolicy::COPY_ON_WRITE) {
    struct Entry {
      const void* source = nullptr;
      std::vector<int64_t> sizes;
      torch::ScalarType dtype = torch::kUInt8;
      torch::Tensor* host_target = nullptr;
      torch::Tensor* target = nullptr;
      uint64_t offset = 0;
      uint64_t bytes = 0;
      uint64_t aligned_bytes = 0;
    };

    auto align_up = [](uint64_t value, uint64_t alignment) {
      return ((value + alignment - 1) / alignment) * alignment;
    };

    CHECK_EQ(host.q_seq_lens.empty(), host.q_cu_seq_lens.empty())
        << "q_seq_lens and q_cu_seq_lens must be provided together";

    std::vector<Entry> entries;
    std::vector<torch::Tensor> tensor_sources;
    tensor_sources.reserve(16);

    auto add_raw = [&entries](const void* source,
                              std::vector<int64_t> sizes,
                              torch::ScalarType dtype,
                              uint64_t bytes,
                              torch::Tensor* host_target,
                              torch::Tensor* target) {
      if (source == nullptr || bytes == 0) {
        return;
      }
      entries.push_back(Entry{
          source, std::move(sizes), dtype, host_target, target, 0, bytes, 0});
    };

    auto add_int_vector = [&add_raw](const std::vector<int32_t>& values,
                                     torch::Tensor* host_target,
                                     torch::Tensor* target) {
      if (values.empty()) {
        return;
      }
      add_raw(values.data(),
              {static_cast<int64_t>(values.size())},
              torch::kInt,
              static_cast<uint64_t>(values.size() * sizeof(int32_t)),
              host_target,
              target);
    };

    auto add_cpu_tensor = [&entries, &tensor_sources](
                              const torch::Tensor& tensor,
                              torch::Tensor* target) {
      if (!tensor.defined()) {
        return;
      }
      if (!tensor.device().is_cpu()) {
        return;
      }
      tensor_sources.emplace_back(tensor.contiguous());
      const torch::Tensor& source = tensor_sources.back();
      const uint64_t bytes =
          static_cast<uint64_t>(source.numel() * source.element_size());
      if (bytes == 0) {
        return;
      }
      entries.push_back(Entry{source.data_ptr(),
                              source.sizes().vec(),
                              source.scalar_type(),
                              nullptr,
                              target,
                              0,
                              bytes,
                              0});
    };

    for (const PackedIntInput& extra : extra_int_inputs) {
      CHECK(extra.values != nullptr);
      add_int_vector(*extra.values, extra.host_view, extra.device_view);
    }
    add_int_vector(host.q_seq_lens, nullptr, &device.q_seq_lens);
    add_int_vector(host.kv_seq_lens, nullptr, &device.kv_seq_lens);
    add_int_vector(host.q_cu_seq_lens, nullptr, &device.q_cu_seq_lens);
    add_int_vector(host.new_cache_slots, nullptr, &device.new_cache_slots);
    add_cpu_tensor(host.block_tables, &device.block_tables);
    add_int_vector(
        host.kv_cache_tokens_nums, nullptr, &device.kv_cache_tokens_nums);
    add_int_vector(host.ring_cur_seqlen, nullptr, &device.ring_cur_seqlen);
    add_int_vector(host.ring_cache_seqlen, nullptr, &device.ring_cache_seqlen);

    add_cpu_tensor(device.paged_kv_indptr, &device.paged_kv_indptr);
    add_cpu_tensor(device.paged_kv_indices, &device.paged_kv_indices);
    add_cpu_tensor(device.paged_kv_last_page_len,
                   &device.paged_kv_last_page_len);
    add_cpu_tensor(device.new_cache_slot_offsets,
                   &device.new_cache_slot_offsets);
    add_cpu_tensor(device.kv_cache_start_offsets,
                   &device.kv_cache_start_offsets);
    add_cpu_tensor(device.history_compressed_kv, &device.history_compressed_kv);
    add_cpu_tensor(device.history_k_rope, &device.history_k_rope);

    if (entries.empty()) {
      attention_buffer_bytes = 0;
      return true;
    }

    constexpr uint64_t kAlignment = 16;
    uint64_t total_bytes = 0;
    for (auto& entry : entries) {
      total_bytes = align_up(total_bytes, kAlignment);
      entry.offset = total_bytes;
      entry.aligned_bytes = align_up(entry.bytes, kAlignment);
      total_bytes += entry.aligned_bytes;
    }
    if (total_bytes == 0) {
      attention_buffer_bytes = 0;
      return true;
    }

    if (reuse_policy == BufferReusePolicy::COPY_ON_WRITE) {
      detach_attention_buffer_if_shared();
    }
    if (reuse_policy == BufferReusePolicy::FIXED_CAPACITY) {
      CHECK(attention_host_buffer.defined() &&
            attention_device_buffer.defined());
      CHECK_GE(attention_buffer_capacity, total_bytes)
          << "fixed attention buffer cannot grow after graph capture";
    } else {
      ensure_attention_buffer_capacity(total_bytes, target_device);
    }
    attention_buffer_bytes = total_bytes;

    auto* host_base = static_cast<char*>(attention_host_buffer.data_ptr());
    for (const auto& entry : entries) {
      if (entry.bytes == 0) {
        continue;
      }
      std::memcpy(host_base + entry.offset, entry.source, entry.bytes);
      if (entry.aligned_bytes > entry.bytes) {
        std::memset(host_base + entry.offset + entry.bytes,
                    0,
                    static_cast<size_t>(entry.aligned_bytes - entry.bytes));
      }
    }

    attention_device_buffer.narrow(0, 0, static_cast<int64_t>(total_bytes))
        .copy_(attention_host_buffer.narrow(
                   0, 0, static_cast<int64_t>(total_bytes)),
               /*non_blocking=*/true);
    const char* device_base =
        static_cast<const char*>(attention_device_buffer.data_ptr());
    for (const auto& entry : entries) {
      if (entry.host_target != nullptr) {
        void* host_ptr = host_base + entry.offset;
        *entry.host_target = torch::from_blob(
            host_ptr,
            entry.sizes,
            torch::TensorOptions().dtype(entry.dtype).device(torch::kCPU));
      }
      if (entry.target == nullptr) {
        continue;
      }
      const void* ptr = device_base + entry.offset;
#if defined(USE_CUDA) || defined(USE_DCU)
      if (target_device.type() == torch::kCUDA) {
        *entry.target = get_tensor_from_blob(
            entry.sizes, entry.dtype, ptr, attention_device_buffer);
        continue;
      }
#endif
#if defined(USE_MLU) || defined(USE_MUSA)
      if (target_device.type() == torch::kPrivateUse1) {
        *entry.target = get_tensor_from_blob(
            entry.sizes, entry.dtype, ptr, attention_device_buffer);
        continue;
      }
#endif
#if defined(USE_NPU)
      *entry.target = get_tensor_from_blob(entry.sizes, entry.dtype, ptr);
#else
      (void)ptr;
#endif
    }
    return true;
  }

  void reserve_device_buffer_capacity(uint64_t capacity,
                                      const torch::Device& target_device) {
    ensure_attention_buffer_capacity(capacity, target_device);
  }

 private:
  void detach_attention_buffer_if_shared() {
    if (attention_buffer_owner == nullptr) {
      attention_buffer_owner = std::make_shared<int>(0);
    }
    if (attention_buffer_owner.use_count() <= 1) {
      return;
    }
    attention_buffer_owner = std::make_shared<int>(0);
    attention_host_buffer = torch::Tensor();
    attention_device_buffer = torch::Tensor();
    attention_buffer_bytes = 0;
    attention_buffer_capacity = 0;
  }

  void ensure_attention_buffer_capacity(uint64_t total_bytes,
                                        const torch::Device& target_device) {
    if (attention_host_buffer.defined() && attention_device_buffer.defined() &&
        attention_host_buffer.device().is_cpu() &&
        attention_device_buffer.device() == target_device &&
        attention_buffer_capacity >= total_bytes) {
      return;
    }

    const uint64_t new_capacity = std::max(
        total_bytes, std::max<uint64_t>(attention_buffer_capacity * 2, 1024));
    attention_host_buffer = torch::empty({static_cast<int64_t>(new_capacity)},
                                         torch::TensorOptions()
                                             .dtype(torch::kUInt8)
                                             .device(torch::kCPU)
                                             .pinned_memory(true));
    attention_device_buffer = torch::empty(
        {static_cast<int64_t>(new_capacity)},
        torch::TensorOptions().dtype(torch::kUInt8).device(target_device));
    attention_buffer_capacity = new_capacity;
  }
};

enum class TransferType : uint8_t {
  G2H = 0,  // global memory(KVCache store) to host memory(DRAM)
  H2D = 1,  // host memory(DRAM) to device memory(HBM)
  D2H = 2,
  H2G = 3,
};

struct BlockTransferInfo {
  int32_t src_block_id = -1;
  int32_t dst_block_id = -1;
  uint8_t hash_key[XXH3_128BITS_HASH_VALUE_LEN];
  BlockType block_type = BlockType::KV;
  TransferType transfer_type = TransferType::G2H;
  size_t checkpoint_row = 0;

  BlockTransferInfo(int32_t src_block_id, int32_t dst_block_id) {
    this->src_block_id = src_block_id;
    this->dst_block_id = dst_block_id;
  }

  BlockTransferInfo(int32_t src_id,
                    int32_t dst_id,
                    const uint8_t* key,
                    TransferType type,
                    BlockType btype = BlockType::KV)
      : src_block_id(src_id),
        dst_block_id(dst_id),
        block_type(btype),
        transfer_type(type) {
    memcpy(hash_key, key, XXH3_128BITS_HASH_VALUE_LEN);
  }

  BlockTransferInfo(const BlockTransferInfo& other)
      : src_block_id(other.src_block_id),
        dst_block_id(other.dst_block_id),
        block_type(other.block_type),
        transfer_type(other.transfer_type),
        checkpoint_row(other.checkpoint_row) {
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);
  }

  BlockTransferInfo(BlockTransferInfo&& other)
      : src_block_id(other.src_block_id),
        dst_block_id(other.dst_block_id),
        block_type(other.block_type),
        transfer_type(other.transfer_type),
        checkpoint_row(other.checkpoint_row) {
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);

    other.src_block_id = -1;
    other.dst_block_id = -1;
  }

  BlockTransferInfo& operator=(const BlockTransferInfo& other) {
    src_block_id = other.src_block_id;
    dst_block_id = other.dst_block_id;
    block_type = other.block_type;
    transfer_type = other.transfer_type;
    checkpoint_row = other.checkpoint_row;
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);
    return *this;
  }

  BlockTransferInfo& operator=(BlockTransferInfo&& other) {
    src_block_id = other.src_block_id;
    dst_block_id = other.dst_block_id;
    block_type = other.block_type;
    transfer_type = other.transfer_type;
    checkpoint_row = other.checkpoint_row;
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);

    other.src_block_id = -1;
    other.dst_block_id = -1;
    return *this;
  }

  // Hex of the 16-byte XXH3 block hash, matching the hash suffix of a
  // Store key. Decimal byte dumps are not comparable across Prefill GET and
  // Decode PUT logs.
  std::string hash_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(XXH3_128BITS_HASH_VALUE_LEN * 2, '0');
    for (uint32_t i = 0; i < XXH3_128BITS_HASH_VALUE_LEN; ++i) {
      hex[i * 2] = kHex[hash_key[i] >> 4];
      hex[i * 2 + 1] = kHex[hash_key[i] & 0x0f];
    }
    return hex;
  }

  std::string to_string() const {
    return std::to_string(src_block_id) + "->" + std::to_string(dst_block_id) +
           ", type=" + std::to_string(static_cast<uint32_t>(block_type)) +
           ", transfer=" +
           std::to_string(static_cast<uint32_t>(transfer_type)) +
           ", hash=" + hash_hex();
  }
};

class RoutedTransferBatch {
 public:
  // Split-token KV transfers partitioned by token_stripe (0 .. kv_split_size -
  // 1).
  std::vector<std::vector<BlockTransferInfo>> kv_by_stripe;
  // Non-split transfers (LINEAR / SWA / replicated) shared across all ranks in
  // the DP.
  std::vector<BlockTransferInfo> shared_transfers;

  bool empty() const {
    if (!shared_transfers.empty()) {
      return false;
    }
    for (const auto& stripe : kv_by_stripe) {
      if (!stripe.empty()) {
        return false;
      }
    }
    return true;
  }

  size_t total_blocks() const {
    size_t total = shared_transfers.size();
    for (const auto& stripe : kv_by_stripe) {
      total += stripe.size();
    }
    return total;
  }

  std::vector<BlockTransferInfo> flatten() const {
    std::vector<BlockTransferInfo> flat;
    flat.reserve(total_blocks());
    for (const auto& stripe : kv_by_stripe) {
      flat.insert(flat.end(), stripe.begin(), stripe.end());
    }
    flat.insert(flat.end(), shared_transfers.begin(), shared_transfers.end());
    return flat;
  }

  void set_transfer_type(TransferType type) {
    for (auto& stripe : kv_by_stripe) {
      for (auto& info : stripe) {
        info.transfer_type = type;
      }
    }
    for (auto& info : shared_transfers) {
      info.transfer_type = type;
    }
  }

  TransferType transfer_type() const {
    for (const auto& stripe : kv_by_stripe) {
      if (!stripe.empty()) {
        return stripe.front().transfer_type;
      }
    }
    if (!shared_transfers.empty()) {
      return shared_transfers.front().transfer_type;
    }
    return TransferType::D2H;
  }
};

struct BatchInputMeta {
  BatchForwardType batch_forward_type;
  int32_t num_sequences = 0;
  int32_t actual_num_sequences = 0;
  int32_t kv_max_seq_len = 0;
  int32_t q_max_seq_len = 0;
  uint64_t batch_id = 0;
  // Zero for unsampled input. Otherwise pair with batch_id to identify the
  // dispatch even when a Worker persists across a Master restart.
  uint64_t batch_log_producer_id = 0;
  bool requires_host_restore = false;
  bool is_graph_warmup = false;
  // Rows per logical sequence of a NON-expanded spec-verify batch (1 = not a
  // packed verify). The validate builder that expands each sequence into
  // Packed target verification carries the proposal count so graphs can
  // tell such a batch apart from a plain decode whose token-row count happens
  // to be the same; the chunked/expanded layout keeps 1 because its width is
  // already carried by the per-sequence linear-state / query-chunk metadata.
  int32_t num_speculative_tokens = 0;
  // Local MTP scheduling metadata; Python owns the cross-step top-k state.
  int32_t mtp_draft_step = 0;
};

// Stable, model-execution view of the logical batch. Unlike
// BatchInputMeta::num_sequences, these fields are never repurposed to describe
// expanded attention rows or graph buckets.
class ExecutionBatchMetadata final {
 public:
  void set_scheduled_tokens(std::vector<int32_t> scheduled_tokens) {
    CHECK_EQ(scheduled_tokens.size(), static_cast<size_t>(num_reqs));
    query_start_loc.clear();
    query_start_loc.reserve(scheduled_tokens.size() + 1);
    query_start_loc.emplace_back(/*value=*/0);
    for (int32_t scheduled_token_count : scheduled_tokens) {
      CHECK_GT(scheduled_token_count, 0)
          << "each scheduled request must execute tokens";
      CHECK_LE(scheduled_token_count,
               std::numeric_limits<int32_t>::max() - query_start_loc.back())
          << "execution token count exceeds int32 range";
      query_start_loc.emplace_back(query_start_loc.back() +
                                   scheduled_token_count);
    }
    num_tokens = query_start_loc.back();
    num_scheduled_tokens = std::move(scheduled_tokens);
  }

  void reset_for_draft_decode(int64_t num_decode_requests) {
    CHECK_GT(num_decode_requests, 0)
        << "a draft step must execute at least one row";
    CHECK_LE(num_decode_requests, std::numeric_limits<int32_t>::max())
        << "draft execution row count exceeds int32 range";
    num_reqs = static_cast<int32_t>(num_decode_requests);
    num_tokens = num_decode_requests;
    num_scheduled_tokens.assign(num_reqs, /*value=*/1);
    num_computed_tokens.assign(num_reqs, /*value=*/0);
    is_prefilling.assign(num_reqs, /*value=*/0);
    sequence_instance_ids.clear();
    query_start_loc.resize(static_cast<size_t>(num_reqs) + 1);
    std::iota(query_start_loc.begin(), query_start_loc.end(), int64_t{0});
  }

  int32_t num_reqs = 0;
  int64_t num_tokens = 0;
  std::vector<int32_t> num_scheduled_tokens;
  std::vector<int32_t> num_computed_tokens;
  std::vector<int32_t> query_start_loc{0};
  std::vector<uint8_t> is_prefilling;
  std::vector<uint64_t> sequence_instance_ids;
};

struct ModelEmbeddingInput {
  // Optional upstream host token view. Device-side replacement or generation
  // can make it stale: it never describes speculative rows (see
  // has_device_rewritten_tokens), and consumers must still validate its shape
  // and placeholder ids before reuse.
  torch::Tensor input_token_ids_host;

  // input embedding
  mutable torch::Tensor input_embedding;

  // embedding ids of each sequence
  std::vector<int32_t> embedding_ids;

  // linear state ids of each sequence
  std::vector<int32_t> linear_state_ids;

  // IntTensor: [n_seq]
  torch::Tensor linear_state_indices;
  std::vector<int32_t> linear_state_read_ids;
  torch::Tensor linear_state_read_indices;

  // request ids of each sequence, used by suffix decoding request identity
  std::vector<std::string> request_ids;

  // Attach id (internal request id) of every scheduled sequence,
  // index-aligned with sequence order. Unlike request_ids (last chunk only),
  // this is populated for every prefill chunk so workers can address a receive
  // session exactly.
  std::vector<std::string> sequence_attach_ids;

  // V4.1 Engram history, newest token first per request. Host KV restore
  // does not restore the Python-side compressed-token slot cache.
  std::vector<int32_t> engram_lookback_token_ids;

  // chunked prefill case of speculative decoding
  // extra token ids for each sequence, and -1 for last chunk
  std::vector<int32_t> extra_token_ids;

  // Prompt-tail bootstrap pairs: [receiver-local SWA slot, token id].
  // Engram history is Python-owned and is not part of the transferred KV.
  std::vector<int32_t> engram_history;

  // Precomputed shifted token ids for MTP prefill, aligned with tokens.
  torch::Tensor mtp_shifted_token_ids;

  // Pending PD handoff bootstrap rows for the first MTP decode step.
  std::vector<int32_t> mtp_bootstrap_row_idxes;
  torch::Tensor mtp_bootstrap_embeddings;

  ModelEmbeddingInput to(const torch::Device& device) const {
    ModelEmbeddingInput out;
    out.input_embedding = safe_to(input_embedding, device);
    out.embedding_ids = embedding_ids;
    out.linear_state_ids = linear_state_ids;
    out.linear_state_indices = safe_to(linear_state_indices, device, true);
    out.linear_state_read_ids = linear_state_read_ids;
    out.linear_state_read_indices =
        safe_to(linear_state_read_indices, device, true);
    out.request_ids = request_ids;
    out.sequence_attach_ids = sequence_attach_ids;
    out.engram_lookback_token_ids = engram_lookback_token_ids;
    out.input_token_ids_host = input_token_ids_host;
    out.extra_token_ids = extra_token_ids;
    out.engram_history = engram_history;
    out.mtp_shifted_token_ids = safe_to(mtp_shifted_token_ids, device, true);
    out.mtp_bootstrap_row_idxes = mtp_bootstrap_row_idxes;
    out.mtp_bootstrap_embeddings =
        safe_to(mtp_bootstrap_embeddings, device, true);
    return out;
  }
};

struct BlockCopyInput {
  // swap
  std::vector<BlockTransferInfo> swap_blocks;

  // block copy kernel
  torch::Tensor src_block_indices;
  torch::Tensor dst_block_indices;
  torch::Tensor cum_sum;

  BlockCopyInput to(const torch::Device& device) const {
    BlockCopyInput out;
    out.swap_blocks = swap_blocks;
    out.src_block_indices = safe_to(src_block_indices, device, true);
    out.dst_block_indices = safe_to(dst_block_indices, device, true);
    out.cum_sum = safe_to(cum_sum, device, true);
    return out;
  }
};

struct MultiModalInput {
  // multimodal
  mutable MMBatchData mm_data;

  // deep_stack for Qwen3-VL
  mutable std::vector<torch::Tensor> deep_stacks;

  MultiModalInput to(const torch::Device& device) const {
    MultiModalInput out;
    out.mm_data = MMBatchData::to(mm_data, device);
    out.deep_stacks = deep_stacks;
    return out;
  }
};

struct ParallelInput {
  // num tokens of all workers, mainly used for dp case
  std::vector<int32_t> dp_global_token_nums;
  // Original DP token counts before empty ranks are padded to one fake token.
  // Attention/FFN paths may need the padded counts, while lm_head output
  // compaction must skip true empty DP ranks.
  std::vector<int32_t> raw_dp_global_token_nums;
  // Largest actual sequence count across DP shards for a pure CP prefill
  // step. Zero if CP is disabled, the step is empty, or any shard has decode.
  int32_t dp_prefill_max_num_sequences = 0;
  // Per-DP-shard generation derived from the local batch identity. Every shard
  // receives the full vector so speculative prelaunch reuse decisions remain
  // collective-order consistent when any shard changes its batch.
  std::vector<uint64_t> dp_global_batch_generations;
  // max kv seq len of all dp shards. Graph key generation uses this so empty
  // DP decode ranks pick the same graph as ranks with real decode tokens.
  std::vector<int32_t> dp_global_kv_max_seq_lens;
  // Per-DP-shard decode flag (1 = the shard has decode tokens), replicated to
  // every shard so graph and collective-order decisions agree across the DP
  // group even when a shard has no decode rows of its own.
  std::vector<int32_t> dp_is_decode;

  DpEpPaddingData dp_ep_padding_data;
  NpuCpPlan cp_plan;
  // int8 active-token mask for aclnnMegaMoe, length = padded token count.
  // Only set by the ACL graph executor (persistent buffer) so captured
  // mega graphs can replay with per-step real token counts; eager mode
  // leaves it undefined and FusedMoE builds its own mask.
  torch::Tensor mega_active_mask;

#if defined(USE_MLU)
  std::shared_ptr<MLULayerSynchronizerImpl> layer_synchronizer = nullptr;
#elif defined(USE_DCU)
  std::shared_ptr<DCULayerSynchronizerImpl> layer_synchronizer = nullptr;
#elif defined(USE_NPU)
  std::shared_ptr<NPULayerSynchronizerImpl> layer_synchronizer = nullptr;
#elif defined(USE_MUSA)
  std::shared_ptr<MUSALayerSynchronizer> layer_synchronizer = nullptr;
#endif
  uint32_t layers_per_event = std::numeric_limits<uint32_t>::max();
  std::shared_ptr<LayerSynchronizer> layer_wise_load_synchronizer = nullptr;
  // The batch that installed layer_wise_load_synchronizer. The stale-flag
  // path in HierarchyKVCacheTransfer::set_layer_synchronizer verifies it
  // before reusing an installed synchronizer, so a synchronizer from a
  // different batch is never silently trusted.
  uint64_t layer_wise_load_batch_id = std::numeric_limits<uint64_t>::max();
  std::optional<uint32_t> draft_load_event_index;
  std::shared_ptr<const HostBackedKVRestore> host_backed_restore;
  bool host_restore_rejected = false;
#if defined(USE_NPU) || defined(USE_MUSA)
  std::vector<int64_t> query_start_loc;
#endif

  ParallelInput to(const torch::Device& device) const {
    ParallelInput out;
    out.dp_global_token_nums = dp_global_token_nums;
    out.raw_dp_global_token_nums = raw_dp_global_token_nums;
    out.dp_prefill_max_num_sequences = dp_prefill_max_num_sequences;
    out.dp_global_batch_generations = dp_global_batch_generations;
    out.dp_global_kv_max_seq_lens = dp_global_kv_max_seq_lens;
    out.dp_is_decode = dp_is_decode;
    out.dp_ep_padding_data = dp_ep_padding_data;
    out.mega_active_mask = mega_active_mask;
    out.cp_plan = cp_plan.to(device);
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
    out.layer_synchronizer = layer_synchronizer;
#endif
    out.layers_per_event = layers_per_event;
    out.layer_wise_load_synchronizer = layer_wise_load_synchronizer;
    out.layer_wise_load_batch_id = layer_wise_load_batch_id;
    out.draft_load_event_index = draft_load_event_index;
    out.host_backed_restore = host_backed_restore;
    out.host_restore_rejected = host_restore_rejected;
#if defined(USE_NPU) || defined(USE_MUSA)
    out.query_start_loc = query_start_loc;
#endif
    return out;
  }
};

inline void scale_parallel_token_counts(ParallelInput& parallel,
                                        int32_t multiplier) {
  for (int32_t& token_num : parallel.dp_global_token_nums) {
    token_num *= multiplier;
  }
  for (int32_t& token_num : parallel.raw_dp_global_token_nums) {
    token_num *= multiplier;
  }
}

using LinearStatePrefixHash = PrefixHash;
using LinearStateValidityMask = std::vector<int64_t>;

struct ExpertInput {
  torch::Tensor expert_load_data;
  torch::Tensor expert_array;
  EplbInfo eplb_info;
  torch::Tensor eplb_decode_token_mask;

  ExpertInput to(const torch::Device& device) const {
    ExpertInput out;
    out.expert_load_data = expert_load_data;
    out.expert_array = expert_array;
    out.eplb_info = eplb_info;
    out.eplb_decode_token_mask =
        safe_to(eplb_decode_token_mask, device, /*non_blocking=*/true);
    return out;
  }
};

struct GraphInput {
  GraphEagerContext* eager_context = nullptr;
  // Stable upper bound for captured attention; zero uses the batch length.
  int64_t kv_seq_len_capacity = 0;
  torch::Tensor attn_mask;
  torch::Tensor tiling_data;
  torch::Tensor num_valid_token_rows;
#if defined(USE_DCU)
  bool use_dense_flash_attention = false;
#endif
  bool use_expanded_decode_for_spec_verify_attention = false;
  torch::Tensor expanded_kv_seq_lens;
  torch::Tensor expanded_block_tables;
  torch::Tensor expanded_paged_kv_indptr;
  torch::Tensor expanded_paged_kv_indices;
  torch::Tensor expanded_paged_kv_last_page_len;
  torch::Tensor expanded_tiling_data;
  std::vector<int32_t> expanded_kv_seq_lens_vec;
#if defined(USE_NPU)
  std::shared_ptr<npu::AclGraphTaskUpdateContext> acl_graph_task_update_context;
#endif
  torch::Tensor input_tokens_override;
  // Device token sources produced by a speculative proposer. A matching
  // backend may fuse them into graph-owned target-verify storage.
  std::vector<torch::Tensor> spec_verify_draft_token_sources;
  // All dynamic target-verify source tensors retain their backing addresses
  // across replay generations. When true, the ACL graph records those
  // addresses separately from its graph key/task signature and validates them
  // before each replay.
  bool spec_verify_source_addresses_stable = false;
  // All ready events for the current static causal-conv task signature have
  // already been recorded on the signal stream. Replay can skip cold-path
  // signaling on the final-draft-to-target critical path.
  bool spec_verify_static_graph_tasks_prepared = false;

  GraphInput to(const torch::Device& device) const {
    GraphInput out;
    out.kv_seq_len_capacity = kv_seq_len_capacity;
    out.attn_mask = safe_to(attn_mask, device, true);
    out.tiling_data = safe_to(tiling_data, device, true);
    out.num_valid_token_rows = safe_to(num_valid_token_rows, device, true);
#if defined(USE_DCU)
    out.use_dense_flash_attention = use_dense_flash_attention;
#endif
    out.use_expanded_decode_for_spec_verify_attention =
        use_expanded_decode_for_spec_verify_attention;
    out.expanded_kv_seq_lens = safe_to(expanded_kv_seq_lens, device, true);
    out.expanded_block_tables = safe_to(expanded_block_tables, device, true);
    out.expanded_paged_kv_indptr =
        safe_to(expanded_paged_kv_indptr, device, true);
    out.expanded_paged_kv_indices =
        safe_to(expanded_paged_kv_indices, device, true);
    out.expanded_paged_kv_last_page_len =
        safe_to(expanded_paged_kv_last_page_len, device, true);
    out.expanded_tiling_data = safe_to(expanded_tiling_data, device, true);
    out.expanded_kv_seq_lens_vec = expanded_kv_seq_lens_vec;
#if defined(USE_NPU)
    out.acl_graph_task_update_context = acl_graph_task_update_context;
#endif
    out.input_tokens_override =
        safe_to(input_tokens_override, device, /*non_blocking=*/true);
    out.spec_verify_draft_token_sources.reserve(
        spec_verify_draft_token_sources.size());
    for (const auto& token : spec_verify_draft_token_sources) {
      out.spec_verify_draft_token_sources.push_back(
          safe_to(token, device, /*non_blocking=*/true));
    }
    out.spec_verify_source_addresses_stable =
        spec_verify_source_addresses_stable;
    out.spec_verify_static_graph_tasks_prepared =
        spec_verify_static_graph_tasks_prepared;
    return out;
  }
};

class WeightForwardContext;

struct ModelInputParams {
  std::shared_ptr<WeightForwardContext> weight_forward_context;
  // Returns true when either the host or device typed block table map holds
  // an entry for `type`.
  bool has_block_table(BlockType type) const {
    return host_block_tables.contains(type) ||
           device_block_tables.contains(type);
  }

  bool has_swa_block_table() const { return has_block_table(BlockType::SWA); }

  // Export host block tables with TypedBlockTables as the single source of
  // truth. Legacy mirror fields only backfill a BlockType when it is absent
  // from host_block_tables (e.g. legacy tests that populate only old fields).
  TypedBlockTables resolve_host_block_tables_for_export() const {
    TypedBlockTables out = host_block_tables;
    if (!out.contains(BlockType::KV)) {
      const torch::Tensor& kv_src = attention.host.block_tables.defined()
                                        ? attention.host.block_tables
                                        : attention.device.block_tables;
      if (kv_src.defined()) {
        out.set(BlockType::KV, kv_src);
      }
    }
    if (!out.contains(BlockType::EMBEDDING) &&
        !embedding.embedding_ids.empty()) {
      const int64_t rows = static_cast<int64_t>(embedding.embedding_ids.size());
      torch::Tensor emb = torch::empty({rows, 1}, torch::kInt32);
      std::copy(embedding.embedding_ids.begin(),
                embedding.embedding_ids.end(),
                emb.data_ptr<int32_t>());
      out.set(BlockType::EMBEDDING, std::move(emb));
    }
    if (!out.contains(BlockType::LINEAR) &&
        !embedding.linear_state_ids.empty()) {
      const int64_t rows =
          static_cast<int64_t>(embedding.linear_state_ids.size());
      const bool has_read =
          embedding.linear_state_read_ids.size() == static_cast<size_t>(rows);
      bool has_valid_linear = false;
      for (int64_t i = 0; i < rows; ++i) {
        const int32_t w = embedding.linear_state_ids[static_cast<size_t>(i)];
        const int32_t r =
            has_read ? embedding.linear_state_read_ids[static_cast<size_t>(i)]
                     : w;
        if (w >= 0 || r >= 0) {
          has_valid_linear = true;
          break;
        }
      }
      if (has_valid_linear) {
        torch::Tensor lin = torch::empty({rows, 2}, torch::kInt32);
        int32_t* dst = lin.data_ptr<int32_t>();
        for (int64_t i = 0; i < rows; ++i) {
          const int32_t w = embedding.linear_state_ids[static_cast<size_t>(i)];
          const int32_t r =
              has_read ? embedding.linear_state_read_ids[static_cast<size_t>(i)]
                       : w;
          dst[i * 2] = w;
          dst[i * 2 + 1] = r;
        }
        out.set(BlockType::LINEAR, std::move(lin));
      }
    }
    return out;
  }

  // Drops every recurrent (linear attention) state field. Pure full-attention
  // drafts in the DFlash family and MTP reuse a hybrid target's ForwardInput
  // and must call this so target-only slot ids do not classify their rows as
  // recurrent, which would enter a stateful path the draft has no cache for.
  void clear_linear_attention_state() {
    host_block_tables.erase(BlockType::LINEAR);
    device_block_tables.erase(BlockType::LINEAR);
    embedding.linear_state_ids.clear();
    embedding.linear_state_indices = torch::Tensor();
    embedding.linear_state_read_ids.clear();
    embedding.linear_state_read_indices = torch::Tensor();
    linear_state_validity_mask.clear();
    linear_state_validity_mask_tensor = torch::Tensor();
  }

  ModelInputParams to(const torch::Device& device) const {
    ModelInputParams params;
    params.weight_forward_context = weight_forward_context;
    params.meta = meta;
    params.execution_batch = execution_batch;
    params.sampling = sampling;
    params.host_block_tables = host_block_tables.to_cpu(/*non_blocking=*/true);
    if (!device_block_tables.empty()) {
      params.device_block_tables =
          device_block_tables.to(device, /*non_blocking=*/true);
    } else if (!host_block_tables.empty()) {
      params.device_block_tables =
          host_block_tables.to(device, /*non_blocking=*/true);
    }
    const bool share_kv_device_table =
        !params.host_block_tables.contains(BlockType::SWA) &&
        params.device_block_tables.contains(BlockType::KV) &&
        attention.device.block_tables.defined() &&
        host_block_tables.contains(BlockType::KV) &&
        attention.device.block_tables.is_same(
            host_block_tables.at(BlockType::KV));
    if (share_kv_device_table) {
      // Avoid uploading the identical KV block table twice; reuse the
      // device_block_tables[KV] tensor directly.
      auto attn_without_dup_kv = attention;
      attn_without_dup_kv.device.block_tables = torch::Tensor();
      params.attention = attn_without_dup_kv.to(device);
      params.attention.device.block_tables =
          params.device_block_tables.at(BlockType::KV);
    } else {
      params.attention = attention.to(device);
      if (!params.host_block_tables.contains(BlockType::SWA) &&
          !params.attention.device.block_tables.defined() &&
          params.device_block_tables.contains(BlockType::KV)) {
        params.attention.device.block_tables =
            params.device_block_tables.at(BlockType::KV);
      }
    }
    params.embedding = embedding.to(device);
    params.block_copy = block_copy.to(device);
    params.multimodal = multimodal.to(device);
    params.parallel = parallel.to(device);
    params.expert = expert.to(device);
    params.graph = graph.to(device);
    if (dit_forward_input.has_value()) {
      params.dit_forward_input.emplace(dit_forward_input->to(device));
    }
    params.linear_state_validity_mask = linear_state_validity_mask;
    params.linear_state_validity_mask_tensor =
        safe_to(linear_state_validity_mask_tensor, device, true);
    params.is_spec_verify = is_spec_verify;
    params.use_dflash_proposal_attention = use_dflash_proposal_attention;
    params.num_accepted_tokens = safe_to(num_accepted_tokens, device, true);
    params.num_accepted_tokens_host = num_accepted_tokens_host;
    if constexpr (Platform::is_musa()) {
      params.attn_metadata = attn_metadata;
    }
    params.mtp_topk_state =
        mtp_topk_state == nullptr ? nullptr : mtp_topk_state->to(device);
    if (params.host_block_tables.contains(BlockType::LINEAR) &&
        params.embedding.linear_state_ids.empty()) {
      const torch::Tensor lin =
          params.host_block_tables.at(BlockType::LINEAR).contiguous();
      if (lin.defined() && lin.dim() == 2 && lin.size(1) >= 2) {
        const int64_t rows = lin.size(0);
        const int32_t* ptr = lin.data_ptr<int32_t>();
        params.embedding.linear_state_ids.resize(static_cast<size_t>(rows));
        params.embedding.linear_state_read_ids.resize(
            static_cast<size_t>(rows));
        for (int64_t i = 0; i < rows; ++i) {
          params.embedding.linear_state_ids[static_cast<size_t>(i)] =
              ptr[i * 2];
          params.embedding.linear_state_read_ids[static_cast<size_t>(i)] =
              ptr[i * 2 + 1];
        }
      }
    }
    if (params.host_block_tables.contains(BlockType::EMBEDDING) &&
        params.embedding.embedding_ids.empty()) {
      const torch::Tensor emb =
          params.host_block_tables.at(BlockType::EMBEDDING).contiguous();
      if (emb.defined() && emb.dim() == 2 && emb.size(1) >= 1) {
        const int64_t rows = emb.size(0);
        const int32_t* ptr = emb.data_ptr<int32_t>();
        params.embedding.embedding_ids.assign(ptr, ptr + rows);
      }
    }
    params.mtp_shifted_token_ids = safe_to(mtp_shifted_token_ids, device, true);
    if (!params.embedding.linear_state_indices.defined() &&
        !params.embedding.linear_state_ids.empty()) {
      params.embedding.linear_state_indices =
          torch::tensor(params.embedding.linear_state_ids, torch::kInt)
              .to(device);
    }
    if (!params.embedding.linear_state_read_indices.defined() &&
        !params.embedding.linear_state_ids.empty()) {
      auto& read_ids = params.embedding.linear_state_read_ids;
      if (read_ids.empty()) {
        read_ids = params.embedding.linear_state_ids;
      }
      CHECK_EQ(read_ids.size(), params.embedding.linear_state_ids.size());
      params.embedding.linear_state_read_indices =
          torch::tensor(read_ids, torch::kInt).to(device);
    }

    // Multi-tenant LoRA routing. Propagate adapter_ids and, if any sequence
    // actually routes to an adapter, materialise adapter_ids_per_token on
    // device via repeat_interleave so MoE expert grouped-gemm delta /
    // slow-path per-token masking can index straight into it. The per-seq
    // vector keeps zeros (0 = base row) so wrapper slicing stays aligned;
    // only the per-token expansion needs the all-nonzero guard, because a
    // pure-base batch still fills adapter_ids with zeros for every sequence
    // (#506 review finding: without the guard each stock decode step builds
    // a CPU tensor and pays one H2D copy for nothing).
    params.adapter_ids = adapter_ids;
    const bool batch_has_adapters =
        std::any_of(adapter_ids.begin(), adapter_ids.end(), [](uint64_t id) {
          return id != 0;
        });
    if (batch_has_adapters) {
      std::vector<int64_t> host;
      host.reserve(1024);
      for (size_t si = 0; si < adapter_ids.size(); ++si) {
        const int64_t seq_len = get_q_seq_len(static_cast<int32_t>(si));
        CHECK_GE(seq_len, 0);
        for (int64_t t = 0; t < seq_len; ++t) {
          host.push_back(static_cast<int64_t>(adapter_ids[si]));
        }
      }
      if (!host.empty()) {
        auto host_t = torch::tensor(host, torch::kInt64);
        params.adapter_ids_per_token = safe_to(host_t, device, true);
      }
    }

    return params;
  }

  void print() const {
    LOG(INFO) << "ModelInputParams: batch_forward_type is "
              << meta.batch_forward_type.to_string() << " , num_sequences is "
              << meta.num_sequences << " , kv_max_seq_len is "
              << meta.kv_max_seq_len << " , q_max_seq_len is "
              << meta.q_max_seq_len;
    LOG(INFO) << "ModelInputParams: attention.host.kv_seq_lens is "
              << attention.host.kv_seq_lens;
    LOG(INFO) << "ModelInputParams: attention.host.q_seq_lens is "
              << attention.host.q_seq_lens;
    LOG(INFO) << "ModelInputParams: batch_forward_type is "
              << meta.batch_forward_type.to_string();
    LOG(INFO) << "ModelInputParams: dp_global_token_nums is "
              << parallel.dp_global_token_nums
              << ", dp_is_decode: " << parallel.dp_is_decode;
    LOG(INFO) << "ModelInputParams: is_spec_verify is " << is_spec_verify
              << ", use_dflash_proposal_attention is "
              << use_dflash_proposal_attention;
  }

  int32_t get_q_seq_len(int32_t seq_idx) const {
    CHECK_GE(seq_idx, 0);
#if defined(USE_NPU)
    CHECK_LT(static_cast<size_t>(seq_idx), attention.host.q_seq_lens.size())
        << "seq_idx out of range";
    return attention.host.q_seq_lens[seq_idx];
#else
    CHECK_LT(static_cast<size_t>(seq_idx) + 1, attention.host.q_seq_lens.size())
        << "seq_idx out of range";
    return attention.host.q_seq_lens[seq_idx + 1] -
           attention.host.q_seq_lens[seq_idx];
#endif
  }

  bool synchronize_layer(int64_t layer_idx) const {
    if (parallel.layer_wise_load_synchronizer == nullptr) {
      return true;
    }
    CHECK_GE(layer_idx, 0) << "Layer index must be non-negative.";
    if (static_cast<uint64_t>(layer_idx) % parallel.layers_per_event == 0) {
      return parallel.layer_wise_load_synchronizer->synchronize_layer(
          layer_idx / parallel.layers_per_event);
    }
    return true;
  }

  bool synchronize_all_layers() const {
    if (parallel.layer_wise_load_synchronizer == nullptr) {
      return true;
    }
    for (uint32_t event_index = 0;
         event_index < parallel.layer_wise_load_synchronizer->size();
         ++event_index) {
      if (!parallel.layer_wise_load_synchronizer->synchronize_layer(
              static_cast<int64_t>(event_index))) {
        return false;
      }
    }
    return true;
  }

  bool synchronize_draft_layer() const {
    if (parallel.layer_wise_load_synchronizer == nullptr) {
      return true;
    }
    if (!parallel.draft_load_event_index.has_value()) {
      return true;
    }
    return parallel.layer_wise_load_synchronizer->synchronize_layer(
        static_cast<int64_t>(*parallel.draft_load_event_index));
  }

  bool record_layer(uint32_t layer_idx, const torch::Device& device) const {
#if defined(USE_MLU) || defined(USE_DCU) || defined(USE_MUSA)
    if (parallel.layer_synchronizer != nullptr) {
      return parallel.layer_synchronizer->record_current(layer_idx,
                                                         device.index());
    }
#else
    (void)layer_idx;
    (void)device;
#endif
    return true;
  }

  BatchInputMeta meta;
  ExecutionBatchMetadata execution_batch;
  std::optional<ModelSamplingInput> sampling;
  AttentionInput attention;
  ModelEmbeddingInput embedding;
  ParallelInput parallel;
  BlockCopyInput block_copy;
  MultiModalInput multimodal;
  ExpertInput expert;
  GraphInput graph;

  // Unified per-BlockType block tables dispatched to workers.
  // Each entry carries a 2D int32 tensor [num_sequences, cols_for_type].
  TypedBlockTables host_block_tables;
  TypedBlockTables device_block_tables;

  // Shifted target token ids for MTP training/evaluation paths.
  torch::Tensor mtp_shifted_token_ids;

  // Structured per-row linear-state cache operations.
  // Worker-produced per-row result declaring whether the recurrent state is
  // valid for model-forward consumption after restore processing.
  LinearStateValidityMask linear_state_validity_mask;
  // Graph executors supply a persistent device copy to avoid materializing the
  // host mask while the accelerator queue is under graph capture.
  torch::Tensor linear_state_validity_mask_tensor;

  bool is_spec_verify = false;
  // Set after input preparation for the local DFlash2 target prefill.
  bool keep_cp_aux_in_gather_order = false;
  // Selects the DFlash-family (DFlash2/DSpark) proposal attention path for this
  // batch. Set only where that path is valid: DFlash2 requires the prelaunch
  // gate and a non-warmup batch, while DSpark sets it on every proposal. False
  // keeps the ordinary attention path even when the forward is a draft
  // proposal. Distinct from the target spec-verify flag.
  bool use_dflash_proposal_attention = false;
  // Propagated to AttentionMetadata for caller-managed cacheless prefill.
  bool prefill_without_cache = false;
  torch::Tensor num_accepted_tokens;
  // Backend-neutral state reused by the next MTP draft step.
  MtpTopkStatePtr mtp_topk_state;
  std::vector<int64_t> num_accepted_tokens_host;

  // dit input data
  std::optional<DiTForwardInput> dit_forward_input;

  // Optional attention metadata, built by executor
  // Using shared_ptr with forward declaration to avoid circular dependency
  std::shared_ptr<layer::AttentionMetadata> attn_metadata;

  // Flag for graph capture/replay mode.
  bool enable_graph = false;

  // Multi-tenant LoRA routing: per-sequence adapter int_id (0 = base model)
  // populated from Sequence::adapter_id() and index-aligned with
  // attention.host.q_seq_lens (one entry per sequence in the batch).
  // Consumed by LoRA wrappers via current_lora_context() to pick the right
  // adapter A/B tensors for each seq.
  std::vector<uint64_t> adapter_ids;

  // Per-token adapter id tensor, built lazily on the device in to(device)
  // from (adapter_ids, q_seq_lens_vec) via repeat_interleave. Used by MoE
  // expert LoRA (fused grouped-gemm delta) and the slow-path per-token
  // masking. Undefined when adapter_ids is empty (pure-base batch).
  torch::Tensor adapter_ids_per_token;
};

// Speculative verification and DFlash proposal rows are expanded or replaced
// on device, so host token snapshots taken upstream do not describe them.
inline bool has_device_rewritten_tokens(const ModelInputParams& params) {
  return params.is_spec_verify || params.use_dflash_proposal_attention ||
         params.meta.num_speculative_tokens > 0;
}

}  // namespace xllm
