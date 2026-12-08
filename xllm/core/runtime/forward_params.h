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
#include <torch/torch.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.h"
#include "core/framework/constraint/output_rows.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_data.h"
#include "framework/config/execution_config.h"
#include "framework/model/model_input_params.h"
#include "framework/sampling/beam_searcher.h"
#include "framework/sampling/json_object_grammar.h"
#include "framework/sampling/sampling_params.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "runtime/dit_forward_params.h"

namespace xllm {

struct ForwardInput;

namespace detail {

constexpr uint64_t kForwardInputBufferAlignment = 16;

inline uint64_t align_up(uint64_t value, uint64_t alignment) {
  if (alignment == 0) {
    return value;
  }
  return ((value + alignment - 1) / alignment) * alignment;
}

inline bool supports_contiguous_forward_input_buffer(
    const torch::Device& device) {
  if constexpr (Platform::is_cuda()) {
    return device.type() == torch::kCUDA;
  } else if constexpr (Platform::is_mlu() || Platform::is_musa()) {
    return device.type() == torch::kPrivateUse1;
  } else {
    return Platform::is_npu();
  }
}

bool try_to_device_from_input_host_buffer(const ForwardInput& input,
                                          const torch::Device& device,
                                          torch::ScalarType dtype,
                                          ForwardInput& output);

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   torch::ScalarType dtype,
                                   ForwardInput& output,
                                   bool materialize_device_buffer);

// The caller must retain any pinned input buffer until the asynchronous
// device upload has completed.
bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   torch::ScalarType dtype,
                                   ForwardInput& output,
                                   bool materialize_device_buffer,
                                   bool non_blocking_device_upload);

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   ForwardInput& output);

struct ForwardInputBufferEntry {
  torch::Tensor host_tensor;
  torch::Tensor* target = nullptr;
  uint64_t offset = 0;
  uint64_t aligned_bytes = 0;

  // LoRA adapter int_id per sequence, index-aligned with sequence order.
  // Populated by BatchInputBuilder from Sequence::adapter_id() and carried
  // through the shm channel to non-rank0 workers. Consumed by
  // ModelInputParams::to(device) to build adapter_ids_per_token.
  std::vector<uint64_t> adapter_ids;
};

struct ForwardInputBufferPlan {
  std::vector<ForwardInputBufferEntry> entries;

  bool add(const torch::Tensor& tensor, torch::Tensor* target) {
    if (!tensor.defined()) {
      return true;
    }
    if (!tensor.device().is_cpu()) {
      return false;
    }
    entries.push_back({tensor.contiguous(), target, 0, 0});
    return true;
  }

  uint64_t prepare_layout() {
    uint64_t total = 0;
    for (auto& entry : entries) {
      total = align_up(total, kForwardInputBufferAlignment);
      entry.offset = total;
      const uint64_t bytes = static_cast<uint64_t>(
          entry.host_tensor.numel() * entry.host_tensor.element_size());
      entry.aligned_bytes = align_up(bytes, kForwardInputBufferAlignment);
      total += entry.aligned_bytes;
    }
    return total;
  }

  torch::Tensor build_host_buffer(uint64_t total_bytes) const {
    auto buffer = torch::empty({static_cast<int64_t>(total_bytes)},
                               torch::TensorOptions()
                                   .dtype(torch::kUInt8)
                                   .device(torch::kCPU)
                                   .pinned_memory(true));
    auto* base = static_cast<char*>(buffer.data_ptr());
    for (const auto& entry : entries) {
      const uint64_t bytes = static_cast<uint64_t>(
          entry.host_tensor.numel() * entry.host_tensor.element_size());
      if (bytes == 0) {
        continue;
      }
      std::memcpy(base + entry.offset, entry.host_tensor.data_ptr(), bytes);
      if (entry.aligned_bytes > bytes) {
        std::memset(base + entry.offset + bytes,
                    0,
                    static_cast<size_t>(entry.aligned_bytes - bytes));
      }
    }
    return buffer;
  }

  void bind_device_views(const torch::Tensor& device_buffer,
                         const torch::Device& device) const {
    const char* base = static_cast<const char*>(device_buffer.data_ptr());
    for (const auto& entry : entries) {
      if (entry.target == nullptr || !entry.host_tensor.defined()) {
        continue;
      }
      const void* ptr = base + entry.offset;
#if defined(USE_CUDA) || defined(USE_DCU)
      if (device.type() == torch::kCUDA) {
        *entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                             entry.host_tensor.scalar_type(),
                                             ptr,
                                             device_buffer);
        continue;
      }
#endif
#if defined(USE_MLU) || defined(USE_MUSA)
      if (device.type() == torch::kPrivateUse1) {
        *entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                             entry.host_tensor.scalar_type(),
                                             ptr,
                                             device_buffer);
        continue;
      }
#endif
#if defined(USE_NPU)
      *entry.target = get_tensor_from_blob(entry.host_tensor.sizes().vec(),
                                           entry.host_tensor.scalar_type(),
                                           ptr);
#else
      (void)device;
#endif
    }
  }
};

inline bool add_sampling_to_plan(const SamplingParameters& source,
                                 SamplingParameters& target,
                                 ForwardInputBufferPlan& plan) {
  return plan.add(source.selected_token_idxes, &target.selected_token_idxes) &&
         plan.add(source.frequency_penalties, &target.frequency_penalties) &&
         plan.add(source.presence_penalties, &target.presence_penalties) &&
         plan.add(source.repetition_penalties, &target.repetition_penalties) &&
         plan.add(source.temperatures, &target.temperatures) &&
         plan.add(source.top_p, &target.top_p) &&
         plan.add(source.top_k, &target.top_k) &&
         plan.add(source.logprob_token_ids, &target.logprob_token_ids) &&
         plan.add(source.unique_token_ids, &target.unique_token_ids) &&
         plan.add(source.unique_token_counts, &target.unique_token_counts) &&
         plan.add(source.unique_token_ids_lens,
                  &target.unique_token_ids_lens) &&
         plan.add(source.sample_idxes, &target.sample_idxes) &&
         plan.add(source.do_sample, &target.do_sample) &&
         plan.add(source.filter_mask, &target.filter_mask) &&
         plan.add(source.filter_bitmask, &target.filter_bitmask) &&
         plan.add(source.acc_logprob, &target.acc_logprob);
}

inline torch::Tensor normalize_positions_for_device(
    const torch::Tensor& positions) {
  if ((Platform::is_cuda() || Platform::is_ilu() || Platform::is_musa()) &&
      positions.defined() && positions.scalar_type() != torch::kInt64) {
    return positions.to(torch::kInt64);
  }
  return positions;
}

inline bool has_contiguous_input_buffer_exclusions(
    const ModelInputParams& params) {
  return params.multimodal.mm_data.valid() ||
         params.dit_forward_input.has_value() ||
         !params.multimodal.deep_stacks.empty();
}

inline void clear_contiguous_input_buffer_tensor_targets(
    ModelInputParams& params) {
  params.device_block_tables.clear();
  params.embedding.input_embedding = torch::Tensor();
  params.embedding.linear_state_indices = torch::Tensor();
  params.embedding.mtp_bootstrap_embeddings = torch::Tensor();
  params.block_copy.src_block_indices = torch::Tensor();
  params.block_copy.dst_block_indices = torch::Tensor();
  params.block_copy.cum_sum = torch::Tensor();
  params.graph.attn_mask = torch::Tensor();
  params.graph.tiling_data = torch::Tensor();
}

inline bool add_attention_to_plan(const AttentionInput& source,
                                  AttentionInput& target,
                                  ForwardInputBufferPlan& plan) {
  return plan.add(source.device.q_seq_lens, &target.device.q_seq_lens) &&
         plan.add(source.device.kv_seq_lens, &target.device.kv_seq_lens) &&
         plan.add(source.device.q_cu_seq_lens, &target.device.q_cu_seq_lens) &&
         plan.add(source.device.new_cache_slots,
                  &target.device.new_cache_slots) &&
         plan.add(source.device.block_tables, &target.device.block_tables) &&
         plan.add(source.device.paged_kv_indptr,
                  &target.device.paged_kv_indptr) &&
         plan.add(source.device.paged_kv_indices,
                  &target.device.paged_kv_indices) &&
         plan.add(source.device.paged_kv_last_page_len,
                  &target.device.paged_kv_last_page_len) &&
         plan.add(source.device.new_cache_slot_offsets,
                  &target.device.new_cache_slot_offsets) &&
         plan.add(source.device.kv_cache_start_offsets,
                  &target.device.kv_cache_start_offsets) &&
         plan.add(source.device.kv_cache_tokens_nums,
                  &target.device.kv_cache_tokens_nums) &&
         plan.add(source.device.history_compressed_kv,
                  &target.device.history_compressed_kv) &&
         plan.add(source.device.history_k_rope,
                  &target.device.history_k_rope) &&
         plan.add(source.device.ring_cur_seqlen,
                  &target.device.ring_cur_seqlen) &&
         plan.add(source.device.ring_cache_seqlen,
                  &target.device.ring_cache_seqlen);
}

inline bool shares_kv_device_block_table(const ModelInputParams& source) {
  const TypedBlockTables& src_tables = source.device_block_tables.empty()
                                           ? source.host_block_tables
                                           : source.device_block_tables;
  return !src_tables.contains(BlockType::SWA) &&
         src_tables.contains(BlockType::KV) &&
         source.attention.device.block_tables.defined() &&
         source.attention.device.block_tables.is_same(
             src_tables.at(BlockType::KV));
}

inline bool add_model_tensors_to_plan(const ModelInputParams& source,
                                      ModelInputParams& target,
                                      ForwardInputBufferPlan& plan,
                                      bool skip_shared_kv) {
  const TypedBlockTables& src_tables = source.device_block_tables.empty()
                                           ? source.host_block_tables
                                           : source.device_block_tables;
  target.device_block_tables.clear();
  target.device_block_tables.reserve(src_tables.size());
  for (const auto& entry : src_tables) {
    target.device_block_tables.set(entry.block_type, torch::Tensor());
  }
  for (const auto& entry : src_tables) {
    if (skip_shared_kv && entry.block_type == BlockType::KV) {
      continue;
    }
    torch::Tensor* dst =
        target.device_block_tables.find_mutable(entry.block_type);
    if (!plan.add(entry.table, dst)) {
      return false;
    }
  }
  return plan.add(source.embedding.input_embedding,
                  &target.embedding.input_embedding) &&
         plan.add(source.embedding.linear_state_indices,
                  &target.embedding.linear_state_indices) &&
         plan.add(source.embedding.mtp_bootstrap_embeddings,
                  &target.embedding.mtp_bootstrap_embeddings) &&
         plan.add(source.block_copy.src_block_indices,
                  &target.block_copy.src_block_indices) &&
         plan.add(source.block_copy.dst_block_indices,
                  &target.block_copy.dst_block_indices) &&
         plan.add(source.block_copy.cum_sum, &target.block_copy.cum_sum) &&
         plan.add(source.graph.attn_mask, &target.graph.attn_mask) &&
         plan.add(source.graph.tiling_data, &target.graph.tiling_data);
}

inline torch::Tensor gather_tensor_by_indices(
    const torch::Tensor& tensor,
    const std::vector<int64_t>& indices) {
  if (!tensor.defined()) {
    return tensor;
  }
  torch::Tensor cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
  cpu_tensor = cpu_tensor.contiguous();
  torch::Tensor gather_indices = torch::tensor(
      indices, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  if (cpu_tensor.dim() <= 1) {
    return cpu_tensor.index_select(0, gather_indices);
  }
  CHECK_EQ(cpu_tensor.dim(), 2) << "Expected 1-D or 2-D tensor for CP shard";
  return cpu_tensor.index_select(1, gather_indices);
}

inline torch::Tensor gather_tensor_by_indices_on_dim(
    const torch::Tensor& tensor,
    const std::vector<int64_t>& indices,
    int64_t dim) {
  if (!tensor.defined()) {
    return tensor;
  }
  torch::Tensor cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
  cpu_tensor = cpu_tensor.contiguous();
  torch::Tensor gather_indices = torch::tensor(
      indices, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  return cpu_tensor.index_select(dim, gather_indices);
}

inline torch::Tensor int_vector_to_cpu_tensor(
    const std::vector<int32_t>& values) {
  if (values.empty()) {
    return torch::Tensor();
  }
  return torch::tensor(values,
                       torch::TensorOptions()
                           .dtype(torch::kInt)
                           .device(torch::kCPU)
                           .pinned_memory(true));
}

template <typename T>
inline std::vector<T> tensor_to_vector(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) {
    return {};
  }
  torch::Tensor cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
  cpu_tensor = cpu_tensor.contiguous();
  if (cpu_tensor.scalar_type() != get_scalar_type<T>()) {
    cpu_tensor = cpu_tensor.to(get_scalar_type<T>());
  }
  const T* data_ptr = cpu_tensor.data_ptr<T>();
  const size_t size = static_cast<size_t>(cpu_tensor.numel());
  return std::vector<T>(data_ptr, data_ptr + size);
}

}  // namespace detail

class WorkerType {
 public:
  enum Value : int8_t {
    INVALID = 0,
    LLM,     // LLM
    VLM,     // VLM
    DIT,     // DIT
    ELM,     // Embedding LM
    EVLM,    // Embedding VLM
    REC,     // Rec
    MMEVLM,  // Encoder Embedding VLM
  };

  constexpr WorkerType(Value v) : value_(v) {}
  WorkerType(const std::string& str) {
    if (str == "LLM") {
      value_ = LLM;
    } else if (str == "VLM") {
      value_ = VLM;
    } else if (str == "DIT") {
      value_ = DIT;
    } else if (str == "ELM") {
      value_ = ELM;
    } else if (str == "EVLM") {
      value_ = EVLM;
    } else if (str == "REC") {
      value_ = REC;
    } else if (str == "MMEVLM") {
      value_ = MMEVLM;
    } else {
      value_ = INVALID;
    }
  }

  WorkerType() = delete;

  constexpr operator Value() const { return value_; }
  explicit operator bool() = delete;

  bool operator==(WorkerType rhs) const { return value_ == rhs.value_; }
  bool operator!=(WorkerType rhs) const { return value_ != rhs.value_; }
  bool operator==(Value rhs) const { return value_ == rhs; }
  bool operator!=(Value rhs) const { return value_ != rhs; }

  constexpr const char* to_string() const {
    if (this->value_ == LLM) {
      return "LLM";
    } else if (this->value_ == VLM) {
      return "VLM";
    } else if (this->value_ == DIT) {
      return "DIT";
    } else if (this->value_ == ELM) {
      return "ELM";
    } else if (this->value_ == EVLM) {
      return "EVLM";
    } else if (this->value_ == REC) {
      return "REC";
    } else if (this->value_ == MMEVLM) {
      return "MMEVLM";
    } else {
      return "INVALID";
    }
  }

 private:
  Value value_;
};

// Worker-local KV slot layout for NPU CP (not transported).
enum class KvSlotLayout : int8_t {
  LOGICAL_REAL = 0,  // Builder slots; input to prepare_cache_slots.
  NPU_CP_RECOVERED_PHYSICAL = 1,  // Already CP-expanded; skip re-prepare.
};

// Inputs for forward execution
struct ForwardInput {
  ForwardInput to(const torch::Device& device, torch::ScalarType dtype) const {
    if (device_tensors_ready) {
      return *this;
    }

    if (input_host_buffer_has_layout) {
      ForwardInput buffer_inputs;
      const bool materialize_device_buffer =
          ::xllm::ExecutionConfig::get_instance()
              .use_contiguous_input_buffer() &&
          detail::supports_contiguous_forward_input_buffer(device);
      if (detail::unpack_from_input_host_buffer(
              *this, device, dtype, buffer_inputs, materialize_device_buffer)) {
        if (buffer_inputs.device_tensors_ready) {
          return buffer_inputs;
        }
        return buffer_inputs.to(device, dtype);
      }
    }

    if (::xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer() &&
        detail::supports_contiguous_forward_input_buffer(device)) {
      ForwardInput contiguous_inputs;
      if (to_contiguous_input_buffer(device, contiguous_inputs)) {
        return contiguous_inputs;
      }
    }

    ForwardInput inputs;
    set_host_views(inputs);
    const torch::Tensor& source_token_ids =
        inputs.token_ids_host.defined() ? inputs.token_ids_host : token_ids;
    const torch::Tensor& source_positions =
        inputs.positions_host.defined() ? inputs.positions_host : positions;
    inputs.token_ids = safe_to(source_token_ids, device, true);
    inputs.positions = detail::normalize_positions_for_device(
        safe_to(source_positions, device, true));
    inputs.input_params = input_params.to(device);
    inputs.sampling_params = sampling_params.to(device, dtype);
    inputs.decoder_sampling_params = decoder_sampling_params.to(device, dtype);
    copy_metadata_to(inputs);
    inputs.input_host_buffer = input_host_buffer;
    inputs.device_input_buffer = device_input_buffer;
    inputs.input_host_buffer_has_layout = input_host_buffer_has_layout;
    inputs.device_tensors_ready = true;
    inputs.kv_slot_layout = kv_slot_layout;
    return inputs;
  }

  bool to_contiguous_input_buffer(const torch::Device& device,
                                  ForwardInput& inputs) const {
    copy_metadata_to(inputs);
    set_host_views(inputs);

    const ModelInputParams& source_params = input_params;
    if (missing_required_host_views(inputs) ||
        detail::has_contiguous_input_buffer_exclusions(source_params)) {
      return false;
    }

    inputs.input_params = source_params;
    detail::clear_contiguous_input_buffer_tensor_targets(inputs.input_params);

    inputs.sampling_params = sampling_params;
    inputs.decoder_sampling_params = decoder_sampling_params;

    torch::Tensor positions_for_device =
        detail::normalize_positions_for_device(inputs.positions_host);

    detail::ForwardInputBufferPlan plan;
    if (!plan.add(inputs.token_ids_host, &inputs.token_ids) ||
        !plan.add(positions_for_device, &inputs.positions)) {
      return false;
    }

    const bool share_kv_device_table =
        detail::shares_kv_device_block_table(source_params);
    if (!detail::add_attention_to_plan(
            source_params.attention, inputs.input_params.attention, plan) ||
        !detail::add_model_tensors_to_plan(
            source_params, inputs.input_params, plan, share_kv_device_table)) {
      return false;
    }

    if (!detail::add_sampling_to_plan(
            sampling_params, inputs.sampling_params, plan) ||
        !detail::add_sampling_to_plan(
            decoder_sampling_params, inputs.decoder_sampling_params, plan)) {
      return false;
    }

    const uint64_t total_bytes = plan.prepare_layout();
    if (total_bytes > 0) {
      inputs.input_host_buffer = plan.build_host_buffer(total_bytes);
      inputs.device_input_buffer =
          safe_to(inputs.input_host_buffer,
                  torch::TensorOptions().dtype(torch::kUInt8).device(device),
                  true);
      plan.bind_device_views(inputs.device_input_buffer, device);
    } else {
      // Empty DP shards have no arena to bind, but their defined tensors
      // must still be on the destination before device_tensors_ready is set.
      for (const auto& entry : plan.entries) {
        *entry.target = torch::empty(
            entry.host_tensor.sizes(),
            entry.host_tensor.options().device(device).pinned_memory(false));
      }
    }

    if (share_kv_device_table) {
      inputs.input_params.device_block_tables.set(
          BlockType::KV, inputs.input_params.attention.device.block_tables);
    }

    inputs.device_tensors_ready = true;
    inputs.input_host_buffer_has_layout = false;
    return true;
  }

  void copy_metadata_to(ForwardInput& inputs) const {
    inputs.transfer_kv_infos = transfer_kv_infos;
    inputs.skip_sampling_for_logits_only = skip_sampling_for_logits_only;
    inputs.return_selected_hidden = return_selected_hidden;
    inputs.kv_slot_layout = kv_slot_layout;
    inputs.metadata_ready_event = metadata_ready_event;
    inputs.retained_device_tensors = retained_device_tensors;
    inputs.sample_sequence_ids = sample_sequence_ids;
    inputs.sample_prior_output_rows = sample_prior_output_rows;
    inputs.json_object_states = json_object_states;
    inputs.json_object_state_snapshots = json_object_state_snapshots;
    // Restore failures ride the input until the output stage reports them;
    // a device conversion in between must not drop them, or the row only
    // halts (all-deny) without ever failing the request.
    inputs.json_object_errors = json_object_errors;
  }

  void set_host_views(ForwardInput& inputs) const {
    inputs.token_ids_host =
        token_ids_host.defined() ? token_ids_host : cpu_view(token_ids);
    inputs.positions_host =
        positions_host.defined() ? positions_host : cpu_view(positions);
  }

  bool missing_required_host_views(const ForwardInput& inputs) const {
    return (token_ids.defined() && !inputs.token_ids_host.defined()) ||
           (positions.defined() && !inputs.positions_host.defined());
  }

  const torch::Tensor& host_token_ids() const {
    return token_ids_host.defined() ? token_ids_host : token_ids;
  }

  const torch::Tensor& host_positions() const {
    return positions_host.defined() ? positions_host : positions;
  }

  static torch::Tensor cpu_view(const torch::Tensor& tensor) {
    if (tensor.defined() && tensor.device().is_cpu()) {
      return tensor;
    }
    return torch::Tensor();
  }

  void print() const {
    LOG(INFO) << "  token_ids: " << token_ids << std::endl;
    LOG(INFO) << "  positions: " << positions << std::endl;
    input_params.print();
    LOG(INFO) << " params.selected_token_idxes "
              << sampling_params.selected_token_idxes;
    LOG(INFO) << " params.sample_idxes " << sampling_params.sample_idxes;
    LOG(INFO) << " params.do_sample " << sampling_params.do_sample;
  }

  // flatten token ids
  torch::Tensor token_ids;
  // flatten positions
  torch::Tensor positions;
  torch::Tensor token_ids_host;
  torch::Tensor positions_host;
  ModelInputParams input_params;
  SamplingParameters sampling_params;
  SamplingParameters decoder_sampling_params;
  std::vector<std::string> sample_sequence_ids;
  std::vector<int32_t> sample_prior_output_rows;
  std::vector<ConstraintState> json_object_states;
  std::vector<JsonObjectGrammarSnapshot> json_object_state_snapshots;
  // Flattened [sequence][draft position] flags produced during MTP
  // validation. This is execution-local metadata and is not transported.
  std::vector<uint8_t> json_object_invalid_draft;
  // Errors detected while aligning prior overlap output with grammar rows.
  std::vector<JsonObjectOutputError> json_object_errors;

  // If true, skip sampler forward and only keep logits.
  bool skip_sampling_for_logits_only = false;
  // If true, populate ForwardOutput.selected_hidden with hidden states matching
  // the `logits` selection layout. Used by DSpark ConfidenceHead which needs
  // pre-lm_head hidden states of the draft tokens.
  bool return_selected_hidden = false;

  // kv info for disaggregated prefill/decode
  std::vector<TransferKVInfo> transfer_kv_infos;

  // A tensor used to store all device-side input data, with other input tensors
  // constructed based on the address and offset of this tensor.
  torch::Tensor input_host_buffer;
  torch::Tensor device_input_buffer;
  bool input_host_buffer_has_layout = false;

  // True when token_ids, positions, model input tensors and sampling tensors
  // already point to the device-side views for execution. Worker prepare can
  // then skip rebuilding/H2D in ForwardInput::to().
  bool device_tensors_ready = false;

  // new_cache_slots layout; flip after one-shot CP remap.
  KvSlotLayout kv_slot_layout = KvSlotLayout::LOGICAL_REAL;

  // Device-side readiness dependencies for inputs prepared on a different
  // stream. These are local runtime handles and are intentionally not included
  // in proto or shared-memory transport.
  StreamEventPtr metadata_ready_event;

  // Keep cross-stream metadata sources alive through no-sync execution. These
  // handles are local runtime state and are not serialized.
  std::vector<torch::Tensor> retained_device_tensors;
};

// output after forward execution
struct ForwardOutput {
  // Local runtime handle, not in proto/shm; metrics recording skips warmup.
  bool is_graph_warmup = false;
  // sample parameters for speculative decoding
  torch::Tensor do_sample;
  // whether to return logprobs
  bool logprobs = false;
  // max number of top logprobs in the batch
  int64_t max_top_logprobs = 0;
  SampleOutput sample_output;
  // Local DFlash2 prefill metadata consumed before RPC or SHM serialization.
  torch::Tensor aux_hidden_restore_index;
  std::vector<std::optional<EncoderResult>> encoder_results;
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  // Requests whose PUSH transfer ended without proof that the destination
  // buffers stopped being written. Always a subset of failed_request_ids; the
  // scheduler leases their Decode blocks when it releases the reservation.
  std::vector<std::string> unsafe_request_ids;
  // Keep no-sync inputs alive through every device use. Before releasing the
  // final references on a stream not ordered after their consumers, wait for
  // ready_event to complete on the host. Destroying ready_event is not a wait.
  // Composite workers append child outputs' retained inputs here. Local runtime
  // handles; not in proto/shm.
  std::vector<std::shared_ptr<ForwardInput>> retained_inputs;
  // Device-side readiness dependency for no-sync outputs. This local runtime
  // handle is intentionally not included in proto or shared-memory transport.
  StreamEventPtr ready_event;
  bool requires_host_retirement = false;
  // Local marker consumed after verified tokens are available on the host.
  bool is_speculative_verify = false;
  std::vector<char> speculative_constrained_mask;
  // Sampling publishes processed logits, possibly with a promoted dtype.
  // Logits-only execution returns raw model logits instead.
  torch::Tensor logits;
  torch::Tensor draft_token_ids;
  torch::Tensor draft_logits;
  torch::Tensor draft_confidence_probs;
  torch::Tensor embedding;
  // Selected hidden states matching `logits` layout: [num_selected,
  // hidden_dim]. Populated when a speculative worker asks for the pre-lm_head
  // hidden (e.g. DSpark's ConfidenceHead needs the draft-step hidden). Only
  // computed when `input.return_selected_hidden` is true.
  torch::Tensor selected_hidden;
  // Backend-neutral state for the next MTP draft step.
  MtpTopkStatePtr mtp_topk_state;

  // for eplb, collect the tokens load of experts on each worker.
  torch::Tensor expert_load_data;
  // EPLB prepare-attempt token completed by this worker.
  int64_t prepared_token = -1;

  BeamSearchOutput beam_search_output;

  // dit output data
  DiTForwardOutput dit_forward_output;
};

inline ForwardOutput make_failed_output(
    std::vector<std::string> failed_request_ids,
    std::vector<std::string> unsafe_request_ids) {
  ForwardOutput output;
  output.failed_request_ids = std::move(failed_request_ids);
  output.unsafe_request_ids = std::move(unsafe_request_ids);
  return output;
}

inline std::optional<ForwardOutput> make_non_driver_forward_output(
    ForwardOutput output,
    std::vector<std::string> failed_request_ids,
    std::vector<std::string> unsafe_request_ids,
    bool eplb_enabled) {
  output.failed_request_ids = std::move(failed_request_ids);
  output.unsafe_request_ids = std::move(unsafe_request_ids);
  if (eplb_enabled || !output.failed_request_ids.empty() ||
      !output.unsafe_request_ids.empty()) {
    return output;
  }
  return std::nullopt;
}

inline void copy_retained_inputs(ForwardOutput& destination,
                                 const ForwardOutput& source) {
  destination.retained_inputs.insert(destination.retained_inputs.end(),
                                     source.retained_inputs.begin(),
                                     source.retained_inputs.end());
}

inline void transfer_retained_inputs(ForwardOutput& destination,
                                     ForwardOutput& source) {
  CHECK_NE(&destination, &source)
      << "transfer_retained_inputs cannot alias source and destination";
  destination.retained_inputs.insert(
      destination.retained_inputs.end(),
      std::make_move_iterator(source.retained_inputs.begin()),
      std::make_move_iterator(source.retained_inputs.end()));
  source.retained_inputs.clear();
}

inline std::vector<std::shared_ptr<ForwardInput>> take_retained_inputs(
    ForwardOutput& source) {
  return std::exchange(source.retained_inputs, {});
}

struct RawSampleOutput {
  std::vector<RawToken> tokens;  // num tokens
  // multimodal embedding output for this sequence
  std::vector<torch::Tensor> mm_embeddings;
  std::optional<EncoderResult> encoder_result;
  // Presence is distinct from a legitimate {0, 0} verify round.
  std::optional<SpeculativeTokenStats> speculative_token_stats;
};

struct RawForwardOutput {
  std::vector<RawSampleOutput> outputs;  // num seqs
  // CTC outputs indexed by batch position, independent of sampled rows.
  std::vector<MMDict> mm_dict_vec;
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  std::vector<std::string> unsafe_request_ids;
  std::vector<int64_t> expert_load_data;
  int64_t prepared_token = -1;
  // beam search kernel output
  std::vector<int32_t> src_seq_idxes;
  std::vector<int32_t> out_tokens;
  std::vector<float> out_logprobs;

  // dit output data
  DiTForwardOutput dit_forward_output;
};

}  // namespace xllm
