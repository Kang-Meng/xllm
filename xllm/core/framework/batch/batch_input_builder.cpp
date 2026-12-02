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

#include "batch_input_builder.h"

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/framework/block/block.h"
#include "core/framework/config/beam_search_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/output_rows.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/request/sequence.h"
#include "framework/sampling/sampling_params.h"
#include "models/vlm/mposition/mposition.h"
#include "platform/platform.h"
#include "runtime/params_utils.h"
#include "util/blocking_counter.h"
#include "util/tensor_helper.h"
#include "util/threadpool.h"
#include "util/utils.h"

namespace xllm {
namespace {

// Minimum estimated total query tokens in a batch before process_sequences
// takes the multithreaded path. Below this, the fixed thread-dispatch plus
// O(total-tokens) serial-merge overhead outweighs the parallel savings, so the
// single-threaded path is faster (measured: decode batches of thousands of
// 1-token sequences and small prefill batches all regress under threading;
// only large prefill workloads above this range benefit). Chosen conservatively
// so decode always stays single-threaded while large prefill still fans out.
constexpr size_t kMultithreadTokenThreshold = 65536;

uint32_t get_sample_source_position(const SampleSlot& sample_slot) {
  if (sample_slot.token_position == 0) {
    return 0;
  }
  return static_cast<uint32_t>(sample_slot.token_position - 1);
}

std::vector<int32_t> build_q_cu_seq_lens_vec(
    const std::vector<int32_t>& q_seq_lens) {
  std::vector<int32_t> q_cu_seq_lens;
  if (q_seq_lens.empty()) {
    return q_cu_seq_lens;
  }
#if defined(USE_NPU)
  q_cu_seq_lens.reserve(q_seq_lens.size());
  int32_t cum_seq_len = 0;
  for (int32_t q_len : q_seq_lens) {
    cum_seq_len += q_len;
    q_cu_seq_lens.emplace_back(cum_seq_len);
  }
#else
  CHECK(q_seq_lens.front() == 0)
      << "q_seq_lens must be cumulative with leading zero";
  q_cu_seq_lens.assign(q_seq_lens.begin() + 1, q_seq_lens.end());
#endif
  return q_cu_seq_lens;
}

struct BlockCopyKernelInputData {
  std::vector<int32_t> src_indices;
  std::vector<int32_t> dst_indices;
  std::vector<int32_t> cum_sum;
  bool has_overlap = false;
};

BlockCopyKernelInputData build_block_copy_kernel_input_data(
    const std::vector<BlockTransferInfo>& swap_blocks,
    bool detect_overlap) {
  BlockCopyKernelInputData input_data;
  if (swap_blocks.empty()) {
    return input_data;
  }

  int32_t current_src = swap_blocks[0].src_block_id;
  input_data.src_indices.reserve(swap_blocks.size());
  input_data.dst_indices.reserve(swap_blocks.size());
  input_data.cum_sum.reserve(swap_blocks.size());

  std::unordered_set<int32_t> src_set;
  std::unordered_map<int32_t, int32_t> dst_to_src;
  if (detect_overlap) {
    for (const auto& block : swap_blocks) {
      src_set.insert(block.src_block_id);
    }
  }

  input_data.src_indices.push_back(swap_blocks[0].src_block_id);
  input_data.dst_indices.push_back(swap_blocks[0].dst_block_id);
  if (detect_overlap) {
    dst_to_src.emplace(swap_blocks[0].dst_block_id,
                       swap_blocks[0].src_block_id);
    if (src_set.count(swap_blocks[0].dst_block_id) > 0 &&
        swap_blocks[0].dst_block_id != swap_blocks[0].src_block_id) {
      input_data.has_overlap = true;
    }
  }

  for (size_t i = 1; i < swap_blocks.size(); ++i) {
    input_data.dst_indices.push_back(swap_blocks[i].dst_block_id);
    if (detect_overlap) {
      auto [it, inserted] = dst_to_src.emplace(swap_blocks[i].dst_block_id,
                                               swap_blocks[i].src_block_id);
      if (!inserted && it->second != swap_blocks[i].src_block_id) {
        input_data.has_overlap = true;
      }
      if (src_set.count(swap_blocks[i].dst_block_id) > 0 &&
          swap_blocks[i].dst_block_id != swap_blocks[i].src_block_id) {
        input_data.has_overlap = true;
      }
    }
    if (swap_blocks[i].src_block_id != current_src) {
      input_data.src_indices.push_back(swap_blocks[i].src_block_id);
      input_data.cum_sum.push_back(static_cast<int32_t>(i));
      current_src = swap_blocks[i].src_block_id;
    }
  }
  input_data.cum_sum.emplace_back(static_cast<int32_t>(swap_blocks.size()));
  return input_data;
}

torch::Tensor build_pinned_int_tensor(const std::vector<int32_t>& values) {
  return torch::tensor(values,
                       torch::TensorOptions()
                           .dtype(torch::kInt)
                           .device(torch::kCPU)
                           .pinned_memory(true));
}

}  // namespace

BatchInputBuilder::BatchInputBuilder(
    const std::vector<Sequence*>& sequences,
    const std::vector<uint32_t>& allowed_max_tokens,
    const std::vector<torch::Tensor>& input_embeddings_vec,
    const std::vector<MMData>& mm_data_vec,
    std::vector<BlockTransferInfo>* swap_block_transfer_infos,
    const uint64_t batch_id,
    const ModelArgs* args,
    BatchForwardType batch_forward_type,
    int32_t cp_size,
    ThreadPool* thread_pool,
    bool commit_sequence_state,
    std::string_view speculative_algorithm)
    : commit_sequence_state_(commit_sequence_state),
      block_table_padding_(
          SpeculativeConfig::is_dflash2_algorithm(speculative_algorithm) ? -1
                                                                         : 0),
      sequences_(sequences),
      allowed_max_tokens_(allowed_max_tokens),
      input_embeddings_vec_(input_embeddings_vec),
      mm_data_vec_(mm_data_vec),
      args_(args),
      enable_xgrammar_output_(ServiceConfig::get_instance().use_xgrammar()),
      enable_json_object_output_(
          !enable_xgrammar_output_ &&
          ServiceConfig::get_instance().enable_json_object_output()),
      thread_pool_(thread_pool),
      num_sequences_(sequences.size()),
      swap_block_transfer_infos_(swap_block_transfer_infos),
      batch_id_(batch_id),
      cp_size_(1) {
  // Reserve space for better performance
  const size_t reserve_size = 1024;
  if (!commit_sequence_state_) {
    state_.sequence_updates.reserve(sequences.size() * 4);
  }
  state_.flatten_tokens_vec.reserve(reserve_size);
  state_.flatten_positions_vec.reserve(reserve_size);
  state_.mrope_positions_vec.reserve(sequences.size());
  state_.block_tables_vec.reserve(sequences.size());
  state_.acc_logprob_vec.reserve(sequences.size());
  state_.num_scheduled_tokens.reserve(sequences.size());
  state_.num_computed_tokens.reserve(sequences.size());
  state_.is_prefilling.reserve(sequences.size());
  state_.scheduled_mm_data_vec.reserve(sequences.size());
  state_.mtp_shifted_token_ids.reserve(reserve_size);
  const EPLBConfig& eplb_config = EPLBConfig::get_instance();
  build_eplb_decode_token_mask_ = eplb_config.enable_eplb();
  if (build_eplb_decode_token_mask_) {
    state_.eplb_decode_token_mask.reserve(reserve_size);
  }
  is_graph_warmup_ =
      !sequences_.empty() &&
      std::all_of(sequences_.begin(), sequences_.end(), [](Sequence* sequence) {
        return sequence != nullptr && sequence->is_graph_warmup();
      });
  state_.mtp_bootstrap_embeddings.reserve(sequences.size());
  state_.mtp_bootstrap_row_idxes.reserve(sequences.size());
  if (args_ != nullptr) {
    use_mrope_ = (args_->rope_scaling_rope_type() == "mrope");
    if (util::is_deepseek_v41_model_type(args_->model_type()) &&
        !args_->engram_layer_ids().empty()) {
      const size_t depth =
          static_cast<size_t>(std::max(args_->engram_max_ngram_size() - 1, 0));
      state_.engram_lookback_token_ids.reserve(sequences.size() * depth);
    }
  }
  write_block_ids_.clear();
  state_.batch_forward_type = batch_forward_type;
}

ForwardInput PreparedForwardInput::commit() && {
  CHECK(!committed_) << "Prepared input may only be committed once";
  committed_ = true;
  auto& mm_data = input_.input_params.multimodal.mm_data;
  if (mm_data.valid()) {
    mm_data.batch(mm_data.mm_data_vec());
  }
  for (auto& update : sequence_updates_) {
    update();
  }
  sequence_updates_.clear();
  return std::move(input_);
}

void BatchInputBuilder::apply_or_defer(BuilderState& state,
                                       std::function<void()> update) {
  if (commit_sequence_state_) {
    update();
  } else {
    state.sequence_updates.emplace_back(std::move(update));
  }
}

PreparedForwardInput BatchInputBuilder::build_prepared_forward_input() {
  CHECK(!commit_sequence_state_);
  PreparedForwardInput prepared;
  prepared.input_ = build_forward_input(/*num_decoding_tokens=*/0,
                                        /*min_decoding_batch_size=*/0);
  prepared.sequence_updates_ = std::move(state_.sequence_updates);
  return prepared;
}

TransferKVInfo BatchInputBuilder::build_step_transfer_info(
    const TransferKVInfo& full_info,
    Sequence* sequence,
    uint32_t seq_len,
    uint32_t kv_split_size,
    bool commit_sequence_state,
    std::vector<std::function<void()>>* sequence_updates) {
  CHECK(sequence != nullptr);

  TransferKVInfo info;
  info.request_id = full_info.request_id;
  info.rank_local_mapping = full_info.rank_local_mapping;
  info.dp_rank = full_info.dp_rank;
  info.remote_instance_info = full_info.remote_instance_info;

  const bool grouped =
      std::any_of(full_info.mappings.begin(),
                  full_info.mappings.end(),
                  [](const KVTransferMapping& mapping) {
                    return mapping.group_id == cache_group_id(BlockType::SWA);
                  });
  for (const KVTransferMapping& full_mapping : full_info.mappings) {
    const std::optional<BlockType> block_type =
        block_type_from_cache_group_id(full_mapping.group_id);
    if (!block_type.has_value()) {
      LOG(ERROR) << "Unknown KV cache transfer group: "
                 << full_mapping.group_id;
      continue;
    }

    KVTransferMapping step_mapping;
    step_mapping.group_id = full_mapping.group_id;
    step_mapping.remote_shared_num = full_mapping.remote_shared_num;
    if (block_type.value() == BlockType::LINEAR ||
        block_type.value() == BlockType::EMBEDDING) {
      const int32_t local_id = block_type.value() == BlockType::LINEAR
                                   ? sequence->get_linear_state_slot_id()
                                   : sequence->get_embedding_block_id();
      if (local_id < 0 || full_mapping.remote_ids.empty()) {
        info.mappings.emplace_back(std::move(step_mapping));
        continue;
      }
      CHECK_EQ(full_mapping.remote_ids.size(), static_cast<size_t>(1))
          << "Sequence-scoped KV mapping must contain exactly one remote id, "
          << "group_id=" << full_mapping.group_id;
      step_mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
      step_mapping.remote_ids = full_mapping.remote_ids;
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const Slice<Block> blocks = sequence->kv_state().blocks(block_type.value());
    if (blocks.empty() || full_mapping.remote_ids.empty()) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }
    uint32_t block_size = 0;
    std::vector<int32_t> local_ids;
    local_ids.reserve(blocks.size());
    for (const Block& block : blocks) {
      local_ids.emplace_back(block.id());
      if (block.is_valid()) {
        block_size = block.size();
      }
    }
    if (block_size == 0) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const bool is_kv = block_type.value() == BlockType::KV;
    const size_t next_transfer_idx =
        is_kv ? sequence->kv_state().next_transfer_block_idx()
              : sequence->kv_state().next_group_transfer_block_idx(
                    block_type.value());
    const size_t win_end =
        static_cast<size_t>(util::ceil_div(seq_len, block_size));
    const size_t map_end = std::min(win_end, local_ids.size());
    const size_t remote_stride = transfer_remote_stride(
        block_type.value(), full_info.rank_local_mapping, kv_split_size);
    const size_t remote_shared_num =
        static_cast<size_t>(full_mapping.remote_shared_num);
    // The D-side shared prefix counts DESTINATION blocks while the transfer
    // cursor counts source logical blocks, and one source block spans
    // `remote_stride` destination blocks. The dispatch path advances the
    // cursor by floor(prefix / stride) -- it can only move in whole source
    // blocks -- so the invariant is stated in those units: a prefix that ends
    // inside one source block leaves that block unadvanced on purpose, because
    // it still has stripes the destination does not hold.
    const size_t shared_source_blocks = source_blocks_in_remote_shared(
        full_mapping.remote_shared_num, remote_stride);
    CHECK_GE(next_transfer_idx, shared_source_blocks)
        << "P transfer cursor lags the D-side shared prefix, request_id="
        << full_info.request_id << ", group_id=" << full_mapping.group_id
        << ", next_transfer_idx=" << next_transfer_idx
        << ", shared_source_blocks=" << shared_source_blocks
        << ", remote_stride=" << remote_stride
        << ", remote_shared_num=" << remote_shared_num;

    // Flat KV omits shared IDs; grouped responses keep their full tables.
    const size_t remote_origin = is_kv && !grouped ? remote_shared_num : 0;
    // Each source block spans remote_stride destination entries. Subtract
    // the shared prefix in destination units to locate its slice.
    const size_t remote_span = map_end * remote_stride;
    const size_t remote_end =
        remote_span > remote_origin ? remote_span - remote_origin : 0;
    // The last source block of a prompt can be partially filled, so the
    // destination may legitimately hold up to remote_stride - 1 fewer blocks
    // than this arithmetic span; anything past that slack means the response
    // cannot cover what this step wants to push, which is a bookkeeping
    // mismatch rather than a partial tail.
    CHECK_GE(full_mapping.remote_ids.size() + remote_stride - 1, remote_end)
        << "KV remote id coverage shortage, request_id=" << full_info.request_id
        << ", group_id=" << full_mapping.group_id
        << ", remote_size=" << full_mapping.remote_ids.size()
        << ", remote_end=" << remote_end << ", remote_stride=" << remote_stride
        << ", remote_shared_num=" << remote_shared_num;

    const size_t stable_end = static_cast<size_t>(seq_len / block_size);
    const size_t advanced_transfer_idx =
        std::max(next_transfer_idx, std::min(stable_end, map_end));
    auto update = [sequence, is_kv, block_type, advanced_transfer_idx] {
      if (is_kv) {
        sequence->kv_state().advance_transfer_block_idx(advanced_transfer_idx);
      } else {
        sequence->kv_state().advance_group_transfer_block_idx(
            block_type.value(), advanced_transfer_idx);
      }
    };
    if (commit_sequence_state) {
      update();
    } else if (sequence_updates != nullptr) {
      sequence_updates->emplace_back(std::move(update));
    }
    // `remote_shared_num` counts destination blocks, so "the destination
    // already holds everything this step would push" is a destination-block
    // test. Comparing it against map_end (source blocks) would claim a full hit
    // as soon as the prefix reached a quarter of the prompt and silently drop
    // the remaining stripes.
    if (next_transfer_idx >= map_end || remote_span <= remote_shared_num) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const size_t block_count = map_end - next_transfer_idx;
    step_mapping.local_ids.reserve(block_count);
    step_mapping.remote_ids.reserve(block_count * remote_stride);
    std::vector<size_t> remote_idxs;
    remote_idxs.reserve(block_count * remote_stride);
    for (size_t local_idx = next_transfer_idx; local_idx < map_end;
         ++local_idx) {
      if (local_ids[local_idx] < 0) {
        continue;
      }
      const size_t remote_ids_begin = step_mapping.remote_ids.size();
      const size_t remote_idxs_begin = remote_idxs.size();
      bool has_remote_sentinel = false;
      for (size_t offset = 0; offset < remote_stride; ++offset) {
        // `remote_block` is the destination block this stripe writes, in the
        // D side's own numbering: source block `local_idx` covers
        // [local_idx * remote_stride, (local_idx + 1) * remote_stride).
        // Subtracting the shared prefix before the stride multiplication
        // would shift every following block by (stride - 1) entries whenever
        // the prefix is non-zero, so subtract in destination-block units and
        // skip the stripes D already holds.
        const size_t remote_block = local_idx * remote_stride + offset;
        if (remote_block < remote_shared_num) {
          continue;
        }
        const size_t remote_idx = remote_block - remote_origin;
        if (remote_idx >= full_mapping.remote_ids.size()) {
          CHECK_GT(remote_stride, static_cast<size_t>(1));
          break;
        }
        if (full_mapping.remote_ids[remote_idx] ==
            std::numeric_limits<uint64_t>::max()) {
          has_remote_sentinel = true;
          break;
        }
        step_mapping.remote_ids.emplace_back(
            full_mapping.remote_ids[remote_idx]);
        remote_idxs.emplace_back(remote_idx);
      }
      if (has_remote_sentinel) {
        step_mapping.remote_ids.resize(remote_ids_begin);
        remote_idxs.resize(remote_idxs_begin);
        continue;
      }
      if (step_mapping.remote_ids.size() == remote_ids_begin) {
        // Every stripe of this block is inside the destination's shared
        // prefix, so there is nothing to write and no destination block to
        // pair with: keeping the local id would leave the two sides unequal.
        continue;
      }
      if (step_mapping.local_ids.empty()) {
        // Record which block the first emitted id stands for. The stride
        // expansion makes positions meaningless on their own: the destination
        // stripe that belongs to a position depends on the block index, which
        // only this side knows because the cursor and the dropped shared
        // prefix both shift it.
        step_mapping.local_block_start = static_cast<uint64_t>(local_idx);
      }
      step_mapping.local_ids.emplace_back(
          static_cast<uint64_t>(local_ids[local_idx]));
    }
    if (step_mapping.local_ids.empty()) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }
    if (is_kv && !grouped) {
    }
    info.mappings.emplace_back(std::move(step_mapping));
  }
  return info;
}

ForwardInput BatchInputBuilder::build_forward_input(
    uint32_t num_decoding_tokens,
    uint32_t min_decoding_batch_size) {
  process_sequences();
  padding_decode_batch_size(num_decoding_tokens, min_decoding_batch_size);

  return state_to_forward_input();
}

void BatchInputBuilder::process_sequences() {
  // Multithreading only helps when the parallelized per-sequence work is large
  // enough to amortize the fixed thread-dispatch cost plus the serial merge of
  // per-thread states (which is O(total tokens)). Decode batches carry ~1 query
  // token per sequence, so even thousands of sequences stay far below that
  // break-even and run faster single-threaded. Gate on the estimated total
  // query-token workload, not just the sequence count. The estimate mirrors the
  // q_seq_len computed in process_single_sequence and uses only O(1) accessors.
  bool use_multithread = thread_pool_ && num_sequences_ >= thread_pool_->size();
  if (use_multithread) {
    size_t total_query_tokens = 0;
    for (int32_t i = 0; i < num_sequences_; ++i) {
      const Sequence* sequence = sequences_[i];
      const size_t need_compute = sequence->num_need_compute_tokens();
      total_query_tokens +=
          std::min(need_compute, static_cast<size_t>(allowed_max_tokens_[i]));
    }
    use_multithread = total_query_tokens >= kMultithreadTokenThreshold;
  }

  if (use_multithread) {
    process_sequences_multithreaded();
  } else {
    for (int32_t i = 0; i < num_sequences_; ++i) {
      process_single_sequence(i);
    }
  }
}

void BatchInputBuilder::process_sequences_multithreaded() {
  const size_t threads_num = thread_pool_->size();
  const size_t sequences_per_thread =
      (num_sequences_ + threads_num - 1) / threads_num;

  BlockingCounter counter(threads_num);

  // safe state for each thread
  std::vector<BuilderState> thread_builder_states;
  std::vector<std::unordered_set<int32_t>> thread_write_block_ids;
  thread_builder_states.resize(threads_num);
  thread_write_block_ids.resize(threads_num);

  for (auto& thread_state : thread_builder_states) {
    thread_state.batch_forward_type = state_.batch_forward_type;
    if (!commit_sequence_state_) {
      thread_state.sequence_updates.reserve(sequences_per_thread * 4);
    }
    // Reserve per-thread scratch so parallel processing does not repeatedly
    // reallocate (which serializes on the allocator and erodes the speedup).
    thread_state.block_tables_vec.reserve(sequences_per_thread);
    thread_state.new_token_slot_ids.reserve(sequences_per_thread);
    thread_state.num_scheduled_tokens.reserve(sequences_per_thread);
    thread_state.num_computed_tokens.reserve(sequences_per_thread);
    thread_state.is_prefilling.reserve(sequences_per_thread);
    thread_state.sequence_attach_ids.reserve(sequences_per_thread);
    thread_state.kv_cache_tokens_nums.reserve(sequences_per_thread);
    if constexpr (Platform::is_npu() || Platform::is_musa()) {
      thread_state.seq_lens.reserve(sequences_per_thread);
      thread_state.q_seq_lens.reserve(sequences_per_thread);
    }
    thread_state.embedding_ids.reserve(sequences_per_thread);
    thread_state.linear_state_ids.reserve(sequences_per_thread);
    thread_state.linear_state_read_ids.reserve(sequences_per_thread);
    thread_state.request_ids.reserve(sequences_per_thread);
    thread_state.extra_token_ids.reserve(sequences_per_thread);
    size_t max_engram_history_per_sequence = 0;
    if (args_ && !args_->engram_layer_ids().empty()) {
      const size_t depth =
          static_cast<size_t>(std::max(args_->engram_max_ngram_size() - 1, 0));
      max_engram_history_per_sequence = 2 * depth;
      if (util::is_deepseek_v41_model_type(args_->model_type())) {
        thread_state.engram_lookback_token_ids.reserve(sequences_per_thread *
                                                       depth);
      }
    }
    thread_state.engram_history.reserve(sequences_per_thread *
                                        max_engram_history_per_sequence);
    thread_state.scheduled_mm_data_vec.reserve(sequences_per_thread);
  }

  // parallel processing function
  auto process_sequences_range =
      [&](size_t thread_start_idx,
          size_t thread_end_idx,
          BuilderState& state,
          std::unordered_set<int32_t>& write_block_ids) {
        for (size_t i = thread_start_idx;
             i < thread_end_idx && i < static_cast<size_t>(num_sequences_);
             ++i) {
          process_single_sequence(i, &state, &write_block_ids);
        }
      };

  // Start parallel tasks
  for (size_t thread_idx = 0; thread_idx < threads_num; ++thread_idx) {
    size_t thread_start_idx = thread_idx * sequences_per_thread;
    size_t thread_end_idx = std::min(thread_start_idx + sequences_per_thread,
                                     static_cast<size_t>(num_sequences_));

    thread_pool_->schedule([process_sequences_range,
                            thread_start_idx,
                            thread_end_idx,
                            &thread_builder_states,
                            &thread_write_block_ids,
                            thread_idx,
                            &counter]() mutable {
      process_sequences_range(thread_start_idx,
                              thread_end_idx,
                              thread_builder_states[thread_idx],
                              thread_write_block_ids[thread_idx]);
      counter.decrement_count();
    });
  }

  // Wait for all tasks to complete
  counter.wait();

  // Pre-reserve the destination vectors to their exact final sizes so the
  // serial merge does a single allocation per field instead of growing
  // geometrically across thread states. The merge is O(total work) and runs
  // single-threaded, so realloc churn here directly caps the achievable
  // multithreaded speedup.
  size_t total_tokens = 0;
  size_t total_seqs = 0;
  size_t total_slots = 0;
  size_t total_paged_indices = 0;
  size_t total_engram_history = 0;
  size_t total_engram_lookback = 0;
  size_t total_multimodal_slots = 0;
  for (const auto& state : thread_builder_states) {
    total_tokens += state.flatten_tokens_vec.size();
    total_seqs += state.block_tables_vec.size();
    total_slots += state.new_token_slot_ids.size();
    total_paged_indices += state.paged_kv_indices.size();
    total_engram_history += state.engram_history.size();
    total_engram_lookback += state.engram_lookback_token_ids.size();
    total_multimodal_slots += state.scheduled_mm_data_vec.size();
  }
  state_.flatten_tokens_vec.reserve(total_tokens);
  if (!use_mrope_) {
    state_.flatten_positions_vec.reserve(total_tokens);
  } else {
    state_.mrope_positions_vec.reserve(total_seqs);
  }
  state_.block_tables_vec.reserve(total_seqs);
  state_.new_token_slot_ids.reserve(total_slots);
  state_.num_scheduled_tokens.reserve(total_seqs);
  state_.num_computed_tokens.reserve(total_seqs);
  state_.is_prefilling.reserve(total_seqs);
  state_.kv_cache_tokens_nums.reserve(total_seqs);
  if constexpr (Platform::is_npu() || Platform::is_musa()) {
    state_.seq_lens.reserve(total_seqs);
    state_.q_seq_lens.reserve(total_seqs);
  }
  state_.embedding_ids.reserve(total_seqs);
  state_.linear_state_ids.reserve(total_seqs);
  state_.linear_state_read_ids.reserve(total_seqs);
  state_.request_ids.reserve(total_seqs);
  state_.sequence_attach_ids.reserve(total_seqs);
  state_.extra_token_ids.reserve(total_seqs);
  state_.engram_history.reserve(total_engram_history);
  state_.engram_lookback_token_ids.reserve(total_engram_lookback);
  state_.scheduled_mm_data_vec.reserve(total_multimodal_slots);
  state_.paged_kv_indices.reserve(total_paged_indices);
  state_.paged_kv_indptr.reserve(total_seqs + 1);
  state_.paged_kv_last_page_len.reserve(total_seqs);

  size_t total_updates = 0;
  for (const auto& state : thread_builder_states) {
    total_updates += state.sequence_updates.size();
  }
  state_.sequence_updates.reserve(total_updates);
  // Merge results from all threads
  for (auto& state : thread_builder_states) {
    for (auto& update : state.sequence_updates) {
      state_.sequence_updates.emplace_back(std::move(update));
    }
    state_.flatten_tokens_vec.insert(state_.flatten_tokens_vec.end(),
                                     state.flatten_tokens_vec.begin(),
                                     state.flatten_tokens_vec.end());
    if (!use_mrope_) {
      state_.flatten_positions_vec.insert(state_.flatten_positions_vec.end(),
                                          state.flatten_positions_vec.begin(),
                                          state.flatten_positions_vec.end());
    } else {
      state_.mrope_positions_vec.insert(state_.mrope_positions_vec.end(),
                                        state.mrope_positions_vec.begin(),
                                        state.mrope_positions_vec.end());
    }
    state_.block_tables_vec.insert(state_.block_tables_vec.end(),
                                   state.block_tables_vec.begin(),
                                   state.block_tables_vec.end());
    state_.acc_logprob_vec.insert(state_.acc_logprob_vec.end(),
                                  state.acc_logprob_vec.begin(),
                                  state.acc_logprob_vec.end());
    // selected_token_idxes and sample_idxes need offset
    int32_t selected_token_idxes_offset =
        static_cast<int32_t>(state_.flatten_tokens_vec.size()) -
        static_cast<int32_t>(state.flatten_tokens_vec.size());
    for (const auto& idx : state.selected_token_idxes) {
      state_.selected_token_idxes.emplace_back(idx +
                                               selected_token_idxes_offset);
    }
    state_.sampling_params.insert(state_.sampling_params.end(),
                                  state.sampling_params.begin(),
                                  state.sampling_params.end());
    if (enable_json_object_output_ || enable_xgrammar_output_) {
      state_.json_object_states.insert(state_.json_object_states.end(),
                                       state.json_object_states.begin(),
                                       state.json_object_states.end());
      state_.sample_sequence_ids.insert(state_.sample_sequence_ids.end(),
                                        state.sample_sequence_ids.begin(),
                                        state.sample_sequence_ids.end());
      state_.sample_prior_output_rows.insert(
          state_.sample_prior_output_rows.end(),
          state.sample_prior_output_rows.begin(),
          state.sample_prior_output_rows.end());
    }
    int32_t sample_idxes_offset =
        static_cast<int32_t>(state_.sample_idxes.size());
    for (const auto& idx : state.sample_idxes) {
      state_.sample_idxes.emplace_back(idx + sample_idxes_offset);
    }
    state_.unique_token_ids_vec.insert(state_.unique_token_ids_vec.end(),
                                       state.unique_token_ids_vec.begin(),
                                       state.unique_token_ids_vec.end());
    state_.unique_token_counts_vec.insert(state_.unique_token_counts_vec.end(),
                                          state.unique_token_counts_vec.begin(),
                                          state.unique_token_counts_vec.end());
    state_.unique_token_lens_vec.insert(state_.unique_token_lens_vec.end(),
                                        state.unique_token_lens_vec.begin(),
                                        state.unique_token_lens_vec.end());
    state_.max_seq_len = std::max(state_.max_seq_len, state.max_seq_len);
    state_.q_max_seq_len = std::max(state_.q_max_seq_len, state.q_max_seq_len);
    state_.num_scheduled_tokens.insert(state_.num_scheduled_tokens.end(),
                                       state.num_scheduled_tokens.begin(),
                                       state.num_scheduled_tokens.end());
    state_.sequence_instance_ids.insert(state_.sequence_instance_ids.end(),
                                        state.sequence_instance_ids.begin(),
                                        state.sequence_instance_ids.end());
    state_.num_computed_tokens.insert(state_.num_computed_tokens.end(),
                                      state.num_computed_tokens.begin(),
                                      state.num_computed_tokens.end());
    state_.engram_lookback_token_ids.insert(
        state_.engram_lookback_token_ids.end(),
        state.engram_lookback_token_ids.begin(),
        state.engram_lookback_token_ids.end());
    state_.is_prefilling.insert(state_.is_prefilling.end(),
                                state.is_prefilling.begin(),
                                state.is_prefilling.end());
    if constexpr (Platform::is_npu()) {
      state_.seq_lens.insert(
          state_.seq_lens.end(), state.seq_lens.begin(), state.seq_lens.end());
      state_.q_seq_lens.insert(state_.q_seq_lens.end(),
                               state.q_seq_lens.begin(),
                               state.q_seq_lens.end());
    } else if constexpr (Platform::is_musa() || Platform::is_mlu() ||
                         Platform::is_cuda() || Platform::is_ilu() ||
                         Platform::is_dcu()) {
      const int32_t seq_len_offset = state_.seq_lens.back();
      // Skip the leading zero when concatenating cumulative lengths.
      for (size_t i = 1; i < state.seq_lens.size(); ++i) {
        state_.seq_lens.emplace_back(state.seq_lens[i] + seq_len_offset);
      }
      const int32_t q_seq_len_offset = state_.q_seq_lens.back();
      for (size_t i = 1; i < state.q_seq_lens.size(); ++i) {
        state_.q_seq_lens.emplace_back(state.q_seq_lens[i] + q_seq_len_offset);
      }
    }
    // adapter_ids is per-sequence and layout-independent: append verbatim on
    // every backend (see single-sequence path above).
    state_.adapter_ids.insert(state_.adapter_ids.end(),
                              state.adapter_ids.begin(),
                              state.adapter_ids.end());

    state_.kv_cache_tokens_nums.insert(state_.kv_cache_tokens_nums.end(),
                                       state.kv_cache_tokens_nums.begin(),
                                       state.kv_cache_tokens_nums.end());
    state_.new_token_slot_ids.insert(state_.new_token_slot_ids.end(),
                                     state.new_token_slot_ids.begin(),
                                     state.new_token_slot_ids.end());
    const int32_t row_offset =
        static_cast<int32_t>(state_.embedding_ids.size());
    state_.embedding_ids.insert(state_.embedding_ids.end(),
                                state.embedding_ids.begin(),
                                state.embedding_ids.end());
    state_.linear_state_ids.insert(state_.linear_state_ids.end(),
                                   state.linear_state_ids.begin(),
                                   state.linear_state_ids.end());
    state_.linear_state_read_ids.insert(state_.linear_state_read_ids.end(),
                                        state.linear_state_read_ids.begin(),
                                        state.linear_state_read_ids.end());
    state_.request_ids.insert(state_.request_ids.end(),
                              state.request_ids.begin(),
                              state.request_ids.end());
    state_.sequence_attach_ids.insert(state_.sequence_attach_ids.end(),
                                      state.sequence_attach_ids.begin(),
                                      state.sequence_attach_ids.end());
    state_.extra_token_ids.insert(state_.extra_token_ids.end(),
                                  state.extra_token_ids.begin(),
                                  state.extra_token_ids.end());
    state_.engram_history.insert(state_.engram_history.end(),
                                 state.engram_history.begin(),
                                 state.engram_history.end());
    state_.mtp_shifted_token_ids.insert(state_.mtp_shifted_token_ids.end(),
                                        state.mtp_shifted_token_ids.begin(),
                                        state.mtp_shifted_token_ids.end());
    state_.eplb_decode_token_mask.insert(state_.eplb_decode_token_mask.end(),
                                         state.eplb_decode_token_mask.begin(),
                                         state.eplb_decode_token_mask.end());
    for (int32_t row_idx : state.mtp_bootstrap_row_idxes) {
      state_.mtp_bootstrap_row_idxes.emplace_back(row_offset + row_idx);
    }
    state_.mtp_bootstrap_embeddings.insert(
        state_.mtp_bootstrap_embeddings.end(),
        state.mtp_bootstrap_embeddings.begin(),
        state.mtp_bootstrap_embeddings.end());
    state_.transfer_kv_infos.insert(state_.transfer_kv_infos.end(),
                                    state.transfer_kv_infos.begin(),
                                    state.transfer_kv_infos.end());
    for (auto& slot : state.scheduled_mm_data_vec) {
      state_.scheduled_mm_data_vec.emplace_back(std::move(slot));
    }

    // for flashinfer
    // we skip the first '0' element
    int32_t paged_kv_indptr_offset = state_.paged_kv_indptr.back();
    for (size_t i = 1; i < state.paged_kv_indptr.size(); ++i) {
      state_.paged_kv_indptr.emplace_back(state.paged_kv_indptr[i] +
                                          paged_kv_indptr_offset);
    }
    state_.paged_kv_indices.insert(state_.paged_kv_indices.end(),
                                   state.paged_kv_indices.begin(),
                                   state.paged_kv_indices.end());
    state_.paged_kv_last_page_len.insert(state_.paged_kv_last_page_len.end(),
                                         state.paged_kv_last_page_len.begin(),
                                         state.paged_kv_last_page_len.end());

    if (!state.multi_block_tables.empty()) {
      if (state_.multi_block_tables.empty()) {
        state_.multi_block_tables.resize(state.multi_block_tables.size());
      }
      CHECK_EQ(state_.multi_block_tables.size(),
               state.multi_block_tables.size())
          << "multi_block_tables manager count mismatch while merging thread "
             "states. dst_manager_num="
          << state_.multi_block_tables.size()
          << ", src_manager_num=" << state.multi_block_tables.size();
      for (size_t m = 0; m < state.multi_block_tables.size(); ++m) {
        auto& dst_mgr_tables = state_.multi_block_tables[m];
        const auto& src_mgr_tables = state.multi_block_tables[m];
        dst_mgr_tables.insert(
            dst_mgr_tables.end(), src_mgr_tables.begin(), src_mgr_tables.end());
      }
    }
  }
  for (const auto& write_block_ids : thread_write_block_ids) {
    write_block_ids_.insert(write_block_ids.begin(), write_block_ids.end());
  }
}

void BatchInputBuilder::process_single_sequence(
    int32_t seq_index,
    BuilderState* state_ptr,
    std::unordered_set<int32_t>* write_block_ids_ptr) {
  BuilderState& state = state_ptr ? *state_ptr : state_;

  auto* sequence = sequences_[seq_index];
  const auto token_ids = sequence->tokens();
  const uint32_t n_tokens = token_ids.size();
  const uint32_t n_kv_cache_tokens = sequence->kv_state().kv_cache_tokens_num();

  // Validate and calculate sequence lengths
  CHECK(allowed_max_tokens_[seq_index] > 0);
  const uint32_t q_seq_len =
      std::min(n_tokens - n_kv_cache_tokens, allowed_max_tokens_[seq_index]);
  const uint32_t padded_q_seq_len = q_seq_len;
  const uint32_t logical_seq_len = q_seq_len + n_kv_cache_tokens;
  const uint32_t seq_len = padded_q_seq_len + n_kv_cache_tokens;

  // Validation
  CHECK_GE(sequence->kv_state().current_max_tokens_capacity(), seq_len);
  CHECK_GT(q_seq_len, 0) << "at least one token should be processed. "
                         << "n_tokens: " << n_tokens
                         << ", n_kv_cache_tokens: " << n_kv_cache_tokens
                         << ", current_max_tokens_capacity: "
                         << sequence->kv_state().current_max_tokens_capacity()
                         << ", allowed_max_tokens: "
                         << allowed_max_tokens_[seq_index];

  // Update state
  state.max_seq_len = std::max(state.max_seq_len, seq_len);
  state.q_max_seq_len = std::max(state.q_max_seq_len, padded_q_seq_len);
  state.num_scheduled_tokens.emplace_back(static_cast<int32_t>(q_seq_len));
  // Per-sequence even for intermediate chunks; received embeddings attach by
  // this id plus mm_item_index.
  state.sequence_attach_ids.emplace_back(sequence->request_id());
  if (sequence->instance_id() != 0) {
    state.sequence_instance_ids.emplace_back(sequence->instance_id());
  }
  state.num_computed_tokens.emplace_back(
      static_cast<int32_t>(n_kv_cache_tokens));
  if (args_ != nullptr &&
      util::is_deepseek_v41_model_type(args_->model_type()) &&
      !args_->engram_layer_ids().empty()) {
    CHECK_LE(n_kv_cache_tokens, n_tokens);
    const int32_t depth = std::max(args_->engram_max_ngram_size() - 1, 0);
    for (int32_t shift = 1; shift <= depth; ++shift) {
      state.engram_lookback_token_ids.emplace_back(
          n_kv_cache_tokens >= static_cast<uint32_t>(shift)
              ? token_ids[n_kv_cache_tokens - shift]
              : -1);
    }
  }
  state.is_prefilling.emplace_back(
      static_cast<uint8_t>(sequence->is_prefill_stage()));
  state.kv_cache_tokens_nums.emplace_back(n_kv_cache_tokens);
#if defined(USE_NPU)
  state.seq_lens.push_back(seq_len);
  state.q_seq_lens.push_back(padded_q_seq_len);
#elif defined(USE_MLU) || defined(USE_CUDA) || defined(USE_ILU) || \
    defined(USE_DCU) || defined(USE_MUSA)
  state.seq_lens.push_back(state.seq_lens.back() + seq_len);
  state.q_seq_lens.push_back(state.q_seq_lens.back() + padded_q_seq_len);
#endif
  // adapter_ids is per-sequence (one id per sequence), independent of the
  // cumulative-vs-per-seq seq_lens layout, so it is pushed on every backend
  // rather than inside a USE_NPU branch (otherwise LoRA routing is silently
  // dropped on CUDA/MLU/MUSA/ILU/DCU and every adapter request runs base).
  state.adapter_ids.push_back(sequence->adapter_id());
  // Process multi-modal input
  process_multi_modal_inputs(
      sequence, n_kv_cache_tokens, q_seq_len, seq_index, state_ptr);
  // Process tokens and positions
  extract_tokens_and_positions(
      sequence, n_kv_cache_tokens, logical_seq_len, state_ptr);
  if (build_eplb_decode_token_mask_) {
    state.eplb_decode_token_mask.insert(
        state.eplb_decode_token_mask.end(),
        static_cast<size_t>(padded_q_seq_len),
        sequence->stage() == SequenceStage::DECODE);
  }

  append_linear_state_row(sequence, state);

  // Setup KV cache
  setup_kv_cache_info(sequence,
                      n_kv_cache_tokens,
                      seq_len,
                      padded_q_seq_len,
                      state_ptr,
                      write_block_ids_ptr);

  // Input for beam search kernel
  if (::xllm::BeamSearchConfig::get_instance().enable_beam_search_kernel() &&
      sequence->check_beam_search() && sequence->num_generated_tokens() > 0) {
    state.acc_logprob_vec.emplace_back(sequence->get_acc_logprob());
  }
}

void BatchInputBuilder::extract_tokens_and_positions(Sequence* sequence,
                                                     uint32_t n_kv_cache_tokens,
                                                     uint32_t seq_len,
                                                     BuilderState* state_ptr) {
  BuilderState& state = state_ptr ? *state_ptr : state_;
  const size_t seq_token_begin = state.flatten_tokens_vec.size();

  const auto& token_ids = sequence->tokens();
  const uint32_t n_tokens = token_ids.size();
  if (args_ && !args_->engram_layer_ids().empty() &&
      !sequence->is_prefill_stage() &&
      !sequence->is_engram_history_restored() &&
      n_kv_cache_tokens >= sequence->num_prompt_tokens()) {
    const int32_t depth = std::max(args_->engram_max_ngram_size() - 1, 0);
    const uint32_t start =
        n_kv_cache_tokens -
        std::min(n_kv_cache_tokens, static_cast<uint32_t>(depth));
    const Slice<Block> blocks = sequence->kv_state().blocks(BlockType::SWA);
    const size_t history_begin = state.engram_history.size();
    // Decode SWA tables retain invalid placeholders for expired prompt blocks.
    const auto live_block =
        std::find_if(blocks.begin(), blocks.end(), [](const Block& block) {
          return block.is_valid();
        });
    if (live_block != blocks.end() && live_block->size() > 0) {
      const uint32_t block_size = live_block->size();
      for (uint32_t position = start; position < n_kv_cache_tokens;
           ++position) {
        CHECK_LT(position, n_tokens)
            << "Engram history position exceeds sequence token count";
        // Logical SWA columns retain placeholders; modulo is currently a no-op.
        // A bounded ring must use identical rotation and table width in Python.
        const Block& block = blocks[(position / block_size) % blocks.size()];
        if (!block.is_valid()) {
          // Missing history is resolved with the model's pad token.
          continue;
        }
        const int64_t slot = static_cast<int64_t>(block.id()) * block_size +
                             position % block_size;
        CHECK_LE(slot, std::numeric_limits<int32_t>::max());
        state.engram_history.emplace_back(static_cast<int32_t>(slot));
        state.engram_history.emplace_back(token_ids[position]);
      }
    }
    if (state.engram_history.size() > history_begin) {
      apply_or_defer(state,
                     [sequence] { sequence->mark_engram_history_restored(); });
    }
  }
  const auto& sample_slots = sequence->sample_slots();
  size_t sample_slot_idx = 0;

  // Handle MRope positions
  if (use_mrope_) {
    state.mrope_positions_vec.emplace_back(
        get_mrope_positions(sequence, n_kv_cache_tokens, seq_len, state));
  }

  // Process real tokens
  for (uint32_t j = n_kv_cache_tokens; j < seq_len; ++j) {
    state.flatten_tokens_vec.emplace_back(token_ids[j]);

    if (!use_mrope_) {
      state.flatten_positions_vec.push_back(static_cast<int32_t>(j));
    }

    if (sample_slots.empty()) {
      // Non-sample requests only select the last prompt token.
      if (j + 1 < n_tokens) continue;
      handle_sampling_parameters(sequence, state_ptr);
      continue;
    }

    // Sample requests need one sampling entry per selector hit. The logits for
    // selector start position come from the preceding token's hidden state.
    while (sample_slot_idx < sample_slots.size()) {
      const uint32_t sample_source_position =
          get_sample_source_position(sample_slots[sample_slot_idx]);
      if (sample_source_position < j) {
        ++sample_slot_idx;
        continue;
      }
      if (sample_source_position > j) {
        break;
      }
      handle_sampling_parameters(sequence, state_ptr);
      ++sample_slot_idx;
    }
  }

  // Add extra token id
  int32_t extra_token_id = -1;
  if (n_tokens == seq_len) {
    // last chunk of prefill and decode
    // add -1 as extra token id
    state.extra_token_ids.emplace_back(-1);
    state.embedding_ids.emplace_back(sequence->get_embedding_block_id());
    state.request_ids.emplace_back(sequence->request_id());
    torch::Tensor mtp_bootstrap = sequence->get_mtp_bootstrap_embedding();
    if (state.batch_forward_type.is_decode() && mtp_bootstrap.defined()) {
      CHECK_LT(n_kv_cache_tokens, seq_len)
          << "MTP bootstrap decode input must contain current token";
      const int32_t token_id = token_ids[n_kv_cache_tokens];
      const bool is_fake_token = token_id < 0;
      const bool allow_fake_token =
          ::xllm::SchedulerConfig::get_instance().enable_schedule_overlap();
      if (is_fake_token) {
        CHECK(allow_fake_token)
            << "MTP bootstrap fake token is only allowed with schedule "
            << "overlap";
      } else {
        state.mtp_bootstrap_row_idxes.emplace_back(
            static_cast<int32_t>(state.embedding_ids.size() - 1));
        if (mtp_bootstrap.dim() == 1) {
          state.mtp_bootstrap_embeddings.emplace_back(
              mtp_bootstrap.unsqueeze(0));
        } else {
          CHECK(mtp_bootstrap.dim() == 2 && mtp_bootstrap.size(0) == 1)
              << "MTP bootstrap embedding should be [hidden] or [1, hidden]";
          state.mtp_bootstrap_embeddings.emplace_back(mtp_bootstrap);
        }
      }
    }
  } else {
    extra_token_id = token_ids[seq_len];
    state.extra_token_ids.emplace_back(extra_token_id);
  }
}

void BatchInputBuilder::append_linear_state_row(Sequence* sequence,
                                                BuilderState& state) {
  // linear_state_ids must stay aligned with logical batch rows even when the
  // model has no linear-attention layers, because downstream consumers index by
  // batch row. GDN models always hold a dedicated LINEAR slot, so read it
  // directly; non-linear models emit -1 and return early below.
  const bool has_linear_attention =
      args_ && (has_linear_attention_layers(*args_) ||
                sequence->has_linear_state_slot());
  int32_t linear_state_id = sequence->get_linear_state_slot_id();
  state.linear_state_ids.emplace_back(linear_state_id);
  state.linear_state_read_ids.emplace_back(linear_state_id);
  if (!has_linear_attention) {
    return;
  }

  const Slice<Block> linear_blocks =
      sequence->kv_state().blocks(BlockType::LINEAR);
  CHECK(!linear_blocks.empty());
  CHECK(linear_blocks.back().is_valid());
  const size_t read_index =
      linear_blocks.size() > 1 ? linear_blocks.size() - 2 : 0;
  CHECK(linear_blocks[read_index].is_valid());
  state.linear_state_read_ids.back() = linear_blocks[read_index].id();
}

void BatchInputBuilder::handle_sampling_parameters(Sequence* sequence,
                                                   BuilderState* state_ptr) {
  BuilderState& state = state_ptr ? *state_ptr : state_;

  // Select token for sampling
  state.selected_token_idxes.push_back(
      static_cast<int32_t>(state.flatten_tokens_vec.size() - 1));
  state.sampling_params.push_back(sequence->sampling_param());
  if (enable_json_object_output_ || enable_xgrammar_output_) {
    state.json_object_states.push_back(sequence->json_constraint_state());
    state.sample_sequence_ids.emplace_back(sequence->sample_sequence_id());
    const int32_t sampled_input_token = state.flatten_tokens_vec.back();
    state.sample_prior_output_rows.emplace_back(
        sampled_input_token < 0 ? -sampled_input_token - 1 : -1);
  }
  state.sample_idxes.push_back(
      static_cast<int32_t>(state.selected_token_idxes.size() - 1));

  // Process unique tokens
  if (need_unique_tokens_) {
    const auto& seq_token_counts = sequence->token_to_count_map();
    auto& ids = state.unique_token_ids_vec.emplace_back();
    auto& counts = state.unique_token_counts_vec.emplace_back();

    ids.reserve(seq_token_counts.size());
    counts.reserve(seq_token_counts.size());

    for (const auto& [token_id, count] : seq_token_counts) {
      CHECK(count >= 0) << "token count should be greater than 0";
      ids.push_back(token_id);
      counts.push_back(count);
    }

    state.unique_token_lens_vec.push_back(static_cast<int32_t>(ids.size()));
  }
}

torch::Tensor BatchInputBuilder::get_mrope_positions(Sequence* sequence,
                                                     uint32_t start,
                                                     uint32_t end,
                                                     BuilderState& state) {
  if (sequence->stage() == SequenceStage::DECODE) {
    // The prefill-stage positions cache is no longer needed once decoding
    // starts; release it to bound memory during long decodes.
    if (sequence->mrope_positions().defined()) {
      apply_or_defer(state, [sequence] {
        sequence->set_mrope_positions(torch::Tensor());
      });
    }
    const int32_t mrope_position_delta = sequence->get_mrope_position_delta();
    const size_t num_tokens = sequence->num_tokens();
    return torch::arange(
               static_cast<int32_t>(mrope_position_delta + num_tokens - 1),
               static_cast<int32_t>(mrope_position_delta + num_tokens),
               torch::kInt32)
        .expand({3, -1});
  } else {
    if (!sequence->has_mrope_positions()) {
      std::unique_ptr<MPositionGenerator> generator =
          MPositionGeneratorFactory::get_instance().create_mposition_generator(
              args_->model_type());
      std::tuple<torch::Tensor, int32_t> result =
          generator->generate(sequence->tokens(), sequence->mm_data(), *args_);
      auto positions = std::get<0>(result);
      const int32_t delta = std::get<1>(result);
      apply_or_defer(state, [sequence, positions, delta] {
        sequence->set_mrope_position_delta(delta);
        sequence->set_mrope_positions(positions);
      });
      return positions.slice(/*dim=*/1, start, end);
    }
    return sequence->mrope_positions().slice(/*dim=*/1, start, end);
  }
}

void BatchInputBuilder::setup_kv_cache_info(
    Sequence* sequence,
    uint32_t n_kv_cache_tokens,
    uint32_t seq_len,
    uint32_t q_seq_len,
    BuilderState* state_ptr,
    std::unordered_set<int32_t>* write_block_ids_ptr) {
  BuilderState& state = state_ptr ? *state_ptr : state_;
  std::unordered_set<int32_t>& write_block_ids =
      write_block_ids_ptr ? *write_block_ids_ptr : write_block_ids_;

  apply_or_defer(state, [sequence, q_seq_len] {
    sequence->kv_state().incr_kv_cache_tokens_num(/*size=*/q_seq_len);
  });

  const auto blocks = sequence->kv_state().blocks(BlockType::KV);
  if (sequence->kv_state().has_multi_block_export()) {
    const auto export_view = sequence->kv_state().multi_block_export_view();
    if (state.multi_block_tables.empty()) {
      state.multi_block_tables.resize(export_view.size());
    }
    CHECK_EQ(state.multi_block_tables.size(), export_view.size())
        << "composite block manager count mismatch. existing_manager_num="
        << state.multi_block_tables.size()
        << ", current_manager_num=" << export_view.size();
    for (size_t m = 0; m < export_view.size(); ++m) {
      const auto& composite_block = *export_view[m].second;
      std::vector<int32_t> block_ids;
      block_ids.reserve(composite_block.size());
      for (const auto& block : composite_block) {
        block_ids.push_back(block.id());
      }
      state.multi_block_tables[m].emplace_back(std::move(block_ids));
    }
    const std::optional<TransferKVInfo>& transfer_kv_info =
        sequence->kv_state().transfer_kv_info();
    if (transfer_kv_info.has_value()) {
      TransferKVInfo step_info = build_step_transfer_info(
          transfer_kv_info.value(),
          sequence,
          seq_len,
          static_cast<uint32_t>(util::kv_split_size_effective()),
          commit_sequence_state_,
          &state.sequence_updates);
      const bool has_transfer =
          std::any_of(step_info.mappings.begin(),
                      step_info.mappings.end(),
                      [](const KVTransferMapping& mapping) {
                        return !mapping.local_ids.empty();
                      });
      if (has_transfer) {
        state.transfer_kv_infos.emplace_back(std::move(step_info));
      }
    }
    return;
  }

  // Keep [manager][batch][block_ids] row-aligned even if a sequence has no
  // composite blocks.
  if (!state.multi_block_tables.empty()) {
    for (auto& mgr_tables : state.multi_block_tables) {
      mgr_tables.emplace_back(std::vector<int32_t>{});
    }
  }

  const auto slot_ids = sequence->kv_state().cache_slots(
      BlockType::KV, n_kv_cache_tokens, seq_len);
  state.new_token_slot_ids.insert(
      state.new_token_slot_ids.end(), slot_ids.begin(), slot_ids.end());

  std::vector<int32_t> block_ids;
  block_ids.reserve(blocks.size());
  int32_t block_size = 0;
  for (const auto& block : blocks) {
    block_size = block.size();
    block_ids.push_back(block.id());
    state.paged_kv_indices.push_back(block.id());
  }
  state.paged_kv_indptr.push_back(state.paged_kv_indptr.back() + blocks.size());
  int32_t last_page_len =
      (seq_len % block_size == 0) ? block_size : seq_len % block_size;
  state.paged_kv_last_page_len.push_back(last_page_len);

  // calculate the block ids that need to be written
  int32_t kv_cache_block_idx = n_kv_cache_tokens / block_size;
  for (auto iter = block_ids.cbegin() + kv_cache_block_idx;
       iter != block_ids.cend();
       ++iter) {
    write_block_ids.insert(*iter);
  }

  auto& transfer_kv_info = sequence->kv_state().transfer_kv_info();
  if (transfer_kv_info.has_value()) {
    TransferKVInfo step_info = BatchInputBuilder::build_step_transfer_info(
        transfer_kv_info.value(),
        sequence,
        seq_len,
        static_cast<uint32_t>(util::kv_split_size_effective()),
        commit_sequence_state_,
        &state.sequence_updates);
    const bool has_transfer = std::any_of(step_info.mappings.begin(),
                                          step_info.mappings.end(),
                                          [](const KVTransferMapping& mapping) {
                                            return !mapping.local_ids.empty();
                                          });
    if (has_transfer) {
      state.transfer_kv_infos.emplace_back(std::move(step_info));
    }
  }

  state.block_tables_vec.emplace_back(std::move(block_ids));
}

void BatchInputBuilder::padding_decode_batch_size(
    uint32_t num_decoding_tokens,
    uint32_t min_decoding_batch_size) {
  if (num_sequences_ < min_decoding_batch_size) {
    const uint32_t n_tokens = state_.flatten_tokens_vec.size();
    // kv_cache is not empty in decoding phase
    const bool in_decoding_phase = !state_.batch_forward_type.is_prefill();
    const bool same_num_decoding_tokens =
        state_.q_max_seq_len == num_decoding_tokens &&
        n_tokens == num_sequences_ * num_decoding_tokens;
    if (in_decoding_phase && same_num_decoding_tokens) {
      // add padding tokens to the batch
      for (int32_t i = num_sequences_; i < min_decoding_batch_size; ++i) {
        for (int32_t k = 0; k < num_decoding_tokens; ++k) {
          state_.flatten_tokens_vec.emplace_back(0);
          if (!use_mrope_) {
            state_.flatten_positions_vec.emplace_back(0);
          } else {
            state_.mrope_positions_vec.emplace_back(
                torch::zeros({3, 1}, torch::kInt));
          }
          state_.new_token_slot_ids.emplace_back(0);
          if (build_eplb_decode_token_mask_) {
            state_.eplb_decode_token_mask.emplace_back(0);
          }
        }
#if defined(USE_NPU)
        state_.seq_lens.push_back(num_decoding_tokens);
        state_.q_seq_lens.push_back(num_decoding_tokens);
#elif defined(USE_MLU) || defined(USE_CUDA) || defined(USE_ILU) || \
    defined(USE_MUSA) || defined(USE_DCU)
        state_.seq_lens.push_back(state_.seq_lens.back() + num_decoding_tokens);
        state_.q_seq_lens.push_back(state_.q_seq_lens.back() +
                                    num_decoding_tokens);
#endif
        // Padding sequences carry no adapter (id 0 = base); still push one per
        // padded sequence so adapter_ids stays aligned with seq_lens and the
        // downstream size check does not reject the whole batch.
        state_.adapter_ids.push_back(0);
        state_.block_tables_vec.emplace_back();
        if (!state_.multi_block_tables.empty()) {
          for (auto& mgr_tables : state_.multi_block_tables) {
            mgr_tables.emplace_back(std::vector<int32_t>{});
          }
        }
        state_.paged_kv_indices.push_back(0);
        state_.paged_kv_indptr.push_back(state_.paged_kv_indptr.back() + 1);
        state_.paged_kv_last_page_len.push_back(1);
      }
    }
  }
}

ForwardInput BatchInputBuilder::state_to_forward_input() {
  if (state_.flatten_tokens_vec.empty()) {
    return {};
  }

  ForwardInput forward_input;
  // Intermediate chunks can have no sampling rows, but still carry work for
  // multimodal items.
  forward_input.sampling_params.is_embeddings =
      !sequences_.empty() &&
      sequences_.front()->sampling_param()->is_embeddings;

  // Create tensors
  forward_input.token_ids =
      torch::tensor(state_.flatten_tokens_vec, torch::kInt);
  forward_input.token_ids_host = forward_input.token_ids;

  if (!use_mrope_) {
    forward_input.positions =
        torch::tensor(state_.flatten_positions_vec, torch::kInt);
  } else {
    forward_input.positions = torch::cat(state_.mrope_positions_vec, 1);
  }
  forward_input.positions_host = forward_input.positions;

  auto& input_params = forward_input.input_params;
  input_params.meta.batch_forward_type = state_.batch_forward_type;
  input_params.meta.num_sequences = static_cast<int32_t>(num_sequences_);
  input_params.meta.kv_max_seq_len = state_.max_seq_len;
  input_params.meta.q_max_seq_len = state_.q_max_seq_len;
  input_params.meta.is_graph_warmup = is_graph_warmup_;
  const int32_t num_reqs = static_cast<int32_t>(num_sequences_);
  input_params.execution_batch.num_reqs = num_reqs;
  input_params.execution_batch.sequence_instance_ids =
      std::move(state_.sequence_instance_ids);
  input_params.execution_batch.set_scheduled_tokens(
      std::move(state_.num_scheduled_tokens));
  input_params.execution_batch.num_computed_tokens =
      std::move(state_.num_computed_tokens);
  input_params.embedding.engram_lookback_token_ids =
      std::move(state_.engram_lookback_token_ids);
  CHECK_EQ(input_params.execution_batch.num_computed_tokens.size(),
           static_cast<size_t>(num_reqs));
  input_params.execution_batch.is_prefilling = std::move(state_.is_prefilling);
  CHECK_EQ(input_params.execution_batch.is_prefilling.size(),
           static_cast<size_t>(num_reqs));
  CHECK_EQ(state_.kv_cache_tokens_nums.size(), static_cast<size_t>(num_reqs));
  input_params.attention.device.kv_seq_lens =
      torch::tensor(state_.seq_lens, torch::kInt);
  input_params.attention.device.kv_cache_tokens_nums =
      torch::tensor(state_.kv_cache_tokens_nums, torch::kInt);
  input_params.attention.device.q_seq_lens =
      torch::tensor(state_.q_seq_lens, torch::kInt);
  std::vector<int32_t> q_cu_seq_lens =
      build_q_cu_seq_lens_vec(state_.q_seq_lens);
  input_params.attention.device.q_cu_seq_lens =
      torch::tensor(q_cu_seq_lens, torch::kInt);
  input_params.attention.host.kv_cache_tokens_nums =
      std::move(state_.kv_cache_tokens_nums);
  input_params.attention.host.kv_seq_lens = std::move(state_.seq_lens);
  input_params.attention.host.q_cu_seq_lens = std::move(q_cu_seq_lens);
  input_params.attention.host.q_seq_lens = std::move(state_.q_seq_lens);
  input_params.adapter_ids = std::move(state_.adapter_ids);
  input_params.attention.device.new_cache_slots =
      torch::tensor(state_.new_token_slot_ids, torch::kInt);
  if (!input_params.execution_batch.sequence_instance_ids.empty()) {
    input_params.attention.host.new_cache_slots =
        std::move(state_.new_token_slot_ids);
  }

#if defined(USE_MUSA)
  torch::Tensor paged_kv_indptr_cpu =
      torch::tensor(state_.paged_kv_indptr, torch::kInt);
  torch::Tensor paged_kv_indices_cpu =
      torch::tensor(state_.paged_kv_indices, torch::kInt);
  torch::Tensor paged_kv_last_page_len_cpu =
      torch::tensor(state_.paged_kv_last_page_len, torch::kInt);
  // to(device) uploads the device slots; the host twins retain these CPU
  // staging tensors for metadata construction and shared-memory transport.
  input_params.attention.device.paged_kv_indptr = paged_kv_indptr_cpu;
  input_params.attention.device.paged_kv_indices = paged_kv_indices_cpu;
  input_params.attention.device.paged_kv_last_page_len =
      paged_kv_last_page_len_cpu;
  input_params.attention.host.paged_kv_indptr = paged_kv_indptr_cpu;
  input_params.attention.host.paged_kv_indices = paged_kv_indices_cpu;
  input_params.attention.host.paged_kv_last_page_len =
      paged_kv_last_page_len_cpu;
#else
  // for flashinfer
  input_params.attention.device.paged_kv_indptr =
      torch::tensor(state_.paged_kv_indptr, torch::kInt);
  input_params.attention.device.paged_kv_indices =
      torch::tensor(state_.paged_kv_indices, torch::kInt);
  input_params.attention.device.paged_kv_last_page_len =
      torch::tensor(state_.paged_kv_last_page_len, torch::kInt);
#endif

  // Initial multimodal inputs form a context-free prefix. Scheduled slots
  // follow in sequence order, compacted independently of the sequence index
  // retained by each item.
  const size_t num_multimodal_slots =
      mm_data_vec_.size() + state_.scheduled_mm_data_vec.size();
  std::vector<MMData> batch_mm_data_vec = mm_data_vec_;
  batch_mm_data_vec.reserve(num_multimodal_slots);
  for (auto& slot : state_.scheduled_mm_data_vec) {
    batch_mm_data_vec.emplace_back(std::move(slot));
  }
  input_params.multimodal.mm_data.batch(
      std::move(batch_mm_data_vec),
      /*materialize_tensors=*/commit_sequence_state_);

  // Setup block tables
  // DFlash2 checks future capacity before prelaunch. Keep a missing page
  // distinct from the valid physical block 0.
  util::pad_2d_vector(state_.block_tables_vec, block_table_padding_);
  input_params.attention.device.block_tables =
      create_2d_tensor(state_.block_tables_vec);
  input_params.attention.host.block_tables =
      input_params.attention.device.block_tables;

  // Setup grouped cache block tables.
  for (auto& mgr_tables : state_.multi_block_tables) {
    util::pad_2d_vector(mgr_tables, /*pad_value=*/-1);
    input_params.multi_block_tables.push_back(create_2d_tensor(mgr_tables));
  }

  if (input_embeddings_vec_.size() != 0) {
    input_params.embedding.input_embedding = torch::cat(input_embeddings_vec_);
  }

  input_params.embedding.embedding_ids = std::move(state_.embedding_ids);
  input_params.embedding.linear_state_ids = std::move(state_.linear_state_ids);
  input_params.embedding.linear_state_read_ids =
      std::move(state_.linear_state_read_ids);
  if (!input_params.embedding.linear_state_ids.empty()) {
    input_params.embedding.linear_state_indices =
        torch::tensor(input_params.embedding.linear_state_ids, torch::kInt);
    input_params.embedding.linear_state_read_indices = torch::tensor(
        input_params.embedding.linear_state_read_ids, torch::kInt);
  }
  input_params.embedding.request_ids = std::move(state_.request_ids);
  input_params.embedding.sequence_attach_ids =
      std::move(state_.sequence_attach_ids);
  input_params.embedding.extra_token_ids = std::move(state_.extra_token_ids);
  input_params.embedding.engram_history = std::move(state_.engram_history);
  if (!state_.mtp_shifted_token_ids.empty()) {
    // Write both the upstream "root" path (consumed by non-CP MTP code paths
    // and by the existing shm serializer) and the CP-specific embedding path
    // (consumed by mtp_worker_impl). Both tensors share storage via from_blob;
    // the cost is one extra tensor handle, not a copy.
    auto mtp_tensor = torch::tensor(state_.mtp_shifted_token_ids, torch::kInt);
    input_params.embedding.mtp_shifted_token_ids = mtp_tensor;
    input_params.mtp_shifted_token_ids = mtp_tensor;
  }
  if (!state_.mtp_bootstrap_embeddings.empty()) {
    CHECK_EQ(state_.mtp_bootstrap_row_idxes.size(),
             state_.mtp_bootstrap_embeddings.size());
    input_params.embedding.mtp_bootstrap_row_idxes =
        std::move(state_.mtp_bootstrap_row_idxes);
    input_params.embedding.mtp_bootstrap_embeddings =
        torch::cat(state_.mtp_bootstrap_embeddings, /*dim=*/0);
    for (Sequence* sequence : sequences_) {
      apply_or_defer(state_,
                     [sequence] { sequence->clear_mtp_bootstrap_embedding(); });
    }
  }
  input_params.meta.batch_id = batch_id_;
  if (build_eplb_decode_token_mask_) {
    CHECK_EQ(state_.eplb_decode_token_mask.size(),
             state_.flatten_tokens_vec.size())
        << "EPLB decode mask must align with flattened tokens.";
    input_params.expert.eplb_decode_token_mask =
        torch::tensor(state_.eplb_decode_token_mask, torch::kBool);
  }

  forward_input.transfer_kv_infos = std::move(state_.transfer_kv_infos);
  process_swap_block_infos(forward_input);

  CHECK_EQ(state_.sampling_params.size(), state_.selected_token_idxes.size());
  // Setup sampling parameters
  if (!state_.selected_token_idxes.empty()) {
    util::pad_2d_vector<int64_t>(state_.unique_token_ids_vec, /*pad_value=*/0);
    util::pad_2d_vector(state_.unique_token_counts_vec, /*pad_value=*/0);

    forward_input.sampling_params.init(state_.sampling_params,
                                       state_.selected_token_idxes,
                                       state_.sample_idxes,
                                       state_.unique_token_ids_vec,
                                       state_.unique_token_counts_vec,
                                       state_.unique_token_lens_vec);
    if (!enable_json_object_output_ && !enable_xgrammar_output_) {
      return forward_input;
    }
    forward_input.json_object_states = std::move(state_.json_object_states);
    std::vector<std::string> sample_sequence_ids =
        std::move(state_.sample_sequence_ids);
    std::vector<int32_t> sample_prior_output_rows =
        std::move(state_.sample_prior_output_rows);
    CHECK_EQ(sample_sequence_ids.size(),
             forward_input.json_object_states.size());
    CHECK_EQ(sample_prior_output_rows.size(),
             forward_input.json_object_states.size());
    if (state_.sample_idxes.size() != forward_input.json_object_states.size()) {
      std::vector<ConstraintState> sampled_states;
      sampled_states.reserve(state_.sample_idxes.size());
      std::vector<std::string> sampled_sequence_ids;
      sampled_sequence_ids.reserve(state_.sample_idxes.size());
      std::vector<int32_t> sampled_prior_output_rows;
      sampled_prior_output_rows.reserve(state_.sample_idxes.size());
      for (const int32_t sample_idx : state_.sample_idxes) {
        CHECK_GE(sample_idx, 0);
        CHECK_LT(static_cast<size_t>(sample_idx),
                 forward_input.json_object_states.size());
        sampled_states.push_back(forward_input.json_object_states[sample_idx]);
        sampled_sequence_ids.emplace_back(sample_sequence_ids[sample_idx]);
        sampled_prior_output_rows.emplace_back(
            sample_prior_output_rows[sample_idx]);
      }
      forward_input.json_object_states = std::move(sampled_states);
      sample_sequence_ids = std::move(sampled_sequence_ids);
      sample_prior_output_rows = std::move(sampled_prior_output_rows);
    }
    const bool has_json_object_state = std::any_of(
        forward_input.json_object_states.begin(),
        forward_input.json_object_states.end(),
        [](const ConstraintState& state) { return state.initialized(); });
    if (has_json_object_state) {
      std::vector<size_t> width_denied_rows;
      install_filter_bitmask(forward_input.sampling_params,
                             forward_input.json_object_states,
                             /*device=*/torch::kCPU,
                             JsonObjectMaskBuildPhase::NORMAL,
                             &width_denied_rows);
      // A width-denied row must fail its request explicitly: the all-deny
      // mask alone would only halt it, and the output-time check needs the
      // error entry to know the row failed.
      for (const size_t row : width_denied_rows) {
        forward_input.json_object_errors.emplace_back(JsonObjectOutputError{
            row < sample_sequence_ids.size()
                ? sample_sequence_ids[row]
                : "<row " + std::to_string(row) + ">",
            "constraint vocabulary width does not match the batch"});
      }
      forward_input.sample_sequence_ids = std::move(sample_sequence_ids);
      forward_input.sample_prior_output_rows =
          std::move(sample_prior_output_rows);
      forward_input.json_object_state_snapshots.reserve(
          forward_input.json_object_states.size());
      for (const auto& json_state : forward_input.json_object_states) {
        // Builtin rows serialize their matcher snapshot; other backends
        // ride the live channel until their spec transport lands (G9).
        // supports_spec_snapshot() is the same predicate the worker uses to
        // tell the two apart; the snapshot format is
        // JsonObjectGrammarSnapshot, so a backend advertising support must
        // produce that payload.
        JsonObjectGrammarSnapshot entry;
        if (json_state.initialized() &&
            json_state.machine()->supports_spec_snapshot()) {
          entry = to_grammar_snapshot(json_state.snapshot());
        } else if (json_state.initialized()) {
          // A non-builtin row keeps its live constraint on the live channel.
          // Mark the empty entry so a cross-process arrival (which has no
          // live state to keep) refuses on the worker instead of silently
          // decoding the row unconstrained; intra-process arrivals preserve
          // the live state.
          entry.constrained_without_snapshot = true;
        }
        forward_input.json_object_state_snapshots.push_back(std::move(entry));
      }
    } else {
      forward_input.json_object_states.clear();
    }
  }

  return forward_input;
}

void BatchInputBuilder::process_swap_block_infos(ForwardInput& forward_input) {
  if (swap_block_transfer_infos_ == nullptr ||
      swap_block_transfer_infos_->empty()) {
    return;
  }

  auto& input_params = forward_input.input_params;
  // Only the generated kernel input needs sorted sources; no consumer relies
  // on the Batch's original ordering. Keep it unchanged during previews.
  auto swap_blocks = *swap_block_transfer_infos_;
  if (::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel()) {
    std::sort(swap_blocks.begin(),
              swap_blocks.end(),
              [](const BlockTransferInfo& a, const BlockTransferInfo& b) {
                return a.src_block_id < b.src_block_id;
              });
    constexpr bool kDetectOverlap = Platform::is_cuda() || Platform::is_musa();
    if constexpr (kDetectOverlap) {
      input_params.block_copy.swap_blocks.insert(
          input_params.block_copy.swap_blocks.end(),
          swap_blocks.begin(),
          swap_blocks.end());
    }
    const BlockCopyKernelInputData kernel_input =
        build_block_copy_kernel_input_data(swap_blocks,
                                           /*detect_overlap=*/kDetectOverlap);
    if (!kDetectOverlap || !kernel_input.has_overlap) {
      input_params.block_copy.src_block_indices =
          build_pinned_int_tensor(kernel_input.src_indices);
      input_params.block_copy.dst_block_indices =
          build_pinned_int_tensor(kernel_input.dst_indices);
      input_params.block_copy.cum_sum =
          build_pinned_int_tensor(kernel_input.cum_sum);
    }
  } else {
    input_params.block_copy.swap_blocks.insert(
        input_params.block_copy.swap_blocks.end(),
        swap_blocks.begin(),
        swap_blocks.end());
  }
}

void BatchInputBuilder::process_multi_modal_inputs(Sequence* sequence,
                                                   uint32_t n_kv_cache_tokens,
                                                   uint32_t q_seq_len,
                                                   int32_t seq_index,
                                                   BuilderState* state_ptr) {
  BuilderState& state = state_ptr ? *state_ptr : state_;
  if (sequence->stage() == SequenceStage::DECODE ||
      !sequence->mm_data().valid()) {
    return;
  }
  // The scheduling visitor updates item indices and ranges. Stage those
  // updates on a shallow metadata copy, sharing the original tensor storage.
  MMData mm_data = sequence->mm_data();
  UpdateMMItemScheduleStateVisitor visitor(
      n_kv_cache_tokens, q_seq_len, seq_index);
  mm_data.foreach (visitor);
  if (visitor.mm_data_items_.empty()) {
    return;
  }
  apply_or_defer(state, [sequence, mm_data = std::move(mm_data)]() mutable {
    sequence->mutable_mm_data() = std::move(mm_data);
  });
  MMData scheduled_mm_data(visitor.scheduled_type_,
                           std::move(visitor.mm_data_items_));
  state.scheduled_mm_data_vec.emplace_back(std::move(scheduled_mm_data));
}
}  // namespace xllm
