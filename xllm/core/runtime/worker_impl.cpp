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

#include "worker_impl.h"

#include <ATen/Parallel.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>

#include "core/framework/config/model_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/deny_machine.h"
#include "core/framework/constraint/output_rows.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/weight_streaming/weight_stream_runtime.h"
#include "core/runtime/forward_shared_memory_manager.h"
#include "models/llm/py_causal_lm.h"
#if defined(USE_NPU)
#include "acl/acl.h"
#include "core/kernels/npu/utils.h"
#include "kernels/npu/xllm_ops/xllm_ops_api.h"
#elif defined(USE_MLU)
#include <framework/core/caching_allocator.h>

#include "kernels/mlu/bangc/include/replace_token.h"
#elif defined(USE_CUDA) || defined(USE_ILU)
#include <c10/cuda/CUDACachingAllocator.h>
#endif

#include <chrono>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/device_monitor.h"
#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/common/flash_comm1_context.h"
#include "core/framework/config/beam_search_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/framework/lora/lora_runtime.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/platform/platform.h"
#include "core/platform/sleepable_allocator.h"
#if defined(USE_NPU)
#include "platform/npu/device_capture_lock.h"
#include "platform/npu/npu_profiler.h"
#endif
#if defined(USE_CUDA) || defined(USE_DCU) || defined(USE_MUSA)
#include "platform/torch_profiler.h"
#endif
#if defined(USE_MUSA)
#include "kernels/musa/musa_ops_api.h"
#elif defined(USE_CUDA) || defined(USE_DCU)
#include "kernels/cuda/cuda_ops_api.h"
#endif
#if defined(USE_CUDA)
#include "platform/cuda_profiler.h"
#endif
#include "core/distributed_runtime/master.h"
#include "core/framework/config/service_config.h"
#include "core/framework/model/mtp_utils.h"
#include "core/framework/parallel_state/context_parallel_topology.h"
#if defined(USE_NPU)
#include "core/runtime/acl_graph_bucket_policy.h"
#endif
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/prefill_layerwise_eligibility.h"
#include "core/runtime/py_runtime_module.h"
#include "core/runtime/weight_streaming_eligibility.h"
#include "core/runtime/worker_rendezvous.h"
#include "framework/constraint/xgrammar_support.h"
#include "framework/eplb/eplb_utils.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/layerwise_split_layout.h"
#include "framework/kv_cache/linear_state_restore.h"
#include "framework/model/model_input_params.h"
#include "framework/model_loader.h"
#include "framework/parallel_state/linear_attention_parallel.h"
#include "framework/parallel_state/npu_cp_plan.h"
#include "framework/sampling/sampler.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/kv_shard_batch_metadata.h"
#include "models/model_registry.h"
#include "models/py_model_helper.h"
#include "runtime/forward_params.h"
#include "runtime/speculative_worker_utils.h"
#if defined(USE_NPU)
#include "layers/npu/loader/rolling_weight_buffer.h"
#endif
#include "util/scope_guard.h"
#include "util/tensor_helper.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"
#include "util/verbose_trace_logger.h"

#define USE_ASYNC true

namespace py = pybind11;

namespace xllm {

constexpr uint64_t MBUF_SIZE = 128 * 1024 * 1024;
constexpr uint32_t BATCH_COPY_MAX_SIZE = 4096;
constexpr uint32_t TIMEOUT_S = 60;      // second
constexpr uint32_t TIMEOUT_MS = 60000;  // millisecond

namespace {

void log_worker_cache_shapes(const std::vector<KVCache>& caches,
                             const KVCacheCreateOptions& options,
                             int32_t worker_rank,
                             const char* model_role,
                             const char* pool) {
  // DSV4.1 source and non-source layers can differ even at the same ratio.
  // Group the actual tensors by role and layout, not by ratio alone.
  using ShapeKey = std::tuple<bool,
                              KVCacheTensorRole::Value,
                              torch::ScalarType,
                              std::vector<int64_t>,
                              std::optional<int32_t>>;
  std::map<ShapeKey, std::vector<int64_t>> layers_by_shape;
  const bool is_dsv4 = util::is_deepseek_v4_model_type(options.model_type());
  const std::vector<int32_t>& ratios = options.compress_ratios();
  for (size_t layer = 0; layer < caches.size(); ++layer) {
    std::optional<int32_t> compress_ratio;
    if (is_dsv4) {
      compress_ratio = layer < ratios.size() ? ratios[layer] : 1;
    }
    for (const KVCacheTensor& entry : caches[layer].get_cache_tensors()) {
      const torch::Tensor& tensor = entry.tensor;
      layers_by_shape[{tensor.device().is_cpu(),
                       entry.role,
                       tensor.scalar_type(),
                       tensor.sizes().vec(),
                       compress_ratio}]
          .emplace_back(static_cast<int64_t>(layer));
    }
  }
  for (const auto& [key, layers] : layers_by_shape) {
    const auto& [on_host, role, dtype, shape, compress_ratio] = key;
    LOG(INFO) << "[KVCacheInit] component=worker tier="
              << (on_host ? "host" : "hbm") << " event=shape pool=" << pool
              << " worker_rank=" << worker_rank << " model_role=" << model_role
              << " model_type=" << options.model_type()
              << " cache_role=" << KVCacheTensorRole(role).to_string()
              << " shape=" << torch::IntArrayRef(shape)
              << " dtype=" << torch::toString(dtype)
              << " layers=" << torch::IntArrayRef(layers)
              << (compress_ratio.has_value()
                      ? " compress_ratio=" + std::to_string(*compress_ratio)
                      : "");
  }
}

size_t worker_host_cache_bytes(const std::vector<KVCache>& caches) {
  // Count each allocation once, even when multiple cache roles alias it.
  std::unordered_set<const c10::StorageImpl*> storages;
  size_t bytes = 0;
  for (const KVCache& cache : caches) {
    for (const KVCacheTensor& entry : cache.get_cache_tensors()) {
      const torch::Tensor& tensor = entry.tensor;
      if (!tensor.device().is_cpu()) {
        continue;
      }
      const auto& storage = tensor.storage();
      if (storages.emplace(storage.unsafeGetStorageImpl()).second) {
        bytes += storage.nbytes();
      }
    }
  }
  return bytes;
}

// During TP model initialization, each rank loads weights concurrently.
// MoE weight assembly (especially stack/cat on large expert tensors) runs on
// CPU and is backed by ATen intra-op thread pools.
//
// If every TP rank also uses many intra-op threads, we get severe CPU
// oversubscription and memory-bandwidth contention:
//   1) many processes run large stack/cat at the same time
//   2) each process fans out into multiple CPU workers
//   3) host-side contention dominates load time even when I/O is fast
//
// For the weight-loading window only, forcing ATen to 1 thread reduces this
// cross-rank contention and usually lowers end-to-end load latency in TP mode.
// We restore the previous thread count immediately after load_model() returns,
// so runtime compute behavior remains unchanged.
class ScopedAtenLoadThreads {
 public:
  explicit ScopedAtenLoadThreads(int32_t target_threads)
      : prev_threads_(at::get_num_threads()) {
    if (target_threads > 0 && prev_threads_ != target_threads) {
      torch::set_num_threads(target_threads);
      active_ = true;
    }
  }

  ~ScopedAtenLoadThreads() {
    if (active_) {
      torch::set_num_threads(prev_threads_);
    }
  }

  // Non-copyable and non-movable
  ScopedAtenLoadThreads(const ScopedAtenLoadThreads&) = delete;
  ScopedAtenLoadThreads& operator=(const ScopedAtenLoadThreads&) = delete;
  ScopedAtenLoadThreads(ScopedAtenLoadThreads&&) = delete;
  ScopedAtenLoadThreads& operator=(ScopedAtenLoadThreads&&) = delete;

 private:
  int32_t prev_threads_ = 0;
  bool active_ = false;
};

void move_tensor_to_device_if_needed(torch::Tensor& tensor,
                                     const torch::Device& device) {
  if (tensor.defined() && tensor.device() != device) {
    tensor = tensor.to(device, /*non_blocking=*/false).contiguous();
  }
}

// ForwardInput::to(device) returns early when device_tensors_ready is set.
// Nested step_async (e.g. MTP target/draft) can leave CP-remapped control
// tensors on CPU while model tensors are already on NPU.
void ensure_forward_input_device_tensors(ForwardInput& input,
                                         const torch::Device& device) {
  move_tensor_to_device_if_needed(input.token_ids, device);
  move_tensor_to_device_if_needed(input.positions, device);
  move_tensor_to_device_if_needed(
      input.input_params.embedding.mtp_shifted_token_ids, device);
  move_tensor_to_device_if_needed(input.sampling_params.selected_token_idxes,
                                  device);
  move_tensor_to_device_if_needed(input.sampling_params.sample_idxes, device);
  move_tensor_to_device_if_needed(
      input.decoder_sampling_params.selected_token_idxes, device);
  move_tensor_to_device_if_needed(input.decoder_sampling_params.sample_idxes,
                                  device);
}

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
struct LinearStateInputRows {
  std::vector<int32_t> cached_tokens;
  int64_t active_rows = 0;
  bool empty_shard = false;
};
#endif

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA)
// NPU, CUDA, and MUSA workers carry the same host attention views, so they
// derive linear-state rows identically. NPU and MUSA models also read back
// parallel.query_start_loc.
LinearStateInputRows get_host_linear_state_rows(
    ModelInputParams& input_params) {
  // Early-return on dummy/empty-shard inputs. Under dp>1, an empty shard is
  // padded with a fake token by worker_impl but its GDN-related tensors
  // (attention.device.kv_cache_tokens_nums etc.) are left undefined. Reading
  // them below would raise a c10::Error at gt_Scalar. The condition mirrors
  // the is_dummy branch of AttentionMetadataBuilder::build in
  // core/layers/common/attention_metadata_builder.cpp.
  if (input_params.meta.q_max_seq_len == 0 ||
      input_params.meta.num_sequences == 0) {
    return {{}, 0, /*empty_shard=*/true};
  }
  const std::vector<int32_t>& host_q_seq_lens =
      input_params.attention.host.q_seq_lens;
  // MUSA carries cumulative query lengths. Graph bucket padding appends rows
  // without changing meta.num_sequences, so the leading zero is the format
  // discriminator; the logical sequence count is not.
  const bool has_leading_zero =
      !host_q_seq_lens.empty() && host_q_seq_lens.front() == 0 &&
      (Platform::is_musa() ||
       host_q_seq_lens.size() ==
           static_cast<size_t>(input_params.meta.num_sequences + 1));
  int64_t query_row_count = static_cast<int64_t>(
      has_leading_zero ? host_q_seq_lens.size() - 1 : host_q_seq_lens.size());
  if (query_row_count == 0) {
    query_row_count = input_params.meta.num_sequences;
  }
  if (query_row_count == 0 &&
      input_params.attention.device.block_tables.defined()) {
    query_row_count = input_params.attention.device.block_tables.size(0);
  }
  if (query_row_count == 0 &&
      input_params.embedding.linear_state_indices.defined()) {
    query_row_count = input_params.embedding.linear_state_indices.numel();
  }

#if defined(USE_NPU) || defined(USE_MUSA)
  input_params.parallel.query_start_loc.resize(query_row_count + 1, 0);
  for (int64_t i = 0; i < query_row_count; ++i) {
    const int64_t seq_len =
        has_leading_zero
            ? static_cast<int64_t>(host_q_seq_lens[static_cast<size_t>(i + 1)] -
                                   host_q_seq_lens[static_cast<size_t>(i)])
            : static_cast<int64_t>(host_q_seq_lens[static_cast<size_t>(i)]);
    input_params.parallel.query_start_loc[i + 1] =
        input_params.parallel.query_start_loc[i] + seq_len;
  }
#endif

  const std::vector<int32_t>& cached_tokens =
      input_params.attention.host.kv_cache_tokens_nums;
  CHECK(!cached_tokens.empty())
      << "linear-state input requires host kv cache token counts";
  int64_t active_rows = query_row_count;
  if constexpr (Platform::is_musa()) {
    // Graph padding adds query rows but recurrent state only covers real
    // sequences. Spec-verify retains the intentionally expanded row mask.
    const int64_t cached_row_count = static_cast<int64_t>(cached_tokens.size());
    if (!input_params.is_spec_verify &&
        input_params.meta.batch_forward_type.is_decode() &&
        query_row_count > cached_row_count) {
      active_rows = cached_row_count;
    }
  }
  return {cached_tokens, active_rows, /*empty_shard=*/false};
}
#endif

#if defined(USE_MLU)
LinearStateInputRows get_mlu_linear_state_rows(ModelInputParams& input_params) {
  const std::vector<int32_t>& cached_tokens =
      input_params.attention.host.kv_cache_tokens_nums;
  const std::vector<int32_t>& host_q_seq_lens =
      input_params.attention.host.q_seq_lens;
  const int64_t sequence_rows = static_cast<int64_t>(cached_tokens.size());
  const int64_t active_rows =
      input_params.attention.host.kpool_query_lens.empty()
          ? static_cast<int64_t>(host_q_seq_lens.size()) - 1
          : static_cast<int64_t>(
                input_params.attention.host.kpool_query_lens.size());
  const int64_t slot_rows =
      static_cast<int64_t>(input_params.embedding.linear_state_ids.size());

  // A data-parallel worker may receive an empty shard during graph warmup.
  if (sequence_rows == 0 && active_rows == -1 && slot_rows == 0) {
    input_params.embedding.linear_state_ids = {kPaddingLinearStateId};
    return {{}, 0, /*empty_shard=*/true};
  }

  CHECK_GT(sequence_rows, 0)
      << "invalid MLU linear-state input row counts: sequence_rows="
      << sequence_rows << ", active_rows=" << active_rows
      << ", slot_rows=" << slot_rows;
  CHECK_GT(active_rows, 0)
      << "invalid MLU linear-state input row counts: sequence_rows="
      << sequence_rows << ", active_rows=" << active_rows
      << ", slot_rows=" << slot_rows;
  CHECK_EQ(host_q_seq_lens.front(), 0)
      << "MLU linear-state q_seq_lens must start with zero";
  CHECK_EQ(active_rows % sequence_rows, 0)
      << "invalid MLU linear-state input row counts: sequence_rows="
      << sequence_rows << ", active_rows=" << active_rows
      << ", slot_rows=" << slot_rows;
  CHECK(slot_rows == active_rows ||
        (input_params.is_spec_verify && slot_rows == sequence_rows))
      << "invalid MLU linear-state slot layout: sequence_rows=" << sequence_rows
      << ", active_rows=" << active_rows << ", slot_rows=" << slot_rows;
  return {cached_tokens, active_rows, /*empty_shard=*/false};
}
#endif

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
void prepare_input_params_for_linear_attention(ModelInputParams& input_params) {
#if defined(USE_MLU)
  LinearStateInputRows rows = get_mlu_linear_state_rows(input_params);
#else
  LinearStateInputRows rows = get_host_linear_state_rows(input_params);
#endif
  if (rows.empty_shard) {
    input_params.linear_state_validity_mask.clear();
    return;
  }
  input_params.linear_state_validity_mask =
      build_linear_state_mask(rows.cached_tokens, rows.active_rows);
}
#endif

void disable_layerwise_split_for_draft(ParallelArgs* parallel_args) {
  CHECK(parallel_args != nullptr) << "parallel_args must not be null.";
  parallel_args->layerwise_split_size(1);
  nlohmann::json& mapping_data = parallel_args->mapping_data();
  if (mapping_data.contains("attnLayerwiseSplit")) {
    nlohmann::json& split = mapping_data["attnLayerwiseSplit"];
    split["group_size"] = 1;
    split["rank"] = 0;
    split["rankIds"] =
        std::vector<uint32_t>{static_cast<uint32_t>(parallel_args->rank())};
  }
  // NOTE: the atb_speed::base::ATTN_LAYERWISE_SPLIT C++ mapping path is dropped
  // on this GLM5-next branch (the pinned xllm_atb_layers submodule does not
  // export that symbol). The JSON attnLayerwiseSplit mapping above is enough
  // for the models served here.
}

// Negative cache slots keep the dummy prefill from writing real KV;
// token_ids/positions come from the shared empty-shard path above.
void apply_idle_block_dummy_input(ModelInputParams& input_params,
                                  int32_t dummy_token_count,
                                  const torch::Device& device) {
  const bool decode_rows = input_params.use_dflash_proposal_attention &&
                           input_params.meta.batch_forward_type.is_decode();
  const int32_t row_count = decode_rows ? dummy_token_count : 1;
  const int32_t query_len = decode_rows ? 1 : dummy_token_count;
  if (!decode_rows) {
    input_params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  }
  input_params.meta.q_max_seq_len = query_len;
  input_params.meta.kv_max_seq_len = query_len;
  input_params.embedding.input_embedding = torch::Tensor();
  input_params.attn_metadata.reset();
  input_params.attention = AttentionInput();
  input_params.attention.host.q_seq_lens.assign(row_count, query_len);
  input_params.attention.host.q_cu_seq_lens.resize(row_count + 1);
  for (int32_t row = 0; row <= row_count; ++row) {
    input_params.attention.host.q_cu_seq_lens[row] = row * query_len;
  }
  input_params.attention.host.kv_seq_lens.assign(row_count, query_len);
  input_params.attention.host.kv_cache_tokens_nums.assign(row_count, 0);
  input_params.attention.host.new_cache_slots.assign(dummy_token_count,
                                                     /*value=*/-1);
  if (input_params.use_dflash_proposal_attention) {
    const auto options = torch::TensorOptions().dtype(torch::kInt32);
    input_params.attention.host.block_tables =
        torch::zeros({row_count, query_len}, options);
    if (decode_rows) {
      input_params.embedding.linear_state_indices =
          input_params.embedding.linear_state_indices.expand({row_count});
      input_params.attention.device.paged_kv_indptr =
          torch::arange(row_count + 1, options);
      input_params.attention.device.paged_kv_indices =
          torch::zeros({row_count}, options);
      input_params.attention.device.paged_kv_last_page_len =
          torch::ones({row_count}, options);
    }
  }
  input_params.attention.rebuild_device_buffer(device);
}

}  // namespace

WorkerImpl::WorkerImpl(const ParallelArgs& parallel_args,
                       const torch::Device& device,
                       const runtime::Options& options)
    : options_(options), device_(device), parallel_args_(parallel_args) {
  if (options_.enable_speculative_decode() && options_.is_draft_engine()) {
    is_spec_draft_ = true;
  }

  // first worker is the driver
  driver_ = parallel_args.rank() == 0;
  int32_t tp_size = parallel_args.world_size() /
                    (parallel_args.dp_size() * parallel_args.cp_size());
  dp_driver_ = parallel_args.dp_size() > 1 &&
               parallel_args.rank() % (tp_size * parallel_args.cp_size()) == 0;

  device_.set_device();
  device_.init_device_context();
  threadpool_.schedule([this]() mutable { device_.set_device(); });
  prepare_stream_ = device_.get_stream_from_pool();
  compute_stream_ = device_.current_stream();

  if constexpr (!Platform::is_npu() && !Platform::is_cuda() &&
                !Platform::is_musa() && !Platform::is_dcu()) {
    if (::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel()) {
      LOG(WARNING)
          << "enable_block_copy_kernel is only supported on NPU/CUDA/MUSA/DCU; "
             "forcing enable_block_copy_kernel=false.";
      ::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel(false);
    }
  }

#if defined(USE_NPU)
  if (options_.enable_graph() && options_.enable_speculative_decode() &&
      !options_.is_draft_engine() && !is_spec_draft_) {
    // Get effective shapes once, not on every decode step; match the target
    // executor's query width and capacities.
    target_graph_capture_sizes_ = runtime::get_decode_graph_capture_sizes(
        options_,
        SpeculativeConfig::num_decode_tokens_per_req(
            options_.num_speculative_tokens()));
  }
  if (::xllm::LoadConfig::get_instance().enable_rolling_load()) {
    load_stream_ = device_.get_stream_from_pool();
  }
#endif
  worker_rendezvous_ = std::make_unique<WorkerRendezvous>(kv_cache_transfer_);
}

CausalLM* WorkerImpl::get_causal_lm() const { return model_.get(); }

WorkerImpl::~WorkerImpl() = default;

folly::SemiFuture<EmbeddingDeliveryAcceptance>
WorkerImpl::accept_embedding_delivery_async(EmbeddingDeliveryPlan /*plan*/) {
  return folly::makeSemiFuture(EmbeddingDeliveryAcceptance{
      EmbeddingAcceptCode::REJECTED,
      "embedding transfer backend is not configured"});
}

EmbeddingReceivePreparation WorkerImpl::prepare_embedding_receive(
    const std::string& /*request_uid*/,
    const std::string& /*attach_id*/,
    int64_t /*late_prepare_fence_unix_ms*/,
    std::vector<EmbeddingReceiveItem> /*items*/) {
  return {{StatusCode::UNAVAILABLE, "receive pool is unavailable"},
          {},
          /*may_hold_allocation=*/false};
}

std::vector<EmbeddingTargetAck> WorkerImpl::report_embedding_delivery(
    std::span<const EmbeddingTargetReport> /*reports*/) {
  return {};
}

bool WorkerImpl::finish_embedding_receive(
    const std::string& /*request_uid*/,
    int64_t /*late_prepare_fence_unix_ms*/,
    std::span<const uint32_t> /*not_written_mm_item_indices*/) {
  return false;
}

bool WorkerImpl::cancel_embedding_request(const std::string& /*uid*/,
                                          int64_t /*deadline_unix_ms*/) {
  return false;
}
void WorkerImpl::retire_pending_steps() {
  // The single step thread runs tasks in FIFO order.
  folly::Promise<folly::Unit> drained;
  auto steps_retired = drained.getSemiFuture();
  threadpool_.schedule(
      [&drained]() mutable { drained.setValue(folly::Unit{}); });
  std::move(steps_retired).get();
  std::lock_guard<std::mutex> lock(mtx_);
  if (last_step_output_.ready_event != nullptr) {
    CHECK(last_step_output_.ready_event->synchronize())
        << "failed to retire the last step output";
  }
  last_step_output_valid_ = false;
  last_step_output_ = ForwardOutput();
  last_step_request_ids_.clear();
  last_step_sample_sequence_ids_.clear();
}

void WorkerImpl::attach_received_embeddings(ForwardInput& /*input*/) {}

bool WorkerImpl::has_request_state_cache() const {
  return std::any_of(
      kv_caches_.begin(), kv_caches_.end(), [](const KVCache& cache) {
        return cache.has_request_state();
      });
}

bool WorkerImpl::allocate_kv_cache_storage(const KVCacheShape& kv_cache_shape,
                                           bool use_huge_page_allocator) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  const bool has_grouped_cache = kv_cache_shape.has_grouped_cache_layout();
  if (has_grouped_cache && options_.enable_disagg_pd()) {
  }
  if (has_grouped_cache) {
  }
  const auto& args = context_.get_model_args();
  const KVCacheCreateOptions layout_options =
      get_kv_cache_create_options(args, kv_cache_shape, is_spec_draft_);
  const bool enable_linear_attention = layout_options.enable_linear_attention();
  const bool enable_lighting_indexer = args.index_n_heads() > 0;
  std::shared_ptr<KVCacheTensorAllocator> tensor_allocator;
  if (kv_cache_shape.uses_decode_dsa_host_kv()) {
#if defined(USE_NPU)
    CHECK(!is_spec_draft_ && !options_.is_draft_engine() &&
          options_.instance_role() == InstanceRole::DECODE &&
          kv_cache_transfer_ != nullptr)
        << "Decode DSA Host KV allocation requires a target Decode worker "
           "with KV transfer.";
    tensor_allocator = dsa_decode_host_kv_allocator();
#else
    LOG(FATAL) << "Decode DSA Host KV allocation requires an NPU build.";
#endif
  }
  // A model may be BOTH linear-attention (KDA layers) AND have a lighting
  // indexer (DSA layers) — e.g. glm5_next. create_kv_cache_impl dispatches
  // ONE impl per layer, each reading only its own shape, so coexistence is
  // harmless. The prior exclusivity CHECK guarded a non-problem.

  const int64_t num_layers = get_num_layers();
  const int32_t layerwise_split_size = parallel_args_.layerwise_split_size();
  std::vector<bool> layer_cache_owned;
  if (layerwise_split_size > 1) {
    const LayerwiseSplitLayout layout(
        /*enabled=*/true,
        layerwise_split_size,
        parallel_args_.rank() % layerwise_split_size);
    layer_cache_owned = build_layer_cache_owned(args, layout, num_layers);
  }
  std::vector<bool> indexer_cache_enabled_layers =
      resolve_indexer_cache_enabled_layers(args, num_layers);

  if (kv_cache_shape.has_kpool_tail_shape() && is_spec_draft_) {
    // GLM Next MTP layers are full indexers, independent of the target's
    // hybrid layer schedule and shared-topk pattern.
    indexer_cache_enabled_layers.assign(num_layers, true);
  }

  // Check if KV cache quantization is enabled
  // "auto" (default): cache dtype aligns with model dtype (no quantization)
  // "int8": enables INT8 quantization
  const bool enable_kv_cache_quant = options_.kv_cache_dtype() == "int8";

  bool enable_indexer_cache_quant =
      ::xllm::KVCacheConfig::get_instance().indexer_cache_dtype() == "int8";
  // DeepSeek V4.1 selects its index cache dtype from the platform cache policy
  // (get_dsv4_cache_policy): NPU always uses int8 + an fp16 per-token scale,
  // MLU keeps the model dtype. ``--indexer_cache_dtype`` is therefore a no-op
  // there, and honouring it would only flip the flag against a pool shape that
  // never sets ``has_index_cache_scale_shape``, tripping the consistency CHECK
  // below. Ignore it explicitly with a warning instead of crashing.
  if (enable_indexer_cache_quant &&
      util::is_deepseek_v41_family_model_type(args.model_type())) {
    LOG(WARNING)
        << "--indexer_cache_dtype=int8 has no effect on DeepSeek V4.1: "
           "its index cache dtype is chosen by the platform cache "
           "policy (int8 + fp16 per-token scale on NPU). Ignoring it.";
    enable_indexer_cache_quant = false;
  }
  if (enable_lighting_indexer) {
    CHECK_EQ(kv_cache_shape.has_index_cache_scale_shape(),
             enable_indexer_cache_quant)
        << "Indexer cache shape and worker quantization config must agree.";
  }

  if (enable_kv_cache_quant) {
#if !defined(USE_MLU)
    // GLM-5.2 SFA C8 is the only MLA path plumbed for packed int8 KV cache on
    // non-MLU backends. Anything else on non-MLU still hard-fails.
    if (!util::supports_mla_kv_cache_quant(args.model_type())) {
      LOG(FATAL) << util::kNonMluKvCacheQuantRejectMsg << " got \""
                 << args.model_type() << "\".";
    }
#endif
    // Check for unsupported scenarios
    if (options_.backend() == "vlm") {
      LOG(FATAL) << "KV Cache quantization is not supported for VLM "
                    "(Vision-Language Model) backend.";
    }
    if (options_.enable_disagg_pd()) {
      LOG(FATAL) << "KV Cache quantization is not supported in PD "
                    "disaggregation mode.";
    }
  }

  // Parse mamba_ssm_dtype if specified for linear attention layers.
  torch::ScalarType ssm_dtype = dtype_;
  if (enable_linear_attention) {
    ssm_dtype = resolve_ssm_dtype(args.mamba_ssm_dtype(), dtype_);
  }

  KVCacheCreateOptions create_options;
  create_options.device(device_)
      .dtype(dtype_)
      .ssm_dtype(ssm_dtype)
      .num_layers(num_layers)
      .full_attention_interval(layout_options.full_attention_interval())
      .layer_types(layout_options.layer_types())
      .model_id(options_.model_id())
      .model_type(args.model_type())
      .enable_sleep_mode(options_.enable_sleep_mode())
      .enable_linear_attention(enable_linear_attention)
      .enable_lighting_indexer(enable_lighting_indexer)
      .layer_cache_owned(std::move(layer_cache_owned))
      .indexer_cache_enabled_layers(std::move(indexer_cache_enabled_layers))
      .enable_kv_cache_quant(enable_kv_cache_quant)
      .enable_indexer_cache_quant(enable_indexer_cache_quant)
      .tensor_allocator(std::move(tensor_allocator))
      .block_size(options_.block_size())
      .head_dim(args.head_dim())
      .index_head_dim(std::max(args.index_head_dim(), 1))
      .window_size(std::max(args.window_size(), 1))
      .compress_ratios(args.compress_ratios())
      .kv_source_layer_ids(args.kv_source_layer_ids());
#if defined(USE_NPU)
  create_options.enable_kv_cache_huge_page_allocator(use_huge_page_allocator);
#endif

  // RL sleep mode: when enable_sleep_mode is set, allocate_kv_caches builds the
  // KV cache over a VMM-backed SleepableAllocator region (see kv_cache.cpp), so
  // sleep()/wake_up() can release / re-acquire it.
  const KVCacheConfig& cache_config = KVCacheConfig::get_instance();
  const int32_t prefill_layerwise_num_buffers =
      cache_config.prefill_layerwise_num_buffers();
  const PrefillLayerwiseEligibility layerwise_eligibility =
      build_prefill_layerwise_eligibility(
          options_,
          context_.get_model_args().model_type(),
          ModelConfig::get_instance().model_impl());
  const bool target_configures_layerwise =
      prefill_layerwise_num_buffers > 0 && !options_.is_draft_engine();
  if (target_configures_layerwise) {
    CHECK(layerwise_eligibility.supported())
        << layerwise_eligibility.error().value();
    // Only LLMWorkerImpl drives the layer synchronizer and saves each layer
    // back to Host. Other worker lifecycles would reuse the round-robin slots
    // without ever persisting their KV, so reject the flag here rather than
    // silently corrupting their prefill cache.
    CHECK(parallel_args_.world_size() == 1 ||
          parallel_args_.tp_cp_group_ != nullptr)
        << "Prefill layerwise KV preparation requires a TP x CP process group.";
    ProcessGroup* host_group = parallel_args_.tp_cp_group_;
    if (options_.enable_offline_inference() ||
        parallel_args_.world_size() == parallel_args_.dp_size()) {
      host_group = nullptr;
    }
    prefill_layerwise_kv_cache_ = std::make_shared<PrefillLayerwiseKVCache>(
        kv_cache_shape,
        create_options,
        prefill_layerwise_num_buffers,
        cache_config.prefill_layerwise_host_memory_bytes(),
        kv_caches_,
        host_group,
        parallel_args_.kv_split_size_effective(),
        parallel_args_.kv_split_rank(),
        /*enable_host_restore=*/options_.host_cache_enabled());
    if (parallel_args_.dp_size() > 1 &&
        options_.max_host_memory_utilization() > 0.0) {
      // The canonical Host arena is budgeted from current cgroup usage.
      // Account for every DP replica's pinned layerwise pool first.
      ProcessGroup* group = parallel_args_.process_group_;
      CHECK(group != nullptr);
      torch::Tensor allocated = torch::ones(
          {1},
          torch::TensorOptions().dtype(torch::kInt64).device(group->device()));
      group->allreduce(allocated);
      CHECK_EQ(allocated.item<int64_t>(), group->world_size());
    }
  } else {
    allocate_kv_caches(kv_caches_, kv_cache_shape, create_options);
    const auto state_specs = model_request_state_specs(
        args, dtype_, options_.num_speculative_tokens());
    if (!state_specs.empty()) {
      CHECK(kv_cache_shape.has_conv_cache_shape());
      allocate_request_states(kv_caches_,
                              state_specs,
                              kv_cache_shape.conv_cache_shape().front(),
                              create_options);
      model_->initialize_request_state(kv_caches_);
    }
  }
  const int32_t worker_rank = parallel_args_.rank();
  const char* model_role =
      is_spec_draft_ || options_.is_draft_engine() ? "draft" : "target";
  // Keep a default shape summary and use verbose logging to inspect layouts
  // on the other ranks. Host capacity on each owner stays visible at INFO.
  const bool log_shapes = worker_rank == 0 || VLOG_IS_ON(1);
  if (log_shapes) {
    log_worker_cache_shapes(
        kv_caches_, create_options, worker_rank, model_role, "runtime");
  }
  if (create_options.device().is_cpu() ||
      kv_cache_shape.uses_decode_dsa_host_kv()) {
    const size_t host_storage_bytes = worker_host_cache_bytes(kv_caches_);
    if (host_storage_bytes > 0) {
      LOG(INFO) << "[KVCacheInit] component=worker tier=host event=capacity"
                << " pool=runtime worker_rank=" << worker_rank
                << " model_role=" << model_role << " scope=worker"
                << " allocated_gb=" << host_storage_bytes / kBytesPerGB;
    }
  }
  if (prefill_layerwise_kv_cache_ != nullptr) {
    if (log_shapes) {
      log_worker_cache_shapes(prefill_layerwise_kv_cache_->host_caches(),
                              create_options,
                              worker_rank,
                              model_role,
                              "prefill_layerwise");
    }
    if (prefill_layerwise_kv_cache_->owns_host_pool_restore()) {
      LOG(INFO) << "[KVCacheInit] component=worker tier=host event=capacity"
                << " pool=prefill_layerwise worker_rank=" << worker_rank
                << " model_role=" << model_role << " allocated_gb="
                << prefill_layerwise_kv_cache_->host_bytes() / kBytesPerGB;
    }
  }
  if (!target_configures_layerwise || options_.host_cache_enabled()) {
    if (kv_cache_shape.uses_decode_dsa_host_kv() &&
        options_.max_host_memory_utilization() > 0.0 &&
        parallel_args_.world_size() > 1) {
      // The arena owner budgets from memory.current after all ranks have
      // allocated their mapped Decode KV.
      ProcessGroup* group = parallel_args_.process_group_;
      CHECK(group != nullptr);
      torch::Tensor ready =
          torch::ones({1}, torch::dtype(torch::kInt32).device(group->device()));
      group->allreduce(ready);
      // Wait on the host for the collective before reading the memory budget.
      static_cast<void>(ready.item<int32_t>());
    }
    init_hierarchy_kv_cache_transfer(kv_cache_shape, create_options);
  }

#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU)
  refresh_cuda_block_copy_runtime_state();
#endif

  return true;
}

bool WorkerImpl::allocate_kv_cache(const KVCacheShape& kv_cache_shape) {
  if (!allocate_kv_cache_storage(kv_cache_shape)) {
    return false;
  }

  status_ = Status::READY;
  return true;
}

void WorkerImpl::install_prefill_layerwise_push_completion() {
  if (prefill_layerwise_kv_cache_ == nullptr) {
    return;
  }
  kv_cache_transfer_->set_push_completion_callback(
      [cache = prefill_layerwise_kv_cache_](std::optional<int64_t> layer,
                                            bool safe_to_reuse) {
        cache->notify_push_completion(layer, safe_to_reuse);
      });
}

bool WorkerImpl::allocate_kv_cache_with_transfer(
    const KVCacheShape& kv_cache_shape) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  const ModelArgs& model_args = context_.get_model_args();
  kv_cache_transfer_ =
      KVCacheTransferFactory::create(options_.transfer_listen_port(),
                                     device_,
                                     model_args.model_type(),
                                     options_.model_id());
  CHECK(kv_cache_transfer_ != nullptr)
      << "Failed to create KV cache transfer backend.";
  kv_cache_transfer_->initialize(device_.index());

  bool use_huge_page_allocator = true;
#if defined(USE_MLU)
  use_huge_page_allocator = false;
#endif
  if (!allocate_kv_cache_storage(kv_cache_shape, use_huge_page_allocator)) {
    return false;
  }
  kv_cache_transfer_->configure_cache_layout(parallel_args_,
                                             context_.get_model_args(),
                                             options_.block_size(),
                                             /*is_spec_draft=*/false,
                                             linear_attention_policy_);
  kv_cache_transfer_->register_kv_cache(kv_caches_, kv_cache_shape, dtype_);
  install_prefill_layerwise_push_completion();

  status_ = Status::READY;
  return true;
}

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
bool WorkerImpl::allocate_kv_cache_with_transfer(
    std::shared_ptr<KVCacheTransfer> kv_cache_transfer,
    const KVCacheShape& kv_cache_shape) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  CHECK(kv_caches_.empty()) << "KV caches are already initialized.";

  kv_cache_transfer_ = kv_cache_transfer;

  if (!allocate_kv_cache_storage(kv_cache_shape,
                                 /*use_huge_page_allocator=*/true)) {
    return false;
  }

  if (is_spec_draft_) {
    kv_cache_transfer_->configure_cache_layout(parallel_args_,
                                               context_.get_model_args(),
                                               options_.block_size(),
                                               /*is_spec_draft=*/true,
                                               linear_attention_policy_);
    kv_cache_transfer_->register_kv_cache_spec(
        kv_caches_, kv_cache_shape, dtype_);
  } else {
    kv_cache_transfer_->configure_cache_layout(parallel_args_,
                                               context_.get_model_args(),
                                               options_.block_size(),
                                               /*is_spec_draft=*/false,
                                               linear_attention_policy_);
    kv_cache_transfer_->register_kv_cache(kv_caches_, kv_cache_shape, dtype_);
  }
  // The shared transfer is used by both the target and the draft worker. Only
  // the target owns the layerwise cache, so the draft call keeps the callback
  // installed here instead of replacing it.
  install_prefill_layerwise_push_completion();

  status_ = Status::READY;
  return true;
}
#endif

void WorkerImpl::get_cache_info(uint64_t& cluster_id,
                                std::string& addr,
                                uint16_t& port) {
  cluster_id = 0;
  addr.clear();
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  if (kv_cache_transfer_) {
    kv_cache_transfer_->get_cache_info(cluster_id, addr);
  }
#endif
  port = options_.transfer_listen_port();
}

bool WorkerImpl::link_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports) {
  return worker_rendezvous_->link_cluster(cluster_ids, addrs, ports);
}

bool WorkerImpl::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                                const std::vector<std::string>& addrs,
                                const std::vector<uint16_t>& ports) {
  return worker_rendezvous_->unlink_cluster(cluster_ids, addrs, ports);
}

std::tuple<int64_t, int64_t> WorkerImpl::estimate_kv_cache_capacity() {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  size_t torch_cache = 0;
  size_t torch_largest_block = 0;
  int32_t device_id = device_.index();
  Device::empty_cache(device_id);
#if defined(USE_NPU)
  // get torch's cache memory size
  c10_npu::NPUCachingAllocator::cacheInfo(
      device_id, &torch_cache, &torch_largest_block);
#endif
  const auto available_memory = device_.free_memory();
  const auto total_memory = device_.total_memory();
  DeviceMonitor::get_instance().set_total_memory(device_id, total_memory);
  DeviceMonitor::get_instance().set_weight_memory(
      device_id, total_memory - available_memory - torch_cache);
  return {available_memory + torch_cache, total_memory};
}

int64_t WorkerImpl::cache_budget_bytes() {
  auto [available, total] = estimate_kv_cache_capacity();
  GAUGE_SET(weight_size_in_kilobytes, (total - available) / 1024);
  GAUGE_SET(total_memory_size_in_kilobytes, total / 1024);
  if (options_.max_memory_utilization() < 1.0) {
    available -=
        static_cast<int64_t>(total * (1.0 - options_.max_memory_utilization()));
  }
  if (options_.max_cache_size() > 0) {
    available = std::min(available, options_.max_cache_size());
  }
  return available - options_.max_encoder_cache_size() * 1024 * 1024;
}

KVCacheEstimateOptions WorkerImpl::cache_estimate_options(int64_t bytes) const {
  const ModelArgs& args = context_.get_model_args();
  const KVCacheConfig& config = KVCacheConfig::get_instance();
  KVCacheEstimateOptions estimate;
  estimate.dtype = dtype_;
  estimate.kv_cache_dtype = options_.kv_cache_dtype();
  estimate.indexer_cache_dtype = config.indexer_cache_dtype();
  estimate.cache_size_in_bytes = bytes;
  estimate.block_size = options_.block_size();
  estimate.world_size = parallel_args_.world_size() / parallel_args_.dp_size() /
                        parallel_args_.cp_size();
  CHECK_GT(estimate.world_size, 0);
  const int64_t kv_heads = args.n_kv_heads().value_or(args.n_heads());
  estimate.n_local_kv_heads =
      std::max<int64_t>(1, kv_heads / estimate.world_size);
  if (has_linear_attention_layers(args)) {
    const int64_t head_tp_size = linear_head_tp_size(linear_attention_policy_,
                                                     estimate.world_size,
                                                     parallel_args_.cp_size());
    estimate.n_local_linear_k_heads =
        std::max<int64_t>(1, args.linear_num_key_heads() / head_tp_size);
    estimate.n_local_linear_v_heads =
        std::max<int64_t>(1, args.linear_num_value_heads() / head_tp_size);
  }
  estimate.max_seqs_per_batch = options_.max_seqs_per_batch();
  estimate.max_concurrent_requests =
      ServiceConfig::get_instance().max_concurrent_requests();
  estimate.num_speculative_tokens = options_.num_speculative_tokens();
  estimate.max_tokens_per_batch = options_.max_tokens_per_batch();
  estimate.max_tokens_per_chunk_for_prefill =
      options_.max_tokens_per_chunk_for_prefill();
  estimate.max_linear_state_cache_slots =
      options_.max_linear_state_cache_slots();
  estimate.is_draft_engine = options_.is_draft_engine();
  estimate.enable_chunked_prefill = options_.enable_chunked_prefill();
  estimate.enable_schedule_overlap = options_.enable_schedule_overlap();
  estimate.enable_prefix_cache = options_.enable_prefix_cache();
  estimate.enable_disagg_pd = options_.enable_disagg_pd();
  estimate.instance_role = options_.instance_role();
  estimate.dp_size = parallel_args_.dp_size();
  estimate.enable_dp_fair_token_budget =
      SchedulerConfig::get_instance().enable_dp_fair_token_budget();
  if (!estimate.is_draft_engine) {
    estimate.layerwise_split_size =
        ParallelConfig::get_instance().layerwise_split_size();
    if (options_.backend() == "llm") {
      estimate.prefill_layerwise_num_buffers =
          config.prefill_layerwise_num_buffers();
      estimate.prefill_layerwise_host_memory_bytes =
          config.prefill_layerwise_host_memory_bytes();
      if (estimate.prefill_layerwise_num_buffers > 0) {
        CHECK_LE(estimate.prefill_layerwise_num_buffers, args.n_layers());
        const auto eligibility = build_prefill_layerwise_eligibility(
            options_,
            args.model_type(),
            ModelConfig::get_instance().model_impl());
        CHECK(eligibility.supported()) << eligibility.error().value();
      }
    }
  }
  return estimate;
}

KVCacheCapacity WorkerImpl::profile_cache_capacity() {
  return estimate_model_cache_capacity(
      cache_estimate_options(cache_budget_bytes()));
}

KVCacheCapacity WorkerImpl::estimate_model_cache_capacity(
    const KVCacheEstimateOptions& estimate) const {
  const ModelArgs& args = context_.get_model_args();
  KVCacheCapacity capacity = ::xllm::estimate_kv_cache_capacity(args, estimate);
  const KVCacheConfig& config = KVCacheConfig::get_instance();
  if (!options_.is_draft_engine() && config.decode_dsa_host_memory_gb() > 0) {
#if defined(USE_NPU)
    const auto& parallel = ParallelConfig::get_instance();
    CHECK(options_.instance_role() == InstanceRole::DECODE &&
          options_.enable_disagg_pd() &&
          options_.kv_cache_transfer_mode() == "PUSH")
        << "Decode DSA Host KV requires a Decode rank using PD PUSH: role="
        << options_.instance_role().to_string()
        << ", enable_disagg_pd=" << options_.enable_disagg_pd()
        << ", transfer_mode=" << options_.kv_cache_transfer_mode();
    const std::string& model_impl = ModelConfig::get_instance().model_impl();
    CHECK(ModelConfig::is_python_model_impl(model_impl) &&
          args.model_type() == "glm_moe_dsa" && args.kv_lora_rank() == 512 &&
          args.qk_rope_head_dim() == 64 && args.index_kpool() == 1 &&
          !args.index_kpool_compress() && dtype_ == torch::kBFloat16 &&
          options_.kv_cache_dtype() == "auto" && options_.block_size() == 128)
        << "Decode DSA Host KV requires Python glm_moe_dsa BF16 page128: "
           "model_impl="
        << model_impl << ", model_type=" << args.model_type()
        << ", dtype=" << dtype_
        << ", kv_cache_dtype=" << options_.kv_cache_dtype()
        << ", block_size=" << options_.block_size();
    CHECK(options_.cp_size() == 1 && parallel.kv_split_size_effective() == 1 &&
          parallel.layerwise_split_size() == 1)
        << "Decode DSA Host KV requires unsharded Decode KV: cp_size="
        << options_.cp_size()
        << ", kv_split=" << parallel.kv_split_size_effective()
        << ", layerwise_split=" << parallel.layerwise_split_size();
    CHECK(!options_.enable_sleep_mode() &&
          estimate.prefill_layerwise_num_buffers == 0)
        << "Decode DSA Host KV conflicts with sleep mode or Prefill layerwise "
           "KV: enable_sleep_mode="
        << options_.enable_sleep_mode() << ", prefill_layerwise_num_buffers="
        << estimate.prefill_layerwise_num_buffers;
    CHECK(options_.num_speculative_tokens() == 0 ||
          SpeculativeConfig::draft_manages_own_kv_shape(
              options_.speculative_algorithm()))
        << "Decode DSA Host KV requires an independent draft KV layout.";
    apply_decode_dsa_host_budget(
        capacity,
        config.decode_dsa_host_memory_bytes(),
        runtime::get_dsa_decode_selection_rows(options_));
#else
    LOG(FATAL) << "Decode DSA Host KV requires an NPU build.";
#endif
  }
  return capacity;
}

KVCacheShape WorkerImpl::make_cache_shape(
    const KVCacheCapacity& capacity) const {
  const int64_t tp_size = parallel_args_.world_size() /
                          parallel_args_.dp_size() / parallel_args_.cp_size();
  return KVCacheShape(
      capacity,
      context_.get_model_args(),
      tp_size,
      linear_head_tp_size(
          linear_attention_policy_, tp_size, parallel_args_.cp_size()));
}

CacheBlockCounts WorkerImpl::allocated_hbm_blocks(
    const KVCacheShape& shape) const {
  CacheBlockCounts counts;
  const auto add = [&](BlockType type, int64_t count) {
    if (count > 0) {
      const auto [it, inserted] = counts.try_emplace(type, count);
      CHECK(inserted || it->second == count);
    }
  };
  for (const KVCache& cache : kv_caches_) {
    for (const auto& [role, tensor] :
         cache.get_block_type_tensors(BlockType::KV)) {
      const int64_t pages =
          shape.has_grouped_cache_layout()
              ? 1
              : physical_rows_per_resource(role,
                                           shape.replicated_block_pages(),
                                           /*ssm_checkpoint_stride=*/1);
      CHECK_EQ(tensor.size(0) % pages, 0);
      add(BlockType::KV, tensor.size(0) / pages);
    }
    const auto swa = cache.get_swa_cache();
    if (swa.defined() && swa.numel() > 0) {
      add(BlockType::SWA, swa.size(0));
    }
    const auto conv = cache.get_conv_cache();
    if (conv.defined() && conv.numel() > 0) {
      add(BlockType::LINEAR, conv.size(0));
    }
    const auto tail = cache.get_kpool_tail();
    if (tail.defined() && tail.numel() > 0) {
      add(BlockType::LINEAR, tail.size(0));
    }
  }
  return counts;
}

void WorkerImpl::process_group_test() {
  device_.set_device();

  // create random tensors
  const auto options = torch::dtype(torch::kHalf).device(device_);
  torch::Tensor tensor = torch::randn({10, 10}, options);
  // call allreduce
  parallel_state::reduce(tensor, parallel_args_.process_group_);
  // call allgather
  parallel_state::gather(tensor, parallel_args_.process_group_);
}

ForwardInput WorkerImpl::prepare_inputs(Batch& batch) {
  const uint32_t query_width =
      options_.is_draft_engine()
          ? 1
          : static_cast<uint32_t>(SpeculativeConfig::num_decode_tokens_per_req(
                options_.num_speculative_tokens()));
  return batch.prepare_forward_input(query_width,
                                     /*min_decoding_batch_size=*/0,
                                     context_.get_model_args(),
                                     options_.cp_size(),
                                     options_.speculative_algorithm());
}

bool WorkerImpl::can_prepare_npu_graph_decode_input(
    const ModelInputParams& input_params) const {
#if defined(USE_NPU)
  return !options_.enable_speculative_decode() &&
         ::xllm::ExecutionConfig::get_instance().enable_graph() &&
         ::xllm::ExecutionConfig::get_instance().enable_graph_double_buffer() &&
         enable_schedule_overlap() &&
         (options_.backend() == "llm" || options_.backend() == "vlm") &&
         input_params.meta.batch_forward_type.has_decode();
#else
  (void)input_params;
  return false;
#endif
}

bool WorkerImpl::can_prepare_without_compute_stream_wait(
    const ForwardInput& /*input*/) const {
#if defined(USE_NPU)
  return !options_.enable_speculative_decode() &&
         ::xllm::ExecutionConfig::get_instance().enable_graph() &&
         ::xllm::ExecutionConfig::get_instance().enable_graph_double_buffer() &&
         (options_.backend() == "llm" || options_.backend() == "vlm");
#else
  return false;
#endif
}

bool WorkerImpl::can_skip_npu_graph_decode_sync(
    const ModelInputParams& input_params) const {
#if defined(USE_NPU)
  return can_prepare_npu_graph_decode_input(input_params) &&
         input_params.meta.batch_forward_type.is_decode() &&
         options_.kv_cache_transfer_mode() != "PUSH" &&
         !options_.enable_speculative_decode();
#else
  (void)input_params;
  return false;
#endif
}

folly::SemiFuture<std::tuple<int64_t, int64_t>>
WorkerImpl::estimate_kv_cache_capacity_async() {
  folly::Promise<std::tuple<int64_t, int64_t>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    const auto output = this->estimate_kv_cache_capacity();
    promise.setValue(output);
  });
  return future;
}

void WorkerImpl::synchronize_sampled_tokens_for_schedule_overlap(
    torch::Tensor& tokens,
    const SamplingParameters& sampling_params) {
  if (!enable_schedule_overlap() || options_.cp_size() <= 1 ||
      options_.enable_speculative_decode() ||
      sampling_params.sampling_mode == SamplingMode::GREEDY) {
    return;
  }

  // Each rank replaces the next step's placeholders using its own sample.
  // Stochastic samples use rank-local RNG state, so reach consensus before
  // storing last_step_output_. Only overlap guarantees that every rank samples.
  CHECK(parallel_args_.tp_group_ != nullptr ||
        parallel_args_.cp_group_ != nullptr)
      << "cp_size=" << options_.cp_size()
      << " but no tp/cp broadcast group is available for the "
         "schedule-overlap token consensus";
  // TP then CP selects the cohort's dp_driver output. NPU ATB publishes only
  // the CP group; other backends may alias the two groups.
  speculative_worker::broadcast_tokens_in_group(tokens,
                                                parallel_args_.tp_group_);
  if (parallel_args_.cp_group_ != parallel_args_.tp_group_) {
    speculative_worker::broadcast_tokens_in_group(tokens,
                                                  parallel_args_.cp_group_);
  }
}

void WorkerImpl::update_last_step_output(
    const std::optional<ForwardOutput>& output,
    const std::vector<std::string>& request_ids,
    const std::vector<std::string>& sample_sequence_ids) {
  const bool has_tokens = output.value().sample_output.next_tokens.defined();
  last_step_output_ = std::move(output.value());
  last_step_request_ids_ = request_ids;
  last_step_sample_sequence_ids_ = sample_sequence_ids;
  if (has_tokens) {
    last_step_output_valid_ = true;
  } else {
    if (!::xllm::EPLBConfig::get_instance().enable_eplb() &&
        last_step_output_.json_object_errors.empty() &&
        last_step_output_.failed_request_ids.empty() &&
        last_step_output_.unsafe_request_ids.empty()) {
      last_step_request_ids_.clear();
      last_step_sample_sequence_ids_.clear();
    }
    last_step_output_valid_ = false;
  }
}

bool WorkerImpl::can_use_last_step_output_for_schedule_overlap(
    const ForwardInput& input) const {
  if (!last_step_output_valid_) {
    return false;
  }
  if (input.json_object_states.empty()) {
    return true;
  }
  const auto& request_ids = input.input_params.embedding.request_ids;
  return detail::has_request_id_overlap(request_ids, last_step_request_ids_);
}

ForwardInput WorkerImpl::update_input_by_last_step_output(
    ForwardInput& inputs) {
#if defined(USE_NPU)
  if (can_prepare_npu_graph_decode_input(inputs.input_params)) {
    xllm::kernel::npu::replace_token(
        inputs.token_ids,
        last_step_output_.sample_output.next_tokens,
        /*synchronize_stream=*/false);
    inputs.input_params.graph.input_tokens_override = inputs.token_ids;
    return inputs;
  }
  xllm::kernel::npu::replace_token(inputs.token_ids,
                                   last_step_output_.sample_output.next_tokens,
                                   /*synchronize_stream=*/true);
#elif defined(USE_MUSA)
  xllm::kernel::musa::replace_token(inputs.token_ids,
                                    last_step_output_.sample_output.next_tokens,
                                    /*synchronize_stream=*/false);
#elif defined(USE_MLU)
  kernel::mlu::bangc::replace_token(
      inputs.token_ids, last_step_output_.sample_output.next_tokens);
#else
  auto& flatten_tokens = inputs.token_ids;
  auto neg_mask = (flatten_tokens < 0);
  auto clamped_neg_indices = torch::clamp(-flatten_tokens, 0);
  auto replacement = last_step_output_.sample_output.next_tokens.index(
      {clamped_neg_indices - 1});
  inputs.token_ids = torch::where(neg_mask, replacement, flatten_tokens);
#endif
  return inputs;
}

bool WorkerImpl::owns_recurrent_cache() const {
  return has_request_state_cache();
}

void WorkerImpl::prepare_linear_state_cache(ModelInputParams& params) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
  if (!owns_recurrent_cache()) {
    return;
  }

  const bool is_prefill = params.meta.batch_forward_type.no_decode();
  bool reads_distinct_state = false;
#if defined(USE_NPU)
  const ModelArgs& args = context_.get_model_args();
  const bool is_python_model = ModelConfig::is_python_model_impl(
      ModelConfig::get_instance().model_impl());
  const bool is_qwen_target = is_qwen3_5_target_model_type(args.model_type());
  reads_distinct_state =
      (is_python_model && is_glm5_next_target_model(args) &&
       params.meta.batch_forward_type.no_decode() && !params.is_spec_verify) ||
      is_qwen_target;
#elif defined(USE_MLU)
  const auto& args = context_.get_model_args();
  reads_distinct_state =
      args.model_type() == "qwen4_exp" ||
      (is_glm5_next_target_model(args) && is_prefill && !params.is_spec_verify);
#endif
  if (is_prefill && params.meta.requires_host_restore) {
    CHECK(hierarchy_kv_cache_transfer_ != nullptr)
        << "Missing Host restore manager at batch_id=" << params.meta.batch_id;
    hierarchy_kv_cache_transfer_->set_layer_synchronizer(params);
  }
  if (is_prefill && params.parallel.layer_wise_load_synchronizer != nullptr) {
    CHECK(params.synchronize_all_layers())
        << "failed to wait for Host cache load before LINEAR state restore";
  }
  const std::vector<int32_t>& write_ids = params.embedding.linear_state_ids;
  const std::vector<int32_t>& read_ids = params.embedding.linear_state_read_ids;
  const int32_t kernel_dim = context_.get_model_args().linear_conv_kernel_dim();
  const int64_t conv_history_len =
      kernel_dim > 1 ? static_cast<int64_t>(kernel_dim - 1) : 0;
  std::vector<int32_t> accepted_rows;
  // An empty DP/EP shard gets a fabricated linear-state row that carries
  // accepted-token counts without any host write id, so there is nothing to
  // restore and no row for the counts to line up with.
  if (!reads_distinct_state && !write_ids.empty()) {
    accepted_rows.assign(write_ids.size(), 0);
    if (!params.num_accepted_tokens_host.empty()) {
      CHECK_EQ(params.num_accepted_tokens_host.size(), write_ids.size())
          << "accepted token counts must match linear-state rows";
      for (size_t row = 0; row < write_ids.size(); ++row) {
        accepted_rows[row] =
            static_cast<int32_t>(params.num_accepted_tokens_host[row] - 1);
      }
    }
  }
  // TODO: need remove when all device support none D2D
  restore_linear_state_slots(kv_caches_,
                             write_ids,
                             read_ids,
                             params.linear_state_validity_mask,
                             reads_distinct_state,
                             accepted_rows,
                             conv_history_len);
#if defined(USE_NPU)
  if (!reads_distinct_state) {
    // Restore has copied the source state into the live slot. Kernels now
    // read that slot; keep the original host ids for cache bookkeeping.
    params.embedding.linear_state_read_indices =
        params.embedding.linear_state_indices;
  }
#endif
#endif
}

std::optional<ForwardOutput> WorkerImpl::step_for_schedule_overlap(
    ForwardInput& input) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
  if (owns_recurrent_cache()) {
    c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
    CHECK(compute_stream_->wait_event(input.metadata_ready_event))
        << "failed to wait input metadata ready event on compute stream";
    prepare_linear_state_cache(input.input_params);
    return step(input);
  }
#endif
  return step(input);
}

ForwardInput WorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
    ForwardInput& input) {
  advance_json_object_states(input);
  sanitize_json_object_error_inputs(input);
  return update_input_by_last_step_output(input);
}

void WorkerImpl::advance_json_object_states(ForwardInput& input) {
  if (input.json_object_states.empty()) {
    return;
  }
  CHECK_EQ(input.sample_sequence_ids.size(), input.json_object_states.size())
      << "JSON grammar states must align with sampled sequence ids";
  CHECK_EQ(input.sample_prior_output_rows.size(),
           input.json_object_states.size())
      << "JSON grammar states must align with prior output rows";

  const bool has_prior_output =
      last_step_output_valid_ &&
      last_step_output_.sample_output.next_tokens.defined();
  torch::Tensor next_tokens;
  if (has_prior_output) {
    CHECK(compute_stream_ != nullptr)
        << "JSON grammar overlap update requires a compute stream";
    c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
    if (last_step_output_.ready_event != nullptr) {
      if (last_step_output_.requires_host_retirement &&
          last_step_output_.sample_output.next_tokens.device().is_cpu()) {
        CHECK(last_step_output_.ready_event->synchronize())
            << "failed to wait for accepted-token D2H before JSON grammar "
               "update";
      } else {
        CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
            << "failed to wait for last-step output before JSON grammar update";
      }
    }
    next_tokens =
        safe_to(last_step_output_.sample_output.next_tokens,
                torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU),
                /*non_blocking=*/false);
    CHECK(next_tokens.dim() == 1 || next_tokens.dim() == 2)
        << "overlap JSON token output must be 1-D or 2-D, got "
        << next_tokens.sizes();
  }

  bool expects_prior_output = false;
  for (size_t state_idx = 0; state_idx < input.json_object_states.size();
       ++state_idx) {
    if (input.json_object_states[state_idx].initialized() &&
        input.sample_prior_output_rows[state_idx] >= 0) {
      expects_prior_output = true;
      break;
    }
  }
  if (has_prior_output &&
      (!last_step_sample_sequence_ids_.empty() || expects_prior_output)) {
    CHECK_EQ(last_step_sample_sequence_ids_.size(),
             static_cast<size_t>(next_tokens.size(0)))
        << "last-step sampled request ids must align with output rows";
  }

  std::vector<int32_t> output_rows;
  std::vector<JsonObjectOutputError> output_errors;
  std::string row_error;
  const std::vector<std::string> empty_sample_sequence_ids;
  const std::vector<std::string>& prior_sample_sequence_ids =
      has_prior_output ? last_step_sample_sequence_ids_
                       : empty_sample_sequence_ids;
  CHECK(detail::resolve_json_object_output_rows(input.json_object_states,
                                                input.sample_sequence_ids,
                                                input.sample_prior_output_rows,
                                                prior_sample_sequence_ids,
                                                &output_rows,
                                                &output_errors,
                                                &row_error))
      << row_error;

  for (const JsonObjectOutputError& output_error : output_errors) {
    LOG(ERROR) << "JSON overlap row mismatch: sequence_id="
               << output_error.sample_sequence_id
               << ", error=" << output_error.message;
    input.json_object_errors.emplace_back(output_error);
  }

  for (size_t state_idx = 0; state_idx < input.json_object_states.size();
       ++state_idx) {
    ConstraintState& state = input.json_object_states[state_idx];
    if (!state.initialized()) {
      continue;
    }

    const std::string& sequence_id = input.sample_sequence_ids[state_idx];
    const int32_t output_idx = output_rows[state_idx];
    if (output_idx == detail::kInvalidJsonObjectOutputRow) {
      state = ConstraintState();
      continue;
    }
    if (output_idx == detail::kNoPriorJsonObjectOutputRow) {
      continue;
    }
    CHECK(has_prior_output);
    CHECK_GE(output_idx, 0);
    CHECK_LT(output_idx, next_tokens.size(0));
    // Schedule overlap may prepare the next step after the previous row has
    // already consumed its stop token. Keep the terminated matcher intact and
    // never advance it into XGrammar's fatal post-stop state.
    if (state.is_terminated()) {
      continue;
    }
    if (next_tokens.dim() == 1) {
      const int32_t token_id =
          static_cast<int32_t>(next_tokens[output_idx].item<int64_t>());
      if (token_id >= 0) {
        if (!state.can_accept(token_id)) {
          const ConstraintSnapshot snapshot = state.snapshot();
          LOG(ERROR)
              << "last-step token violates json_object grammar, sequence_id="
              << sequence_id << ", output_row=" << output_idx
              << ", token_offset=0, token_id=" << token_id
              << ", committed_tokens=" << snapshot.token_ids.size()
              << ", state_fingerprint=" << state.fingerprint();
          input.json_object_errors.push_back(
              {sequence_id, "prior token violates json_object grammar"});
          state = ConstraintState();
          continue;
        }
        CHECK(state.advance(token_id, HaltPolicy::IGNORE));
      }
      continue;
    }

    const torch::Tensor output_row = next_tokens[output_idx];
    for (int64_t token_idx = 0; token_idx < output_row.numel(); ++token_idx) {
      if (state.is_terminated()) {
        break;
      }
      const int32_t token_id =
          static_cast<int32_t>(output_row[token_idx].item<int64_t>());
      if (token_id < 0) {
        break;
      }
      if (!state.can_accept(token_id)) {
        const ConstraintSnapshot snapshot = state.snapshot();
        LOG(ERROR)
            << "last-step token violates json_object grammar, sequence_id="
            << sequence_id << ", output_row=" << output_idx
            << ", token_offset=" << token_idx << ", token_id=" << token_id
            << ", committed_tokens=" << snapshot.token_ids.size()
            << ", state_fingerprint=" << state.fingerprint();
        input.json_object_errors.push_back(
            {sequence_id, "prior token violates json_object grammar"});
        state = ConstraintState();
        break;
      }
      CHECK(state.advance(token_id, HaltPolicy::IGNORE));
    }
  }
  install_filter_bitmask(
      input.sampling_params, input.json_object_states, device_);
}

void WorkerImpl::sanitize_json_object_error_inputs(ForwardInput& input) {
  std::string error;
  CHECK(detail::sanitize_json_object_error_token_ids(
      &input.token_ids,
      input.sample_sequence_ids,
      input.sample_prior_output_rows,
      input.json_object_errors,
      &error))
      << error;
}

bool WorkerImpl::model_supports_model_cp() const {
  if (model_cp_capable_computed_) {
    return model_cp_capable_;
  }
  model_cp_capable_computed_ = true;
  std::string resolved_name;
  std::string error_message;
  if (!resolve_model_registration_name(context_.get_model_args().model_type(),
                                       &resolved_name,
                                       &error_message)) {
    model_cp_capable_ = false;
    return false;
  }
  model_cp_capable_ = is_npu_model_cp_capable(resolved_name);
  return model_cp_capable_;
}

#if defined(USE_NPU)
const CpPlanRuntimeConfig& WorkerImpl::npu_cp_plan_runtime_config() const {
  if (npu_cp_runtime_config_computed_) {
    return npu_cp_runtime_config_;
  }
  CpPlanRuntimeConfig cfg;
  // NpuCpPlan is the ATB-side CP substrate: it emits cp_ep_meta for ATB graph
  // nodes and reads attn tp/cp widths out of MappingNPU's json, which only the
  // ATB branch populates. TORCH models (deepseek_v4) own their CP split inside
  // the model, so the worker must not shard a second time here -- and must not
  // reach the mapping CHECK below with an empty mapping.
  cfg.enabled =
      parallel_args_.cp_size() > 1 && Platform::uses_model_cp_sharding() &&
      ::xllm::KernelConfig::get_instance().npu_kernel_backend() == "ATB" &&
      owns_npu_parallel_input_prepare() && model_supports_model_cp();
  cfg.has_prefix_slots =
      KVCacheConfig::get_instance().enable_prefix_cache() ||
      SchedulerConfig::get_instance().enable_chunked_prefill();
  if (cfg.enabled) {
    const nlohmann::json& mapping = context_.get_parallel_args().mapping_data();
    CHECK(!mapping.empty()) << "NPU CP plan requires parallel mapping data";
    cfg.cp_group = parallel_args_.cp_group_;
    CpPlanConfig& plan_config = cfg.plan_config;
    plan_config.cp_size = parallel_args_.cp_size();
    plan_config.cp_rank = parallel_args_.cp_rank();
    plan_config.block_size = options_.block_size();
    plan_config.kv_split_size = parallel_args_.kv_split_size_effective();
    plan_config.kv_split_rank = parallel_args_.kv_split_rank();
    plan_config.attention_tp_size = mapping["attnTpSize"].get<int32_t>();
    plan_config.attention_tp_rank = mapping["attnTp"]["rank"].get<int32_t>();
    plan_config.attention_cp_size = mapping["attnCpSize"].get<int32_t>();
    plan_config.attention_cp_group_size =
        static_cast<int32_t>(mapping["attnCp"]["rankIds"].size());
    plan_config.moe_ep_size =
        mapping.contains("moeEpSize") ? mapping["moeEpSize"].get<int32_t>() : 1;
    plan_config.expert_parallel_degree =
        EPLBConfig::get_instance().expert_parallel_degree();
    plan_config.num_experts_per_token =
        context_.get_model_args().num_experts_per_tok();
    // CP only runs on prefill (decode is filtered in prepare()).
    plan_config.is_prefill = true;
    plan_config.device = device_;
    plan_config.dtype = dtype_;
  }
  npu_cp_runtime_config_ = std::move(cfg);
  npu_cp_runtime_config_computed_ = true;
  return npu_cp_runtime_config_;
}
#endif

#if defined(USE_NPU)
bool WorkerImpl::uses_npu_dp_ep_padding() const {
  // Python models build their token layouts from host DP counts. They do not
  // consume the ATB padding tensors, whose pageable uploads can serialize
  // preparation with the preceding speculative forward.
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl())) {
    return false;
  }
  const ParallelArgs& parallel_args = context_.get_parallel_args();
  if (context_.get_optimization_config().deepseek_v4_decode_mc2_capacity > 0) {
    // Native V4 attention uses runtime token metadata instead of ATB padding.
    return false;
  }
  return !parallel_args.mapping_data().empty() &&
         parallel_args.cp_size() <= 1 &&
         (parallel_args.dp_size() > 1 || parallel_args.ep_size() > 1);
}

void WorkerImpl::prepare_dp_ep_padding(ModelInputParams& input_params) {
  if (!uses_npu_dp_ep_padding()) {
    return;
  }

  const std::vector<int32_t>& token_sizes =
      input_params.parallel.dp_global_token_nums;
  const std::vector<int32_t>& raw_token_sizes =
      input_params.parallel.raw_dp_global_token_nums;
  const bool is_prefill = input_params.meta.batch_forward_type.no_decode();
  const bool use_draft_decode_cache = options_.is_draft_engine() && !is_prefill;
  if (use_draft_decode_cache) {
    const DpEpPaddingData* cached =
        draft_dp_ep_padding_cache_.find(token_sizes, raw_token_sizes);
    if (cached != nullptr) {
      input_params.parallel.dp_ep_padding_data = *cached;
      return;
    }
  }

  const bool speculative_target_graph_decode =
      input_params.meta.batch_forward_type.is_decode() &&
      options_.enable_graph() && options_.enable_speculative_decode() &&
      !options_.is_draft_engine() && token_sizes.size() > 1 &&
      input_params.parallel.dp_is_decode.size() == token_sizes.size() &&
      std::all_of(input_params.parallel.dp_is_decode.begin(),
                  input_params.parallel.dp_is_decode.end(),
                  [](int32_t is_decode) { return is_decode != 0; });
  bool use_graph_padding = false;
  int32_t graph_token_size = 0;
  if (speculative_target_graph_decode) {
    const int32_t max_token_size =
        *std::max_element(token_sizes.begin(), token_sizes.end());
    const auto& execution_config = ExecutionConfig::get_instance();
    const bool no_padding =
        execution_config.enable_graph_mode_decode_no_padding();
    const uint32_t query_width =
        static_cast<uint32_t>(SpeculativeConfig::num_decode_tokens_per_req(
            options_.num_speculative_tokens()));
    const uint32_t max_local_batch_size =
        static_cast<uint32_t>(max_token_size) / query_width;
    const uint32_t batch_limit = static_cast<uint32_t>(std::max<int32_t>(
        1, execution_config.acl_graph_decode_batch_size_limit()));
    // Eager fallback needs the original per-rank layout. Graph padding would
    // make the expert gather indices describe query rows that were not run.
    const ModelArgs& args = context_.get_model_args();
    if (npu::is_acl_graph_decode_shape_supported(
            args.n_layers(),
            input_params.meta.kv_max_seq_len,
            args.max_position_embeddings(),
            max_local_batch_size,
            batch_limit) &&
        (!no_padding ||
         npu::is_acl_graph_decode_token_capture_allowed(
             static_cast<uint32_t>(max_token_size),
             query_width,
             options_.max_seqs_per_batch(),
             execution_config.acl_graph_decode_batch_size_limit(),
             options_.dp_size(),
             input_params.meta.is_graph_warmup))) {
      graph_token_size =
          static_cast<int32_t>(runtime::get_decode_graph_token_bucket(
              max_token_size, no_padding, target_graph_capture_sizes_));
    }
    use_graph_padding = graph_token_size > 0 &&
                        std::any_of(token_sizes.begin(),
                                    token_sizes.end(),
                                    [graph_token_size](int32_t token_count) {
                                      return token_count != graph_token_size;
                                    });
  }
  std::vector<int32_t> graph_padded_token_sizes;
  const std::vector<int32_t>* padded_token_sizes = &token_sizes;
  if (use_graph_padding) {
    graph_padded_token_sizes = runtime::get_decode_graph_dp_token_counts(
        token_sizes, graph_token_size);
    padded_token_sizes = &graph_padded_token_sizes;
  }

  const std::vector<int32_t>& effective_raw_token_sizes =
      raw_token_sizes.empty() ? token_sizes : raw_token_sizes;

  torch::Tensor token_size_per_dp_group =
      torch::tensor(*padded_token_sizes,
                    torch::TensorOptions()
                        .device(torch::kCPU)
                        .dtype(torch::kInt32)
                        .pinned_memory(true));
  torch::Tensor raw_token_size_per_dp_group =
      raw_token_sizes.empty() && !use_graph_padding
          ? torch::Tensor()
          : torch::tensor(effective_raw_token_sizes,
                          torch::TensorOptions()
                              .device(torch::kCPU)
                              .dtype(torch::kInt32)
                              .pinned_memory(true));
  DpEpPadding dp_ep_padding(token_size_per_dp_group,
                            raw_token_size_per_dp_group,
                            context_.get_model_args().num_experts_per_tok(),
                            context_.get_parallel_args().mapping_data(),
                            device_,
                            dtype_,
                            is_prefill);
  DpEpPaddingData data = dp_ep_padding.build();
  input_params.parallel.dp_ep_padding_data = data;
  if (use_draft_decode_cache) {
    draft_dp_ep_padding_cache_.insert(token_sizes, raw_token_sizes, data);
  }
}

void WorkerImpl::prepare_dp_ep_padding_on_stream(ModelInputParams& input_params,
                                                 Stream& prepare_stream) {
  if (!uses_npu_dp_ep_padding()) {
    return;
  }
  std::optional<std::unique_lock<std::mutex>> lock_guard;
  if (::xllm::ExecutionConfig::get_instance().enable_graph()) {
    auto& capture_lock =
        ::xllm::npu::DeviceCaptureLock::get_instance().get_lock(
            device_.index());
    lock_guard.emplace(capture_lock);
  }
  c10::StreamGuard stream_guard = prepare_stream.set_stream_guard();
  prepare_dp_ep_padding(input_params);
}
#endif

void WorkerImpl::prepare_work_before_execute(const ForwardInput& input,
                                             ForwardInput& processed_input) {
  prepare_work_before_execute_on_stream(
      input, processed_input, *prepare_stream_);
}

std::optional<ForwardOutput> WorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& /*input*/,
    Stream& /*compute_stream*/) {
  LOG(FATAL) << "execute_no_sync_on_stream is not supported by this worker";
  return std::nullopt;
}

void WorkerImpl::prepare_work_before_execute_on_stream(
    const ForwardInput& input,
    ForwardInput& processed_input,
    Stream& prepare_stream,
    bool record_ready_event,
    bool wait_for_compute,
    bool restore_request_state) {
  const bool is_draft_worker = options_.is_draft_engine() || is_spec_draft_;
  if (!is_draft_worker && !input.json_object_state_snapshots.empty()) {
    // Only enabled snapshots (restorable to fresh machines) need the copy +
    // restore round-trip. Pure non-builtin batches carry only disabled
    // entries because their rows ride the live channel, so skip the per-step
    // ForwardInput copy and let the live states flow through unchanged. An
    // arrival with empty states (SHM/RPC transport) always takes the restore
    // path so row alignment and the cross-process refusal inside the restore
    // stay enforced.
    const bool has_enabled_snapshot =
        std::any_of(input.json_object_state_snapshots.begin(),
                    input.json_object_state_snapshots.end(),
                    [](const JsonObjectGrammarSnapshot& snapshot) {
                      return snapshot.enabled;
                    });
    if (has_enabled_snapshot || expanded_speculative_validation(input) ||
        input.json_object_states.empty()) {
      ForwardInput restored_input = input;
      restore_json_object_states(restored_input);
      prepare_work_before_execute_on_stream(restored_input,
                                            processed_input,
                                            prepare_stream,
                                            record_ready_event,
                                            wait_for_compute,
                                            restore_request_state);
      return;
    }
  }
#if defined(USE_NPU)
  // Without device_capture_lock, ACL graph capture will be interrupted by the
  // synchronization H2D of data update streams asynchronously scheduled by
  // other threads, even if the capture and synchronization streams are not
  // the same, and even if capture_mode is set to
  // ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL.
  // The possible reason is that ACL graph capture may use additional
  // auxiliary streams, and these auxiliary streams might be the same as the
  // asynchronously scheduled data update streams.

  std::optional<std::unique_lock<std::mutex>> lock_guard;
  if (::xllm::ExecutionConfig::get_instance().enable_graph()) {
    auto& capture_lock =
        ::xllm::npu::DeviceCaptureLock::get_instance().get_lock(
            device_.index());
    lock_guard.emplace(capture_lock);
  }
#endif
  c10::StreamGuard stream_guard = prepare_stream.set_stream_guard();
  CHECK(prepare_stream.wait_event(input.metadata_ready_event))
      << "failed to wait input metadata ready event on worker prepare stream";

#if defined(USE_NPU)
  const bool upload_packed_input =
      !input.device_tensors_ready && input.input_host_buffer_has_layout &&
      ::xllm::ExecutionConfig::get_instance().use_contiguous_input_buffer();
  if (upload_packed_input) {
    // Each unpack owns fresh pinned staging and device storage. Upload it once
    // before inspecting the decoded host fields; no previous compute consumer
    // uses these new buffers. Shared-state updates below retain their wait.
    CHECK(detail::unpack_from_input_host_buffer(
        input,
        device_,
        dtype_,
        processed_input,
        /*materialize_device_buffer=*/true,
        /*non_blocking_device_upload=*/true));
    CHECK(processed_input.device_tensors_ready);
  }
  const ForwardInput& preparation_input =
      upload_packed_input ? processed_input : input;
#else
  const ForwardInput& preparation_input = input;
#endif
  if (wait_for_compute && enable_schedule_overlap() &&
      !can_prepare_without_compute_stream_wait(preparation_input) &&
      compute_stream_) {
    // MTP updates reuse shared prepare/compute streams and need this ordering;
    // graph double buffering or an explicitly enabled speculative prelaunch
    // path must provide independent input buffers before skipping this wait.
    prepare_stream.wait_stream(*compute_stream_);
  }

  auto prepare_device_on_stream = [&]() {
#if defined(USE_NPU)
    if (!upload_packed_input) {
      processed_input = input.to(device_, dtype_);
    }
#else
    processed_input = input.to(device_, dtype_);
#endif
    // Ordinary preparation has already decoded packed item identities. Bind
    // here to avoid a second host unpack and to keep any concatenation on the
    // prepare stream, covered by the input metadata ready event below.
    attach_received_embeddings(processed_input);
    if (is_draft_worker) {
      processed_input.json_object_states.clear();
      processed_input.json_object_state_snapshots.clear();
      processed_input.json_object_invalid_draft.clear();
      processed_input.sampling_params.filter_mask = torch::Tensor();
      processed_input.sampling_params.filter_bitmask = torch::Tensor();
      if (processed_input.input_params.sampling.has_value()) {
        auto& draft_sampling_params =
            processed_input.input_params.sampling->parameters;
        draft_sampling_params.filter_mask = torch::Tensor();
        draft_sampling_params.filter_bitmask = torch::Tensor();
      }
    } else if (processed_input.json_object_states.empty() &&
               !processed_input.json_object_state_snapshots.empty()) {
      restore_json_object_states(processed_input);
    }
    ensure_forward_input_device_tensors(processed_input, device_);

    auto& input_params = processed_input.input_params;
#if defined(USE_MLU)
    input_params.attention.host.positions = processed_input.positions_host;
#endif
    bool empty_shard = input_params.meta.num_sequences == 0 &&
                       (!processed_input.token_ids.defined() ||
                        processed_input.token_ids.numel() == 0);
    const int32_t dummy_token_count =
        context_.get_model_args().dummy_token_count();
    const bool idle_block_input =
        input_params.meta.num_sequences == 0 && dummy_token_count > 1;
    const bool need_fake_input_for_empty_shard =
        (empty_shard || idle_block_input) &&
        !input_params.meta.batch_forward_type.is_empty() &&
        ((context_.get_parallel_args().dp_size() > 1 ||
          context_.get_parallel_args().ep_size() > 1 ||
          !context_.get_parallel_args().mapping_data().empty()));
    if (need_fake_input_for_empty_shard) {
      auto token_options = processed_input.token_ids.defined()
                               ? processed_input.token_ids.options()
                               : torch::TensorOptions().dtype(torch::kInt32);
      auto position_options = processed_input.positions.defined()
                                  ? processed_input.positions.options()
                                  : torch::TensorOptions().dtype(torch::kInt32);
      processed_input.token_ids =
          torch::ones({dummy_token_count}, token_options.device(device_));
      processed_input.positions =
          torch::arange(dummy_token_count, position_options.device(device_));
#if defined(USE_MLU)
      input_params.attention.host.positions = torch::arange(
          dummy_token_count, position_options.device(torch::kCPU));
#endif
      input_params.embedding.linear_state_indices =
          torch::zeros({1}, token_options.dtype(torch::kInt32).device(device_));
      if (!options_.is_draft_engine() &&
          options_.num_speculative_tokens() > 0 &&
          has_linear_attention_layers(context_.get_model_args())) {
        input_params.num_accepted_tokens_host = {1};
        input_params.num_accepted_tokens =
            torch::ones_like(input_params.embedding.linear_state_indices);
      }
      input_params.execution_batch.num_tokens = dummy_token_count;
      if (idle_block_input) {
        apply_idle_block_dummy_input(input_params, dummy_token_count, device_);
      }
      empty_shard = false;
    }
    if (empty_shard) {
      return;
    }

    input_params.embedding.input_token_ids_host =
        processed_input.token_ids_host;

    apply_kv_block_swaps(input_params);

#if defined(USE_NPU)
    // Python spec-verify uses paged MLA directly. The ATB prefix-cache
    // history/ring scratch is neither exported to Python nor read by its
    // attention backend. Building it forces scalar/length D2H reads and
    // prevents metadata preparation from overlapping the pending draft.
    const bool python_spec_verify =
        input_params.is_spec_verify &&
        ModelConfig::is_python_model_impl(
            ModelConfig::get_instance().model_impl());
    if (context_.get_model_args().enable_mla() &&
        input_params.meta.batch_forward_type.is_chunked_prefill() &&
        !python_spec_verify) {
      prepare_mla_prefixcache_inputs(input_params);
    }

    if (owns_npu_parallel_input_prepare()) {
      prepare_dp_ep_padding(processed_input.input_params);
    }
    if (::xllm::EPLBConfig::get_instance().enable_eplb() &&
        expert_load_data_.defined()) {
      // Python/TORCH models do not require the NPU mapping metadata used by
      // prepare_dp_ep_padding(), but they still need this worker-local EPLB
      // buffer to record routed expert loads.
      processed_input.input_params.expert.expert_load_data = expert_load_data_;
    }
#endif

#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_CUDA) || \
    defined(USE_MUSA)
    // SpeculativeWorkerImpl carries the target model context but delegates
    // target/draft execution to its inner workers and therefore owns no KV
    // cache itself.  In particular, a Qwen3.5/3.8 target advertises linear
    // attention while the outer DFlash worker's kv_caches_ is empty.  Let the
    // inner target worker (which owns the recurrent cache) perform preparation
    // and restore; attempting it here would treat target cache operations as
    // draft operations and fail discover_num_slots().
    if (has_request_state_cache()) {
      prepare_input_params_for_linear_attention(input_params);
      if (restore_request_state && !enable_schedule_overlap()) {
        prepare_linear_state_cache(input_params);
      }
    }
#endif

#if defined(USE_NPU)
    // CP prepare after global attention-meta consumers.
    processed_input.input_params.parallel.cp_plan.prepare(
        processed_input, npu_cp_plan_runtime_config());

    // Expose the existing sampler's row selection to Python MTP. Top-k
    // tensors and their iteration lifetime stay entirely in the executor.
    const ModelArgs& model_args = context_.get_model_args();
    if (options_.is_draft_engine() &&
        layer::is_mtp_dsa_topk_reuse_enabled(model_args) &&
        ModelConfig::is_python_model_impl(context_.get_model_impl())) {
      ModelSamplingInput sampling;
      sampling.parameters = processed_input.sampling_params;
      input_params.sampling = std::move(sampling);
    }

    ProcessGroup* dcp_group = parallel_args_.dcp_group_;
    if (dcp_group != nullptr) {
      const KVShardLayout layout(
          options_.block_size(), dcp_group->world_size(), dcp_group->rank());
      input_params.attention.device.new_cache_slots =
          layer::localize_kv_shard_slots(
              input_params.attention.device.new_cache_slots, layout);
    }

    if (can_prepare_npu_graph_decode_input(input_params)) {
      model_executor_->prepare_graph_input(processed_input.token_ids,
                                           processed_input.positions,
                                           kv_caches_,
                                           processed_input.input_params);
    }

#endif
  };

  prepare_device_on_stream();

  if (record_ready_event) {
    processed_input.metadata_ready_event =
        prepare_stream.record_event_or_sync();
  } else {
    processed_input.metadata_ready_event.reset();
  }
}

bool WorkerImpl::expanded_speculative_validation(
    const ForwardInput& input) const {
  // A block-diffusion target verification input carries per-position states
  // already expanded to batch x (num_speculative_tokens + 1) rows; both the
  // prepare entry and the restore entry must judge the same ForwardInput
  // with this single predicate, so an algorithm or arity change cannot make
  // one side accept what the other rejects.
  return SpeculativeConfig::is_block_diffusion_algorithm(
             options_.speculative_algorithm()) &&
         input.json_object_states.size() ==
             input.json_object_state_snapshots.size() *
                 static_cast<size_t>(options_.num_speculative_tokens() + 1);
}

void WorkerImpl::restore_json_object_states(ForwardInput& input) {
  if (input.json_object_state_snapshots.empty()) {
    return;
  }
  if (options_.is_draft_engine() || is_spec_draft_) {
    input.json_object_state_snapshots.clear();
    return;
  }
  // DFlash2/DSpark target verification expands each sequence-level snapshot
  // into anchor + num_speculative_tokens per-position states before calling
  // the target worker. Those states are already restored and replayed by
  // prepare_json_validation_states; do not reject the intentional row-count
  // difference or restore the sequence snapshot over the expanded states.
  // The predicate is shared with prepare_work_before_execute_on_stream: the
  // prepare side decides whether this input takes the restore path, this
  // side decides whether the already-expanded rows skip sequence restore -
  // both entries must judge the same ForwardInput identically.
  if (expanded_speculative_validation(input)) {
    input.json_object_state_snapshots.clear();
    return;
  }
  CHECK(tokenizer_ != nullptr)
      << "JSON object state restoration requires a worker tokenizer";
  // SHM/RPC arrival has only snapshots (ConstraintState is not serializable),
  // so states may be empty there; when states are present they must be
  // row-aligned with the snapshots for the non-builtin fallback below.
  CHECK(input.json_object_states.empty() ||
        input.json_object_states.size() ==
            input.json_object_state_snapshots.size())
      << "constraint states and spec snapshots must be row-aligned when states "
         "are present";

  std::vector<ConstraintState> states;
  states.reserve(input.json_object_state_snapshots.size());
  // A row whose constraint cannot be restored decodes this step under an
  // all-deny mask instead of an unconstrained one: the request still fails
  // through the error channel, but the failing step itself cannot sample
  // outside the (unknown) grammar.
  const int64_t model_vocab = context_.get_model_args().vocab_size();
  const std::shared_ptr<DenyConstraintMachine> deny_machine = wrap_deny_machine(
      model_vocab > 0 ? (static_cast<size_t>(model_vocab) + 31U) / 32U : 0U);
  // Reuse the stateless machine per grammar instead of re-wrapping per row.
  std::unordered_map<const JsonObjectGrammar*,
                     std::shared_ptr<BuiltinJsonConstraintMachine>>
      machine_cache;
  for (size_t row = 0; row < input.json_object_state_snapshots.size(); ++row) {
    const auto& snapshot = input.json_object_state_snapshots[row];
    const std::string row_sequence_id =
        row < input.sample_sequence_ids.size()
            ? input.sample_sequence_ids[row]
            : "<row " + std::to_string(row) + ">";
    // A bad or unrepresentable snapshot is a request-level failure, not an
    // engine fault: report the row through the error channel (the request
    // fails at output time) and decode it unconstrained, instead of aborting
    // the whole engine with a CHECK/FATAL.
    const auto fail_row = [&](const std::string& message) {
      LOG(ERROR) << "JSON object state restore failed: sequence_id="
                 << row_sequence_id << ", error=" << message;
      input.json_object_errors.emplace_back(
          JsonObjectOutputError{row_sequence_id, message});
      states.push_back(deny_machine->initial_state(false));
    };
    if (!snapshot.enabled) {
      // An empty snapshot means either a genuinely unconstrained row or a
      // row from a backend that does not serialize spec snapshots.
      // Backends whose snapshots round-trip the matcher (builtin's matcher
      // snapshots, xgrammar's per-request grammar_spec restored below)
      // never take this branch with a live constraint. For a backend
      // without spec-snapshot support, keep the builder's live state: the
      // row arrives with the machine already installed.
      // initialized() implies a machine (the ConstraintState constructor
      // rejects a payload without one), so the dereference below is safe.
      const bool non_builtin_initialized =
          row < input.json_object_states.size() &&
          input.json_object_states[row].initialized() &&
          !input.json_object_states[row].machine()->supports_spec_snapshot();
      if (!non_builtin_initialized && snapshot.constrained_without_snapshot) {
        // The builder marked this row as carrying a live constraint it could
        // not serialize. With no live state to preserve (a cross-process
        // arrival, where states do not transport), decoding the row
        // unconstrained would silently drop the constraint. Fail THIS request
        // through the error channel rather than terminating the worker: the
        // condition is reachable from ordinary request traffic whenever a
        // backend without spec-snapshot support meets PD/transport.
        fail_row(
            "constrained row arrived without a serializable snapshot or a "
            "live state (the backend does not support spec snapshots)");
        continue;
      }
      if (non_builtin_initialized) {
        states.push_back(input.json_object_states[row]);
      } else {
        states.emplace_back();
      }
      continue;
    }

    // Null means no per-request grammar; a non-null spec whose source is
    // empty cannot come from a compiled machine, so treat it like the
    // builtin rows below rather than feeding the cache an invalid spec.
    if (snapshot.grammar_spec != nullptr && !snapshot.grammar_spec->empty()) {
#if defined(USE_XGRAMMAR)
      // Per-request grammar (xgrammar): rebuild the machine from the
      // spec, replay the committed history, and keep the frozen flag.
      XGrammarMachineCache* cache = nullptr;
      {
        // Publish the cache once; execute RPCs can prepare inputs in parallel.
        std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
        if (xgrammar_machines_ == nullptr) {
          xgrammar_machines_ = std::make_unique<XGrammarMachineCache>(
              *tokenizer_, context_.get_model_args());
        }
        cache = xgrammar_machines_.get();
      }
      std::string error;
      std::shared_ptr<XGrammarConstraintMachine> machine =
          cache->get(*snapshot.grammar_spec, error);
      if (machine == nullptr) {
        fail_row("failed to rebuild the constraint grammar: " + error);
        continue;
      }
      ConstraintState state =
          machine->restore(to_constraint_snapshot(snapshot));
      if (!state.initialized() || (!snapshot.invalid && !state.is_valid())) {
        // Preserve an explicitly frozen snapshot, but reject a replay that
        // became invalid despite a sender claiming a valid state.
        fail_row("serialized constraint state is invalid");
        continue;
      }
      states.push_back(std::move(state));
#else
      // A producing build with USE_XGRAMMAR sent a per-request grammar; this
      // build cannot restore it, so refuse the row instead of decoding it
      // unconstrained.
      fail_row("constraint grammar requires a build with USE_XGRAMMAR");
#endif
      continue;
    }

    std::shared_ptr<const JsonObjectGrammar> grammar =
        ensure_json_object_grammar(snapshot.reasoning_enabled);
    if (grammar == nullptr) {
      fail_row("failed to restore the JSON object grammar");
      continue;
    }

    std::shared_ptr<BuiltinJsonConstraintMachine>& machine =
        machine_cache[grammar.get()];
    if (machine == nullptr) {
      machine = wrap_builtin_machine(grammar);
    }
    ConstraintState state = machine->restore(to_constraint_snapshot(snapshot));
    if (!state.initialized() || !state.is_valid()) {
      // initialized() is checked first: is_valid() CHECKs it internally and
      // must not run on an empty restore result.
      fail_row("serialized JSON object grammar state is invalid");
      continue;
    }
    states.push_back(std::move(state));
  }
  input.json_object_states = std::move(states);
  input.json_object_state_snapshots.clear();
}

std::shared_ptr<const JsonObjectGrammar> WorkerImpl::ensure_json_object_grammar(
    bool reasoning_enabled) {
  CHECK(tokenizer_ != nullptr)
      << "JSON object grammar requires a worker tokenizer";
  std::lock_guard<std::mutex> lock(json_object_grammar_mutex_);
  std::shared_ptr<const JsonObjectGrammar>* grammar =
      reasoning_enabled ? &json_reasoning_grammar_ : &json_object_grammar_;
  if (*grammar != nullptr) {
    return *grammar;
  }
  std::string error;
  *grammar = JsonObjectGrammar::create_from_tokenizer(
      *tokenizer_,
      context_.get_model_args().eos_token_id(),
      context_.get_model_args().stop_token_ids(),
      context_.get_model_args().vocab_size(),
      reasoning_enabled,
      &error);
  if (*grammar == nullptr) {
    LOG(ERROR) << "Failed to create JSON object grammar"
               << (reasoning_enabled ? " (reasoning)" : "") << ": " << error;
  }
  return *grammar;
}

void WorkerImpl::apply_kv_block_swaps(const ModelInputParams& input_params) {
#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU)
  if (::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel() &&
      can_use_cuda_block_copy_kernel(input_params)) {
    execute_cuda_block_copy_kernel(input_params);
    return;
  }
#endif

#if defined(USE_NPU)
  if (input_params.block_copy.swap_blocks.size() == 0 ||
      ::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel()) {
    return;
  }
#elif defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU) || \
    defined(USE_MLU)
  // MLU has no fused block-copy kernel (enable_block_copy_kernel defaults to
  // false), so it always falls through to the torch swap path below. Without
  // this, beam-search copy-on-write blocks are allocated but never populated
  // with the source KV, leaving each diverging beam reading stale pool memory.
  if (input_params.block_copy.swap_blocks.size() == 0) {
    return;
  }
#else
  return;
#endif

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MUSA) || \
    defined(USE_DCU) || defined(USE_MLU)
  std::vector<int64_t> src_indices, dst_indices;
  src_indices.reserve(input_params.block_copy.swap_blocks.size());
  dst_indices.reserve(input_params.block_copy.swap_blocks.size());

  for (const auto& block : input_params.block_copy.swap_blocks) {
    src_indices.push_back(block.src_block_id);
    dst_indices.push_back(block.dst_block_id);
  }

  auto src_tensor = async_h2d_tensor(src_indices, device_);
  auto dst_tensor = async_h2d_tensor(dst_indices, device_);
  for (size_t layer_id = 0; layer_id < kv_caches_.size(); ++layer_id) {
    kv_caches_[layer_id].swap_blocks(src_tensor, dst_tensor);
  }
#endif
}

#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_DCU)
void WorkerImpl::refresh_cuda_block_copy_runtime_state() {
  cuda_block_copy_runtime_state_ = {};
  if (!::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel() ||
      kv_caches_.empty()) {
    return;
  }

  const auto& first_kv_cache = kv_caches_.front();
  auto key_cache = first_kv_cache.get_k_cache();
  auto value_cache = first_kv_cache.get_v_cache();
  if (!key_cache.defined() || !value_cache.defined()) {
    return;
  }
  constexpr torch::DeviceType kCacheDeviceType =
      Platform::is_musa() ? torch::kPrivateUse1 : torch::kCUDA;
  if (key_cache.device().type() != kCacheDeviceType ||
      value_cache.device().type() != kCacheDeviceType) {
    return;
  }

  CHECK(key_cache.is_contiguous())
      << "CUDA block copy kernel expects contiguous key cache";
  CHECK(value_cache.is_contiguous())
      << "CUDA block copy kernel expects contiguous value cache";
  CHECK_GT(key_cache.size(0), 0);

  const auto cache_dtype = key_cache.scalar_type();
  std::vector<int64_t> key_cache_ptrs;
  std::vector<int64_t> value_cache_ptrs;
  key_cache_ptrs.reserve(kv_caches_.size());
  value_cache_ptrs.reserve(kv_caches_.size());
  for (const auto& kv_cache : kv_caches_) {
    auto layer_k_cache = kv_cache.get_k_cache();
    auto layer_v_cache = kv_cache.get_v_cache();
    CHECK(layer_k_cache.defined() && layer_v_cache.defined());
    CHECK(layer_k_cache.device().type() == kCacheDeviceType &&
          layer_v_cache.device().type() == kCacheDeviceType);
    CHECK(layer_k_cache.is_contiguous());
    CHECK(layer_v_cache.is_contiguous());
    CHECK(layer_k_cache.scalar_type() == cache_dtype);
    CHECK(layer_v_cache.scalar_type() == cache_dtype);
    CHECK(layer_k_cache.sizes() == key_cache.sizes());
    CHECK(layer_v_cache.sizes() == value_cache.sizes());
    key_cache_ptrs.push_back(
        reinterpret_cast<int64_t>(layer_k_cache.data_ptr()));
    value_cache_ptrs.push_back(
        reinterpret_cast<int64_t>(layer_v_cache.data_ptr()));
  }

  const auto ptr_options =
      torch::TensorOptions().device(device_).dtype(torch::kInt64);
  cuda_block_copy_runtime_state_.k_cache_ptrs_device =
      torch::tensor(key_cache_ptrs, ptr_options);
  cuda_block_copy_runtime_state_.v_cache_ptrs_device =
      torch::tensor(value_cache_ptrs, ptr_options);
  cuda_block_copy_runtime_state_.num_layers = kv_caches_.size();
  cuda_block_copy_runtime_state_.numel_per_block = key_cache[0].numel();
}

bool WorkerImpl::can_use_cuda_block_copy_kernel(
    const ModelInputParams& input_params) const {
  return cuda_block_copy_runtime_state_.valid() &&
         input_params.block_copy.src_block_indices.defined() &&
         input_params.block_copy.dst_block_indices.defined() &&
         input_params.block_copy.cum_sum.defined() &&
         input_params.block_copy.src_block_indices.numel() > 0 &&
         input_params.block_copy.dst_block_indices.numel() > 0 &&
         input_params.block_copy.cum_sum.numel() > 0;
}

void WorkerImpl::execute_cuda_block_copy_kernel(
    const ModelInputParams& input_params) {
  CHECK(!kv_caches_.empty());
#if defined(USE_MUSA)
  xllm::kernel::musa::block_copy(
#else
  xllm::kernel::cuda::block_copy(
#endif
      cuda_block_copy_runtime_state_.k_cache_ptrs_device,
      cuda_block_copy_runtime_state_.v_cache_ptrs_device,
      input_params.block_copy.src_block_indices,
      input_params.block_copy.dst_block_indices,
      input_params.block_copy.cum_sum,
      cuda_block_copy_runtime_state_.numel_per_block,
      kv_caches_.front().get_k_cache().scalar_type());
}
#endif

folly::SemiFuture<std::optional<ForwardOutput>> WorkerImpl::step_async(
    const ForwardInput& input) {
  ForwardInput input_on_device;

  prepare_work_before_execute(input, input_on_device);
  folly::Promise<std::optional<ForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  // Queue and task time are Worker-local host intervals. A completed task
  // may still have outstanding device work when schedule overlap is enabled.
  using Clock = std::chrono::steady_clock;
  // Packed RPC input can still be lazy on entry. Read the decoded metadata.
  std::optional<Clock::time_point> queued;
  if (input_on_device.input_params.meta.batch_log_producer_id != 0 &&
      VerboseTraceLogger::get_instance().enabled()) {
    queued = Clock::now();
  }
  threadpool_.schedule([this,
                        queued,
                        input = std::move(input_on_device),
                        promise = std::move(promise)]() mutable {
    const auto started = queued ? Clock::now() : Clock::time_point{};
    ScopeGuard record_worker_task([&] {
      if (queued) {
        const auto& meta = input.input_params.meta;
        using Micros = std::chrono::microseconds;
        const auto finished = Clock::now();
        XLLM_VERBOSE_TRACE()
            << "event=batch_worker_task batch_log_producer_id="
            << meta.batch_log_producer_id << " batch_id=" << meta.batch_id
            << " worker_rank=" << parallel_args_.rank() << " worker_queue_us="
            << std::chrono::duration_cast<Micros>(started - *queued).count()
            << " worker_host_task_us="
            << std::chrono::duration_cast<Micros>(finished - started).count();
      }
    });
    std::shared_ptr<WeightForwardContext> weight_forward;
    try {
      // The only set_hierarchy_layer_synchronizer site that can observe the
      // missing-handle throw from HierarchyKVCacheTransfer. Later
      // target/draft re-entries (SpeculativeWorkerImpl::step,
      // DFlash2WorkerImpl::execute_draft_query) receive this same input
      // after the handle was consumed and requires_host_restore cleared,
      // so they cannot re-arm the failure.
      set_hierarchy_layer_synchronizer(input.input_params);
    } catch (const std::exception& e) {
      // A missing Host restore handle fails this batch through the future
      // instead of terminating the worker thread.
      LOG(ERROR) << "Host restore setup failed: " << e.what();
      promise.setException(folly::exception_wrapper(std::current_exception()));
      return;
    }

    // Keep buffer retirement mandatory on both success and failure while
    // preserving the step future's normal exception propagation.
    auto retire_weight_forward = folly::makeGuard([&]() {
      if (weight_forward) {
        try {
          weight_forward->finish(false);
        } catch (const std::exception& error) {
          LOG(FATAL) << "Cannot safely retire weight-buffer accesses: "
                     << error.what();
        }
      }
    });
    const bool schedule_overlap = enable_schedule_overlap();
    auto result = folly::makeTryWith([&] {
      if (context_.weight_streaming_config()) {
        if (auto* python = dynamic_cast<PyCausalLM*>(model_.get())) {
          weight_forward = python->prepare_weight_forward(input.input_params);
        }
      }
      if (schedule_overlap && input.token_ids.numel() > 0 &&
          input.input_params.meta.batch_forward_type.has_decode()) {
        if (can_use_last_step_output_for_schedule_overlap(input)) {
          // Replace step i model input with the true output of step i-1.
          input = update_input_by_last_step_output_for_schedule_overlap(input);
        } else {
          advance_json_object_states(input);
          sanitize_json_object_error_inputs(input);
        }
      }
      auto output = schedule_overlap ? this->step_for_schedule_overlap(input)
                                     : this->step(input);
      if (weight_forward) {
        weight_forward->finish(true);
      }
      if (output.has_value()) {
        output->is_graph_warmup = input.input_params.meta.is_graph_warmup;
      }
      return output;
    });
    if (!schedule_overlap) {
      promise.setTry(std::move(result));
    } else {
      if (result.hasException()) {
        if (weight_forward) {
          weight_forward->cancel_pending_copies();
        }
        // Overlap delivers the real output through a separate result slot.
        // A failed step future alone would leave its consumer waiting.
        LOG(FATAL) << "Schedule-overlap worker step failed, batch_id="
                   << input.input_params.meta.batch_id
                   << ", rank=" << parallel_args_.rank() << ": "
                   << result.exception().what();
      }
      auto output = std::move(result).value();
#if defined(USE_NPU)
      if (output.has_value() && !output->sample_output.next_tokens.defined() &&
          output->ready_event != nullptr && !output->retained_inputs.empty()) {
        CHECK(output->ready_event->synchronize())
            << "failed to retire asynchronous output without tokens";
      }
#endif
      if (output.has_value()) {
        output->json_object_errors.insert(output->json_object_errors.end(),
                                          input.json_object_errors.begin(),
                                          input.json_object_errors.end());
        if (is_driver() || ::xllm::EPLBConfig::get_instance().enable_eplb()) {
          std::unique_lock<std::mutex> lock(mtx_);
          cv_.wait(lock, [this] { return !is_recorded_; });
          update_last_step_output(output,
                                  input.input_params.embedding.request_ids,
                                  input.sample_sequence_ids);
          is_recorded_ = true;
          cv_.notify_one();
        } else {
#if defined(USE_NPU)
          // Driver outputs are copied by GetLastStepResult, which waits for the
          // ready event before the retained no-sync inputs can be released.
          // Non-driver ranks are not queried by LLMEngine. Retire the previous
          // output after its ready event before releasing retained inputs,
          // regardless of model execution mode.
          const bool wait_for_previous_spec_input_lifetime =
              last_step_output_valid_ && options_.enable_speculative_decode() &&
              (parallel_args_.dp_size() > 1 ||
               last_step_output_.requires_host_retirement) &&
              last_step_output_.ready_event != nullptr;
          if (wait_for_previous_spec_input_lifetime) {
            CHECK(last_step_output_.ready_event->synchronize())
                << "failed to retire previous speculative input";
          }
#endif
          update_last_step_output(output,
                                  input.input_params.embedding.request_ids,
                                  input.sample_sequence_ids);
        }
      } else {
        if (last_step_output_.requires_host_retirement &&
            last_step_output_.ready_event != nullptr) {
          CHECK(last_step_output_.ready_event->synchronize())
              << "failed to retire asynchronous output before clearing it";
        }
        if (is_driver() || ::xllm::EPLBConfig::get_instance().enable_eplb()) {
          std::unique_lock<std::mutex> lock(mtx_);
          cv_.wait(lock, [this] { return !is_recorded_; });
          last_step_output_valid_ = false;
          last_step_output_ = ForwardOutput();
          last_step_request_ids_.clear();
          last_step_sample_sequence_ids_.clear();
          is_recorded_ = true;
          cv_.notify_one();
        } else {
          last_step_output_valid_ = false;
          last_step_output_ = ForwardOutput();
          last_step_request_ids_.clear();
          last_step_sample_sequence_ids_.clear();
        }
      }
      promise.setValue(output);
    }
  });
  return future;
}

ForwardOutput WorkerImpl::get_last_step_result() {
  ForwardOutput output;
  std::unique_lock<std::mutex> lock(mtx_);
  cv_.wait(lock, [this] { return is_recorded_; });
  if (last_step_output_valid_ ||
      ::xllm::EPLBConfig::get_instance().enable_eplb() ||
      !last_step_output_.json_object_errors.empty() ||
      !last_step_output_.failed_request_ids.empty() ||
      !last_step_output_.unsafe_request_ids.empty()) {
    output = last_step_output_;
  }
  is_recorded_ = false;
  cv_.notify_one();
  return output;
}

folly::SemiFuture<folly::Unit> WorkerImpl::process_group_test_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    this->process_group_test();
    promise.setValue();
  });
  return future;
}

folly::SemiFuture<bool> WorkerImpl::init_model_async(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        model_weights_path,
                        random_seed,
                        master_status,
                        promise = std::move(promise)]() mutable {
    auto status =
        this->init_model(model_weights_path, random_seed, master_status);
    promise.setValue(status);
  });

  return future;
}

void WorkerImpl::setup_rl_sleep_weights() {
  // Route each decoder layer's contiguous weight buffer (manual loader) into a
  // VMM-backed SleepableAllocator region so rl_sleep() can release the weight
  // HBM. Must run before the layers are constructed (loader mode is chosen in
  // the layer ctor) and before weights are loaded.
  if (!options_.enable_sleep_mode()) {
    return;
  }
  ::xllm::LoadConfig::get_instance().enable_manual_loader(/*enable=*/true);
  SleepableAllocator::get_instance().set_weights_enabled(/*enabled=*/true);
}

bool WorkerImpl::rl_sleep() {
  // Deep sleep only: release physical HBM (weights + KV) via the VMM-backed
  // SleepableAllocator. Contents are discarded; weights are re-loaded and KV is
  // re-prefilled after wakeup.
  SleepableAllocator::get_instance().sleep();
  // Also release the default caching allocator's reserved (but free) blocks,
  // e.g. memory left cached from profiling/warmup activation tensors, so the
  // sleep actually returns the maximum amount of HBM to the driver.
  Device::empty_cache(device_.index());
  return true;
}

bool WorkerImpl::rl_wakeup() {
  // Re-acquire physical HBM via the SleepableAllocator. v1 does a full wake
  // (weights + kv_cache); tag-based partial wake is a follow-up.
  SleepableAllocator::get_instance().wake_up(/*tags=*/{});
  return true;
}

bool WorkerImpl::sleep(MasterStatus master_status) {
  if (options_.enable_sleep_mode()) {
    return rl_sleep();
  }
  return false;
}

bool WorkerImpl::update_weights(const std::string& weights_path) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  const std::string& path =
      weights_path.empty() ? model_weights_path_ : weights_path;
  LOG(INFO) << "Updating weights in place from: " << path;

  auto model_loader = ModelLoader::create(path);

  // Limit ATen threads during weight load (same as initial load) to avoid
  // oversubscription across tensor-parallel workers.
  auto scoped_load_threads =
      std::make_unique<ScopedAtenLoadThreads>(/*target_threads=*/1);

  this->load_model(std::move(model_loader));
  return true;
}

bool WorkerImpl::load_lora_adapter(const std::string& lora_name,
                                   const std::string& lora_path,
                                   const std::string& base_model_name,
                                   uint64_t lora_int_id) {
  // Runs on this worker's threadpool thread: same executor as
  // ExecuteModel / model init, so the device memcpy stream is primed
  // for this thread and .to(device) succeeds. This is the whole point
  // of routing the load through the LoadLoraAdapter RPC instead of
  // running it inline in the API handler thread (where the
  // CPU->device copy fails with aclrtMemcpy 107017 on CANN 8.5).
  // lora_int_id comes from the API process: adopt it verbatim so the
  // name->id binding is identical on every rank (#506 review finding).
  // Python-impl models keep the weights in the Python slot store: the
  // C++ runtime only owns id assignment, pinning and rollback there.
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl())) {
    py::gil_scoped_acquire gil;
    py::module_ slots = py::module_::import("xllm.python.lora_slots");
    // Python models have no C++ consumers; without the fixed-slot store the
    // weights would land in Python and never reach the model. Fail loudly
    // instead of returning a 200 no-op.
    if (!slots.attr("store_mode")().cast<bool>()) {
      LOG(ERROR) << "Python-impl LoRA requires the fixed-slot store "
                    "(XLLM_LORA_SLOTS_STORE=1); refusing to load '"
                 << lora_name << "' as a no-op";
      return false;
    }
    const torch::Device& target = device();
    const int64_t device_index = target.has_index() ? target.index() : 0;
    const int32_t max_loras = LoRARuntime::instance().config().max_loras;
    // Pass the running model's dtype. Letting the Python store default to
    // bf16 makes fp16/fp32 models load successfully and then fail on their
    // first adapter batch, when the delta dtype check trips.
    py::module_ torch_mod = py::module_::import("torch");
    py::object py_dtype = py::none();
    switch (dtype()) {
      case torch::kBFloat16:
        py_dtype = torch_mod.attr("bfloat16");
        break;
      case torch::kFloat16:
        py_dtype = torch_mod.attr("float16");
        break;
      case torch::kFloat32:
        py_dtype = torch_mod.attr("float32");
        break;
      default:
        break;
    }
    try {
      py::object installer = slots.attr("install_adapter");
      const bool ok = installer(lora_int_id,
                                lora_path,
                                lora_name,
                                max_loras,
                                device_index,
                                py_dtype)
                          .cast<bool>();
      if (!ok) {
        LOG(ERROR) << "Python LoRA slot install failed for '" << lora_name
                   << "' id=" << lora_int_id;
      }
      return ok;
    } catch (const py::error_already_set& error) {
      LOG(ERROR) << "Python LoRA slot install raised for '" << lora_name
                 << "': " << error.what();
      return false;
    }
  }
  auto id_opt = LoRARuntime::instance().load_and_activate_hotswap(
      lora_name, lora_path, base_model_name, lora_int_id);
  return id_opt.has_value() && *id_opt == lora_int_id;
}

bool WorkerImpl::unload_lora_adapter(const std::string& lora_name) {
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl())) {
    py::gil_scoped_acquire gil;
    py::module_ slots = py::module_::import("xllm.python.lora_slots");
    try {
      return slots.attr("uninstall_adapter")(py::none(), lora_name)
          .cast<bool>();
    } catch (const py::error_already_set& error) {
      LOG(ERROR) << "Python LoRA slot uninstall raised for '" << lora_name
                 << "': " << error.what();
      return false;
    }
  }
  return LoRARuntime::instance().unload(lora_name);
}

bool WorkerImpl::start_profile() {
  const auto& cfg = ProfileConfig::get_instance();
  LOG(INFO) << "Starting profiling with backend: " << cfg.profile_backend();
#if defined(USE_CUDA)
  if (cfg.profile_backend() == "cuda") {
    // Capture-range only; requires the server to run under nsys.
    return CudaProfiler::get_instance().start();
  }
  LOG(ERROR) << "Unsupported CUDA profiling backend: " << cfg.profile_backend();
  return false;
#elif defined(USE_NPU)
  // On NPU the 'torch' backend is routed through torch_npu.profiler.profile
  // (pybind), so the trace lands under <profile_dir>/*_ascend_pt/ with
  // ASCEND_PROFILER_OUTPUT/*.csv that torch_npu.profiler.profiler.analyse()
  // consumes. CPU-op capture uses thread-local RecordFunction callbacks, so
  // enable it on the compute thread that owns forward pass rather than on
  // the RPC handler thread.
  if (cfg.profile_backend() != "torch") {
    LOG(ERROR) << "Unsupported NPU profiling backend: " << cfg.profile_backend()
               << " (only 'torch' is supported on NPU).";
    return false;
  }
  const std::string profile_dir_start = cfg.profile_dir();
  const int32_t rank_start = parallel_args_.rank();
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [profile_dir_start, rank_start, promise = std::move(promise)]() mutable {
        promise.setValue(
            NpuProfiler::get_instance().start(profile_dir_start, rank_start));
      });
  return std::move(future).get();
#elif defined(USE_DCU) || defined(USE_MUSA)
  // Default "torch" backend records in-process via Kineto. CPU-op capture uses
  // thread-local callbacks, so enable it on the compute thread that runs the
  // forward pass rather than on the RPC handler thread.
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([promise = std::move(promise)]() mutable {
    promise.setValue(TorchProfiler::get_instance().start());
  });
  return std::move(future).get();
#else
  LOG(ERROR) << "Profiling is not supported on this platform.";
  return false;
#endif
}

bool WorkerImpl::stop_profile() {
  const auto& cfg = ProfileConfig::get_instance();
  LOG(INFO) << "Stopping profiling with backend: " << cfg.profile_backend();
#if defined(USE_CUDA)
  if (cfg.profile_backend() == "cuda") {
    return CudaProfiler::get_instance().stop();
  }
  LOG(ERROR) << "Unsupported CUDA profiling backend: " << cfg.profile_backend();
  return false;
#elif defined(USE_NPU)
  if (cfg.profile_backend() != "torch") {
    LOG(ERROR) << "Unsupported NPU profiling backend: " << cfg.profile_backend()
               << " (only 'torch' is supported on NPU).";
    return false;
  }
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([promise = std::move(promise)]() mutable {
    promise.setValue(NpuProfiler::get_instance().stop());
  });
  return std::move(future).get();
#elif defined(USE_DCU) || defined(USE_MUSA)
  const std::string profile_dir = cfg.profile_dir();
  const int32_t rank = parallel_args_.rank();
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule(
      [profile_dir, rank, promise = std::move(promise)]() mutable {
        promise.setValue(TorchProfiler::get_instance().stop(profile_dir, rank));
      });
  return std::move(future).get();
#else
  LOG(ERROR) << "Profiling is not supported on this platform.";
  return false;
#endif
}

bool WorkerImpl::wakeup(const WakeupOptions& options) {
  if (!options_.enable_sleep_mode()) {
    return false;
  }
  return rl_wakeup();
}

// initialize model, cache manager. async call
bool WorkerImpl::init_model(const std::string& model_weights_path,
                            int32_t random_seed,
                            MasterStatus master_status) {
  return init_model_from_path(model_weights_path,
                              random_seed,
                              master_status,
                              [](ModelArgs&, ModelLoader&) {});
}

bool WorkerImpl::init_model_from_path(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status,
    absl::FunctionRef<void(ModelArgs&, ModelLoader&)> configure_model) {
  // set same random seed for all worker
  ::xllm::ExecutionConfig::get_instance().random_seed(random_seed);
  device_.set_seed(random_seed);

  auto model_loader = ModelLoader::create(model_weights_path);
  if (options_.is_draft_engine() && !options_.model_path().empty() &&
      options_.model_path() != model_weights_path) {
    model_loader->set_reference_model_weights_path(options_.model_path());
  }
  model_weights_path_ = std::move(model_weights_path);

  auto args = model_loader->model_args();
  ModelRegistry::configure_mtp_args(
      args,
      options_.speculative_algorithm(),
      options_.is_draft_engine(),
      ModelConfig::is_python_model_impl(context_.get_model_impl()));
  linear_attention_policy_ =
      ModelRegistry::get_linear_attention_policy(args.model_type());
  const std::optional<std::string> linear_kv_split_error =
      validate_linear_attention_kv_split(
          args,
          linear_attention_policy_,
          parallel_args_.kv_split_size_effective());
  CHECK(!linear_kv_split_error.has_value()) << linear_kv_split_error.value();
  auto quant_args = model_loader->quant_args();
  const bool embedding_mode = options_.task_type() == "embed";
  args.embedding_mode(embedding_mode);
  torch::ScalarType dtype = util::parse_dtype(args.dtype(), device_);

  // A draft engine is fed token ids and detokenized by the target, so it owns
  // no tokenizer (its weights dir may not even ship tokenizer files, e.g. the
  // DFlash / DSpark draft checkpoints). Only the target worker builds one and
  // reconciles vocab sizes; its JSON grammar restoration below is target-only
  // and never runs on a draft.
  std::unique_ptr<Tokenizer> tokenizer;
  if (!options_.is_draft_engine()) {
    tokenizer = model_loader->tokenizer();
    CHECK(tokenizer != nullptr);

    const int64_t tokenizer_vocab_size = tokenizer->vocab_size();
    int64_t model_vocab_size = args.vocab_size();
    // use tokenizer vocab size if model vocab size is not set
    if (model_vocab_size <= 0) {
      LOG(WARNING)
          << "Model vocab size is not set, using tokenizer vocab size: "
          << tokenizer_vocab_size;
      args.vocab_size(tokenizer_vocab_size);
    } else if (tokenizer_vocab_size > model_vocab_size) {
      LOG(WARNING) << "Unsafe vocab mismatch: tokenizer: "
                   << tokenizer_vocab_size << ", model: " << model_vocab_size;
    }
  }
  tokenizer_ = std::move(tokenizer);

  configure_model(args, *model_loader);

  if (ModelConfig::get_instance().capture_hidden_state_layer() >= 0) {
    args.layers_to_capture(
        {ModelConfig::get_instance().capture_hidden_state_layer()});
  }

  setup_rl_sleep_weights();

  if (options_.is_draft_engine() || is_spec_draft_) {
    disable_layerwise_split_for_draft(&parallel_args_);
  }

#if defined(USE_NPU)
  // Resolve Python Qwen3.5 KV ownership before copying ParallelArgs into the
  // model context. Native DCP and other Python models retain their topology.
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      is_qwen3_5_target_model_type(args.model_type()) &&
      parallel_args_.cp_size() == 1 &&
      parallel_args_.kv_split_size_effective() > 1) {
    parallel_args_.dcp_topology_ =
        parallel_state::build_contiguous_dcp_topology(
            parallel_args_.rank(),
            parallel_args_.world_size(),
            parallel_args_.dp_size(),
            parallel_args_.kv_split_size_effective());
  }
#endif

  const WeightStreamingRuntimeEligibility weight_streaming_eligibility =
      build_weight_streaming_runtime_eligibility(
          options_,
          LoadConfig::get_instance(),
          device_.unwrap().type(),
          ModelConfig::get_instance().model_impl(),
          args.n_layers(),
          parallel_args_.cp_size(),
          parallel_args_.kv_split_size_effective());
  if (!weight_streaming_eligibility.supported()) {
    LOG(ERROR) << weight_streaming_eligibility.error().value();
    return false;
  }

  options_.block_table_token_span(static_cast<int64_t>(options_.block_size()) *
                                  parallel_args_.kv_split_size_effective());

  // create model context
  dtype_ = dtype;
  auto tensor_options = torch::dtype(dtype_).device(device_);
  context_ = ModelContext(parallel_args_, args, quant_args, tensor_options);
  if (weight_streaming_eligibility.requested()) {
    context_.set_weight_streaming_config(
        {weight_streaming_eligibility.resident_layers,
         weight_streaming_eligibility.buffer_layers});
  }
  context_.set_model_id(options_.model_id());
#if defined(USE_NPU)
  const auto& kernel_config = KernelConfig::get_instance();
  const auto& eplb_config = EPLBConfig::get_instance();
  if (options_.instance_role() == InstanceRole::DECODE &&
      !ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v4_model_type(args.model_type()) &&
      !util::is_deepseek_v41_family_model_type(args.model_type()) &&
      parallel_args_.dp_size() > 1 && parallel_args_.ep_size() > 1 &&
      parallel_args_.tp_size() == 1 && parallel_args_.cp_size() == 1 &&
      kernel_config.npu_kernel_backend() == "TORCH" &&
      kernel_config.enable_fused_mc2() == 0 &&
      eplb_config.expert_parallel_degree() == 2 && !eplb_config.enable_eplb() &&
      kernel::npu::is_ascend_a3()) {
    const int64_t query_width =
        static_cast<int64_t>(options_.num_speculative_tokens()) + 1;
    const int64_t max_batch_rows =
        std::min<int64_t>(options_.max_tokens_per_batch(),
                          options_.max_seqs_per_batch() * query_width);
    const auto& capture_sizes =
        ExecutionConfig::get_instance().graph_capture_sizes();
    // Use the same EP capacity on every rank. An explicit graph list bounds
    // the captured rows; otherwise allow for the default graph bucket.
    const int64_t rows =
        options_.enable_graph() && !capture_sizes.empty()
            ? *std::max_element(capture_sizes.begin(), capture_sizes.end())
            : runtime::get_decode_graph_token_bucket(
                  max_batch_rows,
                  !options_.enable_graph() ||
                      options_.enable_graph_mode_decode_no_padding());
    if (rows > 0 && rows <= kernel::npu::kA3Mc2MaxTokensPerRank) {
      context_.set_deepseek_v4_decode_mc2_capacity(rows);
    }
  }
#endif
  SpeculativeRuntimeConfig speculative_runtime_config;
  speculative_runtime_config.is_draft_engine = options_.is_draft_engine();
  speculative_runtime_config.dflash_xfia_enabled =
      options_.enable_dflash_xfia();
  context_.set_speculative_runtime_config(speculative_runtime_config);
  FlashComm1Options flash_comm1_options;
  flash_comm1_options.enable_flashcomm1 = options_.enable_flashcomm1();
  flash_comm1_options.min_prefill_tokens =
      options_.flashcomm1_min_prefill_tokens();
  flash_comm1_options.enable_mmrs_fusion = options_.enable_mmrs_fusion();
  flash_comm1_options.mmrs_comm_mode = options_.mmrs_comm_mode();
  context_.set_flash_comm1_options(flash_comm1_options);

  // init model, create model executor
  if (ModelConfig::is_python_model_impl(
          ModelConfig::get_instance().model_impl())) {
    ensure_python_interpreter();
    ensure_xllm_runtime_module();
  }

  bool status = this->init_model(context_);
  if (!status) {
    LOG(ERROR) << "init_model failed";
    return false;
  }

#if defined(USE_NPU)
  CHECK(!ExecutionConfig::get_instance().enable_static_kernel() ||
        ModelConfig::is_python_model_impl(context_.get_model_impl()))
      << "Static Kernel requires --model_impl=python";
#endif

  // Warm JSON grammars off the forward path so the first constrained request
  // does not pay tokenizer.decode over the full vocab under the step lock.
  // Draft-engine workers own no tokenizer and never serve constrained requests
  // (the target does), so skip the warmup for them.
  if (!options_.is_draft_engine()) {
    if (ensure_json_object_grammar(/*reasoning_enabled=*/false) == nullptr) {
      LOG(WARNING) << "JSON object grammar warmup failed; will retry lazily";
    }
    if (ensure_json_object_grammar(/*reasoning_enabled=*/true) == nullptr) {
      LOG(WARNING) << "JSON reasoning grammar warmup failed; will retry lazily "
                      "on demand";
    }
  }

  int32_t tp_world_size = parallel_args_.world_size();
  if (parallel_args_.tp_group_) {
    tp_world_size = parallel_args_.tp_group_->world_size();
  }

  std::unique_ptr<ScopedAtenLoadThreads> scoped_load_threads;
  const int32_t prev_threads = torch::get_num_threads();
  LOG(INFO) << "Temporarily setting ATen threads to 1 during weight loading"
            << ", tp_world_size=" << tp_world_size
            << ", prev_threads=" << prev_threads;
  scoped_load_threads =
      std::make_unique<ScopedAtenLoadThreads>(/*target_threads=*/1);

  // In RL sleep mode (see setup_rl_sleep_weights()), the manual loader
  // allocates each layer's weight buffer from the SleepableAllocator (see
  // base_loader.cpp), so the weights become sleepable here without any extra
  // capture step.
  if (master_status == MasterStatus::WAKEUP) {
    this->load_model(std::move(model_loader));
  } else if (master_status == MasterStatus::LIGHT_SLEEP) {
    this->lazy_load_model(std::move(model_loader));
  }

  if (scoped_load_threads) {
    LOG(INFO) << "Weight loading completed, restored ATen threads="
              << torch::get_num_threads();
  }

  if (options_.instance_role() == InstanceRole::ENCODER) {
    // Encoder workers do not run the KV allocation step that marks workers
    // ready.
    // TODO: Move this role branch into the stateless encoder worker. See
    // MMEmbedVLMWorkerImpl.
    DeviceMonitor::get_instance().initialize({device_.unwrap()});
    status_ = Status::READY;
  } else {
    status_ = Status::LOADED;
  }
  if (::xllm::EPLBConfig::get_instance().enable_eplb()) {
    int32_t num_layers = args.n_layers() - args.first_k_dense_replace();
    const int32_t eplb_device_num =
        eplb::effective_device_num(context_.get_parallel_args().world_size(),
                                   context_.get_parallel_args().ep_size());
    int32_t num_device_experts = eplb::local_physical_experts_num(
        args.n_routed_experts(),
        eplb_device_num,
        ::xllm::EPLBConfig::get_instance().redundant_experts_num());
    expert_load_data_ = torch::zeros({num_layers, num_device_experts})
                            .to(torch::kInt64)
                            .to(device_)
                            .contiguous();
  }
  return true;
}

void WorkerImpl::load_model(std::unique_ptr<ModelLoader> loader) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
#if defined(USE_NPU)
  // Rolling mode uses host-pinned weights as the single source of truth:
  // lazy_load_model -> init_rolling_runtime_state() to finish rolling init.
  if (::xllm::LoadConfig::get_instance().enable_rolling_load() &&
      !is_spec_draft_) {
    model_->lazy_load_model(std::move(loader));
    CHECK(init_rolling_runtime_state())
        << "Failed to initialize rolling runtime state during load_model";
    return;
  }
#endif

  model_->load_model(std::move(loader));
}

#if defined(USE_NPU)
bool WorkerImpl::init_rolling_runtime_state() {
  // Draft model (speculative decoding) has only 1 decoder layer, skip rolling
  // load.
  if (!::xllm::LoadConfig::get_instance().enable_rolling_load() ||
      is_spec_draft_) {
    return true;
  }

  CHECK(model_ != nullptr) << "Model is not initialized for rolling load";
  CHECK(load_stream_ != nullptr) << "load_stream_ is null for rolling load";

  // Rolling runtime ownership is moved into model.
  // Worker provides runtime dependencies and delegates
  // initialization/refresh.
  const int32_t n_slots =
      ::xllm::LoadConfig::get_instance().rolling_load_num_cached_layers();
  const int32_t n_rolling_slots =
      ::xllm::LoadConfig::get_instance().rolling_load_num_rolling_slots();
  return model_->init_or_refresh_rolling_runtime(load_stream_.get(),
                                                 compute_stream_.get(),
                                                 n_slots,
                                                 n_rolling_slots,
                                                 options_.model_id());
}
#endif

void WorkerImpl::lazy_load_model(std::unique_ptr<ModelLoader> loader) {
  CHECK(model_ != nullptr) << "Model is not initialized.";
  model_->lazy_load_model(std::move(loader));
}

CacheBlockCounts WorkerImpl::probe_cache_capacity() {
  std::lock_guard<std::mutex> lock(cache_initialization_mutex_);
  device_.set_device();
  profiled_cache_capacity_ = profile_cache_capacity();
  const int64_t budget = profiled_cache_capacity_->cache_size_in_bytes();
  if (budget > 0) {
    GAUGE_SET(total_kv_cache_size_in_kilobytes, budget / 1024);
    auto& monitor = DeviceMonitor::get_instance();
    monitor.set_total_kv_cache_memory(device_.index(), budget);
    monitor.set_total_activation_memory(device_.index());
  }
  CacheBlockCounts counts = profiled_cache_capacity_->block_counts();
  if (options_.num_speculative_tokens() > 0 &&
      !SpeculativeConfig::is_suffix_algorithm(
          options_.speculative_algorithm())) {
    const KVCacheCapacity& capacity = *profiled_cache_capacity_;
    const int64_t embedding_blocks =
        capacity.swa_count() > 0 ? capacity.swa_count() : capacity.n_blocks();
    counts.emplace(BlockType::EMBEDDING, embedding_blocks);
  }
  return counts;
}

CacheAllocation WorkerImpl::allocate_kv_cache(const CacheBlockCounts& hbm) {
  std::lock_guard<std::mutex> lock(cache_initialization_mutex_);
  device_.set_device();
  if (!profiled_cache_capacity_.has_value()) {
    return {};
  }
  KVCacheCapacity capacity = *profiled_cache_capacity_;
  CacheBlockCounts cache_blocks = hbm;
  cache_blocks.erase(BlockType::EMBEDDING);
  if (!capacity.set_block_counts(cache_blocks)) {
    return {};
  }
  const auto embedding = hbm.find(BlockType::EMBEDDING);
  if (embedding != hbm.end() &&
      embedding->second != (capacity.swa_count() > 0 ? capacity.swa_count()
                                                     : capacity.n_blocks())) {
    return {};
  }
  const WorkerImpl& owner = cache_layout_worker();
  const KVCacheShape shape = owner.make_cache_shape(capacity);
  const ModelArgs& args = owner.context_.get_model_args();
  const int32_t kv_split = parallel_args_.kv_split_size_effective();
  if (shape.has_grouped_cache_layout()) {
    CHECK_EQ(kv_split, 1) << "DSV4 grouped cache does not support KV split.";
  }
  const auto offload_error = validate_host_cache_options({
      .enable_host_cache = options_.host_cache_enabled(),
      .supports_host_kv_offload = Platform::supports_host_kv_offload(),
      .enable_prefix_cache = options_.enable_prefix_cache(),
      .enable_disagg_pd = options_.enable_disagg_pd(),
      .enable_kvcache_store = options_.cache_store_enabled(),
      .instance_role = options_.instance_role(),
      .has_key_cache_shape =
          shape.has_key_cache_shape() && capacity.has_kv_cache(),
      .has_grouped_cache_layout = shape.has_grouped_cache_layout(),
      .supports_grouped_cache_offload =
          util::is_deepseek_v4_model_type(args.model_type()),
      .has_conv_cache_shape = shape.has_conv_cache_shape(),
      .has_ssm_cache_shape = shape.has_ssm_cache_shape(),
      .kv_cache_dtype = options_.kv_cache_dtype(),
      .indexer_cache_dtype =
          KVCacheConfig::get_instance().indexer_cache_dtype(),
      .model_type = args.model_type(),
      .is_npu_platform = Platform::is_npu(),
      .needs_transfer_folding =
          (Platform::requires_dsa_indexer_cache_replication() &&
           kv_split > 1) ||
          SpeculativeConfig::draft_replicated_block_pages(
              options_.speculative_algorithm(), kv_split) > 1,
  });
  if (offload_error.has_value()) {
    LOG(ERROR) << *offload_error;
    return {};
  }
  const InstanceRole role = options_.instance_role();
  const bool with_transfer =
      options_.enable_disagg_pd() &&
      (role == InstanceRole::PREFILL || role == InstanceRole::DECODE);
  allocating_profiled_cache_ = true;
  const bool success = with_transfer ? allocate_kv_cache_with_transfer(shape)
                                     : allocate_kv_cache(shape);
  allocating_profiled_cache_ = false;
  CacheAllocation result;
  result.ok = success;
  if (success) {
    result.hbm = owner.allocated_hbm_blocks(shape);
    const CacheBlockCounts embedding_blocks = allocated_embedding_blocks();
    result.hbm.insert(embedding_blocks.begin(), embedding_blocks.end());
    const auto transfer = owner.get_hierarchy_kv_cache_transfer();
    if (transfer != nullptr) {
      result.host = transfer->host_block_counts();
    }
  }
  return result;
}

folly::SemiFuture<bool> WorkerImpl::pull_kv_blocks_async(
    uint64_t src_cluster_id,
    const std::string& src_addr,
    const std::vector<KVTransferMapping>& mappings,
    const std::string& rpc_attempt_id) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  return kv_cache_transfer_->pull_kv_blocks_async(
      src_cluster_id, src_addr, mappings, rpc_attempt_id);
#else
  folly::Promise<bool> promise;
  auto future = promise.getSemiFuture();
  (void)src_cluster_id;
  (void)src_addr;
  (void)mappings;
  promise.setValue(false);
  return future;
#endif
}

uint32_t WorkerImpl::transfer_kv_blocks(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  if (hierarchy_kv_cache_transfer_ != nullptr) {
    // TransferBlocks is handled outside the model execution executor. Do not
    // enqueue offload here: it would serialize forward work behind D2H/Store.
    return hierarchy_kv_cache_transfer_->transfer_kv_blocks(
        batch_id, block_transfer_info);
  }
  return 0;
}

std::shared_ptr<HierarchyKVCacheTransfer>
WorkerImpl::create_hierarchy_kv_cache_transfer() {
  CHECK(options_.host_cache_enabled())
      << "Hierarchy KV cache transfer requires Host cache blocks.";
  CHECK_GT(options_.dp_size(), 0u);
  CHECK_EQ(options_.world_size() % options_.dp_size(), 0u);
  CHECK_GT(options_.cp_size(), 0u);
  const uint32_t dp_local_size =
      static_cast<uint32_t>(options_.world_size() / options_.dp_size());
  CHECK_EQ(dp_local_size % options_.cp_size(), 0u);
  const auto& parallel_args = context_.get_parallel_args();
  const int32_t worker_rank = parallel_args.rank();
  CHECK_GE(worker_rank, 0);
  const uint32_t worker_id = static_cast<uint32_t>(worker_rank);
  const int32_t host_cache_local_world_size =
      parallel_args.host_cache_local_world_size_;
  const int32_t host_cache_local_rank = parallel_args.host_cache_local_rank_;
  CHECK_GT(host_cache_local_world_size, 0);
  CHECK_GE(host_cache_local_rank, 0);
  CHECK_LT(host_cache_local_rank, host_cache_local_world_size);
  std::vector<int32_t> token_stripes(dp_local_size);
  {
    const int32_t split_size = parallel_args.kv_split_size_effective();
    CHECK_GT(split_size, 0);
    CHECK_EQ(dp_local_size % split_size, 0U);
    const bool adjacent_dcp = parallel_args.cp_size() == 1 &&
                              (parallel_args.dcp_topology_.has_value() ||
                               parallel_args.dcp_group_ != nullptr);
    for (uint32_t rank = 0; rank < dp_local_size; ++rank) {
      token_stripes[rank] = adjacent_dcp ? rank % split_size
                                         : rank / (dp_local_size / split_size);
    }
    CHECK_EQ(token_stripes.at(worker_id % dp_local_size),
             parallel_args.kv_split_rank());
  }
  const std::string launch_address = options_.master_node_addr().value_or("");
  CHECK(!launch_address.empty())
      << "Shared Host cache requires the instance's launch address.";
  std::string host_cache_instance_key =
      options_.model_id() + ":" + launch_address;
  if (!options_.host_block_counts().empty()) {
    // Explicit-capacity callers can place independent arenas in one process.
    host_cache_instance_key += ":node=" + std::to_string(options_.node_rank());
  }
  HierarchyKVCacheTransfer::Options transfer_options;
  transfer_options
      .kv_split_full_domain_size(static_cast<int32_t>(dp_local_size))
      .kv_split_size(parallel_args.kv_split_size_effective())
      .max_host_memory_utilization(options_.max_host_memory_utilization())
      .store_memory_utilization(options_.store_memory_utilization())
      .host_block_counts(options_.host_block_counts())
      .instance_role(options_.instance_role())
      .layers_wise_copy_batchs(options_.layers_wise_copy_batchs())
      .enable_kvcache_store(options_.cache_store_enabled())
      .store_protocol(options_.store_protocol())
      .store_rdma_devices(options_.store_rdma_devices())
      .store_master_server_address(options_.store_master_server_address())
      .store_metadata_server(options_.store_metadata_server())
      .store_local_hostname(options_.store_local_hostname())
      .store_namespace(options_.model_id())
      .store_worker_id(worker_id)
      .host_cache_world_size(options_.world_size())
      .host_cache_local_rank(host_cache_local_rank)
      .host_cache_local_world_size(host_cache_local_world_size)
      .host_cache_token_stripe_by_rank(std::move(token_stripes))
      .host_cache_instance_key(std::move(host_cache_instance_key));
  return std::make_shared<HierarchyKVCacheTransfer>(transfer_options, device_);
}

void WorkerImpl::bind_hierarchy_kv_cache_transfer(
    std::shared_ptr<HierarchyKVCacheTransfer> transfer,
    HierarchyKVCacheTransfer::CacheRole role,
    const Stream* producer_stream,
    std::string store_key_component) {
  CHECK(producer_stream != nullptr) << "Producer stream must not be null.";
  set_hierarchy_kv_cache_transfer(std::move(transfer));
  hierarchy_kv_cache_role_ = role;
  hierarchy_kv_cache_producer_stream_ = producer_stream;
  hierarchy_kv_cache_store_key_component_ = std::move(store_key_component);
}

void WorkerImpl::register_hierarchy_kv_cache(
    HierarchyKVCacheTransfer& transfer,
    HierarchyKVCacheTransfer::CacheRole role,
    const Stream* producer_stream) {
  CHECK(hierarchy_kv_cache_transfer_context_.has_value())
      << "Hierarchy KV cache transfer context is not initialized.";
  CHECK(producer_stream != nullptr) << "Producer stream must not be null.";
  CHECK(!kv_caches_.empty()) << "kv_caches is not initialized.";

  HierarchyKVCacheTransfer::CacheRegistration registration;
  registration.role = role;
  if (prefill_layerwise_kv_cache_ != nullptr) {
    auto& prefill_cache = *prefill_layerwise_kv_cache_;
    registration.device_kv_caches = &prefill_cache.host_caches();
    registration.host_backed_device = true;
    registration.restore_owner = prefill_cache.owns_host_pool_restore();
    registration.restore_callbacks = HierarchyKVCacheTransfer::RestoreCallbacks{
        .register_restore =
            [&prefill_cache](uint64_t batch_id,
                             const std::vector<BlockTransferInfo>& transfers) {
              prefill_cache.register_host_restore(batch_id, transfers);
            },
        .layer_ready =
            [&prefill_cache](uint64_t batch_id, int64_t layer) {
              prefill_cache.publish_host_restore_layer(batch_id, layer);
            },
        .complete_rejected_restore =
            [&prefill_cache](uint64_t batch_id) {
              prefill_cache.complete_host_restore(batch_id);
            },
        .fail_restore =
            [&prefill_cache] { prefill_cache.fail_host_restore(); }};
  } else {
    registration.device_kv_caches = &kv_caches_;
  }
  registration.kv_cache_shape =
      hierarchy_kv_cache_transfer_context_->kv_cache_shape;
  registration.create_options =
      hierarchy_kv_cache_transfer_context_->create_options;
  registration.tensor_layout =
      make_cache_tensor_layout_context(parallel_args_,
                                       context_.get_model_args(),
                                       options_.block_size(),
                                       linear_attention_policy_);
  apply_cache_shape_layout(registration.kv_cache_shape,
                           &registration.tensor_layout);
  registration.producer_stream = producer_stream;
  registration.store_key_component = hierarchy_kv_cache_store_key_component_;
  if (registration.store_key_component.empty()) {
    registration.store_key_component =
        role == HierarchyKVCacheTransfer::CacheRole::TARGET ? "main" : "draft";
  }
  transfer.register_cache(std::move(registration));
}

void WorkerImpl::set_hierarchy_kv_cache_transfer(
    std::shared_ptr<HierarchyKVCacheTransfer> transfer) {
  CHECK(transfer != nullptr) << "Hierarchy KV cache transfer must not be null.";
  CHECK(hierarchy_kv_cache_transfer_ == nullptr)
      << "Hierarchy KV cache transfer is already initialized.";
  hierarchy_kv_cache_transfer_ = std::move(transfer);
}

std::shared_ptr<HierarchyKVCacheTransfer>
WorkerImpl::get_hierarchy_kv_cache_transfer() const {
  return hierarchy_kv_cache_transfer_;
}

void WorkerImpl::clear_hierarchy_kv_cache_transfer() {
  hierarchy_kv_cache_transfer_.reset();
  hierarchy_kv_cache_role_.reset();
  hierarchy_kv_cache_producer_stream_ = nullptr;
  hierarchy_kv_cache_store_key_component_.clear();
}

void WorkerImpl::set_hierarchy_layer_synchronizer(
    ModelInputParams& input_params) {
  CHECK(!input_params.meta.requires_host_restore ||
        hierarchy_kv_cache_transfer_ != nullptr)
      << "Missing Host restore manager at batch_id="
      << input_params.meta.batch_id;
  if (hierarchy_kv_cache_transfer_ != nullptr) {
    hierarchy_kv_cache_transfer_->set_layer_synchronizer(input_params);
  }
}

std::vector<uint8_t> WorkerImpl::prefetch_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreGetStats* stats) {
  if (hierarchy_kv_cache_transfer_ == nullptr) {
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  return hierarchy_kv_cache_transfer_->prefetch_kv_blocks(block_transfer_info,
                                                          stats);
}

std::vector<uint8_t> WorkerImpl::probe_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (hierarchy_kv_cache_transfer_ == nullptr) {
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  return hierarchy_kv_cache_transfer_->probe_kv_blocks(block_transfer_info);
}

int64_t WorkerImpl::get_active_activation_memory() {
  return DeviceMonitor::get_instance()
      .get_device_stats(device_.index())
      .active_activation_memory;
}

void WorkerImpl::init_hierarchy_kv_cache_transfer(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& kv_cache_create_options) {
  CHECK(!hierarchy_kv_cache_transfer_context_.has_value())
      << "Hierarchy KV cache transfer context is already initialized.";
  hierarchy_kv_cache_transfer_context_.emplace(
      HierarchyKVCacheTransferContext{kv_cache_shape, kv_cache_create_options});
  if (options_.cache_store_enabled()) {
    CHECK(options_.host_cache_enabled())
        << "KV cache Store requires Host cache blocks.";
  }
  if (!options_.host_cache_enabled()) {
    return;
  }

  if (hierarchy_kv_cache_transfer_ == nullptr) {
    std::shared_ptr<HierarchyKVCacheTransfer> transfer =
        create_hierarchy_kv_cache_transfer();
    register_hierarchy_kv_cache(*transfer,
                                HierarchyKVCacheTransfer::CacheRole::TARGET,
                                compute_stream_.get());
    CHECK(transfer->finalize_registration());
    set_hierarchy_kv_cache_transfer(std::move(transfer));
    return;
  }

  CHECK(hierarchy_kv_cache_role_.has_value())
      << "Pre-bound hierarchy KV cache transfer is missing a cache role.";
  CHECK(hierarchy_kv_cache_producer_stream_ != nullptr)
      << "Pre-bound hierarchy KV cache transfer is missing a producer stream.";
  register_hierarchy_kv_cache(*hierarchy_kv_cache_transfer_,
                              hierarchy_kv_cache_role_.value(),
                              hierarchy_kv_cache_producer_stream_);
}
void WorkerImpl::prepare_mla_prefixcache_inputs(
    ModelInputParams& input_params) {
  const bool has_prefixcache_metadata =
      input_params.meta.num_sequences > 0 &&
      input_params.attention.device.kv_cache_tokens_nums.defined() &&
      input_params.attention.device.kv_cache_tokens_nums.numel() > 0 &&
      input_params.attention.device.q_seq_lens.defined() &&
      input_params.attention.device.q_seq_lens.numel() > 0;
  if (!has_prefixcache_metadata) {
    return;
  }
  int32_t sum_prefix =
      input_params.attention.device.kv_cache_tokens_nums.sum().item<int>();
  const auto workspace_options =
      torch::TensorOptions().dtype(dtype_).device(device_);
  input_params.attention.device.history_compressed_kv =
      torch::empty({sum_prefix, context_.get_model_args().kv_lora_rank()},
                   workspace_options);

  input_params.attention.device.history_k_rope =
      torch::empty({sum_prefix, context_.get_model_args().qk_rope_head_dim()},
                   workspace_options);

  input_params.attention.device.ring_cur_seqlen =
      torch::stack({input_params.attention.device.q_seq_lens,
                    input_params.attention.device.q_seq_lens})
          .to(device_);

  input_params.attention.device.ring_cache_seqlen =
      torch::stack(
          {input_params.attention.device.q_seq_lens,
           input_params.attention.device.kv_cache_tokens_nums.to(device_)})
          .to(device_);

  input_params.attention.host.ring_cur_seqlen =
      tensor_to_vector<int32_t>(input_params.attention.device.ring_cur_seqlen);
  input_params.attention.host.ring_cache_seqlen = tensor_to_vector<int32_t>(
      input_params.attention.device.ring_cache_seqlen);
}

int64_t WorkerImpl::get_num_layers() const {
  int64_t num_layers = context_.get_model_args().n_layers();
#if !defined(USE_NPU)
  if (is_spec_draft_) {
    // for MTP draft models, the number of layers is the number of nextn
    // predict layers
    int64_t num_nextn_predict_layers =
        context_.get_model_args().num_nextn_predict_layers();
    if (num_nextn_predict_layers > 0) {
      return num_nextn_predict_layers;
    }
  }
#endif
  return num_layers;
}

}  // namespace xllm
