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

#include "vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>

#include "common/constants.h"
#include "common/device_monitor.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/framework/config/load_config.h"
#if defined(USE_NPU)
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#endif
#include "core/framework/kv_cache_transfer/kv_transfer_completion.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/sampling/sampler.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/state_dict/state_dict.h"
#include "models/llm/py_causal_lm.h"
#include "models/model_registry.h"
#include "runtime/params_utils.h"
#include "util/scope_guard.h"
#include "util/threadpool.h"
#include "util/timer.h"

namespace xllm {

namespace {

void wait_input_ready_events(const ForwardInput& input, const Stream& stream) {
  CHECK(stream.wait_event(input.metadata_ready_event))
      << "failed to wait ForwardInput metadata ready event";
}

StreamEventPtr record_current_stream_event(const Device& device) {
  std::unique_ptr<Stream> stream = device.current_stream();
  return stream->record_event_or_sync();
}

torch::Tensor select_hidden_rows(const torch::Tensor& hidden_states,
                                 const torch::Tensor& selected_idxes) {
  if (!hidden_states.defined() || !selected_idxes.defined() ||
      selected_idxes.numel() == 0) {
    return torch::Tensor();
  }
  torch::Tensor idxes = selected_idxes.to(
      torch::dtype(torch::kLong).device(hidden_states.device()),
      /*non_blocking=*/false);
  return hidden_states.index_select(/*dim=*/0, idxes).contiguous();
}

// Only received items carry an mm_item_index; locally processed media does not.
bool holds_received_embeddings(const MMBatchData& mm_data) {
  for (const auto& entry : mm_data.mm_data_vec()) {
    if (entry.empty() || !entry.hold<MMItemVec>()) {
      continue;
    }
    for (const auto& item : entry.items<MMItemVec>()) {
      if (item.state().mm_item_index().has_value() && item.is_embedded()) {
        return true;
      }
    }
  }
  return false;
}

std::unique_ptr<EmbeddingReceivePool> make_embedding_receive_pool(
    uint32_t rank,
    const torch::Device& device,
    const runtime::Options& options) {
  EmbeddingReceivePool::Options pool_options;
  pool_options.slab.capacity_bytes =
      options.embedding_receive_pool_size() * kBytesPerMiB;
  pool_options.rank = rank;
  pool_options.slab.device = device;
#if defined(USE_NPU)
  pool_options.open_memory = [port = options.transfer_listen_port()](
                                 RegisteredSlabPool::Options& slab,
                                 std::string& endpoint) {
    auto transfer = MooncakeEmbeddingTransfer::open(port, slab.device);
    if (!transfer) {
      return false;
    }
    endpoint = transfer->endpoint();
    slab = MooncakeEmbeddingTransfer::build_slab_options(
        transfer, slab.capacity_bytes, slab.device);
    return true;
  };
  pool_options.record_release_event = [receive_device = device] {
    Device device(receive_device);
    device.set_device();
    // The event fences only the deleter's stream. Order it after all consumers
    // or wait on the host before dropping the final alias. NO_SYNC collectors
    // retain inputs through ready_event.
    StreamEventPtr event = device.current_stream()->record_event();
    CHECK(event) << "Embedding receive release event unavailable";
    return [event = std::move(event), device]() {
      device.set_device();
      return event->query();
    };
  };
#endif
  return std::make_unique<EmbeddingReceivePool>(std::move(pool_options));
}

}  // namespace

VLMWorkerImpl::VLMWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  if (options.embedding_receive_pool_size() > 0) {
    embedding_receive_pool_ = make_embedding_receive_pool(
        static_cast<uint32_t>(parallel_args.rank()), device, options);
  }
  device_.set_device();
}

VLMWorkerImpl::~VLMWorkerImpl() { shutdown_embedding_resources(); }

EmbeddingReceivePool* VLMWorkerImpl::ready_pool() {
  return embedding_receive_ready_ ? embedding_receive_pool_.get() : nullptr;
}

EmbeddingReceivePreparation VLMWorkerImpl::prepare_embedding_receive(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    std::vector<EmbeddingReceiveItem> items) {
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return WorkerImpl::prepare_embedding_receive(
        request_uid, attach_id, late_prepare_fence_unix_ms, std::move(items));
  }
  // The master sends only the rows; the pool owns columns and dtype.
  return pool->prepare(
      request_uid, attach_id, late_prepare_fence_unix_ms, std::move(items));
}

std::vector<EmbeddingTargetAck> VLMWorkerImpl::report_embedding_delivery(
    std::span<const EmbeddingTargetReport> reports) {
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return {};
  }
  return pool->report_batch(reports);
}

bool VLMWorkerImpl::finish_embedding_receive(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  auto* pool = ready_pool();
  return pool != nullptr && pool->finish(request_uid,
                                         late_prepare_fence_unix_ms,
                                         not_written_mm_item_indices);
}

bool VLMWorkerImpl::init_embedding_resources() {
  if (embedding_receive_pool_ == nullptr) {
    return false;
  }
  // The pool sizes every received row from the loaded model.
  const auto dim = embedding_dim(context_.get_model_args());
  if (!dim || !embedding_receive_pool_->init(*dim, dtype_)) {
    return false;
  }
  embedding_receive_ready_ = true;
  return true;
}

bool VLMWorkerImpl::shutdown_embedding_resources() {
  if (embedding_receive_pool_ == nullptr) {
    return false;
  }
  // Mirror the destructor: receive aliases must not outlive the event loop.
  retire_pending_steps();
  // The pool acknowledges reports while it drains, so readiness must stay set
  // until it has stopped; only then do the control RPCs get refused here.
  embedding_receive_pool_->shutdown(kEmbeddingShutdownTimeout);
  embedding_receive_ready_ = false;
  return true;
}

void VLMWorkerImpl::attach_received_embeddings(ForwardInput& input) {
  // TODO: Once only the driver rank receives embeddings, broadcast them from
  // the driver here instead of reading a per-rank receive pool.
  auto* pool = ready_pool();
  if (pool == nullptr) {
    return;
  }
  auto& mm_data = input.input_params.multimodal.mm_data;
  const auto& scheduled = mm_data.mm_data_vec();
  const auto& sequence_attach_ids =
      input.input_params.embedding.sequence_attach_ids;
  std::vector<EmbeddingReceivePool::Acquisition> acquisitions;
  std::vector<std::pair<size_t, size_t>> locations;
  for (size_t entry_index = 0; entry_index < scheduled.size(); ++entry_index) {
    const auto& entry = scheduled[entry_index];
    if (entry.empty() || !entry.hold<MMItemVec>()) {
      continue;
    }
    const auto& items = entry.items<MMItemVec>();
    for (size_t item_index = 0; item_index < items.size(); ++item_index) {
      const auto& state = items[item_index].state();
      const auto item_identity = state.mm_item_index();
      // Locally processed media has no multimodal item index.
      if (!item_identity.has_value()) {
        continue;
      }
      const int32_t seq_index = state.seq_index();
      CHECK(seq_index >= 0 &&
            static_cast<size_t>(seq_index) < sequence_attach_ids.size())
          << "Received embedding has no owning sequence: seq_index="
          << seq_index;
      const std::string& attach_id = sequence_attach_ids[seq_index];
      CHECK(!attach_id.empty())
          << "Received embedding has no attach id: seq_index=" << seq_index;
      acquisitions.emplace_back(
          EmbeddingReceivePool::Acquisition{attach_id, *item_identity});
      locations.emplace_back(entry_index, item_index);
    }
  }
  if (acquisitions.empty()) {
    return;
  }
  auto received = pool->acquire_received_embeddings(acquisitions);
  CHECK_EQ(received.size(), acquisitions.size());
  if (std::none_of(received.begin(), received.end(), [](const auto& embedding) {
        return embedding.has_value();
      })) {
    return;
  }
  auto entries = std::move(mm_data).take_entries();
  for (size_t index = 0; index < received.size(); ++index) {
    if (!received[index].has_value()) {
      continue;
    }
    auto& item = entries[locations[index].first]
                     .items<MMItemVec>()[locations[index].second];
    item.mutable_data()[get_embedding_key(item.type())] =
        std::move(*received[index]);
  }
  // EncoderExecutor gathers the scheduled tensors from these entries.
  mm_data.batch(std::move(entries), /*materialize_tensors=*/false);
}

bool VLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  // initialize model
  context.set_encoder_embedding_mode(false);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);
  model_executor_->set_dp_process_group(
      context.get_parallel_args().dp_local_process_group_);
  return true;
}

std::optional<ForwardOutput> VLMWorkerImpl::step(const ForwardInput& input) {
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap()) {
      aclrtStream current_stream =
          c10_npu::getCurrentNPUStream(device_.index()).stream();
      atb::Context* atb_context =
          const_cast<atb::Context*>(context_.get_atb_context());
      atb_context->SetExecuteStream(current_stream);
      std::unique_ptr<Stream> stream = device_.current_stream();
      wait_input_ready_events(input, *stream);
      return step_internal(input, ForwardSyncPolicy::LEGACY);
    } else {
      SET_ATB_EXECUTE_STREAM(compute_stream_, device_, context_);
      wait_input_ready_events(input, *compute_stream_);
      return step_internal(input, ForwardSyncPolicy::LEGACY);
    }
#else
    std::unique_ptr<Stream> stream = device_.current_stream();
    wait_input_ready_events(input, *stream);
    return step_internal(input, ForwardSyncPolicy::LEGACY);
#endif
  }
  std::unique_ptr<Stream> stream = device_.current_stream();
  wait_input_ready_events(input, *stream);
  return step_internal(input, ForwardSyncPolicy::LEGACY);
}

std::optional<ForwardOutput> VLMWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream) {
  return execute_no_sync_on_stream(
      input, compute_stream, /*record_ready_event=*/true);
}

std::optional<ForwardOutput> VLMWorkerImpl::execute_no_sync_on_stream(
    const ForwardInput& input,
    Stream& compute_stream,
    bool record_ready_event) {
  const ForwardSyncPolicy sync_policy = ForwardSyncPolicy::NO_SYNC;
  c10::StreamGuard stream_guard = compute_stream.set_stream_guard();
  if (::xllm::LoadConfig::get_instance().enable_manual_loader()) {
#if defined(USE_NPU)
    if (!enable_schedule_overlap()) {
      aclrtStream current_acl_stream =
          c10_npu::getCurrentNPUStream(device_.index()).stream();
      atb::Context* atb_context =
          const_cast<atb::Context*>(context_.get_atb_context());
      atb_context->SetExecuteStream(current_acl_stream);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy, record_ready_event);
    } else {
      SET_ATB_EXECUTE_STREAM((&compute_stream), device_, context_);
      wait_input_ready_events(input, compute_stream);
      return step_internal(input, sync_policy, record_ready_event);
    }
#else
    wait_input_ready_events(input, compute_stream);
    return step_internal(input, sync_policy, record_ready_event);
#endif
  }
  wait_input_ready_events(input, compute_stream);
  return step_internal(input, sync_policy, record_ready_event);
}

std::vector<std::vector<int32_t>> VLMWorkerImpl::get_prompt_lookup_hints() {
  auto* python_model = dynamic_cast<PyCausalLM*>(model_.get());
  if (python_model == nullptr) {
    return {};
  }
  pybind11::gil_scoped_acquire gil;
  pybind11::object top_model = python_model->python_model();
  if (!pybind11::hasattr(top_model, "get_prompt_lookup_hints")) {
    return {};
  }
  return top_model.attr("get_prompt_lookup_hints")()
      .cast<std::vector<std::vector<int32_t>>>();
}

std::optional<ForwardOutput> VLMWorkerImpl::step_internal(
    const ForwardInput& input,
    ForwardSyncPolicy sync_policy,
    bool record_ready_event) {
  Timer timer;
  KVTransferCompletion kv_transfers;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  std::shared_ptr<KVPushSynchronizerImpl> layer_synchronizer;
#endif
  std::unique_ptr<Stream> push_stream = device_.current_stream();
  bool push_finished = false;
  bool push_aborted = false;
  const std::vector<std::string> canonical_request_ids =
      canonical_transfer_request_ids(input.transfer_kv_infos);

  // Install cleanup before starting PUSH: startup and model execution can both
  // throw after a transfer has begun waiting for layer events. The current
  // stream must stop using those events before abort wakes the transfer.
  auto abort_push = [&]() {
    if (push_aborted) {
      return;
    }
    push_aborted = true;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
    if (layer_synchronizer) {
      CHECK_EQ(push_stream->synchronize(), 0);
      layer_synchronizer->abort();
    }
#endif
  };
  auto fail_aborted_push = [&]() {
    abort_push();
    if (options_.kv_cache_transfer_mode() == "PUSH" &&
        !canonical_request_ids.empty()) {
      KVTransferTaskResult result;
      result.request_ids = canonical_request_ids;
      result.error_code = KVTransferErrorCode::FAILED;
      kv_transfers.add(folly::makeSemiFuture(std::vector<KVTransferTaskResult>{
                           std::move(result)}),
                       canonical_request_ids);
    }
  };
  ScopeGuard push_guard([&]() {
    if (!push_finished) {
      abort_push();
      // Drain real writes before input/block ownership can leave this frame.
      // Do not enter cross-rank collectives while propagating an exception.
      kv_transfers.wait();
    }
  });
  if (options_.kv_cache_transfer_mode() == "PUSH" &&
      !input.transfer_kv_infos.empty()) {
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
#if defined(USE_NPU)
    layer_synchronizer = std::make_shared<NPULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MLU)
    layer_synchronizer = std::make_shared<MLULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_DCU)
    layer_synchronizer = std::make_shared<DCULayerSynchronizerImpl>(
        context_.get_model_args().n_layers());
#elif defined(USE_MUSA)
    layer_synchronizer = std::make_shared<MUSALayerSynchronizer>(
        context_.get_model_args().n_layers());
#endif
    CHECK(kv_cache_transfer_ != nullptr);
    const_cast<ModelInputParams&>(input.input_params)
        .parallel.layer_synchronizer = layer_synchronizer;
    kv_transfers.add(
        kv_cache_transfer_->push_kv_blocks_async(input.transfer_kv_infos,
                                                 context_.get_parallel_args(),
                                                 layer_synchronizer,
                                                 is_spec_draft_),
        canonical_request_ids);
#else
    LOG(FATAL) << "VLM KV PUSH requires a supported transfer platform";
#endif
  }
  auto finish_push = [&]() {
    KvPushFailureIds failures =
        finalize_kv_push_failures(kv_transfers,
                                  input.transfer_kv_infos,
                                  options_.kv_cache_transfer_mode(),
                                  options_.instance_role(),
                                  context_.get_parallel_args(),
                                  device_);
    push_finished = true;
    return failures;
  };
  const bool empty_shard =
      input.input_params.meta.num_sequences == 0 &&
      (!input.token_ids.defined() || input.token_ids.numel() == 0);
  if (empty_shard) {
    fail_aborted_push();
    ForwardOutput output;
    KvPushFailureIds failures = finish_push();
    output.failed_request_ids = std::move(failures.failed_request_ids);
    output.unsafe_request_ids = std::move(failures.unsafe_request_ids);
    return output;
  }

  // Checked before forward because an encoder cache hit can also embed items.
  const bool reads_received_embeddings =
      holds_received_embeddings(input.input_params.multimodal.mm_data);
  // TODO guojinrong, to adapt multi stream parallel later
  // call model executor forward to get hidden states
  auto model_output = model_executor_->forward(
      input.token_ids, input.positions, kv_caches_, input.input_params);
  if (!model_output.hidden_states.defined()) {
    fail_aborted_push();
    KvPushFailureIds failures = finish_push();
    if (!reads_received_embeddings) {
      if (failures.failed_request_ids.empty()) {
        return std::nullopt;
      }
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }

    ForwardOutput completed;
    completed.failed_request_ids = std::move(failures.failed_request_ids);
    completed.unsafe_request_ids = std::move(failures.unsafe_request_ids);
    if (sync_policy != ForwardSyncPolicy::NO_SYNC) {
      CHECK_EQ(device_.current_stream()->synchronize(), 0);
      return completed;
    }
    // The input copy keeps received embedding aliases alive until the
    // collector observes ready_event.
    completed.retained_inputs.emplace_back(
        std::make_shared<ForwardInput>(input));
    completed.ready_event = record_current_stream_event(device_);
    return completed;
  }
  auto& sampling_params = input.sampling_params;
  const bool has_aux_hidden_states = model_output.aux_hidden_states.defined();
  torch::Tensor logits;
  torch::Tensor lm_head_selected_token_idxes;
  torch::Tensor selected_hidden_from_lm_head;
  torch::Tensor selected_aux_hidden;
  torch::Tensor selected_hidden_for_target_cache;
  if (sampling_params.selected_token_idxes.defined()) {
    lm_head_selected_token_idxes = choose_lm_head_selected_token_idxes(
        sampling_params.selected_token_idxes,
        input.input_params,
        context_.get_parallel_args(),
        model_output.hidden_states.size(0),
        model_output.hidden_states.device());
    if (options_.enable_speculative_decode()) {
      logits = model_->logits(model_output.hidden_states,
                              lm_head_selected_token_idxes,
                              selected_hidden_from_lm_head);
      if (has_aux_hidden_states) {
        selected_aux_hidden = select_hidden_rows(model_output.aux_hidden_states,
                                                 lm_head_selected_token_idxes);
      } else if (selected_hidden_from_lm_head.defined()) {
        selected_hidden_for_target_cache = selected_hidden_from_lm_head;
      } else if (!input.input_params.meta.batch_forward_type.is_decode() &&
                 !is_spec_draft_) {
        selected_hidden_for_target_cache = select_hidden_rows(
            model_output.hidden_states, lm_head_selected_token_idxes);
      }
    } else {
      logits = model_->logits(model_output.hidden_states,
                              lm_head_selected_token_idxes);
    }
  }

  if (!enable_schedule_overlap() && !driver_ && !dp_driver_ &&
      !options_.enable_speculative_decode()) {
    if (sync_policy == ForwardSyncPolicy::LEGACY) {
      auto ret = device_.synchronize_default_stream();
      (void)ret;
    }
    auto failures = finish_push();
    if (!failures.failed_request_ids.empty()) {
      return make_failed_output(std::move(failures.failed_request_ids),
                                std::move(failures.unsafe_request_ids));
    }
    return std::nullopt;
  }

  ForwardOutput output;
  if (sampling_params.selected_token_idxes.defined()) {
    if (!input.skip_sampling_for_logits_only) {
      output.sample_output = sample(logits, sampling_params);
      synchronize_sampled_tokens_for_schedule_overlap(
          output.sample_output.next_tokens, sampling_params);
    }
    output.logits = logits;
    COUNTER_ADD(execution_latency_seconds_sampling, timer.elapsed_seconds());

    // carry over the sampling params
    output.do_sample = sampling_params.do_sample;
    output.logprobs = sampling_params.logprobs;
    output.max_top_logprobs = sampling_params.max_top_logprobs;
  }
  // Keep CTC side outputs independently of the encoder embedding cache.
  // Restore outputs by key for audio items carried in this step.
  auto& mm_data = input.input_params.multimodal.mm_data;
  if (mm_data.valid()) {
    MMSideOutputCacheVisitor cache_visitor(mm_side_output_cache_);
    mm_data.foreach (static_cast<MMData::IVisitor&>(cache_visitor));
    MMSideOutputCollectVisitor ctc_output(
        input.input_params.meta.num_sequences);
    mm_data.foreach (static_cast<MMData::IVisitor&>(ctc_output));
    output.sample_output.mm_dict_vec = ctc_output.finish();
  }

  if (options_.enable_speculative_decode()) {
    const torch::Tensor& embeddings =
        get_hidden_states_for_drafter(model_output);
    if (!input.input_params.meta.batch_forward_type.is_decode() &&
        !is_spec_draft_) {
      output.sample_output.embeddings = embeddings;
      if (selected_hidden_for_target_cache.defined()) {
        output.sample_output.selected_embeddings =
            selected_hidden_for_target_cache;
      }
    } else if (sampling_params.selected_token_idxes.defined()) {
      if (selected_aux_hidden.defined()) {
        output.sample_output.embeddings = selected_aux_hidden;
      } else if (selected_hidden_from_lm_head.defined()) {
        output.sample_output.embeddings = selected_hidden_from_lm_head;
      } else {
        output.sample_output.embeddings =
            select_hidden_rows(embeddings, lm_head_selected_token_idxes);
      }
    }
  }

  KvPushFailureIds push_failures = finish_push();
  output.failed_request_ids = std::move(push_failures.failed_request_ids);
  output.unsafe_request_ids = std::move(push_failures.unsafe_request_ids);
  if (sync_policy == ForwardSyncPolicy::NO_SYNC) {
    output.retained_inputs.emplace_back(std::make_shared<ForwardInput>(input));
    if (record_ready_event && enable_schedule_overlap()) {
      output.ready_event = record_current_stream_event(device_);
    }
    return output;
  }

  int32_t ret = device_.synchronize_default_stream();
  CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  DeviceMonitor::get_instance().update_active_activation_memory(
      device_.index());
  return output;
}

std::optional<ForwardOutput> VLMWorkerImpl::step_for_schedule_overlap(
    ForwardInput& input) {
  if (has_linear_attention_layers(context_.get_model_args())) {
    c10::StreamGuard state_guard = compute_stream_->set_stream_guard();
    prepare_linear_state_cache(input.input_params);
  }
  return execute_no_sync_on_stream(input, *compute_stream_);
}

ForwardInput
VLMWorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
    ForwardInput& input) {
  c10::StreamGuard stream_guard = compute_stream_->set_stream_guard();
  CHECK(compute_stream_->wait_event(last_step_output_.ready_event))
      << "failed to wait last step output ready event";
  // Order replace_token's in-place token_ids rewrite after the async H2D that
  // fills token_ids on prepare_stream_.
  wait_input_ready_events(input, *compute_stream_);
  return WorkerImpl::update_input_by_last_step_output_for_schedule_overlap(
      input);
}

}  // namespace xllm
