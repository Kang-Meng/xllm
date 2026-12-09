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
#include "worker_service.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/errno.pb.h>
#include <brpc/stream.h>
#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/device_monitor.h"
#include "common/global_flags.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/distributed_runtime/comm_channel.h"
#include "core/distributed_runtime/worker_prefetch_session.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/speculative/speculative_token_stats.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache_transfer/hierarchy_kv_cache_transfer.h"
#include "framework/model/model_input_params.h"
#include "framework/request/sequence.h"
#include "framework/sampling/sampling_params.h"
#include "runtime/forward_params.h"
#include "runtime/params_utils.h"
#include "util/env_var.h"
#include "util/timer.h"
#include "worker.pb.h"

namespace xllm {
namespace {

int32_t get_num_decode_seqs_for_schedule_overlap(const ForwardInput& input) {
  if (input.sampling_params.sample_idxes.defined()) {
    return static_cast<int32_t>(input.sampling_params.sample_idxes.size(0));
  }

  if (!input.input_host_buffer_has_layout) {
    return 0;
  }

  ForwardInput unpacked_input;
  const bool unpacked = detail::unpack_from_input_host_buffer(
      input, torch::Device(torch::kCPU), unpacked_input);
  if (!unpacked || !unpacked_input.sampling_params.sample_idxes.defined()) {
    return 0;
  }
  return static_cast<int32_t>(
      unpacked_input.sampling_params.sample_idxes.size(0));
}

torch::Tensor clone_cpu_tensor_view(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  CHECK(tensor.device().is_cpu()) << "expected a CPU tensor view";
  return tensor.contiguous().clone();
}

void stabilize_schedule_overlap_host_views(ForwardInput& input) {
  input.token_ids_host = clone_cpu_tensor_view(input.token_ids_host);
  input.positions_host = clone_cpu_tensor_view(input.positions_host);
  for (auto& entry : input.input_params.host_block_tables) {
    entry.table = clone_cpu_tensor_view(entry.table);
  }
  if (!input.input_params.host_block_tables.contains(BlockType::SWA) &&
      input.input_params.host_block_tables.contains(BlockType::KV)) {
    input.input_params.attention.host.block_tables =
        input.input_params.host_block_tables.at(BlockType::KV);
  } else {
    input.input_params.attention.host.block_tables =
        clone_cpu_tensor_view(input.input_params.attention.host.block_tables);
  }
}

// Preformatted position tags for MULTI_COUNTER_ADD so the metrics loop does
// not allocate a fresh std::string per step per position.
std::vector<std::string> build_speculative_position_labels(
    const runtime::Options& options) {
  const int32_t num_speculative_tokens = options.num_speculative_tokens();
  if (num_speculative_tokens == 0) {
    return {};
  }
  std::vector<std::string> labels;
  labels.reserve(static_cast<size_t>(num_speculative_tokens));
  for (int32_t position = 0; position < num_speculative_tokens; ++position) {
    labels.emplace_back(std::to_string(position));
  }
  return labels;
}

// Store prefetch measurement runs on its own pool so a Store probe never
// delays a prefetch batch on the copy pool.
std::unique_ptr<ThreadPool> create_prefetch_stats_threadpool() {
  if (!util::store_prefetch_stats_enabled()) {
    return nullptr;
  }
  return std::make_unique<ThreadPool>(
      /*num_threads=*/1,
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.prefetch_stats");
}

}  // namespace

WorkerService::WorkerService(runtime::Options options,
                             const torch::Device& device)
    : options_(options),
      speculative_position_labels_(build_speculative_position_labels(options)),
      initialized_(false),
      device_(device) {
  device_.set_device();
  device_.init_device_context();
  stream_ = device_.get_stream_from_pool();
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/4,
      /*init_func=*/[this]() mutable { device_.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.request");
  prefetch_stats_threadpool_ = create_prefetch_stats_threadpool();
}

WorkerService::WorkerService(runtime::Options options,
                             const torch::Device& device,
                             std::unique_ptr<Worker> worker)
    : options_(options),
      speculative_position_labels_(build_speculative_position_labels(options)),
      initialized_(true),
      device_(device),
      worker_(std::move(worker)) {
  device_.set_device();
  device_.init_device_context();
  stream_ = device_.get_stream_from_pool();
  threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/4,
      /*init_func=*/[this]() mutable { device_.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"WorkerService.request");
  prefetch_stats_threadpool_ = create_prefetch_stats_threadpool();
}

WorkerService::~WorkerService() {
  if (polling_thread_) {
    stop_polling_.store(true, std::memory_order_relaxed);
    polling_thread_->join();
  }

  std::vector<std::shared_ptr<WorkerPrefetchSession>> sessions;
  {
    std::lock_guard<std::mutex> lock(prefetch_mutex_);
    sessions.reserve(prefetch_sessions_.size());
    for (const auto& weak_session : prefetch_sessions_) {
      if (auto session = weak_session.lock()) {
        sessions.emplace_back(std::move(session));
      }
    }
  }
  for (const auto& session : sessions) {
    session->shutdown();
  }
  threadpool_.reset();
  copy_threadpool_.reset();
  probe_threadpool_.reset();
  prefetch_stats_threadpool_.reset();
}

std::vector<SpeculativeTokenStats>
WorkerService::record_speculative_metrics_from_output(
    const ForwardOutput& output,
    const torch::Tensor& next_tokens) {
  if (output.is_graph_warmup || !output.is_speculative_verify) {
    return {};
  }

  SpeculativeOutputStats stats = calculate_speculative_output_stats(
      next_tokens, output.speculative_constrained_mask);
  record_speculative_output_stats(stats, speculative_position_labels_);
  return std::move(stats.sequence_stats);
}

void WorkerService::set_worker(std::unique_ptr<Worker> worker) {
  worker_ = std::move(worker);
  initialized_ = true;
}

void WorkerService::step(
    ForwardInput& fwd_input,
    torch::Tensor& next_tokens,
    torch::Tensor& logprobs,
    torch::Tensor& top_tokens,
    torch::Tensor& top_logprobs,
    torch::Tensor& embeddings,
    std::vector<std::vector<torch::Tensor>>& mm_embeddings,
    std::vector<SpeculativeTokenStats>& speculative_token_stats,
    std::vector<torch::Tensor>& dit_images,
    std::vector<std::string>& dit_text_output,
    std::vector<torch::Tensor>& dit_audio,
    torch::Tensor& expert_load_data,
    int64_t& prepared_token,
    torch::Tensor& src_seq_idxes,
    torch::Tensor& out_tokens,
    torch::Tensor& out_logprobs,
    std::vector<JsonObjectOutputError>& json_object_errors,
    std::vector<std::string>& failed_request_ids,
    std::vector<std::string>& unsafe_request_ids,
    std::vector<MMDict>& mm_dict_vec,
    std::vector<std::optional<EncoderResult>>& encoder_results) {
  speculative_token_stats.clear();
  mm_dict_vec.clear();
  const bool use_default_stream =
      !options_.enable_schedule_overlap() && options_.backend() == "llm";
  if (options_.enable_schedule_overlap()) {
    stabilize_schedule_overlap_host_views(fwd_input);
  }
  // execute model
  auto future = worker_->step_async(fwd_input);
  if (!options_.enable_schedule_overlap()) {
    auto forward_outputs = std::move(future).get();
    // convert ForwardOutput to proto::ForwardOutput which contain Tokens.
    if (forward_outputs) {
      DCHECK(forward_outputs.has_value()) << "Failed to execute model";
      auto& sample_output = forward_outputs.value().sample_output;
      const auto& beam_search_output =
          forward_outputs.value().beam_search_output;
      const auto& dit_forward_output =
          forward_outputs.value().dit_forward_output;
      expert_load_data = safe_to(forward_outputs.value().expert_load_data,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
      prepared_token = forward_outputs.value().prepared_token;
      json_object_errors = forward_outputs.value().json_object_errors;
      failed_request_ids = forward_outputs.value().failed_request_ids;
      unsafe_request_ids = forward_outputs.value().unsafe_request_ids;
      mm_dict_vec = std::move(sample_output.mm_dict_vec);
      encoder_results = std::move(forward_outputs.value().encoder_results);
      // Encoder workers return host metadata for both success and failure.
      if (!encoder_results.empty()) {
        return;
      }

      {
        auto copy_output_to_host = [&]() {
          // only driver worker (rank=0) need to fill this
          // [num_seq, ..., embed_dim] FloatTensor
          embeddings =
              safe_to(sample_output.embeddings,
                      torch::dtype(torch::kFloat32).device(torch::kCPU),
                      /*non_blocking=*/true);

          mm_embeddings.clear();
          mm_embeddings.reserve(sample_output.mm_embeddings.size());
          for (const auto& seq_mm_embeddings : sample_output.mm_embeddings) {
            std::vector<torch::Tensor> seq_out;
            seq_out.reserve(seq_mm_embeddings.size());
            for (const auto& mm_embedding : seq_mm_embeddings) {
              seq_out.emplace_back(
                  safe_to(mm_embedding, torch::kCPU, /*non_blocking=*/true));
            }
            mm_embeddings.emplace_back(std::move(seq_out));
          }

          dit_images.clear();
          dit_images.reserve(dit_forward_output.tensors.size());
          for (auto dit_image : dit_forward_output.tensors) {
            dit_images.emplace_back(
                safe_to(dit_image, torch::kCPU, /*non_blocking=*/true));
          }
          dit_text_output = dit_forward_output.text_output;
          dit_audio.clear();
          dit_audio.reserve(dit_forward_output.audio_tensors.size());
          for (auto audio : dit_forward_output.audio_tensors) {
            dit_audio.emplace_back(
                safe_to(audio, torch::kCPU, /*non_blocking=*/true));
          }

          // [num_seq]
          next_tokens = safe_to(sample_output.next_tokens,
                                torch::kCPU,
                                /*non_blocking=*/true);
          if (next_tokens.defined()) {
            // [num_seq]
            logprobs = safe_to(sample_output.logprobs,
                               torch::kCPU,
                               /*non_blocking=*/true);

            if (!beam_search_output.src_seq_idxes.defined()) {
              // beam search kernel will provide final tokens/logprobs in beam
              // search output, so keep top_tokens/top_logprobs undefined to
              // avoid returning them.
              // [num_seq, topk]
              top_tokens = safe_to(sample_output.top_tokens,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
              // [num_seq, topk]
              top_logprobs = safe_to(sample_output.top_logprobs,
                                     torch::kCPU,
                                     /*non_blocking=*/true);
            }
          }

          // beam search output
          // [num_seq]
          src_seq_idxes = safe_to(beam_search_output.src_seq_idxes,
                                  torch::kCPU,
                                  /*non_blocking=*/true);
          if (src_seq_idxes.defined()) {
            // [num_seq]
            out_tokens = safe_to(beam_search_output.out_tokens,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
            // [num_seq]
            out_logprobs =
                safe_to(beam_search_output.out_logprobs,
                        torch::dtype(torch::kFloat32).device(torch::kCPU),
                        /*non_blocking=*/true);
          }
        };
        if (use_default_stream) {
          copy_output_to_host();
        } else {
          c10::StreamGuard stream_guard = stream_->set_stream_guard();
          copy_output_to_host();
        }
        if (use_default_stream) {
          device_.synchronize_default_stream();
        } else {
          stream_->synchronize();
        }
        speculative_token_stats = record_speculative_metrics_from_output(
            forward_outputs.value(), next_tokens);
      }
    }
  } else {
    auto int_options = torch::TensorOptions().device(torch::kCPU);
    if (worker_->is_driver()) {
      // construct fake output tensor
      int32_t num_decode_seqs =
          get_num_decode_seqs_for_schedule_overlap(fwd_input);
      next_tokens = torch::arange(
          -1, -1 * (num_decode_seqs + 1), -1, int_options.dtype(torch::kInt32));
      std::move(future).deferValue([](auto&&) {});
    }
    expert_load_data = torch::zeros({1, 1}, int_options.dtype(torch::kInt64));
  }
}

void WorkerService::create_polling_shm_thread(
    std::unique_ptr<ForwardSharedMemoryManager> input_shm_manager,
    std::unique_ptr<ForwardSharedMemoryManager> output_shm_manager) {
  polling_thread_ = std::make_unique<std::thread>(
      [this,
       input_shm_manager = std::move(input_shm_manager),
       output_shm_manager = std::move(output_shm_manager)]() mutable {
        device_.set_device();
        Timer timer;
        while (true) {
          ForwardInput fwd_input;
          // NPU graph task updates cannot safely overlap an H2D enqueue from
          // the SHM polling thread. Keep scheduler overlap, but defer device
          // materialization to WorkerImpl's ordered prepare stream.
          const InputDeviceMaterializationPolicy materialization_policy =
              options_.enable_schedule_overlap() && options_.enable_graph()
                  ? InputDeviceMaterializationPolicy::DEFER_TO_WORKER_PREPARE
                  : InputDeviceMaterializationPolicy::MATERIALIZE_ON_READ;
          if (!input_shm_manager->input_read(
                  fwd_input, device_, materialization_policy, &stop_polling_)) {
            CHECK(!input_shm_manager->cancelled())
                << "Worker group execution was cancelled; restart the group";
            return;
          }
          timer.reset();
          // model output variables
          torch::Tensor next_tokens;
          torch::Tensor logprobs;
          torch::Tensor top_tokens;
          torch::Tensor top_logprobs;
          torch::Tensor embeddings;
          std::vector<std::vector<torch::Tensor>> mm_embeddings;
          std::vector<SpeculativeTokenStats> speculative_token_stats;
          std::vector<torch::Tensor> dit_images;
          std::vector<std::string> dit_text_output;
          std::vector<torch::Tensor> dit_audio;
          torch::Tensor expert_load_data;
          int64_t prepared_token = -1;

          // beam search kernel output
          torch::Tensor src_seq_idxes;
          torch::Tensor out_tokens;
          torch::Tensor out_logprobs;
          std::vector<JsonObjectOutputError> json_object_errors;
          std::vector<std::string> failed_request_ids;
          std::vector<std::string> unsafe_request_ids;
          std::vector<MMDict> mm_dict_vec;
          std::vector<std::optional<EncoderResult>> encoder_results;

          step(fwd_input,
               next_tokens,
               logprobs,
               top_tokens,
               top_logprobs,
               embeddings,
               mm_embeddings,
               speculative_token_stats,
               dit_images,
               dit_text_output,
               dit_audio,
               expert_load_data,
               prepared_token,
               src_seq_idxes,
               out_tokens,
               out_logprobs,
               json_object_errors,
               failed_request_ids,
               unsafe_request_ids,
               mm_dict_vec,
               encoder_results);

          const bool shm_write_ok =
              output_shm_manager->raw_output_write(next_tokens,
                                                   logprobs,
                                                   top_tokens,
                                                   top_logprobs,
                                                   embeddings,
                                                   mm_embeddings,
                                                   speculative_token_stats,
                                                   dit_images,
                                                   dit_text_output,
                                                   dit_audio,
                                                   expert_load_data,
                                                   prepared_token,
                                                   src_seq_idxes,
                                                   out_tokens,
                                                   out_logprobs,
                                                   json_object_errors,
                                                   failed_request_ids,
                                                   unsafe_request_ids,
                                                   mm_dict_vec,
                                                   std::move(encoder_results));
          CHECK(shm_write_ok) << "Worker output shared memory write failed.";
          COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
        }
      });
  return;
}

void WorkerService::Hello(::google::protobuf::RpcController* controller,
                          const proto::Status* request,
                          proto::Status* response,
                          ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!initialized_) {
    ctrl->SetFailed("Server is not initialized");
  } else {
    response->set_ok(true);
  }
  return;
}

void WorkerService::InitModel(::google::protobuf::RpcController* controller,
                              const proto::InitModelRequest* request,
                              proto::Status* response,
                              ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto model_weights_path = request->model_weights_path();
    auto random_seed = request->random_seed();
    auto init_future =
        worker_->init_model_async(model_weights_path,
                                  random_seed,
                                  MasterStatus(request->master_status()));
    bool status = std::move(init_future).get();
    if (!status) {
      response->set_ok(false);
      return;
    }

    response->set_ok(true);
  });
  return;
}

void WorkerService::ProcessGroupTest(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->process_group_test_async();
    std::move(future).get();
    response->set_ok(true);
  });
  return;
}

void WorkerService::ProfileDeviceMemory(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* request,
    proto::DeviceMemory* response,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, request, response, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->estimate_kv_cache_capacity_async();
    std::tuple<int64_t, int64_t> result = std::move(future).get();
    response->set_available_memory(std::get<0>(result));
    response->set_total_memory(std::get<1>(result));
  });
  return;
}

void WorkerService::ProfileCacheCapacity(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::CacheBlockCounts* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  cache_block_counts_to_proto(worker_->probe_cache_capacity(), response);
}

void WorkerService::AllocateKVCache(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::AllocateKVCacheRequest* request,
    proto::AllocateKVCacheResponse* response,
    ::google::protobuf::Closure* done) {
  // KV transfer initialization needs the native worker thread stack.
  threadpool_->schedule([this, request, response, done]() {
    brpc::ClosureGuard done_guard(done);
    CacheBlockCounts hbm;
    if (!cache_block_counts_from_proto(request->hbm(), &hbm) || hbm.empty()) {
      response->set_ok(false);
      return;
    }
    const CacheAllocation allocation = worker_->allocate_kv_cache(hbm);
    response->set_ok(allocation.ok);
    if (allocation.ok) {
      cache_block_counts_to_proto(allocation.hbm, response->mutable_hbm());
      cache_block_counts_to_proto(allocation.host, response->mutable_host());
    }
  });
}

void WorkerService::SetSpeculativeValidateTimePredictor(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::SpeculativeValidateTimePredictor* /*request*/,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  LOG_FIRST_N(WARNING, 1)
      << "SetSpeculativeValidateTimePredictor is no longer supported";
  response->set_ok(/*value=*/false);
}

void WorkerService::GetCacheInfo(::google::protobuf::RpcController* controller,
                                 const proto::Empty* req,
                                 proto::CacheInfo* resp,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    uint64_t cluster_id;
    std::string addr;
    uint16_t listen_port;
    worker_->get_cache_info(cluster_id, addr, listen_port);
    resp->set_cluster_id(cluster_id);
    resp->set_addr(addr);
    resp->set_listen_port(listen_port);
  });
  return;
}

void WorkerService::PullKVCache(::google::protobuf::RpcController* controller,
                                const proto::PullKVCacheRequest* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<KVTransferMapping> mappings;
    mappings.reserve(req->mappings_size());
    for (const proto::KVTransferMapping& proto_mapping : req->mappings()) {
      KVTransferMapping mapping;
      mapping.group_id = proto_mapping.group_id();
      mapping.local_ids.assign(proto_mapping.local_ids().begin(),
                               proto_mapping.local_ids().end());
      mapping.remote_ids.assign(proto_mapping.remote_ids().begin(),
                                proto_mapping.remote_ids().end());
      mappings.emplace_back(std::move(mapping));
    }
    auto future = worker_->pull_kv_blocks_async(
        req->cluster_id(), req->addr(), mappings, req->rpc_attempt_id());
    bool status = std::move(future).get();
    resp->set_ok(status);
  });
  return;
}

void WorkerService::TransferBlocks(
    ::google::protobuf::RpcController* controller,
    const proto::BlockTransferInfos* req,
    proto::TransferStatus* resp,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  std::vector<BlockTransferInfo> block_transfer_info;
  uint64_t batch_id = proto_to_block_transfer_info(*req, block_transfer_info);

  resp->set_success_cnt(
      worker_->transfer_kv_blocks(batch_id, std::move(block_transfer_info)));
  return;
}

void WorkerService::PrefetchFromStorage(
    google::protobuf::RpcController* controller,
    const proto::PrefetchRequest* req,
    proto::Status* resp,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  brpc::Controller* cntl = static_cast<brpc::Controller*>(controller);

  StoragePrefetchRequest request;
  if (!proto_to_storage_prefetch_request(*req, &request)) {
    resp->set_ok(false);
    LOG(ERROR) << "Invalid Mooncake prefetch request.";
    return;
  }

  PrefetchSessionCallbacks callbacks;
  callbacks.get = [worker = worker_.get()](Slice<BlockTransferInfo>& blocks,
                                           StoreGetStats* stats) {
    return worker->prefetch_kv_blocks(blocks, stats);
  };
  callbacks.probe = [worker = worker_.get()](Slice<BlockTransferInfo>& blocks) {
    return worker->probe_kv_blocks(blocks);
  };
  auto session =
      std::make_shared<WorkerPrefetchSession>(copy_threadpool_.get(),
                                              prefetch_stats_threadpool_.get(),
                                              std::move(request),
                                              options_.prefetch_batch_size(),
                                              options_.server_idx(),
                                              std::move(callbacks));

  {
    std::lock_guard<std::mutex> lock(prefetch_mutex_);
    prefetch_sessions_.erase(std::remove_if(prefetch_sessions_.begin(),
                                            prefetch_sessions_.end(),
                                            [](const auto& weak_session) {
                                              return weak_session.expired();
                                            }),
                             prefetch_sessions_.end());
    prefetch_sessions_.emplace_back(session);
  }

  brpc::StreamId stream_id;
  brpc::StreamOptions stream_options;
  stream_options.idle_timeout_ms = -1;
  stream_options.handler = session.get();
  session->retain();
  if (brpc::StreamAccept(&stream_id, *cntl, &stream_options) != 0) {
    session->release();
    resp->set_ok(false);
    LOG(ERROR) << "Failed to accept stream!";
    return;
  }

  resp->set_ok(true);
  if (google::protobuf::Closure* response_done = done_guard.release()) {
    response_done->Run();
  }
  session->start(stream_id);
}

void WorkerService::ProbeStorage(
    google::protobuf::RpcController* /*controller*/,
    const proto::BlockTransferInfos* req,
    proto::ProbeStorageResponse* resp,
    google::protobuf::Closure* done) {
  probe_threadpool_->schedule([this, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    if (req == nullptr || resp == nullptr || worker_ == nullptr) {
      if (resp != nullptr) {
        resp->set_ok(false);
      }
      return;
    }
    for (int i = 0; i < req->transfer_infos_size(); ++i) {
      if (req->transfer_infos(i).hash_key().size() !=
          XXH3_128BITS_HASH_VALUE_LEN) {
        LOG(ERROR) << "Invalid ProbeStorage hash_key length.";
        resp->set_ok(false);
        return;
      }
    }
    std::vector<BlockTransferInfo> blocks;
    proto_to_block_transfer_info(*req, blocks);
    Slice<BlockTransferInfo> slice(blocks);
    const std::vector<uint8_t> hits = worker_->probe_kv_blocks(slice);
    if (hits.size() != blocks.size()) {
      resp->set_ok(false);
      return;
    }
    resp->set_hits(reinterpret_cast<const char*>(hits.data()), hits.size());
    resp->set_ok(true);
  });
}

void WorkerService::LinkCluster(::google::protobuf::RpcController* controller,
                                const proto::ClusterInfo* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<uint64_t> cluster_ids(req->cluster_ids().begin(),
                                      req->cluster_ids().end());
    std::vector<std::string> addrs(req->addrs().begin(), req->addrs().end());
    std::vector<uint16_t> ports(req->ports().begin(), req->ports().end());

    bool status = worker_->link_cluster(cluster_ids, addrs, ports);
    resp->set_ok(status);
  });
  return;
}

void WorkerService::UnlinkCluster(::google::protobuf::RpcController* controller,
                                  const proto::ClusterInfo* req,
                                  proto::Status* resp,
                                  ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    std::vector<uint64_t> cluster_ids(req->cluster_ids().begin(),
                                      req->cluster_ids().end());
    std::vector<std::string> addrs(req->addrs().begin(), req->addrs().end());
    std::vector<uint16_t> ports(req->ports().begin(), req->ports().end());

    bool status = worker_->unlink_cluster(cluster_ids, addrs, ports);
    resp->set_ok(status);
  });
  return;
}

void WorkerService::UpdateWeights(::google::protobuf::RpcController* controller,
                                  const proto::UpdateWeightsRequest* req,
                                  proto::Status* resp,
                                  ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->update_weights(req->weights_path());
    resp->set_ok(status);
  });
}

void WorkerService::LoadLoraAdapter(
    ::google::protobuf::RpcController* controller,
    const proto::LoadLoraAdapterRequest* req,
    proto::Status* resp,
    ::google::protobuf::Closure* done) {
  // Runs on the worker's threadpool: same executor as ExecuteModel and
  // model init, so the device memcpy stream is already primed for this
  // thread and .to(device) succeeds. Running the load inline in the
  // API handler thread reproducibly crashes with aclrtMemcpy 107017 on
  // CANN 8.5 -- this is the whole reason the load is an RPC.
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status =
        worker_->load_lora_adapter(req->lora_name(),
                                   req->lora_path(),
                                   req->base_model_name(),
                                   static_cast<uint64_t>(req->lora_int_id()));
    resp->set_ok(status);
  });
}

void WorkerService::UnloadLoraAdapter(
    ::google::protobuf::RpcController* controller,
    const proto::UnloadLoraAdapterRequest* req,
    proto::Status* resp,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->unload_lora_adapter(req->lora_name());
    resp->set_ok(status);
  });
}

void WorkerService::Sleep(::google::protobuf::RpcController* controller,
                          const proto::SleepRequest* req,
                          proto::Status* resp,
                          ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->sleep(MasterStatus(req->master_status()));
    resp->set_ok(status);
  });

  return;
}

void WorkerService::Wakeup(::google::protobuf::RpcController* controller,
                           const proto::WakeupRequest* req,
                           proto::Status* resp,
                           ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    WakeupOptions options;
    options.master_status = MasterStatus(req->master_status());
    // Unmarshal weight segments
    bool status = worker_->wakeup(options);
    resp->set_ok(status);
  });

  return;
}

void WorkerService::StartProfile(::google::protobuf::RpcController* controller,
                                 const proto::Empty* req,
                                 proto::Status* resp,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->start_profile();
    resp->set_ok(status);
  });

  return;
}

void WorkerService::StopProfile(::google::protobuf::RpcController* controller,
                                const proto::Empty* req,
                                proto::Status* resp,
                                ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    bool status = worker_->stop_profile();
    resp->set_ok(status);
  });

  return;
}

void WorkerService::ExecuteModel(::google::protobuf::RpcController* controller,
                                 const proto::ForwardInput* pb_forward_input,
                                 proto::ForwardOutput* pb_forward_output,
                                 ::google::protobuf::Closure* done) {
  threadpool_->schedule(
      [this, controller, pb_forward_input, pb_forward_output, done]() {
        brpc::ClosureGuard done_guard(done);
        // convert proto::ForwardInput to ForwardInput

        Timer timer;
        ForwardInput forward_input;
        CHECK(pb_forward_input->has_packed_input())
            << "ForwardInput must be sent via packed_input";
        packed_proto_to_forward_input(pb_forward_input->packed_input(),
                                      forward_input,
                                      device_,
                                      stream_.get());

        // model output
        torch::Tensor next_tokens;
        torch::Tensor logprobs;
        torch::Tensor top_tokens;
        torch::Tensor top_logprobs;
        torch::Tensor embeddings;
        std::vector<std::vector<torch::Tensor>> mm_embeddings;
        std::vector<SpeculativeTokenStats> speculative_token_stats;
        std::vector<torch::Tensor> dit_images;
        std::vector<std::string> dit_text_output;
        std::vector<torch::Tensor> dit_audio;
        torch::Tensor expert_load_data;
        int64_t prepared_token = -1;
        // beam search kernel output
        torch::Tensor src_seq_idxes;
        torch::Tensor out_tokens;
        torch::Tensor out_logprobs;
        std::vector<JsonObjectOutputError> json_object_errors;
        std::vector<std::string> failed_request_ids;
        std::vector<std::string> unsafe_request_ids;
        std::vector<MMDict> mm_dict_vec;
        std::vector<std::optional<EncoderResult>> encoder_results;

        try {
          step(forward_input,
               next_tokens,
               logprobs,
               top_tokens,
               top_logprobs,
               embeddings,
               mm_embeddings,
               speculative_token_stats,
               dit_images,
               dit_text_output,
               dit_audio,
               expert_load_data,
               prepared_token,
               src_seq_idxes,
               out_tokens,
               out_logprobs,
               json_object_errors,
               failed_request_ids,
               unsafe_request_ids,
               mm_dict_vec,
               encoder_results);
        } catch (const std::exception& error) {
          static_cast<brpc::Controller*>(controller)
              ->SetFailed(brpc::EINTERNAL,
                          /*reason_fmt=*/"Worker forward failed: %s",
                          error.what());
          return;
        }
        // convert to proto output
        forward_output_to_proto(next_tokens,
                                logprobs,
                                top_tokens,
                                top_logprobs,
                                embeddings,
                                mm_embeddings,
                                speculative_token_stats,
                                expert_load_data,
                                prepared_token,
                                src_seq_idxes,
                                out_tokens,
                                out_logprobs,
                                dit_images,
                                dit_text_output,
                                dit_audio,
                                json_object_errors,
                                failed_request_ids,
                                unsafe_request_ids,
                                pb_forward_output,
                                mm_dict_vec,
                                encoder_results);
        COUNTER_ADD(worker_service_latency_seconds, timer.elapsed_seconds());
      });
}

void WorkerService::GetLastStepResult(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* req,
    proto::ForwardOutput* pb_forward_output,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule(
      [this, controller, req, pb_forward_output, done]() mutable {
        brpc::ClosureGuard done_guard(done);
        const bool use_default_stream =
            !options_.enable_schedule_overlap() && options_.backend() == "llm";

        auto future = worker_->get_last_step_result_async();
        auto forward_outputs = std::move(future).get();
        if (forward_outputs) {
          const ForwardOutput& forward_output = forward_outputs.value();
          const auto& sample_output = forward_output.sample_output;
          int64_t prepared_token = forward_output.prepared_token;
          const auto& beam_search_output = forward_output.beam_search_output;
          torch::Tensor expert_load_data;
          torch::Tensor embeddings;
          torch::Tensor next_tokens;
          torch::Tensor logprobs;
          torch::Tensor top_tokens;
          torch::Tensor top_logprobs;
          torch::Tensor src_seq_idxes;
          torch::Tensor out_tokens;
          torch::Tensor out_logprobs;
          std::vector<SpeculativeTokenStats> speculative_token_stats;
          std::vector<torch::Tensor> dit_images;
          std::vector<std::string> dit_text_output;
          std::vector<torch::Tensor> dit_audio;
          auto copy_output_to_host = [&]() {
            if (options_.enable_schedule_overlap() &&
                forward_output.ready_event) {
              CHECK(stream_->wait_event(forward_output.ready_event))
                  << "failed to wait forward output ready event";
            }
            expert_load_data = safe_to(forward_output.expert_load_data,
                                       torch::kCPU,
                                       /*non_blocking=*/true);

            // [num_seq, ..., embed_dim]
            embeddings = safe_to(sample_output.embeddings,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
            embeddings = safe_to(embeddings,
                                 torch::kFloat32,
                                 /*non_blocking=*/true);

            dit_images.reserve(
                forward_output.dit_forward_output.tensors.size());
            for (auto image : forward_output.dit_forward_output.tensors) {
              dit_images.emplace_back(image);
            }
            dit_text_output =
                forward_outputs.value().dit_forward_output.text_output;
            dit_audio.reserve(
                forward_output.dit_forward_output.audio_tensors.size());
            for (auto audio : forward_output.dit_forward_output.audio_tensors) {
              dit_audio.emplace_back(audio);
            }

            // [num_seq]
            next_tokens = safe_to(sample_output.next_tokens,
                                  torch::kCPU,
                                  /*non_blocking=*/true);
            if (next_tokens.defined() ||
                ::xllm::EPLBConfig::get_instance().enable_eplb()) {
              // [num_seq] FloatTensor
              logprobs = safe_to(sample_output.logprobs,
                                 torch::kCPU,
                                 /*non_blocking=*/true);
              // [num_seq, topk]
              top_tokens = safe_to(sample_output.top_tokens,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
              // [num_seq, topk]
              top_logprobs = safe_to(sample_output.top_logprobs,
                                     torch::kCPU,
                                     /*non_blocking=*/true);
              // [num_seq]
              src_seq_idxes = safe_to(beam_search_output.src_seq_idxes,
                                      torch::kCPU,
                                      /*non_blocking=*/true);
              // [num_seq]
              out_tokens = safe_to(beam_search_output.out_tokens,
                                   torch::kCPU,
                                   /*non_blocking=*/true);
              // [num_seq]
              out_logprobs =
                  safe_to(beam_search_output.out_logprobs,
                          torch::dtype(torch::kFloat32).device(torch::kCPU),
                          /*non_blocking=*/true);
            }
          };

          if (use_default_stream) {
            copy_output_to_host();
          } else {
            c10::StreamGuard stream_guard = stream_->set_stream_guard();
            CHECK(stream_->wait_event(forward_outputs.value().ready_event))
                << "wait forward output ready event failed.";
            copy_output_to_host();
          }
          if (use_default_stream) {
            device_.synchronize_default_stream();
          } else {
            stream_->synchronize();
#if defined(USE_NPU)
            DeviceMonitor::get_instance().update_active_activation_memory(
                device_.index());
#endif
          }
          speculative_token_stats = record_speculative_metrics_from_output(
              forward_output, next_tokens);

          if (next_tokens.defined() || !dit_images.empty() ||
              !dit_text_output.empty() || !dit_audio.empty() ||
              ::xllm::EPLBConfig::get_instance().enable_eplb() ||
              !forward_output.json_object_errors.empty() ||
              !forward_output.failed_request_ids.empty() ||
              !forward_output.unsafe_request_ids.empty() ||
              !sample_output.mm_dict_vec.empty()) {
            const std::vector<std::vector<torch::Tensor>> mm_embeddings;
            forward_output_to_proto(next_tokens,
                                    logprobs,
                                    top_tokens,
                                    top_logprobs,
                                    embeddings,
                                    mm_embeddings,
                                    speculative_token_stats,
                                    expert_load_data,
                                    prepared_token,
                                    src_seq_idxes,
                                    out_tokens,
                                    out_logprobs,
                                    dit_images,
                                    dit_text_output,
                                    dit_audio,
                                    forward_output.json_object_errors,
                                    forward_output.failed_request_ids,
                                    forward_output.unsafe_request_ids,
                                    pb_forward_output,
                                    sample_output.mm_dict_vec);
          }
        }
      });
  return;
}

void WorkerService::GetActiveActivationMemory(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* req,
    proto::ActivationMemory* resp,
    ::google::protobuf::Closure* done) {
  threadpool_->schedule([this, controller, req, resp, done]() mutable {
    brpc::ClosureGuard done_guard(done);
    auto future = worker_->get_active_activation_memory_async();
    int64_t active_activation_memory = std::move(future).get();
    resp->set_active_activation_memory(active_activation_memory);
  });
  return;
}

void WorkerService::PrepareEmbeddingReceive(
    google::protobuf::RpcController* /*controller*/,
    const proto::PrepareEmbeddingReceiveRequest* request,
    proto::PrepareEmbeddingReceiveResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  auto items = proto_to_embedding_receive_items(*request);
  if (!items) {
    embedding_receive_preparation_to_proto(
        {{StatusCode::INVALID_ARGUMENT, "invalid receive manifest"}}, response);
    return;
  }
  embedding_receive_preparation_to_proto(
      worker_->prepare_embedding_receive(request->request_uid(),
                                         request->attach_id(),
                                         request->late_prepare_fence_unix_ms(),
                                         std::move(*items)),
      response);
}

void WorkerService::ReportEmbeddingDelivery(
    google::protobuf::RpcController* /*controller*/,
    const proto::ReportEmbeddingDeliveryRequest* request,
    proto::ReportEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto reports = proto_to_embedding_target_reports(*request);
  embedding_target_acks_to_proto(worker_->report_embedding_delivery(reports),
                                 response);
}

void WorkerService::FinishEmbeddingReceive(
    google::protobuf::RpcController* /*controller*/,
    const proto::FinishEmbeddingReceiveRequest* request,
    proto::FinishEmbeddingReceiveResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  const auto& not_written_mm_item_indices =
      request->not_written_mm_item_indices();
  response->set_writes_drained(worker_->finish_embedding_receive(
      request->request_uid(),
      request->late_prepare_fence_unix_ms(),
      std::span(not_written_mm_item_indices.data(),
                not_written_mm_item_indices.size())));
}

void WorkerService::AcceptEmbeddingDelivery(
    google::protobuf::RpcController* /*controller*/,
    const proto::AcceptEmbeddingDeliveryRequest* request,
    proto::AcceptEmbeddingDeliveryResponse* response,
    google::protobuf::Closure* done) {
  auto plan = proto_to_embedding_delivery_plan(request->plan());
  if (!plan) {
    brpc::ClosureGuard guard(done);
    embedding_delivery_acceptance_to_proto(
        {EmbeddingAcceptCode::REJECTED, "invalid embedding delivery plan"},
        response);
    return;
  }
  worker_->accept_embedding_delivery_async(std::move(*plan))
      .via(&folly::InlineExecutor::instance())
      .thenValue([response, done](EmbeddingDeliveryAcceptance result) {
        brpc::ClosureGuard guard(done);
        embedding_delivery_acceptance_to_proto(result, response);
      });
}

void WorkerService::CancelEmbeddingRequest(
    google::protobuf::RpcController* /*controller*/,
    const proto::AbortEmbeddingReceiveRequest* request,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->cancel_embedding_request(
      request->request_uid(), request->request_deadline_unix_ms()));
}
void WorkerService::InitEmbeddingResources(
    google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->init_embedding_resources());
}

void WorkerService::ShutdownEmbeddingResources(
    google::protobuf::RpcController* /*controller*/,
    const proto::Empty* /*request*/,
    proto::Status* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  response->set_ok(worker_->shutdown_embedding_resources());
}

}  // namespace xllm
