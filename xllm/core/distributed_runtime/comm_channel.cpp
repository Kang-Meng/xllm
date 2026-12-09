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

#include "comm_channel.h"

#include <brpc/controller.h>
#include <brpc/policy/baidu_rpc_meta.pb.h>
#include <glog/logging.h>
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/wire_format_lite.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/common/constants.h"
#include "core/common/health_check_manager.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "worker.pb.h"

namespace xllm {
namespace {

template <typename Response>
class EmbeddingRpcClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<EmbeddingRpcClosure> owner(this);
    if (controller_.Failed()) {
      response_.Clear();
    }
    promise_.setValue(std::move(response_));
  }
  Response response_;
  brpc::Controller controller_;
  folly::Promise<Response> promise_;
};

template <typename Request, typename Response>
folly::SemiFuture<Response> send_embedding_rpc(
    proto::DistributeWorker_Stub& stub,
    const Request& request,
    int32_t timeout_ms,
    void (proto::DistributeWorker_Stub::*method)(
        google::protobuf::RpcController*,
        const Request*,
        Response*,
        google::protobuf::Closure*),
    int32_t max_retry = 0) {
  auto call = std::make_unique<EmbeddingRpcClosure<Response>>();
  call->controller_.set_timeout_ms(timeout_ms);
  call->controller_.set_max_retry(max_retry);
  auto future = call->promise_.getSemiFuture();
  auto* pending = call.release();
  (stub.*method)(&pending->controller_, &request, &pending->response_, pending);
  return future;
}

uint64_t forward_rpc_envelope_size(uint64_t max_body_size) {
  // ExecuteModel uses baidu_std without authentication, attachments, streams,
  // or user fields. Bound every optional field its controller/BRPC can add,
  // including tracing and baidu_std_protocol_deliver_timeout_ms.
  brpc::policy::RpcMeta meta;
  auto* request = meta.mutable_request();
  const auto* service = proto::DistributeWorker::descriptor();
  request->set_service_name(service->full_name());
  request->set_method_name(service->FindMethodByName("ExecuteModel")->name());
  request->set_trace_id(std::numeric_limits<int64_t>::min());
  request->set_span_id(std::numeric_limits<int64_t>::min());
  request->set_parent_span_id(std::numeric_limits<int64_t>::min());
  request->set_timeout_ms(std::numeric_limits<int32_t>::max());
  meta.set_correlation_id(std::numeric_limits<int64_t>::min());
  meta.set_compress_type(brpc::COMPRESS_TYPE_NONE);

  // ForwardInput wraps PackedForwardInput, which wraps the raw payload. Each
  // length prefix is bounded by the body limit. The 12-byte PRPC header is
  // outside BRPC's body_size and must not be included here.
  using WireFormat = google::protobuf::internal::WireFormatLite;
  const uint64_t length_size =
      google::protobuf::io::CodedOutputStream::VarintSize64(max_body_size);
  return meta.ByteSizeLong() +
         WireFormat::TagSize(proto::ForwardInput::kPackedInputFieldNumber,
                             WireFormat::TYPE_MESSAGE) +
         WireFormat::TagSize(proto::PackedForwardInput::kPayloadFieldNumber,
                             WireFormat::TYPE_BYTES) +
         2 * length_size;
}

}  // namespace

bool CommChannel::init_brpc(const std::string& server_address) {
  // Transport capacity is fixed for this channel's lifetime, after flags have
  // been parsed. Unknown capacity must fail before any input is dispatched.
  std::string value;
  CHECK(gflags::GetCommandLineOption("max_body_size", &value))
      << "BRPC max_body_size must be registered before channel initialization";
  // gflags has already validated the registered uint64 value. Protobuf's
  // serialized message size must also fit its signed 32-bit size limit.
  const uint64_t max_body_size = std::min<uint64_t>(
      std::stoull(value), std::numeric_limits<int32_t>::max());
  const uint64_t envelope_size = forward_rpc_envelope_size(max_body_size);
  // input_size includes SHM control bytes absent from RPC, so retaining them
  // in this budget leaves a small additional safety margin.
  forward_input_limit_ =
      max_body_size > envelope_size ? max_body_size - envelope_size : 0;
  options_.connection_type = "pooled";
  options_.timeout_ms = -1;
  options_.connect_timeout_ms = -1;
  options_.max_retry = 3;

  if (channel_.Init(server_address.c_str(), "", &options_) != 0) {
    LOG(ERROR) << "Failed to initialize brpc Channel";
    return false;
  }

  stub_.reset(new proto::DistributeWorker_Stub(&channel_));
  return true;
}

bool CommChannel::hello() {
  proto::Status req;
  proto::Status resp;
  brpc::Controller cntl;

  cntl.Reset();
  stub_->Hello(&cntl, &req, &resp, nullptr);
  if (cntl.Failed() || !resp.ok()) {
    LOG(ERROR) << "Hello request failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::check_health() {
  proto::Status req;
  proto::Status resp;
  brpc::Controller cntl;

  // Health check times out after 10 seconds. A dead worker must close this
  // RPC promptly. A live but busy worker still answers Hello without waiting
  // for its current execution.
  cntl.set_timeout_ms(10000);
  stub_->Hello(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    LOG(WARNING) << "Health check failed: " << cntl.ErrorText();
    return false;
  }

  return resp.ok();
}

CacheBlockCounts CommChannel::profile_cache_capacity() {
  proto::Empty request;
  proto::CacheBlockCounts response;
  brpc::Controller controller;
  stub_->ProfileCacheCapacity(&controller, &request, &response, nullptr);
  CacheBlockCounts counts;
  if (controller.Failed() ||
      !cache_block_counts_from_proto(response, &counts)) {
    LOG(ERROR) << "ProfileCacheCapacity failed: " << controller.ErrorText();
    return {};
  }
  return counts;
}

CacheAllocation CommChannel::allocate_kv_cache(const CacheBlockCounts& hbm) {
  proto::AllocateKVCacheRequest request;
  cache_block_counts_to_proto(hbm, request.mutable_hbm());
  proto::AllocateKVCacheResponse response;
  brpc::Controller controller;
  controller.set_max_retry(0);
  stub_->AllocateKVCache(&controller, &request, &response, nullptr);
  CacheAllocation allocation;
  if (controller.Failed() || !response.ok() ||
      !cache_block_counts_from_proto(response.hbm(), &allocation.hbm) ||
      !cache_block_counts_from_proto(response.host(), &allocation.host)) {
    LOG(ERROR) << "AllocateKVCache failed: " << controller.ErrorText();
    return {};
  }
  allocation.ok = true;
  return allocation;
}

bool CommChannel::get_cache_info(uint64_t& cluster_id,
                                 std::string& addr,
                                 uint16_t& port) {
  proto::Empty req;
  proto::CacheInfo resp;
  brpc::Controller cntl;

  stub_->GetCacheInfo(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "GetCacheInfo failed: " << cntl.ErrorText();
    return false;
  }

  cluster_id = resp.cluster_id();
  addr = resp.addr();
  port = static_cast<uint16_t>(resp.listen_port());
  return true;
}

bool CommChannel::link_cluster(const std::vector<uint64_t>& cluster_ids,
                               const std::vector<std::string>& addrs,
                               const std::vector<uint16_t>& ports) {
  proto::ClusterInfo cluster_info;
  cluster_info.mutable_cluster_ids()->Reserve(cluster_ids.size());
  cluster_info.mutable_addrs()->Reserve(addrs.size());
  cluster_info.mutable_ports()->Reserve(ports.size());

  for (size_t i = 0; i < cluster_ids.size(); ++i) {
    cluster_info.add_cluster_ids(cluster_ids[i]);
    cluster_info.add_addrs(addrs[i]);
    cluster_info.add_ports(ports[i]);
  }

  proto::Status s;
  brpc::Controller cntl;
  stub_->LinkCluster(&cntl, &cluster_info, &s, nullptr);

  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "LinkCluster failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                                 const std::vector<std::string>& addrs,
                                 const std::vector<uint16_t>& ports) {
  proto::ClusterInfo cluster_info;
  cluster_info.mutable_cluster_ids()->Reserve(cluster_ids.size());
  cluster_info.mutable_addrs()->Reserve(addrs.size());
  cluster_info.mutable_ports()->Reserve(ports.size());

  for (size_t i = 0; i < cluster_ids.size(); ++i) {
    cluster_info.add_cluster_ids(cluster_ids[i]);
    cluster_info.add_addrs(addrs[i]);
    cluster_info.add_ports(ports[i]);
  }

  proto::Status s;
  brpc::Controller cntl;
  stub_->UnlinkCluster(&cntl, &cluster_info, &s, nullptr);

  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "UnlinkCluster failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::init_model(const std::string& model_weights_path,
                             int32_t random_seed,
                             MasterStatus master_status) {
  proto::InitModelRequest request;

  request.set_model_weights_path(model_weights_path);
  request.set_random_seed(random_seed);
  request.set_master_status(master_status.to_proto());
  proto::Status response;
  brpc::Controller cntl;
  stub_->InitModel(&cntl, &request, &response, nullptr);
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "init_model failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::init_model_async(const std::string& model_weights_path,
                                   int32_t random_seed,
                                   folly::Promise<bool>& promise,
                                   MasterStatus master_status) {
  proto::InitModelRequest request;

  request.set_model_weights_path(model_weights_path);
  request.set_random_seed(random_seed);
  request.set_master_status(master_status.to_proto());
  auto done = new InitModelClosure();
  done->promise = std::move(promise);
  stub_->InitModel(&done->cntl, &request, &done->response, done);

  return true;
}

bool CommChannel::estimate_kv_cache_capacity(int64_t& available_memory,
                                             int64_t& total_memory) {
  proto::Empty req;
  proto::DeviceMemory mem;
  brpc::Controller cntl;

  stub_->ProfileDeviceMemory(&cntl, &req, &mem, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "estimate_kv_cache_capacity failed: " << cntl.ErrorText();
    return false;
  }

  available_memory = mem.available_memory();
  total_memory = mem.total_memory();
  return true;
}

bool CommChannel::pull_kv_blocks(const uint64_t src_cluster_id,
                                 const std::string& src_addr,
                                 const std::vector<KVTransferMapping>& mappings,
                                 const std::string& rpc_attempt_id) {
  proto::PullKVCacheRequest request;
  request.set_rpc_attempt_id(rpc_attempt_id);
  request.set_cluster_id(src_cluster_id);
  request.set_addr(src_addr);

  for (const KVTransferMapping& mapping : mappings) {
    proto::KVTransferMapping* proto_mapping = request.add_mappings();
    proto_mapping->set_group_id(mapping.group_id);
    ADD_VECTOR_TO_PROTO(proto_mapping->mutable_local_ids(), mapping.local_ids);
    ADD_VECTOR_TO_PROTO(proto_mapping->mutable_remote_ids(),
                        mapping.remote_ids);
  }

  proto::Status s;
  brpc::Controller cntl;
  stub_->PullKVCache(&cntl, &request, &s, nullptr);

  return !cntl.Failed() && s.ok();
}

void CommChannel::execute_model_async(
    const ForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  execute_model_with_brpc(input, promise);
}

bool CommChannel::process_group_test() {
  proto::Empty req;
  proto::Status s;
  brpc::Controller cntl;

  stub_->ProcessGroupTest(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "process_group_test failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

void CommChannel::transfer_kv_blocks(
    const std::vector<BlockTransferInfo>& block_transfer_info,
    folly::Promise<uint32_t>& promise) {
  proto::BlockTransferInfos pb_block_transfer_info;
  if (!block_transfer_info_to_proto(block_transfer_info,
                                    &pb_block_transfer_info)) {
    LOG(ERROR) << "transfer_kv_blocks fail: create proto fail!";
    promise.setValue(0);
    return;
  }

  auto done = new TransferBlocksClosure();
  done->promise = std::move(promise);
  done->cntl.set_max_retry(0);
  stub_->TransferBlocks(
      &done->cntl, &pb_block_transfer_info, &done->response, done);
}

void CommChannel::transfer_kv_blocks(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  proto::BlockTransferInfos pb_block_transfer_info;
  CHECK(block_transfer_info_to_proto(
      batch_id, block_transfer_info, &pb_block_transfer_info))
      << "Failed to serialize H2D transfer for batch_id=" << batch_id;
  brpc::Controller cntl;
  cntl.set_timeout_ms(kHostRestoreRegistrationTimeoutMs);
  // A retry could register a second handle for the same batch.
  cntl.set_max_retry(0);
  proto::TransferStatus response;
  stub_->TransferBlocks(&cntl, &pb_block_transfer_info, &response, nullptr);
  CHECK(!cntl.Failed()) << "H2D transfer registration RPC failed for batch_id="
                        << batch_id << ", remote=" << cntl.remote_side() << ": "
                        << cntl.ErrorText();
  CHECK_EQ(response.success_cnt(), block_transfer_info.size())
      << "H2D transfer registration was not acknowledged for batch_id="
      << batch_id;
}

bool CommChannel::sleep(MasterStatus master_status) {
  proto::SleepRequest req;
  proto::Status s;
  brpc::Controller cntl;

  req.set_master_status(master_status.to_proto());
  stub_->Sleep(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "Sleep failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::update_weights(const std::string& weights_path) {
  proto::UpdateWeightsRequest req;
  proto::Status s;
  brpc::Controller cntl;

  req.set_weights_path(weights_path);
  stub_->UpdateWeights(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "UpdateWeights failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::load_lora_adapter(const std::string& lora_name,
                                    const std::string& lora_path,
                                    const std::string& base_model_name,
                                    uint64_t lora_int_id) {
  proto::LoadLoraAdapterRequest req;
  proto::Status s;
  brpc::Controller cntl;

  req.set_lora_name(lora_name);
  req.set_lora_path(lora_path);
  req.set_base_model_name(base_model_name);
  req.set_lora_int_id(lora_int_id);
  stub_->LoadLoraAdapter(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "LoadLoraAdapter failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::unload_lora_adapter(const std::string& lora_name) {
  proto::UnloadLoraAdapterRequest req;
  proto::Status s;
  brpc::Controller cntl;

  req.set_lora_name(lora_name);
  stub_->UnloadLoraAdapter(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "UnloadLoraAdapter failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::wakeup(const WakeupOptions& options) {
  proto::Status s;
  brpc::Controller cntl;
  proto::WakeupRequest req;

  req.set_master_status(options.master_status.to_proto());
  stub_->Wakeup(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "Wakeup failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::start_profile() {
  proto::Empty req;
  proto::Status s;
  brpc::Controller cntl;

  stub_->StartProfile(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "StartProfile failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool CommChannel::stop_profile() {
  proto::Empty req;
  proto::Status s;
  brpc::Controller cntl;

  stub_->StopProfile(&cntl, &req, &s, nullptr);
  if (cntl.Failed() || !s.ok()) {
    LOG(ERROR) << "StopProfile failed: " << cntl.ErrorText();
    return false;
  }
  return true;
}

class ClientStreamReceiver final : public brpc::StreamInputHandler {
 private:
  std::shared_ptr<PrefetchResult> result_;
  size_t worker_index_ = 0;

  void fail_and_close(brpc::StreamId id) {
    result_->mark_worker_failed();
    brpc::StreamClose(id);
  }

  bool send_control(brpc::StreamId id, PrefetchControl control) {
    const uint8_t control_byte = static_cast<uint8_t>(control);
    butil::IOBuf response;
    response.append(&control_byte, sizeof(control_byte));
    if (brpc::StreamWrite(id, response) == 0) {
      return true;
    }
    LOG(ERROR) << "Failed to write Mooncake prefetch decision: worker="
               << worker_index_;
    result_->mark_worker_failed();
    brpc::StreamClose(id);
    return false;
  }

 public:
  ClientStreamReceiver(std::shared_ptr<PrefetchResult> result,
                       size_t worker_index)
      : result_(std::move(result)), worker_index_(worker_index) {
    CHECK(result_ != nullptr);
    CHECK_LT(worker_index_, result_->worker_count());
  }

  int on_received_messages(brpc::StreamId id,
                           butil::IOBuf* const messages[],
                           size_t size) override {
    const size_t batch_size = result_->batch_wire_size();
    // The worker pads a short final batch to the configured batch size. The
    // result object validates the configured size and ignores padding bytes.
    const size_t expected_bytes = batch_size;
    if (size != 1 || messages[0]->length() != expected_bytes) {
      LOG(ERROR) << "Invalid Mooncake prefetch result frame: worker="
                 << worker_index_ << ", messages=" << size
                 << ", bytes=" << (size == 1 ? messages[0]->length() : 0)
                 << ", expected_bytes=" << expected_bytes;
      fail_and_close(id);
      return -1;
    }

    std::vector<uint8_t> block_hits(batch_size);
    messages[0]->copy_to(block_hits.data(), block_hits.size());
    const std::optional<PrefetchControl> control =
        result_->record_batch_result(worker_index_, block_hits);
    if (!control.has_value()) {
      LOG(ERROR) << "Unexpected Mooncake prefetch result: worker="
                 << worker_index_;
      fail_and_close(id);
      return -1;
    }
    if (!send_control(id, *control)) {
      return -1;
    }
    return 0;
  }

  void on_idle_timeout(brpc::StreamId id) override { fail_and_close(id); }

  void on_failed(brpc::StreamId /*id*/,
                 int /*error_code*/,
                 const std::string& /*error_text*/) override {
    result_->mark_worker_failed();
  }

  void on_closed(brpc::StreamId /*id*/) override {
    result_->mark_worker_ended(worker_index_);
    delete this;
  }
};

void CommChannel::prefetch_from_storage(const StoragePrefetchRequest& request,
                                        std::shared_ptr<PrefetchResult> result,
                                        size_t worker_index) {
  CHECK(result != nullptr);
  CHECK(request.valid());
  proto::PrefetchRequest proto_request;
  if (!storage_prefetch_request_to_proto(request, &proto_request)) {
    LOG(ERROR) << "Failed to serialize Mooncake prefetch request.";
    result->mark_worker_ended(worker_index,
                              /*worker_ok=*/false,
                              /*may_have_started=*/false);
    return;
  }

  auto* receiver = new ClientStreamReceiver(result, worker_index);
  brpc::Controller cntl;
  brpc::StreamOptions stream_options;
  brpc::StreamId stream_id;
  proto::Status response;
  stream_options.handler = receiver;
  // The prefetch deadline stops the next batch. The current batch must report
  // completion before the receiver tells the worker to stop.
  stream_options.idle_timeout_ms = -1;
  if (brpc::StreamCreate(&stream_id, cntl, &stream_options) != 0) {
    LOG(ERROR) << "Failed to create Mooncake prefetch stream.";
    delete receiver;
    result->mark_worker_ended(worker_index,
                              /*worker_ok=*/false,
                              /*may_have_started=*/false);
    return;
  }

  cntl.set_max_retry(0);
  stub_->PrefetchFromStorage(&cntl, &proto_request, &response, nullptr);
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "Failed to connect Mooncake prefetch stream: "
               << cntl.ErrorText();
    result->mark_worker_failed();
    brpc::StreamClose(stream_id);
  }
}

void CommChannel::probe_from_storage(
    const std::vector<BlockTransferInfo>& blocks,
    folly::Promise<std::vector<uint8_t>>& promise,
    uint32_t timeout_ms) {
  if (blocks.empty()) {
    promise.setValue(std::vector<uint8_t>{});
    return;
  }
  proto::BlockTransferInfos proto_request;
  if (!block_transfer_info_to_proto(blocks, &proto_request)) {
    LOG(ERROR) << "Failed to serialize Mooncake probe request.";
    promise.setException(
        std::runtime_error("Failed to serialize Mooncake probe request."));
    return;
  }
  constexpr int64_t kDefaultProbeStorageTimeoutMs = 120000;
  auto* done = new ProbeStorageClosure();
  done->promise = std::move(promise);
  done->expected_size = blocks.size();
  done->cntl.set_max_retry(0);
  done->cntl.set_timeout_ms(timeout_ms > 0 ? static_cast<int64_t>(timeout_ms)
                                           : kDefaultProbeStorageTimeoutMs);
  stub_->ProbeStorage(&done->cntl, &proto_request, &done->response, done);
}

bool CommChannel::get_last_step_result_async(
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  proto::Empty req;
  proto::ForwardOutput pb_output;
  brpc::Controller cntl;
  cntl.set_timeout_ms(
      ExecutionConfig::get_instance().forward_execution_timeout_ms());
  cntl.set_max_retry(0);
  stub_->GetLastStepResult(&cntl, &req, &pb_output, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "Get last step model output result failed, "
               << cntl.ErrorText();
    HealthCheckManager::instance().report_worker_failure(cntl.ErrorCode(),
                                                         cntl.ErrorText());
    promise.setValue(std::nullopt);
    return false;
  }

  // parse tokens
  RawForwardOutput raw_forward_output;
  proto_to_forward_output(pb_output, raw_forward_output);
  promise.setValue(std::move(raw_forward_output));

  return true;
}

bool CommChannel::get_active_activation_memory(int64_t& memory) {
  proto::Empty req;
  proto::ActivationMemory mem;
  brpc::Controller cntl;

  stub_->GetActiveActivationMemory(&cntl, &req, &mem, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "GetActiveActivationMemory failed: " << cntl.ErrorText();
    return false;
  }

  memory = mem.active_activation_memory();
  return true;
}

bool CommChannel::get_active_activation_memory_async(
    folly::Promise<int64_t>& promise) {
  proto::Empty req;
  proto::ActivationMemory mem;
  brpc::Controller cntl;

  stub_->GetActiveActivationMemory(&cntl, &req, &mem, nullptr);
  if (cntl.Failed()) {
    LOG(ERROR) << "get_active_activation_memory_async failed: "
               << cntl.ErrorText();
    promise.setValue(0);
    return false;
  }
  promise.setValue(mem.active_activation_memory());
  return true;
}

void CommChannel::observe_dispatch_input_metrics(const ForwardInput& input,
                                                 const char* transport) {
  const int64_t token_count =
      input.token_ids.defined() ? input.token_ids.numel() : 0;
  // This is sequence context already represented by KV, regardless of its
  // source. Keep the published metric name for existing consumers.
  int64_t kv_context_tokens = 0;
  for (int32_t count : input.input_params.attention.host.kv_cache_tokens_nums) {
    kv_context_tokens += count;
  }
  MULTI_HISTOGRAM_OBSERVE(worker_dispatch_token_count, transport, token_count);
  MULTI_HISTOGRAM_OBSERVE(
      worker_dispatch_kv_cache_hit_tokens, transport, kv_context_tokens);
}

bool CommChannel::execute_model_with_brpc(
    const ForwardInput& input,
    folly::Promise<std::optional<RawForwardOutput>>& promise) {
  proto::ForwardInput pb_forward_input;
  auto* packed_input = pb_forward_input.mutable_packed_input();
  if (!forward_input_to_packed_proto(input, packed_input)) {
    LOG(ERROR) << "failed to pack ForwardInput for remote execution";
    promise.setValue(std::optional<RawForwardOutput>(std::nullopt));
    return false;
  }
  observe_dispatch_input_metrics(input, "brpc");

  auto done = new ExecuteModelClosure();
  done->cntl.set_timeout_ms(
      ExecutionConfig::get_instance().forward_execution_timeout_ms());
  // Execution may have reached other ranks; replaying one rank is unsafe.
  done->cntl.set_max_retry(0);
  done->promise = std::move(promise);
  stub_->ExecuteModel(&done->cntl, &pb_forward_input, &done->pb_output, done);
  return true;
}

void ExecuteModelClosure::Run() {
  std::unique_ptr<ExecuteModelClosure> self_guard(this);
  // Recorded for both outcomes below -- a slow failure is still a dispatch
  // latency worth seeing, same reasoning as the shm path.
  MULTI_HISTOGRAM_OBSERVE(
      worker_dispatch_latency_microseconds,
      "brpc",
      static_cast<int64_t>(dispatch_timer.elapsed_microseconds()));

  if (cntl.Failed()) {
    LOG(ERROR) << "Execute_model_async failed. Error code : "
               << cntl.ErrorCode() << ", error message : " << cntl.ErrorText();
    HealthCheckManager::instance().report_worker_failure(cntl.ErrorCode(),
                                                         cntl.ErrorText());
    promise.setValue(std::nullopt);
    return;
  }

  RawForwardOutput raw_forward_output;
  proto_to_forward_output(pb_output, raw_forward_output);
  promise.setValue(raw_forward_output);

  return;
}

void InitModelClosure::Run() {
  std::unique_ptr<InitModelClosure> self_guard(this);

  bool success = !cntl.Failed() && response.ok();
  if (!success) {
    LOG(ERROR) << "Init_model_async failed, " << cntl.ErrorText();
  } else {
    LOG(INFO) << "Init_model_async succeed.";
  }
  promise.setValue(success);

  return;
}

void TransferBlocksClosure::Run() {
  std::unique_ptr<TransferBlocksClosure> self_guard(this);

  bool success = !cntl.Failed();
  if (!success) {
    promise.setException(std::runtime_error(cntl.ErrorText()));
  } else {
    promise.setValue(response.success_cnt());
  }
  return;
}

void ProbeStorageClosure::Run() {
  std::unique_ptr<ProbeStorageClosure> self_guard(this);

  if (cntl.Failed()) {
    LOG(ERROR) << "Mooncake ProbeStorage failed: " << cntl.ErrorText();
    promise.setException(std::runtime_error(cntl.ErrorText()));
    return;
  }
  if (!response.ok() || response.hits().size() != expected_size) {
    const std::string err = "Mooncake ProbeStorage invalid response: ok=" +
                            std::to_string(response.ok()) + ", hits_size=" +
                            std::to_string(response.hits().size()) +
                            ", expected=" + std::to_string(expected_size);
    LOG(ERROR) << err;
    promise.setException(std::runtime_error(err));
    return;
  }
  std::vector<uint8_t> hits(response.hits().begin(), response.hits().end());
  promise.setValue(std::move(hits));
}

folly::SemiFuture<EmbeddingReceivePreparation>
CommChannel::prepare_embedding_receive_async(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    const std::vector<EmbeddingReceiveItem>& items) {
  proto::PrepareEmbeddingReceiveRequest request;
  request.set_request_uid(request_uid);
  request.set_attach_id(attach_id);
  request.set_late_prepare_fence_unix_ms(late_prepare_fence_unix_ms);
  request.mutable_items()->Reserve(static_cast<int32_t>(items.size()));
  for (const auto& item : items) {
    embedding_receive_item_to_proto(item, request.add_items());
  }
  return send_embedding_rpc(
             *stub_,
             request,
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::PrepareEmbeddingReceive)
      .deferValue([](const proto::PrepareEmbeddingReceiveResponse& response) {
        return proto_to_embedding_receive_preparation(response);
      });
}

folly::SemiFuture<bool> CommChannel::finish_embedding_receive_async(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    const std::vector<uint32_t>& not_written_mm_item_indices) {
  proto::FinishEmbeddingReceiveRequest request;
  request.set_request_uid(request_uid);
  request.set_late_prepare_fence_unix_ms(late_prepare_fence_unix_ms);
  request.mutable_not_written_mm_item_indices()->Assign(
      not_written_mm_item_indices.begin(), not_written_mm_item_indices.end());
  return send_embedding_rpc(
             *stub_,
             request,
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::FinishEmbeddingReceive)
      .deferValue([](const proto::FinishEmbeddingReceiveResponse& response) {
        return response.writes_drained();
      });
}

folly::SemiFuture<std::vector<EmbeddingTargetAck>>
CommChannel::report_embedding_delivery_async(
    const std::vector<EmbeddingTargetReport>& reports) {
  proto::ReportEmbeddingDeliveryRequest request;
  embedding_target_reports_to_proto(reports, &request);
  return send_embedding_rpc(
             *stub_,
             request,
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::ReportEmbeddingDelivery)
      .deferValue([](const proto::ReportEmbeddingDeliveryResponse& response) {
        return proto_to_embedding_target_acks(response);
      });
}

folly::SemiFuture<EmbeddingDeliveryAcceptance>
CommChannel::accept_embedding_delivery_async(
    const EmbeddingDeliveryPlan& plan) {
  proto::AcceptEmbeddingDeliveryRequest request;
  embedding_delivery_plan_to_proto(plan, request.mutable_plan());
  return send_embedding_rpc(
             *stub_,
             request,
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::AcceptEmbeddingDelivery)
      .deferValue([](proto::AcceptEmbeddingDeliveryResponse response) {
        return proto_to_embedding_delivery_acceptance(std::move(response));
      });
}

folly::SemiFuture<bool> CommChannel::cancel_embedding_request_async(
    const std::string& uid,
    int64_t deadline_unix_ms) {
  proto::AbortEmbeddingReceiveRequest request;
  request.set_request_uid(uid);
  request.set_request_deadline_unix_ms(deadline_unix_ms);
  return send_embedding_rpc(
             *stub_,
             request,
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::CancelEmbeddingRequest)
      .deferValue([](const proto::Status& response) { return response.ok(); });
}

folly::SemiFuture<bool> CommChannel::init_embedding_resources_async() {
  return send_embedding_rpc(
             *stub_,
             proto::Empty{},
             kEmbeddingRpcTimeoutMs,
             &proto::DistributeWorker_Stub::InitEmbeddingResources,
             options_.max_retry)
      .deferValue([](const proto::Status& response) { return response.ok(); });
}

bool CommChannel::shutdown_embedding_resources() {
  proto::Empty request;
  proto::Status response;
  brpc::Controller controller;
  controller.set_timeout_ms(kEmbeddingShutdownRpcTimeoutMs);
  controller.set_max_retry(0);
  stub_->ShutdownEmbeddingResources(&controller, &request, &response, nullptr);
  return !controller.Failed() && response.ok();
}

}  // namespace xllm
