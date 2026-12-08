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

#pragma once

#include <Mooncake/mooncake-transfer-engine/include/transfer_engine.h>
#include <brpc/channel.h>
#include <brpc/server.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "framework/kv_cache_transfer/cache_layout.h"
#include "framework/kv_cache_transfer/reshard_planner.h"
#include "mooncake_transfer_engine.pb.h"
#include "platform/device.h"

namespace xllm {

using namespace mooncake;

namespace mooncake_detail {

class ByteRegionBatches final {
 public:
  explicit ByteRegionBatches(bool separate_placements)
      : separate_placements_(separate_placements) {}

  void add_region(std::string_view local_location,
                  std::string_view remote_location);
  std::optional<std::pair<size_t, size_t>> next();

  static constexpr char kHostLocation[] = "cpu";

 private:
  const bool separate_placements_;
  std::pair<bool, bool> previous_placement_{};
  std::vector<size_t> boundaries_;
  size_t size_ = 0;
  size_t begin_ = 0;
  size_t boundary_ = 0;
};

}  // namespace mooncake_detail

namespace mooncake_transfer_internal {

Status build_kv_transfer_requests(
    const std::vector<mooncake::TransferMetadata::BufferDesc>& local_registered,
    const std::vector<mooncake::TransferMetadata::BufferDesc>&
        remote_registered,
    const std::vector<ByteRegion>& regions,
    mooncake::TransferRequest::OpCode opcode,
    mooncake::SegmentHandle remote_handle,
    std::vector<mooncake::TransferRequest>* requests,
    uint64_t* total_bytes,
    mooncake_detail::ByteRegionBatches& batches);

}  // namespace mooncake_transfer_internal

// Ascend requires an npu-prefixed location. These registrations are outside
// the KV layout and do not consume a KV buffer index.
inline constexpr char kNonKvNpuLocation[] = "npu:xllm";

class MooncakeTransferEngineService;

enum class CachePeerMode : int8_t {
  ACTIVE = 0,
  PLAN_ONLY = 1,
  ABSENT = 2,
};

// Singleton core that holds the actual TransferEngine and brpc Server.
// Multiple MooncakeTransferEngine instances share this core.
class MooncakeTransferEngineCore {
 public:
  static MooncakeTransferEngineCore& get_instance() {
    static MooncakeTransferEngineCore instance;
    return instance;
  }

  // Initialize the shared core. Only the first call takes effect.
  bool initialize(uint16_t listen_port, const torch::Device& device);

  // Call after all transfer users have stopped, before device runtime teardown.
  // Drains incoming RPCs before clearing session state. Repeated shutdown is
  // safe, including before initialization.
  void shutdown();

  // Borrowed pointer: callers must finish using it before shutdown starts.
  TransferEngine* engine() {
    std::lock_guard<std::mutex> lock(mutex_);
    return engine_.get();
  }

  const std::string& addr() const { return addr_; }
  const std::string& host_ip() const { return host_ip_; }

  // Session state is shared across all MooncakeTransferEngine instances.
  bool open_session(const uint64_t cluster_id,
                    const std::string& remote_addr,
                    bool increment_existing = true);
  bool close_session(const uint64_t cluster_id, const std::string& remote_addr);
  SegmentHandle get_handle(const std::string& remote_addr);

  Status set_local_cache_layout(const WorkerCacheLayoutManifest& manifest);
  std::optional<WorkerCacheLayoutManifest> local_cache_layout() const;
  // Receivers may keep an ACTIVE session without a reverse outgoing plan.
  // RPC callers retain the default requirement for a non-empty send plan.
  Status set_cache_peer(const WorkerCacheLayoutManifest& peer_manifest,
                        CachePeerMode mode,
                        bool require_outgoing_plan = true);
  bool has_outgoing_plan(const std::string& remote_addr,
                         CacheNamespace cache_namespace) const;
  bool has_reshard_plan(const std::string& remote_addr) const;
  Status bind_outgoing_regions(const std::string& remote_addr,
                               const std::vector<KVTransferMapping>& mappings,
                               CacheNamespace cache_namespace,
                               int64_t layer_id,
                               std::vector<ByteRegion>* regions) const;
  Status bind_outgoing_regions_explicit(
      const std::string& remote_addr,
      const std::vector<ExplicitResourceMapping>& mappings,
      CacheNamespace cache_namespace,
      int64_t layer_id,
      std::vector<ByteRegion>* regions) const;

  // Lazily create and cache the RPC stub for a remote cluster.
  proto::MooncakeTransferEngineService_Stub* get_or_create_stub(
      uint64_t cluster_id);

  void retain_registered_host_cache(torch::Tensor tensor);

 private:
  proto::MooncakeTransferEngineService_Stub* get_or_create_stub_locked(
      uint64_t cluster_id);
  bool acquire_session_locked(const std::string& remote_addr);
  void release_session_locked(const std::string& remote_addr);

  MooncakeTransferEngineCore() = default;
  ~MooncakeTransferEngineCore();
  MooncakeTransferEngineCore(const MooncakeTransferEngineCore&) = delete;
  MooncakeTransferEngineCore& operator=(const MooncakeTransferEngineCore&) =
      delete;

  // Serialize initialize/shutdown without holding session state across Join:
  // RPC handlers need mutex_ while the server drains them.
  std::mutex lifecycle_mutex_;
  mutable std::mutex mutex_;
  bool initialized_ = false;

  std::string addr_;
  std::string host_ip_;
  int32_t rpc_port_ = 0;
  uint16_t listen_port_ = 0;

  std::unique_ptr<TransferEngine> engine_;
  std::vector<torch::Tensor> registered_host_caches_;
  brpc::Server server_;
  std::shared_ptr<MooncakeTransferEngineService> service_;

  // Keep a shared session handle so kv cache and weight transfer can reuse it.
  struct SessionInfo {
    SegmentHandle handle = static_cast<SegmentHandle>(-1);
    int32_t ref_count = 0;
  };
  // PLAN_ONLY stores identity only; ACTIVE also owns a plan and session.
  // The plan may be empty for a receiving peer with no reverse transfer.
  struct CachePeerLink {
    std::string destination_incarnation;
    uint64_t destination_layout_generation = 0;
    CachePeerMode mode = CachePeerMode::PLAN_ONLY;
    std::optional<ReshardPlanTemplate> plan;
    bool holds_session = false;
  };
  std::unordered_map<std::string, SessionInfo> handles_;
  std::optional<WorkerCacheLayoutManifest> local_cache_layout_;
  std::unordered_map<std::string, CachePeerLink> cache_peer_links_;
  std::unordered_map<uint64_t, proto::MooncakeTransferEngineService_Stub*>
      stub_map_;
};

class MooncakeTransferEngine {
 public:
  enum class MoveOpcode { READ = 0, WRITE = 1 };

  // Totals for one worker and destination across layers and submissions.
  // Count bytes only for successfully retired batches.
  class MoveObservation final {
   public:
    using Clock = std::chrono::steady_clock;
    Clock::time_point started = Clock::now();
    std::optional<Clock::time_point> first_submit;
    Clock::time_point last_submission_end{};
    Clock::duration submitted_time{};
    uint64_t completed_bytes = 0;
    const char* failure_stage = nullptr;

    void finish_batch(Clock::time_point submit,
                      Clock::time_point end,
                      const std::vector<TransferRequest>& entries,
                      const char* failure) {
      if (!first_submit) {
        first_submit = submit;
      }
      last_submission_end = end;
      submitted_time += end - submit;
      failure_stage = failure;
      if (!failure) {
        for (const auto& entry : entries) {
          completed_bytes += entry.length;
        }
      }
    }
  };

  struct BufferTransferMapping {
    int64_t buf_id = 0;
    std::vector<uint64_t> local_ids;
    std::vector<uint64_t> remote_ids;
  };

  MooncakeTransferEngine(const uint16_t listen_port,
                         const torch::Device& device);
  virtual ~MooncakeTransferEngine() = default;

  std::string initialize();

  virtual bool register_memory(
      std::vector<void*> addrs,
      std::vector<size_t> lens,
      std::vector<uint64_t> buf_bytes,
      std::unordered_map<void*, torch::Tensor> host_caches = {});

  bool move_memory_blocks(const std::string& remote_addr,
                          const std::vector<uint64_t>& src_blocks,
                          const std::vector<uint64_t>& dst_blocks,
                          const std::vector<int64_t>& buf_ids,
                          MoveOpcode move_opcode);

  virtual bool move_memory_groups(
      const std::string& remote_addr,
      const std::vector<BufferTransferMapping>& mappings,
      MoveOpcode move_opcode,
      MoveObservation* observation = nullptr);

  virtual bool move_memory_regions(const std::string& remote_addr,
                                   const std::vector<ByteRegion>& regions,
                                   MoveOpcode move_opcode,
                                   bool* unsafe = nullptr,
                                   MoveObservation* observation = nullptr);

  bool link_sessions(const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& remote_addrs);

  Status set_local_cache_layout(const WorkerCacheLayoutManifest& manifest);

  bool has_outgoing_plan(const std::string& remote_addr,
                         CacheNamespace cache_namespace) const;
  virtual bool has_reshard_plan(const std::string& remote_addr) const;

  Status bind_outgoing_regions(const std::string& remote_addr,
                               const std::vector<KVTransferMapping>& mappings,
                               CacheNamespace cache_namespace,
                               int64_t layer_id,
                               std::vector<ByteRegion>* regions) const;
  Status bind_outgoing_regions_explicit(
      const std::string& remote_addr,
      const std::vector<ExplicitResourceMapping>& mappings,
      CacheNamespace cache_namespace,
      int64_t layer_id,
      std::vector<ByteRegion>* regions) const;

  virtual bool pull_memory_blocks(const std::string& remote_addr,
                                  const std::vector<uint64_t>& src_blocks,
                                  const std::vector<uint64_t>& dst_blocks,
                                  const std::vector<int64_t>& buf_ids);

  virtual bool push_memory_blocks(const std::string& remote_addr,
                                  const std::vector<uint64_t>& src_blocks,
                                  const std::vector<uint64_t>& dst_blocks,
                                  const std::vector<int64_t>& buf_ids);

  // Use raw offsets in the registered region in buffer[0].
  bool move_memory_by_global_offsets(const std::string& remote_addr,
                                     const std::vector<uint64_t>& src_offsets,
                                     const std::vector<uint64_t>& dst_offsets,
                                     size_t transfer_size,
                                     MoveOpcode move_opcode);

  bool open_session(const uint64_t cluster_id, const std::string& remote_addr);

  bool close_session(const uint64_t cluster_id, const std::string& remote_addr);

  proto::MooncakeTransferEngineService_Stub* create_rpc_channel(
      uint64_t cluster_id);

 protected:
  virtual bool fetch_cache_layout(uint64_t cluster_id,
                                  const std::string& remote_addr,
                                  WorkerCacheLayoutManifest* manifest);
  virtual bool set_remote_peer(uint64_t cluster_id,
                               const std::string& remote_addr,
                               const WorkerCacheLayoutManifest& manifest,
                               CachePeerMode mode);
  virtual bool set_local_peer(const WorkerCacheLayoutManifest& manifest,
                              CachePeerMode mode);

 private:
  // Preserve the exact identity used by idempotent ABSENT requests.
  struct LocalCachePeer {
    WorkerCacheLayoutManifest local_manifest;
    WorkerCacheLayoutManifest remote_manifest;
  };

  uint16_t listen_port_;
  std::vector<uint64_t> buf_bytes_;
  Device device_;
  MooncakeTransferEngineCore& core_;
  std::mutex session_mutex_;
  std::unordered_map<std::string, int32_t> session_ref_counts_;
  std::unordered_map<std::string, LocalCachePeer> cache_peers_;
};

class MooncakeTransferEngineService
    : public proto::MooncakeTransferEngineService {
 public:
  MooncakeTransferEngineService() = default;

  ~MooncakeTransferEngineService() override = default;

  void OpenSession(google::protobuf::RpcController* controller,
                   const proto::SessionInfo* request,
                   proto::Status* response,
                   google::protobuf::Closure* done) override;

  void CloseSession(google::protobuf::RpcController* controller,
                    const proto::SessionInfo* request,
                    proto::Status* response,
                    google::protobuf::Closure* done) override;

  void SetCachePeer(google::protobuf::RpcController* controller,
                    const proto::CachePeerRequest* request,
                    proto::Status* response,
                    google::protobuf::Closure* done) override;

  void GetCacheLayoutManifest(google::protobuf::RpcController* controller,
                              const proto::Empty* request,
                              proto::WorkerCacheLayoutManifest* response,
                              google::protobuf::Closure* done) override;
};

}  // namespace xllm
