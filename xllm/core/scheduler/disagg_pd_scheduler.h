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

#include <absl/time/time.h>
#include <brpc/channel.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "disagg_pd.pb.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/request/request.h"
#include "framework/tokenizer/tokenizer.h"
#include "runtime/xservice_client.h"
#include "scheduler/continuous_scheduler.h"
#include "server/xllm_server_registry.h"
#include "util/blockingconcurrentqueue.h"
#include "util/threadpool.h"

namespace xllm {

inline constexpr int32_t kDecodeAddNewPromptTooLongStatusCode = 413;
// An unsupported/malformed forwarded constraint cannot succeed on retry.
inline constexpr int32_t kDecodeConstraintRejectedStatusCode = 422;

bool is_permanent_rejection(int32_t status_code);

// Flat KV managers reserve block 0 for padding, so only num_blocks - 1 blocks
// can belong to a request. Returns true only when the prompt can never fit,
// independent of current cache pressure.
bool exceeds_decode_capacity(size_t num_prompt_tokens,
                             size_t block_size,
                             size_t num_blocks);

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response);

// The KV-split admission decision one dispatched request resolves to: the
// width plan, the TransferKVInfo mapping claim it licenses, and the rejection
// reason when the width or allocation mapping contract is incompatible.
struct KvSplitDispatchPlan {
  KvSplitWidthPlan plan = KvSplitWidthPlan::UNRECONCILABLE;
  // Whether a TransferKVInfo built from the decode instance's allocation
  // response may claim the rank-local 1:1 mapping. Exact only when a response
  // was passed to resolve_kv_split_plan().
  bool rank_local_mapping = false;
  // Human-readable rejection reason; empty unless the plan is UNRECONCILABLE.
  std::string reason;
};

// KV-split width resolution determines how a PUSH toward `remote_info` may map
// source logical blocks onto the destination's declared block table, and
// assembles the TransferKVInfo rank-local mapping decision from the decode
// instance's allocation `response`.
//
// `src_kv_split_size` / `src_cp_index_write_mode` are the SOURCE's declared
// width and write mode (instance_info_); `remote_info` is the destination's
// registered record. `response` is nullptr until the AddNewRequests RPC has
// returned: only the width plan is known. After the RPC, destination group IDs
// are validated before installing transfer state. KV tables start after their
// shared prefix; other groups start at logical block zero.
KvSplitDispatchPlan resolve_kv_split_plan(
    int32_t src_kv_split_size,
    int32_t src_cp_index_write_mode,
    const InstanceInfo& remote_info,
    const proto::DisaggResponse* response);

class DisaggPDScheduler : public ContinuousScheduler {
 public:
  DisaggPDScheduler(Engine* engine, const Options& options);

  ~DisaggPDScheduler() override;

  uint32_t get_waiting_requests_num() const override {
    return prefill_queue_->size() + pending_admission_requests();
  };

  void step(const absl::Duration& timeout) override;

  // prefill-1: for prefill send new request to decode
  virtual void dispatch_requests();
  // prefill-2: for prefill send first token to decode
  virtual void prefill_send_first_generation();

  // decode-1: for decode recveive new request from prefill
  virtual bool decode_schedule(std::shared_ptr<Request>& request,
                               const std::string& prefill_instance_name);
  // decode-2: for decode receive first token from prefill
  virtual bool decode_recv_first_generation(
      const std::string& req_id,
      int64_t token_id,
      bool has_logprob,
      float logprob,
      double time_to_first_token_latency_seconds,
      double upstream_elapsed_seconds,
      std::vector<int64_t> top_tokens,
      std::vector<float> top_logprobs,
      const std::string& kv_cache_transfer_mode,
      std::vector<uint64_t> src_cluster_ids,
      std::vector<std::string> src_addrs,
      std::vector<KVTransferMapping> source_mappings,
      int32_t src_dp_size,
      int32_t src_dp_rank,
      bool prefill_text_withheld,
      torch::Tensor mtp_bootstrap_embedding = torch::Tensor(),
      int32_t num_cached_tokens = 0,
      const proto::RequestPhaseTiming* phase_timing = nullptr,
      std::optional<int32_t> mrope_position_delta = std::nullopt,
      std::optional<uint64_t> confirmed_upstream_output_tokens = std::nullopt,
      const proto::EngineRequestTrace* prefill_engine_trace = nullptr,
      const std::string& rpc_attempt_id = {},
      const proto::RequestObservationContext* rpc_observation = nullptr);

  // Only consumes a matching waiting reservation, never a running request.
  // `unsafe` comes from the Prefill transfer result: when set, the
  // reservation's target blocks are parked for a lease instead of returning to
  // the pool. `unsafe_leased` reports whether such a lease was actually
  // created.
  bool release_reservation(const std::string& req_id,
                           const std::string& reservation_id,
                           bool unsafe = false,
                           bool* unsafe_leased = nullptr);

  // Only cancels Decode requests after KV restore/handoff, on the scheduler
  // thread. Never frees a reservation that Prefill may still be writing.
  proto::CancelRequestResponse::Result cancel_request(
      const proto::CancelRequestRequest& request);

  // Decode admits a request from Prefill and allocates its prompt blocks
  // with prefix cache.
  DecodeAdmissionResult try_admit(const std::shared_ptr<Request>& request);

  // Classifies a failed allocation as permanently oversized.
  // DSV4 multi-manager layouts conservatively return false because
  // their effective token capacity cannot be derived from the flat KV count.
  bool exceeds_decode_capacity(Sequence* sequence) const;

  bool enable_schedule_overlap() { return options_.enable_schedule_overlap(); };

  void get_latency_metrics(std::vector<int64_t>& ttft,
                           std::vector<int64_t>& tbt) override;

  bool link_instance(const std::string& instance_name,
                     const std::vector<uint64_t>& cluster_ids,
                     const std::vector<std::string>& addrs,
                     const std::vector<uint16_t>& ports,
                     const int32_t dp_size,
                     const int32_t src_kv_split_size);

  bool unlink_instance(const std::string& instance_name,
                       const std::vector<uint64_t>& cluster_ids,
                       const std::vector<std::string>& addrs,
                       const std::vector<uint16_t>& ports,
                       const int32_t dp_size,
                       const int32_t src_kv_split_size);

 protected:
  DisaggPDScheduler(Engine* engine,
                    const Options& options,
                    bool start_services);

  void release_failed_request(const std::shared_ptr<Request>& request) override;

  // Publishes the local request after Decode has reserved its KV blocks.
  // Failure releases that reservation and terminates the request on Prefill.
  bool submit_reserved_prefill(const std::shared_ptr<Request>& request);
  bool reject_queued_request(const std::shared_ptr<Request>& request) override;

  // Fail a request whose kv_split pair resolve_kv_split_plan marked
  // UNRECONCILABLE.
  void reject_unreconcilable_kv_split(const std::shared_ptr<Request>& request,
                                      const std::string& instance_name,
                                      const std::string& reason,
                                      bool release_prefill_blocks);

  // Caller-safe snapshot of a destination's registered record, taken under
  // instance_channel_map_mutex_: check_remote_instance_info inserts into
  // remote_instances_info_ on the RPC thread, so an
  // unlocked operator[] read races the map's rehash -- and for a missing
  // key operator[] would INSERT a default record (kv_split_size = 1,
  // empty name), silently flipping the width gate's failure direction to
  // "admit". Dispatch paths take one snapshot per request before the
  // width gate and carry it through the response handling, so the push
  // defense sees exactly the record the gate validated. std::nullopt when
  // the instance has no record (unlinked, or the cached channel predates
  // registration) -- callers must fail closed on that.
  std::optional<InstanceInfo> locked_remote_instance_info(
      const std::string& instance_name);

  // The full KV-split admission sequence every dispatch path runs before
  // touching a destination: snapshot the peer's registered record under the
  // registry lock, fail closed when the record is missing (the request is
  // already failed through process_failed_request), resolve the width plan
  // through resolve_kv_split_plan, and reject through
  // reject_unreconcilable_kv_split when the pair is UNRECONCILABLE. Returns
  // the snapshot on success.
  std::optional<InstanceInfo> admit_kv_split_request(
      const std::shared_ptr<Request>& request,
      const std::string& instance_name,
      bool release_prefill_blocks);

  // Caller holds received_request_map_mutex_. Deallocation stays outside it.
  std::shared_ptr<Request> take_waiting_request(const std::string& req_id);
  // Caller holds received_request_map_mutex_. Every exit that destroys a
  // waiting reservation must route through this: an unsafe reservation is
  // parked in kv_unsafe_leases_ and returns true; safe reservations return
  // false and stay owned by the caller (release resets them, unlink only drops
  // its reference).
  bool lease_waiting_reservation_if_unsafe_locked(
      const std::string& req_id,
      const std::shared_ptr<Request>& request,
      absl::Time now,
      bool unsafe);
  // Caller holds received_request_map_mutex_.
  void prune_cancelled_reservations(absl::Time now);

  // Returns blocks held past their unsafe-transfer lease. Runs every scheduler
  // step so an expired lease is returned without waiting for new traffic.
  void release_expired_kv_unsafe_leases();
  // Caller holds received_request_map_mutex_; check and insertion must be
  // atomic with respect to release_reservation.
  bool is_cancelled_reservation(const Request& request);

  void do_permanent_rejection(const std::shared_ptr<Request>& request);

  void enqueue_ready_request(std::shared_ptr<Request> request) override;
  bool overlaps_decode_admission(const Request& request) const override;
  bool enqueue_input_ready_request(std::shared_ptr<Request> request) override;
  bool admit_decode_grant(std::shared_ptr<Request> request);

  // Pre-execute prefill requests of different lengths at startup and obtain the
  // corresponding TTFT for calculating the estimated TTFT of requests.
  void profile_ttft();

  void profile_tpot();

  void cache_prefill_blocks(Request* request);

  void restore_disaggregated_latency(Request* request,
                                     double time_to_first_token_latency_seconds,
                                     double upstream_elapsed_seconds);

  // check remote instance info, if not exist, get from master service
  bool check_remote_instance_info(const std::string& instance_name);

  // create rpc channel to remote instance,
  // we can get remote instance info from master service.
  proto::DisaggPDService_Stub* create_rpc_channel(
      const std::string& instance_name);

  virtual void start_rpc_server();

  // Initialize RPC server and xservice client
  // This method waits for the RPC server to be initialized and sets up the
  // xservice client connection.
  void initialize_rpc_server(const std::string& server_name);

  // Register instance information including name, RPC address, type, and cache
  // info
  void register_instance_info(const std::string& server_name, Engine* engine);

  void update_token_latency_metrics(std::vector<Sequence*>& sequences) override;

  // remote instance name(ID) -> instance info
  std::unordered_map<std::string, InstanceInfo> remote_instances_info_;

  // rpc server for prefill/decode instance
  std::unique_ptr<std::thread> rpc_server_thread_;

  // request_id -> brpc channel
  // brpc channel is connected to remote instance rpc server
  std::unordered_map<std::string, proto::DisaggPDService_Stub*>
      req_to_channel_map_;
  std::unordered_map<std::string, proto::DisaggPDService_Stub*>
      instance_channel_map_;
  std::mutex req_to_channel_map_mutex_;
  std::mutex instance_channel_map_mutex_;

  // for prefill, dispatch request to Decode instance
  std::unique_ptr<std::thread> dispatch_thread_;

  moodycamel::BlockingConcurrentQueue<std::shared_ptr<Request>>
      prefill_request_queue_;
  moodycamel::BlockingConcurrentQueue<std::shared_ptr<Request>>
      prefill_request_queue_offline_;
  std::atomic<size_t> dispatch_waiting_requests_{0};
  std::atomic<size_t> dispatch_active_requests_{0};
  std::atomic<size_t> kv_preparing_requests_{0};
  bool discard_cancelled_dispatch_request(
      const std::shared_ptr<Request>& request);
  void append_request_queue_metrics(
      std::vector<std::pair<std::string, size_t>>& queues) override;

  // use threadpool to handle prefill-completed request
  ThreadPool prefill_threadpool_{/*num_threads=*/1,
                                 /*cpu_binding=*/false,
                                 /*pool_name=*/"DisaggPDScheduler.prefill"};

  // Release retries must not delay FirstGeneration or local KV reclamation.
  ThreadPool reservation_release_threadpool_{
      /*num_threads=*/1,
      /*cpu_binding=*/false,
      /*pool_name=*/"DisaggPDScheduler.reservation_release"};

  // related decode instance name(ID) list
  std::vector<std::string> decode_inst_names_;
  // TODO later
  // std::vector<std::string> updated_decode_inst_names;
  int current_decode_idx_ = 0;

  // for decode
  // Waiting reservations only; removed before FirstGeneration restores KV.
  std::unordered_map<std::string, std::shared_ptr<Request>>
      received_request_map_;
  struct DecodeCancellationEntry {
    std::weak_ptr<Request> request;
    bool ready = false;
    bool cancel_requested = false;
  };
  // Covers waiting, restoring and handed-off requests under the same lock as
  // received_request_map_. Taking a waiting request must preserve this entry:
  // ready stays false through restore/enqueue, then becomes true after enqueue.
  // Release/unlink retire only waiting entries; enqueue failure erases its
  // entry. Weak entries do not retain finished requests and are pruned after
  // expiry.
  std::unordered_map<std::string, DecodeCancellationEntry>
      decode_cancellation_entries_;
  // A release can arrive before a timed-out AddNewRequests finishes on Decode.
  std::unordered_map<std::string, absl::Time> cancelled_reservations_;
  absl::Time next_cancellation_prune_ = absl::InfinitePast();
  struct KvUnsafeLease {
    std::shared_ptr<Request> request;
    absl::Time deadline;
  };
  // Waiting reservations released after an unsafe PUSH. Holding the Request
  // keeps its blocks out of the pool until the lease expires; guarded by
  // received_request_map_mutex_.
  std::vector<KvUnsafeLease> kv_unsafe_leases_;
  std::atomic<size_t> kv_unsafe_lease_holders_{0};
  std::atomic<size_t> reservation_waiting_requests_{0};
  // prefill_instance_name -> set of request_ids.
  // Used for bulk cleanup when a prefill instance is unlinked.
  std::unordered_map<std::string, std::unordered_set<std::string>>
      instance_to_received_requests_map_;
  // request_id -> prefill_instance_name.
  // Used to efficiently remove a request from
  // instance_to_received_requests_map_ when the request is processed.
  std::unordered_map<std::string, std::string> request_to_instance_map_;
  std::mutex received_request_map_mutex_;

  // Lock for multi-threaded read-write latency metrics
  std::vector<int64_t> recent_ttft_;
  std::vector<int64_t> recent_tbt_;
  std::mutex latency_metrics_mutex_;

  // Lock for multi-threaded read-write linked instances
  std::mutex linked_instances_mutex_;
  std::unordered_set<std::string> linked_instance_;
  // Kept separate from linked_instances_mutex_: unlink_cluster waits for
  // workers, but queue admission must observe the down event immediately.
  std::mutex decode_availability_mutex_;
  std::unordered_map<std::string, uint64_t> decode_link_epochs_;
  std::unordered_set<std::string> unlinked_instances_;
  std::unordered_map<std::string, size_t> pending_unlinks_;

  std::string server_name_;
};

}  // namespace xllm
