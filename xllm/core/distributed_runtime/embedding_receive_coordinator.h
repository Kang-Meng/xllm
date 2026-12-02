/* Copyright 2026 The xLLM Authors.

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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_request.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/threadpool.h"

namespace xllm {

class EmbeddingReceiveState;
class WorkerClient;

// Runs the Prefill protocol from embedding_transfer.h on a single control
// queue. The scheduler sees readiness through EmbeddingReceiveState.
class EmbeddingReceiveCoordinator final {
 public:
  // workers must be dense, DP-major and TP-minor: index
  // dp_rank * local_tp_size + local_rank is the local_rank-th worker of DP
  // group dp_rank. Context parallelism is rejected by the engine because this
  // layout covers only the TP ranks of each DP group.
  EmbeddingReceiveCoordinator(
      uint32_t dp_size,
      uint32_t local_tp_size,
      std::vector<std::shared_ptr<WorkerClient>> workers,
      std::string report_endpoint,
      std::chrono::milliseconds receive_timeout,
      std::chrono::milliseconds shutdown_timeout);
  ~EmbeddingReceiveCoordinator();

  // Starts a receive for a Service-assigned request UID. The DP rank must
  // be in [0, dp_size). Ingress validation guarantees unique mm_item_index
  // values across sources. The request carries the source manifest shared with
  // the request state, so the coordinator iterates it without copying. The
  // receive lifetime is Prefill's own `receive_timeout_`, not a Service value.
  // `attach_id` is the internal request id carried by the scheduled sequence,
  // which lets workers attach received tensors to this exact session. A
  // Service cancel may arrive before the UID is registered; the coordinator
  // records it and honors it here.
  std::shared_ptr<EmbeddingReceiveState> start(std::string request_uid,
                                               std::string attach_id,
                                               int32_t dp_rank,
                                               EmbeddingReceiveRequest request);
  // Cancels the logical receive. True means the cancel was accepted for
  // processing; it does not mean the session existed. False means the
  // coordinator is closed. The Service's optional expiry is ignored: Prefill
  // decides how long a cancel stays meaningful.
  bool cancel_receive(std::string uid, int64_t deadline_unix_ms);
  // Reports that one item missed its delivery deadline. A late notification is
  // ignored once the item is readable or the receive is finishing.
  bool notify_item_timeout(std::string uid, uint32_t mm_item_index);
  void shutdown();
  // Forwards each report to the worker of its rank and invokes `done` exactly
  // once with their acks, on the thread that completes the last worker reply,
  // or inline on the calling thread when no report can be forwarded. `done`
  // never runs on the receive control thread. Acks are applied there as a
  // separate event, so readiness may lag this callback by one event.
  void report_async(std::vector<EmbeddingTargetReport> reports,
                    std::function<void(std::vector<EmbeddingTargetAck>)> done);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;
  // PREPARING collects worker buffers before submitting any Accept.
  // DELIVERING submits Accepts and tracks per-rank write acknowledgements.
  // WAITING_TO_FINISH waits for outstanding RPCs and consumer release after
  // all items become readable or the receive fails.
  // FINISHING retries the same Finish until every worker that may hold memory
  // confirms its writes have drained.
  enum class Phase { PREPARING, DELIVERING, WAITING_TO_FINISH, FINISHING };

  struct ItemProgress {
    // Identity and row count from the source manifest, in manifest order.
    EmbeddingReceiveItem descriptor;
    std::string source_endpoint;
    std::vector<EmbeddingWriteTarget> targets;
    // Only definitive rejection lets Finish assert that a write never began.
    bool may_write = false;
    // Ranks are a dense local range, so one flag per local rank avoids a
    // per-ack hash allocation on the Report path.
    std::vector<bool> readable_by_local_rank;
    uint32_t readable_rank_count = 0;
  };

  // Service may cancel after dispatch but before the scheduler starts receive;
  // membership alone is enough, the deadline is guarded by its timer.
  std::unordered_set<std::string> early_cancels_;
  struct PendingReceive {
    // Key of `receives_`. Stored so the record can name itself without going
    // through `consumer_state`.
    std::string request_uid;
    Phase phase = Phase::PREPARING;
    std::shared_ptr<EmbeddingReceiveState> consumer_state;
    // Internal request id the worker uses to attach this receive.
    std::string attach_id;
    uint32_t first_global_rank = 0;
    int64_t late_prepare_fence_unix_ms = 0;
    // Prefill-owned lease on the target buffers this receive reserves. The
    // Service does not set it; it expires even when no cancel ever arrives.
    TimePoint lease_expires_at;
    size_t pending_rpcs = 0;
    // Indexed by local rank within this DP group. True means the worker may
    // still hold an allocation and must acknowledge Finish.
    std::vector<bool> finish_pending_by_local_rank;
    // One entry per source, in manifest order; each carries its own identity.
    std::vector<ItemProgress> items;
    std::unordered_map<uint32_t, size_t> item_positions;
    // Populated on entry to FINISHING and reused for retries.
    std::vector<uint32_t> not_written_mm_item_indices;
    bool retry_scheduled = false;
  };

  // The link gates posting by late callbacks without extending the lifetime
  // of the coordinator or letting its control thread destroy its own queue.
  class CallbackLink;
  using Event = folly::Function<void(EmbeddingReceiveCoordinator&)>;
  // Returns false when the coordinator has already closed and the event was
  // dropped, so callers can complete their own bookkeeping directly.
  static bool post(const std::weak_ptr<CallbackLink>& link, Event event);
  void schedule(TimePoint due, Event event);
  void start_on_control(EmbeddingReceiveRequest request,
                        std::string attach_id,
                        uint32_t first_global_rank,
                        std::shared_ptr<EmbeddingReceiveState> consumer_state);
  // Shared implementation of the two public cancel entry points.
  bool abort(std::string uid, std::optional<uint32_t> timed_out_item);
  // Remembers a cancel that arrived before its receive, for one receive window.
  void record_early_cancel(std::string uid);
  PendingReceive* find_receive(const std::string& request_uid);
  PendingReceive& require_receive(const std::string& request_uid);
  void prepare(PendingReceive& receive);
  void complete_prepare(PendingReceive& receive,
                        uint32_t local_rank,
                        EmbeddingReceivePreparation preparation);
  void submit_accepts(PendingReceive& receive);
  void apply_ack(const EmbeddingTargetAck& ack);
  // May erase the receive if cleanup has already drained.
  void fail(PendingReceive& receive, Status status);
  void progress_finish(PendingReceive& receive);
  void complete_finish(const std::string& request_uid,
                       uint32_t local_rank,
                       bool writes_drained);
  // Erases the receive once no worker may still hold memory for it. Requires
  // no outstanding RPC or Finish retry.
  bool erase_if_finished(const PendingReceive& receive);

  const uint32_t dp_size_;
  const uint32_t local_tp_size_;
  const std::vector<std::shared_ptr<WorkerClient>> workers_;
  // Lifetime of one receive, measured from the moment it is dispatched. The
  // Service does not hand this down, so Prefill owns it.
  const std::chrono::milliseconds receive_timeout_;
  const std::chrono::milliseconds shutdown_timeout_;
  const std::shared_ptr<CallbackLink> callback_link_;
  std::atomic<bool> stopping_{false};
  std::mutex shutdown_mutex_;

  // Accessed only on control_.
  const std::string report_endpoint_;
  std::unordered_map<std::string, PendingReceive> receives_;
  std::optional<std::promise<void>> drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-receive"};
};

}  // namespace xllm
