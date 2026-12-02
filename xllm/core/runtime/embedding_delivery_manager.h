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

#include <folly/Function.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_send_pool.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/encoder_result.h"
#include "core/util/threadpool.h"

namespace xllm {

namespace runtime {
struct Options;
}

class EmbeddingDeliveryManager final {
 public:
  struct Options {
    // Caps in-flight deliveries counted from key reservation until removal.
    size_t max_inflight_deliveries = 4096;
    // Device memory (MiB) reserved for the enabled encoder cache when sizing
    // the send pool; 0 when no cache is enabled. Only create() reads it.
    int64_t encoder_cache_mib = 0;
  };

  EmbeddingDeliveryManager(Options options,
                           std::unique_ptr<EmbeddingSendPool> pool,
                           std::shared_ptr<EmbeddingTransfer> transfer);
  ~EmbeddingDeliveryManager();

  static std::unique_ptr<EmbeddingDeliveryManager> create(
      const torch::Device& device,
      const runtime::Options& options,
      Options manager_options);

  struct StageOutcome {
    // True once staging takes responsibility for the producer input lifetime.
    bool retains_producer_inputs = false;
    std::vector<EncoderResult> results;
  };

  // Identities, tensors, and results follow multimodal input order.
  [[nodiscard]] StageOutcome stage_and_publish(
      std::vector<EmbeddingDeliveryIdentity> delivery_ids,
      const std::vector<torch::Tensor>& tensors,
      const MMBatchData& cpu_inputs,
      const MMBatchData& device_inputs,
      StreamEventPtr producer_event);
  // The plan must come from proto_to_embedding_delivery_plan, which validates
  // its targets and budget.
  void accept(EmbeddingDeliveryPlan plan,
              std::function<void(EmbeddingDeliveryAcceptance)> done);
  bool cancel_embedding_request(const std::string& uid,
                                int64_t deadline_unix_ms);
  // Returns whether report draining finished within the shutdown deadline.
  bool shutdown(std::chrono::milliseconds timeout);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;
  enum class ReportPhase : uint8_t { WAITING, IN_FLIGHT, DONE };

  struct TargetProgress {
    EmbeddingWriteTarget target;
    EmbeddingTargetWriteState write_state = EmbeddingTargetWriteState::PENDING;
    ReportPhase report_phase = ReportPhase::WAITING;
    TimePoint retry_at{};
  };

  enum class DeliveryPhase : uint8_t {
    WAITING_FOR_OUTPUT,  // Accept arrived before stage submission.
    STAGING,             // Stage submitted without an accepted plan.
    STAGING_ACCEPTED,    // Stage outstanding with an accepted plan.
    UNCLAIMED,           // Staged output available for Accept.
    DRAINING_STAGE,      // Plan abandoned; stage still outstanding.
    DELIVERING,          // Stage ended (or never started); write/report only.
  };

  struct Delivery {
    DeliveryPhase phase = DeliveryPhase::STAGING;
    // Unclaimed source TTL, independent of the receive lease.
    TimePoint expires_at{};
    // When the receiver's lease on its target buffers ends. Derived from the
    // plan's remaining budget, so it matches the deadline the receiver itself
    // enforces. A cancel shortens it, which also bounds any in-flight write.
    TimePoint lease_expires_at{};
    bool timeout_notified = false;
    bool report_unacknowledged = false;
    std::atomic<bool> cancelled{false};
    torch::Tensor source;
    std::string report_endpoint;
    // Empty until a plan is accepted.
    std::vector<TargetProgress> targets;
    size_t pending_target_write_count = 0;
  };

  using Deliveries = std::unordered_map<EmbeddingDeliveryIdentity,
                                        std::shared_ptr<Delivery>,
                                        EmbeddingDeliveryIdentityHash>;
  using DeliveryKeys = std::vector<EmbeddingDeliveryIdentity>;

  struct WriteOwner {
    EmbeddingDeliveryIdentity key;
    size_t target_index = 0;
    std::shared_ptr<Delivery> delivery;
  };

  class CallbackLink;
  using Event = folly::Function<void(EmbeddingDeliveryManager&)>;
  static bool post(const std::weak_ptr<CallbackLink>& link, Event event);
  void schedule(TimePoint due, Event event);
  EmbeddingDeliveryAcceptance accept_on_control(EmbeddingDeliveryPlan plan,
                                                TimePoint received_at);
  void on_staged(const DeliveryKeys& keys,
                 std::vector<torch::Tensor> sources,
                 TimePoint staged_at);
  void start_writes(const EmbeddingDeliveryIdentity& key, Delivery& delivery);
  // True when every target is exactly one source-sized write. The receiving
  // side owns the layout, so its target lengths are the only shape the sender
  // must agree with.
  static bool targets_match_source(const std::vector<TargetProgress>& targets,
                                   const torch::Tensor& source);
  // Submits every queued write together until the queue is empty.
  void drain_writes();
  void notify_timeout(const EmbeddingDeliveryIdentity& key, Delivery& delivery);
  void abandon(const EmbeddingDeliveryIdentity& key,
               Delivery& delivery,
               const char* reason);
  void report_not_written(const EmbeddingDeliveryIdentity& key,
                          Delivery& delivery,
                          const char* reason);
  std::shared_ptr<Delivery> find_delivery(const EmbeddingDeliveryIdentity& key);
  void complete_write(const EmbeddingDeliveryIdentity& key,
                      size_t index,
                      EmbeddingTargetWriteState state);
  void report_targets(const EmbeddingDeliveryIdentity& key, Delivery& delivery);
  void complete_report(const EmbeddingDeliveryIdentity& key,
                       const std::vector<size_t>& indices,
                       const std::vector<EmbeddingTargetAck>& acks);
  void erase_if_finished(const EmbeddingDeliveryIdentity& key,
                         Delivery& delivery);
  void erase_delivery(const EmbeddingDeliveryIdentity& key, Delivery& delivery);
  // deliveries_by_uid_ maintenance; callers hold deliveries_mutex_.
  void index_delivery(const EmbeddingDeliveryIdentity& key);
  void unindex_delivery(const EmbeddingDeliveryIdentity& key);
  void notify_drain();

  const size_t max_inflight_deliveries_;
  const std::unique_ptr<EmbeddingSendPool> pool_;
  const std::shared_ptr<EmbeddingTransfer> transfer_;
  const std::shared_ptr<CallbackLink> callback_link_;

  std::mutex shutdown_mutex_;
  std::atomic<bool> stopping_{false};
  bool reports_drained_on_shutdown_ = false;

  // Protects map membership and phase. Only control_ touches other Delivery
  // fields. Producers can only erase a STAGING entry on submission failure.
  std::mutex deliveries_mutex_;
  Deliveries deliveries_;
  // Keys by request UID so cancellation does not scan every retained delivery.
  // Guarded by deliveries_mutex_.
  std::unordered_map<std::string, std::vector<EmbeddingDeliveryIdentity>>
      deliveries_by_uid_;
  // A cancellation may overtake both Encode and Accept. Guarded by
  // deliveries_mutex_.
  std::unordered_set<std::string> cancelled_requests_;
  // Shutdown waits for reserved submissions to queue completion before
  // draining the pool and closing callbacks.
  std::condition_variable stage_submissions_drained_;
  size_t pending_stage_submissions_ = 0;

  // control_ owns these counters. Writers borrow the source until completion.
  size_t accepted_delivery_count_ = 0;
  size_t total_pending_write_count_ = 0;
  std::optional<std::promise<void>> writes_drained_;
  std::optional<std::promise<void>> reports_drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-delivery"};

  // Hands writes from control_ to writers_. Indices match across vectors.
  std::mutex writes_mutex_;
  std::vector<EmbeddingWrite> pending_writes_;
  std::vector<WriteOwner> pending_write_owners_;
  bool writes_draining_ = false;
  ThreadPool writers_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-write"};
};

}  // namespace xllm
