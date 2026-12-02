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

#include "core/distributed_runtime/embedding_receive_coordinator.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <folly/futures/HeapTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/runtime/worker_client.h"

namespace xllm {
namespace {

using ReportCallback = std::function<void(std::vector<EmbeddingTargetAck>)>;

// Receive timers must run without libevent.
folly::Timekeeper* embedding_receive_timekeeper() {
  static folly::HeapTimekeeper timekeeper;
  return &timekeeper;
}

std::shared_ptr<brpc::Channel> open_delivery_control_channel(
    const std::string& endpoint) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channel_cache;

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = channel_cache.find(endpoint);
    if (it != channel_cache.end()) {
      return it->second;
    }
  }

  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms = kEmbeddingRpcTimeoutMs;
  options.connect_timeout_ms = kEmbeddingRpcTimeoutMs;
  options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &options) != 0) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

class DeliveryClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<DeliveryClosure> owner(this);
    if (controller_.Failed()) {
      done_({EmbeddingAcceptCode::UNKNOWN, controller_.ErrorText()});
      return;
    }
    done_(proto_to_embedding_delivery_acceptance(std::move(response_)));
  }
  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::AcceptEmbeddingDeliveryRequest request_;
  proto::AcceptEmbeddingDeliveryResponse response_;
  std::function<void(EmbeddingDeliveryAcceptance)> done_;
};

void accept_delivery_async(
    const std::string& endpoint,
    const EmbeddingDeliveryPlan& plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  auto channel = open_delivery_control_channel(endpoint);
  if (!channel) {
    done({EmbeddingAcceptCode::REJECTED, "source endpoint is unavailable"});
    return;
  }
  auto call = std::make_unique<DeliveryClosure>();
  embedding_delivery_plan_to_proto(plan, call->request_.mutable_plan());
  call->channel_ = channel;
  call->done_ = std::move(done);
  proto::EmbeddingControlService_Stub stub(channel.get());
  auto* pending = call.release();
  stub.AcceptEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

void forward_reports(const std::vector<std::shared_ptr<WorkerClient>>& workers,
                     std::vector<EmbeddingTargetReport> reports,
                     ReportCallback done) {
  std::unordered_map<uint32_t, std::vector<EmbeddingTargetReport>> groups;
  groups.reserve(reports.size());
  for (auto& report : reports) {
    const uint32_t global_rank = report.rank;
    if (global_rank >= workers.size()) {
      LOG(ERROR) << "Invalid embedding report global_rank=" << global_rank;
      continue;
    }
    groups[global_rank].emplace_back(std::move(report));
  }
  std::vector<std::shared_ptr<WorkerClient>> targets;
  std::vector<folly::SemiFuture<std::vector<EmbeddingTargetAck>>> futures;
  targets.reserve(groups.size());
  futures.reserve(groups.size());
  for (const auto& [global_rank, rank_reports] : groups) {
    targets.emplace_back(workers[global_rank]);
    futures.emplace_back(
        targets.back()->report_embedding_delivery_async(rank_reports));
  }
  // The callback retains the workers through shutdown. It must not capture the
  // engine or master.
  folly::collectAll(std::move(futures))
      .via(&folly::InlineExecutor::instance())
      .thenValue([targets = std::move(targets), done = std::move(done)](
                     std::vector<folly::Try<std::vector<EmbeddingTargetAck>>>
                         results) {
        size_t total_acks = 0;
        for (const auto& result : results) {
          if (result.hasValue()) {
            total_acks += result->size();
          }
        }
        std::vector<EmbeddingTargetAck> acks;
        acks.reserve(total_acks);
        for (auto& result : results) {
          if (result.hasValue()) {
            acks.insert(acks.end(),
                        std::make_move_iterator(result->begin()),
                        std::make_move_iterator(result->end()));
          }
        }
        done(std::move(acks));
      });
}

}  // namespace

class EmbeddingReceiveCoordinator::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingReceiveCoordinator* coordinator)
      : coordinator_(coordinator) {}

  std::mutex mutex_;
  EmbeddingReceiveCoordinator* coordinator_;
};

EmbeddingReceiveCoordinator::EmbeddingReceiveCoordinator(
    uint32_t dp_size,
    uint32_t local_tp_size,
    std::vector<std::shared_ptr<WorkerClient>> workers,
    std::string report_endpoint,
    std::chrono::milliseconds receive_timeout,
    std::chrono::milliseconds shutdown_timeout)
    : dp_size_(dp_size),
      local_tp_size_(local_tp_size),
      workers_(std::move(workers)),
      receive_timeout_(receive_timeout),
      shutdown_timeout_(shutdown_timeout),
      callback_link_(std::make_shared<CallbackLink>(this)),
      report_endpoint_(std::move(report_endpoint)) {
  CHECK_GT(dp_size_, 0u);
  CHECK_GT(local_tp_size_, 0u);
  CHECK_GT(receive_timeout_.count(), 0)
      << "Embedding receive budget must be positive";
  CHECK(!report_endpoint_.empty())
      << "Embedding report endpoint must be set before the coordinator";
  const size_t required_workers =
      static_cast<size_t>(dp_size_) * local_tp_size_;
  CHECK_EQ(workers_.size(), required_workers)
      << "Embedding receive requires exactly one worker per DP x TP rank; got "
      << workers_.size() << " workers for dp_size=" << dp_size_
      << " and local_tp_size=" << local_tp_size_
      << ". Context parallelism is not supported.";
  CHECK(std::all_of(workers_.begin(), workers_.end(), [](const auto& worker) {
    return worker != nullptr;
  }));
}

EmbeddingReceiveCoordinator::~EmbeddingReceiveCoordinator() { shutdown(); }

bool EmbeddingReceiveCoordinator::post(const std::weak_ptr<CallbackLink>& link,
                                       Event event) {
  if (const auto shared = link.lock()) {
    std::lock_guard<std::mutex> lock(shared->mutex_);
    if (auto* coordinator = shared->coordinator_) {
      coordinator->control_.schedule(
          [coordinator, event = std::move(event)]() mutable {
            event(*coordinator);
          });
      return true;
    }
  }
  return false;
}

void EmbeddingReceiveCoordinator::schedule(TimePoint due, Event event) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_receive_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr(callback_link_),
                  event = std::move(event)](folly::Unit /*unused*/) mutable {
        post(link, std::move(event));
      });
}

void EmbeddingReceiveCoordinator::shutdown() {
  std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
  if (stopping_.exchange(true)) {
    return;
  }
  std::promise<void> drained;
  auto future = drained.get_future();
  post(callback_link_,
       [drained = std::move(drained)](auto& coordinator) mutable {
         if (coordinator.receives_.empty()) {
           drained.set_value();
           return;
         }
         coordinator.drained_.emplace(std::move(drained));
         for (const auto& [request_uid, receive] : coordinator.receives_) {
           receive.consumer_state->request_release();
         }
       });
  if (future.wait_for(shutdown_timeout_) != std::future_status::ready) {
    LOG(WARNING) << "Embedding receive coordinator shutdown timed out";
  }

  // Reject new posts and clear state after events already on the queue.
  // This barrier does not wait for any external callback.
  std::promise<void> closed;
  auto closed_future = closed.get_future();
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    callback_link_->coordinator_ = nullptr;
    control_.schedule([this, closed = std::move(closed)]() mutable {
      receives_.clear();
      drained_.reset();
      closed.set_value();
    });
  }
  closed_future.wait();
}

std::shared_ptr<EmbeddingReceiveState> EmbeddingReceiveCoordinator::start(
    std::string request_uid,
    std::string attach_id,
    int32_t dp_rank,
    EmbeddingReceiveRequest request) {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<uint32_t>(dp_rank), dp_size_);
  CHECK(!request_uid.empty()) << "Embedding receive requires a request UID";
  CHECK(!attach_id.empty()) << "Embedding receive requires an attach id";
  CHECK(has_remote_embeddings(request))
      << "Embedding receive requires a source manifest";
  // A present manifest is never empty; assert the invariant at the boundary
  // that iterates it.
  CHECK(!request.sources->empty())
      << "Embedding receive requires at least one source";
  // TODO: Account for context parallelism. Workers of a DP group span
  // cp_size * tp_size ranks, but this layout covers only the TP ranks.
  const uint32_t first_global_rank =
      static_cast<uint32_t>(dp_rank) * local_tp_size_;
  auto on_consumer_done = [link = std::weak_ptr(callback_link_),
                           request_uid]() mutable {
    post(link, [request_uid = std::move(request_uid)](auto& coordinator) {
      if (auto* receive = coordinator.find_receive(request_uid)) {
        coordinator.progress_finish(*receive);
      }
    });
  };
  auto consumer_state =
      std::make_shared<EmbeddingReceiveState>(request.sources->size(),
                                              std::move(request_uid),
                                              std::move(on_consumer_done),
                                              std::move(request.spans));
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    if (stopping_.load()) {
      consumer_state->publish_failure(
          {StatusCode::CANCELLED, "embedding receive stopped"});
      return consumer_state;
    }
    control_.schedule([this,
                       consumer_state,
                       attach_id = std::move(attach_id),
                       first_global_rank,
                       request = std::move(request)]() mutable {
      start_on_control(std::move(request),
                       std::move(attach_id),
                       first_global_rank,
                       std::move(consumer_state));
    });
  }
  return consumer_state;
}

bool EmbeddingReceiveCoordinator::cancel_receive(std::string uid,
                                                 int64_t /*deadline_unix_ms*/) {
  return abort(std::move(uid), std::nullopt);
}

bool EmbeddingReceiveCoordinator::notify_item_timeout(std::string uid,
                                                      uint32_t mm_item_index) {
  // A timeout for an unknown receive is dropped.
  return abort(std::move(uid), mm_item_index);
}

bool EmbeddingReceiveCoordinator::abort(
    std::string uid,
    std::optional<uint32_t> timed_out_item) {
  if (uid.empty() || stopping_.load()) {
    return false;
  }
  return post(
      callback_link_, [uid = std::move(uid), timed_out_item](auto& self) {
        auto* receive = self.find_receive(uid);
        if (!receive) {
          if (!timed_out_item) {
            self.record_early_cancel(std::move(uid));
          }
          return;
        }
        if (receive->phase == Phase::FINISHING ||
            (timed_out_item && receive->phase == Phase::WAITING_TO_FINISH)) {
          return;
        }
        if (!timed_out_item) {
          self.fail(*receive,
                    {StatusCode::CANCELLED, "embedding request cancelled"});
          return;
        }
        const auto pos = receive->item_positions.find(*timed_out_item);
        if (pos == receive->item_positions.end() ||
            receive->items[pos->second].readable_rank_count ==
                self.local_tp_size_) {
          return;
        }
        self.fail(
            *receive,
            {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      });
}

void EmbeddingReceiveCoordinator::record_early_cancel(std::string uid) {
  // A cancel can arrive before the scheduler starts the receive, so the UID is
  // remembered for one receive window. The window comes from Prefill's own
  // budget: nothing outside decides how long a cancel stays meaningful.
  if (!early_cancels_.insert(uid).second) {
    return;
  }
  schedule(std::chrono::steady_clock::now() + receive_timeout_,
           [uid = std::move(uid)](auto& coordinator) {
             coordinator.early_cancels_.erase(uid);
           });
}

void EmbeddingReceiveCoordinator::start_on_control(
    EmbeddingReceiveRequest request,
    std::string attach_id,
    uint32_t first_global_rank,
    std::shared_ptr<EmbeddingReceiveState> consumer_state) {
  const auto& request_uid = consumer_state->request_uid();
  if (stopping_.load() || consumer_state->can_finish()) {
    consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding receive cancelled"});
    return;
  }
  if (early_cancels_.contains(request_uid)) {
    consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding request cancelled"});
    return;
  }
  auto [entry, inserted] = receives_.try_emplace(request_uid);
  if (!inserted) {
    consumer_state->publish_failure(
        {StatusCode::UNAVAILABLE, "embedding receive already active"});
    return;
  }
  auto& receive = entry->second;
  receive.request_uid = request_uid;
  receive.consumer_state = consumer_state;
  receive.attach_id = std::move(attach_id);
  receive.first_global_rank = first_global_rank;
  const auto now = std::chrono::steady_clock::now();
  const int64_t wall_ms = unix_ms_now();
  // Prefill owns the receive deadline. The Service does not supply one, so a
  // peer that computes a shorter expiry cannot kill a receive whose encoder is
  // still healthy.
  const auto lease =
      std::chrono::ceil<std::chrono::milliseconds>(receive_timeout_);
  receive.lease_expires_at = now + lease;
  // The same instant in wall-clock units for the workers: a late Prepare is
  // rejected exactly while the request could still be admitted, so no separate
  // fence window is needed.
  receive.late_prepare_fence_unix_ms = wall_ms + lease.count();
  receive.items.reserve(request.sources->size());
  receive.item_positions.reserve(request.sources->size());
  for (const auto& source : *request.sources) {
    const bool unique_index =
        receive.item_positions
            .emplace(source.mm_item_index, receive.items.size())
            .second;
    CHECK(unique_index) << "Duplicate mm_item_index: " << source.mm_item_index;
    receive.items.emplace_back(ItemProgress{
        .descriptor = {.mm_item_index = source.mm_item_index,
                       .mm_hash = source.mm_hash,
                       .rows = source.rows},
        .source_endpoint = source.endpoint,
        .targets = std::vector<EmbeddingWriteTarget>(local_tp_size_),
        .readable_by_local_rank = std::vector<bool>(local_tp_size_, false)});
  }
  schedule(
      receive.lease_expires_at,
      [request_uid, owner = std::weak_ptr(consumer_state)](auto& coordinator) {
        auto* pending = coordinator.find_receive(request_uid);
        if (!pending || pending->consumer_state != owner.lock() ||
            pending->phase == Phase::WAITING_TO_FINISH ||
            pending->phase == Phase::FINISHING) {
          return;
        }
        coordinator.fail(
            *pending,
            {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      });
  prepare(receive);
}

EmbeddingReceiveCoordinator::PendingReceive*
EmbeddingReceiveCoordinator::find_receive(const std::string& request_uid) {
  const auto found = receives_.find(request_uid);
  return found == receives_.end() ? nullptr : &found->second;
}

EmbeddingReceiveCoordinator::PendingReceive&
EmbeddingReceiveCoordinator::require_receive(const std::string& request_uid) {
  auto* receive = find_receive(request_uid);
  CHECK(receive != nullptr)
      << "Missing embedding receive: request_uid=" << request_uid;
  return *receive;
}

void EmbeddingReceiveCoordinator::prepare(PendingReceive& receive) {
  const auto& request_uid = receive.request_uid;
  const std::weak_ptr link = callback_link_;
  // TODO: Reserve and write only the driver rank of the DP group, then
  // broadcast the received embeddings to the other TP ranks on the device.
  // Each TP rank currently receives its own copy over the network.
  receive.finish_pending_by_local_rank.resize(local_tp_size_, true);
  // Prepare takes the manifest as one contiguous list; each item keeps its own
  // identity, so the projection is built here for this attempt.
  std::vector<EmbeddingReceiveItem> manifest;
  manifest.reserve(receive.items.size());
  for (const auto& item : receive.items) {
    manifest.emplace_back(item.descriptor);
  }
  for (uint32_t local_rank = 0; local_rank < local_tp_size_; ++local_rank) {
    ++receive.pending_rpcs;
    auto worker = workers_[receive.first_global_rank + local_rank];
    worker
        ->prepare_embedding_receive_async(request_uid,
                                          receive.attach_id,
                                          receive.late_prepare_fence_unix_ms,
                                          manifest)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link, request_uid = request_uid, local_rank, worker](
                     folly::Try<EmbeddingReceivePreparation> result) mutable {
          auto preparation =
              result.hasValue()
                  ? std::move(result).value()
                  : EmbeddingReceivePreparation{
                        {StatusCode::UNAVAILABLE,
                         "worker receive response is unavailable"}};
          post(link,
               [request_uid = std::move(request_uid),
                local_rank,
                preparation =
                    std::move(preparation)](auto& coordinator) mutable {
                 coordinator.complete_prepare(
                     coordinator.require_receive(request_uid),
                     local_rank,
                     std::move(preparation));
               });
        });
  }
}

void EmbeddingReceiveCoordinator::complete_prepare(
    PendingReceive& receive,
    uint32_t local_rank,
    EmbeddingReceivePreparation preparation) {
  --receive.pending_rpcs;
  const bool prepared = preparation.status.ok();
  if (!prepared && !preparation.may_hold_allocation) {
    receive.finish_pending_by_local_rank[local_rank] = false;
  }
  // Before Finish, pending Prepare replies tell us which workers may hold
  // memory.
  if (receive.phase == Phase::WAITING_TO_FINISH) {
    progress_finish(receive);
    return;
  }
  if (!prepared) {
    fail(receive, std::move(preparation.status));
    return;
  }
  constexpr char kInvalidResponse[] = "invalid embedding Prepare response";
  if (preparation.targets.size() != receive.items.size()) {
    fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
    return;
  }

  const uint32_t global_rank = receive.first_global_rank + local_rank;
  // Targets stay private to this receive until all Prepare replies succeed.
  for (size_t index = 0; index < receive.items.size(); ++index) {
    auto& item = receive.items[index];
    auto& target = preparation.targets[index];
    if (!is_valid_embedding_receive_target(target, global_rank)) {
      fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
      return;
    }
    item.targets[local_rank] = std::move(target);
  }
  if (receive.pending_rpcs == 0 && !receive.consumer_state->can_finish()) {
    submit_accepts(receive);
  }
  progress_finish(receive);
}

void EmbeddingReceiveCoordinator::submit_accepts(PendingReceive& receive) {
  const auto& request_uid = receive.request_uid;
  receive.phase = Phase::DELIVERING;
  const std::weak_ptr link = callback_link_;
  for (size_t index = 0; index < receive.items.size(); ++index) {
    if (receive.consumer_state->can_finish()) {
      return;
    }
    const auto remaining_budget =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            receive.lease_expires_at - std::chrono::steady_clock::now());
    if (remaining_budget <= std::chrono::milliseconds::zero()) {
      fail(receive,
           {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      return;
    }
    auto& item = receive.items[index];
    const auto& descriptor = item.descriptor;
    item.may_write = true;
    ++receive.pending_rpcs;
    const std::string source_endpoint = std::move(item.source_endpoint);
    EmbeddingDeliveryPlan plan{
        .identity = {request_uid, descriptor.mm_item_index, descriptor.mm_hash},
        .report_endpoint = report_endpoint_,
        .targets = std::move(item.targets),
        .remaining_budget = remaining_budget};
    accept_delivery_async(
        source_endpoint,
        plan,
        [link, request_uid = request_uid, index](
            EmbeddingDeliveryAcceptance acceptance) mutable {
          post(link,
               [request_uid = std::move(request_uid),
                index,
                acceptance = std::move(acceptance)](auto& coordinator) mutable {
                 auto& pending = coordinator.require_receive(request_uid);
                 --pending.pending_rpcs;
                 if (acceptance.code == EmbeddingAcceptCode::ACCEPTED) {
                   coordinator.progress_finish(pending);
                   return;
                 }
                 if (acceptance.code == EmbeddingAcceptCode::REJECTED) {
                   pending.items[index].may_write = false;
                 }
                 coordinator.fail(
                     pending,
                     {StatusCode::UNAVAILABLE, std::move(acceptance.detail)});
               });
        });
  }
}

void EmbeddingReceiveCoordinator::fail(PendingReceive& receive, Status status) {
  receive.phase = Phase::WAITING_TO_FINISH;
  receive.consumer_state->publish_failure(std::move(status));
  progress_finish(receive);
}

void EmbeddingReceiveCoordinator::apply_ack(const EmbeddingTargetAck& ack) {
  if (!ack.write_state) {
    return;
  }
  const auto& request_uid = ack.identity.request_uid;
  const uint32_t mm_item_index = ack.identity.mm_item_index;
  const auto found = receives_.find(request_uid);
  if (found == receives_.end()) {
    return;
  }
  auto& receive = found->second;
  const uint32_t global_rank = ack.rank;
  if (receive.phase != Phase::DELIVERING ||
      global_rank < receive.first_global_rank ||
      global_rank - receive.first_global_rank >= local_tp_size_) {
    return;
  }
  const auto position = receive.item_positions.find(mm_item_index);
  if (position == receive.item_positions.end()) {
    return;
  }
  const uint32_t local_rank = global_rank - receive.first_global_rank;
  auto& item = receive.items[position->second];
  if (!item.may_write || item.descriptor.mm_hash != ack.identity.mm_hash ||
      item.readable_by_local_rank[local_rank]) {
    return;
  }
  if (std::chrono::steady_clock::now() >= receive.lease_expires_at) {
    fail(receive,
         {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
    return;
  }
  if (*ack.write_state != EmbeddingTargetWriteState::SUCCEEDED) {
    fail(receive, {StatusCode::UNAVAILABLE, "worker delivery did not succeed"});
    return;
  }
  item.readable_by_local_rank[local_rank] = true;
  if (++item.readable_rank_count == local_tp_size_ &&
      receive.consumer_state->mark_item_ready(mm_item_index)) {
    receive.phase = Phase::WAITING_TO_FINISH;
  }
}

void EmbeddingReceiveCoordinator::progress_finish(PendingReceive& receive) {
  if (receive.pending_rpcs != 0 || receive.retry_scheduled ||
      !receive.consumer_state->can_finish() || erase_if_finished(receive)) {
    return;
  }
  const auto& request_uid = receive.request_uid;
  if (receive.phase != Phase::FINISHING) {
    receive.not_written_mm_item_indices.reserve(receive.items.size());
    for (size_t index = 0; index < receive.items.size(); ++index) {
      if (!receive.items[index].may_write) {
        receive.not_written_mm_item_indices.emplace_back(
            receive.items[index].descriptor.mm_item_index);
      }
    }
    std::vector<ItemProgress>{}.swap(receive.items);
    decltype(receive.item_positions){}.swap(receive.item_positions);
    receive.phase = Phase::FINISHING;
  }
  const std::weak_ptr link = callback_link_;
  for (uint32_t local_rank = 0; local_rank < local_tp_size_; ++local_rank) {
    if (!receive.finish_pending_by_local_rank[local_rank]) {
      continue;
    }
    ++receive.pending_rpcs;
    auto worker = workers_[receive.first_global_rank + local_rank];
    worker
        ->finish_embedding_receive_async(request_uid,
                                         receive.late_prepare_fence_unix_ms,
                                         receive.not_written_mm_item_indices)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link, request_uid = request_uid, local_rank, worker](
                     folly::Try<bool> result) mutable {
          const bool writes_drained = result.hasValue() && result.value();
          post(link,
               [request_uid = std::move(request_uid),
                local_rank,
                writes_drained](auto& coordinator) {
                 coordinator.complete_finish(
                     request_uid, local_rank, writes_drained);
               });
        });
  }
}

void EmbeddingReceiveCoordinator::complete_finish(
    const std::string& request_uid,
    uint32_t local_rank,
    bool writes_drained) {
  auto& pending = require_receive(request_uid);
  CHECK(pending.phase == Phase::FINISHING);
  if (writes_drained) {
    pending.finish_pending_by_local_rank[local_rank] = false;
  }
  if (--pending.pending_rpcs != 0 || erase_if_finished(pending)) {
    return;
  }
  const auto due = std::chrono::steady_clock::now() + kEmbeddingRetryInterval;
  pending.retry_scheduled = true;
  schedule(due, [request_uid](auto& coordinator) {
    auto& retry = coordinator.require_receive(request_uid);
    retry.retry_scheduled = false;
    coordinator.progress_finish(retry);
  });
}

bool EmbeddingReceiveCoordinator::erase_if_finished(
    const PendingReceive& receive) {
  if (std::ranges::any_of(receive.finish_pending_by_local_rank,
                          [](bool pending) { return pending; })) {
    return false;
  }
  // RPC completions and the Finish retry timer use this record.
  CHECK_EQ(receive.pending_rpcs, 0u);
  CHECK(!receive.retry_scheduled);
  const auto entry = receives_.find(receive.request_uid);
  CHECK(entry != receives_.end());
  receives_.erase(entry);
  if (drained_ && receives_.empty()) {
    drained_->set_value();
    drained_.reset();
  }
  return true;
}

void EmbeddingReceiveCoordinator::report_async(
    std::vector<EmbeddingTargetReport> reports,
    std::function<void(std::vector<EmbeddingTargetAck>)> done) {
  const std::weak_ptr link = callback_link_;
  forward_reports(workers_,
                  std::move(reports),
                  [link, done = std::move(done)](
                      std::vector<EmbeddingTargetAck> acks) mutable {
                    // The control event applies a copy, so done stays on this
                    // thread and completes the RPC without running inside the
                    // receive control loop.
                    if (!acks.empty()) {
                      post(link, [observed = acks](auto& coordinator) {
                        for (const auto& ack : observed) {
                          coordinator.apply_ack(ack);
                        }
                      });
                    }
                    done(std::move(acks));
                  });
}

}  // namespace xllm
