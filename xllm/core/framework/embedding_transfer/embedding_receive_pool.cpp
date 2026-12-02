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

#include "core/framework/embedding_transfer/embedding_receive_pool.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {
namespace {

constexpr std::chrono::milliseconds kConsumerQueryInterval{10};
constexpr size_t kMaxReceiveRecords = 4096;

// Every rejected Prepare returns before allocating, so it holds no memory.
EmbeddingReceivePreparation reject_preparation(StatusCode code,
                                               std::string detail) {
  return {{code, std::move(detail)}, {}, /*may_hold_allocation=*/false};
}

}  // namespace

class EmbeddingReceivePool::State final
    : public std::enable_shared_from_this<State> {
 public:
  explicit State(Options options) : options_(std::move(options)) {}

  bool init(int64_t columns, torch::ScalarType dtype);
  EmbeddingReceivePreparation prepare(const std::string& request_uid,
                                      const std::string& attach_id,
                                      int64_t late_prepare_fence_unix_ms,
                                      std::vector<EmbeddingReceiveItem> items);
  bool finish(const std::string& request_uid,
              int64_t late_prepare_fence_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices);
  std::vector<std::optional<torch::Tensor>> acquire_received_embeddings(
      std::span<const Acquisition> acquisitions);
  std::vector<EmbeddingTargetAck> report_batch(
      std::span<const EmbeddingTargetReport> reports);
  void shutdown(std::chrono::milliseconds timeout);

 private:
  struct ReceiveItem {
    torch::Tensor pending_write_buffer;
    EmbeddingTargetWriteState write_state = EmbeddingTargetWriteState::PENDING;
  };

  struct Request {
    int64_t late_prepare_fence_unix_ms = 0;
    // Internal request id of the scheduled sequence that owns this receive.
    std::string attach_id;
    std::vector<torch::Tensor> consumer_views;
    std::unordered_map<uint32_t, size_t> mm_item_positions;
    // Manifest positions also index consumer_views.
    std::vector<ReceiveItem> items;
    // Ranges not yet returned to the pool. Tensor aliases and pending release
    // events keep them out.
    size_t live_allocations = 0;
  };

  using Requests = std::unordered_map<std::string, Request>;
  using ClosedExpiry = std::pair<int64_t, std::string>;
  // Scheduled-sequence id -> receive request UID.
  using AttachIndex = std::unordered_map<std::string, std::string>;

  void remove_attach_ref(const std::string& request_uid,
                         const Request& request) {
    const auto found = attach_index_.find(request.attach_id);
    if (found != attach_index_.end() && found->second == request_uid) {
      attach_index_.erase(found);
    }
  }

  void record_closed_request(const std::string& request_uid,
                             int64_t late_prepare_fence_unix_ms) {
    const bool inserted = closed_requests_.insert(request_uid).second;
    CHECK(inserted);
    closed_expiries_.emplace(late_prepare_fence_unix_ms, request_uid);
  }

  bool has_capacity() const {
    return requests_.size() + closed_requests_.size() < kMaxReceiveRecords;
  }

  // Visits only expired fences and receives whose last range was returned.
  void reap() {
    // A backwards clock adjustment must not reopen an expired Prepare.
    latest_unix_ms_ = std::max(latest_unix_ms_, unix_ms_now());
    while (!closed_expiries_.empty() &&
           closed_expiries_.top().first <= latest_unix_ms_) {
      // Each closed request has exactly one heap entry.
      const size_t erased =
          closed_requests_.erase(closed_expiries_.top().second);
      CHECK_EQ(erased, 1u);
      closed_expiries_.pop();
    }
    for (const auto& request_uid : reap_candidates_) {
      const auto entry = requests_.find(request_uid);
      CHECK(entry != requests_.end());
      const auto& request = entry->second;
      // Consumer views alias the allocations, so none can remain open.
      CHECK(request.consumer_views.empty() && request.live_allocations == 0);
      if (latest_unix_ms_ < request.late_prepare_fence_unix_ms) {
        record_closed_request(entry->first, request.late_prepare_fence_unix_ms);
      }
      remove_attach_ref(entry->first, request);
      requests_.erase(entry);
    }
    reap_candidates_.clear();
  }

  bool writes_drained(const Request& request) const {
    return std::none_of(
        request.items.begin(), request.items.end(), [](const auto& item) {
          return item.pending_write_buffer.defined();
        });
  }

  // Declare before the lock so the final alias can record its event and
  // reenter this state after the lock is released.
  class RetiredAliases final {
   public:
    explicit RetiredAliases(State& state) : state_(state) {}
    RetiredAliases(const RetiredAliases&) = delete;
    RetiredAliases& operator=(const RetiredAliases&) = delete;

    ~RetiredAliases() {
      if (aliases_.empty()) {
        return;
      }
      aliases_.clear();
      std::lock_guard<std::mutex> lock(state_.mutex_);
      --state_.pending_alias_releases_;
    }

    void reserve_additional(size_t count) {
      aliases_.reserve(aliases_.size() + count);
    }

    void take(torch::Tensor& alias) {
      aliases_.emplace_back(std::move(alias));
      if (aliases_.size() == 1) {
        ++state_.pending_alias_releases_;
      }
    }

    // Leaves aliases empty and releases its capacity.
    void take_all(std::vector<torch::Tensor>& aliases) {
      reserve_additional(aliases.size());
      for (auto& alias : aliases) {
        take(alias);
      }
      std::vector<torch::Tensor>{}.swap(aliases);
    }

   private:
    State& state_;
    std::vector<torch::Tensor> aliases_;
  };

  void record_write_result(const std::string& request_uid,
                           uint32_t mm_item_index,
                           ReceiveItem& item,
                           EmbeddingTargetWriteState write_state,
                           RetiredAliases& retired) {
    // The first terminal write state wins, including NOT_WRITTEN.
    if (item.write_state != EmbeddingTargetWriteState::PENDING) {
      return;
    }
    CHECK(write_state != EmbeddingTargetWriteState::PENDING);
    retired.take(item.pending_write_buffer);
    item.write_state = write_state;
    if (write_state != EmbeddingTargetWriteState::SUCCEEDED) {
      LOG(WARNING) << "Embedding target failed: request_uid=" << request_uid
                   << ", mm_item_index=" << mm_item_index << ", detail="
                   << (write_state == EmbeddingTargetWriteState::NOT_WRITTEN
                           ? "write was not submitted"
                           : "write failed");
    }
  }

  void record_unwritten_items(const std::string& request_uid,
                              Request& request,
                              std::span<const uint32_t> mm_item_indices,
                              RetiredAliases& retired) {
    retired.reserve_additional(
        std::min(mm_item_indices.size(), request.items.size()));
    for (uint32_t mm_item_index : mm_item_indices) {
      const auto position = request.mm_item_positions.find(mm_item_index);
      if (position != request.mm_item_positions.end()) {
        record_write_result(request_uid,
                            mm_item_index,
                            request.items[position->second],
                            EmbeddingTargetWriteState::NOT_WRITTEN,
                            retired);
      }
    }
  }

  struct PendingConsumer {
    int64_t offset;
    int64_t length;
    std::function<StreamEventQueryStatus()> query;
    std::string request_uid;
  };

  // Called with mutex_ held. Event queries must not block or reenter the pool.
  void progress() {
    std::erase_if(pending_consumers_, [this](const PendingConsumer& consumer) {
      const StreamEventQueryStatus status = consumer.query();
      CHECK(status != StreamEventQueryStatus::ERROR)
          << "Receive consumer event completion is unknown";
      if (status != StreamEventQueryStatus::COMPLETE) {
        return false;
      }
      return_range(
          *pool_, consumer.offset, consumer.length, consumer.request_uid);
      return true;
    });
    reap();
  }

  // Destroy drained requests after dropping the lock.
  bool try_stop(Requests& stopped) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress();
    const bool drained =
        pending_alias_releases_ == 0 && pending_consumers_.empty() &&
        std::all_of(
            requests_.begin(), requests_.end(), [this](const auto& entry) {
              return writes_drained(entry.second);
            });
    if (!drained) {
      return false;
    }
    stopping_ = true;
    stopped.swap(requests_);
    attach_index_.clear();
    closed_requests_.clear();
    closed_expiries_ = {};
    reap_candidates_.clear();
    return true;
  }

  void release_after_consumer(RegisteredSlabPool& pool,
                              int64_t offset,
                              int64_t length,
                              std::string request_uid) {
    // Record on the deleter's current stream outside mutex_.
    std::function<StreamEventQueryStatus()> query =
        options_.record_release_event();
    if (query) {
      const StreamEventQueryStatus status = query();
      CHECK(status != StreamEventQueryStatus::ERROR)
          << "Receive consumer event completion is unknown";
      if (status == StreamEventQueryStatus::COMPLETE) {
        query = nullptr;
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (query) {
      // The worker retires every step before shutting down its receive pool,
      // so no alias with unfinished consumers can reach a stopped receiver.
      if (stopping_) {
        LOG(FATAL) << "Embedding receive alias outlived its receiver";
      }
      pending_consumers_.emplace_back(PendingConsumer{
          offset, length, std::move(query), std::move(request_uid)});
      return;
    }
    return_range(pool, offset, length, request_uid);
  }

  // Called with mutex_ held. A receive whose last range returns becomes
  // reapable.
  void return_range(RegisteredSlabPool& pool,
                    int64_t offset,
                    int64_t length,
                    const std::string& request_uid) {
    pool.release(offset, length);
    const auto found = requests_.find(request_uid);
    if (found == requests_.end()) {
      // Shutdown drops the records; late aliases still return their ranges.
      CHECK(stopping_) << "Embedding receive range has no owner: request_uid="
                       << request_uid;
      return;
    }
    auto& request = found->second;
    CHECK_GT(request.live_allocations, 0u);
    if (--request.live_allocations == 0) {
      reap_candidates_.emplace_back(request_uid);
    }
  }

  // Guards receive state. Backend registration during init and event queries
  // run under this lock. Drop tensor aliases after unlocking.
  std::mutex mutex_;
  std::once_flag shutdown_once_;
  size_t pending_alias_releases_ = 0;
  std::vector<PendingConsumer> pending_consumers_;
  std::shared_ptr<RegisteredSlabPool> pool_;
  Requests requests_;
  AttachIndex attach_index_;
  // Receives whose last range has returned, reaped on the next progress().
  std::vector<std::string> reap_candidates_;
  std::unordered_set<std::string> closed_requests_;
  // Min-heap of closed request deadlines.
  std::priority_queue<ClosedExpiry,
                      std::vector<ClosedExpiry>,
                      std::greater<ClosedExpiry>>
      closed_expiries_;
  int64_t latest_unix_ms_ = 0;
  // Fixed by the local model; every prepared row uses this shape and dtype.
  int64_t columns_ = 0;
  torch::ScalarType dtype_ = torch::ScalarType::Undefined;
  const Options options_;
  std::string endpoint_;
  bool stopping_ = false;
  bool accepting_ = true;
};

bool EmbeddingReceivePool::State::init(int64_t columns,
                                       torch::ScalarType dtype) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return false;
  }
  if (pool_) {
    return true;
  }
  if (columns <= 0 || dtype == torch::ScalarType::Undefined) {
    LOG(ERROR) << "Embedding receive pool requires a known row layout";
    return false;
  }
  columns_ = columns;
  dtype_ = dtype;

  CHECK_GT(options_.slab.capacity_bytes, 0)
      << "Embedding receive pool requires positive capacity";
  if (!options_.open_memory) {
    LOG(ERROR) << "Embedding receive pool requires a memory backend";
    return false;
  }
  if (!options_.record_release_event) {
    LOG(ERROR) << "Embedding receive pool requires a release event recorder";
    return false;
  }
  auto pool_options = options_.slab;
  std::string endpoint;
  if (!options_.open_memory(pool_options, endpoint)) {
    LOG(ERROR) << "Embedding receive memory backend failed";
    return false;
  }
  auto pool = std::make_shared<RegisteredSlabPool>(std::move(pool_options));
  endpoint_ = std::move(endpoint);
  pool_ = std::move(pool);
  return true;
}

EmbeddingReceivePreparation EmbeddingReceivePool::State::prepare(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    std::vector<EmbeddingReceiveItem> items) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive pool is stopping");
  }
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  if (request_uid.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "missing receive request UID");
  }
  if (attach_id.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "missing receive attach id");
  }
  if (items.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "embedding receive requires at least one item");
  }
  if (late_prepare_fence_unix_ms <= latest_unix_ms_) {
    return reject_preparation(StatusCode::DEADLINE_EXCEEDED,
                              "receive Prepare deadline has expired");
  }
  // Finish can arrive before Prepare. Reject late Prepare calls for that UID.
  if (closed_requests_.contains(request_uid)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive request already finished");
  }
  if (requests_.contains(request_uid)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive request already prepared");
  }
  if (attach_index_.contains(attach_id)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive attach id already prepared");
  }
  if (!has_capacity()) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "receive records await completion acknowledgement");
  }
  std::vector<int64_t> lengths;
  lengths.reserve(items.size());
  Request request;
  request.attach_id = attach_id;
  request.mm_item_positions.reserve(items.size());
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    if (!request.mm_item_positions.emplace(item.mm_item_index, index).second) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "preparation requires a unique index per item");
    }
    const auto nbytes = embedding_nbytes({item.rows, columns_}, dtype_);
    if (!nbytes) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "invalid embedding row count");
    }
    lengths.emplace_back(*nbytes);
  }
  const torch::DeviceGuard guard(options_.slab.device);
  const auto allocations = pool_->allocate(lengths);
  if (!allocations) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "fixed receive pool has no complete exclusive range plan");
  }
  request.late_prepare_fence_unix_ms = late_prepare_fence_unix_ms;
  request.live_allocations = items.size();
  request.items.reserve(items.size());
  request.consumer_views.reserve(items.size());
  std::vector<EmbeddingWriteTarget> targets;
  targets.reserve(items.size());
  std::vector<RegisteredSlabPool::ReleaseRange> releases;
  releases.reserve(items.size());
  const auto state = shared_from_this();
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& descriptor = items[index];
    request.items.emplace_back();
    auto& item = request.items.back();
    const auto& allocation = (*allocations)[index];
    targets.emplace_back(
        EmbeddingWriteTarget{options_.rank,
                             allocation->address(),
                             static_cast<uint64_t>(allocation->length()),
                             endpoint_});
    releases.emplace_back([state, pool = pool_, request_uid](
                              int64_t offset, int64_t length) mutable {
      state->release_after_consumer(
          *pool, offset, length, std::move(request_uid));
    });
    auto view = allocation->tensor(
        {descriptor.rows, columns_},
        torch::TensorOptions().dtype(dtype_).device(options_.slab.device));
    item.pending_write_buffer = view;
    request.consumer_views.emplace_back(std::move(view));
  }
  const bool inserted =
      requests_.emplace(request_uid, std::move(request)).second;
  CHECK(inserted);
  const bool attach_inserted =
      attach_index_.emplace(attach_id, request_uid).second;
  CHECK(attach_inserted);
  // Install after publishing the receive request. Until then, allocations
  // roll back directly to the pool without recording a consumer event.
  for (size_t index = 0; index < allocations->size(); ++index) {
    (*allocations)[index]->defer_release(std::move(releases[index]));
  }

  return {{}, std::move(targets)};
}

bool EmbeddingReceivePool::State::finish(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  if (request_uid.empty() || late_prepare_fence_unix_ms <= 0) {
    return false;
  }
  RetiredAliases retired(*this);
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_) {
    return false;
  }
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  const auto existing = requests_.find(request_uid);
  if (existing == requests_.end()) {
    if (!accepting_) {
      return false;
    }
    if (closed_requests_.contains(request_uid)) {
      return true;
    }
    if (latest_unix_ms_ < late_prepare_fence_unix_ms) {
      if (!has_capacity()) {
        return false;
      }
      record_closed_request(request_uid, late_prepare_fence_unix_ms);
    }
    return true;
  }
  auto& request = existing->second;
  record_unwritten_items(
      request_uid, request, not_written_mm_item_indices, retired);
  retired.take_all(request.consumer_views);
  return writes_drained(request);
}

std::vector<std::optional<torch::Tensor>>
EmbeddingReceivePool::State::acquire_received_embeddings(
    std::span<const Acquisition> acquisitions) {
  std::vector<std::optional<torch::Tensor>> tensors;
  tensors.reserve(acquisitions.size());

  std::lock_guard<std::mutex> lock(mutex_);
  CHECK(!stopping_) << "Receive pool is stopped";
  for (const auto& acquisition : acquisitions) {
    const auto attach = attach_index_.find(acquisition.attach_id);
    if (attach == attach_index_.end()) {
      // No prepared receive for this request (e.g. locally processed media).
      tensors.emplace_back(std::nullopt);
      continue;
    }
    const auto request = requests_.find(attach->second);
    CHECK(request != requests_.end() && !request->second.consumer_views.empty())
        << "Unknown or retired receive: request_uid=" << attach->second;
    const auto position =
        request->second.mm_item_positions.find(acquisition.mm_item_index);
    CHECK(position != request->second.mm_item_positions.end())
        << "Embedding item is not part of the receive: request_uid="
        << attach->second << ", mm_item_index=" << acquisition.mm_item_index;
    // The scheduler keeps the receive open until every item it reads is
    // readable.
    CHECK(request->second.items[position->second].write_state ==
          EmbeddingTargetWriteState::SUCCEEDED)
        << "Embedding is not readable: request_uid=" << attach->second
        << ", mm_item_index=" << acquisition.mm_item_index;
    tensors.emplace_back(request->second.consumer_views[position->second]);
  }
  return tensors;
}

std::vector<EmbeddingTargetAck> EmbeddingReceivePool::State::report_batch(
    std::span<const EmbeddingTargetReport> reports) {
  std::vector<EmbeddingTargetAck> acks;
  acks.reserve(reports.size());
  RetiredAliases retired(*this);
  std::lock_guard<std::mutex> lock(mutex_);
  // A stopping pool acknowledges every report so writers stop waiting.
  const bool accept_all = stopping_;
  if (!accept_all) {
    // Reaping once per batch is equivalent: record_write_result does not reap
    // and the lock keeps other reporters out.
    progress();
    CHECK(pool_) << "Embedding receive pool is not initialized";
  }
  for (size_t index = 0; index < reports.size(); ++index) {
    const auto& report = reports[index];
    const auto& request_uid = report.identity.request_uid;
    const uint32_t mm_item_index = report.identity.mm_item_index;
    if (!accept_all && report.rank != options_.rank) {
      LOG(ERROR) << "Embedding report reached the wrong rank: request_uid="
                 << request_uid << ", target_rank=" << report.rank
                 << ", local_rank=" << options_.rank;
      continue;
    }
    std::optional<EmbeddingTargetWriteState> write_state;
    if (!accept_all) {
      const auto found = requests_.find(request_uid);
      if (found == requests_.end()) {
        acks.push_back({.identity = report.identity, .rank = report.rank});
        continue;
      }
      auto& request = found->second;
      const auto position = request.mm_item_positions.find(mm_item_index);
      if (position == request.mm_item_positions.end()) {
        LOG(ERROR) << "Embedding report allocation mismatch: request_uid="
                   << request_uid << ", mm_item_index=" << mm_item_index;
        acks.push_back({.identity = report.identity, .rank = report.rank});
        continue;
      }
      auto& item = request.items[position->second];
      record_write_result(
          request_uid, mm_item_index, item, report.write_state, retired);
      write_state = item.write_state;
    }
    acks.push_back({.identity = report.identity,
                    .rank = report.rank,
                    .write_state = write_state});
  }
  return acks;
}

void EmbeddingReceivePool::State::shutdown(std::chrono::milliseconds timeout) {
  std::call_once(shutdown_once_, [&] {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    {
      RetiredAliases retired(*this);
      std::lock_guard<std::mutex> lock(mutex_);
      accepting_ = false;
      for (auto& [request_uid, request] : requests_) {
        retired.take_all(request.consumer_views);
      }
    }
    // Poll unlocked between attempts so terminal reports and events can drain.
    Requests stopped;
    while (!try_stop(stopped)) {
      CHECK(std::chrono::steady_clock::now() < deadline)
          << "Embedding receive shutdown timed out with active memory access";
      std::this_thread::sleep_for(kConsumerQueryInterval);
    }
    pool_.reset();
  });
}

EmbeddingReceivePool::EmbeddingReceivePool(Options options)
    : state_(std::make_shared<State>(std::move(options))) {}

EmbeddingReceivePool::~EmbeddingReceivePool() {
  shutdown(std::chrono::milliseconds::zero());
}

bool EmbeddingReceivePool::init(int64_t columns, torch::ScalarType dtype) {
  return state_->init(columns, dtype);
}

EmbeddingReceivePreparation EmbeddingReceivePool::prepare(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    std::vector<EmbeddingReceiveItem> items) {
  return state_->prepare(
      request_uid, attach_id, late_prepare_fence_unix_ms, std::move(items));
}

bool EmbeddingReceivePool::finish(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  return state_->finish(
      request_uid, late_prepare_fence_unix_ms, not_written_mm_item_indices);
}

std::vector<std::optional<torch::Tensor>>
EmbeddingReceivePool::acquire_received_embeddings(
    std::span<const Acquisition> acquisitions) {
  return state_->acquire_received_embeddings(acquisitions);
}

std::vector<EmbeddingTargetAck> EmbeddingReceivePool::report_batch(
    std::span<const EmbeddingTargetReport> reports) {
  return state_->report_batch(reports);
}

void EmbeddingReceivePool::shutdown(std::chrono::milliseconds timeout) {
  state_->shutdown(timeout);
}

}  // namespace xllm
