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

#include <absl/time/clock.h>
#include <absl/time/time.h>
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

  bool init();
  EmbeddingReceivePreparation prepare(
      std::vector<EmbeddingItemDescriptor> items,
      const std::string& request_uid,
      int64_t prepare_deadline_unix_ms);
  bool finish(const std::string& request_uid,
              int64_t prepare_deadline_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices);
  std::vector<torch::Tensor> acquire_received_embeddings(
      std::span<const Acquisition> acquisitions);
  ReportResult report(const EmbeddingTargetReport& report);
  void shutdown(std::chrono::milliseconds timeout);

 private:
  struct ReceiveItem {
    torch::Tensor pending_write_buffer;
    EmbeddingTargetWriteState write_state = EmbeddingTargetWriteState::PENDING;
  };

  struct Request {
    int64_t prepare_deadline_unix_ms = 0;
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

  void record_closed_request(const std::string& request_uid,
                             int64_t prepare_deadline_unix_ms) {
    const bool inserted = closed_requests_.insert(request_uid).second;
    CHECK(inserted);
    closed_expiries_.emplace(prepare_deadline_unix_ms, request_uid);
  }

  bool has_capacity() const {
    return requests_.size() + closed_requests_.size() < kMaxReceiveRecords;
  }

  // Visits only expired fences and receives whose last range was returned.
  void reap() {
    // A backwards clock adjustment must not reopen an expired Prepare.
    latest_unix_ms_ =
        std::max(latest_unix_ms_, absl::ToUnixMillis(absl::Now()));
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
      if (latest_unix_ms_ < request.prepare_deadline_unix_ms) {
        record_closed_request(entry->first, request.prepare_deadline_unix_ms);
      }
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
    std::function<StreamEventQueryStatus()> query;
    if (options_.record_release_event) {
      query = options_.record_release_event();
    }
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
  // Receives whose last range has returned, reaped on the next progress().
  std::vector<std::string> reap_candidates_;
  std::unordered_set<std::string> closed_requests_;
  // Min-heap of closed request deadlines.
  std::priority_queue<ClosedExpiry,
                      std::vector<ClosedExpiry>,
                      std::greater<ClosedExpiry>>
      closed_expiries_;
  int64_t latest_unix_ms_ = 0;
  const Options options_;
  std::string endpoint_;
  bool stopping_ = false;
  bool accepting_ = true;
};

bool EmbeddingReceivePool::State::init() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return false;
  }
  if (pool_) {
    return true;
  }

  CHECK_GT(options_.slab.capacity_bytes, 0)
      << "Embedding receive pool requires positive capacity";
  CHECK(options_.open_memory)
      << "Embedding receive pool requires a memory backend";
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
    std::vector<EmbeddingItemDescriptor> items,
    const std::string& request_uid,
    int64_t prepare_deadline_unix_ms) {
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
  if (items.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "embedding receive requires at least one item");
  }
  if (prepare_deadline_unix_ms <= latest_unix_ms_) {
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
  if (!has_capacity()) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "receive records await completion acknowledgement");
  }
  std::vector<int64_t> lengths;
  lengths.reserve(items.size());
  Request request;
  request.mm_item_positions.reserve(items.size());
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    if (!request.mm_item_positions.emplace(item.mm_item_index, index).second) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "preparation requires a unique index per item");
    }
    const auto nbytes = item.tensor.nbytes();
    if (!nbytes) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "invalid embedding tensor shape or dtype");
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
  request.prepare_deadline_unix_ms = prepare_deadline_unix_ms;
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
    auto view = allocation->tensor(descriptor.tensor.shape,
                                   torch::TensorOptions()
                                       .dtype(descriptor.tensor.dtype)
                                       .device(options_.slab.device));
    item.pending_write_buffer = view;
    request.consumer_views.emplace_back(std::move(view));
  }
  const bool inserted =
      requests_.emplace(request_uid, std::move(request)).second;
  CHECK(inserted);
  // Install after publishing the receive request. Until then, allocations
  // roll back directly to the pool without recording a consumer event.
  for (size_t index = 0; index < allocations->size(); ++index) {
    (*allocations)[index]->defer_release(std::move(releases[index]));
  }

  return {{}, std::move(targets)};
}

bool EmbeddingReceivePool::State::finish(
    const std::string& request_uid,
    int64_t prepare_deadline_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  if (request_uid.empty() || prepare_deadline_unix_ms <= 0) {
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
    if (latest_unix_ms_ < prepare_deadline_unix_ms) {
      if (!has_capacity()) {
        return false;
      }
      record_closed_request(request_uid, prepare_deadline_unix_ms);
    }
    return true;
  }
  auto& request = existing->second;
  record_unwritten_items(
      request_uid, request, not_written_mm_item_indices, retired);
  retired.take_all(request.consumer_views);
  return writes_drained(request);
}

std::vector<torch::Tensor>
EmbeddingReceivePool::State::acquire_received_embeddings(
    std::span<const Acquisition> acquisitions) {
  size_t item_count = 0;
  for (const auto& acquisition : acquisitions) {
    item_count += acquisition.mm_item_indices.size();
  }
  std::vector<torch::Tensor> tensors;
  tensors.reserve(item_count);

  std::lock_guard<std::mutex> lock(mutex_);
  CHECK(!stopping_) << "Receive pool is stopped";
  for (const auto& [request_uid, mm_item_indices] : acquisitions) {
    const auto found = requests_.find(request_uid);
    CHECK(found != requests_.end() && !found->second.consumer_views.empty())
        << "Unknown or retired receive: request_uid=" << request_uid;

    // Failure of a later multimodal item does not invalidate an earlier one.
    const auto& request = found->second;
    for (uint32_t mm_item_index : mm_item_indices) {
      const auto position = request.mm_item_positions.find(mm_item_index);
      CHECK(position != request.mm_item_positions.end() &&
            request.items[position->second].write_state ==
                EmbeddingTargetWriteState::SUCCEEDED)
          << "Embedding is not readable: request_uid=" << request_uid
          << ", mm_item_index=" << mm_item_index;
      tensors.emplace_back(request.consumer_views[position->second]);
    }
  }
  return tensors;
}

EmbeddingReceivePool::ReportResult EmbeddingReceivePool::State::report(
    const EmbeddingTargetReport& report) {
  const auto& [request_uid, mm_item_index] = report.identity;
  if (report.rank != options_.rank) {
    LOG(ERROR) << "Embedding report reached the wrong rank: request_uid="
               << request_uid << ", target_rank=" << report.rank
               << ", local_rank=" << options_.rank;
    return {};
  }
  RetiredAliases retired(*this);
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_) {
    return {.should_ack = true};
  }
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  const auto found = requests_.find(request_uid);
  if (found == requests_.end()) {
    return {.should_ack = true};
  }
  auto& request = found->second;
  const auto position = request.mm_item_positions.find(mm_item_index);
  if (position == request.mm_item_positions.end()) {
    LOG(ERROR) << "Embedding report allocation mismatch: request_uid="
               << request_uid << ", mm_item_index=" << mm_item_index;
    return {.should_ack = true};
  }
  auto& item = request.items[position->second];
  record_write_result(
      request_uid, mm_item_index, item, report.write_state, retired);
  return {.should_ack = true, .write_state = item.write_state};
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

bool EmbeddingReceivePool::init() { return state_->init(); }

EmbeddingReceivePreparation EmbeddingReceivePool::prepare(
    std::vector<EmbeddingItemDescriptor> items,
    const std::string& request_uid,
    int64_t prepare_deadline_unix_ms) {
  return state_->prepare(
      std::move(items), request_uid, prepare_deadline_unix_ms);
}

bool EmbeddingReceivePool::finish(
    const std::string& request_uid,
    int64_t prepare_deadline_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  return state_->finish(
      request_uid, prepare_deadline_unix_ms, not_written_mm_item_indices);
}

std::vector<torch::Tensor> EmbeddingReceivePool::acquire_received_embeddings(
    std::span<const Acquisition> acquisitions) {
  return state_->acquire_received_embeddings(acquisitions);
}

EmbeddingReceivePool::ReportResult EmbeddingReceivePool::report(
    const EmbeddingTargetReport& report) {
  return state_->report(report);
}

void EmbeddingReceivePool::shutdown(std::chrono::milliseconds timeout) {
  state_->shutdown(timeout);
}

}  // namespace xllm
