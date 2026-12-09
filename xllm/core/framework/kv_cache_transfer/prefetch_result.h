/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "framework/model/model_input_params.h"
#include "util/timer.h"

namespace xllm {

enum class PrefetchControl : uint8_t {
  CONTINUE = 0,
  STOP = 1,
};

class StoragePrefetchRequest final {
 public:
  // Identifies the owning request in worker-side prefetch logs.
  std::string request_id;
  std::vector<BlockTransferInfo> blocks;
  // Optional Master-side dynamic upper bound (in blocks) updated asynchronously
  // by parallel auxiliary (LINEAR/SWA) Store probing. PrefetchResult stops
  // scheduling any batch starting at or beyond this bound. Not serialized.
  std::shared_ptr<std::atomic<size_t>> max_useful_blocks;

  bool valid() const {
    return !blocks.empty() &&
           std::all_of(
               blocks.begin(), blocks.end(), [](const BlockTransferInfo& info) {
                 return info.transfer_type == TransferType::G2H;
               });
  }

  size_t block_count() const { return blocks.size(); }

  size_t batch_count(size_t batch_size) const {
    CHECK_GT(batch_size, 0u);
    return (blocks.size() + batch_size - 1) / batch_size;
  }

  size_t batch_block_begin(size_t batch_index, size_t batch_size) const {
    CHECK_LT(batch_index, batch_count(batch_size));
    return batch_index * batch_size;
  }

  // Number of real blocks in the batch. The worker still returns batch_size
  // bytes on the wire and pads the remainder with zeroes.
  size_t batch_block_count(size_t batch_index, size_t batch_size) const {
    const size_t begin = batch_block_begin(batch_index, batch_size);
    return std::min(batch_size, blocks.size() - begin);
  }
};

enum class PrefetchStopReason : uint8_t {
  COMPLETE = 0,
  // A block missed in at least one worker.
  MISS = 1,
  TIMEOUT = 2,
  // The owning request finished or was cancelled.
  CANCELLED = 3,
  WORKER_FAILED = 4,
  // Stopped early because parallel auxiliary probing capped max_useful_blocks.
  CAPPED = 5,
};

inline const char* prefetch_stop_reason_name(PrefetchStopReason reason) {
  switch (reason) {
    case PrefetchStopReason::COMPLETE:
      return "complete";
    case PrefetchStopReason::MISS:
      return "miss";
    case PrefetchStopReason::TIMEOUT:
      return "timeout";
    case PrefetchStopReason::CANCELLED:
      return "cancelled";
    case PrefetchStopReason::WORKER_FAILED:
      return "worker_failed";
    case PrefetchStopReason::CAPPED:
      return "capped";
  }
  return "unknown";
}

struct PrefetchSummary final {
  // Per-block hit mask (0 or 1): 1 only when every worker completed the block.
  // A failed worker leaves its unconfirmed blocks as 0.
  std::vector<uint8_t> hits;
  bool unconfirmed_writes = false;

  // Measurement fields, valid even when a worker failed.
  PrefetchStopReason stop_reason = PrefetchStopReason::COMPLETE;
  double latency_ms = 0.0;
};

class PrefetchResult final {
 public:
  using StopPredicate = std::function<bool()>;
  using DoneCallback = std::function<void(PrefetchSummary)>;

  PrefetchResult(size_t worker_count,
                 const StoragePrefetchRequest& request,
                 size_t batch_size,
                 int64_t timeout_ms,
                 StopPredicate stop_requested,
                 DoneCallback done)
      : workers_(worker_count),
        remaining_workers_(worker_count),
        request_(request),
        batch_size_(batch_size),
        timeout_ms_(timeout_ms),
        stop_requested_(std::move(stop_requested)),
        done_(std::move(done)) {
    CHECK_GT(worker_count, 0u);
    CHECK_GT(batch_size_, 0u);
    CHECK(request_.valid());
    CHECK(timeout_ms_ == -1 || timeout_ms_ > 0);
    CHECK(stop_requested_ != nullptr);
    CHECK(done_ != nullptr);
    for (WorkerProgress& worker : workers_) {
      worker.hits.assign(request_.block_count(), 0);
    }
  }

  size_t worker_count() const { return workers_.size(); }
  size_t batch_wire_size() const { return batch_size_; }
  size_t batch_count() const { return request_.batch_count(batch_size_); }
  void mark_worker_failed() {
    std::lock_guard<std::mutex> lock(mutex_);
    failed_ = true;
    continue_prefetch_ = false;
  }

  size_t batch_block_count(size_t worker_index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    CHECK_LT(worker_index, workers_.size());
    return request_.batch_block_count(workers_[worker_index].batch_index,
                                      batch_size_);
  }

  // The wire response always has batch_size bytes, including zero padding for
  // a short final batch. Only the first real block_count bytes are committed to
  // the aggregate summary.
  std::optional<PrefetchControl> record_batch_result(
      size_t worker_index,
      const std::vector<uint8_t>& block_hits) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_index >= workers_.size()) {
      continue_prefetch_ = false;
      return std::nullopt;
    }
    WorkerProgress& worker = workers_[worker_index];
    if (worker.state != WorkerState::WAITING_RESULT ||
        worker.batch_index >= batch_count() ||
        block_hits.size() != batch_size_) {
      continue_prefetch_ = false;
      return std::nullopt;
    }
    const size_t begin =
        request_.batch_block_begin(worker.batch_index, batch_size_);
    const size_t count =
        request_.batch_block_count(worker.batch_index, batch_size_);
    std::copy(block_hits.begin(),
              block_hits.begin() + static_cast<std::ptrdiff_t>(count),
              worker.hits.begin() + static_cast<std::ptrdiff_t>(begin));

    bool batch_complete = true;
    for (size_t index = 0; index < count; ++index) {
      batch_complete = batch_complete && block_hits[index] != 0;
    }
    const bool has_more_batches = worker.batch_index + 1 < batch_count();
    const size_t next_block_begin =
        has_more_batches
            ? request_.batch_block_begin(worker.batch_index + 1, batch_size_)
            : request_.block_count();
    const size_t block_limit =
        request_.max_useful_blocks != nullptr
            ? request_.max_useful_blocks->load(std::memory_order_acquire)
            : request_.block_count();
    const bool capped_by_limit =
        has_more_batches && next_block_begin >= block_limit;
    const bool has_next_batch = has_more_batches && !capped_by_limit;
    if (should_continue_prefetch(
            batch_complete, has_next_batch, capped_by_limit)) {
      ++worker.batch_index;
      return PrefetchControl::CONTINUE;
    }
    worker.state = WorkerState::WAITING_CLOSE;
    return PrefetchControl::STOP;
  }

  std::optional<PrefetchControl> record_batch_result(
      size_t worker_index,
      uint8_t prefix_hit_blocks) {
    const size_t count = batch_block_count(worker_index);
    std::vector<uint8_t> block_hits(batch_size_, 0);
    std::fill(block_hits.begin(),
              block_hits.begin() + std::min<size_t>(prefix_hit_blocks, count),
              1);
    return record_batch_result(worker_index, block_hits);
  }

  void mark_worker_ended(size_t worker_index,
                         bool worker_ok = true,
                         bool may_have_started = true) {
    DoneCallback done;
    PrefetchSummary summary;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      CHECK_LT(worker_index, workers_.size());
      WorkerProgress& worker = workers_[worker_index];
      if (worker.state == WorkerState::ENDED) {
        return;
      }
      const bool stopped = worker.state == WorkerState::WAITING_CLOSE;
      if (!stopped && may_have_started) {
        worker.unconfirmed_batch = worker.batch_index;
      }
      if (!stopped || !worker_ok) {
        failed_ = true;
        continue_prefetch_ = false;
      }
      worker.state = WorkerState::ENDED;
      CHECK_GT(remaining_workers_, 0u);
      --remaining_workers_;
      if (remaining_workers_ == 0) {
        const size_t block_count = request_.block_count();
        summary.hits.assign(block_count, 1);
        for (const WorkerProgress& progress : workers_) {
          for (size_t index = 0; index < block_count; ++index) {
            summary.hits[index] &= progress.hits[index] != 0;
          }
          if (progress.unconfirmed_batch.has_value()) {
            summary.unconfirmed_writes = true;
          }
        }
        fill_measurement(&summary);
        done = std::move(done_);
      }
    }
    if (done != nullptr) {
      done(std::move(summary));
    }
  }

 private:
  enum class WorkerState : uint8_t {
    WAITING_RESULT = 0,
    WAITING_CLOSE = 1,
    ENDED = 2,
  };

  struct WorkerProgress {
    size_t batch_index = 0;
    WorkerState state = WorkerState::WAITING_RESULT;
    std::optional<size_t> unconfirmed_batch;
    std::vector<uint8_t> hits;
  };

  bool should_continue_prefetch(bool batch_complete,
                                bool has_next_batch,
                                bool capped_by_limit = false) {
    const bool timed_out =
        timeout_ms_ > 0 && timer_.elapsed_milliseconds() >= timeout_ms_;
    const bool stop_requested = stop_requested_();
    if (!batch_complete || timed_out || stop_requested) {
      continue_prefetch_ = false;
    }
    // Only a stop that leaves blocks unfetched is recorded; the first recorded
    // reason wins across workers.
    if (stop_reason_ == PrefetchStopReason::COMPLETE) {
      if (!batch_complete) {
        stop_reason_ = PrefetchStopReason::MISS;
      } else if (has_next_batch && timed_out) {
        stop_reason_ = PrefetchStopReason::TIMEOUT;
      } else if (has_next_batch && stop_requested) {
        stop_reason_ = PrefetchStopReason::CANCELLED;
      } else if (capped_by_limit) {
        stop_reason_ = PrefetchStopReason::CAPPED;
      }
    }
    return batch_complete && has_next_batch && continue_prefetch_;
  }

  // Requires mutex_.
  void fill_measurement(PrefetchSummary* summary) const {
    summary->stop_reason =
        failed_ ? PrefetchStopReason::WORKER_FAILED : stop_reason_;
    summary->latency_ms = timer_.elapsed_milliseconds();
  }

  mutable std::mutex mutex_;
  std::vector<WorkerProgress> workers_;
  size_t remaining_workers_ = 0;
  StoragePrefetchRequest request_;
  size_t batch_size_ = 0;
  int64_t timeout_ms_ = -1;
  StopPredicate stop_requested_;
  DoneCallback done_;
  Timer timer_;
  bool failed_ = false;
  PrefetchStopReason stop_reason_ = PrefetchStopReason::COMPLETE;
  bool continue_prefetch_ = true;
};

}  // namespace xllm
