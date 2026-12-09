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

#include "core/distributed_runtime/worker_prefetch_session.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <iomanip>
#include <limits>
#include <utility>

#include "common/metrics.h"
#include "framework/kv_cache_transfer/prefetch_tail_probe.h"

namespace xllm {
namespace {

const char* probe_status_name(const PrefetchSessionReport& report) {
  return report.failed ? "skipped"
                       : (report.probed_present_blocks.has_value() ? "complete"
                                                                   : "invalid");
}

void add_store_prefetch_tier_counter(
    bvar::MultiDimension<bvar::Adder<uint64_t>>& metric,
    const char* tier,
    uint64_t value) {
  bvar::Adder<uint64_t>* counter = metric.get_stats({tier});
  if (counter != nullptr) {
    *counter << value;
  }
}

int64_t prefetch_metric_value(uint64_t value) {
  return static_cast<int64_t>(std::min(
      value, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
}

// One immutable snapshot per closed session, including failed sessions' reads.
// Stage latencies are session sums; total excludes post-close metadata probing.
void record_store_prefetch_worker_metrics(const PrefetchSessionReport& report,
                                          bool diagnostics_enabled) {
  const PrefetchWorkerStats& stats = report.stats;
  MULTI_COUNTER_ADD(store_prefetch_worker_sessions_total,
                    report.failed ? "failed" : "completed",
                    1);
  COUNTER_ADD(store_prefetch_worker_requested_blocks_total,
              stats.requested_blocks);
  COUNTER_ADD(store_prefetch_worker_hit_blocks_total, stats.hit_blocks);
  HISTOGRAM_OBSERVE(store_prefetch_worker_hit_blocks_per_session,
                    prefetch_metric_value(stats.hit_blocks));
  if (stats.requested_blocks > 0) {
    const int64_t rate_basis_points = static_cast<int64_t>(
        static_cast<long double>(stats.hit_blocks) * 10000.0L /
        static_cast<long double>(stats.requested_blocks));
    HISTOGRAM_OBSERVE(store_prefetch_worker_block_hit_rate_basis_points,
                      rate_basis_points);
  }
  COUNTER_ADD(store_prefetch_worker_batches_total, stats.batches);
  const std::array<std::pair<const char*, uint64_t>, 3> base_durations = {{
      {"queue_wait", stats.queue_wait_us},
      {"get", stats.get_us},
      {"total", stats.total_us},
  }};
  for (const auto& [stage, duration] : base_durations) {
    MULTI_HISTOGRAM_OBSERVE(store_prefetch_worker_latency_microseconds,
                            stage,
                            prefetch_metric_value(duration));
  }
  if (!diagnostics_enabled) {
    return;
  }
  COUNTER_ADD(store_prefetch_worker_read_bytes_total, stats.get.read_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_objects_total,
      "memory",
      stats.get.memory_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_objects_total,
      "disk",
      stats.get.disk_objects);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_bytes_total,
      "memory",
      stats.get.memory_bytes);
  add_store_prefetch_tier_counter(
      MULTI_COUNTER_store_prefetch_worker_read_tier_bytes_total,
      "disk",
      stats.get.disk_bytes);
  const std::array<std::pair<const char*, uint64_t>, 2> durations = {{
      {"tier_query", stats.get.tier_query_us},
      {"control_wait", stats.control_wait_us},
  }};
  for (const auto& [stage, duration] : durations) {
    MULTI_HISTOGRAM_OBSERVE(store_prefetch_worker_latency_microseconds,
                            stage,
                            prefetch_metric_value(duration));
  }
  const char* probe_status = probe_status_name(report);
  MULTI_COUNTER_ADD(
      store_prefetch_worker_probe_sessions_total, probe_status, 1);
  if (!report.failed) {
    COUNTER_ADD(store_prefetch_worker_probed_blocks_total,
                report.probed_blocks);
    if (report.probed_present_blocks.has_value()) {
      COUNTER_ADD(store_prefetch_worker_probed_present_blocks_total,
                  *report.probed_present_blocks);
    }
  }
}

double bytes_to_gib(uint64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}
}  // namespace

WorkerPrefetchSession::WorkerPrefetchSession(ThreadPool* copy_pool,
                                             ThreadPool* stats_pool,
                                             StoragePrefetchRequest request,
                                             size_t batch_size,
                                             int64_t worker_rank,
                                             PrefetchSessionCallbacks callbacks)
    : copy_pool_(copy_pool),
      stats_pool_(stats_pool),
      request_(std::move(request)),
      batch_size_(batch_size),
      worker_rank_(worker_rank),
      callbacks_(std::move(callbacks)) {
  CHECK(copy_pool_ != nullptr);
  CHECK(request_.valid());
  CHECK_GT(batch_size_, 0u);
  CHECK(callbacks_.get != nullptr);
  CHECK(stats_pool_ == nullptr || callbacks_.probe != nullptr);
  if (callbacks_.write == nullptr) {
    callbacks_.write = [](brpc::StreamId id, const butil::IOBuf& result) {
      return brpc::StreamWrite(id, result);
    };
  }
  if (callbacks_.close == nullptr) {
    callbacks_.close = [](brpc::StreamId id) { brpc::StreamClose(id); };
  }
}

void WorkerPrefetchSession::retain() {
  std::lock_guard<std::mutex> lock(mutex_);
  keepalive_ = shared_from_this();
}

void WorkerPrefetchSession::release() {
  std::lock_guard<std::mutex> lock(mutex_);
  keepalive_.reset();
}

void WorkerPrefetchSession::start(brpc::StreamId stream_id) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finished_ || state_ != State::CREATED) {
      return;
    }
    stream_id_ = stream_id;
    state_ = State::RUNNING_BATCH;
  }
  schedule_batch();
}

void WorkerPrefetchSession::shutdown() {
  brpc::StreamId id;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    id = stream_id_;
  }
  finish(id, /*failed=*/true);
  // A brpc callback may already be between marking the session finished and
  // closing the stream. Wait until it can no longer initiate a new report.
  std::unique_lock<std::mutex> lock(mutex_);
  closed_.wait(lock, [this]() { return stream_closed_; });
}

int WorkerPrefetchSession::on_received_messages(brpc::StreamId id,
                                                butil::IOBuf* const messages[],
                                                size_t size) {
  if (size != 1 || messages[0]->length() != 1) {
    finish(id, /*failed=*/true);
    return -1;
  }
  uint8_t control_byte = 0;
  messages[0]->copy_to(&control_byte, sizeof(control_byte));
  const PrefetchControl control = static_cast<PrefetchControl>(control_byte);
  bool run_next = false;
  bool complete = false;
  bool failed = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finished_) {
      return 0;
    }
    if (stats_pool_ != nullptr && state_ == State::WAITING_DECISION) {
      stats_.control_wait_us += elapsed_us(result_written_at_);
    }
    if (state_ == State::RUNNING_BATCH && control == PrefetchControl::STOP) {
      stop_after_batch_ = true;
    } else if (state_ != State::WAITING_DECISION) {
      failed = true;
    } else if (control == PrefetchControl::STOP) {
      complete = true;
    } else if (control == PrefetchControl::CONTINUE && last_batch_complete_ &&
               batch_index_ + 1 < request_.batch_count(batch_size_)) {
      ++batch_index_;
      state_ = State::RUNNING_BATCH;
      run_next = true;
    } else {
      failed = true;
    }
  }
  if (run_next) {
    schedule_batch();
  } else if (complete || failed) {
    finish(id, failed);
  }
  return failed && control != PrefetchControl::STOP ? -1 : 0;
}

void WorkerPrefetchSession::on_idle_timeout(brpc::StreamId id) {
  finish(id, /*failed=*/true);
}

void WorkerPrefetchSession::on_failed(brpc::StreamId id,
                                      int /*error_code*/,
                                      const std::string& /*error_text*/) {
  finish(id, /*failed=*/true);
}

void WorkerPrefetchSession::on_closed(brpc::StreamId /*id*/) {
  std::shared_ptr<WorkerPrefetchSession> self = shared_from_this();
  std::optional<PrefetchSessionReport> report;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!finished_) {
      finished_ = true;
      failed_ = true;
      stats_.total_us = static_cast<uint64_t>(timer_.elapsed_microseconds());
    }
    state_ = State::CLOSED;
    stream_closed_ = true;
    report = report_ready();
    keepalive_.reset();
    closed_.notify_all();
  }
  report_metrics(report);
}

uint64_t WorkerPrefetchSession::elapsed_us(
    std::chrono::steady_clock::time_point since) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - since)
          .count());
}

void WorkerPrefetchSession::schedule_batch() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (finished_ || state_ != State::RUNNING_BATCH) {
    return;
  }
  batch_scheduled_at_ = std::chrono::steady_clock::now();
  std::shared_ptr<WorkerPrefetchSession> self = shared_from_this();
  copy_pool_->schedule([self = std::move(self)]() { self->run_batch(); });
}

void WorkerPrefetchSession::run_batch() {
  size_t batch_index = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finished_ || state_ != State::RUNNING_BATCH) {
      return;
    }
    batch_running_ = true;
    batch_index = batch_index_;
    stats_.queue_wait_us += elapsed_us(batch_scheduled_at_);
  }
  const size_t block_begin =
      request_.batch_block_begin(batch_index, batch_size_);
  const size_t block_count =
      request_.batch_block_count(batch_index, batch_size_);
  Slice<BlockTransferInfo> batch_slice(request_.blocks.data() + block_begin,
                                       block_count);
  StoreGetStats get_stats;
  const std::chrono::steady_clock::time_point get_begin =
      std::chrono::steady_clock::now();
  const std::vector<uint8_t> transfer_hits = callbacks_.get(
      batch_slice, stats_pool_ != nullptr ? &get_stats : nullptr);
  const uint64_t call_us = elapsed_us(get_begin);
  const uint64_t get_us = call_us - std::min(call_us, get_stats.tier_query_us);
  const bool valid_result = transfer_hits.size() == block_count;
  std::vector<uint8_t> block_hits(batch_size_, 0);
  bool batch_complete = valid_result;
  if (valid_result) {
    for (size_t local = 0; local < block_count; ++local) {
      const bool hit = transfer_hits[local] != 0;
      block_hits[local] = hit ? 1 : 0;
      batch_complete = batch_complete && hit;
    }
  }
  bool close_after_result = false;
  bool session_finished = false;
  std::optional<PrefetchSessionReport> report;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.batches;
    stats_.requested_blocks += block_count;
    if (valid_result) {
      stats_.hit_blocks += static_cast<uint64_t>(std::count(
          block_hits.begin(),
          block_hits.begin() + static_cast<std::ptrdiff_t>(block_count),
          static_cast<uint8_t>(1)));
    }
    stats_.get.read_bytes += get_stats.read_bytes;
    stats_.get.memory_objects += get_stats.memory_objects;
    stats_.get.memory_bytes += get_stats.memory_bytes;
    stats_.get.disk_objects += get_stats.disk_objects;
    stats_.get.disk_bytes += get_stats.disk_bytes;
    stats_.get.tier_query_us += get_stats.tier_query_us;
    stats_.get_us += get_us;
    stats_.probe_begin_block =
        PrefetchTailProbe::tail_begin(block_begin, block_hits, block_count);
    result_written_at_ = std::chrono::steady_clock::now();
    batch_running_ = false;
    session_finished = finished_;
    if (session_finished) {
      report = report_ready();
    } else {
      last_batch_complete_ = batch_complete;
      close_after_result = stop_after_batch_;
      state_ = close_after_result ? State::COMPLETED : State::WAITING_DECISION;
    }
  }
  if (session_finished) {
    report_metrics(report);
    return;
  }
  if (!valid_result) {
    finish(stream_id_, /*failed=*/true);
    return;
  }
  butil::IOBuf result;
  result.append(block_hits.data(), block_hits.size());
  if (callbacks_.write(stream_id_, result) != 0) {
    finish(stream_id_, /*failed=*/true);
  } else if (close_after_result) {
    finish(stream_id_, /*failed=*/false);
  }
}

void WorkerPrefetchSession::finish(brpc::StreamId id, bool failed) {
  std::shared_ptr<WorkerPrefetchSession> self = shared_from_this();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finished_) {
      return;
    }
    finished_ = true;
    failed_ = failed;
    state_ = failed ? State::FAILED : State::COMPLETED;
    stats_.total_us = static_cast<uint64_t>(timer_.elapsed_microseconds());
  }
  callbacks_.close(id);
  std::optional<PrefetchSessionReport> report;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stream_closed_ = true;
    report = report_ready();
    closed_.notify_all();
  }
  report_metrics(report);
}

std::optional<PrefetchSessionReport> WorkerPrefetchSession::report_ready() {
  if (!stream_closed_ || batch_running_ || report_scheduled_) {
    return std::nullopt;
  }
  report_scheduled_ = true;
  if (stats_pool_ == nullptr) {
    PrefetchSessionReport report;
    report.stats = stats_;
    report.failed = failed_;
    return report;
  }
  std::shared_ptr<WorkerPrefetchSession> self = shared_from_this();
  stats_pool_->schedule([self = std::move(self)]() { self->report_stats(); });
  return std::nullopt;
}

void WorkerPrefetchSession::report_metrics(
    const std::optional<PrefetchSessionReport>& report) const {
  if (report.has_value()) {
    // The immutable close snapshot needs no Store query or diagnostic task.
    // All callers release mutex_ before entering bvar's internal locks.
    record_store_prefetch_worker_metrics(*report,
                                         /*diagnostics_enabled=*/false);
  }
}

void WorkerPrefetchSession::report_stats() const {
  PrefetchSessionReport report;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    report.stats = stats_;
    report.failed = failed_;
  }
  if (!report.failed) {
    PrefetchTailProbe probe(request_, report.stats.probe_begin_block);
    report.probed_blocks = probe.block_count();
    if (probe.transfers().empty()) {
      report.probed_present_blocks = 0;
    } else {
      Slice<BlockTransferInfo> probe_slice(probe.transfers());
      report.probed_present_blocks =
          probe.count_present_blocks(callbacks_.probe(probe_slice));
    }
  }
  // report_ready() schedules this once and only with the existing statistics
  // pool enabled. Export the same snapshot without another Store query, and
  // preserve both the default log sink and injected diagnostic callbacks.
  record_store_prefetch_worker_metrics(report, /*diagnostics_enabled=*/true);
  if (callbacks_.report != nullptr) {
    callbacks_.report(report);
  } else {
    log_stats(report);
  }
}

void WorkerPrefetchSession::log_stats(
    const PrefetchSessionReport& report) const {
  const PrefetchWorkerStats& stats = report.stats;
  const double get_seconds = static_cast<double>(stats.get_us) / 1e6;
  const double get_bw =
      get_seconds > 0 ? bytes_to_gib(stats.get.read_bytes) / get_seconds : 0;
  const char* probe_status = probe_status_name(report);
  LOG(INFO) << std::fixed << std::setprecision(2)
            << "[StorePrefetch][Worker] request_id: " << request_.request_id
            << ", worker_rank: " << worker_rank_
            << ", blocks: " << stats.hit_blocks << "/" << stats.requested_blocks
            << "/" << request_.block_count()
            << ", read_bytes: " << bytes_to_gib(stats.get.read_bytes)
            << "GiB, memory_objects: " << stats.get.memory_objects
            << ", memory_bytes: " << bytes_to_gib(stats.get.memory_bytes)
            << "GiB, disk_objects: " << stats.get.disk_objects
            << ", disk_bytes: " << bytes_to_gib(stats.get.disk_bytes)
            << "GiB, batches: " << stats.batches << std::setprecision(1)
            << ", queue_wait: " << stats.queue_wait_us / 1e3
            << "ms, get_time: " << stats.get_us / 1e3
            << "ms, tier_query_time: " << stats.get.tier_query_us / 1e3
            << "ms, control_wait: " << stats.control_wait_us / 1e3
            << "ms, total: " << stats.total_us / 1e3 << "ms"
            << std::setprecision(2) << ", get_bw: " << get_bw
            << "GiB/s, status: " << (report.failed ? "failed" : "completed")
            << ", probe_status: " << probe_status
            << ", probed_blocks: " << report.probed_blocks
            << ", probed_present_blocks: "
            << (report.probed_present_blocks.has_value()
                    ? std::to_string(*report.probed_present_blocks)
                    : "unknown");
}

}  // namespace xllm
