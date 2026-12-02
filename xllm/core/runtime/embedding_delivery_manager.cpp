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

#include "core/runtime/embedding_delivery_manager.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/HeapTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "core/util/scope_guard.h"

#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>

#include "core/common/constants.h"
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#include "core/platform/device.h"
#include "core/runtime/options.h"
#endif

namespace xllm {
namespace {

using ReportCallback = std::function<void(std::vector<EmbeddingTargetAck>)>;
constexpr int32_t kDeliveryReportTimeoutMs = 2000;
constexpr int32_t kDeliveryReportConnectTimeoutMs = 1000;
constexpr uint32_t kMaxReportRetries = 3;
constexpr std::chrono::milliseconds kInitialReportBackoff{100};
// Allow receiver preparation before expiring unclaimed outputs.
constexpr std::chrono::seconds kUnclaimedOutputTtl{60};

class ReportCall final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<ReportCall> self(this);
    done_(controller_.Failed() ? std::vector<EmbeddingTargetAck>{}
                               : proto_to_embedding_target_acks(response_));
  }

  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::ReportEmbeddingDeliveryRequest request_;
  proto::ReportEmbeddingDeliveryResponse response_;
  ReportCallback done_;
};
std::shared_ptr<brpc::Channel> get_report_channel(const std::string& endpoint) {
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
  brpc::ChannelOptions channel_options;
  channel_options.timeout_ms = kDeliveryReportTimeoutMs;
  channel_options.connect_timeout_ms = kDeliveryReportConnectTimeoutMs;
  channel_options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &channel_options) != 0) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

void report_embedding_delivery(
    const std::string& endpoint,
    const std::vector<EmbeddingTargetReport>& reports,
    ReportCallback done) {
  auto channel = get_report_channel(endpoint);
  if (!channel) {
    done({});
    return;
  }
  auto call = std::make_unique<ReportCall>();
  call->channel_ = channel;
  call->done_ = std::move(done);
  embedding_target_reports_to_proto(reports, &call->request_);
  proto::EmbeddingControlService_Stub stub(channel.get());
  auto* pending = call.release();
  stub.ReportEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

bool tensor_matches_source(const EmbeddingTensorSpec& expected,
                           const torch::Tensor& source) {
  return source.sizes() == torch::IntArrayRef(expected.shape) &&
         source.scalar_type() == expected.dtype;
}

// A heap and one thread serve report retries and expiries without libevent.
folly::Timekeeper* embedding_delivery_timekeeper() {
  static folly::HeapTimekeeper timekeeper;
  return &timekeeper;
}

}  // namespace

class EmbeddingDeliveryManager::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingDeliveryManager* manager)
      : manager_(manager) {}
  std::mutex mutex_;
  EmbeddingDeliveryManager* manager_;
};

EmbeddingDeliveryManager::EmbeddingDeliveryManager(
    Options options,
    std::unique_ptr<EmbeddingSendPool> pool,
    std::shared_ptr<EmbeddingTransfer> transfer)
    : max_retained_embeddings_(options.max_retained_embeddings),
      pool_(std::move(pool)),
      transfer_(std::move(transfer)),
      callback_link_(std::make_shared<CallbackLink>(this)) {
  CHECK(pool_ && transfer_);
  CHECK_GT(max_retained_embeddings_, 0u);
}

EmbeddingDeliveryManager::~EmbeddingDeliveryManager() {
  shutdown(kEmbeddingShutdownTimeout);
}

std::unique_ptr<EmbeddingDeliveryManager> EmbeddingDeliveryManager::create(
    [[maybe_unused]] const torch::Device& device,
    [[maybe_unused]] const runtime::Options& options,
    [[maybe_unused]] int64_t encoder_cache_mib) {
#if defined(USE_NPU)
  if (device.type() != torch::kPrivateUse1) {
    return nullptr;
  }
  const torch::DeviceGuard guard(device);
  auto transfer =
      MooncakeEmbeddingTransfer::open(options.transfer_listen_port(), device);
  if (!transfer) {
    return nullptr;
  }
  const double utilization = options.max_memory_utilization();
  const int64_t configured_mib = options.embedding_send_pool_size();

  Device encoder_device(device);
  Device::empty_cache(encoder_device.index());
  const int64_t total_bytes = encoder_device.total_memory();
  const int64_t free_bytes = encoder_device.free_memory();
  // Keep runtime headroom and reserve the enabled encoder cache at its limit.
  const int64_t headroom_bytes =
      static_cast<int64_t>(std::ceil(total_bytes * (1.0 - utilization)));
  const int64_t encoder_cache_bytes = encoder_cache_mib * kBytesPerMiB;
  const int64_t available_bytes =
      std::max<int64_t>(0, free_bytes - headroom_bytes);
  const int64_t budget_bytes =
      std::max<int64_t>(0, available_bytes - encoder_cache_bytes);
  const int64_t capacity_bytes =
      configured_mib == 0 ? budget_bytes : configured_mib * kBytesPerMiB;
  if (capacity_bytes <= 0 || capacity_bytes > budget_bytes) {
    LOG(ERROR) << "Embedding send pool will not fit on device "
               << encoder_device.index()
               << ": requested_bytes=" << capacity_bytes
               << ", budget_bytes=" << budget_bytes
               << ", free_bytes=" << free_bytes
               << ", headroom_bytes=" << headroom_bytes
               << ", encoder_cache_bytes=" << encoder_cache_bytes;
    return nullptr;
  }

  LOG(INFO) << "Allocating embedding send pool on device "
            << encoder_device.index() << ": capacity_bytes=" << capacity_bytes
            << ", budget_bytes=" << budget_bytes
            << ", automatic=" << (configured_mib == 0);
  auto pool = std::make_unique<EmbeddingSendPool>(
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, capacity_bytes, device));
  return std::make_unique<EmbeddingDeliveryManager>(
      Options{}, std::move(pool), std::move(transfer));
#else
  LOG(ERROR) << "Embedding transfer requires an NPU device";
  return nullptr;
#endif
}

bool EmbeddingDeliveryManager::post(const std::weak_ptr<CallbackLink>& link,
                                    Event event) {
  if (const auto shared = link.lock()) {
    std::lock_guard<std::mutex> lock(shared->mutex_);
    if (auto* manager = shared->manager_) {
      manager->control_.schedule(
          [manager, event = std::move(event)]() mutable { event(*manager); });
      return true;
    }
  }
  return false;
}

void EmbeddingDeliveryManager::schedule(TimePoint due, Event event) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_delivery_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr(callback_link_),
                  event = std::move(event)](folly::Unit /*unused*/) mutable {
        post(link, std::move(event));
      });
}

EmbeddingDeliveryManager::StageOutcome
EmbeddingDeliveryManager::stage_and_publish(
    std::vector<EmbeddingDeliveryIdentity> delivery_ids,
    const std::vector<torch::Tensor>& tensors,
    const MMBatchData& cpu_inputs,
    const MMBatchData& device_inputs,
    StreamEventPtr producer_event) {
  const auto& inputs = cpu_inputs.mm_data_vec();
  CHECK_EQ(tensors.size(), inputs.size());
  CHECK_EQ(delivery_ids.size(), inputs.size());
  StageOutcome outcome;
  if (inputs.empty()) {
    return outcome;
  }
  auto& results = outcome.results;
  results.resize(inputs.size());

  auto keys = std::make_shared<DeliveryKeys>();
  const size_t max_batch_embeddings =
      std::min(inputs.size(), max_retained_embeddings_);
  keys->reserve(max_batch_embeddings);
  std::vector<size_t> output_indices;
  output_indices.reserve(max_batch_embeddings);
  {
    {
      std::lock_guard<std::mutex> lock(deliveries_mutex_);
      if (stopping_.load()) {
        results.assign(
            inputs.size(),
            EncoderResult{.status = {StatusCode::UNAVAILABLE,
                                     "Encoder delivery is stopping"}});
        return outcome;
      }
      for (size_t index = 0; index < inputs.size(); ++index) {
        auto& key = delivery_ids[index];
        const auto found = deliveries_.find(key);
        if (found == deliveries_.end()) {
          if (deliveries_.size() == max_retained_embeddings_) {
            results[index].status = {StatusCode::RESOURCE_EXHAUSTED,
                                     "Encoder output capacity exhausted"};
            continue;
          }
          deliveries_.try_emplace(key, std::make_shared<Delivery>());
        } else if (found->second->phase == DeliveryPhase::WAITING_FOR_OUTPUT) {
          found->second->phase = DeliveryPhase::STAGING_ACCEPTED;
        } else {
          results[index].status = {
              StatusCode::UNAVAILABLE,
              "Encoder output identity is already reserved"};
          continue;
        }
        keys->emplace_back(std::move(key));
        output_indices.emplace_back(index);
      }
      if (output_indices.empty()) {
        return outcome;
      }
      ++pending_stage_submissions_;
    }
    ScopeGuard submission_finished([this] {
      std::lock_guard<std::mutex> lock(deliveries_mutex_);
      if (--pending_stage_submissions_ == 0) {
        stage_submissions_drained_.notify_one();
      }
    });

    auto on_ready = [link = std::weak_ptr(callback_link_),
                     keys](std::vector<torch::Tensor> sources) {
      post(link, [keys, sources = std::move(sources)](auto& manager) mutable {
        manager.on_staged(*keys, std::move(sources));
      });
    };
    // Accept and expiry can advance these records during slab allocation.
    const Status staging_status = pool_->stage_async(tensors,
                                                     output_indices,
                                                     cpu_inputs,
                                                     device_inputs,
                                                     std::move(producer_event),
                                                     on_ready);
    if (!staging_status.ok()) {
      for (size_t index : output_indices) {
        results[index].status = staging_status;
      }
      {
        std::lock_guard<std::mutex> lock(deliveries_mutex_);
        std::erase_if(*keys, [this](const auto& key) {
          const auto found = deliveries_.find(key);
          CHECK(found != deliveries_.end());
          if (found->second->phase != DeliveryPhase::STAGING) {
            return false;
          }
          deliveries_.erase(found);
          return true;
        });
      }
      if (!keys->empty()) {
        on_ready({});
      }
      return outcome;
    }
  }

  outcome.retains_producer_inputs = true;
  for (size_t index : output_indices) {
    const auto& item = inputs[index].items<MMItemVec>().front();
    const auto& state = item.state();
    MMDataItem media_identity(item.type());
    media_identity.mutable_state().mutable_mm_item_index() =
        state.mm_item_index();
    media_identity.mutable_state().mutable_schedule_data().key =
        state.schedule_data().key;
    const auto& tensor = tensors[index];
    results[index] = {.tensor = {tensor.sizes().vec(), tensor.scalar_type()},
                      .mm_item = std::move(media_identity)};
  }

  return outcome;
}

void EmbeddingDeliveryManager::accept(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  const auto received_at = std::chrono::steady_clock::now();
  // If posting fails, the fallback still owns the RPC completion.
  auto completion =
      std::make_shared<std::function<void(EmbeddingDeliveryAcceptance)>>(
          std::move(done));
  if (!post(callback_link_,
            [plan = std::move(plan), completion, received_at](
                auto& manager) mutable {
              (*completion)(
                  manager.accept_on_control(std::move(plan), received_at));
            })) {
    (*completion)(
        {EmbeddingAcceptCode::REJECTED, "embedding delivery is stopped"});
  }
}

EmbeddingDeliveryAcceptance EmbeddingDeliveryManager::accept_on_control(
    EmbeddingDeliveryPlan plan,
    TimePoint received_at) {
  // Time spent on the control queue also uses the receiver's wait budget.
  const auto output_deadline =
      received_at + plan.remaining_budget -
      std::chrono::milliseconds(kDeliveryReportTimeoutMs);
  const auto& key = plan.identity;
  std::shared_ptr<Delivery> delivery;
  {
    std::lock_guard<std::mutex> lock(deliveries_mutex_);
    const auto found = deliveries_.find(key);
    if (found != deliveries_.end() &&
        found->second->phase != DeliveryPhase::STAGING &&
        found->second->phase != DeliveryPhase::UNCLAIMED) {
      return {EmbeddingAcceptCode::REJECTED,
              "delivery identity already exists"};
    }
    if (stopping_.load()) {
      return {EmbeddingAcceptCode::REJECTED, "embedding delivery is stopping"};
    }
    if (found != deliveries_.end() &&
        found->second->phase == DeliveryPhase::UNCLAIMED) {
      delivery = found->second;
      delivery->phase = DeliveryPhase::DELIVERING;
    } else if (std::chrono::steady_clock::now() >= output_deadline) {
      return {EmbeddingAcceptCode::REJECTED,
              "insufficient budget to wait for encoder output"};
    } else if (found != deliveries_.end()) {
      delivery = found->second;
      delivery->phase = DeliveryPhase::STAGING_ACCEPTED;
    } else {
      if (deliveries_.size() == max_retained_embeddings_) {
        return {EmbeddingAcceptCode::REJECTED,
                "encoder output capacity exhausted"};
      }
      delivery = std::make_shared<Delivery>();
      delivery->phase = DeliveryPhase::WAITING_FOR_OUTPUT;
      deliveries_.try_emplace(key, delivery);
    }
  }

  if (delivery->source.defined()) {
    if (std::chrono::steady_clock::now() >= delivery->expires_at) {
      erase_delivery(key, *delivery);
      return {EmbeddingAcceptCode::REJECTED, "source output has expired"};
    }
    if (!tensor_matches_source(plan.tensor, delivery->source)) {
      erase_delivery(key, *delivery);
      return {EmbeddingAcceptCode::REJECTED,
              "target tensor does not match the source output"};
    }
  }

  delivery->expires_at = output_deadline;
  delivery->expected_tensor = std::move(plan.tensor);
  delivery->report_endpoint = std::move(plan.report_endpoint);
  delivery->targets.reserve(plan.targets.size());
  for (auto& target : plan.targets) {
    delivery->targets.emplace_back(TargetProgress{.target = std::move(target)});
  }
  ++accepted_delivery_count_;
  if (delivery->source.defined()) {
    start_writes(key, *delivery);
  } else {
    schedule(output_deadline,
             [key, pending = std::weak_ptr(delivery)](auto& manager) {
               if (auto current = pending.lock()) {
                 manager.abandon(key, *current, "encoder output wait expired");
               }
             });
  }
  return {EmbeddingAcceptCode::ACCEPTED, {}};
}

void EmbeddingDeliveryManager::on_staged(const DeliveryKeys& keys,
                                         std::vector<torch::Tensor> sources) {
  CHECK(sources.empty() || sources.size() == keys.size());
  const auto unclaimed_expiry =
      std::chrono::steady_clock::now() + kUnclaimedOutputTtl;
  std::vector<std::pair<EmbeddingDeliveryIdentity, std::weak_ptr<Delivery>>>
      unclaimed;
  for (size_t index = 0; index < keys.size(); ++index) {
    const auto& key = keys[index];
    std::shared_ptr<Delivery> delivery;
    DeliveryPhase phase;
    const bool discard = stopping_.load() || sources.empty();
    {
      std::lock_guard<std::mutex> lock(deliveries_mutex_);
      delivery = deliveries_.at(key);
      phase = delivery->phase;
      delivery->phase = phase == DeliveryPhase::STAGING && !discard
                            ? DeliveryPhase::UNCLAIMED
                            : DeliveryPhase::DELIVERING;
    }
    if (phase == DeliveryPhase::STAGING) {
      if (discard) {
        if (!sources.empty()) {
          sources[index].reset();
        }
        erase_delivery(key, *delivery);
      } else {
        delivery->source = std::move(sources[index]);
        delivery->expires_at = unclaimed_expiry;
        if (unclaimed.empty()) {
          unclaimed.reserve(keys.size());
        }
        unclaimed.emplace_back(key, delivery);
      }
      continue;
    }
    if (phase == DeliveryPhase::DRAINING_STAGE) {
      // Report may have finished before the slab can be returned.
      if (!sources.empty()) {
        sources[index].reset();
      }
      erase_if_finished(key, *delivery);
      continue;
    }

    CHECK(phase == DeliveryPhase::STAGING_ACCEPTED);
    if (stopping_.load()) {
      report_not_written(key, *delivery, "encoder delivery is stopping");
    } else if (sources.empty()) {
      report_not_written(key, *delivery, "encoder output could not be staged");
    } else if (std::chrono::steady_clock::now() >= delivery->expires_at) {
      report_not_written(key, *delivery, "encoder output wait expired");
    } else if (!tensor_matches_source(delivery->expected_tensor,
                                      sources[index])) {
      report_not_written(
          key, *delivery, "target tensor does not match the source output");
    } else {
      delivery->source = std::move(sources[index]);
      start_writes(key, *delivery);
    }
  }
  if (!unclaimed.empty()) {
    schedule(unclaimed_expiry,
             [unclaimed = std::move(unclaimed)](auto& manager) {
               for (const auto& [key, pending] : unclaimed) {
                 auto delivery = pending.lock();
                 if (!delivery) {
                   continue;
                 }
                 {
                   std::lock_guard<std::mutex> lock(manager.deliveries_mutex_);
                   if (delivery->phase != DeliveryPhase::UNCLAIMED) {
                     continue;
                   }
                 }
                 manager.erase_delivery(key, *delivery);
               }
             });
  }
}

void EmbeddingDeliveryManager::abandon(const EmbeddingDeliveryIdentity& key,
                                       Delivery& delivery,
                                       const char* reason) {
  {
    std::lock_guard<std::mutex> lock(deliveries_mutex_);
    if (delivery.phase == DeliveryPhase::WAITING_FOR_OUTPUT) {
      delivery.phase = DeliveryPhase::DELIVERING;
    } else if (delivery.phase == DeliveryPhase::STAGING_ACCEPTED) {
      delivery.phase = DeliveryPhase::DRAINING_STAGE;
    } else {
      return;
    }
  }
  report_not_written(key, delivery, reason);
}

void EmbeddingDeliveryManager::report_not_written(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery,
    const char* reason) {
  LOG(WARNING) << "Embedding delivery abandoned: request_uid="
               << key.request_uid << ", mm_item_index=" << key.mm_item_index
               << ", reason=" << reason;
  for (auto& progress : delivery.targets) {
    progress.write_state = EmbeddingTargetWriteState::NOT_WRITTEN;
  }
  report_targets(key, delivery);
}

std::shared_ptr<EmbeddingDeliveryManager::Delivery>
EmbeddingDeliveryManager::find_delivery(const EmbeddingDeliveryIdentity& key) {
  std::lock_guard<std::mutex> lock(deliveries_mutex_);
  const auto found = deliveries_.find(key);
  return found == deliveries_.end() ? nullptr : found->second;
}

void EmbeddingDeliveryManager::start_writes(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  // Each accepted delivery starts its writes once, while it holds a source.
  CHECK(delivery.source.defined() && !delivery.targets.empty() &&
        delivery.pending_target_write_count == 0);
  const auto& targets = delivery.targets;
  delivery.pending_target_write_count = targets.size();
  total_pending_write_count_ += delivery.pending_target_write_count;
  bool start_drain = false;
  {
    std::lock_guard<std::mutex> lock(writes_mutex_);
    pending_writes_.reserve(pending_writes_.size() + targets.size());
    pending_write_owners_.reserve(pending_write_owners_.size() +
                                  targets.size());
    // The control thread keeps the source alive until the final completion.
    for (size_t index = 0; index < targets.size(); ++index) {
      pending_writes_.emplace_back(
          EmbeddingWrite{&delivery.source, targets[index].target});
      pending_write_owners_.emplace_back(WriteOwner{key, index});
    }
    start_drain = !std::exchange(writes_draining_, true);
  }
  if (start_drain) {
    writers_.schedule([this] { drain_writes(); });
  }
}

void EmbeddingDeliveryManager::drain_writes() {
  const std::weak_ptr link = callback_link_;
  while (true) {
    std::vector<EmbeddingWrite> writes;
    std::vector<WriteOwner> owners;
    {
      std::lock_guard<std::mutex> lock(writes_mutex_);
      if (pending_writes_.empty()) {
        writes_draining_ = false;
        return;
      }
      writes.swap(pending_writes_);
      owners.swap(pending_write_owners_);
    }
    const auto report = [&link, &owners](size_t index,
                                         EmbeddingTargetWriteState state) {
      const auto& owner = owners[index];
      post(link,
           [key = owner.key, target_index = owner.target_index, state](
               auto& manager) {
             manager.complete_write(key, target_index, state);
           });
    };
    if (stopping_.load()) {
      for (size_t index = 0; index < writes.size(); ++index) {
        report(index, EmbeddingTargetWriteState::NOT_WRITTEN);
      }
      continue;
    }
    // Writes queued while this batch runs share the next submission.
    transfer_->write_batch(writes, report);
  }
}

void EmbeddingDeliveryManager::complete_write(
    const EmbeddingDeliveryIdentity& key,
    size_t index,
    EmbeddingTargetWriteState state) {
  const auto record = find_delivery(key);
  CHECK(record);
  auto& delivery = *record;
  delivery.targets[index].write_state = state;
  --total_pending_write_count_;
  const bool writes_finished = --delivery.pending_target_write_count == 0;
  if (writes_finished) {
    delivery.source.reset();
  }
  // Prefill reads an item only after every rank succeeds, so successes wait
  // for one Report per item. A failure is reported at once to fail fast.
  if (writes_finished || state != EmbeddingTargetWriteState::SUCCEEDED) {
    report_targets(key, delivery);
  }
  notify_drain();
}

void EmbeddingDeliveryManager::report_targets(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  std::vector<size_t> indices;
  std::vector<EmbeddingTargetReport> reports;
  const auto now = std::chrono::steady_clock::now();
  for (size_t index = 0; index < delivery.targets.size(); ++index) {
    auto& progress = delivery.targets[index];
    if (progress.write_state == EmbeddingTargetWriteState::PENDING ||
        progress.report_phase != ReportPhase::WAITING ||
        progress.retry_at > now) {
      continue;
    }
    if (indices.empty()) {
      indices.reserve(delivery.targets.size());
      reports.reserve(delivery.targets.size());
    }
    progress.report_phase = ReportPhase::IN_FLIGHT;
    indices.emplace_back(index);
    reports.emplace_back(
        EmbeddingTargetReport{.identity = key,
                              .rank = progress.target.rank,
                              .write_state = progress.write_state});
  }
  if (indices.empty()) {
    return;
  }
  const std::weak_ptr link = callback_link_;
  report_embedding_delivery(delivery.report_endpoint,
                            reports,
                            [link, key = key, indices = std::move(indices)](
                                std::vector<EmbeddingTargetAck> acks) mutable {
                              post(link,
                                   [key = std::move(key),
                                    indices = std::move(indices),
                                    acks = std::move(acks)](auto& manager) {
                                     manager.complete_report(
                                         key, indices, acks);
                                   });
                            });
}

void EmbeddingDeliveryManager::complete_report(
    const EmbeddingDeliveryIdentity& key,
    const std::vector<size_t>& indices,
    const std::vector<EmbeddingTargetAck>& acks) {
  // In-flight reports keep the delivery on the control queue.
  const auto record = find_delivery(key);
  CHECK(record);
  auto& delivery = *record;
  const auto now = std::chrono::steady_clock::now();
  for (size_t index : indices) {
    auto& progress = delivery.targets[index];
    const bool acknowledged =
        std::ranges::any_of(acks, [&](const EmbeddingTargetAck& ack) {
          return ack.rank == progress.target.rank && ack.identity == key;
        });
    if (acknowledged || progress.retries == kMaxReportRetries) {
      progress.report_phase = ReportPhase::DONE;
      if (!acknowledged) {
        LOG(WARNING) << "Embedding Report retries exhausted: endpoint="
                     << delivery.report_endpoint
                     << " rank=" << progress.target.rank
                     << " request_uid=" << key.request_uid
                     << " mm_item_index=" << key.mm_item_index;
      }
      continue;
    }
    progress.report_phase = ReportPhase::WAITING;
    const uint32_t retry = progress.retries++;
    progress.retry_at = now + kInitialReportBackoff * (1u << retry);
    // report_targets sends every due target, so a later timer finds none.
    schedule(progress.retry_at,
             [key, pending = std::weak_ptr(record)](auto& manager) {
               if (auto current = pending.lock()) {
                 manager.report_targets(key, *current);
               }
             });
  }
  erase_if_finished(key, delivery);
}

void EmbeddingDeliveryManager::erase_if_finished(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  {
    std::lock_guard<std::mutex> lock(deliveries_mutex_);
    if (delivery.phase != DeliveryPhase::DELIVERING) {
      return;
    }
  }
  if (std::ranges::all_of(delivery.targets, [](const auto& target) {
        return target.report_phase == ReportPhase::DONE;
      })) {
    erase_delivery(key, delivery);
  }
}

void EmbeddingDeliveryManager::erase_delivery(
    const EmbeddingDeliveryIdentity& key,
    Delivery& delivery) {
  delivery.source.reset();
  {
    std::lock_guard<std::mutex> lock(deliveries_mutex_);
    const auto found = deliveries_.find(key);
    CHECK(found != deliveries_.end() && found->second.get() == &delivery);
    deliveries_.erase(found);
  }
  if (!delivery.targets.empty()) {
    --accepted_delivery_count_;
  }
  notify_drain();
}

void EmbeddingDeliveryManager::notify_drain() {
  if (writes_drained_ && total_pending_write_count_ == 0) {
    writes_drained_->set_value();
    writes_drained_.reset();
  }
  if (reports_drained_ && accepted_delivery_count_ == 0) {
    reports_drained_->set_value();
    reports_drained_.reset();
  }
}

bool EmbeddingDeliveryManager::shutdown(std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> lock(shutdown_mutex_);
  {
    std::lock_guard<std::mutex> deliveries_lock(deliveries_mutex_);
    if (stopping_.exchange(true)) {
      return reports_drained_on_shutdown_;
    }
  }
  std::promise<void> writes_drained;
  std::promise<void> reports_drained;
  auto writes = writes_drained.get_future();
  auto reports = reports_drained.get_future();
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  post(callback_link_,
       [writes_drained = std::move(writes_drained),
        reports_drained = std::move(reports_drained)](auto& manager) mutable {
         manager.writes_drained_.emplace(std::move(writes_drained));
         manager.reports_drained_.emplace(std::move(reports_drained));
         Deliveries snapshot;
         {
           std::lock_guard<std::mutex> lock(manager.deliveries_mutex_);
           snapshot = manager.deliveries_;
         }
         for (const auto& [key, delivery] : snapshot) {
           // Stopping closes producer admission. The only concurrent change
           // is removal of a STAGING record whose submission failed.
           if (delivery->phase == DeliveryPhase::UNCLAIMED) {
             manager.erase_delivery(key, *delivery);
           } else {
             manager.abandon(key, *delivery, "encoder delivery is stopping");
           }
         }
         manager.notify_drain();
       });
  CHECK(writes.wait_until(deadline) == std::future_status::ready)
      << "Embedding delivery shutdown timed out with active writes";
  reports_drained_on_shutdown_ =
      reports.wait_until(deadline) == std::future_status::ready;
  if (!reports_drained_on_shutdown_) {
    LOG(WARNING) << "Embedding delivery shutdown timed out waiting for reports";
  }
  {
    std::unique_lock<std::mutex> lock(deliveries_mutex_);
    stage_submissions_drained_.wait(
        lock, [this] { return pending_stage_submissions_ == 0; });
  }
  pool_->shutdown();

  std::promise<void> closed;
  auto completion = closed.get_future();
  {
    std::lock_guard<std::mutex> link_lock(callback_link_->mutex_);
    callback_link_->manager_ = nullptr;
    control_.schedule([this, closed = std::move(closed)]() mutable {
      Deliveries remaining;
      {
        std::lock_guard<std::mutex> lock(deliveries_mutex_);
        remaining.swap(deliveries_);
      }
      accepted_delivery_count_ = 0;
      remaining.clear();
      closed.set_value();
    });
  }
  completion.wait();
  return reports_drained_on_shutdown_;
}

}  // namespace xllm
