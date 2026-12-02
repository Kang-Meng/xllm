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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/util/scope_guard.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

std::unique_ptr<EmbeddingSendPool> make_send_pool() {
  return std::make_unique<EmbeddingSendPool>(RegisteredSlabPool::Options{
      .capacity_bytes = 4096, .register_memory = [](const torch::Tensor&) {
        return RegisteredSlabPool::RegistrationResult{
            .owner = std::make_shared<int32_t>(0)};
      }});
}

MMData encoder_input(uint32_t index) {
  MMDataItem item(MMType::IMAGE);
  item.mutable_state().mutable_mm_item_index() = index;
  item.mutable_data().emplace("image_grid_thw",
                              torch::ones({1, 3}, torch::kInt64));
  return MMData(MMType::IMAGE, MMItemVec{std::move(item)});
}

EncoderResult publish_embedding(EmbeddingDeliveryManager& manager,
                                const torch::Tensor& source,
                                uint32_t index = 0) {
  MMBatchData inputs;
  inputs.batch({encoder_input(index)});
  auto stage = manager.stage_and_publish(
      {{"encoder-request", index}}, {source}, inputs, {}, nullptr);
  EXPECT_EQ(stage.results.size(), 1u);
  return std::move(stage.results.front());
}

EmbeddingDeliveryAcceptance accept_embedding(
    EmbeddingDeliveryManager& manager,
    const EmbeddingDeliveryPlan& plan) {
  auto promise = std::make_shared<std::promise<EmbeddingDeliveryAcceptance>>();
  auto future = promise->get_future();
  manager.accept(plan, [promise](EmbeddingDeliveryAcceptance response) {
    promise->set_value(std::move(response));
  });
  if (future.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
    ADD_FAILURE() << "Accept did not complete";
    return {};
  }
  return future.get();
}

proto::EmbeddingTargetReportAck* acknowledge_report(
    const proto::EmbeddingTargetReport& report,
    proto::ReportEmbeddingDeliveryResponse& response) {
  auto* ack = response.add_acknowledged_targets();
  ack->set_rank(report.rank());
  *ack->mutable_identity() = report.identity();
  ack->set_write_state(report.write_state());
  return ack;
}

class DeliveryReportServer final : public proto::EmbeddingControlService {
 public:
  using Handler = std::function<void(const proto::EmbeddingTargetReport&,
                                     proto::ReportEmbeddingDeliveryResponse&)>;

  bool start() {
    return server_.AddService(this, brpc::SERVER_DOESNT_OWN_SERVICE) == 0 &&
           server_.Start("127.0.0.1:0", nullptr) == 0;
  }

  std::string endpoint() const {
    return butil::endpoint2str(server_.listen_address()).c_str();
  }

  ~DeliveryReportServer() override {
    server_.Stop(0);
    server_.Join();
  }

  std::atomic<size_t> timeouts{0};
  void NotifyEmbeddingTimeout(
      google::protobuf::RpcController* /*controller*/,
      const proto::NotifyEmbeddingTimeoutRequest* /*request*/,
      proto::NotifyEmbeddingTimeoutResponse* /*response*/,
      google::protobuf::Closure* done) override {
    ++timeouts;
    done->Run();
  }
  void ReportEmbeddingDelivery(
      google::protobuf::RpcController* /*controller*/,
      const proto::ReportEmbeddingDeliveryRequest* request,
      proto::ReportEmbeddingDeliveryResponse* response,
      google::protobuf::Closure* done) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++request_count_;
    }
    for (const auto& report : request->reports()) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        reports_.emplace_back(report);
      }
      if (handler) {
        handler(report, *response);
      } else {
        acknowledge_report(report, *response);
      }
    }
    done->Run();
  }

  std::vector<proto::EmbeddingTargetReport> reports() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reports_;
  }

  size_t request_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return request_count_;
  }

  std::optional<proto::EmbeddingTargetReport> report(uint32_t rank) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : reports_) {
      if (entry.rank() == rank) {
        return entry;
      }
    }
    return std::nullopt;
  }

  // Assigned before Start and kept immutable while RPCs are served.
  Handler handler;

 private:
  mutable std::mutex mutex_;
  size_t request_count_ = 0;
  std::vector<proto::EmbeddingTargetReport> reports_;
  brpc::Server server_;
};

class CpuWrite final : public EmbeddingTransfer {
 public:
  void write_batch(std::span<const EmbeddingWrite> writes,
                   const WriteCompletion& complete) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      batch_sizes_.emplace_back(writes.size());
    }
    ++batches;
    if (gate.valid()) {
      gate.wait();
    }
    for (size_t index = 0; index < writes.size(); ++index) {
      const auto& write = writes[index];
      std::memcpy(reinterpret_cast<void*>(write.target.address),
                  write.source->data_ptr(),
                  write.target.length);
      complete(index, EmbeddingTargetWriteState::SUCCEEDED);
    }
  }

  std::vector<size_t> batch_sizes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return batch_sizes_;
  }

  std::atomic<size_t> batches{0};
  // Assigned before the first write. Each batch waits until it is ready.
  std::shared_future<void> gate;

 private:
  mutable std::mutex mutex_;
  std::vector<size_t> batch_sizes_;
};

class EmbeddingDeliveryManagerTest : public ::testing::Test {
 protected:
  void create(size_t max_inflight_deliveries = 1) {
    ASSERT_TRUE(reports_.start());
    auto transfer = std::make_unique<CpuWrite>();
    writer_ = transfer.get();
    manager_ = std::make_unique<EmbeddingDeliveryManager>(
        EmbeddingDeliveryManager::Options{.max_inflight_deliveries =
                                              max_inflight_deliveries},
        make_send_pool(),
        std::move(transfer));
  }

  EmbeddingDeliveryPlan plan(
      const torch::Tensor& source,
      uint32_t index = 0,
      std::chrono::milliseconds budget = std::chrono::seconds(10)) {
    EmbeddingDeliveryPlan plan{.identity = {"encoder-request", index},
                               .report_endpoint = reports_.endpoint(),
                               .remaining_budget = budget};
    targets_.reserve(2);
    plan.targets.reserve(2);
    for (uint32_t rank : {2u, 3u}) {
      targets_.emplace_back(torch::zeros_like(source));
      plan.targets.emplace_back(EmbeddingWriteTarget{
          rank,
          reinterpret_cast<uint64_t>(targets_.back().data_ptr()),
          source.nbytes()});
    }
    return plan;
  }

  void TearDown() override {
    if (manager_) {
      manager_->shutdown(std::chrono::seconds(3));
    }
  }

  DeliveryReportServer reports_;
  std::vector<torch::Tensor> targets_;
  CpuWrite* writer_ = nullptr;
  std::unique_ptr<EmbeddingDeliveryManager> manager_;
};

TEST_F(EmbeddingDeliveryManagerTest, AcceptBeforeStagingWritesOnce) {
  ASSERT_NO_FATAL_FAILURE(create());
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  // A request can still use a ready transport even with less than one
  // Report RPC timeout left in its overall budget.
  delivery.remaining_budget = std::chrono::milliseconds(1900);
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(writer_->batches.load(), 0u);

  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.report(3).has_value(); }));
  ASSERT_TRUE(manager_->shutdown(std::chrono::seconds(3)));
  EXPECT_EQ(writer_->batches.load(), 1u);
  EXPECT_EQ(reports_.request_count(), 1u);
  const auto reports = reports_.reports();
  ASSERT_EQ(reports.size(), delivery.targets.size());
  for (size_t index = 0; index < delivery.targets.size(); ++index) {
    const auto report = reports_.report(delivery.targets[index].rank);
    ASSERT_TRUE(report);
    EXPECT_EQ(report->write_state(),
              proto::EMBEDDING_TARGET_WRITE_STATE_SUCCEEDED);
    EXPECT_TRUE(torch::equal(targets_[index], source));
  }
}

TEST_F(EmbeddingDeliveryManagerTest, LeaseExpiryDoesNotRetireAnActiveWrite) {
  ASSERT_NO_FATAL_FAILURE(create(1));
  auto source = torch::ones({1, 8}, torch::kBFloat16);
  std::promise<void> release_writer;
  writer_->gate = release_writer.get_future().share();
  ScopeGuard release([&] { release_writer.set_value(); });
  // The write starts inside a short lease and then outlives it.
  auto delivery = plan(source, /*index=*/0, std::chrono::milliseconds(150));
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.timeouts.load() == 1; }));
  EXPECT_EQ(writer_->batches.load(), 1u);
  // Expiry only reports the timeout; the writer still owns the buffer.
  EXPECT_FALSE(reports_.report(2).has_value());
  release_writer.set_value();
  release.dismiss();
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.report(2).has_value(); }));
  EXPECT_EQ(reports_.report(2)->write_state(),
            proto::EMBEDDING_TARGET_WRITE_STATE_SUCCEEDED);
}

TEST_F(EmbeddingDeliveryManagerTest, StagedSourceWaitsForPlanBeforeLease) {
  ASSERT_NO_FATAL_FAILURE(create(1));
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  // No plan means no lease yet, so the staged output waits under the unclaimed
  // TTL instead of starting its own clock.
  std::this_thread::sleep_for(std::chrono::milliseconds(220));
  EXPECT_EQ(writer_->batches.load(), 0u);
  ASSERT_EQ(accept_embedding(*manager_, plan(source)).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.report(2).has_value(); }));
  const auto report = reports_.report(2);
  EXPECT_EQ(report->write_state(),
            proto::EMBEDDING_TARGET_WRITE_STATE_SUCCEEDED);
}

TEST_F(EmbeddingDeliveryManagerTest,
       RejectsTargetsThatAreNotOneSourceSizedWrite) {
  ASSERT_NO_FATAL_FAILURE(create());
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  // The receiver allocated for a different layout than the staged output.
  delivery.targets.front().length /= 2;
  ASSERT_TRUE(publish_embedding(*manager_, source).status.ok());
  // Staging copies the output off the calling thread. Wait for it to land so
  // Accept compares against the staged tensor instead of taking the
  // late-staging path that only abandons the delivery after the fact.
  std::this_thread::sleep_for(std::chrono::milliseconds(220));
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(writer_->batches.load(), 0u);
}

TEST_F(EmbeddingDeliveryManagerTest, CancellationBeforeAcceptFencesLateSource) {
  ASSERT_NO_FATAL_FAILURE(create());
  const auto source = torch::ones({1, 8}, torch::kBFloat16);
  auto delivery = plan(source);
  const auto future =
      std::chrono::system_clock::now() + std::chrono::seconds(10);
  const int64_t expiry = std::chrono::duration_cast<std::chrono::milliseconds>(
                             future.time_since_epoch())
                             .count();
  ASSERT_TRUE(manager_->cancel_embedding_request(delivery.identity.request_uid,
                                                 expiry));
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(publish_embedding(*manager_, source).status.code(),
            StatusCode::CANCELLED);
  EXPECT_EQ(writer_->batches.load(), 0u);
}

TEST_F(EmbeddingDeliveryManagerTest, WritesQueuedDuringSubmissionShareNext) {
  ASSERT_NO_FATAL_FAILURE(create(/*max_inflight_deliveries=*/3));
  std::promise<void> release_writer;
  writer_->gate = release_writer.get_future().share();
  ScopeGuard release([&] { release_writer.set_value(); });
  std::vector<torch::Tensor> sources;
  std::vector<EmbeddingDeliveryPlan> plans;
  for (uint32_t index = 0; index < 3; ++index) {
    sources.emplace_back(torch::full({4}, static_cast<float>(index + 1)));
    ASSERT_TRUE(publish_embedding(*manager_, sources.back(), index).mm_item);
    plans.emplace_back(plan(sources.back(), index));
  }

  ASSERT_EQ(accept_embedding(*manager_, plans[0]).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(
      test::await_transfer([&] { return writer_->batches.load() == 1; }));
  ASSERT_EQ(accept_embedding(*manager_, plans[1]).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_EQ(accept_embedding(*manager_, plans[2]).code,
            EmbeddingAcceptCode::ACCEPTED);
  release_writer.set_value();
  release.dismiss();

  ASSERT_TRUE(
      test::await_transfer([&] { return reports_.reports().size() == 6; }));
  EXPECT_EQ(writer_->batch_sizes(), (std::vector<size_t>{2, 4}));
  for (size_t index = 0; index < targets_.size(); ++index) {
    EXPECT_TRUE(torch::equal(targets_[index], sources[index / 2]));
  }
}

TEST_F(EmbeddingDeliveryManagerTest,
       ExactTargetAckControlsRetryAndRetainedCapacity) {
  auto rank_three_calls = std::make_shared<std::atomic<size_t>>(0);
  std::promise<void> allow_retry_ack;
  const auto allow_ack = allow_retry_ack.get_future().share();
  reports_.handler = [rank_three_calls, allow_ack](const auto& report,
                                                   auto& response) {
    if (report.rank() == 2) {
      acknowledge_report(report, response);
      return;
    }
    if (rank_three_calls->fetch_add(1) > 0) {
      if (allow_ack.wait_for(std::chrono::seconds(3)) ==
          std::future_status::ready) {
        acknowledge_report(report, response)->clear_write_state();
      }
      return;
    }
    auto* wrong_request = acknowledge_report(report, response);
    wrong_request->mutable_identity()->set_request_uid("another-request");
    auto* wrong_item = acknowledge_report(report, response)->mutable_identity();
    wrong_item->set_mm_item_index(wrong_item->mm_item_index() + 1);
  };
  ASSERT_NO_FATAL_FAILURE(create());
  ScopeGuard release_ack([&] { allow_retry_ack.set_value(); });
  const auto source = torch::tensor({2.f, 4.f, 6.f, 8.f});
  ASSERT_TRUE(publish_embedding(*manager_, source, /*index=*/7).mm_item);
  const auto delivery = plan(source, /*index=*/7);
  ASSERT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::ACCEPTED);
  ASSERT_TRUE(test::await_transfer(
      [&] { return reports_.report(2) && rank_three_calls->load() >= 2; }));
  EXPECT_TRUE(torch::equal(targets_[0], source));
  EXPECT_TRUE(torch::equal(targets_[1], source));
  EXPECT_EQ(accept_embedding(*manager_, delivery).code,
            EmbeddingAcceptCode::REJECTED);
  EXPECT_EQ(publish_embedding(*manager_, source).status.code(),
            StatusCode::RESOURCE_EXHAUSTED);
  size_t rank_two_reports = 0;
  for (const auto& report : reports_.reports()) {
    rank_two_reports += report.rank() == 2;
  }
  EXPECT_EQ(rank_two_reports, 1u);
  allow_retry_ack.set_value();
  release_ack.dismiss();
  ASSERT_TRUE(test::await_transfer([&] {
    return publish_embedding(*manager_, source).mm_item.has_value();
  }));
}

}  // namespace
}  // namespace xllm
