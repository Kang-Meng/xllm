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

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/server.h>
#include <butil/endpoint.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/runtime/worker_client.h"
#include "core/util/registered_slab_pool.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

constexpr auto kTimeout = std::chrono::seconds(3);
// Prefill's own receive window. Long enough that the happy-path assertions on
// the remaining delivery budget stay well inside it.
constexpr auto kReceiveTimeout = std::chrono::minutes(3);
constexpr char kRequest[] = "prefill-request";
constexpr char kAttach[] = "prefill-request-attach";
constexpr char kReportEndpoint[] = "127.0.0.1:19000";
const EmbeddingReceiveItem kItem{.mm_item_index = 7, .rows = 1};
using SourceList = std::vector<EmbeddingReceiveSource>;

EmbeddingReceiveSource make_source(std::string endpoint,
                                   const EmbeddingReceiveItem& item) {
  return EmbeddingReceiveSource{.endpoint = std::move(endpoint),
                                .mm_item_index = item.mm_item_index,
                                .mm_hash = item.mm_hash,
                                .rows = item.rows};
}

std::shared_ptr<const SourceList> make_sources(
    std::initializer_list<EmbeddingReceiveSource> sources) {
  return std::make_shared<const SourceList>(sources);
}

struct PrepareCall {
  std::string uid;
  int64_t deadline;
  std::vector<EmbeddingReceiveItem> items;
};

struct FinishCall {
  std::string uid;
  int64_t deadline;
  std::vector<uint32_t> not_written_items;
};

class ReceiveWorker final : public WorkerClient {
 public:
  explicit ReceiveWorker(uint32_t rank, bool lose_prepare_reply = false)
      : rank_(rank), lose_prepare_reply_(lose_prepare_reply) {}

  folly::SemiFuture<EmbeddingReceivePreparation>
  prepare_embedding_receive_async(
      const std::string& request_uid,
      const std::string& /*attach_id*/,
      int64_t late_prepare_fence_unix_ms,
      const std::vector<EmbeddingReceiveItem>& items) override {
    prepared.set_value({request_uid, late_prepare_fence_unix_ms, items});
    if (lose_prepare_reply_) {
      return folly::makeSemiFuture(proto_to_embedding_receive_preparation({}));
    }
    EmbeddingReceivePreparation result{
        .targets = {{.rank = rank_,
                     .address = RegisteredSlabPool::kAlignment,
                     .length = 16,
                     .endpoint = "127.0.0.1:19001"}}};
    return folly::makeSemiFuture(std::move(result));
  }

  folly::SemiFuture<std::vector<EmbeddingTargetAck>>
  report_embedding_delivery_async(
      const std::vector<EmbeddingTargetReport>& reports) override {
    std::vector<EmbeddingTargetAck> acks;
    acks.reserve(reports.size());
    for (const auto& report : reports) {
      EXPECT_EQ(report.rank, rank_);
      acks.emplace_back(
          EmbeddingTargetAck{report.identity, rank_, report.write_state});
    }
    return folly::makeSemiFuture(std::move(acks));
  }

  folly::SemiFuture<bool> finish_embedding_receive_async(
      const std::string& uid,
      int64_t deadline,
      const std::vector<uint32_t>& not_written_items) override {
    finishes_.emplace_back(FinishCall{uid, deadline, not_written_items});
    if (lose_prepare_reply_ && finishes_.size() == 1) {
      return folly::makeSemiFuture(false);
    }
    finished.set_value(std::move(finishes_));
    return folly::makeSemiFuture(true);
  }

  std::promise<PrepareCall> prepared;
  std::promise<std::vector<FinishCall>> finished;

 private:
  const uint32_t rank_;
  const bool lose_prepare_reply_;
  std::vector<FinishCall> finishes_;
};

class AcceptServer final : public proto::EmbeddingControlService {
 public:
  void AcceptEmbeddingDelivery(
      google::protobuf::RpcController* /*controller*/,
      const proto::AcceptEmbeddingDeliveryRequest* request,
      proto::AcceptEmbeddingDeliveryResponse* response,
      google::protobuf::Closure* done) override {
    auto plan = proto_to_embedding_delivery_plan(request->plan());
    response->set_code(plan ? proto::EMBEDDING_ACCEPT_CODE_ACCEPTED
                            : proto::EMBEDDING_ACCEPT_CODE_REJECTED);
    accepted.set_value(std::move(plan));
    done->Run();
  }

  std::promise<std::optional<EmbeddingDeliveryPlan>> accepted;
};

TEST(EmbeddingReceiveCoordinatorTest, PreparesAcceptsReportsAndFinishes) {
  AcceptServer service;
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  auto accepted = service.accepted.get_future();

  auto first = std::make_shared<ReceiveWorker>(0);
  auto second = std::make_shared<ReceiveWorker>(1);
  auto first_finish = first->finished.get_future();
  auto second_finish = second->finished.get_future();
  EmbeddingReceiveCoordinator coordinator(/*dp_size=*/1,
                                          /*local_tp_size=*/2,
                                          {first, second},
                                          kReportEndpoint,
                                          kReceiveTimeout,
                                          kTimeout);
  auto state = coordinator.start(
      kRequest,
      kAttach,
      /*dp_rank=*/0,
      EmbeddingReceiveRequest{
          .sources = make_sources({make_source(
              butil::endpoint2str(server.listen_address()).c_str(), kItem)})});

  ASSERT_EQ(accepted.wait_for(kTimeout), std::future_status::ready);
  const auto plan = accepted.get();
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->identity, (EmbeddingDeliveryIdentity{kRequest, 7}));
  EXPECT_EQ(plan->report_endpoint, kReportEndpoint);
  EXPECT_GT(plan->remaining_budget, std::chrono::minutes(2));
  ASSERT_EQ(plan->targets.size(), 2u);
  EXPECT_EQ(plan->targets[0].rank, 0u);
  EXPECT_EQ(plan->targets[1].rank, 1u);
  EXPECT_FALSE(state->can_admit());

  std::vector<EmbeddingTargetReport> reports{
      {plan->identity, 0, EmbeddingTargetWriteState::SUCCEEDED},
      {plan->identity, 1, EmbeddingTargetWriteState::SUCCEEDED}};
  auto reported =
      std::make_shared<std::promise<std::vector<EmbeddingTargetAck>>>();
  auto acks = reported->get_future();
  coordinator.report_async(std::move(reports), [reported](auto result) {
    reported->set_value(std::move(result));
  });
  ASSERT_EQ(acks.wait_for(kTimeout), std::future_status::ready);
  EXPECT_EQ(acks.get().size(), 2u);
  ASSERT_TRUE(test::await_transfer([&] { return state->can_admit(); }));

  state->request_release();
  ASSERT_EQ(first_finish.wait_for(kTimeout), std::future_status::ready);
  ASSERT_EQ(second_finish.wait_for(kTimeout), std::future_status::ready);
  for (const auto& calls : {first_finish.get(), second_finish.get()}) {
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls.front().uid, kRequest);
    EXPECT_TRUE(calls.front().not_written_items.empty());
  }
}

TEST(EmbeddingReceiveCoordinatorTest,
     CancellationBeforeStartFencesLateReceives) {
  auto worker = std::make_shared<ReceiveWorker>(0);
  auto prepared = worker->prepared.get_future();
  EmbeddingReceiveCoordinator coordinator(
      1, 1, {worker}, kReportEndpoint, kReceiveTimeout, kTimeout);
  const int64_t expiry = absl::ToUnixMillis(absl::Now() + absl::Minutes(1));
  ASSERT_TRUE(coordinator.cancel_receive(kRequest, expiry));
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto state = coordinator.start(
        kRequest,
        kAttach,
        0,
        EmbeddingReceiveRequest{
            .sources = make_sources({make_source("127.0.0.1:1", kItem)})});
    ASSERT_TRUE(
        test::await_transfer([&] { return state->failure().has_value(); }));
    EXPECT_EQ(state->failure()->code(), StatusCode::CANCELLED);
  }
  EXPECT_EQ(prepared.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);
}

TEST(EmbeddingReceiveCoordinatorTest, ReceiveExpiresWhileWaitingForEncoder) {
  AcceptServer service;
  brpc::Server server;
  ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
  ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
  auto accepted = service.accepted.get_future();
  auto worker = std::make_shared<ReceiveWorker>(0);
  auto finish = worker->finished.get_future();
  EmbeddingReceiveCoordinator coordinator(1,
                                          1,
                                          {worker},
                                          kReportEndpoint,
                                          std::chrono::milliseconds(500),
                                          kTimeout);
  auto state = coordinator.start(
      kRequest,
      kAttach,
      0,
      EmbeddingReceiveRequest{
          .sources = make_sources({make_source(
              butil::endpoint2str(server.listen_address()).c_str(), kItem)})});
  ASSERT_EQ(accepted.wait_for(kTimeout), std::future_status::ready);
  ASSERT_TRUE(accepted.get());
  ASSERT_EQ(finish.wait_for(kTimeout), std::future_status::ready);
  ASSERT_TRUE(state->failure());
  EXPECT_EQ(state->failure()->code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_TRUE(finish.get().front().not_written_items.empty());
}

TEST(EmbeddingReceiveCoordinatorTest, LostPrepareReplyRetriesFinish) {
  auto worker = std::make_shared<ReceiveWorker>(0, /*lose_prepare_reply=*/true);
  auto prepared = worker->prepared.get_future();
  auto finished = worker->finished.get_future();
  EmbeddingReceiveCoordinator coordinator(/*dp_size=*/1,
                                          /*local_tp_size=*/1,
                                          {worker},
                                          kReportEndpoint,
                                          kReceiveTimeout,
                                          kTimeout);
  const auto state = coordinator.start(
      kRequest,
      kAttach,
      /*dp_rank=*/0,
      EmbeddingReceiveRequest{
          .sources = make_sources({make_source("127.0.0.1:1", kItem)})});

  ASSERT_EQ(prepared.wait_for(kTimeout), std::future_status::ready);
  const auto prepare = prepared.get();
  EXPECT_EQ(prepare.uid, kRequest);
  ASSERT_EQ(prepare.items.size(), 1u);
  const auto& descriptor = prepare.items.front();
  EXPECT_EQ(descriptor.mm_item_index, kItem.mm_item_index);
  EXPECT_EQ(descriptor.mm_hash, kItem.mm_hash);
  EXPECT_EQ(descriptor.rows, kItem.rows);
  ASSERT_EQ(finished.wait_for(kTimeout), std::future_status::ready);
  const auto calls = finished.get();
  ASSERT_EQ(calls.size(), 2u);
  for (const auto& finish : calls) {
    EXPECT_EQ(finish.uid, prepare.uid);
    EXPECT_EQ(finish.deadline, prepare.deadline);
    EXPECT_EQ(finish.not_written_items, std::vector<uint32_t>{7});
  }
  const auto failure = state->failure();
  ASSERT_TRUE(failure);
  EXPECT_EQ(failure->code(), StatusCode::UNAVAILABLE);
  EXPECT_FALSE(state->can_admit());
}

TEST(EmbeddingReceiveCoordinatorTest, RejectsWorkersBeyondTpLayout) {
  auto first = std::make_shared<ReceiveWorker>(0);
  auto second = std::make_shared<ReceiveWorker>(1);
  // A CP-widened DP group prepares more workers than the coordinator's
  // DP x TP indexing covers, so the layout must fail fast instead of
  // preparing another group's ranks.
  EXPECT_DEATH(EmbeddingReceiveCoordinator(/*dp_size=*/1,
                                           /*local_tp_size=*/1,
                                           {first, second},
                                           kReportEndpoint,
                                           kReceiveTimeout,
                                           kTimeout),
               "exactly one worker per DP x TP rank");
}

}  // namespace
}  // namespace xllm
