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

#include <absl/time/time.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/batch.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/request/request.h"
#include "core/framework/request/request_state.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/scheduler/async_response_processor.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/scheduler_test_adapter.h"

namespace xllm {
namespace {

class FakeTokenizer final : public Tokenizer {
 public:
  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* /*ids*/,
              bool /*add_special_tokens*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string decode(const Slice<int32_t>& /*ids*/,
                     bool /*skip_special_tokens*/) const override {
    return "";
  }

  std::optional<int32_t> token_to_id(
      const std::string_view& /*token*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string id_to_token(int32_t /*id*/) const override { NOT_IMPLEMENTED(); }

  size_t vocab_size() const override { NOT_IMPLEMENTED(); }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>();
  }
};

// Keep real allocation and eviction; model a backend that permits Host restore.
class RestoreBlockManager final : public BlockManagerPool {
 public:
  using BlockManagerPool::BlockManagerPool;
  bool supports_host_cache_restore() const override { return true; }
  bool has_pending_async_block_release() const override {
    return pending_release_.load();
  }
  void set_pending_release(bool pending) { pending_release_.store(pending); }
  bool allocate(Sequence* sequence, size_t num_tokens) override {
    if (sequence == fail_allocate_for_) {
      return false;
    }
    return BlockManagerPool::allocate(sequence, num_tokens);
  }
  void fail_allocate_for(Sequence* sequence) { fail_allocate_for_ = sequence; }

 private:
  std::atomic<bool> pending_release_{false};
  Sequence* fail_allocate_for_ = nullptr;
};

// Stop inside allocation so admission overlaps a scheduler operation while
// retaining real block allocation and rollback behavior.
class GatedAdmissionPool final : public BlockManagerPool {
 public:
  explicit GatedAdmissionPool(const Options& options)
      : BlockManagerPool(options),
        release_(release_promise_.get_future().share()) {}

  bool try_allocate(Sequence* sequence) override {
    if (allocation_calls_.fetch_add(1) == 0) {
      entered_.set_value();
      release_.wait();
    }
    return BlockManagerPool::try_allocate(sequence);
  }

  std::future<void> entered() { return entered_.get_future(); }
  void release() { release_promise_.set_value(); }
  int32_t allocation_calls() const { return allocation_calls_.load(); }

 private:
  std::atomic<int32_t> allocation_calls_{0};
  std::promise<void> entered_;
  std::promise<void> release_promise_;
  std::shared_future<void> release_;
};

class FakeEngine final : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             int32_t speculative_tokens,
             int32_t dp_size) {
    BlockManagerPool::Options options;
    options.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true)
        .num_speculative_tokens(static_cast<uint32_t>(speculative_tokens));
    options.kv_block_size(block_size);
    options.block_pools()[BlockType::KV] = static_cast<uint32_t>(num_blocks);
    if (speculative_tokens > 0) {
      options.block_pools()[BlockType::EMBEDDING] =
          static_cast<uint32_t>(num_blocks);
    }
    block_manager_ =
        std::make_unique<RestoreBlockManager>(options.dp_size(dp_size));
    model_args_.num_speculative_tokens(speculative_tokens);
  }
  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }
  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }
  const Tokenizer* tokenizer() const override { return &tokenizer_; }
  RestoreBlockManager* block_manager_pool() const override {
    return block_manager_.get();
  }
  const ModelArgs& model_args() const override { return model_args_; }
  const TokenizerArgs& tokenizer_args() const override { NOT_IMPLEMENTED(); }
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }
  bool init() override { return true; }
  bool pull_kv_blocks(int32_t /*src_dp_size*/,
                      int32_t /*src_dp_rank*/,
                      const std::vector<uint64_t>& /*src_cluster_ids*/,
                      const std::vector<std::string>& /*src_addrs*/,
                      int32_t /*dst_dp_rank*/,
                      const std::vector<KVTransferMapping>& /*mappings*/,
                      const std::string& rpc_attempt_id) override {
    return pull ? pull() : true;
  }
  std::function<bool()> pull;

 private:
  FakeTokenizer tokenizer_;
  std::unique_ptr<RestoreBlockManager> block_manager_;
  ModelArgs model_args_;
};

class TestDisaggPDScheduler final
    : public scheduler_test::SchedulerAdapter<DisaggPDScheduler> {
 public:
  TestDisaggPDScheduler(Engine* engine, const Options& options)
      : scheduler_test::SchedulerAdapter<DisaggPDScheduler>(
            engine,
            options,
            /*start_services=*/false) {}

  void wait_for_responses() { response_processor_->wait_completion(); }
};

DisaggPDScheduler::Options make_decode_options() {
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_seqs_per_batch(4);
  return options;
}

std::shared_ptr<Request> make_request(
    const std::vector<int32_t>& prompt_token_ids,
    const std::string& req_id = "req") {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  stopping_checker.set_max_context_len(64);
  stopping_checker.set_ignore_eos(true);

  RequestState state("prompt",
                     prompt_token_ids,
                     sampling_param,
                     scheduler_param,
                     stopping_checker,
                     prompt_token_ids.size() + 8,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);

  return std::make_shared<Request>(req_id,
                                   "x-request-id",
                                   "x-request-time",
                                   std::move(state),
                                   "service-req");
}

class DecodeAdmissionConcurrencyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    BlockManagerPool::Options options;
    options.num_blocks(7).kv_block_size(2).enable_prefix_cache(false);
    pool_ = std::make_unique<GatedAdmissionPool>(options);
    admission_ = std::make_unique<DecodeAdmission>(
        pool_.get(),
        DecodeAdmission::Options{.dp_size = 1,
                                 .reserved_tokens_per_request = 4});
  }

  std::unique_ptr<GatedAdmissionPool> pool_;
  std::unique_ptr<DecodeAdmission> admission_;
};

TEST_F(DecodeAdmissionConcurrencyTest, PublishKeepsConcurrentAdmissionReserve) {
  auto request = make_request({1, 2});
  request->sequences()[0]->set_dp_rank(0);
  auto entered = pool_->entered();
  auto admit = std::async(std::launch::async,
                          [&] { return admission_->admit(request); });
  const std::future_status entered_status =
      entered.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(entered_status, std::future_status::ready);
  DecodeRankLoad load{.reserved_blocks = {0}, .num_requests = {0}};
  std::promise<void> publishing;
  auto publishing_started = publishing.get_future();
  auto publish = std::async(std::launch::async, [&] {
    publishing.set_value();
    admission_->publish(load);
  });
  publishing_started.wait();
  EXPECT_EQ(publish.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  pool_->release();
  EXPECT_EQ(admit.get(), DecodeAdmissionResult::ADMITTED);
  publish.get();

  // A stale scheduler snapshot must retain the concurrent pending reserve.
  auto too_large = make_request({11, 12, 13, 14, 15, 16});
  too_large->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(too_large), DecodeAdmissionResult::RETRY_LATER);
  too_large->sequences()[0]->reset();
  EXPECT_EQ(pool_->num_used_blocks()[0], 1u);

  // Scheduler ownership replaces the pending reserve instead of adding it.
  load.reserved_blocks[0] = 1;
  load.num_requests[0] = 1;
  load.requests.insert(request.get());
  admission_->publish(load);
  auto fits = make_request({21, 22, 23, 24});
  fits->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(fits), DecodeAdmissionResult::ADMITTED);
  fits->sequences()[0]->reset();
  request->sequences()[0]->reset();
}

TEST_F(DecodeAdmissionConcurrencyTest,
       PauseWaitsForAllocationAndBlocksArrivals) {
  auto request = make_request({1, 2});
  request->sequences()[0]->set_dp_rank(0);
  auto entered = pool_->entered();
  auto admit = std::async(std::launch::async,
                          [&] { return admission_->admit(request); });
  const std::future_status entered_status =
      entered.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(entered_status, std::future_status::ready);
  std::promise<void> pausing;
  auto pausing_started = pausing.get_future();
  auto pause = std::async(std::launch::async, [&] {
    pausing.set_value();
    admission_->pause();
  });
  pausing_started.wait();
  EXPECT_EQ(pause.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  pool_->release();
  EXPECT_EQ(admit.get(), DecodeAdmissionResult::ADMITTED);
  pause.get();

  auto probe = make_request({11, 12});
  probe->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(admission_->admit(probe), DecodeAdmissionResult::RETRY_LATER);
  EXPECT_EQ(pool_->allocation_calls(), 1);
  EXPECT_EQ(pool_->num_used_blocks()[0], 1u);
  probe->sequences()[0]->reset();
  request->sequences()[0]->reset();
  admission_->reopen();
  EXPECT_EQ(admission_->admit(probe), DecodeAdmissionResult::ADMITTED);
  probe->sequences()[0]->reset();
}

template <typename T>
class RestoreConfigGuard final {
 public:
  RestoreConfigGuard(T& value, T replacement) : value_(value), saved_(value) {
    value_ = std::move(replacement);
  }
  ~RestoreConfigGuard() { value_ = std::move(saved_); }

 private:
  T& value_;
  T saved_;
};

class PDDecodeSchedulerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  }

  void init_scheduler(int32_t block_size,
                      int32_t speculative_tokens,
                      int32_t num_blocks = 5,
                      const std::string& strategy = "fcfs") {
    scheduler_.reset();
    engine_.reset();
    speculative_tokens_ = speculative_tokens;
    engine_ = std::make_unique<FakeEngine>(num_blocks,
                                           block_size,
                                           speculative_tokens,
                                           /*dp_size=*/2);
    auto options = make_decode_options();
    options.priority_strategy(strategy)
        .enable_chunked_prefill(true)
        .dp_size(2)
        .num_speculative_tokens(speculative_tokens)
        .max_tokens_per_batch(std::max(block_size, speculative_tokens + 1))
        .max_tokens_per_chunk_for_prefill(block_size);
    scheduler_ =
        std::make_unique<TestDisaggPDScheduler>(engine_.get(), options);
  }

  std::shared_ptr<Request> reserve(const std::string& id,
                                   int32_t rank,
                                   const std::vector<int32_t>& tokens) {
    auto request = make_request(tokens, id);
    request->state().pd_reservation_id = id + "-reservation";
    request->state().output_func = [](const RequestOutput&) { return true; };
    request->sequences()[0]->set_dp_rank(rank);
    EXPECT_EQ(scheduler_->try_admit(request), DecodeAdmissionResult::ADMITTED);
    EXPECT_TRUE(scheduler_->decode_schedule(request, "prefill"));
    return request;
  }

  bool deliver(const std::shared_ptr<Request>& request,
               const std::string& mode = "PUSH") {
    return scheduler_->decode_recv_first_generation(
        request->request_id(),
        /*token_id=*/9,
        /*has_logprob=*/false,
        /*logprob=*/0.0f,
        /*time_to_first_token_latency_seconds=*/0.0,
        /*upstream_elapsed_seconds=*/0.0,
        /*top_tokens=*/{},
        /*top_logprobs=*/{},
        /*kv_cache_transfer_mode=*/mode,
        /*src_cluster_ids=*/{},
        /*src_addrs=*/{},
        /*source_mappings=*/{},
        /*src_dp_size=*/2,
        /*src_dp_rank=*/0,
        /*prefill_text_withheld=*/false,
        speculative_tokens_ > 0 ? torch::zeros({1, 2}) : torch::Tensor());
  }

  int32_t speculative_tokens_ = 0;
  RestoreConfigGuard<std::string> algorithm_{
      SpeculativeConfig::get_instance().speculative_algorithm(),
      "MTP"};
  RestoreConfigGuard<bool> prefix_{
      KVCacheConfig::get_instance().enable_prefix_cache(),
      true};
  RestoreConfigGuard<bool> mix_{
      SchedulerConfig::get_instance().enable_mix_batch(),
      false};
  // Tiny block pools exercise the reserve only when explicitly configured.
  RestoreConfigGuard<int32_t> reserve_{
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
      0};
  std::unique_ptr<FakeEngine> engine_;
  std::unique_ptr<TestDisaggPDScheduler> scheduler_;
};

using Replies = std::vector<RequestOutput>;

std::shared_ptr<Replies> capture_replies(Request& request) {
  auto replies = std::make_shared<Replies>();
  request.state().output_func = [replies](const RequestOutput& reply) {
    replies->emplace_back(reply);
    return true;
  };
  return replies;
}

void expect_failed(Request& victim, const Replies& replies) {
  ASSERT_EQ(replies.size(), 1u);
  ASSERT_TRUE(replies.front().status.has_value());
  EXPECT_EQ(replies.front().status->code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(replies.front().status->reason(),
            FailureReason::TEMPORARY_OVERLOAD);
  EXPECT_EQ(replies.front().service_request_id, victim.service_request_id());
  EXPECT_FALSE(victim.preempted());
  EXPECT_FALSE(victim.sequences().front()->has_any_blocks());
}

TEST_F(PDDecodeSchedulerTest, UnifiedEvictionDoesNotRequeue) {
  SchedulerConfig::get_instance().enable_mix_batch(true);
  init_scheduler(/*block_size=*/2,
                 /*speculative_tokens=*/0,
                 /*num_blocks=*/5,
                 "multi_slo_and_prio");
  auto first = reserve("first", /*rank=*/0, {1, 2, 3, 4});
  auto victim = reserve("victim", /*rank=*/0, {5, 6, 7, 8});
  first->state().scheduler_param.tpot_slo_ms = 10000;
  victim->state().scheduler_param.tpot_slo_ms = 20000;
  auto replies = capture_replies(*victim);
  ASSERT_TRUE(deliver(first));
  ASSERT_TRUE(deliver(victim));
  ASSERT_EQ(scheduler_->prepare()[0].size(), 1u);
  first->set_cancel();
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_EQ(scheduler_->get_waiting_requests_num(), 0u);
  scheduler_->wait_for_responses();
  expect_failed(*victim, *replies);
}

TEST_F(PDDecodeSchedulerTest, BeamAllocationFailureTerminatesRequest) {
  auto victim = reserve("beam", /*rank=*/0, {5, 6, 7, 8});
  auto replies = capture_replies(*victim);
  victim->state().sampling_param.beam_width = 2;
  ASSERT_TRUE(deliver(victim));
  engine_->block_manager_pool()->fail_allocate_for(
      victim->sequences().front().get());
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_TRUE(scheduler_->prepare()[0].empty());
  EXPECT_EQ(scheduler_->get_waiting_requests_num(), 0u);
  scheduler_->wait_for_responses();
  expect_failed(*victim, *replies);
}

TEST_F(PDDecodeSchedulerTest, FailedAdmissionHandoffReleasesBlocks) {
  auto reservation = reserve("reservation", /*rank=*/1, {11, 12});
  auto duplicate = make_request({21, 22}, "reservation");
  duplicate->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(duplicate), DecodeAdmissionResult::ADMITTED);
  EXPECT_FALSE(scheduler_->decode_schedule(duplicate, "prefill"));
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[1], 1u);
  EXPECT_TRUE(scheduler_->release_reservation(
      reservation->request_id(), reservation->state().pd_reservation_id));
}

TEST_F(PDDecodeSchedulerTest, DecodeReserveGatesAdmission) {
  for (int32_t reserved_tokens : {0, 8}) {
    RestoreConfigGuard<int32_t> reserve_guard(
        SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
        reserved_tokens);
    init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
    auto first = reserve("first", /*rank=*/0, {1, 2, 3, 4});
    ASSERT_TRUE(deliver(first));
    ASSERT_EQ(scheduler_->prepare()[0].size(), 1u);
    const auto used = engine_->block_manager_pool()->num_used_blocks();

    // Rank 0 has 1 free block. With the reserve, `first` keeps 2 blocks to
    // finish its 3 remaining tokens, so a 1-block arrival must retry later.
    auto probe = make_request({21, 22}, "probe");
    probe->sequences()[0]->set_dp_rank(0);
    const DecodeAdmissionResult admission = scheduler_->try_admit(probe);
    EXPECT_EQ(admission,
              reserved_tokens == 0 ? DecodeAdmissionResult::ADMITTED
                                   : DecodeAdmissionResult::RETRY_LATER)
        << "reserved_tokens=" << reserved_tokens;
    if (admission == DecodeAdmissionResult::ADMITTED) {
      probe->sequences()[0]->reset();
    }
    EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks(), used);
    first->set_cancel();
    scheduler_->prepare();
  }
}

TEST_F(PDDecodeSchedulerTest, ReservationsCountTowardDecodeReserve) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  // Registered but not yet delivered: holds 1 block and, as the first request
  // on its rank, keeps 1 more for its next decode step.
  auto accepted = reserve("accepted", /*rank=*/1, {11, 12});
  scheduler_->prepare();
  auto probe = make_request({21, 22}, "probe");
  probe->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::RETRY_LATER);
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[1], 1u);
  EXPECT_TRUE(scheduler_->release_reservation(
      accepted->request_id(), accepted->state().pd_reservation_id));
}

TEST_F(PDDecodeSchedulerTest, AdmittedRequestKeepsReserveUntilScheduled) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/0);
  // Admitted but not yet handed to the scheduler: a publish in between must
  // not drop its reserve.
  auto admitted = make_request({11, 12}, "admitted");
  admitted->sequences()[0]->set_dp_rank(1);
  ASSERT_EQ(scheduler_->try_admit(admitted), DecodeAdmissionResult::ADMITTED);
  scheduler_->prepare();
  auto probe = make_request({21, 22}, "probe");
  probe->sequences()[0]->set_dp_rank(1);
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::RETRY_LATER);

  // Once the admitted request is dropped, its reserve goes with it.
  admitted->sequences()[0]->reset();
  admitted.reset();
  scheduler_->prepare();
  EXPECT_EQ(scheduler_->try_admit(probe), DecodeAdmissionResult::ADMITTED);
  probe->sequences()[0]->reset();
}

TEST_F(PDDecodeSchedulerTest, IdleRankKeepsRoomForNextMtpStep) {
  RestoreConfigGuard<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 8);
  init_scheduler(/*block_size=*/2, /*speculative_tokens=*/3);
  // 8 prompt tokens fill the 4 usable blocks, leaving none for the sampled
  // token and the 3 speculative tokens of the first decode step.
  auto full = make_request(std::vector<int32_t>(8, 1), "full");
  full->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(scheduler_->try_admit(full), DecodeAdmissionResult::RETRY_LATER);
  EXPECT_EQ(engine_->block_manager_pool()->num_used_blocks()[0], 0u);

  auto fits = make_request(std::vector<int32_t>(4, 1), "fits");
  fits->sequences()[0]->set_dp_rank(0);
  EXPECT_EQ(scheduler_->try_admit(fits), DecodeAdmissionResult::ADMITTED);
  fits->sequences()[0]->reset();
}

}  // namespace
}  // namespace xllm
