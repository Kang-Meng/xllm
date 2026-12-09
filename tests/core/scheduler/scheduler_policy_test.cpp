/* Copyright 2025-2026 The xLLM Authors.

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

#include "scheduler/scheduler_policy.h"

#include <absl/time/clock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "api_service/call.h"
#include "common/metrics.h"
#include "core/framework/batch/decode_input_builder.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/speculative/mtp_async_input_builder.h"
#include "core/scheduler/async_response_processor.h"
#include "core/scheduler/scheduler_test_adapter.h"
#include "distributed_runtime/engine.h"
#include "framework/batch/batch_input_builder.h"
#include "framework/block/block_manager_pool.h"
#include "framework/model/model_args.h"
#include "runtime/forward_params.h"
#include "scheduler/linear_prefix_admission_policy.h"
#include "util/utils.h"

namespace xllm {

namespace {

MMData chunk_media(int32_t offset, uint32_t mm_item_index) {
  MMDataItem item(MMType::IMAGE, MMDict{});
  item.mutable_state().mutable_token_pos() = {offset, 1};
  item.mutable_state().mutable_mm_item_index() = mm_item_index;
  item.mutable_state().mutable_mm_token_mask() = torch::ones({1}, torch::kBool);
  return MMData(MMType::IMAGE, MMItemVec{item});
}

class FakeTokenizer : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens) const {
    NOT_IMPLEMENTED();
  }
  std::string decode(const Slice<int32_t>& ids,
                     bool skip_special_tokens) const {
    NOT_IMPLEMENTED();
  }
  std::optional<int32_t> token_to_id(const std::string_view& token) const {
    NOT_IMPLEMENTED();
  }
  std::string id_to_token(int32_t id) const { NOT_IMPLEMENTED(); }
  size_t vocab_size() const { NOT_IMPLEMENTED(); }
  std::unique_ptr<Tokenizer> clone() const {
    return std::make_unique<FakeTokenizer>();
  }
};

class FakeEngine : public Engine {
 public:
  FakeEngine(int32_t num_blocks,
             int32_t block_size,
             bool enable_prefix_cache = false,
             bool enable_linear_attention = false,
             int32_t speculative_tokens = 0,
             int32_t dp_size = 1) {
    BlockManagerPool::Options opt;
    opt.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .enable_prefix_cache(enable_prefix_cache)
        .num_speculative_tokens(static_cast<uint32_t>(speculative_tokens));
    opt.kv_block_size(block_size);
    opt.block_pools()[BlockType::KV] = static_cast<uint32_t>(num_blocks);
    if (speculative_tokens > 0) {
      opt.block_pools()[BlockType::EMBEDDING] = 1024;
    }
    if (enable_linear_attention) {
      opt.block_pools()[BlockType::LINEAR] = 64;
      model_args_.layer_types({"linear_attention"});
    }
    fake_tokenizer_ = std::make_unique<FakeTokenizer>();
    fake_block_manager_ =
        std::make_unique<BlockManagerPool>(opt.dp_size(dp_size));
  }
  ForwardOutput step(std::vector<Batch>& batch) { return {}; }
  void update_last_step_result(std::vector<Batch>& batch) { NOT_IMPLEMENTED(); }
  const Tokenizer* tokenizer() const { return fake_tokenizer_.get(); }
  BlockManagerPool* block_manager_pool() const {
    return fake_block_manager_.get();
  }
  const ModelArgs& model_args() const override { return model_args_; }
  const TokenizerArgs& tokenizer_args() const { NOT_IMPLEMENTED(); }
  std::vector<int64_t> get_active_activation_memory() const { return {0}; }
  bool init() override { return true; }

 private:
  std::unique_ptr<Tokenizer> fake_tokenizer_;
  std::unique_ptr<BlockManagerPool> fake_block_manager_;
  ModelArgs model_args_;
};

class RetryRestoreBlockManagerPool final : public BlockManagerPool {
 public:
  RetryRestoreBlockManagerPool() : BlockManagerPool(make_options()) {}

  bool allocate(Sequence* sequence, size_t num_tokens) override {
    allocate_targets_.emplace_back(num_tokens);
    if (allocate_targets_.size() == 1) {
      sequence->host_kv_state().reset();
      return false;
    }
    return true;
  }

  void allocate_shared(Sequence* sequence) override {
    ++allocate_shared_calls_;
    sequence->host_kv_state().set_prefix_cache_matched();
    sequence->host_kv_state().set_kv_cache_tokens_num(32768);
  }

  const std::vector<size_t>& allocate_targets() const {
    return allocate_targets_;
  }

  bool needs_shared_reprobe(Sequence* sequence) const override {
    return !sequence->host_kv_state().prefix_cache_matched();
  }

  bool supports_host_cache_restore() const override { return true; }

  int32_t allocate_shared_calls() const { return allocate_shared_calls_; }

 private:
  static BlockManagerPool::Options make_options() {
    BlockManagerPool::Options options;
    options.num_blocks(512);
    options.kv_block_size(128);
    options.enable_prefix_cache_ = true;
    return options;
  }

  std::vector<size_t> allocate_targets_;
  int32_t allocate_shared_calls_ = 0;
};

class PendingReleaseBlockManagerPool final : public BlockManagerPool {
 public:
  PendingReleaseBlockManagerPool() : BlockManagerPool(make_options()) {}

  bool allocate(Sequence* /*sequence*/, size_t /*num_tokens*/) override {
    ++allocate_calls_;
    return false;
  }

  void allocate_shared(Sequence* sequence) override {
    sequence->kv_state().set_prefix_cache_matched();
  }

  bool has_pending_async_block_release() const override { return true; }

  int32_t allocate_calls() const { return allocate_calls_; }

 private:
  static BlockManagerPool::Options make_options() {
    BlockManagerPool::Options options;
    options.num_blocks(256);
    options.kv_block_size(128);
    options.enable_prefix_cache_ = true;
    return options;
  }

  int32_t allocate_calls_ = 0;
};

class RestoreWaitingBlockManagerPool final : public BlockManagerPool {
 public:
  RestoreWaitingBlockManagerPool() : BlockManagerPool(make_options()) {}

  bool allocate(Sequence* /*sequence*/, size_t /*num_tokens*/) override {
    ++allocate_calls_;
    return !pending_async_release_;
  }

  void allocate_shared(Sequence* sequence) override {
    ++allocate_shared_calls_;
    sequence->kv_state().set_prefix_cache_matched();
  }

  bool has_pending_async_block_release() const override {
    return pending_async_release_;
  }

  void set_pending_async_release(bool pending) {
    pending_async_release_ = pending;
  }

  int32_t allocate_calls() const { return allocate_calls_; }

  int32_t allocate_shared_calls() const { return allocate_shared_calls_; }

 private:
  static BlockManagerPool::Options make_options() {
    BlockManagerPool::Options options;
    options.num_blocks(256);
    options.kv_block_size(128);
    options.enable_prefix_cache_ = true;
    return options;
  }

  bool pending_async_release_ = true;
  int32_t allocate_calls_ = 0;
  int32_t allocate_shared_calls_ = 0;
};

class DecodeVictimBlockManagerPool final : public BlockManagerPool {
 public:
  DecodeVictimBlockManagerPool() : BlockManagerPool(make_options()) {}

  bool allocate(Sequence* /*sequence*/, size_t /*num_tokens*/) override {
    return false;
  }

  bool supports_host_cache_restore() const override { return true; }

  void deallocate(Request* request) override {
    BlockManagerPool::deallocate(request);
    pending_async_release_ = true;
  }

  bool has_pending_async_block_release() const override {
    return pending_async_release_;
  }

  void complete_async_release() { pending_async_release_ = false; }

 private:
  static BlockManagerPool::Options make_options() {
    BlockManagerPool::Options options;
    options.num_blocks(256);
    options.kv_block_size(128);
    options.enable_prefix_cache_ = true;
    return options;
  }

  bool pending_async_release_ = false;
};

class RestorePriorityBlockManagerPool final : public BlockManagerPool {
 public:
  RestorePriorityBlockManagerPool() : BlockManagerPool(make_options()) {}

  void set_sequences(Sequence* blocked, Sequence* victim) {
    blocked_ = blocked;
    victim_ = victim;
  }

  bool allocate(Sequence* sequence, size_t /*num_tokens*/) override {
    if (sequence == blocked_) {
      if (free_blocks_ < kBlockedGrowthBlocks) {
        return false;
      }
      free_blocks_ -= kBlockedGrowthBlocks;
      return true;
    }
    if (sequence == victim_) {
      if (free_blocks_ < kVictimRestoreBlocks) {
        return false;
      }
      free_blocks_ -= kVictimRestoreBlocks;
      return true;
    }
    return false;
  }

  void allocate_shared(Sequence* sequence) override {
    if (sequence != victim_) {
      return;
    }
    CHECK_GT(sequence->num_tokens(), 0u);
    sequence->kv_state().set_prefix_cache_matched();
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens() - 1);
  }

  bool supports_host_cache_restore() const override { return true; }

  void deallocate(Request* request) override {
    BlockManagerPool::deallocate(request);
    pending_async_release_ = true;
  }

  bool has_pending_async_block_release() const override {
    return pending_async_release_;
  }

  void complete_release() {
    pending_async_release_ = false;
    free_blocks_ = kVictimRestoreBlocks;
  }

 private:
  static BlockManagerPool::Options make_options() {
    BlockManagerPool::Options options;
    options.num_blocks(10);
    options.kv_block_size(128);
    options.enable_prefix_cache_ = true;
    return options;
  }

  static constexpr size_t kBlockedGrowthBlocks = 1;
  static constexpr size_t kVictimRestoreBlocks = 3;
  Sequence* blocked_ = nullptr;
  Sequence* victim_ = nullptr;
  size_t free_blocks_ = 0;
  bool pending_async_release_ = false;
};

class TestUnifiedPolicy final : public UnifiedPolicy {
 public:
  using SchedulerPolicy::allocate_for_prefill;
  using SchedulerPolicy::allocate_shared_blocks_for;
  using SchedulerPolicy::PrefillAllocation;
  using UnifiedPolicy::UnifiedPolicy;
};

template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& value, T new_value) : value_(value), old_(value) {
    value_ = new_value;
  }

  ~ScopedConfigValue() { value_ = old_; }

 private:
  T& value_;
  T old_;
};

ContinuousScheduler::Options create_scheduler_options(
    int32_t max_tokens_per_batch,
    int32_t max_seqs_per_batch,
    int32_t num_speculative_tokens,
    int32_t max_tokens_per_chunk_for_prefill,
    int32_t dp_size,
    const std::string& priority_strategy = "fcfs",
    bool enable_profile_kv_blocks = true,
    bool enable_latency_aware_schedule = false,
    int32_t max_global_ttft_ms = std::numeric_limits<int32_t>::max(),
    int32_t max_global_tpot_ms = std::numeric_limits<int32_t>::max()) {
  ContinuousScheduler::Options opt;
  opt.num_speculative_tokens_ = num_speculative_tokens;
  opt.max_tokens_per_chunk_for_prefill_ = max_tokens_per_chunk_for_prefill;
  opt.max_tokens_per_batch_ = max_tokens_per_batch;
  opt.max_seqs_per_batch_ = max_seqs_per_batch;
  opt.dp_size_ = dp_size;
  opt.priority_strategy_ = priority_strategy;
  opt.enable_profile_kv_blocks_ = enable_profile_kv_blocks;
  opt.enable_latency_aware_schedule_ = enable_latency_aware_schedule;
  opt.max_global_ttft_ms_ = max_global_ttft_ms;
  opt.max_global_tpot_ms_ = max_global_tpot_ms;
  return opt;
}

std::vector<std::shared_ptr<Request>> generate_request(
    const std::vector<int32_t>& prompt_lens,
    const std::vector<int32_t>& max_tokens,
    std::optional<std::vector<bool>> offlines,
    std::optional<std::vector<int32_t>> priorities,
    int32_t max_context_len) {
  std::vector<std::shared_ptr<Request>> requests;
  EXPECT_TRUE(prompt_lens.size() == max_tokens.size());

  size_t batch_size = prompt_lens.size();
  std::vector<bool> offline_vec;
  std::vector<int32_t> priority_vec;
  if (offlines.has_value()) {
    offline_vec = *offlines;
  } else {
    offline_vec = std::vector<bool>(batch_size, false);
  }

  if (priorities.has_value()) {
    priority_vec = priorities.value();
  } else {
    priority_vec = std::vector<int32_t>(
        batch_size, static_cast<int32_t>(RequestPriority::NORMAL));
  }

  for (size_t i = 0; i < batch_size; ++i) {
    std::vector<int32_t> prompt_token_ids;
    prompt_token_ids.resize(prompt_lens[i]);
    RequestSamplingParam sampling_param;
    SchedulerParam scheduler_param;
    scheduler_param.offline = offline_vec[i];
    scheduler_param.priority = static_cast<RequestPriority>(priority_vec[i]);

    StoppingChecker stopping_checker;
    stopping_checker.set_max_generated_tokens(max_tokens[i]);
    stopping_checker.set_max_context_len(max_context_len);
    stopping_checker.set_ignore_eos(true);

    RequestState req_state("x",
                           prompt_token_ids,
                           sampling_param,
                           scheduler_param,
                           stopping_checker,
                           prompt_lens[i] + 30000,
                           1,
                           1,
                           false,
                           false,
                           false,
                           false,
                           false,
                           nullptr,
                           nullptr);

    auto request =
        std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
    requests.emplace_back(request);
  }

  return requests;
}

std::shared_ptr<Request> generate_token_request(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t max_context_len) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  scheduler_param.offline = false;
  scheduler_param.priority = RequestPriority::NORMAL;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  stopping_checker.set_max_context_len(max_context_len);
  stopping_checker.set_ignore_eos(true);

  RequestState req_state("x",
                         prompt_token_ids,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         static_cast<size_t>(max_context_len),
                         1,
                         1,
                         false,
                         false,
                         false,
                         false,
                         false,
                         nullptr,
                         nullptr);
  return std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
}

class LinearPrefixTestScheduler final
    : public scheduler_test::ContinuousSchedulerAdapter {
 public:
  using scheduler_test::ContinuousSchedulerAdapter::ContinuousSchedulerAdapter;

  void plan_request(const std::shared_ptr<Request>& request) {
    if (linear_prefix_admission_policy_ == nullptr) {
      return;
    }
    for (const auto& sequence : request->sequences()) {
      linear_prefix_admission_policy_->plan_checkpoint(sequence.get());
    }
  }

  void clear_test_batch() {
    running_requests_.clear();
    running_sequences_.clear();
    running_sequences_budgets_.clear();
  }
};

bool prefill_prompt(LinearPrefixTestScheduler& scheduler,
                    FakeEngine& engine,
                    const std::vector<int32_t>& tokens,
                    int32_t max_context_len) {
  std::shared_ptr<Request> request =
      generate_token_request(tokens, max_context_len);
  Sequence* sequence = request->sequences().front().get();
  BlockManagerPool* pool = engine.block_manager_pool();
  scheduler.plan_request(request);
  if (!pool->allocate(sequence, tokens.size())) {
    return false;
  }
  sequence->kv_state().set_kv_cache_tokens_num(tokens.size());
  pool->deallocate(sequence);
  return true;
}

class RoutingTestPolicy final : public PrefillFirstPolicy {
 public:
  using PrefillFirstPolicy::PrefillFirstPolicy;
  using SchedulerPolicy::bind_prefill_dp;
  using SchedulerPolicy::mark_dp_running;
  using SchedulerPolicy::mark_dp_waiting;
  using SchedulerPolicy::remove_dp_request;
  using SchedulerPolicy::track_dp_request;
};

class RoutingTestPool final : public BlockManagerPool {
 public:
  RoutingTestPool() : BlockManagerPool(make_options()) {}

  std::vector<double> kv_cache_utilization_per_dp() const override {
    return usage;
  }

  std::vector<PrefixCacheHit> prefix_hit_tokens_per_dp(
      const Sequence& sequence,
      const std::vector<size_t>& ranks) const override {
    auto result = KVCacheManager::prefix_hit_tokens_per_dp(sequence, ranks);
    for (size_t i = 0; i < ranks.size(); ++i) {
      result[i].host_tokens = host_hits.at(ranks[i]);
    }
    return result;
  }

  size_t prefix_hit_tokens(const Sequence&, int32_t rank) const override {
    ++probe_calls;
    return hits.at(rank);
  }
  std::vector<size_t> hits{0, 0};
  std::vector<size_t> host_hits{0, 0};
  mutable size_t probe_calls = 0;
  std::vector<double> usage{0.0, 0.0};
  bool host_restore = false;

  bool supports_host_cache_restore() const override { return host_restore; }

 private:
  static Options make_options() {
    Options options;
    options.dp_size(2).num_blocks(100).kv_block_size(16);
    return options;
  }
};

class LoadAwareRoutingTest : public ::testing::Test {
 protected:
  LoadAwareRoutingTest()
      : options_(create_scheduler_options(1024, 16, 0, 256, 2)),
        policy_(BatchMode{}, options_),
        state_{.prefill_queue = prefill_,
               .chunk_queue = chunk_,
               .decode_queue = decode_,
               .unified_queue = unified_,
               .decode_restore_waiting = restores_,
               .running_requests = running_,
               .running_sequences = sequences_,
               .running_sequences_budgets = budgets_,
               .kv_cache_manager = &pool_,
               .profile_manager = nullptr,
               .response_processor = nullptr,
               .model_args = model_args_,
               .last_step_prefill = last_prefill_,
               .options = options_,
               .min_speculative_tokens_required = 0,
               .enable_prefix_cache = false,
               .dp_request_load = &load_} {}

  std::shared_ptr<Request> add_request(int32_t rank = -1) {
    auto request =
        generate_request({32}, {8}, std::nullopt, std::nullopt, 10000).front();
    request->sequences().front()->set_dp_rank(rank);
    prefill_.push(request);
    policy_.track_dp_request(request, state_);
    return request;
  }

  ContinuousScheduler::Options options_;
  DPRequestLoad load_{2};
  RoutingTestPolicy policy_;
  RoutingTestPool pool_;
  DequeQueue prefill_;
  DequeQueue chunk_;
  DequeQueue decode_;
  std::list<std::shared_ptr<Request>> unified_;
  std::deque<DecodeRestoreEntry> restores_;
  std::vector<std::shared_ptr<Request>> running_;
  std::vector<Sequence*> sequences_;
  std::vector<size_t> budgets_;
  ModelArgs model_args_;
  bool last_prefill_ = false;
  SchedulerState state_;
};

class CacheAwareRoutingTest : public LoadAwareRoutingTest {
 protected:
  void SetUp() override {
    saved_config_ = SchedulerConfig::get_instance();
    SchedulerConfig::get_instance()
        .dp_balance_abs_threshold(10)
        .dp_balance_rel_threshold(1.5)
        .dp_cache_threshold(0.5);
    state_.enable_prefix_cache = true;
  }
  void TearDown() override { SchedulerConfig::get_instance() = saved_config_; }
  SchedulerConfig saved_config_;
};

TEST_F(CacheAwareRoutingTest, BalancedLoadPrefersPrefixHit) {
  add_request(1);
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
}

TEST_F(CacheAwareRoutingTest, ImbalanceOverridesHitAndSkipsProbe) {
  for (size_t index = 0; index < 11; ++index) {
    add_request(1);
  }
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(pool_.probe_calls, 0u);
}

TEST_F(CacheAwareRoutingTest, AbsoluteBoundaryDoesNotTriggerImbalance) {
  for (size_t index = 0; index < 10; ++index) {
    add_request(1);
  }
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
}

TEST_F(CacheAwareRoutingTest, RelativeConditionIsAlsoRequired) {
  for (size_t index = 0; index < 100; ++index) {
    add_request(0);
  }
  for (size_t index = 0; index < 115; ++index) {
    add_request(1);
  }
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
}

TEST_F(CacheAwareRoutingTest, ExactHitThresholdFallsBackToLoad) {
  add_request(1);
  pool_.hits = {0, 16};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(CacheAwareRoutingTest, CacheDisabledSkipsProbe) {
  state_.enable_prefix_cache = false;
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(pool_.probe_calls, 0u);
}

TEST_F(CacheAwareRoutingTest, EqualHitsPreferLowerLoad) {
  add_request(0);
  pool_.hits = {24, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
}

TEST_F(CacheAwareRoutingTest, FootprintExcludesCacheAffinityTarget) {
  pool_.hits = {24, 0};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_, {100, 0}));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
  EXPECT_EQ(pool_.probe_calls, 0u);
}

TEST_F(CacheAwareRoutingTest, NoHitsUseLoadInsteadOfKvPenalty) {
  add_request(0);
  add_request(0);
  add_request(1);
  add_request(1);
  add_request(1);
  pool_.usage = {1.0, 0.0};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(CacheAwareRoutingTest, PrefillCapExcludesCacheAffinityTarget) {
  model_args_.max_concurrent_prefills_per_dp(1);
  auto running = add_request(1);
  running_.emplace_back(running);
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(CacheAwareRoutingTest, FixedAndSpecialRequestsKeepOriginalPlacement) {
  pool_.hits = {0, 24};
  auto fixed = add_request(0);
  ASSERT_TRUE(policy_.bind_prefill_dp(fixed, state_));
  EXPECT_EQ(fixed->sequences().front()->dp_rank(), 0);
  for (const bool beam_search : {false, true}) {
    auto original = add_request();
    RequestState request_state = original->state().clone();
    request_state.best_of = 2;
    request_state.sampling_param.beam_width = beam_search ? 2 : 1;
    auto request = std::make_shared<Request>(
        "multi-output", "multi-output", "", std::move(request_state), "");
    ASSERT_TRUE(policy_.bind_prefill_dp(request, state_));
    EXPECT_LT(request->sequences().front()->dp_rank(), 0);
  }
  options_.enable_disagg_pd(true);
  auto pd_request = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(pd_request, state_));
  EXPECT_LT(pd_request->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(pool_.probe_calls, 0u);
}

TEST_F(LoadAwareRoutingTest, ReceivePinsSpreadAndCountAsWaiting) {
  add_request(1);
  auto first = generate_request({32}, {8}, std::nullopt, std::nullopt, 10000);
  auto second = generate_request({32}, {8}, std::nullopt, std::nullopt, 10000);
  policy_.pin_receive_dp_rank({first.front(), second.front()}, state_);
  // The second request sees the first one even though neither is tracked.
  EXPECT_EQ(first.front()->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(second.front()->sequences().front()->dp_rank(), 1);
  EXPECT_TRUE(first.front()->sequences().front()->dp_rank_pinned());
  EXPECT_EQ(load_.waiting()[0], 0u);
  ASSERT_TRUE(policy_.bind_prefill_dp(first.front(), state_));
  EXPECT_EQ(first.front()->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(load_.waiting()[0], 1u);
}

TEST_F(LoadAwareRoutingTest,
       ConsecutiveAssignmentsStayBalancedWithoutQueueScanning) {
  auto first = add_request();
  auto second = add_request();
  auto third = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(first, state_));
  ASSERT_TRUE(policy_.bind_prefill_dp(second, state_));
  EXPECT_EQ(first->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(second->sequences().front()->dp_rank(), 1);
  chunk_.push(first);
  ASSERT_TRUE(policy_.bind_prefill_dp(third, state_));
  EXPECT_EQ(third->sequences().front()->dp_rank(), 0);
}

TEST_F(LoadAwareRoutingTest, CountersTrackTransitionsWithoutScanningQueues) {
  auto request = add_request(0);
  EXPECT_EQ(load_.waiting(), (std::vector<size_t>{1, 0}));
  policy_.track_dp_request(request, state_);
  chunk_.push(request);
  EXPECT_EQ(load_.waiting()[0], 1);
  policy_.mark_dp_running(request, state_);
  policy_.mark_dp_running(request, state_);
  EXPECT_EQ(load_.waiting()[0], 0);
  EXPECT_EQ(load_.running()[0], 1);
  policy_.mark_dp_waiting(request, state_);
  policy_.mark_dp_waiting(request, state_);
  EXPECT_EQ(load_.waiting()[0], 1);
  EXPECT_EQ(load_.running()[0], 0);
  request->set_cancel();
  policy_.remove_dp_request(request, state_);
  policy_.remove_dp_request(request, state_);
  EXPECT_EQ(load_.waiting()[0], 0);
  EXPECT_EQ(load_.running()[0], 0);
}

TEST_F(LoadAwareRoutingTest, HistoricalBatchTimeDoesNotDetermineLoadState) {
  auto request = add_request(0);
  load_.remove(request);
  request->record_first_batched_time();
  ASSERT_TRUE(pool_.allocate(request->sequences().front().get(), 32));
  ASSERT_GE(request->queue_to_batch_latency_ms(), 0);
  ASSERT_TRUE(request->sequences().front()->has_any_blocks());
  load_.track_waiting(request);
  EXPECT_EQ(load_.waiting()[0], 1);
  EXPECT_EQ(load_.running()[0], 0);
  load_.mark_running(request);
  request->set_preempted();
  load_.mark_waiting(request);
  load_.track_waiting(request);
  EXPECT_EQ(load_.waiting()[0], 1);
  EXPECT_EQ(load_.running()[0], 0);
  load_.mark_running(request);
  load_.track_waiting(request);
  EXPECT_EQ(load_.waiting()[0], 0);
  EXPECT_EQ(load_.running()[0], 1);
  pool_.deallocate(request.get());
}

TEST_F(LoadAwareRoutingTest, RunningEventRegistersAnUntrackedRequest) {
  auto request = add_request(1);
  load_.remove(request);
  load_.mark_running(request);
  load_.mark_running(request);
  EXPECT_EQ(load_.waiting()[1], 0);
  EXPECT_EQ(load_.running()[1], 1);
}

TEST_F(LoadAwareRoutingTest, UnboundRequestsAreNotCountedUntilBinding) {
  auto request = add_request();
  EXPECT_EQ(load_.waiting(), (std::vector<size_t>{0, 0}));
  ASSERT_TRUE(policy_.bind_prefill_dp(request, state_));
  EXPECT_EQ(load_.waiting()[request->sequences().front()->dp_rank()], 1);
}

TEST_F(LoadAwareRoutingTest, CollectFinishedRemovesLoadWithoutRefresh) {
  auto request = add_request(0);
  policy_.mark_dp_running(request, state_);
  running_.push_back(request);
  request->set_cancel();
  auto finished = policy_.collect_finished(state_);
  ASSERT_EQ(finished.size(), 1);
  EXPECT_EQ(load_.waiting()[0], 0);
  EXPECT_EQ(load_.running()[0], 0);
  policy_.remove_dp_request(request, state_);
  EXPECT_EQ(load_.running()[0], 0);
}

TEST_F(LoadAwareRoutingTest, HighKvPressureDoesNotOverrideRequestLoad) {
  add_request(0);
  add_request(1);
  add_request(1);
  auto incoming = add_request();
  pool_.usage = {1.0, 0.0};
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(LoadAwareRoutingTest, LowKvPressureDoesNotPenalizeWaitingRequests) {
  add_request(0);
  add_request(1);
  add_request(1);
  auto incoming = add_request();
  pool_.usage = {0.5, 0.0};
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(LoadAwareRoutingTest, RunningWaitingAndRemovalUpdateScoresImmediately) {
  auto existing = add_request(0);
  add_request(1);
  add_request(1);
  auto incoming = add_request();
  pool_.usage = {1.0, 0.0};
  policy_.mark_dp_running(existing, state_);
  policy_.mark_dp_running(existing, state_);
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
  policy_.mark_dp_waiting(existing, state_);
  policy_.mark_dp_waiting(existing, state_);
  auto next = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(next, state_));
  EXPECT_EQ(next->sequences().front()->dp_rank(), 1);
  policy_.remove_dp_request(existing, state_);
  policy_.remove_dp_request(existing, state_);
  policy_.remove_dp_request(incoming, state_);
  auto last = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(last, state_));
  EXPECT_EQ(last->sequences().front()->dp_rank(), 0);
}

TEST_F(LoadAwareRoutingTest, FootprintFiltersRankBeforeBinding) {
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_, {100, 0}));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
  auto blocked = add_request();
  EXPECT_FALSE(policy_.bind_prefill_dp(blocked, state_, {100, 100}));
  EXPECT_EQ(blocked->sequences().front()->dp_rank(), -1);
}

TEST_F(LoadAwareRoutingTest, PrefillCapFiltersRankBeforeBinding) {
  model_args_.max_concurrent_prefills_per_dp(1);
  running_.push_back(add_request(0));
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
}

TEST_F(LoadAwareRoutingTest, PrefillCapSkipsNullSequencesAndDeduplicatesRanks) {
  model_args_.max_concurrent_prefills_per_dp(2);
  auto active = add_request(0);
  auto extra = add_request(0);
  active->sequences().push_back(std::move(extra->sequences().front()));
  active->sequences().push_back(nullptr);
  running_.push_back(nullptr);
  running_.push_back(active);
  add_request(1);
  add_request(1);
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
  active->sequences().pop_back();
}

TEST_F(LoadAwareRoutingTest, RoutingDoesNotDependOnKvUsage) {
  add_request(0);
  for (const auto& usage : std::vector<std::vector<double>>{
           {},
           {0.0},
           {0.0, std::numeric_limits<double>::quiet_NaN()},
           {0.0, 1.1},
           {-0.1, 0.0}}) {
    pool_.usage = usage;
    auto incoming = add_request();
    EXPECT_TRUE(policy_.bind_prefill_dp(incoming, state_));
    EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
    policy_.remove_dp_request(incoming, state_);
  }
}

TEST_F(LoadAwareRoutingTest, BeamAndBestOfKeepOriginalPlacement) {
  for (const bool beam_search : {false, true}) {
    auto original = add_request();
    RequestState request_state = original->state().clone();
    request_state.best_of = 2;
    request_state.sampling_param.beam_width = beam_search ? 2 : 1;
    auto request = std::make_shared<Request>(
        "multi-output", "multi-output", "", std::move(request_state), "");
    ASSERT_TRUE(policy_.bind_prefill_dp(request, state_));
    EXPECT_EQ(request->sequences().front()->dp_rank(), -1);
    EXPECT_EQ(load_.waiting(), (std::vector<size_t>{0, 0}));
    request->sequences().front()->set_dp_rank(1);
    ASSERT_TRUE(policy_.bind_prefill_dp(request, state_));
    EXPECT_EQ(request->sequences().front()->dp_rank(), 1);
  }
}

TEST_F(LoadAwareRoutingTest, HostAndStoreDoNotDisableLoadAwareRouting) {
  ScopedConfigValue<double> store_guard(
      KVCacheStoreConfig::get_instance().store_memory_utilization(), 0.5);
  pool_.host_restore = true;
  add_request(0);
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
  EXPECT_EQ(load_.waiting(), (std::vector<size_t>{1, 1}));
}

TEST_F(LoadAwareRoutingTest,
       PrefetchAssignedRankRemainsPinnedWithStoreEnabled) {
  ScopedConfigValue<double> store_guard(
      KVCacheStoreConfig::get_instance().store_memory_utilization(), 0.5);
  pool_.host_restore = true;
  add_request(0);
  auto prefetched = add_request(0);
  ASSERT_TRUE(policy_.bind_prefill_dp(prefetched, state_));
  EXPECT_EQ(prefetched->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(load_.waiting(), (std::vector<size_t>{2, 0}));
  policy_.mark_dp_running(prefetched, state_);
  EXPECT_EQ(load_.waiting()[0], 1);
  EXPECT_EQ(load_.running()[0], 1);
  policy_.mark_dp_waiting(prefetched, state_);
  policy_.remove_dp_request(prefetched, state_);
  EXPECT_EQ(load_.waiting()[0], 1);
  EXPECT_EQ(load_.running()[0], 0);
}

TEST_F(LoadAwareRoutingTest, ExistingRankIsPreserved) {
  auto fixed = add_request(1);
  ASSERT_TRUE(policy_.bind_prefill_dp(fixed, state_));
  EXPECT_EQ(fixed->sequences().front()->dp_rank(), 1);
}

TEST_F(LoadAwareRoutingTest, TerminalRequestsDoNotContributeToLoad) {
  auto first = add_request(0);
  auto second = add_request(0);
  first->set_cancel();
  second->set_cancel();
  policy_.remove_dp_request(first, state_);
  policy_.remove_dp_request(second, state_);
  add_request(1);
  auto incoming = add_request();
  ASSERT_TRUE(policy_.bind_prefill_dp(incoming, state_));
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 0);
}

TEST_F(LoadAwareRoutingTest, PrefillScheduleUsesRoutingBeforeAllocation) {
  auto first = add_request();
  auto second = add_request();
  ScheduleBudget budget{
      .remaining_token_budget = 1024,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;
  RoutingTestPolicy policy(BatchMode{.enable_chunked_prefill = true}, options_);
  policy.schedule(state_, budget, finished);
  ASSERT_EQ(running_.size(), 2);
  EXPECT_EQ(first->sequences().front()->dp_rank(), 0);
  EXPECT_EQ(second->sequences().front()->dp_rank(), 1);
  EXPECT_TRUE(first->sequences().front()->has_any_blocks());
  EXPECT_TRUE(second->sequences().front()->has_any_blocks());
}

class DisaggregatedPrefixAffinityTest
    : public CacheAwareRoutingTest,
      public ::testing::WithParamInterface<std::tuple<int32_t, bool, bool>> {};

TEST_P(DisaggregatedPrefixAffinityTest, UsesRestorablePrefixAcrossCpSizes) {
  options_.enable_disagg_pd(true).instance_role(InstanceRole::PREFILL);
  const auto [cp_size, chunked, has_device_hit] = GetParam();
  options_.cp_size(cp_size);
  model_args_.model_type("deepseek_v41");
  pool_.hits = {0, has_device_hit ? 24u : 0u};
  pool_.host_hits = {has_device_hit ? 24u : 0u, has_device_hit ? 0u : 24u};

  // Rank 0 has more headroom. Rank 1 wins with either an equal Device
  // hit in the first case or the only Host hit in the second case.
  auto occupying_request =
      generate_request({32}, {8}, std::nullopt, std::nullopt, 10000).front();
  auto* occupying_sequence = occupying_request->sequences().front().get();
  occupying_sequence->set_dp_rank(1);
  ASSERT_TRUE(pool_.allocate(occupying_sequence, /*num_tokens=*/16));
  auto request = add_request();
  ScheduleBudget budget{
      .remaining_token_budget = 1024,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;
  RoutingTestPolicy policy(BatchMode{.enable_chunked_prefill = chunked},
                           options_);
  policy.schedule(state_, budget, finished);
  ASSERT_EQ(running_.size(), 1u);
  EXPECT_EQ(request->sequences().front()->dp_rank(), 1);
  pool_.deallocate(occupying_sequence);
}

INSTANTIATE_TEST_SUITE_P(CpSize,
                         DisaggregatedPrefixAffinityTest,
                         ::testing::Values(std::make_tuple(1, true, true),
                                           std::make_tuple(4, true, true),
                                           std::make_tuple(1, false, false)));

TEST_F(LoadAwareRoutingTest, PdPrefillWaitsWhenEveryDpGroupIsAtCapacity) {
  options_.enable_disagg_pd(true).instance_role(InstanceRole::PREFILL);
  options_.cp_size(4);
  model_args_.model_type("deepseek_v41");
  auto request = add_request();
  ScheduleBudget budget{
      .remaining_token_budget = 1024,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
      .dp_group_token_caps = {32, 32},
      .dp_group_token_used = {32, 32},
  };
  std::vector<std::shared_ptr<Request>> finished;
  RoutingTestPolicy policy(BatchMode{.enable_chunked_prefill = true}, options_);
  policy.schedule(state_, budget, finished);

  EXPECT_TRUE(running_.empty());
  EXPECT_FALSE(request->sequences().front()->has_any_blocks());
  ASSERT_FALSE(prefill_.empty());
  EXPECT_EQ(prefill_.top(), request);
}

TEST_F(CacheAwareRoutingTest, DisaggregatedPrefillRoutesBeforeAllocation) {
  options_.enable_disagg_pd(true).instance_role(InstanceRole::PREFILL);
  pool_.hits = {0, 24};
  auto incoming = add_request();
  ScheduleBudget budget{
      .remaining_token_budget = 1024,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;
  RoutingTestPolicy policy(BatchMode{.enable_chunked_prefill = true}, options_);
  policy.schedule(state_, budget, finished);
  ASSERT_EQ(running_.size(), 1);
  EXPECT_EQ(incoming->sequences().front()->dp_rank(), 1);
  EXPECT_TRUE(incoming->sequences().front()->has_any_blocks());
  EXPECT_GT(pool_.probe_calls, 0u);
  EXPECT_EQ(load_.waiting()[1], 0u);
  EXPECT_EQ(load_.running()[1], 1u);
}

TEST_F(CacheAwareRoutingTest, DisaggregatedNonPrefillKeepsLegacyRouting) {
  options_.enable_disagg_pd(true);
  pool_.hits = {0, 24};
  const std::vector<std::optional<InstanceRole>> roles{
      InstanceRole::DECODE, InstanceRole::DEFAULT, std::nullopt};
  for (const auto& role : roles) {
    options_.instance_role(role);
    auto incoming = add_request();
    EXPECT_TRUE(policy_.bind_prefill_dp(incoming, state_));
    EXPECT_EQ(incoming->sequences().front()->dp_rank(), -1);
    auto fixed = add_request(0);
    policy_.mark_dp_running(fixed, state_);
    EXPECT_EQ(load_.waiting()[0], 0u);
    EXPECT_EQ(load_.running()[0], 0u);
  }
  EXPECT_EQ(pool_.probe_calls, 0u);
}

// dont not consider speculative decoding.
void update_requests(std::vector<std::shared_ptr<Request>> requests) {
  for (auto req : requests) {
    for (auto& seq : req->sequences()) {
      if (seq->kv_state().kv_cache_tokens_num() == 0) {
        seq->kv_state().incr_kv_cache_tokens_num(seq->num_prompt_tokens());
      } else {
        seq->kv_state().incr_kv_cache_tokens_num(1);
      }
      Token token(1);
      seq->append_token(token);
    }
  }
}

}  // namespace

// TEST-1:
// Three independent prefill requests, according to the configs,
// verify how many tokens are processed in one scheduling.
TEST(SchedulerPolicyTest, AddNewRequestBase) {
  std::vector<int32_t> prompt_len{10, 1024, 2048};
  std::vector<int32_t> num_blocks{16, 128, 128};
  std::vector<int32_t> block_size{16, 16, 16};
  std::vector<int32_t> validate_allowed_max_tokens{10, 1024, 1024};
  for (size_t idx = 0; idx < prompt_len.size(); ++idx) {
    ContinuousScheduler::Options opt =
        create_scheduler_options(10000, 256, 0, 1024, 1);
    auto engine =
        std::make_unique<FakeEngine>(num_blocks[idx], block_size[idx]);
    auto scheduler =
        std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
            engine.get(), opt);
    EXPECT_TRUE(scheduler != nullptr);

    // create requests
    auto requests = generate_request(
        {prompt_len[idx]}, {10}, std::nullopt, std::nullopt, 10000);
    for (auto req : requests) {
      scheduler->add_request(req);
    }

    auto batch = scheduler->prepare();
    EXPECT_TRUE(batch.size() == 1);
    const std::vector<uint32_t>& allowed_max_tokens =
        batch[0].get_allowed_max_tokens();
    for (size_t i = 0; i < batch[0].size(); ++i) {
      auto seq = batch[0][i];
      EXPECT_TRUE(allowed_max_tokens[i] == validate_allowed_max_tokens[idx]);
    }
  }
}

TEST(SchedulerPolicyTest, UnifiedDrainRejectsBeforeQueueingRequest) {
  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 256, 1, "multi_slo_and_prio");
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "multi_slo_and_prio",
  };
  std::unique_ptr<SchedulerPolicy> policy =
      create_scheduler_policy(mode, options);
  FakeEngine engine(16, 128);
  auto requests =
      generate_request({16, 16}, {1, 1}, std::nullopt, std::nullopt, 10000);
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  int32_t reject_calls = 0;
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = engine.block_manager_pool(),
      .profile_manager = nullptr,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = false,
      .reject_queued_request =
          [&](const std::shared_ptr<Request>& request) {
            ++reject_calls;
            return request == requests[0];
          },
  };
  folly::MPMCQueue<std::shared_ptr<Request>> request_queue(2);
  ASSERT_TRUE(request_queue.write(requests[0]));
  ASSERT_TRUE(request_queue.write(requests[1]));

  state.ingress_request_count = 0;
  policy->drain_request_queue(state, request_queue);
  EXPECT_EQ(reject_calls, 0);
  EXPECT_EQ(request_queue.size(), 2);
  state.ingress_request_count = 1;
  policy->drain_request_queue(state, request_queue);
  EXPECT_EQ(reject_calls, 1);
  EXPECT_TRUE(unified_queue.empty());
  EXPECT_EQ(request_queue.size(), 1);

  policy->drain_request_queue(state, request_queue);

  EXPECT_EQ(reject_calls, 2);
  ASSERT_EQ(unified_queue.size(), 1u);
  EXPECT_EQ(unified_queue.front(), requests[1]);
}

TEST(SchedulerPolicyTest, FirstScheduledCarriesRoundStartNotSelectionTime) {
  class RecordingScheduler final
      : public scheduler_test::ContinuousSchedulerAdapter {
   public:
    using scheduler_test::ContinuousSchedulerAdapter::
        ContinuousSchedulerAdapter;
    RequestTiming::TimePoint round_start() const {
      return scheduled_timestamp_;
    }
    RequestTiming::TimePoint drained_at;
    std::vector<std::shared_ptr<Request>> late_requests;
    bool reject_queued_request(
        const std::shared_ptr<Request>& /*request*/) override {
      drained_at = RequestTiming::Clock::now();
      // The real drain callback runs after the ingress/round-clock snapshot.
      for (auto& request : late_requests) {
        EXPECT_TRUE(add_request(request));
      }
      late_requests.clear();
      return false;
    }
  };
  for (const bool mix : {false, true}) {
    ScopedConfigValue<bool> mix_guard(
        SchedulerConfig::get_instance().enable_mix_batch(), mix);
    for (const std::string& strategy : {"fcfs", "multi_slo_and_prio"}) {
      for (const bool returning : {false, true}) {
        auto options = create_scheduler_options(1024, 16, 0, 256, 1, strategy);
        FakeEngine engine(64, 128);
        RecordingScheduler scheduler(&engine, options);
        auto request =
            generate_request(
                {16}, {returning ? 4 : 1}, std::nullopt, std::nullopt, 10000)
                .front();
        auto& timing = *request->state().timing;
        if (returning) {
          auto& sequence = *request->sequences().front();
          ASSERT_TRUE(engine.block_manager_pool()->allocate(&sequence));
          sequence.kv_state().set_kv_cache_tokens_num(16);
          request->mark_first_scheduled(RequestTiming::TimePoint{});
          timing.restore_pd(RequestTimingSnapshot{});
          sequence.append_token(Token(65));
          timing.record_pd_decode_start(
              sequence.num_committed_generated_tokens());
        }
        const RequestTiming::TimePoint queued_at = RequestTiming::Clock::now();
        timing.record_queued(queued_at);
        ASSERT_TRUE(scheduler.add_request(request));
        const auto late = generate_request(
            {16, 16}, {1, 1}, std::nullopt, std::nullopt, 10000);
        scheduler.late_requests = late;
        const auto batches = scheduler.prepare();
        ASSERT_EQ(batches.front().size(), 1u);
        const double expected = std::chrono::duration<double, std::milli>(
                                    scheduler.round_start() - queued_at)
                                    .count();
        const auto snapshot = timing.snapshot();
        const auto sample =
            returning ? snapshot.pd_queued_time : snapshot.queued_time;
        ASSERT_TRUE(sample.valid);
        EXPECT_DOUBLE_EQ(*sample.milliseconds, expected);
        EXPECT_FALSE(timing.needs_pd_scheduling());
        EXPECT_GE(scheduler.drained_at, scheduler.round_start());
        request->mark_first_scheduled(scheduler.round_start() +
                                      std::chrono::seconds(1));
        const auto repeated = timing.snapshot();
        EXPECT_EQ((returning ? repeated.pd_queued_time : repeated.queued_time)
                      .milliseconds,
                  sample.milliseconds);
        for (const auto& arrival : late) {
          EXPECT_FALSE(arrival->state().timing->snapshot().queued_time.valid);
        }
        scheduler.prepare();
        for (const auto& arrival : late) {
          const auto queue = arrival->state().timing->snapshot().queued_time;
          ASSERT_TRUE(queue.valid);
          ASSERT_TRUE(queue.milliseconds.has_value());
          EXPECT_GE(*queue.milliseconds, 0.0);
        }
      }
    }
  }
}

TEST(SchedulerPolicyTest, NonChunkedPrefillAssignsDpBeforeFairBudget) {
  // BatchFactory fixes DP size on first use. Keep DP=4 isolated from other
  // scheduler cases, and make an invalid-rank failure terminate this child.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        alarm(5);
        ScopedConfigValue<bool> fair_budget_guard(
            SchedulerConfig::get_instance().enable_dp_fair_token_budget(),
            true);
        ScopedConfigValue<bool> chunked_prefill_guard(
            SchedulerConfig::get_instance().enable_chunked_prefill(), false);
        ScopedConfigValue<bool> mix_batch_guard(
            SchedulerConfig::get_instance().enable_mix_batch(), false);
        constexpr int32_t kDpSize = 4;
        ContinuousScheduler::Options options = create_scheduler_options(
            /*max_tokens_per_batch=*/64,
            /*max_seqs_per_batch=*/4,
            /*num_speculative_tokens=*/0,
            /*max_tokens_per_chunk_for_prefill=*/64,
            /*dp_size=*/kDpSize);
        options.enable_chunked_prefill() = false;
        options.enable_disagg_pd() = true;
        options.instance_role() = InstanceRole::PREFILL;
        auto engine = std::make_unique<FakeEngine>(
            /*num_blocks=*/32,
            /*block_size=*/16,
            /*enable_prefix_cache=*/false,
            /*enable_linear_attention=*/false,
            /*speculative_tokens=*/0,
            /*dp_size=*/kDpSize);
        auto scheduler =
            std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
                engine.get(), options);
        auto requests = generate_request(/*prompt_lens=*/{16, 16},
                                         /*max_tokens=*/{1, 1},
                                         /*offlines=*/std::nullopt,
                                         /*priorities=*/std::nullopt,
                                         /*max_context_len=*/128);
        ASSERT_EQ(requests[0]->sequences()[0]->dp_rank(), -1);
        requests[1]->sequences()[0]->set_dp_rank(/*dp_rank=*/3);
        scheduler->add_request(requests[0]);
        scheduler->add_request(requests[1]);

        std::vector<Batch> batches = scheduler->prepare();

        EXPECT_GE(requests[0]->sequences()[0]->dp_rank(), 0);
        EXPECT_LT(requests[0]->sequences()[0]->dp_rank(), kDpSize);
        EXPECT_EQ(requests[1]->sequences()[0]->dp_rank(), 3);
        size_t scheduled_sequences = 0;
        for (size_t dp_rank = 0; dp_rank < batches.size(); ++dp_rank) {
          scheduled_sequences += batches[dp_rank].size();
        }
        EXPECT_EQ(scheduled_sequences, 2u);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(SchedulerPolicyTest, UnifiedPrefixHitIncludesScheduledSuffixCapacity) {
  ScopedConfigValue<bool> mix_batch_guard(
      SchedulerConfig::get_instance().enable_mix_batch(), true);
  constexpr int32_t kBlockSize = 128;
  constexpr int32_t kPrefixTokens = 256;
  constexpr int32_t kPromptTokens = 2313;
  constexpr int32_t kChunkTokens = 256;

  ContinuousScheduler::Options opt = create_scheduler_options(
      /*max_tokens_per_batch=*/kChunkTokens,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/kChunkTokens,
      /*dp_size=*/1,
      /*priority_strategy=*/"multi_slo_and_prio");
  auto engine = std::make_unique<FakeEngine>(
      /*num_blocks=*/64, kBlockSize, /*enable_prefix_cache=*/true);

  auto cached_requests =
      generate_request({kPrefixTokens}, {1}, std::nullopt, std::nullopt, 10000);
  Sequence* cached_sequence = cached_requests[0]->sequences()[0].get();
  ASSERT_TRUE(engine->block_manager_pool()->allocate(cached_sequence));
  cached_sequence->kv_state().set_kv_cache_tokens_num(kPrefixTokens);
  engine->block_manager_pool()->cache(cached_sequence);
  engine->block_manager_pool()->deallocate(cached_sequence);

  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  auto requests =
      generate_request({kPromptTokens}, {1}, std::nullopt, std::nullopt, 10000);
  scheduler->add_request(requests[0]);

  std::vector<Batch> batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches[0].size(), 1u);
  Sequence* hit_sequence = requests[0]->sequences()[0].get();
  EXPECT_EQ(hit_sequence->kv_cache_tokens_num(), kPrefixTokens);
  EXPECT_EQ(batches[0].get_allowed_max_tokens()[0], kChunkTokens);
  EXPECT_GE(hit_sequence->kv_state().current_max_tokens_capacity(),
            kPrefixTokens + kChunkTokens);
}

TEST(SchedulerPolicyTest,
     PrefillPlanningAcceptsPartialAndRedistributedBudgets) {
  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 256, 1);
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  TestUnifiedPolicy policy(mode, options);
  FakeEngine engine(64, 128);
  auto requests =
      generate_request({777}, {1}, std::nullopt, std::nullopt, 10000);
  Sequence* sequence = requests.front()->sequences().front().get();
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(engine.block_manager_pool(),
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = engine.block_manager_pool(),
      .profile_manager = nullptr,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = false,
      .decode_admission = &decode_admission,
  };
  for (const bool enable_prefix_cache : {false, true}) {
    state.enable_prefix_cache = enable_prefix_cache;
    size_t actual_tokens = 0;
    ASSERT_EQ(policy.allocate_for_prefill(sequence, 128, &actual_tokens, state),
              TestUnifiedPolicy::PrefillAllocation::ALLOCATED);
    EXPECT_EQ(actual_tokens, 128u);
    ASSERT_EQ(policy.allocate_for_prefill(sequence, 256, &actual_tokens, state),
              TestUnifiedPolicy::PrefillAllocation::ALLOCATED);
    EXPECT_EQ(actual_tokens, 256u);
    ASSERT_EQ(
        policy.allocate_for_prefill(sequence, 1024, &actual_tokens, state),
        TestUnifiedPolicy::PrefillAllocation::ALLOCATED);
    EXPECT_EQ(actual_tokens, 777u);
  }
  engine.block_manager_pool()->deallocate(sequence);
}

TEST(SchedulerPolicyTest, LinearSchedulingPreservesReadSourceAcrossPolicies) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> stride_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 256);
  for (const bool prefix_cache : {false, true}) {
    ScopedConfigValue<bool> cache_guard(
        KVCacheConfig::get_instance().enable_prefix_cache(), prefix_cache);
    for (const std::string strategy : {"fcfs", "multi_slo_and_prio"}) {
      for (const bool mix_batch : {false, true}) {
        ScopedConfigValue<bool> mix_guard(
            SchedulerConfig::get_instance().enable_mix_batch(), mix_batch);
        ContinuousScheduler::Options options =
            create_scheduler_options(256, 16, 0, 256, 1, strategy);
        FakeEngine engine(128, 128, prefix_cache, true);
        scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
        auto requests =
            generate_request({777}, {1}, std::nullopt, std::nullopt, 10000);
        Sequence* sequence = requests.front()->sequences().front().get();
        scheduler.add_request(requests.front());
        size_t cached_tokens = 0;
        int32_t previous_output_id = -1;
        for (const size_t expected_tokens : {256, 256, 256, 9}) {
          auto batches = scheduler.prepare();
          ASSERT_EQ(batches.size(), 1u);
          ASSERT_EQ(batches.front().size(), 1u);
          EXPECT_EQ(batches.front().get_allowed_max_tokens().front(),
                    expected_tokens);
          const Slice<Block> linear_blocks =
              sequence->kv_state().blocks(BlockType::LINEAR);
          ASSERT_EQ(linear_blocks.size(), cached_tokens == 0 ? 1u : 2u);
          if (cached_tokens > 0) {
            EXPECT_EQ(linear_blocks.front().id(), previous_output_id);
          }
          EXPECT_NE(linear_blocks.back().id(), previous_output_id);
          previous_output_id = linear_blocks.back().id();
          cached_tokens += expected_tokens;
          sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
        }
      }
    }
  }
}

TEST(SchedulerPolicyTest, LinearTailPrefillPreservesKvSplitBoundaries) {
  constexpr int32_t kPhysicalDim = 128;
  constexpr int32_t kKvSplitSize = 2;
  constexpr int32_t kEffectiveBlockSize = kPhysicalDim * kKvSplitSize;
  constexpr int32_t kChunkSize = 8192;
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<bool> mix_guard(
      SchedulerConfig::get_instance().enable_mix_batch(), false);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(),
      kChunkSize);
  ScopedConfigValue<int32_t> cp_guard(ParallelConfig::get_instance().cp_size(),
                                      kKvSplitSize);
  ScopedConfigValue<int32_t> split_guard(
      ParallelConfig::get_instance().kv_split_size(), kKvSplitSize);

  const std::vector<std::tuple<int32_t, std::vector<size_t>>> test_cases = {
      {8191, {7936, 255}}, {16383, {8192, 7936, 255}}};
  for (const std::string strategy : {"fcfs", "multi_slo_and_prio"}) {
    SCOPED_TRACE(strategy);
    for (const auto& [prompt_tokens, expected_chunks] : test_cases) {
      SCOPED_TRACE(prompt_tokens);
      ContinuousScheduler::Options options =
          create_scheduler_options(kChunkSize, 16, 0, kChunkSize, 1, strategy);
      // LLM initialization passes a block size that already includes
      // KV split. The tail cap and LINEAR hash chain must use that same size.
      FakeEngine engine(/*num_blocks=*/128,
                        /*block_size=*/kEffectiveBlockSize,
                        /*enable_prefix_cache=*/true,
                        /*enable_linear_attention=*/true);
      scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
      auto requests = generate_request(
          {prompt_tokens}, {1}, std::nullopt, std::nullopt, 32768);
      Sequence* sequence = requests.front()->sequences().front().get();
      scheduler.add_request(requests.front());

      size_t cached_tokens = 0;
      for (const size_t expected_tokens : expected_chunks) {
        auto batches = scheduler.prepare();
        ASSERT_EQ(batches.size(), 1u);
        ASSERT_EQ(batches.front().size(), 1u);
        ASSERT_EQ(batches.front().get_allowed_max_tokens().front(),
                  expected_tokens);
        if (expected_tokens == 255) {
          const Slice<Block> linear_blocks =
              sequence->kv_state().blocks(BlockType::LINEAR);
          ASSERT_EQ(linear_blocks.size(), 2u);
          const size_t hash_index = cached_tokens / kEffectiveBlockSize - 1;
          const Slice<XXH3Key> hashes =
              sequence->block_hashes(kEffectiveBlockSize);
          ASSERT_LT(hash_index, hashes.size());
          EXPECT_TRUE(
              XXH3Key(linear_blocks.front().get_immutable_hash_value()) ==
              hashes[hash_index]);
        }
        cached_tokens += expected_tokens;
        if (cached_tokens < static_cast<size_t>(prompt_tokens)) {
          EXPECT_EQ(cached_tokens % kEffectiveBlockSize, 0u);
          EXPECT_EQ((cached_tokens / kKvSplitSize) % kPhysicalDim, 0u);
        }
        sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
      }
      EXPECT_EQ(cached_tokens, static_cast<size_t>(prompt_tokens));
    }
  }
}

TEST(SchedulerPolicyTest, LinearWarmPrefixPrefillPreservesTailCheckpoint) {
  constexpr int32_t kBlockSize = 128;
  constexpr int32_t kChunkSize = 8192;
  constexpr int32_t kPromptTokens = 9314;
  constexpr size_t kTailCheckpoint = 9216;
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(),
      kChunkSize);

  for (const std::string strategy : {"fcfs", "multi_slo_and_prio"}) {
    SCOPED_TRACE(strategy);
    for (const bool mix_batch : {false, true}) {
      SCOPED_TRACE(mix_batch);
      ScopedConfigValue<bool> mix_guard(
          SchedulerConfig::get_instance().enable_mix_batch(), mix_batch);
      ContinuousScheduler::Options options =
          create_scheduler_options(kChunkSize, 16, 0, kChunkSize, 1, strategy);
      FakeEngine engine(/*num_blocks=*/128,
                        kBlockSize,
                        /*enable_prefix_cache=*/true,
                        /*enable_linear_attention=*/true);

      auto cached_requests = generate_request(
          {kChunkSize}, {1}, std::nullopt, std::nullopt, 32768);
      Sequence* cached_sequence =
          cached_requests.front()->sequences().front().get();
      ASSERT_TRUE(engine.block_manager_pool()->allocate(cached_sequence));
      cached_sequence->kv_state().set_kv_cache_tokens_num(kChunkSize);
      engine.block_manager_pool()->deallocate(cached_sequence);

      scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
      auto requests = generate_request(
          {kPromptTokens}, {1}, std::nullopt, std::nullopt, 32768);
      Sequence* sequence = requests.front()->sequences().front().get();
      ASSERT_EQ(sequence->kv_cache_tokens_num(), 0u);
      scheduler.add_request(requests.front());

      // A deallocated full-stride checkpoint is not restored before the first
      // chunk budget. That forward takes the whole stride. The next chunk
      // must still stop at the tail checkpoint, leaving the final 98 tokens
      // for a separate forward.
      auto batches = scheduler.prepare();
      ASSERT_EQ(batches.size(), 1u);
      ASSERT_EQ(batches.front().size(), 1u);
      ASSERT_EQ(sequence->kv_cache_tokens_num(), 0u);
      ASSERT_EQ(batches.front().get_allowed_max_tokens().front(),
                static_cast<size_t>(kChunkSize));
      sequence->kv_state().set_kv_cache_tokens_num(kChunkSize);

      batches = scheduler.prepare();
      ASSERT_EQ(batches.size(), 1u);
      ASSERT_EQ(batches.front().size(), 1u);
      ASSERT_EQ(batches.front().get_allowed_max_tokens().front(), 1024u);
      ASSERT_EQ(sequence->kv_state().current_max_tokens_capacity(),
                kTailCheckpoint);
      sequence->kv_state().set_kv_cache_tokens_num(kTailCheckpoint);

      batches = scheduler.prepare();
      ASSERT_EQ(batches.size(), 1u);
      ASSERT_EQ(batches.front().size(), 1u);
      ASSERT_EQ(batches.front().get_allowed_max_tokens().front(), 98u);
      sequence->kv_state().set_kv_cache_tokens_num(kPromptTokens);
      engine.block_manager_pool()->deallocate(sequence);
    }
  }
}

TEST(SchedulerPolicyTest, HotFrontStopsAfterPartialTokenBudgets) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  for (const int32_t kv_split_size : {1, 2}) {
    SCOPED_TRACE(kv_split_size);
    ScopedConfigValue<int32_t> cp_guard(
        ParallelConfig::get_instance().cp_size(), kv_split_size);
    ScopedConfigValue<int32_t> split_guard(
        ParallelConfig::get_instance().kv_split_size(), kv_split_size);
    ContinuousScheduler::Options options =
        create_scheduler_options(3, 16, 0, 16, 1);
    FakeEngine engine(32, 4, true, true);
    LinearPrefixTestScheduler scheduler(&engine, options);
    for (int32_t suffix : {2, 3, 4, 5}) {
      std::vector<int32_t> tokens(12, suffix);
      std::fill_n(tokens.begin(), 8, 1);
      ASSERT_TRUE(prefill_prompt(scheduler,
                                 engine,
                                 tokens,
                                 /*max_context_len=*/128));
    }
    std::vector<int32_t> tokens(12, 6);
    std::fill_n(tokens.begin(), 8, 1);
    std::shared_ptr<Request> request = generate_token_request(tokens, 128);
    Sequence* sequence = request->sequences().front().get();
    scheduler.add_request(request);
    size_t cached_tokens = 0;
    for (const size_t expected_tokens : {3u, 3u, 2u}) {
      std::vector<Batch> batches = scheduler.prepare();
      ASSERT_EQ(batches.size(), 1u);
      ASSERT_EQ(batches.front().size(), 1u);
      EXPECT_EQ(batches.front().get_allowed_max_tokens().front(),
                expected_tokens);
      cached_tokens += expected_tokens;
      sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
    }
    EXPECT_EQ(cached_tokens, 8u);
    sequence->reset();
  }
}

TEST(SchedulerPolicyTest, HotFrontStopsAtLogicalCheckpointWithKvSplit) {
  constexpr int32_t kPhysicalDim = 128;
  constexpr int32_t kKvSplitSize = 2;
  constexpr int32_t kBlockSize = kPhysicalDim * kKvSplitSize;
  constexpr int32_t kChunkSize = 2048;
  constexpr size_t kPromptTokens = 4096;
  constexpr int32_t kMaxContextTokens =
      static_cast<int32_t>(kPromptTokens + 128);
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(),
      kChunkSize);
  ScopedConfigValue<int32_t> cp_guard(ParallelConfig::get_instance().cp_size(),
                                      kKvSplitSize);
  ScopedConfigValue<int32_t> split_guard(
      ParallelConfig::get_instance().kv_split_size(), kKvSplitSize);
  for (const size_t shared_tokens : {768u, 1024u}) {
    SCOPED_TRACE(shared_tokens);
    ContinuousScheduler::Options options =
        create_scheduler_options(kChunkSize, 16, 0, kChunkSize, 1);
    FakeEngine engine(/*num_blocks=*/128,
                      kBlockSize,
                      /*enable_prefix_cache=*/true,
                      /*enable_linear_attention=*/true);
    LinearPrefixTestScheduler scheduler(&engine, options);
    for (int32_t suffix : {2, 3, 4, 5}) {
      std::vector<int32_t> tokens(kPromptTokens, suffix);
      std::fill_n(tokens.begin(), shared_tokens, 1);
      ASSERT_TRUE(prefill_prompt(scheduler, engine, tokens, kMaxContextTokens));
    }
    std::vector<int32_t> tokens(kPromptTokens, 6);
    std::fill_n(tokens.begin(), shared_tokens, 1);
    std::shared_ptr<Request> request =
        generate_token_request(tokens, kMaxContextTokens);
    Sequence* sequence = request->sequences().front().get();
    scheduler.add_request(request);
    std::vector<Batch> batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    const size_t chunk_tokens =
        batches.front().get_allowed_max_tokens().front();
    EXPECT_EQ(chunk_tokens, shared_tokens);
    EXPECT_EQ(chunk_tokens % kBlockSize, 0u);
    sequence->reset();
    scheduler.clear_test_batch();

    std::vector<int32_t> seed_tokens(kPromptTokens, 7);
    std::fill_n(seed_tokens.begin(), kBlockSize, 1);
    std::shared_ptr<Request> seed =
        generate_token_request(seed_tokens, kMaxContextTokens);
    Sequence* seed_sequence = seed->sequences().front().get();
    ASSERT_TRUE(
        engine.block_manager_pool()->allocate(seed_sequence, kBlockSize));
    seed_sequence->kv_state().set_kv_cache_tokens_num(kBlockSize);
    ASSERT_TRUE(
        engine.block_manager_pool()->allocate(seed_sequence, 2 * kBlockSize));
    engine.block_manager_pool()->deallocate(seed_sequence);
    std::fill(tokens.begin() + shared_tokens, tokens.end(), 8);
    std::shared_ptr<Request> hit_request =
        generate_token_request(tokens, kMaxContextTokens);
    Sequence* hit_sequence = hit_request->sequences().front().get();
    scheduler.add_request(hit_request);
    batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    EXPECT_EQ(hit_sequence->kv_cache_tokens_num(), kBlockSize);
    const size_t hit_chunk_tokens =
        batches.front().get_allowed_max_tokens().front();
    EXPECT_EQ(hit_chunk_tokens, shared_tokens - kBlockSize);
    EXPECT_EQ(hit_sequence->kv_cache_tokens_num() + hit_chunk_tokens,
              shared_tokens);
    EXPECT_EQ(shared_tokens % kBlockSize, 0u);
    hit_sequence->reset();
  }
}

TEST(SchedulerPolicyTest, HotFrontLinearPrefixStopsChunkAndHits) {
  constexpr int32_t kBlockSize = 128;
  constexpr int32_t kChunkSize = 10240;
  constexpr size_t kSharedTokens = 8192;
  constexpr size_t kPromptTokens = 9000;
  constexpr int32_t kMaxContextTokens =
      static_cast<int32_t>(kPromptTokens + 128);
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(),
      kChunkSize);
  ContinuousScheduler::Options options =
      create_scheduler_options(kChunkSize, 16, 0, kChunkSize, 1);
  FakeEngine engine(/*num_blocks=*/256,
                    kBlockSize,
                    /*enable_prefix_cache=*/true,
                    /*enable_linear_attention=*/true);
  LinearPrefixTestScheduler scheduler(&engine, options);

  auto make_prompt = [](int32_t suffix) {
    std::vector<int32_t> tokens(kPromptTokens, suffix);
    std::fill_n(tokens.begin(), kSharedTokens, 1);
    return tokens;
  };

  auto drain = [&](const std::vector<int32_t>& tokens) {
    std::shared_ptr<Request> request =
        generate_token_request(tokens, kMaxContextTokens);
    Sequence* sequence = request->sequences().front().get();
    scheduler.add_request(request);
    size_t cached_tokens = 0;
    std::vector<size_t> chunks;
    while (cached_tokens < tokens.size()) {
      std::vector<Batch> batches = scheduler.prepare();
      EXPECT_EQ(batches.size(), 1u);
      if (batches.size() != 1) {
        break;
      }
      EXPECT_EQ(batches.front().size(), 1u);
      if (batches.front().size() != 1) {
        break;
      }
      const size_t chunk_tokens =
          batches.front().get_allowed_max_tokens().front();
      EXPECT_GT(chunk_tokens, 0u);
      if (chunk_tokens == 0 || chunks.size() > 8) {
        break;
      }
      chunks.emplace_back(chunk_tokens);
      cached_tokens += chunk_tokens;
      sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
    }
    EXPECT_EQ(cached_tokens, tokens.size());
    engine.block_manager_pool()->deallocate(sequence);
    scheduler.clear_test_batch();
    return chunks;
  };

  for (int32_t suffix : {2, 3, 4, 5}) {
    EXPECT_EQ(drain(make_prompt(suffix)), (std::vector<size_t>{8960, 40}));
  }

  std::shared_ptr<Request> branching =
      generate_token_request(make_prompt(6), kMaxContextTokens);
  Sequence* sequence = branching->sequences().front().get();
  scheduler.add_request(branching);
  std::vector<Batch> batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front().get_allowed_max_tokens().front(), kSharedTokens);
  std::vector<size_t> hot_chunks{
      batches.front().get_allowed_max_tokens().front()};
  sequence->kv_state().set_kv_cache_tokens_num(kSharedTokens);
  for (size_t target_tokens : {8960u, 9000u}) {
    batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    ASSERT_EQ(batches.front().size(), 1u);
    hot_chunks.emplace_back(batches.front().get_allowed_max_tokens().front());
    sequence->kv_state().set_kv_cache_tokens_num(target_tokens);
  }
  EXPECT_EQ(hot_chunks, (std::vector<size_t>{8192, 768, 40}));

  scheduler.clear_test_batch();
  std::shared_ptr<Request> hit_request =
      generate_token_request(make_prompt(7), kMaxContextTokens);
  Sequence* hit_sequence = hit_request->sequences().front().get();
  scheduler.add_request(hit_request);
  batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(hit_sequence->kv_cache_tokens_num(), kSharedTokens);
  EXPECT_EQ(batches.front().get_allowed_max_tokens().front(), 768u);
  ASSERT_TRUE(hit_sequence->linear_prefix_checkpoint_tokens().has_value());
  EXPECT_EQ(hit_sequence->linear_prefix_checkpoint_tokens().value(),
            kSharedTokens);
  engine.block_manager_pool()->deallocate(sequence);
  engine.block_manager_pool()->deallocate(hit_sequence);
}

TEST(SchedulerPolicyTest, CachedPrefixPastCheckpointKeepsRemainingChunkBudget) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> prefix_guard(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<int32_t> chunk_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  ContinuousScheduler::Options options =
      create_scheduler_options(16, 16, 0, 16, 1);
  FakeEngine engine(128, 4, true, true);
  LinearPrefixTestScheduler scheduler(&engine, options);
  auto make_prompt = [](int32_t suffix) {
    std::vector<int32_t> tokens(40, suffix);
    std::fill_n(tokens.begin(), 4, 1);
    return tokens;
  };
  for (int32_t suffix : {2, 3, 4, 5}) {
    std::shared_ptr<Request> observed =
        generate_token_request(make_prompt(suffix), 128);
    Sequence* sequence = observed->sequences().front().get();
    scheduler.plan_request(observed);
    for (size_t target_tokens : {16u, 32u, 40u}) {
      ASSERT_TRUE(
          engine.block_manager_pool()->allocate(sequence, target_tokens));
      sequence->kv_state().set_kv_cache_tokens_num(target_tokens);
    }
    engine.block_manager_pool()->deallocate(sequence);
  }
  std::vector<int32_t> tokens = make_prompt(2);
  std::fill(tokens.begin() + 32, tokens.end(), 6);
  std::shared_ptr<Request> request = generate_token_request(tokens, 128);
  Sequence* sequence = request->sequences().front().get();
  scheduler.add_request(request);
  std::vector<Batch> batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 32u);
  EXPECT_EQ(batches.front().get_allowed_max_tokens().front(), 8u);
  ASSERT_TRUE(sequence->linear_prefix_checkpoint_tokens().has_value());
  EXPECT_EQ(sequence->linear_prefix_checkpoint_tokens().value(), 4u);
  sequence->kv_state().set_kv_cache_tokens_num(40);
  engine.block_manager_pool()->deallocate(sequence);
}

TEST(SchedulerPolicyTest, DecodeFirstSkipsRedistributionForLinearModels) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<bool> mix_guard(
      SchedulerConfig::get_instance().enable_mix_batch(), true);
  ScopedConfigValue<int32_t> stride_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 4);
  for (const bool prefix_cache : {false, true}) {
    ScopedConfigValue<bool> cache_guard(
        KVCacheConfig::get_instance().enable_prefix_cache(), prefix_cache);
    for (const bool overlap : {false, true}) {
      auto options = create_scheduler_options(6, 8, 0, 4, 1);
      options.enable_schedule_overlap(overlap);
      FakeEngine engine(64, 2, prefix_cache, true);
      scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
      auto requests =
          generate_request({13}, {16}, std::nullopt, std::nullopt, 128);
      Sequence* sequence = requests.front()->sequences().front().get();
      int32_t previous_write_id = -1;
      scheduler.add_request(requests.front());
      size_t cached_tokens = 0;
      for (const size_t expected_tokens : {4u, 4u, 4u, 1u}) {
        auto batches = scheduler.prepare();
        ASSERT_EQ(batches.size(), 1u);
        ASSERT_EQ(batches.front().size(), 1u);
        EXPECT_EQ(batches.front().get_allowed_max_tokens().front(),
                  expected_tokens);
        const Slice<Block> blocks =
            sequence->kv_state().blocks(BlockType::LINEAR);
        ASSERT_EQ(blocks.size(), cached_tokens == 0 ? 1u : 2u);
        if (cached_tokens > 0) {
          EXPECT_EQ(blocks.front().id(), previous_write_id);
        }
        EXPECT_NE(blocks.back().id(), previous_write_id);
        previous_write_id = blocks.back().id();
        cached_tokens += expected_tokens;
        sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
      }
    }
  }
}

TEST(SchedulerPolicyTest, MtpOverlapReservationControlsAdmissionAndPages) {
  constexpr int32_t kDraftTokens = 3;
  constexpr int32_t kPageSize = 128;
  // The old 2N lookahead ends at page 16; the bonus requires page 17.
  constexpr int32_t kScheduledTokens = 16 * kPageSize - 2 * kDraftTokens;
  // Admission includes the current token in addition to the 2N+1 lookahead.
  constexpr int32_t kDecodeBudget = 2 * kDraftTokens + 2;
  class NoTextTokenizer final : public Tokenizer {
   public:
    std::unique_ptr<Tokenizer> clone() const override {
      return std::make_unique<NoTextTokenizer>();
    }
  };
  class ResourceTestEngine final : public FakeEngine {
   public:
    ResourceTestEngine(int32_t num_blocks, int32_t block_size)
        : FakeEngine(num_blocks, block_size) {}
    const Tokenizer* tokenizer() const override { return &tokenizer_; }

   private:
    NoTextTokenizer tokenizer_;
  };
  struct TestCase {
    int32_t token_budget;
    int32_t request_count;
  };
  const TestCase cases[] = {{kDecodeBudget - 1, 1},
                            {kDecodeBudget, 1},
                            {2 * kDecodeBudget - 1, 2},
                            {2 * kDecodeBudget, 2}};
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.token_budget);
    ResourceTestEngine engine(/*num_blocks=*/64, kPageSize);
    ContinuousScheduler::Options options =
        create_scheduler_options(test_case.token_budget,
                                 test_case.request_count,
                                 kDraftTokens,
                                 /*max_tokens_per_chunk_for_prefill=*/16,
                                 /*dp_size=*/1);
    options.enable_schedule_overlap(/*value=*/true)
        .speculative_algorithm(/*value=*/"MTP");
    scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
    auto requests = generate_request(
        std::vector<int32_t>(test_case.request_count, kScheduledTokens - 1),
        std::vector<int32_t>(test_case.request_count, 1024),
        std::nullopt,
        std::nullopt,
        8192);
    for (size_t index = 0; index < requests.size(); ++index) {
      const std::string id = std::to_string(index);
      requests[index] = std::make_shared<Request>(
          id, id, "", requests[index]->state().clone(), "");
      requests[index]->state().output_func =
          [](const RequestOutput& /*output*/) { return true; };
      Sequence* sequence = requests[index]->sequences().front().get();
      ASSERT_TRUE(
          engine.block_manager_pool()->allocate(sequence, kScheduledTokens));
      sequence->kv_state().set_kv_cache_tokens_num(kScheduledTokens - 1);
      sequence->append_token(1);
      ASSERT_EQ(sequence->num_tokens(), kScheduledTokens);
      ASSERT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 16u);
      ASSERT_TRUE(scheduler.add_request(requests[index]));
    }
    auto batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    const size_t expected_sequences =
        std::min(requests.size(),
                 static_cast<size_t>(test_case.token_budget / kDecodeBudget));
    ASSERT_EQ(batches.front().size(), expected_sequences);
    for (const auto& request : requests) {
      Sequence* sequence = request->sequences().front().get();
      const bool scheduled =
          (expected_sequences > 0 && batches.front()[0] == sequence) ||
          (expected_sequences == 2 && batches.front()[1] == sequence);
      EXPECT_EQ(sequence->kv_state().num_blocks(BlockType::KV),
                scheduled ? 17u : 16u);
      EXPECT_EQ(sequence->num_need_compute_tokens(), 1u);
    }
    // Bridge allocation and lookup with real physical block IDs, without
    // treating this Host-only check as full Batch/Worker table propagation.
    for (size_t index = 0; index < batches.front().size(); ++index) {
      Sequence* sequence = batches.front()[index];
      const auto& blocks = sequence->kv_state().blocks(BlockType::KV);
      std::vector<int32_t> block_ids;
      block_ids.reserve(blocks.size());
      for (const auto& block : blocks) {
        block_ids.emplace_back(block.id());
      }
      ForwardInput metadata_template;
      metadata_template.input_params.meta.num_sequences = 1;
      metadata_template.input_params.embedding.request_ids = {"boundary"};
      metadata_template.token_ids_host = torch::tensor({-1}, torch::kInt32);
      // The unresolved Host update can advance N before the N+1 template.
      const int32_t host_kv_len = kScheduledTokens + kDraftTokens;
      metadata_template.positions_host =
          torch::tensor({host_kv_len - 1}, torch::kInt32);
      append_seq_len_by_layout(
          metadata_template.input_params.attention.host.kv_seq_lens,
          host_kv_len);
      const auto states = mtp_async::advance_first_draft_template(
          metadata_template, torch::Tensor(), kDraftTokens);
      ASSERT_EQ(states.size(), 1u);
      const int32_t position =
          metadata_template.positions_host[0].item<int32_t>();
      ASSERT_EQ(position, 16 * kPageSize);
      EXPECT_EQ(
          calc_kv_len(
              metadata_template.input_params.attention.host.kv_seq_lens, 0, 0),
          position + 1);
      ASSERT_EQ(block_ids.size(), 17u);
      EXPECT_EQ(calc_slot_id(
                    position, {block_ids.data(), block_ids.size()}, kPageSize),
                blocks.back().id() * kPageSize);
    }
    for (const uint32_t allowed : batches.front().get_allowed_max_tokens()) {
      EXPECT_EQ(allowed, static_cast<uint32_t>(kDecodeBudget));
    }
    if (requests.size() == 2 && expected_sequences == 1) {
      const size_t scheduled_index =
          requests[0]->sequences().front().get() == batches.front()[0] ? 0 : 1;
      requests[scheduled_index]->set_cancel();
      auto next_batches = scheduler.prepare();
      ASSERT_EQ(next_batches.size(), 1u);
      ASSERT_EQ(next_batches.front().size(), 1u);
      Sequence* pending =
          requests[1 - scheduled_index]->sequences().front().get();
      EXPECT_EQ(next_batches.front()[0], pending);
      EXPECT_EQ(pending->kv_state().num_blocks(BlockType::KV), 17u);
    }
    for (const auto& request : requests) {
      engine.block_manager_pool()->deallocate(request.get());
    }
  }
}

TEST(SchedulerPolicyTest, DecodeQueuePlansColdBestOfCandidatesAsPrefill) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> stride_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 4);
  for (const int32_t token_budget : {5, 16}) {
    for (const bool prefix_cache : {false, true}) {
      ScopedConfigValue<bool> cache_guard(
          KVCacheConfig::get_instance().enable_prefix_cache(), prefix_cache);
      for (const bool mix_batch : {false, true}) {
        ScopedConfigValue<bool> mix_guard(
            SchedulerConfig::get_instance().enable_mix_batch(), mix_batch);
        for (const int32_t speculative_tokens : {0, 2}) {
          SCOPED_TRACE(::testing::Message()
                       << "token_budget=" << token_budget << ", prefix_cache="
                       << prefix_cache << ", mix_batch=" << mix_batch
                       << ", speculative_tokens=" << speculative_tokens);
          FakeEngine engine(64, 2, prefix_cache, false, speculative_tokens);
          auto options = create_scheduler_options(
              token_budget, 8, speculative_tokens, 4, 1);
          options.enable_schedule_overlap(false);
          scheduler_test::ContinuousSchedulerAdapter scheduler(&engine,
                                                               options);
          auto requests =
              generate_request({7}, {16}, std::nullopt, std::nullopt, 128);
          RequestState request_state = requests.front()->state().clone();
          request_state.best_of = 2;
          auto request = std::make_shared<Request>(
              "best-of", "best-of", "", std::move(request_state), "");
          Sequence* first = request->sequences().front().get();
          ASSERT_TRUE(engine.block_manager_pool()->allocate(first, 7));
          std::vector<Batch> prefill(1);
          prefill.front().add(first, 7);
          first->kv_state().set_kv_cache_tokens_num(7);
          first->append_token(1);
          scheduler.add_request(request);
          auto batches = scheduler.prepare();
          ASSERT_EQ(request->sequences().size(), 2u);
          ASSERT_EQ(batches.size(), 1u);
          ASSERT_EQ(batches.front().size(), 2u);
          Sequence* candidate = request->sequences().back().get();
          EXPECT_TRUE(candidate->is_prefill_stage());
          const size_t expected_cached_tokens = prefix_cache ? 6 : 0;
          EXPECT_EQ(candidate->kv_cache_tokens_num(), expected_cached_tokens);
          const size_t remaining_tokens = 7 - expected_cached_tokens;
          const size_t expected_prefill_tokens = std::min(
              static_cast<size_t>(token_budget - 1 - speculative_tokens),
              mix_batch && speculative_tokens == 0
                  ? remaining_tokens
                  : std::min(remaining_tokens, size_t{4}));
          EXPECT_EQ(
              candidate->kv_state().current_max_tokens_capacity(),
              (expected_cached_tokens + expected_prefill_tokens + 1) / 2 * 2);
          EXPECT_EQ(batches.front().get_allowed_max_tokens().back(),
                    expected_prefill_tokens);
          EXPECT_EQ(batches.front().get_allowed_max_tokens().front(),
                    static_cast<size_t>(1 + speculative_tokens));
          engine.block_manager_pool()->deallocate(request.get());
        }
      }
    }
  }
}

TEST(SchedulerPolicyTest, LinearLatencySchedulingRespectsRemainingTokenBudget) {
  ScopedConfigValue<bool> chunked_guard(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> stride_guard(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 256);
  for (const int32_t token_budget : {288, 384}) {
    for (const bool prefix_cache : {false, true}) {
      ScopedConfigValue<bool> cache_guard(
          KVCacheConfig::get_instance().enable_prefix_cache(), prefix_cache);
      for (const bool mix_batch : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "token_budget=" << token_budget
                                          << ", prefix_cache=" << prefix_cache
                                          << ", mix_batch=" << mix_batch);
        ScopedConfigValue<bool> mix_guard(
            SchedulerConfig::get_instance().enable_mix_batch(), mix_batch);
        ContinuousScheduler::Options options =
            create_scheduler_options(token_budget,
                                     /*max_seqs_per_batch=*/16,
                                     /*num_speculative_tokens=*/0,
                                     /*max_tokens_per_chunk_for_prefill=*/256,
                                     /*dp_size=*/1,
                                     /*priority_strategy=*/"multi_slo_and_prio",
                                     /*enable_profile_kv_blocks=*/false,
                                     /*enable_latency_aware_schedule=*/true,
                                     /*max_global_ttft_ms=*/1000000,
                                     /*max_global_tpot_ms=*/1000000);
        FakeEngine engine(128, 128, prefix_cache, true);
        scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
        scheduler.profile_manager().train_prefill_time_predictor(
            std::vector<std::pair<int32_t, double>>{
                {64, 8}, {128, 24}, {256, 80}, {512, 288}});
        auto requests = generate_request(
            {777, 777}, {1, 1}, std::nullopt, std::nullopt, 10000);
        for (auto& request : requests) {
          scheduler.add_request(request);
        }

        auto batches = scheduler.prepare();

        ASSERT_EQ(batches.size(), 1u);
        ASSERT_EQ(batches.front().size(), 2u);
        EXPECT_EQ(batches.front().get_allowed_max_tokens(),
                  (std::vector<uint32_t>{
                      256, static_cast<uint32_t>(token_budget - 256)}));
        EXPECT_EQ(scheduler.running_requests().size(), 2u);
        for (size_t sequence_index = 0; sequence_index < batches.front().size();
             ++sequence_index) {
          batches.front()
              .get_sequences()[sequence_index]
              ->kv_state()
              .set_kv_cache_tokens_num(
                  batches.front().get_allowed_max_tokens()[sequence_index]);
        }
        batches = scheduler.prepare();
        ASSERT_EQ(batches.size(), 1u);
        ASSERT_EQ(batches.front().size(), 2u);
        const std::vector<uint32_t> expected_second_step =
            prefix_cache
                ? (token_budget == 288 ? std::vector<uint32_t>{224, 64}
                                       : std::vector<uint32_t>{128, 256})
                : std::vector<uint32_t>{
                      256, static_cast<uint32_t>(token_budget - 256)};
        EXPECT_EQ(batches.front().get_allowed_max_tokens(),
                  expected_second_step);
      }
    }
  }
}

TEST(SchedulerPolicyTest, KvlessCompositeReprobesAfterPartialAllocation) {
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1,
      /*priority_strategy=*/"multi_slo_and_prio");
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "multi_slo_and_prio",
  };
  TestUnifiedPolicy policy(mode, options);
  RetryRestoreBlockManagerPool block_manager_pool;

  std::vector<std::shared_ptr<Request>> requests = generate_request(
      {32769}, {1}, std::nullopt, std::nullopt, /*max_context_len=*/40000);
  Sequence* sequence = requests.front()->sequences().front().get();
  // Cache blocks without a KV table: the re-probe must see a KV-less sequence.
  sequence->kv_state().add_blocks(BlockType::SWA, std::vector<Block>(1));
  sequence->kv_state().set_prefix_cache_matched();
  ASSERT_TRUE(sequence->kv_state().has_any_blocks());
  ASSERT_EQ(sequence->kv_state().num_blocks(BlockType::KV), 0u);

  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };

  policy.allocate_shared_blocks_for(sequence, state);

  EXPECT_EQ(block_manager_pool.allocate_shared_calls(), 1);
}

TEST(SchedulerPolicyTest, UnifiedRetryRefreshesHostRestoreBeforeChunkSizing) {
  constexpr size_t kPromptTokens = 34025;
  constexpr size_t kRestoreTokens = 32768;
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1,
      /*priority_strategy=*/"multi_slo_and_prio");
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "multi_slo_and_prio",
  };
  UnifiedPolicy policy(mode, options);
  RetryRestoreBlockManagerPool block_manager_pool;
  auto profile_engine = std::make_unique<FakeEngine>(512, 128);
  ProfileManager::Options profile_options;
  profile_options.max_tokens_per_batch(16384).max_seqs_per_batch(16);
  ProfileManager profile_manager(profile_engine.get(), profile_options);

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({static_cast<int32_t>(kPromptTokens),
                        static_cast<int32_t>(kPromptTokens)},
                       {1, 1},
                       std::nullopt,
                       std::vector<int32_t>{1, 3},
                       /*max_context_len=*/40000);
  auto& victim = *requests[1]->sequences().front();
  victim.note_scheduled();
  victim.kv_state().set_kv_cache_tokens_num(1);
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue{requests[0], requests[1]};
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = &profile_manager,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, budget, finished);

  ASSERT_EQ(block_manager_pool.allocate_targets().size(), 2u);
  EXPECT_EQ(block_manager_pool.allocate_targets()[0], kPromptTokens);
  EXPECT_EQ(block_manager_pool.allocate_targets()[1], kPromptTokens);
  ASSERT_EQ(running_sequences.size(), 1u);
  EXPECT_EQ(running_sequences.front()->kv_cache_tokens_num(), kRestoreTokens);
  EXPECT_EQ(running_sequence_budgets,
            (std::vector<size_t>{kPromptTokens - kRestoreTokens}));
  EXPECT_EQ(budget.num_preempted_requests, 1u);
  EXPECT_TRUE(finished.empty());
  ASSERT_TRUE(requests[1]->preempted());

  // Dispatch the evicted sequence again so the normal restart path consumes
  // the reason recorded by UnifiedPolicy.
  auto restart_options = create_scheduler_options(40000, 16, 0, 40000, 1);
  restart_options.enable_schedule_overlap(false);
  scheduler_test::ContinuousSchedulerAdapter scheduler(profile_engine.get(),
                                                       restart_options);
  scheduler.add_request(requests[1]);
  scheduler.step(absl::Milliseconds(100));
  EXPECT_EQ(victim.num_rescheduled(PreemptionReason::KV_CAPACITY), 1u);
  EXPECT_EQ(victim.num_rescheduled(PreemptionReason::KV_LOST), 0u);
}

TEST(SchedulerPolicyTest, DecodeRestoreRetrySizesChunkAfterHostMatch) {
  ScopedConfigValue<int32_t> match_frequency(
      SchedulerConfig::get_instance().chunked_match_frequency(), 2);
  ScopedConfigValue<bool> in_batch_cache(
      KVCacheConfig::get_instance().enable_in_batch_prefix_cache(), false);
  constexpr size_t kHbmTokens = 8192;
  constexpr size_t kRestoreTokens = 32768;
  constexpr size_t kChunkTokens = 4096;
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/kChunkTokens,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/kChunkTokens,
      /*dp_size=*/1);
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  RetryRestoreBlockManagerPool block_manager_pool;
  // Declared after the pool: the policy keeps restored requests alive.
  DecodeFirstPolicy policy(mode, options);
  std::vector<std::shared_ptr<Request>> requests = generate_request(
      {40001}, {1}, std::nullopt, std::nullopt, /*max_context_len=*/50000);
  Sequence* sequence = requests.front()->sequences().front().get();
  ASSERT_TRUE(
      block_manager_pool.BlockManagerPool::allocate(sequence, kHbmTokens));
  Batch hbm_batch(sequence);
  sequence->kv_state().set_kv_cache_tokens_num(kHbmTokens);
  sequence->kv_state().set_prefix_cache_matched();
  ASSERT_GT(sequence->kv_state().num_blocks(BlockType::KV), 0u);
  block_manager_pool.allocate_shared(sequence);

  // The retained HBM prefix is at chunk 2, outside the regular match interval
  // of 5 chunks. A released Host match must still be refreshed on retry.
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting{
      DecodeRestoreEntry{requests.front(), absl::Now()}};
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = kChunkTokens,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, budget, finished);

  ASSERT_EQ(decode_restore_waiting.size(), 1u);
  EXPECT_TRUE(running_sequences.empty());
  EXPECT_EQ(sequence->kv_cache_tokens_num(), kHbmTokens);
  EXPECT_FALSE(sequence->host_kv_state().prefix_cache_matched());
  EXPECT_EQ(budget.remaining_token_budget, kChunkTokens);

  policy.schedule(state, budget, finished);

  EXPECT_EQ(block_manager_pool.allocate_targets(),
            (std::vector<size_t>{kRestoreTokens + kChunkTokens,
                                 kRestoreTokens + kChunkTokens}));
  EXPECT_TRUE(decode_restore_waiting.empty());
  ASSERT_EQ(running_sequences.size(), 1u);
  EXPECT_EQ(running_sequences.front(), sequence);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), kRestoreTokens);
  EXPECT_EQ(running_sequence_budgets, (std::vector<size_t>{kChunkTokens}));
  EXPECT_EQ(budget.remaining_token_budget, 0u);
  EXPECT_TRUE(finished.empty());
}

class AsyncBlockReleasePolicyTest
    : public ::testing::TestWithParam<std::tuple<int32_t, bool, int32_t>> {};

TEST_P(AsyncBlockReleasePolicyTest, WaitsWithoutPreemptionThenRetries) {
  const auto [policy_kind, prefill, request_count] = GetParam();
  const std::string strategy = policy_kind == 2 ? "multi_slo_and_prio" : "fcfs";
  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 512, 1, strategy);
  options.enable_schedule_overlap(true).enable_chunked_prefill(true);
  BatchMode mode{
      .enable_mix_batch = policy_kind != 0,
      .enable_chunked_prefill = true,
      .priority_strategy = strategy,
  };
  auto policy = create_scheduler_policy(mode, options);
  RestoreWaitingBlockManagerPool block_manager_pool;
  FakeEngine profile_engine(256, 128);
  ProfileManager::Options profile_options;
  profile_options.max_tokens_per_batch(1024).max_seqs_per_batch(16);
  ProfileManager profile_manager(&profile_engine, profile_options);
  auto requests = generate_request(std::vector<int32_t>(request_count, 128),
                                   std::vector<int32_t>(request_count, 16),
                                   std::nullopt,
                                   std::nullopt,
                                   1024);
  if (!prefill) {
    for (const auto& request : requests) {
      Sequence* sequence = request->sequences().front().get();
      sequence->kv_state().set_kv_cache_tokens_num(
          sequence->num_prompt_tokens());
      sequence->append_token(1);
    }
  }
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  for (const auto& request : requests) {
    if (policy_kind == 2) {
      unified_queue.emplace_back(request);
    } else {
      (prefill ? prefill_queue : decode_queue).push(request);
    }
  }
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  model_args.layer_types({"linear_attention"});
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = &profile_manager,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = false,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = 1024,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy->schedule(state, budget, finished);

  EXPECT_TRUE(running_sequences.empty());
  EXPECT_TRUE(finished.empty());
  EXPECT_EQ(budget.num_preempted_requests, 0u);
  EXPECT_EQ(prefill_queue.size() + decode_queue.size() + unified_queue.size(),
            static_cast<size_t>(request_count));
  for (const auto& request : requests) {
    EXPECT_FALSE(request->preempted());
  }

  block_manager_pool.set_pending_async_release(false);
  policy->schedule(state, budget, finished);

  EXPECT_EQ(running_sequences.size(), static_cast<size_t>(request_count));
  EXPECT_EQ(budget.num_preempted_requests, 0u);
  EXPECT_TRUE(finished.empty());
}

INSTANTIATE_TEST_SUITE_P(AllPolicies,
                         AsyncBlockReleasePolicyTest,
                         ::testing::Combine(::testing::Values(0, 1, 2),
                                            ::testing::Bool(),
                                            ::testing::Values(1, 2)));

TEST(SchedulerPolicyTest, DefersWhileAsyncBlockReleaseIsPending) {
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1,
      /*priority_strategy=*/"multi_slo_and_prio");
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "multi_slo_and_prio",
  };
  UnifiedPolicy policy(mode, options);
  PendingReleaseBlockManagerPool block_manager_pool;
  auto profile_engine = std::make_unique<FakeEngine>(256, 128);
  ProfileManager::Options profile_options;
  profile_options.max_tokens_per_batch(16384).max_seqs_per_batch(16);
  ProfileManager profile_manager(profile_engine.get(), profile_options);

  std::vector<std::shared_ptr<Request>> requests = generate_request(
      {34025}, {2}, std::nullopt, std::nullopt, /*max_context_len=*/40000);
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue{requests.front()};
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = &profile_manager,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, budget, finished);

  EXPECT_EQ(block_manager_pool.allocate_calls(), 1);
  EXPECT_EQ(unified_queue.size(), 1u);
  EXPECT_TRUE(running_sequences.empty());
  EXPECT_TRUE(finished.empty());
}

TEST(SchedulerPolicyTest,
     RestoreWaitingDefersUntilAsyncReleaseThenSchedulesPrefill) {
  constexpr int32_t kPromptTokens = 128;
  constexpr int32_t kHostRestoreTokens = 256;
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1);
  BatchMode mode{
      .enable_mix_batch = false,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  RestoreWaitingBlockManagerPool block_manager_pool;
  BlockManagerPool::Options prefix_cache_options;
  prefix_cache_options.num_blocks(4);
  prefix_cache_options.kv_block_size(128);
  BlockManagerPool prefix_cache_pool(prefix_cache_options);
  PrefillFirstPolicy policy(mode, options);

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({kPromptTokens},
                       {kPromptTokens + 1},
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/40000);
  std::vector<std::shared_ptr<Request>> cached_requests =
      generate_request({kHostRestoreTokens},
                       {1},
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/40000);
  Sequence* sequence = requests.front()->sequences().front().get();
  Sequence* cached_sequence =
      cached_requests.front()->sequences().front().get();
  sequence->kv_state().set_kv_cache_tokens_num(kPromptTokens);
  for (int32_t token_id = 0; token_id <= kPromptTokens; ++token_id) {
    sequence->append_token(token_id);
  }
  sequence->kv_state().set_kv_cache_tokens_num(0);
  ASSERT_TRUE(prefix_cache_pool.allocate(cached_sequence));
  sequence->host_kv_state().mount_composite_shared(
      BlockType::KV, cached_sequence->kv_state().take_blocks(BlockType::KV));
  sequence->host_kv_state().set_kv_cache_tokens_num(kHostRestoreTokens);
  sequence->host_kv_state().set_prefix_cache_matched();
  EXPECT_EQ(requests.front()->num_prefix_cache_tokens(), 0u);
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting{
      {requests.front(), absl::Now()}};
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = nullptr,
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, budget, finished);

  EXPECT_EQ(block_manager_pool.allocate_calls(), 0);
  EXPECT_EQ(decode_restore_waiting.size(), 1u);
  EXPECT_TRUE(running_sequences.empty());

  block_manager_pool.set_pending_async_release(false);
  policy.schedule(state, budget, finished);

  EXPECT_EQ(block_manager_pool.allocate_shared_calls(), 1);
  EXPECT_EQ(block_manager_pool.allocate_calls(), 1);
  EXPECT_TRUE(decode_restore_waiting.empty());
  ASSERT_EQ(running_sequences.size(), 1u);
  EXPECT_EQ(running_sequences.front(),
            requests.front()->sequences().front().get());
  EXPECT_EQ(requests.front()->num_prefix_cache_tokens(), 0u);
  EXPECT_LE(requests.front()->num_prefix_cache_tokens(),
            sequence->num_prompt_tokens());
  EXPECT_TRUE(finished.empty());
}

namespace {

std::unique_ptr<AsyncResponseProcessor> make_decode_responses(
    const std::vector<std::shared_ptr<Request>>& requests) {
  for (const auto& request : requests) {
    request->state().output_func = [](const RequestOutput&) { return true; };
  }
  FakeTokenizer tokenizer;
  return std::make_unique<AsyncResponseProcessor>(
      &tokenizer,
      std::nullopt,
      /*enable_service_routing=*/false,
      /*disable_log_stats=*/true,
      [](std::shared_ptr<Request>) {});
}

}  // namespace

TEST(SchedulerPolicyTest, PendingDecodeReleaseStopsFurtherPreemption) {
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1);
  options.enable_disagg_pd() = true;
  options.instance_role() = InstanceRole::DECODE;
  options.enable_schedule_overlap() = false;
  BatchMode mode{
      .enable_mix_batch = false,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  PrefillFirstPolicy policy(mode, options);
  DecodeVictimBlockManagerPool block_manager_pool;

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({128, 128, 128},
                       {2, 2, 2},
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/40000);
  for (const std::shared_ptr<Request>& request : requests) {
    Sequence* sequence = request->sequences().front().get();
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    sequence->append_token(Token(1));
  }
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  decode_queue.push(requests[0], /*if_back=*/true);
  decode_queue.push(requests[1], /*if_back=*/true);
  decode_queue.push(requests[2], /*if_back=*/true);
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  auto responses = make_decode_responses(requests);
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = responses.get(),
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, budget, finished);

  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(requests[2]->pd_decode_preempted());
  EXPECT_FALSE(requests[1]->finished());
  EXPECT_EQ(decode_queue.size(), 2u);
  ASSERT_FALSE(decode_queue.empty());
  EXPECT_EQ(decode_queue.top().get(), requests[0].get());
  EXPECT_EQ(decode_queue.back().get(), requests[1].get());
  EXPECT_EQ(budget.num_preempted_requests, 1u);
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(running_sequences.empty());
  EXPECT_TRUE(finished.empty());

  ScheduleBudget pending_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  policy.schedule(state, pending_budget, finished);

  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_FALSE(requests[1]->finished());
  EXPECT_EQ(decode_queue.size(), 2u);
  EXPECT_EQ(decode_queue.back().get(), requests[1].get());
  EXPECT_EQ(pending_budget.num_preempted_requests, 0u);

  block_manager_pool.complete_async_release();
  ScheduleBudget released_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  policy.schedule(state, released_budget, finished);

  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(requests[2]->pd_decode_preempted());
  EXPECT_TRUE(requests[1]->pd_decode_preempted());
  EXPECT_EQ(decode_queue.size(), 1u);
  EXPECT_EQ(released_budget.num_preempted_requests, 1u);
}

TEST(SchedulerPolicyTest, RetriesBlockedDecodeAfterVictimFails) {
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1);
  options.enable_disagg_pd() = true;
  options.instance_role() = InstanceRole::DECODE;
  options.enable_schedule_overlap() = false;
  BatchMode mode{
      .enable_mix_batch = false,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  PrefillFirstPolicy policy(mode, options);
  RestorePriorityBlockManagerPool block_manager_pool;

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({128, 128},
                       {2, 2},
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/40000);
  Sequence* blocked = requests[0]->sequences().front().get();
  Sequence* victim = requests[1]->sequences().front().get();
  for (const std::shared_ptr<Request>& request : requests) {
    Sequence* sequence = request->sequences().front().get();
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    sequence->append_token(Token(1));
  }
  block_manager_pool.set_sequences(blocked, victim);

  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  decode_queue.push(requests[0], /*if_back=*/true);
  decode_queue.push(requests[1], /*if_back=*/true);
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  auto responses = make_decode_responses(requests);
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = responses.get(),
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget initial_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, initial_budget, finished);

  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(requests[1]->pd_decode_preempted());
  EXPECT_EQ(decode_queue.size(), 1u);
  EXPECT_EQ(decode_queue.top().get(), requests[0].get());
  EXPECT_TRUE(running_sequences.empty());

  block_manager_pool.complete_release();
  ScheduleBudget released_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };

  policy.schedule(state, released_budget, finished);

  ASSERT_EQ(running_sequences.size(), 1u);
  EXPECT_EQ(running_sequences.front(), blocked);
  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(requests[1]->pd_decode_preempted());
  EXPECT_TRUE(decode_queue.empty());
}

TEST(SchedulerPolicyTest, DecodeFirstRetriesBlockedDecodeAfterVictimFails) {
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/16384,
      /*max_seqs_per_batch=*/16,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16384,
      /*dp_size=*/1);
  options.enable_disagg_pd() = true;
  options.instance_role() = InstanceRole::DECODE;
  options.enable_schedule_overlap() = false;
  BatchMode mode{
      .enable_mix_batch = true,
      .enable_chunked_prefill = true,
      .priority_strategy = "fcfs",
  };
  DecodeFirstPolicy policy(mode, options);
  RestorePriorityBlockManagerPool block_manager_pool;

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({128, 128},
                       {2, 2},
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/40000);
  Sequence* blocked = requests[0]->sequences().front().get();
  Sequence* victim = requests[1]->sequences().front().get();
  for (const std::shared_ptr<Request>& request : requests) {
    Sequence* sequence = request->sequences().front().get();
    sequence->kv_state().set_kv_cache_tokens_num(sequence->num_prompt_tokens());
    sequence->append_token(Token(1));
  }
  block_manager_pool.set_sequences(blocked, victim);

  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  DequeQueue decode_queue;
  decode_queue.push(requests[0], /*if_back=*/true);
  decode_queue.push(requests[1], /*if_back=*/true);
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  bool last_step_prefill = false;
  ModelArgs model_args;
  auto responses = make_decode_responses(requests);
  DecodeAdmission decode_admission(&block_manager_pool,
                                   DecodeAdmission::Options{});
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = &block_manager_pool,
      .profile_manager = nullptr,
      .response_processor = responses.get(),
      .model_args = model_args,
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = true,
      .decode_admission = &decode_admission,
  };
  ScheduleBudget initial_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  std::vector<std::shared_ptr<Request>> finished;

  policy.schedule(state, initial_budget, finished);

  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(requests[1]->pd_decode_preempted());
  EXPECT_EQ(decode_queue.size(), 1u);
  EXPECT_EQ(decode_queue.top().get(), requests[0].get());
  EXPECT_TRUE(running_sequences.empty());

  block_manager_pool.complete_release();
  ScheduleBudget released_budget{
      .remaining_token_budget = 16384,
      .remaining_seq_budget = 16,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };

  policy.schedule(state, released_budget, finished);

  ASSERT_EQ(running_sequences.size(), 1u);
  EXPECT_EQ(running_sequences.front(), blocked);
  EXPECT_TRUE(decode_restore_waiting.empty());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_TRUE(requests[1]->pd_decode_preempted());
  EXPECT_TRUE(decode_queue.empty());
}

// TEST-2:
// memory or budget not enough
TEST(SchedulerPolicyTest, ResourceNotEnough) {
  // case1: max tokens budget not enough
  {
    // max token budget: 1
    ContinuousScheduler::Options opt =
        create_scheduler_options(1, 256, 0, 1024, 1);
    auto engine = std::make_unique<FakeEngine>(16, 16);
    auto scheduler =
        std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
            engine.get(), opt);
    EXPECT_TRUE(scheduler != nullptr);

    // request prompt len: 100
    auto requests =
        generate_request({1, 100}, {1, 10}, std::nullopt, std::nullopt, 10000);
    scheduler->add_request(requests[0]);
    scheduler->add_request(requests[1]);

    auto batch = scheduler->prepare();
    EXPECT_TRUE(batch.size() == 1);
    EXPECT_TRUE(batch[0].size() == 1);  // can not schedule the second.
  }

  // case2: blocks memory not enough
  {
    ContinuousScheduler::Options opt =
        create_scheduler_options(1000, 256, 0, 1024, 1);
    // free block slot: 1
    auto engine = std::make_unique<FakeEngine>(2, 8);
    auto scheduler =
        std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
            engine.get(), opt);
    EXPECT_TRUE(scheduler != nullptr);

    // request prompt len: 1000
    auto requests = generate_request(
        {1, 1000}, {1, 100}, std::nullopt, std::nullopt, 10000);
    scheduler->add_request(requests[0]);
    scheduler->add_request(requests[1]);

    auto batch = scheduler->prepare();
    EXPECT_TRUE(batch.size() == 1);
    EXPECT_TRUE(batch[0].size() == 1);  // can not schedule the second.
  }
}

// TEST-3:
// schedule decoding requests + some prefill requests
TEST(SchedulerPolicyTest, NormalSchedule) {
  // set max free blocks: 1024, support 1024*32=32768 tokens
  // (needs to be large enough to accommodate full-footprint reservation of
  // multiple in-flight chunked prefills plus decode blocks with margin)
  int block_num = 1024;
  int block_size = 32;
  int max_tokens_per_chunk_for_prefill = 1024;
  // set chunked max_tokens budgets 10000 per step
  ContinuousScheduler::Options opt = create_scheduler_options(
      10000, 256, 0, max_tokens_per_chunk_for_prefill, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  // 1. schedule some new prefill requests
  auto requests = generate_request(
      {100, 200, 300}, {10, 20, 30}, std::nullopt, std::nullopt, 30000);
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  auto total_blocks =
      util::max(engine->block_manager_pool()->num_free_blocks());
  auto batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 3);
  auto seq_use_blocks =
      (100 / block_size + 1) + (200 / block_size + 1) + (300 / block_size + 1);
  EXPECT_TRUE(util::max(engine->block_manager_pool()->num_free_blocks()) ==
              (total_blocks - seq_use_blocks));
  update_requests(requests);

  // 2. schedule decoding requests
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 3);
  update_requests(requests);

  // 3. add new prefill requests
  auto requests1 =
      generate_request({400, 500}, {40, 50}, std::nullopt, std::nullopt, 30000);
  for (auto req : requests1) {
    scheduler->add_request(req);
  }
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 5);
  update_requests(requests);
  update_requests(requests1);

  // 4. add long new prefill requests,
  // memory is enough, can handled tokens from
  // max_tokens_per_chunk_for_prefill(1024) -> remain_max_tokens_budget
  auto requests2 =
      generate_request({10000}, {10}, std::nullopt, std::nullopt, 30000);
  for (auto req : requests2) {
    scheduler->add_request(req);
  }
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 6);
  const std::vector<uint32_t>& allowed_max_tokens =
      batch[0].get_allowed_max_tokens();
  // memory is enough, can handled tokens from 1024 -> remain_max_tokens_budget
  EXPECT_TRUE(allowed_max_tokens[5] == 10000 - 5);
  update_requests(requests);
  update_requests(requests1);
  update_requests(requests2);

  // 5. add long new prefill requests,
  // memory is not enough, only handled `max_tokens_per_chunk_for_prefill`(1024)
  // tokens
  auto requests3 =
      generate_request({10000}, {10}, std::nullopt, std::nullopt, 30000);
  for (auto req : requests3) {
    scheduler->add_request(req);
  }
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 7);
  const std::vector<uint32_t>& allowed_max_tokens1 =
      batch[0].get_allowed_max_tokens();
  // only can handle max_tokens_per_chunk_for_prefill tokens (block allocation
  // limits actual allocation even though admission gate passes).
  EXPECT_TRUE(allowed_max_tokens1[6] >= 1024);
}

// TEST-4:
// test preempt
TEST(SchedulerPolicyTest, PreemptSchedule) {
  // set max free blocks: 9, support 9*32=288 tokens
  // actually only 8 free blocks , because default 1 block is for padding
  int block_num = 9;
  int block_size = 32;
  int max_tokens_per_chunk_for_prefill = 1024;
  // set chunked max_tokens budgets 10000 per step
  ContinuousScheduler::Options opt = create_scheduler_options(
      10000, 256, 0, max_tokens_per_chunk_for_prefill, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  std::vector<std::shared_ptr<Request>> running_requests;

  // 1. schedule some new prefill requests
  // request-1 has higher priority than request-2
  auto requests =
      generate_request({127, 127}, {10, 10}, std::nullopt, std::nullopt, 30000);
  running_requests = requests;
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  auto batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 2);
  update_requests(running_requests);

  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 2);
  update_requests(running_requests);

  BlockManagerPool* block_manager_pool = engine->block_manager_pool();
  int free_blocks_before_preempt =
      util::max(block_manager_pool->num_free_blocks());
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 1);
  int free_blocks_after_preempt =
      util::max(block_manager_pool->num_free_blocks());
  EXPECT_TRUE(free_blocks_after_preempt > free_blocks_before_preempt);
  EXPECT_TRUE(scheduler->get_waiting_requests_num() == 1);
  // append a new block
  block_manager_pool->allocate(batch[0][0]);
  // remove preempted request from running_requests
  running_requests.pop_back();
  update_requests(running_requests);

  // 2.The preempted request was saved in waiting_priority_queue_,
  // it just like a new prefill request.
  // Continue to run, the new prefill request will not preempt
  // request in running_queue.
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 1);
}

// TEST-5:
// test priority schedule
TEST(SchedulerPolicyTest, PrioritySchedule) {
  // set max free blocks: 12
  // actually only 11 free blocks , because default 1 block is for padding
  int block_num = 12;
  int block_size = 32;
  int max_tokens_per_chunk_for_prefill = 1024;
  // set chunked max_tokens budgets 10000 per step
  ContinuousScheduler::Options opt = create_scheduler_options(
      10000, 256, 0, max_tokens_per_chunk_for_prefill, 1, "priority");
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  std::vector<std::shared_ptr<Request>> running_requests;

  // 1: HIGH, 2: NORMAL, 3: LOW
  auto requests = generate_request({127, 127, 127},
                                   {10, 10, 10},
                                   std::vector<bool>{false, false, false},
                                   std::vector<int32_t>{3, 3, 2},
                                   30000);
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  auto batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 2);
  EXPECT_TRUE(scheduler->running_requests().size() == 2);
  EXPECT_TRUE(scheduler->running_requests()[0]->priority() ==
              RequestPriority::NORMAL /*NORMAL*/);
  EXPECT_TRUE(scheduler->running_requests()[1]->priority() ==
              RequestPriority::LOW /*LOW*/);

  running_requests = scheduler->running_requests();
  update_requests(running_requests);

  // new HIGH priority request arrives, its prefill starts
  auto new_requests = generate_request({32},
                                       {10},
                                       std::vector<bool>{false},
                                       std::vector<int32_t>{1},
                                       30000);  // use 1 blocks
  scheduler->add_request(new_requests[0]);
  batch = scheduler->prepare();
  // check there are 3 running requests owing to decode-maximal
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 3);
  EXPECT_TRUE(scheduler->running_requests().size() == 3);
  running_requests.push_back(new_requests[0]);
  update_requests(running_requests);
  // preemption happens, only HIGH and NORMAL decode requests
  batch = scheduler->prepare();
  EXPECT_TRUE(batch.size() == 1);
  EXPECT_TRUE(batch[0].size() == 2);
  EXPECT_TRUE(scheduler->running_requests().size() == 2);
  EXPECT_TRUE(scheduler->running_requests()[0]->priority() ==
              RequestPriority::HIGH /*HIGH*/);
  EXPECT_TRUE(scheduler->running_requests()[1]->priority() ==
              RequestPriority::NORMAL /*NORMAL*/);
}

// TEST-6:
// test latency budget
TEST(SchedulerPolicyTest, LatencySchedule) {
  int block_num = 12;
  int block_size = 32;
  int max_tokens_per_chunk_for_prefill = 4;
  // set chunked max_tokens budgets 10000 per step
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000,
                               256,
                               0,
                               max_tokens_per_chunk_for_prefill,
                               1,
                               "fcfs",
                               false,
                               true,
                               350,
                               150);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  // manually created profile data for y=0.5x^2+10x
  std::vector<std::pair<int32_t, double>> created_profile_data = {
      {2, 22}, {4, 48}, {6, 78}, {8, 112}};
  ProfileManager* profile_manager = &scheduler->profile_manager();
  // fit y=0.5x^2+10x
  profile_manager->train_prefill_time_predictor(created_profile_data);

  auto requests = generate_request(
      {10, 10, 10}, {10, 10, 10}, std::nullopt, std::nullopt, 30000);
  // check if time equation fits well
  EXPECT_TRUE(
      static_cast<int32_t>(std::round(profile_manager->predict_step_time(
          requests[0]->sequences()[0].get(), true, true))) == 150);
  EXPECT_TRUE(static_cast<int32_t>(std::round(
                  profile_manager->predict_step_time(2, 0, true, true))) == 22);

  std::vector<std::shared_ptr<Request>> running_requests;

  // 1. three requests enter prefill
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(batch[0].size(), 3);
  EXPECT_EQ(scheduler->running_requests().size(), 3);
  running_requests = scheduler->running_requests();
  update_requests(running_requests);

  // 2. three requests enter decode, one new request chunked prefill
  auto new_requests = generate_request(
      {10}, {10}, std::nullopt, std::nullopt, 30000);  // use 1 blocks
  scheduler->add_request(new_requests[0]);
  batch = scheduler->prepare();
  auto running_sequences_budgets = scheduler->sequence_budgets();

  EXPECT_EQ(batch.size(), 1);
  // tpot = 150 > 3 * 10 , all requests enter decode. But not enough for extra
  // whole prefill, then do chunked
  EXPECT_EQ(batch[0].size(), 4);
  EXPECT_EQ(scheduler->running_requests().size(), 4);
  EXPECT_EQ(running_sequences_budgets.size(), 4);
  EXPECT_EQ(running_sequences_budgets[3], max_tokens_per_chunk_for_prefill);
}

// TEST: Full-footprint admission gate
// When chunked prefill is enabled, a new request whose full footprint exceeds
// the available blocks (total - used) should NOT be admitted.
TEST(SchedulerPolicyTest, FullFootprintAdmissionGate) {
  // total_blocks = 8, block_size = 4.
  // Request A: 8 tokens → footprint = 2 blocks. Small, easily fits.
  // Request B: 32 tokens → footprint = 8 blocks. Needs all blocks.
  // max_tokens_per_chunk = 4 → each chunk = 1 block.
  //
  // A admitted, allocates 1 chunk (1 block used).
  // B check: available = 8 - 1 = 7, B footprint = 8 → 7 < 8 → blocked.
  const int32_t block_num = 9;  // 8 + 1 reserved
  const int32_t block_size = 4;
  const int32_t max_tokens_per_chunk = 4;

  ContinuousScheduler::Options opt = create_scheduler_options(
      /*max_tokens_per_batch=*/100,
      /*max_seqs=*/256,
      /*spec_tokens=*/0,
      max_tokens_per_chunk,
      /*dp_size=*/1);
  opt.enable_chunked_prefill() = true;
  opt.enable_disagg_pd() = true;
  opt.instance_role() = InstanceRole::PREFILL;

  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  ASSERT_NE(scheduler.get(), nullptr);

  // A (8 tokens = 2 blocks footprint), B (32 tokens = 8 blocks footprint).
  auto requests =
      generate_request({8, 32}, {10, 10}, std::nullopt, std::nullopt, 10000);
  scheduler->add_request(requests[0]);
  scheduler->add_request(requests[1]);

  auto batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1);
  // Only A admitted. B blocked: after A uses 1 block, available=8-1=7 < 8.
  EXPECT_EQ(batch[0].size(), 1);
}

// TEST: Full-footprint gate admits both when capacity is sufficient.
TEST(SchedulerPolicyTest, FullFootprintAdmitsBothWhenFits) {
  // total_blocks = 9, block_size = 4.
  // Request A: 8 tokens → footprint = 2 blocks.
  // Request B: 8 tokens → footprint = 2 blocks.
  // After A: reserved=2, B check: 2+2=4 <= 9 → admitted.
  const int32_t block_num = 9;
  const int32_t block_size = 4;
  const int32_t max_tokens_per_chunk = 4;

  ContinuousScheduler::Options opt = create_scheduler_options(
      /*max_tokens_per_batch=*/100,
      /*max_seqs=*/256,
      /*spec_tokens=*/0,
      max_tokens_per_chunk,
      /*dp_size=*/1);
  opt.enable_chunked_prefill() = true;
  opt.enable_disagg_pd() = true;
  opt.instance_role() = InstanceRole::PREFILL;

  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  ASSERT_NE(scheduler.get(), nullptr);

  auto requests =
      generate_request({8, 8}, {10, 10}, std::nullopt, std::nullopt, 10000);
  scheduler->add_request(requests[0]);
  scheduler->add_request(requests[1]);

  auto batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1);
  EXPECT_EQ(batch[0].size(), 2);  // Both admitted.
}

namespace {

// Real block accounting on a backend that permits Host restore. Device prefix
// caching is off so requests with identical test tokens never share blocks.
class HostRestoreBlockPool final : public BlockManagerPool {
 public:
  HostRestoreBlockPool(int32_t num_blocks, int32_t dp_size)
      : BlockManagerPool(make_options(num_blocks, dp_size)) {}

  bool supports_host_cache_restore() const override { return true; }

  using BlockManagerPool::cache;
  void cache(Sequence* sequence) override {
    ++cache_calls_;
    BlockManagerPool::cache(sequence);
  }

  size_t cache_calls() const { return cache_calls_; }

 private:
  static BlockManagerPool::Options make_options(int32_t num_blocks,
                                                int32_t dp_size) {
    BlockManagerPool::Options options;
    options.dp_size(dp_size);
    options.num_blocks(num_blocks);
    options.kv_block_size(16);
    options.enable_prefix_cache_ = false;
    return options;
  }

  size_t cache_calls_ = 0;
};

ContinuousScheduler::Options make_restore_options(int32_t token_budget,
                                                  int32_t dp_size) {
  ContinuousScheduler::Options options =
      create_scheduler_options(token_budget,
                               /*max_seqs_per_batch=*/16,
                               /*num_speculative_tokens=*/0,
                               token_budget,
                               dp_size);
  options.enable_disagg_pd() = true;
  options.instance_role() = InstanceRole::DECODE;
  options.enable_schedule_overlap() = false;
  return options;
}

// Owns the queues a policy schedules against across steps.
class RestoreHarness final {
 public:
  RestoreHarness(BlockManagerPool* block_manager_pool,
                 const ContinuousScheduler::Options& options,
                 RequestPriorityQueue* prefill_queue = nullptr,
                 RequestPriorityQueue* chunk_queue = nullptr)
      : options_(options),
        admission_(block_manager_pool,
                   DecodeAdmission::Options{
                       .dp_size = options.dp_size(),
                       .reserved_tokens_per_request =
                           SchedulerConfig::get_instance()
                               .decode_reserved_tokens_per_request(),
                   }),
        state_{
            .prefill_queue = prefill_queue ? *prefill_queue : prefill_queue_,
            .chunk_queue = chunk_queue ? *chunk_queue : chunk_queue_,
            .decode_queue = decode_queue_,
            .unified_queue = unified_queue_,
            .decode_restore_waiting = waiting_,
            .running_requests = running_requests_,
            .running_sequences = running_sequences_,
            .running_sequences_budgets = running_budgets_,
            .kv_cache_manager = block_manager_pool,
            .profile_manager = nullptr,
            .response_processor = nullptr,
            .model_args = model_args_,
            .last_step_prefill = last_step_prefill_,
            .options = options_,
            .min_speculative_tokens_required = 0,
            .enable_prefix_cache = true,
            .decode_admission = &admission_,
        } {}

  void schedule(SchedulerPolicy& policy,
                size_t token_budget,
                size_t seq_budget = 16) {
    ScheduleBudget budget{
        .remaining_token_budget = token_budget,
        .remaining_seq_budget = seq_budget,
        .latency_budget = std::numeric_limits<double>::max(),
        .estimate_latency = 0,
        .num_preempted_requests = 0,
    };
    std::vector<std::shared_ptr<Request>> finished;
    policy.schedule(state_, budget, finished);
  }

  // Applies the scheduled step: each sequence caches its budget of tokens.
  void advance() {
    for (size_t i = 0; i < running_sequences_.size(); ++i) {
      running_sequences_[i]->kv_state().incr_kv_cache_tokens_num(
          running_budgets_[i]);
    }
  }

  void add_waiter(std::shared_ptr<Request> request) {
    waiting_.emplace_back(DecodeRestoreEntry{.request = std::move(request),
                                             .started_at = absl::Now()});
  }

  SchedulerState& state() { return state_; }
  DecodeAdmission& admission() { return admission_; }
  DequeQueue& decode_queue() { return decode_queue_; }
  DequeQueue& chunk_queue() { return chunk_queue_; }
  std::deque<DecodeRestoreEntry>& waiting() { return waiting_; }
  const std::vector<Sequence*>& running_sequences() const {
    return running_sequences_;
  }
  const std::vector<size_t>& running_budgets() const {
    return running_budgets_;
  }

 private:
  ContinuousScheduler::Options options_;
  DecodeAdmission admission_;
  DequeQueue prefill_queue_;
  DequeQueue chunk_queue_;
  DequeQueue decode_queue_;
  std::list<std::shared_ptr<Request>> unified_queue_;
  std::deque<DecodeRestoreEntry> waiting_;
  std::vector<std::shared_ptr<Request>> running_requests_;
  std::vector<Sequence*> running_sequences_;
  std::vector<size_t> running_budgets_;
  bool last_step_prefill_ = false;
  ModelArgs model_args_;
  SchedulerState state_;
};

// A preempted decode: one generated token, no blocks, waiting for restore.
std::shared_ptr<Request> make_restore_waiter(int32_t prompt_len,
                                             int32_t max_tokens,
                                             int32_t dp_rank) {
  std::shared_ptr<Request> request = generate_request({prompt_len},
                                                      {max_tokens},
                                                      std::nullopt,
                                                      std::nullopt,
                                                      /*max_context_len=*/4096)
                                         .front();
  Sequence* sequence = request->sequences().front().get();
  sequence->kv_state().set_kv_cache_tokens_num(prompt_len);
  sequence->append_token(Token(1));
  sequence->reset();
  sequence->set_dp_rank(dp_rank);
  request->set_preempted();
  return request;
}

// A decode-stage request holding device blocks for its prompt.
std::shared_ptr<Request> make_running_decode(BlockManagerPool& pool,
                                             int32_t prompt_len,
                                             int32_t max_tokens,
                                             int32_t dp_rank) {
  std::shared_ptr<Request> request = generate_request({prompt_len},
                                                      {max_tokens},
                                                      std::nullopt,
                                                      std::nullopt,
                                                      /*max_context_len=*/4096)
                                         .front();
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(dp_rank);
  EXPECT_TRUE(pool.BlockManagerPool::allocate(sequence, prompt_len));
  sequence->kv_state().set_kv_cache_tokens_num(prompt_len);
  sequence->append_token(Token(1));
  return request;
}

// Holds `num_blocks` device blocks on `dp_rank` outside the scheduler, like a
// PD reservation whose KV is still in transfer.
std::shared_ptr<Request> hold_blocks(BlockManagerPool& pool,
                                     int32_t num_blocks,
                                     int32_t dp_rank) {
  std::shared_ptr<Request> request = generate_request({num_blocks * 16},
                                                      {1},
                                                      std::nullopt,
                                                      std::nullopt,
                                                      /*max_context_len=*/4096)
                                         .front();
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(dp_rank);
  EXPECT_TRUE(pool.BlockManagerPool::allocate(sequence, num_blocks * 16));
  return request;
}

BatchMode decode_first_mode() {
  return BatchMode{.enable_mix_batch = true,
                   .enable_chunked_prefill = true,
                   .priority_strategy = "fcfs"};
}

class HostRestoreConfig final {
 private:
  ScopedConfigValue<int32_t> reserved_tokens_{
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
      0};
};

std::shared_ptr<Request> make_pd_decode(BlockManagerPool& pool,
                                        int32_t num_outputs = 1) {
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(64);
  stopping.set_max_context_len(4096);
  stopping.set_ignore_eos(true);
  RequestState state("prompt",
                     std::vector<int32_t>(16, 0),
                     RequestSamplingParam(),
                     SchedulerParam(),
                     stopping,
                     /*seq_capacity=*/4096,
                     /*n=*/num_outputs,
                     /*best_of=*/num_outputs,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     /*enable_schedule_overlap=*/false,
                     nullptr,
                     nullptr);
  auto request = std::make_shared<Request>("decode", "", "", std::move(state));
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(0);
  EXPECT_TRUE(pool.BlockManagerPool::allocate(sequence, /*num_tokens=*/16));
  sequence->kv_state().set_kv_cache_tokens_num(16);
  sequence->append_token(Token(1));
  return request;
}

class PdDecodeFcfsTest : public testing::TestWithParam<std::tuple<bool, bool>> {
 protected:
  std::unique_ptr<SchedulerPolicy> make_policy(
      const ContinuousScheduler::Options& options) const {
    BatchMode mode{.enable_mix_batch = std::get<0>(GetParam()),
                   .enable_chunked_prefill = true,
                   .priority_strategy = "fcfs"};
    return create_scheduler_policy(mode, options);
  }

  void set_requeue_state(SchedulerState& state) const {
    state.last_step_prefill = std::get<1>(GetParam());
  }
};

}  // namespace

TEST_P(PdDecodeFcfsTest, OlderWaiterIsNotStarvedByRepeatedPdArrivals) {
  HostRestoreConfig config;
  // Exclude memory pressure while arrivals continue until natural completion.
  HostRestoreBlockPool pool(/*num_blocks=*/128, /*dp_size=*/1);
  auto options = make_restore_options(/*token_budget=*/2, /*dp_size=*/1);
  options.max_seqs_per_batch() = 2;
  auto policy = make_policy(options);
  RestoreHarness harness(&pool, options);
  set_requeue_state(harness.state());
  auto active = make_pd_decode(pool);
  auto old_waiter = make_pd_decode(pool);
  harness.state().running_requests.emplace_back(active);
  harness.decode_queue().push(old_waiter);
  folly::MPMCQueue<std::shared_ptr<Request>> incoming(2);

  for (int32_t round = 0; round < 64 && !old_waiter->finished(); ++round) {
    SCOPED_TRACE(round);
    ASSERT_TRUE(incoming.write(make_pd_decode(pool)));
    policy->drain_request_queue(harness.state(), incoming);
    harness.schedule(*policy, /*token_budget=*/2, /*seq_budget=*/2);
    ASSERT_EQ(harness.state().running_requests.size(), 2u);
    EXPECT_NE(std::find(harness.state().running_requests.begin(),
                        harness.state().running_requests.end(),
                        old_waiter),
              harness.state().running_requests.end());
    EXPECT_NE(std::find(harness.state().running_requests.begin(),
                        harness.state().running_requests.end(),
                        active),
              harness.state().running_requests.end());
    EXPECT_EQ(harness.decode_queue().size(), static_cast<size_t>(round + 1));
    update_requests(harness.state().running_requests);
  }

  ASSERT_TRUE(old_waiter->finished());
  ASSERT_TRUE(active->finished());
  EXPECT_EQ(policy->collect_finished(harness.state()).size(), 2u);
  EXPECT_FALSE(old_waiter->sequences().front()->has_any_blocks());
  EXPECT_FALSE(active->sequences().front()->has_any_blocks());
  harness.schedule(*policy, /*token_budget=*/2, /*seq_budget=*/2);
  EXPECT_EQ(std::find(harness.state().running_requests.begin(),
                      harness.state().running_requests.end(),
                      old_waiter),
            harness.state().running_requests.end());
}

TEST_P(PdDecodeFcfsTest, TerminalHandoffsReleaseBlocksAtEveryAdmissionStage) {
  for (bool enable_prefix_cache : {false, true}) {
    // Terminate before drain, while staged, or at the decode queue's tail.
    for (int32_t stage : {0, 1, 2}) {
      SCOPED_TRACE(enable_prefix_cache);
      SCOPED_TRACE(stage);
      HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/1);
      auto options = make_restore_options(/*token_budget=*/2, /*dp_size=*/1);
      auto policy = make_policy(options);
      RestoreHarness harness(&pool, options);
      set_requeue_state(harness.state());
      harness.state().enable_prefix_cache = enable_prefix_cache;
      auto live = make_pd_decode(pool);
      auto finished = make_pd_decode(pool);
      auto cancelled = make_pd_decode(pool, /*num_outputs=*/2);
      harness.decode_queue().push(live);
      auto terminate = [&]() {
        finished->sequences().front()->finish();
        cancelled->set_cancel();
      };
      if (stage == 0) {
        terminate();
      }
      folly::MPMCQueue<std::shared_ptr<Request>> incoming(2);
      ASSERT_TRUE(incoming.write(finished));
      ASSERT_TRUE(incoming.write(cancelled));
      policy->drain_request_queue(harness.state(), incoming);
      if (stage == 2) {
        harness.schedule(*policy, /*token_budget=*/0, /*seq_budget=*/0);
        ASSERT_EQ(harness.decode_queue().size(), 3u);
      }
      const size_t sequence_count = cancelled->sequences().size();
      const size_t free_before = pool.num_free_blocks()[0];
      terminate();
      size_t release_calls = 0;
      harness.state().release_failed_request =
          [&release_calls](const std::shared_ptr<Request>& /*request*/) {
            ++release_calls;
          };

      EXPECT_EQ(policy->collect_finished(harness.state()).size(), 2u);
      EXPECT_EQ(release_calls, 2u);
      EXPECT_EQ(pool.num_free_blocks()[0], free_before + 2);
      EXPECT_FALSE(finished->sequences()[0]->has_any_blocks());
      for (const auto& sequence : cancelled->sequences()) {
        EXPECT_FALSE(sequence->has_any_blocks());
      }
      EXPECT_EQ(cancelled->sequences().size(), sequence_count);
      EXPECT_TRUE(policy->collect_finished(harness.state()).empty());
      EXPECT_EQ(release_calls, 2u);
      harness.schedule(*policy, /*token_budget=*/0, /*seq_budget=*/0);
      EXPECT_TRUE(harness.state().running_requests.empty());
      EXPECT_TRUE(harness.state().prefill_queue.empty());
      ASSERT_EQ(harness.decode_queue().size(), 1u);
      EXPECT_EQ(harness.decode_queue().top(), live);
      EXPECT_TRUE(live->sequences()[0]->has_any_blocks());
    }
  }
}

TEST_P(PdDecodeFcfsTest, PartiallyFinishedHandoffPreservesLiveBlocks) {
  for (bool enable_prefix_cache : {false, true}) {
    SCOPED_TRACE(enable_prefix_cache);
    HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/1);
    auto options = make_restore_options(/*token_budget=*/1, /*dp_size=*/1);
    auto policy = make_policy(options);
    RestoreHarness harness(&pool, options);
    set_requeue_state(harness.state());
    harness.state().enable_prefix_cache = enable_prefix_cache;
    auto request = make_pd_decode(pool, /*num_outputs=*/2);
    ASSERT_TRUE(request->expand_sequences());
    Sequence* finished = request->sequences()[0].get();
    Sequence* live = request->sequences()[1].get();
    live->set_dp_rank(0);
    ASSERT_TRUE(pool.BlockManagerPool::allocate(live, /*num_tokens=*/16));
    live->kv_state().set_kv_cache_tokens_num(16);
    live->append_token(Token(1));
    const int32_t live_block_id =
        live->kv_state().blocks(BlockType::KV)[0].id();
    const size_t free_before = pool.num_free_blocks()[0];
    finished->finish();
    folly::MPMCQueue<std::shared_ptr<Request>> incoming(2);
    ASSERT_TRUE(incoming.write(request));

    policy->drain_request_queue(harness.state(), incoming);
    EXPECT_TRUE(finished->has_any_blocks());
    EXPECT_TRUE(policy->collect_finished(harness.state()).empty());
    harness.schedule(*policy, /*token_budget=*/0, /*seq_budget=*/0);
    EXPECT_FALSE(finished->has_any_blocks());
    ASSERT_TRUE(live->has_any_blocks());
    EXPECT_EQ(live->kv_state().blocks(BlockType::KV)[0].id(), live_block_id);
    EXPECT_EQ(pool.num_free_blocks()[0], free_before + 1);
    harness.schedule(*policy, /*token_budget=*/1, /*seq_budget=*/1);
    EXPECT_EQ(harness.running_sequences(), (std::vector<Sequence*>{live}));
    live->finish();
    EXPECT_EQ(policy->collect_finished(harness.state()),
              (std::vector<std::shared_ptr<Request>>{request}));
    EXPECT_FALSE(live->has_any_blocks());
  }
}

INSTANTIATE_TEST_SUITE_P(AllBatchModes,
                         PdDecodeFcfsTest,
                         testing::Combine(testing::Bool(), testing::Bool()));

TEST(SchedulerPolicyTest, PdHandoffsExpandOnceAndPreserveNonFcfsAdmission) {
  for (bool mix_batch : {false, true}) {
    for (const std::string strategy : {"fcfs", "priority", "deadline"}) {
      for (bool enable_prefix_cache : {false, true}) {
        SCOPED_TRACE(mix_batch);
        SCOPED_TRACE(strategy);
        SCOPED_TRACE(enable_prefix_cache);
        HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/1);
        auto options = make_restore_options(/*token_budget=*/2, /*dp_size=*/1);
        BatchMode mode{.enable_mix_batch = mix_batch,
                       .enable_chunked_prefill = true,
                       .priority_strategy = strategy};
        auto policy = create_scheduler_policy(mode, options);
        RestoreHarness harness(&pool, options);
        harness.state().enable_prefix_cache = enable_prefix_cache;
        auto request = make_pd_decode(pool, /*num_outputs=*/2);
        folly::MPMCQueue<std::shared_ptr<Request>> incoming(2);
        ASSERT_TRUE(incoming.write(request));

        policy->drain_request_queue(harness.state(), incoming);
        EXPECT_TRUE(harness.decode_queue().empty());
        EXPECT_EQ(harness.state().running_requests.size(),
                  strategy == "fcfs" ? 0u : 1u);
        EXPECT_EQ(request->sequences().size(), enable_prefix_cache ? 1u : 2u);
        EXPECT_EQ(pool.cache_calls(), 0u);
        harness.schedule(*policy, /*token_budget=*/0, /*seq_budget=*/0);
        EXPECT_EQ(request->sequences().size(), 2u);
        EXPECT_EQ(pool.cache_calls(), enable_prefix_cache ? 1u : 0u);
        EXPECT_FALSE(request->expand_sequences());
        ASSERT_EQ(harness.decode_queue().size(), 1u);
        EXPECT_EQ(harness.decode_queue().top(), request);
        EXPECT_EQ(request->queue_to_batch_latency_ms(), -1.0);
        harness.schedule(*policy, /*token_budget=*/1, /*seq_budget=*/1);
        const double first_batch_latency = request->queue_to_batch_latency_ms();
        EXPECT_GE(first_batch_latency, 0.0);
        harness.schedule(*policy, /*token_budget=*/2, /*seq_budget=*/2);
        EXPECT_EQ(request->queue_to_batch_latency_ms(), first_batch_latency);
      }
    }
  }
}

namespace {

class CountingWaiterCall final : public Call {
 public:
  CountingWaiterCall(brpc::Controller* controller, bool disconnected)
      : Call(controller), disconnected_(disconnected) {}

  bool is_disconnected() const override {
    ++poll_count_;
    return disconnected_;
  }

  int32_t poll_count() const { return poll_count_; }

 private:
  const bool disconnected_;
  mutable int32_t poll_count_ = 0;
};

using QueuedDecodeTestParam = std::tuple<std::string, bool, bool, bool>;

class QueuedCancelledDecodeTest
    : public testing::TestWithParam<QueuedDecodeTestParam> {};

std::string queued_decode_test_name(
    const testing::TestParamInfo<QueuedDecodeTestParam>& info) {
  return std::get<0>(info.param) +
         (std::get<1>(info.param) ? "_decode_first" : "_prefill_first") +
         (std::get<2>(info.param) ? "_linear" : "_kv");
}

}  // namespace

TEST_P(QueuedCancelledDecodeTest,
       ReleasesResourcesWithoutConsumingBatchBudget) {
  const auto& [strategy, decode_first, linear_attention, cancel_after_collect] =
      GetParam();
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/1,
      /*max_seqs_per_batch=*/1,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/4,
      /*dp_size=*/1,
      strategy);
  BatchMode mode{.enable_mix_batch = decode_first,
                 .enable_chunked_prefill = true,
                 .priority_strategy = strategy};
  std::unique_ptr<SchedulerPolicy> policy;
  if (decode_first) {
    policy = std::make_unique<DecodeFirstPolicy>(mode, options);
  } else {
    policy = std::make_unique<PrefillFirstPolicy>(mode, options);
  }
  FakeEngine engine(/*num_blocks=*/16,
                    /*block_size=*/4,
                    /*enable_prefix_cache=*/false,
                    linear_attention);
  ProfileManager::Options profile_options;
  profile_options.max_tokens_per_batch(1).max_seqs_per_batch(1);
  ProfileManager profile_manager(&engine, profile_options);
  BlockManagerPool* pool = engine.block_manager_pool();
  const std::vector<size_t> initial_free_blocks = pool->num_free_blocks();
  brpc::Controller controller;
  CountingWaiterCall connected_call(&controller, /*disconnected=*/false);
  CountingWaiterCall disconnected_call(&controller, /*disconnected=*/true);
  auto requests = generate_request(
      {7, 7, 7},
      {8, 8, 8},
      std::nullopt,
      std::vector<int32_t>{static_cast<int32_t>(RequestPriority::HIGH),
                           static_cast<int32_t>(RequestPriority::NORMAL),
                           static_cast<int32_t>(RequestPriority::LOW)},
      /*max_context_len=*/64);
  DequeQueue prefill_queue;
  DequeQueue chunk_queue;
  std::unique_ptr<RequestPriorityQueue> decode_queue;
  if (strategy == "fcfs" || strategy == "multi_slo_and_prio") {
    decode_queue = std::make_unique<DequeQueue>();
  } else {
    decode_queue = std::make_unique<SetQueue>(
        create_comparator(strategy, /*reverse=*/true));
  }
  for (size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    request->state().call_ = &connected_call;
    Sequence* sequence = request->sequences().front().get();
    ASSERT_TRUE(pool->try_allocate(sequence));
    sequence->append_token(Token(1));
    ASSERT_FALSE(sequence->is_prefill_stage());
    ASSERT_GT(sequence->kv_state().num_blocks(BlockType::KV), 0u);
    ASSERT_EQ(sequence->has_block(BlockType::LINEAR), linear_attention);
    ASSERT_FALSE(request->finished());
    // Ordered sets require distinct deadlines; equal keys would collapse
    // these requests into one entry under the deadline comparator.
    request->state().scheduler_param.tpot_slo_ms =
        static_cast<int32_t>((index + 1) * 1000);
    request->set_deadline_ms();
    if (decode_queue->supports_sort()) {
      decode_queue->push(request, /*if_back=*/true);
    } else {
      decode_queue->push(request);
    }
  }
  ASSERT_EQ(decode_queue->size(), 3u);
  const std::shared_ptr<Request> cancelled =
      cancel_after_collect ? decode_queue->top() : decode_queue->back();
  Sequence* cancelled_sequence = cancelled->sequences().front().get();
  const size_t cancelled_kv_blocks =
      cancelled_sequence->kv_state().num_blocks(BlockType::KV);
  const std::vector<size_t> allocated_free_blocks = pool->num_free_blocks();
  std::vector<std::shared_ptr<Request>> live_requests;
  live_requests.reserve(2);
  for (const auto& request : *decode_queue) {
    if (request == cancelled) {
      continue;
    }
    live_requests.emplace_back(request);
  }
  std::list<std::shared_ptr<Request>> unified_queue;
  std::deque<DecodeRestoreEntry> decode_restore_waiting;
  std::vector<std::shared_ptr<Request>> running_requests;
  std::vector<Sequence*> running_sequences;
  std::vector<size_t> running_sequence_budgets;
  running_requests.reserve(1);
  running_sequences.reserve(1);
  running_sequence_budgets.reserve(1);
  bool last_step_prefill = false;
  int32_t release_calls = 0;
  SchedulerState state{
      .prefill_queue = prefill_queue,
      .chunk_queue = chunk_queue,
      .decode_queue = *decode_queue,
      .unified_queue = unified_queue,
      .decode_restore_waiting = decode_restore_waiting,
      .running_requests = running_requests,
      .running_sequences = running_sequences,
      .running_sequences_budgets = running_sequence_budgets,
      .kv_cache_manager = pool,
      .profile_manager = &profile_manager,
      .response_processor = nullptr,
      .model_args = engine.model_args(),
      .last_step_prefill = last_step_prefill,
      .options = options,
      .min_speculative_tokens_required = 0,
      .enable_prefix_cache = false,
      .release_failed_request =
          [&](const std::shared_ptr<Request>& request) {
            EXPECT_EQ(request, cancelled);
            ++release_calls;
          },
  };
  ScheduleBudget budget{
      .remaining_token_budget = 1,
      .remaining_seq_budget = 1,
      .latency_budget = std::numeric_limits<double>::max(),
      .estimate_latency = 0,
      .num_preempted_requests = 0,
  };
  if (!cancel_after_collect) {
    // A cancelled tail must retire even when higher-priority live waiters
    // consume the entire next batch, or no decode budget is available.
    // Only the Call knows about the disconnect; no set_cancel() notification
    // exists until collect_finished polls the tail's connection status.
    cancelled->state().call_ = &disconnected_call;
    ASSERT_FALSE(cancelled->cancelled());
  }
  auto finished = policy->collect_finished(state);
  EXPECT_EQ(connected_call.poll_count(), cancel_after_collect ? 3 : 2);
  EXPECT_EQ(disconnected_call.poll_count(), cancel_after_collect ? 0 : 1);
  // Check both immediately after collection and after batch admission:
  // reclamation must be prompt and must not run twice.
  const auto expect_retired = [&] {
    EXPECT_EQ(finished, (std::vector<std::shared_ptr<Request>>{cancelled}));
    EXPECT_EQ(release_calls, 1);
    EXPECT_FALSE(cancelled_sequence->has_any_blocks());
    EXPECT_FALSE(cancelled_sequence->has_block(BlockType::LINEAR));
    EXPECT_EQ(pool->num_free_blocks().front(),
              allocated_free_blocks.front() + cancelled_kv_blocks);
  };
  const auto expect_live_queue = [&] {
    ASSERT_EQ(decode_queue->size(), live_requests.size());
    EXPECT_EQ(decode_queue->top(), live_requests.front());
    EXPECT_EQ(decode_queue->back(), live_requests.back());
  };
  if (cancel_after_collect) {
    ASSERT_TRUE(finished.empty());
    cancelled->set_cancel();
  } else {
    EXPECT_TRUE(cancelled->cancelled());
    ASSERT_NO_FATAL_FAILURE(expect_live_queue());
    EXPECT_TRUE(policy->collect_finished(state).empty());
    expect_retired();
    budget.remaining_token_budget = 0;
    budget.remaining_seq_budget = 0;
    policy->schedule(state, budget, finished);
    EXPECT_TRUE(running_requests.empty());
    EXPECT_TRUE(running_sequences.empty());
    ASSERT_NO_FATAL_FAILURE(expect_live_queue());
    budget.remaining_token_budget = 1;
    budget.remaining_seq_budget = 1;
  }
  policy->schedule(state, budget, finished);

  expect_retired();
  EXPECT_EQ(running_requests,
            (std::vector<std::shared_ptr<Request>>{live_requests.front()}));
  EXPECT_EQ(
      running_sequences,
      (std::vector<Sequence*>{live_requests.front()->sequences()[0].get()}));
  EXPECT_EQ(running_sequence_budgets, (std::vector<size_t>{1}));
  ASSERT_EQ(decode_queue->size(), 1u);
  EXPECT_EQ(decode_queue->top(), live_requests.back());
  EXPECT_TRUE(prefill_queue.empty());
  EXPECT_EQ(budget.remaining_token_budget, 0u);
  EXPECT_EQ(budget.remaining_seq_budget, 0u);
  EXPECT_EQ(budget.num_preempted_requests, 0u);
  for (const auto& request : live_requests) {
    EXPECT_GT(request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
              0u);
    EXPECT_EQ(request->sequences()[0]->has_block(BlockType::LINEAR),
              linear_attention);
    pool->deallocate(request.get());
  }
  EXPECT_EQ(pool->num_free_blocks(), initial_free_blocks);
}

TEST(SchedulerPolicyTest, CollectFinishedPollsUnscannedSuffixOnce) {
  HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/1);
  const std::vector<size_t> initial_free_blocks = pool.num_free_blocks();
  auto options = make_restore_options(/*token_budget=*/1, /*dp_size=*/1);
  auto policy = create_scheduler_policy(decode_first_mode(), options);
  RestoreHarness harness(&pool, options);
  brpc::Controller controller;
  CountingWaiterCall head_call(&controller, /*disconnected=*/true);
  CountingWaiterCall tail_call(&controller, /*disconnected=*/true);
  auto head = make_pd_decode(pool);
  auto tail = make_pd_decode(pool);
  head->state().call_ = &head_call;
  tail->state().call_ = &tail_call;
  harness.decode_queue().push(head, /*if_back=*/true);
  harness.decode_queue().push(tail, /*if_back=*/true);

  // Pre-scan stops at the head. The drain must reuse that poll while still
  // detecting the disconnected tail, which has not yet been visited.
  auto finished = policy->collect_finished(harness.state());

  EXPECT_EQ(head_call.poll_count(), 1);
  EXPECT_EQ(tail_call.poll_count(), 1);
  EXPECT_TRUE(head->cancelled());
  EXPECT_TRUE(tail->cancelled());
  EXPECT_EQ(finished, (std::vector<std::shared_ptr<Request>>{head, tail}));
  EXPECT_TRUE(harness.decode_queue().empty());
  EXPECT_EQ(pool.num_free_blocks(), initial_free_blocks);
}

// Tail collection depends on queue ordering, so cover every queue strategy.
INSTANTIATE_TEST_SUITE_P(CancelledTail,
                         QueuedCancelledDecodeTest,
                         testing::Combine(testing::Values("fcfs",
                                                          "priority",
                                                          "deadline",
                                                          "multi_slo_and_prio"),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(false)),
                         queued_decode_test_name);

// Admission uses the same terminal check for all strategies. One ordered
// queue covers this later cancellation without repeating the full matrix.
INSTANTIATE_TEST_SUITE_P(CancelledBeforeAdmission,
                         QueuedCancelledDecodeTest,
                         testing::Combine(testing::Values("priority"),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(true)),
                         queued_decode_test_name);

TEST(SchedulerPolicyTest, TerminalRequestsBypassExpansionAndAdmission) {
  for (bool mix_batch : {false, true}) {
    for (const std::string strategy :
         {"fcfs", "priority", "deadline", "multi_slo_and_prio"}) {
      for (bool enable_prefix_cache : {false, true}) {
        SCOPED_TRACE(mix_batch);
        SCOPED_TRACE(strategy);
        SCOPED_TRACE(enable_prefix_cache);
        HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/1);
        const size_t free_initial = pool.num_free_blocks()[0];
        auto options = make_restore_options(/*token_budget=*/2, /*dp_size=*/1);
        BatchMode mode{.enable_mix_batch = mix_batch,
                       .enable_chunked_prefill = true,
                       .priority_strategy = strategy};
        auto policy = create_scheduler_policy(mode, options);
        RestoreHarness harness(&pool, options);
        harness.state().enable_prefix_cache = enable_prefix_cache;
        auto finished = make_pd_decode(pool);
        auto cancelled = make_pd_decode(pool, /*num_outputs=*/2);
        finished->sequences()[0]->kv_state().set_kv_cache_tokens_num(0);
        cancelled->sequences()[0]->kv_state().set_kv_cache_tokens_num(0);
        finished->sequences()[0]->finish();
        cancelled->set_cancel();
        folly::MPMCQueue<std::shared_ptr<Request>> incoming(2);
        ASSERT_TRUE(incoming.write(finished));
        ASSERT_TRUE(incoming.write(cancelled));
        size_t release_calls = 0;
        harness.state().release_failed_request =
            [&release_calls](const std::shared_ptr<Request>& /*request*/) {
              ++release_calls;
            };

        policy->drain_request_queue(harness.state(), incoming);

        EXPECT_TRUE(harness.state().prefill_queue.empty());
        EXPECT_TRUE(harness.decode_queue().empty());
        EXPECT_TRUE(harness.state().unified_queue.empty());
        EXPECT_EQ(cancelled->sequences().size(), 1u);
        EXPECT_EQ(pool.cache_calls(), 0u);
        EXPECT_EQ(policy->collect_finished(harness.state()).size(), 2u);
        EXPECT_EQ(release_calls, 2u);
        EXPECT_EQ(pool.num_free_blocks()[0], free_initial);
        EXPECT_TRUE(policy->collect_finished(harness.state()).empty());
        EXPECT_EQ(release_calls, 2u);
      }
    }
  }
}

TEST(SchedulerPolicyTest, ChunkedAdmissionPreservesPrefetchDpRank) {
  for (int32_t dp_rank : {0, 1}) {
    SCOPED_TRACE(dp_rank);
    HostRestoreBlockPool pool(/*num_blocks=*/16, /*dp_size=*/2);
    HostRestoreBlockPool host_pool(/*num_blocks=*/16, /*dp_size=*/2);
    ContinuousScheduler::Options options = create_scheduler_options(
        /*max_tokens_per_batch=*/16,
        /*max_seqs_per_batch=*/16,
        /*num_speculative_tokens=*/0,
        /*max_tokens_per_chunk_for_prefill=*/16,
        /*dp_size=*/2);
    options.enable_chunked_prefill() = true;
    options.enable_disagg_pd() = true;
    options.instance_role() = InstanceRole::PREFILL;
    BatchMode mode{.enable_mix_batch = false,
                   .enable_chunked_prefill = true,
                   .priority_strategy = "fcfs"};
    PrefillFirstPolicy policy(mode, options);
    RestoreHarness harness(&pool, options);
    auto held = hold_blocks(pool, /*num_blocks=*/1, dp_rank);
    ASSERT_EQ(pool.select_dp_rank(), 1 - dp_rank);
    auto request =
        generate_request({32}, {1}, std::nullopt, std::nullopt, 4096).front();
    Sequence* sequence = request->sequences().front().get();
    sequence->set_dp_rank(dp_rank);
    auto prefetched = hold_blocks(host_pool, /*num_blocks=*/1, dp_rank);
    const auto host_blocks =
        prefetched->sequences().front()->kv_state().blocks(BlockType::KV);
    sequence->host_kv_state().add_blocks(
        BlockType::KV,
        std::vector<Block>(host_blocks.begin(), host_blocks.end()));
    ASSERT_TRUE(sequence->host_kv_state().has_any_blocks());
    ASSERT_FALSE(sequence->kv_state().has_any_blocks());
    ASSERT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
    harness.state().prefill_queue.push(request);

    harness.schedule(policy, /*token_budget=*/16);

    ASSERT_EQ(harness.running_sequences(), (std::vector<Sequence*>{sequence}));
    EXPECT_EQ(sequence->dp_rank(), dp_rank);
    EXPECT_EQ(pool.num_used_blocks()[dp_rank], 2u);
    EXPECT_EQ(pool.num_used_blocks()[1 - dp_rank], 0u);
    pool.deallocate(held.get());
    pool.deallocate(request.get());
  }
}

TEST(DecodeRestoreTest, BatchesRestoresAlongsideRunningDecodes) {
  HostRestoreConfig config;
  HostRestoreBlockPool pool(/*num_blocks=*/64, /*dp_size=*/1);
  ContinuousScheduler::Options options =
      make_restore_options(/*token_budget=*/256, /*dp_size=*/1);
  DecodeFirstPolicy policy(decode_first_mode(), options);
  RestoreHarness harness(&pool, options);
  auto decode = make_running_decode(pool, 32, 64, /*dp_rank=*/0);
  harness.decode_queue().push(decode);
  std::vector<std::shared_ptr<Request>> waiters;
  for (int32_t i = 0; i < 3; ++i) {
    waiters.emplace_back(make_restore_waiter(32, 8, /*dp_rank=*/0));
    harness.add_waiter(waiters.back());
  }

  harness.schedule(policy, 256);

  EXPECT_EQ(harness.running_sequences(),
            (std::vector<Sequence*>{decode->sequences()[0].get(),
                                    waiters[0]->sequences()[0].get(),
                                    waiters[1]->sequences()[0].get(),
                                    waiters[2]->sequences()[0].get()}));
  EXPECT_TRUE(harness.waiting().empty());
  // Restores are still in prefill stage, so admission stays closed.
  EXPECT_TRUE(harness.admission().paused());

  harness.advance();
  harness.schedule(policy, 256);

  EXPECT_EQ(harness.running_sequences().size(), 4u);
  EXPECT_FALSE(harness.admission().paused());
}

TEST(DecodeRestoreTest, PerRankFifoDoesNotBlockOtherRank) {
  HostRestoreConfig config;
  HostRestoreBlockPool pool(/*num_blocks=*/6, /*dp_size=*/2);
  ContinuousScheduler::Options options =
      make_restore_options(/*token_budget=*/256, /*dp_size=*/2);
  DecodeFirstPolicy policy(decode_first_mode(), options);
  RestoreHarness harness(&pool, options);
  auto decode = make_running_decode(pool, 48, 64, /*dp_rank=*/0);
  harness.decode_queue().push(decode);
  auto blocked = make_restore_waiter(32, 8, /*dp_rank=*/0);
  auto other = make_restore_waiter(32, 8, /*dp_rank=*/1);
  harness.add_waiter(blocked);
  harness.add_waiter(other);

  harness.schedule(policy, 256);

  // Rank 0 has one free block left after the decode grows; the rank-1 waiter
  // behind the blocked head still restores in the same step.
  EXPECT_EQ(harness.running_sequences(),
            (std::vector<Sequence*>{decode->sequences()[0].get(),
                                    other->sequences()[0].get()}));
  ASSERT_EQ(harness.waiting().size(), 1u);
  EXPECT_EQ(harness.waiting().front().request, blocked);
  EXPECT_FALSE(blocked->sequences()[0]->kv_state().has_any_blocks());
}

TEST(DecodeRestoreTest, RestoreKeepsDecodeReserve) {
  for (int32_t reserved_tokens : {0, 96}) {
    HostRestoreConfig config;
    ScopedConfigValue<int32_t> reserve(
        SchedulerConfig::get_instance().decode_reserved_tokens_per_request(),
        reserved_tokens);
    HostRestoreBlockPool pool(/*num_blocks=*/11, /*dp_size=*/1);
    ContinuousScheduler::Options options =
        make_restore_options(/*token_budget=*/256, /*dp_size=*/1);
    DecodeFirstPolicy policy(decode_first_mode(), options);
    RestoreHarness harness(&pool, options);
    auto decode = make_running_decode(pool, 32, 64, /*dp_rank=*/0);
    harness.decode_queue().push(decode);
    auto waiter = make_restore_waiter(32, 8, /*dp_rank=*/0);
    harness.add_waiter(waiter);

    harness.schedule(policy, 256);

    // 7 free blocks: the waiter needs 3 for its tokens, plus 1 of its own
    // reserve and 4 for the running decode when the reserve is enabled.
    EXPECT_EQ(harness.waiting().empty(), reserved_tokens == 0)
        << "reserved_tokens=" << reserved_tokens;
  }
}

TEST(DecodeRestoreTest, PrefillFirstContinuesInflightRestoreFirst) {
  HostRestoreConfig config;
  HostRestoreBlockPool pool(/*num_blocks=*/32, /*dp_size=*/1);
  ContinuousScheduler::Options options =
      make_restore_options(/*token_budget=*/16, /*dp_size=*/1);
  options.max_tokens_per_chunk_for_prefill() = 16;
  BatchMode mode{.enable_mix_batch = false,
                 .enable_chunked_prefill = true,
                 .priority_strategy = "fcfs"};
  PrefillFirstPolicy policy(mode, options);
  RestoreHarness harness(&pool, options);
  auto first = make_restore_waiter(48, 8, /*dp_rank=*/0);
  harness.add_waiter(first);
  harness.schedule(policy, 16);
  ASSERT_EQ(harness.running_sequences(),
            (std::vector<Sequence*>{first->sequences()[0].get()}));
  harness.advance();
  auto next = make_restore_waiter(32, 8, /*dp_rank=*/0);
  harness.add_waiter(next);

  harness.schedule(policy, 16);

  EXPECT_EQ(harness.running_sequences(),
            (std::vector<Sequence*>{first->sequences()[0].get()}));
  ASSERT_EQ(harness.waiting().size(), 1u);
  EXPECT_EQ(harness.waiting().front().request, next);
}

TEST(DecodeRestoreTest, ComputesDecodeRankLoad) {
  HostRestoreBlockPool pool(/*num_blocks=*/32, /*dp_size=*/2);
  ContinuousScheduler::Options options =
      make_restore_options(/*token_budget=*/256, /*dp_size=*/2);
  RestoreHarness harness(&pool, options);
  // 63 tokens left, capped at 20: 2 blocks.
  harness.decode_queue().push(make_running_decode(pool, 32, 64, 0));
  // 1 token left: 1 block.
  harness.decode_queue().push(make_running_decode(pool, 32, 2, 1));
  // In-flight restore on rank 1 holding 1 of its 4 blocks: 3 blocks to grow
  // plus min(20, 7) reserved tokens in 1 block.
  auto inflight = make_restore_waiter(48, 8, /*dp_rank=*/1);
  ASSERT_TRUE(
      pool.BlockManagerPool::allocate(inflight->sequences()[0].get(), 16));
  inflight->sequences()[0]->kv_state().set_kv_cache_tokens_num(16);
  harness.chunk_queue().push(inflight);

  const DecodeRankLoad load = compute_decode_rank_load(harness.state(), 20);
  EXPECT_EQ(load.reserved_blocks, (std::vector<size_t>{2, 5}));
  EXPECT_EQ(load.num_requests, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(load.requests.size(), 3u);
  EXPECT_EQ(compute_decode_rank_load(harness.state(), 0).reserved_blocks,
            (std::vector<size_t>{0, 3}));
}

TEST(DecodeRestoreTest, PrefillHandoffKeepsGrowthReserve) {
  ScopedConfigValue<int32_t> reserve_guard(
      SchedulerConfig::get_instance().decode_reserved_tokens_per_request(), 16);
  HostRestoreBlockPool pool(/*num_blocks=*/8, /*dp_size=*/1);
  RestoreHarness harness(
      &pool, make_restore_options(/*token_budget=*/256, /*dp_size=*/1));
  auto request = generate_request({32},
                                  {32},
                                  std::nullopt,
                                  std::nullopt,
                                  /*max_context_len=*/4096)
                     .front();
  Sequence* sequence = request->sequences().front().get();
  sequence->set_dp_rank(0);
  ASSERT_EQ(harness.admission().admit(request),
            DecodeAdmissionResult::ADMITTED);

  // The request retains its prompt allocation while it needs local prefill.
  sequence->kv_state().set_kv_cache_tokens_num(16);
  ASSERT_TRUE(sequence->is_prefill_stage());
  ASSERT_FALSE(request->preempted());
  for (int32_t phase = 0; phase < 3; ++phase) {
    SCOPED_TRACE(phase);
    if (phase == 1) {
      harness.chunk_queue().push(request);
    }
    if (phase == 2) {
      harness.chunk_queue().pop_top();
      sequence->kv_state().set_kv_cache_tokens_num(32);
      sequence->append_token(Token(/*token_id=*/1));
      ASSERT_FALSE(sequence->is_prefill_stage());
      harness.decode_queue().push(request);
    }
    const DecodeRankLoad load = compute_decode_rank_load(harness.state(), 16);
    harness.admission().publish(load);
    EXPECT_EQ(load.reserved_blocks[0], phase == 0 ? 0u : 1u);
    EXPECT_EQ(harness.admission().unscheduled_reserve_blocks(load)[0],
              phase == 0 ? 1u : 0u);

    // Seven usable blocks: two held, one reserved. A four-block arrival
    // with its own reserve cannot fit; a three-block arrival fits exactly.
    for (int32_t prompt_tokens : {64, 48}) {
      auto probe = generate_request({prompt_tokens},
                                    {32},
                                    std::nullopt,
                                    std::nullopt,
                                    /*max_context_len=*/4096)
                       .front();
      probe->sequences().front()->set_dp_rank(0);
      const DecodeAdmissionResult result = harness.admission().admit(probe);
      EXPECT_EQ(result,
                prompt_tokens == 64 ? DecodeAdmissionResult::RETRY_LATER
                                    : DecodeAdmissionResult::ADMITTED);
      probe->sequences().front()->reset();
      probe.reset();
      harness.admission().publish(load);
      EXPECT_EQ(pool.num_used_blocks()[0], 2u);
    }
  }
  sequence->reset();
}

namespace {
std::shared_ptr<Request> make_metadata_best_of(int32_t prompt_length,
                                               int32_t media_end,
                                               bool metadata_only,
                                               bool finished_source) {
  RequestSamplingParam sampling;
  sampling.logprobs = true;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(finished_source ? 1 : 8);
  stopping.set_max_context_len(4096);
  stopping.set_ignore_eos(true);
  RequestState state("x",
                     std::vector<int32_t>(prompt_length, 3),
                     sampling,
                     SchedulerParam(),
                     stopping,
                     /*seq_capacity=*/4096,
                     /*n=*/1,
                     /*best_of=*/3,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/false,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);
  state.multimodal_metadata_only = metadata_only;
  if (metadata_only) {
    MMDataItem item(MMType::IMAGE);
    auto& media = item.mutable_state();
    media.mutable_token_pos().offset = 1;
    media.mutable_token_pos().length = media_end - 1;
    media.mutable_mm_token_num() = media_end - 1;
    media.mutable_schedule_data().end_pos = media_end - 1;
    std::memset(media.mutable_schedule_data().key.data, 37, sizeof(XXH3Key));
    state.mm_data = MMData(MMType::IMAGE, MMItemVec{item});
  }
  return std::make_shared<Request>("best-of", "1", "1", std::move(state), "1");
}

// Runs the actual requeue -> expand_sequences -> real prefix owner -> policy
// schedule path. The donor lives on rank 1, so a default-rank cache probe is a
// miss. No tensors or pixels are supplied to the metadata-only candidates.
void check_best_of_schedule(int32_t prompt_length,
                            int32_t media_end,
                            bool metadata_only,
                            bool finished_source) {
  for (size_t num_lookahead_tokens : {0u, 1u}) {
    BlockManagerPool::Options pool_options;
    pool_options.num_blocks(32)
        .kv_block_size(4)
        .enable_prefix_cache(true)
        .num_lookahead_tokens(num_lookahead_tokens);
    const int32_t dp_size = metadata_only ? 2 : 1;
    const int32_t rank = dp_size - 1;
    BlockManagerPool pool(pool_options.dp_size(dp_size));
    auto options = make_restore_options(/*token_budget=*/64, dp_size);
    BatchMode mode = decode_first_mode();
    auto policy = create_scheduler_policy(mode, options);
    RestoreHarness harness(&pool, options);
    harness.state().enable_prefix_cache = true;
    FakeEngine profile_engine(32, 4);
    ProfileManager::Options profile_options;
    profile_options.max_tokens_per_batch(64).max_seqs_per_batch(16);
    ProfileManager profile(&profile_engine, profile_options);
    harness.state().profile_manager = &profile;
    FakeTokenizer tokenizer;
    AsyncResponseProcessor responses(&tokenizer,
                                     std::nullopt,
                                     /*enable_service_routing=*/false,
                                     /*disable_log_stats=*/true,
                                     [](std::shared_ptr<Request>) {});
    harness.state().response_processor = &responses;
    auto request = make_metadata_best_of(
        prompt_length, media_end, metadata_only, finished_source);
    Sequence* source = request->sequences()[0].get();
    source->set_dp_rank(rank);
    ASSERT_TRUE(pool.try_allocate(source));
    source->set_mrope_position_delta(-7);
    source->append_token(Token(42));
    EXPECT_EQ(source->finished(), finished_source);
    std::atomic<int32_t> terminals{0};
    request->state().output_func = [&terminals](const RequestOutput&) {
      ++terminals;
      return true;
    };
    harness.state().running_requests.emplace_back(request);
    const size_t exact_token_budget = static_cast<size_t>(
        2 * (prompt_length - 8) + (finished_source ? 0 : 1));
    harness.schedule(*policy,
                     exact_token_budget,
                     /*seq_budget=*/3);
    responses.wait_completion();
    ASSERT_EQ(request->sequences().size(), 3u);
    EXPECT_EQ(terminals.load(), 0);
    EXPECT_FALSE(request->has_terminal_outcome());
    EXPECT_EQ(harness.running_sequences().size(), finished_source ? 2u : 3u);
    // The cache owner shares two immutable full blocks, then allocates a
    // distinct writable block for each candidate's remaining text suffix.
    for (size_t index = 1; index < request->sequences().size(); ++index) {
      Sequence* candidate = request->sequences()[index].get();
      EXPECT_EQ(candidate->get_mrope_position_delta(), -7);
      EXPECT_EQ(candidate->dp_rank(), rank);
      EXPECT_EQ(candidate->kv_cache_tokens_num(), 8u);
      EXPECT_EQ(candidate->kv_state().shared_blocks_num(BlockType::KV), 2u);
      const auto blocks = candidate->kv_state().blocks(BlockType::KV);
      ASSERT_EQ(blocks.size(), 3u);
      const auto other =
          request->sequences()[index == 1 ? 2 : 1]->kv_state().blocks(
              BlockType::KV);
      EXPECT_EQ(blocks[0].id(), other[0].id());
      EXPECT_EQ(blocks[1].id(), other[1].id());
      EXPECT_NE(blocks[2].id(), other[2].id());
      if (metadata_only) {
        EXPECT_EQ(candidate->mm_data().items<MMItemVec>()[0].data().size(), 0u);
        ASSERT_TRUE(candidate->has_mrope_positions());
        const torch::Tensor suffix = candidate->mrope_positions().slice(
            /*dim=*/1, /*start=*/8, /*end=*/prompt_length);
        EXPECT_TRUE(torch::equal(suffix,
                                 torch::arange(/*start=*/1,
                                               /*end=*/prompt_length - 7,
                                               torch::kInt32)
                                     .expand({3, -1})));
        MMData scheduled = candidate->mm_data();
        UpdateMMItemScheduleStateVisitor visitor(
            /*computed_token_num=*/8,
            /*q_seq_len=*/prompt_length - 8,
            /*seq_idx=*/static_cast<int32_t>(index));
        scheduled.foreach (visitor);
        EXPECT_TRUE(visitor.mm_data_items_.empty());
        // Exercise the actual PreparedForwardInput consumer too: no media
        // processor or mRoPE generator may be needed for this suffix. Preparing
        // a candidate must not advance tokens until the global capacity commit.
        Batch batch;
        batch.add(candidate, /*allowed_max_token=*/prompt_length - 8);
        ModelArgs args;
        args.rope_scaling_rope_type("mrope");
        auto prepared = batch.prepare_forward_input_candidate(
            args, /*thread_pool=*/nullptr);
        EXPECT_TRUE(torch::equal(prepared.input().positions, suffix));
        EXPECT_FALSE(prepared.input().input_params.multimodal.mm_data.valid());
        EXPECT_EQ(candidate->kv_cache_tokens_num(), 8u);
        EXPECT_EQ(candidate->get_mrope_position_delta(), -7);
      }
    }
    size_t total_tokens = 0;
    for (size_t tokens : harness.state().running_sequences_budgets) {
      total_tokens += tokens;
    }
    EXPECT_EQ(total_tokens,
              static_cast<size_t>(2 * (prompt_length - 8) +
                                  (finished_source ? 0 : 1)));
    // Complete the text suffix and sample independently. The following policy
    // round must remain decode-only with no repeated expansion or terminal.
    harness.advance();
    for (Sequence* sequence : harness.running_sequences()) {
      sequence->append_token(Token(43));
    }
    if (!finished_source) {
      harness.schedule(*policy, /*token_budget=*/64);
      responses.wait_completion();
      EXPECT_EQ(terminals.load(), 0);
      EXPECT_EQ(request->sequences().size(), 3u);
    }
    pool.deallocate(request.get());
    pool.reset_prefix_cache();
    EXPECT_EQ(pool.num_used_blocks()[rank], 0u);
  }
}

TEST(VlmPDBestOfTest, DecodePolicySharesCompleteMediaPrefix) {
  check_best_of_schedule(12, 3, true, false);
}

TEST(VlmPDBestOfTest, PartialTextTailUsesPrivateWritableBlocks) {
  check_best_of_schedule(10, 3, true, false);
}

TEST(VlmPDBestOfTest, FinishedDonorPinsPrefixUntilCandidatesOwnIt) {
  check_best_of_schedule(12, 3, true, true);
}

TEST(VlmPDBestOfTest, OrdinaryTextBestOfRetainsPrefixSharing) {
  check_best_of_schedule(12, 3, false, false);
}

}  // namespace

// With token granularity a fresh request starts only on a fully ready first
// chunk; a started one runs up to its first missing image and then waits,
// holding its KV, while an ordinary request keeps running.
TEST(SchedulerPolicyTest, TokenInputClampsStartedChunkAtMissingImage) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/4);
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  PrefillFirstPolicy policy(BatchMode{.enable_chunked_prefill = true}, options);
  RestoreHarness harness(engine.block_manager_pool(), options);
  auto requests =
      generate_request({12, 16}, {2, 2}, std::nullopt, std::nullopt, 64);
  std::shared_ptr<Request> pending = requests[0];
  std::shared_ptr<Request> ordinary = requests[1];
  Sequence* sequence = pending->sequences().front().get();
  MMData media = chunk_media(/*offset=*/1, /*mm_item_index=*/0);
  media.items<MMItemVec>().emplace_back(
      chunk_media(/*offset=*/6, /*mm_item_index=*/1)
          .items<MMItemVec>()
          .front());
  std::vector<EmbeddingSpan> spans = {
      {.mm_item_index = 0, .first_token = 1, .end_token = 2},
      {.mm_item_index = 1, .first_token = 6, .end_token = 7},
  };
  sequence->mutable_mm_data() = std::move(media);
  sequence->pin_dp_rank(0);
  auto receive_state = std::make_shared<EmbeddingReceiveState>(
      /*item_count=*/2,
      "received-request",
      /*on_consumer_done=*/std::function<void()>{},
      std::move(spans));
  pending->set_embedding_receive_state(receive_state);
  harness.state().prefill_queue.push(pending, /*if_back=*/true);
  harness.state().prefill_queue.push(ordinary, /*if_back=*/true);
  const auto scheduled_tokens = [&harness](const Sequence* target) {
    const auto& running = harness.running_sequences();
    const auto it = std::find(running.begin(), running.end(), target);
    return it == running.end()
               ? size_t{0}
               : harness.running_budgets()[it - running.begin()];
  };
  const Sequence* ordinary_sequence = ordinary->sequences().front().get();

  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(scheduled_tokens(sequence), 0u);
  EXPECT_FALSE(sequence->has_any_blocks());
  EXPECT_EQ(scheduled_tokens(ordinary_sequence), 4u);
  harness.advance();

  receive_state->mark_item_ready(0);
  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(scheduled_tokens(sequence), 4u);
  EXPECT_EQ(scheduled_tokens(ordinary_sequence), 4u);
  harness.advance();

  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(scheduled_tokens(sequence), 2u);
  EXPECT_EQ(scheduled_tokens(ordinary_sequence), 4u);
  harness.advance();

  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(scheduled_tokens(sequence), 0u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 6u);
  EXPECT_TRUE(sequence->has_any_blocks());
  EXPECT_EQ(scheduled_tokens(ordinary_sequence), 4u);
  ASSERT_EQ(harness.chunk_queue().size(), 1u);
  EXPECT_EQ(harness.chunk_queue().top(), pending);
  harness.advance();

  receive_state->mark_item_ready(1);
  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(scheduled_tokens(sequence), 4u);

  engine.block_manager_pool()->deallocate(pending.get());
  engine.block_manager_pool()->deallocate(ordinary.get());
}

TEST(SchedulerPolicyTest, ShortPdPrefillCoalescesRemainingImages) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/4);
  auto options = create_scheduler_options(16, 4, 0, 16, 1);
  options.enable_disagg_pd(true).instance_role(InstanceRole::PREFILL);
  PrefillFirstPolicy policy(BatchMode{.enable_chunked_prefill = true}, options);
  RestoreHarness harness(engine.block_manager_pool(), options);
  auto request =
      generate_request({12}, {2}, std::nullopt, std::nullopt, 64).front();
  Sequence* sequence = request->sequences().front().get();
  MMData media = chunk_media(/*offset=*/4, /*mm_item_index=*/0);
  media.items<MMItemVec>().emplace_back(
      chunk_media(/*offset=*/8, /*mm_item_index=*/1)
          .items<MMItemVec>()
          .front());
  sequence->mutable_mm_data() = std::move(media);
  sequence->pin_dp_rank(0);
  std::vector<EmbeddingSpan> spans = {
      {.mm_item_index = 0, .first_token = 4, .end_token = 5},
      {.mm_item_index = 1, .first_token = 8, .end_token = 9},
  };
  auto receive = std::make_shared<EmbeddingReceiveState>(
      /*item_count=*/2, "pd-images", std::function<void()>{}, std::move(spans));
  request->set_embedding_receive_state(receive);
  harness.state().prefill_queue.push(request, /*if_back=*/true);

  harness.schedule(policy, /*token_budget=*/16);
  ASSERT_EQ(harness.running_budgets(), std::vector<size_t>{4});
  harness.advance();
  receive->mark_item_ready(0);
  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_TRUE(harness.running_sequences().empty());
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 4u);
  receive->mark_item_ready(1);
  harness.schedule(policy, /*token_budget=*/16);
  EXPECT_EQ(harness.running_budgets(), std::vector<size_t>{8});
  engine.block_manager_pool()->deallocate(request.get());
}

}  // namespace xllm
