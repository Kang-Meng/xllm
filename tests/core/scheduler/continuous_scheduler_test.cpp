#include "continuous_scheduler.h"

#include <absl/time/clock.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "api_service/rerank_service_impl.h"
#include "common/metrics.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/request/request_params.h"
#include "core/scheduler/scheduler_test_adapter.h"
#include "core/util/verbose_trace_logger.h"
#include "distributed_runtime/engine.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "scheduler/async_response_processor.h"
#include "scheduler/linear_prefix_admission_policy.h"
#include "scheduler_factory.h"
#include "util/scope_guard.h"
#include "util/utils.h"

namespace xllm {

namespace {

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

class ControllableBlockManagerPool final : public BlockManagerPool {
 public:
  using BlockManagerPool::BlockManagerPool;

  bool has_pending_async_block_release() const override {
    return pending_async_release_.load();
  }

  void set_pending_async_release(bool pending) {
    pending_async_release_.store(pending);
  }

  using BlockManagerPool::allocate;

  bool allocate(Sequence* sequence, size_t num_tokens) override {
    if (has_pending_async_block_release()) {
      ++blocked_allocation_calls_;
      return false;
    }
    return sequence != rejected_sequence_ &&
           BlockManagerPool::allocate(sequence, num_tokens);
  }

  void reject_allocation_for(Sequence* sequence) {
    rejected_sequence_ = sequence;
  }

  size_t blocked_allocation_calls() const {
    return blocked_allocation_calls_.load();
  }

  void prefetch_from_storage(std::shared_ptr<Request> request,
                             PrefetchDoneCallback done) override {
    ++prefetch_calls_;
    if (prefetch_ready_) {
      done(std::move(request));
      return;
    }
    pending_.emplace_back(std::move(request), std::move(done));
  }

  void set_prefetch_ready(bool ready) {
    prefetch_ready_ = ready;
    if (!prefetch_ready_) {
      return;
    }

    auto pending = std::move(pending_);
    pending_.clear();
    for (auto& [request, done] : pending) {
      done(std::move(request));
    }
  }

  size_t prefetch_calls() const { return prefetch_calls_; }

 private:
  std::atomic<bool> pending_async_release_{false};
  std::atomic<size_t> blocked_allocation_calls_{0};
  Sequence* rejected_sequence_ = nullptr;
  bool prefetch_ready_ = true;
  size_t prefetch_calls_ = 0;
  std::vector<std::pair<std::shared_ptr<Request>, PrefetchDoneCallback>>
      pending_;
};

class FakeTokenizer : public Tokenizer {
 public:
  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const {
    NOT_IMPLEMENTED();
  }
  std::string decode(const Slice<int32_t>& ids,
                     bool skip_special_tokens) const {
    return "";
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
             InstanceRole instance_role = InstanceRole::DEFAULT,
             std::optional<int32_t> linear_state_num_slots = std::nullopt,
             int32_t dp_size = 1)
      : prefix_cache_config_(
            KVCacheConfig::get_instance().enable_prefix_cache(),
            enable_prefix_cache) {
    BlockManagerPool::Options opt;
    opt.num_blocks(static_cast<uint32_t>(num_blocks))
        .kv_block_size(block_size)
        .instance_is_decode(instance_role == InstanceRole::DECODE);
    if (enable_linear_attention) {
      model_args_.layer_types({"linear_attention"});
      // Default to generous capacity unless a test exercises slot pressure.
      const int32_t linear_slots =
          linear_state_num_slots.value_or(num_blocks + 2);
      opt.kv_block_size(block_size);
      opt.block_pools()[BlockType::KV] = static_cast<uint32_t>(num_blocks);
      opt.block_pools()[BlockType::LINEAR] =
          static_cast<uint32_t>(linear_slots);
    }
    runtime::Options options;
    options.enable_prefix_cache(enable_prefix_cache)
        .instance_role(instance_role);
    configure_prefix_cache(options);
    opt.enable_prefix_cache(options.enable_prefix_cache());
    fake_tokenizer_ = std::make_unique<FakeTokenizer>();
    fake_block_manager_ =
        std::make_unique<ControllableBlockManagerPool>(opt.dp_size(dp_size));
  }
  ForwardOutput step(std::vector<Batch>& batch) { return {}; }
  void update_last_step_result(std::vector<Batch>& batch) { NOT_IMPLEMENTED(); }
  const Tokenizer* tokenizer() const { return fake_tokenizer_.get(); }
  ControllableBlockManagerPool* block_manager_pool() const override {
    return fake_block_manager_.get();
  }
  const ModelArgs& model_args() const { return model_args_; }
  const TokenizerArgs& tokenizer_args() const { NOT_IMPLEMENTED(); }
  std::vector<int64_t> get_active_activation_memory() const { return {0}; }
  bool init() override { return true; }

  using Engine::configure_prefix_cache;

  void set_model_args(ModelArgs model_args) {
    model_args_ = std::move(model_args);
  }

  void set_block_manager_options(const BlockManagerPool::Options& options) {
    fake_block_manager_ =
        std::make_unique<ControllableBlockManagerPool>(options);
  }

  void set_prefetch_ready(bool ready) {
    fake_block_manager_->set_prefetch_ready(ready);
  }

  void set_pending_async_release(bool pending) {
    fake_block_manager_->set_pending_async_release(pending);
  }

  size_t blocked_allocation_calls() const {
    return fake_block_manager_->blocked_allocation_calls();
  }

  size_t prefetch_calls() const {
    return fake_block_manager_->prefetch_calls();
  }

 private:
  ScopedConfigValue<bool> prefix_cache_config_;
  std::unique_ptr<Tokenizer> fake_tokenizer_;
  std::unique_ptr<ControllableBlockManagerPool> fake_block_manager_;
  ModelArgs model_args_;
};

class LinearPrefixExecutionEngine final : public FakeEngine {
 public:
  using FakeEngine::FakeEngine;

  ForwardOutput step(std::vector<Batch>& batches) override {
    for (Batch& batch : batches) {
      if (batch.empty()) {
        continue;
      }
      batch.prepare_forward_input(1, 0, model_args());
      RawForwardOutput output;
      output.outputs.reserve(batch.size());
      for (size_t index = 0; index < batch.size(); ++index) {
        RawSampleOutput sample;
        RawToken token;
        token.id = 1;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
      }
      batch.process_sample_output(output, false);
    }
    return {};
  }
};

class TestContinuousScheduler final
    : public scheduler_test::ContinuousSchedulerAdapter {
 public:
  TestContinuousScheduler(Engine* engine, const Options& options)
      : scheduler_test::ContinuousSchedulerAdapter(engine, options) {}

  void complete_request(const std::shared_ptr<Request>& request) {
    response_processor_->process_completed_request(request);
    response_processor_->wait_completion();
  }

  void reject_stream(const std::shared_ptr<Request>& request) {
    response_processor_->process_stream_request(request);
    response_processor_->wait_completion();
  }

  void reject_streams(const std::vector<std::shared_ptr<Request>>& requests) {
    std::vector<std::shared_ptr<Request>> request_copy = requests;
    response_processor_->batch_process_stream_requests(request_copy);
    response_processor_->wait_completion();
  }

  size_t scheduler_queue_size() { return request_queue_.size(); }

  void after_next_prepare_batch(std::function<void()> callback) {
    prepared_callback_ = std::move(callback);
  }

  void report_queues() { report_request_queue_metrics(); }
  void set_extra_queue(size_t count, bool report = true) {
    extra_queue_size_ = count;
    report_extra_queue_ = report;
  }
  void populate_observed_queues(
      const std::vector<std::shared_ptr<Request>>& requests) {
    prefill_queue_->push(requests[0]);
    chunk_queue_->push(requests[1]);
    decode_queue_->push(requests[2]);
    unified_queue_.emplace_back(requests[3]);
    decode_restore_waiting_.emplace_back(
        DecodeRestoreEntry{requests[4], absl::Now()});
  }
  void clear_observed_queues() {
    prefill_queue_->pop_top();
    chunk_queue_->pop_top();
    decode_queue_->pop_top();
    unified_queue_.clear();
    decode_restore_waiting_.clear();
  }

  bool enqueue_direct(std::shared_ptr<Request> request) {
    return request_queue_.write(std::move(request));
  }

  bool dequeue_direct(std::shared_ptr<Request>& request) {
    return request_queue_.read(request);
  }

  uint64_t queue_write_count() const { return request_queue_.writeCount(); }

  void wait_for_responses() { response_processor_->wait_completion(); }

  bool in_batch_prefix_cache_enabled() const {
    return enable_in_batch_prefix_cache_;
  }

  int32_t reserved_speculative_tokens() const {
    return min_speculative_tokens_required_;
  }

  bool linear_prefix_admission_enabled() const {
    return linear_prefix_admission_policy_ != nullptr;
  }

  size_t plan_linear_checkpoint(Sequence* sequence) {
    return linear_prefix_admission_policy_ == nullptr
               ? 0
               : linear_prefix_admission_policy_->plan_checkpoint(sequence);
  }

 protected:
  std::vector<Batch> prepare_batch() override {
    auto batch = ContinuousScheduler::prepare_batch();
    if (prepared_callback_) {
      auto callback = std::move(prepared_callback_);
      prepared_callback_ = nullptr;
      callback();
    }
    return batch;
  }

  void append_request_queue_metrics(
      std::vector<std::pair<std::string, size_t>>& queues) override {
    if (report_extra_queue_) {
      queues.emplace_back("test_extension", extra_queue_size_);
    }
  }

 private:
  std::function<void()> prepared_callback_;
  size_t extra_queue_size_ = 0;
  bool report_extra_queue_ = false;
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

TEST(ContinuousSchedulerTest, ReservesUniformMtpOverlapUpperBound) {
  struct TestCase {
    std::string algorithm;
    int32_t draft_tokens;
    bool overlap;
    int32_t dp_size;
    int32_t expected_reservation;
  };
  const TestCase cases[] = {
      {"MTP", 3, true, 1, 7},
      {"MTP", 3, true, 2, 7},
      {"mtp", 1, true, 1, 3},
      {"MTP", 7, true, 1, 15},
      {"MTP", 3, false, 1, 3},
      {"MTP", 0, true, 1, 0},
      {"Eagle3", 3, true, 1, 6},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.algorithm);
    SCOPED_TRACE(test_case.draft_tokens);
    SCOPED_TRACE(test_case.dp_size);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/128);
    ContinuousScheduler::Options options =
        create_scheduler_options(/*max_tokens_per_batch=*/64,
                                 /*max_seqs_per_batch=*/4,
                                 test_case.draft_tokens,
                                 /*max_tokens_per_chunk_for_prefill=*/16,
                                 test_case.dp_size);
    options.enable_schedule_overlap(test_case.overlap)
        .speculative_algorithm(test_case.algorithm);
    TestContinuousScheduler scheduler(&engine, options);
    EXPECT_EQ(scheduler.reserved_speculative_tokens(),
              test_case.expected_reservation);
  }
}

TEST(ContinuousSchedulerBatchModeTest, DcpControlsMixedBatches) {
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), true);
  ScopedConfigValue<int32_t> kv_split_size(
      ParallelConfig::get_instance().kv_split_size(), 2);
  ContinuousScheduler::Options options = create_scheduler_options(
      10000, 256, /*num_speculative_tokens=*/0, 1024, /*dp_size=*/1);
  options.enable_chunked_prefill(true);

  const BatchMode mode = resolve_batch_mode(options);
  EXPECT_FALSE(mode.enable_mix_batch);
}

std::vector<std::shared_ptr<Request>> generate_request(
    const std::vector<int32_t>& prompt_lens,
    const std::vector<int32_t>& max_tokens,
    std::optional<std::vector<bool>> offlines,
    std::optional<std::vector<int32_t>> priorities,
    std::optional<std::vector<int32_t>> ns,
    std::optional<std::vector<int32_t>> beam_widths,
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

  std::vector<int32_t> n_vec;
  std::vector<int32_t> beam_width_vec;
  if (ns.has_value()) {
    n_vec = *ns;
  } else {
    n_vec = std::vector<int32_t>(batch_size, 1);
  }
  if (beam_widths.has_value()) {
    beam_width_vec = *beam_widths;
  } else {
    beam_width_vec = std::vector<int32_t>(batch_size, 0);
  }

  for (size_t i = 0; i < batch_size; ++i) {
    std::vector<int32_t> prompt_token_ids;
    prompt_token_ids.resize(prompt_lens[i]);
    RequestSamplingParam sampling_param;
    sampling_param.beam_width = beam_width_vec[i];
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
                           n_vec[i],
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

std::shared_ptr<Request> generate_request_with_prompt_tokens(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t max_tokens,
    int32_t max_context_len,
    const std::string& service_request_id = "1",
    const std::string& request_id = "1",
    std::shared_ptr<RequestObservationCollector> collector = nullptr) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  stopping_checker.set_max_context_len(max_context_len);
  stopping_checker.set_ignore_eos(true);

  RequestState req_state("x",
                         prompt_token_ids,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt_token_ids.size() + 30000,
                         1,
                         1,
                         false,
                         false,
                         false,
                         false,
                         false,
                         nullptr,
                         nullptr);

  return std::make_shared<Request>(request_id,
                                   "1",
                                   "1",
                                   std::move(req_state),
                                   service_request_id,
                                   /*source_xservice_addr=*/"",
                                   /*rate_limiter=*/nullptr,
                                   std::move(collector));
}

// A small chunk budget deliberately cannot hold either full prompt. Atomic
// rerank must bypass per-sequence chunking while respecting the batch budget.
TEST(ContinuousSchedulerRerankTest, SchedulesWholePromptsInOneBatch) {
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), false);
  LinearPrefixExecutionEngine engine(/*num_blocks=*/32, /*block_size=*/4);
  auto options = create_scheduler_options(32, 4, 0, 4, 1);
  options.enable_chunked_prefill(true);
  options.enable_schedule_overlap(false);
  TestContinuousScheduler scheduler(&engine, options);
  auto group = generate_request({9, 13},
                                {1, 1},
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                64);
  for (const auto& request : group) {
    request->state().output_func = [](const RequestOutput&) { return true; };
  }
  const Status admission = scheduler.add_rerank_group(group);
  ASSERT_TRUE(admission.ok()) << admission.message();
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 2u);
  auto batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_EQ(batches.front().size(), 2u);
  EXPECT_EQ(scheduler.running_requests(), group);
  EXPECT_EQ(scheduler.sequence_budgets(), (std::vector<size_t>{9, 13}));
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
  engine.step(batches);
  // Finished group members are collected together; ordinary requests keep
  // their existing scheduling path and chunk budget in the following round.
  auto ordinary = generate_request(
      {12}, {1}, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 64);
  ordinary.front()->state().output_func = [](const RequestOutput&) {
    return true;
  };
  ASSERT_TRUE(scheduler.add_request(ordinary.front()));
  scheduler.prepare();
  ASSERT_EQ(scheduler.running_requests().size(), 1u);
  EXPECT_EQ(scheduler.running_requests().front(), ordinary.front());
  EXPECT_EQ(scheduler.sequence_budgets(), (std::vector<size_t>{4}));
  scheduler.wait_for_responses();
}

TEST(ContinuousSchedulerRerankTest, PacksMultipleWholeGroupsWithinBatchLimits) {
  for (const auto& [max_tokens_per_batch, max_seqs_per_batch] :
       std::vector<std::pair<int32_t, int32_t>>{{32, 6}, {48, 4}}) {
    SCOPED_TRACE(max_tokens_per_batch);
    SCOPED_TRACE(max_seqs_per_batch);
    ScopedConfigValue<bool> mix_batch(
        SchedulerConfig::get_instance().enable_mix_batch(), false);
    LinearPrefixExecutionEngine engine(/*num_blocks=*/32, /*block_size=*/4);
    auto options =
        create_scheduler_options(max_tokens_per_batch,
                                 max_seqs_per_batch,
                                 /*num_speculative_tokens=*/0,
                                 /*max_tokens_per_chunk_for_prefill=*/4,
                                 /*dp_size=*/1);
    options.enable_chunked_prefill(true);
    options.enable_schedule_overlap(false);
    TestContinuousScheduler scheduler(&engine, options);

    std::vector<std::vector<std::shared_ptr<Request>>> groups;
    groups.reserve(3);
    for (int32_t index = 0; index < 3; ++index) {
      auto group = generate_request({8, 8},
                                    {1, 1},
                                    std::nullopt,
                                    std::nullopt,
                                    std::nullopt,
                                    std::nullopt,
                                    64);
      for (const auto& request : group) {
        request->state().output_func = [](const RequestOutput&) {
          return true;
        };
      }
      const Status admission = scheduler.add_rerank_group(group);
      ASSERT_TRUE(admission.ok()) << admission.message();
      groups.emplace_back(std::move(group));
    }

    auto batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches.front().size(), 4u);
    EXPECT_EQ(scheduler.sequence_budgets(), (std::vector<size_t>{8, 8, 8, 8}));
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 2u);
    engine.step(batches);

    batches = scheduler.prepare();
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches.front().size(), 2u);
    EXPECT_EQ(scheduler.running_requests(), groups.back());
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
    engine.step(batches);
    scheduler.prepare();
    scheduler.wait_for_responses();
  }
}

TEST(ContinuousSchedulerRerankTest, RejectsOverBudgetWithoutPartialAdmission) {
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/4);
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(false);
  TestContinuousScheduler scheduler(&engine, options);
  auto group = generate_request({8, 9},
                                {1, 1},
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                64);
  EXPECT_FALSE(scheduler.add_rerank_group(group).ok());
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
  EXPECT_TRUE(scheduler.prepare().front().empty());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks().front(), 0u);
}

TEST(ContinuousSchedulerRerankTest, RollsBackPartialAllocationBeforeRetry) {
  FakeEngine engine(/*num_blocks=*/5, /*block_size=*/4);
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(false);
  TestContinuousScheduler scheduler(&engine, options);
  auto blocker =
      generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 64);
  blocker->sequences().front()->set_dp_rank(0);
  auto* pool = engine.block_manager_pool();
  ASSERT_TRUE(pool->allocate(blocker->sequences().front().get(), 9));
  const auto used_before = pool->num_used_blocks();
  auto group = generate_request({4, 4},
                                {1, 1},
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                64);
  for (const auto& request : group) {
    request->state().output_func = [](const RequestOutput&) { return true; };
  }
  const Status admission = scheduler.add_rerank_group(group);
  ASSERT_TRUE(admission.ok()) << admission.message();
  EXPECT_TRUE(scheduler.prepare().front().empty());
  EXPECT_EQ(pool->num_used_blocks(), used_before);
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 2u);
  pool->deallocate(blocker.get());
  auto batches = scheduler.prepare();
  EXPECT_EQ(batches.front().size(), 2u);
  EXPECT_EQ(scheduler.running_requests(), group);
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
}

std::shared_ptr<Request> generate_linear_prefix_request(int32_t suffix,
                                                        int32_t dp_rank = 0) {
  std::vector<int32_t> tokens(24, suffix);
  std::fill_n(tokens.begin(), 8, 1);
  auto request = generate_request_with_prompt_tokens(
      tokens, /*max_tokens=*/1, /*max_context_len=*/64);
  request->sequences().front()->set_dp_rank(dp_rank);
  request->state().output_func = [](const RequestOutput&) { return true; };
  return request;
}

void learn_linear_prefixes(TestContinuousScheduler& scheduler,
                           int32_t dp_size = 1) {
  for (int32_t suffix = 2; suffix <= 5; ++suffix) {
    auto request =
        generate_linear_prefix_request(suffix, (suffix - 2) % dp_size);
    Sequence* sequence = request->sequences().front().get();
    scheduler.plan_linear_checkpoint(sequence);
  }
}

TEST(AsyncResponseProcessorTest, MixedRequestsKeepTheirOwnRoutes) {
  for (const bool stream : {false, true}) {
    FakeTokenizer tokenizer;
    AsyncResponseProcessor processor(
        &tokenizer,
        std::nullopt,
        /*enable_service_routing=*/true,
        /*disable_log_stats=*/true,
        [](std::shared_ptr<Request> /*unused*/) {});
    auto direct = generate_request_with_prompt_tokens(
        {1, 2}, 1, 32, /*service_request_id=*/"");
    auto service = generate_request_with_prompt_tokens(
        {1, 2}, 1, 32, /*service_request_id=*/"service-1");
    direct->state().stream = stream;
    service->state().stream = stream;
    direct->set_cancel();
    service->set_cancel();
    std::atomic<int32_t> direct_outputs{0};
    std::atomic<int32_t> service_outputs{0};
    direct->state().output_func = [&](const RequestOutput& output) {
      EXPECT_TRUE(output.service_request_id.empty());
      ++direct_outputs;
      return true;
    };
    service->state().outputs_func =
        [&](const std::vector<RequestOutput>& outputs) {
          EXPECT_EQ(outputs.size(), 1u);
          EXPECT_EQ(outputs.front().service_request_id, "service-1");
          ++service_outputs;
          return std::vector<bool>{true};
        };
    std::vector<std::shared_ptr<Request>> requests{direct, service};
    if (stream) {
      processor.process_stream_requests(requests);
    } else {
      processor.process_completed_requests(requests);
    }
    processor.wait_completion();
    EXPECT_EQ(direct_outputs.load(), 1);
    EXPECT_EQ(service_outputs.load(), 1);
  }
}

std::shared_ptr<Request> generate_request_with_best_of(
    const std::vector<int32_t>& prompt_token_ids,
    int32_t max_tokens,
    int32_t max_context_len,
    size_t n,
    size_t best_of,
    bool stream = false,
    bool overlap = false,
    const OutputCallback& callback = nullptr) {
  RequestSamplingParam sampling_param;
  sampling_param.logprobs = best_of > n;
  SchedulerParam scheduler_param;

  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  stopping_checker.set_max_context_len(max_context_len);
  stopping_checker.set_ignore_eos(true);

  RequestState req_state("x",
                         prompt_token_ids,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt_token_ids.size() + 30000,
                         n,
                         best_of,
                         false,
                         stream,
                         false,
                         false,
                         overlap,
                         callback,
                         nullptr);

  return std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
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

void make_request_decode_ready(const std::shared_ptr<Request>& request) {
  for (auto& seq : request->sequences()) {
    seq->kv_state().set_kv_cache_tokens_num(seq->num_prompt_tokens());
    Token token(1);
    seq->append_token(token);
  }
}

namespace {
class ResponseErrorCall final : public Call {
 public:
  explicit ResponseErrorCall(brpc::Controller* controller) : Call(controller) {
    record_error(Status(StatusCode::UNKNOWN, "response serialization failed"));
  }

  bool is_disconnected() const override { return false; }
};

class RequestTokenResponseTest : public ::testing::Test {
 protected:
  FakeTokenizer tokenizer_;
  AsyncResponseProcessor processor_{
      &tokenizer_,
      std::nullopt,
      /*enable_service_routing=*/true,
      /*disable_log_stats=*/true,
      [](std::shared_ptr<Request> request) { request->set_cancel(); }};
};
}  // namespace

TEST_F(RequestTokenResponseTest, CountsOnlySubmittedSelectedTokens) {
  enum class Admission { ONLINE, WARMUP, OFFLINE };
  struct TestCase {
    bool stream;
    size_t best_of;
    bool submitted;
    bool partial;
    bool cancel;
    uint64_t expected;
    Admission admission = Admission::ONLINE;
    bool response_error = false;
  };
  const TestCase cases[] = {
      {false, 2, false, false, false, 0},
      {false, 3, true, false, false, 6},
      {true, 2, true, false, false, 6},
      {true, 2, false, true, false, 3},
      {true, 2, true, false, true, 6},
      {false, 2, true, false, false, 0, Admission::WARMUP},
      {false, 2, true, false, false, 0, Admission::OFFLINE},
      {false, 2, true, false, false, 0, Admission::ONLINE, true}};
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.expected);
    // Use the production callback alias at the RequestState conversion
    // boundary.
    OutputCallback callback = [&test_case](const RequestOutput& output) {
      if (test_case.partial && !output.outputs.empty()) {
        output.token_submission_tracked = true;
        output.outputs.front().token_submission_confirmed = true;
      }
      return test_case.submitted;
    };
    auto request = generate_request_with_best_of({1, 2, 3},
                                                 /*max_tokens=*/64,
                                                 /*max_context_len=*/128,
                                                 /*n=*/2,
                                                 test_case.best_of,
                                                 test_case.stream,
                                                 /*overlap=*/test_case.stream,
                                                 callback);
    brpc::Controller controller;
    ResponseErrorCall error_call(&controller);
    if (test_case.response_error) {
      request->state().call_ = &error_call;
    }
    const double input_before = COUNTER_VALUE(request_input_tokens_total);
    const double output_before = COUNTER_VALUE(request_output_tokens_total);
    request->state().is_graph_warmup = test_case.admission == Admission::WARMUP;
    request->state().scheduler_param.offline =
        test_case.admission == Admission::OFFLINE;
    request->record_token_admission();
    request->reset();
    request->record_token_admission();
    request->expand_sequences(/*share_prefix=*/false);
    for (int32_t i = 0; i < 3; ++i) {
      make_request_decode_ready(request);
    }
    if (!test_case.cancel) {
      for (const auto& sequence : request->sequences()) {
        sequence->append_token(/*token_id=*/-1);
        sequence->append_token(/*token_id=*/-1);
      }
    }
    if (test_case.stream) {
      processor_.process_stream_request(request);
      processor_.wait_completion();
      request->reset();
      request->record_token_admission();
      for (const auto& sequence : request->sequences()) {
        EXPECT_EQ(sequence->num_committed_generated_tokens(), 3u);
        // Simulate KV restoration before the next decode after preemption.
        sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
      }
    }
    if (test_case.cancel) {
      request->state().output_func = [](const RequestOutput&) { return false; };
      for (const auto& sequence : request->sequences()) {
        sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
        const Token token(/*token_id=*/1);
        sequence->append_token(token);
      }
      processor_.process_stream_request(request);
      processor_.wait_completion();
      EXPECT_TRUE(request->cancelled());
    }
    for (const auto& sequence : request->sequences()) {
      sequence->finish();
    }
    processor_.process_completed_request(request);
    processor_.wait_completion();
    EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total) - input_before,
              test_case.admission == Admission::ONLINE ? 3 : 0);
    EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total) - output_before,
              test_case.expected);
  }
}

TEST_F(RequestTokenResponseTest, BatchStreamingUsesEachSubmissionStatus) {
  std::vector<std::shared_ptr<Request>> requests;
  requests.reserve(2);
  const double input_before = COUNTER_VALUE(request_input_tokens_total);
  const double output_before = COUNTER_VALUE(request_output_tokens_total);
  for (int32_t index = 0; index < 2; ++index) {
    auto request = generate_request_with_best_of({1, 2, 3},
                                                 /*max_tokens=*/64,
                                                 /*max_context_len=*/128,
                                                 /*n=*/1,
                                                 /*best_of=*/1,
                                                 /*stream=*/true);
    request->record_token_admission();
    for (int32_t token = 0; token < index + 2; ++token) {
      make_request_decode_ready(request);
    }
    request->state().outputs_func =
        [](const std::vector<RequestOutput>& outputs) {
          EXPECT_EQ(outputs.size(), 2u);
          for (const RequestOutput& output : outputs) {
            EXPECT_FALSE(output.finished_on_prefill_instance);
          }
          return std::vector<bool>{true, false};
        };
    requests.emplace_back(std::move(request));
  }
  std::vector<std::shared_ptr<Request>> pending = requests;
  processor_.batch_process_stream_requests(pending);
  processor_.wait_completion();
  EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total) - input_before, 6);
  EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total) - output_before, 2);
  EXPECT_FALSE(requests[0]->cancelled());
  EXPECT_TRUE(requests[1]->cancelled());
}

TEST_F(RequestTokenResponseTest, PDCountsPromptAndCompletionOnce) {
  for (const size_t n : {1u, 2u}) {
    for (const bool stream : {false, true}) {
      auto prefill = generate_request_with_best_of(
          {1, 2, 3}, /*max_tokens=*/64, /*max_context_len=*/128, n, n, stream);
      auto decode = generate_request_with_best_of(
          {1, 2, 3}, /*max_tokens=*/64, /*max_context_len=*/128, n, n, stream);
      prefill->state().output_func = decode->state().output_func =
          [](const RequestOutput&) { return true; };
      const double input_before = COUNTER_VALUE(request_input_tokens_total);
      const double output_before = COUNTER_VALUE(request_output_tokens_total);
      prefill->record_token_admission();
      decode->enable_forwarded_token_output();
      decode->record_token_admission();
      // Prefill hands off index 0 only; Decode generates the other outputs.
      ASSERT_EQ(prefill->sequences().size(), 1u);
      decode->expand_sequences(/*share_prefix=*/false);
      make_request_decode_ready(prefill);
      for (int32_t i = 0; i < 6; ++i) {
        make_request_decode_ready(decode);
      }
      if (stream) {
        processor_.process_stream_request(prefill);
        processor_.wait_completion();
        decode->sequences()[0]->enable_checking_prefill_token(
            prefill->sequences()[0]->prefill_text_withheld());
        processor_.process_stream_request(decode);
      } else {
        processor_.process_completed_request(prefill, /*terminal=*/false);
        processor_.wait_completion();
        for (const auto& sequence : decode->sequences()) {
          sequence->finish();
        }
        processor_.process_completed_request(decode);
      }
      processor_.wait_completion();
      EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total) - input_before, 3);
      EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total) - output_before,
                6 * n);
    }
  }
}

TEST_F(RequestTokenResponseTest, FilteredBatchUsesTheMatchingSubmissionStatus) {
  auto requests = generate_request({3, 3, 3},
                                   {64, 64, 64},
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   /*max_context_len=*/128);
  // Distinct lengths expose status/index mixups after filtering.
  make_request_decode_ready(requests[1]);
  make_request_decode_ready(requests[2]);
  make_request_decode_ready(requests[2]);
  for (const auto& request : requests) {
    make_request_decode_ready(request);
    request->sequences()[0]->finish();
    request->record_token_admission();
  }
  requests[0]->state().output_func = [](const RequestOutput&) { return true; };
  requests[0]->state().outputs_func =
      [](const std::vector<RequestOutput>& outputs) {
        EXPECT_EQ(outputs.size(), 2u);
        return std::vector<bool>{true, false};
      };
  processor_.process_completed_request(requests[0]);
  processor_.wait_completion();
  const double before = COUNTER_VALUE(request_output_tokens_total);
  processor_.batch_process_completed_requests(requests);
  processor_.wait_completion();
  EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total) - before, 2);
}

void set_chunk_kv(const std::shared_ptr<Request>& request, size_t kv_tokens) {
  for (auto& seq : request->sequences()) {
    seq->kv_state().set_kv_cache_tokens_num(kv_tokens);
  }
}

class OverlapDrainEngine final : public FakeEngine {
 public:
  OverlapDrainEngine() : FakeEngine(32, 4) {}

  void update_last_step_result(std::vector<Batch>& batch) override {
    ++completed_batches_;
  }

  size_t completed_batches() const { return completed_batches_; }

 private:
  size_t completed_batches_ = 0;
};

class CancelledOverlapEngine final : public FakeEngine {
 public:
  explicit CancelledOverlapEngine(bool linear_state)
      : FakeEngine(32, 4, false, linear_state) {}

  ForwardOutput step(std::vector<Batch>& batches) override {
    for (Batch& batch : batches) {
      if (batch.empty()) {
        continue;
      }
      batch.prepare_forward_input(1, 0, model_args());
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        RawSampleOutput sample;
        RawToken token;
        token.id = -1;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
        EXPECT_FALSE(sequence->cancelled());
      }
      batch.process_sample_output(output, false);
    }
    return {};
  }

  void update_last_step_result(std::vector<Batch>& batches) override {
    ++completed_batches_;
    for (Batch& batch : batches) {
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        EXPECT_TRUE(sequence->cancelled());
        EXPECT_FALSE(sequence->has_any_blocks());
        EXPECT_FALSE(sequence->has_block(BlockType::LINEAR));
        EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
        RawSampleOutput sample;
        RawToken token;
        token.id = 17;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
      }
      batch.process_sample_output(output, true);
    }
  }

  size_t completed_batches() const { return completed_batches_; }

 private:
  size_t completed_batches_ = 0;
};

}  // namespace

TEST(EnginePrefixCacheTest, DecodeLinearKeepsKvPrefixesAndReceiving) {
  ScopedConfigValue<bool> global_prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  FakeEngine engine(32, 4, true, true, InstanceRole::DECODE);
  BlockManagerPool* pool = engine.block_manager_pool();
  EXPECT_TRUE(pool->options().enable_prefix_cache());
  EXPECT_TRUE(KVCacheConfig::get_instance().enable_prefix_cache());
  const std::vector<size_t> initial_free_blocks = pool->num_free_blocks();

  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  auto first_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* first_sequence = first_request->sequences().front().get();
  ASSERT_TRUE(pool->try_allocate(first_sequence));
  EXPECT_EQ(first_sequence->kv_cache_tokens_num(), prompt.size());
  ASSERT_GT(first_sequence->kv_state().num_blocks(BlockType::KV), 0u);
  ASSERT_EQ(first_sequence->kv_state().num_blocks(BlockType::LINEAR), 1u);
  const int32_t received_state =
      first_sequence->last_block_id(BlockType::LINEAR);
  ASSERT_GE(received_state, 0);
  pool->cache(first_sequence, prompt.size());
  pool->cache(first_sequence);
  EXPECT_GT(pool->num_blocks_in_prefix_cache().front(), 0u);

  auto second_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* second_sequence = second_request->sequences().front().get();
  pool->allocate_shared(second_sequence);
  EXPECT_TRUE(second_sequence->has_any_blocks());
  EXPECT_GT(second_sequence->kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool->try_allocate(second_sequence));
  EXPECT_GT(second_sequence->kv_state().shared_tokens_num(), 0u);
  EXPECT_EQ(second_sequence->kv_state().blocks(BlockType::KV).front().id(),
            first_sequence->kv_state().blocks(BlockType::KV).front().id());
  EXPECT_NE(second_sequence->last_block_id(BlockType::LINEAR), received_state);

  pool->deallocate(first_sequence);
  pool->deallocate(second_sequence);
  EXPECT_EQ(pool->num_free_blocks(),
            std::vector<size_t>{initial_free_blocks.front() - 2});
  EXPECT_GT(pool->num_blocks_in_prefix_cache().front(), 0u);
  EXPECT_TRUE(first_sequence->is_prefill_stage());
  pool->allocate_shared(first_sequence);
  EXPECT_TRUE(first_sequence->has_any_blocks());
  EXPECT_GT(first_sequence->kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool->allocate(first_sequence, 4));
  EXPECT_GT(first_sequence->kv_state().shared_tokens_num(), 0u);
  pool->deallocate(first_sequence);
  EXPECT_EQ(pool->num_free_blocks(),
            std::vector<size_t>{initial_free_blocks.front() - 2});
}

TEST(EnginePrefixCacheTest, LinearPrefillAndMixedRolesKeepRequestedSetting) {
  FakeEngine engine(32, 4, false, true);
  for (const InstanceRole role :
       {InstanceRole::DEFAULT, InstanceRole::PREFILL, InstanceRole::MIX}) {
    SCOPED_TRACE(role.to_string());
    for (const bool requested : {false, true}) {
      runtime::Options options;
      options.enable_prefix_cache(requested).instance_role(role);
      engine.configure_prefix_cache(options);
      EXPECT_EQ(options.enable_prefix_cache(), requested);
      EXPECT_EQ(KVCacheConfig::get_instance().enable_prefix_cache(), requested);
    }
  }
}

TEST(EnginePrefixCacheTest, ImplicitLinearLayersKeepDecodePrefixCache) {
  FakeEngine engine(32, 4);
  ModelArgs model_args;
  model_args.full_attention_interval(4);
  engine.set_model_args(std::move(model_args));
  runtime::Options options;
  options.enable_prefix_cache(true).instance_role(InstanceRole::DECODE);
  engine.configure_prefix_cache(options);
  EXPECT_TRUE(options.enable_prefix_cache());
  EXPECT_TRUE(KVCacheConfig::get_instance().enable_prefix_cache());
}

TEST(EnginePrefixCacheTest, FullAttentionDecodeKeepsRequestedSetting) {
  FakeEngine engine(32, 4);
  for (const bool requested : {false, true}) {
    runtime::Options options;
    options.enable_prefix_cache(requested).instance_role(InstanceRole::DECODE);
    engine.configure_prefix_cache(options);
    EXPECT_EQ(options.enable_prefix_cache(), requested);
    EXPECT_EQ(KVCacheConfig::get_instance().enable_prefix_cache(), requested);
  }
}

TEST(EnginePrefixCacheTest, MainEngineSynchronizesGlobalPrefixCache) {
  FakeEngine engine(32, 4);
  for (const bool requested : {false, true}) {
    for (const bool global_enabled : {false, true}) {
      ScopedConfigValue<bool> global_prefix_cache(
          KVCacheConfig::get_instance().enable_prefix_cache(), global_enabled);
      runtime::Options options;
      options.enable_prefix_cache(requested);
      engine.configure_prefix_cache(options);
      EXPECT_EQ(options.enable_prefix_cache(), requested);
      EXPECT_EQ(KVCacheConfig::get_instance().enable_prefix_cache(), requested);
    }
  }
}

TEST(EnginePrefixCacheTest, DraftPrefixCacheDoesNotChangeGlobalConfig) {
  FakeEngine engine(32, 4);
  ModelArgs model_args;
  model_args.full_attention_interval(4);
  engine.set_model_args(std::move(model_args));
  for (const bool global_enabled : {false, true}) {
    ScopedConfigValue<bool> global_prefix_cache(
        KVCacheConfig::get_instance().enable_prefix_cache(), global_enabled);
    for (const InstanceRole role :
         {InstanceRole::DEFAULT, InstanceRole::DECODE}) {
      runtime::Options options;
      options.enable_prefix_cache(true).is_draft_engine(true).instance_role(
          role);
      engine.configure_prefix_cache(options);
      EXPECT_TRUE(options.enable_prefix_cache());
      EXPECT_EQ(KVCacheConfig::get_instance().enable_prefix_cache(),
                global_enabled);
    }
  }
}

TEST(EnginePrefixCacheTest, FullAttentionDecodeStillReusesKvPrefixes) {
  FakeEngine engine(32, 4, true, false, InstanceRole::DECODE);
  BlockManagerPool* pool = engine.block_manager_pool();
  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  auto first_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* first_sequence = first_request->sequences().front().get();
  ASSERT_TRUE(pool->try_allocate(first_sequence));
  pool->cache(first_sequence);
  EXPECT_GT(pool->num_blocks_in_prefix_cache().front(), 0u);

  auto second_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  Sequence* second_sequence = second_request->sequences().front().get();
  ASSERT_TRUE(pool->try_allocate(second_sequence));
  EXPECT_GT(second_sequence->kv_state().shared_tokens_num(), 0u);
  EXPECT_EQ(second_sequence->kv_state().blocks(BlockType::KV).front().id(),
            first_sequence->kv_state().blocks(BlockType::KV).front().id());
  pool->deallocate(first_sequence);
  pool->deallocate(second_sequence);
}

TEST(EnginePrefixCacheTest, KPoolDoesNotDisableDecodePrefixCache) {
  FakeEngine engine(32, 4);
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .layer_types({"deepseek_sparse_attention"})
      .compress_ratios({0, 4, 128});
  engine.set_model_args(std::move(model_args));
  runtime::Options options;
  options.enable_prefix_cache(true).instance_role(InstanceRole::DECODE);
  engine.configure_prefix_cache(options);
  EXPECT_TRUE(options.enable_prefix_cache());
}

TEST(EnginePrefixCacheTest, MtpDraftKeepsSharedCacheLayoutConfiguration) {
  FakeEngine engine(32, 4);
  runtime::Options draft_options;
  draft_options.enable_prefix_cache(true)
      .is_draft_engine(true)
      .speculative_algorithm("mTp");
  engine.configure_prefix_cache(draft_options);
  EXPECT_TRUE(draft_options.enable_prefix_cache());
  runtime::Options target_options;
  target_options.enable_prefix_cache(true).speculative_algorithm("MTP");
  engine.configure_prefix_cache(target_options);
  EXPECT_TRUE(target_options.enable_prefix_cache());
}

TEST(EnginePrefixCacheTest, DecodeLinearSupportsHostPrefixCacheAndStore) {
  FakeEngine engine(32, 4, true, true, InstanceRole::DECODE);
  HostCacheValidationOptions options;
  options.enable_host_cache = true;
  options.supports_host_kv_offload = true;
  options.enable_prefix_cache =
      engine.block_manager_pool()->options().enable_prefix_cache();
  options.enable_disagg_pd = true;
  options.instance_role = InstanceRole::DECODE;
  options.has_conv_cache_shape = true;
  options.has_ssm_cache_shape = true;
  for (const bool enable_store : {false, true}) {
    options.enable_kvcache_store = enable_store;
    const std::optional<std::string> error =
        validate_host_cache_options(options);
    EXPECT_FALSE(error.has_value()) << error.value_or("");
  }
}

TEST(ContinuousSchedulerTest, InBatchPrefixCacheUsesGlobalConfig) {
  for (const bool global_enabled : {false, true}) {
    FakeEngine engine(32, 4, global_enabled);
    EXPECT_EQ(KVCacheConfig::get_instance().enable_prefix_cache(),
              global_enabled);
    for (const bool in_batch_enabled : {false, true}) {
      ScopedConfigValue<bool> in_batch_prefix_cache(
          KVCacheConfig::get_instance().enable_in_batch_prefix_cache(),
          in_batch_enabled);
      ContinuousScheduler::Options options =
          create_scheduler_options(16, 4, 0, 4, 1);
      TestContinuousScheduler scheduler(&engine, options);
      EXPECT_EQ(scheduler.in_batch_prefix_cache_enabled(),
                global_enabled && in_batch_enabled);
    }
  }
}

TEST(ContinuousSchedulerTest, LearnsPrefixesWithoutCachePublication) {
  ScopedConfigValue<bool> chunked(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> chunk_size(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  FakeEngine engine(/*num_blocks=*/64,
                    /*block_size=*/4,
                    /*enable_prefix_cache=*/true,
                    /*enable_linear_attention=*/true);
  ContinuousScheduler::Options options = create_scheduler_options(
      /*max_tokens_per_batch=*/32,
      /*max_seqs_per_batch=*/4,
      /*num_speculative_tokens=*/0,
      /*max_tokens_per_chunk_for_prefill=*/16,
      /*dp_size=*/1);
  options.enable_schedule_overlap(false);
  TestContinuousScheduler scheduler(&engine, options);
  for (int32_t suffix = 2; suffix <= 5; ++suffix) {
    std::vector<int32_t> tokens(24, suffix);
    std::fill_n(tokens.begin(), 8, 1);
    auto observed = generate_request_with_prompt_tokens(
        tokens, /*max_tokens=*/4, /*max_context_len=*/64);
    EXPECT_EQ(
        scheduler.plan_linear_checkpoint(observed->sequences().front().get()),
        0u);
  }
  EXPECT_EQ(engine.block_manager_pool()->num_blocks_in_prefix_cache(),
            std::vector<size_t>{0});
  std::vector<int32_t> tokens(24, 6);
  std::fill_n(tokens.begin(), 8, 1);
  auto request = generate_request_with_prompt_tokens(
      tokens, /*max_tokens=*/4, /*max_context_len=*/64);
  ASSERT_TRUE(scheduler.add_request(request));
  auto batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front().get_allowed_max_tokens().front(), 8u);
  engine.block_manager_pool()->deallocate(request.get());
}

TEST(ContinuousSchedulerTest, LinearStatisticsShareAcrossDpOnlyWithinOwner) {
  ScopedConfigValue<bool> chunked(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> chunk_size(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  constexpr int32_t kDpSize = 2;
  FakeEngine first_engine(
      64, 4, true, true, InstanceRole::DEFAULT, std::nullopt, kDpSize);
  FakeEngine second_engine(
      64, 4, true, true, InstanceRole::DEFAULT, std::nullopt, kDpSize);
  ContinuousScheduler::Options options =
      create_scheduler_options(32, 4, 0, 16, kDpSize);
  TestContinuousScheduler first_scheduler(&first_engine, options);
  ContinuousScheduler::Options second_options = options;
  second_options.server_idx(1);
  TestContinuousScheduler second_scheduler(&second_engine, second_options);
  learn_linear_prefixes(first_scheduler, kDpSize);
  for (int32_t dp_rank = 0; dp_rank < kDpSize; ++dp_rank) {
    auto first_probe = generate_linear_prefix_request(6, dp_rank);
    auto second_probe = generate_linear_prefix_request(6, dp_rank);
    EXPECT_EQ(first_scheduler.plan_linear_checkpoint(
                  first_probe->sequences().front().get()),
              8u);
    EXPECT_EQ(second_scheduler.plan_linear_checkpoint(
                  second_probe->sequences().front().get()),
              0u);
  }
  learn_linear_prefixes(second_scheduler, kDpSize);
  first_scheduler.reset_prefix_cache();
  for (int32_t dp_rank = 0; dp_rank < kDpSize; ++dp_rank) {
    auto first_probe = generate_linear_prefix_request(6, dp_rank);
    auto second_probe = generate_linear_prefix_request(6, dp_rank);
    EXPECT_EQ(first_scheduler.plan_linear_checkpoint(
                  first_probe->sequences().front().get()),
              0u);
    EXPECT_EQ(second_scheduler.plan_linear_checkpoint(
                  second_probe->sequences().front().get()),
              8u);
  }
}

TEST(ContinuousSchedulerTest, LinearAdmissionUsesResolvedSchedulerMode) {
  struct TestCase {
    const char* name;
    bool prefix_cache = true;
    bool linear_attention = true;
    bool chunked_prefill = true;
    bool mix_batch = false;
    int32_t chunk_size = 16;
    InstanceRole role = InstanceRole::DEFAULT;
    const char* priority_strategy = "fcfs";
    bool enabled = false;
  };
  const TestCase cases[] = {
      {.name = "enabled", .enabled = true},
      {.name = "prefix_cache_disabled", .prefix_cache = false},
      {.name = "linear_state_disabled", .linear_attention = false},
      {.name = "chunked_prefill_disabled", .chunked_prefill = false},
      {.name = "invalid_chunk_size", .chunk_size = 0},
      {.name = "regular_chunk_geometry", .chunk_size = 4},
      {.name = "decode_role", .role = InstanceRole::DECODE},
      {.name = "mix_batch_without_chunked",
       .chunked_prefill = false,
       .mix_batch = true},
      {.name = "priority_enables_chunked",
       .chunked_prefill = false,
       .priority_strategy = "multi_slo_and_prio",
       .enabled = true},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    ScopedConfigValue<bool> chunked(
        SchedulerConfig::get_instance().enable_chunked_prefill(),
        test_case.chunked_prefill);
    ScopedConfigValue<bool> mix_batch(
        SchedulerConfig::get_instance().enable_mix_batch(),
        test_case.mix_batch);
    ScopedConfigValue<int32_t> chunk_size(
        SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(),
        test_case.chunk_size);
    FakeEngine engine(64,
                      4,
                      test_case.prefix_cache,
                      test_case.linear_attention,
                      test_case.role);
    ContinuousScheduler::Options options =
        create_scheduler_options(32, 4, 0, 16, 1, test_case.priority_strategy);
    options.enable_chunked_prefill(test_case.chunked_prefill);
    TestContinuousScheduler scheduler(&engine, options);
    EXPECT_EQ(scheduler.linear_prefix_admission_enabled(), test_case.enabled);
    learn_linear_prefixes(scheduler);
    auto probe = generate_linear_prefix_request(6);
    EXPECT_EQ(
        scheduler.plan_linear_checkpoint(probe->sequences().front().get()),
        test_case.enabled ? 8u : 0u);
  }
}

TEST(ContinuousSchedulerTest, GroupedLayoutDisablesLinearAdmission) {
  ScopedConfigValue<bool> chunked(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> chunk_size(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  FakeEngine engine(64, 4, true, true);
  BlockManagerPool::Options cache_options =
      engine.block_manager_pool()->options();
  cache_options.block_pools().erase(BlockType::KV);
  cache_options.swa_block_size(cache_options.kv_block_size())
      .sliding_window_size(4)
      .swa_blocks_per_seq(2);
  cache_options.block_pools()[BlockType::SWA] = 16;
  engine.set_block_manager_options(cache_options);
  ContinuousScheduler::Options options =
      create_scheduler_options(32, 4, 0, 16, 1);
  TestContinuousScheduler scheduler(&engine, options);
  EXPECT_FALSE(scheduler.linear_prefix_admission_enabled());
  learn_linear_prefixes(scheduler);
  auto probe = generate_linear_prefix_request(6);
  EXPECT_EQ(scheduler.plan_linear_checkpoint(probe->sequences().front().get()),
            0u);
}

TEST(ContinuousSchedulerTest, ScheduledPromptsTeachLinearCheckpoints) {
  ScopedConfigValue<bool> chunked(
      SchedulerConfig::get_instance().enable_chunked_prefill(), true);
  ScopedConfigValue<int32_t> chunk_size(
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(), 16);
  LinearPrefixExecutionEngine engine(64, 4, true, true);
  ContinuousScheduler::Options options =
      create_scheduler_options(32, 4, 0, 16, 1);
  options.enable_schedule_overlap(false);
  TestContinuousScheduler scheduler(&engine, options);
  for (int32_t suffix = 2; suffix <= 5; ++suffix) {
    auto request = generate_linear_prefix_request(suffix);
    ASSERT_TRUE(scheduler.add_request(request));
    for (int32_t step = 0; step < 4 && !request->finished(); ++step) {
      scheduler.step(absl::ZeroDuration());
    }
    ASSERT_TRUE(request->finished());
    scheduler.step(absl::ZeroDuration());
  }
  scheduler.wait_for_responses();
  engine.block_manager_pool()->reset_prefix_cache();
  EXPECT_EQ(engine.block_manager_pool()->num_blocks_in_prefix_cache(),
            std::vector<size_t>{0});
  auto probe = generate_linear_prefix_request(6);
  ASSERT_TRUE(scheduler.add_request(probe));
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(probe->sequences().front()->kv_cache_tokens_num(), 8u);
  for (int32_t step = 0; step < 4 && !probe->finished(); ++step) {
    scheduler.step(absl::ZeroDuration());
  }
  ASSERT_TRUE(probe->finished());
  scheduler.step(absl::ZeroDuration());
  scheduler.wait_for_responses();
}

TEST(ContinuousSchedulerTest, DecodeLinearEnablesInBatchPrefixReuse) {
  ScopedConfigValue<bool> global_prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  ScopedConfigValue<bool> in_batch_prefix_cache(
      KVCacheConfig::get_instance().enable_in_batch_prefix_cache(), true);
  FakeEngine engine(32, 4, true, true, InstanceRole::DECODE);
  // Decode keeps KV prefix reuse. LINEAR checkpoints are not published on
  // this role, and the prefill cap below stays off for DECODE.
  ContinuousScheduler::Options options =
      create_scheduler_options(16, 4, 0, 4, 1);
  options.instance_role(InstanceRole::DECODE).enable_disagg_pd(true);
  TestContinuousScheduler scheduler(&engine, options);
  EXPECT_TRUE(scheduler.in_batch_prefix_cache_enabled());

  const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  auto first_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  auto second_request = generate_request_with_prompt_tokens(prompt, 4, 32);
  ASSERT_TRUE(scheduler.add_request(first_request));
  ASSERT_TRUE(scheduler.add_request(second_request));
  auto batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 2u);
  Sequence* first_sequence = first_request->sequences().front().get();
  Sequence* second_sequence = second_request->sequences().front().get();
  EXPECT_EQ(first_sequence->kv_state().shared_tokens_num(), 0u);
  EXPECT_GT(second_sequence->kv_state().shared_tokens_num(), 0u);
  EXPECT_EQ(second_sequence->kv_state().blocks(BlockType::KV).front().id(),
            first_sequence->kv_state().blocks(BlockType::KV).front().id());
  EXPECT_EQ(engine.block_manager_pool()->num_blocks_in_prefix_cache(),
            std::vector<size_t>{2});
}

TEST(ContinuousSchedulerTest, DrainsInflightBatchBeforeRetryingBlockedQueue) {
  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 30000);
  request->state().output_func = [](const RequestOutput&) { return true; };
  OverlapDrainEngine engine;
  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  options.enable_schedule_overlap(true);
  ContinuousScheduler scheduler(&engine, options);
  ASSERT_TRUE(scheduler.add_request(request));
  scheduler.step(absl::ZeroDuration());
  request->set_cancel();

  auto collected = std::async(
      std::launch::async, [&scheduler] { scheduler.step(absl::Seconds(5)); });
  const std::future_status status = collected.wait_for(std::chrono::seconds(1));
  collected.get();
  EXPECT_EQ(status, std::future_status::ready);
  EXPECT_EQ(engine.completed_batches(), 1u);
}

TEST(ContinuousSchedulerTest, ResourceBlockedQueueRespectsSchedulingTimeout) {
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), true);
  for (const absl::Duration timeout :
       {absl::ZeroDuration(), absl::Milliseconds(5)}) {
    ContinuousScheduler::Options options =
        create_scheduler_options(64, 4, 0, 64, 1);
    options.enable_schedule_overlap(false);
    options.enable_chunked_prefill(true);
    FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
    engine.set_pending_async_release(true);
    TestContinuousScheduler scheduler(&engine, options);
    auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
    ASSERT_TRUE(scheduler.add_request(request));

    auto scheduled = std::async(
        std::launch::async, [&scheduler, timeout] { scheduler.step(timeout); });
    const std::future_status status =
        scheduled.wait_for(std::chrono::seconds(1));
    if (status != std::future_status::ready) {
      // Release the resource only for regression cleanup; request and queue
      // state after cleanup must not be used for the timeout assertions.
      engine.set_pending_async_release(false);
    }
    scheduled.get();

    ASSERT_EQ(status, std::future_status::ready);
    EXPECT_TRUE(scheduler.running_requests().empty());
    EXPECT_EQ(scheduler.get_waiting_requests_num(), 1u);
    EXPECT_GT(engine.blocked_allocation_calls(), 0u);
    // Each retry waits up to 1ms rather than spinning on a nonempty queue.
    EXPECT_LE(engine.blocked_allocation_calls(),
              static_cast<size_t>(absl::ToInt64Milliseconds(timeout)) + 1);
  }
}

TEST(ContinuousSchedulerTest,
     ResourceBlockedQueueResumesWithoutCompletionNotification) {
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), true);
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  options.enable_schedule_overlap(false);
  options.enable_chunked_prefill(true);
  FakeEngine engine(/*num_blocks=*/64, /*block_size=*/32);
  engine.set_pending_async_release(true);
  TestContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 30000);
  ASSERT_TRUE(scheduler.add_request(request));

  // Complete the simulated release on the scheduling thread between rounds.
  // Changing the flag concurrently with a failed allocation could make the
  // policy mistake temporary resource pressure for an unrecoverable failure.
  scheduler.after_next_prepare_batch(
      [&engine] { engine.set_pending_async_release(false); });
  auto scheduled = std::async(
      std::launch::async, [&scheduler] { scheduler.step(absl::Seconds(5)); });
  const std::future_status status = scheduled.wait_for(std::chrono::seconds(1));
  scheduled.get();

  EXPECT_EQ(status, std::future_status::ready);
  EXPECT_EQ(engine.blocked_allocation_calls(), 1u);
  ASSERT_EQ(scheduler.running_requests().size(), 1u);
  EXPECT_EQ(scheduler.running_requests().front(), request);
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest, CancelledOverlapRequestReleasesBeforeResult) {
  ScopedConfigValue<bool> overlap(
      SchedulerConfig::get_instance().enable_schedule_overlap(), true);
  for (const bool linear_state : {false, true}) {
    SCOPED_TRACE(linear_state);
    CancelledOverlapEngine engine(linear_state);
    ContinuousScheduler::Options options =
        create_scheduler_options(16, 4, 0, 4, 1);
    options.enable_schedule_overlap(true);
    TestContinuousScheduler scheduler(&engine, options);
    auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 8, 32);
    request->state().enable_schedule_overlap = true;
    request->state().output_func = [](const RequestOutput&) { return true; };
    const size_t initial_free_blocks =
        engine.block_manager_pool()->num_free_blocks().front();
    scheduler.add_request(request);
    scheduler.step(absl::ZeroDuration());
    Sequence* sequence = request->sequences().front().get();
    ASSERT_TRUE(sequence->has_any_blocks());
    ASSERT_EQ(engine.completed_batches(), 0u);
    const std::vector<int32_t> tokens(sequence->tokens());
    request->set_cancel();
    scheduler.step(absl::ZeroDuration());
    EXPECT_EQ(engine.completed_batches(), 1u);
    EXPECT_EQ(std::vector<int32_t>(sequence->tokens()), tokens);
    EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
    EXPECT_EQ(engine.block_manager_pool()->num_free_blocks().front(),
              initial_free_blocks);
    scheduler.wait_for_responses();
  }
}

// ===========================================================================
// M11.5 scheduler-overlap prework: block-lifecycle ordering when a request
// finishes inside the deferred output processing of an overlapped step.
//
// The non-PD timeline (step_with_schedule_overlap, one step scheduled in
// advance):
//   step N    : batch B_N dispatched while B_{N-1} runs on the device; the
//               deferred processing of B_{N-1} commits the request's last
//               real token and the request finishes.
//   step N+1 A: collect_finished deallocates the finished request's blocks
//               BEFORE the engine collects B_N's result (C).
//   step N+1 C: update_last_step_result(B_N) still dereferences the request's
//               sequences -- the scheduler's last_running_requests_ snapshot
//               (copied at step N's tail) keeps the request object alive
//               until this collection completes.
//
// ===========================================================================

class OverlapFinishEngine final : public FakeEngine {
 public:
  explicit OverlapFinishEngine(int32_t block_size = 4)
      : FakeEngine(32, block_size) {}

  ForwardOutput step(std::vector<Batch>& batches) override {
    ++step_calls_;
    for (Batch& batch : batches) {
      if (batch.empty()) {
        continue;
      }
      dispatched_batch_ids_.push_back(batch.batch_id());
      batch.prepare_forward_input(1, 0, model_args());
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        // The batch being dispatched still references live blocks.
        EXPECT_TRUE(sequence->has_any_blocks());
        dispatched_blocks_[sequence->request_id()].emplace_back(
            block_ids(*sequence));
        RawSampleOutput sample;
        RawToken token;
        // Stage-1 append under overlap: the driver's fake output is a
        // negative placeholder (worker_service.cpp builds arange(-1, ...)),
        // so the sequence stores a fake token for the next step's input.
        token.id = -1;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
      }
      batch.process_sample_output(output, false);
    }
    return {};
  }

  void update_last_step_result(std::vector<Batch>& batches) override {
    ++completed_batches_;
    for (Batch& batch : batches) {
      if (batch.empty()) {
        continue;
      }
      collected_batch_ids_.push_back(batch.batch_id());
      RawForwardOutput output;
      for (Sequence* sequence : batch.get_sequences()) {
        collected_blocks_[sequence->request_id()].emplace_back(
            block_ids(*sequence));
        if (sequence->finished() || sequence->cancelled()) {
          dispatches_at_finished_collection_ = step_calls_;
          EXPECT_FALSE(sequence->has_any_blocks());
          EXPECT_EQ(sequence->kv_cache_tokens_num(), 0);
        } else {
          EXPECT_TRUE(sequence->has_any_blocks());
        }
        RawSampleOutput sample;
        RawToken token;
        token.id = 5;
        sample.tokens.emplace_back(std::move(token));
        output.outputs.emplace_back(std::move(sample));
      }
      batch.process_sample_output(output, true);
    }
  }

  size_t step_calls() const { return step_calls_; }
  size_t completed_batches() const { return completed_batches_; }

  const std::vector<uint64_t>& dispatched_batch_ids() const {
    return dispatched_batch_ids_;
  }
  const std::vector<uint64_t>& collected_batch_ids() const {
    return collected_batch_ids_;
  }
  size_t dispatches_at_finished_collection() const {
    return dispatches_at_finished_collection_;
  }

  const std::vector<std::vector<int32_t>>& dispatched_blocks(
      const std::string& request_id) const {
    return dispatched_blocks_.at(request_id);
  }

  const std::vector<std::vector<int32_t>>& collected_blocks(
      const std::string& request_id) const {
    return collected_blocks_.at(request_id);
  }

 private:
  static std::vector<int32_t> block_ids(Sequence& sequence) {
    std::vector<int32_t> ids;
    ids.reserve(sequence.kv_state().num_blocks(BlockType::KV));
    for (const Block& block : sequence.kv_state().blocks(BlockType::KV)) {
      ids.emplace_back(block.id());
    }
    return ids;
  }

  size_t step_calls_ = 0;
  size_t completed_batches_ = 0;
  size_t dispatches_at_finished_collection_ = 0;
  std::vector<uint64_t> dispatched_batch_ids_;
  std::vector<uint64_t> collected_batch_ids_;
  std::unordered_map<std::string, std::vector<std::vector<int32_t>>>
      dispatched_blocks_;
  std::unordered_map<std::string, std::vector<std::vector<int32_t>>>
      collected_blocks_;
};

TEST(ContinuousSchedulerTest, OverlapFinishedRequestOutlivesInflightResult) {
  ScopedConfigValue<bool> overlap(
      SchedulerConfig::get_instance().enable_schedule_overlap(), true);
  OverlapFinishEngine engine;
  ContinuousScheduler::Options options =
      create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(true);
  TestContinuousScheduler scheduler(&engine, options);
  // max_tokens=1: the request finishes as soon as the deferred processing
  // commits its first real generated token. Sequence params copy
  // enable_schedule_overlap at Request construction, so the flag must be in
  // the RequestState (update_last_step_token CHECKs it).
  const std::vector<int32_t> prompt{1, 2, 3, 4};
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  stopping_checker.set_max_context_len(32);
  stopping_checker.set_ignore_eos(true);
  RequestState req_state("x",
                         prompt,
                         sampling_param,
                         scheduler_param,
                         stopping_checker,
                         prompt.size() + 30000,
                         /*n=*/1,
                         /*best_of=*/1,
                         /*logprobs=*/false,
                         /*stream=*/false,
                         /*echo=*/false,
                         /*skip_special_tokens=*/false,
                         /*enable_schedule_overlap=*/true,
                         /*output_func=*/nullptr,
                         /*outputs_func=*/nullptr);
  auto request =
      std::make_shared<Request>("1", "1", "1", std::move(req_state), "1");
  request->state().output_func = [](const RequestOutput&) { return true; };
  const std::weak_ptr<Request> watch = request;
  const size_t initial_free_blocks =
      engine.block_manager_pool()->num_free_blocks().front();
  scheduler.add_request(request);
  request.reset();

  // Step 1: prefill dispatched; its (fake) output appends the placeholder.
  scheduler.step(absl::ZeroDuration());
  // Step 2: decode dispatched one step ahead; the prefill's deferred result
  // commits the real token and finishes the request.
  scheduler.step(absl::ZeroDuration());
  // Step 3: collect_finished frees the finished request's blocks, THEN the
  // engine collects the in-flight decode batch's result (assertions inside
  // OverlapFinishEngine::update_last_step_result pin both halves).
  scheduler.step(absl::ZeroDuration());

  EXPECT_EQ(engine.step_calls(), 2u);
  EXPECT_EQ(engine.completed_batches(), 2u);
  ASSERT_EQ(engine.dispatched_batch_ids().size(), 2u);
  EXPECT_NE(engine.dispatched_batch_ids()[0], UNINITIALIZED_BATCH_ID);
  EXPECT_NE(engine.dispatched_batch_ids()[1], UNINITIALIZED_BATCH_ID);
  EXPECT_NE(engine.dispatched_batch_ids()[0], engine.dispatched_batch_ids()[1]);
  EXPECT_EQ(engine.collected_batch_ids(), engine.dispatched_batch_ids());
  scheduler.wait_for_responses();
  // The scheduler no longer holds the request: the deferred pipeline drained
  // and the last_running_requests_ snapshot was replaced.
  EXPECT_TRUE(watch.expired());
  EXPECT_EQ(engine.block_manager_pool()->num_free_blocks().front(),
            initial_free_blocks);
}

class ContinuousSchedulerOverlapRetentionTest
    : public ::testing::TestWithParam<std::pair<bool, bool>> {};

TEST_P(ContinuousSchedulerOverlapRetentionTest,
       MixedBatchRetainsBlocksUntilInflightCollection) {
  const bool pd_decode = GetParam().first;
  const bool cancel_request = GetParam().second;
  ScopedConfigValue<bool> overlap(
      SchedulerConfig::get_instance().enable_schedule_overlap(), true);
  OverlapFinishEngine engine(/*block_size=*/128);
  ContinuousScheduler::Options options =
      create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(true);
  if (pd_decode) {
    options.enable_disagg_pd(true);
    options.instance_role(InstanceRole::DECODE);
  }
  TestContinuousScheduler scheduler(&engine, options);
  const auto make_request = [](const std::string& id, int32_t max_tokens) {
    const std::vector<int32_t> prompt{1, 2, 3, 4};
    StoppingChecker stopping;
    stopping.set_max_generated_tokens(max_tokens);
    stopping.set_max_context_len(32);
    stopping.set_ignore_eos(true);
    RequestState state(
        "x",
        prompt,
        RequestSamplingParam(),
        SchedulerParam(),
        stopping,
        /*seq_capacity=*/128,
        /*n=*/1,
        /*best_of=*/1,
        /*logprobs=*/false,
        /*stream=*/false,
        /*echo=*/false,
        /*skip_special_tokens=*/false,
        /*enable_schedule_overlap=*/true,
        [](const RequestOutput&) { return true; },
        /*outputs_func=*/nullptr);
    return std::make_shared<Request>(id, id, id, std::move(state), id);
  };
  auto ending = make_request("ending", cancel_request ? 32 : 1);
  auto continuing = make_request("continuing", 2);
  const std::weak_ptr<Request> ending_watch = ending;
  const std::weak_ptr<Request> continuing_watch = continuing;
  const size_t initial_free_blocks =
      engine.block_manager_pool()->num_free_blocks().front();
  scheduler.add_request(ending);
  scheduler.add_request(continuing);
  ending.reset();
  continuing.reset();

  scheduler.step(absl::ZeroDuration());
  // Dispatch the next mixed batch, then commit the first result. Only the
  // ending request reaches its token limit; both requests still have a
  // deferred result to collect.
  scheduler.step(absl::ZeroDuration());
  ASSERT_FALSE(ending_watch.expired());
  ASSERT_FALSE(continuing_watch.expired());
  if (cancel_request) {
    ending_watch.lock()->set_cancel();
  }
  auto replacement = make_request("replacement", 1);
  const std::weak_ptr<Request> replacement_watch = replacement;
  scheduler.add_request(replacement);
  replacement.reset();
  scheduler.step(absl::ZeroDuration());

  const auto& ending_dispatches = engine.dispatched_blocks("ending");
  const auto& replacement_dispatches = engine.dispatched_blocks("replacement");
  const auto& continuing_dispatches = engine.dispatched_blocks("continuing");
  ASSERT_EQ(ending_dispatches.size(), 2u);
  ASSERT_EQ(ending_dispatches.front().size(), 1u);
  ASSERT_EQ(replacement_dispatches.size(), 1u);
  EXPECT_EQ(engine.dispatches_at_finished_collection(), 3u);
  EXPECT_NE(replacement_dispatches.front(), ending_dispatches.front());
  const auto& ending_collections = engine.collected_blocks("ending");
  ASSERT_EQ(ending_collections.size(), 2u);
  EXPECT_EQ(ending_collections.front(), ending_dispatches.front());
  EXPECT_TRUE(ending_collections.back().empty());
  ASSERT_EQ(continuing_dispatches.size(), 3u);
  ASSERT_EQ(continuing_dispatches.front().size(), 1u);
  for (const auto& ids : continuing_dispatches) {
    EXPECT_EQ(ids, continuing_dispatches.front());
    EXPECT_NE(ids, replacement_dispatches.front());
  }
  const auto& continuing_collections = engine.collected_blocks("continuing");
  ASSERT_EQ(continuing_collections.size(), 2u);
  for (const auto& ids : continuing_collections) {
    EXPECT_EQ(ids, continuing_dispatches.front());
  }

  // Finish the continuing and replacement requests and drain the final
  // deferred batch, checking that every request and block is released.
  scheduler.step(absl::ZeroDuration());
  scheduler.step(absl::ZeroDuration());
  scheduler.wait_for_responses();
  EXPECT_EQ(engine.step_calls(), 4u);
  EXPECT_EQ(engine.completed_batches(), 4u);
  EXPECT_TRUE(ending_watch.expired());
  EXPECT_TRUE(continuing_watch.expired());
  EXPECT_TRUE(replacement_watch.expired());
  EXPECT_EQ(engine.block_manager_pool()->num_free_blocks().front(),
            initial_free_blocks);
}

INSTANTIATE_TEST_SUITE_P(FinishedAndCancelled,
                         ContinuousSchedulerOverlapRetentionTest,
                         ::testing::Values(std::make_pair(false, false),
                                           std::make_pair(false, true),
                                           std::make_pair(true, false),
                                           std::make_pair(true, true)));

TEST(ContinuousSchedulerTest,
     AdmissionRejectsMultipleCandidatesForLinearModels) {
  const std::vector<std::pair<int32_t, size_t>> sampling_modes = {
      {0, 1}, {1, 1}, {2, 1}, {0, 2}};
  for (const bool linear_state : {false, true}) {
    for (const auto& [beam_width, best_of] : sampling_modes) {
      SCOPED_TRACE(::testing::Message() << "linear_state=" << linear_state
                                        << ", beam_width=" << beam_width);
      FakeEngine engine(32, 4, false, linear_state);
      ContinuousScheduler::Options options =
          create_scheduler_options(16, 4, 0, 4, 1);
      TestContinuousScheduler scheduler(&engine, options);
      auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 8, 32);
      request->state().sampling_param.beam_width = beam_width;
      request->state().best_of = best_of;
      int32_t callback_count = 0;
      std::optional<Status> callback_status;
      request->state().output_func = [&](const RequestOutput& output) {
        ++callback_count;
        callback_status = output.status;
        return true;
      };
      const size_t free_blocks =
          engine.block_manager_pool()->num_free_blocks().front();
      EXPECT_TRUE(scheduler.add_request(request));
      scheduler.wait_for_responses();
      if (linear_state && (beam_width > 1 || best_of > 1)) {
        EXPECT_EQ(callback_count, 1);
        ASSERT_TRUE(callback_status.has_value());
        EXPECT_EQ(callback_status->code(), StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(callback_status->message(),
                  "Beam search and best_of > 1 are not supported with LINEAR "
                  "attention.");
        EXPECT_EQ(scheduler.scheduler_queue_size(), 0u);
        EXPECT_EQ(engine.prefetch_calls(), 0u);
      } else {
        EXPECT_EQ(callback_count, 0);
        EXPECT_EQ(scheduler.scheduler_queue_size(), 1u);
        EXPECT_EQ(engine.prefetch_calls(), 1u);
      }
      EXPECT_EQ(engine.block_manager_pool()->num_free_blocks().front(),
                free_blocks);
      EXPECT_FALSE(request->sequences().front()->has_any_blocks());
      EXPECT_FALSE(request->sequences().front()->has_block(BlockType::LINEAR));
    }
  }
}

TEST(ContinuousSchedulerTest, PrefetchCompletesBeforeSchedulerQueueAdmission) {
  const double input_before = COUNTER_VALUE(request_input_tokens_total);
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestContinuousScheduler>(engine.get(), options);
  std::shared_ptr<Request> request =
      generate_request({8},
                       {4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000)[0];

  ASSERT_TRUE(scheduler->add_request(request));
  EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total) - input_before, 8);
  scheduler->report_queues();
  auto* prefetch_gauge =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"prefetch", "0"});
  ASSERT_NE(prefetch_gauge, nullptr);
  EXPECT_DOUBLE_EQ(prefetch_gauge->get_value(), 1.0);
  auto* waiting_gauge = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"0"});
  ASSERT_NE(waiting_gauge, nullptr);
  EXPECT_DOUBLE_EQ(waiting_gauge->get_value(), 0.0);
  EXPECT_EQ(engine->prefetch_calls(), 1u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  std::vector<Batch> batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  engine->set_prefetch_ready(true);
  scheduler->report_queues();
  EXPECT_DOUBLE_EQ(prefetch_gauge->get_value(), 0.0);
  auto* ingress =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"ingress", "0"});
  ASSERT_NE(ingress, nullptr);
  EXPECT_DOUBLE_EQ(ingress->get_value(), 1.0);
  batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], request->sequences().front().get());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"0"});
  ASSERT_NE(waiting, nullptr);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
}

TEST(ContinuousSchedulerTest, ReportsQueuesAndIsolatesInstanceLifecycle) {
  const double previous_waiting = GAUGE_VALUE(num_waiting_requests);
  ScopeGuard restore_metrics(
      [&] { GAUGE_SET(num_waiting_requests, previous_waiting); });
  GAUGE_SET(num_waiting_requests, 17.0);
  auto options = create_scheduler_options(64, 4, 0, 64, 1);
  options.server_idx(410);
  FakeEngine engine(64, 32);
  TestContinuousScheduler other(&engine, options);
  other.set_extra_queue(2);
  other.report_queues();
  auto* other_waiting =
      MULTI_GAUGE_scheduler_waiting_requests.get_stats({"410"});
  ASSERT_NE(other_waiting, nullptr);
  options.server_idx(415);
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"415"});
  auto* extra =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"test_extension", "415"});
  ASSERT_NE(waiting, nullptr);
  ASSERT_NE(extra, nullptr);
  {
    TestContinuousScheduler scheduler(&engine, options);
    auto requests = generate_request({8, 8, 8, 8, 8, 8},
                                     {4, 4, 4, 4, 4, 4},
                                     std::nullopt,
                                     std::nullopt,
                                     std::nullopt,
                                     std::nullopt,
                                     30000);
    scheduler.populate_observed_queues(requests);
    ASSERT_TRUE(scheduler.enqueue_direct(requests.back()));
    scheduler.report_queues();
    EXPECT_DOUBLE_EQ(waiting->get_value(), 6.0);
    for (const std::string& queue :
         {"ingress", "prefill", "chunk", "decode", "unified", "restore"}) {
      auto* gauge =
          MULTI_GAUGE_scheduler_queue_requests.get_stats({queue, "415"});
      ASSERT_NE(gauge, nullptr);
      EXPECT_DOUBLE_EQ(gauge->get_value(), 1.0);
    }
    scheduler.clear_observed_queues();
    std::shared_ptr<Request> dequeued;
    ASSERT_TRUE(scheduler.dequeue_direct(dequeued));
    scheduler.report_queues();
    EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
    scheduler.set_extra_queue(3);
    scheduler.report_queues();
    EXPECT_DOUBLE_EQ(extra->get_value(), 3.0);
    scheduler.set_extra_queue(0, false);
    scheduler.report_queues();
  }
  EXPECT_DOUBLE_EQ(extra->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(other_waiting->get_value(), 2.0);
  EXPECT_DOUBLE_EQ(GAUGE_VALUE(num_waiting_requests), 17.0);
}

class DeferredQueueMetricsTest : public ::testing::TestWithParam<bool> {};

TEST_P(DeferredQueueMetricsTest,
       CancelledIngressAndDeferredRequestsFallBackToIdle) {
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), GetParam());
  auto options = create_scheduler_options(8, 1, 0, 8, 1);
  options.priority_strategy(GetParam() ? "multi_slo_and_prio" : "fcfs")
      .enable_chunked_prefill(true)
      .server_idx(417);
  FakeEngine engine(64, 32);
  TestContinuousScheduler scheduler(&engine, options);
  auto requests = generate_request({8, 8, 8},
                                   {4, 4, 4},
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   30000);
  for (auto& request : requests) {
    request->state().output_func = [](const RequestOutput&) { return true; };
    ASSERT_TRUE(scheduler.add_request(request));
  }
  requests.front()->set_cancel();
  auto batches = scheduler.prepare();
  ASSERT_EQ(batches.front().size(), 1u);
  auto* deferred = MULTI_GAUGE_scheduler_queue_requests.get_stats(
      {GetParam() ? "unified" : "prefill", "417"});
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"417"});
  ASSERT_NE(deferred, nullptr);
  ASSERT_NE(waiting, nullptr);
  EXPECT_DOUBLE_EQ(deferred->get_value(), 1.0);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 1.0);
  for (auto& request : requests) {
    request->set_cancel();
  }
  EXPECT_TRUE(scheduler.prepare().front().empty());
  EXPECT_DOUBLE_EQ(deferred->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
  scheduler.wait_for_responses();
}

INSTANTIATE_TEST_SUITE_P(Policies, DeferredQueueMetricsTest, ::testing::Bool());

TEST(ContinuousSchedulerTest, PendingIsLiveWithoutPreparingBatches) {
  const double previous_pending = GAUGE_VALUE(num_pending_requests);
  ScopeGuard restore_metrics(
      [&] { GAUGE_SET(num_pending_requests, previous_pending); });
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  options.server_idx_ = 411;
  auto engine = std::make_unique<FakeEngine>(64, 32);
  {
    TestContinuousScheduler scheduler(engine.get(), options);
    const std::string metric = "scheduler_preprocessing_requests_411";
    EXPECT_EQ(bvar::Variable::describe_exposed(metric), "0");
    scheduler.incr_pending_requests(2);
    EXPECT_EQ(bvar::Variable::describe_exposed(metric), "2");
    scheduler.prepare();
    EXPECT_DOUBLE_EQ(GAUGE_VALUE(num_pending_requests), 2.0);
    scheduler.pause();
    scheduler.step(absl::ZeroDuration());
    ASSERT_TRUE(scheduler.is_paused());
    scheduler.decr_pending_requests();
    EXPECT_EQ(bvar::Variable::describe_exposed(metric), "1");
    scheduler.step(absl::ZeroDuration());
    EXPECT_DOUBLE_EQ(GAUGE_VALUE(num_pending_requests), 1.0);
    scheduler.decr_pending_requests();
    EXPECT_EQ(bvar::Variable::describe_exposed(metric), "0");
    scheduler.step(absl::ZeroDuration());
    EXPECT_DOUBLE_EQ(GAUGE_VALUE(num_pending_requests), 0.0);
  }
  EXPECT_TRUE(
      bvar::Variable::describe_exposed("scheduler_preprocessing_requests_411")
          .empty());
}

TEST(ContinuousSchedulerTest,
     CancelledPendingPrefetchReleasesAdmissionWithoutEnqueue) {
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestContinuousScheduler>(engine.get(), options);
  std::shared_ptr<Request> request =
      generate_request({8},
                       {4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000)[0];
  std::atomic<int32_t> terminal_outputs{0};
  request->state().output_func = [&](const RequestOutput& output) {
    EXPECT_TRUE(output.cancelled);
    EXPECT_EQ(output.status->code(), StatusCode::CANCELLED);
    ++terminal_outputs;
    return true;
  };

  ASSERT_TRUE(scheduler->add_request(request));
  ASSERT_EQ(scheduler->get_waiting_requests_num(), 1u);
  request->set_cancel();

  auto completed = generate_request_with_prompt_tokens({1, 2}, 4, 32, "");
  std::atomic<int32_t> completed_outputs{0};
  completed->state().output_func = [&](const RequestOutput& output) {
    EXPECT_TRUE(output.finished);
    EXPECT_FALSE(output.cancelled);
    EXPECT_EQ(output.status->code(), StatusCode::OK);
    EXPECT_EQ(output.usage->num_generated_tokens, 0);
    ++completed_outputs;
    return true;
  };
  ASSERT_TRUE(scheduler->add_request(completed));
  completed->sequences().front()->finish();

  std::vector<Batch> batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 2u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);

  engine->set_prefetch_ready(true);
  scheduler->wait_for_responses();
  EXPECT_EQ(terminal_outputs.load(), 1);
  EXPECT_EQ(completed_outputs.load(), 1);
  EXPECT_TRUE(request->has_terminal_outcome());
  EXPECT_TRUE(completed->has_terminal_outcome());
  for (const auto& terminal_request : {request, completed}) {
    const auto timing = terminal_request->state().timing->snapshot();
    EXPECT_TRUE(timing.terminal);
    EXPECT_FALSE(timing.server_ttft.valid);
    EXPECT_FALSE(timing.prefill_time.valid);
    EXPECT_FALSE(timing.decode_time.milliseconds.has_value());
  }
  scheduler->complete_request(completed);
  EXPECT_EQ(completed_outputs.load(), 1);
  batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  auto* waiting = MULTI_GAUGE_scheduler_waiting_requests.get_stats({"0"});
  auto* prefetch =
      MULTI_GAUGE_scheduler_queue_requests.get_stats({"prefetch", "0"});
  ASSERT_NE(waiting, nullptr);
  ASSERT_NE(prefetch, nullptr);
  EXPECT_DOUBLE_EQ(waiting->get_value(), 0.0);
  EXPECT_DOUBLE_EQ(prefetch->get_value(), 0.0);
}

TEST(ContinuousSchedulerTest, QueueCapacityRejectsBeforePrefetchStarts) {
  const double input_before = COUNTER_VALUE(request_input_tokens_total);
  ScopedConfigValue<int32_t> request_queue_size(
      SchedulerConfig::get_instance().request_queue_size(), 1);
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestContinuousScheduler>(engine.get(), options);
  std::vector<std::shared_ptr<Request>> requests =
      generate_request({8, 8},
                       {4, 4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000);

  ASSERT_TRUE(scheduler->add_request(requests[0]));
  EXPECT_EQ(engine->prefetch_calls(), 1u);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 0u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);

  EXPECT_FALSE(scheduler->add_request(requests[1]));
  EXPECT_EQ(COUNTER_VALUE(request_input_tokens_total) - input_before, 8);
  EXPECT_EQ(engine->prefetch_calls(), 1u);
  engine->set_prefetch_ready(true);
  EXPECT_EQ(scheduler->scheduler_queue_size(), 1u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest, RejectedPdAdmissionCannotClaimQueuedOrValidTtft) {
  ScopedConfigValue<int32_t> request_queue_size(
      SchedulerConfig::get_instance().request_queue_size(), 1);
  auto options = create_scheduler_options(64, 4, 0, 64, 1);
  options.enable_disagg_pd() = true;
  auto engine = std::make_unique<FakeEngine>(64, 32);
  TestContinuousScheduler scheduler(engine.get(), options);
  auto requests = generate_request({8, 8},
                                   {4, 4},
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   /*max_context_len=*/30000);
  ASSERT_TRUE(scheduler.enqueue_direct(requests[0]));
  requests[1]->state().timing->record_arrival();
  requests[1]->state().output_func = [](const RequestOutput&) { return true; };
  EXPECT_FALSE(scheduler.add_request(requests[1]));
  EXPECT_EQ(engine->prefetch_calls(), 0u);
  // The master owns the rejected-admission terminal update.
  requests[1]->state().timing->update_from_finished_request(
      /*generation_complete=*/false);
  scheduler.complete_request(requests[1]);
  const auto sample = requests[1]->state().timing->snapshot();
  EXPECT_TRUE(sample.terminal);
  EXPECT_TRUE(sample.pd_local);
  EXPECT_FALSE(sample.pd_handoff_accepted);
  EXPECT_FALSE(sample.queued_time.milliseconds.has_value());
  EXPECT_FALSE(sample.server_ttft.valid);
  EXPECT_FALSE(sample.prefill_time.valid);
  EXPECT_FALSE(sample.decode_time.valid);
  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler.dequeue_direct(queued));
}

TEST(ContinuousSchedulerTest,
     CompletedPrefetchWaitsWhenAnotherProducerFillsQueue) {
  ScopedConfigValue<int32_t> request_queue_size(
      SchedulerConfig::get_instance().request_queue_size(), 1);
  ContinuousScheduler::Options options =
      create_scheduler_options(64, 4, 0, 64, 1);
  auto engine = std::make_unique<FakeEngine>(64, 32);
  engine->set_prefetch_ready(false);
  auto scheduler =
      std::make_unique<TestContinuousScheduler>(engine.get(), options);
  std::vector<std::shared_ptr<Request>> requests =
      generate_request({8, 8},
                       {4, 4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       /*max_context_len=*/30000);

  ASSERT_TRUE(scheduler->add_request(requests[0]));
  ASSERT_TRUE(scheduler->enqueue_direct(requests[1]));

  auto completion = std::async(std::launch::async,
                               [&engine] { engine->set_prefetch_ready(true); });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (scheduler->queue_write_count() < 2 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(scheduler->queue_write_count(), 2u);
  EXPECT_EQ(completion.wait_for(std::chrono::milliseconds(0)),
            std::future_status::timeout);

  std::shared_ptr<Request> queued;
  ASSERT_TRUE(scheduler->dequeue_direct(queued));
  EXPECT_EQ(queued, requests[1]);
  ASSERT_EQ(completion.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  completion.get();

  ASSERT_TRUE(scheduler->dequeue_direct(queued));
  EXPECT_EQ(queued, requests[0]);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
}

TEST(ContinuousSchedulerTest, ContextParallelPrefillDoesNotMixDecode) {
  ContinuousScheduler::Options opt = create_scheduler_options(8, 8, 0, 4, 1);
  opt.enable_chunked_prefill() = true;
  opt.cp_size() = 2;  // CP > 1 forces exclusive batch (no mix)

  auto engine = std::make_unique<FakeEngine>(32, 32);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  ASSERT_NE(scheduler.get(), nullptr);

  auto requests = generate_request({2, 10},
                                   {8, 8},
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   std::nullopt,
                                   30000);
  for (auto& req : requests) {
    scheduler->add_request(req);
  }

  auto batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1);
  ASSERT_EQ(batches[0].size(), 2);
  const auto& allowed_max_tokens = batches[0].get_allowed_max_tokens();
  ASSERT_EQ(allowed_max_tokens.size(), 2);

  make_request_decode_ready(requests[0]);
  set_chunk_kv(requests[1], allowed_max_tokens[1]);

  batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1);
  ASSERT_EQ(batches[0].size(), 1);

  const auto forward_input =
      batches[0].prepare_forward_input(1, 0, ModelArgs());
  EXPECT_TRUE(
      forward_input.input_params.meta.batch_forward_type.is_chunked_prefill());
  EXPECT_FALSE(forward_input.input_params.meta.batch_forward_type.is_mixed());
  EXPECT_EQ(forward_input.input_params.meta.num_sequences, 1);
  EXPECT_EQ(batches[0].get_allowed_max_tokens()[0],
            opt.max_tokens_per_chunk_for_prefill());
}

TEST(SchedulerFactoryTest, DisaggPDChunkedPrefillUsesDisaggPD) {
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000, 256, 2, 1024, 1);
  opt.enable_disagg_pd() = true;
  opt.enable_chunked_prefill() = true;

  EXPECT_EQ(select_scheduler_kind(opt), SchedulerKind::DISAGG_PD);
}

TEST(ContinuousSchedulerTest, BeamStrictNoPartialScheduling) {
  ContinuousScheduler::Options opt =
      create_scheduler_options(2, 8, 0, 1024, 1, "fcfs");
  auto engine = std::make_unique<FakeEngine>(64, 32);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  auto req1 = generate_request({64},
                               {10},
                               std::nullopt,
                               std::nullopt,
                               std::vector<int32_t>{1},
                               std::vector<int32_t>{0},
                               30000)[0];
  make_request_decode_ready(req1);

  auto beam_req = generate_request({64},
                                   {10},
                                   std::nullopt,
                                   std::nullopt,
                                   std::vector<int32_t>{1},
                                   std::vector<int32_t>{2},
                                   30000)[0];
  // Manually duplicate beam sequence to simulate a decoded beam group.
  beam_req->sequences().emplace_back(
      std::make_unique<Sequence>(*beam_req->sequences()[0]));
  ASSERT_EQ(beam_req->sequences().size(), 2u);
  make_request_decode_ready(beam_req);

  scheduler->add_request(req1);
  scheduler->add_request(beam_req);
  auto batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_EQ(batch[0].size(), 1u);
  EXPECT_EQ(batch[0][0], req1->sequences()[0].get());
  EXPECT_EQ(scheduler->running_requests().size(), 1u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0u);
  EXPECT_NE(batch[0][0], beam_req->sequences()[0].get());
  EXPECT_NE(batch[0][0], beam_req->sequences()[1].get());
}

TEST(ContinuousSchedulerTest, BeamAllocationFailureReleasesAllKv) {
  auto options = create_scheduler_options(16, 8, 0, 16, 1, "fcfs");
  FakeEngine engine(/*num_blocks=*/16, /*block_size=*/4);
  scheduler_test::ContinuousSchedulerAdapter scheduler(&engine, options);
  auto request = generate_request({8},
                                  {4},
                                  std::nullopt,
                                  std::nullopt,
                                  std::vector<int32_t>{1},
                                  std::vector<int32_t>{2},
                                  /*max_context_len=*/32)[0];
  request->state().output_func = [](const RequestOutput&) { return true; };
  auto& sequences = request->sequences();
  sequences.emplace_back(std::make_unique<Sequence>(*sequences.front()));
  auto* pool = engine.block_manager_pool();
  const auto initial_free = pool->num_free_blocks();
  for (const auto& sequence : sequences) {
    ASSERT_TRUE(pool->try_allocate(sequence.get()));
  }
  make_request_decode_ready(request);

  // Let strict decode grow the first beam, then fail the second allocation.
  pool->reject_allocation_for(sequences.back().get());
  ASSERT_TRUE(scheduler.add_request(request));
  const auto batch = scheduler.prepare();
  ASSERT_EQ(batch.size(), 1u);
  EXPECT_TRUE(batch.front().empty());
  EXPECT_TRUE(request->preempted());
  for (const auto& sequence : sequences) {
    EXPECT_FALSE(sequence->has_any_blocks());
    EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
  }
  EXPECT_EQ(pool->num_free_blocks(), initial_free);
}

TEST(BlockManagerPoolTest, AllocateFailureRollsBackSharedPrefixBlocks) {
  auto engine = std::make_unique<FakeEngine>(3, 4, true);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  auto cached_request =
      generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
  auto failed_request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 1, 30000);
  auto later_request =
      generate_request_with_prompt_tokens({20, 21, 22, 23}, 1, 30000);

  auto* cached_sequence = cached_request->sequences()[0].get();
  ASSERT_TRUE(block_manager_pool->allocate(cached_sequence,
                                           cached_sequence->num_tokens()));
  cached_sequence->kv_state().set_kv_cache_tokens_num(
      cached_sequence->num_tokens());
  block_manager_pool->deallocate(cached_sequence);

  const size_t free_blocks_before_failure =
      util::max(block_manager_pool->num_free_blocks());
  const size_t used_blocks_before_failure =
      util::min(block_manager_pool->num_used_blocks());
  EXPECT_EQ(free_blocks_before_failure, 0);

  auto* failed_sequence = failed_request->sequences()[0].get();
  EXPECT_FALSE(block_manager_pool->allocate(failed_sequence,
                                            failed_sequence->num_tokens()));
  EXPECT_EQ(failed_sequence->kv_state().num_blocks(BlockType::KV), 0);
  EXPECT_EQ(failed_sequence->kv_state().shared_blocks_num(BlockType::KV), 0);
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before_failure);
  EXPECT_EQ(util::min(block_manager_pool->num_used_blocks()),
            used_blocks_before_failure);

  auto* later_sequence = later_request->sequences()[0].get();
  EXPECT_TRUE(block_manager_pool->allocate(later_sequence,
                                           later_sequence->num_tokens()));
  EXPECT_EQ(later_sequence->kv_state().num_blocks(BlockType::KV), 1);

  (void)engine.release();
}

TEST(ContinuousSchedulerTest,
     BlockExhaustionDefersRequestAfterCurrentBatchHasWork) {
  ScopedConfigValue<double> memory_threshold(
      SchedulerConfig::get_instance()
          .prefill_scheduling_memory_usage_threshold(),
      2.0);
  auto engine = std::make_unique<FakeEngine>(
      /*num_blocks=*/4, /*block_size=*/4);
  ContinuousScheduler::Options options =
      create_scheduler_options(/*max_tokens_per_batch=*/16,
                               /*max_seqs_per_batch=*/2,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/8,
                               /*dp_size=*/1);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), options);

  auto scheduled_request =
      generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
  auto deferred_request = generate_request_with_prompt_tokens(
      {9, 10, 11, 12, 13, 14, 15, 16}, 1, 30000);
  ASSERT_TRUE(scheduler->add_request(scheduled_request));
  ASSERT_TRUE(scheduler->add_request(deferred_request));

  std::vector<Batch> batches = scheduler->prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_request->sequences()[0].get());
  EXPECT_EQ(scheduler->running_requests().size(), 1u);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 1u);
  EXPECT_FALSE(deferred_request->finished());
  EXPECT_EQ(
      deferred_request->sequences()[0]->kv_state().num_blocks(BlockType::KV),
      0u);

  (void)engine.release();
}

TEST(ContinuousSchedulerTest,
     LinearSlotExhaustionDefersColdPrefillUntilSlotsAreReleased) {
  ScopedConfigValue<double> memory_threshold(
      SchedulerConfig::get_instance()
          .prefill_scheduling_memory_usage_threshold(),
      2.0);
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), false);
  FakeEngine engine(/*num_blocks=*/32,
                    /*block_size=*/4,
                    /*enable_prefix_cache=*/false,
                    /*enable_linear_attention=*/true,
                    InstanceRole::DEFAULT,
                    /*linear_state_num_slots=*/3);
  ContinuousScheduler::Options options =
      create_scheduler_options(/*max_tokens_per_batch=*/16,
                               /*max_seqs_per_batch=*/2,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/4,
                               /*dp_size=*/1);
  options.enable_chunked_prefill(true).enable_schedule_overlap(false);
  int32_t callback_count = 0;
  std::optional<Status> callback_status;
  auto scheduled_request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4, 5, 6, 7, 8, 9}, /*max_tokens=*/1, /*max_context_len=*/32);
  auto deferred_request =
      generate_request_with_prompt_tokens({11, 12, 13, 14, 15, 16, 17, 18, 19},
                                          /*max_tokens=*/1,
                                          /*max_context_len=*/32);
  scheduled_request->state().output_func = [](const RequestOutput&) {
    return true;
  };
  deferred_request->state().output_func = [&](const RequestOutput& output) {
    ++callback_count;
    callback_status = output.status;
    return true;
  };
  TestContinuousScheduler scheduler(&engine, options);
  Sequence* scheduled_sequence = scheduled_request->sequences().front().get();
  Sequence* deferred_sequence = deferred_request->sequences().front().get();
  ASSERT_TRUE(scheduler.add_request(scheduled_request));

  std::vector<Batch> batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_sequence);
  ASSERT_EQ(scheduled_sequence->kv_state().num_blocks(BlockType::LINEAR), 1u);
  const int32_t scheduled_source =
      scheduled_sequence->last_block_id(BlockType::LINEAR);
  set_chunk_kv(scheduled_request, /*kv_tokens=*/4);

  ASSERT_TRUE(scheduler.add_request(deferred_request));
  batches.clear();
  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_sequence);
  ASSERT_EQ(scheduled_sequence->kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(
      scheduled_sequence->kv_state().blocks(BlockType::LINEAR).front().id(),
      scheduled_source);
  EXPECT_NE(scheduled_sequence->last_block_id(BlockType::LINEAR),
            scheduled_source);
  EXPECT_EQ(scheduled_sequence->kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_FALSE(deferred_sequence->has_any_blocks());
  EXPECT_EQ(deferred_sequence->kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(deferred_request->finished());
  EXPECT_FALSE(deferred_request->cancelled());
  EXPECT_EQ(callback_count, 0);
  EXPECT_FALSE(callback_status.has_value());

  scheduled_request->set_cancel();
  batches.clear();
  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], deferred_sequence);
  EXPECT_FALSE(scheduled_sequence->has_any_blocks());
  ASSERT_EQ(deferred_sequence->kv_state().num_blocks(BlockType::LINEAR), 1u);
  const Slice<Block> retried_blocks =
      deferred_sequence->kv_state().blocks(BlockType::LINEAR);
  // The batch keeps the write slot alive, adding an execution reference after
  // allocation completes.
  EXPECT_EQ(retried_blocks.back().ref_count(), 2u);
  EXPECT_EQ(deferred_sequence->kv_state().num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(deferred_sequence->kv_cache_tokens_num(), 0u);
  EXPECT_EQ(callback_count, 0);
  EXPECT_FALSE(callback_status.has_value());

  deferred_request->set_cancel();
  batches.clear();
  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_FALSE(deferred_sequence->has_any_blocks());
}

TEST(ContinuousSchedulerTest,
     LinearSlotExhaustionFailsIdleColdPrefillRetryExactlyOnce) {
  ScopedConfigValue<double> memory_threshold(
      SchedulerConfig::get_instance()
          .prefill_scheduling_memory_usage_threshold(),
      2.0);
  ScopedConfigValue<bool> mix_batch(
      SchedulerConfig::get_instance().enable_mix_batch(), false);
  FakeEngine engine(/*num_blocks=*/32,
                    /*block_size=*/4,
                    /*enable_prefix_cache=*/false,
                    /*enable_linear_attention=*/true,
                    InstanceRole::DEFAULT,
                    /*linear_state_num_slots=*/3);
  ContinuousScheduler::Options options =
      create_scheduler_options(/*max_tokens_per_batch=*/16,
                               /*max_seqs_per_batch=*/2,
                               /*num_speculative_tokens=*/0,
                               /*max_tokens_per_chunk_for_prefill=*/4,
                               /*dp_size=*/1);
  options.enable_chunked_prefill(true).enable_schedule_overlap(false);
  int32_t callback_count = 0;
  std::optional<Status> callback_status;
  auto scheduled_request = generate_request_with_prompt_tokens(
      {1, 2, 3, 4, 5, 6, 7, 8, 9}, /*max_tokens=*/1, /*max_context_len=*/32);
  auto deferred_request =
      generate_request_with_prompt_tokens({11, 12, 13, 14, 15, 16, 17, 18, 19},
                                          /*max_tokens=*/1,
                                          /*max_context_len=*/32);
  scheduled_request->state().output_func = [](const RequestOutput&) {
    return true;
  };
  deferred_request->state().output_func = [&](const RequestOutput& output) {
    ++callback_count;
    callback_status = output.status;
    return true;
  };
  TestContinuousScheduler scheduler(&engine, options);
  Sequence* scheduled_sequence = scheduled_request->sequences().front().get();
  Sequence* deferred_sequence = deferred_request->sequences().front().get();
  ASSERT_TRUE(scheduler.add_request(scheduled_request));

  std::vector<Batch> batches = scheduler.prepare();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_sequence);
  ASSERT_EQ(scheduled_sequence->kv_state().num_blocks(BlockType::LINEAR), 1u);
  set_chunk_kv(scheduled_request, /*kv_tokens=*/4);

  ASSERT_TRUE(scheduler.add_request(deferred_request));
  batches.clear();
  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches.front().size(), 1u);
  EXPECT_EQ(batches.front()[0], scheduled_sequence);
  ASSERT_EQ(scheduled_sequence->kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_FALSE(deferred_sequence->has_any_blocks());
  EXPECT_EQ(deferred_sequence->kv_cache_tokens_num(), 0u);
  EXPECT_FALSE(deferred_request->finished());
  EXPECT_FALSE(deferred_request->cancelled());
  EXPECT_EQ(callback_count, 0);
  EXPECT_FALSE(callback_status.has_value());

  // Keep A's real slots occupied after cancellation, so B's idle retry still
  // cannot allocate a private destination. Owners must die before the engine.
  const Slice<Block> scheduled_blocks =
      scheduled_sequence->kv_state().blocks(BlockType::LINEAR);
  std::vector<Block> held_slots(scheduled_blocks.begin(),
                                scheduled_blocks.end());
  scheduled_request->set_cancel();
  batches.clear();
  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_FALSE(scheduled_sequence->has_any_blocks());
  EXPECT_FALSE(deferred_sequence->has_any_blocks());
  EXPECT_TRUE(scheduler.running_requests().empty());
  EXPECT_EQ(scheduler.get_waiting_requests_num(), 0u);
  EXPECT_EQ(callback_count, 1);
  ASSERT_TRUE(callback_status.has_value());
  EXPECT_EQ(callback_status->code(), StatusCode::RESOURCE_EXHAUSTED);

  batches = scheduler.prepare();
  scheduler.wait_for_responses();
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches.front().empty());
  EXPECT_EQ(callback_count, 1);
  held_slots.clear();
}

TEST(ContinuousSchedulerTest,
     PDDecodeBestOfNExpandsAndSharesPromptViaPrefixCache) {
  // Disagg PD decode instance flow:
  //   1. request arrives from the prefill instance with kv_cache_tokens_num
  //      already advanced (try_allocate + append_token(first_token)).
  //   2. ContinuousScheduler::prepare_batch must short-circuit the waiting
  //      queue and push directly into running_requests_.
  //   3. handle_running_requests must trigger expand_sequences(true) and
  //      cache(seq[0]) so the expanded seq[1..best_of-1] can hit the
  //      shared prompt blocks via prefix cache.
  ContinuousScheduler::Options opt =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  auto engine =
      std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/true);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  constexpr size_t kBestOf = 4;
  constexpr size_t kN = 2;
  auto request = generate_request_with_best_of({1, 2, 3, 4, 5, 6, 7, 8},
                                               /*max_tokens=*/4,
                                               /*max_context_len=*/30000,
                                               kN,
                                               kBestOf);

  Sequence* seq0 = request->sequences()[0].get();
  ASSERT_TRUE(block_manager_pool->try_allocate(seq0));
  ASSERT_EQ(seq0->kv_state().kv_cache_tokens_num(), seq0->num_prompt_tokens());
  Token first(42);
  seq0->append_token(first);

  scheduler->add_request(request);

  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(request->sequences().size(), kBestOf);
  EXPECT_EQ(batch[0].size(), kBestOf);

  for (size_t i = 1; i < kBestOf; ++i) {
    EXPECT_GT(
        request->sequences()[i]->kv_state().shared_blocks_num(BlockType::KV),
        0u)
        << "expanded seq " << i
        << " should reuse seq[0] prompt blocks via prefix cache";
  }

  scheduler.reset();
  (void)engine.release();
}

TEST(ContinuousSchedulerTest, PDDecodeBestOfOneSkipsExpansionAndShares) {
  // Sanity check: best_of==n==1 should not trigger any expansion, and the
  // request should still flow through the PD-decode short-circuit.
  auto request = generate_request_with_best_of({1, 2, 3, 4, 5, 6, 7, 8},
                                               /*max_tokens=*/4,
                                               /*max_context_len=*/30000,
                                               /*n=*/1,
                                               /*best_of=*/1);
  Sequence* seq0 = request->sequences()[0].get();

  ContinuousScheduler::Options opt =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  // Prefix cache is not under test here; disabling it avoids teardown putting
  // blocks into the prefix-cache table instead of the free list.
  auto engine =
      std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/false);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  ASSERT_TRUE(block_manager_pool->try_allocate(seq0));
  ASSERT_EQ(seq0->kv_state().kv_cache_tokens_num(), seq0->num_prompt_tokens());
  Token first(42);
  seq0->append_token(first);

  scheduler->add_request(request);

  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(request->sequences().size(), 1u);
  EXPECT_EQ(batch[0].size(), 1u);

  // prepare_batch may allocate extra decode blocks; release them before engine
  // teardown (BlockManagerImpl checks all blocks are on the free list).
  seq0->reset();
  (void)engine.release();
}

TEST(ContinuousSchedulerTest, RejectedStreamCancelsAtSchedulingBoundary) {
  ContinuousScheduler::Options opt =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  opt.enable_schedule_overlap() = false;
  auto engine = std::make_unique<FakeEngine>(32, 4);
  auto scheduler = std::make_unique<TestContinuousScheduler>(engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();
  const size_t initial_free_blocks =
      util::max(block_manager_pool->num_free_blocks());

  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 30000);
  request->state().stream = true;
  request->state().output_func = [](const RequestOutput&) { return false; };
  make_request_decode_ready(request);
  scheduler->add_request(request);

  std::vector<Batch> batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch[0].size(), 1u);
  EXPECT_LT(util::max(block_manager_pool->num_free_blocks()),
            initial_free_blocks);
  const size_t free_blocks_before_cancel =
      util::max(block_manager_pool->num_free_blocks());

  scheduler->reject_stream(request);

  EXPECT_FALSE(request->cancelled());

  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(request->cancelled());
  EXPECT_TRUE(scheduler->running_requests().empty());
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before_cancel);
  batch.clear();
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            initial_free_blocks);

  scheduler->reject_stream(request);
  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(request->cancelled());
  EXPECT_TRUE(scheduler->running_requests().empty());
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            initial_free_blocks);
}

class StepTraceLogTest : public ::testing::TestWithParam<bool> {};

TEST_P(StepTraceLogTest, CompletesAllMembersWithoutTraceOptIn) {
  const bool detailed = GetParam();
  const int32_t prior_verbosity =
      google::SetVLOGLevel("continuous_scheduler", detailed ? 3 : 0);
  ScopeGuard restore_verbosity([prior_verbosity] {
    google::SetVLOGLevel("continuous_scheduler", prior_verbosity);
  });
  const std::filesystem::path trace_path =
      std::filesystem::temp_directory_path() /
      ("xllm_step_completion_" + std::to_string(getpid()) + ".log");
  std::error_code error;
  std::filesystem::remove(trace_path, error);
  auto& logger = VerboseTraceLogger::get_instance();
  ScopeGuard cleanup([&] {
    logger.shutdown();
    std::filesystem::remove(trace_path, error);
  });
  logger.initialize(/*enabled=*/true,
                    trace_path.string(),
                    /*max_size_mb=*/1,
                    /*max_files=*/1,
                    /*batch_limit=*/1);
  ASSERT_TRUE(logger.enabled());

  FakeEngine engine(/*num_blocks=*/32, /*block_size=*/4);
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(false);
  ContinuousScheduler scheduler(&engine, options);

  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.mutable_correlation()->set_request_uid("first-uid");
  context.mutable_correlation()->set_attempt_seq(7);
  auto first = generate_request_with_prompt_tokens(
      {1, 2},
      /*max_tokens=*/4,
      /*max_context_len=*/32,
      "",
      "trace-first",
      RequestObservationCollector::resolve(
          context, nullptr, /*trust_wire_context=*/true));
  auto second = generate_request_with_prompt_tokens(
      {3, 4}, /*max_tokens=*/4, /*max_context_len=*/32, "", "trace-second");
  ASSERT_FALSE(second->observation_context().has_value());
  ASSERT_TRUE(scheduler.add_request(first));
  ASSERT_TRUE(scheduler.add_request(second));
  scheduler.step(absl::ZeroDuration());
  logger.shutdown();

  std::ifstream trace(trace_path);
  ASSERT_TRUE(trace.is_open());
  const std::string trace_text(std::istreambuf_iterator<char>(trace), {});
  const std::string batch_event = "event=batch_step_completed ";
  const size_t batch_line = trace_text.find(batch_event);
  ASSERT_NE(batch_line, std::string::npos);
  EXPECT_EQ(trace_text.find(batch_event, batch_line + batch_event.size()),
            std::string::npos);
  EXPECT_NE(trace_text.find("event=batch_step_dispatched "), std::string::npos);
  EXPECT_NE(trace_text.find("event=batch_formed "), std::string::npos);
  EXPECT_NE(trace_text.find("round_token_budget="), std::string::npos);
  EXPECT_NE(trace_text.find("candidate_lacked_blocks="), std::string::npos);
  EXPECT_NE(trace_text.find("member[0]={request="), std::string::npos);
  EXPECT_NE(trace_text.find("member[1]={request="), std::string::npos);
  EXPECT_NE(trace_text.find("dispatch_ns="), std::string::npos);
  EXPECT_NE(trace_text.find("reclaim_ns="), std::string::npos);
  EXPECT_EQ(trace_text.find("batch_id=0 "), std::string::npos);
  EXPECT_NE(trace_text.find("requests=2 sequences=2 scheduled_tokens=4"),
            std::string::npos);
  EXPECT_EQ(trace_text.find("event=request_step_dispatch"), std::string::npos);
  EXPECT_EQ(trace_text.find("got_real_result="), std::string::npos);
  EXPECT_EQ(trace_text.find("missed_sequences="), std::string::npos);
  EXPECT_EQ(trace_text.find("batch_sequence_index=") != std::string::npos,
            detailed);

  const size_t key_start = batch_line + batch_event.size();
  const size_t key_end = trace_text.find(" stage=", key_start);
  ASSERT_NE(key_end, std::string::npos);
  const std::string batch_key =
      trace_text.substr(key_start, key_end - key_start);
  EXPECT_TRUE(batch_key.starts_with("producer_id="));
  const std::string reclaim = "event=sequence_step_completed " + batch_key;
  const size_t first_reclaim = trace_text.find(reclaim);
  ASSERT_NE(first_reclaim, std::string::npos);
  const size_t second_reclaim =
      trace_text.find(reclaim, first_reclaim + reclaim.size());
  ASSERT_NE(second_reclaim, std::string::npos);
  EXPECT_EQ(trace_text.find(reclaim, second_reclaim + reclaim.size()),
            std::string::npos);
  EXPECT_NE(trace_text.find(" request_uid=first-uid"), std::string::npos);
  EXPECT_NE(trace_text.find(" attempt_seq=7 sequence_slot=0"),
            std::string::npos);
  EXPECT_NE(trace_text.find(" request_id=trace-second sequence_slot=0"),
            std::string::npos);
  EXPECT_EQ(trace_text.find(" request_id=trace-first") != std::string::npos,
            detailed);
}

TEST_P(StepTraceLogTest, ZeroBatchBudgetStillTracesSelectedRequest) {
  const bool overlap = GetParam();
  const auto trace_path =
      std::filesystem::temp_directory_path() /
      ("xllm_request_only_" + std::to_string(getpid()) + ".log");
  std::error_code error;
  std::filesystem::remove(trace_path, error);
  auto& logger = VerboseTraceLogger::get_instance();
  ScopeGuard cleanup([&] {
    logger.shutdown();
    std::filesystem::remove(trace_path, error);
  });
  logger.initialize(true, trace_path.string(), 1, 1);
  ASSERT_TRUE(logger.enabled());
  OverlapDrainEngine engine;
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(overlap);
  ContinuousScheduler scheduler(&engine, options);
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.mutable_correlation()->set_request_uid("traced-uid");
  auto traced = generate_request_with_prompt_tokens(
      {1, 2},
      4,
      32,
      "",
      "traced",
      RequestObservationCollector::resolve(
          context, nullptr, /*trust_wire_context=*/true));
  ASSERT_TRUE(scheduler.add_request(traced));
  auto ordinary =
      generate_request_with_prompt_tokens({3, 4}, 4, 32, "", "ordinary");
  ASSERT_TRUE(scheduler.add_request(ordinary));
  scheduler.step(absl::ZeroDuration());
  if (overlap) {
    scheduler.step(absl::ZeroDuration());
  }
  logger.shutdown();
  std::ifstream trace(trace_path);
  const std::string lines(std::istreambuf_iterator<char>(trace), {});
  EXPECT_EQ(lines.find("event=batch_formed "), std::string::npos);
  EXPECT_EQ(lines.find("event=batch_step_"), std::string::npos);
  EXPECT_NE(lines.find("event=request_step_dispatch "), std::string::npos);
  EXPECT_NE(lines.find("event=sequence_step_completed "), std::string::npos);
  EXPECT_NE(lines.find(" request_uid=traced-uid"), std::string::npos);
  EXPECT_EQ(lines.find(" request_id=ordinary sequence_slot="),
            std::string::npos);
  EXPECT_FALSE(
      traced->sequences().front()->snapshot_step_history().steps.empty());
}

INSTANTIATE_TEST_SUITE_P(CompactAndDetailed,
                         StepTraceLogTest,
                         ::testing::Bool());

TEST(ContinuousSchedulerRerankTest, AttributesBatchWorkToEachDocumentAndQuery) {
  class SingleStepEngine final : public FakeEngine {
   public:
    using FakeEngine::FakeEngine;
    ForwardOutput step(std::vector<Batch>& batches) override {
      for (auto& batch : batches) {
        for (Sequence* sequence : batch.get_sequences()) {
          sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
          sequence->append_token(Token(65));
        }
        batch.record_core_output();
      }
      return {};
    }
  } engine(/*num_blocks=*/32, /*block_size=*/4);
  auto options = create_scheduler_options(32, 3, 0, 32, 1);
  options.enable_schedule_overlap(false);
  ContinuousScheduler scheduler(&engine, options);

  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.mutable_correlation()->set_request_uid("rerank-uid");
  context.mutable_correlation()->set_attempt_seq(4);
  RequestParams parent;
  parent.request_id = "rerank";
  parent.observation = RequestObservationCollector::resolve(context, nullptr);
  const std::vector<std::vector<int32_t>> prompts = {{1, 2}, {3, 4, 5}, {6}};
  const auto members = make_rerank_member_params(parent, prompts.size());
  ASSERT_EQ(members.size(), prompts.size());
  for (size_t i = 0; i < members.size(); ++i) {
    const auto& member = members[i];
    EXPECT_EQ(member.request_id, parent.request_id + "-" + std::to_string(i));
    ASSERT_NE(member.observation, nullptr);
    EXPECT_EQ(member.observation->context().SerializeAsString(),
              parent.observation->context().SerializeAsString());
    auto request = generate_request_with_prompt_tokens(
        prompts[i], 1, 32, "", member.request_id, member.observation);
    request->state().output_func = [](const RequestOutput&) { return true; };
    ASSERT_TRUE(scheduler.add_request(request));
    // Both documents share the first batch. The query runs in the next batch.
    if (i > 0) {
      scheduler.step(absl::ZeroDuration());
    }
  }
  for (size_t i = 0; i < members.size(); ++i) {
    const auto batch = members[i].observation->snapshot_batch_summary();
    EXPECT_EQ(batch.steps(), 1u);
    EXPECT_EQ(batch.completions(), 1u);
    EXPECT_EQ(batch.scheduled_tokens(), prompts[i].size());
    EXPECT_EQ(batch.max_sequences(), i < 2 ? 2u : 1u);
  }
  EXPECT_EQ(parent.observation->snapshot_batch_summary().steps(), 0u);
}

TEST(ContinuousSchedulerTest, TraceReturnIsIsolatedInMixedBatch) {
  class MixedBatchEngine final : public FakeEngine {
   public:
    MixedBatchEngine() : FakeEngine(/*num_blocks=*/32, /*block_size=*/4) {}

    ForwardOutput step(std::vector<Batch>& batches) override {
      EXPECT_EQ(batches.front().size(), 3u);
      batch_id_ = batches.front().batch_id();
      return {};
    }

    uint64_t batch_id() const { return batch_id_; }

   private:
    uint64_t batch_id_ = 0;
  } engine;
  EXPECT_FALSE(VerboseTraceLogger::get_instance().enabled());
  auto options = create_scheduler_options(16, 4, 0, 4, 1);
  options.enable_schedule_overlap(false);
  ContinuousScheduler scheduler(&engine, options);

  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.set_return_trace(true);
  context.mutable_correlation()->set_request_uid("returned-uid");
  auto returned = generate_request_with_prompt_tokens(
      {1, 2},
      4,
      32,
      "",
      "returned",
      RequestObservationCollector::resolve(
          context, nullptr, /*trust_wire_context=*/true));

  context.set_return_trace(false);
  context.mutable_correlation()->set_request_uid("collected-uid");
  auto collected = generate_request_with_prompt_tokens(
      {3, 4},
      4,
      32,
      "",
      "collected",
      RequestObservationCollector::resolve(
          context, nullptr, /*trust_wire_context=*/true));
  auto normal =
      generate_request_with_prompt_tokens({5, 6}, 4, 32, "", "normal");
  ASSERT_TRUE(scheduler.add_request(returned));
  ASSERT_TRUE(scheduler.add_request(collected));
  ASSERT_TRUE(scheduler.add_request(normal));
  scheduler.step(absl::ZeroDuration());

  ASSERT_NE(engine.batch_id(), UNINITIALIZED_BATCH_ID);
  const auto trace = returned->snapshot_engine_trace();
  ASSERT_TRUE(trace.has_value());
  EXPECT_EQ(trace->request_uid(), "returned-uid");
  EXPECT_EQ(trace->mode(), "mix");
  EXPECT_FALSE(trace->has_decode());
  ASSERT_EQ(trace->mix().sequences_size(), 1);
  EXPECT_EQ(trace->mix().sequences(0).sequence_id(), "returned#0");
  ASSERT_EQ(trace->mix().sequences(0).steps_size(), 1);
  EXPECT_EQ(trace->mix().sequences(0).step_format(), "compact_v1");
  const auto& step = trace->mix().sequences(0).steps(0);
  EXPECT_EQ(step.batch_id(), engine.batch_id());
  EXPECT_EQ(step.tokens(), 2);
  // The footprint includes the other traced request and the ordinary
  // request, while the step's own tokens count just this sequence.
  EXPECT_EQ(step.total_tokens(), 6);
  EXPECT_EQ(step.sequence_count(), 3);
  EXPECT_FALSE(step.has_request_count());
  EXPECT_EQ(step.stage(), "prefill");
  EXPECT_EQ(step.prefill_sequences(), 3);
  EXPECT_EQ(step.decode_sequences(), 0);
  EXPECT_EQ(step.prefill_tokens(), 6);
  EXPECT_TRUE(step.has_decode_tokens());
  EXPECT_EQ(step.decode_tokens(), 0);
  EXPECT_TRUE(step.has_dispatch_offset_ms());
  EXPECT_EQ(step.dispatch_offset_ms(), 0.0);
  EXPECT_TRUE(step.has_elapsed_ms());
  EXPECT_GE(step.elapsed_ms(), 0.0);
  EXPECT_EQ(trace->mix().sequences(0).step_defaults().result(),
            proto::EngineSequenceTraceStep::PROCESSED);
  EXPECT_EQ(step.result(), proto::EngineSequenceTraceStep::RESULT_UNSPECIFIED);
  ASSERT_TRUE(trace->mix().has_batch_summary());
  const auto& summary = trace->mix().batch_summary();
  EXPECT_EQ(summary.steps(), 1u);
  EXPECT_EQ(summary.completions(), 1u);
  EXPECT_EQ(summary.scheduled_tokens(), 2u);
  EXPECT_EQ(summary.max_sequences(), 3u);
  EXPECT_EQ(summary.reclaimed_results(), 1u);
  const auto history = collected->sequences().front()->snapshot_step_history();
  ASSERT_EQ(history.steps.size(), 1u);
  ASSERT_TRUE(history.steps.front().batch_footprint.has_value());
  EXPECT_EQ(history.steps.front().batch_footprint->request_count, 3);
  EXPECT_FALSE(collected->snapshot_engine_trace().has_value());
  EXPECT_TRUE(
      normal->sequences().front()->snapshot_step_history().steps.empty());
  EXPECT_FALSE(normal->snapshot_engine_trace().has_value());

  // A remote history may reuse the local batch number, but it must match
  // this request and remain in its own Prefill namespace.
  auto upstream = *trace;
  upstream.set_mode("pd-disagg");
  upstream.mutable_prefill()->Swap(upstream.mutable_mix());
  upstream.clear_mix();
  upstream.mutable_prefill()->set_producer_id("prefill:remote");
  upstream.mutable_prefill()->mutable_sequences(0)->mutable_steps(0)->set_tokens(5);
  upstream.mutable_prefill()->mutable_batch_summary()->set_scheduled_tokens(5);
  auto wrong_request = upstream;
  wrong_request.set_request_uid("normal-uid");
  returned->import_prefill_engine_trace(&wrong_request);
  EXPECT_FALSE(returned->snapshot_engine_trace()->has_prefill());
  auto wrong_attempt = upstream;
  wrong_attempt.set_attempt_seq(2);
  returned->import_prefill_engine_trace(&wrong_attempt);
  EXPECT_FALSE(returned->snapshot_engine_trace()->has_prefill());
  collected->import_prefill_engine_trace(&upstream);
  EXPECT_FALSE(collected->snapshot_engine_trace().has_value());

  returned->import_prefill_engine_trace(&upstream);
  const auto combined = returned->snapshot_engine_trace(InstanceRole::DECODE);
  ASSERT_TRUE(combined.has_value());
  ASSERT_TRUE(combined->has_prefill());
  EXPECT_EQ(combined->prefill().producer_id(), "prefill:remote");
  EXPECT_EQ(combined->prefill().sequences(0).steps(0).tokens(), 5);
  EXPECT_EQ(combined->decode().sequences(0).steps(0).tokens(), 2);
  EXPECT_EQ(combined->prefill().batch_summary().scheduled_tokens(), 5u);
  EXPECT_EQ(combined->decode().batch_summary().scheduled_tokens(), 2u);
}

TEST(ContinuousSchedulerTest, EmptyOutputDoesNotPublishLegacyOrServerTtft) {
  class OutputEngine final : public FakeEngine {
   public:
    OutputEngine() : FakeEngine(/*num_blocks=*/32, /*block_size=*/4) {}

    void enable_output() { emit_output_ = true; }

    ForwardOutput step(std::vector<Batch>& batches) override {
      if (!emit_output_) {
        return {};
      }
      for (Batch& batch : batches) {
        for (Sequence* sequence : batch.get_sequences()) {
          sequence->kv_state().set_kv_cache_tokens_num(sequence->num_tokens());
          sequence->append_token(Token(65));
        }
        batch.record_core_output();
      }
      return {};
    }

   private:
    bool emit_output_ = false;
  };

  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  options.enable_schedule_overlap(false);
  OutputEngine engine;
  ContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2}, 4, 32);
  request->state().output_func = [](const RequestOutput&) { return true; };
  request->state().timing->record_arrival(RequestTiming::Clock::now() -
                                          std::chrono::seconds(3));
  ASSERT_TRUE(scheduler.add_request(request));
  const int64_t count =
      HISTOGRAM_server_time_to_first_token_latency_milliseconds.count();
  const int64_t legacy_count =
      HISTOGRAM_time_to_first_token_latency_milliseconds.count();
  scheduler.step(absl::ZeroDuration());
  scheduler.step(absl::ZeroDuration());
  EXPECT_FALSE(request->state().timing->snapshot().server_ttft.valid);
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            count);
  EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
            legacy_count);

  engine.enable_output();
  scheduler.step(absl::ZeroDuration());
  const auto sample = request->state().timing->snapshot().server_ttft;
  ASSERT_TRUE(sample.valid);
  EXPECT_GE(*sample.milliseconds, 3000.0);
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            count + 1);
  EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
            legacy_count + 1);
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(HISTOGRAM_server_time_to_first_token_latency_milliseconds.count(),
            count + 1);
  EXPECT_EQ(HISTOGRAM_time_to_first_token_latency_milliseconds.count(),
            legacy_count + 1);
}

TEST(ContinuousSchedulerTest, FailedStreamReturnsStatusExactlyOnce) {
  class FailingEngine final : public FakeEngine {
   public:
    FailingEngine() : FakeEngine(/*num_blocks=*/32, /*block_size=*/4) {}

    ForwardOutput step(std::vector<Batch>& batches) override {
      for (Batch& batch : batches) {
        for (Sequence* sequence : batch.get_sequences()) {
          sequence->fail(
              Status(StatusCode::UNKNOWN, "json_object row mismatch"));
        }
      }
      return {};
    }
  };

  ContinuousScheduler::Options options =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  options.enable_schedule_overlap(false);
  FailingEngine engine;
  TestContinuousScheduler scheduler(&engine, options);
  auto request = generate_request_with_prompt_tokens({1, 2, 3, 4}, 4, 30000);
  request->state().stream = true;
  make_request_decode_ready(request);
  int32_t callback_count = 0;
  std::optional<Status> callback_status;
  request->state().output_func = [&](const RequestOutput& output) {
    ++callback_count;
    callback_status = output.status;
    return true;
  };
  ASSERT_TRUE(scheduler.add_request(request));
  scheduler.step(absl::ZeroDuration());
  EXPECT_EQ(callback_count, 0);
  scheduler.step(absl::ZeroDuration());
  scheduler.wait_for_responses();
  EXPECT_EQ(callback_count, 1);
  ASSERT_TRUE(callback_status.has_value());
  EXPECT_EQ(callback_status->code(), StatusCode::UNKNOWN);
  EXPECT_EQ(callback_status->message(), "json_object row mismatch");
  scheduler.step(absl::ZeroDuration());
  scheduler.wait_for_responses();
  EXPECT_EQ(callback_count, 1);
}

TEST(ContinuousSchedulerTest, BatchRejectedStreamsCancelAtSchedulingBoundary) {
  ContinuousScheduler::Options opt =
      create_scheduler_options(1024, 16, 0, 1024, 1);
  opt.enable_schedule_overlap() = false;
  auto engine = std::make_unique<FakeEngine>(32, 4);
  auto scheduler = std::make_unique<TestContinuousScheduler>(engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();
  const size_t initial_free_blocks =
      util::max(block_manager_pool->num_free_blocks());

  std::vector<std::shared_ptr<Request>> requests =
      generate_request({4, 4},
                       {4, 4},
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       30000);
  for (std::shared_ptr<Request>& request : requests) {
    request->state().stream = true;
    request->state().output_func = [](const RequestOutput&) { return true; };
    make_request_decode_ready(request);
    scheduler->add_request(request);
  }
  requests[0]->state().outputs_func = [](const std::vector<RequestOutput>&) {
    return std::vector<bool>{false, true};
  };

  std::vector<Batch> batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1u);
  ASSERT_EQ(batch[0].size(), 2u);
  const size_t free_blocks_before_cancel =
      util::max(block_manager_pool->num_free_blocks());

  scheduler->reject_streams(requests);
  scheduler->reject_streams(requests);

  EXPECT_FALSE(requests[0]->cancelled());
  EXPECT_FALSE(requests[1]->cancelled());

  scheduler->step(absl::ZeroDuration());

  EXPECT_TRUE(requests[0]->cancelled());
  EXPECT_FALSE(requests[1]->cancelled());
  ASSERT_EQ(scheduler->running_requests().size(), 1u);
  EXPECT_EQ(scheduler->running_requests()[0], requests[1]);
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before_cancel);
  batch.clear();
  EXPECT_GT(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before_cancel);

  requests[1]->state().outputs_func = [](const std::vector<RequestOutput>&) {
    return std::vector<bool>{false};
  };
  scheduler->reject_streams({requests[1]});
  EXPECT_FALSE(requests[1]->cancelled());
  scheduler->step(absl::ZeroDuration());
  EXPECT_TRUE(requests[1]->cancelled());
  EXPECT_TRUE(scheduler->running_requests().empty());
  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            initial_free_blocks);
}
// ============== Async RL training: Pause/Resume tests ==============

// TEST: pause()/resume() state transitions are correct and idempotent.
TEST(ContinuousSchedulerTest, PauseResumeStateTransition) {
  int block_num = 9;
  int block_size = 32;
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000, 256, 0, 1024, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  EXPECT_FALSE(scheduler->is_paused());
  scheduler->pause();
  EXPECT_TRUE(scheduler->is_paused());
  scheduler->pause();  // idempotent
  EXPECT_TRUE(scheduler->is_paused());
  scheduler->resume();
  EXPECT_FALSE(scheduler->is_paused());
  scheduler->resume();  // idempotent
  EXPECT_FALSE(scheduler->is_paused());

  (void)engine.release();
}

// TEST: pause preempts all running requests, frees KV cache, moves them back
// to the waiting queue (vLLM-compatible semantics for RL).
TEST(ContinuousSchedulerTest, PausePreemptsRunningAndFreesKVCache) {
  int block_num = 33;
  int block_size = 32;
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000, 256, 0, 1024, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  auto requests = generate_request({127, 127},
                                   {10, 10},
                                   std::vector<bool>{false, false},
                                   std::vector<int32_t>{2, 2},
                                   std::nullopt,
                                   std::nullopt,
                                   30000);
  std::vector<std::shared_ptr<Request>> running_requests = requests;
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(batch[0].size(), 2);
  update_requests(running_requests);

  EXPECT_EQ(scheduler->running_requests().size(), 2);
  const size_t free_blocks_before =
      util::max(block_manager_pool->num_free_blocks());

  scheduler->pause();
  scheduler->step(absl::ZeroDuration());
  EXPECT_TRUE(scheduler->wait_until_paused(/*timeout_ms=*/0));

  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before);
  EXPECT_EQ(scheduler->running_requests().size(), 0);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 2);
  batch.clear();
  EXPECT_GT(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before);

  (void)engine.release();
}

// TEST: after resume, preempted requests in the waiting queue get re-scheduled.
TEST(ContinuousSchedulerTest, ResumeReschedulesPreemptedRequests) {
  int block_num = 33;
  int block_size = 32;
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000, 256, 0, 1024, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  auto requests = generate_request({127, 127},
                                   {10, 10},
                                   std::vector<bool>{false, false},
                                   std::vector<int32_t>{2, 2},
                                   std::nullopt,
                                   std::nullopt,
                                   30000);
  std::vector<std::shared_ptr<Request>> running_requests = requests;
  for (auto req : requests) {
    scheduler->add_request(req);
  }
  (void)scheduler->prepare();
  update_requests(running_requests);
  EXPECT_EQ(scheduler->running_requests().size(), 2);

  scheduler->pause();
  scheduler->step(absl::ZeroDuration());
  EXPECT_TRUE(scheduler->wait_until_paused(/*timeout_ms=*/0));
  EXPECT_EQ(scheduler->running_requests().size(), 0);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 2);

  scheduler->resume();
  EXPECT_FALSE(scheduler->is_paused());

  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(batch[0].size(), 2);
  EXPECT_EQ(scheduler->running_requests().size(), 2);
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0);

  (void)engine.release();
}

// TEST: ABORT mode cancels running requests, frees KV cache, and does NOT
// push them back to the waiting queue (clients must retry).
TEST(ContinuousSchedulerTest, PauseAbortCancelsRunningRequests) {
  int block_num = 33;
  int block_size = 32;
  ContinuousScheduler::Options opt =
      create_scheduler_options(10000, 256, 0, 1024, 1);
  auto engine = std::make_unique<FakeEngine>(block_num, block_size);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  auto requests = generate_request({127, 127},
                                   {10, 10},
                                   std::vector<bool>{false, false},
                                   std::vector<int32_t>{2, 2},
                                   std::nullopt,
                                   std::nullopt,
                                   30000);
  std::vector<std::shared_ptr<Request>> running_requests = requests;
  for (auto req : requests) {
    // process_failed_request invokes the requests output callback; give it a
    // no-op so ABORT can notify completion without a real client.
    req->state().output_func = [](const RequestOutput&) { return true; };
    scheduler->add_request(req);
  }
  auto batch = scheduler->prepare();
  EXPECT_EQ(batch.size(), 1);
  EXPECT_EQ(batch[0].size(), 2);
  update_requests(running_requests);

  EXPECT_EQ(scheduler->running_requests().size(), 2);
  const size_t free_blocks_before =
      util::max(block_manager_pool->num_free_blocks());

  scheduler->pause(ContinuousScheduler::PauseMode::ABORT);
  scheduler->step(absl::ZeroDuration());
  EXPECT_TRUE(scheduler->wait_until_paused(/*timeout_ms=*/0));

  EXPECT_EQ(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before);
  EXPECT_EQ(scheduler->running_requests().size(), 0);   // running cleared
  EXPECT_EQ(scheduler->get_waiting_requests_num(), 0);  // NOT requeued
  batch.clear();
  EXPECT_GT(util::max(block_manager_pool->num_free_blocks()),
            free_blocks_before);

  (void)engine.release();
}

// With in-batch prefix cache enabled, a request admitted earlier in the same
// scheduling step publishes its full prompt blocks, so a later request with the
// same prefix reuses them (shared_kv_blocks_num > 0). When disabled, the later
// request shares nothing within the same batch.
TEST(ContinuousSchedulerTest,
     InBatchCachePrefillBlocksIncreaseSharedBlocksForLaterRequests) {
  const auto run_with_in_batch_prefix_cache =
      [](bool enable_in_batch_prefix_cache) -> size_t {
    KVCacheConfig& kv_config = KVCacheConfig::get_instance();
    const bool saved_prefix_cache = kv_config.enable_prefix_cache();
    const bool saved_in_batch = kv_config.enable_in_batch_prefix_cache();
    kv_config.enable_prefix_cache(true);
    kv_config.enable_in_batch_prefix_cache(enable_in_batch_prefix_cache);

    ContinuousScheduler::Options opt =
        create_scheduler_options(1024, 16, 0, 1024, 1);
    auto engine =
        std::make_unique<FakeEngine>(32, 4, /*enable_prefix_cache=*/true);
    auto scheduler =
        std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
            engine.get(), opt);

    auto first_request =
        generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
    auto second_request =
        generate_request_with_prompt_tokens({1, 2, 3, 4, 5, 6, 7, 8}, 1, 30000);
    scheduler->add_request(first_request);
    scheduler->add_request(second_request);

    auto batch = scheduler->prepare();
    EXPECT_EQ(batch.size(), 1);
    EXPECT_EQ(batch[0].size(), 2);
    EXPECT_EQ(first_request->sequences()[0]->kv_state().shared_blocks_num(
                  BlockType::KV),
              0u);
    const size_t second_shared =
        second_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);

    scheduler.reset();
    // Leak the engine: cached blocks live in the prefix-cache table at
    // teardown.
    (void)engine.release();

    kv_config.enable_prefix_cache(saved_prefix_cache);
    kv_config.enable_in_batch_prefix_cache(saved_in_batch);
    return second_shared;
  };

  const size_t shared_when_enabled = run_with_in_batch_prefix_cache(true);
  const size_t shared_when_disabled = run_with_in_batch_prefix_cache(false);

  EXPECT_GT(shared_when_enabled, shared_when_disabled);
  EXPECT_GT(shared_when_enabled, 0u);
  EXPECT_EQ(shared_when_disabled, 0u);
}

// End-to-end check through the real scheduler path (add_request ->
// prepare_batch): two requests that share only the first 2 of 3 prompt blocks
// are admitted in the same step. With in-batch prefix cache on, the first
// request publishes its full blocks, so the second request reuses EXACTLY the 2
// shared blocks (the 3rd differs and must be a miss). The prefix-cache table
// also grows by the published blocks. With it off, nothing is shared in-batch.
TEST(ContinuousSchedulerTest, InBatchCacheReusesPartialPrefixWithinSameBatch) {
  // block_size = 4. 12 tokens => 3 full blocks per prompt.
  const std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  // Shares blocks [0,1] (tokens 0..7) with prompt_a, differs in block 2.
  const std::vector<int32_t> prompt_b = {
      1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102};

  struct Result {
    size_t first_shared = 0;
    size_t second_shared = 0;
    size_t batch_count = 0;
    size_t batch0_size = 0;
    size_t prefix_cache_blocks = 0;
  };

  const auto run = [&](bool enable_in_batch_prefix_cache) -> Result {
    KVCacheConfig& kv_config = KVCacheConfig::get_instance();
    const bool saved_prefix_cache = kv_config.enable_prefix_cache();
    const bool saved_in_batch = kv_config.enable_in_batch_prefix_cache();
    kv_config.enable_prefix_cache(true);
    kv_config.enable_in_batch_prefix_cache(enable_in_batch_prefix_cache);

    ContinuousScheduler::Options opt =
        create_scheduler_options(1024, 16, 0, 1024, 1);
    auto engine =
        std::make_unique<FakeEngine>(64, 4, /*enable_prefix_cache=*/true);
    auto scheduler =
        std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
            engine.get(), opt);

    auto first_request =
        generate_request_with_prompt_tokens(prompt_a, 1, 30000);
    auto second_request =
        generate_request_with_prompt_tokens(prompt_b, 1, 30000);
    scheduler->add_request(first_request);
    scheduler->add_request(second_request);

    auto batch = scheduler->prepare();

    Result r;
    r.batch_count = batch.size();
    r.batch0_size = batch.empty() ? 0 : batch[0].size();
    r.first_shared =
        first_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);
    r.second_shared =
        second_request->sequences()[0]->kv_state().shared_blocks_num(
            BlockType::KV);
    r.prefix_cache_blocks =
        engine->block_manager_pool()->num_blocks_in_prefix_cache()[0];

    scheduler.reset();
    // Leak the engine: published blocks live in the prefix-cache table at
    // teardown, which would otherwise trip the free-list check in dtor.
    (void)engine.release();

    kv_config.enable_prefix_cache(saved_prefix_cache);
    kv_config.enable_in_batch_prefix_cache(saved_in_batch);
    return r;
  };

  const Result enabled = run(true);
  const Result disabled = run(false);

  // Both requests must land in the same batch for in-batch reuse to apply.
  EXPECT_EQ(enabled.batch_count, 1u);
  EXPECT_EQ(enabled.batch0_size, 2u);

  // The first request can never share within the same step (nothing published
  // yet when it is admitted).
  EXPECT_EQ(enabled.first_shared, 0u);

  // The second request reuses exactly the 2 identical leading blocks.
  EXPECT_EQ(enabled.second_shared, 2u);

  // Prefix cache holds first request's 3 blocks plus the second request's one
  // distinct trailing block => 4 unique blocks.
  EXPECT_EQ(enabled.prefix_cache_blocks, 4u);

  // With the feature disabled, no in-batch sharing happens.
  EXPECT_EQ(disabled.first_shared, 0u);
  EXPECT_EQ(disabled.second_shared, 0u);
  EXPECT_GT(enabled.second_shared, disabled.second_shared);
}

// A newly scheduled prefill sequence that shares a long cached prefix must end
// up with enough kv capacity to cover its matched prefix plus the tokens it is
// asked to compute this step, even when the per-step token budget is clamped to
// fewer tokens than the prefix length. This is the invariant enforced by
// batch_input_builder.cpp (current_max_tokens_capacity >= kv + q_seq_len).
TEST(ContinuousSchedulerTest,
     PrefixHitUnderClampedBudgetKeepsCapacitySufficient) {
  constexpr int32_t kBlockSize = 8;
  constexpr int32_t kNumBlocks = 128;
  // 12 full blocks worth of shared prefix (96 tokens).
  constexpr int32_t kPrefixLen = 96;
  // Full prompt shares the whole prefix and appends a small unique tail.
  constexpr int32_t kPromptLen = 120;
  // Per-step token budget deliberately clamped below the prefix length.
  constexpr int32_t kMaxTokensPerBatch = 40;

  ScopedConfigValue<bool> enable_prefix_cache(
      KVCacheConfig::get_instance().enable_prefix_cache(), true);
  // Keep the prefill memory-usage guard from blocking the single sequence.
  ScopedConfigValue<double> memory_threshold(
      SchedulerConfig::get_instance()
          .prefill_scheduling_memory_usage_threshold(),
      2.0);

  auto engine = std::make_unique<FakeEngine>(
      kNumBlocks, kBlockSize, /*enable_prefix_cache=*/true);
  BlockManagerPool* block_manager_pool = engine->block_manager_pool();

  // PrefillOnly behavior: enable_chunked_prefill=true, num_speculative_tokens>0
  // gives enable_mix_batch=false + enable_chunked_prefill=true.
  ContinuousScheduler::Options opt = create_scheduler_options(
      kMaxTokensPerBatch, 256, /*num_speculative_tokens=*/5, 1024, 1);
  auto scheduler = std::make_unique<scheduler_test::ContinuousSchedulerAdapter>(
      engine.get(), opt);

  std::vector<int32_t> prefix_token_ids;
  prefix_token_ids.reserve(kPrefixLen);
  for (int32_t i = 0; i < kPrefixLen; ++i) {
    prefix_token_ids.emplace_back(i + 1);
  }
  // Seed the prefix cache.
  auto cached_request = generate_request_with_prompt_tokens(
      prefix_token_ids, /*max_tokens=*/1, /*max_context_len=*/30000);
  Sequence* cached_sequence = cached_request->sequences()[0].get();
  ASSERT_TRUE(block_manager_pool->allocate(cached_sequence,
                                           cached_sequence->num_tokens()));
  cached_sequence->kv_state().set_kv_cache_tokens_num(
      cached_sequence->num_tokens());
  block_manager_pool->deallocate(cached_sequence);

  std::vector<int32_t> prompt_token_ids = prefix_token_ids;
  prompt_token_ids.reserve(kPromptLen);
  for (int32_t i = kPrefixLen; i < kPromptLen; ++i) {
    prompt_token_ids.emplace_back(i + 1);
  }
  auto request = generate_request_with_prompt_tokens(
      prompt_token_ids, /*max_tokens=*/10, /*max_context_len=*/30000);
  scheduler->add_request(request);

  auto batch = scheduler->prepare();
  ASSERT_EQ(batch.size(), 1);
  ASSERT_EQ(batch[0].size(), 1);

  auto running_requests = scheduler->running_requests();
  auto budgets = scheduler->sequence_budgets();
  ASSERT_EQ(running_requests.size(), 1);
  ASSERT_EQ(budgets.size(), 1);

  Sequence* sequence = running_requests[0]->sequences()[0].get();
  const size_t kv_cache_tokens = sequence->kv_state().kv_cache_tokens_num();
  // Precondition of the regression: the cached prefix was matched and it is
  // longer than the clamped per-step budget.
  ASSERT_EQ(kv_cache_tokens, static_cast<size_t>(kPrefixLen));
  ASSERT_LT(static_cast<size_t>(kMaxTokensPerBatch), kv_cache_tokens);

  const size_t q_seq_len =
      std::min(sequence->num_tokens() - kv_cache_tokens, budgets[0]);
  EXPECT_GE(sequence->kv_state().current_max_tokens_capacity(),
            kv_cache_tokens + q_seq_len);

  // Cached prefix blocks stay resident in the prefix-cache table, so leak the
  // engine to skip the block manager's "all blocks freed" teardown check.
  scheduler.reset();
  (void)engine.release();
}

}  // namespace xllm
