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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine_utils.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/model/mtp_utils.h"
#include "core/framework/request/incremental_decoder.h"
#include "core/framework/request/sequence.h"
#include "core/framework/request/stopping_checker.h"
#include "core/framework/sampling/sampling_params.h"
#include "platform/platform.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/options.h"
#include "scheduler/profile/decode_graph_warmup_plan.h"
#include "scheduler/profile/graph_warmup.h"
#include "scheduler/profile/profile_manager.h"

namespace xllm {
namespace {

constexpr GraphCaptureSizeUnit kCaptureSizeUnit =
    Platform::graph_capture_size_unit();

TEST(StepTimeProfilePlanTest, NeverExceedsConfiguredSequenceCapacity) {
  const std::vector<int32_t> batch_sizes =
      build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/16);
  ASSERT_FALSE(batch_sizes.empty());
  EXPECT_EQ(batch_sizes.back(), 16);
  EXPECT_TRUE(std::all_of(batch_sizes.begin(),
                          batch_sizes.end(),
                          [](int32_t x) { return x >= 1 && x <= 16; }));
}

TEST(StepTimeProfilePlanTest, BatchSizesCoverBoundaries) {
  // Minimal input yields the single smallest bucket.
  EXPECT_EQ(build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/1),
            (std::vector<int32_t>{1}));
  // Even tail buckets are padded up to the configured max.
  EXPECT_EQ(build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/2),
            (std::vector<int32_t>{1, 2}));
  // The legacy upper bound keeps odd buckets only.
  EXPECT_EQ(build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/23),
            (std::vector<int32_t>{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}));
  // Inputs beyond the legacy bound are capped by it.
  EXPECT_EQ(build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/100),
            build_step_time_profile_batch_sizes(/*max_seqs_per_batch=*/23));
}

TEST(StepTimeProfilePlanTest, WarmupDecodeSeqLenFollowsFiaAndContextBounds) {
  // Without FIA the legacy 16-sequence bound applies, capped by the context.
  const bool without_fia = false;
  const bool with_fia = true;
  EXPECT_EQ(warmup_decode_seq_len(without_fia, /*max_context_len=*/8), 8);
  EXPECT_EQ(warmup_decode_seq_len(without_fia, /*max_context_len=*/16), 16);
  EXPECT_EQ(warmup_decode_seq_len(without_fia, /*max_context_len=*/4096), 16);
  // With FIA the bound rises to 2048, still capped by the context length.
  EXPECT_EQ(warmup_decode_seq_len(with_fia, /*max_context_len=*/16), 16);
  EXPECT_EQ(warmup_decode_seq_len(with_fia, /*max_context_len=*/2048), 2048);
  EXPECT_EQ(warmup_decode_seq_len(with_fia, /*max_context_len=*/4096), 2048);
}

Sequence make_sequence(size_t index, const std::vector<int32_t>& tokens) {
  RequestSamplingParam sampling_param;
  sampling_param.beam_width = 0;
  sampling_param.is_embeddings = false;

  StoppingChecker stopping_checker;

  SequenceParams params;
  params.seq_capacity = tokens.size() + 8;
  params.echo = false;
  params.skip_special_tokens = true;
  params.streaming = false;
  params.enable_schedule_overlap = false;
  params.bos_token_id = 0;
  params.request_id = "profile_graph_warmup_test";
  params.sampling_param = &sampling_param;
  params.stopping_checker = &stopping_checker;

  IncrementalDecoder decoder(
      /*prompt=*/"prompt",
      /*num_prompt_tokens=*/tokens.size(),
      /*echo=*/params.echo,
      /*skip_special_tokens=*/params.skip_special_tokens);

  return Sequence(index,
                  tokens,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  params);
}

runtime::DecodeGraphWarmupConfig make_decode_graph_warmup_config(
    GraphCaptureSizeUnit unit,
    int32_t num_speculative_tokens = 0,
    bool enable_no_padding = false,
    int32_t max_graph_batch_size = 0) {
  runtime::DecodeGraphWarmupConfig warmup_config;
  warmup_config.capture_size_unit = unit;
  warmup_config.num_speculative_tokens = num_speculative_tokens;
  warmup_config.enable_graph_mode_decode_no_padding = enable_no_padding;
  warmup_config.max_graph_batch_size = max_graph_batch_size;
  return warmup_config;
}

class RecordingProfileEngine final : public Engine {
 public:
  explicit RecordingProfileEngine(
      bool linear_attention = false,
      InstanceRole role = InstanceRole::DEFAULT,
      int32_t num_speculative_tokens = 0,
      bool enable_prefix_cache = false,
      std::optional<bool> ple_history = std::nullopt)
      : linear_attention_(linear_attention),
        num_speculative_tokens_(num_speculative_tokens) {
    BlockManagerPool::Options options;
    options.num_blocks(/*num_blocks=*/64)
        .kv_block_size(/*block_size=*/4)
        .enable_prefix_cache(enable_prefix_cache)
        .num_speculative_tokens(static_cast<uint32_t>(num_speculative_tokens))
        .instance_is_decode(role == InstanceRole::DECODE);
    options.kv_block_size(4);
    options.block_pools()[BlockType::KV] = 64;
    if (linear_attention) {
      options.block_pools()[BlockType::LINEAR] = 16;
    }
    if (num_speculative_tokens > 0) {
      options.block_pools()[BlockType::EMBEDDING] = 16;
    }
    block_manager_ = std::make_unique<BlockManagerPool>(options);
    model_args_.vocab_size(128)
        .eos_token_id(2)
        .max_position_embeddings(16)
        .hidden_size(8);
    if (linear_attention) {
      model_args_.model_type("qwen3_5_moe_text")
          .layer_types({"linear_attention"})
          .max_position_embeddings(64);
    }
    if (ple_history.has_value()) {
      model_args_.model_type("qwen4_exp").hc_mult(4);
      if (*ple_history) {
        model_args_.ple_layer_ids({1});
      }
    }
  }

  ForwardOutput step(std::vector<Batch>& batches) override {
    const int32_t previous_decode_sequences = decode_sequences_;
    for (Batch& batch : batches) {
      std::vector<int32_t> prefill_lengths;
      prefill_lengths.reserve(batch.get_sequences().size());
      for (Sequence* sequence : batch.get_sequences()) {
        all_requests_marked_ =
            all_requests_marked_ && sequence->is_graph_warmup();
        if (linear_attention_) {
          EXPECT_GE(sequence->last_block_id(BlockType::LINEAR), 0);
        }
        if (sequence->is_prefill_stage()) {
          prefill_lengths.emplace_back(
              static_cast<int32_t>(sequence->num_tokens()));
        } else {
          ++decode_sequences_;
        }
      }
      if (!batch.empty() && !model_args_.ple_layer_ids().empty()) {
        record_ple_step(batch);
      }
      if (!prefill_lengths.empty()) {
        prefill_batches_.emplace_back(std::move(prefill_lengths));
      }
    }
    if (decode_sequences_ > previous_decode_sequences) {
      decode_batch_sizes_.push_back(decode_sequences_ -
                                    previous_decode_sequences);
    }
    return ForwardOutput();
  }

  void update_last_step_result(std::vector<Batch>& batches) override {
    (void)batches;
  }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  runtime::DecodeGraphWarmupConfig decode_graph_warmup_config() const override {
    runtime::Options options;
    options.num_speculative_tokens(num_speculative_tokens_);
    return build_decode_graph_warmup_config(options);
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {};
  }

  void reset_profile_markers() { all_requests_marked_ = true; }

  bool all_requests_marked() const { return all_requests_marked_; }

  const std::vector<std::vector<int32_t>>& prefill_batches() const {
    return prefill_batches_;
  }

  int32_t decode_sequences() const { return decode_sequences_; }

  const std::vector<int32_t>& decode_batch_sizes() const {
    return decode_batch_sizes_;
  }

 private:
  void record_ple_step(Batch& batch) {
    constexpr int32_t kSampledToken = 37;
    const auto sequences = batch.get_sequences();
    const auto& budgets = batch.get_allowed_max_tokens();
    for (size_t i = 0; i < sequences.size(); ++i) {
      Sequence* sequence = sequences[i];
      const int32_t slot = sequence->last_block_id(BlockType::LINEAR);
      auto& history =
          histories_.try_emplace(sequence->request_id(), slot, 0).first->second;
      EXPECT_EQ(history.first, slot);
      size_t& computed = history.second;
      EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), computed);
      if (!sequence->is_prefill_stage()) {
        EXPECT_EQ(sequence->tokens().back(), kSampledToken);
        EXPECT_FALSE(sequence->get_mtp_bootstrap_embedding().defined());
      }
      const size_t scheduled =
          std::min<size_t>(budgets[i], sequence->num_need_compute_tokens());
      sequence->kv_state().incr_kv_cache_tokens_num(scheduled);
      computed += scheduled;
      if (computed == sequence->num_prompt_tokens() &&
          sequence->num_generated_tokens() == 0) {
        sequence->append_token(kSampledToken);
      }
    }
  }

  std::unordered_map<std::string, std::pair<int32_t, size_t>> histories_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
  bool all_requests_marked_ = true;
  bool linear_attention_ = false;
  int32_t num_speculative_tokens_ = 0;
  std::vector<std::vector<int32_t>> prefill_batches_;
  int32_t decode_sequences_ = 0;
  std::vector<int32_t> decode_batch_sizes_;
};

#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MLU)
class LinearProfileGraphWarmupTest
    : public ::testing::TestWithParam<std::tuple<bool, int32_t>> {
 protected:
  void SetUp() override {
    original_scheduler_ = SchedulerConfig::get_instance();
    original_execution_ = ExecutionConfig::get_instance();
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 4;
    SchedulerConfig::get_instance().enable_chunked_prefill() = true;
    SchedulerConfig::get_instance().enable_dp_fair_token_budget() = false;
    ExecutionConfig::get_instance().enable_graph() = true;
    ExecutionConfig::get_instance().disable_graph_warmup() = false;
  }

  void TearDown() override {
    SchedulerConfig::get_instance() = original_scheduler_;
    ExecutionConfig::get_instance() = original_execution_;
  }

  ProfileManager::Options options(InstanceRole role,
                                  int32_t token_budget = 10,
                                  int32_t sequence_budget = 4) const {
    ProfileManager::Options options;
    options.instance_role(role)
        .max_tokens_per_batch(token_budget)
        .max_seqs_per_batch(sequence_budget)
        .enable_schedule_overlap(std::get<0>(GetParam()));
    return options;
  }

 private:
  SchedulerConfig original_scheduler_;
  ExecutionConfig original_execution_;
};

TEST_P(LinearProfileGraphWarmupTest, PrefillWarmupDoesNotSplitIntoChunks) {
  RecordingProfileEngine engine(
      true, InstanceRole::PREFILL, std::get<1>(GetParam()));
  ProfileManager profile_manager(&engine, options(InstanceRole::PREFILL));

  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{10}}));
  EXPECT_EQ(engine.decode_sequences(), 0);
  EXPECT_TRUE(engine.all_requests_marked());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

TEST_P(LinearProfileGraphWarmupTest, PrefillRespectsSequenceLimit) {
  RecordingProfileEngine engine(
      true, InstanceRole::PREFILL, std::get<1>(GetParam()));
  ProfileManager profile_manager(&engine,
                                 options(InstanceRole::PREFILL, 10, 2));

  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{10}}));
}

TEST_P(LinearProfileGraphWarmupTest, EagerWarmupRespectsBackendSupport) {
  ExecutionConfig::get_instance().enable_graph() = false;
  RecordingProfileEngine engine(
      true, InstanceRole::PREFILL, std::get<1>(GetParam()));
  ProfileManager profile_manager(&engine, options(InstanceRole::PREFILL));
#if defined(USE_NPU)
  // NPU eager warmup accepts a prefill spanning multiple checkpoints.
  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{10}}));
#else
  EXPECT_TRUE(engine.prefill_batches().empty());
#endif
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

TEST_P(LinearProfileGraphWarmupTest,
       ProfilingAcceptsUnalignedPrefixAndLongQuery) {
  ExecutionConfig::get_instance().disable_graph_warmup() = true;
  RecordingProfileEngine engine(
      true, InstanceRole::PREFILL, std::get<1>(GetParam()));
  ProfileManager profile_manager(&engine, options(InstanceRole::PREFILL));
  profile_manager.run_request(10, 3);
  profile_manager.run_request(8, 0);
  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{10}, {8}}));
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

TEST_P(LinearProfileGraphWarmupTest, UnifiedWarmupSeedsDecodeSlots) {
  RecordingProfileEngine engine(
      true, InstanceRole::DEFAULT, std::get<1>(GetParam()), true);
  ProfileManager profile_manager(&engine, options(InstanceRole::DEFAULT));

  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{10}}));
  EXPECT_GT(engine.decode_sequences(), 0);
  EXPECT_TRUE(engine.all_requests_marked());
  EXPECT_EQ(engine.block_manager_pool()->num_blocks_in_prefix_cache(),
            (std::vector<size_t>{0}));
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

TEST_P(LinearProfileGraphWarmupTest, DecodeOnlyWarmupAllocatesWorkingSlots) {
  RecordingProfileEngine engine(
      true, InstanceRole::DECODE, std::get<1>(GetParam()));
  ProfileManager profile_manager(&engine, options(InstanceRole::DECODE));

  EXPECT_TRUE(engine.prefill_batches().empty());
  EXPECT_GT(engine.decode_sequences(), 0);
  EXPECT_TRUE(engine.all_requests_marked());
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

#if defined(USE_MLU)
TEST_P(LinearProfileGraphWarmupTest, PleGraphWarmupRunsPrefillOnlyAcrossRoles) {
  for (InstanceRole role :
       {InstanceRole::DEFAULT, InstanceRole::PREFILL, InstanceRole::DECODE}) {
    RecordingProfileEngine engine(true,
                                  role,
                                  std::get<1>(GetParam()),
                                  /*enable_prefix_cache=*/false,
                                  /*ple_history=*/true);
    ProfileManager profile_manager(&engine, options(role, 64, 4));
    EXPECT_EQ(engine.prefill_batches(),
              (std::vector<std::vector<int32_t>>{{64}}));
    EXPECT_EQ(engine.decode_sequences(), 0);
    EXPECT_TRUE(engine.all_requests_marked());
    EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
              (std::vector<size_t>{0}));
  }
}

TEST_P(LinearProfileGraphWarmupTest, NoPleLayersPermitDecodeGraphWarmup) {
  RecordingProfileEngine engine(true,
                                InstanceRole::DECODE,
                                std::get<1>(GetParam()),
                                /*enable_prefix_cache=*/false,
                                /*ple_history=*/false);
  ProfileManager profile_manager(&engine, options(InstanceRole::DECODE));
  EXPECT_GT(engine.decode_sequences(), 0);
}

TEST_P(LinearProfileGraphWarmupTest, PleGraphWarmupHonorsDisableOption) {
  ExecutionConfig::get_instance().disable_graph_warmup() = true;
  RecordingProfileEngine engine(true,
                                InstanceRole::DEFAULT,
                                std::get<1>(GetParam()),
                                /*enable_prefix_cache=*/false,
                                /*ple_history=*/true);
  ProfileManager profile_manager(&engine,
                                 options(InstanceRole::DEFAULT, 64, 4));
  EXPECT_TRUE(engine.prefill_batches().empty());
  EXPECT_EQ(engine.decode_sequences(), 0);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}

TEST_P(LinearProfileGraphWarmupTest,
       PleProfilingBuildsTheMeasuredRequestsHistory) {
  ExecutionConfig::get_instance().disable_graph_warmup() = true;
  RecordingProfileEngine engine(true,
                                InstanceRole::DEFAULT,
                                std::get<1>(GetParam()),
                                /*enable_prefix_cache=*/false,
                                /*ple_history=*/true);
  ProfileManager profile_manager(&engine, options(InstanceRole::DEFAULT, 4));
  profile_manager.run_request(/*token_length=*/9, /*prefix_length=*/6);
  // The six-token prefix requires two steps before the measured suffix.
  EXPECT_EQ(engine.prefill_batches(),
            (std::vector<std::vector<int32_t>>{{9}, {9}, {9}}));

  profile_manager.profile_decode_step_time(/*token_length=*/5,
                                           /*batch_size=*/2,
                                           /*min_context_len=*/5,
                                           /*max_context_len=*/5);
  EXPECT_GT(engine.decode_sequences(), 0);
  EXPECT_EQ(engine.block_manager_pool()->num_used_blocks(),
            (std::vector<size_t>{0}));
}
#endif

INSTANTIATE_TEST_SUITE_P(OverlapAndSpeculation,
                         LinearProfileGraphWarmupTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Values(0, 2)));

#endif

TEST(GraphWarmupTest, BuildsCanonicalBuckets) {
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK),
      /*configured_max_global_batch_size=*/64,
      /*dp_size=*/1);

  EXPECT_EQ(plan.batch_sizes,
            (std::vector<int32_t>{1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64}));
}

TEST(GraphWarmupTest, IncludesNonCanonicalMaxBucket) {
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK),
      /*configured_max_global_batch_size=*/41,
      /*dp_size=*/1);

  EXPECT_EQ(plan.batch_sizes,
            (std::vector<int32_t>{1, 2, 4, 8, 12, 16, 24, 32, 40, 41}));
}

TEST(GraphWarmupTest, AddsPartialDpTailAfterBalancedRequestBuckets) {
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK),
      /*configured_max_global_batch_size=*/201,
      /*dp_size=*/8);

  EXPECT_EQ(plan.batch_sizes,
            (std::vector<int32_t>{8, 16, 32, 64, 96, 128, 192, 200, 201}));
}

TEST(GraphWarmupTest, IncreasesBucketStepAtLargeBatchSizes) {
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK),
      /*configured_max_global_batch_size=*/552,
      /*dp_size=*/1);
  const auto first =
      std::lower_bound(plan.batch_sizes.begin(), plan.batch_sizes.end(), 248);
  const std::vector<int32_t> large_batches(first, plan.batch_sizes.end());

  EXPECT_EQ(
      large_batches,
      (std::vector<int32_t>{248, 256, 272, 288, 304, 320, 336, 352, 368, 384,
                            400, 416, 432, 448, 464, 480, 496, 512, 544, 552}));
}

TEST(GraphWarmupTest, SkipsWarmupWhenCapacityIsBelowDpSize) {
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK),
      /*configured_max_global_batch_size=*/2,
      /*dp_size=*/4);

  EXPECT_TRUE(plan.batch_sizes.empty());
}

TEST(DecodeGraphWarmupPlanTest, SpeculativeBucketsChangeStepAcrossRanges) {
  const auto warmup_config = make_decode_graph_warmup_config(
      GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK,
      /*num_speculative_tokens=*/3,
      /*enable_no_padding=*/false);
  const auto plan = build_decode_graph_warmup_plan(
      warmup_config, /*configured_max_global_batch_size=*/289, /*dp_size=*/1);

  EXPECT_EQ(
      plan.batch_sizes,
      (std::vector<int32_t>{
          1,   2,   3,   4,   5,   6,   7,   8,   10,  12,  14,  16,  18,  20,
          22,  24,  26,  28,  30,  32,  40,  44,  48,  52,  56,  60,  64,  72,
          80,  88,  96,  104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184,
          192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 289}));
}

TEST(DecodeGraphBucketTest, UsesSharedWidthForActiveDpShards) {
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/4, /*enable_no_padding=*/false),
            4);
  EXPECT_EQ(runtime::get_decode_graph_token_bucket(
                /*num_tokens=*/20, /*enable_no_padding=*/false),
            32);
  EXPECT_EQ(
      runtime::get_decode_graph_dp_token_counts({4, 0, 0, 0, 0, 0, 0, 0}, 4),
      (std::vector<int32_t>{4, 1, 1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(runtime::get_decode_graph_dp_token_counts(
                {16, 16, 20, 12, 16, 16, 12, 20}, 32),
            (std::vector<int32_t>{32, 32, 32, 32, 32, 32, 32, 32}));
  EXPECT_EQ(runtime::get_decode_graph_dp_layout_token_count(
                /*dp_size=*/8, /*graph_token_count=*/32),
            256);
  EXPECT_EQ(runtime::get_decode_graph_dp_layout_token_count(
                /*dp_size=*/8, /*graph_token_count=*/4),
            32);
}

class DecodeGraphWarmupUnitTest
    : public ::testing::TestWithParam<GraphCaptureSizeUnit> {};

TEST_P(DecodeGraphWarmupUnitTest,
       SpeculativeKvCapacityFiltersConfiguredBuckets) {
  const auto warmup_config = make_decode_graph_warmup_config(
      GetParam(), /*num_speculative_tokens=*/5, /*enable_no_padding=*/false);
  const auto plan = build_decode_graph_warmup_plan(
      warmup_config, /*configured_max_global_batch_size=*/201, /*dp_size=*/8);
  const auto reduced =
      build_decode_graph_warmup_plan(warmup_config,
                                     /*configured_max_global_batch_size=*/201,
                                     /*dp_size=*/8,
                                     /*allocatable_sequences=*/171);
  if (GetParam() == GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK) {
    EXPECT_EQ(plan.batch_sizes,
              (std::vector<int32_t>{
                  8, 16, 40, 64, 80, 104, 128, 144, 168, 192, 200}));
    EXPECT_EQ(
        reduced.batch_sizes,
        (std::vector<int32_t>{8, 16, 40, 64, 80, 104, 128, 144, 168, 171}));
  } else {
    std::vector<int32_t> expected = {8,
                                     16,
                                     24,
                                     32,
                                     40,
                                     48,
                                     56,
                                     64,
                                     80,
                                     96,
                                     112,
                                     128,
                                     144,
                                     160,
                                     176,
                                     192,
                                     200};
    EXPECT_EQ(plan.batch_sizes, expected);
    expected.erase(std::upper_bound(expected.begin(), expected.end(), 171),
                   expected.end());
    EXPECT_EQ(reduced.batch_sizes, expected);
  }
}

TEST_P(DecodeGraphWarmupUnitTest, GraphLimitIsLocalAcrossDpGroups) {
  const auto config =
      make_decode_graph_warmup_config(GetParam(),
                                      /*num_speculative_tokens=*/5,
                                      /*enable_no_padding=*/false,
                                      /*max_graph_batch_size=*/11);
  const auto plan = build_decode_graph_warmup_plan(
      config, /*configured_max_global_batch_size=*/64, /*dp_size=*/4);
  if (GetParam() == GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK) {
    EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{4, 8, 20, 32, 40, 44}));
  } else {
    EXPECT_EQ(plan.batch_sizes,
              (std::vector<int32_t>{4, 8, 12, 16, 20, 24, 28, 32, 40, 44}));
  }
}

INSTANTIATE_TEST_SUITE_P(
    CaptureUnits,
    DecodeGraphWarmupUnitTest,
    ::testing::Values(GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK,
                      GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK));

TEST(DecodeGraphWarmupPlanTest, NoPaddingKeepsCompatibilityBatches) {
  const runtime::DecodeGraphWarmupConfig warmup_config =
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK,
          /*num_speculative_tokens=*/3,
          /*enable_no_padding=*/true);
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      warmup_config, /*max_global_batch_size=*/64, /*dp_size=*/1);

  EXPECT_EQ(plan.batch_sizes,
            (std::vector<int32_t>{1, 2, 4, 8, 16, 32, 48, 64}));
}

TEST(DecodeGraphWarmupPlanTest,
     NoPaddingGraphLimitAddsIntermediateMtpTokenBuckets) {
  const runtime::DecodeGraphWarmupConfig warmup_config =
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK,
          /*num_speculative_tokens=*/3,
          /*enable_no_padding=*/true,
          /*max_graph_batch_size=*/16);
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      warmup_config, /*max_global_batch_size=*/16, /*dp_size=*/1);

  EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{1, 2, 4, 8, 12, 16}));
}

TEST_P(DecodeGraphWarmupUnitTest, NoPaddingMtpRespectsDpBatchPolicy) {
  const runtime::DecodeGraphWarmupConfig warmup_config =
      make_decode_graph_warmup_config(GetParam(),
                                      /*num_speculative_tokens=*/3,
                                      /*enable_no_padding=*/true,
                                      /*max_graph_batch_size=*/16);
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      warmup_config, /*max_global_batch_size=*/7, /*dp_size=*/2);

  if (GetParam() == GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK) {
    EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{2, 4, 6, 7}));
  } else {
    EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{2, 4, 6}));
  }
}

TEST(GraphWarmupTest, UnconfiguredPlatformKeepsGlobalCompatibilityBatches) {
  const auto config = make_decode_graph_warmup_config(
      GraphCaptureSizeUnit::UNSUPPORTED, /*num_speculative_tokens=*/3);
  const auto plan = build_decode_graph_warmup_plan(
      config, /*configured_max_global_batch_size=*/35, /*dp_size=*/4);
  EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{4, 8, 16, 32, 35}));
}

TEST(GraphWarmupTest, RunsEachConfiguredBatchOnlyWhenWarmupIsEnabled) {
  if (kCaptureSizeUnit == GraphCaptureSizeUnit::UNSUPPORTED) {
    GTEST_SKIP() << "This platform does not support configured capture sizes.";
  }
  auto& config = ExecutionConfig::get_instance();
  const ExecutionConfig saved = config;
  config.enable_graph(true).graph_capture_sizes({3, 4});
  ProfileManager::Options options;
  options.instance_role(InstanceRole::DECODE).max_seqs_per_batch(4);
  for (bool double_buffer : {false, true}) {
    config.enable_graph_double_buffer(double_buffer);
    for (bool disabled : {false, true}) {
      config.disable_graph_warmup(disabled);
      RecordingProfileEngine engine;
      ProfileManager profile_manager(&engine, options);
      std::vector<int32_t> expected;
      if (!disabled) {
        expected = Platform::is_npu() && double_buffer
                       ? std::vector<int32_t>{4, 4, 3, 3}
                       : std::vector<int32_t>{4, 3};
      }
      EXPECT_EQ(engine.decode_batch_sizes(), expected);
    }
  }
  config = saved;
}

TEST(DecodeGraphWarmupPlanTest, ConvertsPerRankCaptureSizesToGlobalRequests) {
  if (kCaptureSizeUnit == GraphCaptureSizeUnit::UNSUPPORTED) {
    GTEST_SKIP() << "This platform does not support configured capture sizes.";
  }
  auto& execution = ExecutionConfig::get_instance();
  const ExecutionConfig saved = execution;
  execution.graph_capture_sizes({10, std::numeric_limits<int32_t>::max()});
  runtime::Options options;
  options.dp_size(8).num_speculative_tokens(3);
  const auto config = build_decode_graph_warmup_config(options);
  execution = saved;
  const auto plan_at_79 = build_decode_graph_warmup_plan(
      config, /*max_global_batch_size=*/79, /*dp_size=*/8);
  const auto plan_at_80 = build_decode_graph_warmup_plan(
      config, /*max_global_batch_size=*/80, /*dp_size=*/8);
  if (kCaptureSizeUnit == GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK) {
    EXPECT_TRUE(plan_at_79.batch_sizes.empty());
    EXPECT_EQ(plan_at_80.batch_sizes, (std::vector<int32_t>{80}));
  } else {
    // At query width 4, 10 token rows round up to 12: 3 requests per rank.
    EXPECT_EQ(plan_at_79.batch_sizes, (std::vector<int32_t>{24}));
    EXPECT_EQ(plan_at_80.batch_sizes, (std::vector<int32_t>{24}));
  }
}

TEST(DecodeGraphWarmupPlanTest, ExplicitGlobalBatchesRespectCapacity) {
  runtime::DecodeGraphWarmupConfig config;
  config.num_speculative_tokens = 3;
  config.global_warmup_batch_sizes = {64, 80, 96, 256};
  const auto plan = build_decode_graph_warmup_plan(
      config, /*max_global_batch_size=*/81, /*dp_size=*/8);
  EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{64, 80}));
}

TEST(DecodeGraphWarmupPlanTest, PreservesSuppliedWarmupConfig) {
  const runtime::DecodeGraphWarmupConfig warmup_config =
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK,
          /*num_speculative_tokens=*/3,
          /*enable_no_padding=*/false);
  const DecodeGraphWarmupPlan plan = build_decode_graph_warmup_plan(
      warmup_config, /*max_global_batch_size=*/16, /*dp_size=*/1);

  EXPECT_EQ(plan.warmup_config.num_speculative_tokens, 3);
  EXPECT_FALSE(plan.warmup_config.enable_graph_mode_decode_no_padding);
  EXPECT_EQ(plan.warmup_config.max_graph_batch_size, 0);
  EXPECT_EQ(plan.batch_sizes,
            (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}));
}

TEST(DecodeGraphWarmupPlanTest, RespectsReducedWarmupCapacity) {
  const runtime::DecodeGraphWarmupConfig warmup_config =
      make_decode_graph_warmup_config(
          GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK,
          /*num_speculative_tokens=*/0,
          /*enable_no_padding=*/false);
  const DecodeGraphWarmupPlan plan =
      build_decode_graph_warmup_plan(warmup_config,
                                     /*configured_max_global_batch_size=*/20,
                                     /*dp_size=*/1,
                                     /*allocatable_sequences=*/15);

  EXPECT_EQ(plan.batch_sizes, (std::vector<int32_t>{1, 2, 4, 8, 12}));
}

TEST(GraphWarmupTest, PrefillRoleUsesPrefillOnlyPlan) {
  EXPECT_EQ(graph_warmup_plan(InstanceRole::PREFILL),
            GraphWarmupPlan::PREFILL_ONLY);
}

TEST(GraphWarmupTest, NonPrefillRolesUseUnifiedPlan) {
  EXPECT_EQ(graph_warmup_plan(InstanceRole::DEFAULT), GraphWarmupPlan::UNIFIED);
  EXPECT_EQ(graph_warmup_plan(InstanceRole::MIX), GraphWarmupPlan::UNIFIED);
  EXPECT_EQ(graph_warmup_plan(InstanceRole::INVALID), GraphWarmupPlan::UNIFIED);
}

TEST(GraphWarmupTest, DecodeRoleUsesDecodeOnlyPlan) {
  EXPECT_EQ(graph_warmup_plan(InstanceRole::DECODE),
            GraphWarmupPlan::DECODE_ONLY);
}

TEST(GraphWarmupTest, InjectsBootstrapEmbeddingWhenSpeculativeEnabled) {
  Sequence sequence = make_sequence(/*index=*/0, /*tokens=*/{1, 2, 3});

  prepare_warmup_decode_sequence(&sequence,
                                 /*embedding_width=*/128,
                                 /*num_speculative_tokens=*/3);

  const torch::Tensor embedding = sequence.get_mtp_bootstrap_embedding();
  ASSERT_TRUE(embedding.defined());
  EXPECT_EQ(embedding.dim(), 2);
  EXPECT_EQ(embedding.size(0), 1);
  EXPECT_EQ(embedding.size(1), 128);
}

TEST(GraphWarmupTest, DeepseekV4MtpUsesFlattenedHyperConnectionWidth) {
  ModelArgs model_args;
  model_args.model_type() = "deepseek_v4_mtp";
  model_args.hidden_size() = 128;
  model_args.hc_mult() = 4;

  EXPECT_EQ(mtp_hidden_state_width(model_args), 512);
}

TEST(GraphWarmupTest, OtherMtpModelsUseDenseHiddenWidth) {
  ModelArgs model_args;
  model_args.model_type() = "deepseek_v32_mtp";
  model_args.hidden_size() = 128;
  model_args.hc_mult() = 4;

  EXPECT_EQ(mtp_hidden_state_width(model_args), 128);
}

TEST(GraphWarmupTest, Qwen4MtpUsesFlattenedHyperConnectionWidth) {
  ModelArgs model_args;
  model_args.hidden_size() = 2560;
  model_args.hc_mult() = 4;

  model_args.model_type() = "qwen4_exp";
  EXPECT_EQ(mtp_hidden_state_width(model_args), 10240);
  model_args.model_type() = "qwen4_exp_mtp";
  EXPECT_EQ(mtp_hidden_state_width(model_args), 10240);
}

TEST(GraphWarmupTest, SkipsBootstrapEmbeddingWhenSpeculativeDisabled) {
  Sequence sequence = make_sequence(/*index=*/0, /*tokens=*/{1, 2, 3});

  prepare_warmup_decode_sequence(&sequence,
                                 /*embedding_width=*/128,
                                 /*num_speculative_tokens=*/0);

  EXPECT_FALSE(sequence.get_mtp_bootstrap_embedding().defined());
}

TEST(GraphWarmupTest, ProducesUniqueWarmupRequestIds) {
  const std::string first = next_warmup_request_id();
  const std::string second = next_warmup_request_id();

  EXPECT_FALSE(first.empty());
  EXPECT_FALSE(second.empty());
  EXPECT_NE(first, second);
}

TEST(GraphWarmupTest, PresetDpRankControlsBlockAllocation) {
  BlockManagerPool::Options options;
  options.num_blocks(/*num_blocks=*/8)
      .kv_block_size(/*block_size=*/2)
      .enable_prefix_cache(/*enable_prefix_cache=*/false);
  BlockManagerPool pool(options.dp_size(2));
  Sequence sequence = make_sequence(/*index=*/0, /*tokens=*/{1, 2, 3});
  sequence.set_dp_rank(/*dp_rank=*/1);
  const std::vector<size_t> used_before = pool.num_used_blocks();

  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/3));

  EXPECT_EQ(sequence.dp_rank(), 1);
  EXPECT_EQ(pool.num_used_blocks()[0], used_before[0]);
  EXPECT_GT(pool.num_used_blocks()[1], used_before[1]);
}

TEST(GraphWarmupTest, MarksOrdinaryProfileRequestsAsSyntheticLoad) {
  RecordingProfileEngine engine;
  ProfileManager::Options options;
  options.max_tokens_per_batch(4).max_seqs_per_batch(1).dp_size(1);
  ProfileManager profile_manager(&engine, options);
  engine.reset_profile_markers();

  profile_manager.run_request(/*token_length=*/4, /*prefix_length=*/0);

  EXPECT_TRUE(engine.all_requests_marked());
}

}  // namespace
}  // namespace xllm
