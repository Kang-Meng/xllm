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

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/request/request_token_accounting.h"
#include "framework/request/incremental_decoder.h"
#include "framework/request/request.h"
#include "framework/request/request_state.h"
#include "framework/request/sequence.h"

namespace xllm {
namespace {

TEST(RequestTokenAccountingTest, AdmissionAndCommitsAreIdempotent) {
  RequestTokenAccounting accounting;
  EXPECT_EQ(accounting.commit({{0, 5}}), 0u);
  bool first_admission = false;
  EXPECT_EQ(accounting.admit(/*input_tokens=*/17, &first_admission), 17u);
  EXPECT_TRUE(first_admission);
  EXPECT_EQ(accounting.admit(/*input_tokens=*/17, &first_admission), 0u);
  EXPECT_FALSE(first_admission);
  EXPECT_EQ(accounting.commit({{0, 2}, {1, 3}}), 5u);
  EXPECT_EQ(accounting.commit({{0, 5}, {1, 3}}), 3u);
  EXPECT_EQ(accounting.commit({{0, 5}, {1, 2}}), 0u);
  EXPECT_EQ(accounting.commit({{0, 9}}), 4u);
  EXPECT_EQ(accounting.snapshot().output_tokens, 12u);
  EXPECT_EQ(accounting.snapshot().input_tokens, 17u);
  EXPECT_EQ(accounting.confirmed_output_tokens(), 12u);

  RequestTokenAccounting forwarded;
  forwarded.forward(/*stream=*/true);
  EXPECT_FALSE(forwarded.confirmed_output_tokens().has_value());
  EXPECT_EQ(forwarded.commit({{0, 5}}), 4u);
  EXPECT_FALSE(forwarded.confirm_upstream_output(/*tokens=*/0));
  EXPECT_FALSE(forwarded.confirmed_output_tokens().has_value());
  EXPECT_FALSE(forwarded.confirm_upstream_output(/*tokens=*/2));
  EXPECT_FALSE(forwarded.confirmed_output_tokens().has_value());
  EXPECT_TRUE(forwarded.confirm_upstream_output(/*tokens=*/1));
  EXPECT_EQ(forwarded.confirmed_output_tokens(), 5u);
  EXPECT_EQ(forwarded.snapshot().output_tokens, 4u);

  RequestTokenAccounting empty;
  EXPECT_EQ(empty.admit(/*input_tokens=*/0, &first_admission), 0u);
  EXPECT_TRUE(first_admission);
  EXPECT_EQ(empty.admit(/*input_tokens=*/0, &first_admission), 0u);
  EXPECT_FALSE(first_admission);
}

TEST(RequestTokenAccountingTest, ConcurrentCommitCountsOnce) {
  RequestTokenAccounting accounting;
  std::atomic<uint64_t> input{0};
  std::atomic<uint64_t> output{0};
  std::vector<std::thread> threads;
  threads.reserve(8);
  for (uint64_t i = 1; i <= 8; ++i) {
    threads.emplace_back([&accounting, &input, &output, i] {
      input.fetch_add(accounting.admit(/*input_tokens=*/17));
      output.fetch_add(accounting.commit({{0, i}}));
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(input.load(), 17u);
  EXPECT_EQ(output.load(), 8u);
  EXPECT_EQ(accounting.snapshot().output_tokens, 8u);
}

Sequence make_decode_ready_sequence(bool enable_schedule_overlap,
                                    uint64_t adapter_id = 0) {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;

  SequenceParams params;
  params.seq_capacity = 8;
  params.echo = false;
  params.skip_special_tokens = true;
  params.streaming = true;
  params.collect_core_output_times = true;
  params.enable_schedule_overlap = enable_schedule_overlap;
  params.bos_token_id = 0;
  params.request_id = "generated_tokens_req";
  params.adapter_id = adapter_id;
  params.sampling_param = &sampling_param;
  params.stopping_checker = &stopping_checker;

  std::vector<int32_t> prompt_token_ids = {1, 2, 3};
  IncrementalDecoder decoder(
      /*prompt=*/"prompt",
      /*num_prompt_tokens=*/prompt_token_ids.size(),
      /*echo=*/params.echo,
      /*skip_special_tokens=*/params.skip_special_tokens);
  Sequence sequence(/*index=*/0,
                    prompt_token_ids,
                    /*input_embedding=*/torch::Tensor(),
                    /*mm_data=*/MMData(),
                    decoder,
                    params);
  // Move the sequence out of the prefill stage so append_token / the decode
  // path treats new tokens as generated decode tokens.
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  return sequence;
}

TEST(SequenceHashTest, DirectHashingUsesAdapterAndRestoresAmbientScope) {
  Sequence base = make_decode_ready_sequence(false);
  Sequence adapter = make_decode_ready_sequence(false, 42);
  Sequence nested = make_decode_ready_sequence(false, 42);
  const auto base_hashes = base.block_hashes(/*block_size=*/2);
  const auto adapter_hashes = adapter.block_hashes(/*block_size=*/2);
  ASSERT_EQ(base_hashes.size(), 1u);
  ASSERT_EQ(adapter_hashes.size(), 1u);
  EXPECT_NE(base_hashes[0], adapter_hashes[0]);

  const std::vector<int32_t> tokens{1, 2};
  PrefixCacheAdapterIdScope ambient_scope(/*adapter_id=*/777);
  std::vector<XXH3Key> before;
  extend_prefix_hashes(MMData(), tokens, /*block_size=*/2, before);
  const auto nested_hashes = nested.block_hashes(/*block_size=*/2);
  ASSERT_EQ(nested_hashes.size(), 1u);
  EXPECT_EQ(nested_hashes[0], adapter_hashes[0]);
  std::vector<XXH3Key> after;
  extend_prefix_hashes(MMData(), tokens, /*block_size=*/2, after);
  EXPECT_EQ(after, before);
}

class UsageTokenizer final : public Tokenizer {
 public:
  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    return std::string(ids.size(), 'A');
  }
};

TEST(SequenceCoreOutputTimeTest, DelayedDeltaUsesEarliestBatchBoundary) {
  Sequence sequence =
      make_decode_ready_sequence(/*enable_schedule_overlap=*/false);
  const RequestTiming::TimePoint first_time(std::chrono::milliseconds(30));
  const RequestTiming::TimePoint second_time(std::chrono::milliseconds(50));
  sequence.append_token(Token(65));
  sequence.record_core_output_time(first_time);
  sequence.append_token(Token(66));
  sequence.record_core_output_time(second_time);

  UsageTokenizer tokenizer;
  const auto first = sequence.generate_streaming_output(tokenizer);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->token_ids.size(), 2u);
  EXPECT_EQ(first->core_output_time, first_time);

  const RequestTiming::TimePoint third_time(std::chrono::milliseconds(70));
  sequence.append_token(Token(67));
  sequence.record_core_output_time(third_time);
  const auto second = sequence.generate_streaming_output(tokenizer);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->token_ids.size(), 1u);
  EXPECT_EQ(second->core_output_time, third_time);
}

std::unique_ptr<Request> make_usage_request(size_t max_tokens,
                                            bool overlap,
                                            size_t best_of = 1) {
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(max_tokens);
  const std::vector<int32_t> prompt_tokens = {1};
  RequestState state(
      "A",
      prompt_tokens,
      sampling_param,
      SchedulerParam{},
      stopping_checker,
      /*seq_capacity=*/max_tokens + 8,
      /*n=*/best_of,
      /*best_of=*/best_of,
      /*logprobs=*/false,
      /*stream=*/false,
      /*echo=*/false,
      /*skip_special_tokens=*/true,
      overlap,
      [](const RequestOutput&) { return true; },
      OutputsFunc{});
  auto request =
      std::make_unique<Request>("usage-test", "", "", std::move(state));
  request->sequences().front()->kv_state().set_kv_cache_tokens_num(1);
  return request;
}

class RequestCommittedUsageTest
    : public ::testing::TestWithParam<std::tuple<size_t, int32_t>> {};

TEST_P(RequestCommittedUsageTest, CountsCommittedTokensAtLengthBoundary) {
  const auto [max_tokens, pending_placeholders] = GetParam();
  auto request = make_usage_request(max_tokens, /*overlap=*/true);
  Sequence& sequence = *request->sequences().front();
  for (size_t i = 0; i < max_tokens; ++i) {
    sequence.append_token(Token(-1));
    sequence.update_last_step_token(Token(65));
  }
  for (int32_t i = 0; i < pending_placeholders; ++i) {
    sequence.append_token(Token(-1));
  }
  ASSERT_TRUE(sequence.finished());
  EXPECT_EQ(sequence.finish_reason(), FinishReason::LENGTH);
  UsageTokenizer tokenizer;
  const RequestOutput output = request->generate_output(tokenizer);
  ASSERT_TRUE(output.usage.has_value());
  EXPECT_EQ(output.usage->num_generated_tokens, max_tokens);
  EXPECT_EQ(output.usage->num_total_tokens, max_tokens + 1);
  ASSERT_EQ(output.outputs.size(), 1);
  EXPECT_EQ(output.outputs.front().token_ids.size(), max_tokens);
}

INSTANTIATE_TEST_SUITE_P(OverlapBoundaries,
                         RequestCommittedUsageTest,
                         ::testing::Combine(::testing::Values(size_t{1},
                                                              size_t{263}),
                                            ::testing::Values(0, 1, 2)));

TEST_P(RequestCommittedUsageTest, StreamingExcludesPendingPlaceholders) {
  const auto [max_tokens, pending_placeholders] = GetParam();
  auto request = make_usage_request(max_tokens, /*overlap=*/true);
  Sequence& sequence = *request->sequences().front();
  for (size_t i = 0; i < max_tokens; ++i) {
    sequence.append_token(Token(-1));
    sequence.update_last_step_token(Token(65));
  }
  for (int32_t i = 0; i < pending_placeholders; ++i) {
    sequence.append_token(Token(-1));
  }
  UsageTokenizer tokenizer;
  const auto output = sequence.generate_streaming_output(tokenizer);
  ASSERT_TRUE(output.has_value());
  EXPECT_EQ(output->token_ids.size(), max_tokens);
  EXPECT_EQ(output->text.size(), max_tokens);
  EXPECT_EQ(sequence.num_committed_generated_tokens(), max_tokens);
}

TEST(RequestCommittedUsageTest, CancelledPlaceholdersDoNotCountAsOutput) {
  auto request = make_usage_request(/*max_tokens=*/1, /*overlap=*/true);
  request->sequences().front()->append_token(Token(-1));
  request->sequences().front()->append_token(Token(-1));
  request->set_cancel();
  EXPECT_TRUE(request->state().timing->snapshot().terminal);
  EXPECT_FALSE(request->state().timing->has_generated_token());
  UsageTokenizer tokenizer;
  const RequestOutput output = request->generate_output(tokenizer);
  ASSERT_TRUE(output.usage.has_value());
  EXPECT_EQ(output.usage->num_generated_tokens, 0);
}

TEST(RequestTimingIntegrationTest, MultiSequenceEndsAfterLastSequence) {
  auto request = make_usage_request(/*max_tokens=*/1,
                                    /*overlap=*/false,
                                    /*best_of=*/2);
  ASSERT_TRUE(request->expand_sequences());
  Sequence& first = *request->sequences()[0];
  Sequence& second = *request->sequences()[1];
  EXPECT_EQ(first.request_timing(), second.request_timing());
  second.kv_state().set_kv_cache_tokens_num(second.num_prompt_tokens());
  first.append_token(Token(65));
  request->state().timing->record_core_output(RequestTiming::Clock::now());
  request->update_timing_after_execution(/*generation_terminal=*/true);
  EXPECT_FALSE(request->state().timing->snapshot().terminal);
  second.append_token(Token(65));
  request->state().timing->record_core_output(RequestTiming::Clock::now());
  request->update_timing_after_execution(/*generation_terminal=*/true);
  const auto snapshot = request->state().timing->snapshot();
  EXPECT_TRUE(snapshot.terminal);
  EXPECT_TRUE(snapshot.decode_time.valid);
}

}  // namespace

TEST(SequenceGeneratedTokensTest, CountsRealAppendedTokens) {
  Sequence sequence = make_decode_ready_sequence(
      /*enable_schedule_overlap=*/false);
  EXPECT_EQ(sequence.generated_tokens_since_latency(), 0u);

  sequence.append_token(Token(10));
  sequence.append_token(Token(11));

  EXPECT_EQ(sequence.generated_tokens_since_latency(), 2u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 4u);
}

TEST(SequenceGeneratedTokensTest, TbtResetsGeneratedTokenCount) {
  Sequence sequence = make_decode_ready_sequence(
      /*enable_schedule_overlap=*/false);
  sequence.append_token(Token(10));
  sequence.append_token(Token(11));
  ASSERT_EQ(sequence.generated_tokens_since_latency(), 2u);

  sequence.tbt(absl::Now());
  EXPECT_EQ(sequence.generated_tokens_since_latency(), 0u);

  sequence.append_token(Token(12));
  EXPECT_EQ(sequence.generated_tokens_since_latency(), 1u);
}

TEST(SequenceGeneratedTokensTest, IgnoresOverlapFakeTokens) {
  Sequence sequence = make_decode_ready_sequence(
      /*enable_schedule_overlap=*/true);
  // Under schedule overlap a placeholder token id (< 0) is appended and the
  // real token is committed later via update_last_step_token. Fake tokens must
  // not inflate the committed-token count used for amortized TPOT.
  sequence.append_token(Token(-1));
  sequence.append_token(Token(-1));

  EXPECT_EQ(sequence.generated_tokens_since_latency(), 0u);
  // Each placeholder returns before the cache cursor moves, so two fakes
  // leave the decode-ready cursor unchanged.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 4u);
}

TEST(SequenceGeneratedTokensTest, CountsOverlapCommittedTokens) {
  Sequence sequence = make_decode_ready_sequence(
      /*enable_schedule_overlap=*/true);
  EXPECT_EQ(sequence.generated_tokens_since_latency(), 0u);

  sequence.update_last_step_token(Token(10), /*token_offset=*/0);
  sequence.update_last_step_token(Token(11), /*token_offset=*/0);

  EXPECT_EQ(sequence.generated_tokens_since_latency(), 2u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 3u);
}

class RequestGeneratedTokenUsageTest
    : public ::testing::TestWithParam<std::tuple<bool, int32_t, int32_t>> {};

TEST_P(RequestGeneratedTokenUsageTest, CountsOnlyCommittedTokens) {
  const auto [enable_schedule_overlap, generated_tokens, placeholder_tokens] =
      GetParam();
  RequestState state(
      "prompt",
      std::vector<int32_t>{1, 2, 3},
      RequestSamplingParam{},
      SchedulerParam{},
      StoppingChecker{},
      /*seq_capacity=*/16,
      /*n=*/1,
      /*best_of=*/1,
      /*logprobs=*/false,
      /*stream=*/false,
      /*echo=*/false,
      /*skip_special_tokens=*/true,
      enable_schedule_overlap,
      [](const RequestOutput&) { return true; },
      OutputsFunc{});
  Request request("generated-token-usage", "", "", std::move(state));
  auto& sequence = *request.sequences().front();
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  for (int32_t token_index = 0; token_index < generated_tokens; ++token_index) {
    sequence.append_token(Token(10 + token_index));
  }
  for (int32_t token_index = 0; token_index < placeholder_tokens;
       ++token_index) {
    sequence.append_token(Token(-1));
  }

  Tokenizer tokenizer;
  const RequestOutput output = request.generate_output(tokenizer);
  ASSERT_TRUE(output.usage.has_value());
  EXPECT_EQ(output.usage->num_prompt_tokens, 3);
  EXPECT_EQ(output.usage->num_generated_tokens, generated_tokens);
  EXPECT_EQ(output.usage->num_total_tokens, 3 + generated_tokens);
}

INSTANTIATE_TEST_SUITE_P(OverlapPlaceholders,
                         RequestGeneratedTokenUsageTest,
                         ::testing::Values(std::make_tuple(false, 0, 0),
                                           std::make_tuple(false, 1, 0),
                                           std::make_tuple(false, 2, 0),
                                           std::make_tuple(true, 0, 0),
                                           std::make_tuple(true, 0, 1),
                                           std::make_tuple(true, 0, 2),
                                           std::make_tuple(true, 2, 0),
                                           std::make_tuple(true, 2, 1),
                                           std::make_tuple(true, 2, 2)));

}  // namespace xllm
