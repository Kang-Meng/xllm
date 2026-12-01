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

#include "core/framework/batch/decode_input_builder.h"

#include <gtest/gtest.h>

#include <limits>
#include <numeric>
#include <vector>

#include "core/framework/model/model_input_params.h"
#include "core/framework/speculative/mtp_async_input_builder.h"
#include "core/runtime/forward_params.h"
#include "models/llm/mlu/mtp_topk_state.h"
#include "models/llm/npu/mtp_topk_state.h"

namespace xllm {
namespace {

Slice<int32_t> to_slice(std::vector<int32_t>& vec) {
  return {vec.data(), static_cast<size_t>(vec.size())};
}

std::vector<int32_t> to_layout_seq_lens(const std::vector<int32_t>& lens) {
#if defined(USE_NPU)
  return lens;
#else
  std::vector<int32_t> out;
  out.reserve(lens.size() + 1);
  out.emplace_back(0);
  int32_t sum = 0;
  for (int32_t len : lens) {
    sum += len;
    out.emplace_back(sum);
  }
  return out;
#endif
}

std::vector<int32_t> tensor_to_vec_int32(const torch::Tensor& tensor) {
  torch::Tensor cpu_tensor =
      tensor.to(torch::kCPU).to(torch::kInt).contiguous();
  const int32_t* data = cpu_tensor.data_ptr<int32_t>();
  return {data, data + cpu_tensor.numel()};
}

void expect_position_ids(const DecodeBuildBuffers& buf,
                         const std::vector<int32_t>& expected) {
  EXPECT_EQ(buf.out_positions, expected);
}

ForwardInput make_forward_input(const torch::Tensor& token_ids,
                                const torch::Tensor& positions,
                                const torch::Tensor& block_tables,
                                const std::vector<int32_t>& kv_seq_lens) {
  ForwardInput input;
  input.input_params.meta.num_sequences =
      static_cast<int32_t>(positions.numel());
  input.token_ids_host = token_ids;
  input.positions_host = positions;
  input.input_params.attention.host.block_tables = block_tables;
  input.input_params.attention.host.kv_seq_lens = kv_seq_lens;
  return input;
}

ForwardInput make_multiblock_forward_input(
    const torch::Tensor& token_ids,
    const torch::Tensor& positions,
    const std::vector<torch::Tensor>& multi_block_tables,
    const std::vector<int32_t>& kv_seq_lens) {
  ForwardInput input;
  input.input_params.meta.num_sequences =
      static_cast<int32_t>(positions.numel());
  input.token_ids_host = token_ids;
  input.positions_host = positions;
  input.input_params.multi_block_tables = multi_block_tables;
  input.input_params.attention.host.kv_seq_lens = kv_seq_lens;
  return input;
}

TEST(MtpFirstDraftInputTest,
     AdvancesFirstDraftHostTemplateWithoutChangingSource) {
  constexpr int32_t kNumDraftTokens = 3;
  constexpr int32_t kPageSize = 128;
  constexpr int32_t kBoundary = 16 * kPageSize;
  // KV lengths advance across/to the boundary. Positions remain KV length - 1.
  constexpr int32_t kCrossingSourceKv = kBoundary - kNumDraftTokens;
  constexpr int32_t kExactSourceKv = kBoundary - kNumDraftTokens - 1;
  ForwardInput input;
  input.input_params.meta.num_sequences = 2;
  input.input_params.embedding.request_ids = {"boundary", "negative"};
  input.token_ids_host = torch::tensor({-1, 19}, torch::kInt);
  input.positions_host =
      torch::tensor({kCrossingSourceKv - 1, kExactSourceKv - 1}, torch::kInt);
  input.input_params.attention.host.kv_seq_lens =
      to_layout_seq_lens({kCrossingSourceKv, kExactSourceKv});
  const torch::Tensor placeholder = torch::zeros({2}, torch::kFloat32);

  ForwardInput metadata_template = input;
  const std::vector<EmbeddingCache::DecodeState> template_states =
      mtp_async::advance_first_draft_template(
          metadata_template, placeholder, kNumDraftTokens);

  ASSERT_EQ(template_states.size(), 2u);
  EXPECT_NE(metadata_template.token_ids_host.data_ptr<int32_t>(),
            input.token_ids_host.data_ptr<int32_t>());
  EXPECT_NE(metadata_template.positions_host.data_ptr<int32_t>(),
            input.positions_host.data_ptr<int32_t>());
  EXPECT_EQ(metadata_template.token_ids_host[0].item<int32_t>(), 0);
  EXPECT_EQ(metadata_template.positions_host[0].item<int32_t>(), kBoundary);
  EXPECT_EQ(
      calc_kv_len(
          metadata_template.input_params.attention.host.kv_seq_lens, 0, 0),
      kBoundary + 1);
  EXPECT_EQ(metadata_template.positions_host[1].item<int32_t>(), kBoundary - 1);
  EXPECT_EQ(
      calc_kv_len(
          metadata_template.input_params.attention.host.kv_seq_lens, 1, 0),
      kBoundary);
  for (int32_t seq = 0; seq < 2; ++seq) {
    EXPECT_EQ(
        metadata_template.positions_host[seq].item<int32_t>() + 1,
        calc_kv_len(
            metadata_template.input_params.attention.host.kv_seq_lens, seq, 0));
  }
  std::vector<int32_t> pages(17);
  std::iota(pages.begin(), pages.end(), 0);
  const int32_t cache_position =
      calc_kv_len(
          metadata_template.input_params.attention.host.kv_seq_lens, 0, 0) -
      1;
  EXPECT_EQ(calc_slot_id(cache_position, to_slice(pages), kPageSize),
            kBoundary);
  pages.resize(16);
  EXPECT_DEATH(static_cast<void>(
                   calc_slot_id(cache_position, to_slice(pages), kPageSize)),
               "block table index out of range");

  EXPECT_EQ(input.token_ids_host[0].item<int32_t>(), -1);
  EXPECT_EQ(input.positions_host[0].item<int32_t>(), kCrossingSourceKv - 1);
  EXPECT_EQ(input.positions_host[1].item<int32_t>(), kExactSourceKv - 1);
  EXPECT_EQ(calc_kv_len(input.input_params.attention.host.kv_seq_lens, 0, 0),
            kCrossingSourceKv);
  EXPECT_TRUE(template_states[0].valid);
  EXPECT_EQ(template_states[0].request_id, "boundary");
  EXPECT_EQ(template_states[0].token_id, 0);
  EXPECT_TRUE(torch::equal(template_states[0].embedding, placeholder));
  EXPECT_TRUE(template_states[1].valid);
  EXPECT_EQ(template_states[1].request_id, "negative");
  EXPECT_EQ(template_states[1].token_id, 19);
}

TEST(MtpFirstDraftInputTest, FirstDraftMultiAxisAnchorsFeedTailDecodeRows) {
  constexpr int32_t kNumDraftTokens = 3;
  constexpr int32_t kPageSize = 128;
  struct TestCase {
    std::vector<int32_t> source_kv_lens;
    std::vector<int32_t> expected_kv_lens;
    std::vector<int32_t> expected_slots;
  };
  // Decode rotary axes share an anchor. KV lengths may be independent of it.
  const TestCase cases[] = {
      {{2045, 2201}, {2048, 2049, 2204, 2205}, {2047, 2048, 6299, 6300}},
      {{2000, 2100}, {2003, 2004, 2103, 2104}, {2002, 2003, 6198, 6199}},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.source_kv_lens.front());
    ForwardInput input;
    input.input_params.meta.num_sequences = 2;
    input.input_params.embedding.request_ids = {"first", "second"};
    input.token_ids_host = torch::tensor({-1, 12}, torch::kInt32);
    input.positions_host =
        torch::tensor({2044, 2200}, torch::kInt32).repeat({3, 1});
    input.input_params.attention.host.kv_seq_lens =
        to_layout_seq_lens(test_case.source_kv_lens);
    // Row 0 uses physical pages 0..31; row 1 uses 32..63 (slot offset 4096).
    std::vector<int32_t> pages(64);
    std::iota(pages.begin(), pages.end(), 0);
    input.input_params.attention.host.block_tables =
        torch::tensor(pages, torch::kInt32).reshape({2, 32});

    ForwardInput metadata_template = input;
    const auto states = mtp_async::advance_first_draft_template(
        metadata_template, torch::Tensor(), kNumDraftTokens);
    ASSERT_EQ(states.size(), 2u);
    EXPECT_EQ(tensor_to_vec_int32(metadata_template.positions_host),
              (std::vector<int32_t>{2048, 2204, 2044, 2200, 2044, 2200}));
    const auto ctx = make_decode_batch_context(metadata_template);
    ASSERT_EQ(ctx.num_rope_axes, 3);
    DecodeBuildBuffers rows;
    // Match tail-extend's repair/current rows. It rebuilds 1D positions from
    // the advanced anchors, rather than consuming the remaining rotary axes.
    for (int32_t seq = 0; seq < 2; ++seq) {
      for (const int32_t offset : {-1, 0}) {
        DecodeTokenInput row;
        row.req_id = seq;
        row.token_id = states[seq].token_id;
        row.position_offset = offset;
        row.append_kv_len = true;
        row.append_block_table = true;
        append_decode_token(ctx, row, kPageSize, rows);
      }
    }
    EXPECT_EQ(rows.out_positions,
              (std::vector<int32_t>{2047, 2048, 2203, 2204}));
    for (int32_t row = 0; row < 4; ++row) {
      EXPECT_EQ(calc_kv_len(rows.out_kv_seq_lens, row, 0),
                test_case.expected_kv_lens[row]);
    }
    EXPECT_EQ(rows.out_new_cache_slots, test_case.expected_slots);
    EXPECT_EQ(tensor_to_vec_int32(input.positions_host),
              (std::vector<int32_t>{2044, 2200, 2044, 2200, 2044, 2200}));
    EXPECT_EQ(tensor_to_vec_int32(input.token_ids_host),
              (std::vector<int32_t>{-1, 12}));
    EXPECT_EQ(input.input_params.attention.host.kv_seq_lens,
              to_layout_seq_lens(test_case.source_kv_lens));
  }
}

TEST(MtpFirstDraftInputTest, RejectsUndefinedFirstDraftHostInputs) {
  ForwardInput input;
  EXPECT_DEATH(static_cast<void>(mtp_async::advance_first_draft_template(
                   input, torch::Tensor(), /*num_speculative_tokens=*/3)),
               "first-draft host tensor must be defined");
}

TEST(DecodeInputBuilderTest, LookaheadAcceptsBlockZeroAndRejectsMissingPages) {
  ForwardInput input =
      make_forward_input(torch::tensor({11, 22}, torch::kInt),
                         torch::tensor({120, 120}, torch::kInt),
                         torch::tensor({{5, 0}, {6, 7}}, torch::kInt),
                         {121, 121});
  auto has_capacity = [&input]() {
    return has_decode_lookahead_capacity(make_decode_batch_context(input),
                                         /*num_tokens=*/16,
                                         /*block_size=*/128,
                                         /*max_position_embeddings=*/4096);
  };
  EXPECT_TRUE(has_capacity());
  // Same geometry, but the second row has only one allocated page. Padding
  // must not alias the first row's valid physical page zero.
  input.input_params.attention.host.block_tables[1][1] = -1;
  EXPECT_FALSE(has_capacity());
  input.input_params.attention.host.block_tables[1][1] = 7;
  input.positions_host[0] = 250;
  EXPECT_FALSE(has_capacity());
  input.positions_host[0] = 4090;
  EXPECT_FALSE(has_capacity());
}

TEST(DecodeInputBuilderTest, DraftInputsSingleRowPerSeq) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});

  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  torch::Tensor block_tables =
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt);
  ForwardInput input =
      make_forward_input(torch::Tensor(), positions, block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  for (int32_t seq_id = 0; seq_id < params.meta.num_sequences; ++seq_id) {
    DecodeTokenInput row;
    row.req_id = seq_id;
    row.position_offset = 1;
    row.append_token = false;
    append_decode_token(ctx, row, /*block_size=*/4, buf);
  }

  EXPECT_TRUE(buf.out_token_ids.empty());
  expect_position_ids(buf, {5, 9});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({5, 21}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens(/*lens=*/{6, 10}));
}

TEST(DecodeInputBuilderTest, ValidateInputsNonAtbExpansion) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  const int32_t num_speculative_tokens = 2;
  const int32_t num_val_tokens = num_speculative_tokens + 1;
  const auto kv_seq_lens = to_layout_seq_lens(/*lengths=*/{6, 10});
  const auto token_ids =
      torch::tensor(/*tensor_data=*/{10, 20}, /*options=*/torch::kInt);
  const auto positions =
      torch::tensor(/*tensor_data=*/{5, 9}, /*options=*/torch::kInt);
  const auto block_tables = torch::tensor(
      /*tensor_data=*/{{0, 1, 2}, {3, 4, 5}}, /*options=*/torch::kInt);
  const auto input =
      make_forward_input(token_ids, positions, block_tables, kv_seq_lens);
  DecodeExpansionOptions options;
  options.num_speculative_tokens = num_val_tokens - 1;
  options.block_size = 4;
  auto buf = expand_decode_inputs(make_decode_batch_context(input), options);

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({10, -1, -2, 20, -1, -2}));
  expect_position_ids(buf, {5, 6, 7, 9, 10, 11});
  EXPECT_EQ(buf.out_new_cache_slots,
            std::vector<int32_t>({5, 6, 7, 21, 22, 23}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({6, 7, 8, 10, 11, 12}));
  EXPECT_EQ(buf.out_q_seq_lens, to_layout_seq_lens({1, 1, 1, 1, 1, 1}));
  ASSERT_EQ(buf.out_block_table_rows, 6);
  ASSERT_EQ(buf.out_block_tables.size(), 18);

  update_decode_attention_metadata(params,
                                   buf,
                                   /*q_max_seq_len=*/1,
                                   std::move(buf.out_q_seq_lens),
                                   std::move(buf.out_q_cu_seq_lens),
                                   buf.meta.kv_max_seq_len,
                                   std::move(buf.out_kv_seq_lens),
                                   /*update_block_tables=*/true);
  EXPECT_EQ(tensor_to_vec_int32(params.attention.device.paged_kv_indptr),
            std::vector<int32_t>({0, 2, 4, 6, 9, 12, 15}));
  EXPECT_EQ(
      tensor_to_vec_int32(params.attention.device.paged_kv_indices),
      std::vector<int32_t>({0, 1, 0, 1, 0, 1, 3, 4, 5, 3, 4, 5, 3, 4, 5}));
  EXPECT_EQ(tensor_to_vec_int32(params.attention.device.paged_kv_last_page_len),
            std::vector<int32_t>({2, 3, 4, 2, 3, 4}));
}

TEST(DecodeInputBuilderTest, UpdatesVariableValidateExecutionBatchMetadata) {
  ModelInputParams params;
  params.execution_batch.num_reqs = 3;
  params.execution_batch.num_tokens = 3;
  params.execution_batch.num_scheduled_tokens = {1, 1, 1};
  params.execution_batch.num_computed_tokens = {3, 5, 8};
  params.execution_batch.query_start_loc = {0, 1, 2, 3};
  params.execution_batch.is_prefilling = {0, 0, 0};

  update_execution_batch_metadata(params, {3, 16, 1});

  EXPECT_EQ(params.execution_batch.num_reqs, 3);
  EXPECT_EQ(params.execution_batch.num_tokens, 20);
  EXPECT_EQ(params.execution_batch.num_scheduled_tokens,
            std::vector<int32_t>({3, 16, 1}));
  EXPECT_EQ(params.execution_batch.query_start_loc,
            std::vector<int32_t>({0, 3, 19, 20}));
  EXPECT_EQ(params.execution_batch.num_computed_tokens,
            std::vector<int32_t>({3, 5, 8}));
  EXPECT_EQ(params.execution_batch.is_prefilling,
            std::vector<uint8_t>({0, 0, 0}));
}

TEST(DecodeInputBuilderTest,
     DraftExecutionRowsUseDecodeSemanticsIndependentOfAttentionMode) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  params.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
  params.execution_batch.num_reqs = 2;
  params.execution_batch.num_computed_tokens = {17, 22};
  params.execution_batch.is_prefilling = {1, 1};

  update_draft_execution_batch_metadata(params, /*num_rows=*/4);

  EXPECT_EQ(params.execution_batch.num_reqs, 4);
  EXPECT_EQ(params.execution_batch.num_tokens, 4);
  EXPECT_EQ(params.execution_batch.num_scheduled_tokens,
            std::vector<int32_t>({1, 1, 1, 1}));
  EXPECT_EQ(params.execution_batch.query_start_loc,
            std::vector<int32_t>({0, 1, 2, 3, 4}));
  EXPECT_EQ(params.execution_batch.num_computed_tokens,
            std::vector<int32_t>({0, 0, 0, 0}));
  EXPECT_EQ(params.execution_batch.is_prefilling,
            std::vector<uint8_t>({0, 0, 0, 0}));
  EXPECT_EQ(params.meta.num_sequences, 2);
  EXPECT_TRUE(params.meta.batch_forward_type.is_chunked_prefill());
  EXPECT_DEATH(update_draft_execution_batch_metadata(params, /*num_rows=*/0),
               "at least one row");
  EXPECT_DEATH(
      update_draft_execution_batch_metadata(
          params,
          static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1),
      "int32 range");
}

TEST(DecodeInputBuilderTest, AppendDecodeRowUsesInputBlockTableLayout) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});
  torch::Tensor token_ids = torch::tensor({10, 20}, torch::kInt);
  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  torch::Tensor block_tables =
      torch::tensor({{0, 1, 2, 0}, {3, 4, 5, 0}}, torch::kInt);
  ForwardInput input =
      make_forward_input(token_ids, positions, block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  append_decode_token(ctx,
                      {.req_id = 1, .token_id = 99, .position_offset = 2},
                      /*block_size=*/4,
                      buf);

  expect_position_ids(buf, {10});
  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({99}));
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({22}));
  EXPECT_TRUE(buf.out_block_tables.empty());
}

TEST(DecodeInputBuilderTest, ValidateRowsStartFromCorrectedCurrentView) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  std::vector<int32_t> token_ids = {31, 41};
  std::vector<int32_t> positions = {6, 9};
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({7, 10});

  ForwardInput input = make_forward_input(
      torch::tensor(token_ids, torch::kInt),
      torch::tensor(positions, torch::kInt),
      torch::tensor({{0, 1, 2, 0}, {3, 4, 5, 0}}, torch::kInt),
      kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  append_decode_token(
      ctx,
      {.req_id = 0, .token_id = token_ids[0], .position_offset = 0},
      /*block_size=*/4,
      buf);
  append_decode_token(ctx,
                      {.req_id = 0, .token_id = -1, .position_offset = 1},
                      /*block_size=*/4,
                      buf);
  append_decode_token(
      ctx,
      {.req_id = 1, .token_id = token_ids[1], .position_offset = 0},
      /*block_size=*/4,
      buf);

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({31, -1, 41}));
  expect_position_ids(buf, {6, 7, 9});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({6, 7, 21}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({7, 8, 10}));
}

TEST(DecodeInputBuilderTest, ValidateInputsAtbChunkedPrefillShape) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});
  std::vector<int32_t> atb_kv_seq_lens;
  std::vector<int32_t> atb_q_seq_lens;
  int32_t atb_kv_max_seq_len = 0;
  const int32_t num_val_tokens = 3;

  auto kv_slice = to_slice(kv_seq_lens);
  for (int32_t seq_id = 0; seq_id < 2; ++seq_id) {
    int32_t kv_len = calc_kv_len(kv_slice, seq_id, /*offset=*/0);
    int32_t kv_len_after_validation = kv_len + num_val_tokens;
    update_kv_seq_lens_and_max(
        atb_kv_seq_lens, kv_len_after_validation, atb_kv_max_seq_len);
    append_seq_len_by_layout(atb_q_seq_lens, num_val_tokens);
  }

  EXPECT_EQ(atb_kv_seq_lens, to_layout_seq_lens({8, 12}));
  EXPECT_EQ(atb_q_seq_lens, to_layout_seq_lens({3, 3}));
  EXPECT_EQ(atb_kv_max_seq_len, 12);
}

TEST(DecodeInputBuilderTest, FirstDecodeInputsFixAndNonFixMix) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({6, 9});

  torch::Tensor token_ids = torch::tensor({100, 200}, torch::kInt);
  torch::Tensor positions = torch::tensor({5, 8}, torch::kInt);
  torch::Tensor block_tables =
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt);
  ForwardInput input =
      make_forward_input(token_ids, positions, block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  std::vector<int32_t> select_row_idx(2, 0);
  auto emit_row =
      [&](int32_t seq_id, int32_t token_id, int32_t position_offset) {
        DecodeTokenInput row;
        row.req_id = seq_id;
        row.token_id = token_id;
        row.position_offset = position_offset;
        row.append_q_len_one = true;
        row.append_block_table = true;
        append_decode_token(ctx, row, /*block_size=*/4, buf);
      };

  emit_row(/*seq_id=*/0, /*token_id=*/90, /*position_offset=*/-1);
  emit_row(/*seq_id=*/0, /*token_id=*/100, /*position_offset=*/0);
  select_row_idx[0] = static_cast<int32_t>(buf.out_token_ids.size()) - 1;

  emit_row(/*seq_id=*/1, /*token_id=*/200, /*position_offset=*/0);
  select_row_idx[1] = static_cast<int32_t>(buf.out_token_ids.size()) - 1;

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({90, 100, 200}));
  expect_position_ids(buf, {4, 5, 8});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({4, 5, 20}));
  EXPECT_EQ(buf.out_q_seq_lens, to_layout_seq_lens({1, 1, 1}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({5, 6, 9}));
  EXPECT_EQ(select_row_idx, std::vector<int32_t>({1, 2}));
  ASSERT_EQ(buf.out_block_table_rows, 3);
  ASSERT_EQ(buf.out_block_tables.size(), 9);
}

TEST(DecodeInputBuilderTest, AppendDecodeRowWithInputTokenSource) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});

  torch::Tensor token_ids = torch::tensor({10, 20}, torch::kInt);
  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  torch::Tensor block_tables =
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt);
  ForwardInput input =
      make_forward_input(token_ids, positions, block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  append_decode_token(ctx,
                      {.req_id = 0,
                       .token_id = ctx.token_ids[0],
                       .position_offset = 1,
                       .append_q_len_one = true,
                       .append_block_table = true},
                      /*block_size=*/4,
                      buf);
  append_decode_token(ctx,
                      {.req_id = 1,
                       .token_id = -2,
                       .position_offset = 2,
                       .append_q_len_one = true,
                       .append_block_table = true},
                      /*block_size=*/4,
                      buf);

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({10, -2}));
  expect_position_ids(buf, {5, 10});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({5, 22}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({6, 11}));
  EXPECT_EQ(buf.out_q_seq_lens, to_layout_seq_lens({1, 1}));
  ASSERT_EQ(buf.out_block_table_rows, 2);
  ASSERT_EQ(buf.out_block_tables.size(), 6);
}

TEST(DecodeInputBuilderTest, ResolveTokenWithPositionOffset) {
  std::vector<int64_t> last_step_tokens = {11, -1, 13, -1, -1, -1};
  Slice<int64_t> last_step_slice = {
      last_step_tokens.data(), static_cast<size_t>(last_step_tokens.size())};

  const auto [direct_token, direct_offset] =
      resolve_token_with_position_offset(/*input_token_id=*/20,

                                         last_step_slice,
                                         /*last_step_decode_num=*/3);
  EXPECT_EQ(direct_token, 20);
  EXPECT_EQ(direct_offset, 0);

  const auto [resolved_token, resolved_offset] =
      resolve_token_with_position_offset(/*input_token_id=*/-1,

                                         last_step_slice,
                                         /*last_step_decode_num=*/3);
  EXPECT_EQ(resolved_token, 13);
  EXPECT_EQ(resolved_offset, 1);

  const auto [no_accept_token, no_accept_offset] =
      resolve_token_with_position_offset(/*input_token_id=*/-2,

                                         last_step_slice,
                                         /*last_step_decode_num=*/3);
  EXPECT_EQ(no_accept_token, 0);
  EXPECT_EQ(no_accept_offset, -1);
}

TEST(DecodeInputBuilderTest, AppendResolvedDecodeTokens) {
  ModelInputParams params;
  params.meta.num_sequences = 2;
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({6, 9});

  torch::Tensor token_ids = torch::tensor({100, -1}, torch::kInt);
  torch::Tensor positions = torch::tensor({5, 8}, torch::kInt);
  torch::Tensor block_tables =
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt);
  ForwardInput input =
      make_forward_input(token_ids, positions, block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  std::vector<int64_t> last_step_tokens = {201, 202};
  Slice<int64_t> last_step_slice = {
      last_step_tokens.data(), static_cast<size_t>(last_step_tokens.size())};

  DecodeBuildBuffers buf;
  for (int32_t req_id = 0; req_id < ctx.num_requests; ++req_id) {
    const auto [token_id, offset] = resolve_token_with_position_offset(
        ctx.token_ids[req_id], last_step_slice, /*last_step_decode_num=*/2);
    append_decode_token(
        ctx,
        {.req_id = req_id, .token_id = token_id, .position_offset = offset},
        /*block_size=*/4,
        buf);
  }

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({100, 202}));
  expect_position_ids(buf, {5, 9});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({5, 21}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({6, 10}));
}

// One block-table column is a logical block: with kv_split_size=4 a physical
// block of 128 tokens spans 512 tokens, so position 200 stays in column 0 and
// 513 is the first position of column 1. Reading the table with the physical
// block size instead would move 200 into the second logical block.
TEST(DecodeInputBuilderTest, CalcSlotIdCrossesOneColumnPerLogicalBlock) {
  std::vector<int32_t> block_table = {7, 9};

  EXPECT_EQ(calc_slot_id(/*position=*/200,
                         to_slice(block_table),
                         /*block_size=*/512),
            7 * 512 + 200);
  EXPECT_EQ(calc_slot_id(/*position=*/511,
                         to_slice(block_table),
                         /*block_size=*/512),
            7 * 512 + 511);
  EXPECT_EQ(calc_slot_id(/*position=*/512,
                         to_slice(block_table),
                         /*block_size=*/512),
            9 * 512);
  EXPECT_EQ(calc_slot_id(/*position=*/513,
                         to_slice(block_table),
                         /*block_size=*/512),
            9 * 512 + 1);
  EXPECT_EQ(calc_slot_id(/*position=*/200,
                         to_slice(block_table),
                         /*block_size=*/128),
            9 * 128 + 72);
  EXPECT_DEATH(calc_slot_id(/*position=*/1024,
                            to_slice(block_table),
                            /*block_size=*/512),
               "block table index out of range");
}

TEST(DecodeInputBuilderTest, ValidatesLiveHostWritesAcrossPageBoundary) {
  ModelInputParams params;
  auto& batch = params.execution_batch;
  auto& host = params.attention.host;
  batch.num_scheduled_tokens = {2};
  host.block_tables = torch::tensor({2, 1, 2, 1}, torch::kInt).view({2, 2});
  host.kv_seq_lens = {128, 129};
  host.new_cache_slots = {383, 128};
  validate_decode_host_kv_writes(params, /*block_size=*/128, /*num_blocks=*/3);

  host.block_tables = host.block_tables.slice(/*dim=*/0, 0, 1);
  host.kv_seq_lens = {129};
  validate_decode_host_kv_writes(params, /*block_size=*/128, /*num_blocks=*/3);

  host.new_cache_slots.back() = 129;
  EXPECT_DEATH(validate_decode_host_kv_writes(params, 128, 3),
               "append slot disagrees with causal position");
}

TEST(DecodeInputBuilderTest, CalcRingSlotIdWrapsSlidingWindowBlocks) {
  std::vector<int32_t> block_table = {7, 9};

  EXPECT_EQ(calc_ring_slot_id(
                /*position=*/0, to_slice(block_table), /*block_size=*/4),
            28);
  EXPECT_EQ(calc_ring_slot_id(
                /*position=*/7, to_slice(block_table), /*block_size=*/4),
            39);
  EXPECT_EQ(calc_ring_slot_id(
                /*position=*/8, to_slice(block_table), /*block_size=*/4),
            28);
  EXPECT_EQ(calc_ring_slot_id(
                /*position=*/13, to_slice(block_table), /*block_size=*/4),
            37);
}

TEST(DecodeInputBuilderTest, MultiBlockDraftSingleRowPerSeq) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});
  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  std::vector<torch::Tensor> multi_block_tables = {
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt),
      torch::tensor({{10, 11, 12}, {13, 14, 15}}, torch::kInt)};
  ForwardInput input = make_multiblock_forward_input(
      torch::Tensor(), positions, multi_block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  EXPECT_TRUE(ctx.model_managed_multiblock);
  EXPECT_EQ(ctx.multi_block_tables.size(), 2);
  EXPECT_EQ(ctx.multi_block_tables[0].size(), 2);
  EXPECT_EQ(ctx.multi_block_tables[1].size(), 2);

  DecodeBuildBuffers buf;
  for (int32_t seq_id = 0; seq_id < input.input_params.meta.num_sequences;
       ++seq_id) {
    DecodeTokenInput row;
    row.req_id = seq_id;
    row.position_offset = 1;
    row.append_token = false;
    row.append_block_table = true;
    append_decode_token(ctx, row, /*block_size=*/4, buf);
  }

  EXPECT_TRUE(buf.out_token_ids.empty());
  expect_position_ids(buf, {5, 9});
  EXPECT_EQ(buf.out_new_cache_slots, std::vector<int32_t>({5, 21}));
  EXPECT_TRUE(buf.out_block_tables.empty());

  ASSERT_EQ(buf.out_multi_block_tables.size(), 2);
  ASSERT_EQ(buf.out_multi_block_tables[0].size(), 2);
  EXPECT_EQ(buf.out_multi_block_tables[0][0], std::vector<int32_t>({0, 1, 2}));
  EXPECT_EQ(buf.out_multi_block_tables[0][1], std::vector<int32_t>({3, 4, 5}));
  ASSERT_EQ(buf.out_multi_block_tables[1].size(), 2);
  EXPECT_EQ(buf.out_multi_block_tables[1][0],
            std::vector<int32_t>({10, 11, 12}));
  EXPECT_EQ(buf.out_multi_block_tables[1][1],
            std::vector<int32_t>({13, 14, 15}));
}

TEST(DecodeInputBuilderTest, ExportsRowPagingForWrappedMultiBlockQueries) {
  constexpr int32_t kQueryWidth = 4;
  constexpr int32_t kBlockSize = 128;
  ForwardInput input =
      make_multiblock_forward_input(torch::Tensor(),
                                    torch::tensor({1020}, torch::kInt),
                                    {torch::tensor({{2, 5}}, torch::kInt)},
                                    to_layout_seq_lens({1021}));
  DecodeBatchContext ctx = make_decode_batch_context(input);
  DecodeBuildBuffers buf;
  for (int32_t token = 0; token < kQueryWidth; ++token) {
    DecodeTokenInput row;
    row.req_id = 0;
    row.position_offset = token;
    row.kv_len_offset = kQueryWidth - 1;
    row.append_token = false;
    row.append_q_len_one = true;
    row.append_block_table = true;
    append_decode_token(ctx, row, kBlockSize, buf);
  }

  std::vector<int32_t> expected_pages;
  for (int32_t page = 0; page < 32; ++page) {
    expected_pages.emplace_back(page % 2 == 0 ? 2 : 5);
  }
  EXPECT_EQ(buf.out_paged_kv_indptr, std::vector<int32_t>({0, 8, 16, 24, 32}));
  EXPECT_EQ(buf.out_paged_kv_indices, expected_pages);
  EXPECT_EQ(buf.out_paged_kv_last_page_len,
            std::vector<int32_t>(kQueryWidth, kBlockSize));
  EXPECT_EQ(buf.out_new_cache_slots,
            std::vector<int32_t>({764, 765, 766, 767}));

  update_decode_attention_metadata(input.input_params,
                                   buf,
                                   /*q_max_seq_len=*/1,
                                   std::move(buf.out_q_seq_lens),
                                   std::move(buf.out_q_cu_seq_lens),
                                   buf.meta.kv_max_seq_len,
                                   std::move(buf.out_kv_seq_lens),
                                   /*update_block_tables=*/true);
  const auto& params = input.input_params;
  EXPECT_FALSE(params.attention.host.block_tables.defined());
  ASSERT_EQ(params.multi_block_tables.size(), 1);
  EXPECT_EQ(params.multi_block_tables.front().size(0), kQueryWidth);
  EXPECT_EQ(params.multi_block_tables.front().size(1), 2);
  EXPECT_EQ(tensor_to_vec_int32(params.attention.device.paged_kv_indptr),
            std::vector<int32_t>({0, 8, 16, 24, 32}));
  EXPECT_EQ(tensor_to_vec_int32(params.attention.device.paged_kv_indices),
            expected_pages);
  EXPECT_EQ(tensor_to_vec_int32(params.attention.device.paged_kv_last_page_len),
            std::vector<int32_t>(kQueryWidth, kBlockSize));
}

TEST(DecodeInputBuilderTest, GroupedPrefillBuildsSwaRingSlots) {
  ForwardInput input;
  input.input_params.meta.num_sequences = 2;
  input.positions_host = torch::tensor({2, 3, 4, 6, 7}, torch::kInt);
  input.input_params.attention.host.q_seq_lens = to_layout_seq_lens({3, 2});
  input.input_params.attention.host.kv_seq_lens = to_layout_seq_lens({5, 8});
  input.input_params.multi_block_tables = {
      torch::tensor({{10, 11}, {20, 21}}, torch::kInt)};

  EXPECT_EQ(build_grouped_prefill_swa_slots(input, /*block_size=*/4),
            std::vector<int32_t>({42, 43, 44, 86, 87}));
}

TEST(DecodeInputBuilderTest, GroupedPrefillSwaSlotsWrapRing) {
  ForwardInput input;
  input.input_params.meta.num_sequences = 1;
  input.positions_host = torch::tensor({8, 9, 10}, torch::kInt);
  input.input_params.attention.host.q_seq_lens = to_layout_seq_lens({3});
  input.input_params.attention.host.kv_seq_lens = to_layout_seq_lens({11});
  input.input_params.multi_block_tables = {
      torch::tensor({{10, 11}}, torch::kInt)};

  EXPECT_EQ(build_grouped_prefill_swa_slots(input, /*block_size=*/4),
            std::vector<int32_t>({40, 41, 42}));
}

TEST(DecodeInputBuilderTest, GroupedPrefillKeepsSkippedSwaSlotsAligned) {
  ForwardInput input;
  input.input_params.meta.num_sequences = 2;
  input.positions_host = torch::tensor({3, 4, 5, 8}, torch::kInt);
  input.input_params.attention.host.q_seq_lens = to_layout_seq_lens({3, 1});
  input.input_params.attention.host.kv_seq_lens = to_layout_seq_lens({6, 9});
  input.input_params.multi_block_tables = {
      torch::tensor({{-1, 21, -1}, {31, 32, 33}}, torch::kInt)};

  EXPECT_EQ(build_grouped_prefill_swa_slots(input, /*block_size=*/4),
            std::vector<int32_t>({-1, 84, 85, 132}));
}

TEST(DecodeInputBuilderTest, MultiBlockKeepsSparseAbsoluteRows) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({24, 20});
  torch::Tensor positions = torch::tensor({23, 19}, torch::kInt);
  std::vector<torch::Tensor> multi_block_tables = {torch::tensor(
      {{-1, -1, -1, -1, -1, 50}, {-1, -1, -1, -1, 60, -1}}, torch::kInt)};
  ForwardInput input = make_multiblock_forward_input(
      torch::Tensor(), positions, multi_block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  DecodeBuildBuffers buf;
  for (int32_t seq_id = 0; seq_id < input.input_params.meta.num_sequences;
       ++seq_id) {
    DecodeTokenInput row;
    row.req_id = seq_id;
    row.position_offset = 0;
    row.append_token = false;
    row.append_block_table = true;
    append_decode_token(ctx, row, /*block_size=*/4, buf);
  }

  ASSERT_EQ(buf.out_multi_block_tables.size(), 1);
  ASSERT_EQ(buf.out_multi_block_tables[0].size(), 2);
  EXPECT_EQ(buf.out_multi_block_tables[0][0],
            std::vector<int32_t>({-1, -1, -1, -1, -1, 50}));
  EXPECT_EQ(buf.out_multi_block_tables[0][1],
            std::vector<int32_t>({-1, -1, -1, -1, 60, -1}));
}

TEST(DecodeInputBuilderTest, MultiBlockParallelRowsShareFullKvLength) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});
  torch::Tensor token_ids = torch::tensor({10, 20}, torch::kInt);
  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  std::vector<torch::Tensor> multi_block_tables = {
      torch::tensor({{0, 1, 2}, {3, 4, 5}}, torch::kInt)};
  ForwardInput input = make_multiblock_forward_input(
      token_ids, positions, multi_block_tables, kv_seq_lens);
  DecodeBatchContext ctx = make_decode_batch_context(input);

  EXPECT_TRUE(ctx.model_managed_multiblock);
  const int32_t num_val_tokens = 3;

  DecodeBuildBuffers buf;
  buf.out_q_cu_seq_lens.emplace_back(0);
  for (int32_t seq_id = 0; seq_id < input.input_params.meta.num_sequences;
       ++seq_id) {
    for (int32_t val_idx = 0; val_idx < num_val_tokens; ++val_idx) {
      DecodeTokenInput row;
      row.req_id = seq_id;
      if (val_idx == 0) {
        row.token_id = ctx.token_ids[seq_id];
      } else {
        row.token_id = -1 * val_idx;
      }
      row.position_offset = 1 + val_idx;
      row.kv_len_offset = num_val_tokens;
      row.append_q_len_one = true;
      row.append_block_table = true;
      row.append_kv_len = true;
      append_decode_token(ctx, row, /*block_size=*/4, buf);
    }
  }

  EXPECT_EQ(buf.out_token_ids, std::vector<int32_t>({10, -1, -2, 20, -1, -2}));
  expect_position_ids(buf, {5, 6, 7, 9, 10, 11});
  EXPECT_EQ(buf.out_new_cache_slots,
            std::vector<int32_t>({5, 6, 7, 21, 22, 23}));
  EXPECT_EQ(buf.out_kv_seq_lens, to_layout_seq_lens({8, 8, 8, 12, 12, 12}));
  EXPECT_EQ(buf.out_q_seq_lens, to_layout_seq_lens({1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(buf.out_q_cu_seq_lens, std::vector<int32_t>({0, 1, 2, 3, 4, 5, 6}));
  EXPECT_TRUE(buf.out_block_tables.empty());

  ASSERT_EQ(buf.out_multi_block_tables.size(), 1);
  ASSERT_EQ(buf.out_multi_block_tables[0].size(), 6);
  EXPECT_EQ(buf.out_multi_block_tables[0][0], std::vector<int32_t>({0, 1, 2}));
  EXPECT_EQ(buf.out_multi_block_tables[0][3], std::vector<int32_t>({3, 4, 5}));
}

TEST(DecodeInputBuilderTest, MakeDecodeBatchContextRejectsEmptyBlockTables) {
  std::vector<int32_t> kv_seq_lens = to_layout_seq_lens({5, 9});
  torch::Tensor positions = torch::tensor({4, 8}, torch::kInt);
  ForwardInput input;
  input.input_params.meta.num_sequences =
      static_cast<int32_t>(positions.numel());
  input.positions_host = positions;
  input.input_params.attention.host.kv_seq_lens = kv_seq_lens;

  EXPECT_DEATH(make_decode_batch_context(input),
               "host block_tables must be defined");
}

TEST(MtpTopkInputBuilderTest, SelectsSampledRowsForNextDraftStep) {
  const torch::Tensor topk_indices =
      torch::tensor({{0, 1}, {2, 3}, {4, 5}, {6, 7}}, torch::kInt32);
  const MtpTopkStatePtr state =
      std::make_shared<npu::model::NpuMtpTopkState>(topk_indices);
  SamplingParameters sampling_params;
  sampling_params.selected_token_idxes = torch::tensor({1, 3}, torch::kInt32);

  const MtpTopkStatePtr selected =
      mtp_async::select_mtp_topk_state_for_next_step(state, sampling_params);

  const auto npu_state =
      std::dynamic_pointer_cast<const npu::model::NpuMtpTopkState>(selected);
  ASSERT_NE(npu_state, nullptr);
  const torch::Tensor expected = torch::tensor({{2, 3}, {6, 7}}, torch::kInt32);
  EXPECT_TRUE(torch::equal(npu_state->topk_indices(), expected));
}

TEST(MtpTopkInputBuilderTest, KeepsRowsWhenAlreadyMatchedToDraftBatch) {
  const torch::Tensor topk_indices =
      torch::tensor({{0, 1}, {2, 3}}, torch::kInt32);
  const MtpTopkStatePtr state =
      std::make_shared<npu::model::NpuMtpTopkState>(topk_indices);
  SamplingParameters sampling_params;
  sampling_params.selected_token_idxes = torch::tensor({0, 1}, torch::kInt32);

  const MtpTopkStatePtr selected =
      mtp_async::select_mtp_topk_state_for_next_step(state, sampling_params);

  EXPECT_EQ(selected.get(), state.get());
}

TEST(MtpTopkInputBuilderTest, KeepsUndefinedStateUndefined) {
  SamplingParameters sampling_params;
  sampling_params.selected_token_idxes = torch::tensor({0}, torch::kInt32);

  const MtpTopkStatePtr selected =
      mtp_async::select_mtp_topk_state_for_next_step(/*state=*/nullptr,
                                                     sampling_params);

  EXPECT_EQ(selected, nullptr);
}

TEST(MtpTopkInputBuilderTest, SelectsMluRowsWithoutMixingLayerState) {
  mlu::model::MluMtpTopkState::LayerStates states;
  states.emplace_back(layer::DsaTopkState(
      torch::tensor({{0, 1}, {2, 3}, {4, 5}}, torch::kInt32),
      torch::tensor({10, 20, 30}, torch::kInt32)));
  states.emplace_back(std::nullopt);
  states.emplace_back(layer::DsaTopkState(
      torch::tensor({{6, 7}, {8, 9}, {10, 11}}, torch::kInt32),
      torch::tensor({40, 50, 60}, torch::kInt32)));
  const MtpTopkStatePtr state =
      std::make_shared<mlu::model::MluMtpTopkState>(std::move(states));
  SamplingParameters sampling_params;
  sampling_params.selected_token_idxes = torch::tensor({2, 0}, torch::kInt32);

  const MtpTopkStatePtr selected =
      mtp_async::select_mtp_topk_state_for_next_step(state, sampling_params);

  const auto mlu_state =
      std::dynamic_pointer_cast<const mlu::model::MluMtpTopkState>(selected);
  ASSERT_NE(mlu_state, nullptr);
  const auto& selected_layers = mlu_state->layer_states();
  ASSERT_EQ(selected_layers.size(), 3);
  ASSERT_TRUE(selected_layers[0].has_value());
  EXPECT_TRUE(torch::equal(selected_layers[0]->block_tables(),
                           torch::tensor({{4, 5}, {0, 1}}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(selected_layers[0]->context_lens(),
                           torch::tensor({30, 10}, torch::kInt32)));
  EXPECT_FALSE(selected_layers[1].has_value());
  ASSERT_TRUE(selected_layers[2].has_value());
  EXPECT_TRUE(torch::equal(selected_layers[2]->block_tables(),
                           torch::tensor({{10, 11}, {6, 7}}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(selected_layers[2]->context_lens(),
                           torch::tensor({60, 40}, torch::kInt32)));
}

TEST(MtpTopkInputBuilderTest, KeepsMluStateWhenRowsAlreadyMatchDraftBatch) {
  mlu::model::MluMtpTopkState::LayerStates states;
  states.emplace_back(
      layer::DsaTopkState(torch::tensor({{0, 1}, {2, 3}}, torch::kInt32),
                          torch::tensor({10, 20}, torch::kInt32)));
  const MtpTopkStatePtr state =
      std::make_shared<mlu::model::MluMtpTopkState>(std::move(states));
  SamplingParameters sampling_params;
  sampling_params.selected_token_idxes = torch::tensor({0, 1}, torch::kInt32);

  const MtpTopkStatePtr selected =
      mtp_async::select_mtp_topk_state_for_next_step(state, sampling_params);

  EXPECT_EQ(selected.get(), state.get());
}

TEST(MtpTopkInputBuilderTest, MovesNpuStateWithModelInputParams) {
  ModelInputParams params;
  const torch::Tensor topk_indices =
      torch::tensor({{0, 1}, {2, 3}}, torch::kInt32);
  params.mtp_topk_state =
      std::make_shared<npu::model::NpuMtpTopkState>(topk_indices);

  const torch::Device target_device("meta");
  const ModelInputParams converted = params.to(target_device);

  const auto converted_state =
      std::dynamic_pointer_cast<const npu::model::NpuMtpTopkState>(
          converted.mtp_topk_state);
  ASSERT_NE(converted_state, nullptr);
  EXPECT_EQ(converted_state->device(), target_device);
  EXPECT_EQ(converted_state->topk_indices().sizes(), topk_indices.sizes());
  EXPECT_EQ(converted_state->topk_indices().scalar_type(),
            topk_indices.scalar_type());
  EXPECT_TRUE(topk_indices.device().is_cpu());
}

TEST(MtpTopkInputBuilderTest, MovesMluStateWithModelInputParams) {
  ModelInputParams params;
  mlu::model::MluMtpTopkState::LayerStates states;
  states.emplace_back(
      layer::DsaTopkState(torch::tensor({{0, 1}}, torch::kInt32),
                          torch::tensor({10}, torch::kInt32)));
  states.emplace_back(std::nullopt);
  params.mtp_topk_state =
      std::make_shared<mlu::model::MluMtpTopkState>(std::move(states));

  const torch::Device target_device("meta");
  const ModelInputParams converted = params.to(target_device);

  const auto converted_state =
      std::dynamic_pointer_cast<const mlu::model::MluMtpTopkState>(
          converted.mtp_topk_state);
  ASSERT_NE(converted_state, nullptr);
  EXPECT_EQ(converted_state->device(), target_device);
  const auto& converted_layers = converted_state->layer_states();
  ASSERT_EQ(converted_layers.size(), 2);
  ASSERT_TRUE(converted_layers[0].has_value());
  EXPECT_EQ(converted_layers[0]->block_tables().device(), target_device);
  EXPECT_EQ(converted_layers[0]->context_lens().device(), target_device);
  EXPECT_FALSE(converted_layers[1].has_value());
}

}  // namespace
}  // namespace xllm
