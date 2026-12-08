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

#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <tuple>
#include <vector>

#include "kernels/mlu/bangc/include/deepseek_v41.h"
#include "kernels/mlu/piecewise_graph.h"
#include "layers/mlu/deepseek_v41/deepseek_v41_attention.h"
#include "layers/mlu/deepseek_v41/deepseek_v41_attention_utils.h"
#include "layers/mlu/tests_utils.h"

namespace xllm::layer {
namespace {

TEST(DeepseekV41MetadataTest, IdlePrefillShardNeedsNoBlockTables) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  ModelInputParams input;
  input.meta.batch_forward_type = BatchForwardType::PREFILL;
  const auto positions = torch::zeros(
      {1}, torch::TensorOptions().device(device).dtype(torch::kInt32));
  Csa2Context shared;
  deepseek_v41::prepare_metadata(shared, input, positions, /*num_sequences=*/0);
  EXPECT_EQ(shared.num_valid_input_rows.item<int32_t>(), 0);
  EXPECT_TRUE(shared.block_tables.empty());
  EXPECT_FALSE(shared.swa_block_table.defined());
}

TEST(DeepseekV41MetadataTest,
     PositionsDefineChunksAndLogicalRingSurvivesCapacity) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  const auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
  ModelInputParams input;
  input.meta.num_sequences = 4;
  input.attention.host.q_seq_lens = {0, 1, 1, 4, 6};
  // Deliberately use unrelated KV lengths: model positions are authoritative.
  input.attention.host.kv_seq_lens = {0, 999, 999, 1998, 2997};
  input.host_block_tables.set(
      BlockType::SWA, torch::tensor({2, 0, 1}, torch::kInt32).repeat({4, 1}));
  input.host_block_tables.set(
      BlockType::KV, torch::tensor({7, 3}, torch::kInt32).repeat({3, 1}));
  auto positions =
      torch::tensor({383, 1, 2, 3, 0, 0}, ints.dtype(torch::kInt64));
  Csa2Context eager;
  deepseek_v41::prepare_metadata(eager, input, positions, /*num_sequences=*/3);
  ASSERT_EQ(eager.block_tables.size(), 2u);
  const auto expected_eager_kv =
      torch::cat({input.host_block_tables.at(BlockType::KV),
                  torch::zeros({1, 2}, torch::kInt32)},
                 0);
  EXPECT_TRUE(torch::equal(eager.block_tables[1].cpu(), expected_eager_kv));
  Csa2Context shared;
  deepseek_v41::prepare_metadata(shared,
                                 input,
                                 positions,
                                 /*num_sequences=*/3,
                                 /*kv_seq_len_capacity=*/512);
  EXPECT_EQ(shared.num_sequences, 3);
  EXPECT_EQ(shared.host_query_prefix, (std::vector<int32_t>{0, 1, 1, 4, 4}));
  EXPECT_EQ(shared.host_chunk_begins, (std::vector<int32_t>{383, 0, 1, 0}));
  EXPECT_TRUE(torch::equal(shared.query_prefix.cpu(),
                           torch::tensor({0, 1, 1, 4, 4}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(shared.compressed[0].prefix.cpu(),
                           torch::tensor({0, 1, 1, 4, 4}, torch::kInt32)));
  EXPECT_TRUE(torch::equal(shared.compressed[1].prefix.cpu(),
                           torch::tensor({0, 1, 1, 3, 3}, torch::kInt32)));
  EXPECT_EQ(shared.num_valid_input_rows.item<int32_t>(), 4);
  ASSERT_EQ(shared.block_tables.size(), 2u);
  EXPECT_EQ(shared.block_tables[0].size(1), 4);
  // KV columns cover original tokens, independently of the layer's ratio.
  EXPECT_EQ(shared.block_tables[1].size(1), 4);
  auto expected_kv = torch::zeros({4, 4}, torch::kInt32);
  expected_kv.slice(0, 0, 3).slice(1, 0, 2).copy_(
      input.host_block_tables.at(BlockType::KV));
  EXPECT_TRUE(torch::equal(shared.block_tables[1].cpu(), expected_kv));
  EXPECT_EQ(shared.swa_block_table.size(1), 3);
  EXPECT_TRUE(torch::equal(shared.swa_block_table.cpu(),
                           input.host_block_tables.at(BlockType::SWA)));
  const void* table = shared.block_tables[0].data_ptr();
  const void* kv_table = shared.block_tables[1].data_ptr();
  const void* latent = shared.compressed[1].outputs.latent.data_ptr();
  const void* prefix = shared.query_prefix.data_ptr();
  // Changing ring width updates the callback view, while captured compression
  // retains a complete absolute-page mapping at the original address.
  input.host_block_tables.set(
      BlockType::SWA, torch::tensor({1, 2}, torch::kInt32).repeat({4, 1}));
  input.host_block_tables.set(
      BlockType::KV, torch::tensor({5, 9, 4, 6}, torch::kInt32).repeat({3, 1}));
  input.enable_graph = true;
  deepseek_v41::prepare_metadata(shared,
                                 input,
                                 positions,
                                 /*num_sequences=*/0,
                                 /*kv_seq_len_capacity=*/512);
  EXPECT_EQ(shared.num_sequences, 0);
  EXPECT_TRUE(shared.query_prefix.eq(0).all().item<bool>());
  EXPECT_TRUE(shared.compressed[1].prefix.eq(0).all().item<bool>());
  EXPECT_EQ(shared.num_valid_input_rows.item<int32_t>(), 0);
  EXPECT_EQ(shared.swa_block_table.size(1), 2);
  EXPECT_EQ(shared.block_tables[0].data_ptr(), table);
  EXPECT_EQ(shared.block_tables[1].data_ptr(), kv_table);
  expected_kv.slice(0, 0, 3).copy_(input.host_block_tables.at(BlockType::KV));
  EXPECT_TRUE(torch::equal(shared.block_tables[1].cpu(), expected_kv));
  EXPECT_EQ(shared.compressed[1].outputs.latent.data_ptr(), latent);
  EXPECT_EQ(shared.query_prefix.data_ptr(), prefix);
}

TEST(DeepseekV41MetadataTest, EagerPreparesStridedKvTableForScoreSelection) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  const auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
  const auto pages = torch::arange(8, ints).view({2, 4});
  ModelInputParams input;
  input.meta.num_sequences = 2;
  input.attention.host.q_seq_lens = {0, 1, 2};
  input.host_block_tables.set(BlockType::SWA, pages);
  input.host_block_tables.set(BlockType::KV, pages.narrow(/*dim=*/1, 1, 2));
  ASSERT_FALSE(input.host_block_tables.at(BlockType::KV).is_contiguous());
  Csa2Context shared;
  deepseek_v41::prepare_metadata(
      shared, input, torch::zeros({2}, ints), /*num_sequences=*/2);
  const auto& kv = shared.block_tables.at(1);
  EXPECT_TRUE(kv.is_contiguous());
  EXPECT_TRUE(
      torch::equal(kv.cpu(), torch::tensor({{1, 2}, {5, 6}}, torch::kInt32)));
}

TEST(DeepseekV41MetadataTest, CapturedDecodeTracksLiveSwaTableWidth) {
  namespace bangc = kernel::mlu::bangc;
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  const auto bf = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto q = torch::zeros({1, 64, 512}, bf);
  auto current = torch::ones({1, 512}, bf);
  auto cache = torch::zeros({8 * 128, 512}, bf);
  auto sink = torch::zeros({64}, bf.dtype(torch::kFloat32));
  const auto positions = torch::zeros({1}, bf.dtype(torch::kInt32));
  ModelInputParams input;
  input.meta.num_sequences = 1;
  input.meta.batch_forward_type = BatchForwardType::DECODE;
  input.attention.host.q_seq_lens = {0, 1};
  Csa2Context shared;
  const auto prepare =
      [&](int32_t columns, int32_t history_page, int32_t write_page) {
        auto table = torch::full({1, columns}, -1, torch::kInt32);
        table[0][columns - 2] = history_page;
        table[0][columns - 1] = write_page;
        input.host_block_tables.set(BlockType::SWA, table);
        const int32_t position = (columns - 1) * 128;
        positions.fill_(position);
        input.attention.host.kv_seq_lens = {0, position + 1};
        deepseek_v41::prepare_metadata(shared, input, positions, 1, 1048576);
      };
  prepare(256, 2, 3);
  bangc::PagedAttentionMetadata metadata;
  metadata.swa_table = shared.swa_block_table;
  metadata.swa_columns = shared.swa_columns;
  metadata.prefix = shared.query_prefix;
  metadata.begins = shared.chunk_begins;
  metadata.valid_rows = shared.num_valid_input_rows;
  torch_mlu::MLUGraph graph;
  torch::Tensor output;
  torch_mlu::synchronize();
  {
    torch_mlu::mlu::MLUStreamGuard stream(
        torch_mlu::getStreamFromPool(false, 0));
    graph.capture_begin();
    output =
        bangc::fused_paged_sparsed_attention(bangc::PagedAttentionStage::DECODE,
                                             q,
                                             current,
                                             cache,
                                             {},
                                             sink,
                                             metadata,
                                             0);
    graph.capture_end();
  }
  for (const int32_t columns : {257, 8192, 256}) {
    SCOPED_TRACE(columns);
    const int32_t history_page = columns % 3 + 1;
    const int32_t write_page = history_page + 3;
    prepare(columns, history_page, write_page);
    ASSERT_EQ(shared.swa_block_table.data_ptr(), metadata.swa_table.data_ptr());
    ASSERT_EQ(shared.swa_columns.data_ptr(), metadata.swa_columns.data_ptr());
    cache.zero_();
    cache.narrow(0, history_page * 128, 128).fill_(2);
    auto expected_cache = cache.cpu();
    expected_cache[write_page * 128].fill_(1);
    graph.replay();
    torch_mlu::synchronize();
    // Zero Q and sink give each of 127 history rows, current KV and sink equal
    // weight.
    const double expected = (127.0 * 2.0 + 1.0) / 129.0;
    EXPECT_TRUE(
        torch::allclose(output.cpu().to(torch::kFloat32),
                        torch::full({1, 64, 512}, expected, torch::kFloat32),
                        0.008,
                        0.0));
    EXPECT_TRUE(torch::equal(cache.cpu(), expected_cache));
  }
}

TEST(DeepseekV41MetadataTest, HostPositionsKeepQueuedUploadsIndependent) {
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  const auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
  torch_mlu::mlu::MLUStreamGuard stream(
      torch_mlu::getStreamFromPool(false, device.index()));
  ModelInputParams input;
  input.meta.num_sequences = 2;
  input.attention.host.q_seq_lens = {0, 2, 4};
  input.attention.host.kv_seq_lens = {0, 999, 1998};
  input.host_block_tables.set(BlockType::SWA, torch::zeros({2, 2}, ints));
  // Only shape/device come from this tensor when the host positions exist.
  // Poisoned contents catch an accidental device readback, including padding.
  const auto positions = torch::full({4}, -1, ints);
  Csa2Context shared;
  std::vector<torch::Tensor> snapshots;
  snapshots.reserve(3);
  const void* prefix_address = nullptr;
  for (int32_t begin : {1, 5, 9}) {
    input.attention.host.positions =
        torch::tensor({begin, begin + 1}, torch::kInt32);
    deepseek_v41::prepare_metadata(shared,
                                   input,
                                   positions,
                                   /*num_sequences=*/1,
                                   /*kv_seq_len_capacity=*/256);
    snapshots.emplace_back(shared.chunk_begins.clone());
    if (prefix_address == nullptr) {
      prefix_address = shared.query_prefix.data_ptr();
    }
    EXPECT_EQ(shared.query_prefix.data_ptr(), prefix_address);
  }
  // Empty active prefixes are valid even when no host token rows remain.
  input.attention.host.positions = torch::empty({0}, torch::kInt64);
  deepseek_v41::prepare_metadata(shared,
                                 input,
                                 positions,
                                 /*num_sequences=*/0,
                                 /*kv_seq_len_capacity=*/256);
  torch_mlu::synchronize();
  for (int32_t index = 0; index < 3; ++index) {
    EXPECT_TRUE(torch::equal(snapshots[index].cpu(),
                             torch::tensor({1 + index * 4, 0}, torch::kInt32)));
  }
  EXPECT_TRUE(shared.query_prefix.eq(0).all().item<bool>());
  EXPECT_TRUE(shared.compressed[1].prefix.eq(0).all().item<bool>());
  EXPECT_EQ(shared.num_valid_input_rows.item<int32_t>(), 0);
  EXPECT_EQ(shared.query_prefix.data_ptr(), prefix_address);
}

// Constant KV rows and zero queries make the independent attention reference
// an arithmetic mean including one zero-valued sink. Identity output weights
// expose that result through the real layer, without using production helpers.
class DeepseekV41UnifiedAttentionTest
    : public ::testing::TestWithParam<std::tuple<int32_t, int32_t, bool>> {};

TEST_P(DeepseekV41UnifiedAttentionTest,
       ReplayAndWorkloadsMatchIndependentReference) {
  torch::InferenceMode inference;
  const torch::Device device(torch::kPrivateUse1, 0);
  const torch::DeviceGuard guard(device);
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  const auto ints = options.dtype(torch::kInt32);
  const int32_t ratio = std::get<0>(GetParam());
  const int32_t count = std::get<1>(GetParam());
  const bool proposal = std::get<2>(GetParam());
  const int32_t begin = count == 1 ? 0 : 380;
  const int32_t num_valid_input_rows = count + 3;
  const int32_t capacity = num_valid_input_rows + 2;
  ModelArgs args;
  args.hidden_size(5120)
      .n_heads(8)
      .head_dim(512)
      .q_lora_rank(1280)
      .qk_rope_head_dim(64)
      .o_groups(1)
      .o_lora_rank(1024)
      .window_size(128)
      .rms_norm_eps(1e-20)
      .index_topk(4)
      .compress_ratios({ratio, ratio})
      .kv_source_layer_ids({0})
      .num_speculative_tokens(/*value=*/5);
  test::MockProcessGroup group(device);
  ParallelArgs parallel(/*rank=*/0, /*world_size=*/1, &group);
  parallel.tp_group_ = &group;
  DeepseekV41Attention attention(
      ModelContext(parallel, args, QuantArgs(), options),
      /*layer_id=*/1);
  auto wkv = torch::zeros({512, 5120}, options);
  wkv.select(1, 0).fill_(1);
  auto wo_a = torch::zeros({1024, 4096}, options.dtype(torch::kInt8));
  wo_a.slice(0, 0, 8).slice(1, 0, 8).copy_(torch::eye(8, options));
  auto wo_b = torch::zeros({5120, 1024}, options.dtype(torch::kInt8));
  wo_b.slice(0, 0, 8).slice(1, 0, 8).copy_(torch::eye(8, options));
  attention->load_state_dict(StateDict({
      {"wq_a.weight", torch::zeros({1280, 5120}, options)},
      {"wq_b.weight", torch::zeros({4096, 1280}, options)},
      {"wkv.weight", wkv},
      {"q_norm.weight", torch::ones({1280}, options)},
      {"kv_norm.weight", torch::ones({512}, options)},
      {"wo_a.weight_scale", torch::full({1024, 1}, 1.0, options)},
      {"wo_b.weight_scale", torch::full({5120, 1}, 1.0, options)},
      {"wo_a.smooth", torch::ones({4096}, options)},
      {"wo_b.smooth", torch::ones({1024}, options)},
      {"wo_a.weight", wo_a},
      {"wo_b.weight", wo_b},
      {"attn_sink", torch::zeros({8}, options)},
  }));
  const int32_t page_rows = 128 / std::max(1, ratio);
  const auto make_cache = [&]() {
    std::vector<KVCache> caches;
    caches.reserve(2);
    for (int32_t layer = 0; layer < 2; ++layer) {
      DeepSeekV4KVCacheTensors tensors;
      tensors.swa_cache = torch::arange(6 * 128, options.dtype(torch::kFloat32))
                              .remainder(13)
                              .div(8)
                              .view({6, 128, 1, 1})
                              .expand({6, 128, 1, 512})
                              .to(options)
                              .contiguous();
      tensors.key_cache =
          torch::arange(16 * page_rows, options.dtype(torch::kFloat32))
              .remainder(7)
              .div(8)
              .view({16, page_rows, 1, 1})
              .expand({16, page_rows, 1, 512})
              .to(options)
              .contiguous();
      tensors.index_cache = torch::zeros({16, page_rows, 1, 128}, options);
      caches.emplace_back(tensors);
    }
    return caches;
  };
  auto graph_caches = make_cache();
  auto eager_caches = make_cache();
  auto prefill_caches = make_cache();
  const auto original_swa =
      graph_caches[1].get_swa_cache().cpu().view({-1, 512});
  const auto original_main = graph_caches[0].get_k_cache().clone();
  auto hidden = torch::zeros({capacity, 5120}, options);
  hidden.select(1, 0).copy_(
      torch::arange(capacity, ints).remainder(2).mul(2).sub(1));
  auto positions = torch::cat({torch::arange(begin, begin + count, ints),
                               torch::arange(1, 4, ints),
                               torch::zeros({2}, ints)})
                       .to(torch::kInt64);
  auto rope =
      torch::cat({torch::ones({1024, 64}, options.dtype(torch::kFloat32)),
                  torch::zeros({1024, 64}, options.dtype(torch::kFloat32))},
                 1);
  ModelInputParams input;
  input.meta.batch_forward_type = BatchForwardType::DECODE;
  input.is_spec_verify = count > 1 && !proposal;
  input.use_dflash_proposal_attention = proposal;
  input.meta.num_sequences = 3;
  input.meta.q_max_seq_len = count;
  input.meta.kv_max_seq_len = begin + count;
  input.attention.host.q_seq_lens = {0, count, num_valid_input_rows, capacity};
  input.host_block_tables.set(
      BlockType::SWA,
      torch::tensor({2, 0, 1, 5, 3, 4}, torch::kInt32).view({2, 3}));
  input.host_block_tables.set(BlockType::KV,
                              torch::arange(16, torch::kInt32).view({2, 8}));
  Csa2Context graph_shared, eager_shared, prefill_shared;
  const auto prepare = [&](Csa2Context& shared,
                           const ModelInputParams& params,
                           int32_t active,
                           int64_t extent) {
    deepseek_v41::prepare_metadata(shared, params, positions, active, extent);
    deepseek_v41::prepare_workspace(shared, params, args, capacity, options);
    if (!shared.packed_topk.defined()) {
      shared.packed_topk =
          torch::empty({capacity, 4}, options.dtype(torch::kInt32));
    }
    for (int32_t seq = 0; seq < 2; ++seq) {
      const int32_t rows = seq == 0 ? count : 3;
      auto topk = torch::tensor({-1, 0, 1, 2}, options.dtype(torch::kInt64))
                      .repeat({rows, 1});
      if (ratio > 0) {
        auto lengths = torch::floor_divide(
            positions.slice(0,
                            seq == 0 ? 0 : count,
                            seq == 0 ? count : num_valid_input_rows) +
                1,
            ratio);
        topk.masked_fill_(topk >= lengths.unsqueeze(1), -1);
      }
      shared.packed_topk.narrow(0, seq == 0 ? 0 : count, rows).copy_(topk);
    }
  };
  prepare(graph_shared, input, /*active=*/2, /*extent=*/1024);
  prepare(eager_shared, input, /*active=*/2, /*extent=*/0);
  torch::Tensor expected_prefill;
  if (!proposal) {
    ModelInputParams prefill_input = input;
    prefill_input.meta.batch_forward_type = BatchForwardType::CHUNKED_PREFILL;
    prefill_input.is_spec_verify = false;
    prepare(prefill_shared, prefill_input, /*active=*/2, /*extent=*/0);
    expected_prefill = attention
                           ->forward(hidden,
                                     positions,
                                     rope,
                                     prefill_caches,
                                     prefill_input,
                                     prefill_shared)
                           .clone();
  }
  const auto eager =
      attention
          ->forward(hidden, positions, rope, eager_caches, input, eager_shared)
          .clone();
  // Warm up lazy kernels. Capture itself must leave caches unchanged.
  attention->forward(
      hidden, positions, rope, graph_caches, input, graph_shared);
  const auto before_capture = graph_caches[1].get_swa_cache().clone();
  kernel::mlu::PiecewiseGraph graph(/*kv_max_seq_len=*/1024);
  input.enable_graph = true;
  input.graph.eager_context = &graph;
  torch::Tensor actual;
  torch_mlu::synchronize();
  {
    torch_mlu::mlu::MLUStreamGuard stream(
        torch_mlu::getStreamFromPool(false, 0));
    graph.capture_begin(torch_mlu::graph_pool_handle());
    actual = attention->forward(
        hidden, positions, rope, graph_caches, input, graph_shared);
    graph.capture_end();
  }
  torch_mlu::synchronize();
  EXPECT_TRUE(torch::equal(graph_caches[1].get_swa_cache(), before_capture));
  auto reference = torch::zeros({capacity, 5120}, torch::kFloat32);
  auto expected_cache = original_swa.clone();
  const auto main = original_main.cpu().view({-1, 512});
  const auto signs = hidden.cpu().select(1, 0).to(torch::kFloat32);
  const auto table =
      input.host_block_tables.at(BlockType::SWA).accessor<int32_t, 2>();
  for (int32_t seq = 0; seq < 2; ++seq) {
    const int32_t offset = seq == 0 ? 0 : count;
    const int32_t start = seq == 0 ? begin : 1;
    const int32_t rows = seq == 0 ? count : 3;
    const auto selections =
        graph_shared.packed_topk.narrow(0, offset, rows).cpu();
    for (int32_t row = 0; row < rows; ++row) {
      const int32_t position = start + row;
      const int32_t first =
          std::max(0, proposal ? start - 128 : position - 127);
      const int32_t last = proposal ? start + rows - 1 : position;
      float sum = 0;
      int32_t length = last - first + 1;
      for (int32_t token = first; token <= last; ++token) {
        const int32_t physical =
            table[seq][(token / 128) % 3] * 128 + token % 128;
        sum += token >= start ? signs[offset + token - start].item<float>()
                              : original_swa[physical][0].item<float>();
      }
      if (ratio > 0) {
        for (int32_t col = 0; col < 4; ++col) {
          const int64_t logical = selections[row][col].item<int64_t>();
          if (logical < 0) {
            continue;
          }
          sum += main[seq * 8 * page_rows + logical][0].item<float>();
          ++length;
        }
      }
      reference[offset + row].slice(0, 0, 8).fill_(sum / (length + 1));
      const int32_t target =
          table[seq][(position / 128) % 3] * 128 + position % 128;
      if (!proposal) {
        expected_cache[target].fill_(signs[offset + row].item<float>());
      }
    }
  }
  reference = reference.to(torch::kBFloat16).to(torch::kFloat32);
  EXPECT_TRUE(
      torch::allclose(eager.cpu().to(torch::kFloat32), reference, 0.01, 0.01));
  if (!proposal) {
    EXPECT_TRUE(torch::allclose(
        expected_prefill.cpu().to(torch::kFloat32), reference, 0.01, 0.01));
    EXPECT_TRUE(torch::equal(prefill_caches[1].get_swa_cache(),
                             eager_caches[1].get_swa_cache()));
  }
  EXPECT_TRUE(torch::equal(
      eager_caches[1].get_swa_cache().cpu().view({-1, 512}), expected_cache));
  for (int32_t active : {2, 0, 2}) {
    SCOPED_TRACE(active);
    graph_caches[1].get_swa_cache().copy_(original_swa.view({6, 128, 1, 512}));
    prepare(graph_shared, input, active, /*extent=*/1024);
    graph.replay();
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::isfinite(actual).all().item<bool>());
    if (active == 0) {
      EXPECT_TRUE(torch::equal(
          graph_caches[1].get_swa_cache().cpu().view({-1, 512}), original_swa));
      continue;
    }
    EXPECT_TRUE(torch::equal(actual, eager));
    EXPECT_TRUE(torch::equal(graph_caches[1].get_swa_cache(),
                             eager_caches[1].get_swa_cache()));
    EXPECT_TRUE(torch::equal(graph_caches[0].get_k_cache(), original_main));
  }
}

INSTANTIATE_TEST_SUITE_P(RatiosAndChunks,
                         DeepseekV41UnifiedAttentionTest,
                         ::testing::Combine(::testing::Values(0, 1, 2),
                                            ::testing::Values(1, 5, 400),
                                            ::testing::Values(false)));

INSTANTIATE_TEST_SUITE_P(ProposalWindow,
                         DeepseekV41UnifiedAttentionTest,
                         ::testing::Values(std::make_tuple(0, 5, true)));

}  // namespace
}  // namespace xllm::layer
