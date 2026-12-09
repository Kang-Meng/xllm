/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/batch/batch.h"

#include <absl/cleanup/cleanup.h>
#include <absl/time/clock.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/batch/batch_input_builder.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/encoder_result.h"
#include "core/framework/speculative/rejection_sampler.h"
#include "framework/block/block.h"
#include "framework/block/block_manager_impl.h"
#include "framework/block/block_manager_pool.h"
#include "framework/block/block_utils.h"
#include "framework/block/composite_block_manager.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/block/sliding_window_block_manager.h"
#include "framework/config/beam_search_config.h"
#include "framework/config/service_config.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "framework/prefix_cache/block_hasher.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"
#include "framework/tokenizer/tokenizer.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "runtime/forward_shared_memory_manager.h"
#include "util/tensor_helper.h"
#include "util/threadpool.h"
#include "worker.pb.h"

namespace xllm {
namespace {

template <typename T>
bool equal(const torch::Tensor& t, const std::vector<T>& d) {
  auto flatten_t = t.flatten();
  if (flatten_t.size(0) != d.size()) {
    return false;
  }
  for (int i = 0; i < d.size(); i++) {
    if (flatten_t[i].item<T>() != d[i]) {
      return false;
    }
  }
  return true;
}

RawSampleOutput make_raw_sample_output(int64_t token_id,
                                       std::optional<float> logprob,
                                       std::vector<int64_t> top_tokens = {},
                                       std::vector<float> top_logprobs = {},
                                       std::vector<float> embeddings = {}) {
  RawToken raw_token;
  raw_token.id = token_id;
  raw_token.logprob = logprob;
  raw_token.top_tokens = std::move(top_tokens);
  raw_token.top_logprobs = std::move(top_logprobs);
  raw_token.embeddings = std::move(embeddings);

  RawSampleOutput raw_output;
  raw_output.tokens.push_back(std::move(raw_token));
  return raw_output;
}

KVTransferMapping make_mapping(BlockType block_type,
                               const std::vector<uint64_t>& remote_ids) {
  KVTransferMapping mapping;
  mapping.group_id = cache_group_id(block_type);
  mapping.remote_ids = remote_ids;
  return mapping;
}

TransferKVInfo make_info(const std::vector<uint64_t>& remote_ids,
                         BlockType block_type = BlockType::KV) {
  TransferKVInfo info;
  info.request_id = "req_0";
  info.dp_rank = 3;
  info.mappings.emplace_back(make_mapping(block_type, remote_ids));
  return info;
}

const KVTransferMapping& find_mapping(const TransferKVInfo& info,
                                      BlockType block_type) {
  const int32_t group_id = cache_group_id(block_type);
  for (const KVTransferMapping& mapping : info.mappings) {
    if (mapping.group_id == group_id) {
      return mapping;
    }
  }
  ADD_FAILURE() << "Missing mapping for group_id=" << group_id;
  static const KVTransferMapping empty_mapping;
  return empty_mapping;
}

std::vector<uint64_t> block_ids(const std::vector<Block>& blocks) {
  std::vector<uint64_t> ids;
  ids.reserve(blocks.size());
  for (const Block& block : blocks) {
    if (block.is_valid()) {
      ids.emplace_back(static_cast<uint64_t>(block.id()));
    }
  }
  return ids;
}

void expect_mapping(const TransferKVInfo& info,
                    BlockType block_type,
                    const std::vector<uint64_t>& local_ids,
                    const std::vector<uint64_t>& remote_ids) {
  const KVTransferMapping& mapping = find_mapping(info, block_type);
  EXPECT_EQ(mapping.local_ids, local_ids);
  EXPECT_EQ(mapping.remote_ids, remote_ids);
  EXPECT_EQ(info.request_id, "req_0");
  EXPECT_EQ(info.dp_rank, 3);
}

void mount_linear_source_for_test(Sequence& sequence,
                                  Block source,
                                  BlockManagerImpl& manager) {
  const size_t chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const size_t output_index = sequence.kv_cache_tokens_num() / chunk_stride;
  CHECK_GT(output_index, 0u);
  CHECK_EQ(sequence.kv_cache_tokens_num() % chunk_stride, 0u);
  std::vector<Block>* held_blocks =
      sequence.kv_state().mutable_blocks(BlockType::LINEAR);
  Block output =
      held_blocks->empty() ? Block() : std::move(held_blocks->back());
  if (!output.is_valid()) {
    std::vector<Block> allocated = manager.allocate(1);
    CHECK_EQ(allocated.size(), 1u);
    output = std::move(allocated.front());
  }
  std::vector<Block> blocks;
  blocks.reserve(1);
  blocks.emplace_back(std::move(source));
  sequence.kv_state().replace_composite_blocks(
      BlockType::LINEAR, std::move(blocks), 0, 0);
  std::vector<Block> output_blocks;
  output_blocks.reserve(1);
  output_blocks.emplace_back(std::move(output));
  sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(output_blocks));
}

void release_linear_source_for_test(Sequence& sequence) {
  std::vector<Block>* blocks =
      sequence.kv_state().mutable_blocks(BlockType::LINEAR);
  CHECK_GE(blocks->size(), 2u);
  blocks->erase(blocks->begin());
}

Sequence make_basic_sequence(const std::vector<int32_t>& prompt_token_ids,
                             size_t index = 0,
                             std::shared_ptr<RequestTiming> timing = nullptr,
                             std::string request_id = "") {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;

  SequenceParams seq_params;
  seq_params.seq_capacity = prompt_token_ids.size() + 8;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.request_timing = std::move(timing);
  seq_params.request_id = std::move(request_id);

  IncrementalDecoder decoder(/*prompt=*/"",
                             /*num_prompt_tokens=*/prompt_token_ids.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(index,
                  prompt_token_ids,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  seq_params);
}

Sequence make_overlap_sequence(
    const std::vector<int32_t>& prompt_token_ids,
    size_t seq_capacity,
    RequestSamplingParam* sampling_param,
    StoppingChecker* stopping_checker,
    const std::string& request_id = "",
    size_t sequence_index = 0,
    std::shared_ptr<RequestTiming> timing = nullptr) {
  SequenceParams seq_params;
  seq_params.seq_capacity = seq_capacity;
  seq_params.stopping_checker = stopping_checker;
  seq_params.sampling_param = sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = request_id;
  seq_params.request_timing = std::move(timing);

  IncrementalDecoder decoder(/*prompt=*/"",
                             /*num_prompt_tokens=*/prompt_token_ids.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/sequence_index,
                  prompt_token_ids,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  seq_params);
}

class ScopedTransferParallelConfig final {
 public:
  explicit ScopedTransferParallelConfig(int32_t kv_split_size)
      : previous_(ParallelConfig::get_instance()) {
    ParallelConfig::get_instance()
        .cp_size(kv_split_size)
        .tp_size(1)
        .kv_split_size(kv_split_size);
  }

  ~ScopedTransferParallelConfig() {
    ParallelConfig::get_instance() = previous_;
  }

 private:
  ParallelConfig previous_;
};

TransferKVInfo build_transfer_input(const TransferKVInfo& full_info,
                                    Sequence* sequence,
                                    uint32_t num_tokens,
                                    int32_t kv_split_size = 1) {
  ScopedTransferParallelConfig parallel_config(kv_split_size);
  CHECK_GT(sequence->kv_state().current_max_tokens_capacity(), 0u);
  sequence->kv_state().transfer_kv_info() = full_info;
  const std::vector<Sequence*> sequences = {sequence};
  const std::vector<uint32_t> budgets = {num_tokens};
  const std::vector<torch::Tensor> embeddings;
  const std::vector<MMData> mm_data;
  BatchInputBuilder builder(sequences,
                            budgets,
                            embeddings,
                            mm_data,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/0,
                            /*args=*/nullptr,
                            BatchForwardType::PREFILL,
                            /*cp_size=*/kv_split_size);
  const ForwardInput input = builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);
  CHECK_EQ(input.transfer_kv_infos.size(), 1u);
  return input.transfer_kv_infos.front();
}

class ScopedModelImpl final {
 public:
  explicit ScopedModelImpl(std::string model_impl)
      : previous_(ModelConfig::get_instance().model_impl()) {
    ModelConfig::get_instance().model_impl(std::move(model_impl));
  }

  ~ScopedModelImpl() {
    ModelConfig::get_instance().model_impl(std::move(previous_));
  }

 private:
  std::string previous_;
};

class ScopedPrefillChunkStride final {
 public:
  explicit ScopedPrefillChunkStride(int32_t chunk_stride)
      : previous_(SchedulerConfig::get_instance()
                      .max_tokens_per_chunk_for_prefill()) {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(
        chunk_stride);
  }

  ~ScopedPrefillChunkStride() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill(previous_);
  }

 private:
  int32_t previous_;
};

class ScopedScheduleOverlap final {
 public:
  explicit ScopedScheduleOverlap(bool enabled)
      : previous_(SchedulerConfig::get_instance().enable_schedule_overlap()) {
    SchedulerConfig::get_instance().enable_schedule_overlap(enabled);
  }

  ~ScopedScheduleOverlap() {
    SchedulerConfig::get_instance().enable_schedule_overlap(previous_);
  }

 private:
  bool previous_;
};

class ScopedJsonObjectOutput final {
 public:
  explicit ScopedJsonObjectOutput(bool enabled)
      : previous_(ServiceConfig::get_instance().enable_json_object_output()) {
    ServiceConfig::get_instance().enable_json_object_output(enabled);
  }

  ~ScopedJsonObjectOutput() {
    ServiceConfig::get_instance().enable_json_object_output(previous_);
  }

 private:
  bool previous_;
};

}  // namespace

TEST(BatchInputBuilderTest, FirstChunkUsesRemotePrefix) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(2);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(32, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV, std::move(blocks));
  const TransferKVInfo full_info = make_info({100, 101, 102, 103, 104});

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/32);

  expect_mapping(info, BlockType::KV, ids, {100, 101});
  EXPECT_EQ(sequence.kv_state().next_transfer_block_idx(), 2u);
}

TEST(BatchInputBuilderTest, FlatRemoteSharedPrefixUsesTrimmedRemoteMapping) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(5);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(80, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV, std::move(blocks));
  sequence.kv_state().advance_transfer_block_idx(2);

  TransferKVInfo full_info = make_info({102, 103, 104});
  full_info.mappings[0].remote_shared_num = 2;

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/80);

  const std::vector<uint64_t> expected_local(ids.begin() + 2, ids.end());
  expect_mapping(info, BlockType::KV, expected_local, {102, 103, 104});
  EXPECT_EQ(find_mapping(info, BlockType::KV).remote_shared_num, 2u);
  EXPECT_EQ(sequence.kv_state().next_transfer_block_idx(), 5u);
}

TEST(BatchInputBuilderTest, GroupedKvRemoteSharedPrefixUsesFullMapping) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16).block_type(BlockType::KV);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(5);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(80, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV, std::move(blocks));
  sequence.kv_state().advance_transfer_block_idx(2);

  TransferKVInfo full_info = make_info({100, 101, 102, 103, 104});
  full_info.mappings[0].remote_shared_num = 2;
  full_info.mappings.emplace_back(make_mapping(BlockType::SWA, {200, 201}));

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/80);

  const std::vector<uint64_t> expected_local(ids.begin() + 2, ids.end());
  expect_mapping(info, BlockType::KV, expected_local, {102, 103, 104});
  EXPECT_EQ(find_mapping(info, BlockType::KV).remote_shared_num, 2u);
  EXPECT_EQ(sequence.kv_state().next_transfer_block_idx(), 5u);
}

TEST(BatchInputBuilderTest, RemoteSWASentinelsAreNotTransferred) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16).block_type(BlockType::SWA);
  BlockManagerImpl manager(options);
  // SWA does not define token capacity. Keep an incremental group's owner
  // alive until after the Sequence is destroyed.
  BlockManager::Options incremental_options;
  incremental_options.num_blocks(8).kv_block_size(16).block_type(BlockType::KV);
  BlockManagerImpl incremental_manager(incremental_options);
  std::vector<Block> blocks = manager.allocate(4);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(64, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV,
                                 incremental_manager.allocate(4));
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(blocks));

  const uint64_t invalid_id = std::numeric_limits<uint64_t>::max();
  const TransferKVInfo full_info =
      make_info({invalid_id, invalid_id, 102, 103}, BlockType::SWA);

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/64);

  expect_mapping(info, BlockType::SWA, {ids[2], ids[3]}, {102, 103});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            4u);
}

TEST(BatchInputBuilderTest, RemoteCoverageShortageDies) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(3);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(48, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV, std::move(blocks));
  const TransferKVInfo full_info = make_info({100, 101});

  EXPECT_DEATH(
      {
        const TransferKVInfo info =
            build_transfer_input(full_info, &sequence, /*num_tokens=*/48);
        (void)info;
      },
      "remote");
}

TEST(BatchInputBuilderTest, DSV4FirstChunkSlicesFullRemoteAllocation) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16).block_type(BlockType::SWA);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(2);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(32, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(blocks));
  const TransferKVInfo full_info =
      make_info({100, 101, 102, 103}, BlockType::SWA);

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/32);

  expect_mapping(info, BlockType::SWA, ids, {100, 101});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            2u);
}

TEST(BatchInputBuilderTest, DSV4KvSplitMapsOneSourceBlockToTwoDecodeBlocks) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(32).block_type(BlockType::SWA);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(2);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(64, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(blocks));
  const TransferKVInfo full_info =
      make_info({100, 101, 102, 103}, BlockType::SWA);

  const TransferKVInfo info = build_transfer_input(
      full_info, &sequence, /*num_tokens=*/64, /*kv_split_size=*/2);

  expect_mapping(info, BlockType::SWA, ids, {100, 101, 102, 103});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            2u);
}

TEST(BatchInputBuilderTest, DSV4LaterChunkSkipsExpiredSWABlocks) {
  BlockManager::Options incremental_options;
  incremental_options.num_blocks(8).kv_block_size(16).block_type(BlockType::KV);
  BlockManagerImpl incremental_manager(incremental_options);
  BlockManagerOptions swa_options;
  swa_options.num_blocks(8)
      .swa_block_size(16)
      .block_type(BlockType::SWA)
      .enable_prefix_cache(false);
  swa_options.kv_block_size(16).sliding_window_size(16).swa_blocks_per_seq(2);
  SlidingWindowBlockManager swa_manager(swa_options);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(64, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::KV,
                                 incremental_manager.allocate(4));
  auto prior = swa_manager.allocate_for_sequence(&sequence, 48);
  ASSERT_TRUE(prior.has_value());
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(*prior));
  sequence.kv_state().set_kv_cache_tokens_num(48);
  auto tail = swa_manager.allocate_for_sequence(&sequence, 64);
  ASSERT_TRUE(tail.has_value());
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(*tail));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(blocks.size(), 4u);
  ASSERT_FALSE(blocks[0].is_valid());
  ASSERT_FALSE(blocks[1].is_valid());
  ASSERT_TRUE(blocks[2].is_valid());
  ASSERT_TRUE(blocks[3].is_valid());
  // No D-side prefix match: a local 48-token cache hit still requires the
  // available absolute SWA columns. Start at zero to actually test hole skip.
  const TransferKVInfo full_info =
      make_info({100, 101, 102, 103}, BlockType::SWA);
  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/16);
  expect_mapping(info,
                 BlockType::SWA,
                 {static_cast<uint64_t>(blocks[2].id()),
                  static_cast<uint64_t>(blocks[3].id())},
                 {102, 103});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            4u);
}

TEST(BatchInputBuilderTest, DSV4PartialBlockIsRepeatedOnNextChunk) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16).block_type(BlockType::SWA);
  BlockManagerImpl manager(options);
  std::vector<Block> blocks = manager.allocate(3);
  const std::vector<uint64_t> ids = block_ids(blocks);
  Sequence sequence = make_basic_sequence(std::vector<int32_t>(48, 1),
                                          /*index=*/0,
                                          /*timing=*/nullptr,
                                          /*request_id=*/"req_0");
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(blocks));
  const TransferKVInfo full_info = make_info({100, 101, 102}, BlockType::SWA);

  const TransferKVInfo info =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/33);

  expect_mapping(info, BlockType::SWA, ids, {100, 101, 102});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            2u);
  const TransferKVInfo next =
      build_transfer_input(full_info, &sequence, /*num_tokens=*/15);
  expect_mapping(next, BlockType::SWA, {ids[2]}, {102});
  EXPECT_EQ(sequence.kv_state().next_group_transfer_block_idx(BlockType::SWA),
            3u);
}

TEST(BatchInputBuilderTest, DFlash2BlockTablePaddingDoesNotAliasBlockZero) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(128);
  BlockManagerImpl manager(options);
  Sequence first = make_basic_sequence({1});
  Sequence second =
      make_basic_sequence(std::vector<int32_t>(129, 2), /*index=*/1);
  first.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  second.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  std::vector<Sequence*> sequences = {&first, &second};
  std::vector<uint32_t> budgets = {1, 1};
  std::vector<torch::Tensor> embeddings;
  std::vector<MMData> mm_data;
  BatchInputBuilder builder(sequences,
                            budgets,
                            embeddings,
                            mm_data,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/0,
                            /*args=*/nullptr,
                            BatchForwardType::PREFILL,
                            /*cp_size=*/1,
                            /*thread_pool=*/nullptr,
                            /*commit_sequence_state=*/true,
                            /*speculative_algorithm=*/"dflash2");
  const ForwardInput input = builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);
  const auto& table = input.input_params.attention.host.block_tables;
  ASSERT_EQ(table.size(0), 2);
  ASSERT_EQ(table.size(1), 2);
  EXPECT_GE(table[0][0].item<int32_t>(), 0);
  EXPECT_EQ(table[0][1].item<int32_t>(), -1);
  EXPECT_GE(table[1][1].item<int32_t>(), 0);
}

TEST(BatchInputBuilderTest, RecordsPrefillStageBeforeAdvancingKvCount) {
  BlockManager::Options options;
  options.num_blocks(4).kv_block_size(4);
  BlockManagerImpl manager(options);

  Sequence full_prefill = make_basic_sequence({1, 2, 3, 4});
  full_prefill.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Sequence final_chunk =
      make_basic_sequence({5, 6, 7, 8, 9, 10, 11, 12}, /*index=*/1);
  final_chunk.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  final_chunk.kv_state().incr_kv_cache_tokens_num(/*size=*/4);

  ASSERT_TRUE(full_prefill.is_prefill_stage());
  ASSERT_TRUE(final_chunk.is_prefill_stage());
  std::vector<Sequence*> sequences = {&full_prefill, &final_chunk};
  std::vector<uint32_t> allowed_max_tokens = {4, 4};
  std::vector<torch::Tensor> input_embeddings;
  std::vector<MMData> mm_data;
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings,
                            mm_data,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/0,
                            /*args=*/nullptr,
                            BatchForwardType::PREFILL);

  ForwardInput input = builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);

  EXPECT_FALSE(full_prefill.is_prefill_stage());
  EXPECT_FALSE(final_chunk.is_prefill_stage());
  EXPECT_EQ(input.input_params.execution_batch.num_scheduled_tokens,
            (std::vector<int32_t>{4, 4}));
  EXPECT_EQ(input.input_params.execution_batch.num_computed_tokens,
            (std::vector<int32_t>{0, 4}));
  EXPECT_EQ(input.input_params.execution_batch.is_prefilling,
            (std::vector<uint8_t>{1, 1}));
}

TEST(BatchInputBuilderTest, V41EngramRejectsHistoryBeyondRequestTokens) {
  BlockManager::Options options;
  options.num_blocks(4).kv_block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({11, 12, 13, 14});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  sequence.kv_state().set_kv_cache_tokens_num(5);
  ModelArgs args;
  args.model_type("deepseek_v41")
      .engram_layer_ids({1})
      .engram_max_ngram_size(3);
  const std::vector<Sequence*> sequences{&sequence};
  const std::vector<uint32_t> budgets{1};
  const std::vector<torch::Tensor> embeddings;
  BatchInputBuilder builder(sequences,
                            budgets,
                            embeddings,
                            {},
                            nullptr,
                            0,
                            &args,
                            BatchForwardType::PREFILL);
  EXPECT_DEATH(builder.build_forward_input(1, 0),
               "n_kv_cache_tokens.*n_tokens");
}

TEST(BatchInputBuilderTest, V41EngramHistoryComesFromRequestBeforeKvAdvance) {
  for (const bool engram_enabled : {false, true}) {
    BlockManager::Options options;
    options.num_blocks(4).kv_block_size(4);
    BlockManagerImpl manager(options);
    Sequence cold = make_basic_sequence({11, 12, 13, 14});
    cold.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
    Sequence restored =
        make_basic_sequence({21, 22, 23, 24, 25, 26, 27, 28}, 1);
    restored.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
    restored.kv_state().incr_kv_cache_tokens_num(4);
    ModelArgs args;
    args.model_type("deepseek_v41")
        .engram_layer_ids(engram_enabled ? std::vector<int32_t>{1}
                                         : std::vector<int32_t>{})
        .engram_max_ngram_size(3);
    std::vector<Sequence*> sequences = {&cold, &restored};
    std::vector<uint32_t> budgets = {4, 4};
    BatchInputBuilder builder(sequences,
                              budgets,
                              {},
                              {},
                              nullptr,
                              0,
                              &args,
                              BatchForwardType::PREFILL);
    const ForwardInput input = builder.build_forward_input(1, 0);
    EXPECT_EQ(input.input_params.embedding.engram_lookback_token_ids,
              engram_enabled ? (std::vector<int32_t>{-1, -1, 24, 23})
                             : std::vector<int32_t>{});
    EXPECT_EQ(input.input_params.to(torch::Device(torch::kCPU))
                  .embedding.engram_lookback_token_ids,
              input.input_params.embedding.engram_lookback_token_ids);
  }
}

TEST(BatchInputBuilderTest, MultithreadedBuildMatchesSingleThreaded) {
  // The builder only parallelizes batches with at least thread-pool-size
  // sequences and 65536 query tokens, so build a prefill batch above both.
  constexpr int32_t kNumSequences = 4;
  constexpr int32_t kNumTokens = 20480;
  constexpr int32_t kCachedTokensStep = 1024;
  constexpr int32_t kBlockSize = 128;
  const std::vector<int32_t> token_ids(kNumTokens, /*value=*/7);

  auto build_input = [&](ThreadPool* thread_pool) {
    BlockManager::Options options;
    options.num_blocks(kNumSequences * kNumTokens / kBlockSize + 1)
        .kv_block_size(kBlockSize);
    BlockManagerImpl manager(options);

    std::vector<Sequence> sequences;
    sequences.reserve(kNumSequences);
    std::vector<Sequence*> sequence_ptrs;
    sequence_ptrs.reserve(kNumSequences);
    std::vector<uint32_t> allowed_max_tokens;
    allowed_max_tokens.reserve(kNumSequences);
    for (int32_t i = 0; i < kNumSequences; ++i) {
      Sequence& sequence =
          sequences.emplace_back(make_basic_sequence(token_ids, i));
      sequence.kv_state().add_blocks(BlockType::KV,
                                     manager.allocate(kNumTokens / kBlockSize));
      const int32_t cached_tokens = i * kCachedTokensStep;
      sequence.kv_state().incr_kv_cache_tokens_num(cached_tokens);
      sequence_ptrs.emplace_back(&sequence);
      allowed_max_tokens.emplace_back(kNumTokens - cached_tokens);
    }

    ModelArgs args;
    args.model_type("deepseek_v41")
        .engram_layer_ids({1})
        .engram_max_ngram_size(3);
    std::vector<torch::Tensor> input_embeddings;
    std::vector<MMData> mm_data;
    BatchInputBuilder builder(sequence_ptrs,
                              allowed_max_tokens,
                              input_embeddings,
                              mm_data,
                              /*swap_block_transfer_infos=*/nullptr,
                              /*batch_id=*/0,
                              /*args=*/&args,
                              BatchForwardType::PREFILL,
                              /*cp_size=*/1,
                              thread_pool);
    return builder.build_forward_input(/*num_decoding_tokens=*/1,
                                       /*min_decoding_batch_size=*/0);
  };

  ThreadPool thread_pool(/*num_threads=*/2);
  const ForwardInput single = build_input(/*thread_pool=*/nullptr);
  const ForwardInput multi = build_input(&thread_pool);

  const auto& single_params = single.input_params;
  const auto& multi_params = multi.input_params;
  EXPECT_EQ(multi_params.attention.host.kv_cache_tokens_nums,
            (std::vector<int32_t>{0, 1024, 2048, 3072}));
  EXPECT_EQ(multi_params.attention.host.kv_cache_tokens_nums,
            single_params.attention.host.kv_cache_tokens_nums);
  EXPECT_TRUE(
      torch::equal(multi_params.attention.device.kv_cache_tokens_nums,
                   single_params.attention.device.kv_cache_tokens_nums));
  EXPECT_EQ(multi_params.attention.host.q_seq_lens,
            single_params.attention.host.q_seq_lens);
  EXPECT_EQ(multi_params.attention.host.kv_seq_lens,
            single_params.attention.host.kv_seq_lens);
  EXPECT_EQ(multi_params.execution_batch.num_scheduled_tokens,
            single_params.execution_batch.num_scheduled_tokens);
  EXPECT_EQ(multi_params.execution_batch.num_computed_tokens,
            single_params.execution_batch.num_computed_tokens);
  EXPECT_EQ(multi_params.embedding.linear_state_ids,
            single_params.embedding.linear_state_ids);
  EXPECT_EQ(multi_params.embedding.engram_lookback_token_ids,
            (std::vector<int32_t>{-1, -1, 7, 7, 7, 7, 7, 7}));
  EXPECT_EQ(multi_params.embedding.engram_lookback_token_ids,
            single_params.embedding.engram_lookback_token_ids);
  EXPECT_TRUE(torch::equal(multi.token_ids, single.token_ids));
  EXPECT_TRUE(torch::equal(multi.positions, single.positions));
}

namespace {

class ImmediateHostEngine final : public Engine {
 public:
  ForwardOutput step(std::vector<Batch>& /*batch*/) override { return {}; }
  void update_last_step_result(std::vector<Batch>& /*batch*/) override {}
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }
  HostTransferDispatch transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const RoutedTransferBatch& batch) override {
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(
        folly::makeSemiFuture(static_cast<uint32_t>(batch.total_blocks())));
    return {1, std::move(results)};
  }
  void transfer_kv_blocks(uint32_t dp_rank,
                          uint64_t batch_id,
                          const RoutedTransferBatch& batch) override {
    EXPECT_EQ(dp_rank, 0U);
    EXPECT_EQ(batch.total_blocks(), 1U);
    load_batch_id_ = batch_id;
  }
  uint64_t load_batch_id_ = 0;
};

class HostRestoreInputTest : public ::testing::TestWithParam<bool> {};

TEST_P(HostRestoreInputTest,
       CarriesRestoreRequirementFromHostHitThroughTransport) {
  ImmediateHostEngine engine;
  BlockManagerPool::Options options;
  options.num_blocks(8)
      .host_num_blocks(16)
      .kv_block_size(4)
      .enable_prefix_cache(true)
      .enable_host_offload(true);
  HierarchyBlockManagerPool pool(options, &engine);
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
  Sequence source = make_basic_sequence(tokens);
  ASSERT_TRUE(pool.allocate(&source, /*num_tokens=*/4));
  source.kv_state().set_kv_cache_tokens_num(4);
  pool.deallocate(&source);
  pool.transfer_blocks();
  pool.BlockManagerPool::reset_prefix_cache();

  Sequence restored = make_basic_sequence(tokens);
  pool.allocate_shared(&restored);
  ASSERT_EQ(restored.host_kv_state().kv_cache_tokens_num(), 4u);
  ASSERT_TRUE(pool.allocate(&restored, /*num_tokens=*/5));
  std::vector<Batch> batches(1);
  batches.front().add(&restored);
  pool.transfer_blocks(batches);
  EXPECT_NE(engine.load_batch_id_, 0U);
  auto build_input = [&]() {
    if (GetParam()) {
      return batches.front().prepare_forward_input(ModelArgs(),
                                                   /*thread_pool=*/nullptr);
    }
    return batches.front().prepare_forward_input(
        /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  };
  ForwardInput input = build_input();
  EXPECT_EQ(input.input_params.meta.batch_id, engine.load_batch_id_);
  EXPECT_TRUE(input.input_params.meta.requires_host_restore);
  ForwardInput copied = input;
  EXPECT_TRUE(copied.input_params.meta.requires_host_restore);
  ForwardInput converted =
      input.to(torch::Device(torch::kCPU), torch::kFloat32);
  EXPECT_TRUE(converted.input_params.meta.requires_host_restore);

  proto::PackedForwardInput packed;
  ASSERT_TRUE(forward_input_to_packed_proto(input, &packed));
  ForwardInput lazy_input;
  packed_proto_to_forward_input(
      packed, lazy_input, torch::Device(torch::kCPU), nullptr);
  ForwardInput unpacked;
  ASSERT_TRUE(detail::unpack_from_input_host_buffer(
      lazy_input,
      torch::Device(torch::kCPU),
      torch::kFloat32,
      unpacked,
      /*materialize_device_buffer=*/false));
  EXPECT_EQ(unpacked.input_params.meta.batch_id, engine.load_batch_id_);
  EXPECT_TRUE(unpacked.input_params.meta.requires_host_restore);

  const std::string name = ForwardSharedMemoryManager::create_unique_name(
      "host_restore_input", /*dp_group=*/0, ForwardType::RAW_INPUT, /*rank=*/0);
  bool creator = false;
  ForwardSharedMemoryManager writer(
      name, 1 << 20, creator, ForwardType::RAW_INPUT);
  bool reader_creator = false;
  ForwardSharedMemoryManager reader(
      name, 1 << 20, reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer.input_write(input));
  ForwardInput round_trip;
  ASSERT_TRUE(reader.input_read(round_trip, torch::Device(torch::kCPU)));
  EXPECT_EQ(round_trip.input_params.meta.batch_id, engine.load_batch_id_);
  EXPECT_TRUE(round_trip.input_params.meta.requires_host_restore);

  restored.append_token(Token(/*id=*/6));
  batches.clear();
  batches.emplace_back();
  batches.front().add(&restored);
  ForwardInput next = build_input();
  EXPECT_FALSE(next.input_params.meta.requires_host_restore);
  ASSERT_TRUE(writer.input_write(next));
  ASSERT_TRUE(reader.input_read(round_trip, torch::Device(torch::kCPU)));
  EXPECT_FALSE(round_trip.input_params.meta.requires_host_restore);
  pool.deallocate(&restored);
}

INSTANTIATE_TEST_SUITE_P(Builders, HostRestoreInputTest, ::testing::Bool());

}  // namespace

TEST(BatchTest, ProcessSampleOutputStoresMtpBootstrapEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  auto timing = std::make_shared<RequestTiming>();
  Sequence sequence = make_basic_sequence({1, 2, 3}, /*index=*/0, timing);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch(&sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  SampleOutput output;
  output.next_tokens = torch::tensor({42}, torch::kInt);
  output.embeddings = torch::tensor({{3.0f, 4.0f}});

  batch.process_sample_output(output, /*replace_fake_token=*/false);
  EXPECT_TRUE(timing->has_generated_token());

  torch::Tensor stored = sequence.get_mtp_bootstrap_embedding();
  ASSERT_TRUE(stored.defined());
  EXPECT_TRUE(torch::equal(stored, output.embeddings[0]));

  output.embeddings.fill_(9.0f);
  EXPECT_TRUE(torch::equal(sequence.get_mtp_bootstrap_embedding(),
                           torch::tensor({3.0f, 4.0f})));
}

TEST(BatchTest, ProcessRawOutputStoresMtpBootstrapEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch(&sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(
      42, std::nullopt, {}, {}, /*embeddings=*/{3.0f, 4.0f}));

  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  torch::Tensor stored = sequence.get_mtp_bootstrap_embedding();
  ASSERT_TRUE(stored.defined());
  EXPECT_TRUE(torch::equal(stored, torch::tensor({3.0f, 4.0f})));
}

TEST(BatchTest, FailsDecodeSequenceWithMissingSample) {
  BlockManager::Options options;
  options.num_blocks(/*value=*/8).kv_block_size(/*value=*/4);
  BlockManagerImpl manager(options);
  Sequence failed = make_basic_sequence(/*prompt_token_ids=*/{1, 2});
  Sequence healthy = make_basic_sequence(/*prompt_token_ids=*/{3, 4});
  failed.kv_state().add_blocks(/*type=*/BlockType::KV,
                               manager.allocate(/*num_blocks=*/1));
  healthy.kv_state().add_blocks(/*type=*/BlockType::KV,
                                manager.allocate(/*num_blocks=*/1));
  failed.kv_state().set_kv_cache_tokens_num(failed.num_tokens());
  healthy.kv_state().set_kv_cache_tokens_num(healthy.num_tokens());
  failed.append_token(Token(/*id=*/5));
  healthy.append_token(Token(/*id=*/6));

  Batch batch({&failed, &healthy});
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/2, /*min_decoding_batch_size=*/0, ModelArgs());

  RawForwardOutput output;
  output.outputs = {{}, make_raw_sample_output(/*token_id=*/7, std::nullopt)};
  batch.process_sample_output(output, /*replace_fake_token=*/false);

  EXPECT_TRUE(failed.finished());
  ASSERT_TRUE(failed.error_status().has_value());
  EXPECT_EQ(failed.error_status()->code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ(healthy.tokens().back(), 7);
  EXPECT_EQ(healthy.num_need_compute_tokens(), 1);
}

TEST(BatchTest, ProcessRawOutputAccumulatesRequestSpeculativeStats) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(8);
  std::shared_ptr<SpeculativeTokenStats> request_stats =
      std::make_shared<SpeculativeTokenStats>();
  std::shared_ptr<RequestSpeculativeMetrics> response_stats =
      std::make_shared<RequestSpeculativeMetrics>(/*num_spec_tokens=*/5,
                                                  /*detailed=*/true);

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.speculative_token_stats = request_stats;
  seq_params.speculative_metrics = response_stats;
  seq_params.request_timing = std::make_shared<RequestTiming>();
  const RequestTiming::TimePoint scheduled_at = RequestTiming::Clock::now();
  seq_params.request_timing->record_scheduled(scheduled_at);

  IncrementalDecoder decoder("", 1, false, false);
  Sequence first(/*index=*/0,
                 /*prompt_token_ids=*/{10},
                 torch::Tensor(),
                 MMData(),
                 decoder,
                 seq_params);
  Sequence second(first, /*index=*/1);
  first.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  second.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&first, &second});
  batch.set_batch_id();
  first.record_step({.batch_id = batch.batch_id()});
  second.record_step({.batch_id = batch.batch_id()});
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(101, std::nullopt));
  raw_output.outputs.back().speculative_token_stats =
      SpeculativeTokenStats{2, 5};
  raw_output.outputs.push_back(make_raw_sample_output(202, std::nullopt));
  raw_output.outputs.back().speculative_token_stats =
      SpeculativeTokenStats{1, 3};
  const RequestTiming::TimePoint before = RequestTiming::Clock::now();
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);
  const RequestTiming::TimePoint after = RequestTiming::Clock::now();
  const auto sample = seq_params.request_timing->snapshot();
  ASSERT_TRUE(sample.prefill_time.milliseconds.has_value());
  EXPECT_GE(*sample.prefill_time.milliseconds,
            (std::chrono::duration<double, std::milli>(before - scheduled_at)
                 .count()));
  EXPECT_LE(*sample.prefill_time.milliseconds,
            (std::chrono::duration<double, std::milli>(after - scheduled_at)
                 .count()));
  EXPECT_EQ(sample.decode_time.milliseconds, 0.0);

  const auto first_steps = first.snapshot_step_history().steps;
  const auto second_steps = second.snapshot_step_history().steps;
  ASSERT_EQ(first_steps.size(), 1u);
  ASSERT_EQ(second_steps.size(), 1u);
  EXPECT_EQ(first_steps.front().speculative_accepted, 2);
  EXPECT_EQ(first_steps.front().speculative_proposed, 5);
  EXPECT_EQ(second_steps.front().speculative_accepted, 1);
  EXPECT_EQ(second_steps.front().speculative_proposed, 3);
  EXPECT_EQ(request_stats->accepted_tokens, 3);
  EXPECT_EQ(request_stats->proposed_tokens, 8);
  const RequestSpeculativeMetricsSnapshot snapshot = response_stats->snapshot();
  EXPECT_EQ(snapshot.acceptance_histogram,
            (std::vector<int64_t>{0, 1, 1, 0, 0, 0}));
  EXPECT_EQ(snapshot.per_step_accepted, (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(snapshot.per_step_drafted, (std::vector<int64_t>{5, 3}));
  EXPECT_EQ(snapshot.per_step_verified, (std::vector<int64_t>{5, 3}));

  Batch absent_stats_batch({&first, &second});
  (void)absent_stats_batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  RawForwardOutput absent_stats;
  absent_stats.outputs.push_back(make_raw_sample_output(103, std::nullopt));
  absent_stats.outputs.push_back(make_raw_sample_output(204, std::nullopt));
  absent_stats_batch.process_sample_output(absent_stats,
                                           /*replace_fake_token=*/false);
  const RequestSpeculativeMetricsSnapshot after_absent =
      response_stats->snapshot();
  EXPECT_EQ(after_absent.num_spec_steps, snapshot.num_spec_steps);
  EXPECT_EQ(after_absent.acceptance_histogram, snapshot.acceptance_histogram);

  Batch zero_verify_batch({&first, &second});
  (void)zero_verify_batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  RawForwardOutput zero_verify;
  zero_verify.outputs.push_back(make_raw_sample_output(105, std::nullopt));
  zero_verify.outputs.back().speculative_token_stats =
      SpeculativeTokenStats{0, 0};
  zero_verify.outputs.push_back(make_raw_sample_output(206, std::nullopt));
  zero_verify_batch.process_sample_output(zero_verify,
                                          /*replace_fake_token=*/false);
  const RequestSpeculativeMetricsSnapshot after_zero =
      response_stats->snapshot();
  EXPECT_EQ(after_zero.num_spec_steps, snapshot.num_spec_steps + 1);
  EXPECT_EQ(after_zero.acceptance_histogram.front(),
            snapshot.acceptance_histogram.front() + 1);
  ASSERT_FALSE(after_zero.per_step_accepted.empty());
  EXPECT_EQ(after_zero.per_step_accepted.back(), 0);
}

TEST(SequenceTest, JsonObjectCommitAdvancesGrammarOnce) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.request_id = "req-valid-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  const size_t original_num_tokens = sequence.num_tokens();

  sequence.append_token(Token(/*id=*/0));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens + 1);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 0);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2u);
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->snapshot().token_ids, std::vector<int32_t>({0}));
}

TEST(SequenceTest, JsonObjectOverlapCommitAdvancesGrammarOnce) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = "req-valid-overlap-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());

  sequence.append_token(Token(/*id=*/-1));
  const size_t placeholder_num_tokens = sequence.num_tokens();
  const JsonObjectGrammarState* placeholder_state =
      sequence.json_object_state();
  ASSERT_NE(placeholder_state, nullptr);
  EXPECT_TRUE(placeholder_state->snapshot().token_ids.empty());

  sequence.update_last_step_token(Token(/*id=*/0), /*token_offset=*/0);

  EXPECT_EQ(sequence.num_tokens(), placeholder_num_tokens);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], 0);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2u);
  const JsonObjectGrammarState* committed_state = sequence.json_object_state();
  ASSERT_NE(committed_state, nullptr);
  EXPECT_EQ(committed_state->snapshot().token_ids, std::vector<int32_t>({0}));
}

TEST(SequenceTest, RestoresJsonObjectStateForBeamCandidate) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", " {", "\"a\"", ":", "1"},
          std::unordered_set<int32_t>{});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.request_id = "req-beam-restore";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(/*id=*/0));

  JsonObjectGrammarSnapshot candidate_snapshot =
      sequence.json_object_state()->snapshot();
  candidate_snapshot.token_ids.back() = 1;
  ASSERT_TRUE(sequence.restore_json_object_state(candidate_snapshot));
  EXPECT_EQ(sequence.json_object_state()->snapshot().token_ids,
            std::vector<int32_t>({1}));
}

TEST(SequenceTest, JsonObjectCommitMismatchFailsBeforeTokenMutation) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.request_id = "req-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  const size_t original_num_tokens = sequence.num_tokens();

  EXPECT_NO_FATAL_FAILURE(sequence.append_token(Token(/*id=*/1)));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2u);
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->snapshot().token_ids.empty());
}

TEST(SequenceTest, JsonObjectOverlapMismatchKeepsPlaceholderToken) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", ""},
          std::unordered_set<int32_t>{2});

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.enable_schedule_overlap = true;
  seq_params.request_id = "req-overlap-commit";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(/*id=*/-1));
  const size_t original_num_tokens = sequence.num_tokens();

  EXPECT_NO_FATAL_FAILURE(
      sequence.update_last_step_token(Token(/*id=*/1), /*token_offset=*/0));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  EXPECT_EQ(sequence.tokens()[sequence.num_prompt_tokens()], -1);
  // The placeholder append already wrote the cache cursor. A rejected
  // grammar token returns before update_last_step_token moves it again.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2u);
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
  const JsonObjectGrammarState* state = sequence.json_object_state();
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->snapshot().token_ids.empty());
}

TEST(BatchTest, JsonObjectCommitMismatchSkipsRemainingSampleSlotsAndEmbedding) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "x", ""},
          std::unordered_set<int32_t>{2});
  std::vector<SampleSlot> sample_slots;
  SampleSlot first_slot;
  first_slot.request_id = "sample-req";
  first_slot.sample_id = 0;
  first_slot.token_position = 2;
  sample_slots.emplace_back(first_slot);
  SampleSlot second_slot;
  second_slot.request_id = "sample-req";
  second_slot.sample_id = 1;
  second_slot.token_position = 4;
  sample_slots.emplace_back(second_slot);

  SequenceParams seq_params;
  seq_params.seq_capacity = 16;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.request_id = "req-sample-slots";
  seq_params.json_object_grammar = grammar;
  IncrementalDecoder decoder("", 4, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10, 11, 12, 13},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    seq_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  const size_t original_num_tokens = sequence.num_tokens();

  RawForwardOutput raw_output;
  raw_output.outputs = {
      make_raw_sample_output(
          /*token_id=*/1, -0.1f, {}, {}, /*embeddings=*/{3.0f, 4.0f}),
      make_raw_sample_output(/*token_id=*/0, -0.2f)};
  EXPECT_NO_FATAL_FAILURE(
      batch.process_sample_output(raw_output, /*replace_fake_token=*/false));

  EXPECT_EQ(sequence.num_tokens(), original_num_tokens);
  EXPECT_FALSE(sequence.get_mtp_bootstrap_embedding().defined());
  ASSERT_TRUE(sequence.error_status().has_value());
  EXPECT_TRUE(sequence.finished());
}

TEST(BatchTest, KvPushFailureDiscardsFailedMmEmbeddingWithoutRowShift) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  sampling_param.is_embeddings = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams failed_params;
  failed_params.seq_capacity = 8;
  failed_params.stopping_checker = &stopping_checker;
  failed_params.sampling_param = &sampling_param;
  failed_params.request_id = "req-mm-failed";
  SequenceParams healthy_params = failed_params;
  healthy_params.request_id = "req-mm-healthy";

  MMItemVec failed_items = {MMDataItem(MMType::IMAGE)};
  MMItemVec healthy_items = {MMDataItem(MMType::IMAGE)};
  IncrementalDecoder failed_decoder("", 1, false, false);
  Sequence failed(/*index=*/0,
                  /*prompt_token_ids=*/{10},
                  torch::Tensor(),
                  MMData(MMType::IMAGE, failed_items),
                  std::move(failed_decoder),
                  failed_params);
  IncrementalDecoder healthy_decoder("", 1, false, false);
  Sequence healthy(/*index=*/0,
                   /*prompt_token_ids=*/{20},
                   torch::Tensor(),
                   MMData(MMType::IMAGE, healthy_items),
                   std::move(healthy_decoder),
                   healthy_params);
  failed.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  healthy.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch({&failed, &healthy});
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs = {make_raw_sample_output(/*token_id=*/0, std::nullopt),
                        make_raw_sample_output(/*token_id=*/0, std::nullopt)};
  raw_output.outputs[0].mm_embeddings = {torch::tensor({1.0f, 2.0f})};
  raw_output.outputs[1].mm_embeddings = {torch::tensor({3.0f, 4.0f})};
  raw_output.failed_request_ids = {failed.request_id()};
  raw_output.unsafe_request_ids = {failed.request_id()};
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  ASSERT_TRUE(failed.error_status().has_value());
  EXPECT_EQ(failed.error_status()->code(), StatusCode::UNAVAILABLE);
  EXPECT_EQ(failed.error_status()->message(), "KV cache push failed");
  EXPECT_TRUE(failed.kv_push_unsafe());
  EXPECT_FALSE(healthy.kv_push_unsafe());
  EXPECT_TRUE(healthy.finished());
  Tokenizer tokenizer;
  SequenceOutput output = healthy.generate_output(tokenizer);
  ASSERT_TRUE(output.mm_embeddings.has_value());
  ASSERT_EQ(output.mm_embeddings->size(), 1u);
  EXPECT_TRUE(torch::equal(output.mm_embeddings->at(0).embedding,
                           raw_output.outputs[1].mm_embeddings[0]));
}

TEST(BatchTest, KvPushUnsafeMarksCancelledSequence) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams params;
  params.seq_capacity = 8;
  params.stopping_checker = &stopping_checker;
  params.sampling_param = &sampling_param;
  params.request_id = "req-cancelled";
  IncrementalDecoder decoder("", 1, false, false);
  Sequence sequence(/*index=*/0,
                    /*prompt_token_ids=*/{10},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  sequence.set_cancel();

  RawForwardOutput raw_output;
  raw_output.outputs = {make_raw_sample_output(/*token_id=*/0, std::nullopt)};
  raw_output.failed_request_ids = {sequence.request_id()};
  raw_output.unsafe_request_ids = {sequence.request_id()};
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  EXPECT_TRUE(sequence.kv_push_unsafe());
  EXPECT_FALSE(sequence.error_status().has_value());
}

TEST(BatchTest, DecodeForwardInputConsumesMtpBootstrap) {
  BlockManagerPool::Options options;
  options.num_blocks(8).kv_block_size(4).enable_disagg_pd(true);
  options.num_speculative_tokens(1);
  options.kv_block_size(4);
  options.block_pools()[BlockType::KV] = 8;
  options.block_pools()[BlockType::EMBEDDING] = 8;
  BlockManagerPool manager(options);

  Sequence sequence = make_basic_sequence({1, 2, 3});
  ASSERT_TRUE(manager.allocate(&sequence));
  ASSERT_GE(sequence.last_block_id(BlockType::EMBEDDING), 0);
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(Token(42));

  torch::Tensor embedding = torch::tensor({3.0f, 4.0f});
  sequence.update_mtp_bootstrap_embedding(embedding);

  Batch batch(&sequence);
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  const auto& embed_params = forward_input.input_params.embedding;
  EXPECT_EQ(embed_params.mtp_bootstrap_row_idxes, std::vector<int32_t>{0});
  ASSERT_TRUE(embed_params.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(embed_params.mtp_bootstrap_embeddings,
                           embedding.unsqueeze(0)));
  EXPECT_FALSE(sequence.get_mtp_bootstrap_embedding().defined());
}

TEST(BatchTest, DecodeForwardInputMapsSparseMtpBootstrapRows) {
  BlockManagerPool::Options options;
  options.num_blocks(8).kv_block_size(4).enable_disagg_pd(true);
  options.num_speculative_tokens(1);
  options.kv_block_size(4);
  options.block_pools()[BlockType::KV] = 8;
  options.block_pools()[BlockType::EMBEDDING] = 8;
  BlockManagerPool manager(options);

  Sequence first = make_basic_sequence({1, 2, 3});
  ASSERT_TRUE(manager.allocate(&first));
  first.kv_state().set_kv_cache_tokens_num(first.num_prompt_tokens());
  first.append_token(Token(41));

  Sequence second = make_basic_sequence({4, 5, 6});
  ASSERT_TRUE(manager.allocate(&second));
  second.kv_state().set_kv_cache_tokens_num(second.num_prompt_tokens());
  second.append_token(Token(42));

  torch::Tensor embedding = torch::tensor({3.0f, 4.0f});
  second.update_mtp_bootstrap_embedding(embedding);

  Batch batch({&first, &second});
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());

  const auto& embed_params = forward_input.input_params.embedding;
  EXPECT_EQ(embed_params.mtp_bootstrap_row_idxes, std::vector<int32_t>{1});
  ASSERT_TRUE(embed_params.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(embed_params.mtp_bootstrap_embeddings,
                           embedding.unsqueeze(0)));
}

TEST(BatchTest, Basic) {
  // use init device to trigger the loading of torch backend for different
  // devices
  //  since the allocation of pinnned memory on cpu is still backend-dependent.
  torch::Device device(Platform::type_torch(), 0);
  const uint32_t n_blocks = 20;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.frequency_penalty = 0.1;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  const size_t capacity = 100;
  SequenceParams seq_params;
  seq_params.seq_capacity = capacity;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;

  const auto make_sequence = [&](std::vector<int32_t> tokens,
                                 size_t index,
                                 size_t num_blocks) {
    const size_t prompt_size = tokens.size();
    Sequence sequence(index,
                      tokens,
                      torch::Tensor(),
                      MMData(),
                      IncrementalDecoder("", prompt_size, false, false),
                      seq_params);
    sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(num_blocks));
    return sequence;
  };
  Sequence seq1 = make_sequence({1, 3, 5, 7, 5, 4, 3, 2, 1}, 0, 3);
  Sequence seq2 = make_sequence({2, 4, 6, 8, 6, 4, 2}, 1, 4);
  seq2.kv_state().incr_kv_cache_tokens_num(7);
  seq2.append_token(100);
  Sequence seq3 =
      make_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19}, 2, 5);
  seq3.kv_state().incr_kv_cache_tokens_num(15);
  seq3.append_token(200);
  Sequence seq4 = make_sequence({1, 3, 5, 7, 5, 4, 3, 2, 1}, 3, 3);
  seq4.kv_state().incr_kv_cache_tokens_num(4);
  const Slice<Block> first_blocks = seq1.kv_state().blocks(BlockType::KV);
  const Slice<Block> second_blocks = seq2.kv_state().blocks(BlockType::KV);
  const Slice<Block> third_blocks = seq3.kv_state().blocks(BlockType::KV);
  const Slice<Block> fourth_blocks = seq4.kv_state().blocks(BlockType::KV);
  Batch batch({&seq1, &seq2, &seq3});
  // allowed chunk size 4
  batch.add(&seq4, 4);
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  // check num tokens in kv cache
  EXPECT_EQ(seq1.kv_state().kv_cache_tokens_num(), 9);
  EXPECT_EQ(seq2.kv_state().kv_cache_tokens_num(), 8);
  EXPECT_EQ(seq3.kv_state().kv_cache_tokens_num(), 16);
  EXPECT_EQ(seq4.kv_state().kv_cache_tokens_num(), 8);

  // clang-format off
  // check the flatten token ids
  const std::vector<int32_t> expcted_tokens = {
      /*seq1*/ 1, 3, 5, 7, 5, 4, 3, 2, 1, 
      /*seq2*/ 100, 
      /*seq3*/ 200,
      /*seq4*/ 5, 4, 3, 2};
  EXPECT_TRUE(equal(forward_input.token_ids, expcted_tokens));

  // check the flatten positions
  const std::vector<int32_t> expected_pos = {
    /*seq1*/ 0, 1, 2, 3, 4, 5, 6, 7, 8,
    /*seq2*/ 7, 
    /*seq3*/ 15,
    /*seq4*/ 4, 5, 6, 7};
  EXPECT_TRUE(equal(forward_input.positions, expected_pos));

  // check the input parameters
  const ModelInputParams& input_params = forward_input.input_params;
  EXPECT_TRUE(input_params.meta.batch_forward_type.is_mixed());
  EXPECT_EQ(input_params.meta.num_sequences, 4);
  EXPECT_EQ(input_params.meta.q_max_seq_len, 9);
  EXPECT_EQ(input_params.meta.kv_max_seq_len, 16);
  EXPECT_EQ(input_params.embedding.embedding_ids, std::vector<int32_t>({-1, -1, -1}));
  EXPECT_EQ(input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1, -1, -1}));

#if defined(USE_NPU)
  const std::vector<int32_t> q_seq_lens = {9, 1, 1, 4};
#else
  const std::vector<int32_t> q_seq_lens = {0, 9, 10, 11, 15};
#endif
  EXPECT_TRUE(equal(input_params.attention.device.q_seq_lens, q_seq_lens));

//  seq4's kv_seq_len = q_len + num_cached_tokens (q_len<=max_allowed_tokens)
#if defined(USE_NPU)
  const std::vector<int32_t> kv_seq_lens = {9, 8, 16, 8};
#else
  const std::vector<int32_t> kv_seq_lens = {0, 9, 17, 33, 41};
#endif
  EXPECT_TRUE(equal(input_params.attention.device.kv_seq_lens, kv_seq_lens));

  const std::vector<int32_t> new_cache_slots = {
      first_blocks[0].id() * 4, first_blocks[0].id() * 4 + 1,
      first_blocks[0].id() * 4 + 2, first_blocks[0].id() * 4 + 3,
      first_blocks[1].id() * 4, first_blocks[1].id() * 4 + 1,
      first_blocks[1].id() * 4 + 2, first_blocks[1].id() * 4 + 3,
      first_blocks[2].id() * 4,
      second_blocks[1].id() * 4 + 3,
      third_blocks[3].id() * 4 + 3,
      fourth_blocks[1].id() * 4, fourth_blocks[1].id() * 4 + 1,
      fourth_blocks[1].id() * 4 + 2, fourth_blocks[1].id() * 4 + 3};
  EXPECT_TRUE(equal(input_params.attention.device.new_cache_slots, new_cache_slots));
  const std::vector<int32_t> block_tables = {
      first_blocks[0].id(), first_blocks[1].id(), first_blocks[2].id(), 0, 0,
      second_blocks[0].id(), second_blocks[1].id(), second_blocks[2].id(), second_blocks[3].id(), 0,
      third_blocks[0].id(), third_blocks[1].id(), third_blocks[2].id(), third_blocks[3].id(), third_blocks[4].id(),
      fourth_blocks[0].id(), fourth_blocks[1].id(), fourth_blocks[2].id(), 0, 0};
  EXPECT_TRUE(equal(input_params.attention.device.block_tables, block_tables));
  const auto& sampling_params = forward_input.sampling_params;
  const std::vector<int32_t> token_ids_lens = {6, 5, 16};
  EXPECT_TRUE(equal(sampling_params.unique_token_ids_lens, token_ids_lens));

  // The model's output hidden_states shape is [num_tokens, hidden_size].
  // selected_token_idxes is used to select the required corresponding token's hidden_state from it, perform logits calculation, and obtain the probability that the token belongs to each class.
  // The logits_processor's output logits shape is [num_selected_tokens, vocab_size]. sample_idxes is used to select the required token's corresponding logits from it.
  // Generally, num_selected_tokens equals num_sample_tokens.
  const std::vector<int32_t> expected_selected_token_idxes = {8,9,10};
  // seq4 has no sampling parameters
  EXPECT_EQ(sampling_params.selected_token_idxes.size(0), batch.size()-1);
  EXPECT_TRUE(equal(sampling_params.selected_token_idxes, expected_selected_token_idxes));
  const std::vector<int32_t> expected_sample_idxes = {0,1,2};
  EXPECT_TRUE(equal(sampling_params.sample_idxes, expected_sample_idxes));

  // clang-format on
}

TEST(BatchTest, SampleRequestInjectsAllMatchedSlots) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  const size_t capacity = 32;
  std::vector<SampleSlot> sample_slots;

  SampleSlot first_slot;
  first_slot.request_id = "sample-req";
  first_slot.sample_id = 0;
  first_slot.token_position = 2;
  sample_slots.push_back(first_slot);

  SampleSlot second_slot;
  second_slot.request_id = "sample-req";
  second_slot.sample_id = 1;
  second_slot.token_position = 5;
  sample_slots.push_back(second_slot);

  SequenceParams seq_params;
  seq_params.seq_capacity = capacity;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13, 14},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  const auto& sampling_params_out = forward_input.sampling_params;
  const std::vector<int32_t> expected_selected_token_idxes = {1, 4};
  const std::vector<int32_t> expected_sample_idxes = {0, 1};
  EXPECT_TRUE(equal(sampling_params_out.selected_token_idxes,
                    expected_selected_token_idxes));
  EXPECT_TRUE(equal(sampling_params_out.sample_idxes, expected_sample_idxes));
  EXPECT_EQ(sampling_params_out.selected_token_idxes.size(0), 2);
}

TEST(BatchTest, JsonObjectSampleSequenceIdsFollowSamplingRows) {
  ScopedJsonObjectOutput enabled(/*enabled=*/true);
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "\"", "a", ":", "1", ""},
          std::unordered_set<int32_t>{6});

  SequenceParams first_params;
  first_params.seq_capacity = 16;
  first_params.stopping_checker = &stopping_checker;
  first_params.sampling_param = &sampling_param;
  first_params.request_id = "req-shared";
  first_params.json_object_grammar = grammar;
  first_params.enable_schedule_overlap = true;

  SequenceParams second_params = first_params;
  second_params.request_id = "req-shared";
  second_params.json_object_grammar.reset();

  IncrementalDecoder first_decoder("", 2, false, false);
  Sequence first(/*index=*/0,
                 /*token_ids=*/{10, 11},
                 torch::Tensor(),
                 MMData(),
                 std::move(first_decoder),
                 first_params);
  first.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder second_decoder("", 2, false, false);
  Sequence second(/*index=*/1,
                  /*token_ids=*/{20, 21},
                  torch::Tensor(),
                  MMData(),
                  std::move(second_decoder),
                  second_params);
  second.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&second, &first});
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  EXPECT_EQ(forward_input.sample_sequence_ids,
            std::vector<std::string>({"req-shared#1", "req-shared#0"}));
  EXPECT_EQ(forward_input.sample_prior_output_rows,
            std::vector<int32_t>({-1, -1}));
  ASSERT_EQ(forward_input.json_object_states.size(), 2u);
  ASSERT_TRUE(forward_input.sampling_params.filter_bitmask.defined());
  EXPECT_FALSE(forward_input.sampling_params.filter_mask.defined());
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask.size(0), 2);
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask.size(1), 1);
  EXPECT_EQ(forward_input.sampling_params.filter_bitmask.index({0, 0})
                .item<int32_t>(),
            -1);
  EXPECT_NE(forward_input.sampling_params.filter_bitmask.index({1, 0})
                .item<int32_t>(),
            -1);

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt)};
  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);
  ForwardInput next_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());
  EXPECT_EQ(next_input.sample_prior_output_rows, std::vector<int32_t>({0, 1}));
}

TEST(BatchTest, ReorderedMtpAcceptedRowsCommitToOwningSequences) {
  ScopedJsonObjectOutput enabled(/*enabled=*/true);
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(16);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(16);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{",
                                   "\"a\"",
                                   ":",
                                   "1",
                                   "}",
                                   "stop",
                                   "plain-6",
                                   "plain-7",
                                   "plain-8",
                                   "]",
                                   "plain-10",
                                   "plain-11",
                                   "plain-12",
                                   "plain-13",
                                   "plain-14",
                                   "plain-15"},
          std::unordered_set<int32_t>{5});

  SequenceParams constrained_params;
  constrained_params.seq_capacity = 16;
  constrained_params.stopping_checker = &stopping_checker;
  constrained_params.sampling_param = &sampling_param;
  constrained_params.request_id = "req-json-chain";
  constrained_params.json_object_grammar = grammar;
  constrained_params.json_reasoning_enabled = false;
  constrained_params.enable_schedule_overlap = true;

  SequenceParams plain_params = constrained_params;
  plain_params.request_id = "req-plain-chain";
  plain_params.json_object_grammar.reset();

  IncrementalDecoder constrained_decoder("", 2, false, false);
  Sequence constrained(/*index=*/0,
                       /*prompt_token_ids=*/{100, 101},
                       torch::Tensor(),
                       MMData(),
                       std::move(constrained_decoder),
                       constrained_params);
  constrained.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder plain_decoder("", 2, false, false);
  Sequence plain(/*index=*/1,
                 /*prompt_token_ids=*/{200, 201},
                 torch::Tensor(),
                 MMData(),
                 std::move(plain_decoder),
                 plain_params);
  plain.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&plain, &constrained});
  ForwardInput first_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  EXPECT_EQ(
      first_input.sample_sequence_ids,
      std::vector<std::string>({"req-plain-chain#1", "req-json-chain#0"}));
  EXPECT_TRUE(equal(first_input.sampling_params.selected_token_idxes,
                    std::vector<int32_t>({1, 3})));
  ASSERT_EQ(first_input.json_object_states.size(), 2u);
  EXPECT_FALSE(first_input.json_object_states[0].initialized());
  EXPECT_TRUE(first_input.json_object_states[1].initialized());

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt)};
  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);
  ForwardInput commit_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0, ModelArgs());
  EXPECT_EQ(
      commit_input.sample_sequence_ids,
      std::vector<std::string>({"req-plain-chain#1", "req-json-chain#0"}));
  EXPECT_EQ(commit_input.sample_prior_output_rows,
            std::vector<int32_t>({0, 1}));

  const torch::Tensor draft_token_ids =
      torch::tensor({{10, 11, 12, 13, 14}, {0, 1, 9, 3, 4}}, torch::kInt64);
  const torch::Tensor target_token_ids =
      torch::tensor({{10, 11, 12, 13, 14}, {0, 1, 2, 3, 4}}, torch::kInt64);
  torch::Tensor target_logits = torch::zeros({2, 6, 16}, torch::kFloat32);
  for (int64_t row = 0; row < target_token_ids.size(0); ++row) {
    for (int64_t step = 0; step < target_token_ids.size(1); ++step) {
      target_logits.index_put_(
          {row, step, target_token_ids.index({row, step}).item<int64_t>()},
          20.0F);
    }
  }
  const torch::Tensor bonus_token_ids =
      torch::tensor({{15}, {5}}, torch::kInt64);
  target_logits.select(/*dim=*/1, /*index=*/5)
      .scatter_(/*dim=*/1, bonus_token_ids, /*value=*/20.0F);
  SamplingParameters rejection_params;
  rejection_params.sampling_mode = SamplingMode::GREEDY;
  rejection_params.selected_token_idxes = torch::arange(/*end=*/12);
  rejection_params.sample_idxes = rejection_params.selected_token_idxes;
  const SampleOutput accepted_output =
      rejection_sample(rejection_params,
                       draft_token_ids,
                       {},
                       target_logits.view(/*size=*/{12, 16}));
  EXPECT_TRUE(torch::equal(
      accepted_output.next_tokens,
      torch::tensor({{10, 11, 12, 13, 14, 15}, {0, 1, 2, -1, -1, -1}},
                    torch::kInt64)));

  JsonObjectGrammarState expected_constrained_state = grammar->initial_state();
  ASSERT_TRUE(expected_constrained_state.accept_token(0));
  ASSERT_TRUE(expected_constrained_state.accept_token(1));
  EXPECT_FALSE(expected_constrained_state.can_accept_token(9));
  ASSERT_TRUE(expected_constrained_state.accept_token(2));

  const torch::Tensor undefined;
  proto::ForwardOutput proto_output;
  forward_output_to_proto(accepted_output.next_tokens,
                          undefined,
                          undefined,
                          undefined,
                          undefined,
                          /*mm_embeddings=*/{},
                          /*speculative_token_stats=*/{},
                          undefined,
                          /*prepared_token=*/-1,
                          undefined,
                          undefined,
                          undefined,
                          /*dit_images=*/{},
                          /*dit_text_output=*/{},
                          /*dit_audio=*/{},
                          /*json_object_errors=*/{},
                          /*failed_request_ids=*/{},
                          /*unsafe_request_ids=*/{},
                          &proto_output);
  RawForwardOutput raw_output;
  proto_to_forward_output(proto_output, raw_output);
  ASSERT_EQ(raw_output.outputs.size(), 2u);
  EXPECT_EQ(raw_output.outputs[0].tokens.size(), 6u);
  EXPECT_EQ(raw_output.outputs[0].tokens.back().id, 15);
  EXPECT_EQ(raw_output.outputs[1].tokens.size(), 3u);
  EXPECT_EQ(raw_output.outputs[1].tokens.back().id, 2);

  EXPECT_NO_FATAL_FAILURE(
      batch.process_sample_output(raw_output, /*replace_fake_token=*/true));
  ASSERT_FALSE(plain.error_status().has_value());
  ASSERT_FALSE(constrained.error_status().has_value());
  ASSERT_EQ(plain.num_generated_tokens(), 6u);
  ASSERT_EQ(constrained.num_generated_tokens(), 3u);
  for (size_t token_idx = 0; token_idx < 6; ++token_idx) {
    EXPECT_EQ(plain.tokens()[plain.num_prompt_tokens() + token_idx],
              10 + token_idx);
  }
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens()], 0);
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens() + 1], 1);
  EXPECT_EQ(constrained.tokens()[constrained.num_prompt_tokens() + 2], 2);
  ASSERT_NE(constrained.json_object_state(), nullptr);
  EXPECT_EQ(constrained.json_object_state()->fingerprint(),
            expected_constrained_state.fingerprint());
}

TEST(BatchTest, JsonObjectMetadataIsSkippedWhenDisabled) {
  ScopedJsonObjectOutput disabled(/*enabled=*/false);
  BlockManager::Options options;
  options.num_blocks(4).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  std::shared_ptr<const JsonObjectGrammar> grammar =
      std::make_shared<const JsonObjectGrammar>(
          std::vector<std::string>{"{", "}", "\"", "a", ":", "1", ""},
          std::unordered_set<int32_t>{6});

  SequenceParams sequence_params;
  sequence_params.seq_capacity = 16;
  sequence_params.stopping_checker = &stopping_checker;
  sequence_params.sampling_param = &sampling_param;
  sequence_params.request_id = "req-disabled";
  sequence_params.json_object_grammar = grammar;
  sequence_params.enable_schedule_overlap = true;

  IncrementalDecoder decoder("", 2, false, false);
  Sequence sequence(/*index=*/0,
                    /*token_ids=*/{10, 11},
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    sequence_params);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&sequence});
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  EXPECT_TRUE(forward_input.json_object_states.empty());
  EXPECT_TRUE(forward_input.json_object_state_snapshots.empty());
  EXPECT_TRUE(forward_input.sample_sequence_ids.empty());
  EXPECT_TRUE(forward_input.sample_prior_output_rows.empty());
  EXPECT_FALSE(forward_input.sampling_params.filter_bitmask.defined());
  EXPECT_FALSE(forward_input.sampling_params.filter_mask.defined());
}

TEST(BatchTest, PrefixCacheTransferIgnoresKvCacheCursor) {
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.request_id = "req-prefix";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(3));
  seq.kv_state().set_kv_cache_tokens_num(8);

  TransferKVInfo info;
  info.request_id = "req-prefix";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101, 102}));
  info.dp_rank = 0;
  info.remote_instance_info.dp_size = 1;
  seq.kv_state().set_transfer_kv_info(std::move(info));

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> budgets = {2};
  BatchInputBuilder builder(sequences,
                            budgets,
                            {},
                            {},
                            nullptr,
                            0,
                            nullptr,
                            BatchForwardType::PREFILL);

  ForwardInput input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/0);

  ASSERT_EQ(input.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(input.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1, 2, 3}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100, 101, 102}));
  EXPECT_EQ(seq.kv_state().next_transfer_block_idx(), 2u);
}

TEST(BatchTest, ForwardInputPreservesTransferInfoAndBatchId) {
  const uint64_t batch_id = 42;
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.request_id = "req-1";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4, 5, 6, 7, 8},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(2));

  TransferKVInfo info;
  info.request_id = "req-1";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101, 102, 103}));
  info.dp_rank = 0;
  info.remote_instance_info.dp_size = 1;
  seq.kv_state().set_transfer_kv_info(std::move(info));

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> budgets = {8};
  BatchInputBuilder builder(sequences,
                            budgets,
                            {},
                            {},
                            nullptr,
                            batch_id,
                            nullptr,
                            BatchForwardType::PREFILL);

  ForwardInput input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/0);

  ASSERT_EQ(input.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(input.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1, 2}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100, 101}));
  EXPECT_EQ(input.input_params.meta.batch_id, batch_id);
}

TEST(BatchTest, ForwardInputConversionKeepsJsonObjectErrors) {
  // The prechannel restores on a local copy and the recursion converts the
  // input through to(); a restore failure must survive that conversion or
  // the row only denies (all-deny mask) without ever failing the request.
  // (The SHM input serialization deliberately carries no errors: they are
  // produced at the worker after arrival, and the output direction has its
  // own proto round trip.)
  ForwardInput input;
  input.json_object_errors = {
      {"req-conv#0", "constraint could not be restored"}};
  input.json_object_state_snapshots.resize(1);
  const ForwardInput converted =
      input.to(torch::Device(torch::kCPU), torch::kFloat32);
  ASSERT_EQ(converted.json_object_errors.size(), 1u);
  EXPECT_EQ(converted.json_object_errors[0].sample_sequence_id, "req-conv#0");
  EXPECT_EQ(converted.json_object_errors[0].message,
            "constraint could not be restored");
}

TEST(BatchTest, ForwardInputPackedRoundTripPreservesTransportFields) {
  const uint64_t batch_id = 43;
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;
  seq_params.is_graph_warmup = true;
  seq_params.request_id = "req-packed";

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3, 4},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  TransferKVInfo info;
  info.request_id = "req-packed";
  info.mappings.emplace_back(make_mapping(BlockType::KV, {100, 101}));
  info.dp_rank = 1;
  info.remote_instance_info.dp_size = 2;
  // The push-side width defense (validate_kv_split_width_plan) reads the
  // remote's declared kv_split_size AND cp_index_write_mode from this
  // shm-serialized record; pin that both survive the round trip.
  info.remote_instance_info.kv_split_size = 2;
  info.remote_instance_info.cp_index_write_mode = kCpIndexWriteModeSharded;
  seq.kv_state().set_transfer_kv_info(std::move(info));

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> budgets = {4};
  BatchInputBuilder builder(sequences,
                            budgets,
                            {},
                            {},
                            nullptr,
                            batch_id,
                            nullptr,
                            BatchForwardType::PREFILL);

  ForwardInput input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/0);
  input.input_params.parallel.dp_global_batch_generations = {3, 7};
  input.input_params.embedding.mtp_bootstrap_row_idxes = {0};
  input.input_params.embedding.engram_history = {129, 21, 130, 22, 131, 23};
  input.input_params.embedding.engram_lookback_token_ids = {23, 22, 21};
  input.input_params.embedding.mtp_bootstrap_embeddings =
      torch::tensor({{3.0f, 4.0f}});
  input.sample_sequence_ids = {"req-packed#0"};
  input.sample_prior_output_rows = {3};
  input.sampling_params.filter_bitmask =
      torch::tensor({{static_cast<int32_t>(-1)}},
                    torch::TensorOptions().dtype(torch::kInt32));
  // Stride routing fields travel with the step mapping: a rank that only
  // receives the shared-memory record rebuilds each destination stripe from
  // remote_shared_num and local_block_start. Dropping them makes that rank
  // derive a zero remote_base and push a source block's stripe into the wrong
  // destination block, which surfaces as a silently wrong answer.
  ASSERT_EQ(input.transfer_kv_infos.size(), 1u);
  ASSERT_FALSE(input.transfer_kv_infos[0].mappings.empty());
  input.transfer_kv_infos[0].mappings[0].remote_shared_num = 815;
  input.transfer_kv_infos[0].mappings[0].local_block_start = 203;

  bool is_creator = false;
  auto shm_name =
      ForwardSharedMemoryManager::create_unique_name("batch_test_forward_input",
                                                     /*dp_group=*/0,
                                                     ForwardType::RAW_INPUT,
                                                     /*rank=*/0);
  ForwardSharedMemoryManager writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  ForwardSharedMemoryManager reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);

  ASSERT_TRUE(writer_manager.input_write(input));

  ForwardInput round_trip;
  ASSERT_TRUE(
      reader_manager.input_read(round_trip, torch::Device(torch::kCPU)));

  EXPECT_EQ(round_trip.input_params.meta.batch_id, batch_id);
  EXPECT_TRUE(round_trip.input_params.meta.is_graph_warmup);
  EXPECT_TRUE(equal(round_trip.token_ids, std::vector<int32_t>({1, 2, 3, 4})));
  ASSERT_EQ(round_trip.transfer_kv_infos.size(), 1u);
  const KVTransferMapping& mapping =
      find_mapping(round_trip.transfer_kv_infos[0], BlockType::KV);
  EXPECT_EQ(mapping.local_ids, (std::vector<uint64_t>{1}));
  EXPECT_EQ(mapping.remote_ids, (std::vector<uint64_t>{100}));
  EXPECT_EQ(mapping.remote_shared_num, 815u);
  EXPECT_EQ(mapping.local_block_start, 203u);
  // The shm record is the push-side defense's only view of the remote's
  // declarations; both fields must arrive verbatim (kCpIndexWriteModeSharded
  // is not proto3's 0, so a dropped field would read as Unspecified).
  EXPECT_EQ(round_trip.transfer_kv_infos[0].remote_instance_info.kv_split_size,
            2);
  EXPECT_EQ(
      round_trip.transfer_kv_infos[0].remote_instance_info.cp_index_write_mode,
      kCpIndexWriteModeSharded);
  EXPECT_EQ(round_trip.input_params.embedding.mtp_bootstrap_row_idxes,
            std::vector<int32_t>{0});
  EXPECT_EQ(round_trip.input_params.embedding.engram_history,
            (std::vector<int32_t>{129, 21, 130, 22, 131, 23}));
  EXPECT_EQ(round_trip.input_params.embedding.engram_lookback_token_ids,
            (std::vector<int32_t>{23, 22, 21}));
  EXPECT_EQ(round_trip.input_params.parallel.dp_global_batch_generations,
            (std::vector<uint64_t>{3, 7}));
  EXPECT_EQ(round_trip.sample_sequence_ids,
            std::vector<std::string>{"req-packed#0"});
  EXPECT_EQ(round_trip.sample_prior_output_rows, std::vector<int32_t>{3});
  ASSERT_TRUE(round_trip.sampling_params.filter_bitmask.defined());
  EXPECT_TRUE(
      torch::equal(round_trip.sampling_params.filter_bitmask.to(torch::kCPU),
                   input.sampling_params.filter_bitmask));
  ASSERT_TRUE(
      round_trip.input_params.embedding.mtp_bootstrap_embeddings.defined());
  EXPECT_TRUE(torch::equal(
      round_trip.input_params.embedding.mtp_bootstrap_embeddings.to(
          torch::kCPU),
      torch::tensor({{3.0f, 4.0f}})));
}

TEST(BatchTest, ForwardOutputProtoRoundTripPreservesJsonObjectErrors) {
  const torch::Tensor undefined;
  const torch::Tensor next_tokens =
      torch::tensor({{10, 11, -1}, {20, 21, 22}}, torch::kInt64);
  const std::vector<SpeculativeTokenStats> speculative_token_stats = {{2, 5},
                                                                      {5, 5}};
  const std::vector<JsonObjectOutputError> errors = {
      {"req-error#0", "missing prior sampled output row"}};
  proto::ForwardOutput proto_output;
  forward_output_to_proto(next_tokens,
                          undefined,
                          undefined,
                          undefined,
                          undefined,
                          /*mm_embeddings=*/{},
                          speculative_token_stats,
                          undefined,
                          /*prepared_layer_id=*/-1,
                          undefined,
                          undefined,
                          undefined,
                          /*dit_images=*/{},
                          /*dit_text_output=*/{},
                          /*dit_audio=*/{},
                          errors,
                          /*failed_request_ids=*/{"request-a", "request-b"},
                          /*unsafe_request_ids=*/{"request-a"},
                          &proto_output);

  RawForwardOutput round_trip;
  proto_to_forward_output(proto_output, round_trip);

  ASSERT_EQ(round_trip.outputs.size(), 2u);
  ASSERT_TRUE(round_trip.outputs[0].speculative_token_stats.has_value());
  ASSERT_TRUE(round_trip.outputs[1].speculative_token_stats.has_value());
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats->accepted_tokens, 2);
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats->proposed_tokens, 5);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats->accepted_tokens, 5);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats->proposed_tokens, 5);

  proto_output.mutable_outputs(0)->clear_speculative_token_stats();
  RawForwardOutput absent_round_trip;
  proto_to_forward_output(proto_output, absent_round_trip);
  ASSERT_EQ(absent_round_trip.outputs.size(), 2u);
  EXPECT_FALSE(
      absent_round_trip.outputs[0].speculative_token_stats.has_value());
  EXPECT_TRUE(absent_round_trip.outputs[1].speculative_token_stats.has_value());

  ASSERT_EQ(round_trip.json_object_errors.size(), 1u);
  EXPECT_EQ(round_trip.json_object_errors[0].sample_sequence_id, "req-error#0");
  EXPECT_EQ(round_trip.json_object_errors[0].message,
            "missing prior sampled output row");
  ASSERT_EQ(round_trip.failed_request_ids.size(), 2u);
  EXPECT_EQ(round_trip.failed_request_ids[0], "request-a");
  EXPECT_EQ(round_trip.failed_request_ids[1], "request-b");
  ASSERT_EQ(round_trip.unsafe_request_ids.size(), 1u);
  EXPECT_EQ(round_trip.unsafe_request_ids[0], "request-a");
}

TEST(BatchTest, ForwardOutputShmRoundTripPreservesJsonObjectErrors) {
  // Raw output transport is host-only and needs no device stream.
  auto& execution = ExecutionConfig::get_instance();
  const bool contiguous_input = execution.use_contiguous_input_buffer();
  absl::Cleanup restore = [&execution, contiguous_input] {
    execution.use_contiguous_input_buffer(contiguous_input);
  };
  execution.use_contiguous_input_buffer(false);
  bool is_creator = false;
  const std::string shm_name = ForwardSharedMemoryManager::create_unique_name(
      "batch_test_forward_output",
      /*dp_group=*/0,
      ForwardType::RAW_OUTPUT,
      /*rank=*/0);
  ForwardSharedMemoryManager writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_OUTPUT);
  bool is_reader_creator = false;
  ForwardSharedMemoryManager reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_OUTPUT);
  const torch::Tensor undefined;
  const torch::Tensor next_tokens =
      torch::tensor({{30, 31, -1}, {40, 41, 42}, {50, -1, -1}}, torch::kInt64);
  const std::vector<SpeculativeTokenStats> speculative_token_stats = {
      {1, 3}, {4, 4}, {0, 0}};
  const std::vector<JsonObjectOutputError> errors = {
      {"req-error#0", "prior token violates json_object grammar"}};

  const torch::Tensor grid = torch::tensor({{1, 4, 8}}, torch::kInt64);
  MMDataItem image(MMType::IMAGE);
  image.mutable_data().emplace("image_grid_thw", grid);
  image.mutable_state().mutable_mm_item_index() = 3;
  const std::vector<std::optional<EncoderResult>> encoder_results = {
      EncoderResult{.status = {StatusCode::OK, "encoded"},
                    .shape = {4, 8},
                    .dtype = torch::kFloat64,
                    .mm_item = std::move(image)},
      std::nullopt,
      EncoderResult{.status = {StatusCode::UNKNOWN, "stale incarnation"},
                    .shape = {4, 8},
                    .dtype = torch::kFloat32}};
  for (const auto& result : encoder_results) {
    if (!result) {
      continue;
    }
    proto::EncoderResponse encoded;
    encoder_result_to_proto(*result, &encoded);
    const auto decoded = proto_to_encoder_result(encoded);
    EXPECT_EQ(decoded.status.code(), result->status.code());
    EXPECT_EQ(decoded.status.message(), result->status.message());
    EXPECT_EQ(decoded.shape,
              result->status.ok() ? result->shape : std::vector<int64_t>{});
    EXPECT_EQ(
        decoded.dtype,
        result->status.ok() ? result->dtype : torch::ScalarType::Undefined);
  }
  const auto write_output = [&] {
    return writer_manager.raw_output_write(next_tokens,
                                           undefined,
                                           undefined,
                                           undefined,
                                           undefined,
                                           /*mm_embeddings=*/{},
                                           speculative_token_stats,
                                           /*dit_images=*/{},
                                           /*dit_text_output=*/{},
                                           /*dit_audio=*/{},
                                           undefined,
                                           /*prepared_layer_id=*/-1,
                                           undefined,
                                           undefined,
                                           undefined,
                                           errors,
                                           /*failed_request_ids=*/
                                           {"request-a", "request-b"},
                                           /*unsafe_request_ids=*/
                                           {"request-a"},
                                           /*mm_dict_vec=*/{},
                                           encoder_results);
  };
  ASSERT_TRUE(write_output());

  RawForwardOutput round_trip;
  ASSERT_TRUE(
      reader_manager.raw_output_read(round_trip, std::chrono::seconds(30)));

  ASSERT_EQ(round_trip.outputs.size(), 3u);
  ASSERT_TRUE(round_trip.outputs[0].encoder_result);
  const auto& encoded = *round_trip.outputs[0].encoder_result;
  EXPECT_TRUE(encoded.status.ok());
  EXPECT_EQ(encoded.shape, (std::vector<int64_t>{4, 8}));
  EXPECT_EQ(encoded.dtype, torch::kFloat64);
  ASSERT_TRUE(encoded.mm_item);
  EXPECT_EQ(encoded.mm_item->state().mm_item_index(), 3u);
  const auto decoded_grid =
      encoded.mm_item->get<torch::Tensor>("image_grid_thw");
  ASSERT_TRUE(decoded_grid);
  grid.fill_(0);
  ASSERT_TRUE(write_output());
  EXPECT_TRUE(
      torch::equal(*decoded_grid, torch::tensor({{1, 4, 8}}, torch::kInt64)));
  EXPECT_FALSE(round_trip.outputs[1].encoder_result);
  ASSERT_TRUE(round_trip.outputs[2].encoder_result);
  EXPECT_EQ(round_trip.outputs[2].encoder_result->status.code(),
            StatusCode::UNKNOWN);
  EXPECT_EQ(round_trip.outputs[2].encoder_result->status.message(),
            "stale incarnation");
  EXPECT_TRUE(round_trip.outputs[2].encoder_result->shape.empty());
  EXPECT_EQ(round_trip.outputs[2].encoder_result->dtype,
            torch::ScalarType::Undefined);
  ASSERT_TRUE(round_trip.outputs[0].speculative_token_stats.has_value());
  ASSERT_TRUE(round_trip.outputs[1].speculative_token_stats.has_value());
  ASSERT_TRUE(round_trip.outputs[2].speculative_token_stats.has_value());
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats->accepted_tokens, 1);
  EXPECT_EQ(round_trip.outputs[0].speculative_token_stats->proposed_tokens, 3);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats->accepted_tokens, 4);
  EXPECT_EQ(round_trip.outputs[1].speculative_token_stats->proposed_tokens, 4);
  EXPECT_EQ(round_trip.outputs[2].speculative_token_stats->accepted_tokens, 0);
  EXPECT_EQ(round_trip.outputs[2].speculative_token_stats->proposed_tokens, 0);

  ASSERT_EQ(round_trip.json_object_errors.size(), 1u);
  EXPECT_EQ(round_trip.json_object_errors[0].sample_sequence_id, "req-error#0");
  EXPECT_EQ(round_trip.json_object_errors[0].message,
            "prior token violates json_object grammar");
  ASSERT_EQ(round_trip.failed_request_ids.size(), 2u);
  EXPECT_EQ(round_trip.failed_request_ids[0], "request-a");
  EXPECT_EQ(round_trip.failed_request_ids[1], "request-b");
  ASSERT_EQ(round_trip.unsafe_request_ids.size(), 1u);
  EXPECT_EQ(round_trip.unsafe_request_ids[0], "request-a");
}

TEST(BatchTest, ForwardInputBlockCopyKernelFieldsMatchExpectedLayout) {
  const bool old_enable_block_copy_kernel =
      ::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel();
  ::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel(true);

  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder forward_decoder("", 1, false, false);
  Sequence forward_seq(/*index=*/0,
                       /*token_ids=*/{1, 2, 3, 4},
                       input_embedding,
                       mm_data,
                       std::move(forward_decoder),
                       seq_params);
  forward_seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  std::vector<BlockTransferInfo> forward_swap_blocks = {
      BlockTransferInfo(7, 10),
      BlockTransferInfo(7, 11),
      BlockTransferInfo(8, 12)};
  std::vector<uint32_t> budgets = {4};

  std::vector<Sequence*> forward_sequences = {&forward_seq};
  BatchInputBuilder forward_builder(forward_sequences,
                                    budgets,
                                    {},
                                    {},
                                    &forward_swap_blocks,
                                    /*batch_id=*/1,
                                    nullptr,
                                    BatchForwardType::PREFILL);
  ForwardInput forward_input =
      forward_builder.build_forward_input(/*num_decoding_tokens=*/1,
                                          /*min_decoding_batch_size=*/0);

  EXPECT_TRUE(equal(forward_input.input_params.block_copy.src_block_indices,
                    std::vector<int32_t>({7, 8})));
  EXPECT_TRUE(equal(forward_input.input_params.block_copy.dst_block_indices,
                    std::vector<int32_t>({10, 11, 12})));
  EXPECT_TRUE(equal(forward_input.input_params.block_copy.cum_sum,
                    std::vector<int32_t>({2, 3})));

#if defined(USE_CUDA)
  EXPECT_EQ(forward_input.input_params.block_copy.swap_blocks.size(),
            forward_swap_blocks.size());
#else
  EXPECT_TRUE(forward_input.input_params.block_copy.swap_blocks.empty());
#endif

  ::xllm::BeamSearchConfig::get_instance().enable_block_copy_kernel(
      old_enable_block_copy_kernel);
}

TEST(BatchTest, KVCacheEmptySupportsLinearOnlyAndFullOnlyLayouts) {
  auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  auto conv_cache = torch::zeros({2, 4, 3}, options);
  auto ssm_cache = torch::zeros({2, 1, 4, 4}, options);
  KVCache linear_only_cache(
      LinearAttentionKVCacheTensors{conv_cache, ssm_cache});
  EXPECT_FALSE(linear_only_cache.empty());

  auto key_cache = torch::zeros({2, 4, 1, 8}, options);
  auto value_cache = torch::zeros({2, 4, 1, 8}, options);
  KVCache full_only_cache(KVCacheTensors{key_cache, value_cache});
  EXPECT_FALSE(full_only_cache.empty());

  KVCache empty_cache;
  EXPECT_TRUE(empty_cache.empty());
}

TEST(BatchTest, SampleRequestKeepsThreadedForwardBuilderOffsetsStable) {
  const uint32_t n_blocks = 8;
  constexpr uint32_t kQueryTokens = 32768;
  const uint32_t block_size = kQueryTokens;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  const size_t capacity = kQueryTokens + 1;

  std::vector<SampleSlot> sample_slots_seq1;
  SampleSlot seq1_slot0;
  seq1_slot0.request_id = "sample-req-1";
  seq1_slot0.sample_id = 0;
  seq1_slot0.token_position = 2;
  sample_slots_seq1.push_back(seq1_slot0);
  SampleSlot seq1_slot1;
  seq1_slot1.request_id = "sample-req-1";
  seq1_slot1.sample_id = 1;
  seq1_slot1.token_position = 4;
  sample_slots_seq1.push_back(seq1_slot1);

  SequenceParams seq1_params;
  seq1_params.seq_capacity = capacity;
  seq1_params.stopping_checker = &stopping_checker;
  seq1_params.sampling_param = &sampling_param;
  seq1_params.sample_slots = &sample_slots_seq1;
  seq1_params.skip_special_tokens = true;
  seq1_params.echo = false;
  seq1_params.logprobs = true;
  seq1_params.enable_schedule_overlap = false;

  std::vector<SampleSlot> sample_slots_seq2;
  SampleSlot seq2_slot0;
  seq2_slot0.request_id = "sample-req-2";
  seq2_slot0.sample_id = 0;
  seq2_slot0.token_position = 1;
  sample_slots_seq2.push_back(seq2_slot0);
  SampleSlot seq2_slot1;
  seq2_slot1.request_id = "sample-req-2";
  seq2_slot1.sample_id = 1;
  seq2_slot1.token_position = 3;
  sample_slots_seq2.push_back(seq2_slot1);

  SequenceParams seq2_params = seq1_params;
  seq2_params.sample_slots = &sample_slots_seq2;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder1("", kQueryTokens, false, false);
  Sequence seq1(/*index=*/0,
                /*token_ids=*/std::vector<int32_t>(kQueryTokens, 21),
                input_embedding,
                mm_data,
                std::move(decoder1),
                seq1_params);
  seq1.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  IncrementalDecoder decoder2("", kQueryTokens, false, false);
  Sequence seq2(/*index=*/1,
                /*token_ids=*/std::vector<int32_t>(kQueryTokens, 31),
                input_embedding,
                mm_data,
                std::move(decoder2),
                seq2_params);
  seq2.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  std::vector<Sequence*> sequences = {&seq1, &seq2};
  std::vector<uint32_t> allowed_max_tokens = {
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max()};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ThreadPool thread_pool(2);
  ModelArgs args;
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings_vec,
                            mm_data_vec,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/1,
                            &args,
                            BatchForwardType::PREFILL,
                            /*cp_size=*/1,
                            &thread_pool);

  ForwardInput forward_input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/0);

  ASSERT_EQ(forward_input.host_token_ids().numel(), 65536);
  EXPECT_EQ(forward_input.input_params.execution_batch.num_scheduled_tokens,
            (std::vector<int32_t>{32768, 32768}));
  const std::vector<int32_t> expected_selected_token_idxes = {
      1, 3, 32768, 32770};
  const std::vector<int32_t> expected_sample_idxes = {0, 1, 2, 3};
  EXPECT_TRUE(equal(forward_input.sampling_params.selected_token_idxes,
                    expected_selected_token_idxes));
  EXPECT_TRUE(
      equal(forward_input.sampling_params.sample_idxes, expected_sample_idxes));
  ASSERT_EQ(forward_input.input_params.embedding.embedding_ids.size(),
            sequences.size());
  ASSERT_EQ(forward_input.input_params.embedding.linear_state_ids.size(),
            sequences.size());
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids,
            std::vector<int32_t>({-1, -1}));
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1}));
}

TEST(BatchTest, DecodeMinBatchSizeDoesNotPadTransportState) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().add_blocks(BlockType::SWA, manager.allocate(1));
  const int32_t swa_block_id =
      seq.kv_state().blocks(BlockType::SWA).front().id();
  seq.kv_state().incr_kv_cache_tokens_num(/*size=*/3);
  seq.append_token(4);

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ModelArgs args;
  args.engram_layer_ids({1});
  args.engram_max_ngram_size(4);
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings_vec,
                            mm_data_vec,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/1,
                            &args,
                            BatchForwardType::DECODE);

  ForwardInput forward_input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/3);

  EXPECT_EQ(forward_input.input_params.meta.num_sequences, 1);
  EXPECT_EQ(forward_input.input_params.embedding.engram_history,
            (std::vector<int32_t>{swa_block_id * 4,
                                  1,
                                  swa_block_id * 4 + 1,
                                  2,
                                  swa_block_id * 4 + 2,
                                  3}));
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1}));
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids,
            std::vector<int32_t>({-1}));
}

TEST(BatchTest, DecodeEngramHistoryPreservesSparseSwaColumns) {
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(16).kv_block_size(block_size).enable_prefix_cache(false);
  BlockManagerImpl kv_manager(options);
  options.block_type(BlockType::SWA).instance_is_decode(true);
  BlockManagerOptions swa_options(options);
  swa_options.swa_block_size(static_cast<int32_t>(block_size))
      .kv_block_size(static_cast<int32_t>(block_size))
      .sliding_window_size(4)
      .swa_blocks_per_seq(2);
  SlidingWindowBlockManager swa_manager(swa_options);

  struct HistoryCase {
    uint32_t prompt_size;
    std::array<uint32_t, 3> columns;
    std::array<int32_t, 3> offsets;
    std::array<int32_t, 3> history_tokens;
  };
  const HistoryCase cases[] = {
      {11, {2, 2, 2}, {0, 1, 2}, {9, 10, 11}},
      {12, {2, 2, 2}, {1, 2, 3}, {10, 11, 12}},
      {13, {2, 2, 3}, {2, 3, 0}, {11, 12, 13}},
  };
  for (const HistoryCase& test_case : cases) {
    const uint32_t prompt_size = test_case.prompt_size;
    SCOPED_TRACE(prompt_size);
    std::vector<int32_t> tokens(prompt_size);
    std::iota(tokens.begin(), tokens.end(), 1);
    Sequence seq = make_basic_sequence(tokens);
    seq.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
    seq.kv_state().add_blocks(
        BlockType::KV,
        kv_manager.allocate((prompt_size + block_size) / block_size));
    auto swa_blocks = swa_manager.allocate_for_sequence(&seq, prompt_size + 1);
    ASSERT_TRUE(swa_blocks.has_value());
    seq.kv_state().add_blocks(BlockType::SWA, std::move(*swa_blocks));
    const auto& swa_table = seq.kv_state().blocks(BlockType::SWA);
    ASSERT_FALSE(swa_table.front().is_valid());
    std::vector<int32_t> swa_block_ids;
    swa_block_ids.reserve(swa_table.size());
    for (const Block& block : swa_table) {
      swa_block_ids.emplace_back(block.id());
    }
    seq.kv_state().incr_kv_cache_tokens_num(prompt_size);
    seq.append_token(99);

    std::vector<Sequence*> sequences = {&seq};
    std::vector<uint32_t> allowed_max_tokens = {1};
    std::vector<torch::Tensor> input_embeddings_vec;
    std::vector<MMData> mm_data_vec;
    ModelArgs args;
    args.engram_layer_ids({1});
    args.engram_max_ngram_size(4);
    BatchInputBuilder builder(sequences,
                              allowed_max_tokens,
                              input_embeddings_vec,
                              mm_data_vec,
                              /*swap_block_transfer_infos=*/nullptr,
                              /*batch_id=*/1,
                              &args,
                              BatchForwardType::DECODE);
    const ForwardInput input = builder.build_forward_input(
        /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);

    // Logical columns, offsets and historical tokens are fixed fixtures,
    // independent of the builder's position/division/modulo algorithm.
    const std::vector<int32_t> expected = {
        swa_block_ids[test_case.columns[0]] * 4 + test_case.offsets[0],
        test_case.history_tokens[0],
        swa_block_ids[test_case.columns[1]] * 4 + test_case.offsets[1],
        test_case.history_tokens[1],
        swa_block_ids[test_case.columns[2]] * 4 + test_case.offsets[2],
        test_case.history_tokens[2],
    };
    EXPECT_EQ(input.input_params.embedding.engram_history, expected);

    // Export real builder output after the production shared-memory codec.
    const std::string shm_name = ForwardSharedMemoryManager::create_unique_name(
        "engram_contract", 0, ForwardType::RAW_INPUT, 0);
    bool writer_creator = false;
    ForwardSharedMemoryManager writer(
        shm_name, 1 << 20, writer_creator, ForwardType::RAW_INPUT);
    bool reader_creator = false;
    ForwardSharedMemoryManager reader(
        shm_name, 1 << 20, reader_creator, ForwardType::RAW_INPUT);
    ASSERT_TRUE(writer.input_write(input));
    ForwardInput restored;
    reader.input_read(restored, torch::Device(torch::kCPU));
    EXPECT_EQ(restored.input_params.embedding.engram_history, expected);

    const char* fixture_path = std::getenv("XLLM_ENGRAM_CONTRACT_OUTPUT");
    if (fixture_path != nullptr) {
      std::vector<int32_t> block_ids;
      block_ids = swa_block_ids;
      const nlohmann::json record = {
          {"tokens", tokens},
          {"next_token", restored.token_ids[0].item<int32_t>()},
          {"block_size", block_size},
          {"num_blocks", options.num_blocks()},
          {"block_table", block_ids},
          {"history", restored.input_params.embedding.engram_history}};
      std::ofstream output(fixture_path, std::ios::app);
      ASSERT_TRUE(output.is_open());
      output << record.dump() << "\n";
      ASSERT_TRUE(output.good());
    }
  }
}

TEST(BatchTest, DecodeEngramHistoryRestoresMigratedGeneratedPrefix) {
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(block_size).enable_prefix_cache(false);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  seq.kv_state().add_blocks(BlockType::SWA, manager.allocate(2));
  seq.kv_state().incr_kv_cache_tokens_num(/*size=*/3);
  seq.append_token(4);
  seq.append_token(5);
  seq.append_token(6);

  const auto& swa_blocks = seq.kv_state().blocks(BlockType::SWA);
  const int32_t first_block_id = swa_blocks.front().id();
  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ModelArgs args;
  args.engram_layer_ids({1});
  args.engram_max_ngram_size(4);
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings_vec,
                            mm_data_vec,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/1,
                            &args,
                            BatchForwardType::DECODE);

  const ForwardInput input = builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);

  EXPECT_EQ(input.input_params.embedding.engram_history,
            (std::vector<int32_t>{first_block_id * 4 + 2,
                                  3,
                                  first_block_id * 4 + 3,
                                  4,
                                  swa_blocks[1].id() * 4,
                                  5}));

  seq.append_token(7);
  BatchInputBuilder second_builder(sequences,
                                   allowed_max_tokens,
                                   input_embeddings_vec,
                                   mm_data_vec,
                                   /*swap_block_transfer_infos=*/nullptr,
                                   /*batch_id=*/2,
                                   &args,
                                   BatchForwardType::DECODE);
  const ForwardInput second_input = second_builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/0);
  EXPECT_TRUE(second_input.input_params.embedding.engram_history.empty());
}

TEST(BatchTest, DecodeEngramHistorySkipsInvalidSwaPlaceholder) {
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(block_size).enable_prefix_cache(false);
  BlockManagerImpl kv_manager(options);
  options.block_type(BlockType::SWA).instance_is_decode(true);
  BlockManagerOptions swa_options(options);
  swa_options.swa_block_size(static_cast<int32_t>(block_size))
      .kv_block_size(static_cast<int32_t>(block_size))
      .sliding_window_size(4)
      .swa_blocks_per_seq(2);
  SlidingWindowBlockManager swa_manager(swa_options);

  Sequence seq = make_basic_sequence({1});
  seq.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  seq.kv_state().add_blocks(BlockType::KV, kv_manager.allocate(3));
  seq.kv_state().incr_kv_cache_tokens_num(1);
  seq.append_token(2);
  auto swa_blocks = swa_manager.allocate_for_sequence(&seq, /*num_tokens=*/9);
  ASSERT_TRUE(swa_blocks.has_value());
  seq.kv_state().add_blocks(BlockType::SWA, std::move(*swa_blocks));
  const auto& swa_table = seq.kv_state().blocks(BlockType::SWA);
  ASSERT_FALSE(swa_table.front().is_valid());
  ModelArgs args;
  args.engram_layer_ids({1});
  args.engram_max_ngram_size(4);
  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings_vec,
                            mm_data_vec,
                            nullptr,
                            1,
                            &args,
                            BatchForwardType::DECODE);
  const ForwardInput input = builder.build_forward_input(1, 0);
  EXPECT_TRUE(input.input_params.embedding.engram_history.empty());
}

TEST(BatchTest, DecodeEmbeddingAndLinearStateIdsAreIndependentSlots) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(20);
  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 2, 3},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(/*size=*/3);
  seq.append_token(4);

  // EMBEDDING and LINEAR are now fully decoupled slots: the embedding-row id
  // (embedding_ids) and the recurrent-state id (linear_state_ids) come from
  // separate blocks and no longer share a value.
  auto embedding_block = manager.allocate(1);
  ASSERT_EQ(embedding_block.size(), 1u);
  const int32_t expected_embedding_id = embedding_block[0].id();
  seq.kv_state().add_blocks(BlockType::EMBEDDING, std::move(embedding_block));

  auto linear_block = manager.allocate(1);
  ASSERT_EQ(linear_block.size(), 1u);
  const int32_t expected_linear_id = linear_block[0].id();
  seq.kv_state().add_blocks(BlockType::LINEAR, std::move(linear_block));
  ASSERT_NE(expected_embedding_id, expected_linear_id);

  std::vector<Sequence*> sequences = {&seq};
  std::vector<uint32_t> allowed_max_tokens = {1};
  std::vector<torch::Tensor> input_embeddings_vec;
  std::vector<MMData> mm_data_vec;
  ModelArgs args;
  args.layer_types({"linear_attention"});
  BatchInputBuilder builder(sequences,
                            allowed_max_tokens,
                            input_embeddings_vec,
                            mm_data_vec,
                            /*swap_block_transfer_infos=*/nullptr,
                            /*batch_id=*/1,
                            &args,
                            BatchForwardType::DECODE);

  ForwardInput forward_input =
      builder.build_forward_input(/*num_decoding_tokens=*/1,
                                  /*min_decoding_batch_size=*/0);

  ASSERT_EQ(forward_input.input_params.embedding.embedding_ids.size(), 1u);
  ASSERT_EQ(forward_input.input_params.embedding.linear_state_ids.size(), 1u);
  EXPECT_EQ(forward_input.input_params.embedding.embedding_ids[0],
            expected_embedding_id);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_ids[0],
            expected_linear_id);
}

class LinearBatchLifetimeTest : public ::testing::TestWithParam<bool> {};

TEST_P(LinearBatchLifetimeTest, BatchRetainsReadAndWriteSlotsUntilRetirement) {
  ScopedPrefillChunkStride chunk_stride(4);
  ScopedModelImpl model_impl("native");
  BlockManager::Options options;
  options.num_blocks(6).kv_block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8, 9});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(3));
  sequence.kv_state().set_kv_cache_tokens_num(4);
  std::vector<Block> source = manager.allocate(1);
  ASSERT_EQ(source.size(), 1u);
  const int32_t source_id = source.front().id();
  mount_linear_source_for_test(sequence, std::move(source.front()), manager);
  const int32_t output_id = sequence.last_block_id(BlockType::LINEAR);
  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&sequence, 4);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  ForwardInput input = GetParam() ? batch->prepare_forward_input(args, nullptr)
                                  : batch->prepare_forward_input(0, 0, args);
  ASSERT_EQ(input.input_params.embedding.linear_state_read_ids.size(), 1u);
  EXPECT_NE(input.input_params.embedding.linear_state_read_ids.front(),
            input.input_params.embedding.linear_state_ids.front());
  EXPECT_EQ(input.input_params.embedding.linear_state_read_ids.front(),
            source_id);
  EXPECT_EQ(input.input_params.embedding.linear_state_ids.front(), output_id);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR)[0].id(), source_id);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
            2u);
  release_linear_source_for_test(sequence);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            2u);
  sequence.kv_state().mutable_blocks(BlockType::LINEAR)->clear();
  EXPECT_TRUE(manager.allocate(1).empty());
  std::optional<Batch> moved_batch(std::move(*batch));
  batch.reset();
  EXPECT_TRUE(manager.allocate(1).empty());
  moved_batch.reset();
  std::vector<Block> reclaimed = manager.allocate(2);
  ASSERT_EQ(reclaimed.size(), 2u);
  std::vector<int32_t> reclaimed_ids = {reclaimed[0].id(), reclaimed[1].id()};
  std::sort(reclaimed_ids.begin(), reclaimed_ids.end());
  std::vector<int32_t> expected_ids = {source_id, output_id};
  std::sort(expected_ids.begin(), expected_ids.end());
  EXPECT_EQ(reclaimed_ids, expected_ids);
}

INSTANTIATE_TEST_SUITE_P(ForwardInputPaths,
                         LinearBatchLifetimeTest,
                         ::testing::Bool());

TEST(BatchTest, MixedLinearBatchPreservesPrefillReadIds) {
  ScopedPrefillChunkStride chunk_stride(/*chunk_stride=*/4);
  ScopedModelImpl model_impl("python");

  BlockManager::Options options;
  options.num_blocks(/*num_blocks=*/10).kv_block_size(/*block_size=*/4);
  BlockManagerImpl manager(options);

  Sequence prefill = make_basic_sequence({1, 2, 3, 4, 5, 6, 7, 8});
  prefill.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  prefill.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  prefill.kv_state().incr_kv_cache_tokens_num(/*size=*/4);
  std::vector<Block> prefill_restore_sources = manager.allocate(1);
  ASSERT_EQ(prefill_restore_sources.size(), 1u);
  const int32_t prefill_source_id = prefill_restore_sources[0].id();
  mount_linear_source_for_test(
      prefill, std::move(prefill_restore_sources[0]), manager);

  Sequence decode =
      make_basic_sequence({9, 10, 11, 12, 13, 14, 15, 16}, /*index=*/1);
  decode.kv_state().add_blocks(BlockType::KV, manager.allocate(3));
  decode.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  decode.kv_state().incr_kv_cache_tokens_num(/*size=*/8);
  decode.append_token(17);

  Batch batch;
  batch.add(&prefill, /*allowed_max_token=*/4);
  batch.add(&decode, /*allowed_max_token=*/1);
  ModelArgs args;
  args.model_type("glm5_next");
  args.layer_types({"linear_attention"});
  ForwardInput forward_input = batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, args);

  ASSERT_EQ(forward_input.input_params.embedding.linear_state_read_ids.size(),
            2u);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_read_ids[0],
            prefill_source_id);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[0],
            forward_input.input_params.embedding.linear_state_ids[0]);
  EXPECT_EQ(forward_input.input_params.embedding.linear_state_read_ids[1],
            forward_input.input_params.embedding.linear_state_ids[1]);
}

TEST(BatchTest, ColdPrefillResetsButShortPromptDecodeDoesNotReset) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(3).kv_block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  const int32_t output_id = sequence.last_block_id(BlockType::LINEAR);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  Batch prefill;
  prefill.add(&sequence, 3);
  ForwardInput prefill_input = prefill.prepare_forward_input(0, 0, args);
  ASSERT_EQ(prefill_input.input_params.embedding.linear_state_read_ids.size(),
            1u);
  EXPECT_EQ(
      prefill_input.input_params.attention.host.kv_cache_tokens_nums.front(),
      0);
  EXPECT_EQ(prefill_input.input_params.embedding.linear_state_read_ids.front(),
            prefill_input.input_params.embedding.linear_state_ids.front());
  sequence.append_token(4);
  Batch decode;
  decode.add(&sequence, 1);
  ForwardInput decode_input = decode.prepare_forward_input(1, 0, args);
  ASSERT_EQ(decode_input.input_params.embedding.linear_state_read_ids.size(),
            1u);
  EXPECT_EQ(
      decode_input.input_params.attention.host.kv_cache_tokens_nums.front(), 3);
  EXPECT_EQ(decode_input.input_params.embedding.linear_state_read_ids.front(),
            decode_input.input_params.embedding.linear_state_ids.front());
  EXPECT_EQ(decode_input.input_params.embedding.linear_state_ids.front(),
            output_id);
}

TEST(BatchTest, DecodeDestinationIsHeldBySequenceAndBatch) {
  ScopedPrefillChunkStride chunk_stride(4);
  BlockManager::Options options;
  options.num_blocks(3).kv_block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  const int32_t output_id = sequence.last_block_id(BlockType::LINEAR);
  sequence.kv_state().set_kv_cache_tokens_num(3);
  sequence.append_token(4);
  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&sequence, 1);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  ForwardInput input = batch->prepare_forward_input(1, 0, args);
  ASSERT_EQ(input.input_params.embedding.linear_state_read_ids.size(), 1u);
  EXPECT_EQ(input.input_params.embedding.linear_state_ids.front(), output_id);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            2u);
  sequence.kv_state().mutable_blocks(BlockType::LINEAR)->clear();
  EXPECT_TRUE(manager.allocate(1).empty());
  batch.reset();
  std::vector<Block> reclaimed = manager.allocate(1);
  ASSERT_EQ(reclaimed.size(), 1u);
  EXPECT_EQ(reclaimed.front().id(), output_id);
  EXPECT_EQ(reclaimed.front().ref_count(), 1u);
}

TEST(BatchTest, OverlapRawAcceptanceRollsLinearStateAtCheckpoint) {
  ScopedPrefillChunkStride chunk_stride(2048);
  ScopedScheduleOverlap schedule_overlap(true);
  CompositeBlockManager::Options options;
  options.num_blocks(2048)
      .kv_block_size(2)
      .num_speculative_tokens(3)
      .enable_prefix_cache(false);
  options.kv_block_size(2);
  options.block_pools()[BlockType::KV] = 2048;
  options.block_pools()[BlockType::LINEAR] = 4;
  CompositeBlockManager manager(build_composite_leaves(options), options);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  auto timing = std::make_shared<RequestTiming>();
  Sequence sequence = make_overlap_sequence(std::vector<int32_t>(2046, 7),
                                            4096,
                                            &sampling,
                                            &stopping,
                                            /*request_id=*/"",
                                            /*sequence_index=*/0,
                                            timing);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 2046));
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  RawForwardOutput fake;
  fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
  RawForwardOutput first_token;
  first_token.outputs.emplace_back(make_raw_sample_output(8, std::nullopt));
  Batch prefill;
  prefill.add(&sequence, 2046);
  prefill.prepare_forward_input(1, 0, args);
  prefill.process_sample_output(fake, false);
  EXPECT_FALSE(timing->has_generated_token());
  // A placeholder does not move the HBM cache cursor.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2046u);
  prefill.process_sample_output(first_token, true);
  EXPECT_TRUE(timing->has_generated_token());
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2046u);
  // Retire the completed prefill batch before scheduling further decode steps.
  prefill = Batch();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch first;
  first.add(&sequence, 1);
  first.prepare_forward_input(1, 0, args);
  const int32_t first_output_id = sequence.last_block_id(BlockType::LINEAR);
  first.process_sample_output(fake, false);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2047u);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch second;
  second.add(&sequence, 1);
  ForwardInput second_input = second.prepare_forward_input(1, 0, args);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(second_input.input_params.embedding.linear_state_read_ids.front(),
            first_output_id);
  EXPECT_NE(second_input.input_params.embedding.linear_state_ids.front(),
            first_output_id);
  second.process_sample_output(fake, false);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2048u);
  RawForwardOutput accepted;
  RawSampleOutput accepted_row;
  accepted_row.tokens.reserve(4);
  for (int32_t token_id = 9; token_id < 13; ++token_id) {
    RawSampleOutput token = make_raw_sample_output(token_id, std::nullopt);
    accepted_row.tokens.emplace_back(std::move(token.tokens.front()));
  }
  accepted.outputs.emplace_back(std::move(accepted_row));
  first.process_sample_output(accepted, true);
  first = Batch();
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 2051u);
  // Four committed tokens (offset 0..3) each advance the HBM cursor once
  // from the placeholder cursor of 2047.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2051u);
  EXPECT_EQ(sequence.accepted_length(), 3u);
  const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
  EXPECT_NE(source_id, first_output_id);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  Batch third;
  third.add(&sequence, 1);
  ForwardInput third_input = third.prepare_forward_input(1, 0, args);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(third_input.input_params.embedding.linear_state_read_ids.front(),
            source_id);
  const int32_t third_output_id =
      third_input.input_params.embedding.linear_state_ids.front();
  EXPECT_NE(third_output_id, source_id);
  EXPECT_NE(third_output_id, first_output_id);
  third.process_sample_output(fake, false);
  accepted.outputs.front().tokens.resize(2);
  second.process_sample_output(accepted, true);
  second = Batch();
  // The resized row commits two tokens from the post-placeholder cursor 2051.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2053u);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
  const auto linear = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(linear.size(), 2u);
  EXPECT_EQ(linear.front().id(), third_output_id);
  EXPECT_EQ(linear.back().id(), first_output_id);
  manager.deallocate_for_sequence(&sequence);
}

TEST(BatchTest, IntermediatePrefillAdvancesCacheProgress) {
  ScopedModelImpl model_impl("native");
  for (const bool overlap : {false, true}) {
    for (const bool tensor_output : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "overlap=" << overlap << ", tensor=" << tensor_output);
      BlockManager::Options options;
      options.num_blocks(4).kv_block_size(16);
      BlockManagerImpl manager(options);
      RequestSamplingParam sampling;
      StoppingChecker stopping;
      auto timing = std::make_shared<RequestTiming>();
      Sequence sequence =
          overlap ? make_overlap_sequence(std::vector<int32_t>(12, 7),
                                          32,
                                          &sampling,
                                          &stopping,
                                          /*request_id=*/"",
                                          /*sequence_index=*/0,
                                          timing)
                  : make_basic_sequence(std::vector<int32_t>(12, 7),
                                        /*index=*/0,
                                        timing);
      sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
      RawForwardOutput raw_output;
      SampleOutput sample_output;
      sample_output.next_tokens = torch::empty({0}, torch::kInt64);
      const auto complete = [&](Batch& batch, bool replace_fake_token) {
        if (tensor_output) {
          batch.process_sample_output(sample_output, replace_fake_token);
        } else {
          batch.process_sample_output(raw_output, replace_fake_token);
        }
      };
      Batch first;
      first.add(&sequence, 4);
      first.prepare_forward_input(1, 0, ModelArgs());
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 4u);
      complete(first, false);
      Batch second;
      second.add(&sequence, 4);
      second.prepare_forward_input(1, 0, ModelArgs());
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 8u);
      complete(second, false);
      if (overlap) {
        complete(first, true);
        complete(second, true);
      }
      EXPECT_FALSE(timing->has_generated_token());
      EXPECT_EQ(sequence.kv_cache_tokens_num(), 8u);
    }
  }
}

TEST(BatchTest, ResultConfirmsForwardCacheProgress) {
  BlockManager::Options options;
  options.num_blocks(4).kv_block_size(16);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch;
  batch.add(&sequence, 3);
  batch.prepare_forward_input(1, 0, ModelArgs());
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 3u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 3u);

  RawForwardOutput output;
  output.outputs.emplace_back(make_raw_sample_output(8, std::nullopt));
  batch.process_sample_output(output, /*replace_fake_token=*/false);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 3u);
}

TEST(BatchTest, OverlapDecodeProtectsPrefillTailNearCheckpoint) {
  ScopedModelImpl model_impl("native");
  ScopedPrefillChunkStride chunk_stride(2048);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  ModelArgs args;
  args.model_type("qwen3_5").layer_types({"linear_attention"});
  RawForwardOutput fake;
  fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
  RawForwardOutput real;
  real.outputs.emplace_back(make_raw_sample_output(8, std::nullopt));
  RawForwardOutput empty;
  for (const bool prefix_cache : {false, true}) {
    for (const size_t intermediate_chunks : {0u, 2u}) {
      SCOPED_TRACE(::testing::Message()
                   << "prefix_cache=" << prefix_cache
                   << ", intermediate_chunks=" << intermediate_chunks);
      CompositeBlockManager::Options options;
      options.num_blocks(4096)
          .kv_block_size(2)
          .num_speculative_tokens(3)
          .enable_prefix_cache(prefix_cache);
      options.kv_block_size(2);
      options.block_pools()[BlockType::KV] = 4096;
      options.block_pools()[BlockType::LINEAR] = 8;
      CompositeBlockManager manager(build_composite_leaves(options), options);
      const size_t prompt_tokens = intermediate_chunks * 2048 + 2046;
      Sequence sequence = make_overlap_sequence(
          std::vector<int32_t>(prompt_tokens, 7), 8192, &sampling, &stopping);
      std::vector<Batch> prefills;
      prefills.reserve(intermediate_chunks + 1);
      for (size_t chunk_index = 0; chunk_index <= intermediate_chunks;
           ++chunk_index) {
        const uint32_t query_tokens =
            chunk_index < intermediate_chunks ? 2048 : 2046;
        ASSERT_TRUE(manager.allocate_sequence(
            &sequence, sequence.kv_cache_tokens_num() + query_tokens));
        Batch& prefill = prefills.emplace_back();
        prefill.add(&sequence, query_tokens);
        prefill.prepare_forward_input(1, 0, args);
        prefill.process_sample_output(
            chunk_index < intermediate_chunks ? empty : fake, false);
        if (chunk_index > 0) {
          prefills[chunk_index - 1].process_sample_output(empty, true);
        }
      }
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens);
      const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);

      ASSERT_TRUE(
          manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
      // The placeholder leaves HBM cached tokens on the prefill length, so
      // cached + speculative width crosses the next KV block with or without
      // prefix cache. The source stays in front and a second slot is the
      // in-flight write.
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
      EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
                source_id);
      EXPECT_NE(sequence.last_block_id(BlockType::LINEAR), source_id);
      const int32_t decode_slot_id = sequence.last_block_id(BlockType::LINEAR);
      Batch first_decode;
      first_decode.add(&sequence, 1);
      first_decode.prepare_forward_input(1, 0, args);
      first_decode.process_sample_output(fake, false);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens + 1);
      prefills.back().process_sample_output(real, true);
      EXPECT_EQ(sequence.kv_cache_tokens_num(), prompt_tokens + 1);

      ASSERT_TRUE(
          manager.allocate_sequence(&sequence, sequence.num_tokens() + 6));
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
      // The prefill batch still retains its source. Decode must read the latest
      // output and write a separate slot instead of reusing the prefill tail.
      EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
                decode_slot_id);
      EXPECT_NE(sequence.last_block_id(BlockType::LINEAR), source_id);
      EXPECT_NE(sequence.last_block_id(BlockType::LINEAR), decode_slot_id);
      manager.deallocate_for_sequence(&sequence);
    }
  }
}

TEST(BatchTest, CancelledOverlapOutputDoesNotUpdateReleasedSequence) {
  ScopedModelImpl model_impl("native");
  ScopedPrefillChunkStride chunk_stride(4);
  for (const bool linear_state : {false, true}) {
    for (const bool tensor_output : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "linear_state=" << linear_state
                                        << ", tensor_output=" << tensor_output);
      BlockManagerPool::Options options;
      options.num_blocks(16).kv_block_size(2).enable_prefix_cache(false);
      options.kv_block_size(2);
      options.block_pools()[BlockType::KV] = 16;
      if (linear_state) {
        options.block_pools()[BlockType::LINEAR] = 5;
      }
      BlockManagerPool pool(options);
      const size_t initial_free_blocks = pool.num_free_blocks().front();
      RequestSamplingParam sampling;
      StoppingChecker stopping;
      stopping.set_max_generated_tokens(16);
      auto stats = std::make_shared<SpeculativeTokenStats>();
      SequenceParams params;
      params.seq_capacity = 32;
      params.stopping_checker = &stopping;
      params.sampling_param = &sampling;
      params.speculative_token_stats = stats;
      params.enable_schedule_overlap = true;
      IncrementalDecoder decoder("", 4, false, false);
      Sequence cancelled(
          0, {1, 2, 3, 4}, torch::Tensor(), MMData(), decoder, params);
      Sequence running(cancelled, 1);
      ASSERT_TRUE(pool.allocate(&cancelled, 4));
      ASSERT_TRUE(pool.allocate(&running, 4));
      std::vector<Batch> batches(1);
      Batch& batch = batches.front();
      batch.add(&cancelled, 4);
      batch.add(&running, 4);
      ModelArgs args;
      if (linear_state) {
        args.model_type("qwen3_5").layer_types({"linear_attention"});
      }
      batch.prepare_forward_input(1, 0, args);
      RawForwardOutput fake;
      fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
      fake.outputs.emplace_back(make_raw_sample_output(-1, std::nullopt));
      batch.process_sample_output(fake, false);
      const std::vector<int32_t> cancelled_tokens(cancelled.tokens());
      cancelled.set_cancel();
      cancelled.reset();
      EXPECT_FALSE(cancelled.has_any_blocks());
      EXPECT_FALSE(cancelled.has_block(BlockType::LINEAR));
      if (tensor_output) {
        SampleOutput output;
        output.next_tokens = torch::tensor({{101}, {202}}, torch::kInt64);
        output.embeddings = torch::tensor({{{1.0f, 2.0f}}, {{3.0f, 4.0f}}});
        output.speculative_token_stats = {{5, 7}, {2, 3}};
        batch.process_sample_output(output, true);
      } else {
        RawForwardOutput output;
        output.outputs.emplace_back(make_raw_sample_output(101, std::nullopt));
        output.outputs.emplace_back(make_raw_sample_output(202, std::nullopt));
        output.outputs[0].tokens[0].embeddings = {1.0f, 2.0f};
        output.outputs[1].tokens[0].embeddings = {3.0f, 4.0f};
        output.outputs[0].speculative_token_stats = SpeculativeTokenStats{5, 7};
        output.outputs[1].speculative_token_stats = SpeculativeTokenStats{2, 3};
        batch.process_sample_output(output, true);
      }
      EXPECT_EQ(std::vector<int32_t>(cancelled.tokens()), cancelled_tokens);
      EXPECT_EQ(cancelled.kv_cache_tokens_num(), 0u);
      EXPECT_FALSE(cancelled.get_mtp_bootstrap_embedding().defined());
      EXPECT_EQ(running.tokens().back(), 202);
      EXPECT_TRUE(torch::equal(running.get_mtp_bootstrap_embedding(),
                               torch::tensor({3.0f, 4.0f})));
      EXPECT_EQ(stats->accepted_tokens, 2);
      EXPECT_EQ(stats->proposed_tokens, 3);
      running.reset();
      EXPECT_LT(pool.num_free_blocks().front(), initial_free_blocks);
      batches.clear();
      EXPECT_EQ(pool.num_free_blocks().front(), initial_free_blocks);
    }
  }
}

TEST(BatchTest, OverlapTensorAcceptanceUpdatesCacheProgress) {
  ScopedModelImpl model_impl("native");
  BlockManager::Options options;
  options.num_blocks(4).kv_block_size(16);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(32);
  Sequence sequence =
      make_overlap_sequence({1, 2, 3}, 32, &sampling, &stopping);
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  sequence.kv_state().set_kv_cache_tokens_num(3);
  sequence.append_token(-1);
  sequence.update_last_step_token(Token(8));
  SampleOutput fake;
  fake.next_tokens = torch::tensor({-1}, torch::kInt64);
  Batch first;
  first.add(&sequence, 1);
  first.prepare_forward_input(1, 0, ModelArgs());
  first.process_sample_output(fake, false);
  Batch second;
  second.add(&sequence, 1);
  second.prepare_forward_input(1, 0, ModelArgs());
  second.process_sample_output(fake, false);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 5u);
  SampleOutput accepted;
  accepted.next_tokens = torch::tensor({{9, 10, 11, -1}}, torch::kInt64);
  first.process_sample_output(accepted, true);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 7u);
  // Three committed tokens advance the HBM cursor from the placeholder value.
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 7u);
}

TEST(BatchTest, ThreadedInputBuildPreservesLinearBlockRefs) {
  ScopedPrefillChunkStride chunk_stride(/*chunk_stride=*/32768);

  constexpr size_t kQueryTokensPerSequence = 32768;
  constexpr size_t kCachedTokensPerSequence = 32768;
  const size_t sequence_tokens =
      kQueryTokensPerSequence + kCachedTokensPerSequence;
  BlockManager::Options options;
  options.num_blocks(/*num_blocks=*/9)
      .kv_block_size(static_cast<uint32_t>(kCachedTokensPerSequence));
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);
  SequenceParams seq_params;
  seq_params.seq_capacity = sequence_tokens + 1;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;

  std::vector<int32_t> first_tokens(sequence_tokens, 1);
  std::vector<int32_t> second_tokens(sequence_tokens, 2);
  IncrementalDecoder first_decoder("", sequence_tokens, false, false);
  Sequence first_sequence(/*index=*/0,
                          first_tokens,
                          /*input_embedding=*/torch::Tensor(),
                          /*mm_data=*/MMData(),
                          std::move(first_decoder),
                          seq_params);
  IncrementalDecoder second_decoder("", sequence_tokens, false, false);
  Sequence second_sequence(/*index=*/1,
                           second_tokens,
                           /*input_embedding=*/torch::Tensor(),
                           /*mm_data=*/MMData(),
                           std::move(second_decoder),
                           seq_params);
  first_sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  second_sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(2));
  first_sequence.kv_state().incr_kv_cache_tokens_num(
      /*size=*/kCachedTokensPerSequence);
  second_sequence.kv_state().incr_kv_cache_tokens_num(
      /*size=*/kCachedTokensPerSequence);

  std::vector<Block> first_restore_source = manager.allocate(1);
  std::vector<Block> second_restore_source = manager.allocate(1);
  ASSERT_EQ(first_restore_source.size(), 1u);
  ASSERT_EQ(second_restore_source.size(), 1u);
  mount_linear_source_for_test(
      first_sequence, std::move(first_restore_source[0]), manager);
  mount_linear_source_for_test(
      second_sequence, std::move(second_restore_source[0]), manager);

  std::optional<Batch> batch;
  batch.emplace();
  batch->add(&first_sequence);
  batch->add(&second_sequence);
  ThreadPool thread_pool(/*num_threads=*/2);
  ModelArgs args;
  args.layer_types({"linear_attention"});
  ForwardInput forward_input = batch->prepare_forward_input(args, &thread_pool);

  ASSERT_EQ(forward_input.input_params.embedding.linear_state_read_ids.size(),
            2u);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[0],
            forward_input.input_params.embedding.linear_state_ids[0]);
  EXPECT_NE(forward_input.input_params.embedding.linear_state_read_ids[1],
            forward_input.input_params.embedding.linear_state_ids[1]);
  EXPECT_TRUE(manager.allocate(1).empty());
  EXPECT_EQ(
      first_sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
      2u);
  EXPECT_EQ(
      second_sequence.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
      2u);
  release_linear_source_for_test(first_sequence);
  release_linear_source_for_test(second_sequence);
  first_sequence.kv_state().erase_blocks(BlockType::LINEAR);
  second_sequence.kv_state().erase_blocks(BlockType::LINEAR);
  EXPECT_TRUE(manager.allocate(1).empty());
  batch.reset();
  std::vector<Block> reclaimed = manager.allocate(4);
  ASSERT_EQ(reclaimed.size(), 4u);
  for (const Block& block : reclaimed) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
}

TEST(BatchTest, SharedMemoryRoundTripPreservesLinearStateMetadata) {
  ForwardInput forward_input;
  auto int_options =
      torch::TensorOptions().dtype(torch::kInt).device(torch::kCPU);
  forward_input.token_ids =
      torch::tensor(std::vector<int32_t>({1, 2}), int_options);
  forward_input.token_ids_host = forward_input.token_ids;
  forward_input.positions =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.positions_host = forward_input.positions;
  forward_input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  forward_input.input_params.meta.num_sequences = 2;
  forward_input.input_params.meta.kv_max_seq_len = 1;
  forward_input.input_params.meta.q_max_seq_len = 1;
  const std::vector<int32_t> seq_lens = {1, 1};
  forward_input.input_params.attention.host.kv_seq_lens = seq_lens;
  forward_input.input_params.attention.host.q_seq_lens = seq_lens;
  forward_input.input_params.attention.host.q_cu_seq_lens = {1, 2};
  forward_input.input_params.attention.host.kv_cache_tokens_nums = {0, 0};
  forward_input.input_params.attention.host.new_cache_slots = {0, 0};
  forward_input.input_params.attention.device.kv_seq_lens =
      torch::tensor(seq_lens, int_options);
  forward_input.input_params.attention.device.q_seq_lens =
      torch::tensor(seq_lens, int_options);
  forward_input.input_params.attention.device.q_cu_seq_lens =
      torch::tensor(std::vector<int32_t>({1, 2}), int_options);
  forward_input.input_params.attention.device.kv_cache_tokens_nums =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.input_params.attention.device.new_cache_slots =
      torch::tensor(std::vector<int32_t>({0, 0}), int_options);
  forward_input.input_params.attention.device.block_tables =
      create_2d_tensor(std::vector<std::vector<int32_t>>{{0}, {0}});
  forward_input.input_params.attention.host.block_tables =
      forward_input.input_params.attention.device.block_tables;
  forward_input.input_params.embedding.linear_state_ids = {4, 6};

  TransferKVInfo transfer_info;
  transfer_info.request_id = "dsv4-round-trip";
  transfer_info.reservation_id = "reservation-round-trip";
  transfer_info.rank_local_mapping = true;
  KVTransferMapping transfer_mapping;
  transfer_mapping.group_id = cache_group_id(BlockType::KV);
  transfer_mapping.local_ids = {11, 12};
  transfer_mapping.remote_ids = {101, 102};
  transfer_info.mappings.emplace_back(std::move(transfer_mapping));
  forward_input.transfer_kv_infos.emplace_back(std::move(transfer_info));

  bool is_creator = false;
  auto shm_name =
      ForwardSharedMemoryManager::create_unique_name("batch_test_linear_state",
                                                     /*dp_group=*/0,
                                                     ForwardType::RAW_INPUT,
                                                     /*rank=*/0);
  ForwardSharedMemoryManager writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  ForwardSharedMemoryManager reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput from_shm;
  ASSERT_TRUE(reader_manager.input_read(from_shm, torch::Device(torch::kCPU)));
  EXPECT_EQ(from_shm.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({4, 6}));
  ASSERT_EQ(from_shm.transfer_kv_infos.size(), 1u);
  EXPECT_EQ(from_shm.transfer_kv_infos[0].request_id, "dsv4-round-trip");
  EXPECT_EQ(from_shm.transfer_kv_infos[0].reservation_id,
            "reservation-round-trip");
  EXPECT_TRUE(from_shm.transfer_kv_infos[0].rank_local_mapping);
  ASSERT_EQ(from_shm.transfer_kv_infos[0].mappings.size(), 1u);
  const KVTransferMapping& from_shm_mapping =
      from_shm.transfer_kv_infos[0].mappings[0];
  EXPECT_EQ(from_shm_mapping.group_id, cache_group_id(BlockType::KV));
  EXPECT_EQ(from_shm_mapping.local_ids, (std::vector<uint64_t>{11, 12}));
  EXPECT_EQ(from_shm_mapping.remote_ids, (std::vector<uint64_t>{101, 102}));

  forward_input.input_params.clear_linear_attention_state();
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput legacy_from_shm;
  ASSERT_TRUE(
      reader_manager.input_read(legacy_from_shm, torch::Device(torch::kCPU)));
  EXPECT_EQ(legacy_from_shm.input_params.embedding.linear_state_ids,
            std::vector<int32_t>({-1, -1}));
}

TEST(BatchTest, SharedMemoryRoundTripPreservesEmptyRankTensors) {
  ForwardInput forward_input;
  auto int_options =
      torch::TensorOptions().dtype(torch::kInt).device(torch::kCPU);
  forward_input.token_ids = torch::empty({0}, int_options);
  forward_input.token_ids_host = forward_input.token_ids;
  forward_input.positions = torch::empty({0}, int_options);
  forward_input.positions_host = forward_input.positions;
  forward_input.input_params.meta.batch_forward_type = BatchForwardType::DECODE;
  forward_input.input_params.meta.num_sequences = 0;
  forward_input.input_params.attention.device.q_seq_lens =
      torch::empty({0}, int_options);
  forward_input.input_params.attention.device.kv_seq_lens =
      torch::empty({0}, int_options);

  bool is_creator = false;
  auto shm_name =
      ForwardSharedMemoryManager::create_unique_name("batch_test_empty_rank",
                                                     /*dp_group=*/0,
                                                     ForwardType::RAW_INPUT,
                                                     /*rank=*/0);
  ForwardSharedMemoryManager writer_manager(
      shm_name, 1 << 20, is_creator, ForwardType::RAW_INPUT);
  bool is_reader_creator = false;
  ForwardSharedMemoryManager reader_manager(
      shm_name, 1 << 20, is_reader_creator, ForwardType::RAW_INPUT);
  ASSERT_TRUE(writer_manager.input_write(forward_input));

  ForwardInput from_shm;
  ASSERT_TRUE(reader_manager.input_read(from_shm, torch::Device(torch::kCPU)));

  EXPECT_TRUE(from_shm.token_ids.defined());
  EXPECT_EQ(from_shm.token_ids.numel(), 0);
  EXPECT_EQ(from_shm.token_ids.dim(), 1);
  EXPECT_TRUE(from_shm.positions.defined());
  EXPECT_EQ(from_shm.positions.numel(), 0);
  EXPECT_EQ(from_shm.positions.dim(), 1);
  EXPECT_TRUE(from_shm.input_params.attention.device.q_seq_lens.defined());
  EXPECT_EQ(from_shm.input_params.attention.device.q_seq_lens.numel(), 0);
  EXPECT_TRUE(from_shm.input_params.attention.device.kv_seq_lens.defined());
  EXPECT_EQ(from_shm.input_params.attention.device.kv_seq_lens.numel(), 0);
}

TEST(BatchTest, SampleRequestProcessesAllMatchedRawOutputs) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  sampling_param.top_logprobs = 2;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  std::vector<SampleSlot> sample_slots;
  SampleSlot slot0;
  slot0.request_id = "sample-req";
  slot0.sample_id = 0;
  slot0.token_position = 2;
  sample_slots.push_back(slot0);
  SampleSlot slot1 = slot0;
  slot1.sample_id = 1;
  slot1.token_position = 5;
  sample_slots.push_back(slot1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.request_timing = std::make_shared<RequestTiming>();
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13, 14},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(
      make_raw_sample_output(101, -0.10f, {101, 111}, {-0.10f, -1.0f}));
  raw_output.outputs.push_back(
      make_raw_sample_output(202, -0.20f, {202, 212}, {-0.20f, -2.0f}));
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);
  EXPECT_FALSE(seq_params.request_timing->has_generated_token());

  const size_t prompt_tokens = seq.num_prompt_tokens();
  EXPECT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[prompt_tokens], 101);
  EXPECT_EQ(seq.tokens()[prompt_tokens + 1], 202);

  const auto& logprobs = seq.logprob_state()->get_logprobs();
  ASSERT_TRUE(logprobs[prompt_tokens].has_value());
  ASSERT_TRUE(logprobs[prompt_tokens + 1].has_value());
  EXPECT_FLOAT_EQ(logprobs[prompt_tokens].value(), -0.10f);
  EXPECT_FLOAT_EQ(logprobs[prompt_tokens + 1].value(), -0.20f);

  const auto& top_tokens = seq.logprob_state()->get_top_tokens();
  ASSERT_EQ(top_tokens[prompt_tokens].size(), 2);
  ASSERT_EQ(top_tokens[prompt_tokens + 1].size(), 2);
  EXPECT_EQ(top_tokens[prompt_tokens][0], 101);
  EXPECT_EQ(top_tokens[prompt_tokens + 1][0], 202);
}

TEST(BatchTest, SampleRequestDistributesRawOutputsAcrossSequences) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  std::vector<SampleSlot> sample_slots_seq1;
  SampleSlot seq1_slot;
  seq1_slot.request_id = "sample-req-1";
  seq1_slot.sample_id = 0;
  seq1_slot.token_position = 2;
  sample_slots_seq1.push_back(seq1_slot);
  seq_params.sample_slots = &sample_slots_seq1;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder1("", 1, false, false);
  Sequence seq1(/*index=*/0,
                /*token_ids=*/{1, 21, 22, 23},
                input_embedding,
                mm_data,
                std::move(decoder1),
                seq_params);
  seq1.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  std::vector<SampleSlot> sample_slots_seq2;
  SampleSlot seq2_slot0;
  seq2_slot0.request_id = "sample-req-2";
  seq2_slot0.sample_id = 0;
  seq2_slot0.token_position = 1;
  sample_slots_seq2.push_back(seq2_slot0);
  SampleSlot seq2_slot1 = seq2_slot0;
  seq2_slot1.sample_id = 1;
  seq2_slot1.token_position = 3;
  sample_slots_seq2.push_back(seq2_slot1);
  seq_params.sample_slots = &sample_slots_seq2;

  IncrementalDecoder decoder2("", 2, false, false);
  Sequence seq2(/*index=*/1,
                /*token_ids=*/{1, 31, 32},
                input_embedding,
                mm_data,
                std::move(decoder2),
                seq_params);
  seq2.kv_state().add_blocks(BlockType::KV, manager.allocate(1));

  Batch batch({&seq1, &seq2});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(111, -0.11f));
  raw_output.outputs.push_back(make_raw_sample_output(221, -0.21f));
  raw_output.outputs.push_back(make_raw_sample_output(222, -0.22f));
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  const size_t seq1_prompt_tokens = seq1.num_prompt_tokens();
  EXPECT_EQ(seq1.num_generated_tokens(), 1);
  EXPECT_EQ(seq1.tokens()[seq1_prompt_tokens], 111);

  const size_t seq2_prompt_tokens = seq2.num_prompt_tokens();
  EXPECT_EQ(seq2.num_generated_tokens(), 2);
  EXPECT_EQ(seq2.tokens()[seq2_prompt_tokens], 221);
  EXPECT_EQ(seq2.tokens()[seq2_prompt_tokens + 1], 222);
}

TEST(BatchTest, SampleRequestFallsBackToEmptyPlaceholderOnPartialRawOutputs) {
  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  sampling_param.logprobs = true;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  std::vector<SampleSlot> sample_slots;
  SampleSlot slot0;
  slot0.request_id = "sample-req";
  slot0.sample_id = 0;
  slot0.token_position = 2;
  sample_slots.push_back(slot0);
  SampleSlot slot1 = slot0;
  slot1.sample_id = 1;
  slot1.token_position = 4;
  sample_slots.push_back(slot1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.sample_slots = &sample_slots;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = true;
  seq_params.enable_schedule_overlap = false;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11, 12, 13},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(2));

  Batch batch({&seq});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.outputs.push_back(make_raw_sample_output(301, -0.30f));
  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  const size_t prompt_tokens = seq.num_prompt_tokens();
  EXPECT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[prompt_tokens], 301);
  EXPECT_EQ(seq.tokens()[prompt_tokens + 1], seq.tokens()[0]);

  const auto& logprobs = seq.logprob_state()->get_logprobs();
  ASSERT_TRUE(logprobs[prompt_tokens].has_value());
  EXPECT_FALSE(logprobs[prompt_tokens + 1].has_value());
}

TEST(BatchTest, KeepTargetsForOverlapReplacement) {
  ScopedScheduleOverlap schedule_overlap(true);

  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(1);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput fake_output;
  fake_output.outputs.push_back(make_raw_sample_output(-1, std::nullopt));
  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], -1);
  EXPECT_EQ(seq.kv_state().kv_cache_tokens_num(), seq.num_prompt_tokens());
  EXPECT_FALSE(seq.finished());

  RawForwardOutput real_output;
  real_output.outputs.push_back(make_raw_sample_output(101, -0.1f));
  batch.process_sample_output(real_output, /*replace_fake_token=*/true);

  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);
  EXPECT_EQ(seq.kv_state().kv_cache_tokens_num(), seq.num_prompt_tokens());
  EXPECT_TRUE(seq.finished());
}

TEST(BatchTest, JsonObjectErrorFailsOnlyOwningRequestWithoutTokenCommit) {
  ScopedScheduleOverlap schedule_overlap(true);

  BlockManager::Options options;
  options.num_blocks(16).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);

  Sequence failed = make_overlap_sequence({1, 10, 11},
                                          /*seq_capacity=*/32,
                                          &sampling_param,
                                          &stopping_checker,
                                          "req-error",
                                          /*sequence_index=*/0);
  Sequence failed_peer = make_overlap_sequence({1, 20, 21},
                                               /*seq_capacity=*/32,
                                               &sampling_param,
                                               &stopping_checker,
                                               "req-error",
                                               /*sequence_index=*/1);
  Sequence healthy = make_overlap_sequence({1, 30, 31},
                                           /*seq_capacity=*/32,
                                           &sampling_param,
                                           &stopping_checker,
                                           "req-healthy",
                                           /*sequence_index=*/0);
  for (Sequence* sequence :
       std::vector<Sequence*>{&failed, &failed_peer, &healthy}) {
    sequence->kv_state().add_blocks(BlockType::KV, manager.allocate(1));
    sequence->kv_state().incr_kv_cache_tokens_num(
        sequence->num_prompt_tokens() - 1);
  }

  Batch batch({&failed, &failed_peer, &healthy});
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput fake_output;
  fake_output.outputs = {make_raw_sample_output(-1, std::nullopt),
                         make_raw_sample_output(-2, std::nullopt),
                         make_raw_sample_output(-3, std::nullopt)};
  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);

  RawForwardOutput real_output;
  real_output.outputs = {make_raw_sample_output(101, std::nullopt),
                         make_raw_sample_output(102, std::nullopt),
                         make_raw_sample_output(103, std::nullopt)};
  real_output.json_object_errors = {
      {failed.sample_sequence_id(), "missing prior sampled output row"}};
  batch.process_sample_output(real_output, /*replace_fake_token=*/true);

  EXPECT_EQ(failed.num_generated_tokens(), 1u);
  EXPECT_EQ(failed.tokens()[failed.num_prompt_tokens()], -1);
  ASSERT_TRUE(failed.error_status().has_value());
  EXPECT_FALSE(failed.error_status()->ok());
  EXPECT_TRUE(failed.finished());

  EXPECT_EQ(failed_peer.num_generated_tokens(), 1u);
  EXPECT_EQ(failed_peer.tokens()[failed_peer.num_prompt_tokens()], -2);
  ASSERT_TRUE(failed_peer.error_status().has_value());
  EXPECT_FALSE(failed_peer.error_status()->ok());
  EXPECT_TRUE(failed_peer.finished());

  EXPECT_EQ(healthy.num_generated_tokens(), 1u);
  EXPECT_EQ(healthy.tokens()[healthy.num_prompt_tokens()], 103);
  EXPECT_FALSE(healthy.error_status().has_value());
  EXPECT_FALSE(healthy.finished());
}

TEST(BatchTest, JsonObjectErrorForUnknownSequenceDies) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  Sequence sequence = make_basic_sequence({1, 2, 3});
  sequence.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  Batch batch(&sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput raw_output;
  raw_output.json_object_errors = {
      {"unknown-request#0", "missing prior sampled output row"}};
  EXPECT_DEATH(
      batch.process_sample_output(raw_output, /*replace_fake_token=*/false),
      "unknown sampled sequence id");
}

TEST(BatchTest, JsonObjectErrorFailsUnscheduledSiblingSequence) {
  BlockManager::Options options;
  options.num_blocks(8).kv_block_size(4);
  BlockManagerImpl manager(options);
  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(4);
  RequestState request_state(
      "prompt",
      std::vector<int32_t>{1, 2, 3},
      sampling_param,
      SchedulerParam{},
      stopping_checker,
      /*seq_capacity=*/32,
      /*n=*/2,
      /*best_of=*/2,
      /*logprobs=*/false,
      /*stream=*/false,
      /*echo=*/false,
      /*skip_special_tokens=*/true,
      /*enable_schedule_overlap=*/true,
      [](const RequestOutput&) { return true; },
      OutputsFunc{});
  Request request("req-shared", "", "", std::move(request_state));
  ASSERT_TRUE(request.expand_sequences(/*share_prefix=*/false));
  ASSERT_EQ(request.sequences().size(), 2u);
  for (const auto& sequence : request.sequences()) {
    sequence->kv_state().add_blocks(BlockType::KV, manager.allocate(1));
    sequence->kv_state().incr_kv_cache_tokens_num(
        sequence->num_prompt_tokens() - 1);
  }

  Sequence* scheduled_sequence = request.sequences()[0].get();
  Batch batch(scheduled_sequence);
  (void)batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());
  RawForwardOutput raw_output;
  raw_output.json_object_errors = {{scheduled_sequence->sample_sequence_id(),
                                    "missing prior sampled output row"}};

  batch.process_sample_output(raw_output, /*replace_fake_token=*/false);

  EXPECT_TRUE(request.finished());
  ASSERT_TRUE(request.error_status().has_value());
  for (const auto& sequence : request.sequences()) {
    EXPECT_TRUE(sequence->finished());
    ASSERT_TRUE(sequence->error_status().has_value());
    EXPECT_EQ(sequence->error_status()->message(),
              request.error_status()->message());
    EXPECT_EQ(sequence->num_generated_tokens(), 0u);
  }
}

TEST(BatchTest, OverlapMTPReplacementSkipsPreemptedSequenceWithoutKVBlocks) {
  ScopedScheduleOverlap schedule_overlap(true);

  const uint32_t n_blocks = 8;
  const uint32_t block_size = 4;
  BlockManager::Options options;
  options.num_blocks(n_blocks).kv_block_size(block_size);
  BlockManagerImpl manager(options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(2);

  SequenceParams seq_params;
  seq_params.seq_capacity = 32;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = true;

  torch::Tensor input_embedding;
  MMData mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  Sequence seq(/*index=*/0,
               /*token_ids=*/{1, 10, 11},
               input_embedding,
               mm_data,
               std::move(decoder),
               seq_params);
  seq.kv_state().add_blocks(BlockType::KV, manager.allocate(1));
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput fake_output;
  fake_output.outputs.push_back(make_raw_sample_output(-1, std::nullopt));

  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);
  EXPECT_EQ(seq.num_generated_tokens(), 1);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], -1);

  seq.reset();
  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::KV), 0);

  RawSampleOutput real_sample_output;
  RawToken real_token_0;
  real_token_0.id = 101;
  real_sample_output.tokens.push_back(real_token_0);
  RawToken real_token_1;
  real_token_1.id = 102;
  real_sample_output.tokens.push_back(real_token_1);
  RawForwardOutput real_output;
  real_output.outputs.push_back(std::move(real_sample_output));

  EXPECT_NO_FATAL_FAILURE(
      batch.process_sample_output(real_output, /*replace_fake_token=*/true));
  EXPECT_EQ(seq.num_generated_tokens(), 1);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);
  EXPECT_EQ(seq.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(seq.accepted_length(), 0u);
}

TEST(BatchTest, OverlapMTPReplacementKeepsCompositeKvBlocks) {
  ScopedScheduleOverlap schedule_overlap(true);

  const uint32_t base_block_size = 128;
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  CompositeBlockManager::Options options;
  const uint32_t swa_blocks_per_seq = static_cast<uint32_t>(
      get_swa_blocks_per_seq(window_size, base_block_size));
  options.num_blocks(base_num_blocks).kv_block_size(base_block_size);
  options.kv_block_size(base_block_size);
  options.block_pools()[BlockType::KV] = base_num_blocks;
  options.swa_block_size(base_block_size)
      .sliding_window_size(window_size)
      .swa_blocks_per_seq(swa_blocks_per_seq);
  options.block_pools()[BlockType::SWA] = 20;
  CompositeBlockManager manager(build_composite_leaves(options), options);

  RequestSamplingParam sampling_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(8);

  Sequence seq = make_overlap_sequence(
      {1, 10, 11}, /*seq_capacity=*/128, &sampling_param, &stopping_checker);
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_prompt_tokens()));
  ASSERT_GT(seq.kv_state().num_blocks(BlockType::KV), 0u);
  ASSERT_GT(seq.kv_state().current_max_tokens_capacity(), 0u);
  seq.kv_state().incr_kv_cache_tokens_num(seq.num_prompt_tokens() - 1);

  Batch batch({&seq});
  batch.prepare_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_bach_size=*/0, ModelArgs());

  RawForwardOutput fake_output;
  RawSampleOutput fake_sample_output;
  RawToken fake_token;
  fake_token.id = -1;
  fake_sample_output.tokens.push_back(fake_token);
  fake_output.outputs.push_back(std::move(fake_sample_output));
  batch.process_sample_output(fake_output, /*replace_fake_token=*/false);

  RawForwardOutput real_output;
  RawSampleOutput real_sample_output;
  RawToken real_token_0;
  real_token_0.id = 101;
  real_sample_output.tokens.push_back(real_token_0);
  RawToken real_token_1;
  real_token_1.id = 102;
  real_sample_output.tokens.push_back(real_token_1);
  real_output.outputs.push_back(std::move(real_sample_output));
  batch.process_sample_output(real_output, /*replace_fake_token=*/true);

  ASSERT_EQ(seq.num_generated_tokens(), 2);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens()], 101);
  EXPECT_EQ(seq.tokens()[seq.num_prompt_tokens() + 1], 102);
  EXPECT_EQ(seq.kv_state().kv_cache_tokens_num(), seq.num_prompt_tokens() + 1);
}

TEST(BatchTest, DPBalanceShufflePreservesSequenceAndBudgetAlignment) {
#if defined(USE_NPU)
  class ScopedDpBalanceConfig final {
   public:
    ScopedDpBalanceConfig()
        : kernel_(KernelConfig::get_instance()),
          parallel_(ParallelConfig::get_instance()) {
      KernelConfig::get_instance().enable_customize_mla_kernel(true);
      ParallelConfig::get_instance().enable_dp_balance(true);
    }
    ~ScopedDpBalanceConfig() {
      KernelConfig::get_instance() = kernel_;
      ParallelConfig::get_instance() = parallel_;
    }

   private:
    KernelConfig kernel_;
    ParallelConfig parallel_;
  } config;
  BlockManager::Options options;
  options.num_blocks(64).kv_block_size(128);
  BlockManagerImpl manager(options);
  std::vector<std::unique_ptr<Sequence>> sequences;
  sequences.reserve(49);
  Batch batch;
  for (uint32_t index = 0; index < 49; ++index) {
    const uint32_t cached_tokens = index == 0 ? 99 : index;
    sequences.emplace_back(std::make_unique<Sequence>(make_basic_sequence(
        std::vector<int32_t>(cached_tokens + 1, static_cast<int32_t>(index)),
        index)));
    Sequence* sequence = sequences.back().get();
    sequence->kv_state().add_blocks(BlockType::KV, manager.allocate(1));
    sequence->kv_state().set_kv_cache_tokens_num(cached_tokens);
    batch.add(sequence, /*allowed_max_token=*/index + 1);
  }
  ModelArgs args;
  const ForwardInput input = batch.prepare_forward_input(args, nullptr);
  const std::vector<Sequence*> ordered = batch.get_sequences();
  ASSERT_EQ(ordered.size(), sequences.size());
  EXPECT_EQ(ordered[48], sequences[0].get());
  EXPECT_EQ(ordered[0], sequences[48].get());
  EXPECT_EQ(ordered[24], sequences[1].get());
  const auto& budgets = batch.get_allowed_max_tokens();
  ASSERT_EQ(budgets.size(), ordered.size());
  for (size_t row = 0; row < ordered.size(); ++row) {
    EXPECT_EQ(budgets[row],
              static_cast<uint32_t>(ordered[row]->tokens()[0]) + 1);
    EXPECT_EQ(input.token_ids[row].item<int32_t>(), ordered[row]->tokens()[0]);
  }
#else
  GTEST_SKIP() << "DP-balance shuffle is an NPU-only serving path";
#endif
}

TEST(BatchTest, TypedBlockTablesExportsAllFourTypesSingleAndParallelAndPad) {
  BlockManager::Options kv_opts;
  kv_opts.num_blocks(64).kv_block_size(4);
  BlockManagerImpl kv_manager(kv_opts);
  BlockManagerImpl swa_manager(kv_opts);
  BlockManagerImpl linear_manager(kv_opts);
  BlockManagerImpl emb_manager(kv_opts);

  ModelArgs args;
  args.layer_types({"linear_attention", "full_attention"});

  std::vector<std::unique_ptr<Sequence>> sequences;
  std::vector<Sequence*> seq_ptrs;
  std::vector<uint32_t> allowed_tokens;
  std::vector<Block> seq0_kv = kv_manager.allocate(2);
  std::vector<Block> seq0_swa = swa_manager.allocate(2);
  std::vector<Block> seq0_lin = linear_manager.allocate(2);
  std::vector<Block> seq0_emb = emb_manager.allocate(1);
  const int32_t s0_kv0 = seq0_kv[0].id();
  const int32_t s0_kv1 = seq0_kv[1].id();
  const int32_t s0_swa0 = seq0_swa[0].id();
  const int32_t s0_swa1 = seq0_swa[1].id();
  const int32_t s0_lin_read = seq0_lin[0].id();
  const int32_t s0_lin_write = seq0_lin[1].id();
  const int32_t s0_emb = seq0_emb[0].id();

  std::vector<Block> seq1_kv = kv_manager.allocate(1);
  std::vector<Block> seq1_swa = swa_manager.allocate(1);
  std::vector<Block> seq1_lin = linear_manager.allocate(1);
  std::vector<Block> seq1_emb = emb_manager.allocate(1);
  const int32_t s1_kv0 = seq1_kv[0].id();
  const int32_t s1_swa0 = seq1_swa[0].id();
  const int32_t s1_lin_slot = seq1_lin[0].id();
  const int32_t s1_emb = seq1_emb[0].id();

  sequences.emplace_back(std::make_unique<Sequence>(
      make_basic_sequence({1, 2, 3, 4, 5}, /*seq_id=*/0)));
  sequences[0]->kv_state().add_blocks(BlockType::KV, std::move(seq0_kv));
  sequences[0]->kv_state().add_blocks(BlockType::SWA, std::move(seq0_swa));
  sequences[0]->kv_state().add_blocks(BlockType::LINEAR, std::move(seq0_lin));
  sequences[0]->kv_state().add_blocks(BlockType::EMBEDDING,
                                      std::move(seq0_emb));
  sequences[0]->kv_state().set_kv_cache_tokens_num(4);

  sequences.emplace_back(
      std::make_unique<Sequence>(make_basic_sequence({6, 7, 8}, /*seq_id=*/1)));
  sequences[1]->kv_state().add_blocks(BlockType::KV, std::move(seq1_kv));
  sequences[1]->kv_state().add_blocks(BlockType::SWA, std::move(seq1_swa));
  sequences[1]->kv_state().add_blocks(BlockType::LINEAR, std::move(seq1_lin));
  sequences[1]->kv_state().add_blocks(BlockType::EMBEDDING,
                                      std::move(seq1_emb));
  sequences[1]->kv_state().set_kv_cache_tokens_num(2);

  for (auto& seq : sequences) {
    seq_ptrs.push_back(seq.get());
    allowed_tokens.push_back(1);
  }

  // Single-threaded build with padding to min_decoding_batch_size=3.
  BatchInputBuilder single_builder(seq_ptrs,
                                   allowed_tokens,
                                   /*input_embeddings_vec=*/{},
                                   /*mm_data_vec=*/{},
                                   /*swap_blocks=*/nullptr,
                                   /*batch_id=*/1,
                                   &args,
                                   BatchForwardType::DECODE,
                                   /*cp_size=*/1,
                                   /*thread_pool=*/nullptr,
                                   /*commit_sequence_state=*/false);
  const ForwardInput single_input = single_builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/3);
  const auto& host_tables = single_input.input_params.host_block_tables;
  ASSERT_TRUE(host_tables.contains(BlockType::KV));
  ASSERT_TRUE(host_tables.contains(BlockType::SWA));
  ASSERT_TRUE(host_tables.contains(BlockType::LINEAR));
  ASSERT_TRUE(host_tables.contains(BlockType::EMBEDDING));
  EXPECT_FALSE(single_input.input_params.attention.host.block_tables.defined());

  EXPECT_TRUE(
      torch::equal(host_tables.at(BlockType::KV),
                   torch::tensor({{s0_kv0, s0_kv1}, {s1_kv0, -1}, {-1, -1}},
                                 torch::kInt32)));
  EXPECT_TRUE(
      torch::equal(host_tables.at(BlockType::SWA),
                   torch::tensor({{s0_swa0, s0_swa1}, {s1_swa0, -1}, {-1, -1}},
                                 torch::kInt32)));
  EXPECT_TRUE(torch::equal(
      host_tables.at(BlockType::LINEAR),
      torch::tensor({{s0_lin_write, s0_lin_read}, {s1_lin_slot, s1_lin_slot}},
                    torch::kInt32)));
  EXPECT_TRUE(torch::equal(host_tables.at(BlockType::EMBEDDING),
                           torch::tensor({{s0_emb}, {s1_emb}}, torch::kInt32)));

  // Multi-threaded merge must match single-threaded TypedBlockTables exactly.
  ThreadPool pool(2);
  BatchInputBuilder parallel_builder(seq_ptrs,
                                     allowed_tokens,
                                     /*input_embeddings_vec=*/{},
                                     /*mm_data_vec=*/{},
                                     /*swap_blocks=*/nullptr,
                                     /*batch_id=*/2,
                                     &args,
                                     BatchForwardType::DECODE,
                                     /*cp_size=*/1,
                                     &pool,
                                     /*commit_sequence_state=*/false);
  const ForwardInput parallel_input = parallel_builder.build_forward_input(
      /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/3);
  const auto& par_tables = parallel_input.input_params.host_block_tables;
  ASSERT_EQ(par_tables.size(), host_tables.size());
  for (const BlockType bt : {BlockType::KV,
                             BlockType::SWA,
                             BlockType::EMBEDDING,
                             BlockType::LINEAR}) {
    ASSERT_TRUE(par_tables.contains(bt));
    EXPECT_TRUE(torch::equal(par_tables.at(bt), host_tables.at(bt)));
  }
}

}  // namespace xllm
