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

#include "composite_block_manager.h"

#include <gtest/gtest.h>

#include <map>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/batch/batch.h"
#include "core/framework/block/block_manager_impl.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/block/concurrent_block_manager_impl.h"
#include "core/framework/block/embedding_block_manager.h"
#include "framework/block/block_manager_test_access.h"
#include "framework/block/block_utils.h"
#include "framework/block/linear_state_block_manager.h"
#include "framework/block/sliding_window_block_manager.h"
#include "framework/config/scheduler_config.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "tests/core/framework/block/mm_test_utils.h"

namespace xllm {

namespace {

constexpr uint32_t kMaxTokensPerBatch = 1280;
constexpr uint32_t kCompressedBlockTokenSize = kDsv4FixedBlockSize;

CompositeBlockManager::Options MakeCompositeOptions(
    uint32_t base_num_blocks,
    uint32_t block_size,
    uint32_t window_size,
    uint32_t max_seqs_per_batch,
    uint32_t kv_block_size = kCompressedBlockTokenSize) {
  const uint32_t swa_blocks_per_seq =
      static_cast<uint32_t>(get_swa_blocks_per_seq(window_size, block_size));
  const uint32_t burst_blocks =
      (kMaxTokensPerBatch + block_size - 1) / block_size;
  const uint32_t swa_num_blocks = swa_blocks_per_seq * max_seqs_per_batch +
                                  burst_blocks + max_seqs_per_batch + 2;
  const uint32_t compressed_num_blocks =
      base_num_blocks * block_size / kv_block_size;
  CompositeBlockManager::Options opts;
  opts.num_blocks(compressed_num_blocks).kv_block_size(kv_block_size);
  opts.kv_block_size(static_cast<int32_t>(kv_block_size));
  opts.block_pools()[BlockType::KV] = compressed_num_blocks;
  opts.swa_block_size(static_cast<int32_t>(block_size))
      .sliding_window_size(window_size)
      .swa_blocks_per_seq(swa_blocks_per_seq);
  opts.block_pools()[BlockType::SWA] = swa_num_blocks;
  return opts;
}

TEST(CompositeBlockManagerTest, BlockUtilizationUsesIndividualLeafCapacity) {
  CompositeBlockManager::Options options = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      /*block_size=*/128,
      /*window_size=*/256,
      /*max_seqs_per_batch=*/2);
  options.enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_leaves(options), options);

  const std::unordered_map<BlockType, double> initial =
      manager.block_utilization_by_type();
  EXPECT_EQ(initial.size(), 2u);
  EXPECT_DOUBLE_EQ(initial.at(BlockType::SWA), 0.0);
  EXPECT_DOUBLE_EQ(initial.at(BlockType::KV), 0.0);

  std::vector<Block> allocated =
      manager.allocate_blocks(BlockType::KV, /*num_blocks=*/1);
  ASSERT_EQ(allocated.size(), 1u);
  const std::unordered_map<BlockType, double> utilization =
      manager.block_utilization_by_type();
  EXPECT_GT(utilization.at(BlockType::KV), 0.0);
  EXPECT_DOUBLE_EQ(utilization.at(BlockType::SWA), 0.0);
  allocated.clear();

  options.kv_block_size(128);
  options.kv_block_size(128);
  CompositeBlockManager v41_manager(build_composite_leaves(options), options);
  allocated = v41_manager.allocate_blocks(BlockType::KV, /*num_blocks=*/1);
  ASSERT_EQ(allocated.size(), 1u);
  const std::unordered_map<BlockType, double> v41_utilization =
      v41_manager.block_utilization_by_type();
  EXPECT_EQ(v41_utilization.size(), 2u);
  EXPECT_DOUBLE_EQ(v41_utilization.at(BlockType::SWA), 0.0);
  EXPECT_GT(v41_utilization.at(BlockType::KV), 0.0);
  allocated.clear();
}

TEST(CompositeBlockManagerTest,
     HistoryLeafUsesDeclaredSpanWithoutModelIdentity) {
  CompositeBlockManager::Options options = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      /*block_size=*/128,
      /*window_size=*/128,
      /*max_seqs_per_batch=*/1);
  constexpr int32_t kHistoryBlockSize = 384;
  options.kv_block_size(kHistoryBlockSize);
  options.kv_block_size(kHistoryBlockSize);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  EXPECT_EQ(manager.leaf_entries().at(BlockType::KV).leaf->block_size(),
            kHistoryBlockSize);
  EXPECT_EQ(manager.leaf_entries().at(BlockType::SWA).leaf->block_size(), 128u);
}

TEST(CompositeBlockManagerTest, ZeroCapacityLeafStillReportsItsType) {
  CompositeBlockManager::Options options = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      /*block_size=*/128,
      /*window_size=*/256,
      /*max_seqs_per_batch=*/2);
  options.enable_prefix_cache(false);
  auto leaves = build_composite_leaves(options);
  BlockManager::Options compressed_options =
      leaves.at(BlockType::KV).leaf->options();
  // Block 0 is reserved for padding; one physical block has zero capacity.
  compressed_options.num_blocks(1);
  auto empty_compressed =
      std::make_unique<BlockManagerImpl>(compressed_options);
  ASSERT_EQ(empty_compressed->num_total_blocks(), 0u);
  leaves.at(BlockType::KV).leaf = std::move(empty_compressed);

  CompositeBlockManager manager(std::move(leaves), options);
  const std::unordered_map<BlockType, double> utilization =
      manager.block_utilization_by_type();
  ASSERT_EQ(utilization.size(), 2u);
  EXPECT_DOUBLE_EQ(utilization.at(BlockType::KV), 0.0);
  EXPECT_DOUBLE_EQ(utilization.at(BlockType::SWA), 0.0);
}

void set_swa_capacity_for_token_budget(CompositeBlockManager::Options* options,
                                       uint32_t max_tokens_per_batch,
                                       uint32_t max_seqs_per_batch = 4) {
  ASSERT_NE(options, nullptr);
  uint32_t& swa_pool_blocks = options->block_pools().at(BlockType::SWA);
  const uint32_t block_size = static_cast<uint32_t>(options->swa_block_size());
  ASSERT_GT(block_size, 0u);
  const uint32_t burst_blocks =
      (max_tokens_per_batch + block_size - 1) / block_size;
  const uint32_t max_seqs = std::max(max_seqs_per_batch, 1u);
  const uint32_t swa_num_blocks =
      options->swa_blocks_per_seq() * max_seqs + burst_blocks + max_seqs + 2;
  swa_pool_blocks = swa_num_blocks;
}

constexpr uint32_t kBaseBlockSize = 128;
constexpr uint32_t kCompressedUnitTokens = kCompressedBlockTokenSize;

// Shortest repeated prompt, no shorter than `min_units` compressed units, whose
// exact-repeat hit still spans one SWA window after dropping the last unit.
inline size_t repeat_hit_prompt_tokens(size_t min_units, uint32_t window_size) {
  return std::max<size_t>(min_units * kCompressedUnitTokens,
                          window_size + kCompressedUnitTokens);
}

inline size_t CeilBlocks(size_t num_tokens, size_t block_size) {
  return (num_tokens + block_size - 1) / block_size;
}

inline size_t ExpectedSwaLogicalBlocks(size_t num_tokens) {
  return CeilBlocks(num_tokens, kBaseBlockSize);
}

// Creates a minimal Sequence for testing (same pattern as batch_test.cpp).
Sequence MakeTestSequence(size_t index,
                          const std::vector<int32_t>& prompt_token_ids,
                          const std::vector<SampleSlot>* sample_slots = nullptr,
                          const MMData* input_mm_data = nullptr,
                          uint64_t adapter_id = 0) {
  torch::Device device(Platform::type_torch(), 0);
  // Sequence keeps non-owning pointers to these parameters after this helper
  // returns, so they must outlive every sequence created here.
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker = [] {
    StoppingChecker checker;
    checker.set_max_generated_tokens(256);
    return checker;
  }();
  SequenceParams seq_params;
  seq_params.adapter_id = adapter_id;
  // Large enough to hold DSV4-scale prompts (>= a full compressed block = 2048
  // tokens). Individual tests can still use short prompts; sequence capacity
  // just has to bound `num_tokens + max_generated_tokens`.
  seq_params.seq_capacity = 65536;
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = false;
  seq_params.sample_slots = sample_slots;

  torch::Tensor input_embedding;
  const MMData empty_mm_data;
  const MMData& mm_data =
      input_mm_data == nullptr ? empty_mm_data : *input_mm_data;
  IncrementalDecoder decoder("", 1, false, false);
  return Sequence(index,
                  prompt_token_ids,
                  input_embedding,
                  mm_data,
                  std::move(decoder),
                  seq_params);
}

TEST(CompositeBlockManagerTest,
     PerDpProbeUsesResidentCacheWithoutMutatingSequence) {
  BlockManagerPool::Options options;
  options.num_blocks(32).kv_block_size(2).enable_prefix_cache(true);
  block_test::TestBlockManagerPool pool(options.dp_size(2));
  Sequence producer = MakeTestSequence(0, std::vector<int32_t>(8, 7));
  producer.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&producer));
  producer.kv_state().incr_kv_cache_tokens_num(8);
  pool.deallocate(&producer);
  Sequence consumer = MakeTestSequence(1, std::vector<int32_t>(8, 7));
  const auto free_before = pool.num_free_blocks();
  const auto used_before = pool.num_used_blocks();
  EXPECT_EQ(pool.prefix_hit_tokens_per_dp(consumer, {0, 1}),
            (std::vector<PrefixCacheHit>{{}, {.device_tokens = 6}}));
  EXPECT_EQ(pool.num_free_blocks(), free_before);
  EXPECT_EQ(pool.num_used_blocks(), used_before);
  EXPECT_LT(consumer.dp_rank(), 0);
  EXPECT_FALSE(consumer.has_any_blocks());
  Sequence other_adapter =
      MakeTestSequence(2, std::vector<int32_t>(8, 7), nullptr, nullptr, 42);
  EXPECT_EQ(pool.prefix_hit_tokens_per_dp(other_adapter, {0, 1}),
            (std::vector<PrefixCacheHit>(2)));
  consumer.set_dp_rank(1);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 6u);
  pool.deallocate(&consumer);
}

TEST(CompositeBlockManagerTest, SampleSelectorsRetainRequiredHiddenPositions) {
  for (const size_t position : {0u, 1u, 2048u, 2049u, 4096u, 4097u}) {
    SCOPED_TRACE(position);
    const CompositeBlockManager::Options options = MakeCompositeOptions(
        /*base_num_blocks=*/128,
        /*block_size=*/kBaseBlockSize,
        /*window_size=*/128,
        /*max_seqs_per_batch=*/32);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    const std::vector<int32_t> prompt(4099, /*value=*/7);
    Sequence cold = MakeTestSequence(/*index=*/0, prompt);
    ASSERT_TRUE(manager.allocate_sequence(&cold, prompt.size()));
    cold.kv_state().incr_kv_cache_tokens_num(prompt.size());
    manager.deallocate_for_sequence(&cold);
    cold.reset();

    // The earlier selector is deliberately second, so all slots must be read.
    const std::vector<SampleSlot> slots = {{"sample", 0, 4097},
                                           {"sample", 1, position}};
    Sequence selected = MakeTestSequence(/*index=*/1, prompt, &slots);
    const size_t forecast = manager.prefix_hit_tokens(selected);
    manager.allocate_shared_for_sequence(&selected);
    EXPECT_EQ(forecast, selected.kv_cache_tokens_num());
    const size_t source_position = position == 0 ? 0 : position - 1;
    const size_t expected =
        source_position / kCompressedBlockTokenSize * kCompressedBlockTokenSize;
    EXPECT_EQ(selected.kv_cache_tokens_num(), expected);
    EXPECT_LE(selected.kv_cache_tokens_num(), source_position);
    EXPECT_EQ(selected.kv_state().shared_blocks_num(BlockType::KV),
              expected / kCompressedBlockTokenSize);
    manager.deallocate_for_sequence(&selected);

    Sequence normal = MakeTestSequence(/*index=*/2, prompt);
    manager.allocate_shared_for_sequence(&normal);
    EXPECT_EQ(normal.kv_cache_tokens_num(), 4096u);
    manager.deallocate_for_sequence(&normal);
  }
}

// Blocks are keyed by BlockType in the sequence KVCacheState, not by
// sub-manager index. These helpers read the logical DSV4 groups by type.
std::vector<Block> SwaBlocks(Sequence& seq) {
  const Slice<Block> s = seq.kv_state().blocks(BlockType::SWA);
  return std::vector<Block>(s.begin(), s.end());
}
// C4 and C128 share one logical KV table. Physical dim differs by ratio, but
// the sequence stores a single BlockType::KV list for both.
std::vector<Block> KvBlocks(Sequence& seq) {
  const Slice<Block> s = seq.kv_state().blocks(BlockType::KV);
  return std::vector<Block>(s.begin(), s.end());
}

}  // namespace

TEST(CompositeBlockManagerTest, HostBlockAllocationNeverPublishesProgress) {
  CompositeBlockManager::Options options;
  options.num_blocks(16).kv_block_size(4).enable_host_offload(true);
  CompositeBlockManager device(build_composite_leaves(options), options);
  auto host_leaves = build_composite_leaves(options);
  host_leaves.at(BlockType::KV).participates_in_admission = false;
  CompositeBlockManager host(std::move(host_leaves), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(device.allocate_sequence(&sequence, 9));
  sequence.kv_state().set_kv_cache_tokens_num(8);
  const int32_t device_id = sequence.kv_state().blocks(BlockType::KV)[0].id();

  sequence.host_kv_state().add_blocks(BlockType::KV,
                                      host.allocate_blocks(BlockType::KV, 3));
  EXPECT_EQ(host.num_total_blocks(), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  for (const Block& block : sequence.host_kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(
      host.leaf_entries().at(BlockType::KV).leaf->num_blocks_in_prefix_cache(),
      0u);
  EXPECT_EQ(device.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  for (const Block& block : sequence.kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }
  for (const Block& block : sequence.host_kv_state().blocks(BlockType::KV)) {
    EXPECT_EQ(block.ref_count(), 1u);
  }

  sequence.host_kv_state().reset();
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV)[0].id(), device_id);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 8u);
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(host.leaf_entries().at(BlockType::KV).leaf->num_used_blocks(), 0u);
  device.deallocate_for_sequence(&sequence);
  sequence.reset();
  EXPECT_EQ(device.num_blocks_in_prefix_cache(), 2u);
}

TEST(CompositeBlockManagerTest, ExplicitPublicationEnablesHostOnlySharedMatch) {
  CompositeBlockManager::Options options;
  options.num_blocks(16).kv_block_size(4).enable_host_offload(true);
  CompositeBlockManager host(build_composite_leaves(options), options);
  Sequence source = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  source.host_kv_state().add_blocks(BlockType::KV,
                                    host.allocate_blocks(BlockType::KV, 2));
  auto& blocks = *source.host_kv_state().mutable_blocks(BlockType::KV);
  ASSERT_EQ(blocks.size(), 2u);
  for (size_t index = 0; index < blocks.size(); ++index) {
    blocks[index].set_hash_value(source.block_hashes(4)[index].data);
  }
  host.cache_blocks(BlockType::KV, blocks);
  EXPECT_EQ(host.num_blocks_in_prefix_cache(), 2u);
  EXPECT_EQ(source.host_kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 0u);
  for (const Block& block : blocks) {
    EXPECT_EQ(block.ref_count(), 2u);
  }

  Sequence hit = MakeTestSequence(1, std::vector<int32_t>(9, 7));
  hit.kv_state().set_prefix_cache_matched();
  host.allocate_shared_for_sequence(&hit, hit.host_kv_state());
  EXPECT_EQ(hit.host_kv_state().kv_cache_tokens_num(), 8u);
  EXPECT_EQ(hit.host_kv_state().num_cached_blocks(BlockType::KV), 2u);
  EXPECT_TRUE(hit.host_kv_state().prefix_cache_matched());
  EXPECT_FALSE(hit.kv_state().has_any_blocks());
  EXPECT_TRUE(hit.kv_state().prefix_cache_matched());
  hit.host_kv_state().reset();

  Sequence exact = MakeTestSequence(2, std::vector<int32_t>(8, 7));
  host.allocate_shared_for_sequence(&exact, exact.host_kv_state());
  EXPECT_EQ(exact.host_kv_state().kv_cache_tokens_num(), 4u);
  EXPECT_EQ(exact.host_kv_state().num_cached_blocks(BlockType::KV), 1u);
  exact.host_kv_state().reset();
  source.host_kv_state().reset();
  EXPECT_EQ(host.leaf_entries().at(BlockType::KV).leaf->num_used_blocks(), 0u);
}

TEST(CompositeBlockManagerTest, FailedGrowthRollsBackAllStagedLeaves) {
  CompositeBlockManager::Options options =
      MakeCompositeOptions(4096, 128, 128, 4);
  options.enable_prefix_cache(true).enable_host_offload(true);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(129, 7));
  BlockManager* c128 = manager.leaf_entries().at(BlockType::KV).leaf.get();
  auto held_blocks = c128->allocate(c128->num_free_blocks());
  std::map<BlockType, size_t> used_before;
  for (const auto& [type, entry] : manager.leaf_entries()) {
    used_before.emplace(type, entry.leaf->num_used_blocks());
  }

  EXPECT_FALSE(manager.allocate_sequence(&sequence, 128));
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
  for (const auto& [type, entry] : manager.leaf_entries()) {
    EXPECT_EQ(entry.leaf->num_used_blocks(), used_before.at(type));
  }
  held_blocks.clear();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 128));
  for (const auto& [type, entry] : manager.leaf_entries()) {
    EXPECT_EQ(sequence.kv_state().blocks(type)[0].ref_count(), 1u);
  }
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST(CompositeBlockManagerTest, EmptyGrowthCannotPassCapacityValidation) {
  class EmptyGrowthBlockManager final : public BlockManagerImpl {
   public:
    explicit EmptyGrowthBlockManager(const BlockManager::Options& options)
        : BlockManagerImpl(options) {}

    std::optional<std::vector<Block>> allocate_for_sequence(Sequence*,
                                                            size_t) override {
      return std::vector<Block>{};
    }
  };

  CompositeBlockManager::Options options;
  options.num_blocks(16).kv_block_size(4);
  auto leaves = build_composite_leaves(options);
  BlockManager::Options leaf_options;
  leaf_options.num_blocks(16).kv_block_size(4);
  leaves.at(BlockType::KV).leaf =
      std::make_unique<EmptyGrowthBlockManager>(leaf_options);
  CompositeBlockManager manager(std::move(leaves), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(9, 7));
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 9));
  EXPECT_FALSE(sequence.kv_state().has_any_blocks());
}

TEST(CompositeBlockManagerTest, SequenceGrowthPreservesEmbeddingDispatch) {
  CompositeBlockManager::Options options;
  options.num_blocks(16).kv_block_size(128);
  auto leaves = build_composite_leaves(options);
  leaves.emplace(
      BlockType::EMBEDDING,
      CompositeBlockManager::LeafEntry{
          std::make_unique<EmbeddingBlockManager>(4, "test"), false, false});
  CompositeBlockManager manager(std::move(leaves), options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(1025, 7));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 128));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::EMBEDDING), 1u);
  const int32_t embedding_id =
      sequence.kv_state().blocks(BlockType::EMBEDDING)[0].id();
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 1024));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::EMBEDDING), 1u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::EMBEDDING)[0].id(),
            embedding_id);
  manager.deallocate_for_sequence(&sequence);
  sequence.reset();
}

TEST(CompositeBlockManagerTest, EmbeddingAllocationUsesHbmState) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    std::unique_ptr<BlockManagerImpl> leaf =
        std::make_unique<EmbeddingBlockManager>(3, "test");
    std::unique_ptr<BlockManager> manager =
        concurrent
            ? std::unique_ptr<BlockManager>(
                  std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf)))
            : std::unique_ptr<BlockManager>(std::move(leaf));
    Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(65, 7));
    sequence.host_kv_state().mutable_blocks(BlockType::EMBEDDING)->resize(1);
    auto allocated = manager->allocate_for_sequence(&sequence, 64);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const int32_t sequence_block_id = allocated->front().id();
    sequence.kv_state().add_blocks(BlockType::EMBEDDING, std::move(*allocated));

    allocated = manager->allocate_for_sequence(&sequence, 128);
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::EMBEDDING), 1u);
    EXPECT_EQ(sequence.kv_state().blocks(BlockType::EMBEDDING)[0].id(),
              sequence_block_id);
    EXPECT_FALSE(
        sequence.host_kv_state().blocks(BlockType::EMBEDDING)[0].is_valid());
    sequence.reset();
    EXPECT_EQ(manager->num_used_blocks(), 0u);
    EXPECT_EQ(manager->num_free_blocks(), manager->num_total_blocks());
  }
}

TEST(CompositeBlockManagerTest, AllocateForSequence_SingleSeq) {
  const uint32_t base_block_size = kBaseBlockSize;
  const uint32_t base_num_blocks = 4096;  // C4/C128: 256 blocks each.
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, base_block_size, window_size, max_seqs_per_batch);

  CompositeBlockManager manager(build_composite_leaves(opts), opts);
  EXPECT_EQ(manager.num_sub_managers(), 2u);

  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  const size_t num_tokens = 1024;

  EXPECT_TRUE(manager.allocate_sequence(&seq, num_tokens));

  const std::vector<Block> swa = SwaBlocks(seq);
  const std::vector<Block> kv = KvBlocks(seq);

  // SlidingWindow group: logical block count follows sequence length.
  EXPECT_EQ(swa.size(), ExpectedSwaLogicalBlocks(num_tokens));
  for (const auto& b : swa) {
    EXPECT_TRUE(b.is_valid());
    EXPECT_EQ(b.size(), base_block_size);
  }

  // Compressed KV uses one logical table. C4 and C128 share that table, so
  // one block count covers both ratios.
  const size_t expected_blocks = CeilBlocks(num_tokens, kCompressedUnitTokens);
  EXPECT_EQ(kv.size(), expected_blocks);
  for (const auto& b : kv) {
    EXPECT_TRUE(b.is_valid());
    EXPECT_EQ(b.size(), kCompressedUnitTokens);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, AllocateForSequence_DifferentBatchSeqs) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;
  const uint32_t sliding_window_blocks_per_sequence = static_cast<uint32_t>(
      get_swa_blocks_per_seq(window_size, kBaseBlockSize));

  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  // Seq1: 1024 tokens. Both compressed groups need one logical block.
  Sequence seq1 = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  EXPECT_TRUE(manager.allocate_sequence(&seq1, 1024));
  const std::vector<Block> s1_swa = SwaBlocks(seq1);
  const std::vector<Block> s1_kv = KvBlocks(seq1);
  EXPECT_EQ(s1_swa.size(), ExpectedSwaLogicalBlocks(1024));
  EXPECT_EQ(s1_kv.size(), CeilBlocks(1024, kCompressedUnitTokens));

  // Seq2: 1400 tokens. Both compressed groups need one 2048-token logical
  // block. Keep total SWA logical blocks within the dynamic pool budget
  // derived from max_tokens_per_batch.
  Sequence seq2 = MakeTestSequence(1, std::vector<int32_t>(1400, 1));
  EXPECT_TRUE(manager.allocate_sequence(&seq2, 1400));
  const std::vector<Block> s2_swa = SwaBlocks(seq2);
  const std::vector<Block> s2_kv = KvBlocks(seq2);
  EXPECT_EQ(s2_swa.size(), ExpectedSwaLogicalBlocks(1400));
  EXPECT_EQ(s2_kv.size(), CeilBlocks(1400, kCompressedUnitTokens));

  // Blocks allocated to different seqs must not overlap (distinct block ids).
  std::set<int32_t> ids1_swa, ids1_kv, ids2_swa, ids2_kv;
  for (const auto& b : s1_swa) ids1_swa.insert(b.id());
  for (const auto& b : s1_kv) ids1_kv.insert(b.id());
  for (const auto& b : s2_swa) ids2_swa.insert(b.id());
  for (const auto& b : s2_kv) ids2_kv.insert(b.id());
  for (int32_t id : ids1_swa) EXPECT_EQ(ids2_swa.count(id), 0u);
  for (int32_t id : ids1_kv) EXPECT_EQ(ids2_kv.count(id), 0u);
  const int32_t max_swa_block_id =
      sliding_window_blocks_per_sequence * max_seqs_per_batch +
      CeilBlocks(kMaxTokensPerBatch, kBaseBlockSize) + max_seqs_per_batch + 1;
  for (int32_t id : ids1_swa) EXPECT_LE(id, max_swa_block_id);
  for (int32_t id : ids2_swa) EXPECT_LE(id, max_swa_block_id);

  manager.deallocate_for_sequence(&seq1);
  manager.deallocate_for_sequence(&seq2);
}

TEST(CompositeBlockManagerTest, AllocateForSequence_GrowSameSeq) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1, 2, 3});
  // Both compressed leaves use one common 2048-token logical unit.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 600));
  EXPECT_EQ(SwaBlocks(seq).size(), ExpectedSwaLogicalBlocks(600));
  EXPECT_EQ(KvBlocks(seq).size(), CeilBlocks(600, kCompressedUnitTokens));

  // Growing within the same compressed unit must not allocate another block.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1200));
  EXPECT_EQ(SwaBlocks(seq).size(), ExpectedSwaLogicalBlocks(1200));
  EXPECT_EQ(KvBlocks(seq).size(), CeilBlocks(1200, kCompressedUnitTokens));

  // No growth: still 1200 tokens, block counts unchanged.
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1200));
  EXPECT_EQ(KvBlocks(seq).size(), CeilBlocks(1200, kCompressedUnitTokens));

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, AllocateContinuesAfterSatisfiedTokenManager) {
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 128, 4);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  EXPECT_TRUE(manager.allocate_sequence(&seq, 1024));
  EXPECT_EQ(KvBlocks(seq).size(), CeilBlocks(1024, kCompressedUnitTokens));

  EXPECT_TRUE(manager.allocate_sequence(&seq, 1500));
  EXPECT_EQ(KvBlocks(seq).size(), CeilBlocks(1500, kCompressedUnitTokens));

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, FailedGrowthKeepsCommittedBlocks) {
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(/*base_num_blocks=*/256,
                           kBaseBlockSize,
                           /*window_size=*/12,
                           /*max_seqs_per_batch=*/4);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  ASSERT_TRUE(manager.allocate_sequence(&seq, 1024));
  const std::vector<Block> before_swa = SwaBlocks(seq);
  const size_t kv_blocks_before = KvBlocks(seq).size();
  std::vector<int32_t> swa_ids_before;
  swa_ids_before.reserve(before_swa.size());
  for (const auto& block : before_swa) {
    ASSERT_TRUE(block.is_valid());
    swa_ids_before.push_back(block.id());
  }
  seq.kv_state().incr_kv_cache_tokens_num(1024);

  // 1024 committed tokens and a 12-token window release every block before
  // the block that contains token 1012. C4/C128 have no window, so a failed
  // growth keeps the blocks those leaves already committed.
  const size_t released_blocks =
      (1024 - opts.sliding_window_size()) / kBaseBlockSize;
  ASSERT_GT(before_swa.size(), released_blocks);

  EXPECT_FALSE(manager.allocate_sequence(&seq, 4096));
  EXPECT_EQ(KvBlocks(seq).size(), kv_blocks_before);

  const std::vector<Block> after_swa = SwaBlocks(seq);
  ASSERT_EQ(after_swa.size(), before_swa.size());
  for (size_t i = 0; i < released_blocks; ++i) {
    EXPECT_FALSE(after_swa[i].is_valid());
  }
  for (size_t i = released_blocks; i < after_swa.size(); ++i) {
    EXPECT_TRUE(after_swa[i].is_valid());
    EXPECT_EQ(after_swa[i].id(), swa_ids_before[i]);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, DeallocateToleratesRolledBackEmptySequence) {
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(/*base_num_blocks=*/128,
                           kBaseBlockSize,
                           /*window_size=*/12,
                           /*max_seqs_per_batch=*/4);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});

  EXPECT_FALSE(manager.allocate_sequence(&seq, 4096));
  EXPECT_NO_FATAL_FAILURE(manager.deallocate_for_sequence(&seq));
  EXPECT_FALSE(seq.kv_state().has_any_blocks());
  EXPECT_TRUE(seq.kv_state().blocks(BlockType::SWA).empty());
  EXPECT_TRUE(seq.kv_state().blocks(BlockType::KV).empty());
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

// Verifies that when seq token count increases, CompositeBlockManager correctly
// adds blocks (only appends new blocks; existing block ids are preserved).
TEST(CompositeBlockManagerTest, TokenIncrease_AddsBlocksIncrementally) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 128;
  const uint32_t max_seqs_per_batch = 4;

  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  std::vector<size_t> token_steps = {100, 600, 1200, 2000, 2400};

  std::vector<std::set<int32_t>> prev_ids;

  for (size_t num_tokens : token_steps) {
    EXPECT_TRUE(manager.allocate_sequence(&seq, num_tokens));

    const std::vector<Block> kv = KvBlocks(seq);

    const size_t expected = CeilBlocks(num_tokens, kCompressedUnitTokens);
    EXPECT_EQ(kv.size(), expected) << "num_tokens=" << num_tokens;

    // Check that previously allocated block ids are still present (only
    // append).
    std::set<int32_t> ids;
    for (const auto& b : kv) ids.insert(b.id());
    for (const auto& prev : prev_ids) {
      for (int32_t id : prev) EXPECT_GT(ids.count(id), 0u);
    }
    prev_ids.push_back(ids);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, Dsv4CompressedAllocationUsesPlatformUnits) {
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(/*base_num_blocks=*/4096,
                           kBaseBlockSize,
                           /*window_size=*/128,
                           /*max_seqs_per_batch=*/4);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  for (const auto& [num_tokens, expected_blocks] :
       std::vector<std::pair<size_t, size_t>>{{kCompressedUnitTokens - 1, 1},
                                              {kCompressedUnitTokens, 1},
                                              {kCompressedUnitTokens + 1, 2}}) {
    SCOPED_TRACE(num_tokens);
    ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
    EXPECT_EQ(KvBlocks(seq).size(), expected_blocks);
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, SlidingWindowReleasesSkippedPhysicalBlocks) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t sliding_window_blocks_per_sequence = 3;
  const uint32_t window_size =
      sliding_window_blocks_per_sequence * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;

  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  Sequence seq = MakeTestSequence(0, {1});
  const size_t window_tokens =
      static_cast<size_t>(sliding_window_blocks_per_sequence) * kBaseBlockSize;

  EXPECT_TRUE(manager.allocate_sequence(&seq, window_tokens));
  const std::vector<Block> initial = SwaBlocks(seq);
  ASSERT_EQ(initial.size(), sliding_window_blocks_per_sequence);
  seq.kv_state().incr_kv_cache_tokens_num(window_tokens);

  std::vector<int32_t> initial_ids;
  initial_ids.reserve(initial.size());
  for (const auto& block : initial) {
    initial_ids.push_back(block.id());
  }

  EXPECT_TRUE(
      manager.allocate_sequence(&seq, window_tokens + 2 * kBaseBlockSize));
  const std::vector<Block> boundary = SwaBlocks(seq);
  ASSERT_EQ(boundary.size(), sliding_window_blocks_per_sequence + 2);
  for (size_t i = 0; i < initial_ids.size(); ++i) {
    EXPECT_EQ(boundary[i].id(), initial_ids[i]);
  }
  seq.kv_state().incr_kv_cache_tokens_num(2 * kBaseBlockSize);

  EXPECT_TRUE(
      manager.allocate_sequence(&seq, window_tokens + 3 * kBaseBlockSize));
  const std::vector<Block> exceeded = SwaBlocks(seq);
  ASSERT_EQ(exceeded.size(), sliding_window_blocks_per_sequence + 3);
  // cached=5 blocks, window=3 blocks: every block before the block containing
  // the window start is released.
  EXPECT_FALSE(exceeded[0].is_valid());
  EXPECT_EQ(exceeded[0].id(), -1);
  EXPECT_FALSE(exceeded[1].is_valid());
  EXPECT_EQ(exceeded[1].id(), -1);
  for (size_t i = 2; i < initial_ids.size(); ++i) {
    EXPECT_EQ(exceeded[i].id(), initial_ids[i]);
  }
  for (size_t i = initial_ids.size(); i < exceeded.size(); ++i) {
    EXPECT_TRUE(exceeded[i].is_valid());
  }

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, SlidingWindowPrefetchUsesConfiguredBlockSizes) {
  constexpr uint32_t kKvBlockSize = 3 * kBaseBlockSize;
  BlockManagerOptions options;
  options.num_blocks(8)
      .swa_block_size(kBaseBlockSize)
      .block_type(BlockType::SWA)
      .enable_prefix_cache(false);
  options.kv_block_size(kKvBlockSize)
      .sliding_window_size(kBaseBlockSize)
      .swa_blocks_per_seq(1);
  SlidingWindowBlockManager manager(options);
  Sequence sequence = MakeTestSequence(
      /*index=*/0, std::vector<int32_t>(kKvBlockSize + 1, 7));
  EXPECT_EQ(manager.options().kv_block_size(), kKvBlockSize);
  EXPECT_EQ(manager.block_size(), kBaseBlockSize);
  ASSERT_TRUE(manager.allocate_for_prefetch(&sequence, kKvBlockSize));
  const Slice<Block> blocks = sequence.host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(blocks.size(), kKvBlockSize / kBaseBlockSize);
  for (size_t index = 0; index < blocks.size(); ++index) {
    EXPECT_EQ(blocks[index].is_valid(), index + 1 == blocks.size());
    if (blocks[index].is_valid()) {
      EXPECT_EQ(blocks[index].size(), kBaseBlockSize);
    }
  }
  sequence.host_kv_state().erase_blocks(BlockType::SWA);
}

TEST(CompositeBlockManagerTest,
     SlidingWindowPrefetchAllocatesOnlyTailWindowAcrossMultipleUnits) {
  constexpr uint32_t kKvBlockSize = 3 * kBaseBlockSize;
  BlockManagerOptions options;
  // Capacity = 3 (padding + 2 tail blocks): enough for a 2-block trailing
  // window even when target spans 5 units (15 SWA blocks).
  options.num_blocks(3)
      .swa_block_size(kBaseBlockSize)
      .block_type(BlockType::SWA)
      .enable_prefix_cache(false);
  options.kv_block_size(kKvBlockSize)
      .sliding_window_size(2 * kBaseBlockSize)
      .swa_blocks_per_seq(2);
  SlidingWindowBlockManager manager(options);
  const size_t target_tokens = 5 * kKvBlockSize;
  Sequence sequence = MakeTestSequence(
      /*index=*/0, std::vector<int32_t>(target_tokens + 1, 9));
  ASSERT_TRUE(manager.allocate_for_prefetch(&sequence, target_tokens));
  const Slice<Block> blocks = sequence.host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(blocks.size(), 15u);
  for (size_t index = 0; index < blocks.size(); ++index) {
    EXPECT_EQ(blocks[index].is_valid(), index >= 13u) << index;
  }
  EXPECT_EQ(manager.num_free_blocks(), 0u);
  sequence.host_kv_state().erase_blocks(BlockType::SWA);
}

TEST(CompositeBlockManagerTest,
     SlidingWindowGrowthUsesHbmAndLeavesHostPlaceholders) {
  BlockManagerOptions device_options;
  device_options.num_blocks(8)
      .swa_block_size(kBaseBlockSize)
      .block_type(BlockType::SWA)
      .enable_prefix_cache(false);
  device_options.kv_block_size(kBaseBlockSize)
      .sliding_window_size(kBaseBlockSize)
      .swa_blocks_per_seq(1);
  SlidingWindowBlockManager device(device_options);
  Sequence sequence = MakeTestSequence(0, std::vector<int32_t>(16, 7));
  sequence.host_kv_state().mutable_blocks(BlockType::SWA)->resize(1);
  sequence.host_kv_state().set_kv_cache_tokens_num(kBaseBlockSize);

  auto hbm_growth = device.allocate_for_sequence(&sequence, 2 * kBaseBlockSize);
  ASSERT_TRUE(hbm_growth.has_value());
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(*hbm_growth));
  sequence.kv_state().set_kv_cache_tokens_num(2 * kBaseBlockSize);

  hbm_growth = device.allocate_for_sequence(&sequence, 3 * kBaseBlockSize);
  ASSERT_TRUE(hbm_growth.has_value());
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(*hbm_growth));
  sequence.kv_state().set_kv_cache_tokens_num(3 * kBaseBlockSize);

  // The 16-token prompt is already behind the cache cursor, so this growth is
  // decode and covers num_tokens plus the speculative width. The sequence
  // cursor also releases the first HBM block before the new block is appended.
  hbm_growth = device.allocate_for_sequence(&sequence, 4 * kBaseBlockSize);
  ASSERT_TRUE(hbm_growth.has_value());
  sequence.kv_state().add_blocks(BlockType::SWA, std::move(*hbm_growth));
  // The speculative span is covered by the retained tail. The window pads
  // two invalid blocks and keeps two live blocks.
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::SWA), 4u);
  EXPECT_FALSE(sequence.kv_state().blocks(BlockType::SWA)[0].is_valid());
  EXPECT_FALSE(sequence.kv_state().blocks(BlockType::SWA)[1].is_valid());

  ASSERT_EQ(sequence.host_kv_state().num_blocks(BlockType::SWA), 1u);
  EXPECT_FALSE(
      sequence.host_kv_state().blocks(BlockType::SWA).front().is_valid());
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kBaseBlockSize);
}

TEST(CompositeBlockManagerTest, CapacityStatsUseBaseBlockUnits) {
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(4096, kBaseBlockSize, 128, 4);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t total = manager.num_total_blocks();
  EXPECT_EQ(total, opts.num_blocks() - 1u);
  EXPECT_EQ(manager.options().kv_block_size(), kCompressedUnitTokens);

  // Free (no sequence yet) equals total; used is 0.
  EXPECT_EQ(manager.num_free_blocks(), total);
  EXPECT_EQ(manager.num_used_blocks(), 0u);

  // After allocation, aggregate counts stay in logical history blocks.
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(1024, 1));
  ASSERT_TRUE(manager.allocate_sequence(&seq, 1024));
  const size_t kv_used = KvBlocks(seq).size();
  EXPECT_EQ(manager.num_used_blocks(), kv_used);
  EXPECT_EQ(manager.num_free_blocks(), total - kv_used);

  manager.deallocate_for_sequence(&seq);
}

// DSV4 prefix cache: a fresh sequence with the same prompt as a previously
// released sequence should mount shared blocks from all three prefix-cache
// leaves (SWA / C4 / C128). The composite takes the cross-leaf min hit length
// clamped to a common compressed block, so the prompt has to span at least
// 2048 tokens for the hit to be non-trivial. Uses a two-unit
// prompt so we get a meaningful hit even after the exact-repeat pop.
TEST(CompositeBlockManagerTest,
     Dsv4PrefixCacheMatchesAtCompressedUnitBoundary) {
  const size_t unit_tokens = kCompressedUnitTokens;
  const std::vector<std::pair<size_t, size_t>> cases = {
      {unit_tokens - 1, 0},
      {unit_tokens, 0},
      {unit_tokens + 1, unit_tokens},
      {2 * unit_tokens, unit_tokens},
      {2 * unit_tokens + 1, 2 * unit_tokens},
  };
  for (const auto& [prompt_tokens, expected_hit_tokens] : cases) {
    SCOPED_TRACE(prompt_tokens);
    const uint32_t base_num_blocks = 4096;
    const uint32_t window_size = kBaseBlockSize;
    const uint32_t max_seqs_per_batch = 4;
    CompositeBlockManager::Options options = MakeCompositeOptions(
        base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
    set_swa_capacity_for_token_budget(&options, 3 * kCompressedUnitTokens);
    CompositeBlockManager manager(build_composite_leaves(options), options);

    const std::vector<int32_t> cold_prompt(prompt_tokens + 1, 7);
    Sequence cold = MakeTestSequence(0, cold_prompt);
    ASSERT_TRUE(manager.allocate_sequence(&cold, cold_prompt.size()));
    cold.kv_state().incr_kv_cache_tokens_num(cold_prompt.size());
    manager.deallocate_for_sequence(&cold);
    cold.reset();

    // The cold sequence processes prompt_tokens plus one extra token.
    const size_t published_units = (prompt_tokens + 1) / unit_tokens;
    EXPECT_EQ(manager.leaf_entries()
                  .at(BlockType::KV)
                  .leaf->num_blocks_in_prefix_cache(),
              published_units);

    Sequence hot = MakeTestSequence(1, std::vector<int32_t>(prompt_tokens, 7));
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), expected_hit_tokens);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
              expected_hit_tokens / unit_tokens);
    manager.deallocate_for_sequence(&hot);
  }
}

// DSV4 prefix cache: a fresh sequence with a completely different prompt should
// miss cleanly (no shared mount, kv_cache_tokens_num unchanged).
TEST(CompositeBlockManagerTest, Dsv4PrefixCacheMissCleanly) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 3 * kCompressedUnitTokens);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t num_tokens = 2 * kCompressedUnitTokens;
  const std::vector<int32_t> prompt_a(num_tokens, 7);
  Sequence seq_a = MakeTestSequence(0, prompt_a);
  ASSERT_TRUE(manager.allocate_sequence(&seq_a, num_tokens));
  seq_a.kv_state().incr_kv_cache_tokens_num(num_tokens);
  manager.deallocate_for_sequence(&seq_a);
  seq_a.reset();

  // A sequence with a totally different prompt should not share any block.
  std::vector<int32_t> prompt_b(num_tokens, 0);
  for (size_t i = 0; i < prompt_b.size(); ++i) {
    prompt_b[i] = static_cast<int32_t>(i + 100);
  }
  Sequence seq_b = MakeTestSequence(1, prompt_b);
  manager.allocate_shared_for_sequence(&seq_b);
  EXPECT_EQ(seq_b.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  EXPECT_EQ(seq_b.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_EQ(seq_b.kv_state().kv_cache_tokens_num(), 0u);

  manager.deallocate_for_sequence(&seq_b);
}

TEST(CompositeBlockManagerTest, Dsv4PrefixCacheEvictsAtC128Capacity) {
  // C128 has four physical blocks and each prompt consumes two. The third
  // distinct prompt must evict the first prompt from both compressed leaves.
  const uint32_t base_num_blocks =
      4 * kCompressedBlockTokenSize / kBaseBlockSize;
  const uint32_t window_size = 4 * kBaseBlockSize;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, /*max_seqs_per_batch=*/1);
  set_swa_capacity_for_token_budget(&opts, 2 * kCompressedUnitTokens);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t num_tokens = 2 * kCompressedUnitTokens;
  for (int32_t value : {11, 22, 33}) {
    Sequence seq =
        MakeTestSequence(value, std::vector<int32_t>(num_tokens, value));
    ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
    seq.kv_state().incr_kv_cache_tokens_num(num_tokens);
    manager.deallocate_for_sequence(&seq);
    seq.reset();
  }

  Sequence first = MakeTestSequence(99, std::vector<int32_t>(num_tokens, 11));
  manager.allocate_shared_for_sequence(&first);
  EXPECT_EQ(first.kv_state().shared_blocks_num(BlockType::KV), 0u);
  EXPECT_EQ(first.kv_state().kv_cache_tokens_num(), 0u);
  manager.deallocate_for_sequence(&first);
}

// SWA slid-out blocks should enter the prefix cache via the pre-grow hook (v2b:
// hook fires at every allocate_sequence, insertion is incremental and cached
// blocks survive slid-out release through the ref<=2u path). A follow-up
// sequence with the same prompt should hit those cached blocks.
TEST(CompositeBlockManagerTest, SlidingWindowSlidOutBlocksEnterPrefixCache) {
  const uint32_t base_num_blocks = 4096;
  // Window covers a small number of base blocks so slide-out happens quickly.
  const uint32_t sliding_window_blocks_per_sequence = 3;
  const uint32_t window_size =
      sliding_window_blocks_per_sequence * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  const size_t num_tokens =
      repeat_hit_prompt_tokens(/*min_units=*/2, window_size);
  set_swa_capacity_for_token_budget(
      &opts, static_cast<uint32_t>(num_tokens + kCompressedUnitTokens));
  ASSERT_TRUE(opts.enable_prefix_cache());
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  // Prompt spans two full compressed units so the min-across-leaves gate can
  // survive AND the exact-repeat pop (one compressed unit) still leaves shared
  // blocks behind. A single-c128 prompt would end up entirely popped.
  const std::vector<int32_t> prompt(num_tokens, 7);
  Sequence seq_first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq_first, num_tokens));
  seq_first.kv_state().incr_kv_cache_tokens_num(num_tokens);
  // The SWA leaf should have released everything but the last window-sized
  // slab back to the pool (as invalid placeholders), and those blocks landed
  // in the prefix cache via the pre-grow hook before release.
  manager.deallocate_for_sequence(&seq_first);
  seq_first.reset();

  // A second sequence with the same prompt should hit the cached SWA tail.
  Sequence seq_hit = MakeTestSequence(1, prompt);
  const size_t forecast = manager.prefix_hit_tokens(seq_hit);
  EXPECT_FALSE(seq_hit.has_any_blocks());
  EXPECT_EQ(seq_hit.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&seq_hit);
  EXPECT_EQ(forecast, seq_hit.kv_state().kv_cache_tokens_num());
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  EXPECT_GT(seq_hit.kv_state().shared_blocks_num(BlockType::KV), 0u);

  manager.deallocate_for_sequence(&seq_hit);
}

TEST(CompositeBlockManagerTest,
     SlidingWindowReclaimsUncachedBlockBeforeFullCacheUnit) {
  const uint32_t window_size = 2 * kBaseBlockSize;
  CompositeBlockManager::Options opts =
      MakeCompositeOptions(/*base_num_blocks=*/4096,
                           kBaseBlockSize,
                           window_size,
                           /*max_seqs_per_batch=*/1,
                           kDsv4NpuBlockSize);
  opts.enable_prefix_cache(true);
  opts.block_pools().at(BlockType::SWA) =
      /*three live blocks plus padding=*/4;
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t first_chunk_tokens = 3 * kBaseBlockSize;
  const size_t second_chunk_tokens = 4 * kBaseBlockSize;
  Sequence seq =
      MakeTestSequence(0, std::vector<int32_t>(second_chunk_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, first_chunk_tokens));
  BlockManager* swa_leaf = manager.leaf_entries().at(BlockType::SWA).leaf.get();
  ASSERT_NE(swa_leaf, nullptr);
  EXPECT_EQ(swa_leaf->num_free_blocks(), 0u);

  seq.kv_state().incr_kv_cache_tokens_num(first_chunk_tokens);

  // Three committed blocks and a two-block window release the leading block.
  // The freed slot covers the next block, so growth succeeds.
  EXPECT_TRUE(manager.allocate_sequence(&seq, second_chunk_tokens));
  const std::vector<Block> swa_blocks = SwaBlocks(seq);
  ASSERT_EQ(swa_blocks.size(), 4u);
  EXPECT_FALSE(swa_blocks.front().is_valid());
  EXPECT_TRUE(swa_blocks.back().is_valid());
  EXPECT_EQ(swa_leaf->num_free_blocks(), 0u);
  EXPECT_EQ(swa_leaf->num_blocks_in_prefix_cache(), 0u);

  manager.deallocate_for_sequence(&seq);
}

// The post-grow hook advances KVCacheState::num_cached_blocks incrementally.
// Newly allocated blocks are present by then, but the token cursor limits the
// published range to blocks completed by the preceding forward.
TEST(CompositeBlockManagerTest, Dsv4PrefixCachePostGrowCursorAdvances) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  set_swa_capacity_for_token_budget(&opts, 4 * kCompressedUnitTokens);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  // Two-chunk prompt. Chunk 1 is one compressed unit wide.
  const size_t chunk = kCompressedUnitTokens;
  const size_t total = 2 * chunk;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(total, 7));

  // Chunk 1: allocate + forward.
  ASSERT_TRUE(manager.allocate_sequence(&seq, chunk));
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA), 0u)
      << "post-grow hook has nothing to cache on the first allocate: kv=0";
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::KV), 0u);
  seq.kv_state().incr_kv_cache_tokens_num(chunk);

  // Chunk 2 allocation triggers the post-grow hook, which now sees kv=chunk
  // worth of forwarded tokens and inserts them.
  ASSERT_TRUE(manager.allocate_sequence(&seq, total));
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA),
            chunk / kBaseBlockSize);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::KV),
            chunk / kCompressedUnitTokens);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::SWA)
                .leaf->num_blocks_in_prefix_cache(),
            std::min<size_t>(window_size, chunk) / kBaseBlockSize);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::KV)
                .leaf->num_blocks_in_prefix_cache(),
            1u);

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, Dsv4PrefixCacheSkipsPartialCacheUnitTail) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(base_num_blocks,
                                                             kBaseBlockSize,
                                                             window_size,
                                                             max_seqs_per_batch,
                                                             kDsv4NpuBlockSize);
  set_swa_capacity_for_token_budget(&opts, 2 * kDsv4NpuBlockSize);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t completed_tokens = kDsv4NpuBlockSize + kBaseBlockSize;
  Sequence seq =
      MakeTestSequence(0, std::vector<int32_t>(completed_tokens, 17));
  ASSERT_TRUE(manager.allocate_sequence(&seq, completed_tokens));
  seq.kv_state().incr_kv_cache_tokens_num(completed_tokens);
  manager.cache_for_sequence(&seq);

  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::SWA)
                .leaf->num_blocks_in_prefix_cache(),
            1u);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::KV)
                .leaf->num_blocks_in_prefix_cache(),
            1u);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::SWA),
            kDsv4NpuBlockSize / kBaseBlockSize);
  EXPECT_EQ(seq.kv_state().num_cached_blocks(BlockType::KV), 1u);

  Sequence replay = MakeTestSequence(
      /*index=*/1, std::vector<int32_t>(completed_tokens, 17));
  EXPECT_EQ(manager.prefix_hit_tokens(replay), kDsv4NpuBlockSize);
  manager.allocate_shared_for_sequence(&replay);
  EXPECT_EQ(replay.kv_state().kv_cache_tokens_num(), kDsv4NpuBlockSize);
  manager.deallocate_for_sequence(&replay);
  manager.deallocate_for_sequence(&seq);
}

// v2b: exact-repeat safe-hit hits the pop path -- when a fresh sequence has a
// prompt whose entire length is cached, safe_hit_tokens is popped by one
// c128 block worth of tokens so the forward has data to process. The test
// verifies kv_cache_tokens_num after mount is strictly less than the prompt.
TEST(CompositeBlockManagerTest, Dsv4PrefixCacheExactRepeatPopsOneC128) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  const size_t num_tokens =
      repeat_hit_prompt_tokens(/*min_units=*/3, window_size);
  set_swa_capacity_for_token_budget(
      &opts, static_cast<uint32_t>(num_tokens + kCompressedUnitTokens));
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const std::vector<int32_t> prompt(num_tokens, 42);
  Sequence seq_first = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq_first, num_tokens));
  seq_first.kv_state().incr_kv_cache_tokens_num(num_tokens);
  manager.deallocate_for_sequence(&seq_first);
  seq_first.reset();

  Sequence seq_hit = MakeTestSequence(1, prompt);
  const size_t forecast = manager.prefix_hit_tokens(seq_hit);
  EXPECT_FALSE(seq_hit.has_any_blocks());
  EXPECT_EQ(seq_hit.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&seq_hit);
  EXPECT_EQ(forecast, seq_hit.kv_state().kv_cache_tokens_num());
  // Full-length hit → pop one c128 block. Expect kv = num_tokens - c128.
  EXPECT_EQ(seq_hit.kv_state().kv_cache_tokens_num(),
            num_tokens - kCompressedUnitTokens);

  manager.deallocate_for_sequence(&seq_hit);
}

TEST(CompositeBlockManagerTest,
     Dsv4ExactRepeatRejectsEvictedPreviousSwaWindow) {
  const uint32_t window_size = 4 * kBaseBlockSize;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  set_swa_capacity_for_token_budget(&opts, 2 * kCompressedUnitTokens);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t prompt_tokens = 2 * kCompressedUnitTokens;
  const std::vector<int32_t> prompt_a(prompt_tokens, 42);
  Sequence source = MakeTestSequence(/*index=*/0, prompt_a);
  ASSERT_TRUE(manager.allocate_sequence(&source, prompt_tokens));
  source.kv_state().incr_kv_cache_tokens_num(prompt_tokens);
  manager.deallocate_for_sequence(&source);
  source.reset();

  // Filling the SWA pool with a different active sequence evicts the oldest
  // cached SWA blocks from A, including A's window ending at 16384, while its
  // newest window ending at 32768 remains. The larger C4/C128 pools retain A's
  // complete compressed prefix.
  const std::vector<int32_t> prompt_b(prompt_tokens, 43);
  Sequence pressure = MakeTestSequence(/*index=*/1, prompt_b);
  ASSERT_TRUE(manager.allocate_sequence(&pressure, prompt_tokens));

  Sequence probe = MakeTestSequence(/*index=*/2, prompt_a);
  manager.allocate_shared_for_sequence(&probe);
  // One logical unit covers the whole SWA window, so the previous unit's
  // window is the only restorable prefix. A larger unit can leave that
  // window evicted while the newer checkpoint remains.
  const size_t expected_hit =
      kCompressedUnitTokens > window_size ? 0u : kCompressedUnitTokens;
  EXPECT_EQ(probe.kv_state().kv_cache_tokens_num(), expected_hit);

  manager.deallocate_for_sequence(&probe);
  manager.deallocate_for_sequence(&pressure);
}

// DSV4 D-side (instance_is_decode=true) should skip the SWA leaf's prefix
// cache entirely: no shared blocks on SWA even when the same prompt was
// previously seeded. C4 / C128 continue to hit because the role predicate
// only masks SWA / LINEAR / EMBEDDING on the DECODE side. This is the mirror of
// Dsv4PrefixCacheHitOnRepeatedPrefix under the DECODE role.
TEST(CompositeBlockManagerTest, DecodeRoleSkipsSwaPrefixCache) {
  const uint32_t base_num_blocks = 4096;
  const uint32_t window_size = 4 * kBaseBlockSize;
  const uint32_t max_seqs_per_batch = 4;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      base_num_blocks, kBaseBlockSize, window_size, max_seqs_per_batch);
  const size_t num_tokens =
      repeat_hit_prompt_tokens(/*min_units=*/2, window_size);
  set_swa_capacity_for_token_budget(
      &opts, static_cast<uint32_t>(num_tokens + kCompressedUnitTokens));
  // First seed the cache under a PREFILL role so all three leaves publish
  // their blocks -- then swap in a DECODE-role composite that shares the
  // hash space via the same leaf construction path.
  ASSERT_TRUE(opts.enable_prefix_cache());
  {
    CompositeBlockManager prefill_manager(build_composite_leaves(opts), opts);
    const std::vector<int32_t> prompt(num_tokens, 7);
    Sequence seq_seed = MakeTestSequence(0, prompt);
    ASSERT_TRUE(prefill_manager.allocate_sequence(&seq_seed, num_tokens));
    seq_seed.kv_state().incr_kv_cache_tokens_num(num_tokens);
    prefill_manager.deallocate_for_sequence(&seq_seed);
    seq_seed.reset();

    // Under the PREFILL role, SWA/C4/C128 all hit.
    Sequence seq_p_hit = MakeTestSequence(1, prompt);
    prefill_manager.allocate_shared_for_sequence(&seq_p_hit);
    EXPECT_GT(seq_p_hit.kv_state().shared_blocks_num(BlockType::SWA), 0u);
    EXPECT_GT(seq_p_hit.kv_state().shared_blocks_num(BlockType::KV), 0u);
    prefill_manager.deallocate_for_sequence(&seq_p_hit);
  }

  // Under DECODE role: separate manager (its own SWA leaf ⇒ own cache), so a
  // fresh prompt lookup must return zero SWA / zero C4 / zero C128. The
  // point of this test is that CONSTRUCTION does not FATAL and the SWA leaf
  // is skipped at classify + probe time; the composite still classifies as
  // SWA_KV (C4+C128 remain prefix-cache-on).
  CompositeBlockManager::Options decode_opts = opts;
  decode_opts.instance_is_decode(true);
  CompositeBlockManager decode_manager(build_composite_leaves(decode_opts),
                                       decode_opts);
  const std::vector<int32_t> prompt(num_tokens, 7);
  Sequence seq_d = MakeTestSequence(2, prompt);
  decode_manager.allocate_shared_for_sequence(&seq_d);
  // SWA prefix cache is off on DECODE ⇒ never hits.
  EXPECT_EQ(seq_d.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  // C4/C128 caches are fresh (per-manager) so also zero here, but the intent
  // is: the participate predicate keeps them enabled so future hits work.
  EXPECT_EQ(seq_d.kv_state().shared_blocks_num(BlockType::KV), 0u);
  // No safe_hit_tokens change either (nothing mounted).
  EXPECT_EQ(seq_d.kv_state().kv_cache_tokens_num(), 0u);

  decode_manager.deallocate_for_sequence(&seq_d);
}

TEST(CompositeBlockManagerTest, DecodeInitialSwaAllocationKeepsOnlyWindowTail) {
  const uint32_t window_size = 2 * kBaseBlockSize;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true).enable_prefix_cache(false);
  opts.block_pools().at(BlockType::SWA) =
      /*two windows plus padding=*/5;
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t logical_blocks = 10;
  const size_t num_tokens = logical_blocks * kBaseBlockSize;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  seq.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), logical_blocks);
  for (size_t i = 0; i < logical_blocks - 2; ++i) {
    EXPECT_FALSE(swa[i].is_valid());
  }
  EXPECT_TRUE(swa[logical_blocks - 2].is_valid());
  EXPECT_TRUE(swa[logical_blocks - 1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, DecodeRecomputeAllocatesFirstSwaChunk) {
  const size_t chunk_blocks = 4;
  const size_t chunk_tokens = chunk_blocks * kBaseBlockSize;
  auto opts = MakeCompositeOptions(/*base_num_blocks=*/32,
                                   kBaseBlockSize,
                                   kBaseBlockSize,
                                   /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true).enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(2 * chunk_tokens, 7));

  ASSERT_TRUE(manager.allocate_sequence(&seq, chunk_tokens));
  const auto swa = seq.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(swa.size(), chunk_blocks);
  for (const Block& block : swa) {
    EXPECT_TRUE(block.is_valid());
  }
  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest, DecodeRecomputeDoesNotMountKvWithoutSwa) {
  const size_t num_tokens = 4 * kBaseBlockSize;
  const std::vector<int32_t> prompt(num_tokens, 7);
  auto opts = MakeCompositeOptions(/*base_num_blocks=*/32,
                                   kBaseBlockSize,
                                   kBaseBlockSize,
                                   /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true);
  CompositeBlockManager manager(build_composite_leaves(opts), opts);
  Sequence seed = MakeTestSequence(0, prompt);
  seed.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(manager.allocate_sequence(&seed, num_tokens));
  seed.kv_state().set_kv_cache_tokens_num(num_tokens);
  manager.deallocate_for_sequence(&seed);

  Sequence local = MakeTestSequence(1, prompt);
  EXPECT_EQ(manager.prefix_hit_tokens(local), 0u);
  manager.allocate_shared_for_sequence(&local);
  EXPECT_EQ(local.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(local.kv_state().shared_blocks_num(BlockType::KV), 0u);

  Sequence receiver = MakeTestSequence(2, prompt);
  receiver.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  EXPECT_EQ(manager.prefix_hit_tokens(receiver), num_tokens);
  manager.allocate_shared_for_sequence(&receiver);
  EXPECT_EQ(receiver.kv_state().shared_blocks_num(BlockType::KV),
            num_tokens / kBaseBlockSize);
  EXPECT_EQ(receiver.kv_cache_tokens_num(), num_tokens);
  EXPECT_EQ(receiver.kv_state().shared_blocks_num(BlockType::SWA), 0u);
  manager.deallocate_for_sequence(&receiver);
}

TEST(CompositeBlockManagerTest,
     DecodeInitialSwaAllocationCoversNonAlignedWindow) {
  const uint32_t window_size = kBaseBlockSize;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true)
      .enable_prefix_cache(false)
      .num_speculative_tokens(5);
  opts.block_pools().at(BlockType::SWA) =
      /*two windows plus padding=*/5;
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t num_tokens = 10000;
  const size_t logical_blocks =
      (num_tokens + kBaseBlockSize - 1) / kBaseBlockSize;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  seq.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), logical_blocks);
  for (size_t i = 0; i < logical_blocks - 2; ++i) {
    EXPECT_FALSE(swa[i].is_valid());
  }
  EXPECT_TRUE(swa[logical_blocks - 2].is_valid());
  EXPECT_TRUE(swa[logical_blocks - 1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     DecodeInitialSwaAllocationKeepsBlockContainingWindowStart) {
  const uint32_t window_size = kBaseBlockSize;
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/1);
  opts.instance_is_decode(true)
      .enable_prefix_cache(false)
      .num_speculative_tokens(0);
  opts.block_pools().at(BlockType::SWA) =
      /*two windows plus padding=*/5;
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  const size_t num_tokens = 2 * kBaseBlockSize - 1;
  Sequence seq = MakeTestSequence(0, std::vector<int32_t>(num_tokens, 7));

  seq.set_cache_allocation_mode(CacheAllocationMode::DECODE_RECEIVE);
  ASSERT_TRUE(manager.allocate_sequence(&seq, num_tokens));
  const std::vector<Block> swa = SwaBlocks(seq);
  ASSERT_EQ(swa.size(), 2u);
  EXPECT_TRUE(swa[0].is_valid());
  EXPECT_TRUE(swa[1].is_valid());

  manager.deallocate_for_sequence(&seq);
}

TEST(CompositeBlockManagerTest,
     DecodeLinearWithoutPrefixCacheKeepsReceivedState) {
  // Prefix cache is off, so the linear stride is max(block size, chunk).
  // Pin the chunk at the KV block size and restore it after.
  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 128;

  const uint32_t block_size = 128;
  const uint32_t num_blocks = 128;
  CompositeBlockManager::Options opts;
  opts.num_blocks(num_blocks)
      .kv_block_size(block_size)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  opts.kv_block_size(static_cast<int32_t>(block_size));
  opts.block_pools()[BlockType::KV] = num_blocks;
  opts.block_pools()[BlockType::LINEAR] = 64;
  // Flat KV + LINEAR pools assembled directly from block_pools by
  // build_composite_leaves.
  CompositeBlockManager manager(build_composite_leaves(opts), opts);

  EXPECT_FALSE(manager.leaf_entries().at(BlockType::KV).supports_prefix_cache);
  EXPECT_FALSE(
      manager.leaf_entries().at(BlockType::LINEAR).supports_prefix_cache);
  EXPECT_EQ(manager.leaf_entries().at(BlockType::LINEAR).leaf->block_size(),
            block_size);

  const std::vector<int32_t> prompt(4 * block_size, 5);
  Sequence seq = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq, prompt.size()));
  const int32_t received_id = seq.last_block_id(BlockType::LINEAR);
  seq.kv_state().set_kv_cache_tokens_num(prompt.size());
  seq.host_kv_state().set_kv_cache_tokens_num(prompt.size());
  seq.append_token(8);
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_tokens()));
  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(seq.kv_state().blocks(BlockType::LINEAR).front().id(), received_id);
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_tokens()));
  ASSERT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(seq.kv_state().blocks(BlockType::LINEAR).front().id(), received_id);
  seq.kv_state().incr_kv_cache_tokens_num(1);
  manager.deallocate_for_sequence(&seq);

  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      original_chunk_stride;
}

TEST(CompositeBlockManagerTest, DecodeRoleLinearDefaultStrideReusesSlot) {
  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  // Emulate --enable_chunked_prefill=false: stride stays at the -1 default.
  // Prefix cache is off, so the unset chunk falls back to the KV block size.
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = -1;

  const uint32_t block_size = 128;
  const uint32_t num_blocks = 128;
  CompositeBlockManager::Options opts;
  opts.num_blocks(num_blocks)
      .kv_block_size(block_size)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  opts.kv_block_size(static_cast<int32_t>(block_size));
  opts.block_pools()[BlockType::KV] = num_blocks;
  opts.block_pools()[BlockType::LINEAR] = 64;
  CompositeBlockManager manager(build_composite_leaves(opts), opts);
  EXPECT_EQ(manager.leaf_entries().at(BlockType::LINEAR).leaf->block_size(),
            block_size);
  const std::vector<int32_t> prompt(4 * block_size, 5);
  Sequence seq = MakeTestSequence(0, prompt);
  ASSERT_TRUE(manager.allocate_sequence(&seq, prompt.size()));
  const int32_t received_id = seq.last_block_id(BlockType::LINEAR);
  seq.kv_state().set_kv_cache_tokens_num(prompt.size());
  seq.append_token(8);
  ASSERT_TRUE(manager.allocate_sequence(&seq, seq.num_tokens()));
  // One generated token stays inside the KV block, so the received slot is
  // reused and no second slot is opened.
  EXPECT_EQ(seq.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(seq.kv_state().blocks(BlockType::LINEAR).front().id(), received_id);
  EXPECT_EQ(seq.last_block_id(BlockType::LINEAR), received_id);
  manager.deallocate_for_sequence(&seq);

  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      original_chunk_stride;
}

namespace {

BlockManagerOptions linear_options(uint32_t num_slots,
                                   int32_t block_size,
                                   bool enable_prefix_cache,
                                   bool instance_is_decode = false) {
  BlockManagerOptions options;
  options.num_blocks(num_slots)
      .linear_checkpoint_stride(block_size)
      .enable_prefix_cache(enable_prefix_cache)
      .instance_is_decode(instance_is_decode)
      .block_type(BlockType::LINEAR);
  return options;
}

class LinearStateWindowTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    original_stride_ =
        SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 4;
    stopping_checker_.set_max_generated_tokens(256);
  }

  void TearDown() override {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_stride_;
  }

  std::unique_ptr<CompositeBlockManager> make_manager(
      uint32_t slots = 16,
      uint32_t kv_blocks = 32,
      uint32_t speculative_tokens = 0,
      bool concurrent = false,
      uint32_t block_size = 2,
      bool /*enable_schedule_overlap*/ = false) {
    CompositeBlockManager::Options options;
    options.num_blocks(kv_blocks)
        .kv_block_size(block_size)
        .num_speculative_tokens(speculative_tokens)
        .enable_disagg_pd(concurrent)
        .enable_prefix_cache(GetParam());
    options.kv_block_size(static_cast<int32_t>(block_size));
    options.block_pools()[BlockType::KV] = kv_blocks;
    options.block_pools()[BlockType::LINEAR] = static_cast<uint32_t>(slots);
    return std::make_unique<CompositeBlockManager>(
        build_composite_leaves(options), options);
  }

  Sequence make_sequence(size_t index,
                         const std::vector<int32_t>& prompt_token_ids,
                         bool enable_schedule_overlap = false) {
    SequenceParams sequence_params;
    sequence_params.seq_capacity = 8192;
    sequence_params.stopping_checker = &stopping_checker_;
    sequence_params.sampling_param = &sampling_param_;
    sequence_params.skip_special_tokens = true;
    sequence_params.echo = false;
    sequence_params.logprobs = false;
    sequence_params.enable_schedule_overlap = enable_schedule_overlap;
    IncrementalDecoder decoder("", 1, false, false);
    return Sequence(index,
                    prompt_token_ids,
                    torch::Tensor(),
                    MMData(),
                    std::move(decoder),
                    sequence_params);
  }

  void finish_input(Sequence& sequence, size_t cached_tokens) {
    sequence.kv_state().set_kv_cache_tokens_num(cached_tokens);
  }

 private:
  int32_t original_stride_ = 0;
  RequestSamplingParam sampling_param_;
  StoppingChecker stopping_checker_;
};

void expect_last_linear_ref_count(const KVCacheState& kv_state,
                                  uint32_t expected) {
  const Slice<Block> blocks = kv_state.blocks(BlockType::LINEAR);
  ASSERT_FALSE(blocks.empty());
  EXPECT_EQ(blocks.back().ref_count(), expected);
}

}  // namespace

TEST_P(LinearStateWindowTest, PrefillAllocatesHbmRestoreWindow) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    auto manager = make_manager(8, 32, 0, concurrent);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(12, 7));
    ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
    finish_input(sequence, 4);
    BlockManager* leaf =
        manager->leaf_entries().at(BlockType::LINEAR).leaf.get();
    const Block previous_source =
        sequence.kv_state().blocks(BlockType::LINEAR).back();
    sequence.host_kv_state().mutable_blocks(BlockType::LINEAR)->resize(1);
    sequence.host_kv_state().set_kv_cache_tokens_num(8);

    auto allocated = leaf->allocate_for_sequence(&sequence, 8);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 2u);
    EXPECT_TRUE(sequence.kv_state().blocks(BlockType::LINEAR).empty());
    EXPECT_NE(allocated->front().id(), previous_source.id());
    EXPECT_NE(allocated->back().id(), previous_source.id());
    EXPECT_NE(allocated->front().id(), allocated->back().id());
    EXPECT_EQ(allocated->front().ref_count(), 1u);
    EXPECT_EQ(allocated->back().ref_count(), 1u);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR), 0u);
    ASSERT_EQ(sequence.host_kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_FALSE(
        sequence.host_kv_state().blocks(BlockType::LINEAR).front().is_valid());
    allocated.reset();
    manager->deallocate_for_sequence(&sequence);
    sequence.reset();
    EXPECT_EQ(leaf->num_used_blocks(), 1u);
  }
}

TEST_P(LinearStateWindowTest, DecodeReceiverUsesHbmState) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    std::unique_ptr<BlockManagerImpl> leaf =
        std::make_unique<LinearStateBlockManager>(
            linear_options(/*num_slots=*/4,
                           /*block_size=*/4,
                           GetParam(),
                           /*instance_is_decode=*/true));
    std::unique_ptr<BlockManager> manager =
        concurrent
            ? std::unique_ptr<BlockManager>(
                  std::make_unique<ConcurrentBlockManagerImpl>(std::move(leaf)))
            : std::unique_ptr<BlockManager>(std::move(leaf));
    Sequence sequence = make_sequence(0, std::vector<int32_t>(12, 7));
    sequence.host_kv_state().mutable_blocks(BlockType::LINEAR)->resize(1);

    auto allocated = manager->allocate_for_sequence(&sequence, 12);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    const int32_t retained_source_id = allocated->front().id();
    sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(*allocated));

    sequence.kv_state().set_kv_cache_tokens_num(12);
    allocated = manager->allocate_for_sequence(&sequence, 13);
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), retained_source_id);
    ASSERT_EQ(sequence.host_kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_FALSE(
        sequence.host_kv_state().blocks(BlockType::LINEAR).front().is_valid());
    EXPECT_EQ(manager->num_used_blocks(), 1u);
    sequence.reset();
    EXPECT_EQ(manager->num_used_blocks(), 0u);
    EXPECT_EQ(manager->num_free_blocks(), manager->num_total_blocks());
  }
}

TEST_P(LinearStateWindowTest,
       DecodeCheckpointAllocationDoesNotAdvanceSequenceHashes) {
  LinearStateBlockManager manager(linear_options(
      /*num_slots=*/8,
      /*block_size=*/4,
      GetParam(),
      /*instance_is_decode=*/true));
  Sequence sequence = make_sequence(0, {7, 7, 7});
  sequence.kv_state().set_kv_cache_tokens_num(3);
  sequence.append_token(8);
  sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(2));
  const int32_t live_id =
      sequence.kv_state().blocks(BlockType::LINEAR).back().id();

  auto allocated =
      manager.allocate_for_sequence(&sequence, sequence.num_tokens());

  ASSERT_TRUE(allocated.has_value());
  EXPECT_TRUE(allocated->empty());
  // Both slots are exclusive and this step does not predict a checkpoint,
  // so the window swaps. The previous write becomes the read source.
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            live_id);
  EXPECT_NE(sequence.kv_state().blocks(BlockType::LINEAR).back().id(), live_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);

  sequence.reset();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest,
       DecodeKeepsOneSlotWithoutPredictingAnotherCheckpoint) {
  LinearStateBlockManager manager(linear_options(
      /*num_slots=*/8,
      /*block_size=*/4,
      GetParam(),
      /*instance_is_decode=*/true));
  Sequence sequence = make_sequence(0, std::vector<int32_t>(12, 7));
  sequence.kv_state().set_kv_cache_tokens_num(12);
  sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  sequence.append_token(8);
  sequence.set_accepted_length(1);

  auto allocated =
      manager.allocate_for_sequence(&sequence, sequence.num_tokens());

  ASSERT_TRUE(allocated.has_value());
  // A one-block window looks ahead to the next step. HBM cached tokens is
  // 12 after append_token writes the token index, and a stride of 4 shares a
  // checkpoint bucket with predicted=13, so the original window remains.
  EXPECT_TRUE(allocated->empty());
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_TRUE(sequence.kv_state().blocks(BlockType::LINEAR).front().is_valid());

  sequence.reset();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, DecodeReceiverAllocationIsOwnedByLeaf) {
  for (const size_t prompt_length : {12u, 13u}) {
    LinearStateBlockManager manager(
        linear_options(/*num_slots=*/3,
                       /*block_size=*/4,
                       GetParam(),
                       /*instance_is_decode=*/true));
    Sequence sequence =
        make_sequence(0, std::vector<int32_t>(prompt_length, 7));
    auto allocated = manager.allocate_for_sequence(&sequence, prompt_length);
    ASSERT_TRUE(allocated.has_value());
    ASSERT_EQ(allocated->size(), 1u);
    EXPECT_TRUE(allocated->back().is_valid());
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
    allocated.reset();
    EXPECT_EQ(manager.num_used_blocks(), 0u);

    allocated = manager.allocate_for_sequence(&sequence, prompt_length);
    ASSERT_TRUE(allocated.has_value());
    sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(*allocated));
    allocated->clear();
    const int32_t received_id = sequence.last_block_id(BlockType::LINEAR);

    finish_input(sequence, prompt_length);
    sequence.append_token(8);
    allocated = manager.allocate_for_sequence(&sequence, prompt_length + 1);
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), prompt_length);
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
              received_id);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), received_id);
    EXPECT_EQ(manager.num_used_blocks(), 1u);
    (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
  }
}

TEST_P(LinearStateWindowTest, PrefillReceiverRejectsMissingStateAndRetries) {
  CompositeBlockManager::Options options;
  options.num_blocks(32)
      .kv_block_size(2)
      .enable_prefix_cache(false)
      .instance_is_decode(true);
  options.kv_block_size(2);
  options.block_pools()[BlockType::KV] = 32;
  options.block_pools()[BlockType::LINEAR] = 3;
  CompositeBlockManager manager(build_composite_leaves(options), options);
  BlockManager* linear_leaf =
      manager.leaf_entries().at(BlockType::LINEAR).leaf.get();
  auto held_slots = linear_leaf->allocate(2);
  ASSERT_EQ(held_slots.size(), 2u);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(12, 7));
  // No private LINEAR write slot: reject the prefill and roll back KV blocks.
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 12));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 0u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);

  held_slots.pop_back();
  EXPECT_EQ(linear_leaf->num_free_blocks(), 1u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), -1);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 12));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 6u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  finish_input(sequence, 12);
  sequence.append_token(8);
  EXPECT_TRUE(manager.allocate_sequence(&sequence, 13));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_GE(sequence.last_block_id(BlockType::LINEAR), 0);
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 12u);
  manager.deallocate_for_sequence(&sequence);
  EXPECT_EQ(linear_leaf->num_used_blocks(), 1u);
  held_slots.clear();
}

TEST_P(LinearStateWindowTest,
       PrefillUsesTwoBlocksAndPublishesLogicalCheckpoints) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  int32_t previous_id = -1;
  for (size_t output_index = 0; output_index < 4; ++output_index) {
    const size_t target = std::min((output_index + 1) * 4, size_t{13});
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), output_index == 0 ? 1u : 2u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), blocks.back().id());
    EXPECT_NE(blocks.back().id(), previous_id);
    if (output_index > 0) {
      EXPECT_EQ(blocks.front().id(), previous_id);
      if (GetParam()) {
        EXPECT_EQ(XXH3Key(blocks.front().get_immutable_hash_value()),
                  sequence.block_hashes(2)[output_index * 2 - 1]);
      }
    }
    const int32_t output_id = blocks.back().id();
    finish_input(sequence, target);
    manager->cache_for_sequence(&sequence);
    previous_id = output_id;
  }
  sequence.append_token(8);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, sequence.num_tokens()));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
  // The first decode step does not predict a checkpoint. Prefix cache on
  // publishes the previous write, so that slot is shared. Decode keeps it
  // as the read source and appends a private write. Prefix cache off swaps
  // the exclusive window so the previous write becomes the read source.
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(blocks.back().ref_count(), 1u);
  EXPECT_FALSE(blocks.back().is_shared());
  EXPECT_EQ(blocks.front().id(), previous_id);
  EXPECT_NE(blocks.back().id(), previous_id);
  EXPECT_EQ(blocks.front().ref_count(), 1u);
  EXPECT_TRUE(blocks.back().is_valid());
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(
      manager->leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(),
      0u);
}

TEST_P(LinearStateWindowTest, ExhaustionPreservesSourceAndRollsBackKvGrowth) {
  auto manager = make_manager(3);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  finish_input(sequence, 4);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
  finish_input(sequence, 8);
  const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
  Block retained_old_read =
      sequence.kv_state().blocks(BlockType::LINEAR).front();
  const size_t kv_used =
      manager->leaf_entries().at(BlockType::KV).leaf->num_used_blocks();
  {
    const Block retained_source =
        sequence.kv_state().blocks(BlockType::LINEAR).back();
    EXPECT_FALSE(manager->allocate_sequence(&sequence, 12));
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
    EXPECT_EQ(manager->leaf_entries().at(BlockType::KV).leaf->num_used_blocks(),
              kv_used);
  }
  for (size_t retry = 0; retry < 2; ++retry) {
    // Prefill drops the old front and reuses the remaining exclusive slot
    // when no spare slot is free.
    EXPECT_TRUE(manager->allocate_sequence(&sequence, 12));
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
    EXPECT_EQ(sequence.kv_cache_tokens_num(), 8u);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::LINEAR), 0u);
    EXPECT_EQ(manager->leaf_entries().at(BlockType::KV).leaf->num_used_blocks(),
              kv_used + 2);
  }
  retained_old_read = Block();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 12));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            source_id);
  manager->deallocate_for_sequence(&sequence);
  EXPECT_EQ(
      manager->leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(),
      0u);
}

TEST_P(LinearStateWindowTest, NonOverlapDoesNotWriteInflightCheckpointFront) {
  for (const uint32_t slots : {3u, 4u}) {
    SCOPED_TRACE(slots);
    LinearStateBlockManager manager(
        linear_options(slots,
                       8,
                       GetParam(),
                       /*instance_is_decode=*/false));
    Sequence sequence = make_sequence(0, std::vector<int32_t>(5, 7));
    std::vector<Block> shared = manager.allocate(1);
    std::vector<Block> current_write = manager.allocate(1);
    ASSERT_EQ(shared.size(), 1u);
    ASSERT_EQ(current_write.size(), 1u);
    const int32_t shared_id = shared.front().id();
    const int32_t current_write_id = current_write.front().id();
    std::vector<Block> window;
    window.emplace_back(shared.front());
    window.emplace_back(std::move(current_write.front()));
    current_write.clear();
    sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(window));
    sequence.kv_state().set_kv_cache_tokens_num(5);
    sequence.append_token(8);
    sequence.set_accepted_length(1);
    sequence.kv_state().set_kv_cache_tokens_num(9);
    ASSERT_FALSE(sequence.is_prefill_stage());
    ASSERT_TRUE(last_decode_step_crosses_checkpoint(sequence, 8));
    auto allocated =
        manager.allocate_for_sequence(&sequence, sequence.num_tokens());
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(*allocated));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_EQ(blocks.front().id(), current_write_id);
    EXPECT_NE(blocks.back().id(), shared_id);
    EXPECT_EQ(blocks.back().ref_count(), 1u);
    EXPECT_EQ(shared.front().ref_count(), 1u);
    (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
    sequence.reset();
    shared.clear();
    EXPECT_EQ(manager.num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest, PreviousWriteBecomesReadSourceAfterRotation) {
  LinearStateBlockManager manager(
      linear_options(/*num_slots=*/4,
                     /*block_size=*/8,
                     /*enable_prefix_cache=*/GetParam()));
  Sequence sequence = make_sequence(/*index=*/0, std::vector<int32_t>(5, 7));
  std::vector<Block> window = manager.allocate(/*num_blocks=*/2);
  ASSERT_EQ(window.size(), 2u);
  const int32_t write_id = window.back().id();
  Block retained_write = window.back();
  sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(window));
  sequence.kv_state().set_kv_cache_tokens_num(5);
  sequence.append_token(8);
  ASSERT_FALSE(sequence.is_prefill_stage());
  const int32_t previous_read_id =
      sequence.kv_state().blocks(BlockType::LINEAR).front().id();
  auto allocated =
      manager.allocate_for_sequence(&sequence, sequence.num_tokens());
  ASSERT_TRUE(allocated.has_value());
  EXPECT_TRUE(allocated->empty());
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(blocks.front().id(), write_id);
  EXPECT_EQ(blocks.back().id(), previous_read_id);
  EXPECT_EQ(retained_write.ref_count(), 2u);
  EXPECT_EQ(manager.num_free_blocks(), 1u);
  (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
  sequence.reset();
  retained_write = Block();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, InflightSingleDecodeSlotRequiresPrivateWrite) {
  LinearStateBlockManager manager(linear_options(3, 8, GetParam()));
  Sequence sequence = make_sequence(0, std::vector<int32_t>(5, 7));
  sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
  Block inflight = sequence.kv_state().blocks(BlockType::LINEAR).back();
  const int32_t source_id = inflight.id();
  std::vector<Block> held = manager.allocate(1);
  ASSERT_EQ(held.size(), 1u);
  sequence.kv_state().set_kv_cache_tokens_num(5);
  sequence.append_token(8);

  auto allocated =
      manager.allocate_for_sequence(&sequence, sequence.num_tokens());
  EXPECT_FALSE(allocated.has_value());
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);

  held.clear();
  allocated = manager.allocate_for_sequence(&sequence, sequence.num_tokens());
  ASSERT_TRUE(allocated.has_value());
  ASSERT_EQ(allocated->size(), 1u);
  sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(*allocated));
  const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(blocks.front().id(), source_id);
  EXPECT_NE(blocks.back().id(), source_id);
  EXPECT_EQ(blocks.back().ref_count(), 1u);
  EXPECT_EQ(inflight.ref_count(), 2u);
  (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
  inflight = Block();
  sequence.reset();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, InflightFrontIsNotReusedAsWriteWithoutSpare) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManagerOptions options = linear_options(4, 8, GetParam());
    LinearStateBlockManager manager(options);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(5, 7), overlap);
    sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(2));
    Block inflight = sequence.kv_state().blocks(BlockType::LINEAR).front();
    const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
    std::vector<Block> held = manager.allocate(1);
    ASSERT_EQ(held.size(), 1u);
    sequence.kv_state().set_kv_cache_tokens_num(5);
    sequence.append_token(8);

    auto allocated =
        manager.allocate_for_sequence(&sequence, sequence.num_tokens());
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_EQ(blocks.front().id(), source_id);
    EXPECT_EQ(inflight.ref_count(), 1u);
    EXPECT_EQ(manager.num_free_blocks(), 0u);
    (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
    held.clear();
    inflight = Block();
    sequence.reset();
    EXPECT_EQ(manager.num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest, InflightReadReusesExclusiveWriteAtCheckpoint) {
  for (const bool overlap : {false, true}) {
    for (const bool checkpoint_hit : {false, true}) {
      SCOPED_TRACE(overlap);
      SCOPED_TRACE(checkpoint_hit);
      BlockManagerOptions options =
          linear_options(4, 8, GetParam(), /*instance_is_decode=*/false);
      options.num_speculative_tokens(3);
      LinearStateBlockManager manager(options);
      Sequence sequence = make_sequence(0, std::vector<int32_t>(6, 7), overlap);
      sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(2));
      Block inflight = sequence.kv_state().blocks(BlockType::LINEAR).back();
      const int32_t source_id = inflight.id();
      std::vector<Block> held = manager.allocate(1);
      ASSERT_EQ(held.size(), 1u);
      sequence.kv_state().set_kv_cache_tokens_num(6);
      sequence.append_token(8);
      sequence.set_accepted_length(checkpoint_hit ? 1 : 0);
      sequence.kv_state().set_kv_cache_tokens_num(checkpoint_hit ? 8 : 7);
      EXPECT_EQ(last_decode_step_crosses_checkpoint(sequence, 8),
                checkpoint_hit);
      auto allocated =
          manager.allocate_for_sequence(&sequence, sequence.num_tokens());
      ASSERT_TRUE(allocated.has_value());
      EXPECT_TRUE(allocated->empty());
      const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
      ASSERT_EQ(blocks.size(), 2u);
      EXPECT_EQ(blocks.front().id(), source_id);
      EXPECT_NE(blocks.back().id(), source_id);
      EXPECT_EQ(blocks.back().ref_count(), 1u);
      EXPECT_EQ(inflight.ref_count(), 2u);
      (void)sequence.kv_state().take_blocks(BlockType::LINEAR);
      held.clear();
      inflight = Block();
      sequence.reset();
      EXPECT_EQ(manager.num_used_blocks(), 0u);
    }
  }
}

TEST_P(LinearStateWindowTest,
       ExclusiveSingleSlotSkipsPredictedCheckpointWhenCapacityIsExhausted) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManagerOptions options = linear_options(
        /*num_slots=*/2,
        /*block_size=*/8,
        /*enable_prefix_cache=*/GetParam(),
        /*instance_is_decode=*/false);
    options.num_speculative_tokens(3);
    LinearStateBlockManager manager(options);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(6, 7), overlap);
    sequence.kv_state().add_blocks(BlockType::LINEAR, manager.allocate(1));
    const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
    sequence.kv_state().set_kv_cache_tokens_num(6);
    sequence.append_token(8);
    sequence.kv_state().set_kv_cache_tokens_num(7);
    ASSERT_EQ(sequence.kv_cache_tokens_num(), 7u);
    ASSERT_FALSE(last_decode_step_crosses_checkpoint(sequence, 8));
    ASSERT_EQ(manager.num_free_blocks(), 0u);
    auto allocated =
        manager.allocate_for_sequence(&sequence, sequence.num_tokens());
    ASSERT_TRUE(allocated.has_value());
    EXPECT_TRUE(allocated->empty());
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
    sequence.reset();
    EXPECT_EQ(manager.num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest,
       CompletedBoundaryDoesNotReserveNextSlotBeforePrediction) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManagerOptions options = linear_options(
        /*num_slots=*/3,
        /*block_size=*/8,
        /*enable_prefix_cache=*/GetParam(),
        /*instance_is_decode=*/false);
    options.num_speculative_tokens(3);
    LinearStateBlockManager manager(options);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(6, 7), overlap);
    std::vector<Block> source = manager.allocate(1);
    ASSERT_EQ(source.size(), 1u);
    const int32_t source_id = source.front().id();
    sequence.kv_state().add_blocks(BlockType::LINEAR, std::move(source));
    std::vector<Block> held = manager.allocate(1);
    ASSERT_EQ(held.size(), 1u);
    sequence.kv_state().set_kv_cache_tokens_num(6);
    sequence.append_token(8);
    sequence.set_accepted_length(1);
    sequence.kv_state().set_kv_cache_tokens_num(8);
    ASSERT_TRUE(last_decode_step_crosses_checkpoint(sequence, 8));
    for (const bool spare_available : {false, true}) {
      SCOPED_TRACE(spare_available);
      if (spare_available) {
        held.clear();
      }
      auto allocated =
          manager.allocate_for_sequence(&sequence, sequence.num_tokens());
      ASSERT_TRUE(allocated.has_value());
      EXPECT_TRUE(allocated->empty());
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
      EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
    }
    sequence.reset();
    EXPECT_EQ(manager.num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest,
       DecodeReusesLiveSlotAfterCompletedPrefillBoundary) {
  auto manager = make_manager(/*slots=*/8);
  Sequence sequence = make_sequence(/*index=*/0, std::vector<int32_t>(12, 7));

  ASSERT_TRUE(manager->allocate_sequence(&sequence, /*num_tokens=*/4));
  expect_last_linear_ref_count(sequence.kv_state(), 1u);
  finish_input(sequence, 4);
  manager->cache_for_sequence(&sequence);

  ASSERT_TRUE(manager->allocate_sequence(&sequence, /*num_tokens=*/8));
  expect_last_linear_ref_count(sequence.kv_state(), 1u);
  finish_input(sequence, 8);
  manager->cache_for_sequence(&sequence);

  ASSERT_TRUE(manager->allocate_sequence(&sequence, sequence.num_tokens()));
  expect_last_linear_ref_count(sequence.kv_state(), 1u);
  finish_input(sequence, sequence.num_prompt_tokens());
  manager->cache_for_sequence(&sequence);

  sequence.append_token(8);
  ASSERT_FALSE(sequence.is_prefill_stage());
  const int32_t prefill_result_id = sequence.last_block_id(BlockType::LINEAR);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, sequence.num_tokens()));
  expect_last_linear_ref_count(sequence.kv_state(), 1u);
  const Slice<Block> decode_blocks =
      sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(decode_blocks.size(), 1u);
  EXPECT_EQ(decode_blocks.back().id(), prefill_result_id);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, DecodeRollingExhaustionFallsBackToCurrentSource) {
  auto manager = make_manager(3, 32);
  Sequence sequence = make_sequence(0, {7, 7, 7});
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 3));
  finish_input(sequence, 3);
  sequence.append_token(8);
  const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
  BlockManager* linear_leaf =
      manager->leaf_entries().at(BlockType::LINEAR).leaf.get();
  std::vector<Block> held = linear_leaf->allocate(1);
  ASSERT_EQ(held.size(), 1u);

  for (size_t retry = 0; retry < 2; ++retry) {
    EXPECT_TRUE(manager->allocate_sequence(&sequence, 4));
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
  }

  held.clear();
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            source_id);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, KvFailureDoesNotChangeLinearWindow) {
  auto manager = make_manager(16, 3);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  finish_input(sequence, 4);
  const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
  EXPECT_FALSE(manager->allocate_sequence(&sequence, 8));
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
  EXPECT_EQ(
      manager->leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(),
      1u);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, IncompleteKvGrowthRollsBackLinearAllocation) {
  class EmptyGrowthBlockManager final : public BlockManagerImpl {
   public:
    explicit EmptyGrowthBlockManager(const BlockManager::Options& options)
        : BlockManagerImpl(options) {}

    std::optional<std::vector<Block>> allocate_for_sequence(Sequence*,
                                                            size_t) override {
      return std::vector<Block>{};
    }
  };

  CompositeBlockManager::Options options;
  options.num_blocks(32).kv_block_size(2).enable_prefix_cache(GetParam());
  options.kv_block_size(2);
  options.block_pools()[BlockType::KV] = 32;
  options.block_pools()[BlockType::LINEAR] = 3;
  auto leaves = build_composite_leaves(options);
  BlockManager::Options leaf_options;
  leaf_options.num_blocks(32).kv_block_size(2).enable_prefix_cache(GetParam());
  leaves.at(BlockType::KV).leaf =
      std::make_unique<EmptyGrowthBlockManager>(leaf_options);
  CompositeBlockManager manager(std::move(leaves), options);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(3, 7));
  sequence.kv_state().add_blocks(
      BlockType::KV,
      manager.leaf_entries().at(BlockType::KV).leaf->allocate(2));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 3));
  finish_input(sequence, 3);
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.append_token(8);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 4));
  const int32_t write_id = sequence.last_block_id(BlockType::LINEAR);
  sequence.append_token(9);
  sequence.append_token(10);
  sequence.append_token(11);
  sequence.append_token(12);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 7u);
  ASSERT_FALSE(last_decode_step_crosses_checkpoint(sequence, 4));
  // block_size is 2, so 7 cached tokens plus the next decode token predict a
  // checkpoint. The leaf stages a fresh write before the KV leaf fails, and
  // that in-place release of the stale front is not rolled back.
  EXPECT_FALSE(manager.allocate_sequence(&sequence, 8));
  // The exclusive window swaps before the predicted replacement is staged.
  // The KV leaf fails and that staged slot is dropped, so the swap stays.
  // The previous write is the read source. The other exclusive slot is last.
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_NE(sequence.last_block_id(BlockType::LINEAR), write_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            write_id);
  EXPECT_NE(sequence.kv_state().blocks(BlockType::LINEAR).back().id(),
            write_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  EXPECT_EQ(
      manager.leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(), 2u);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 2u);
  sequence.kv_state().add_blocks(
      BlockType::KV,
      manager.leaf_entries().at(BlockType::KV).leaf->allocate(2));
  ASSERT_TRUE(manager.allocate_sequence(&sequence, 8));
  // The retry still predicts the checkpoint. The failed window has the
  // previous write at the front. Host offload is off, so that front is
  // dropped and a fresh write is appended, then the exclusive window swaps.
  // The previous write is last again. The new slot is the read source.
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_NE(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            write_id);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), write_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().id(),
            write_id);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  EXPECT_EQ(
      manager.leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(), 2u);
  manager.deallocate_for_sequence(&sequence);
  EXPECT_EQ(
      manager.leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(), 0u);
}

TEST_P(LinearStateWindowTest, PrefillCapacityIsIndependentOfCheckpointStride) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  for (const size_t target : {3u, 5u, 8u, 13u}) {
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR),
              target == 3 ? 1u : 2u);
    finish_input(sequence, target);
  }
  manager->deallocate_for_sequence(&sequence);

  Sequence full_prefill = make_sequence(1, std::vector<int32_t>(13, 8));
  ASSERT_TRUE(manager->allocate_sequence(&full_prefill, 16));
  EXPECT_EQ(full_prefill.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager->deallocate_for_sequence(&full_prefill);
}

TEST_P(LinearStateWindowTest, PrefillReusesTwoSlotsAcrossArbitraryChunks) {
  auto manager = make_manager(3);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  int32_t previous_write_id = -1;
  for (const size_t target : {3u, 5u, 8u, 12u, 13u}) {
    SCOPED_TRACE(target);
    const int64_t insert_before =
        HISTOGRAM_prefix_cache_operation_latency_microseconds_insert.count();
    ASSERT_TRUE(manager->allocate_sequence(&sequence, target));
    // Composite publishes KV after each forward; aligned sources (8/12) also
    // insert one LINEAR checkpoint. Both must be counted exactly once.
    EXPECT_EQ(
        HISTOGRAM_prefix_cache_operation_latency_microseconds_insert.count(),
        insert_before + (GetParam() ? (target > 3) + (target >= 12) : 0));
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), target == 3 ? 1u : 2u);
    if (previous_write_id >= 0) {
      EXPECT_NE(blocks.front().id(), blocks.back().id());
      EXPECT_EQ(blocks.front().id(), previous_write_id);
    }
    previous_write_id = blocks.back().id();
    finish_input(sequence, target);
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR),
              target == 3 ? 1u : 2u);
  }
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, ColdPrefillRequiresPrivateWriteSlot) {
  auto manager = make_manager(2);
  Sequence sequence = make_sequence(0, std::vector<int32_t>(9, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  const int32_t source_id = sequence.last_block_id(BlockType::LINEAR);
  const size_t kv_used =
      manager->leaf_entries().at(BlockType::KV).leaf->num_used_blocks();
  finish_input(sequence, 4);
  // No spare slot is free, so prefill keeps the remaining exclusive slot.
  EXPECT_TRUE(manager->allocate_sequence(&sequence, 8));
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), source_id);
  EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_EQ(manager->leaf_entries().at(BlockType::KV).leaf->num_used_blocks(),
            kv_used + 2);
  Sequence consumer = make_sequence(1, std::vector<int32_t>(9, 7));
  manager->allocate_shared_for_sequence(&consumer);
  // The producer has not published a checkpoint yet, so the consumer misses.
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 0u);
  EXPECT_EQ(consumer.last_block_id(BlockType::LINEAR), -1);
  manager->deallocate_for_sequence(&consumer);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, NonOverlapDecodePredictsAndRetiresCheckpoint) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    auto manager = make_manager(3, 256, 0, concurrent);
    Sequence sequence = make_sequence(0, {7, 7, 7});
    ASSERT_TRUE(manager->allocate_sequence(&sequence, 3));
    const int32_t initial_id = sequence.last_block_id(BlockType::LINEAR);
    finish_input(sequence, 3);
    sequence.append_token(8);
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 3u);

    ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
    EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
              initial_id);
    const int32_t rolled_id = sequence.last_block_id(BlockType::LINEAR);
    EXPECT_NE(rolled_id, initial_id);

    sequence.append_token(9);
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 4u);
    ASSERT_TRUE(manager->allocate_sequence(&sequence, 5));
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
    EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), rolled_id);

    BlockManager* leaf =
        manager->leaf_entries().at(BlockType::LINEAR).leaf.get();
    EXPECT_EQ(leaf->num_blocks_in_prefix_cache(), 0u);
    manager->deallocate_for_sequence(&sequence);
    EXPECT_EQ(leaf->num_used_blocks(), 0u);
  }
}

TEST_P(LinearStateWindowTest, OverlapDecodePredictsAndResolvesCheckpoint) {
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 8;
  for (const bool checkpoint_hit : {false, true}) {
    SCOPED_TRACE(checkpoint_hit);
    // Prefix cache off sizes the linear slot as max(block size, chunk). Keep
    // the KV block at the chunk so both modes share this checkpoint grid.
    auto manager = make_manager(4, 256, 3, false, /*block_size=*/8);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(6, 7), true);
    ASSERT_TRUE(manager->allocate_sequence(&sequence, 6));
    finish_input(sequence, 6);

    ASSERT_TRUE(manager->allocate_sequence(&sequence, 10));
    EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 6u);
    ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
    const int32_t initial_id = sequence.last_block_id(BlockType::LINEAR);
    const int32_t historical_id =
        sequence.kv_state().blocks(BlockType::LINEAR).front().id();
    EXPECT_NE(initial_id, historical_id);

    sequence.set_accepted_length(checkpoint_hit ? 1 : 0);
    sequence.kv_state().set_kv_cache_tokens_num(checkpoint_hit ? 8 : 7);
    ASSERT_TRUE(manager->allocate_sequence(&sequence, 12));
    if (checkpoint_hit) {
      // Cache 8 is the KV boundary, so the historical slot is retired.
      // The next speculative span (8 + 3 + 1) stays inside that block, so
      // the live slot is not paired with a new write slot.
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);
      EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), initial_id);
    } else {
      ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
      EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
                initial_id);
      EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), historical_id);
      EXPECT_EQ(
          manager->leaf_entries().at(BlockType::LINEAR).leaf->num_used_blocks(),
          2u);
    }
    manager->deallocate_for_sequence(&sequence);
  }
}

TEST_P(LinearStateWindowTest, FusedDecodeDoesNotSwapSharedPrefillFront) {
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 8;
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    for (const size_t decode_cursor : {12u, 14u}) {
      SCOPED_TRACE(decode_cursor);
      auto manager = make_manager(8, 32, 2, false, 8, overlap);
      Sequence sequence =
          make_sequence(0, std::vector<int32_t>(decode_cursor, 7), overlap);
      ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
      finish_input(sequence, 8);
      ASSERT_TRUE(manager->allocate_sequence(&sequence, decode_cursor));
      const Slice<Block> prefill =
          sequence.kv_state().blocks(BlockType::LINEAR);
      ASSERT_EQ(prefill.size(), 2u);
      const int32_t prefill_checkpoint_id = prefill.front().id();
      const int32_t prefill_live_id = prefill.back().id();
      const Block inflight_read = prefill.front();
      const BlockManager* leaf =
          manager->leaf_entries().at(BlockType::LINEAR).leaf.get();
      EXPECT_EQ(leaf->num_blocks_in_prefix_cache(), GetParam() ? 1u : 0u);

      finish_input(sequence, decode_cursor);
      sequence.set_accepted_length(overlap ? 1 : 0);
      ASSERT_FALSE(sequence.is_prefill_stage());
      ASSERT_FALSE(last_decode_step_crosses_checkpoint(sequence, 8));
      ASSERT_TRUE(manager->allocate_sequence(&sequence, decode_cursor + 3));

      const Slice<Block> decode = sequence.kv_state().blocks(BlockType::LINEAR);
      ASSERT_EQ(decode.size(), decode_cursor == 12 ? 1u : 2u);
      EXPECT_EQ(decode.front().id(), prefill_live_id);
      EXPECT_NE(decode.back().id(), prefill_checkpoint_id);
      if (GetParam()) {
        Sequence consumer =
            make_sequence(1, std::vector<int32_t>(decode_cursor, 7));
        manager->allocate_shared_for_sequence(&consumer);
        ASSERT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR), 1u);
        EXPECT_EQ(consumer.last_block_id(BlockType::LINEAR),
                  prefill_checkpoint_id);
        manager->deallocate_for_sequence(&consumer);
      }
      manager->deallocate_for_sequence(&sequence);
    }
  }
}

TEST_P(LinearStateWindowTest, FlatPrefixMountRestoresCachedTokens) {
  CompositeBlockManager::Options options;
  options.num_blocks(32).kv_block_size(2).enable_prefix_cache(GetParam());
  CompositeBlockManager manager(build_composite_leaves(options), options);
  Sequence producer = make_sequence(0, std::vector<int32_t>(8, 7));
  ASSERT_TRUE(manager.allocate_sequence(&producer, 8));
  finish_input(producer, 8);
  manager.deallocate_for_sequence(&producer);
  Sequence consumer = make_sequence(1, std::vector<int32_t>(8, 7));
  const size_t forecast = manager.prefix_hit_tokens(consumer);
  EXPECT_FALSE(consumer.has_any_blocks());
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(forecast, consumer.kv_cache_tokens_num());
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 6u : 0u);
  ASSERT_TRUE(manager.allocate_sequence(&consumer, 8));
  finish_input(consumer, 8);
  const int32_t tail_id = consumer.kv_state().blocks(BlockType::KV).back().id();
  manager.allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 8u);
  EXPECT_EQ(consumer.kv_state().blocks(BlockType::KV).back().id(), tail_id);
  manager.deallocate_for_sequence(&consumer);
}

TEST_P(LinearStateWindowTest, PrefixMountIsSparseAndMatchedOnlyOnce) {
  auto manager = make_manager();
  Sequence producer = make_sequence(0, std::vector<int32_t>(13, 7));
  for (const size_t target : {4, 8, 12, 13}) {
    ASSERT_TRUE(manager->allocate_sequence(&producer, target));
    finish_input(producer, target);
  }
  manager->deallocate_for_sequence(&producer);
  Sequence consumer = make_sequence(1, std::vector<int32_t>(13, 7));
  const size_t forecast = manager->prefix_hit_tokens(consumer);
  EXPECT_FALSE(consumer.has_any_blocks());
  EXPECT_EQ(consumer.kv_cache_tokens_num(), 0u);
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(forecast, consumer.kv_cache_tokens_num());
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  // A linear mount keeps one restore source, the deepest checkpoint.
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 1u : 0u);
  const int32_t source_id = consumer.last_block_id(BlockType::LINEAR);
  if (GetParam()) {
    const Slice<Block> blocks = consumer.kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(blocks[0].is_valid());
  }
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.last_block_id(BlockType::LINEAR), source_id);
  ASSERT_TRUE(manager->allocate_sequence(&consumer, GetParam() ? 13 : 4));
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 2u : 1u);
  if (GetParam()) {
    EXPECT_EQ(consumer.kv_state().blocks(BlockType::LINEAR).front().id(),
              source_id);
  }
  finish_input(consumer, GetParam() ? 13 : 4);
  EXPECT_EQ(consumer.kv_state().num_blocks(BlockType::LINEAR),
            GetParam() ? 2u : 1u);
  manager->deallocate_for_sequence(&consumer);
  consumer.reset();
  manager->allocate_shared_for_sequence(&consumer);
  EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), GetParam() ? 12u : 0u);
  manager->deallocate_for_sequence(&consumer);
}

TEST_P(LinearStateWindowTest, PrefixMountClampsToCachedCheckpoint) {
  for (const bool concurrent : {false, true}) {
    SCOPED_TRACE(concurrent);
    auto manager = make_manager(16, 32, 0, concurrent);
    Sequence producer = make_sequence(0, {7, 7, 7, 7, 7, 7, 1, 1, 1});
    for (const size_t target : {4u, 9u}) {
      ASSERT_TRUE(manager->allocate_sequence(&producer, target));
      finish_input(producer, target);
    }
    manager->deallocate_for_sequence(&producer);
    Sequence consumer = make_sequence(1, {7, 7, 7, 7, 7, 7, 2, 2, 2});
    manager->allocate_shared_for_sequence(&consumer);
    EXPECT_EQ(consumer.kv_cache_tokens_num(), GetParam() ? 4u : 0u);
    manager->deallocate_for_sequence(&consumer);
  }
}

TEST_P(LinearStateWindowTest, DuplicateHashesStillAllocateDistinctOutputs) {
  auto manager = make_manager();
  Sequence first = make_sequence(0, std::vector<int32_t>(9, 7));
  Sequence second = make_sequence(1, std::vector<int32_t>(9, 7));
  manager->allocate_shared_for_sequence(&first);
  manager->allocate_shared_for_sequence(&second);
  ASSERT_TRUE(manager->allocate_sequence(&first, 4));
  ASSERT_TRUE(manager->allocate_sequence(&second, 4));
  const int32_t second_source_id = second.last_block_id(BlockType::LINEAR);
  finish_input(first, 4);
  finish_input(second, 4);
  ASSERT_TRUE(manager->allocate_sequence(&first, 8));
  ASSERT_TRUE(manager->allocate_sequence(&second, 8));
  EXPECT_NE(second.last_block_id(BlockType::LINEAR), second_source_id);
  EXPECT_EQ(second.kv_state().blocks(BlockType::LINEAR)[0].id(),
            second_source_id);
  EXPECT_EQ(manager->leaf_entries()
                .at(BlockType::LINEAR)
                .leaf->num_blocks_in_prefix_cache(),
            GetParam() ? 1u : 0u);
  manager->deallocate_for_sequence(&first);
  manager->deallocate_for_sequence(&second);
}

TEST_P(LinearStateWindowTest, PrefixMissStaysMatchedUntilReset) {
  auto manager = make_manager();
  Sequence waiting = make_sequence(0, std::vector<int32_t>(9, 7));
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), 0u);
  Sequence producer = make_sequence(1, std::vector<int32_t>(9, 7));
  for (const size_t target : {4, 8, 9}) {
    ASSERT_TRUE(manager->allocate_sequence(&producer, target));
    finish_input(producer, target);
  }
  manager->deallocate_for_sequence(&producer);
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(manager->allocate_sequence(&waiting, 4));
  EXPECT_EQ(waiting.kv_state().num_blocks(BlockType::LINEAR), 1u);
  manager->deallocate_for_sequence(&waiting);
  waiting.reset();
  manager->allocate_shared_for_sequence(&waiting);
  EXPECT_EQ(waiting.kv_cache_tokens_num(), GetParam() ? 8u : 0u);
  manager->deallocate_for_sequence(&waiting);
}

TEST_P(LinearStateWindowTest,
       OverlapPrefillKeepsTwoBlocksWithoutCompletionHooks) {
  auto manager = make_manager();
  Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 4));
  finish_input(sequence, 4);
  const int32_t first_id = sequence.last_block_id(BlockType::LINEAR);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 8));
  const int32_t second_id = sequence.last_block_id(BlockType::LINEAR);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            first_id);
  Batch second_batch(&sequence);
  sequence.kv_state().set_kv_cache_tokens_num(8);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), second_id);
  ASSERT_TRUE(manager->allocate_sequence(&sequence, 12));
  const int32_t third_id = sequence.last_block_id(BlockType::LINEAR);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).front().id(),
            second_id);
  EXPECT_NE(second_id, third_id);
  Batch third_batch(&sequence);
  sequence.kv_state().set_kv_cache_tokens_num(12);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), third_id);
  if (!GetParam()) {
    for (const Block& block : sequence.kv_state().blocks(BlockType::LINEAR)) {
      EXPECT_GT(block.ref_count(), 1u);
    }
  }
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 2u);
  EXPECT_EQ(sequence.last_block_id(BlockType::LINEAR), third_id);
  manager->deallocate_for_sequence(&sequence);
}

TEST_P(LinearStateWindowTest, PoolReleasesCancelledSequenceBeforeResults) {
  for (const bool discard : {false, true}) {
    BlockManagerPool::Options options;
    options.num_blocks(32).kv_block_size(2).enable_prefix_cache(GetParam());
    options.kv_block_size(2);
    options.block_pools()[BlockType::KV] = 32;
    options.block_pools()[BlockType::LINEAR] = 8;
    block_test::TestBlockManagerPool pool(options);
    Sequence sequence = make_sequence(0, std::vector<int32_t>(13, 7));
    ASSERT_TRUE(pool.allocate(&sequence, 4));
    std::vector<Batch> first_batch(1);
    first_batch.front().add(&sequence, 4);
    sequence.kv_state().set_kv_cache_tokens_num(4);
    ASSERT_TRUE(pool.allocate(&sequence, 8));
    std::vector<Batch> second_batch(1);
    second_batch.front().add(&sequence, 4);
    sequence.kv_state().set_kv_cache_tokens_num(8);
    sequence.set_cancel();
    if (discard) {
      sequence.reset();
    } else {
      pool.deallocate(&sequence);
    }
    EXPECT_FALSE(sequence.has_any_blocks());
    EXPECT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 0u);
    EXPECT_EQ(sequence.kv_cache_tokens_num(), 0u);
    Sequence replacement = make_sequence(1, {9, 9, 9, 9});
    EXPECT_TRUE(pool.allocate(&replacement, 4));
    replacement.reset();
  }
}

INSTANTIATE_TEST_SUITE_P(PrefixCacheModes,
                         LinearStateWindowTest,
                         ::testing::Bool());

namespace {

CompositeBlockManager::Options make_v41_prefix_options(
    uint32_t window_size = 128) {
  CompositeBlockManager::Options options = MakeCompositeOptions(
      /*base_num_blocks=*/128,
      /*block_size=*/kBaseBlockSize,
      window_size,
      /*max_seqs_per_batch=*/4);
  options.kv_block_size(128).num_blocks(128);
  options.kv_block_size(128);
  options.block_pools().at(BlockType::KV) = 128;
  return options;
}

using tests::make_image_mm_data;

BlockManagerPool::Options make_v41_prefix_pool_options() {
  return make_v41_prefix_options();
}

using V41PrefixCacheTest = ::testing::Test;

void publish_v41_prompt(CompositeBlockManager& manager,
                        const std::vector<int32_t>& tokens,
                        const MMData& mm_data = MMData()) {
  Sequence cold = MakeTestSequence(
      /*index=*/0, tokens, /*sample_slots=*/nullptr, &mm_data);
  ASSERT_TRUE(manager.allocate_sequence(&cold, tokens.size()));
  cold.kv_state().incr_kv_cache_tokens_num(tokens.size());
  manager.deallocate_for_sequence(&cold);
  cold.reset();
}

}  // namespace

TEST_F(V41PrefixCacheTest, V41PrefixCacheDefaultsOnLikeV4) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  ASSERT_TRUE(options.enable_prefix_cache());
  CompositeBlockManager manager(build_composite_leaves(options), options);
  EXPECT_TRUE(manager.prefix_cache_enabled());
  EXPECT_TRUE(manager.has_prefix_leaf(BlockType::KV));
  EXPECT_TRUE(manager.has_prefix_leaf(BlockType::SWA));
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    EXPECT_TRUE(manager.leaf_entries().at(type).supports_prefix_cache);
    EXPECT_TRUE(
        manager.leaf_entries().at(type).leaf->options().enable_prefix_cache());
  }
  publish_v41_prompt(manager, std::vector<int32_t>(769, /*value=*/7));
  Sequence hot =
      MakeTestSequence(/*index=*/1, std::vector<int32_t>(769, /*value=*/7));
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  EXPECT_EQ(hot.kv_cache_tokens_num(), 768u);
  manager.deallocate_for_sequence(&hot);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheFollowsV4EnableSwitch) {
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    CompositeBlockManager::Options options = make_v41_prefix_options();
    options.enable_prefix_cache(enabled);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      EXPECT_EQ(manager.leaf_entries().at(type).supports_prefix_cache, enabled);
      EXPECT_EQ(
          manager.leaf_entries().at(type).leaf->options().enable_prefix_cache(),
          enabled);
    }
  }
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheKeepsDeviceOnlyRolePolicy) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  for (const bool is_decode : {false, true}) {
    SCOPED_TRACE(is_decode);
    options.instance_is_decode(is_decode);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      const BlockManager* leaf = block_test::leaf_of(manager, type);
      ASSERT_NE(leaf, nullptr);
      EXPECT_EQ(leaf->options().enable_prefix_cache(),
                type != BlockType::SWA || !is_decode);
    }
    EXPECT_TRUE(manager.prefix_cache_enabled());
    EXPECT_TRUE(manager.has_leaf(BlockType::SWA));
    EXPECT_EQ(manager.has_prefix_leaf(BlockType::SWA), !is_decode);
  }
}

TEST_F(V41PrefixCacheTest, PrefixCacheUsesKvOnlyWithoutSwa) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager::LeafMap leaves = build_composite_leaves(options);
  ASSERT_EQ(leaves.erase(BlockType::SWA), 1u);
  CompositeBlockManager manager(std::move(leaves), options);
  EXPECT_TRUE(manager.prefix_cache_enabled());
  EXPECT_TRUE(manager.has_prefix_leaf(BlockType::KV));
  EXPECT_FALSE(manager.has_leaf(BlockType::SWA));
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheRejectsMissingHistoryLeaves) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager::LeafMap leaves = build_composite_leaves(options);
  ASSERT_EQ(leaves.erase(BlockType::KV), 1u);
  EXPECT_DEATH(
      { CompositeBlockManager manager(std::move(leaves), options); },
      "SWA prefix cache requires a KV leaf");
}

TEST_F(V41PrefixCacheTest, V41SingleTokenGroupUsesItsOwnRestoreUnit) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  ASSERT_TRUE(manager.prefix_cache_enabled());
  ASSERT_TRUE(manager.has_prefix_leaf(BlockType::SWA));
  const BlockType type = BlockType::KV;
  const size_t unit = kBaseBlockSize;
  const size_t prompt_tokens = 4 * unit;
  const std::vector<int32_t> tokens(prompt_tokens, /*value=*/7);
  publish_v41_prompt(manager, tokens);

  Sequence repeat = MakeTestSequence(/*index=*/1, tokens);
  const size_t repeat_forecast = manager.prefix_hit_tokens(repeat);
  manager.allocate_shared_for_sequence(&repeat);
  EXPECT_EQ(repeat_forecast, repeat.kv_cache_tokens_num());
  EXPECT_EQ(repeat.kv_cache_tokens_num(), prompt_tokens - unit);
  EXPECT_EQ(repeat.kv_state().shared_blocks_num(type), 3u);
  EXPECT_EQ(repeat.kv_state().shared_blocks_num(BlockType::SWA),
            (prompt_tokens - unit) / kBaseBlockSize);
  manager.deallocate_for_sequence(&repeat);

  std::vector<int32_t> extended = tokens;
  extended.emplace_back(11);
  Sequence suffix = MakeTestSequence(/*index=*/2, std::move(extended));
  const size_t suffix_forecast = manager.prefix_hit_tokens(suffix);
  manager.allocate_shared_for_sequence(&suffix);
  EXPECT_EQ(suffix_forecast, suffix.kv_cache_tokens_num());
  EXPECT_EQ(suffix.kv_cache_tokens_num(), prompt_tokens);
  EXPECT_EQ(suffix.kv_state().shared_blocks_num(type), 4u);
  manager.deallocate_for_sequence(&suffix);
}

TEST_F(V41PrefixCacheTest, V41SampleSelectorsRetainRequiredHiddenPositions) {
  for (const size_t position : {0u, 1u, 256u, 257u, 512u, 513u}) {
    SCOPED_TRACE(position);
    const CompositeBlockManager::Options options = make_v41_prefix_options();
    CompositeBlockManager manager(build_composite_leaves(options), options);
    const std::vector<int32_t> prompt(515, /*value=*/7);
    publish_v41_prompt(manager, prompt);
    const std::vector<SampleSlot> slots = {{"sample", 0, 513},
                                           {"sample", 1, position}};
    Sequence selected = MakeTestSequence(/*index=*/1, prompt, &slots);
    manager.allocate_shared_for_sequence(&selected);
    const size_t source_position = position == 0 ? 0 : position - 1;
    const size_t expected = source_position / 128 * 128;
    EXPECT_EQ(selected.kv_cache_tokens_num(), expected);
    EXPECT_LE(selected.kv_cache_tokens_num(), source_position);
    EXPECT_EQ(selected.kv_state().shared_blocks_num(BlockType::KV),
              expected / 128);
    manager.deallocate_for_sequence(&selected);

    Sequence normal = MakeTestSequence(/*index=*/2, prompt);
    manager.allocate_shared_for_sequence(&normal);
    EXPECT_EQ(normal.kv_cache_tokens_num(), 512u);
    manager.deallocate_for_sequence(&normal);
  }
}

TEST_F(V41PrefixCacheTest, V41DisabledPrefixCacheDoesNotPublishOrMount) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  options.enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  publish_v41_prompt(manager, std::vector<int32_t>(/*count=*/769, /*value=*/7));
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);
  Sequence hot = MakeTestSequence(/*index=*/1, std::vector<int32_t>(769, 7));
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.deallocate_for_sequence(&hot);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheUsesCommonTokenBoundary) {
  const std::vector<std::pair<size_t, size_t>> cases = {{127, 0},
                                                        {128, 0},
                                                        {255, 128},
                                                        {256, 128},
                                                        {257, 256},
                                                        {511, 384},
                                                        {512, 384},
                                                        {513, 512},
                                                        {768, 640},
                                                        {769, 768}};
  for (const auto& [prompt_tokens, expected_hit] : cases) {
    SCOPED_TRACE(prompt_tokens);
    const CompositeBlockManager::Options options = make_v41_prefix_options();
    CompositeBlockManager manager(build_composite_leaves(options), options);
    publish_v41_prompt(manager,
                       std::vector<int32_t>(prompt_tokens + 1, /*value=*/7));
    Sequence hot = MakeTestSequence(
        /*index=*/1, std::vector<int32_t>(prompt_tokens, /*value=*/7));
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), expected_hit);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
              expected_hit / kBaseBlockSize);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::SWA),
              expected_hit / kBaseBlockSize);
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, V41PrefixCachePublishesOnlyCompletedUnits) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  Sequence cold = MakeTestSequence(/*index=*/0, std::vector<int32_t>(769, 7));
  ASSERT_TRUE(manager.allocate_sequence(&cold, /*num_tokens=*/769));
  cold.kv_state().incr_kv_cache_tokens_num(/*size=*/127);
  manager.cache_full_blocks_for_sequence(&cold);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::KV)
                .leaf->num_blocks_in_prefix_cache(),
            0u);
  cold.kv_state().incr_kv_cache_tokens_num(/*size=*/1);
  manager.cache_full_blocks_for_sequence(&cold);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::KV)
                .leaf->num_blocks_in_prefix_cache(),
            1u);
  Sequence hot = MakeTestSequence(/*index=*/1, std::vector<int32_t>(769, 7));
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 128u);
  manager.deallocate_for_sequence(&hot);
  manager.deallocate_for_sequence(&cold);
}

TEST_F(V41PrefixCacheTest, V41ChunkedPrefillSharesPrefixWithStandardSwitch) {
  for (const bool enabled : {false, true}) {
    for (const size_t chunk_tokens : {128u, 384u}) {
      for (const uint32_t window_tokens : {128u, 512u}) {
        SCOPED_TRACE(enabled);
        SCOPED_TRACE(chunk_tokens);
        SCOPED_TRACE(window_tokens);
        CompositeBlockManager::Options options =
            make_v41_prefix_options(window_tokens);
        options.enable_prefix_cache(enabled);
        CompositeBlockManager manager(build_composite_leaves(options), options);
        const std::vector<int32_t> tokens(1025, /*value=*/7);
        Sequence cold = MakeTestSequence(/*index=*/0, tokens);
        for (size_t completed = 0; completed < tokens.size();) {
          const size_t target =
              std::min(completed + chunk_tokens, tokens.size());
          ASSERT_TRUE(manager.allocate_sequence(&cold, target));
          const size_t published_tokens = enabled ? completed / 128 * 128 : 0;
          EXPECT_EQ(cold.kv_state().num_cached_blocks(BlockType::KV),
                    published_tokens / 128);
          cold.kv_state().set_kv_cache_tokens_num(target);
          completed = target;
        }
        manager.deallocate_for_sequence(&cold);
        cold.reset();

        const std::vector<int32_t> extended(1537, /*value=*/7);
        Sequence hot = MakeTestSequence(/*index=*/1, extended);
        const size_t forecast = manager.prefix_hit_tokens(hot);
        EXPECT_FALSE(hot.has_any_blocks());
        EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
        manager.allocate_shared_for_sequence(&hot);
        EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
        const size_t expected_hit = enabled ? 1024 : 0;
        ASSERT_EQ(hot.kv_cache_tokens_num(), expected_hit);
        EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
                  expected_hit / 128);
        for (size_t completed = expected_hit; completed < extended.size();) {
          const size_t target =
              std::min(completed + chunk_tokens, extended.size());
          ASSERT_TRUE(manager.allocate_sequence(&hot, target));
          EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
                    expected_hit / 128);
          hot.kv_state().set_kv_cache_tokens_num(target);
          completed = target;
        }
        manager.deallocate_for_sequence(&hot);
      }
    }
  }
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheUsesOneLogicalCompressedTable) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  const size_t unit_tokens = 128;
  ASSERT_EQ(manager.leaf_entries().size(), 2u);
  ASSERT_EQ(manager.leaf_entries().at(BlockType::KV).leaf->block_size(),
            unit_tokens);
  const std::vector<int32_t> tokens(2 * unit_tokens + 1, /*value=*/7);
  Sequence cold = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&cold, tokens.size()));
  cold.kv_state().incr_kv_cache_tokens_num(unit_tokens - 1);
  manager.cache_full_blocks_for_sequence(&cold);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);

  cold.kv_state().incr_kv_cache_tokens_num(/*size=*/1);
  manager.cache_full_blocks_for_sequence(&cold);
  EXPECT_EQ(manager.leaf_entries()
                .at(BlockType::KV)
                .leaf->num_blocks_in_prefix_cache(),
            1u);

  Sequence hot = MakeTestSequence(/*index=*/1, tokens);
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  EXPECT_EQ(hot.kv_cache_tokens_num(), unit_tokens);
  EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV), 1u);
  EXPECT_EQ(hot.kv_state().num_blocks(BlockType::SWA),
            unit_tokens / kBaseBlockSize);
  EXPECT_TRUE(hot.kv_state().blocks(BlockType::SWA).back().is_valid());
  manager.deallocate_for_sequence(&hot);
  manager.deallocate_for_sequence(&cold);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheMissesIfAnyRequiredGroupIsGone) {
  for (const BlockType missing : {BlockType::SWA, BlockType::KV}) {
    SCOPED_TRACE(static_cast<int32_t>(missing));
    const CompositeBlockManager::Options options = make_v41_prefix_options();
    CompositeBlockManager manager(build_composite_leaves(options), options);
    publish_v41_prompt(manager, std::vector<int32_t>(769, 7));
    block_test::leaf_of(manager, missing)->reset_prefix_cache();
    Sequence hot = MakeTestSequence(/*index=*/1, std::vector<int32_t>(769, 7));
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      EXPECT_EQ(hot.kv_state().shared_blocks_num(type), 0u);
    }
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, V41PrefixCachePreservesSharedBlocksOnContinuation) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  publish_v41_prompt(manager, std::vector<int32_t>(769, 7));
  Sequence first = MakeTestSequence(/*index=*/1, std::vector<int32_t>(769, 7));
  Sequence second = MakeTestSequence(/*index=*/2, std::vector<int32_t>(770, 7));
  manager.allocate_shared_for_sequence(&first);
  manager.allocate_shared_for_sequence(&second);
  ASSERT_EQ(first.kv_state().kv_cache_tokens_num(), 768u);
  ASSERT_EQ(second.kv_state().kv_cache_tokens_num(), 768u);
  const int32_t shared_swa_id =
      first.kv_state().blocks(BlockType::SWA).back().id();
  EXPECT_EQ(second.kv_state().blocks(BlockType::SWA).back().id(),
            shared_swa_id);
  ASSERT_TRUE(manager.allocate_sequence(&first, /*num_tokens=*/769));
  ASSERT_TRUE(manager.allocate_sequence(&second, /*num_tokens=*/770));
  EXPECT_NE(first.kv_state().blocks(BlockType::SWA).back().id(), shared_swa_id);
  EXPECT_NE(second.kv_state().blocks(BlockType::SWA).back().id(),
            shared_swa_id);
  EXPECT_NE(first.kv_state().blocks(BlockType::SWA).back().id(),
            second.kv_state().blocks(BlockType::SWA).back().id());
  for (const BlockType type : {BlockType::KV}) {
    const Slice<Block> a = first.kv_state().blocks(type);
    const Slice<Block> b = second.kv_state().blocks(type);
    const size_t shared = first.kv_state().shared_blocks_num(type);
    for (size_t i = 0; i < shared; ++i) {
      EXPECT_EQ(a[i].id(), b[i].id());
    }
    EXPECT_NE(a.back().id(), b.back().id());
  }
  manager.allocate_shared_for_sequence(&first);
  EXPECT_EQ(first.kv_state().kv_cache_tokens_num(), 768u);
  first.kv_state().incr_kv_cache_tokens_num(/*size=*/1);
  manager.allocate_shared_for_sequence(&first);
  EXPECT_EQ(first.kv_state().kv_cache_tokens_num(), 769u);
  manager.deallocate_for_sequence(&first);
  manager.deallocate_for_sequence(&second);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheRequiresCompleteSwaWindow) {
  for (const uint32_t window_size : {128u, 256u, 512u}) {
    SCOPED_TRACE(window_size);
    const CompositeBlockManager::Options options =
        make_v41_prefix_options(window_size);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    publish_v41_prompt(manager, std::vector<int32_t>(769, 7));
    Sequence hot = MakeTestSequence(/*index=*/1, std::vector<int32_t>(513, 7));
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    ASSERT_EQ(hot.kv_state().kv_cache_tokens_num(), 512u);
    const Slice<Block> swa = hot.kv_state().blocks(BlockType::SWA);
    const uint32_t swa_blocks_per_seq = options.swa_blocks_per_seq();
    ASSERT_GE(swa.size(), swa_blocks_per_seq);
    for (size_t i = swa.size() - swa_blocks_per_seq; i < swa.size(); ++i) {
      EXPECT_TRUE(swa[i].is_valid());
    }
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, V41ShortPrefixRestoresAvailableSwaHistory) {
  const uint32_t window_size = 512u;
  const size_t prefix_tokens = 128;
  CompositeBlockManager::Options options = make_v41_prefix_options(window_size);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  publish_v41_prompt(manager, std::vector<int32_t>(prefix_tokens, 7));
  Sequence hot = MakeTestSequence(
      /*index=*/1, std::vector<int32_t>(prefix_tokens + 1, 7));
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  EXPECT_EQ(hot.kv_cache_tokens_num(), prefix_tokens);
  const Slice<Block> swa = hot.kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(swa.size(), prefix_tokens / kBaseBlockSize);
  for (const Block& block : swa) {
    EXPECT_TRUE(block.is_valid());
  }
  EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
            prefix_tokens / kBaseBlockSize);
  ASSERT_TRUE(manager.allocate_sequence(&hot, prefix_tokens + 1));
  manager.deallocate_for_sequence(&hot);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheRejectsHoleInsideRequiredSwaTail) {
  const CompositeBlockManager::Options options = make_v41_prefix_options(512);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  const std::vector<int32_t> tokens(769, 7);
  Sequence producer = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(manager.allocate_sequence(&producer, tokens.size()));
  producer.kv_state().set_kv_cache_tokens_num(tokens.size());
  manager.cache_full_blocks_for_sequence(&producer);
  const Slice<Block> swa = producer.kv_state().blocks(BlockType::SWA);
  ASSERT_GE(swa.size(), 6u);
  std::vector<Block> retained;
  for (const size_t index : {0u, 1u, 2u, 4u, 5u}) {
    retained.push_back(swa[index]);
  }
  manager.deallocate_for_sequence(&producer);
  BlockManager* swa_leaf = block_test::leaf_of(manager, BlockType::SWA);
  ASSERT_NE(swa_leaf, nullptr);
  swa_leaf->reset_prefix_cache();
  swa_leaf->cache(retained);
  retained.clear();

  Sequence hot = MakeTestSequence(/*index=*/1, tokens);
  const size_t forecast = manager.prefix_hit_tokens(hot);
  EXPECT_FALSE(hot.has_any_blocks());
  EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
  // The missing fourth SWA block prevents restoring the 512-token window.
  // The first three compressed units still have complete history.
  EXPECT_EQ(hot.kv_cache_tokens_num(), 384u);
  EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::SWA), 3u);
  EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV), 3u);
  manager.deallocate_for_sequence(&hot);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheMissesForDifferentTokenPrefix) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  publish_v41_prompt(manager, std::vector<int32_t>(769, /*value=*/7));
  Sequence unrelated = MakeTestSequence(
      /*index=*/1, std::vector<int32_t>(769, /*value=*/11));
  manager.allocate_shared_for_sequence(&unrelated);
  EXPECT_EQ(unrelated.kv_state().kv_cache_tokens_num(), 0u);
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    EXPECT_EQ(unrelated.kv_state().shared_blocks_num(type), 0u);
  }
  manager.deallocate_for_sequence(&unrelated);
}

TEST_F(V41PrefixCacheTest, V41PrefixCacheRecomputesDivergentSuffix) {
  const CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  publish_v41_prompt(manager, std::vector<int32_t>(769, /*value=*/7));
  std::vector<int32_t> tokens(769, /*value=*/7);
  tokens[600] = 11;
  Sequence branch = MakeTestSequence(/*index=*/1, tokens);
  manager.allocate_shared_for_sequence(&branch);
  EXPECT_EQ(branch.kv_state().kv_cache_tokens_num(), 512u);
  ASSERT_TRUE(manager.allocate_sequence(&branch, tokens.size()));
  EXPECT_EQ(branch.kv_state().shared_blocks_num(BlockType::KV), 4u);
  manager.deallocate_for_sequence(&branch);
}

TEST_F(V41PrefixCacheTest, V41CancelledSharedAliasReleasesAllLeafUsage) {
  for (const bool discard : {false, true}) {
    for (const bool reverse_order : {false, true}) {
      SCOPED_TRACE(discard);
      SCOPED_TRACE(reverse_order);
      block_test::TestBlockManagerPool pool(make_v41_prefix_pool_options());
      const auto leaf_usage = [&pool]() {
        std::vector<size_t> usage;
        for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
          usage.push_back(block_test::leaf_of(pool, /*dp_rank=*/0, type)
                              ->num_used_blocks());
        }
        return usage;
      };
      const std::vector<size_t> initial_usage = leaf_usage();
      const std::vector<int32_t> tokens(769, /*value=*/7);
      Sequence producer = MakeTestSequence(/*index=*/0, tokens);
      ASSERT_TRUE(pool.allocate(&producer, tokens.size()));
      producer.kv_state().set_kv_cache_tokens_num(tokens.size());
      pool.deallocate(&producer);
      EXPECT_EQ(leaf_usage(), initial_usage);

      Sequence first = MakeTestSequence(/*index=*/1, tokens);
      Sequence second = MakeTestSequence(/*index=*/2, tokens);
      ASSERT_TRUE(pool.allocate(&first, tokens.size()));
      ASSERT_TRUE(pool.allocate(&second, tokens.size()));
      ASSERT_EQ(first.kv_cache_tokens_num(), 768u);
      ASSERT_EQ(second.kv_cache_tokens_num(), 768u);
      std::vector<int32_t> shared_ids;
      for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
        const Slice<Block> a = first.kv_state().blocks(type);
        const Slice<Block> b = second.kv_state().blocks(type);
        const size_t shared = first.kv_state().shared_blocks_num(type);
        ASSERT_GT(shared, 0u);
        ASSERT_GE(b.size(), shared);
        EXPECT_EQ(a[shared - 1].id(), b[shared - 1].id());
        shared_ids.push_back(a[shared - 1].id());
      }
      const auto release = [&pool, discard](Sequence* sequence) {
        sequence->set_cancel();
        if (discard) {
          // Drop the aliases without the pool's prefix-cache flush.
          sequence->reset();
        } else {
          pool.deallocate(sequence);
        }
        EXPECT_FALSE(sequence->has_any_blocks());
        EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
      };
      Sequence* released = reverse_order ? &second : &first;
      Sequence* survivor = reverse_order ? &first : &second;
      release(released);
      size_t group = 0;
      for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
        const Slice<Block> blocks = survivor->kv_state().blocks(type);
        const size_t shared = survivor->kv_state().shared_blocks_num(type);
        ASSERT_GT(shared, 0u);
        EXPECT_TRUE(blocks[shared - 1].is_valid());
        EXPECT_EQ(blocks[shared - 1].id(), shared_ids[group]);
        EXPECT_GT(leaf_usage()[group], initial_usage[group]);
        ++group;
      }
      release(survivor);
      EXPECT_EQ(leaf_usage(), initial_usage);

      Sequence revisit = MakeTestSequence(/*index=*/3, tokens);
      ASSERT_TRUE(pool.allocate(&revisit, tokens.size()));
      EXPECT_EQ(revisit.kv_cache_tokens_num(), 768u);
      pool.deallocate(&revisit);
      EXPECT_EQ(leaf_usage(), initial_usage);
      pool.reset_prefix_cache();
      EXPECT_EQ(leaf_usage(), initial_usage);
    }
  }
}

TEST_F(V41PrefixCacheTest,
       V41CancelledPartialForwardDoesNotPublishUnfinishedUnit) {
  block_test::TestBlockManagerPool pool(make_v41_prefix_pool_options());
  const std::vector<size_t> initial_usage = pool.num_used_blocks();
  const std::vector<int32_t> tokens(769, /*value=*/7);
  Sequence cancelled = MakeTestSequence(/*index=*/0, tokens);
  ASSERT_TRUE(pool.allocate(&cancelled, /*num_tokens=*/384));
  cancelled.kv_state().set_kv_cache_tokens_num(257);
  cancelled.set_cancel();
  pool.deallocate(&cancelled);
  EXPECT_EQ(pool.num_used_blocks(), initial_usage);

  Sequence revisit = MakeTestSequence(/*index=*/1, tokens);
  pool.allocate_shared(&revisit);
  EXPECT_EQ(revisit.kv_cache_tokens_num(), 256u);
  EXPECT_EQ(revisit.kv_state().shared_blocks_num(BlockType::KV), 2u);
  pool.deallocate(&revisit);
  pool.reset_prefix_cache();
  EXPECT_EQ(pool.num_used_blocks(), initial_usage);
}

TEST_F(V41PrefixCacheTest, V41PrefixPoolsDoNotSharePublishedEntries) {
  auto options = make_v41_prefix_pool_options();
  block_test::TestBlockManagerPool pool(options.dp_size(2));
  const std::vector<int32_t> tokens(769, /*value=*/7);
  Sequence producer = MakeTestSequence(/*index=*/0, tokens);
  producer.set_dp_rank(0);
  ASSERT_TRUE(pool.allocate(&producer, tokens.size()));
  producer.kv_state().set_kv_cache_tokens_num(tokens.size());
  pool.deallocate(&producer);

  Sequence other_pool = MakeTestSequence(/*index=*/1, tokens);
  other_pool.set_dp_rank(1);
  pool.allocate_shared(&other_pool);
  EXPECT_EQ(other_pool.kv_cache_tokens_num(), 0u);
  pool.deallocate(&other_pool);

  Sequence same_pool = MakeTestSequence(/*index=*/2, tokens);
  same_pool.set_dp_rank(0);
  pool.allocate_shared(&same_pool);
  EXPECT_EQ(same_pool.kv_cache_tokens_num(), 768u);
  pool.deallocate(&same_pool);

  Sequence second_producer = MakeTestSequence(/*index=*/3, tokens);
  second_producer.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&second_producer, tokens.size()));
  second_producer.kv_state().set_kv_cache_tokens_num(tokens.size());
  pool.deallocate(&second_producer);
  for (const int32_t dp_rank : {0, 1}) {
    Sequence warmed = MakeTestSequence(/*index=*/4, tokens);
    warmed.set_dp_rank(dp_rank);
    pool.allocate_shared(&warmed);
    EXPECT_EQ(warmed.kv_cache_tokens_num(), 768u);
    pool.deallocate(&warmed);
  }
}

TEST_F(V41PrefixCacheTest, V41PressureEvictsPrefixAndAllowsRepublication) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  options.num_blocks(10);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  const size_t initial_usage = manager.num_used_blocks();
  const std::vector<int32_t> first_tokens(769, /*value=*/7);
  publish_v41_prompt(manager, first_tokens);
  Sequence first_hit = MakeTestSequence(/*index=*/1, first_tokens);
  manager.allocate_shared_for_sequence(&first_hit);
  ASSERT_EQ(first_hit.kv_cache_tokens_num(), 768u);
  manager.deallocate_for_sequence(&first_hit);

  for (const int32_t token : {11, 13, 17, 19}) {
    SCOPED_TRACE(token);
    publish_v41_prompt(manager, std::vector<int32_t>(769, token));
    EXPECT_EQ(manager.num_used_blocks(), initial_usage);
  }
  Sequence evicted = MakeTestSequence(/*index=*/2, first_tokens);
  manager.allocate_shared_for_sequence(&evicted);
  EXPECT_EQ(evicted.kv_cache_tokens_num(), 0u);
  manager.deallocate_for_sequence(&evicted);
  publish_v41_prompt(manager, first_tokens);
  Sequence restored = MakeTestSequence(/*index=*/3, first_tokens);
  manager.allocate_shared_for_sequence(&restored);
  EXPECT_EQ(restored.kv_cache_tokens_num(), 768u);
  manager.deallocate_for_sequence(&restored);
  manager.reset_prefix_cache();
  EXPECT_EQ(manager.num_used_blocks(), initial_usage);
}

TEST_F(V41PrefixCacheTest, V41MMPrefixCacheHitsSameImageAndTextOnly) {
  for (const bool with_image : {false, true}) {
    SCOPED_TRACE(with_image);
    CompositeBlockManager::Options options = make_v41_prefix_options();
    CompositeBlockManager manager(build_composite_leaves(options), options);
    const std::vector<int32_t> tokens(769, /*value=*/7);
    const MMData mm_data =
        with_image ? make_image_mm_data(/*offset=*/0, /*length=*/512, 3)
                   : MMData();
    publish_v41_prompt(manager, tokens, mm_data);
    Sequence hot = MakeTestSequence(
        /*index=*/1, tokens, /*sample_slots=*/nullptr, &mm_data);
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    EXPECT_EQ(hot.kv_cache_tokens_num(), 768u);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV), 6u);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::SWA), 6u);
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, V41MMPrefixCacheUsesImageIdentityAtBlockBoundary) {
  struct Case {
    int32_t offset;
    int32_t length;
    size_t expected_hit;
  };
  for (const Case test : {Case{0, 512, 0},
                          Case{200, 400, 128},
                          Case{300, 400, 256},
                          Case{512, 128, 512}}) {
    SCOPED_TRACE(test.offset);
    CompositeBlockManager::Options options = make_v41_prefix_options();
    CompositeBlockManager manager(build_composite_leaves(options), options);
    const std::vector<int32_t> tokens(769, /*value=*/7);
    publish_v41_prompt(
        manager,
        tokens,
        make_image_mm_data(test.offset, test.length, /*key_byte=*/3));
    const MMData changed =
        make_image_mm_data(test.offset, test.length, /*key_byte=*/4);
    Sequence hot = MakeTestSequence(
        /*index=*/1, tokens, /*sample_slots=*/nullptr, &changed);
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    EXPECT_EQ(hot.kv_cache_tokens_num(), test.expected_hit);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV),
              test.expected_hit / 128);
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, V41MMPrefixCacheStillHashesTextSuffix) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  CompositeBlockManager manager(build_composite_leaves(options), options);
  const std::vector<int32_t> tokens(769, /*value=*/7);
  const MMData mm_data = make_image_mm_data(/*offset=*/0, /*length=*/512, 3);
  publish_v41_prompt(manager, tokens, mm_data);
  for (const size_t text_offset : {600u, 700u}) {
    SCOPED_TRACE(text_offset);
    std::vector<int32_t> divergent = tokens;
    divergent[text_offset] = 11;
    Sequence hot = MakeTestSequence(
        /*index=*/1, divergent, /*sample_slots=*/nullptr, &mm_data);
    const size_t forecast = manager.prefix_hit_tokens(hot);
    EXPECT_FALSE(hot.has_any_blocks());
    EXPECT_EQ(hot.kv_state().kv_cache_tokens_num(), 0u);
    manager.allocate_shared_for_sequence(&hot);
    EXPECT_EQ(forecast, hot.kv_state().kv_cache_tokens_num());
    const size_t expected_blocks = text_offset / 128;
    EXPECT_EQ(hot.kv_cache_tokens_num(), expected_blocks * 128);
    EXPECT_EQ(hot.kv_state().shared_blocks_num(BlockType::KV), expected_blocks);
    manager.deallocate_for_sequence(&hot);
  }
}

TEST_F(V41PrefixCacheTest, ShortPrefixRestoresAvailableSwaWindow) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  options.sliding_window_size(512).swa_blocks_per_seq(5);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  EXPECT_TRUE(manager.prefix_cache_enabled());
  EXPECT_TRUE(manager.has_prefix_leaf(BlockType::SWA));
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    EXPECT_TRUE(manager.leaf_entries().at(type).supports_prefix_cache);
  }
  const std::vector<int32_t> tokens(257, 7);
  publish_v41_prompt(manager, tokens);
  Sequence hot = MakeTestSequence(1, tokens);
  EXPECT_EQ(manager.prefix_hit_tokens(hot), 256u);
  manager.allocate_shared_for_sequence(&hot);
  EXPECT_EQ(hot.kv_cache_tokens_num(), 256u);
  manager.deallocate_for_sequence(&hot);
}

namespace {

using V41SpecPrefixCacheTest = V41PrefixCacheTest;

}  // namespace

TEST_F(V41SpecPrefixCacheTest, SpecKeepsAllPrefixLeavesEnabled) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  options.num_speculative_tokens(5);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  EXPECT_TRUE(manager.prefix_cache_enabled());
  EXPECT_TRUE(manager.has_prefix_leaf(BlockType::SWA));
  for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
    EXPECT_TRUE(
        block_test::leaf_of(manager, type)->options().enable_prefix_cache());
  }
}

TEST_F(V41SpecPrefixCacheTest, SpecSupportsHostOffloadAndStore) {
  for (const bool use_store : {false, true}) {
    CompositeBlockManager::Options options = make_v41_prefix_options();
    options.num_speculative_tokens(5)
        .enable_host_offload(true)
        .enable_kvcache_store(use_store);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    EXPECT_TRUE(manager.prefix_cache_enabled());
    EXPECT_TRUE(manager.has_prefix_leaf(BlockType::SWA));
    for (const BlockType type : {BlockType::SWA, BlockType::KV}) {
      EXPECT_TRUE(
          block_test::leaf_of(manager, type)->options().enable_prefix_cache());
    }
  }
}

TEST_F(V41SpecPrefixCacheTest, EnableSwitchDisablesSpecPrefix) {
  CompositeBlockManager::Options options = make_v41_prefix_options();
  options.num_speculative_tokens(5).enable_prefix_cache(false);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  EXPECT_FALSE(manager.prefix_cache_enabled());
}

TEST_F(V41SpecPrefixCacheTest, VerifyAllocationPublishesOnlyAcceptedUnits) {
  for (const size_t accepted : {1u, 2u, 5u}) {
    SCOPED_TRACE(accepted);
    CompositeBlockManager::Options options = make_v41_prefix_options();
    options.num_speculative_tokens(5);
    CompositeBlockManager manager(build_composite_leaves(options), options);
    const size_t initial_usage = manager.num_used_blocks();
    std::vector<int32_t> prompt(1021, 7);
    publish_v41_prompt(manager, prompt);
    Sequence sequence = MakeTestSequence(1, prompt);
    manager.allocate_shared_for_sequence(&sequence);
    ASSERT_EQ(sequence.kv_cache_tokens_num(), 896u);
    ASSERT_TRUE(manager.allocate_sequence(&sequence, prompt.size()));
    sequence.kv_state().set_kv_cache_tokens_num(prompt.size());
    sequence.append_token(11);  // Anchor at 1021 is not yet computed.
    std::vector<int32_t> shared_ids;
    for (const BlockType type : {BlockType::KV}) {
      shared_ids.push_back(sequence.kv_state().blocks(type).front().id());
    }
    // V4's admission already reserves anchor + drafts. Merely allocating
    // across 1024 must not publish the rejected/uncomputed final C2 unit.
    ASSERT_TRUE(manager.allocate_sequence(&sequence, 1027));
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 7u);
    for (size_t index = 0; index < accepted; ++index) {
      sequence.append_token(static_cast<int64_t>(20 + index));
    }
    // append_token advances the committed cursor, as the shared V4
    // acceptance path does; none of the rejected proposal IDs enter tokens().
    manager.cache_for_sequence(&sequence);
    const size_t safe_tokens = (sequence.kv_cache_tokens_num() / 128) * 128;
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV),
              safe_tokens / 128);
    size_t leaf_index = 0;
    for (const BlockType type : {BlockType::KV}) {
      EXPECT_EQ(sequence.kv_state().blocks(type).front().id(),
                shared_ids[leaf_index++]);
    }
    const Slice<int32_t> confirmed = sequence.tokens();
    std::vector<int32_t> continuation(confirmed.begin(), confirmed.end());
    continuation.push_back(63);
    manager.deallocate_for_sequence(&sequence);
    Sequence repeat = MakeTestSequence(2, continuation);
    manager.allocate_shared_for_sequence(&repeat);
    EXPECT_EQ(repeat.kv_cache_tokens_num(), safe_tokens);
    manager.deallocate_for_sequence(&repeat);
    manager.reset_prefix_cache();
    EXPECT_EQ(manager.num_used_blocks(), initial_usage);
  }
}

TEST_F(V41SpecPrefixCacheTest,
       CancelledVerifyDoesNotPublishUnacceptedBoundary) {
  BlockManagerPool::Options options = make_v41_prefix_pool_options();
  options.num_speculative_tokens(5);
  options.block_pools()[BlockType::EMBEDDING] = 8;
  for (const bool discard : {false, true}) {
    SCOPED_TRACE(discard);
    block_test::TestBlockManagerPool pool(options);
    Sequence source = MakeTestSequence(0, std::vector<int32_t>(1021, 7));
    ASSERT_TRUE(pool.allocate(&source, 1021));
    source.kv_state().set_kv_cache_tokens_num(1021);
    pool.deallocate(&source);
    Sequence cancelled = MakeTestSequence(1, std::vector<int32_t>(1021, 7));
    ASSERT_TRUE(pool.allocate(&cancelled, 1021));
    ASSERT_EQ(cancelled.kv_cache_tokens_num(), 896u);
    cancelled.kv_state().set_kv_cache_tokens_num(1021);
    cancelled.append_token(11);
    ASSERT_TRUE(pool.allocate(&cancelled, 1027));
    cancelled.set_cancel();
    if (discard) {
      // Drop the aliases without the pool's prefix-cache flush.
      cancelled.reset();
    } else {
      pool.deallocate(&cancelled);
    }
    EXPECT_FALSE(cancelled.has_any_blocks());
    Sequence repeat = MakeTestSequence(2, std::vector<int32_t>(1027, 7));
    ASSERT_TRUE(pool.allocate(&repeat, 1027));
    EXPECT_EQ(repeat.kv_cache_tokens_num(), 896u);
    repeat.reset();
  }
}

TEST_F(V41SpecPrefixCacheTest, SharedSpecRequestsKeepIndependentEmbeddingRows) {
  BlockManagerPool::Options options = make_v41_prefix_pool_options();
  options.num_speculative_tokens(5);
  options.block_pools()[BlockType::EMBEDDING] = 8;
  block_test::TestBlockManagerPool pool(options);
  const std::vector<int32_t> tokens(769, 7);
  Sequence source = MakeTestSequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&source, 769));
  source.kv_state().set_kv_cache_tokens_num(769);
  pool.deallocate(&source);
  Sequence first = MakeTestSequence(1, tokens);
  Sequence second = MakeTestSequence(2, tokens);
  ASSERT_TRUE(pool.allocate(&first, 769));
  ASSERT_TRUE(pool.allocate(&second, 769));
  ASSERT_EQ(first.kv_cache_tokens_num(), 768u);
  ASSERT_EQ(second.kv_cache_tokens_num(), 768u);
  EXPECT_NE(first.kv_state().blocks(BlockType::EMBEDDING)[0].id(),
            second.kv_state().blocks(BlockType::EMBEDDING)[0].id());
  for (const BlockType type : {BlockType::KV}) {
    EXPECT_EQ(first.kv_state().blocks(type)[0].id(),
              second.kv_state().blocks(type)[0].id());
    EXPECT_NE(first.kv_state().blocks(type).back().id(),
              second.kv_state().blocks(type).back().id());
  }
  first.set_cancel();
  // Drop the aliases without the pool's prefix-cache flush.
  first.reset();
  EXPECT_FALSE(first.has_any_blocks());
  EXPECT_EQ(second.kv_cache_tokens_num(), 768u);
  ASSERT_TRUE(pool.allocate(&second, 775));
  second.reset();
  EXPECT_FALSE(second.has_any_blocks());
}

TEST(CompositeBlockManagerTest, V4DefaultPrefixCacheKeepsRolePolicy) {
  CompositeBlockManager::Options opts = MakeCompositeOptions(
      /*base_num_blocks=*/4096,
      /*block_size=*/kBaseBlockSize,
      /*window_size=*/4 * kBaseBlockSize,
      /*max_seqs_per_batch=*/4);
  ASSERT_TRUE(opts.enable_prefix_cache());
  for (const bool is_decode : {false, true}) {
    SCOPED_TRACE(is_decode);
    opts.instance_is_decode(is_decode);
    CompositeBlockManager manager(build_composite_leaves(opts), opts);
    const BlockManager* swa = block_test::leaf_of(manager, BlockType::SWA);
    ASSERT_NE(swa, nullptr);
    EXPECT_EQ(swa->options().enable_prefix_cache(), !is_decode);
    for (const BlockType type : {BlockType::KV}) {
      const BlockManager* leaf = block_test::leaf_of(manager, type);
      ASSERT_NE(leaf, nullptr);
      EXPECT_TRUE(leaf->options().enable_prefix_cache());
    }
  }
}

}  // namespace xllm
