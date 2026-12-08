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
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "block_manager_impl.h"
#include "composite_block_manager.h"
#include "concurrent_block_manager_impl.h"
#include "framework/prefix_cache/prefix_cache.h"

namespace xllm {
namespace {

void release_prefix_cache(ConcurrentBlockManagerImpl* manager) {
  CHECK(manager != nullptr);
  std::vector<Block> blocks = manager->allocate(manager->num_total_blocks());
  EXPECT_EQ(blocks.size(), manager->num_total_blocks());
  blocks.clear();
}

}  // namespace

TEST(ConcurrentBlockManagerTest,
     SharedPrefixStaysUsedUntilLastSequenceRelease) {
  BlockManager::Options options;
  options.num_blocks(3).kv_block_size(2).enable_prefix_cache(true);
  ConcurrentBlockManagerImpl manager(
      std::make_unique<BlockManagerImpl>(options));
  const std::vector<int32_t> token_ids = {11, 12};
  std::vector<Block> first = manager.allocate(/*num_blocks=*/1);
  ASSERT_EQ(first.size(), 1u);
  manager.cache(token_ids, first);
  std::vector<Block> second = manager.allocate_shared(token_ids);
  ASSERT_EQ(second.size(), 1u);
  EXPECT_EQ(first.front().id(), second.front().id());
  ASSERT_EQ(second.front().ref_count(), 3u);
  EXPECT_EQ(manager.num_total_blocks() - manager.num_free_blocks(), 1u);
  EXPECT_EQ(manager.num_used_blocks(), 1u);

  first.clear();
  EXPECT_TRUE(first.empty());
  EXPECT_EQ(second.front().ref_count(), 2u);
  EXPECT_EQ(manager.num_used_blocks(), 1u);
  EXPECT_DOUBLE_EQ(manager.kv_cache_utilization(), 0.5);
  EXPECT_TRUE(manager.allocate(manager.num_total_blocks()).empty());

  second.clear();
  EXPECT_TRUE(second.empty());
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  EXPECT_EQ(manager.num_total_blocks() - manager.num_free_blocks(), 1u);
  release_prefix_cache(&manager);
  EXPECT_EQ(manager.num_free_blocks(), manager.num_total_blocks());
}

TEST(ConcurrentBlockManagerTest, ContinuesPrefixCacheFromExistingBlocks) {
  const uint32_t block_size = 2;
  BlockManager::Options options;
  options.num_blocks(5).kv_block_size(block_size).enable_prefix_cache(true);
  ConcurrentBlockManagerImpl manager(
      std::make_unique<BlockManagerImpl>(options));

  std::vector<int32_t> token_ids = {11, 12, 13, 14};
  std::vector<Block> seed_blocks = manager.allocate(/*num_blocks=*/2);
  ASSERT_EQ(seed_blocks.size(), 2);
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(), token_ids, block_size, hashes);
  seed_blocks.front().set_hash_value(hashes.front().data);
  seed_blocks.back().set_hash_value(hashes.back().data);

  const int32_t first_block_id = seed_blocks[0].id();
  const int32_t second_block_id = seed_blocks[1].id();

  std::vector<Block> existed_blocks;
  existed_blocks.reserve(1);
  existed_blocks.emplace_back(std::move(seed_blocks[0]));

  std::vector<Block> tail_blocks;
  tail_blocks.reserve(1);
  tail_blocks.emplace_back(std::move(seed_blocks[1]));
  manager.cache(tail_blocks);
  tail_blocks.clear();
  seed_blocks.clear();

  ASSERT_EQ(manager.num_blocks_in_prefix_cache(), 1);

  std::vector<Block> matched_blocks =
      manager.allocate_shared(token_ids, existed_blocks);

  EXPECT_EQ(matched_blocks.size(), 2);
  if (matched_blocks.size() == 2) {
    EXPECT_EQ(matched_blocks[0].id(), first_block_id);
    EXPECT_EQ(matched_blocks[1].id(), second_block_id);
  }

  matched_blocks.clear();
  existed_blocks.clear();
  release_prefix_cache(&manager);

  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0);
  EXPECT_EQ(manager.num_free_blocks(), manager.num_total_blocks());
}

TEST(ConcurrentBlockManagerTest, ReadOnlyProbeDoesNotPinEvictableBlocks) {
  BlockManager::Options options;
  options.num_blocks(5).kv_block_size(2).enable_prefix_cache(true);
  ConcurrentBlockManagerImpl manager(
      std::make_unique<BlockManagerImpl>(options));
  const std::vector<int32_t> tokens{11, 12, 13, 14};
  auto blocks = manager.allocate(2);
  manager.cache(tokens, blocks);
  blocks.clear();
  std::vector<XXH3Key> hashes;
  extend_prefix_hashes(MMData(), tokens, /*block_size=*/2, hashes);
  const size_t evictable = manager.num_evictable_blocks();
  EXPECT_EQ(manager.probe_prefix_hits(hashes), (std::vector<uint8_t>{1, 1}));
  EXPECT_EQ(manager.num_evictable_blocks(), evictable);
  EXPECT_EQ(manager.num_used_blocks(), 0u);
  release_prefix_cache(&manager);
}

TEST(ConcurrentBlockManagerTest, AvailableCapacityDuringPrefixChurn) {
  constexpr int32_t kIterations = 1000;
  CompositeBlockManager::Options options;
  options.num_blocks(3)
      .kv_block_size(2)
      .enable_prefix_cache(true)
      .enable_disagg_pd(true);
  CompositeBlockManager manager(build_composite_leaves(options), options);
  BlockManager* leaf = manager.leaf_entries().at(BlockType::KV).leaf.get();
  const size_t total = manager.num_total_blocks();
  const std::vector<int32_t> token_ids{11, 12, 13, 14};
  std::atomic<bool> finished{false};

  // The same blocks repeatedly move between the free list and prefix cache.
  // Any valid snapshot counts each block at most once.
  std::thread writer([&] {
    for (int32_t iteration = 0; iteration < kIterations; ++iteration) {
      auto blocks = leaf->allocate(total);
      leaf->cache(token_ids, blocks);
    }
    finished.store(true, std::memory_order_release);
  });
  size_t max_available = 0;
  do {
    max_available = std::max(max_available, manager.num_available_blocks());
  } while (!finished.load(std::memory_order_acquire));
  writer.join();
  EXPECT_LE(max_available, total);
  EXPECT_EQ(manager.num_available_blocks(), total);
}

class LinearConcurrentAllocationTest
    : public ::testing::TestWithParam<int32_t> {};

TEST_P(LinearConcurrentAllocationTest, KeepsLiveSlotsUniqueUntilFinalRelease) {
  constexpr int32_t kNumSlots = 64;
  constexpr int32_t kNumThreads = 8;
  constexpr int32_t kNumIterations = 10000;
  CompositeBlockManager::Options options;
  options.num_blocks(128)
      .kv_block_size(128)
      .enable_prefix_cache(false)
      .instance_is_decode(true)
      .enable_disagg_pd(GetParam() == 0)
      .enable_kvcache_store(GetParam() == 1)
      .enable_host_offload(GetParam() == 2);
  options.kv_block_size(128);
  options.block_pools()[BlockType::KV] = 128;
  options.block_pools()[BlockType::LINEAR] = static_cast<uint32_t>(kNumSlots);
  auto leaves = build_composite_leaves(options);
  BlockManager* manager = leaves.at(BlockType::LINEAR).leaf.get();
  std::vector<std::atomic<int32_t>> live_ids(kNumSlots + 1);
  for (auto& live : live_ids) {
    live.store(0, std::memory_order_relaxed);
  }
  std::atomic<bool> start{false};
  std::vector<std::thread> workers;
  workers.reserve(kNumThreads);
  for (int32_t thread_index = 0; thread_index < kNumThreads; ++thread_index) {
    workers.emplace_back([&]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int32_t iteration = 0; iteration < kNumIterations; ++iteration) {
        std::vector<Block> blocks = manager->allocate(1);
        if (blocks.empty()) {
          continue;
        }
        const int32_t block_id = blocks.front().id();
        ASSERT_GT(block_id, 0);
        ASSERT_LE(block_id, kNumSlots);
        EXPECT_EQ(live_ids[block_id].fetch_add(1), 0);
        Block last_owner = blocks.front();
        blocks.clear();
        EXPECT_EQ(live_ids[block_id].fetch_sub(1), 1);
        last_owner = Block();
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (std::thread& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(manager->num_free_blocks(), manager->num_total_blocks());
  EXPECT_EQ(manager->num_used_blocks(), 0u);
}

INSTANTIATE_TEST_SUITE_P(ConcurrentModes,
                         LinearConcurrentAllocationTest,
                         ::testing::Values(0, 1, 2));

// Concurrent prefix hits and final alias releases must not leave cache-only
// blocks pinned. Full-pool allocation below forces eviction and detects leaks.
TEST(ConcurrentBlockManagerTest, PrefixCacheSharedBlockLifecycleLeak) {
  const uint32_t block_size = 2;
  BlockManager::Options options;
  options.num_blocks(64).kv_block_size(block_size).enable_prefix_cache(true);
  ConcurrentBlockManagerImpl manager(
      std::make_unique<BlockManagerImpl>(options));

  std::vector<int32_t> token_ids = {11, 12, 13, 14, 15, 16, 17, 18};
  std::vector<Block> seed = manager.allocate(/*num_blocks=*/4);
  ASSERT_EQ(seed.size(), 4u);
  manager.cache(token_ids, seed);
  seed.clear();
  ASSERT_EQ(manager.num_blocks_in_prefix_cache(), 4u);

  constexpr int32_t kNumThreads = 4;
  constexpr int32_t kNumIterations = 50000;
  std::atomic<bool> start{false};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(kNumThreads));
  for (int32_t i = 0; i < kNumThreads; ++i) {
    workers.emplace_back([&manager, &token_ids, &start]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int32_t iter = 0; iter < kNumIterations; ++iter) {
        std::vector<Block> seq_blocks = manager.allocate_shared(token_ids);
        if (seq_blocks.empty()) {
          continue;
        }
        seq_blocks.clear();
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (std::thread& worker : workers) {
    worker.join();
  }

  release_prefix_cache(&manager);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);
  EXPECT_EQ(manager.num_free_blocks(), manager.num_total_blocks())
      << "leaked blocks: " << manager.num_blocks_in_prefix_cache()
      << " still pinned in prefix cache; num_free=" << manager.num_free_blocks()
      << " num_used=" << manager.num_used_blocks()
      << " total=" << manager.num_total_blocks();
  EXPECT_EQ(manager.num_used_blocks(), 0u);
}

}  // namespace xllm
