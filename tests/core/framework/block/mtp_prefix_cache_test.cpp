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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/block/composite_block_manager.h"
#include "core/framework/block/hierarchy_block_manager_pool.h"
#include "core/framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"

namespace xllm {
namespace {

Sequence make_mtp_sequence(const std::vector<int32_t>& tokens,
                           bool overlap = false) {
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker;
  SequenceParams params;
  params.seq_capacity = tokens.size() + 128;
  params.enable_schedule_overlap = overlap;
  params.sampling_param = &sampling_param;
  params.stopping_checker = &stopping_checker;
  IncrementalDecoder decoder(/*prompt=*/"",
                             tokens.size(),
                             /*echo=*/false,
                             /*skip_special_tokens=*/true);
  return Sequence(/*index=*/0,
                  tokens,
                  /*input_embedding=*/torch::Tensor(),
                  /*mm_data=*/MMData(),
                  decoder,
                  params);
}

CompositeBlockManager::Options mtp_options() {
  CompositeBlockManager::Options options;
  options.num_blocks(/*value=*/32)
      .kv_block_size(/*value=*/16)
      .enable_prefix_cache(/*value=*/true)
      .num_lookahead_tokens(/*value=*/1);
  return options;
}

// Replace worker RPCs only; the Sequence, block pools, cache identities, and
// restore/offload decisions under test are real framework objects.
class CacheTransferEngine final : public Engine {
 public:
  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    ADD_FAILURE() << "Cache tests must not execute a model";
    return {};
  }
  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    ADD_FAILURE() << "Cache tests must not execute a model";
  }
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      uint32_t /*dp_rank*/,
      const std::vector<BlockTransferInfo>& blocks) override {
    probed_.insert(probed_.end(), blocks.begin(), blocks.end());
    return folly::makeSemiFuture(std::vector<uint8_t>(blocks.size(), 1));
  }

  void prefetch_from_storage(
      uint32_t /*dp_rank*/,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override {
    request_ = std::move(request);
    queries_.insert(
        queries_.end(), request_->blocks.begin(), request_->blocks.end());
    result_ = std::make_shared<PrefetchResult>(
        /*worker_count=*/1,
        *request_,
        /*batch_size=*/2,
        /*timeout_ms=*/-1,
        std::move(stop_requested),
        std::move(done));
  }
  void transfer_kv_blocks(uint32_t /*dp_rank*/,
                          uint64_t /*batch_id*/,
                          const RoutedTransferBatch& batch) override {
    loads_ = batch.flatten();
  }
  HostTransferDispatch transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const RoutedTransferBatch& batch) override {
    offloads_ = batch.flatten();
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.reserve(1);
    results.emplace_back(
        folly::makeSemiFuture(static_cast<uint32_t>(offloads_.size())));
    return {1, std::move(results)};
  }
  void finish_prefetch() {
    ASSERT_NE(result_, nullptr);
    while (result_ != nullptr) {
      auto req = request_;
      auto res = std::move(result_);
      for (size_t batch_index = 0; batch_index < req->batch_count(2);
           ++batch_index) {
        const auto control = res->record_batch_result(
            /*worker_index=*/0,
            static_cast<uint8_t>(req->batch_block_count(batch_index, 2)));
        ASSERT_TRUE(control.has_value());
        if (*control == PrefetchControl::STOP) {
          break;
        }
      }
      res->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);
    }
  }
  const std::vector<BlockTransferInfo>& queries() const { return queries_; }
  const std::vector<BlockTransferInfo>& probed() const { return probed_; }
  const std::vector<BlockTransferInfo>& loads() const { return loads_; }
  const std::vector<BlockTransferInfo>& offloads() const { return offloads_; }

 private:
  std::vector<BlockTransferInfo> probed_;
  std::vector<BlockTransferInfo> queries_;
  std::vector<BlockTransferInfo> loads_;
  std::vector<BlockTransferInfo> offloads_;
  std::shared_ptr<PrefetchResult> result_;
  std::shared_ptr<const StoragePrefetchRequest> request_;
};

BlockManagerPool::Options hierarchy_mtp_options() {
  BlockManagerPool::Options options;
  options.num_blocks(32)
      .host_num_blocks(64)
      .kv_block_size(16)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(true)
      .num_lookahead_tokens(/*value=*/1);
  return options;
}

BlockManagerPool::Options typed_hierarchy_options() {
  BlockManagerPool::Options options = hierarchy_mtp_options();
  options.num_blocks(256)
      .kv_block_size(kDsv4FixedBlockSize)
      .host_num_blocks_by_type({{BlockType::SWA, 512}, {BlockType::KV, 512}});
  options.kv_block_size(kDsv4FixedBlockSize);
  options.block_pools()[BlockType::KV] = 256;
  options.swa_block_size(16).sliding_window_size(16).swa_blocks_per_seq(2);
  options.block_pools()[BlockType::SWA] = 256;
  return options;
}

std::shared_ptr<Request> make_mtp_request(const std::vector<int32_t>& tokens) {
  RequestSamplingParam sampling;
  SchedulerParam scheduler;
  StoppingChecker stopping;
  stopping.set_max_generated_tokens(16);
  stopping.set_max_context_len(tokens.size() + 16);
  stopping.set_ignore_eos(true);
  RequestState state("mtp-cache-test",
                     tokens,
                     sampling,
                     scheduler,
                     stopping,
                     tokens.size() + 16,
                     /*n=*/1,
                     /*best_of=*/1,
                     /*logprobs=*/false,
                     /*stream=*/false,
                     /*echo=*/false,
                     /*skip_special_tokens=*/true,
                     /*enable_schedule_overlap=*/false,
                     /*output_func=*/nullptr,
                     /*outputs_func=*/nullptr);
  return std::make_shared<Request>(
      "request", "x-request", "time", std::move(state), "mtp-cache-test");
}

}  // namespace

TEST(BlockManagerPoolTest, RejectsPrefillWithoutStateAndAllowsRetry) {
  BlockManagerPool::Options options;
  options.num_blocks(16).kv_block_size(16).enable_prefix_cache(false);
  options.kv_block_size(16);
  options.block_pools()[BlockType::KV] = 16;
  options.block_pools()[BlockType::LINEAR] = 2;
  BlockManagerPool pool(options);
  Sequence first = make_mtp_sequence(std::vector<int32_t>(16, 7));
  Sequence second = make_mtp_sequence(std::vector<int32_t>(16, 8));

  ASSERT_TRUE(pool.allocate(&first));
  ASSERT_EQ(first.kv_state().num_blocks(BlockType::LINEAR), 1u);
  const std::vector<size_t> free_blocks = pool.num_free_blocks();

  ASSERT_FALSE(pool.allocate(&second));
  EXPECT_FALSE(second.has_any_blocks());
  EXPECT_EQ(pool.num_free_blocks(), free_blocks);
  EXPECT_EQ(first.kv_state().num_blocks(BlockType::LINEAR), 1u);

  first.reset();
  ASSERT_TRUE(pool.allocate(&second));
  ASSERT_EQ(second.kv_state().num_blocks(BlockType::LINEAR), 1u);
  EXPECT_TRUE(second.kv_state().blocks(BlockType::LINEAR).front().is_valid());
  second.reset();
}

TEST(SequenceMtpPrefixCacheTest, BoundaryRewriteInvalidatesEveryStride) {
  std::vector<int32_t> tokens(65, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  constexpr size_t kLookahead = 1;
  const XXH3Key first_hash =
      sequence.block_hashes(/*block_size=*/16, kLookahead).front();
  sequence.block_hashes(/*block_size=*/32, kLookahead);
  sequence.update_token(/*index=*/32, Token(8));

  tokens[32] = 8;
  Sequence fresh = make_mtp_sequence(tokens);
  for (uint32_t stride : {16u, 32u}) {
    EXPECT_TRUE(sequence.block_hashes(stride, kLookahead) ==
                fresh.block_hashes(stride, kLookahead));
  }
  EXPECT_EQ(sequence.block_hashes(/*block_size=*/16, kLookahead).front(),
            first_hash);
}

TEST(SequenceMtpPrefixCacheTest, OverlapPlaceholdersNeverEnterHashChain) {
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7),
                                        /*overlap=*/true);
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(-1));
  EXPECT_TRUE(sequence
                  .block_hashes(/*block_size=*/16,
                                /*num_lookahead_tokens=*/1)
                  .empty());
  sequence.update_last_step_token(Token(8), /*token_offset=*/0);
  EXPECT_EQ(sequence
                .block_hashes(/*block_size=*/16,
                              /*num_lookahead_tokens=*/1)
                .size(),
            1u);
}

TEST(CompositeMtpPrefixCacheTest, PublishesCompletedKvWithConfirmedLookahead) {
  CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(33, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(15);
  manager.cache_full_blocks_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);

  sequence.kv_state().set_kv_cache_tokens_num(16);
  manager.cache_full_blocks_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  Sequence repeated = make_mtp_sequence(tokens);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 16u);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, InBatchBudgetDoesNotPublishUnwrittenKv) {
  CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(33, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  manager.cache_for_sequence(&sequence, tokens.size());
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);
  sequence.kv_state().set_kv_cache_tokens_num(16);
  manager.cache_for_sequence(&sequence, tokens.size());
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, RealAppendPublishesEverySafeBlock) {
  for (size_t boundary : {16u, 32u}) {
    for (int32_t path : {0, 1, 2}) {
      SCOPED_TRACE(boundary);
      SCOPED_TRACE(path);
      CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                    mtp_options());
      std::vector<int32_t> tokens(boundary, 7);
      Sequence sequence = make_mtp_sequence(tokens);
      ASSERT_TRUE(manager.allocate_sequence(&sequence, boundary));
      sequence.kv_state().set_kv_cache_tokens_num(boundary);
      sequence.append_token(Token(8));
      ASSERT_EQ(sequence.kv_cache_tokens_num(), boundary);
      ASSERT_EQ(sequence.hash_tokens().size(), boundary + 1);
      auto publish = [&]() {
        switch (path) {
          case 0:
            manager.cache_full_blocks_for_sequence(&sequence);
            break;
          case 1:
            manager.cache_for_sequence(&sequence);
            break;
          case 2:
            manager.cache_for_sequence(&sequence, boundary);
            break;
        }
      };
      publish();
      EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV),
                boundary / 16);
      publish();
      EXPECT_EQ(manager.num_blocks_in_prefix_cache(), boundary / 16);

      tokens.reserve(boundary + 1);
      tokens.emplace_back(8);
      Sequence repeated = make_mtp_sequence(tokens);
      manager.allocate_shared_for_sequence(&repeated);
      EXPECT_EQ(repeated.kv_cache_tokens_num(), boundary);
      manager.deallocate_for_sequence(&repeated);
      tokens.back() = 9;
      Sequence forked = make_mtp_sequence(tokens);
      manager.allocate_shared_for_sequence(&forked);
      EXPECT_EQ(forked.kv_cache_tokens_num(), boundary - 16);
      manager.deallocate_for_sequence(&forked);
      manager.deallocate_for_sequence(&sequence);
    }
  }
}

TEST(CompositeMtpPrefixCacheTest, InBatchBoundsKvBudgetAndCapacitySeparately) {
  for (int32_t constraint : {0, 1, 2}) {
    SCOPED_TRACE(constraint);
    CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                  mtp_options());
    Sequence sequence = make_mtp_sequence(std::vector<int32_t>(33, 7));
    const size_t capacity = constraint == 2 ? 16 : 32;
    ASSERT_TRUE(manager.allocate_sequence(&sequence, capacity));
    sequence.kv_state().set_kv_cache_tokens_num(constraint == 0 ? 15 : 32);
    manager.cache_for_sequence(&sequence,
                               /*num_tokens=*/constraint == 1 ? 15 : 32);
    EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV),
              constraint == 2 ? 1u : 0u);
    manager.deallocate_for_sequence(&sequence);
  }
}

TEST(CompositeMtpPrefixCacheTest, PublicationPathsShareAnIdempotentCursor) {
  CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(49, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(33);

  // A mid-step publication respects its limit even with more completed KV.
  manager.cache_for_sequence(&sequence, /*num_tokens=*/17);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.cache_full_blocks_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 2u);

  // Neither a repeated publication nor the final flush publishes the tail.
  manager.cache_for_sequence(&sequence, tokens.size());
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 2u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 2u);

  Sequence repeated = make_mtp_sequence(tokens);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), 32u);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, FinalFlushKeepsPublishCursorAtSafeBoundary) {
  CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                mtp_options());
  const std::vector<int32_t> tokens(32, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(32);
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

TEST(CompositeMtpPrefixCacheTest, NeverPublishesOverlapPlaceholderIdentity) {
  CompositeBlockManager manager(build_composite_leaves(mtp_options()),
                                mtp_options());
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7),
                                        /*overlap=*/true);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/18));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(-1));
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 0u);

  sequence.update_last_step_token(Token(8), /*token_offset=*/0);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 16u);
  ASSERT_EQ(sequence.hash_tokens().size(), 17u);
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  manager.deallocate_for_sequence(&sequence);
}

// DFlash overlap uses the TEXT hasher. A placeholder sitting in tokens_ must
// not enter a published block. After the real id is committed, a fresh
// sequence of the same ids matches past the prompt boundary.
TEST(CompositeMtpPrefixCacheTest, TextOverlapHashStopsBeforePlaceholder) {
  CompositeBlockManager::Options options;
  options.num_blocks(/*value=*/32)
      .kv_block_size(/*value=*/4)
      .enable_prefix_cache(/*value=*/true);
  CompositeBlockManager manager(build_composite_leaves(options), options);

  const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
  Sequence sequence = make_mtp_sequence(prompt, /*overlap=*/true);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, /*num_tokens=*/8));
  sequence.kv_state().set_kv_cache_tokens_num(prompt.size());
  sequence.append_token(Token(-1));
  EXPECT_EQ(sequence.hash_tokens().size(), prompt.size());
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(manager.num_blocks_in_prefix_cache(), 1u);

  // Each incr is the forward that writes the token still held as a placeholder.
  // The following update commits the real id. A trailing placeholder stays out
  // of the hash.
  sequence.kv_state().incr_kv_cache_tokens_num(1);
  sequence.update_last_step_token(Token(9), /*token_offset=*/0);
  sequence.append_token(Token(-1));
  sequence.kv_state().incr_kv_cache_tokens_num(1);
  sequence.update_last_step_token(Token(10), /*token_offset=*/0);
  sequence.append_token(Token(-1));
  sequence.kv_state().incr_kv_cache_tokens_num(1);
  sequence.update_last_step_token(Token(11), /*token_offset=*/0);
  sequence.append_token(Token(-1));
  ASSERT_EQ(sequence.hash_tokens().size(), 8u);
  ASSERT_EQ(sequence.num_tokens(), 9u);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 8u);
  manager.cache_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 2u)
      << "hash=" << sequence.hash_tokens().size()
      << " kv=" << sequence.kv_cache_tokens_num() << " cached_blocks="
      << sequence.kv_state().num_cached_blocks(BlockType::KV)
      << " prefix=" << manager.num_blocks_in_prefix_cache();

  // One token past the published prefix. An exact-length replay drops the
  // last block so the model still has a token to compute; a later prefill is
  // longer than the cached span.
  std::vector<int32_t> replay = prompt;
  replay.insert(replay.end(), {9, 10, 11, 12});
  Sequence later = make_mtp_sequence(replay, /*overlap=*/false);
  manager.allocate_shared_for_sequence(&later);
  EXPECT_GT(later.kv_cache_tokens_num(), prompt.size());
  EXPECT_EQ(later.kv_cache_tokens_num(), 8u);
  manager.deallocate_for_sequence(&later);
  manager.deallocate_for_sequence(&sequence);
}

TEST(HierarchyMtpPrefixCacheTest, RestoresEveryBlockProvenByStoreHash) {
  CacheTransferEngine engine;
  HierarchyBlockManagerPool pool(hierarchy_mtp_options(), &engine);
  const std::vector<int32_t> tokens(33, 7);
  auto request = make_mtp_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool request_done = false;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, request);
    request_done = true;
  });
  ASSERT_EQ(engine.queries().size(), 2u);
  EXPECT_FALSE(request_done);
  engine.finish_prefetch();
  ASSERT_TRUE(request_done);
  pool.allocate_shared(sequence);
  ASSERT_EQ(sequence->kv_cache_tokens_num(), 32u);
  ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
  std::vector<Batch> batches(1);
  pool.transfer_blocks(batches);
  EXPECT_EQ(engine.loads().size(), 2u);
  EXPECT_EQ(sequence->kv_state().num_cached_blocks(BlockType::KV), 2u);
  pool.deallocate(sequence);
  pool.transfer_blocks();
}

TEST(HierarchyMtpPrefixCacheTest, StoreDoesNotQueryWithoutNextToken) {
  CacheTransferEngine engine;
  HierarchyBlockManagerPool pool(hierarchy_mtp_options(), &engine);
  auto request = make_mtp_request(std::vector<int32_t>(16, 7));
  bool request_done = false;
  pool.prefetch_from_storage(request, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, request);
    request_done = true;
  });
  EXPECT_TRUE(engine.queries().empty());
  EXPECT_TRUE(request_done);
  pool.deallocate(request->sequences().front().get());
}

TEST(TypedMtpPrefixCacheTest, CompressedCheckpointRequiresNextToken) {
  const size_t unit_tokens = kDsv4FixedBlockSize;
  CompositeBlockManager::Options options = mtp_options();
  options.num_blocks(256)
      .kv_block_size(kDsv4FixedBlockSize)
      .num_speculative_tokens(1);
  options.kv_block_size(kDsv4FixedBlockSize);
  options.block_pools()[BlockType::KV] = 256;
  options.swa_block_size(kDsv4FixedBlockSize)
      .sliding_window_size(static_cast<uint32_t>(kDsv4FixedBlockSize))
      .swa_blocks_per_seq(1);
  options.block_pools()[BlockType::SWA] = 256;
  CompositeBlockManager manager(build_composite_leaves(options), options);
  // One completed unit is not hashable until the MTP lookahead token arrives.
  const std::vector<int32_t> tokens(unit_tokens, 7);
  Sequence sequence = make_mtp_sequence(tokens);
  ASSERT_TRUE(manager.allocate_sequence(&sequence, tokens.size()));
  sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
  manager.cache_full_blocks_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 0u);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), unit_tokens);
  ASSERT_EQ(sequence.hash_tokens().size(), unit_tokens + 1);
  manager.cache_full_blocks_for_sequence(&sequence);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  EXPECT_EQ(sequence.kv_state().num_cached_blocks(BlockType::SWA), 1u);
  std::vector<int32_t> confirmed = tokens;
  confirmed.reserve(tokens.size() + 1);
  confirmed.emplace_back(8);
  Sequence repeated = make_mtp_sequence(confirmed);
  manager.allocate_shared_for_sequence(&repeated);
  EXPECT_EQ(repeated.kv_cache_tokens_num(), unit_tokens);
  manager.deallocate_for_sequence(&repeated);
  manager.deallocate_for_sequence(&sequence);
}

TEST(TypedMtpPrefixCacheTest, DecodeOffloadWaitsForCompletedLookahead) {
  CacheTransferEngine engine;
  BlockManagerPool::Options options = typed_hierarchy_options();
  options.instance_is_decode(/*value=*/true);
  HierarchyBlockManagerPool pool(options, &engine);
  const size_t unit_tokens = static_cast<size_t>(kDsv4FixedBlockSize);
  EXPECT_EQ(pool.block_size(), unit_tokens);
  EXPECT_EQ(pool.num_blocks(), 256u);
  EXPECT_EQ(pool.num_free_blocks().front(), 255u);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(unit_tokens, 7));
  sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
  ASSERT_TRUE(pool.allocate(&sequence, unit_tokens));
  sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  EXPECT_TRUE(engine.offloads().empty());
}

TEST(TypedMtpPrefixCacheTest, DecodeOffloadUsesConfirmedMtpIdentity) {
  CacheTransferEngine engine;
  BlockManagerPool::Options options = typed_hierarchy_options();
  options.instance_is_decode(/*value=*/true);
  HierarchyBlockManagerPool pool(options, &engine);
  const size_t unit_tokens = static_cast<size_t>(kDsv4FixedBlockSize);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(unit_tokens, 7));
  sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
  ASSERT_TRUE(pool.allocate(&sequence, unit_tokens));
  sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), unit_tokens);
  ASSERT_EQ(sequence.hash_tokens().size(), unit_tokens + 1);
  ASSERT_EQ(sequence
                .block_hashes(static_cast<uint32_t>(unit_tokens),
                              /*num_lookahead_tokens=*/1)
                .size(),
            1u);
  const XXH3Key expected_hash = sequence.block_hashes(
      static_cast<uint32_t>(unit_tokens), /*num_lookahead_tokens=*/1)[0];
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads().size(), 3u);
  const auto history = std::find_if(engine.offloads().begin(),
                                    engine.offloads().end(),
                                    [](const BlockTransferInfo& info) {
                                      return info.block_type == BlockType::KV;
                                    });
  ASSERT_NE(history, engine.offloads().end());
  EXPECT_EQ(std::count_if(engine.offloads().begin(),
                          engine.offloads().end(),
                          [](const BlockTransferInfo& info) {
                            return info.block_type == BlockType::SWA;
                          }),
            2);
  EXPECT_EQ(XXH3Key(history->hash_key), expected_hash);
}

TEST(TypedPrefixCacheTest, DecodeOffloadUsesContentIdentityWithoutDeviceStamp) {
  CacheTransferEngine engine;
  BlockManagerPool::Options options = typed_hierarchy_options();
  options.instance_is_decode(/*value=*/true).num_lookahead_tokens(/*value=*/0);
  HierarchyBlockManagerPool pool(options, &engine);
  const size_t unit_tokens = static_cast<size_t>(kDsv4FixedBlockSize);
  const PrefixHash unstamped_hash{};
  XXH3Key previous_hash(unstamped_hash.data());
  for (int32_t token : {7, 8}) {
    Sequence sequence =
        make_mtp_sequence(std::vector<int32_t>(unit_tokens, token));
    // Decode receives the completed prefix from prefill rather than probing
    // the grouped device prefix cache locally.
    sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
    ASSERT_TRUE(pool.allocate(&sequence, unit_tokens));
    sequence.kv_state().set_kv_cache_tokens_num(unit_tokens);
    // An offload-only device block has no content stamp. Give it a known
    // unrelated value so copying it fails deterministically.
    sequence.kv_state()
        .mutable_blocks(BlockType::SWA)
        ->back()
        .set_hash_value(unstamped_hash.data());
    const XXH3Key expected_hash =
        sequence.block_hashes(static_cast<uint32_t>(unit_tokens))[0];
    EXPECT_NE(expected_hash, previous_hash);
    pool.deallocate(&sequence);
    pool.transfer_blocks();
    ASSERT_EQ(engine.offloads().size(), 3u);
    const auto history = std::find_if(engine.offloads().begin(),
                                      engine.offloads().end(),
                                      [](const BlockTransferInfo& info) {
                                        return info.block_type == BlockType::KV;
                                      });
    ASSERT_NE(history, engine.offloads().end());
    EXPECT_EQ(std::count_if(engine.offloads().begin(),
                            engine.offloads().end(),
                            [](const BlockTransferInfo& info) {
                              return info.block_type == BlockType::SWA;
                            }),
              2);
    EXPECT_EQ(XXH3Key(history->hash_key), expected_hash);
    previous_hash = expected_hash;
  }
}

TEST(HierarchyMtpPrefixCacheTest,
     OffloadPreservesDeviceStampAndCompletedBoundary) {
  CacheTransferEngine engine;
  HierarchyBlockManagerPool pool(hierarchy_mtp_options(), &engine);
  Sequence sequence = make_mtp_sequence(std::vector<int32_t>(16, 7));
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/16));
  sequence.kv_state().set_kv_cache_tokens_num(16);
  sequence.append_token(Token(8));
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 16u);
  ASSERT_EQ(sequence.hash_tokens().size(), 17u);
  pool.cache(&sequence);
  ASSERT_EQ(sequence.kv_state().num_cached_blocks(BlockType::KV), 1u);
  const XXH3Key device_hash(
      sequence.kv_state().blocks(BlockType::KV)[0].get_immutable_hash_value());
  EXPECT_EQ(
      device_hash,
      sequence.block_hashes(/*block_size=*/16, /*num_lookahead_tokens=*/1)[0]);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads().size(), 1u);
  EXPECT_EQ(engine.offloads()[0].block_type, BlockType::KV);
  EXPECT_EQ(XXH3Key(engine.offloads()[0].hash_key), device_hash);
}

TEST(HierarchyMtpPrefixCacheTest, HostMatchRejectsDifferentNextToken) {
  CacheTransferEngine engine;
  HierarchyBlockManagerPool pool(hierarchy_mtp_options(), &engine);
  const std::vector<int32_t> tokens(33, 7);
  auto source = make_mtp_request(tokens);
  bool source_done = false;
  pool.prefetch_from_storage(source, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, source);
    source_done = true;
  });
  engine.finish_prefetch();
  ASSERT_TRUE(source_done);
  pool.deallocate(source->sequences().front().get());

  std::vector<int32_t> forked = tokens;
  forked[16] = 8;
  auto first_fork = make_mtp_request(forked);
  Sequence* first = first_fork->sequences().front().get();
  pool.allocate_shared(first);
  EXPECT_EQ(first->kv_cache_tokens_num(), 0u);
  pool.deallocate(first);

  forked = tokens;
  forked[32] = 8;
  auto second_fork = make_mtp_request(forked);
  Sequence* second = second_fork->sequences().front().get();
  pool.allocate_shared(second);
  EXPECT_EQ(second->kv_cache_tokens_num(), 16u);
  pool.deallocate(second);
}

TEST(TypedMtpPrefixCacheTest, StoreQueriesOnlyCompleteDependencyUnits) {
  const size_t unit_tokens = kDsv4FixedBlockSize;
  const BlockManagerPool::Options options = typed_hierarchy_options();
  CacheTransferEngine engine;
  HierarchyBlockManagerPool pool(options, &engine);
  auto exact = make_mtp_request(std::vector<int32_t>(unit_tokens, 7));
  bool exact_done = false;
  pool.prefetch_from_storage(exact, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, exact);
    exact_done = true;
  });
  EXPECT_TRUE(engine.queries().empty());
  EXPECT_TRUE(exact_done);
  pool.deallocate(exact->sequences().front().get());

  auto ready = make_mtp_request(std::vector<int32_t>(unit_tokens + 1, 7));
  bool ready_done = false;
  pool.prefetch_from_storage(ready, [&](std::shared_ptr<Request> completed) {
    EXPECT_EQ(completed, ready);
    ready_done = true;
  });
  const size_t swa_window_blocks = std::min<size_t>(
      options.swa_blocks_per_seq(), unit_tokens / options.swa_block_size());
  EXPECT_EQ(engine.probed().size(), swa_window_blocks);
  EXPECT_EQ(engine.queries().size(), 1u);
  EXPECT_FALSE(ready_done);
  engine.finish_prefetch();
  ASSERT_TRUE(ready_done);
  EXPECT_EQ(engine.queries().size(), 1u + swa_window_blocks);
  EXPECT_EQ(std::count_if(engine.queries().begin(),
                          engine.queries().end(),
                          [](const BlockTransferInfo& info) {
                            return info.block_type == BlockType::KV;
                          }),
            1u);
  EXPECT_EQ(std::count_if(engine.queries().begin(),
                          engine.queries().end(),
                          [](const BlockTransferInfo& info) {
                            return info.block_type == BlockType::SWA;
                          }),
            swa_window_blocks);
  Sequence* sequence = ready->sequences().front().get();
  pool.allocate_shared(sequence);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), unit_tokens);
  pool.deallocate(sequence);
}

}  // namespace xllm
