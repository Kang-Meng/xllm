/* Copyright 2026 The xLLM Authors.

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

#include "framework/kv_cache_transfer/prefetch_tail_probe.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace xllm {
namespace {

StoragePrefetchRequest make_request(size_t block_count) {
  StoragePrefetchRequest request;
  request.blocks.reserve(block_count);
  for (size_t block = 0; block < block_count; ++block) {
    request.blocks.emplace_back(
        /*src_block_id=*/-1,
        /*dst_block_id=*/static_cast<int32_t>(block * 100));
  }
  return request;
}

std::vector<int32_t> dst_block_ids(PrefetchTailProbe& probe) {
  std::vector<int32_t> ids;
  ids.reserve(probe.transfers().size());
  for (const BlockTransferInfo& info : probe.transfers()) {
    ids.emplace_back(info.dst_block_id);
  }
  return ids;
}

TEST(PrefetchTailProbeTest, TailBeginsAtFirstMiss) {
  EXPECT_EQ(PrefetchTailProbe::tail_begin(
                /*block_begin=*/8, {1, 1, 0, 1}, /*block_count=*/4),
            10U);
  EXPECT_EQ(PrefetchTailProbe::tail_begin(
                /*block_begin=*/8, {0, 1, 1, 1}, /*block_count=*/4),
            8U);
}

TEST(PrefetchTailProbeTest, FullyHitBatchMovesTailPastBatch) {
  EXPECT_EQ(PrefetchTailProbe::tail_begin(
                /*block_begin=*/8, {1, 1, 1, 1}, /*block_count=*/4),
            12U);
}

TEST(PrefetchTailProbeTest, PaddingOfShortLastBatchIsIgnored) {
  // Only the first two entries are real blocks; the zero padding is no miss.
  EXPECT_EQ(PrefetchTailProbe::tail_begin(
                /*block_begin=*/4, {1, 1, 0, 0}, /*block_count=*/2),
            6U);
}

TEST(PrefetchTailProbeTest, SlicesTailBlocksOnly) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/5);
  PrefetchTailProbe probe(request, /*begin_block=*/2);

  EXPECT_EQ(probe.block_count(), 3U);
  EXPECT_EQ(dst_block_ids(probe), std::vector<int32_t>({200, 300, 400}));
}

TEST(PrefetchTailProbeTest, CountsPresentTailBlocks) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/5);
  PrefetchTailProbe probe(request, /*begin_block=*/1);

  EXPECT_EQ(probe.count_present_blocks({1, 0, 1, 1}), 3U);
  EXPECT_EQ(probe.count_present_blocks({0, 0, 0, 0}), 0U);
  EXPECT_EQ(probe.count_present_blocks({1, 1, 1, 1}), 4U);
}

TEST(PrefetchTailProbeTest, TailAtOrPastEndIsEmpty) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/2);
  for (size_t begin_block : {2U, 5U}) {
    SCOPED_TRACE(begin_block);
    PrefetchTailProbe probe(request, begin_block);
    EXPECT_EQ(probe.block_count(), 0U);
    EXPECT_TRUE(probe.transfers().empty());
    EXPECT_EQ(probe.count_present_blocks({}), 0U);
  }
}

TEST(PrefetchTailProbeTest, WholeRequestIsProbedWhenNothingWasFetched) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/3);
  PrefetchTailProbe probe(request, /*begin_block=*/0);

  EXPECT_EQ(probe.block_count(), 3U);
  EXPECT_EQ(dst_block_ids(probe), std::vector<int32_t>({0, 100, 200}));
  EXPECT_EQ(probe.count_present_blocks({1, 0, 1}), 2U);
}

TEST(PrefetchTailProbeTest, RejectsPresenceOfWrongLengthWithoutTerminating) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/3);
  PrefetchTailProbe probe(request, /*begin_block=*/0);
  EXPECT_FALSE(probe.count_present_blocks({1, 1}).has_value());
  EXPECT_FALSE(probe.count_present_blocks({1, 1, 1, 1}).has_value());
  EXPECT_EQ(probe.count_present_blocks({1, 1, 1}), 3U);
}

TEST(PrefetchTailProbeTest, TailIncludesReadHitsAfterPrefixBreak) {
  const StoragePrefetchRequest request = make_request(/*block_count=*/5);
  const size_t begin = PrefetchTailProbe::tail_begin(
      /*block_begin=*/0, {1, 1, 0, 1}, /*block_count=*/4);
  PrefetchTailProbe probe(request, begin);
  EXPECT_EQ(dst_block_ids(probe), std::vector<int32_t>({200, 300, 400}));
  EXPECT_EQ(probe.count_present_blocks({0, 1, 1}), 2U);
}

}  // namespace
}  // namespace xllm
