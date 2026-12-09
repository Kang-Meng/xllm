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

#include "framework/kv_cache/host_cache_plane_layout.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <string_view>
#include <tuple>
#include <utility>

namespace xllm {
namespace {

struct HostCachePlaneAddress {
  size_t stripe = 0;
  size_t offset = 0;
};

struct HostCachePlaneRange {
  HostCachePlaneAddress address;
  size_t bytes = 0;
};

struct HostCachePlaneReplica {
  HostCachePlaneAddress source;
  HostCachePlaneAddress destination;
  size_t bytes = 0;
};

struct PlaneRegion {
  std::string_view component;
  size_t logical_offset = 0;
  size_t physical_offset = 0;
  size_t bytes = 0;

  bool operator==(const PlaneRegion& other) const = default;
};

struct PlaneStripe {
  int32_t token_stripe = 0;
  std::vector<PlaneRegion> regions;
};

size_t checked_region_offset(size_t base, size_t stride, size_t index) {
  CHECK(stride == 0 ||
        index <= (std::numeric_limits<size_t>::max() - base) / stride)
      << "Host cache logical region offset overflows.";
  return base + stride * index;
}

std::vector<PlaneRegion> describe_regions(const LogicalShardDescriptor& desc,
                                          size_t block_bytes) {
  std::vector<PlaneRegion> regions;
  for (const LogicalSpan& span : desc.spans) {
    CHECK(!span.logical_tensor.empty());
    CHECK_GT(span.bytes_per_region, 0U);
    CHECK_GT(span.repeat_count, 0U);
    CHECK_LE(span.repeat_count, block_bytes / span.bytes_per_region);
    for (size_t repeat = 0; repeat < span.repeat_count; ++repeat) {
      const size_t physical_offset = checked_region_offset(
          span.physical_offset_bytes, span.physical_stride_bytes, repeat);
      CHECK_LE(physical_offset, block_bytes);
      CHECK_LE(span.bytes_per_region, block_bytes - physical_offset);
      regions.emplace_back(PlaneRegion{
          span.logical_tensor,
          checked_region_offset(
              span.logical_offset_bytes, span.logical_stride_bytes, repeat),
          physical_offset,
          span.bytes_per_region});
    }
  }
  std::sort(regions.begin(),
            regions.end(),
            [](const PlaneRegion& lhs, const PlaneRegion& rhs) {
              return lhs.physical_offset < rhs.physical_offset;
            });
  size_t physical_end = 0;
  for (const PlaneRegion& region : regions) {
    CHECK_EQ(region.physical_offset, physical_end)
        << "Host cache producer descriptor overlaps or omits physical bytes.";
    physical_end += region.bytes;
  }
  CHECK_EQ(physical_end, block_bytes)
      << "Host cache producer descriptor does not cover the full L2 block.";
  return regions;
}

struct StoreRegion {
  PlaneRegion region;
  size_t stripe = 0;
};

void append_store_range(std::vector<HostCachePlaneRange>& ranges,
                        const StoreRegion& region) {
  if (!ranges.empty()) {
    HostCachePlaneRange& last = ranges.back();
    if (last.address.stripe == region.stripe &&
        last.address.offset + last.bytes == region.region.physical_offset) {
      last.bytes += region.region.bytes;
      return;
    }
  }
  ranges.emplace_back(HostCachePlaneRange{
      {region.stripe, region.region.physical_offset}, region.region.bytes});
}

}  // namespace

HostCachePlaneLayout plan_host_cache_plane(
    const std::vector<HostCacheRankPlane>& ranks,
    size_t bytes_per_block,
    int32_t token_stripe_count,
    bool replicated_indexer,
    size_t packed_rows) {
  CHECK(!ranks.empty());
  CHECK_GT(bytes_per_block, 0U);
  CHECK_GT(token_stripe_count, 0);
  CHECK_LE(static_cast<size_t>(token_stripe_count), ranks.size());
  CHECK(!replicated_indexer || token_stripe_count == 1);
  CHECK_GT(packed_rows, 0U);
  CHECK(packed_rows == 1 || token_stripe_count == 1);

  HostCachePlaneLayout layout;
  layout.stripe_by_rank.reserve(ranks.size());
  std::vector<PlaneStripe> stripes;
  stripes.reserve(ranks.size());
  for (size_t rank = 0; rank < ranks.size(); ++rank) {
    const HostCacheRankPlane& plane = ranks[rank];
    CHECK_GE(plane.token_stripe, 0);
    CHECK_LT(plane.token_stripe, token_stripe_count);
    std::vector<PlaneRegion> regions =
        describe_regions(plane.descriptor, bytes_per_block);
    const auto existing =
        std::find_if(stripes.begin(), stripes.end(), [&](const PlaneStripe& s) {
          return s.token_stripe == plane.token_stripe && s.regions == regions;
        });
    const size_t stripe = static_cast<size_t>(existing - stripes.begin());
    if (existing == stripes.end()) {
      stripes.emplace_back(PlaneStripe{plane.token_stripe, std::move(regions)});
      layout.writer_by_stripe.emplace_back(rank);
    }
    layout.stripe_by_rank.emplace_back(stripe);
  }

  if (replicated_indexer) {
    CHECK_EQ(stripes.size(), 1U)
        << "Sharded host cache indexer is unsupported.";
    const LogicalShardDescriptor& descriptor = ranks.front().descriptor;
    const int32_t owner = descriptor.spans.front().owner_tp_rank;
    const auto writer =
        std::find_if(ranks.begin(), ranks.end(), [owner](const auto& plane) {
          return plane.tp_rank == owner;
        });
    CHECK(writer != ranks.end()) << "Indexer writer is not in the DP.";
    for (const HostCacheRankPlane& rank : ranks) {
      CHECK(rank.descriptor.kind == LogicalShardKind::REPLICATED)
          << "Host cache indexer requires replicated producer descriptors.";
      for (const LogicalSpan& span : rank.descriptor.spans) {
        CHECK_EQ(span.owner_tp_rank, owner);
      }
    }
    layout.writer_by_stripe.front() =
        static_cast<size_t>(writer - ranks.begin());
  }

  std::vector<HostCachePlaneRange> store_ranges;
  std::vector<HostCachePlaneReplica> restore_replicas;
  std::vector<HostCacheLogicalComponent> first_components;
  std::vector<StoreRegion> packed_regions;
  for (int32_t token = 0; token < token_stripe_count; ++token) {
    std::vector<StoreRegion> regions;
    for (size_t stripe = 0; stripe < stripes.size(); ++stripe) {
      if (stripes[stripe].token_stripe != token) {
        continue;
      }
      for (const PlaneRegion& region : stripes[stripe].regions) {
        regions.emplace_back(StoreRegion{region, stripe});
      }
    }
    CHECK(!regions.empty()) << "Missing host cache token stripe " << token;
    std::sort(regions.begin(),
              regions.end(),
              [](const StoreRegion& lhs, const StoreRegion& rhs) {
                return std::tie(lhs.region.component,
                                lhs.region.logical_offset,
                                lhs.stripe) <
                       std::tie(rhs.region.component,
                                rhs.region.logical_offset,
                                rhs.stripe);
              });

    std::vector<HostCacheLogicalComponent> components;
    for (size_t index = 0; index < regions.size();) {
      const StoreRegion& source = regions[index++];
      const PlaneRegion& logical = source.region;
      if (components.empty() || components.back().name != logical.component) {
        components.emplace_back(
            HostCacheLogicalComponent{std::string(logical.component), 0});
      }
      CHECK_EQ(components.back().bytes, logical.logical_offset)
          << "Host cache producer shards overlap or omit logical bytes in "
          << logical.component;
      CHECK_LE(logical.bytes,
               std::numeric_limits<size_t>::max() - logical.logical_offset);
      components.back().bytes += logical.bytes;
      append_store_range(store_ranges, source);
      if (packed_rows > 1) {
        packed_regions.emplace_back(source);
      }

      for (; index < regions.size(); ++index) {
        const StoreRegion& replica = regions[index];
        if (replica.region.component != logical.component ||
            replica.region.logical_offset != logical.logical_offset) {
          break;
        }
        CHECK_EQ(replica.region.bytes, logical.bytes)
            << "Incompatible replicas of a host cache logical range.";
        CHECK_NE(replica.stripe, source.stripe)
            << "A producer cannot map distinct bytes to the same logical "
               "range.";
        restore_replicas.emplace_back(HostCachePlaneReplica{
            {source.stripe, logical.physical_offset},
            {replica.stripe, replica.region.physical_offset},
            logical.bytes});
      }
    }
    if (token == 0) {
      first_components = std::move(components);
      continue;
    }
    CHECK_EQ(components.size(), first_components.size());
    for (size_t index = 0; index < components.size(); ++index) {
      CHECK_EQ(components[index].name, first_components[index].name);
      CHECK_EQ(components[index].bytes, first_components[index].bytes)
          << "Host cache token stripes must cover the same logical heads.";
    }
  }

  layout.components = std::move(first_components);
  for (HostCacheLogicalComponent& component : layout.components) {
    const size_t stripe_count = static_cast<size_t>(token_stripe_count);
    CHECK_LE(component.bytes,
             std::numeric_limits<size_t>::max() / stripe_count);
    component.bytes *= stripe_count;
  }

  // Packed CONV has [state, key_a | key_b | value] order. Group each state's
  // components together before assigning offsets in the full Host tensor.
  std::vector<HostCachePlaneRange> packed_ranges;
  if (packed_rows > 1) {
    std::vector<std::vector<HostCachePlaneRange>> ranges_by_row(packed_rows);
    auto component = layout.components.begin();
    for (const StoreRegion& source : packed_regions) {
      const PlaneRegion& region = source.region;
      while (component != layout.components.end() &&
             component->name != region.component) {
        ++component;
      }
      CHECK(component != layout.components.end());
      CHECK_EQ(component->bytes % packed_rows, 0U);
      const size_t row_bytes = component->bytes / packed_rows;
      CHECK_GT(row_bytes, 0U);
      CHECK_LE(region.bytes, row_bytes - region.logical_offset % row_bytes);
      ranges_by_row.at(region.logical_offset / row_bytes)
          .push_back({{source.stripe, region.physical_offset}, region.bytes});
    }
    packed_ranges.reserve(packed_regions.size());
    for (const auto& ranges : ranges_by_row) {
      packed_ranges.insert(packed_ranges.end(), ranges.begin(), ranges.end());
    }
  }

  layout.copies_by_stripe.resize(stripes.size());
  using OffsetRange = std::pair<HostCachePlaneRange, size_t>;
  std::vector<std::vector<OffsetRange>> sources_by_stripe(stripes.size());
  size_t host_offset = 0;
  const auto& ordered_ranges = packed_rows > 1 ? packed_ranges : store_ranges;
  for (const HostCachePlaneRange& range : ordered_ranges) {
    const auto [stripe, device_offset] = range.address;
    layout.copies_by_stripe[stripe].push_back(
        {host_offset, device_offset, range.bytes, /*write_host=*/true});
    sources_by_stripe[stripe].emplace_back(range, host_offset);
    host_offset = checked_region_offset(host_offset, range.bytes, 1);
  }
  for (auto& ranges : sources_by_stripe) {
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
      return a.first.address.offset < b.first.address.offset;
    });
  }
  for (const HostCachePlaneReplica& replica : restore_replicas) {
    const auto& sources = sources_by_stripe.at(replica.source.stripe);
    const auto source =
        std::upper_bound(sources.begin(),
                         sources.end(),
                         replica.source.offset,
                         [](size_t offset, const OffsetRange& range) {
                           return offset < range.first.address.offset;
                         });
    CHECK(source != sources.begin());
    const auto& [range, offset] = *std::prev(source);
    const size_t delta = replica.source.offset - range.address.offset;
    CHECK_LE(delta, range.bytes);
    CHECK_LE(replica.bytes, range.bytes - delta);
    layout.copies_by_stripe.at(replica.destination.stripe)
        .push_back({offset + delta,
                    replica.destination.offset,
                    replica.bytes,
                    /*write_host=*/false});
  }
  for (auto& copies : layout.copies_by_stripe) {
    std::sort(copies.begin(), copies.end(), [](const auto& a, const auto& b) {
      return a.device_offset < b.device_offset;
    });
    size_t device_end = 0;
    size_t kept = 0;
    for (const HostCacheCopyRegion& copy : copies) {
      CHECK_EQ(copy.device_offset, device_end);
      device_end += copy.bytes;
      if (kept > 0) {
        HostCacheCopyRegion& previous = copies[kept - 1];
        if (previous.write_host == copy.write_host &&
            previous.host_offset + previous.bytes == copy.host_offset) {
          previous.bytes += copy.bytes;
          continue;
        }
      }
      copies[kept++] = copy;
    }
    CHECK_EQ(device_end, bytes_per_block);
    copies.resize(kept);

    kept = 0;
    for (const HostCacheCopyRegion& copy : copies) {
      if (kept > 0) {
        HostCacheCopyRegion& previous = copies[kept - 1];
        if (previous.bytes == copy.bytes &&
            previous.write_host == copy.write_host &&
            copy.host_offset > previous.host_offset) {
          const size_t delta = copy.host_offset - previous.host_offset;
          if (previous.rows == 1 ||
              (delta / previous.rows == previous.host_stride &&
               delta % previous.rows == 0)) {
            previous.host_stride = delta / previous.rows;
            ++previous.rows;
            continue;
          }
        }
      }
      copies[kept++] = copy;
    }
    copies.resize(kept);
  }
  return layout;
}

std::vector<size_t> select_host_cache_plane_writers(
    const HostCachePlaneLayout& layout,
    size_t first_rank,
    size_t end_rank) {
  CHECK_LT(first_rank, end_rank);
  CHECK_LE(end_rank, layout.stripe_by_rank.size());
  const size_t missing = layout.stripe_by_rank.size();
  std::vector<size_t> writers(layout.writer_by_stripe.size(), missing);
  for (size_t rank = first_rank; rank < end_rank; ++rank) {
    const size_t stripe = layout.stripe_by_rank[rank];
    if (writers[stripe] == missing || layout.writer_by_stripe[stripe] == rank) {
      writers[stripe] = rank;
    }
  }
  return writers;
}

std::vector<int32_t> build_token_stripe_by_local_rank(uint32_t dp_width,
                                                      int32_t kv_split_size,
                                                      bool adjacent_dcp) {
  if (dp_width == 0) {
    return {};
  }
  const int32_t effective_split = std::max(kv_split_size, 1);
  CHECK_EQ(dp_width % static_cast<uint32_t>(effective_split), 0U)
      << "dp_width=" << dp_width
      << " must be divisible by kv_split_size=" << effective_split;
  std::vector<int32_t> stripes(dp_width, 0);
  const uint32_t group_size = dp_width / static_cast<uint32_t>(effective_split);
  for (uint32_t rank = 0; rank < dp_width; ++rank) {
    stripes[rank] = adjacent_dcp ? static_cast<int32_t>(rank % effective_split)
                                 : static_cast<int32_t>(rank / group_size);
  }
  return stripes;
}

}  // namespace xllm
