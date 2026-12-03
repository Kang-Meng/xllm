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

#include "framework/kv_cache/host_cache_plan.h"

#include <glog/logging.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>

#include "framework/block/block_utils.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "platform/platform.h"
#include "util/utils.h"

namespace xllm {

namespace {

int64_t common_span(int64_t a, int64_t b) {
  const int64_t factor = a / std::gcd(a, b);
  CHECK_LE(factor, std::numeric_limits<int64_t>::max() / b);
  return factor * b;
}

std::optional<size_t> cgroup_counter(const std::filesystem::path& path) {
  std::ifstream file(path);
  std::string value;
  if (!(file >> value) || value == "max") {
    return std::nullopt;
  }
  size_t bytes = 0;
  const auto result =
      std::from_chars(value.data(), value.data() + value.size(), bytes);
  CHECK(result.ec == std::errc{} && result.ptr == value.data() + value.size());
  return bytes;
}

std::filesystem::path resolve_cgroup_path(
    const std::filesystem::path& mount,
    const std::filesystem::path& membership) {
  std::ifstream mounts("/proc/self/mountinfo");
  std::string line;
  while (std::getline(mounts, line)) {
    std::istringstream fields(line);
    std::string id, parent, device, root, mount_point;
    if (!(fields >> id >> parent >> device >> root >> mount_point) ||
        mount != mount_point) {
      continue;
    }
    // A container can expose only its cgroup subtree at the mount point.
    const auto relative = membership.lexically_relative(root);
    if (!relative.empty() && *relative.begin() != "..") {
      return (mount / relative).lexically_normal();
    }
    break;
  }
  // A cgroup namespace already reports membership relative to its root.
  return (mount / membership.relative_path()).lexically_normal();
}

size_t available_host_cache_bytes(double utilization) {
  const std::filesystem::path cgroup_root("/sys/fs/cgroup");
  std::ifstream membership("/proc/self/cgroup");
  std::string line;
  while (std::getline(membership, line)) {
    const bool unified = line.starts_with("0::");
    const size_t first = line.find(':');
    const size_t second = line.find(':', first + 1);
    if (second == std::string::npos) {
      continue;
    }
    if (!unified && line.substr(first + 1, second - first - 1) != "memory") {
      continue;
    }
    const auto mount = unified ? cgroup_root : cgroup_root / "memory";
    const char* limit = unified ? "memory.max" : "memory.limit_in_bytes";
    const char* used = unified ? "memory.current" : "memory.usage_in_bytes";
    const std::filesystem::path membership_path = line.substr(second + 1);
    auto group = resolve_cgroup_path(mount, membership_path);
    if (!std::filesystem::exists(group / used)) {
      group = mount;
    }
    std::optional<size_t> available;
    for (;;) {
      const auto limit_bytes = cgroup_counter(group / limit);
      if (limit_bytes.has_value() &&
          *limit_bytes <
              static_cast<size_t>(std::numeric_limits<int64_t>::max() / 2)) {
        const auto used_bytes = cgroup_counter(group / used);
        CHECK(used_bytes.has_value());
        const size_t cap = static_cast<size_t>(
            static_cast<long double>(*limit_bytes) * utilization);
        const size_t remaining = cap > *used_bytes ? cap - *used_bytes : 0;
        available =
            available.has_value() ? std::min(*available, remaining) : remaining;
      }
      if (group == mount) {
        break;
      }
      group = group.parent_path();
    }
    CHECK(available.has_value())
        << "Host cache requires a finite container memory limit.";
    return *available;
  }
  LOG(FATAL) << "Cannot locate the container memory cgroup.";
  return 0;
}

}  // namespace

CacheBlockCounts host_cache_block_ratios(const HostCachePlan& target,
                                         int64_t kv_width,
                                         int64_t prefill_chunk) {
  CHECK_GT(kv_width, 0);
  const bool has_swa = target.block_counts.contains(BlockType::SWA);
  const bool has_linear = target.block_counts.contains(BlockType::LINEAR);
  int64_t span = kv_width;
  if (has_swa) {
    CHECK_GT(target.window_block_size, 0);
    span = common_span(span, target.window_block_size);
  }
  if (has_linear) {
    CHECK_GT(prefill_chunk, 0);
    CHECK_EQ(prefill_chunk % kv_width, 0)
        << "Prefill chunk size must be a multiple of the logical Host KV "
           "width.";
    span = common_span(span, prefill_chunk);
  } else if (has_swa && prefill_chunk > span) {
    // Budget whole logical blocks per chunk, including for an unaligned cap.
    span *= prefill_chunk / span;
  }
  CacheBlockCounts ratios{{BlockType::KV, span / kv_width}};
  if (has_swa) {
    int64_t blocks = span / target.window_block_size;
    if (prefill_chunk > 0) {
      // Retain one sliding-window tail per chunk. Overlapping windows never
      // require more SWA slots than the full span.
      const int64_t chunks = 1 + (span - 1) / prefill_chunk;
      const int64_t window_blocks =
          get_swa_blocks_per_seq(target.window_size, target.window_block_size);
      if (window_blocks <= blocks / chunks) {
        blocks = chunks * window_blocks;
      }
    }
    ratios.emplace(BlockType::SWA, blocks);
  }
  if (has_linear) {
    ratios.emplace(BlockType::LINEAR, span / prefill_chunk);
  }
  return ratios;
}

int64_t host_cache_base_groups(const CacheBlockCounts& base,
                               const CacheBlockCounts& ratios) {
  int64_t groups = 0;
  for (const auto& [type, per_group] : ratios) {
    const int64_t blocks = base.at(type);
    CHECK_GT(blocks, 0);
    groups = std::max(groups, 1 + (blocks - 1) / per_group);
  }
  return groups;
}

int64_t host_cache_groups_for_budget(
    size_t budget,
    int64_t base_groups,
    const std::function<size_t(int64_t)>& bytes_for_groups) {
  const size_t group_bytes = bytes_for_groups(1);
  CHECK_GT(group_bytes, 0U);
  CHECK_GT(base_groups, 0);
  CHECK_LT(base_groups, std::numeric_limits<int32_t>::max());
  CHECK_LE(bytes_for_groups(base_groups + 1), budget)
      << "Host cache budget must fit more than the base groups.";
  int64_t low = base_groups + 1;
  int64_t high = std::numeric_limits<int32_t>::max();
  while (low < high) {
    const int64_t middle = low + (high - low + 1) / 2;
    if (bytes_for_groups(middle) <= budget) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return low;
}

HostCacheBudget plan_host_cache_budget(double host_utilization,
                                       double store_utilization,
                                       size_t base_bytes) {
  CHECK_GT(host_utilization, 0.0);
  CHECK_LE(host_utilization, 1.0);
  CHECK_GE(store_utilization, 0.0);
  CHECK_LT(store_utilization, 1.0);
  const size_t available = available_host_cache_bytes(host_utilization);
  CHECK_GE(available, base_bytes)
      << "Insufficient container memory for base Host cache.";
  constexpr size_t kGiB = 1024ULL * 1024 * 1024;
  const size_t remaining = available - base_bytes;
  const size_t store_bytes =
      static_cast<size_t>(static_cast<long double>(remaining) *
                          store_utilization) /
      kGiB * kGiB;
  CHECK(store_utilization == 0.0 || store_bytes >= kGiB)
      << "Mooncake Store contribution must be at least 1 GiB.";
  return {available - store_bytes, store_bytes};
}

HostCachePlan build_host_cache_plan(const std::vector<KVCache>& caches,
                                    const KVCacheShape& shape,
                                    const KVCacheCreateOptions& options,
                                    InstanceRole instance_role,
                                    bool enable_mla,
                                    const HostCachePlan* target_plan) {
  HostCachePlan plan;
  plan.block_size = options.block_size();
  plan.window_size = options.window_size();
  plan.window_block_size = options.block_size();
  plan.kv_tp_replicated = enable_mla;
  for (const KVCache& cache : caches) {
    for (const BlockType type :
         {BlockType::KV, BlockType::SWA, BlockType::LINEAR}) {
      const BlockTypeTensorMap tensors =
          cache.get_block_type_tensors(type, /*checkpoint_row=*/0);
      for (const auto& [role, tensor] : tensors) {
        const torch::Tensor view =
            shape.has_grouped_cache_layout()
                ? tensor
                : fold_tensor_rows_for_transfer(
                      tensor, role, shape.replicated_block_pages());
        CHECK_GT(view.dim(), 1);
        CHECK_GT(view.size(0), 0);
        const auto [it, inserted] =
            plan.block_counts.emplace(type, view.size(0));
        CHECK(inserted || it->second == view.size(0))
            << "Persistent planes of a resource must share logical block IDs.";
      }
    }
  }

  if (shape.has_grouped_cache_layout()) {
    const bool npu_dsv4 =
        !util::is_deepseek_v41_family_model_type(options.model_type()) &&
        Platform::is_npu();
    plan.block_size = dsv4_kv_block_size(npu_dsv4);
    plan.window_block_size = dsv4_swa_block_size();
    // Owned DSV KV was TP-sharded before logical resource unification.
    plan.kv_tp_replicated = false;
  }

  if (instance_role == InstanceRole::DECODE) {
    plan.block_counts.erase(BlockType::LINEAR);
  }
  if (target_plan != nullptr && plan.block_counts.count(BlockType::KV) != 0 &&
      target_plan->block_counts.count(BlockType::KV) != 0) {
    CHECK_EQ(plan.block_size, target_plan->block_size)
        << "Target/draft KV must share the block size.";
    CHECK_GE(plan.block_counts.at(BlockType::KV),
             target_plan->block_counts.at(BlockType::KV))
        << "Draft KV must cover every target logical block ID.";
  }

  return plan;
}

}  // namespace xllm
