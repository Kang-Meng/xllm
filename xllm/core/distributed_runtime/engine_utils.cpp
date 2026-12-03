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

#include "core/distributed_runtime/engine_utils.h"

#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/distributed_runtime/dist_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/platform/platform.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/options.h"
#include "core/util/threadpool.h"
#include "core/util/utils.h"
#include "framework/block/block_utils.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "runtime/worker_client.h"

namespace xllm {
namespace {

template <typename Operation>
auto run_on_cache_workers(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const Operation& operation) {
  CHECK(!workers.empty());
  CHECK_LE(workers.size(), std::numeric_limits<int32_t>::max() / 2);
  TaskGroup tasks(static_cast<int32_t>(workers.size()));
  std::vector<decltype(operation(*workers.front()))> results(workers.size());
  // Every rank must be able to run concurrently. An arena attach can wait
  // for its owner to reach allocation.
  ThreadPool pool(workers.size(), /*cpu_binding=*/false, "Engine.cache_init");
  for (size_t rank = 0; rank < workers.size(); ++rank) {
    pool.schedule(
        tasks.wrap([&, rank] { results[rank] = operation(*workers[rank]); }));
  }
  tasks.wait();
  return results;
}

}  // namespace

CacheBlockCounts profile_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers) {
  const auto results = run_on_cache_workers(workers, [](WorkerClient& worker) {
    return worker.probe_cache_capacity();
  });
  CacheBlockCounts common;
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const CacheBlockCounts& counts = results[rank];
    CHECK(!counts.empty()) << "Empty cache profile from rank " << rank;
    if (rank == 0) {
      common = counts;
    }
    CHECK_EQ(common.size(), counts.size());
    for (auto& [type, count] : common) {
      const auto entry = counts.find(type);
      CHECK(entry != counts.end())
          << "Inconsistent cache types at rank " << rank;
      CHECK_GT(entry->second, 0);
      CHECK_LE(entry->second, std::numeric_limits<int32_t>::max());
      count = std::min(count, entry->second);
    }
  }
  return common;
}

bool allocate_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const CacheBlockCounts& hbm,
    std::vector<CacheBlockCounts>* host_by_rank) {
  auto results = run_on_cache_workers(workers, [&](WorkerClient& worker) {
    return worker.allocate_kv_cache(hbm);
  });
  std::vector<CacheBlockCounts> host;
  host.reserve(workers.size());
  for (size_t rank = 0; rank < results.size(); ++rank) {
    CacheAllocation& result = results[rank];
    if (!result.ok || result.hbm != hbm) {
      LOG(ERROR)
          << "Cache allocation failed or returned mismatched HBM capacity"
          << " for rank " << rank;
      return false;
    }
    host.emplace_back(std::move(result.host));
  }
  *host_by_rank = std::move(host);
  return true;
}

void configure_device_block_manager(BlockManagerPool::Options& block_options,
                                    const runtime::Options& runtime_options,
                                    const ModelArgs& args,
                                    const CacheBlockCounts& hbm) {
  const auto kv = hbm.find(BlockType::KV);
  const auto swa = hbm.find(BlockType::SWA);
  const auto linear = hbm.find(BlockType::LINEAR);
  const auto embedding = hbm.find(BlockType::EMBEDDING);
  block_options.dp_size(runtime_options.dp_size())
      .num_blocks(kv == hbm.end() ? 0 : kv->second)
      .enable_linear_state(linear != hbm.end())
      .linear_state_num_slots(linear == hbm.end() ? 0 : linear->second)
      .num_embedding_blocks(embedding == hbm.end() ? 0 : embedding->second)
      .num_speculative_tokens(runtime_options.num_speculative_tokens());
  if (swa != hbm.end()) {
    // The scheduler uses the model's token spans for request admission.
    const bool npu_v4 =
        Platform::is_npu() &&
        !util::is_deepseek_v41_family_model_type(args.model_type());
    const int64_t swa_block_size = dsv4_swa_block_size();
    const int64_t window = std::max(args.window_size(), 1);
    const int64_t max_model_len = args.max_seq_len();
    const int64_t effective_window =
        max_model_len > 0 ? std::min(window, max_model_len) : window;
    CHECK_LE(effective_window, std::numeric_limits<uint32_t>::max());
    CHECK_GE(runtime_options.max_tokens_per_batch(), 0);
    // Preserve the leaf combination for SWA-only and SWA+KV schedulers.
    constexpr uint32_t kKVManager = 0;
    constexpr uint32_t kSWAManager = 1;
    std::vector<uint32_t> managers{kSWAManager};
    if (kv != hbm.end()) {
      managers.push_back(kKVManager);
    } else {
      block_options.enable_prefix_cache(false);
    }
    const int64_t swa_blocks_per_seq =
        get_swa_blocks_per_seq(effective_window, swa_block_size);
    CHECK_LE(swa_blocks_per_seq, std::numeric_limits<uint32_t>::max());
    block_options.swa_block_size(swa_block_size)
        .sliding_window_size(effective_window)
        .block_size(dsv4_kv_block_size(npu_v4))
        .swa_blocks_per_seq(swa_blocks_per_seq)
        .swa_num_blocks(swa->second)
        .max_tokens_per_batch(runtime_options.max_tokens_per_batch())
        .manager_types(std::move(managers));
  }
}

std::vector<uint32_t> host_cache_store_workers(
    uint32_t dp_size,
    std::span<const int32_t> machine_by_rank) {
  CHECK_GT(dp_size, 0U);
  CHECK(!machine_by_rank.empty());
  CHECK_LE(machine_by_rank.size(), std::numeric_limits<uint32_t>::max());
  CHECK_EQ(machine_by_rank.size() % dp_size, 0U);
  const uint32_t dp_width =
      static_cast<uint32_t>(machine_by_rank.size() / dp_size);
  std::unordered_map<int32_t, uint32_t> first_worker_by_machine;
  std::vector<uint32_t> owners;
  owners.reserve(dp_size);
  for (uint32_t dp = 0; dp < dp_size; ++dp) {
    const uint32_t begin = dp * dp_width;
    const int32_t machine = machine_by_rank[begin];
    CHECK_GE(machine, 0);
    for (uint32_t rank = begin + 1; rank < begin + dp_width; ++rank) {
      CHECK_EQ(machine_by_rank[rank], machine)
          << "Shared Host cache requires each DP on one machine.";
    }
    const auto owner =
        first_worker_by_machine.try_emplace(machine, begin).first;
    owners.emplace_back(owner->second);
  }
  return owners;
}

std::vector<uint32_t> build_store_worker_by_dp(
    const runtime::Options& options,
    uint32_t worker_count,
    const DistManager* dist_manager) {
  if (!Platform::is_npu() || !options.host_cache_enabled() ||
      worker_count == 0) {
    return {};
  }
  if (dist_manager != nullptr && !dist_manager->host_cache_machines().empty()) {
    const auto& machine_by_rank = dist_manager->host_cache_machines();
    CHECK_EQ(machine_by_rank.size(), worker_count);
    return host_cache_store_workers(options.dp_size(), machine_by_rank);
  }
  CHECK_GT(options.nnodes(), 0);
  const uint32_t node_count = static_cast<uint32_t>(options.nnodes());
  CHECK_EQ(worker_count % node_count, 0U);
  const uint32_t node_width = worker_count / node_count;
  std::vector<int32_t> machine_by_rank;
  machine_by_rank.reserve(worker_count);
  for (uint32_t rank = 0; rank < worker_count; ++rank) {
    machine_by_rank.emplace_back(static_cast<int32_t>(rank / node_width));
  }
  return host_cache_store_workers(options.dp_size(), machine_by_rank);
}

std::unique_ptr<KVCacheManager> make_cache_manager(
    BlockManagerPool::Options block_options,
    Engine* engine,
    std::span<const uint32_t> store_worker_by_dp,
    const std::vector<CacheBlockCounts>& host_by_rank) {
  CHECK(!host_by_rank.empty());
  if (std::all_of(
          host_by_rank.begin(),
          host_by_rank.end(),
          [](const CacheBlockCounts& counts) { return counts.empty(); })) {
    return std::make_unique<BlockManagerPool>(std::move(block_options));
  }

  CHECK_GT(block_options.dp_size(), 0);
  const uint32_t dp_size = static_cast<uint32_t>(block_options.dp_size());
  std::vector<int32_t> owners(dp_size);
  std::vector<BlockManagerPool::HostBlockCounts> capacities(dp_size);
  const auto install = [&](uint32_t owner, const CacheBlockCounts& counts) {
    CHECK(!counts.empty()) << "Missing Host cache capacity for DP " << owner;
    const auto kv = counts.find(BlockType::KV);
    if (kv != counts.end()) {
      LOG(INFO) << "Host KV capacity: dp_owner=" << owner
                << ", blocks=" << kv->second
                << ", block_tokens=" << block_options.block_size()
                << ", hbm_blocks=" << block_options.num_blocks();
    }
    for (const auto& [type, count] : counts) {
      CHECK_GT(count, 0);
      CHECK_LE(count, std::numeric_limits<int32_t>::max());
      capacities[owner].emplace(type, static_cast<uint32_t>(count));
      block_options.host_num_blocks_by_type().try_emplace(
          type, static_cast<uint32_t>(count));
    }
  };
  if (Platform::is_npu()) {
    CHECK_EQ(store_worker_by_dp.size(), dp_size);
  }
  CHECK_EQ(host_by_rank.size() % dp_size, 0U);
  const size_t dp_width = host_by_rank.size() / dp_size;
  for (uint32_t dp = 0; dp < dp_size; ++dp) {
    const size_t begin = dp * dp_width;
    const size_t owner = Platform::is_npu() ? store_worker_by_dp[dp] : begin;
    CHECK_LE(owner, begin);
    CHECK_EQ(owner % dp_width, 0U);
    const CacheBlockCounts& counts = host_by_rank[owner];
    for (size_t rank = begin; rank < begin + dp_width; ++rank) {
      CHECK(host_by_rank[rank] == counts)
          << "Inconsistent Host cache capacity at rank " << rank
          << " for owner rank " << owner;
    }
    owners[dp] = static_cast<int32_t>(owner / dp_width);
    if (owner == begin) {
      install(dp, counts);
    }
  }
  block_options.enable_host_offload(true)
      .host_owner_by_dp(std::move(owners))
      .host_counts_by_owner(std::move(capacities));
  return std::make_unique<HierarchyBlockManagerPool>(std::move(block_options),
                                                     engine);
}

runtime::Options build_draft_engine_options(const runtime::Options& options,
                                            int64_t world_size) {
  runtime::Options draft_options = options;
  draft_options.model_path(options.draft_model_path().value_or(""))
      .devices(options.draft_devices())
      .backend("llm")
      .enable_speculative_decode(/*enable_speculative_decode=*/false)
      .enable_graph(/*enable_graph=*/false)
      .is_draft_engine(true);
  // Only the controller owns worker clients and plans cache capacity.
  if (options.node_rank() == 0 && options.cp_size() > 1 &&
      Platform::uses_cp_independent_tp_for_block_diffusion_draft() &&
      SpeculativeConfig::is_block_diffusion_algorithm(
          options.speculative_algorithm())) {
    CHECK_GT(world_size, 0);
    CHECK_LE(world_size, std::numeric_limits<int32_t>::max());
    CHECK_GT(options.dp_size(), 0);
    CHECK_EQ(world_size % options.dp_size(), 0);
    // Cache estimation and allocation must use the draft worker's TP domain.
    draft_options.world_size(static_cast<int32_t>(world_size))
        .cp_size(1)
        .tp_size(static_cast<int32_t>(world_size / options.dp_size()));
  }
  return draft_options;
}

runtime::DecodeGraphWarmupConfig build_decode_graph_warmup_config(
    const runtime::Options& options) {
  runtime::DecodeGraphWarmupConfig warmup_config;
  warmup_config.num_speculative_tokens = options.num_speculative_tokens();
  warmup_config.enable_graph_mode_decode_no_padding =
      options.enable_graph_mode_decode_no_padding();
  const auto& execution_config = ExecutionConfig::get_instance();
  switch (warmup_config.capture_size_unit) {
    case GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK: {
      const auto& local_sizes = execution_config.graph_capture_sizes();
      auto& global_sizes = warmup_config.global_warmup_batch_sizes;
      global_sizes.reserve(local_sizes.size());
      for (int32_t requests_per_rank : local_sizes) {
        global_sizes.emplace_back(static_cast<int64_t>(requests_per_rank) *
                                  options.dp_size());
      }
      if (!global_sizes.empty()) {
        LOG(INFO) << "Decode warmup requests_per_dp_rank=" << local_sizes
                  << ", global_batch_sizes=" << global_sizes;
      }
      break;
    }
    case GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK:
      warmup_config.max_graph_batch_size =
          execution_config.acl_graph_decode_batch_size_limit();
      warmup_config.graph_capture_sizes =
          runtime::get_decode_graph_capture_sizes(
              options,
              static_cast<int64_t>(options.num_speculative_tokens()) + 1);
      break;
    case GraphCaptureSizeUnit::UNSUPPORTED:
      break;
  }
  return warmup_config;
}

std::vector<uint32_t> dp_group_worker_indices(uint32_t dp_rank,
                                              uint32_t dp_size,
                                              uint32_t local_worker_count,
                                              size_t worker_count) {
  CHECK_LE(worker_count, std::numeric_limits<uint32_t>::max());
  CHECK_GT(dp_size, 0U);
  CHECK_LT(dp_rank, dp_size);
  CHECK_GT(local_worker_count, 0U);
  CHECK_EQ(static_cast<uint64_t>(local_worker_count) * dp_size, worker_count)
      << "DP-local worker width does not partition the worker group";
  const uint64_t begin = static_cast<uint64_t>(dp_rank) * local_worker_count;

  std::vector<uint32_t> worker_indices;
  worker_indices.reserve(local_worker_count);
  for (uint32_t local_rank = 0; local_rank < local_worker_count; ++local_rank) {
    worker_indices.emplace_back(static_cast<uint32_t>(begin + local_rank));
  }
  return worker_indices;
}

void Engine::init_host_restore_threadpool(const runtime::Options& options,
                                          uint32_t dp_group_size) {
  if (options.host_cache_enabled() && dp_group_size > 0) {
    host_restore_threadpool_ =
        std::make_unique<ThreadPool>(/*num_threads=*/dp_group_size,
                                     /*cpu_binding=*/false,
                                     /*pool_name=*/"Engine.host_restore");
  }
}

void Engine::register_host_restore(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  if (block_transfer_info.empty()) {
    return;
  }
  CHECK(host_restore_threadpool_) << "Host restore thread pool is unavailable";

  const auto worker_indices = dp_group_worker_indices(
      dp_rank, dp_size, dp_width, worker_clients.size());
  const auto blocks = std::make_shared<const std::vector<BlockTransferInfo>>(
      block_transfer_info);
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::milliseconds(kHostRestoreRegistrationTimeoutMs);
  std::vector<folly::SemiFuture<folly::Unit>> registrations;
  registrations.reserve(worker_indices.size());
  for (const uint32_t worker_rank : worker_indices) {
    auto [promise, future] = folly::makePromiseContract<folly::Unit>();
    registrations.emplace_back(std::move(future));
    host_restore_threadpool_->schedule([client = worker_clients[worker_rank],
                                        batch_id,
                                        blocks,
                                        promise =
                                            std::move(promise)]() mutable {
      promise.setWith([&] { client->transfer_kv_blocks(batch_id, *blocks); });
    });
  }

  // The driver's SHM input wakes the whole group.
  const auto remaining = std::chrono::duration_cast<folly::HighResDuration>(
      deadline - std::chrono::steady_clock::now());
  CHECK(remaining > folly::HighResDuration::zero())
      << "H2D registration submission timed out for batch_id=" << batch_id;
  const auto completion =
      folly::collectAll(registrations).within(remaining).getTry();
  CHECK(completion.hasValue())
      << "H2D registration wait failed for batch_id=" << batch_id << ": "
      << completion.exception().what();
  const auto& results = completion.value();
  for (size_t i = 0; i < results.size(); ++i) {
    CHECK(results[i].hasValue())
        << "H2D registration failed for batch_id=" << batch_id
        << ", worker_rank=" << worker_indices[i] << ": "
        << results[i].exception().what();
  }
}

std::vector<uint32_t> storage_worker_indices(
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    size_t worker_count,
    std::span<const uint32_t> store_worker_by_dp) {
  if (!Platform::is_npu()) {
    return dp_group_worker_indices(dp_rank, dp_size, dp_width, worker_count);
  }
  CHECK_LT(dp_rank, store_worker_by_dp.size());
  const uint32_t owner = store_worker_by_dp[dp_rank];
  CHECK_LT(owner, worker_count);
  return {owner};
}

HostTransferDispatch dispatch_host_transfer(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    std::span<const uint32_t> store_worker_by_dp,
    const std::vector<BlockTransferInfo>& transfers) {
  CHECK(!transfers.empty());
  const size_t worker_count = worker_clients.size();
  const auto worker_indices =
      transfers.front().transfer_type == TransferType::H2G
          ? storage_worker_indices(
                dp_rank, dp_size, dp_width, worker_count, store_worker_by_dp)
          : dp_group_worker_indices(dp_rank, dp_size, dp_width, worker_count);
  std::vector<folly::SemiFuture<uint32_t>> futures;
  futures.reserve(worker_indices.size());
  for (const uint32_t worker_rank : worker_indices) {
    futures.emplace_back(
        worker_clients[worker_rank]->transfer_kv_blocks(transfers));
  }
  return {worker_indices.size(), std::move(futures)};
}

void dispatch_storage_prefetch(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    std::shared_ptr<const StoragePrefetchRequest> request,
    uint32_t batch_size,
    uint32_t configured_timeout_ms,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done) {
  CHECK(request != nullptr);
  CHECK(request->valid());
  CHECK(!worker_indices.empty());
  // Validate every index before creating a result or dispatching any worker.
  CHECK_LT(*std::max_element(worker_indices.begin(), worker_indices.end()),
           worker_clients.size())
      << "Prefetch worker index exceeds client count";
  // The configured timeout is unsigned; 0 means no deadline for both engines.
  const int64_t timeout_ms = configured_timeout_ms == 0
                                 ? -1
                                 : static_cast<int64_t>(configured_timeout_ms);
  auto result = std::make_shared<PrefetchResult>(worker_indices.size(),
                                                 *request,
                                                 batch_size,
                                                 timeout_ms,
                                                 std::move(stop_requested),
                                                 std::move(done));
  for (size_t local_rank = 0; local_rank < worker_indices.size();
       ++local_rank) {
    const uint32_t worker_rank = worker_indices[local_rank];
    worker_clients[worker_rank]->prefetch_from_storage(
        request, result, local_rank);
  }
}

int32_t fold_kv_cache_block_size(int32_t block_size, int32_t kv_split_size) {
  CHECK_GT(block_size, 0);
  CHECK_GT(kv_split_size, 0);
  CHECK_LE(block_size, std::numeric_limits<int32_t>::max() / kv_split_size)
      << "Effective KV block size exceeds int32_t range";
  return block_size * kv_split_size;
}

}  // namespace xllm
