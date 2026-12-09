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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "framework/block/block_manager_pool.h"
#include "framework/kv_cache/host_cache_plane_layout.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/model/model_args.h"

namespace xllm {

class DistManager;
class Engine;
struct HostTransferDispatch;
class WorkerClient;

namespace runtime {
class Options;
struct DecodeGraphWarmupConfig;
}  // namespace runtime

CacheBlockCounts profile_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers);

bool allocate_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const CacheBlockCounts& hbm,
    std::vector<CacheBlockCounts>* host_by_rank);

std::vector<uint32_t> build_store_worker_by_dp(const runtime::Options& options,
                                               uint32_t worker_count,
                                               const DistManager* dist_manager);

std::vector<uint32_t> host_cache_store_workers(
    uint32_t dp_size,
    std::span<const int32_t> machine_by_rank);

void configure_device_block_manager(BlockManagerPool::Options& block_options,
                                    const runtime::Options& runtime_options,
                                    const ModelArgs& args,
                                    const CacheBlockCounts& hbm);
std::unique_ptr<KVCacheManager> make_cache_manager(
    BlockManagerPool::Options block_options,
    Engine* engine,
    std::span<const uint32_t> store_worker_by_dp,
    const std::vector<CacheBlockCounts>& host_by_rank);

// Builds draft options from the target options. On the controller
// (node_rank == 0), MLU block-diffusion drafts with CP > 1 merge CP into TP,
// preserving DP: cp_size = 1 and tp_size = world_size / dp_size. Here,
// world_size is the actual worker client count, so cache sizing follows the
// draft worker layout.
runtime::Options build_draft_engine_options(const runtime::Options& options,
                                            int64_t world_size);

// Resolves configured sizes to global warmup batches or effective token-row
// shapes for the shared text and multimodal warmup scheduler.
runtime::DecodeGraphWarmupConfig build_decode_graph_warmup_config(
    const runtime::Options& options);

// Configures `options` for the DeepSeek-V4 family (V4 and V4.1): DeepSeek-V4
// serves its compressed KV through a composite block manager (SWA + one unified
// KV manager) plus the sliding-window pool sizing
// derived from `kv_cache_cap`. Without this, a plain single-KV pool is built,
// the sequence never owns composite (SWA/KV) blocks,
// `host_block_tables` stays empty, and the DSA attention loses its block
// tables -> garbage output even for pure-text requests.
//
// Extracted from LLMEngine's inline KV-block-manager configuration and shared
// by both LLMEngine and VLMEngine (a past VLM-side omission of this block
// caused exactly that drift). No-op for non-DSV4 model types.
std::vector<uint32_t> dp_group_worker_indices(uint32_t dp_rank,
                                              uint32_t dp_size,
                                              uint32_t local_worker_count,
                                              size_t worker_count);

std::vector<uint32_t> storage_worker_indices(
    uint32_t dp_rank,
    size_t worker_count,
    std::span<const uint32_t> store_worker_by_dp);

bool uses_adjacent_dcp_token_stripes(int32_t cp_size,
                                     int32_t kv_split_size,
                                     std::string_view model_type);

HostTransferDispatch dispatch_host_transfer(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    std::span<const uint32_t> store_worker_by_dp,
    std::span<const int32_t> token_stripe_by_local_rank,
    const RoutedTransferBatch& batch);

// Shares request validation, timeout (0 means no deadline), result aggregation,
// and local worker ordinals between text and multimodal engines.
void dispatch_storage_prefetch(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    std::shared_ptr<const StoragePrefetchRequest> request,
    uint32_t batch_size,
    uint32_t configured_timeout_ms,
    PrefetchResult::StopPredicate stop_requested,
    PrefetchResult::DoneCallback done);

folly::SemiFuture<std::vector<uint8_t>> dispatch_storage_probe(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    const std::vector<BlockTransferInfo>& blocks,
    uint32_t timeout_ms = 0);

// Logical block-manager width for kv-split caches; tensor allocation keeps
// its physical width. Shared by text and multimodal engine setup.
int32_t fold_kv_cache_block_size(int32_t block_size, int32_t kv_split_size);

}  // namespace xllm
