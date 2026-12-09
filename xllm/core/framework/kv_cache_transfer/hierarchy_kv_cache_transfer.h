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

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/macros.h"
#include "common/types.h"
#include "framework/block/block.h"
#include "framework/kv_cache/cache_layout_types.h"
#include "framework/kv_cache/host_cache_plan.h"
#include "framework/kv_cache/host_cache_plane_layout.h"
#include "framework/kv_cache/host_cache_shared_arena.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache_transfer/host_transfer/transfer.h"
#include "framework/kv_cache_transfer/kv_transfer_types.h"
#include "framework/model/model_input_params.h"
#include "platform/device.h"
#include "util/threadpool.h"

namespace xllm {

class KVCacheStore;

class HierarchyKVCacheTransfer final {
 public:
  using CacheHandle = uint32_t;

  enum class CacheRole : uint8_t {
    TARGET = 0,
    DRAFT,
  };

  // All callbacks, and the cache storage they refer to, must remain valid
  // until the transfer has drained its load tasks during shutdown.
  struct RestoreCallbacks {
    std::function<void(uint64_t, const std::vector<BlockTransferInfo>&)>
        register_restore;
    std::function<void(uint64_t, int64_t)> layer_ready;
    std::function<void(uint64_t)> complete_rejected_restore;
    std::function<void()> fail_restore;
  };

  struct CacheRegistration {
    CacheRole role = CacheRole::TARGET;
    const std::vector<KVCache>* device_kv_caches = nullptr;
    bool host_backed_device = false;
    bool restore_owner = true;
    KVCacheShape kv_cache_shape;
    KVCacheCreateOptions create_options;
    CacheTensorLayoutContext tensor_layout;
    const Stream* producer_stream = nullptr;
    std::string store_key_component;
    std::optional<RestoreCallbacks> restore_callbacks;
  };

  struct Options {
    PROPERTY(int32_t, kv_split_full_domain_size) = 1;
    PROPERTY(int32_t, kv_split_size) = 1;
    PROPERTY(double, max_host_memory_utilization) = 0.0;
    PROPERTY(double, store_memory_utilization) = 0.0;
    PROPERTY(CacheBlockCounts, host_block_counts);
    PROPERTY(InstanceRole, instance_role) = InstanceRole::DEFAULT;
    PROPERTY(uint32_t, layers_wise_copy_batchs) = 1;
    PROPERTY(bool, enable_kvcache_store) = false;
    PROPERTY(std::string, store_protocol) = "rdma";
    PROPERTY(std::string, store_rdma_devices) = "";
    PROPERTY(std::string, store_master_server_address) = "";
    PROPERTY(std::string, store_metadata_server) = "";
    PROPERTY(std::string, store_local_hostname) = "";
    PROPERTY(std::string, store_namespace) = "";
    PROPERTY(uint32_t, store_worker_id) = 0;
    PROPERTY(int32_t, host_cache_world_size) = 0;
    PROPERTY(int32_t, host_cache_local_rank) = 0;
    PROPERTY(int32_t, host_cache_local_world_size) = 1;
    PROPERTY(std::string, host_cache_instance_key) = "";
    PROPERTY(std::vector<int32_t>, host_cache_token_stripe_by_rank) = {};
  };

  HierarchyKVCacheTransfer(const Options& options, const torch::Device& device);
  HierarchyKVCacheTransfer(const Options& options,
                           const torch::Device& device,
                           const Stream* compute_stream,
                           std::vector<xllm::KVCache>* kv_caches_ptr,
                           const KVCacheShape& kv_cache_shape,
                           const KVCacheCreateOptions& create_options,
                           CacheTensorLayoutContext tensor_layout = {});
  ~HierarchyKVCacheTransfer();

  CacheHandle register_cache(CacheRegistration registration);
  bool finalize_registration();
  void shutdown();
  [[nodiscard]] bool registration_finalized() const {
    return registration_finalized_;
  }

  uint32_t transfer_kv_blocks(
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& block_transfer_info);
  std::vector<uint8_t> prefetch_kv_blocks(
      Slice<BlockTransferInfo>& block_transfer_info,
      StoreGetStats* stats);
  std::vector<uint8_t> probe_kv_blocks(
      Slice<BlockTransferInfo>& block_transfer_info);

  bool owns_canonical_store() const;
  CacheBlockCounts host_block_counts() const;
  std::optional<HostKVLoadHandle> take_load_handle(uint64_t batch_id);
  void set_layer_synchronizer(ModelInputParams& params);
  [[nodiscard]] bool supports_block_type(BlockType block_type) const;
  [[nodiscard]] bool supports_block_type(CacheRole role,
                                         BlockType block_type) const;

 private:
  struct HostPlanePlan {
    HostCachePlaneLayout layout;
    std::vector<int64_t> single_block_shape;
    torch::ScalarType dtype = torch::kUInt8;
    size_t bytes_per_block = 0;
    size_t local_stripe = 0;
    bool local_writer = false;
  };

  struct CacheDomain {
    CacheHandle handle = 0;
    CacheRole role = CacheRole::TARGET;
    const std::vector<KVCache>* device_kv_caches = nullptr;
    bool host_backed_device = false;
    bool restore_owner = true;
    KVCacheShape kv_cache_shape;
    KVCacheCreateOptions create_options;
    CacheTensorLayoutContext tensor_layout;
    HostCachePlan host_plan;
    std::map<int32_t, BlockType> group_resources;
    std::map<int32_t, int32_t> group_replicated_page_strides;
    std::map<int32_t, std::map<KVCacheTensorRole::Value, HostPlanePlan>>
        canonical_planes;
    std::shared_ptr<const HostKVLayout> host_layout;
    std::optional<RestoreCallbacks> restore_callbacks;
    const Stream* producer_stream = nullptr;
    std::string store_key_component;
  };

  std::vector<HostKVGroupLayout> plan_host_kv_groups(
      CacheDomain* domain,
      int32_t* next_group_id) const;
  void allocate_host_kv_groups(CacheDomain* domain,
                               std::vector<HostKVGroupLayout>* groups);
  void plan_canonical_host_kv_groups(
      CacheDomain* domain,
      const std::vector<HostKVGroupLayout>& groups) const;
  HostKVRequest make_request(
      const std::vector<BlockTransferInfo>& block_transfer_info,
      TransferType transfer_type) const;
  uint32_t offload(const std::vector<BlockTransferInfo>& block_transfer_info);
  uint32_t put_to_store(
      const std::vector<BlockTransferInfo>& block_transfer_info);
  bool offload_to_host(const HostKVRequest& request);
  bool load_from_host(const HostKVRequest& request,
                      const HostKVLoadHandle& handle);

  Options options_;
  Device device_;
  std::unique_ptr<ThreadPool> load_threadpool_;

  std::shared_ptr<HostCacheSharedArena> host_cache_arena_;
  std::vector<CacheDomain> cache_domains_;
  int32_t my_token_stripe_ = 0;
  bool registration_finalized_ = false;
  bool shutdown_ = false;

  std::unique_ptr<HostKVTransfer> host_kv_transfer_;
  std::unique_ptr<KVCacheStore> kv_cache_store_;

  mutable std::mutex mutex_;
  std::unordered_map<uint64_t, HostKVLoadHandle> load_handles_;
};

}  // namespace xllm
