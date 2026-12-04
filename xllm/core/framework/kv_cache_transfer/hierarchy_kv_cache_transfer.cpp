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

#include "framework/kv_cache_transfer/hierarchy_kv_cache_transfer.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "framework/config/scheduler_config.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/kv_cache_transfer/kv_cache_store.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "platform/layer_synchronizer.h"

namespace xllm {
namespace {

std::string make_store_local_hostname(const std::string& configured,
                                      uint32_t worker_id) {
  constexpr uint32_t kDefaultPort = 12345;
  if (configured.empty()) {
    return "127.0.0.1:" + std::to_string(kDefaultPort + worker_id);
  }

  std::string host = configured;
  uint32_t port = kDefaultPort;
  size_t host_end = std::string::npos;
  size_t port_begin = std::string::npos;
  const size_t bracket_end = configured.find("]:");
  if (!configured.empty() && configured.front() == '[' &&
      bracket_end != std::string::npos) {
    host_end = bracket_end + 1;
    port_begin = bracket_end + 2;
  } else {
    const size_t last_colon = configured.rfind(':');
    const bool has_single_colon = last_colon != std::string::npos &&
                                  configured.find(':') == last_colon &&
                                  last_colon + 1 < configured.size();
    if (has_single_colon) {
      host_end = last_colon;
      port_begin = last_colon + 1;
    }
  }
  if (port_begin != std::string::npos) {
    const std::string port_text = configured.substr(port_begin);
    const bool numeric =
        std::all_of(port_text.begin(), port_text.end(), [](char character) {
          return character >= '0' && character <= '9';
        });
    if (numeric) {
      port = static_cast<uint32_t>(std::stoul(port_text));
      host = configured.substr(0, host_end);
    }
  }
  CHECK_LE(worker_id, 65535U);
  CHECK_LE(port, 65535U - worker_id)
      << "Mooncake local endpoint port exceeds 65535.";
  return host + ":" + std::to_string(port + worker_id);
}

bool same_copy_layout(const BlockTypeTensorMap& lhs,
                      const BlockTypeTensorMap& rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  auto left = lhs.begin();
  auto right = rhs.begin();
  for (; left != lhs.end(); ++left, ++right) {
    if (left->first != right->first ||
        left->second.scalar_type() != right->second.scalar_type() ||
        left->second.sizes() != right->second.sizes()) {
      return false;
    }
  }
  return true;
}

std::vector<int64_t> host_role_shape(const torch::Tensor& tensor,
                                     int64_t blocks,
                                     size_t layers) {
  std::vector<int64_t> shape = tensor.sizes().vec();
  shape[0] = blocks;
  shape.insert(shape.begin() + 1, static_cast<int64_t>(layers));
  return shape;
}

std::vector<int64_t> canonical_role_shape(
    const torch::Tensor& tensor,
    KVCacheTensorRole role,
    const CacheTensorLayoutContext& context,
    const HostCachePlaneLayout& layout,
    int32_t token_count) {
  std::vector<int64_t> shape(tensor.sizes().begin() + 1, tensor.sizes().end());
  CHECK(!shape.empty());
  const size_t token_axis = context.head_major_layout ? 1 : 0;
  if (token_count > 1) {
    CHECK_LE(shape.at(token_axis),
             std::numeric_limits<int64_t>::max() / token_count);
    shape.at(token_axis) *= token_count;
  }
  size_t logical_bytes = 0;
  for (const HostCacheLogicalComponent& component : layout.components) {
    CHECK_LE(component.bytes,
             std::numeric_limits<size_t>::max() - logical_bytes);
    logical_bytes += component.bytes;
  }
  const size_t stripe_bytes = tensor[0].nbytes();
  CHECK_GT(stripe_bytes, 0U);
  CHECK_LE(stripe_bytes, std::numeric_limits<size_t>::max() / token_count);
  const size_t local_bytes = stripe_bytes * token_count;
  CHECK_GE(logical_bytes, local_bytes);
  if (logical_bytes > local_bytes) {
    const size_t axis = role == KVCacheTensorRole::CONV  ? shape.size() - 1
                        : role == KVCacheTensorRole::SSM ? 1
                                                         : 1 - token_axis;
    const size_t dimension = static_cast<size_t>(shape.at(axis));
    CHECK_GT(dimension, 0U);
    CHECK_EQ(local_bytes % dimension, 0U);
    const size_t bytes_per_element = local_bytes / dimension;
    CHECK_EQ(logical_bytes % bytes_per_element, 0U);
    const size_t logical_dimension = logical_bytes / bytes_per_element;
    CHECK_LE(logical_dimension,
             static_cast<size_t>(std::numeric_limits<int64_t>::max()));
    shape.at(axis) = static_cast<int64_t>(logical_dimension);
  }
  return shape;
}

std::vector<int64_t> full_host_role_shape(
    const std::vector<int64_t>& block_shape,
    int64_t blocks,
    size_t layers) {
  std::vector<int64_t> shape{blocks, static_cast<int64_t>(layers)};
  shape.insert(shape.end(), block_shape.begin(), block_shape.end());
  return shape;
}

}  // namespace

HierarchyKVCacheTransfer::HierarchyKVCacheTransfer(const Options& options,
                                                   const torch::Device& device)
    : options_(options), device_(device) {
  device_.set_device();
  device_.init_device_context();
  load_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/2,
      /*init_func=*/[this]() mutable { device_.set_device(); },
      /*cpu_binding=*/false,
      /*pool_name=*/"HierarchyKVCacheTransfer.load");
}

HierarchyKVCacheTransfer::HierarchyKVCacheTransfer(
    const Options& options,
    const torch::Device& device,
    const Stream* compute_stream,
    std::vector<xllm::KVCache>* kv_caches_ptr,
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options)
    : HierarchyKVCacheTransfer(options, device) {
  CacheRegistration registration;
  registration.role = CacheRole::TARGET;
  registration.enable_mla = options.enable_mla();
  registration.device_kv_caches = kv_caches_ptr;
  registration.kv_cache_shape = kv_cache_shape;
  registration.create_options = create_options;
  registration.producer_stream = compute_stream;
  registration.store_key_component = "main";
  register_cache(std::move(registration));
  CHECK(finalize_registration());
}

HierarchyKVCacheTransfer::~HierarchyKVCacheTransfer() { shutdown(); }

HierarchyKVCacheTransfer::CacheHandle HierarchyKVCacheTransfer::register_cache(
    CacheRegistration registration) {
  CHECK(!registration_finalized_)
      << "Hierarchy KV cache registration is already finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(registration.device_kv_caches != nullptr)
      << "Device KV caches must not be null.";
  CHECK(!registration.device_kv_caches->empty())
      << "Device KV caches must not be empty.";
  CHECK(registration.producer_stream != nullptr)
      << "Producer stream must not be null.";
  CHECK(!registration.host_backed_device ||
        registration.role == CacheRole::TARGET)
      << "Only the target can register a Host-backed Device cache.";
  const auto duplicate_role =
      std::find_if(cache_domains_.begin(),
                   cache_domains_.end(),
                   [&registration](const CacheDomain& domain) {
                     return domain.role == registration.role;
                   });
  CHECK(duplicate_role == cache_domains_.end())
      << "Cache role is already registered.";
  CHECK_LT(cache_domains_.size(),
           static_cast<size_t>(std::numeric_limits<CacheHandle>::max()));

  CacheDomain domain;
  domain.handle = static_cast<CacheHandle>(cache_domains_.size());
  domain.role = registration.role;
  domain.enable_mla = registration.enable_mla;
  domain.device_kv_caches = registration.device_kv_caches;
  domain.host_backed_device = registration.host_backed_device;
  domain.restore_owner = registration.restore_owner;
  domain.kv_cache_shape = std::move(registration.kv_cache_shape);
  domain.create_options = std::move(registration.create_options);
  domain.tensor_layout = registration.tensor_layout;
  domain.producer_stream = registration.producer_stream;
  domain.store_key_component = std::move(registration.store_key_component);
  const CacheHandle handle = domain.handle;
  cache_domains_.emplace_back(std::move(domain));
  return handle;
}

bool HierarchyKVCacheTransfer::finalize_registration() {
  CHECK(!registration_finalized_)
      << "Hierarchy KV cache registration is already finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!cache_domains_.empty()) << "No KV cache domain is registered.";
  const bool canonical = !options_.host_cache_token_stripe_by_rank().empty();
  const bool use_budget = options_.max_host_memory_utilization() > 0.0;
  const auto& explicit_counts = options_.host_block_counts();
  CHECK(!use_budget || explicit_counts.empty())
      << "Specify Host cache capacity or a memory budget.";
  for (const auto& [type, count] : explicit_counts) {
    CHECK_GT(count, 0);
    CHECK_LE(count, std::numeric_limits<int32_t>::max());
  }
  CHECK(!use_budget || canonical)
      << "Host cache memory budgeting requires the NPU shared arena.";
  size_t store_bytes = 0;

  const Stream* producer_stream = cache_domains_.front().producer_stream;
  for (const CacheDomain& domain : cache_domains_) {
    CHECK_EQ(domain.producer_stream, producer_stream)
        << "All KV cache domains must share one producer stream in phase two.";
  }

  if (use_budget || !explicit_counts.empty()) {
    const int32_t dp_width = options_.kv_split_full_domain_size();
    const int32_t local_world = options_.host_cache_local_world_size();
    int32_t local_dp_count = 1;
    if (canonical) {
      const int32_t world = options_.host_cache_world_size() == 0
                                ? local_world
                                : options_.host_cache_world_size();
      CHECK_GT(local_world, 0);
      CHECK_GT(dp_width, 0);
      CHECK_EQ(world % dp_width, 0);
      CHECK_EQ(options_.host_cache_token_stripe_by_rank().size(), dp_width);
      CHECK(!options_.host_cache_instance_key().empty());
      if (use_budget) {
        CHECK_EQ(local_world % dp_width, 0)
            << "Each DP must fit on one machine for shared Host cache.";
        local_dp_count = local_world / dp_width;
      }
    }
    int64_t max_layer_count = 0;
    std::vector<HostKVGroupLayout> combined_groups;
    const HostCachePlan* target_plan = nullptr;
    for (CacheRole role : {CacheRole::TARGET, CacheRole::DRAFT}) {
      for (CacheDomain& domain : cache_domains_) {
        if (domain.role != role) {
          continue;
        }
        // Decode needs LINEAR checkpoints when publishing to Store so a
        // Prefill instance can restore the recurrent state of the prefix.
        const InstanceRole role_for_plan =
            use_budget && !options_.enable_kvcache_store()
                ? options_.instance_role()
                : InstanceRole{InstanceRole::DEFAULT};
        domain.host_plan = build_host_cache_plan(*domain.device_kv_caches,
                                                 domain.kv_cache_shape,
                                                 domain.create_options,
                                                 role_for_plan,
                                                 domain.enable_mla,
                                                 target_plan);
        if (role == CacheRole::TARGET) {
          target_plan = &domain.host_plan;
        }
      }
    }
    int32_t next_group_id = 0;
    std::vector<std::vector<HostKVGroupLayout>> domain_plans;
    domain_plans.reserve(cache_domains_.size());
    for (CacheDomain& domain : cache_domains_) {
      domain_plans.emplace_back(plan_host_kv_groups(&domain, &next_group_id));
      for (auto& [type, count] : domain.host_plan.block_counts) {
        if (use_budget) {
          CHECK_LE(count, std::numeric_limits<int32_t>::max() / local_dp_count);
          count *= local_dp_count;
        } else {
          // A window-only draft uses the target KV slot IDs when there is
          // no SWA leaf in the target.
          const BlockType pool =
              domain.role == CacheRole::DRAFT && type == BlockType::SWA &&
                      target_plan != nullptr &&
                      !target_plan->block_counts.contains(BlockType::SWA)
                  ? BlockType::KV
                  : type;
          const auto capacity = explicit_counts.find(pool);
          CHECK(capacity != explicit_counts.end())
              << "Missing explicit Host capacity for block type "
              << static_cast<int32_t>(pool);
          count = capacity->second;
        }
      }
    }
#if defined(USE_NPU)
    if (canonical) {
      CacheBlockCounts ratios;
      int64_t base_groups = 0;
      struct Allocation {
        CacheDomain* domain = nullptr;
        BlockType resource = BlockType::KV;
        int64_t blocks_per_group = 0;
        size_t bytes_per_block = 0;
      };
      std::vector<Allocation> allocations;
      if (use_budget) {
        CHECK(target_plan != nullptr);
        CHECK(target_plan->block_counts.contains(BlockType::KV));
        const int64_t kv_width =
            target_plan->block_size * options_.kv_split_size();
        ratios = host_cache_block_ratios(
            *target_plan,
            kv_width,
            SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill());
        base_groups = host_cache_base_groups(target_plan->block_counts, ratios);
      }
      size_t payload_bytes = 0;
      std::ostringstream layout_signature;
      layout_signature << dp_width << ':' << local_dp_count << ':'
                       << options_.kv_split_size() << ':'
                       << options_.enable_kvcache_store();
      for (size_t index = 0; index < domain_plans.size(); ++index) {
        CacheDomain& domain = cache_domains_[index];
        plan_canonical_host_kv_groups(&domain, domain_plans[index]);
        layout_signature << ":domain=" << static_cast<int32_t>(domain.role);
        for (const HostKVGroupLayout& group : domain_plans[index]) {
          const BlockType resource = domain.group_resources.at(group.group_id);
          layout_signature << ":group=" << group.group_id << ','
                           << static_cast<int32_t>(resource);
          const int64_t blocks = domain.host_plan.block_counts.at(resource);
          int64_t blocks_per_group = blocks;
          if (use_budget) {
            const BlockType ratio_type =
                resource == BlockType::SWA && !ratios.contains(BlockType::SWA)
                    ? BlockType::KV
                    : resource;
            blocks_per_group = ratios.at(ratio_type);
            base_groups =
                std::max(base_groups, 1 + (blocks - 1) / blocks_per_group);
          }
          layout_signature << ',' << blocks_per_group;
          for (const HostKVLayerLayout& layer : group.layers) {
            layout_signature << ',' << layer.absolute_layer_id;
          }
          for (const auto& [role, plane] :
               domain.canonical_planes.at(group.group_id)) {
            allocations.push_back(
                {&domain, resource, blocks_per_group, plane.bytes_per_block});
            layout_signature << ":role=" << static_cast<int32_t>(role) << ','
                             << static_cast<int32_t>(plane.dtype);
            for (int64_t dim : plane.single_block_shape) {
              layout_signature << ',' << dim;
            }
            for (size_t stripe : plane.layout.stripe_by_rank) {
              layout_signature << ',' << stripe;
            }
            layout_signature << ';';
            for (size_t writer : plane.layout.writer_by_stripe) {
              layout_signature << ',' << writer;
            }
            for (const auto& component : plane.layout.components) {
              layout_signature << ":component=" << component.name << ','
                               << component.bytes;
            }
            for (const auto& regions : plane.layout.copies_by_stripe) {
              layout_signature << ":stripe";
              for (const HostCacheCopyRegion& region : regions) {
                layout_signature << ":copy=" << region.host_offset << ','
                                 << region.device_offset << ',' << region.bytes
                                 << ',' << region.rows << ','
                                 << region.host_stride << ','
                                 << region.write_host;
              }
            }
          }
        }
      }
      const auto bytes_for_groups = [&](int64_t groups) {
        constexpr size_t kTooLarge = std::numeric_limits<size_t>::max();
        size_t payload = 0;
        for (const Allocation& allocation : allocations) {
          if (groups > std::numeric_limits<int32_t>::max() /
                           allocation.blocks_per_group) {
            return kTooLarge;
          }
          const size_t blocks =
              static_cast<size_t>(groups * allocation.blocks_per_group);
          const size_t aligned = HostCacheSharedArena::allocation_bytes(
              allocation.bytes_per_block, blocks);
          if (aligned > kTooLarge - payload) {
            return kTooLarge;
          }
          payload += aligned;
        }
        return payload;
      };
      int64_t groups = 0;
      const bool arena_owner = options_.host_cache_local_rank() == 0;
      if (!use_budget) {
        payload_bytes = bytes_for_groups(/*groups=*/1);
      } else if (arena_owner) {
        const size_t page_size = host_page_size();
        const size_t base_bytes = bytes_for_groups(base_groups);
        CHECK_LT(base_bytes, std::numeric_limits<size_t>::max() - page_size);
        const HostCacheBudget budget =
            plan_host_cache_budget(options_.max_host_memory_utilization(),
                                   options_.store_memory_utilization(),
                                   base_bytes + page_size);
        groups = host_cache_groups_for_budget(
            budget.payload_bytes - page_size, base_groups, bytes_for_groups);
        payload_bytes = bytes_for_groups(groups);
        store_bytes = budget.store_bytes;
      }
      host_cache_arena_ = std::make_unique<HostCacheSharedArena>(
          options_.host_cache_instance_key() + ":canonical",
          options_.host_cache_local_rank(),
          local_world,
          payload_bytes,
          std::move(layout_signature).str());
      if (use_budget) {
        if (!arena_owner) {
          groups =
              host_cache_groups_for_budget(host_cache_arena_->payload_bytes(),
                                           base_groups,
                                           bytes_for_groups);
        }
        for (const Allocation& allocation : allocations) {
          allocation.domain->host_plan.block_counts.at(allocation.resource) =
              groups * allocation.blocks_per_group;
        }
      }
    }
#endif
    for (size_t index = 0; index < domain_plans.size(); ++index) {
      CacheDomain& domain = cache_domains_[index];
      std::vector<HostKVGroupLayout>& groups = domain_plans[index];
      allocate_host_kv_groups(&domain, &groups);
      const int64_t layers =
          static_cast<int64_t>(domain.device_kv_caches->size());
      domain.host_layout = std::make_unique<HostKVLayout>(
          layers,
          std::move(groups),
          domain.host_backed_device ? torch::Device(torch::kCPU)
                                    : static_cast<torch::Device>(device_));
      if (domain.host_backed_device) {
        continue;
      }
      max_layer_count = std::max(max_layer_count, layers);
      const std::vector<HostKVGroupLayout>& domain_groups =
          domain.host_layout->groups();
      combined_groups.insert(
          combined_groups.end(), domain_groups.begin(), domain_groups.end());
    }

    // The NPU arena is shared by all local workers; count its allocation
    // only on the owner. Private Host regions are allocated per worker.
    if (host_cache_arena_ != nullptr) {
      if (options_.host_cache_local_rank() == 0) {
        LOG(INFO) << "[KVCacheInit] component=worker tier=host event=capacity"
                  << " pool=offload scope=shared_arena worker_rank="
                  << options_.store_worker_id() << " allocated_gb="
                  << host_cache_arena_->payload_bytes() / kBytesPerGB;
      }
    } else {
      size_t allocated_bytes = 0;
      for (const CacheDomain& domain : cache_domains_) {
        for (const HostPageAlignedRegion& region : domain.host_regions) {
          allocated_bytes += region.total_bytes;
        }
      }
      LOG(INFO) << "[KVCacheInit] component=worker tier=host event=capacity"
                << " pool=offload scope=worker worker_rank="
                << options_.store_worker_id()
                << " allocated_gb=" << allocated_bytes / kBytesPerGB;
    }

    if (!combined_groups.empty()) {
      HostKVTransferConfig config;
      config.layer_copy_batches = options_.layers_wise_copy_batchs();
      config.mode =
          canonical ? HostKVTransferMode::BASIC : HostKVTransferMode::AUTO;
      host_kv_transfer_ = create_host_kv_transfer(
          HostKVLayout(max_layer_count, std::move(combined_groups), device_),
          device_,
          *producer_stream,
          config);
    }
  }

  if (options_.enable_kvcache_store() &&
      (!canonical || options_.host_cache_local_rank() == 0)) {
    CHECK(use_budget || !explicit_counts.empty())
        << "Mooncake Store requires Host cache capacity.";
    HostCacheStoreIndex store_index;
    for (CacheDomain& domain : cache_domains_) {
      CHECK(!domain.store_key_component.empty())
          << "Mooncake Store requires a cache key component.";
      std::map<BlockType, std::vector<HostCacheStoreGroup>> resource_groups;
      for (const HostKVGroupLayout& group : domain.host_layout->groups()) {
        std::vector<int64_t> layer_ids;
        layer_ids.reserve(group.layers.size());
        for (const HostKVLayerLayout& layer : group.layers) {
          CHECK_EQ(layer.group_layer_slot,
                   static_cast<int64_t>(layer_ids.size()));
          layer_ids.emplace_back(layer.absolute_layer_id);
        }
        const BlockType resource = domain.group_resources.at(group.group_id);
        HostCacheStoreGroup store_group{std::move(layer_ids), group.host_roles};
        if (canonical) {
          for (auto& [role, plane] :
               domain.canonical_planes.at(group.group_id)) {
            store_group.logical_components.emplace(
                role, std::move(plane.layout.components));
          }
        }
        resource_groups[resource].emplace_back(std::move(store_group));
      }
      for (auto& [resource, groups] : resource_groups) {
        const bool replicated =
            resource == BlockType::KV && domain.host_plan.kv_tp_replicated;
        const std::string key_component =
            canonical
                ? (domain.role == CacheRole::TARGET ? "target:" : "draft:") +
                      domain.store_key_component
                : domain.store_key_component;
        store_index[resource].emplace_back(HostCacheStoreEntry{
            domain.handle,
            key_component,
            replicated,
            domain.role == CacheRole::TARGET,
            std::move(groups),
            resource == BlockType::KV    ? domain.host_plan.block_size
            : resource == BlockType::SWA ? domain.host_plan.window_block_size
                                         : 0});
      }
    }

    KVCacheStoreInitConfig store_config;
    store_config.global_segment_size = store_bytes;
    const std::string store_local_hostname = make_store_local_hostname(
        options_.store_local_hostname(), options_.store_worker_id());
    store_config.localhost_name = store_local_hostname;
    store_config.protocol = options_.store_protocol();
    store_config.rdma_devices = options_.store_rdma_devices();
    store_config.metadata_server = options_.store_metadata_server();
    store_config.master_server_address = options_.store_master_server_address();
    store_config.model_id = options_.store_namespace();
    store_config.tp_rank = options_.tp_rank();
    store_config.tp_size = options_.tp_size();
    store_config.cp_rank = options_.cp_rank();
    store_config.cp_size = options_.cp_size();
    store_config.kv_split_full_domain_size =
        options_.kv_split_full_domain_size();
    store_config.kv_split_size = options_.kv_split_size();
    store_config.kv_split_rank = options_.kv_split_rank();
    // The store's object keys must separate INDEX objects written under
    // different CP index write modes (the shapes are identical; the valid
    // pages are not), so the schema hash carries the process's declared
    // mode.
    store_config.cp_index_write_mode = declared_cp_index_write_mode();
    store_config.enable_mla = options_.enable_mla();
    store_config.canonical = canonical;
    LOG(INFO) << "[Mooncake][StoreEngine] initialize, endpoint="
              << store_local_hostname << ", protocol=" << store_config.protocol
              << ", worker_rank=" << options_.store_worker_id()
              << ", tp_rank=" << store_config.tp_rank
              << ", tp_size=" << store_config.tp_size
              << ", cp_rank=" << store_config.cp_rank
              << ", cp_size=" << store_config.cp_size
              << ", kv_split_full_domain_size="
              << store_config.kv_split_full_domain_size
              << ", kv_split_size=" << store_config.kv_split_size
              << ", kv_split_rank=" << store_config.kv_split_rank
              << ", enable_mla=" << store_config.enable_mla;
    kv_cache_store_ = std::make_unique<KVCacheStore>();
    CHECK(kv_cache_store_->init(store_config, std::move(store_index)))
        << "Failed to initialize Mooncake Store.";
    LOG(INFO) << "[KVCacheInit] component=worker tier=store event=capacity"
              << " worker_rank=" << options_.store_worker_id()
              << " endpoint=" << store_local_hostname << " contributed_gb="
              << store_config.global_segment_size / kBytesPerGB;
    LOG(INFO) << "[Mooncake][StoreEngine] ready, endpoint="
              << store_local_hostname << ", protocol=" << store_config.protocol
              << ", worker_rank=" << options_.store_worker_id()
              << ", tp_rank=" << store_config.tp_rank
              << ", tp_size=" << store_config.tp_size
              << ", cp_rank=" << store_config.cp_rank
              << ", cp_size=" << store_config.cp_size
              << ", kv_split_full_domain_size="
              << store_config.kv_split_full_domain_size
              << ", kv_split_size=" << store_config.kv_split_size
              << ", kv_split_rank=" << store_config.kv_split_rank
              << ", enable_mla=" << store_config.enable_mla;
  }
  for (CacheDomain& domain : cache_domains_) {
    domain.canonical_planes.clear();
  }
  registration_finalized_ = true;
  return true;
}

void HierarchyKVCacheTransfer::shutdown() {
  if (shutdown_) {
    return;
  }
  shutdown_ = true;
  // No load task may outlive transfer resources or Host cache storage.
  load_threadpool_.reset();
  device_.set_device();
  if (host_kv_transfer_ != nullptr) {
    host_kv_transfer_->drain();
    host_kv_transfer_.reset();
  }
  kv_cache_store_.reset();
  for (CacheDomain& domain : cache_domains_) {
    domain.host_layout.reset();
    domain.host_regions.clear();
  }
  host_cache_arena_.reset();
  std::lock_guard<std::mutex> lock(mutex_);
  load_handles_.clear();
}

std::vector<HostKVGroupLayout> HierarchyKVCacheTransfer::plan_host_kv_groups(
    CacheDomain* domain,
    int32_t* next_group_id) const {
  CHECK(domain != nullptr);
  CHECK(next_group_id != nullptr);
  std::vector<HostKVGroupLayout> groups;
  std::map<BlockType, std::vector<size_t>> resource_groups;
  const int64_t num_layers =
      static_cast<int64_t>(domain->device_kv_caches->size());
  groups.reserve(static_cast<size_t>(num_layers));
  for (int64_t layer_id = 0; layer_id < num_layers; ++layer_id) {
    const KVCache& cache = domain->device_kv_caches->at(layer_id);
    for (const BlockType resource :
         {BlockType::KV, BlockType::SWA, BlockType::LINEAR}) {
      if (!domain->host_plan.block_counts.contains(resource)) {
        continue;
      }
      BlockTypeTensorMap tensors =
          cache.get_block_type_tensors(resource, /*checkpoint_row=*/0);
      if (tensors.empty()) {
        continue;
      }
      if (!domain->kv_cache_shape.has_grouped_cache_layout()) {
        for (auto& [role, tensor] : tensors) {
          tensor = fold_tensor_rows_for_transfer(
              tensor, role, domain->kv_cache_shape.replicated_block_pages());
        }
      }
      std::vector<size_t>& candidates = resource_groups[resource];
      const auto compatible =
          std::find_if(candidates.begin(), candidates.end(), [&](size_t index) {
            return same_copy_layout(groups[index].layers.front().device_roles,
                                    tensors);
          });
      size_t index = 0;
      if (compatible == candidates.end()) {
        CHECK_LT(*next_group_id, std::numeric_limits<int32_t>::max());
        index = groups.size();
        groups.emplace_back(HostKVGroupLayout{(*next_group_id)++});
        candidates.emplace_back(index);
        domain->group_resources.emplace(groups.back().group_id, resource);
      } else {
        index = *compatible;
      }
      HostKVGroupLayout& group = groups[index];
      group.layers.emplace_back(
          HostKVLayerLayout{layer_id,
                            static_cast<int64_t>(group.layers.size()),
                            std::move(tensors),
                            &cache,
                            resource});
    }
  }
  return groups;
}

void HierarchyKVCacheTransfer::plan_canonical_host_kv_groups(
    CacheDomain* domain,
    const std::vector<HostKVGroupLayout>& groups) const {
  const std::vector<int32_t>& token_stripes =
      options_.host_cache_token_stripe_by_rank();
  for (const HostKVGroupLayout& group : groups) {
    const BlockType resource = domain->group_resources.at(group.group_id);
    const HostKVLayerLayout& layer = group.layers.front();
    const BlockTypeTensorMap raw =
        layer.device_cache->get_block_type_tensors(resource, 0);
    for (const auto& [role, tensor] : layer.device_roles) {
      const bool indexer = role == KVCacheTensorRole::INDEX ||
                           role == KVCacheTensorRole::INDEX_SCALE;
      if (indexer) {
        CHECK_EQ(declared_cp_index_write_mode(), kCpIndexWriteModeReplicated)
            << "Sharded indexer is not supported by canonical Host cache.";
      }
      const bool split_tokens =
          !indexer &&
          (resource == BlockType::KV || resource == BlockType::SWA) &&
          domain->kv_cache_shape.replicated_block_pages() <= 1;
      torch::Tensor descriptor_tensor = raw.at(role);
      CacheTensorLayoutContext context = domain->tensor_layout;
      if (indexer) {
        CHECK_EQ(descriptor_tensor.size(0) % tensor.size(0), 0);
        context.index_pages_per_resource =
            descriptor_tensor.size(0) / tensor.size(0);
      }
      if (resource == BlockType::LINEAR) {
        descriptor_tensor = descriptor_tensor.narrow(0, 0, 1);
        if (role == KVCacheTensorRole::SSM) {
          descriptor_tensor = descriptor_tensor.squeeze(1);
        }
        context.linear_ssm_checkpoint_stride = 1;
      }
      CHECK_GT(context.tp_size, 0);
      std::vector<HostCacheRankPlane> ranks;
      ranks.reserve(token_stripes.size());
      for (size_t rank = 0; rank < token_stripes.size(); ++rank) {
        context.tp_rank = static_cast<int32_t>(rank) % context.tp_size;
        if (context.linear_head_tp_size > 0) {
          context.linear_head_tp_rank =
              static_cast<int32_t>(rank) % context.linear_head_tp_size;
        }
        KVCacheTensor source{role,
                             descriptor_tensor,
                             cache_group_id(resource),
                             resource == BlockType::LINEAR};
        std::string error;
        CHECK(describe_cache_tensor(context, &source, &error))
            << "Cannot describe Host cache role " << source.role.to_string()
            << ": " << error;
        LogicalShardDescriptor& descriptor = source.shard_descriptor.value();
        if (indexer && context.tp_size == 1) {
          descriptor.kind = LogicalShardKind::REPLICATED;
        }
        if (!indexer && descriptor.kind == LogicalShardKind::REPLICATED &&
            descriptor.spans.size() == 1 &&
            descriptor.spans.front().repeat_count == 1 &&
            descriptor.spans.front().bytes_per_region ==
                descriptor_tensor[0].nbytes()) {
          descriptor.spans.front().bytes_per_region = tensor[0].nbytes();
        }
        ranks.emplace_back(
            HostCacheRankPlane{context.tp_rank,
                               split_tokens ? token_stripes[rank] : 0,
                               std::move(descriptor)});
      }
      const int32_t token_count = split_tokens ? options_.kv_split_size() : 1;
      HostPlanePlan plane;
      const size_t packed_rows =
          role == KVCacheTensorRole::CONV ? tensor.size(1) : 1;
      plane.layout = plan_host_cache_plane(
          ranks, tensor[0].nbytes(), token_count, indexer, packed_rows);
      const size_t dp_width = ranks.size();
      const size_t global_rank = options_.store_worker_id();
      if (options_.max_host_memory_utilization() > 0.0) {
        // Startup registration verified every DP fits on one machine.
        const size_t rank = global_rank % dp_width;
        const size_t stripe = plane.layout.stripe_by_rank.at(rank);
        plane.local_writer = plane.layout.writer_by_stripe.at(stripe) == rank;
      } else {
        // Every participating DP must provide this plane's full logical block
        // on the machine. The uniform rank shapes produce either equivalent
        // stripes or disjoint head/token ranges for each supported role.
        const size_t node_width = options_.host_cache_local_world_size();
        const size_t node_begin = global_rank / node_width * node_width;
        const size_t node_end = node_begin + node_width;
        for (size_t dp_begin = node_begin / dp_width * dp_width;
             dp_begin < node_end;
             dp_begin += dp_width) {
          const size_t first = std::max(node_begin, dp_begin) - dp_begin;
          const size_t end = std::min(node_end, dp_begin + dp_width) - dp_begin;
          auto writers =
              select_host_cache_plane_writers(plane.layout, first, end);
          for (size_t stripe = 0; stripe < writers.size(); ++stripe) {
            if (writers[stripe] != dp_width) {
              continue;
            }
            const HostCacheRankPlane& missing =
                ranks[plane.layout.writer_by_stripe[stripe]];
            const LogicalSpan& span = missing.descriptor.spans.front();
            LOG(FATAL) << "Host cache node " << node_begin / node_width
                       << " lacks a complete block for DP "
                       << dp_begin / dp_width << ", cache group "
                       << group.group_id << ", role "
                       << KVCacheTensorRole(role).to_string()
                       << ", token stripe " << missing.token_stripe
                       << ", logical range starting at "
                       << span.logical_offset_bytes << " in "
                       << span.logical_tensor;
          }
          if (dp_begin <= global_rank && global_rank < dp_begin + dp_width) {
            const size_t rank = global_rank - dp_begin;
            const size_t stripe = plane.layout.stripe_by_rank.at(rank);
            plane.local_writer = writers[stripe] == rank;
          }
        }
      }
      plane.single_block_shape = full_host_role_shape(
          canonical_role_shape(
              tensor, role, context, plane.layout, token_count),
          /*blocks=*/1,
          group.layers.size());
      plane.dtype = tensor.scalar_type();
      plane.bytes_per_block = HostCacheSharedArena::tensor_bytes(
          plane.single_block_shape, plane.dtype);
      domain->canonical_planes[group.group_id].emplace(role, std::move(plane));
    }
  }
}

void HierarchyKVCacheTransfer::allocate_host_kv_groups(
    CacheDomain* domain,
    std::vector<HostKVGroupLayout>* groups) {
  if (host_cache_arena_ == nullptr) {
    size_t allocation_count = 0;
    for (const HostKVGroupLayout& group : *groups) {
      allocation_count += group.layers.front().device_roles.size();
    }
    domain->host_regions.reserve(allocation_count);
  }
  for (HostKVGroupLayout& group : *groups) {
    const BlockType resource = domain->group_resources.at(group.group_id);
    const int64_t blocks = domain->host_plan.block_counts.at(resource);
    std::vector<int64_t> layer_ids;
    layer_ids.reserve(group.layers.size());
    for (const HostKVLayerLayout& layer : group.layers) {
      layer_ids.emplace_back(layer.absolute_layer_id);
    }
    for (const auto& [role, tensor] : group.layers.front().device_roles) {
      torch::Tensor host_tensor;
      if (!domain->canonical_planes.empty()) {
        const HostPlanePlan& plane =
            domain->canonical_planes.at(group.group_id).at(role);
        const HostCachePlaneLayout& plan = plane.layout;
        const size_t rank =
            options_.store_worker_id() % options_.kv_split_full_domain_size();
        const size_t local_stripe = plan.stripe_by_rank.at(rank);
        std::vector<int64_t> shape = plane.single_block_shape;
        shape.front() = blocks;
        host_tensor = host_cache_arena_->allocate(shape, plane.dtype);
        const auto& copies = plan.copies_by_stripe.at(local_stripe);
        group.role_block_regions.emplace(role, copies);
        if (!plane.local_writer ||
            std::none_of(copies.begin(), copies.end(), [](const auto& region) {
              return region.write_host;
            })) {
          group.offload_read_only_roles.insert(role);
        }
      } else {
        domain->host_regions.emplace_back();
        create_host_page_aligned_tensor(
            host_role_shape(tensor, blocks, group.layers.size()),
            tensor.scalar_type(),
            &host_tensor,
            &domain->host_regions.back());
      }
      LOG(INFO) << "[KVCacheInit] component=worker tier=host event=shape"
                << " pool=offload worker_rank=" << options_.store_worker_id()
                << " model_role="
                << (domain->role == CacheRole::TARGET ? "target" : "draft")
                << " model_type=" << domain->create_options.model_type()
                << " cache_role=" << KVCacheTensorRole(role).to_string()
                << " shape=" << host_tensor.sizes()
                << " dtype=" << torch::toString(host_tensor.scalar_type())
                << " block_type=" << block_type_label(resource)
                << " group_id=" << group.group_id
                << " layers=" << torch::IntArrayRef(layer_ids);
      group.host_roles.emplace(role, std::move(host_tensor));
    }
  }
}

const HierarchyKVCacheTransfer::CacheDomain*
HierarchyKVCacheTransfer::host_backed_device_domain() const {
  const auto domain = std::find_if(
      cache_domains_.begin(),
      cache_domains_.end(),
      [](const CacheDomain& entry) { return entry.host_backed_device; });
  return domain == cache_domains_.end() ? nullptr : &*domain;
}

HostKVRequest HierarchyKVCacheTransfer::make_request(
    const std::vector<BlockTransferInfo>& block_transfer_info,
    TransferType transfer_type) const {
  HostKVRequest request;
  request.target_mappings.reserve(block_transfer_info.size());
  request.draft_mappings.reserve(block_transfer_info.size());
  for (const BlockTransferInfo& info : block_transfer_info) {
    CHECK(info.transfer_type == transfer_type)
        << "Host KV batch contains mixed transfer types.";
    const bool is_load = transfer_type == TransferType::H2D;
    bool has_participating_domain = false;
    for (const CacheDomain& domain : cache_domains_) {
      for (const auto& [group_id, resource] : domain.group_resources) {
        if (info.block_type != resource) {
          continue;
        }
        has_participating_domain = true;
        std::vector<HostKVMapping>& mappings = domain.role == CacheRole::DRAFT
                                                   ? request.draft_mappings
                                                   : request.target_mappings;
        mappings.emplace_back(
            HostKVMapping{group_id,
                          is_load ? info.src_block_id : info.dst_block_id,
                          is_load ? info.dst_block_id : info.src_block_id,
                          info.checkpoint_row});
      }
    }
    CHECK(has_participating_domain)
        << "No KV cache domain supports block type "
        << static_cast<int32_t>(info.block_type) << ".";
  }
  return request;
}

uint32_t HierarchyKVCacheTransfer::transfer_kv_blocks(
    uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  device_.set_device();
  switch (block_transfer_info.front().transfer_type) {
    case TransferType::D2H:
      return offload(block_transfer_info);
    case TransferType::H2G:
      return put_to_store(block_transfer_info);
    case TransferType::H2D: {
      const bool has_host_backed_device =
          host_backed_device_domain() != nullptr;
      if (host_kv_transfer_ == nullptr && !has_host_backed_device) {
        LOG(ERROR) << "Host KV load requested without Host cache.";
        return 0;
      }
      HostKVRequest request =
          make_request(block_transfer_info, TransferType::H2D);
      const bool uses_accelerator_transfer =
          !has_host_backed_device || !request.draft_mappings.empty();
      HostKVLoadHandle handle =
          uses_accelerator_transfer
              ? host_kv_transfer_->prepare_load(!request.draft_mappings.empty())
              : HostKVLoadHandle{create_layer_synchronizer(1)};
      CHECK(handle.synchronizer != nullptr)
          << "Failed to create Host KV load synchronizer.";
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto existing = load_handles_.find(batch_id);
        if (existing != load_handles_.end()) {
          LOG(ERROR) << "Host KV load handle collision at batch_id=" << batch_id
                     << "; replacing the unconsumed handle.";
          existing->second.synchronizer->abort();
        }
        load_handles_[batch_id] = handle;
      }
      load_threadpool_->schedule(
          [this, request = std::move(request), handle]() mutable {
            if (!load_from_host(std::move(request), handle)) {
              handle.synchronizer->abort();
            }
          });
      return static_cast<uint32_t>(block_transfer_info.size());
    }
    default:
      LOG(ERROR) << "Unsupported transfer type: "
                 << static_cast<uint32_t>(
                        block_transfer_info.front().transfer_type);
      return 0;
  }
}

std::vector<uint8_t> HierarchyKVCacheTransfer::prefetch_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreGetStats* stats) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  CHECK(!block_transfer_info.empty());
  if (!options_.enable_kvcache_store() || kv_cache_store_ == nullptr ||
      block_transfer_info[0].transfer_type != TransferType::G2H) {
    LOG(ERROR) << "Unsupported prefetch transfer type: "
               << static_cast<uint32_t>(block_transfer_info[0].transfer_type);
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  std::vector<uint8_t> hits =
      kv_cache_store_->batch_get_with_status(block_transfer_info, stats);
  const size_t hit_count =
      std::count(hits.begin(), hits.end(), static_cast<uint8_t>(1));
  VLOG(1) << "[Mooncake][PrefetchGet] worker_rank="
          << options_.store_worker_id()
          << ", kv_split_size=" << options_.kv_split_size()
          << ", kv_split_rank=" << options_.kv_split_rank() << ", type="
          << static_cast<int32_t>(block_transfer_info[0].block_type)
          << ", blocks=" << hits.size() << ", hits=" << hit_count;
  return hits;
}

std::vector<uint8_t> HierarchyKVCacheTransfer::probe_kv_blocks(
    Slice<BlockTransferInfo>& block_transfer_info) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  if (kv_cache_store_ == nullptr) {
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  return kv_cache_store_->batch_exist(block_transfer_info);
}

bool HierarchyKVCacheTransfer::owns_canonical_store() const {
  return !options_.host_cache_token_stripe_by_rank().empty() &&
         kv_cache_store_ != nullptr;
}

CacheBlockCounts HierarchyKVCacheTransfer::host_block_counts() const {
  CHECK(registration_finalized_);
  for (const CacheDomain& domain : cache_domains_) {
    if (domain.role == CacheRole::TARGET) {
      return domain.host_plan.block_counts;
    }
  }
  return {};
}

bool HierarchyKVCacheTransfer::supports_block_type(BlockType block_type) const {
  return std::any_of(cache_domains_.begin(),
                     cache_domains_.end(),
                     [block_type](const CacheDomain& domain) {
                       return std::any_of(domain.group_resources.begin(),
                                          domain.group_resources.end(),
                                          [block_type](const auto& entry) {
                                            return block_type == entry.second;
                                          });
                     });
}

bool HierarchyKVCacheTransfer::supports_block_type(CacheRole role,
                                                   BlockType block_type) const {
  const auto domain = std::find_if(
      cache_domains_.begin(),
      cache_domains_.end(),
      [role](const CacheDomain& candidate) { return candidate.role == role; });
  return domain != cache_domains_.end() &&
         std::any_of(domain->group_resources.begin(),
                     domain->group_resources.end(),
                     [block_type](const auto& entry) {
                       return block_type == entry.second;
                     });
}

uint32_t HierarchyKVCacheTransfer::offload(
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  const CacheDomain* host_backed = host_backed_device_domain();
  if (host_kv_transfer_ == nullptr && host_backed == nullptr) {
    return static_cast<uint32_t>(block_transfer_info.size());
  }
  HostKVRequest request = make_request(
      block_transfer_info, block_transfer_info.front().transfer_type);
  if (host_backed != nullptr) {
    if (!copy_host_backed_device_blocks(*host_backed->host_layout,
                                        request.target_mappings,
                                        /*is_load=*/false)) {
      return 0;
    }
    request.target_mappings.clear();
  }
  if ((!request.target_mappings.empty() || !request.draft_mappings.empty()) &&
      !offload_to_host(request)) {
    LOG(ERROR) << "Offload to Host cache failed.";
    return 0;
  }
  return static_cast<uint32_t>(block_transfer_info.size());
}

uint32_t HierarchyKVCacheTransfer::put_to_store(
    const std::vector<BlockTransferInfo>& block_transfer_info) {
  if (kv_cache_store_ == nullptr) {
    return 0;
  }
  const uint32_t put_count = kv_cache_store_->batch_put(block_transfer_info);
  if (put_count != block_transfer_info.size()) {
    LOG(WARNING) << "Mooncake BatchPut partially failed: " << put_count << "/"
                 << block_transfer_info.size();
  }
  VLOG(1) << "[Mooncake][OffloadPut] worker_rank=" << options_.store_worker_id()
          << ", tp_rank=" << options_.tp_rank()
          << ", tp_size=" << options_.tp_size()
          << ", cp_rank=" << options_.cp_rank()
          << ", cp_size=" << options_.cp_size()
          << ", kv_split_full_domain_size="
          << options_.kv_split_full_domain_size()
          << ", kv_split_size=" << options_.kv_split_size()
          << ", kv_split_rank=" << options_.kv_split_rank()
          << ", enable_mla=" << options_.enable_mla()
          << ", blocks=" << block_transfer_info.size()
          << ", success=" << put_count;
  return put_count;
}

bool HierarchyKVCacheTransfer::offload_to_host(const HostKVRequest& request) {
  return host_kv_transfer_->offload(request);
}

bool HierarchyKVCacheTransfer::load_from_host(HostKVRequest request,
                                              const HostKVLoadHandle& handle) {
  if (const CacheDomain* host_backed = host_backed_device_domain()) {
    if (host_backed->restore_owner) {
      CHECK(copy_host_backed_device_blocks(*host_backed->host_layout,
                                           request.target_mappings,
                                           /*is_load=*/true))
          << "Invalid logical Device restore for worker "
          << options_.store_worker_id()
          << "; the scheduler has advanced the cached KV cursor.";
    }
    request.target_mappings.clear();
    if (request.draft_mappings.empty()) {
      auto stream = device_.current_stream();
      return handle.synchronizer->record_stream(/*layer_index=*/0,
                                                stream.get());
    }
  }
  return host_kv_transfer_->load(request, handle);
}

void HierarchyKVCacheTransfer::set_layer_synchronizer(
    ModelInputParams& params) {
  std::optional<HostKVLoadHandle> handle =
      take_load_handle(params.meta.batch_id);
  if (params.meta.requires_host_restore && !handle.has_value()) {
    if (params.parallel.layer_wise_load_synchronizer != nullptr) {
      if (params.parallel.layer_wise_load_batch_id == params.meta.batch_id) {
        // A derived target/draft input re-entered with a stale
        // requires_host_restore flag: the first consumer already took the
        // handle and installed the synchronizer, and this copy retained it,
        // so no second take is needed.
        LOG(WARNING) << "Stale Host restore flag at batch_id="
                     << params.meta.batch_id
                     << "; retaining installed synchronizer";
        params.meta.requires_host_restore = false;
        return;
      }
      // The installed synchronizer belongs to a different batch: reusing it
      // would synchronize this batch's layers against another batch's
      // events. Fail this batch instead of silently trusting foreign state.
      LOG(ERROR) << "Installed Host restore synchronizer at batch_id="
                 << params.meta.batch_id << " belongs to batch_id="
                 << params.parallel.layer_wise_load_batch_id
                 << "; failing the batch";
      throw std::runtime_error(
          "Host restore synchronizer belongs to another batch at batch_id=" +
          std::to_string(params.meta.batch_id));
    }
    // The restore bookkeeping lost this batch handle before any synchronizer
    // was installed (e.g. a lost per-rank registration). Aborting here
    // amplifies one degraded batch into a full-group restart (worker loss ->
    // master exit); fail this batch instead.
    LOG(ERROR) << "Missing Host restore handle at batch_id="
               << params.meta.batch_id << "; failing the batch";
    throw std::runtime_error("Host restore handle missing at batch_id=" +
                             std::to_string(params.meta.batch_id));
  }
  if (!handle.has_value()) {
    return;
  }
  CHECK(handle->synchronizer != nullptr)
      << "Missing Host restore synchronizer at batch_id="
      << params.meta.batch_id;
  CHECK_GT(handle->layers_per_event, 0U)
      << "Invalid Host restore granularity at batch_id="
      << params.meta.batch_id;
  CHECK_GT(handle->synchronizer->size(), 0U)
      << "Empty Host restore synchronizer at batch_id=" << params.meta.batch_id;
  if (handle->draft_event_index.has_value()) {
    CHECK_LT(*handle->draft_event_index, handle->synchronizer->size())
        << "Invalid Host draft restore event at batch_id="
        << params.meta.batch_id;
  }
  params.parallel.layer_wise_load_synchronizer = handle->synchronizer;
  params.parallel.layer_wise_load_batch_id = params.meta.batch_id;
  params.parallel.layers_per_event = handle->layers_per_event;
  params.parallel.draft_load_event_index = handle->draft_event_index;
  // Derived target/draft inputs retain the synchronizer, not a second request
  // to consume the same batch's handle.
  params.meta.requires_host_restore = false;
}

std::optional<HostKVLoadHandle> HierarchyKVCacheTransfer::take_load_handle(
    uint64_t batch_id) {
  CHECK(registration_finalized_)
      << "Hierarchy KV cache registration is not finalized.";
  CHECK(!shutdown_) << "Hierarchy KV cache transfer is shut down.";
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = load_handles_.find(batch_id);
  if (it == load_handles_.end()) {
    return std::nullopt;
  }
  HostKVLoadHandle handle = std::move(it->second);
  load_handles_.erase(it);
  return handle;
}

}  // namespace xllm
