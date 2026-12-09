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
#include <chrono>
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
    const KVCacheCreateOptions& create_options,
    CacheTensorLayoutContext tensor_layout)
    : HierarchyKVCacheTransfer(options, device) {
  CacheRegistration registration;
  registration.role = CacheRole::TARGET;
  registration.device_kv_caches = kv_caches_ptr;
  registration.kv_cache_shape = kv_cache_shape;
  registration.create_options = create_options;
  registration.tensor_layout = tensor_layout;
  if (registration.tensor_layout.block_token_capacity <= 0) {
    registration.tensor_layout.block_token_capacity =
        create_options.block_size();
    apply_cache_shape_layout(kv_cache_shape, &registration.tensor_layout);
  }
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
  if (registration.restore_callbacks.has_value()) {
    const auto& callbacks = *registration.restore_callbacks;
    CHECK(registration.host_backed_device && callbacks.register_restore &&
          callbacks.layer_ready && callbacks.complete_rejected_restore &&
          callbacks.fail_restore)
        << "Progressive Host restore requires a Host-backed cache and all "
           "restore callbacks.";
  }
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
  domain.device_kv_caches = registration.device_kv_caches;
  domain.host_backed_device = registration.host_backed_device;
  domain.restore_owner = registration.restore_owner;
  domain.restore_callbacks = std::move(registration.restore_callbacks);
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
  const bool use_budget = options_.max_host_memory_utilization() > 0.0;
  const auto& explicit_counts = options_.host_block_counts();
  CHECK(!use_budget || explicit_counts.empty())
      << "Specify Host cache capacity or a memory budget.";
  for (const auto& [type, count] : explicit_counts) {
    CHECK_GT(count, 0);
    CHECK_LE(count, std::numeric_limits<int32_t>::max());
  }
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
    const int32_t world = options_.host_cache_world_size() == 0
                              ? local_world
                              : options_.host_cache_world_size();
    CHECK_GT(local_world, 0);
    CHECK_GT(dp_width, 0);
    CHECK_EQ(world % dp_width, 0);
    CHECK_EQ(options_.host_cache_token_stripe_by_rank().size(),
             static_cast<size_t>(dp_width))
        << "Canonical Host cache requires host_cache_token_stripe_by_rank.";
    my_token_stripe_ = options_.host_cache_token_stripe_by_rank().at(
        options_.store_worker_id() % dp_width);
    CHECK(!options_.host_cache_instance_key().empty())
        << "Canonical Host cache requires host_cache_instance_key.";
    if (use_budget) {
      CHECK_EQ(local_world % dp_width, 0)
          << "Each DP must fit on one machine for shared Host cache.";
      local_dp_count = local_world / dp_width;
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
          const int64_t stripe_factor =
              type == BlockType::KV ? options_.kv_split_size() : 1;
          CHECK_LE(count,
                   std::numeric_limits<int32_t>::max() /
                       (local_dp_count * stripe_factor));
          count *= local_dp_count * stripe_factor;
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
    {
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
        const int64_t kv_width = target_plan->block_size;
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
      host_cache_arena_ = std::make_shared<HostCacheSharedArena>(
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
      if (arena_owner) {
        LOG(INFO) << "[KVCacheInit] component=worker tier=host event=capacity"
                  << " pool=offload scope=shared_arena worker_rank="
                  << options_.store_worker_id() << " allocated_gb="
                  << host_cache_arena_->payload_bytes() / kBytesPerGB;
      }
    }
    std::unique_ptr<HostKVTransfer> host_backed_target_transfer;
    bool has_host_backed_roles = false;
    for (size_t index = 0; index < domain_plans.size(); ++index) {
      CacheDomain& domain = cache_domains_[index];
      std::vector<HostKVGroupLayout>& groups = domain_plans[index];
      allocate_host_kv_groups(&domain, &groups);
      const int64_t layers =
          static_cast<int64_t>(domain.device_kv_caches->size());
      domain.host_layout = std::make_shared<const HostKVLayout>(
          layers,
          std::move(groups),
          domain.host_backed_device ? torch::Device(torch::kCPU)
                                    : static_cast<torch::Device>(device_),
          /*allow_host_backed_roles=*/
          domain.kv_cache_shape.uses_decode_dsa_host_kv());
      if (domain.host_backed_device) {
        CHECK(host_backed_target_transfer == nullptr)
            << "Only one Host-backed Device cache domain is supported.";
        host_backed_target_transfer = create_host_to_host_kv_transfer(
            HostKVLayout(layers,
                         domain.host_layout->groups(),
                         torch::Device(torch::kCPU)),
            device_,
            domain.restore_owner);
        continue;
      }
      has_host_backed_roles |= domain.host_layout->has_host_backed_roles();
      max_layer_count = std::max(max_layer_count, layers);
      const std::vector<HostKVGroupLayout>& domain_groups =
          domain.host_layout->groups();
      combined_groups.insert(
          combined_groups.end(), domain_groups.begin(), domain_groups.end());
    }

    std::unique_ptr<HostKVTransfer> accelerator_transfer;
    if (!combined_groups.empty()) {
      HostKVTransferConfig config;
      config.layer_copy_batches = options_.layers_wise_copy_batchs();
      config.mode = HostKVTransferMode::AUTO;
      accelerator_transfer = create_host_kv_transfer(
          HostKVLayout(max_layer_count,
                       std::move(combined_groups),
                       device_,
                       /*allow_host_backed_roles=*/has_host_backed_roles),
          device_,
          *producer_stream,
          config);
    }
    if (host_backed_target_transfer != nullptr &&
        accelerator_transfer != nullptr) {
      host_kv_transfer_ = create_composite_host_kv_transfer(
          std::move(host_backed_target_transfer),
          std::move(accelerator_transfer));
    } else if (host_backed_target_transfer != nullptr) {
      host_kv_transfer_ = std::move(host_backed_target_transfer);
    } else {
      host_kv_transfer_ = std::move(accelerator_transfer);
    }
  }

  if (options_.enable_kvcache_store() &&
      options_.host_cache_local_rank() == 0) {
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
        for (auto& [role, plane] : domain.canonical_planes.at(group.group_id)) {
          store_group.logical_components.emplace(
              role, std::move(plane.layout.components));
        }
        resource_groups[resource].emplace_back(std::move(store_group));
      }
      for (auto& [resource, groups] : resource_groups) {
        const std::string key_component =
            (domain.role == CacheRole::TARGET ? "target:" : "draft:") +
            domain.store_key_component;
        store_index[resource].emplace_back(HostCacheStoreEntry{
            domain.handle,
            key_component,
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
    LOG(INFO) << "[Mooncake][StoreEngine] initialize, endpoint="
              << store_local_hostname << ", protocol=" << store_config.protocol
              << ", worker_rank=" << options_.store_worker_id()
              << ", kv_split_full_domain_size="
              << options_.kv_split_full_domain_size()
              << ", kv_split_size=" << options_.kv_split_size();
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
              << ", kv_split_full_domain_size="
              << options_.kv_split_full_domain_size()
              << ", kv_split_size=" << options_.kv_split_size();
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
      std::vector<std::pair<BlockTypeTensorMap, int32_t>> tensor_splits;
      if (!domain->kv_cache_shape.has_grouped_cache_layout()) {
        if (options_.kv_split_size() > 1 && resource == BlockType::KV) {
          BlockTypeTensorMap regular_tensors;
          BlockTypeTensorMap replicated_tensors;
          const int64_t replicated_pages =
              domain->kv_cache_shape.replicated_block_pages();
          const int64_t index_pages = indexer_pages_per_block();
          for (auto& [role, tensor] : tensors) {
            const bool is_indexer = role == KVCacheTensorRole::INDEX ||
                                    role == KVCacheTensorRole::INDEX_SCALE;
            if (is_indexer && index_pages == options_.kv_split_size()) {
              replicated_tensors.emplace(role, tensor);
            } else if (!is_indexer &&
                       replicated_pages == options_.kv_split_size()) {
              replicated_tensors.emplace(role, tensor);
            } else {
              regular_tensors.emplace(role,
                                      fold_tensor_rows_for_transfer(
                                          tensor, role, replicated_pages));
            }
          }
          if (!regular_tensors.empty()) {
            tensor_splits.emplace_back(std::move(regular_tensors), 1);
          }
          if (!replicated_tensors.empty()) {
            tensor_splits.emplace_back(std::move(replicated_tensors),
                                       options_.kv_split_size());
          }
        } else {
          for (auto& [role, tensor] : tensors) {
            tensor = fold_tensor_rows_for_transfer(
                tensor, role, domain->kv_cache_shape.replicated_block_pages());
          }
          tensor_splits.emplace_back(std::move(tensors), 1);
        }
      } else {
        tensor_splits.emplace_back(std::move(tensors), 1);
      }
      for (auto& [split_tensors, page_stride] : tensor_splits) {
        std::vector<size_t>& candidates = resource_groups[resource];
        const auto compatible = std::find_if(
            candidates.begin(), candidates.end(), [&](size_t index) {
              const auto stride_it = domain->group_replicated_page_strides.find(
                  groups[index].group_id);
              const int32_t existing_stride =
                  stride_it == domain->group_replicated_page_strides.end()
                      ? 1
                      : stride_it->second;
              return existing_stride == page_stride &&
                     same_copy_layout(groups[index].layers.front().device_roles,
                                      split_tensors);
            });
        size_t index = 0;
        if (compatible == candidates.end()) {
          CHECK_LT(*next_group_id, std::numeric_limits<int32_t>::max());
          index = groups.size();
          groups.emplace_back(HostKVGroupLayout{(*next_group_id)++});
          candidates.emplace_back(index);
          domain->group_resources.emplace(groups.back().group_id, resource);
          if (page_stride > 1) {
            domain->group_replicated_page_strides.emplace(
                groups.back().group_id, page_stride);
          }
        } else {
          index = *compatible;
        }
        HostKVGroupLayout& group = groups[index];
        group.layers.emplace_back(
            HostKVLayerLayout{layer_id,
                              static_cast<int64_t>(group.layers.size()),
                              std::move(split_tensors),
                              &cache,
                              resource});
      }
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
      const auto group_stride_it =
          domain->group_replicated_page_strides.find(group.group_id);
      const int32_t group_page_stride =
          group_stride_it == domain->group_replicated_page_strides.end()
              ? 1
              : group_stride_it->second;
      if (indexer) {
        CHECK_EQ(descriptor_tensor.size(0) % tensor.size(0), 0);
        context.index_pages_per_resource =
            group_page_stride > 1 ? 1
                                  : descriptor_tensor.size(0) / tensor.size(0);
      }
      if (group_page_stride > 1) {
        context.replicated_block_pages = 1;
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
      const bool replicated_draft_plane =
          domain->role == CacheRole::DRAFT && group_page_stride > 1;
      const bool physical_split_plane =
          options_.kv_split_size() > 1 &&
          (split_tokens || (group_page_stride > 1 && !replicated_draft_plane));
      HostPlanePlan plane;
      const size_t packed_rows =
          role == KVCacheTensorRole::CONV ? tensor.size(1) : 1;
      const size_t dp_width = ranks.size();
      const size_t global_rank = options_.store_worker_id();
      const size_t dp_local_rank = global_rank % dp_width;
      if (physical_split_plane) {
        // Host and Store operate at physical block_size granularity (one token
        // stripe per canonical Host block). Validate every stripe on this node
        // has a complete head layout and adopt this rank's stripe plan.
        std::vector<HostCacheLogicalComponent> reference_components;
        std::vector<size_t> reference_stripe_by_rank;
        std::vector<size_t> reference_writer_by_stripe;
        bool matched_my_stripe = false;
        for (int32_t target_stripe = 0;
             target_stripe < options_.kv_split_size();
             ++target_stripe) {
          std::vector<HostCacheRankPlane> stripe_ranks;
          std::vector<size_t> stripe_global_ranks;
          for (size_t rank = 0; rank < dp_width; ++rank) {
            if (token_stripes[rank] != target_stripe) {
              continue;
            }
            HostCacheRankPlane rank_plane = ranks[rank];
            rank_plane.token_stripe = 0;
            stripe_ranks.emplace_back(std::move(rank_plane));
            stripe_global_ranks.emplace_back(rank);
          }
          CHECK(!stripe_ranks.empty())
              << "Missing ranks for token stripe " << target_stripe;
          HostCachePlaneLayout stripe_layout =
              plan_host_cache_plane(stripe_ranks,
                                    tensor[0].nbytes(),
                                    /*token_stripe_count=*/1,
                                    /*replicated_indexer=*/false,
                                    packed_rows);
          if (target_stripe == 0) {
            reference_components = stripe_layout.components;
            reference_stripe_by_rank = stripe_layout.stripe_by_rank;
            reference_writer_by_stripe = stripe_layout.writer_by_stripe;
          } else {
            CHECK_EQ(stripe_layout.components.size(),
                     reference_components.size());
            for (size_t idx = 0; idx < reference_components.size(); ++idx) {
              CHECK_EQ(stripe_layout.components[idx].name,
                       reference_components[idx].name);
              CHECK_EQ(stripe_layout.components[idx].bytes,
                       reference_components[idx].bytes);
            }
            CHECK(stripe_layout.stripe_by_rank == reference_stripe_by_rank)
                << "Asymmetric stripe_by_rank across token stripes.";
            CHECK(stripe_layout.writer_by_stripe == reference_writer_by_stripe)
                << "Asymmetric writer_by_stripe across token stripes.";
          }
          if (target_stripe == my_token_stripe_) {
            const auto pos_it = std::find(stripe_global_ranks.begin(),
                                          stripe_global_ranks.end(),
                                          dp_local_rank);
            CHECK(pos_it != stripe_global_ranks.end());
            const size_t rank_in_stripe =
                static_cast<size_t>(pos_it - stripe_global_ranks.begin());
            const size_t local_stripe =
                stripe_layout.stripe_by_rank.at(rank_in_stripe);
            plane.local_stripe = local_stripe;
            plane.local_writer = stripe_layout.writer_by_stripe.at(
                                     local_stripe) == rank_in_stripe;
            plane.layout = std::move(stripe_layout);
            matched_my_stripe = true;
          }
        }
        CHECK(matched_my_stripe);
      } else {
        plane.layout = plan_host_cache_plane(ranks,
                                             tensor[0].nbytes(),
                                             /*token_stripe_count=*/1,
                                             indexer,
                                             packed_rows);
        if (options_.max_host_memory_utilization() > 0.0) {
          // Startup registration verified every DP fits on one machine.
          const size_t stripe = plane.layout.stripe_by_rank.at(dp_local_rank);
          plane.local_stripe = stripe;
          plane.local_writer =
              plane.layout.writer_by_stripe.at(stripe) == dp_local_rank;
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
            const size_t end =
                std::min(node_end, dp_begin + dp_width) - dp_begin;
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
              plane.local_stripe = stripe;
              plane.local_writer = writers[stripe] == rank;
            }
          }
        }
      }
      plane.single_block_shape = full_host_role_shape(
          canonical_role_shape(
              tensor, role, context, plane.layout, /*token_count=*/1),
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
  CHECK(host_cache_arena_ != nullptr)
      << "Canonical Host cache arena is not initialized.";
  for (HostKVGroupLayout& group : *groups) {
    const BlockType resource = domain->group_resources.at(group.group_id);
    const int64_t blocks = domain->host_plan.block_counts.at(resource);
    std::vector<int64_t> layer_ids;
    layer_ids.reserve(group.layers.size());
    for (const HostKVLayerLayout& layer : group.layers) {
      layer_ids.emplace_back(layer.absolute_layer_id);
    }
    for (const auto& [role, tensor] : group.layers.front().device_roles) {
      (void)tensor;
      const HostPlanePlan& plane =
          domain->canonical_planes.at(group.group_id).at(role);
      const HostCachePlaneLayout& plan = plane.layout;
      const size_t local_stripe = plane.local_stripe;
      std::vector<int64_t> shape = plane.single_block_shape;
      shape.front() = blocks;
      torch::Tensor host_tensor =
          host_cache_arena_->allocate(shape, plane.dtype);
      if (domain->host_backed_device) {
        host_tensor = torch::from_blob(
            host_tensor.data_ptr(),
            shape,
            [arena = host_cache_arena_](void*) { (void)arena; },
            host_tensor.options());
      }
      const auto& copies = plan.copies_by_stripe.at(local_stripe);
      group.role_block_regions.emplace(role, copies);
      if (!plane.local_writer ||
          std::none_of(copies.begin(), copies.end(), [](const auto& region) {
            return region.write_host;
          })) {
        group.offload_read_only_roles.insert(role);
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
        int64_t device_block_id =
            is_load ? info.dst_block_id : info.src_block_id;
        const auto stride_it =
            domain.group_replicated_page_strides.find(group_id);
        const int32_t page_stride =
            stride_it == domain.group_replicated_page_strides.end()
                ? 1
                : stride_it->second;
        if (page_stride > 1) {
          device_block_id = device_block_id * page_stride + my_token_stripe_;
        }
        const size_t effective_row = info.checkpoint_row;
        mappings.emplace_back(
            HostKVMapping{group_id,
                          is_load ? info.src_block_id : info.dst_block_id,
                          device_block_id,
                          effective_row});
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
      if (host_kv_transfer_ == nullptr) {
        LOG(ERROR) << "Host KV load requested without Host cache.";
        return 0;
      }
      HostKVRequest request =
          make_request(block_transfer_info, TransferType::H2D);
      HostKVLoadHandle handle =
          host_kv_transfer_->prepare_load(!request.draft_mappings.empty());
      CHECK(handle.synchronizer != nullptr)
          << "Failed to create Host KV load synchronizer.";
      const auto host_backed = std::find_if(
          cache_domains_.begin(), cache_domains_.end(), [](const auto& domain) {
            return domain.restore_callbacks.has_value();
          });
      const bool progressive = host_backed != cache_domains_.end() &&
                               !request.target_mappings.empty();
      // Registration is finalized and shutdown drains tasks before releasing
      // the domains that hold the callbacks.
      const RestoreCallbacks* callbacks =
          progressive ? &*host_backed->restore_callbacks : nullptr;
      // Preserve the registration acknowledgement. All Prefill ranks must
      // reach the preparation vote even if only one rank rejects the mapping.
      handle.rejected =
          progressive && !host_kv_transfer_->validate_load(request, handle);
      if (progressive && !handle.rejected) {
        handle.host_backed_restore =
            std::make_shared<HostBackedKVRestore>(HostBackedKVRestore{
                host_backed->host_layout, request.target_mappings});
        if (host_backed->restore_owner) {
          handle.target_layer_ready = [callbacks, batch_id](int64_t layer) {
            callbacks->layer_ready(batch_id, layer);
          };
        }
      }
      auto load =
          [this, batch_id, request = std::move(request), handle, callbacks]() {
            const auto started = std::chrono::steady_clock::now();
            const bool loaded = load_from_host(request, handle);
            VLOG(1) << "Host KV restore batch_id=" << batch_id
                    << ", device=" << device_.index()
                    << ", target_mappings=" << request.target_mappings.size()
                    << ", draft_mappings=" << request.draft_mappings.size()
                    << ", load_ms="
                    << std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count()
                    << ", success=" << loaded;
            if (!loaded && callbacks != nullptr) {
              // Validation succeeded before registration. Execution may already
              // have modified the shared Host pool or submitted draft copies.
              callbacks->fail_restore();
              LOG(FATAL) << "Failed to restore layerwise Prefill Host KV.";
            }
          };
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto existing = load_handles_.find(batch_id);
        if (existing != load_handles_.end()) {
          LOG(ERROR) << "Host KV load handle collision at batch_id=" << batch_id
                     << "; replacing the unconsumed handle.";
          existing->second.synchronizer->abort();
        }
        load_handles_[batch_id] = handle;
        if (handle.rejected) {
          handle.synchronizer->abort();
          if (host_backed->restore_owner) {
            // A peer may have accepted the same registration and entered
            // cleanup. Retire this rejected restore after earlier H2H tasks.
            callbacks->register_restore(batch_id, /*transfers=*/{});
            load_threadpool_->schedule_with_tid(
                [callbacks, batch_id] {
                  callbacks->complete_rejected_restore(batch_id);
                },
                /*tid=*/0);
          }
          return static_cast<uint32_t>(block_transfer_info.size());
        }
        if (progressive) {
          callbacks->register_restore(batch_id, block_transfer_info);
        }
        if (progressive && host_backed->restore_owner) {
          load_threadpool_->schedule_with_tid(std::move(load), 0);
        } else {
          load_threadpool_->schedule(std::move(load));
        }
      }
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
          << ", kv_split_size=" << options_.kv_split_size() << ", type="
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
  return kv_cache_store_ != nullptr;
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
  if (host_kv_transfer_ == nullptr) {
    return static_cast<uint32_t>(block_transfer_info.size());
  }
  HostKVRequest request = make_request(
      block_transfer_info, block_transfer_info.front().transfer_type);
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
          << ", kv_split_full_domain_size="
          << options_.kv_split_full_domain_size()
          << ", kv_split_size=" << options_.kv_split_size()
          << ", blocks=" << block_transfer_info.size()
          << ", success=" << put_count;
  return put_count;
}

bool HierarchyKVCacheTransfer::offload_to_host(const HostKVRequest& request) {
  return host_kv_transfer_->offload(request);
}

bool HierarchyKVCacheTransfer::load_from_host(const HostKVRequest& request,
                                              const HostKVLoadHandle& handle) {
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
  params.parallel.host_backed_restore = std::move(handle->host_backed_restore);
  params.parallel.host_restore_rejected = handle->rejected;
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
