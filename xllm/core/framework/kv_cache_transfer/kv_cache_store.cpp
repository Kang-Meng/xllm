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

#include "framework/kv_cache_transfer/kv_cache_store.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "framework/config/parallel_config.h"
#include "framework/kv_cache_transfer/mooncake_store_backend.h"
#include "util/hash_util.h"
#include "util/timer.h"

namespace xllm {
namespace {

void append_key_field(std::string& key, const std::string& value) {
  key.append(std::to_string(value.size()));
  key.push_back(':');
  key.append(value);
  key.push_back(':');
}

std::string store_block_type_name(BlockType type) {
  switch (type) {
    case BlockType::KV:
      return "kv";
    case BlockType::SWA:
      return "swa";
    case BlockType::LINEAR:
      return "linear";
    case BlockType::EMBEDDING:
      return "embedding";
    default:
      LOG(FATAL) << "Physical cache groups cannot name Store objects.";
      return {};
  }
}

}  // namespace

bool KVCacheStore::init(const KVCacheStoreInitConfig& config,
                        HostCacheStoreIndex store_index) {
  CHECK(!is_initialized_) << "KVCacheStore is already initialized.";
  CHECK(!config.model_id.empty())
      << "KVCacheStore requires a target model identity.";
  CHECK_GT(config.tp_size, 0U);
  CHECK_LT(config.tp_rank, config.tp_size);
  CHECK_GT(config.cp_size, 0);
  CHECK_GE(config.cp_rank, 0);
  CHECK_LT(config.cp_rank, config.cp_size);
  CHECK_GE(config.kv_split_full_domain_size, config.cp_size);
  CHECK_EQ(config.kv_split_full_domain_size % config.cp_size, 0);
  const int64_t workers_per_cp =
      static_cast<int64_t>(config.kv_split_full_domain_size) / config.cp_size;
  CHECK(static_cast<int64_t>(config.tp_size) == workers_per_cp ||
        config.tp_size ==
            static_cast<uint32_t>(config.kv_split_full_domain_size))
      << "Store TP ranks must either repeat within each CP rank or span the "
         "full DP-local domain.";
  CHECK_GE(config.kv_split_size, 1);
  CHECK_GE(config.kv_split_rank, 0);
  CHECK_LT(config.kv_split_rank, config.kv_split_size);
  CHECK(kv_split_fits_cp_topology(
            config.cp_size, workers_per_cp, config.kv_split_size) ||
        kv_split_spans_cp_tp(
            config.cp_size, workers_per_cp, config.kv_split_size))
      << "kv_split_size must divide cp_size, fit the TP group when cp_size is "
         "1, or span the full CP x TP domain.";
  config_ = config;
  initialize_store_index(std::move(store_index));

  const std::optional<std::string> device_names =
      get_store_device_names(config_);
  if (config_.protocol == "rdma") {
    LOG(INFO) << "Mooncake RDMA device_names: "
              << device_names.value_or("auto-discover");
  } else if (!config_.rdma_devices.empty()) {
    LOG(WARNING) << "Ignoring store_rdma_devices for Store protocol "
                 << config_.protocol << ".";
  }

  const std::optional<std::vector<StoreRegisteredRange>> ranges =
      collect_ranges();
  if (!ranges.has_value()) {
    LOG(ERROR) << "Failed to collect Mooncake Host tensor ranges.";
    return false;
  }
  MooncakeStoreBackendConfig backend_config;
  backend_config.localhost_name = config_.localhost_name;
  backend_config.protocol = config_.protocol;
  backend_config.rdma_devices = device_names.value_or("");
  backend_config.metadata_server = config_.metadata_server;
  backend_config.master_server_address = config_.master_server_address;
  backend_config.replica_num = config_.replica_num;
  backend_config.global_segment_size = config_.global_segment_size;
  auto backend = std::make_unique<MooncakeStoreBackend>();
  if (!backend->init(backend_config, *ranges)) {
    return false;
  }

  transport_ = std::move(backend);
  is_initialized_ = true;
  return true;
}

std::optional<std::string> KVCacheStore::get_store_device_names(
    const KVCacheStoreInitConfig& config) {
  if (config.protocol != "rdma" || config.rdma_devices.empty()) {
    return std::nullopt;
  }
  return config.rdma_devices;
}

KVCacheStore::~KVCacheStore() = default;

void KVCacheStore::initialize_store_index(HostCacheStoreIndex store_index) {
  CHECK(store_index_.empty()) << "KVCacheStore index is already initialized.";
  CHECK(!store_index.empty()) << "KVCacheStore requires Host caches.";
  for (auto& [block_type, entries] : store_index) {
    CHECK(!entries.empty()) << "KVCacheStore block type has no entries.";
    std::unordered_set<uint32_t> cache_handles;
    std::unordered_set<std::string> key_components;
    std::vector<StoreEntry>& store_entries = store_index_[block_type];
    store_entries.reserve(entries.size());
    max_entries_per_type_ = std::max(max_entries_per_type_, entries.size());
    for (HostCacheStoreEntry& entry : entries) {
      CHECK(!entry.groups.empty())
          << "KVCacheStore entry requires Host tensor groups.";
      CHECK(!entry.key_component.empty())
          << "KVCacheStore key component must not be empty.";
      CHECK(cache_handles.emplace(entry.cache_handle).second)
          << "Duplicate KVCacheStore cache handle for BlockType "
          << static_cast<int32_t>(block_type) << ".";
      CHECK(key_components.emplace(entry.key_component).second)
          << "Duplicate KVCacheStore key component for BlockType "
          << static_cast<int32_t>(block_type) << ": " << entry.key_component;
      const StoreTpLayout tp_layout = resolve_tp_layout(
          block_type, entry.enable_mla.value_or(config_.enable_mla));
      // LINEAR state is not KV-split even when the entry belongs to target.
      const bool is_split_cache =
          entry.is_target && block_type != BlockType::LINEAR;
      const bool put_owner =
          config_.canonical || is_put_owner(tp_layout, is_split_cache);
      std::vector<StorePlane> planes;
      std::vector<torch::Tensor> registration_tensors;
      int64_t host_blocks = -1;
      for (HostCacheStoreGroup& group : entry.groups) {
        const BlockTypeTensorMap& tensors = group.tensors;
        CHECK(!tensors.empty()) << "Host Store group has no tensors.";
        CHECK_EQ(group.logical_components.size(),
                 config_.canonical ? tensors.size() : 0U);
        planes.reserve(planes.size() +
                       tensors.size() *
                           std::max<size_t>(group.layer_ids.size(), 1));
        registration_tensors.reserve(registration_tensors.size() +
                                     tensors.size());
        for (const auto& [role, tensor] : tensors) {
          CHECK(tensor.defined() && tensor.is_cpu() && tensor.dim() > 1 &&
                tensor.is_contiguous());
          CHECK_GT(tensor.size(0), 0);
          if (host_blocks < 0) {
            host_blocks = tensor.size(0);
          } else {
            CHECK_EQ(host_blocks, tensor.size(0));
          }
          registration_tensors.emplace_back(tensor);
          if (config_.canonical) {
            auto& components = group.logical_components.at(role);
            CHECK(!components.empty());
            CHECK(!group.layer_ids.empty());
            CHECK_GT(tensor.dim(), 2);
            CHECK_EQ(tensor.size(1),
                     static_cast<int64_t>(group.layer_ids.size()));
            planes.emplace_back(StorePlane{group.layer_ids.front(),
                                           role,
                                           tensor,
                                           std::move(components),
                                           group.layer_ids});
            continue;
          }
          if (group.layer_ids.empty()) {
            planes.emplace_back(StorePlane{-1, role, tensor});
            continue;
          }
          CHECK_GT(tensor.dim(), 2);
          CHECK_EQ(tensor.size(1),
                   static_cast<int64_t>(group.layer_ids.size()));
          for (size_t slot = 0; slot < group.layer_ids.size(); ++slot) {
            CHECK_GE(group.layer_ids[slot], 0);
            const int64_t layer_slot = static_cast<int64_t>(slot);
            planes.emplace_back(StorePlane{
                group.layer_ids[slot], role, tensor.select(1, layer_slot)});
          }
        }
      }
      std::sort(planes.begin(),
                planes.end(),
                [](const StorePlane& lhs, const StorePlane& rhs) {
                  return std::tie(lhs.source_layer_id, lhs.role) <
                         std::tie(rhs.source_layer_id, rhs.role);
                });
      for (size_t index = 1; index < planes.size(); ++index) {
        CHECK(planes[index - 1].source_layer_id !=
                  planes[index].source_layer_id ||
              planes[index - 1].role != planes[index].role)
            << "Duplicate Store source-layer/role plane.";
      }
      std::string schema_hash =
          build_schema_hash(block_type, planes, tp_layout, entry.block_size);
      std::string key_prefix = build_key_prefix(entry.key_component,
                                                block_type,
                                                schema_hash,
                                                tp_layout,
                                                is_split_cache);
      uint64_t object_bytes = 0;
      for (const StorePlane& plane : planes) {
        object_bytes += plane.tensor.nbytes() / host_blocks;
      }
      LOG(INFO) << "[Mooncake][StoreLayout] component=" << entry.key_component
                << ", type=" << store_block_type_name(block_type)
                << ", block_tokens=" << entry.block_size
                << ", host_blocks=" << host_blocks
                << ", bytes_per_object=" << object_bytes
                << ", local_segment_bytes=" << config_.global_segment_size
                << ", key_prefix_hash=" << hash_string(key_prefix).to_hex();
      store_entries.emplace_back(StoreEntry{entry.cache_handle,
                                            std::move(entry.key_component),
                                            std::move(schema_hash),
                                            block_type,
                                            std::move(key_prefix),
                                            std::move(planes),
                                            std::move(registration_tensors),
                                            put_owner});
    }
  }
}

StoreTpLayout KVCacheStore::resolve_tp_layout(BlockType block_type,
                                              bool enable_mla) const {
  if (enable_mla && block_type == BlockType::KV) {
    return StoreTpLayout::TP_REPLICATED;
  }
  return StoreTpLayout::TP_SHARDED;
}

bool KVCacheStore::is_put_owner(StoreTpLayout tp_layout,
                                bool is_split_cache) const {
  const uint32_t domain_size =
      static_cast<uint32_t>(config_.kv_split_full_domain_size);
  const uint32_t workers_per_cp = domain_size / config_.cp_size;
  // Recover the DP-local physical rank even when Store TP spans the DP domain.
  const uint32_t rank =
      config_.cp_rank * workers_per_cp + config_.tp_rank % workers_per_cp;
  // Non-MLA needs a complete TP group in every split. MLA can split the
  // TP-replicated KV across cards of the same TP group (e.g. decode TP2/S2).
  const uint32_t tp_group_size =
      domain_size / (config_.enable_mla
                         ? config_.cp_size
                         : std::max(config_.cp_size, config_.kv_split_size));
  // Draft and Linear publish only the first complete TP group of split0.
  // Do not filter by target kv_split_rank: decode TP2/S2 needs both cards.
  if (!is_split_cache) {
    return rank < tp_group_size;
  }
  // Target MLA KV: first card of each split. Target non-MLA KV (and
  // TP-sharded auxiliary caches): every card of the first TP group per split.
  const uint32_t ranks_per_split = domain_size / config_.kv_split_size;
  const uint32_t owner_count =
      tp_layout == StoreTpLayout::TP_REPLICATED ? 1U : tp_group_size;
  return rank % ranks_per_split < owner_count;
}

std::string KVCacheStore::build_schema_hash(
    BlockType block_type,
    const std::vector<StorePlane>& planes,
    StoreTpLayout tp_layout,
    int64_t block_size) const {
  std::string cache_schema = config_.canonical ? "full-host-v1"
                             : tp_layout == StoreTpLayout::TP_REPLICATED
                                 ? "parallel=mla"
                                 : "tp=" + std::to_string(config_.tp_size);
  cache_schema.append("|type=");
  cache_schema.append(store_block_type_name(block_type));
  // The CP index write mode decides which physical pages of an INDEX
  // resource hold valid data (replicated persists every natural row;
  // sharded keeps only page 0 of each page group), so objects written
  // under different modes are not interchangeable even though the INDEX
  // tensors' shapes are identical. Key the modes apart, or an instance
  // reading replicated would score a sharded writer's stale peer pages as
  // valid with no error signal. The constructor wires the process's
  // declared mode (see hierarchy_kv_cache_transfer) into this config.
  cache_schema.append("|block_size=");
  cache_schema.append(std::to_string(block_size));
  if (config_.canonical) {
    CHECK_GT(config_.kv_split_size, 0);
    CHECK_LE(block_size,
             std::numeric_limits<int64_t>::max() / config_.kv_split_size);
    cache_schema.append("|slot_tokens=");
    cache_schema.append(std::to_string(block_size * config_.kv_split_size));
  }
  if (!config_.canonical) {
    cache_schema.append("|cp_index_write_mode=");
    cache_schema.append(std::to_string(config_.cp_index_write_mode));
  }
  for (const StorePlane& plane : planes) {
    const torch::Tensor& tensor = plane.tensor;
    CHECK(tensor[0].is_contiguous());
    cache_schema.append("|layer=");
    cache_schema.append(std::to_string(plane.source_layer_id));
    cache_schema.append(",role=");
    cache_schema.append(std::to_string(static_cast<int32_t>(plane.role)));
    cache_schema.append(",dtype=");
    cache_schema.append(
        std::to_string(static_cast<int32_t>(tensor.scalar_type())));
    cache_schema.append(",shape=");
    if (config_.canonical) {
      for (int64_t layer : plane.layer_ids) {
        append_key_field(cache_schema, std::to_string(layer));
      }
      for (int64_t dim : tensor.sizes().slice(2)) {
        cache_schema.append(std::to_string(dim));
        cache_schema.push_back('x');
      }
      for (const HostCacheLogicalComponent& part : plane.logical_components) {
        append_key_field(cache_schema, part.name);
        append_key_field(cache_schema, std::to_string(part.bytes));
      }
    } else {
      for (int64_t dim = 1; dim < tensor.dim(); ++dim) {
        cache_schema.append(std::to_string(tensor.size(dim)));
        cache_schema.push_back('x');
      }
    }
  }
  const XXH3Key schema_hash = hash_string(cache_schema);
  return std::string(reinterpret_cast<const char*>(schema_hash.data),
                     sizeof(schema_hash.data));
}

std::string KVCacheStore::build_key_prefix(const std::string& key_component,
                                           BlockType block_type,
                                           const std::string& schema_hash,
                                           StoreTpLayout tp_layout,
                                           bool is_split_cache) const {
  std::string prefix =
      config_.canonical ? "xllm-kv-full-host-v1:" : "xllm-kv-v5:";
  append_key_field(prefix, config_.model_id);
  append_key_field(prefix, key_component);
  if (config_.canonical) {
    append_key_field(prefix, store_block_type_name(block_type));
    append_key_field(prefix, schema_hash);
    return prefix;
  }
  if (tp_layout == StoreTpLayout::TP_REPLICATED) {
    prefix.append("mla:");
  } else {
    prefix.append(std::to_string(config_.tp_size));
    prefix.push_back(':');
    prefix.append(std::to_string(config_.tp_rank));
    prefix.push_back(':');
  }
  prefix.append(std::to_string(config_.kv_split_size));
  prefix.push_back(':');
  // Draft and LINEAR caches are TP-sharded but not KV-split. Every split
  // rank addresses the canonical split-0 object for its TP shard.
  prefix.append(std::to_string(is_split_cache ? config_.kv_split_rank : 0));
  prefix.push_back(':');
  prefix.append(store_block_type_name(block_type));
  prefix.push_back(':');
  prefix.append(schema_hash);
  return prefix;
}

std::string KVCacheStore::build_key(const StoreEntry& entry,
                                    const BlockTransferInfo& block_info) const {
  CHECK(entry.block_type == block_info.block_type);
  std::string key = entry.key_prefix;
  key.append(reinterpret_cast<const char*>(block_info.hash_key),
             XXH3_128BITS_HASH_VALUE_LEN);
  return key;
}

std::vector<KVCacheStore::PhysicalRequest> KVCacheStore::build_requests(
    Slice<BlockTransferInfo>& block_transfer_info) const {
  std::vector<PhysicalRequest> requests;
  requests.reserve(block_transfer_info.size() * max_entries_per_type_);
  for (size_t logical_index = 0; logical_index < block_transfer_info.size();
       ++logical_index) {
    const BlockTransferInfo& block_info = block_transfer_info[logical_index];
    const auto entries_it = store_index_.find(block_info.block_type);
    if (entries_it == store_index_.end()) {
      LOG(ERROR) << "KVCacheStore has no entry for BlockType "
                 << static_cast<int32_t>(block_info.block_type) << ".";
      continue;
    }
    for (const StoreEntry& entry : entries_it->second) {
      requests.emplace_back(
          PhysicalRequest{logical_index, &entry, build_key(entry, block_info)});
    }
  }
  return requests;
}

std::vector<KVCacheStore::RequestGroup> KVCacheStore::group_requests(
    const std::vector<PhysicalRequest>& requests) {
  std::vector<RequestGroup> groups;
  groups.reserve(requests.size());
  std::unordered_map<std::string, size_t> group_indices;
  group_indices.reserve(requests.size());
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const PhysicalRequest& request = requests[request_index];
    const auto [group_it, inserted] =
        group_indices.emplace(request.key, groups.size());
    if (inserted) {
      groups.emplace_back(RequestGroup{request.key, {}});
    }
    groups[group_it->second].request_indices.emplace_back(request_index);
  }
  return groups;
}

KVCacheStore::GroupedRequests KVCacheStore::build_grouped_requests(
    Slice<BlockTransferInfo>& block_transfer_info) const {
  GroupedRequests grouped;
  grouped.requests = build_requests(block_transfer_info);
  grouped.groups = group_requests(grouped.requests);
  return grouped;
}

std::vector<uint8_t> KVCacheStore::aggregate_results(
    size_t logical_count,
    const std::vector<PhysicalRequest>& requests,
    const std::vector<uint8_t>& physical_results) {
  std::vector<uint32_t> required_counts(logical_count, 0);
  std::vector<uint32_t> success_counts(logical_count, 0);
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const size_t logical_index = requests[request_index].logical_index;
    CHECK_LT(logical_index, logical_count);
    ++required_counts[logical_index];
    if (request_index < physical_results.size() &&
        physical_results[request_index] != 0) {
      ++success_counts[logical_index];
    }
  }

  std::vector<uint8_t> logical_results(logical_count, /*value=*/0);
  for (size_t logical_index = 0; logical_index < logical_count;
       ++logical_index) {
    if (required_counts[logical_index] > 0 &&
        required_counts[logical_index] == success_counts[logical_index]) {
      logical_results[logical_index] = 1;
    }
  }
  return logical_results;
}

uint32_t KVCacheStore::batch_put(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_ || block_transfer_info.empty()) {
    return 0;
  }
  const GroupedRequests grouped = build_grouped_requests(block_transfer_info);
  const std::vector<PhysicalRequest>& requests = grouped.requests;
  const std::vector<RequestGroup>& groups = grouped.groups;
  if (groups.empty()) {
    return 0;
  }

  std::vector<uint8_t> physical_results(requests.size(), /*value=*/0);
  std::vector<std::string> put_keys;
  std::vector<MultiBuffer> put_buffers;
  std::vector<size_t> put_group_indices;
  put_keys.reserve(groups.size());
  put_buffers.reserve(groups.size());
  put_group_indices.reserve(groups.size());
  for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
    const RequestGroup& group = groups[group_index];
    const PhysicalRequest& request = requests[group.request_indices.front()];
    if (!request.entry->is_put_owner) {
      for (size_t request_index : group.request_indices) {
        physical_results[request_index] = 1;
      }
      continue;
    }
    const std::optional<MultiBuffer> buffer = build_multi_buffer(
        *request.entry,
        block_transfer_info[request.logical_index].dst_block_id);
    if (!buffer.has_value()) {
      continue;
    }
    put_keys.emplace_back(group.key);
    put_buffers.emplace_back(*buffer);
    put_group_indices.emplace_back(group_index);
  }

  if (!put_keys.empty() && transport_ != nullptr) {
    const std::vector<uint8_t> results =
        transport_->batch_put(put_keys, put_buffers);
    CHECK_EQ(results.size(), put_keys.size());
    for (size_t result_index = 0; result_index < put_group_indices.size();
         ++result_index) {
      if (results[result_index] == 0) {
        continue;
      }
      for (size_t request_index :
           groups[put_group_indices[result_index]].request_indices) {
        physical_results[request_index] = 1;
      }
    }
  }

  const std::vector<uint8_t> logical_results =
      aggregate_results(block_transfer_info.size(), requests, physical_results);
  return static_cast<uint32_t>(std::count(
      logical_results.begin(), logical_results.end(), static_cast<uint8_t>(1)));
}

uint32_t KVCacheStore::batch_get(
    Slice<BlockTransferInfo>& block_transfer_info) {
  const std::vector<uint8_t> statuses =
      batch_get_with_status(block_transfer_info);
  return static_cast<uint32_t>(
      std::count(statuses.begin(), statuses.end(), static_cast<uint8_t>(1)));
}

std::vector<uint8_t> KVCacheStore::batch_get_with_status(
    Slice<BlockTransferInfo>& block_transfer_info,
    StoreGetStats* stats) {
  std::vector<uint8_t> statuses(block_transfer_info.size(), /*value=*/0);
  if (!is_initialized_ || block_transfer_info.empty()) {
    return statuses;
  }

  const std::vector<PhysicalRequest> requests =
      build_requests(block_transfer_info);
  if (requests.empty()) {
    return statuses;
  }

  std::unordered_set<std::string> unique_keys;
  unique_keys.reserve(requests.size());
  for (const PhysicalRequest& request : requests) {
    if (!unique_keys.emplace(request.key).second) {
      LOG(ERROR) << "Duplicate KVCacheStore BatchGet key in one request.";
      return statuses;
    }
  }

  std::vector<MooncakeReplicaTier> tiers;
  if (stats != nullptr && transport_ != nullptr) {
    std::vector<std::string> keys;
    keys.reserve(requests.size());
    for (const PhysicalRequest& request : requests) {
      keys.emplace_back(request.key);
    }
    const Timer tier_timer;
    tiers = transport_->batch_query_tiers(keys);
    CHECK_EQ(tiers.size(), keys.size());
    stats->tier_query_us +=
        static_cast<uint64_t>(tier_timer.elapsed_microseconds());
  }

  std::vector<uint8_t> physical_results(requests.size(), /*value=*/0);
  std::vector<std::string> get_keys;
  std::vector<MultiBuffer> get_buffers;
  std::vector<size_t> get_request_indices;
  get_keys.reserve(requests.size());
  get_buffers.reserve(requests.size());
  get_request_indices.reserve(requests.size());
  for (size_t request_index = 0; request_index < requests.size();
       ++request_index) {
    const PhysicalRequest& request = requests[request_index];
    std::optional<MultiBuffer> buffer = build_multi_buffer(
        *request.entry,
        block_transfer_info[request.logical_index].dst_block_id);
    if (!buffer.has_value()) {
      continue;
    }
    get_keys.emplace_back(request.key);
    get_buffers.emplace_back(std::move(*buffer));
    get_request_indices.emplace_back(request_index);
  }
  if (!get_keys.empty() && transport_ != nullptr) {
    const std::vector<uint8_t> results =
        transport_->batch_get(get_keys, get_buffers);
    CHECK_EQ(results.size(), get_keys.size());
    for (size_t index = 0; index < get_request_indices.size(); ++index) {
      const size_t request_index = get_request_indices[index];
      physical_results[request_index] = results[index] != 0;
      if (physical_results[request_index] == 0) {
        continue;
      }
      if (stats == nullptr) {
        continue;
      }
      const MultiBuffer& buffer = get_buffers[index];
      const uint64_t bytes = std::accumulate(
          buffer.sizes.begin(), buffer.sizes.end(), static_cast<uint64_t>(0));
      record_get(tiers[request_index], bytes, stats);
    }
  }
  return aggregate_results(
      block_transfer_info.size(), requests, physical_results);
}

std::vector<uint8_t> KVCacheStore::batch_exist(
    Slice<BlockTransferInfo>& block_transfer_info) {
  if (!is_initialized_ || block_transfer_info.empty() ||
      transport_ == nullptr) {
    return std::vector<uint8_t>(block_transfer_info.size(), /*value=*/0);
  }
  const std::vector<PhysicalRequest> requests =
      build_requests(block_transfer_info);
  std::vector<std::string> keys;
  keys.reserve(requests.size());
  for (const PhysicalRequest& request : requests) {
    keys.emplace_back(request.key);
  }
  const std::vector<MooncakeReplicaTier> tiers =
      transport_->batch_query_tiers(keys);
  CHECK_EQ(tiers.size(), requests.size());
  return aggregate_results(
      block_transfer_info.size(), requests, present_objects(tiers));
}

std::vector<uint8_t> KVCacheStore::present_objects(
    const std::vector<MooncakeReplicaTier>& tiers) {
  std::vector<uint8_t> present;
  present.reserve(tiers.size());
  for (const MooncakeReplicaTier tier : tiers) {
    present.emplace_back(tier != MooncakeReplicaTier::MISSING ? 1 : 0);
  }
  return present;
}

void KVCacheStore::record_get(MooncakeReplicaTier tier,
                              uint64_t bytes,
                              StoreGetStats* stats) {
  CHECK(stats != nullptr);
  stats->read_bytes += bytes;
  switch (tier) {
    case MooncakeReplicaTier::MEMORY:
      ++stats->memory_objects;
      stats->memory_bytes += bytes;
      break;
    case MooncakeReplicaTier::DISK:
      ++stats->disk_objects;
      stats->disk_bytes += bytes;
      break;
    case MooncakeReplicaTier::MISSING:
      break;
  }
}

std::optional<MultiBuffer> KVCacheStore::build_multi_buffer(
    const StoreEntry& entry,
    int32_t block_id) const {
  if (entry.planes.empty()) {
    LOG(ERROR) << "Missing Host cache for BlockType "
               << static_cast<int32_t>(entry.block_type);
    return std::nullopt;
  }

  MultiBuffer buffer;
  buffer.addresses.reserve(entry.planes.size());
  buffer.sizes.reserve(entry.planes.size());
  for (const StorePlane& plane : entry.planes) {
    const torch::Tensor& tensor = plane.tensor;
    if (block_id < 0 || block_id >= tensor.size(0)) {
      LOG(ERROR) << "Invalid Host cache block id=" << block_id;
      return std::nullopt;
    }
    torch::Tensor block = tensor[block_id];
    if (!block.is_contiguous() || block.numel() <= 0 ||
        static_cast<uint64_t>(block.numel()) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(block.element_size())) {
      LOG(ERROR) << "Invalid Host cache tensor for BlockType "
                 << static_cast<int32_t>(entry.block_type);
      return std::nullopt;
    }
    buffer.addresses.emplace_back(block.data_ptr());
    buffer.sizes.emplace_back(static_cast<size_t>(block.numel()) *
                              static_cast<size_t>(block.element_size()));
  }
  return buffer;
}

std::optional<std::vector<StoreRegisteredRange>> KVCacheStore::collect_ranges()
    const {
  std::vector<StoreRegisteredRange> ranges;
  for (const auto& [block_type, entries] : store_index_) {
    for (const StoreEntry& entry : entries) {
      for (const torch::Tensor& tensor : entry.registration_tensors) {
        if (!tensor.defined() || !tensor.is_contiguous() ||
            tensor.numel() <= 0 ||
            static_cast<uint64_t>(tensor.numel()) >
                std::numeric_limits<size_t>::max() /
                    static_cast<size_t>(tensor.element_size())) {
          LOG(ERROR) << "Invalid Host tensor registration range.";
          return std::nullopt;
        }
        ranges.emplace_back(StoreRegisteredRange{
            tensor.data_ptr(),
            static_cast<size_t>(tensor.numel()) *
                static_cast<size_t>(tensor.element_size())});
      }
    }
  }
  return ranges;
}

}  // namespace xllm
