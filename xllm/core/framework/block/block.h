/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <openssl/sha.h>
#include <string.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include "util/hash_util.h"
#include "util/slice.h"

namespace xllm {

class BlockManager;

// Identity of a KV block's cache role inside a sequence's KVCacheState. Used as
// the key of the per-sequence block map: the legacy flat attention KV lives
// under KV; models with a window also use SWA. EMBEDDING and LINEAR
// are per-sequence single-resource slots (one block per sequence): EMBEDDING
// backs the spec-decode embedding-row id, LINEAR backs the GDN recurrent state
// (its slot id also indexes the conv/ssm KV tensors, which are tagged as the
// LINEAR cache group). A block carries no type identity itself; the owning
// BlockManager decides which key to store it under when it fills the state.
// Serialized numeric identities are stable across RPC and persisted Store
// keys. Never renumber or reuse retired values. Legacy C* identities remain
// in worker.proto for schema compatibility, not as local storage roles.
// Retired: 2 (C4), 3 (C128), 6 (C1), 7 (C2), 8 (COMPRESSED_KV).
enum class BlockType : int8_t {
  KV = 0,         // token cache; model tensors share this resource
  SWA = 1,        // sliding-window token cache
  EMBEDDING = 4,  // per-sequence spec-decode embedding-row slot, queried via
                  // last_block_id(BlockType::EMBEDDING). Value kept at 4
                  // for proto BlockType wire compatibility.
  LINEAR = 5,     // per-sequence linear-state (GDN recurrent) live slot, drawn
                  // from LinearStateBlockManager; queried via
                  // last_block_id(BlockType::LINEAR). Also the cache
                  // group for the conv/ssm recurrent-state KV tensors.
};

// Stable cache-group identity used by PD transfer. BlockType remains a local
// storage key; the serialized group id is intentionally opaque to transfer
// backends.
inline constexpr int32_t cache_group_id(BlockType type) {
  return static_cast<int32_t>(type);
}

// KV-split widens one source-side logical block across multiple destination
// blocks. This applies to ordinary KV and every grouped attention-cache pool,
// but not to the sequence-scoped embedding or recurrent-state slots.
inline constexpr bool is_kv_split_cache_block_type(BlockType type) {
  switch (type) {
    case BlockType::KV:
    case BlockType::SWA:
      return true;
    case BlockType::EMBEDDING:
    case BlockType::LINEAR:
      return false;
  }
  return false;
}

inline constexpr bool is_prefetch_gate_block_type(BlockType type) {
  switch (type) {
    case BlockType::KV:
      return true;
    case BlockType::SWA:
    case BlockType::EMBEDDING:
    case BlockType::LINEAR:
      return false;
  }
  return false;
}

// Canonical lowercase label for a block type, used as a monitoring-series key.
// Declared beside the enum so every exporter shares one spelling.
const char* block_type_label(BlockType type);

inline constexpr std::optional<BlockType> block_type_from_cache_group_id(
    int32_t group_id) {
  switch (group_id) {
    case cache_group_id(BlockType::KV):
      return BlockType::KV;
    case cache_group_id(BlockType::SWA):
      return BlockType::SWA;
    case cache_group_id(BlockType::EMBEDDING):
      return BlockType::EMBEDDING;
    case cache_group_id(BlockType::LINEAR):
      return BlockType::LINEAR;
    default:
      return std::nullopt;
  }
}

class Block final {
 public:
  ~Block();

  Block() = default;
  enum class Placeholder : uint8_t { INVALID, VALID };
  explicit Block(Placeholder placeholder);
  Block(int32_t id, BlockManager* allocator);

  Block(const Block& other);
  Block& operator=(const Block& other);

  Block(Block&& other) noexcept;
  Block& operator=(Block&& other) noexcept;

  // get the block id
  constexpr int32_t id() const { return id_; }

  // get the block size
  constexpr uint32_t size() const { return size_; }

  // Aliases share one reference count; moved-from and uncounted blocks return
  // 0. Padding retains its sole counter after clearing the manager; copies do
  // not share that counter.
  uint32_t ref_count() const {
    return ref_count_ == nullptr ? 0
                                 : ref_count_->load(std::memory_order_acquire);
  }

  // All aliases, including inflight keepalives, count as sharing. This check
  // does not grant exclusive write access.
  bool is_shared() const { return ref_count() > 1; }

  // Valid when this alias still owns an id. A manager-less block can be valid
  // without a refcount. Move clears the id.
  bool is_valid() const { return id_ >= 0; }

  // owner manager that allocated this block.
  BlockManager* manager() const { return manager_; }

  // Reassign this block's owning manager. Used by the concurrency wrapper to
  // route Block dtor -> free() through the wrapper lock. The shared refcount
  // stays with this alias; do not use this to move a block onto another leaf.
  void set_manager(BlockManager* manager) { manager_ = manager; }

  // NOTE: Below block `hash_value_` is used for prefix cache and
  // for recording the hash value of the current block and previous blocks.
  // hash_value_ = Hash(current_block, Hash(pre_block)).
  const uint8_t* get_immutable_hash_value() const { return hash_value_; }
  uint8_t* get_mutable_hash_value() { return hash_value_; }

  void set_hash_value(const uint8_t* hash_value) {
    memcpy(hash_value_, hash_value, XXH3_128BITS_HASH_VALUE_LEN);
  }

  constexpr uint32_t get_hash_value_len() const {
    return XXH3_128BITS_HASH_VALUE_LEN;
  }

 private:
  // Asks the manager to fetch_add the shared count. A null manager has no
  // shared counter and returns without touching one.
  void inc_ref_count();

  // Asks the manager to fetch_sub the shared count, then deletes the atomic
  // when this alias was the last one. A null manager returns immediately.
  void dec_ref_count();

  // With a manager, free() reads this alias and calls dec_ref_count() before
  // returning. The concurrent wrapper holds its lock across that whole call.
  // The padding block has no manager and does not enter free().
  void release();

  friend class BlockManagerImpl;

  // block id
  int32_t id_ = -1;

  // block size
  uint32_t size_ = 0;

  // reference count, shared across Block aliases of the same physical block.
  // Atomic because aliases are copied and destroyed across threads.
  std::atomic<uint32_t>* ref_count_ = nullptr;

  // manager that manages this block
  BlockManager* manager_ = nullptr;

  uint8_t hash_value_[XXH3_128BITS_HASH_VALUE_LEN];
};

}  // namespace xllm
