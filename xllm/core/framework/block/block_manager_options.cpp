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

#include "core/framework/block/block_manager_options.h"

#include <glog/logging.h>

#include <algorithm>

#include "core/framework/config/scheduler_config.h"

namespace xllm {

void normalize_pool_options(BlockManagerOptions* options) {
  CHECK(options != nullptr);
  const auto kv_it = options->block_pools().find(BlockType::KV);
  if (kv_it != options->block_pools().end() && kv_it->second > 0) {
    options->num_blocks(kv_it->second);
  }
}

BlockCounts resolve_block_pools(const BlockManagerOptions& options) {
  BlockCounts pools = options.block_pools();
  if (pools.empty()) {
    pools.emplace(BlockType::KV, options.num_blocks());
  }
  return pools;
}

BlockManagerOptions make_device_leaf_options(
    const BlockManagerOptions& pool_options,
    BlockType type,
    uint32_t num_blocks,
    bool enable_prefix_cache) {
  BlockManagerOptions opts = pool_options;
  opts.enable_prefix_cache(enable_prefix_cache).block_type(type);

  switch (type) {
    case BlockType::KV: {
      const uint32_t kv_num_blocks =
          num_blocks > 0 ? num_blocks : pool_options.num_blocks();
      CHECK_GT(kv_num_blocks, 0u) << "missing KV block count";
      CHECK_GT(opts.kv_block_size(), 0) << "kv_block_size must be positive";
      opts.num_blocks(kv_num_blocks);
      return opts;
    }
    case BlockType::SWA: {
      const int32_t swa_block_size = pool_options.swa_block_size();
      const uint32_t swa_blocks_per_seq = pool_options.swa_blocks_per_seq();
      const uint32_t sliding_window_size =
          std::max(pool_options.sliding_window_size(), 1u);
      CHECK_GT(swa_blocks_per_seq, 0u) << "swa_blocks_per_seq must be positive";
      CHECK_GT(pool_options.kv_block_size(), 0)
          << "kv_block_size must be positive";
      CHECK_GT(num_blocks, 0u)
          << "SWA block count must be provided by the KV cache estimator";
      CHECK_GT(swa_block_size, 0) << "swa_block_size must be positive";
      opts.num_blocks(num_blocks).sliding_window_size(sliding_window_size);
      return opts;
    }
    case BlockType::LINEAR: {
      const int32_t kv_block_size = pool_options.kv_block_size();
      CHECK_GT(num_blocks, 0u)
          << "LINEAR block count must be positive when LINEAR pool is set";
      CHECK_GT(kv_block_size, 0)
          << "kv_block_size must be positive for linear state";
      // Prefix cache matches on the KV block. Without it, one linear slot
      // covers the larger of the KV block and the prefill chunk.
      int32_t chunk_stride =
          SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
      if (chunk_stride <= 0) {
        chunk_stride = kv_block_size;
      }
      const int32_t default_stride =
          enable_prefix_cache ? kv_block_size
                              : std::max(kv_block_size, chunk_stride);
      const int32_t stride = pool_options.linear_checkpoint_stride() > 0
                                 ? pool_options.linear_checkpoint_stride()
                                 : default_stride;
      opts.num_blocks(num_blocks)
          .linear_checkpoint_stride(stride)
          .hash_block_size(pool_options.physical_kv_block_size());
      return opts;
    }
    default:
      LOG(FATAL) << "make_device_leaf_options: unsupported BlockType="
                 << static_cast<int32_t>(type);
  }
  return opts;
}

BlockManagerOptions make_host_leaf_options(
    const BlockManagerOptions& device_leaf_options,
    const BlockManagerOptions& pool_options,
    BlockType type,
    uint32_t num_blocks,
    bool has_state_checkpoint) {
  BlockManagerOptions host_options = device_leaf_options;
  host_options.num_blocks(num_blocks).block_type(type);
  if (!has_state_checkpoint) {
    // A KV-only prefix cannot restore a stateful model's recurrent state.
    host_options.enable_prefix_cache(false);
  }
  if (type == BlockType::LINEAR && host_options.instance_is_decode() &&
      pool_options.enable_host_offload()) {
    // Decode HBM deliberately does not probe LINEAR prefix cache, so its
    // checkpoint stride is max(KV block, chunk). The Host copy is the restore
    // source and must publish on the KV block grid.
    host_options.enable_prefix_cache(true);
  }
  if (type == BlockType::SWA && host_options.instance_is_decode() &&
      pool_options.enable_host_offload()) {
    host_options.enable_prefix_cache(true);
  }

  if (type == BlockType::KV) {
    // Host/Store KV operates at physical block_size (unfolded from kv_split).
    host_options.kv_block_size(pool_options.physical_kv_block_size());
  }

  if (type == BlockType::LINEAR) {
    // Keep LINEAR checkpoint stride on the folded HBM block grid while
    // deriving prefix hashes from the physical KV block chain so Store keys
    // match kv_split_size == 1 instances.
    host_options.linear_checkpoint_stride(pool_options.kv_block_size())
        .hash_block_size(pool_options.physical_kv_block_size())
        .num_speculative_tokens(pool_options.num_speculative_tokens());
  }
  return host_options;
}

}  // namespace xllm
