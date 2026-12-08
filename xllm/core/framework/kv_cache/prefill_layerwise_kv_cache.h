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

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "platform/batch_memcpy.h"
#include "platform/layer_synchronizer.h"

namespace xllm {

struct BlockTransferInfo;
struct HostBackedKVRestore;
struct ModelInputParams;
class ProcessGroup;
class ThreadPool;

class PrefillLayerwiseHostPool final {
 public:
  explicit PrefillLayerwiseHostPool(ProcessGroup* process_group);
  ~PrefillLayerwiseHostPool();

 private:
  friend class PrefillLayerwiseKVCache;
  class Mapping;
  struct BatchState;
  struct RestoreDependencies {
    uint64_t read = 0;
    uint64_t write = 0;
    uint64_t resident = 0;
    uint64_t buffer = 0;
  };

  void initialize(const std::vector<KVCache>& device_caches,
                  int64_t host_memory_bytes,
                  int32_t kv_split_rank,
                  bool enable_host_restore);
  void initialize_batch_state();
  bool shared() const { return rank_count_ > 1; }
  bool is_writer(int64_t layer) const;
  bool enter(uint64_t batch_id,
             const std::vector<int64_t>& read_blocks,
             const std::vector<int64_t>& write_blocks,
             bool valid);
  bool read_complete(int64_t layer);
  void register_restore(uint64_t batch_id,
                        const std::vector<BlockTransferInfo>& transfers);
  void publish_restore_layer(uint64_t batch_id, int64_t layer);
  void complete_restore(uint64_t batch_id);
  RestoreDependencies restore_dependencies(
      const std::vector<int64_t>& read_blocks,
      const std::vector<int64_t>& write_blocks,
      const std::vector<int64_t>& resident_blocks,
      const std::vector<int64_t>* buffer_blocks) const;
  bool restore_ready(uint64_t batch_id, int64_t layer, bool wait) const;
  void wait_for_restore_completion(uint64_t batch_id) const;
  void leave();
  void fail();

  int32_t rank_count_ = 1;
  int32_t local_rank_ = 0;
  ProcessGroup* const process_group_;
  std::vector<KVCache> caches_;
  int64_t bytes_ = 0;
  int64_t layers_ = 0;
  int64_t blocks_ = 0;
  std::shared_ptr<Mapping> mapping_;
  BatchState* batch_ = nullptr;
  std::unique_ptr<BatchState> local_batch_;
  std::vector<uint64_t> local_restore_blocks_;
  uint64_t* restore_blocks_ = nullptr;
};

class PrefillLayerwiseKVCache final : public LayerSynchronizer {
 public:
  PrefillLayerwiseKVCache(const KVCacheShape& shape,
                          const KVCacheCreateOptions& options,
                          int32_t num_buffers,
                          int64_t host_memory_bytes,
                          std::vector<KVCache>& device_caches,
                          ProcessGroup* host_group = nullptr,
                          int32_t kv_split_size = 1,
                          int32_t kv_split_rank = 0,
                          bool enable_host_restore = false);
  ~PrefillLayerwiseKVCache() override;

  // Validate all block ids before changing cache state. Blocks use the same
  // logical ids as the scheduler's Device pool. Reads cover every block that
  // holds prefix tokens, including a partially written boundary block; blocks
  // written only by this batch are not loaded. `write_blocks` lists the blocks
  // whose current-batch rows are saved back to Host.
  bool begin(std::vector<int64_t> read_blocks,
             std::vector<int64_t> write_blocks,
             const Stream* compute_stream,
             bool expect_push = false);
  bool begin(const ModelInputParams& params,
             int64_t block_size,
             const Stream* compute_stream,
             bool expect_push = false);
  // Every forward rank votes before model/PUSH execution. An empty DP shard
  // participates in the vote without starting a local KV batch. A peer
  // rejection cancels scratch preparation and retains usable Host data.
  bool begin(const ModelInputParams& params,
             int64_t block_size,
             const Stream* compute_stream,
             bool expect_push,
             ProcessGroup* preparation_group,
             bool empty_shard = false);
  void register_host_restore(uint64_t batch_id,
                             const std::vector<BlockTransferInfo>& transfers);
  void publish_host_restore_layer(uint64_t batch_id, int64_t layer);
  // Retire a rejected restore in the same FIFO as accepted restores.
  void complete_host_restore(uint64_t batch_id);
  void fail_host_restore();
  void notify_push_completion(std::optional<int64_t> layer, bool safe_to_reuse);
  bool finish();
  bool synchronize_layer(int64_t layer_index) override;
  bool record_stream(int64_t layer_index, Stream* stream) override;
  void abort() override;
  uint32_t size() const override;

  const std::vector<KVCache>& host_caches() const { return host_pool_.caches_; }
  bool owns_host_pool_restore() const { return host_pool_.local_rank_ == 0; }
  int64_t device_bytes() const { return device_bytes_; }
  int64_t host_bytes() const { return host_pool_.bytes_; }

 private:
  struct InitialHostLoadPlan;

  bool prepare(std::vector<int64_t> read_blocks,
               std::vector<int64_t> write_blocks,
               const Stream* compute_stream,
               bool expect_push,
               const ModelInputParams* params,
               bool metadata_valid);
  void require_usable() const;
  bool plan_direct_load(const HostBackedKVRestore& direct,
                        InitialHostLoadPlan& plan) const;
  bool load_initial_layer(int64_t layer_index, const InitialHostLoadPlan& plan);
  bool load_layer(int64_t layer_index);
  bool save_layer(int64_t layer_index);
  bool save_layer_to_host(int64_t layer_index, const StreamEventPtr& computed);
  bool copy_layer(int64_t layer_index,
                  bool load,
                  const std::vector<int64_t>& blocks,
                  const InitialHostLoadPlan* direct = nullptr);
  bool push_layer_complete(int64_t layer_index);
  bool wait_push_completion(std::optional<int64_t> layer);
  void cancel_preparation();
  void leave_host_batch();
  bool drain();

  std::vector<KVCache>* device_caches_;
  PrefillLayerwiseHostPool host_pool_;
  const int32_t kv_split_size_;
  int32_t num_buffers_;
  int64_t block_count_;
  int64_t device_bytes_ = 0;
  std::unique_ptr<BatchMemcpy> batch_memcpy_;
  std::unique_ptr<Stream> load_stream_;
  std::unique_ptr<Stream> save_stream_;
  std::unique_ptr<ThreadPool> copy_workers_;
  const Stream* compute_stream_ = nullptr;
  std::vector<std::shared_future<bool>> load_ready_;
  std::vector<std::shared_future<bool>> save_ready_;
  std::vector<int64_t> read_blocks_;
  std::vector<int64_t> write_blocks_;
  std::mutex resident_mutex_;
  std::vector<char> resident_valid_;
  int64_t current_layer_ = -1;
  int64_t next_load_layer_ = 0;
  uint64_t restore_batch_id_ = 0;
  uint64_t read_restore_dependency_ = 0;
  uint64_t write_restore_dependency_ = 0;
  bool in_host_batch_ = false;
  bool host_read_write_overlap_ = false;
  bool active_ = false;
  std::atomic<bool> failed_{false};
  std::mutex push_mutex_;
  std::condition_variable push_cv_;
  std::vector<char> push_completed_layers_;
  bool expect_push_ = false;
  bool push_finished_ = true;
};

}  // namespace xllm
