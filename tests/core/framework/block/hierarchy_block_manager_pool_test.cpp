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

#include "framework/block/hierarchy_block_manager_pool.h"

#include <folly/ScopeGuard.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/global_flags.h"
#include "common/metrics.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/util/env_var.h"
#include "core/util/hash_util.h"
#include "framework/batch/batch.h"
#include "framework/block/block_utils.h"
#include "framework/block/linear_state_block_manager.h"
#include "framework/config/scheduler_config.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/request/request.h"
#include "framework/request/sequence.h"
#include "framework/request/stopping_checker.h"
#include "framework/sampling/sampling_params.h"
#include "platform/platform.h"
#include "tests/core/framework/block/mm_test_utils.h"

namespace xllm {

// Peer that reaches inside HierarchyBlockManagerPool for verification of host
// leaf construction. The pool is heavy to spin up; we exercise the plumbing
// with an Engine stub set to nullptr because the constructor only touches the
// engine during allocate / transfer paths, not at build time.
class HierarchyPoolTestPeer final {
 public:
  static const std::vector<std::shared_ptr<CompositeBlockManager>>&
  host_block_managers(const HierarchyBlockManagerPool& pool) {
    return pool.host_block_managers_;
  }

  static const CompositeBlockManager::LeafMap& host_leaves(
      const HierarchyBlockManagerPool& pool,
      int32_t dp_rank = 0) {
    return pool.host_block_managers_[dp_rank]->leaf_entries();
  }

  static std::vector<BlockTransferInfo> pending_load_infos(
      const HierarchyBlockManagerPool& pool) {
    std::vector<BlockTransferInfo> infos;
    for (const auto& per_dp : pool.load_block_transfer_infos_) {
      const auto flat = per_dp.flatten();
      infos.insert(infos.end(), flat.begin(), flat.end());
    }
    return infos;
  }

  static std::vector<BlockTransferInfo> pending_load_infos(
      const HierarchyBlockManagerPool& pool,
      int32_t dp_rank) {
    return pool.load_block_transfer_infos_.at(dp_rank).flatten();
  }

  static const RoutedTransferBatch& pending_routed_load_batch(
      const HierarchyBlockManagerPool& pool,
      int32_t dp_rank = 0) {
    return pool.load_block_transfer_infos_.at(dp_rank);
  }

  static CompositeBlockManager* device_composite(
      HierarchyBlockManagerPool& pool) {
    return pool.block_managers_.front().get();
  }

  static void dispatch_pending_h2d(HierarchyBlockManagerPool& pool) {
    for (auto& per_dp : pool.load_block_transfer_infos_) {
      per_dp = {};
    }
  }

  static void collect_offload_pairs(HierarchyBlockManagerPool& pool,
                                    Sequence* sequence) {
    pool.collect_offload_pairs(sequence);
  }

  static void collect_load_block_transfer_infos(HierarchyBlockManagerPool& pool,
                                                Sequence* sequence) {
    pool.collect_load_block_transfer_infos(sequence);
  }

  static size_t pending_offload_pair_count(
      const HierarchyBlockManagerPool& pool) {
    size_t count = 0;
    for (const auto& queue : pool.offload_block_pair_queues_) {
      count += queue.size_approx();
    }
    return count;
  }

  static size_t pending_offload_pair_count(
      const HierarchyBlockManagerPool& pool,
      int32_t dp_rank) {
    return pool.offload_block_pair_queues_.at(dp_rank).size_approx();
  }

  static void release_pending_offload_pairs(HierarchyBlockManagerPool& pool) {
    for (auto& queue : pool.offload_block_pair_queues_) {
      std::shared_ptr<OffloadBlockPair> pair;
      while (queue.try_dequeue(pair)) {
        pair.reset();
      }
    }
  }

  static std::shared_ptr<OffloadBlockPair> take_pending_offload_pair(
      HierarchyBlockManagerPool& pool,
      int32_t dp_rank = 0) {
    std::shared_ptr<OffloadBlockPair> pair;
    pool.offload_block_pair_queues_.at(dp_rank).try_dequeue(pair);
    return pair;
  }

  // Decode that crosses a KV block also queues the completed KV block. Pull
  // the LINEAR pair out and put the other pairs back in their original order.
  static std::shared_ptr<OffloadBlockPair> take_linear_offload_pair(
      HierarchyBlockManagerPool& pool,
      int32_t dp_rank = 0) {
    std::vector<std::shared_ptr<OffloadBlockPair>> held;
    std::shared_ptr<OffloadBlockPair> linear_pair;
    std::shared_ptr<OffloadBlockPair> pair;
    while (pool.offload_block_pair_queues_.at(dp_rank).try_dequeue(pair)) {
      if (pair != nullptr && pair->block_type == BlockType::LINEAR &&
          linear_pair == nullptr) {
        linear_pair = std::move(pair);
        continue;
      }
      held.emplace_back(std::move(pair));
    }
    for (std::shared_ptr<OffloadBlockPair>& kept : held) {
      pool.offload_block_pair_queues_.at(dp_rank).enqueue(std::move(kept));
    }
    return linear_pair;
  }

  static void enqueue_offload_pair(HierarchyBlockManagerPool& pool,
                                   std::shared_ptr<OffloadBlockPair> pair,
                                   int32_t dp_rank = 0) {
    pool.offload_block_pair_queues_.at(dp_rank).enqueue(std::move(pair));
  }

  static std::set<std::pair<BlockType, std::string>> complete_offload_pairs(
      HierarchyBlockManagerPool& pool) {
    std::set<std::pair<BlockType, std::string>> stored_keys;
    std::map<BlockType, std::vector<Block>> host_blocks;
    std::vector<Block> device_blocks;
    const size_t pair_count = pending_offload_pair_count(pool);
    device_blocks.reserve(pair_count);
    std::shared_ptr<OffloadBlockPair> pair;
    while (pool.offload_block_pair_queues_.front().try_dequeue(pair)) {
      stored_keys.emplace(pair->block_type,
                          std::string(reinterpret_cast<const char*>(
                                          pair->dst.get_immutable_hash_value()),
                                      XXH3_128BITS_HASH_VALUE_LEN));
      auto [blocks, inserted] = host_blocks.try_emplace(pair->block_type);
      if (inserted) {
        blocks->second.reserve(pair_count);
      }
      blocks->second.emplace_back(std::move(pair->dst));
      device_blocks.emplace_back(std::move(pair->src));
      pair.reset();
    }
    device_blocks.clear();
    for (auto& [type, blocks] : host_blocks) {
      auto* leaf =
          pool.host_block_managers_.front()->leaf_entries().at(type).leaf.get();
      leaf->cache(blocks);
      blocks.clear();
    }
    return stored_keys;
  }
};

namespace {

struct CapturedTransfer {
  uint32_t dp_rank = 0;
  uint64_t batch_id = 0;
  std::vector<BlockTransferInfo> infos;
  std::vector<folly::Promise<uint32_t>> promises;
  std::vector<uint8_t> completed;
};

// The worker reports successful Host D2H even when the best-effort Store put
// fails. Model that boundary without requiring a Mooncake service or NPU.
class HostOffloadStoreResultEngine final : public Engine {
 public:
  ForwardOutput step(std::vector<Batch>& /*batches*/) override { return {}; }
  void update_last_step_result(std::vector<Batch>& /*batches*/) override {}
  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  HostTransferDispatch transfer_kv_blocks(
      uint32_t /*dp_rank*/,
      const RoutedTransferBatch& batch) override {
    const std::vector<BlockTransferInfo> infos = batch.flatten();
    uint32_t completed = 0;
    for (const BlockTransferInfo& info : infos) {
      const bool put = info.transfer_type == TransferType::H2G;
      if (put && info.block_type == BlockType::LINEAR) {
        ++linear_store_attempts_;
        if (store_available_) {
          ++linear_store_successes_;
        }
      }
      if (!put || store_available_) {
        ++completed;
      }
    }
    std::vector<folly::SemiFuture<uint32_t>> results;
    results.emplace_back(folly::makeSemiFuture(completed));
    return {1, std::move(results)};
  }

  void set_store_available() { store_available_ = true; }
  uint32_t linear_store_attempts() const { return linear_store_attempts_; }
  uint32_t linear_store_successes() const { return linear_store_successes_; }

 private:
  bool store_available_ = false;
  uint32_t linear_store_attempts_ = 0;
  uint32_t linear_store_successes_ = 0;
};

class FakePrefetchEngine final : public Engine {
 public:
  explicit FakePrefetchEngine(size_t worker_count,
                              int64_t timeout_ms = -1,
                              size_t batch_size = 2)
      : worker_count_(worker_count),
        timeout_ms_(timeout_ms),
        batch_size_(batch_size) {}

  ForwardOutput step(std::vector<Batch>& /*batch*/) override { return {}; }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {}

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) override {
    probe_dp_rank_ = dp_rank;
    ++probe_count_;
    probed_blocks_ = blocks;
    if (defer_probe_) {
      probe_promise_ = folly::Promise<std::vector<uint8_t>>();
      return probe_promise_->getSemiFuture();
    }
    if (probe_hits_override_.has_value()) {
      return folly::makeSemiFuture(*probe_hits_override_);
    }
    return folly::makeSemiFuture(std::vector<uint8_t>(blocks.size(), 1));
  }

  void set_probe_hits(std::vector<uint8_t> hits) {
    probe_hits_override_ = std::move(hits);
  }

  void set_defer_probe(bool defer) { defer_probe_ = defer; }

  void complete_probe(std::vector<uint8_t> hits) {
    CHECK(probe_promise_.has_value());
    auto p = std::move(*probe_promise_);
    probe_promise_.reset();
    p.setValue(std::move(hits));
  }

  void fail_probe(const std::string& error) {
    CHECK(probe_promise_.has_value());
    auto p = std::move(*probe_promise_);
    probe_promise_.reset();
    p.setException(std::runtime_error(error));
  }

  size_t probe_count() const { return probe_count_; }
  const std::vector<BlockTransferInfo>& probed_blocks() const {
    return probed_blocks_;
  }

  void prefetch_from_storage(
      uint32_t dp_rank,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override {
    CHECK(request != nullptr);
    dp_rank_ = dp_rank;
    ++request_count_;
    workers_ended_.assign(worker_count_, false);
    request_ = std::move(request);
    result_ = std::make_shared<PrefetchResult>(worker_count_,
                                               *request_,
                                               batch_size_,
                                               timeout_ms_,
                                               std::move(stop_requested),
                                               std::move(done));
  }

  uint32_t dp_rank() const { return dp_rank_; }

  const StoragePrefetchRequest& request() const { return *request_; }

  const std::shared_ptr<PrefetchResult>& result() const { return result_; }

  size_t request_count() const { return request_count_; }

  void finish_worker(size_t worker_index,
                     size_t hit_blocks,
                     bool worker_ok = true) {
    CHECK(result_ != nullptr);
    const size_t batch_size = result_->batch_wire_size();
    size_t remaining_hits = hit_blocks;
    for (size_t batch_index = 0;
         batch_index < request_->batch_count(batch_size);
         ++batch_index) {
      const size_t batch_blocks =
          request_->batch_block_count(batch_index, batch_size);
      const uint8_t batch_hits =
          static_cast<uint8_t>(std::min(remaining_hits, batch_blocks));
      const std::optional<PrefetchControl> control =
          result_->record_batch_result(worker_index, batch_hits);
      CHECK(control.has_value());
      remaining_hits -= batch_hits;
      if (*control == PrefetchControl::STOP) {
        break;
      }
    }
    CHECK_EQ(remaining_hits, 0u);
    auto current_result = result_;
    workers_ended_.at(worker_index) = true;
    current_result->mark_worker_ended(worker_index, worker_ok);
  }

  void drain_workers() {
    if (probe_promise_.has_value()) {
      auto p = std::move(*probe_promise_);
      probe_promise_.reset();
      p.setValue(std::vector<uint8_t>{});
    }
    while (result_ != nullptr) {
      auto current = std::move(result_);
      auto ended = workers_ended_;
      for (size_t index = 0; index < worker_count_; ++index) {
        if (!ended[index]) {
          ended[index] = true;
          current->mark_worker_ended(
              index, /*worker_ok=*/false, /*may_have_started=*/false);
        }
      }
    }
  }

  void transfer_kv_blocks(uint32_t dp_rank,
                          uint64_t batch_id,
                          const RoutedTransferBatch& batch) override {
    CapturedTransfer capture;
    capture.dp_rank = dp_rank;
    capture.batch_id = batch_id;
    capture.infos = batch.flatten();
    loads_.emplace_back(std::move(capture));
  }

  HostTransferDispatch transfer_kv_blocks(
      uint32_t dp_rank,
      const RoutedTransferBatch& batch) override {
    const std::vector<BlockTransferInfo> infos = batch.flatten();
    CHECK(!infos.empty());
    const bool put = infos.front().transfer_type == TransferType::H2G;
    auto& captures = put ? puts_ : offloads_;
    CapturedTransfer& capture = captures.emplace_back();
    capture.dp_rank = dp_rank;
    capture.infos = infos;
    const size_t targets = put && Platform::is_npu() ? 1 : worker_count_;
    const size_t result_count =
        put ? targets : offload_result_count_.value_or(targets);
    std::vector<folly::SemiFuture<uint32_t>> futures;
    futures.reserve(result_count);
    if (put ? !hold_puts_ : automatic_offload_) {
      for (size_t index = 0; index < result_count; ++index) {
        futures.emplace_back(
            folly::makeSemiFuture(static_cast<uint32_t>(infos.size())));
      }
    } else {
      capture.promises.resize(result_count);
      capture.completed.assign(result_count, 0);
      for (auto& promise : capture.promises) {
        futures.emplace_back(promise.getSemiFuture());
      }
    }
    return {targets, std::move(futures)};
  }

  void hold_offloads(size_t result_count) {
    automatic_offload_ = false;
    offload_result_count_ = result_count;
  }

  void hold_puts() { hold_puts_ = true; }

  void finish_put(size_t capture_index, uint32_t copied) {
    CapturedTransfer& capture = puts_.at(capture_index);
    for (size_t worker = 0; worker < capture.promises.size(); ++worker) {
      capture.completed[worker] = 1;
      capture.promises[worker].setValue(copied);
    }
  }

  void finish_offload_worker(size_t capture_index,
                             size_t worker_index,
                             std::optional<uint32_t> copied = std::nullopt,
                             bool exception = false) {
    CapturedTransfer& capture = offloads_.at(capture_index);
    capture.completed.at(worker_index) = 1;
    if (exception) {
      capture.promises.at(worker_index)
          .setException(folly::make_exception_wrapper<std::runtime_error>(
              "offload failed"));
    } else {
      capture.promises.at(worker_index)
          .setValue(
              copied.value_or(static_cast<uint32_t>(capture.infos.size())));
    }
  }

  void drain_offloads() {
    for (size_t capture = 0; capture < offloads_.size(); ++capture) {
      for (size_t worker = 0; worker < offloads_[capture].completed.size();
           ++worker) {
        if (!offloads_[capture].completed[worker]) {
          finish_offload_worker(capture, worker, /*copied=*/0);
        }
      }
    }
    for (size_t capture = 0; capture < puts_.size(); ++capture) {
      if (!puts_[capture].completed.empty() && !puts_[capture].completed[0]) {
        finish_put(capture, /*copied=*/0);
      }
    }
  }

  std::vector<CapturedTransfer> loads_;
  std::vector<CapturedTransfer> offloads_;
  std::vector<CapturedTransfer> puts_;

 private:
  bool automatic_offload_ = true;
  bool hold_puts_ = false;
  std::optional<size_t> offload_result_count_;
  size_t worker_count_ = 0;
  uint32_t probe_dp_rank_ = 0;
  size_t probe_count_ = 0;
  std::vector<BlockTransferInfo> probed_blocks_;
  std::optional<std::vector<uint8_t>> probe_hits_override_;
  bool defer_probe_ = false;
  std::optional<folly::Promise<std::vector<uint8_t>>> probe_promise_;
  int64_t timeout_ms_ = -1;
  size_t batch_size_ = 2;
  uint32_t dp_rank_ = 0;
  size_t request_count_ = 0;
  std::vector<bool> workers_ended_;
  std::shared_ptr<const StoragePrefetchRequest> request_;
  std::shared_ptr<PrefetchResult> result_;
};

constexpr size_t kUnitTokens = kDsv4FixedBlockSize;
constexpr uint32_t kBaseBlockSize = 128;

BlockManagerPool::Options make_flat_kv_options() {
  BlockManagerPool::Options opts;
  opts.num_blocks(64)
      .host_num_blocks(128)
      .kv_block_size(128)
      .enable_prefix_cache(true)
      .enable_host_offload(true);
  return opts;
}

BlockManagerPool::Options make_typed_cache_options() {
  constexpr uint32_t kWindow = 128;
  const uint32_t swa_blocks_per_seq =
      static_cast<uint32_t>(get_swa_blocks_per_seq(kWindow, kBaseBlockSize));

  BlockManagerPool::Options opts;
  opts.num_blocks(4096)
      .kv_block_size(kUnitTokens)
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .host_num_blocks_by_type({{BlockType::SWA, 512}, {BlockType::KV, 512}});
  opts.kv_block_size(static_cast<int32_t>(kUnitTokens));
  opts.block_pools()[BlockType::KV] = 4096;
  opts.swa_block_size(static_cast<int32_t>(kBaseBlockSize))
      .sliding_window_size(kWindow)
      .swa_blocks_per_seq(swa_blocks_per_seq);
  opts.block_pools()[BlockType::SWA] = 266;
  return opts;
}

Sequence make_test_sequence(size_t index,
                            const std::vector<int32_t>& prompt_token_ids,
                            bool enable_schedule_overlap = false,
                            const MMData& mm_data = MMData()) {
  // Sequence borrows these defaults for its entire lifetime.
  static RequestSamplingParam sampling_param;
  static StoppingChecker stopping_checker(/*max_generated_tokens=*/16,
                                          /*max_context_len=*/0,
                                          /*eos_token=*/-1,
                                          /*ignore_eos=*/false,
                                          /*stop_tokens=*/{},
                                          /*stop_sequences=*/{});
  SequenceParams seq_params;
  seq_params.seq_capacity =
      std::max<size_t>(32768, prompt_token_ids.size() + 16);
  seq_params.stopping_checker = &stopping_checker;
  seq_params.sampling_param = &sampling_param;
  seq_params.skip_special_tokens = true;
  seq_params.echo = false;
  seq_params.logprobs = false;
  seq_params.enable_schedule_overlap = enable_schedule_overlap;

  torch::Tensor input_embedding;
  IncrementalDecoder decoder("", 1, false, false);
  return Sequence(index,
                  prompt_token_ids,
                  input_embedding,
                  mm_data,
                  std::move(decoder),
                  seq_params);
}

std::shared_ptr<Request> make_test_request(
    const std::vector<int32_t>& prompt_token_ids,
    size_t best_of = 1,
    size_t generation_budget = 16,
    MMData mm_data = MMData()) {
  RequestSamplingParam sampling_param;
  SchedulerParam scheduler_param;
  StoppingChecker stopping_checker;
  stopping_checker.set_max_generated_tokens(generation_budget);
  stopping_checker.set_max_context_len(prompt_token_ids.size() +
                                       generation_budget);
  stopping_checker.set_ignore_eos(true);

  RequestState request_state("test",
                             prompt_token_ids,
                             sampling_param,
                             scheduler_param,
                             stopping_checker,
                             prompt_token_ids.size() + generation_budget,
                             /*n=*/best_of,
                             /*best_of=*/best_of,
                             /*logprobs=*/false,
                             /*stream=*/false,
                             /*echo=*/false,
                             /*skip_special_tokens=*/true,
                             /*enable_schedule_overlap=*/false,
                             /*output_func=*/nullptr,
                             /*outputs_func=*/nullptr);
  request_state.mm_data = std::move(mm_data);
  return std::make_shared<Request>("request",
                                   "x-request",
                                   "time",
                                   std::move(request_state),
                                   "service-request");
}

size_t count_valid_blocks(const Slice<Block>& blocks) {
  return static_cast<size_t>(
      std::count_if(blocks.begin(), blocks.end(), [](const Block& block) {
        return block.is_valid();
      }));
}

void shutdown_pool(HierarchyBlockManagerPool& pool,
                   FakePrefetchEngine& engine) {
  engine.drain_workers();
  engine.drain_offloads();
  // Consume any remaining staged descriptions through the normal public path.
  pool.transfer_blocks();
  engine.drain_offloads();
  pool.reset_prefix_cache();
}

void publish_host_prefix(HierarchyBlockManagerPool& pool,
                         FakePrefetchEngine& engine,
                         const std::vector<int32_t>& tokens,
                         int32_t dp_rank = 0,
                         size_t worker_count = 2) {
  auto request = make_test_request(tokens);
  request->sequences().front()->set_dp_rank(dp_rank);
  auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  while (!completed) {
    ASSERT_NE(engine.result(), nullptr);
    const size_t units = engine.request().blocks.size();
    for (size_t worker = 0; worker < worker_count; ++worker) {
      engine.finish_worker(worker, units);
    }
  }
  ASSERT_TRUE(completed);
}

void dispatch_loads(HierarchyBlockManagerPool& pool,
                    Sequence& sequence,
                    size_t dp_size = 1) {
  std::vector<Batch> batches(dp_size);
  batches.at(static_cast<size_t>(sequence.dp_rank())).add(&sequence);
  pool.transfer_blocks(batches);
}

using tests::make_image_mm_data;

BlockManagerPool::Options make_v41_options(uint32_t block_size = 256) {
  auto options = make_typed_cache_options();
  // Publish and probe hash each leaf with its own span. Keep SWA on the same
  // span as KV so a completed unit is visible to both leaves.
  options.kv_block_size(static_cast<int32_t>(block_size))
      .num_blocks(64)
      .enable_kvcache_store(true)
      .host_num_blocks_by_type({{BlockType::SWA, 128}, {BlockType::KV, 128}});
  options.kv_block_size(static_cast<int32_t>(block_size));
  options.block_pools()[BlockType::KV] = 64;
  options.swa_block_size(static_cast<int32_t>(block_size))
      .sliding_window_size(512)
      .swa_blocks_per_seq(512 / block_size);
  options.block_pools()[BlockType::SWA] = 266;
  return options;
}

size_t transfer_count(const FakePrefetchEngine& engine, BlockType type) {
  size_t count = 0;
  for (const auto& capture : engine.offloads_) {
    count += static_cast<size_t>(
        std::count_if(capture.infos.begin(),
                      capture.infos.end(),
                      [type](const BlockTransferInfo& info) {
                        return info.block_type == type;
                      }));
  }
  return count;
}

TEST(HierarchyBlockManagerPoolTest, V41TokenGroupsOffloadAndRestoreCommonUnit) {
  for (const uint32_t block_size : {128u, 256u}) {
    SCOPED_TRACE(block_size);
    const size_t unit = block_size;
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(make_v41_options(block_size), &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    const std::vector<int32_t> tokens(unit + 1, 83);
    Sequence source = make_test_sequence(0, tokens);
    ASSERT_TRUE(pool.allocate(&source, unit));
    source.kv_state().set_kv_cache_tokens_num(unit);
    pool.deallocate(&source);
    pool.transfer_blocks();
    ASSERT_EQ(engine.offloads_.size(), 1u);
    EXPECT_EQ(engine.offloads_.front().infos.size(), 2u);
    for (const auto& info : engine.offloads_.front().infos) {
      EXPECT_GT(info.src_block_id, 0);
      EXPECT_GT(info.dst_block_id, 0);
    }
    auto restored = make_test_request(tokens);
    bool completed = false;
    pool.prefetch_from_storage(
        restored, [&completed](std::shared_ptr<Request>) { completed = true; });
    auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
    ASSERT_TRUE(completed) << "completed offload must serve the Host prefix";
    EXPECT_EQ(engine.request_count(), 0u);
    Sequence& sequence = *restored->sequences().front();
    EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), unit);
    EXPECT_EQ(sequence.kv_cache_tokens_num(), unit);
  }
}

TEST(HierarchyBlockManagerPoolTest,
     DeepSeekV4HostPrefixCacheUsesImageIdentity) {
  for (const bool is_v41 : {false, true}) {
    SCOPED_TRACE(is_v41 ? "deepseek_v41" : "deepseek_v4");
    const uint32_t unit = is_v41 ? kDsv4FixedBlockSize : kUnitTokens;
    auto options = make_v41_options(unit);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });

    const std::vector<int32_t> tokens(unit + 1, 83);
    const MMData image = make_image_mm_data(
        /*offset=*/0,
        /*length=*/static_cast<int32_t>(unit),
        /*key_byte=*/3);
    Sequence source = make_test_sequence(0, tokens, false, image);
    ASSERT_TRUE(pool.allocate(&source, unit));
    source.kv_state().set_kv_cache_tokens_num(unit);
    pool.deallocate(&source);
    pool.transfer_blocks();
    ASSERT_FALSE(engine.offloads_.empty());

    // Force the following probes through Host rather than the still-warm HBM
    // prefix cache, as happens after the device copy is reclaimed.
    pool.BlockManagerPool::reset_prefix_cache();
    Sequence same_image = make_test_sequence(1, tokens, false, image);
    pool.allocate_shared(&same_image);
    EXPECT_EQ(same_image.host_kv_state().kv_cache_tokens_num(), unit);
    pool.deallocate(&same_image);

    const MMData different_image = make_image_mm_data(
        /*offset=*/0,
        /*length=*/static_cast<int32_t>(unit),
        /*key_byte=*/4);
    Sequence changed_image =
        make_test_sequence(2, tokens, false, different_image);
    pool.allocate_shared(&changed_image);
    EXPECT_EQ(changed_image.host_kv_state().kv_cache_tokens_num(), 0u);
    pool.deallocate(&changed_image);
  }
}

TEST(HierarchyBlockManagerPoolTest, V41NarrowWindowOffloadKeepsOnlyPromptTail) {
  auto options = make_v41_options();
  options.swa_block_size(128).sliding_window_size(128).swa_blocks_per_seq(1);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(641, 87);
  Sequence source = make_test_sequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&source, 512));
  source.kv_state().set_kv_cache_tokens_num(512);
  pool.deallocate(&source);
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 1u);
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 2u);
  auto restored = make_test_request(tokens);
  bool completed = false;
  pool.prefetch_from_storage(
      restored, [&completed](std::shared_ptr<Request>) { completed = true; });
  auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
  ASSERT_TRUE(completed);
  Sequence& sequence = *restored->sequences().front();
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 512u);
  const auto swa = sequence.host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(swa.size(), 4u);
  EXPECT_EQ(count_valid_blocks(swa), 1u);
  EXPECT_TRUE(swa.back().is_valid());
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 512u);
}

TEST(HierarchyBlockManagerPoolTest, V41DSparkOffloadsOnlyCommittedCheckpoints) {
  for (const size_t committed : {255u, 256u, 512u}) {
    SCOPED_TRACE(committed);
    auto options = make_v41_options();
    options.num_speculative_tokens(6);
    options.block_pools()[BlockType::EMBEDDING] = 4;
    options.sliding_window_size(128).swa_blocks_per_seq(1);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    Sequence source = make_test_sequence(0, std::vector<int32_t>(519, 31));
    ASSERT_TRUE(pool.allocate(&source, 519));
    source.kv_state().set_kv_cache_tokens_num(committed);
    pool.deallocate(&source);
    pool.transfer_blocks();
    const size_t units = committed / options.kv_block_size();
    EXPECT_EQ(transfer_count(engine, BlockType::KV), units);
    EXPECT_EQ(transfer_count(engine, BlockType::SWA),
              committed == 512u ? 1u : 0u);
  }
}

TEST(HierarchyBlockManagerPoolTest,
     AllocateSharedAdvertisesC128AlignedCopyUnits) {
  auto options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(2 * kUnitTokens + 1, 83);
  publish_host_prefix(pool, engine, tokens);
  Sequence sequence = make_test_sequence(0, tokens);
  pool.allocate_shared(&sequence);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  ASSERT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 2 * kUnitTokens);
  EXPECT_TRUE(engine.loads_.empty());
  EXPECT_EQ(sequence.kv_cache_tokens_num(), 2 * kUnitTokens);
  ASSERT_TRUE(pool.allocate(&sequence, 2 * kUnitTokens + 1));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2 * kUnitTokens);
  dispatch_loads(pool, sequence);
  ASSERT_EQ(engine.loads_.size(), 1u);
  size_t kv = 0;
  for (const auto& info : engine.loads_.front().infos) {
    EXPECT_EQ(info.transfer_type, TransferType::H2D);
    kv += info.block_type == BlockType::KV;
    EXPECT_GT(info.src_block_id, 0);
    EXPECT_GT(info.dst_block_id, 0);
    const auto host = sequence.host_kv_state().blocks(info.block_type);
    const auto device = sequence.kv_state().blocks(info.block_type);
    const auto source =
        std::find_if(host.begin(), host.end(), [&info](const Block& block) {
          return block.id() == info.src_block_id;
        });
    const auto destination =
        std::find_if(device.begin(), device.end(), [&info](const Block& block) {
          return block.id() == info.dst_block_id;
        });
    ASSERT_NE(source, host.end());
    ASSERT_NE(destination, device.end());
    EXPECT_EQ(XXH3Key(info.hash_key),
              XXH3Key(source->get_immutable_hash_value()));
    EXPECT_EQ(XXH3Key(info.hash_key),
              XXH3Key(destination->get_immutable_hash_value()));
  }
  EXPECT_EQ(kv, 2u);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest,
     LoadDoesNotAdvanceWithoutAllKvDestinations) {
  auto options = make_flat_kv_options();
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const size_t stride = static_cast<size_t>(options.kv_block_size());
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(2 * stride + 1, 23));
  auto* device = HierarchyPoolTestPeer::device_composite(pool);
  const auto& host_leaves = HierarchyPoolTestPeer::host_leaves(pool);
  sequence.set_dp_rank(0);
  ASSERT_TRUE(device->allocate_sequence(&sequence, stride));
  sequence.host_kv_state().add_blocks(
      BlockType::KV, host_leaves.at(BlockType::KV).leaf->allocate(2));
  ASSERT_EQ(sequence.host_kv_state().num_blocks(BlockType::KV), 2u);
  sequence.host_kv_state().set_kv_cache_tokens_num(2 * stride);

  HierarchyPoolTestPeer::collect_load_block_transfer_infos(pool, &sequence);
  EXPECT_TRUE(HierarchyPoolTestPeer::pending_load_infos(pool).empty());
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);

  ASSERT_TRUE(device->allocate_sequence(&sequence, 2 * stride));
  HierarchyPoolTestPeer::collect_load_block_transfer_infos(pool, &sequence);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_load_infos(pool).size(), 2u);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2 * stride);
  dispatch_loads(pool, sequence);
  pool.deallocate(&sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     ReleasesUnusedHostSlotsOnLoadAndRestoreSourcesOnOffload) {
  auto options = make_flat_kv_options();
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const size_t stride = static_cast<size_t>(options.kv_block_size());
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(3 * stride + 1, 23));
  sequence.set_dp_rank(0);
  auto* device = HierarchyPoolTestPeer::device_composite(pool);
  ASSERT_TRUE(device->allocate_sequence(&sequence, 3 * stride));
  sequence.kv_state().set_kv_cache_tokens_num(stride);
  KVCacheState& host_state = sequence.host_kv_state();
  auto& host = *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  host_state.add_blocks(BlockType::KV, host.allocate(3));
  const auto slots = host_state.blocks(BlockType::KV);
  ASSERT_EQ(slots.size(), 3u);
  const int32_t load_source = slots[1].id();
  host_state.set_kv_cache_tokens_num(2 * stride);

  HierarchyPoolTestPeer::collect_load_block_transfer_infos(pool, &sequence);
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &sequence);
  ASSERT_EQ(host_state.num_blocks(BlockType::KV), 3u);
  EXPECT_FALSE(slots[0].is_valid());
  EXPECT_TRUE(slots[1].is_valid());
  EXPECT_EQ(slots[1].id(), load_source);
  EXPECT_FALSE(slots[2].is_valid());
  EXPECT_EQ(host_state.kv_cache_tokens_num(), 2 * stride);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
  dispatch_loads(pool, sequence);
  ASSERT_EQ(engine.loads_.size(), 1u);
  ASSERT_EQ(engine.loads_.front().infos.size(), 1u);
  EXPECT_EQ(engine.loads_.front().infos.front().src_block_id, load_source);

  sequence.kv_state().set_kv_cache_tokens_num(3 * stride);
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &sequence);
  ASSERT_EQ(host_state.num_blocks(BlockType::KV), 3u);
  EXPECT_EQ(count_valid_blocks(slots), 0u);
  EXPECT_EQ(host_state.kv_cache_tokens_num(), 3 * stride);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 1u);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, OffloadUsesCacheCursorWithEmptyHostSlots) {
  auto options = make_flat_kv_options();
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const size_t stride = static_cast<size_t>(options.kv_block_size());
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(2 * stride + 1, 23));
  const auto cleanup = folly::makeGuard([&pool, &sequence] {
    pool.deallocate(&sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  });
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  KVCacheState& hbm_state = sequence.kv_state();
  hbm_state.set_shared_blocks_num(BlockType::KV, 1);
  hbm_state.set_kv_cache_tokens_num(2 * stride);
  KVCacheState& host_state = sequence.host_kv_state();
  host_state.set_kv_cache_tokens_num(stride);
  const Slice<Block> slots = host_state.blocks(BlockType::KV);
  ASSERT_EQ(slots.size(), 3u);
  ASSERT_EQ(count_valid_blocks(slots), 0u);

  HierarchyPoolTestPeer::collect_offload_pairs(pool, &sequence);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 1u);
  EXPECT_EQ(host_state.kv_cache_tokens_num(), 2 * stride);
  EXPECT_EQ(count_valid_blocks(slots), 0u);
}

TEST(HierarchyBlockManagerPoolTest, DecodeRetainsItsLivePartialKvBlock) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true)
      .enable_disagg_pd(true)
      .instance_is_decode(true)
      .enable_schedule_overlap(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence sequence = make_test_sequence(
      0, std::vector<int32_t>(40, 23), /*enable_schedule_overlap=*/true);
  ASSERT_TRUE(pool.try_allocate(&sequence));
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 1u);
  const int32_t prompt_block_id =
      sequence.kv_state().blocks(BlockType::KV)[0].id();
  sequence.append_token(-1);
  sequence.update_last_step_token(Token(24));

  ASSERT_EQ(sequence.kv_cache_tokens_num(), 40u);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::KV), 1u);
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  EXPECT_EQ(sequence.kv_state().blocks(BlockType::KV)[0].id(), prompt_block_id);
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 40u);
  dispatch_loads(pool, sequence);
  EXPECT_TRUE(engine.loads_.empty());
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, FailedHbmAllocationDoesNotQueueH2d) {
  auto options = make_flat_kv_options();
  options.num_blocks(8).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> prefix_tokens(513, 23);
  publish_host_prefix(pool, engine, prefix_tokens);
  const std::vector<int32_t> tokens(1025, 23);
  Sequence sequence = make_test_sequence(0, tokens);
  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 512u);
  const auto before = pool.num_used_blocks();
  EXPECT_FALSE(pool.allocate(&sequence, 1025));
  EXPECT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_TRUE(sequence.host_kv_state().has_any_blocks());
  dispatch_loads(pool, sequence);
  EXPECT_TRUE(engine.loads_.empty());
  EXPECT_EQ(pool.num_used_blocks(), before);
  // Cancellation before H2D must not copy the larger logical Host match as
  // though it were completed HBM work.
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  EXPECT_TRUE(engine.offloads_.empty());
  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), 512u);
  ASSERT_TRUE(pool.allocate(&sequence, 512));
  dispatch_loads(pool, sequence);
  EXPECT_EQ(engine.loads_.front().infos.size(), 4u);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, HostKvShortageDoesNotAdvanceOffload) {
  auto options = make_flat_kv_options();
  options.host_num_blocks(3).enable_prefix_cache(false);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const auto before = pool.num_free_blocks();
  const BlockManager& host =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const size_t host_free = host.num_free_blocks();
  Sequence sequence = make_test_sequence(0, std::vector<int32_t>(385, 23));
  ASSERT_TRUE(pool.allocate(&sequence, 384));
  const Slice<Block> slots = sequence.host_kv_state().blocks(BlockType::KV);
  ASSERT_EQ(slots.size(), 3u);
  for (const Block& slot : slots) {
    EXPECT_FALSE(slot.is_valid());
  }
  EXPECT_EQ(host.num_free_blocks(), host_free);
  sequence.kv_state().set_kv_cache_tokens_num(384);
  ASSERT_TRUE(pool.allocate(&sequence, 385));
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(host.num_free_blocks(), host_free);
  pool.transfer_blocks();
  EXPECT_TRUE(engine.loads_.empty());
  EXPECT_TRUE(engine.offloads_.empty());
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  EXPECT_EQ(pool.num_free_blocks(), before);
}
TEST(HierarchyBlockManagerPoolTest, HostOffloadFailureDoesNotRejectHbmGrowth) {
  auto options = make_flat_kv_options();
  options.host_num_blocks(8).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(1537, 45);
  Sequence source = make_test_sequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&source, 512));
  source.kv_state().set_kv_cache_tokens_num(512);
  ASSERT_TRUE(pool.allocate(&source, 1024));
  pool.transfer_blocks();
  // A real Host-prefix consumer pins the completed first chunk.
  auto pin = make_test_request(std::vector<int32_t>(513, 45));
  bool pin_ready = false;
  pool.prefetch_from_storage(
      pin, [&pin_ready](std::shared_ptr<Request>) { pin_ready = true; });
  auto finish_pin = folly::makeGuard([&engine]() { engine.drain_workers(); });
  ASSERT_TRUE(pin_ready);
  ASSERT_EQ(pin->sequences().front()->host_kv_state().kv_cache_tokens_num(),
            512u);
  const int32_t first_id = source.kv_state().blocks(BlockType::KV).front().id();
  source.kv_state().set_kv_cache_tokens_num(1024);
  ASSERT_TRUE(pool.allocate(&source, 1536));
  EXPECT_EQ(source.kv_state().kv_cache_tokens_num(), 1024u);
  EXPECT_EQ(source.kv_state().blocks(BlockType::KV).front().id(), first_id);
  EXPECT_EQ(source.host_kv_state().num_blocks(BlockType::KV), 12u);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 512u);
  pool.transfer_blocks();
  EXPECT_EQ(engine.offloads_.size(), 1u);
  pool.deallocate(pin->sequences().front().get());
  ASSERT_TRUE(pool.allocate(&source, 1536));
  EXPECT_EQ(source.kv_state().blocks(BlockType::KV).front().id(), first_id);
  EXPECT_EQ(source.host_kv_state().num_blocks(BlockType::KV), 12u);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 1024u);
  pool.transfer_blocks();
  pool.deallocate(&source);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest,
     PrefixRetryKeepsMountedStateAfterHbmGrowthFailure) {
  auto options = make_flat_kv_options();
  options.num_blocks(13);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence source = make_test_sequence(0, std::vector<int32_t>(1537, 47));
  ASSERT_TRUE(pool.allocate(&source, 512));
  source.kv_state().set_kv_cache_tokens_num(512);
  ASSERT_TRUE(pool.allocate(&source, 1024));
  pool.transfer_blocks();
  Sequence pressure = make_test_sequence(1, std::vector<int32_t>(513, 99));
  ASSERT_TRUE(pool.allocate(&pressure, 512));
  source.kv_state().set_kv_cache_tokens_num(1024);
  const int32_t first_id = source.kv_state().blocks(BlockType::KV).front().id();
  EXPECT_FALSE(pool.allocate(&source, 1536));
  EXPECT_EQ(source.kv_state().num_blocks(BlockType::KV), 8u);
  EXPECT_EQ(source.kv_state().kv_cache_tokens_num(), 1024u);
  EXPECT_EQ(engine.offloads_.size(), 1u);
  pool.deallocate(&pressure);
  ASSERT_TRUE(pool.allocate(&source, 1536));
  EXPECT_EQ(source.kv_state().blocks(BlockType::KV).front().id(), first_id);
  pool.transfer_blocks();
  pool.deallocate(&source);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, LastRequestDeallocateDropsFailedGrowth) {
  auto options = make_flat_kv_options();
  options.num_blocks(10).host_num_blocks(32);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const auto free_before = pool.num_free_blocks();
  Sequence sequence = make_test_sequence(0, std::vector<int32_t>(1537, 45));
  ASSERT_TRUE(pool.allocate(&sequence, 512));
  sequence.kv_state().set_kv_cache_tokens_num(512);
  ASSERT_TRUE(pool.allocate(&sequence, 1024));
  pool.transfer_blocks();
  sequence.kv_state().set_kv_cache_tokens_num(1024);
  EXPECT_FALSE(pool.allocate(&sequence, 1536));
  pool.deallocate(&sequence);
  pool.transfer_blocks();
  pool.reset_prefix_cache();
  EXPECT_FALSE(sequence.has_any_blocks());
  EXPECT_EQ(pool.num_free_blocks(), free_before);
  Sequence replacement = make_test_sequence(1, std::vector<int32_t>(1025, 91));
  ASSERT_TRUE(pool.allocate(&replacement, 1024));
  pool.deallocate(&replacement);
  pool.transfer_blocks();
}

struct OffloadOutcome {
  size_t result_count;
  int32_t failed_worker;
  bool exception;
  bool publish;
};

class HostOffloadCompletionTest
    : public ::testing::TestWithParam<OffloadOutcome> {};

void exercise_offload_completion(const OffloadOutcome& outcome) {
  FakePrefetchEngine engine(8);
  engine.hold_offloads(outcome.result_count);
  engine.hold_puts();
  auto options = make_flat_kv_options();
  options.host_num_blocks(3).enable_kvcache_store(true);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain = folly::makeGuard([&engine]() { engine.drain_offloads(); });
  const size_t free_before = pool.num_free_blocks().front();
  const BlockManager& host =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  const size_t host_free_before = host.num_free_blocks();
  const std::vector<int32_t> tokens(257, 73);
  Sequence source = make_test_sequence(0, tokens);
  ASSERT_TRUE(pool.allocate(&source, 128));
  source.kv_state().set_kv_cache_tokens_num(128);
  ASSERT_TRUE(pool.allocate(&source, 256));
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads_.size(), 1u);
  ASSERT_EQ(engine.offloads_.front().infos.size(), 1u);
  pool.deallocate(&source);
  pool.reset_prefix_cache();
  Sequence pressure = make_test_sequence(1, std::vector<int32_t>(257, 91));
  for (size_t worker = 0; worker < outcome.result_count; ++worker) {
    EXPECT_TRUE(engine.puts_.empty());
    EXPECT_TRUE(pool.has_pending_async_block_release());
    EXPECT_EQ(pool.num_free_blocks().front(), free_before - 1);
    EXPECT_EQ(host.num_free_blocks(), host_free_before - 1);
    if (static_cast<int32_t>(worker) == outcome.failed_worker) {
      engine.finish_offload_worker(0, worker, /*copied=*/0, outcome.exception);
    } else {
      engine.finish_offload_worker(0, worker);
    }
  }
  if (outcome.publish) {
    ASSERT_EQ(engine.puts_.size(), 1u);
    ASSERT_EQ(engine.puts_.front().infos.size(), 1u);
    const auto& copy = engine.offloads_.front().infos.front();
    const auto& put = engine.puts_.front().infos.front();
    EXPECT_EQ(copy.transfer_type, TransferType::D2H);
    EXPECT_EQ(put.transfer_type, TransferType::H2G);
    EXPECT_EQ(put.dst_block_id, copy.dst_block_id);
    EXPECT_EQ(XXH3Key(put.hash_key), XXH3Key(copy.hash_key));
    EXPECT_TRUE(pool.has_pending_async_block_release());
    ASSERT_TRUE(pool.allocate(&pressure, 256));
    pressure.kv_state().set_kv_cache_tokens_num(256);
    ASSERT_TRUE(pool.allocate(&pressure, 257));
    EXPECT_EQ(pressure.host_kv_state().kv_cache_tokens_num(), 0u);
    EXPECT_EQ(host.num_free_blocks(), host_free_before - 1);
    pool.deallocate(&pressure);
    engine.finish_put(/*capture_index=*/0, /*copied=*/0);
    EXPECT_EQ(engine.puts_.size(), 1u);
  } else {
    EXPECT_TRUE(engine.puts_.empty());
  }
  EXPECT_FALSE(pool.has_pending_async_block_release());
  pool.BlockManagerPool::reset_prefix_cache();
  EXPECT_EQ(pool.num_free_blocks().front(), free_before);
  Sequence restored = make_test_sequence(2, std::vector<int32_t>(129, 73));
  pool.allocate_shared(&restored);
  EXPECT_EQ(restored.host_kv_state().kv_cache_tokens_num(),
            outcome.publish ? 128u : 0u);
  pool.deallocate(&restored);
  ASSERT_TRUE(pool.allocate(&pressure, 256));
  pool.deallocate(&pressure);
}

TEST_P(HostOffloadCompletionTest,
       PublishesOnlyCompleteCopiesAfterAllWorkersEnd) {
  const auto& outcome = GetParam();
  if (outcome.exception || outcome.result_count != 8) {
    EXPECT_DEATH(exercise_offload_completion(outcome),
                 "D2H (completion unknown|missing worker acknowledgement)");
    return;
  }
  exercise_offload_completion(outcome);
}

INSTANTIATE_TEST_SUITE_P(
    Workers,
    HostOffloadCompletionTest,
    ::testing::Values(OffloadOutcome{8, -1, false, true},
                      OffloadOutcome{8, 2, false, false},
                      OffloadOutcome{8, 2, true, false},
                      OffloadOutcome{2, -1, false, false}));

class TypedHostOffloadTest : public ::testing::TestWithParam<bool> {};

TEST_P(TypedHostOffloadTest, PreservesTypedReservationsUntilAllCopiesEnd) {
  FakePrefetchEngine engine(8);
  engine.hold_offloads(8);
  HierarchyBlockManagerPool pool(make_typed_cache_options(), &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain = folly::makeGuard([&engine]() { engine.drain_offloads(); });
  Sequence source =
      make_test_sequence(0, std::vector<int32_t>(kUnitTokens + 1, 73));
  ASSERT_TRUE(pool.allocate(&source, kUnitTokens));
  source.kv_state().set_kv_cache_tokens_num(kUnitTokens);
  ASSERT_TRUE(pool.allocate(&source, source.num_tokens()));
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads_.size(), 1u);
  const uint32_t copies =
      static_cast<uint32_t>(engine.offloads_.front().infos.size());
  ASSERT_EQ(copies, 2u);
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 1u);
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 1u);
  pool.deallocate(&source);
  pool.reset_prefix_cache();
  for (size_t worker = 0; worker < 8; ++worker) {
    EXPECT_TRUE(pool.has_pending_async_block_release());
    const auto usage = pool.block_utilization_by_type_per_dp();
    EXPECT_GT(usage.front().at(BlockType::KV), 0.0);
    Sequence early =
        make_test_sequence(1, std::vector<int32_t>(kUnitTokens + 1, 73));
    pool.allocate_shared(&early);
    EXPECT_EQ(early.host_kv_state().kv_cache_tokens_num(), 0u);
    pool.deallocate(&early);
    engine.finish_offload_worker(0,
                                 worker,
                                 !GetParam() && worker == 2
                                     ? std::optional<uint32_t>(copies - 1)
                                     : std::nullopt);
  }
  EXPECT_FALSE(pool.has_pending_async_block_release());
  const auto usage = pool.block_utilization_by_type_per_dp();
  EXPECT_DOUBLE_EQ(usage.front().at(BlockType::KV), 0.0);
  Sequence restored =
      make_test_sequence(2, std::vector<int32_t>(kUnitTokens + 1, 73));
  pool.allocate_shared(&restored);
  EXPECT_EQ(restored.host_kv_state().kv_cache_tokens_num(),
            GetParam() ? kUnitTokens : 0u);
  pool.deallocate(&restored);
}

INSTANTIATE_TEST_SUITE_P(Completion, TypedHostOffloadTest, ::testing::Bool());

TEST(HierarchyBlockManagerPoolTest, D2hUsesSequenceDpRank) {
  auto options = make_flat_kv_options();
  options.kv_block_size(32);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options.dp_size(2), &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence source = make_test_sequence(0, std::vector<int32_t>(97, 83));
  source.set_dp_rank(1);
  ASSERT_TRUE(pool.allocate(&source, 32));
  source.kv_state().set_kv_cache_tokens_num(32);
  ASSERT_TRUE(pool.allocate(&source, 64));
  const int32_t source_id =
      source.kv_state().blocks(BlockType::KV).front().id();
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads_.size(), 1u);
  EXPECT_EQ(engine.offloads_.front().dp_rank, 1u);
  ASSERT_EQ(engine.offloads_.front().infos.size(), 1u);
  EXPECT_EQ(engine.offloads_.front().infos.front().src_block_id, source_id);
  EXPECT_EQ(XXH3Key(engine.offloads_.front().infos.front().hash_key),
            source.block_hashes(32).front());
  pool.deallocate(&source);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, ReusesHostPrefixAcrossNonAdjacentLocalDps) {
  auto options = make_flat_kv_options();
  options.kv_block_size(32).enable_disagg_pd(true).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  options.host_owner_by_dp({0, 1, 0});
  HierarchyBlockManagerPool pool(options.dp_size(3), &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(129, 83);
  publish_host_prefix(pool, engine, tokens, /*dp_rank=*/0);
  const size_t store_requests = engine.request_count();

  auto request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  const auto hits = pool.prefix_hit_tokens_per_dp(*sequence, {0, 1, 2});
  ASSERT_EQ(hits.size(), 3u);
  EXPECT_EQ(hits[0].host_tokens, 128u);
  EXPECT_EQ(hits[1].host_tokens, 0u);
  EXPECT_EQ(hits[2].host_tokens, 128u);
  sequence->set_dp_rank(2);
  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
  EXPECT_TRUE(completed);
  EXPECT_EQ(engine.request_count(), store_requests);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 128u);
  pool.deallocate(sequence);

  Sequence other_machine = make_test_sequence(1, tokens);
  other_machine.set_dp_rank(1);
  pool.allocate_shared(&other_machine);
  EXPECT_EQ(other_machine.host_kv_state().kv_cache_tokens_num(), 0u);
  pool.deallocate(&other_machine);
}

TEST(HierarchyBlockManagerPoolTest, H2dUsesSequenceDpRank) {
  auto options = make_flat_kv_options();
  options.kv_block_size(32).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options.dp_size(2), &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(129, 83);
  publish_host_prefix(pool, engine, tokens, 1);
  Sequence restored = make_test_sequence(0, tokens);
  restored.set_dp_rank(1);
  pool.allocate_shared(&restored);
  ASSERT_EQ(restored.kv_cache_tokens_num(), 128u);
  ASSERT_TRUE(pool.allocate(&restored, 129));
  dispatch_loads(pool, restored, 2);
  ASSERT_EQ(engine.loads_.size(), 1u);
  EXPECT_EQ(engine.loads_.front().dp_rank, 1u);
  ASSERT_EQ(engine.loads_.front().infos.size(), 4u);
  EXPECT_NE(engine.loads_.front().batch_id, 0u);
  pool.deallocate(&restored);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, Dsv4PrefillWritesKvBeforeSwaPromptTail) {
  for (const size_t units : {1u, 3u}) {
    SCOPED_TRACE(units);
    auto options = make_typed_cache_options();
    options.enable_kvcache_store(true);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    const size_t completed_tokens = units * kUnitTokens;
    const std::vector<int32_t> tokens(completed_tokens + kUnitTokens + 1, 97);
    Sequence source = make_test_sequence(0, tokens);
    ASSERT_TRUE(pool.allocate(&source, completed_tokens));
    source.kv_state().set_kv_cache_tokens_num(completed_tokens);
    ASSERT_TRUE(pool.allocate(&source, completed_tokens + kUnitTokens));
    pool.transfer_blocks();
    EXPECT_EQ(transfer_count(engine, BlockType::KV), units);
    EXPECT_EQ(transfer_count(engine, BlockType::SWA), 0u);
    source.kv_state().set_kv_cache_tokens_num(completed_tokens + kUnitTokens);
    pool.deallocate(&source);
    pool.transfer_blocks();
    EXPECT_EQ(transfer_count(engine, BlockType::KV), units + 1);
    EXPECT_EQ(transfer_count(engine, BlockType::SWA), 1u);
    auto restored = make_test_request(tokens);
    bool done = false;
    pool.prefetch_from_storage(
        restored, [&done](std::shared_ptr<Request>) { done = true; });
    auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
    ASSERT_TRUE(done);
    EXPECT_EQ(engine.request_count(), 0u);
    EXPECT_EQ(
        restored->sequences().front()->host_kv_state().kv_cache_tokens_num(),
        completed_tokens + kUnitTokens);
  }
}

TEST(HierarchyBlockManagerPoolTest, SwaBatchShortageDoesNotBlockKvOffload) {
  constexpr size_t kCompletedTokens = 2 * kBaseBlockSize;
  auto options = make_v41_options(kBaseBlockSize);
  options.host_num_blocks_by_type({{BlockType::SWA, 2}, {BlockType::KV, 8}});
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const auto& host_swa =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::SWA).leaf;
  ASSERT_EQ(host_swa.num_free_blocks(), 1u);
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(kCompletedTokens + 1, 97));
  ASSERT_TRUE(pool.allocate(&sequence, kCompletedTokens));
  ASSERT_EQ(count_valid_blocks(sequence.kv_state().blocks(BlockType::SWA)), 2u);
  sequence.kv_state().set_kv_cache_tokens_num(kCompletedTokens);

  ASSERT_TRUE(pool.allocate(&sequence, kCompletedTokens + 1));
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kCompletedTokens);
  EXPECT_EQ(host_swa.num_free_blocks(), 1u);
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 2u);
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 0u);
  pool.deallocate(&sequence);
}

TEST(HierarchyBlockManagerPoolTest, Dsv4OffloadWaitsForCompleteC128Unit) {
  for (const size_t committed_tokens : {kUnitTokens - 1, kUnitTokens}) {
    SCOPED_TRACE(committed_tokens);
    auto options = make_typed_cache_options();
    options.enable_kvcache_store(true);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    Sequence source =
        make_test_sequence(0, std::vector<int32_t>(kUnitTokens + 1, 101));
    ASSERT_TRUE(pool.allocate(&source, kUnitTokens));
    source.kv_state().set_kv_cache_tokens_num(committed_tokens);
    pool.deallocate(&source);
    EXPECT_TRUE(engine.offloads_.empty());
    pool.transfer_blocks();

    const size_t expected_units = committed_tokens / kUnitTokens;
    EXPECT_EQ(transfer_count(engine, BlockType::KV), expected_units);
    EXPECT_EQ(transfer_count(engine, BlockType::SWA), expected_units);

    Sequence restored =
        make_test_sequence(1, std::vector<int32_t>(kUnitTokens + 1, 101));
    pool.allocate_shared(&restored);
    EXPECT_EQ(restored.host_kv_state().kv_cache_tokens_num(),
              expected_units * kUnitTokens);
    pool.deallocate(&restored);
    pool.transfer_blocks();
  }
}

TEST(HierarchyBlockManagerPoolTest,
     Dsv4OneMillionTokensReuseHostBlocksWithSmallChunks) {
  constexpr size_t kContextTokens = 1024 * 1024;
  auto options = make_typed_cache_options();
  const uint32_t kv_blocks =
      static_cast<uint32_t>(kContextTokens / kUnitTokens + 2);
  options.num_blocks(kv_blocks).host_num_blocks_by_type(
      {{BlockType::SWA, 34}, {BlockType::KV, 3}});
  options.block_pools().at(BlockType::KV) = kv_blocks;
  options.block_pools().at(BlockType::SWA) = 40;
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence source =
      make_test_sequence(0, std::vector<int32_t>(kContextTokens + 1, 97));
  for (size_t target = kUnitTokens; target <= kContextTokens;
       target += kUnitTokens) {
    ASSERT_TRUE(pool.allocate(&source, target)) << target;
    pool.transfer_blocks();
    EXPECT_FALSE(pool.has_pending_async_block_release());
    source.kv_state().set_kv_cache_tokens_num(target);
  }
  pool.deallocate(&source);
  pool.transfer_blocks();
  const size_t units = kContextTokens / kUnitTokens;
  EXPECT_EQ(transfer_count(engine, BlockType::KV), units);
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 1u);
  EXPECT_FALSE(source.has_any_blocks());
  pool.reset_prefix_cache();
  EXPECT_EQ(pool.num_used_blocks(), (std::vector<size_t>{0}));
}

TEST(HierarchyBlockManagerPoolTest,
     H2dRestoreIsPublishedToDevicePrefixCacheDuringAllocation) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const std::vector<int32_t> tokens(513, 89);
  publish_host_prefix(pool, engine, tokens);
  Sequence first = make_test_sequence(0, tokens);
  pool.allocate_shared(&first);
  ASSERT_EQ(first.kv_cache_tokens_num(), 512u);
  ASSERT_TRUE(pool.allocate(&first, 513));
  dispatch_loads(pool, first);
  ASSERT_EQ(engine.loads_.size(), 1u);
  ASSERT_EQ(engine.loads_.front().infos.size(), 4u);
  Sequence second = make_test_sequence(1, tokens);
  pool.allocate_shared(&second);
  EXPECT_EQ(second.kv_state().kv_cache_tokens_num(), 512u);
  ASSERT_TRUE(pool.allocate(&second, 513));
  dispatch_loads(pool, second);
  EXPECT_EQ(engine.loads_.size(), 1u);
  const auto a = first.kv_state().blocks(BlockType::KV);
  const auto b = second.kv_state().blocks(BlockType::KV);
  ASSERT_EQ(a.size(), 5u);
  ASSERT_EQ(b.size(), 5u);
  for (size_t index = 0; index < 4; ++index) {
    EXPECT_EQ(a[index].id(), b[index].id());
  }
  EXPECT_NE(a.back().id(), b.back().id());
  pool.deallocate(&first);
  pool.deallocate(&second);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest,
     SharedHostPrefixCopiesToEachPrivateDeviceAllocation) {
  constexpr size_t kPromptTokens = 65;
  constexpr size_t kBlockSize = 16;
  constexpr size_t kPrefixBlocks = 4;
  for (const size_t hbm_prefix_tokens : {0u, 16u, 17u, 32u, 48u, 64u}) {
    SCOPED_TRACE(hbm_prefix_tokens);
    auto options = make_flat_kv_options();
    options.kv_block_size(kBlockSize)
        .num_lookahead_tokens(/*value=*/1)
        .enable_kvcache_store(true);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    const std::vector<int32_t> tokens(kPromptTokens, 41);
    std::unique_ptr<Sequence> device_seed;
    if (hbm_prefix_tokens > 0) {
      device_seed = std::make_unique<Sequence>(make_test_sequence(
          /*index=*/2, std::vector<int32_t>(hbm_prefix_tokens + 1, 41)));
      ASSERT_TRUE(pool.allocate(device_seed.get(), hbm_prefix_tokens + 1));
      device_seed->kv_state().set_kv_cache_tokens_num(hbm_prefix_tokens);
      pool.cache(device_seed.get(), hbm_prefix_tokens + 1);
    }
    publish_host_prefix(pool, engine, tokens);

    Sequence first = make_test_sequence(/*index=*/0, tokens);
    Sequence second = make_test_sequence(/*index=*/1, tokens);
    pool.allocate_shared(&first);
    pool.allocate_shared(&second);
    const size_t hbm_prefix_blocks = hbm_prefix_tokens / kBlockSize;
    for (Sequence* sequence : {&first, &second}) {
      EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(),
                kPrefixBlocks * kBlockSize);
      EXPECT_EQ(sequence->kv_state().num_cached_blocks(BlockType::KV),
                hbm_prefix_blocks);
      // A live cursor may extend past its last complete cached block.
      sequence->kv_state().set_kv_cache_tokens_num(hbm_prefix_tokens);
      ASSERT_TRUE(pool.allocate(sequence, kPromptTokens));
      EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(),
                kPrefixBlocks * kBlockSize);
    }
    std::vector<Batch> batches(1);
    batches.front().add(&first);
    batches.front().add(&second);
    pool.transfer_blocks(batches);

    const size_t expected_transfers = 2 * (kPrefixBlocks - hbm_prefix_blocks);
    ASSERT_EQ(engine.loads_.size(), expected_transfers == 0 ? 0u : 1u);
    if (expected_transfers > 0) {
      ASSERT_EQ(engine.loads_.front().infos.size(), expected_transfers);
    }
    const auto first_host = first.host_kv_state().blocks(BlockType::KV);
    const auto second_host = second.host_kv_state().blocks(BlockType::KV);
    const auto first_device = first.kv_state().blocks(BlockType::KV);
    const auto second_device = second.kv_state().blocks(BlockType::KV);
    ASSERT_EQ(first_host.size(), kPromptTokens / kBlockSize + 1);
    ASSERT_EQ(second_host.size(), first_host.size());
    ASSERT_EQ(first_device.size(), kPromptTokens / kBlockSize + 1);
    ASSERT_EQ(second_device.size(), first_device.size());
    for (size_t block = 0; block < kPrefixBlocks; ++block) {
      EXPECT_EQ(first_host[block].id(), second_host[block].id());
      if (block < hbm_prefix_blocks) {
        EXPECT_EQ(first_device[block].id(), second_device[block].id());
        continue;
      }
      EXPECT_NE(first_device[block].id(), second_device[block].id());
      auto copies_to = [&](int32_t destination_id) {
        size_t copies = 0;
        for (const CapturedTransfer& capture : engine.loads_) {
          copies += std::count_if(
              capture.infos.begin(),
              capture.infos.end(),
              [&](const BlockTransferInfo& info) {
                return info.transfer_type == TransferType::H2D &&
                       info.block_type == BlockType::KV &&
                       info.src_block_id == first_host[block].id() &&
                       info.dst_block_id == destination_id;
              });
        }
        return copies;
      };
      EXPECT_EQ(copies_to(first_device[block].id()), 1);
      EXPECT_EQ(copies_to(second_device[block].id()), 1);
    }

    ASSERT_TRUE(pool.allocate(&first, kPromptTokens));
    ASSERT_TRUE(pool.allocate(&second, kPromptTokens));
    pool.transfer_blocks(batches);
    EXPECT_EQ(engine.loads_.size(), expected_transfers == 0 ? 0u : 1u);
    pool.deallocate(&first);
    pool.deallocate(&second);
    if (device_seed != nullptr) {
      pool.deallocate(device_seed.get());
    }
    pool.transfer_blocks();
  }
}

TEST(HierarchyBlockManagerPoolTest,
     CancelledStoragePrefetchReleasesReservedBlocks) {
  auto options = make_flat_kv_options();
  options.host_num_blocks(5).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request = make_test_request(std::vector<int32_t>(513, 83));
  bool done = false;
  pool.prefetch_from_storage(
      request, [&done](std::shared_ptr<Request>) { done = true; });
  auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), 4u);
  request->set_cancel();
  engine.finish_worker(0, 2);
  EXPECT_FALSE(done);
  EXPECT_TRUE(request->sequences().front()->host_kv_state().has_any_blocks());
  engine.finish_worker(1, 2);
  EXPECT_TRUE(done);
  EXPECT_FALSE(request->sequences().front()->host_kv_state().has_any_blocks());
  const size_t calls = engine.request_count();
  // Full-capacity replacement is the observable reclaim probe, not a private
  // Host free-list getter. Cancellation must not leave a discoverable prefix.
  publish_host_prefix(pool, engine, std::vector<int32_t>(513, 83));
  EXPECT_EQ(engine.request_count(), calls + 1);
}

TEST(HierarchyBlockManagerPoolTest,
     StopsBeforeReusingSlotsOnUnconfirmedStoreWrite) {
  auto options = make_flat_kv_options();
  options.host_num_blocks(5).enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request = make_test_request(std::vector<int32_t>(513, 83));
  bool done = false;
  pool.prefetch_from_storage(
      request, [&done](std::shared_ptr<Request>) { done = true; });
  ASSERT_NE(engine.result(), nullptr);
  EXPECT_DEATH(
      {
        engine.result()->mark_worker_ended(0, /*worker_ok=*/false);
        engine.finish_worker(1, 2);
      },
      "G2H completion unknown");
  // The parent can still acknowledge and release the same reservations.
  engine.finish_worker(0, 2);
  engine.finish_worker(1, 2);
  EXPECT_TRUE(done);
  pool.deallocate(request->sequences().front().get());
}

TEST(HierarchyBlockManagerPoolTest,
     MultiSequenceStoragePrefetchUsesOnlyFirstSequence) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request = make_test_request(std::vector<int32_t>(513, 83), 2);
  ASSERT_TRUE(request->expand_sequences(false));
  ASSERT_EQ(request->sequences().size(), 2u);
  bool done = false;
  pool.prefetch_from_storage(
      request, [&done](std::shared_ptr<Request>) { done = true; });
  auto drain = folly::makeGuard([&engine]() { engine.drain_workers(); });
  ASSERT_EQ(engine.request_count(), 1u);
  const size_t units = engine.request().blocks.size();
  engine.finish_worker(0, units);
  engine.finish_worker(1, units);
  ASSERT_TRUE(done);
  EXPECT_TRUE(request->sequences()[0]->host_kv_state().has_any_blocks());
  EXPECT_FALSE(request->sequences()[1]->host_kv_state().has_any_blocks());
}

TEST(HierarchyBlockManagerPoolTest,
     LinearTailHostOffloadBecomesVisibleAfterAllWorkersComplete) {
  const int32_t old_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  auto restore = folly::makeGuard([old_stride]() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        old_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() = 8;
  for (const bool warmup : {false, true}) {
    SCOPED_TRACE(warmup);
    auto options = make_flat_kv_options();
    options.kv_block_size(4).enable_kvcache_store(true).host_num_blocks_by_type(
        {{BlockType::KV, 128}, {BlockType::LINEAR, 64}});
    options.kv_block_size(4);
    options.block_pools()[BlockType::KV] = options.num_blocks();
    options.block_pools()[BlockType::LINEAR] = 64;
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    const std::vector<int32_t> shorter_tokens(9, 19);
    if (warmup) {
      // Seed the 8-token checkpoint as the tail of a different prompt, not
      // as an intermediate chunk of the 13-token prompt below.
      Sequence shorter_source = make_test_sequence(/*index=*/0, shorter_tokens);
      const auto cleanup = folly::makeGuard([&pool, &shorter_source] {
        pool.deallocate(&shorter_source);
        pool.transfer_blocks();
      });
      ASSERT_TRUE(pool.allocate(&shorter_source, shorter_tokens.size()));
      shorter_source.kv_state().set_kv_cache_tokens_num(8);
      ASSERT_TRUE(pool.allocate(&shorter_source, shorter_tokens.size()));
    }
    const std::vector<int32_t> tokens(13, 19);
    Sequence source = make_test_sequence(0, tokens);
    ASSERT_TRUE(pool.allocate(&source, 12));
    pool.transfer_blocks();
    engine.hold_offloads(2);
    source.kv_state().set_kv_cache_tokens_num(12);
    ASSERT_TRUE(pool.allocate(&source, 13));
    const int32_t source_id =
        source.kv_state().blocks(BlockType::LINEAR).front().id();
    pool.transfer_blocks();
    ASSERT_EQ(engine.offloads_.size(), warmup ? 2u : 1u);
    const size_t copy_index = engine.offloads_.size() - 1;
    const auto& infos = engine.offloads_.back().infos;
    const auto linear = std::find_if(
        infos.begin(), infos.end(), [](const BlockTransferInfo& info) {
          return info.block_type == BlockType::LINEAR;
        });
    ASSERT_NE(linear, infos.end());
    EXPECT_EQ(linear->src_block_id, source_id);
    EXPECT_EQ(XXH3Key(linear->hash_key), source.block_hashes(4)[2]);
    const int32_t destination = linear->dst_block_id;
    pool.deallocate(&source);
    EXPECT_TRUE(pool.has_pending_async_block_release());
    engine.finish_offload_worker(copy_index, 0);
    EXPECT_TRUE(pool.has_pending_async_block_release());
    engine.finish_offload_worker(copy_index, 1);
    EXPECT_FALSE(pool.has_pending_async_block_release());
    auto restored = make_test_request(tokens);
    bool done = false;
    pool.prefetch_from_storage(
        restored, [&done](std::shared_ptr<Request>) { done = true; });
    ASSERT_TRUE(done);
    const auto checkpoint =
        restored->sequences().front()->host_kv_state().blocks(
            BlockType::LINEAR);
    ASSERT_EQ(checkpoint.size(), 1u);
    EXPECT_EQ(checkpoint.front().id(), destination);
    EXPECT_EQ(
        restored->sequences().front()->host_kv_state().kv_cache_tokens_num(),
        12u);

    // The tail's actual hash must not be published under a regular boundary.
    // With no 8-token checkpoint, a shorter prompt cannot restore this tail.
    auto shorter = make_test_request(shorter_tokens);
    bool shorter_done = false;
    pool.prefetch_from_storage(
        shorter,
        [&shorter_done](std::shared_ptr<Request>) { shorter_done = true; });
    EXPECT_EQ(
        shorter->sequences().front()->host_kv_state().kv_cache_tokens_num(),
        warmup ? 8u : 0u);
    if (warmup) {
      EXPECT_TRUE(shorter_done);
      EXPECT_NE(shorter->sequences()
                    .front()
                    ->host_kv_state()
                    .blocks(BlockType::LINEAR)
                    .front()
                    .id(),
                destination);
    } else {
      // A short tail may have no complete transferable checkpoint unit.
      // Either immediate completion or closing the workers must keep a miss.
      if (!shorter_done) {
        engine.drain_workers();
      }
      EXPECT_TRUE(shorter_done);
      EXPECT_EQ(
          shorter->sequences().front()->host_kv_state().kv_cache_tokens_num(),
          0u);
    }
  }
}

TEST(HierarchyBlockManagerPoolTest, TryAllocateMirrorsHbmWithHostPlaceholders) {
  auto options = make_typed_cache_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(3 * kUnitTokens + 1, 97));
  ASSERT_TRUE(pool.try_allocate(&sequence));
  const KVCacheState& hbm_state = sequence.kv_state();
  const KVCacheState& host_state = sequence.host_kv_state();
  ASSERT_EQ(hbm_state.kv_cache_tokens_num(), 3 * kUnitTokens + 1);
  EXPECT_EQ(host_state.kv_cache_tokens_num(), hbm_state.kv_cache_tokens_num());
  ASSERT_EQ(host_state.blocks().size(), hbm_state.blocks().size());
  for (const auto& [type, hbm_blocks] : hbm_state.blocks()) {
    const Slice<Block> host_blocks = host_state.blocks(type);
    ASSERT_EQ(host_blocks.size(), hbm_blocks.size());
    for (const Block& block : host_blocks) {
      EXPECT_FALSE(block.is_valid());
    }
  }
  pool.transfer_blocks();
  EXPECT_TRUE(engine.offloads_.empty());
  EXPECT_TRUE(engine.loads_.empty());
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, TryAllocateDoesNotRequireHostCapacity) {
  auto options = make_typed_cache_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  const auto& leaves = HierarchyPoolTestPeer::host_leaves(pool);
  BlockManager& host_kv = *leaves.at(BlockType::KV).leaf;
  BlockManager& host_swa = *leaves.at(BlockType::SWA).leaf;
  const std::vector<Block> held_kv =
      host_kv.allocate(host_kv.num_free_blocks());
  const std::vector<Block> held_swa =
      host_swa.allocate(host_swa.num_free_blocks());
  ASSERT_FALSE(held_kv.empty());
  ASSERT_FALSE(held_swa.empty());

  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(kUnitTokens + 1, 97));
  ASSERT_TRUE(pool.try_allocate(&sequence));
  EXPECT_EQ(host_kv.num_free_blocks(), 0u);
  EXPECT_EQ(host_swa.num_free_blocks(), 0u);
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, SwaTailBlocksClampToAvailableHistory) {
  for (size_t available = 1; available <= 4; ++available) {
    for (size_t window = 1; window <= 4; ++window) {
      const size_t retained = swa_tail_blocks(available, window);
      size_t expected = 0;
      for (size_t index = 0; index < available; ++index) {
        if (index + window >= available) {
          ++expected;
        }
      }
      EXPECT_EQ(retained, expected);
      EXPECT_LE(retained, available);
      EXPECT_LE(retained, window);
    }
  }
  EXPECT_EQ(swa_tail_blocks(0, 4), 0u);
}

TEST(HierarchyBlockManagerPoolTest, V41StorePrefetchGatesBothTokenGroups) {
  auto options = make_typed_cache_options();
  options.kv_block_size(256)
      .num_blocks(64)
      .enable_kvcache_store(true)
      .host_num_blocks_by_type({{BlockType::SWA, 128}, {BlockType::KV, 128}});
  options.kv_block_size(256)
      .swa_block_size(256)
      .sliding_window_size(512)
      .swa_blocks_per_seq(2);
  options.block_pools().at(BlockType::KV) = 64;
  FakePrefetchEngine engine(/*worker_count=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  auto request = make_test_request(std::vector<int32_t>(513, 87));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  // Phase 1 streams KV-only units while probing all candidate SWA blocks.
  EXPECT_EQ(engine.probe_count(), 1u);
  EXPECT_EQ(engine.probed_blocks().size(), 2u);
  ASSERT_EQ(engine.request().blocks.size(), 2u);
  for (const auto& info : engine.request().blocks) {
    EXPECT_EQ(info.block_type, BlockType::KV);
  }
  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/2);
  // Phase 2 fetches only the 2 trailing SWA window blocks.
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 2u);
  for (const auto& info : engine.request().blocks) {
    EXPECT_EQ(info.block_type, BlockType::SWA);
  }
  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/2);
  EXPECT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 512u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 512u);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest, V41StorePrefetchFitsCheckpointSwaCapacity) {
  auto options = make_typed_cache_options();
  options.kv_block_size(256)
      .num_blocks(64)
      .enable_kvcache_store(true)
      // Two physical SWA checkpoints plus the leaf's reserved padding block.
      .host_num_blocks_by_type({{BlockType::SWA, 3}, {BlockType::KV, 128}});
  options.kv_block_size(256)
      .swa_block_size(256)
      .sliding_window_size(256)
      .swa_blocks_per_seq(1);
  options.block_pools().at(BlockType::KV) = 64;
  FakePrefetchEngine engine(/*worker_count=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  auto request = make_test_request(std::vector<int32_t>(513, 87));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  // Phase 1 streams KV-only without pre-allocating SWA blocks.
  EXPECT_EQ(engine.request().blocks.size(), 2u);
  EXPECT_TRUE(sequence->host_kv_state().blocks(BlockType::SWA).empty());
  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/2);
  // Phase 2 allocates and fetches only the single trailing SWA window block.
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  EXPECT_EQ(engine.request().blocks.front().block_type, BlockType::SWA);
  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/1);
  EXPECT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 512u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 512u);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     Dsv4WideWindowPrefetchRetainsFullRestoreTail) {
  constexpr size_t kWindowTokens = 2048;
  const size_t unit_tokens = kDsv4FixedBlockSize;
  BlockManagerPool::Options options = make_typed_cache_options();
  const size_t swa_block_size = static_cast<size_t>(options.swa_block_size());
  options.sliding_window_size(kWindowTokens)
      .swa_blocks_per_seq(kWindowTokens / swa_block_size);
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/64);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::shared_ptr<Request> request = make_test_request(
      std::vector<int32_t>(kWindowTokens + unit_tokens + 1, 23));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  const size_t window_blocks = kWindowTokens / swa_block_size;
  const size_t expected_kv_units = (kWindowTokens + unit_tokens) / unit_tokens;
  ASSERT_EQ(engine.request().blocks.size(), expected_kv_units);
  // Phase 1 fetches KV only (zero SWA pre-allocation).
  EXPECT_TRUE(sequence->host_kv_state().blocks(BlockType::SWA).empty());
  engine.finish_worker(/*worker_index=*/0, expected_kv_units);
  // Phase 2 fetches only the trailing window_blocks SWA blocks.
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), window_blocks);
  engine.finish_worker(/*worker_index=*/0, window_blocks);
  EXPECT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(),
            kWindowTokens + unit_tokens);
  EXPECT_EQ(
      count_valid_blocks(sequence->host_kv_state().blocks(BlockType::SWA)),
      window_blocks);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest, Dsv4PrefetchClampsWindowToCheckpoint) {
  const size_t unit_tokens = kDsv4FixedBlockSize;
  auto options = make_typed_cache_options();
  const size_t swa_block_size = static_cast<size_t>(options.swa_block_size());
  options.sliding_window_size(unit_tokens * 2)
      .swa_blocks_per_seq(unit_tokens * 2 / swa_block_size);
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(1, -1, 2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  auto request =
      make_test_request(std::vector<int32_t>(unit_tokens * 2 + 1, 23));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence] {
    engine.drain_workers();
    pool.deallocate(sequence);
  });
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), 2u);
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::SWA), 0u);
  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/2);
  ASSERT_FALSE(completed);
  const size_t expected_swa_blocks = unit_tokens * 2 / swa_block_size;
  ASSERT_EQ(engine.request().blocks.size(), expected_swa_blocks);
  engine.finish_worker(/*worker_index=*/0, expected_swa_blocks);
  EXPECT_TRUE(completed);
  EXPECT_EQ(
      count_valid_blocks(sequence->host_kv_state().blocks(BlockType::SWA)),
      unit_tokens * 2 / swa_block_size);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), unit_tokens * 2);
}

TEST(PrefetchResultTest, UsesMinimumContiguousBlockPrefixAcrossWorkers) {
  size_t common_hit_blocks = std::numeric_limits<size_t>::max();
  StoragePrefetchRequest request;
  for (size_t block_index = 0; block_index < 5; ++block_index) {
    BlockTransferInfo info(/*src_block_id=*/-1,
                           /*dst_block_id=*/static_cast<int32_t>(block_index));
    info.transfer_type = TransferType::G2H;
    info.block_type = BlockType::KV;
    request.blocks.emplace_back(info);
  }
  PrefetchResult result(
      /*worker_count=*/2,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&common_hit_blocks](PrefetchSummary summary) {
        common_hit_blocks = 0;
        while (common_hit_blocks < summary.hits.size() &&
               summary.hits[common_hit_blocks] != 0) {
          ++common_hit_blocks;
        }
      });

  std::optional<PrefetchControl> control =
      result.record_batch_result(/*worker_index=*/0, /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control =
      result.record_batch_result(/*worker_index=*/1, /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);

  control =
      result.record_batch_result(/*worker_index=*/0, /*prefix_hit_units=*/1);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);
  EXPECT_EQ(common_hit_blocks, std::numeric_limits<size_t>::max());

  control =
      result.record_batch_result(/*worker_index=*/1, /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  // Worker 0 has already observed the shared gate miss, so worker 1 closes
  // after its current batch even though that batch itself is a hit.
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(/*worker_index=*/1, /*worker_ok=*/true);

  EXPECT_EQ(common_hit_blocks, 3u);
}

TEST(PrefetchResultTest, WorkersAdvanceIndependently) {
  StoragePrefetchRequest request;
  for (size_t block_index = 0; block_index < 4; ++block_index) {
    BlockTransferInfo info(/*src_block_id=*/-1,
                           /*dst_block_id=*/static_cast<int32_t>(block_index));
    info.transfer_type = TransferType::G2H;
    info.block_type = BlockType::KV;
    request.blocks.emplace_back(info);
  }
  PrefetchResult result(
      /*worker_count=*/2,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [] { return false; },
      [](PrefetchSummary /*summary*/) {});
  const std::vector<uint8_t> hits = {1, 1};

  std::optional<PrefetchControl> control =
      result.record_batch_result(/*worker_index=*/0, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control = result.record_batch_result(/*worker_index=*/0, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);

  control = result.record_batch_result(/*worker_index=*/1, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::CONTINUE);
  control = result.record_batch_result(/*worker_index=*/1, hits);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  result.mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);
  result.mark_worker_ended(/*worker_index=*/1, /*worker_ok=*/true);
}

TEST(PrefetchResultTest, FailureAfterFinalBatchRetainsConfirmedHit) {
  StoragePrefetchRequest request;
  BlockTransferInfo info(/*src_block_id=*/-1, /*dst_block_id=*/0);
  info.transfer_type = TransferType::G2H;
  info.block_type = BlockType::KV;
  request.blocks.emplace_back(info);

  PrefetchSummary summary;
  PrefetchResult result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/1,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&summary](PrefetchSummary value) { summary = std::move(value); });
  ASSERT_TRUE(
      result.record_batch_result(0, std::vector<uint8_t>{1}).has_value());
  result.mark_worker_ended(0, /*worker_ok=*/false);

  EXPECT_EQ(summary.stop_reason, PrefetchStopReason::WORKER_FAILED);
  EXPECT_EQ(summary.hits, (std::vector<uint8_t>{1}));
  EXPECT_FALSE(summary.unconfirmed_writes);
}

TEST(PrefetchResultTest, CloseDuringNextBatchReportsUnconfirmedWrites) {
  StoragePrefetchRequest request;
  for (int32_t slot : {1, 2}) {
    request.blocks.emplace_back(/*src_block_id=*/-1, slot);
  }
  PrefetchSummary summary;
  PrefetchResult result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/1,
      /*timeout_ms=*/-1,
      [] { return false; },
      [&summary](PrefetchSummary value) { summary = std::move(value); });
  EXPECT_EQ(result.record_batch_result(0, std::vector<uint8_t>{1}),
            PrefetchControl::CONTINUE);
  result.mark_worker_ended(0);
  EXPECT_EQ(summary.stop_reason, PrefetchStopReason::WORKER_FAILED);
  EXPECT_EQ(summary.hits, (std::vector<uint8_t>{1, 0}));
  EXPECT_TRUE(summary.unconfirmed_writes);
}

TEST(PrefetchResultTest, StopsAfterCancellationOrTimeout) {
  bool cancelled = false;
  size_t common_hit_units = 0;
  StoragePrefetchRequest request;
  for (size_t block_index = 0; block_index < 4; ++block_index) {
    BlockTransferInfo info(/*src_block_id=*/-1,
                           /*dst_block_id=*/static_cast<int32_t>(block_index));
    info.transfer_type = TransferType::G2H;
    info.block_type = BlockType::KV;
    request.blocks.emplace_back(info);
  }
  PrefetchResult cancelled_result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/-1,
      [&cancelled] { return cancelled; },
      [&common_hit_units](PrefetchSummary summary) {
        common_hit_units = 0;
        while (common_hit_units < summary.hits.size() &&
               summary.hits[common_hit_units] != 0) {
          ++common_hit_units;
        }
      });
  cancelled = true;
  std::optional<PrefetchControl> control = cancelled_result.record_batch_result(
      /*worker_index=*/0, /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  EXPECT_FALSE(cancelled_result
                   .record_batch_result(/*worker_index=*/0,
                                        /*prefix_hit_units=*/2)
                   .has_value());
  cancelled_result.mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);
  EXPECT_EQ(common_hit_units, 2u);

  PrefetchResult timed_out_result(
      /*worker_count=*/1,
      request,
      /*batch_size=*/2,
      /*timeout_ms=*/1,
      [] { return false; },
      [](PrefetchSummary /*summary*/) {});
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  control = timed_out_result.record_batch_result(
      /*worker_index=*/0, /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
}

TEST(HierarchyBlockManagerPoolTest,
     StoragePrefetchTimeoutWaitsForWorkersToEnd) {
  BlockManagerPool::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(/*worker_count=*/2, /*timeout_ms=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::vector<int32_t> tokens(1025, 83);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  EXPECT_EQ(engine.request().blocks.size(), 8u);
  EXPECT_EQ(engine.request().batch_count(2), 4u);
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  // Host admission marks the state matched when it reserves the prefix.
  // Publish still waits until every worker ends.
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  std::optional<PrefetchControl> control =
      engine.result()->record_batch_result(/*worker_index=*/0,
                                           /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);
  EXPECT_FALSE(completed);
  control = engine.result()->record_batch_result(/*worker_index=*/1,
                                                 /*prefix_hit_units=*/2);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/1, /*worker_ok=*/true);

  EXPECT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::KV), 2u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 256u);
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     StoragePrefetchPublishesOnlyAfterAllTpWorkersEnd) {
  const double fetched_before =
      COUNTER_VALUE(store_prefetch_master_fetched_tokens_total);
  const double sessions_before =
      MULTI_COUNTER_store_prefetch_master_sessions_total
          .get_stats(/*labels=*/{"complete"})
          ->get_value();
  const int64_t samples_before =
      HISTOGRAM_store_prefetch_master_latency_microseconds.count();
  BlockManagerPool::Options options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(/*worker_count=*/2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::vector<int32_t> tokens(1025, 73);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_EQ(engine.dp_rank(), 0u);
  ASSERT_EQ(engine.request().blocks.size(), 8u);
  ASSERT_NE(engine.result(), nullptr);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  // The matched flag is set at reservation. The callback and the published
  // block count still wait for every TP worker.
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());

  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/8);
  EXPECT_FALSE(completed);
  EXPECT_EQ(HISTOGRAM_store_prefetch_master_latency_microseconds.count(),
            samples_before);
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  engine.finish_worker(/*worker_index=*/1, /*hit_units=*/8);

  EXPECT_TRUE(completed);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().has_any_blocks());
  EXPECT_FALSE(sequence->kv_state().prefix_cache_matched());
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  pool.allocate_shared(sequence);
  EXPECT_FALSE(sequence->kv_state().has_any_blocks());
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::KV), 8u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 1024u);
  EXPECT_EQ(COUNTER_VALUE(store_prefetch_master_fetched_tokens_total),
            fetched_before + 1024);
  EXPECT_EQ(MULTI_COUNTER_store_prefetch_master_sessions_total
                .get_stats(/*labels=*/{"complete"})
                ->get_value(),
            sessions_before + 1);
  EXPECT_EQ(HISTOGRAM_store_prefetch_master_latency_microseconds.count(),
            samples_before + 1);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     TypedStoragePrefetchRetainsLongestPrefixWithinHostCapacity) {
  constexpr size_t kPromptTokens = 2 * kUnitTokens + 1;
  BlockManagerPool::Options options = make_typed_cache_options();
  options.enable_kvcache_store(true).host_num_blocks_by_type(
      {{BlockType::SWA, 129}, {BlockType::KV, 2}});
  FakePrefetchEngine engine(/*worker_count=*/2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::vector<int32_t> tokens(kPromptTokens, 79);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  EXPECT_EQ(engine.request().blocks.size(), 1u);

  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/1);
  EXPECT_FALSE(completed);
  engine.finish_worker(/*worker_index=*/1, /*hit_blocks=*/1);
  ASSERT_FALSE(completed);
  // Phase 2 fetches the single trailing SWA block.
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  EXPECT_FALSE(completed);
  engine.finish_worker(/*worker_index=*/1, /*hit_units=*/1);
  ASSERT_TRUE(completed);

  pool.allocate_shared(sequence);
  const Slice<Block> swa_blocks =
      sequence->host_kv_state().blocks(BlockType::SWA);
  ASSERT_EQ(swa_blocks.size(), kUnitTokens / kBaseBlockSize);
  for (size_t i = 0; i + 1 < swa_blocks.size(); ++i) {
    EXPECT_FALSE(swa_blocks[i].is_valid());
  }
  EXPECT_TRUE(swa_blocks.back().is_valid());
  EXPECT_EQ(sequence->host_kv_state().num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(sequence->kv_cache_tokens_num(), kUnitTokens);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     TypedStoragePrefetchStopsAtFirstIncompleteUnit) {
  constexpr size_t kPromptTokens = 2 * kUnitTokens + 1;
  BlockManagerPool::Options options = make_typed_cache_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(/*worker_count=*/2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::vector<int32_t> tokens(kPromptTokens, 79);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), 2u);

  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/0);
  EXPECT_FALSE(completed);
  engine.finish_worker(/*worker_index=*/1, /*hit_units=*/2);

  EXPECT_TRUE(completed);
  EXPECT_FALSE(sequence->host_kv_state().has_any_blocks());
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence->kv_cache_tokens_num(), 0u);
}

TEST(HierarchyBlockManagerPoolTest,
     LinearStorePrefetchDropsKvWhenOptionalCheckpointMisses) {
  constexpr int32_t kChunkStride = 2048;
  constexpr int32_t kKvBlockSize = 128;
  constexpr size_t kPromptTokens = 4228;
  constexpr size_t kCachedTokens = 4224;

  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  auto restore_chunk_stride = folly::makeGuard([original_chunk_stride]() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kChunkStride;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 80}})
      .enable_kvcache_store(true);
  options.kv_block_size(kKvBlockSize);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 80;
  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/8);
  const size_t expected_units = kCachedTokens / kKvBlockSize;
  // Simulate Store having zero LINEAR checkpoints while KV streaming is in
  // flight.
  engine.set_defer_probe(true);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto drain_callbacks = folly::makeGuard([&engine]() {
    engine.drain_workers();
    engine.drain_offloads();
  });
  std::shared_ptr<Request> request =
      make_test_request(std::vector<int32_t>(kPromptTokens, 17));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;

  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });

  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), expected_units);
  EXPECT_EQ(engine.result()->batch_wire_size(), 8u);
  EXPECT_EQ(engine.probed_blocks().size(), expected_units);
  for (const BlockTransferInfo& info : engine.request().blocks) {
    EXPECT_EQ(info.block_type, BlockType::KV);
  }

  // Probe returns all-miss mid-flight -> caps max_useful_blocks to 0 so KV
  // stops right after batch 0 (instead of fetching all remaining batches).
  engine.complete_probe(std::vector<uint8_t>(expected_units, 0));
  const auto control = engine.result()->record_batch_result(/*worker_index=*/0,
                                                            /*prefix_hit=*/8);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);

  ASSERT_TRUE(completed);
  // Zero Phase 2 LINEAR requests dispatched.
  EXPECT_EQ(engine.request_count(), 1u);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence->host_kv_state().shared_blocks_num(BlockType::KV), 0u);
  pool.deallocate(sequence);
}

TEST(HierarchyBlockManagerPoolTest,
     ProbeFailureIncrementsMetricAndDegradesSafely) {
  constexpr int32_t kKvBlockSize = 128;
  constexpr size_t kPromptTokens = 2052;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}})
      .enable_kvcache_store(true);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;

  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/8);
  engine.set_defer_probe(true);
  HierarchyBlockManagerPool pool(options, &engine);
  std::shared_ptr<Request> request =
      make_test_request(std::vector<int32_t>(kPromptTokens, 41));
  Sequence* sequence = request->sequences().front().get();

  const double failed_before = COUNTER_VALUE(store_prefetch_probe_failed_total);
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  ASSERT_EQ(engine.request_count(), 1u);

  engine.fail_probe("simulated probe timeout");
  const auto control = engine.result()->record_batch_result(/*worker_index=*/0,
                                                            /*prefix_hit=*/8);
  ASSERT_TRUE(control.has_value());
  EXPECT_EQ(*control, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);

  ASSERT_TRUE(completed);
  EXPECT_EQ(COUNTER_VALUE(store_prefetch_probe_failed_total),
            failed_before + 1.0);
  EXPECT_EQ(engine.request_count(), 1u);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 0u);
  pool.deallocate(sequence);
}

// Host hit length is the cursor after the prefetch Host probe and before the
// Store GET. A pure Store admission logs host_hit_tokens=0.
TEST(HierarchyBlockManagerPoolTest, PrefetchLogsHostHitBeforeStoreGet) {
  constexpr int32_t kKvBlockSize = 128;
  constexpr size_t kPromptTokens = 4228;
  constexpr size_t kCachedTokens = 4224;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize).enable_kvcache_store(true);
  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/64);
  HierarchyBlockManagerPool pool(options, &engine);
  std::shared_ptr<Request> request =
      make_test_request(std::vector<int32_t>(kPromptTokens, 19));
  Sequence* sequence = request->sequences().front().get();
  google::SetVLOGLevel("hierarchy_block_manager_pool", 1);
  testing::internal::CaptureStderr();
  bool completed = false;
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });
  const std::string logged = testing::internal::GetCapturedStderr();
  const std::string expected =
      "[HostCache][PrefetchHit] sequence_id=-1 host_hit_tokens=0";
  EXPECT_NE(logged.find(expected), std::string::npos) << logged;
  ASSERT_NE(engine.result(), nullptr);
  const size_t expected_units = kCachedTokens / kKvBlockSize;
  ASSERT_EQ(engine.request().blocks.size(), expected_units);
  engine.finish_worker(/*worker_index=*/0, expected_units);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), kCachedTokens);
  pool.deallocate(sequence);
}

namespace {

void seed_host_prefix(BlockManager* leaf, const std::vector<int32_t>& tokens) {
  ASSERT_NE(leaf, nullptr);
  const size_t block_count = tokens.size() / leaf->block_size();
  std::vector<Block> blocks = leaf->allocate(block_count);
  ASSERT_EQ(blocks.size(), block_count);
  leaf->cache(tokens, blocks);
  blocks.clear();
}

struct LinearTailPrefetchCase {
  int32_t chunk_stride;
  int32_t kv_block_size;
  size_t prompt_tokens;
  bool seed_regular_checkpoints;
};

class LinearTailHostPrefetchTest
    : public ::testing::TestWithParam<LinearTailPrefetchCase> {
 protected:
  void SetUp() override {
    int32_t& chunk_stride =
        SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
    original_chunk_stride_ = chunk_stride;
    chunk_stride = GetParam().chunk_stride;
  }

  void TearDown() override {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride_;
  }

 private:
  int32_t original_chunk_stride_ = 0;
};

std::vector<Block> exhaust_free_blocks(BlockManager* leaf, size_t keep_free) {
  const size_t free_blocks = leaf->num_free_blocks();
  CHECK_GE(free_blocks, keep_free);
  return leaf->allocate(free_blocks - keep_free);
}

}  // namespace

TEST(HierarchyBlockManagerPoolTest,
     RestoredLinearCheckpointIsNotOffloadedBackToHost) {
  BlockManagerPool::Options options = make_flat_kv_options();
  options
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 8}})
      .enable_kvcache_store(true);
  options.kv_block_size(options.kv_block_size());
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 8;
  FakePrefetchEngine engine(/*worker_count=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });

  const size_t prefix_tokens = 2 * options.kv_block_size();
  std::shared_ptr<Request> request =
      make_test_request(std::vector<int32_t>(prefix_tokens + 1, 17));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), 2u);

  // Finish Phase 1 KV streaming so Phase 2 LINEAR G2H is now in flight.
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  EXPECT_EQ(engine.request().blocks.front().block_type, BlockType::LINEAR);

  // Another request publishes the same checkpoint while Phase 2 is reading.
  // The existing cache entry keeps its slot and this restore consumes the
  // private slot allocated for the Phase 2 read.
  BlockManager& linear =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::LINEAR).leaf;
  {
    std::vector<Block> published = linear.allocate(1);
    ASSERT_EQ(published.size(), 1u);
    published.front().set_hash_value(
        sequence->block_hashes(options.kv_block_size()).back().data);
    linear.cache(published);
  }
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_TRUE(completed);
  ASSERT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), prefix_tokens);
  const Slice<Block> restored_linear =
      sequence->host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(restored_linear.size(), 1u);
  ASSERT_FALSE(restored_linear.front().is_shared());

  ASSERT_TRUE(pool.allocate(sequence, sequence->num_tokens()));
  dispatch_loads(pool, *sequence);
  ASSERT_EQ(engine.loads_.size(), 1u);
  EXPECT_EQ(std::count_if(engine.loads_.front().infos.begin(),
                          engine.loads_.front().infos.end(),
                          [](const BlockTransferInfo& info) {
                            return info.block_type == BlockType::LINEAR;
                          }),
            1);
  EXPECT_EQ(transfer_count(engine, BlockType::LINEAR), 0u);
}

TEST(HierarchyBlockManagerPoolTest,
     LinearStorePrefetchDoesNotRepeatMatchedPartialUnit) {
  constexpr int32_t kChunkStride = 2048;
  constexpr int32_t kKvBlockSize = 128;
  constexpr size_t kPromptTokens = 10195;
  constexpr size_t kMatchedTailTokens = 9984;
  constexpr size_t kTargetTailTokens = 10112;

  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  auto restore_chunk_stride = folly::makeGuard([original_chunk_stride]() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kChunkStride;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 80}})
      .enable_kvcache_store(true);
  options.kv_block_size(kKvBlockSize);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 80;
  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/2);
  HierarchyBlockManagerPool pool(options, &engine);
  const auto& host = HierarchyPoolTestPeer::host_leaves(pool);
  const std::vector<int32_t> cached_tokens(kMatchedTailTokens, 17);
  seed_host_prefix(host.at(BlockType::KV).leaf.get(), cached_tokens);

  Sequence hash_sequence = make_test_sequence(
      /*index=*/0, std::vector<int32_t>(kPromptTokens, 17));
  std::vector<Block> tail_blocks = host.at(BlockType::LINEAR).leaf->allocate(1);
  ASSERT_EQ(tail_blocks.size(), 1u);
  tail_blocks.front().set_hash_value(
      hash_sequence
          .block_hashes(kKvBlockSize)[kMatchedTailTokens / kKvBlockSize - 1]
          .data);
  host.at(BlockType::LINEAR).leaf->cache(tail_blocks);
  tail_blocks.clear();

  std::shared_ptr<Request> request =
      make_test_request(std::vector<int32_t>(kPromptTokens, 17));
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence] {
    // Fatal assertions must not leave the pool holding unfinished callbacks.
    // Unfinished workers are failed, never reported as successful transfers.
    engine.drain_workers();
    pool.deallocate(sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  });
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });

  ASSERT_NE(engine.result(), nullptr);
  // Batched KV streaming is no longer forced to batch_size=1.
  EXPECT_EQ(engine.result()->batch_wire_size(), 2u);
  ASSERT_EQ(engine.request().blocks.size() * kKvBlockSize,
            kTargetTailTokens - kMatchedTailTokens);
  EXPECT_EQ(engine.probed_blocks().size(), 1u);

  engine.finish_worker(/*worker_index=*/0, engine.request().blocks.size());
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  EXPECT_EQ(engine.request().blocks.front().block_type, BlockType::LINEAR);
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);

  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), kTargetTailTokens);
  pool.deallocate(sequence);
}

TEST_P(LinearTailHostPrefetchTest,
       RetainsTailBoundaryWithoutPublishingRegularCheckpoint) {
  const LinearTailPrefetchCase& test_case = GetParam();
  const size_t kv_block_size = static_cast<size_t>(test_case.kv_block_size);
  const size_t chunk_stride = static_cast<size_t>(test_case.chunk_stride);
  const size_t tail_tokens =
      test_case.prompt_tokens / kv_block_size * kv_block_size;
  const size_t checkpoint_count = tail_tokens / chunk_stride;
  ASSERT_GT(tail_tokens, chunk_stride);
  ASSERT_NE(tail_tokens % chunk_stride, 0u);

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(test_case.kv_block_size)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 80}})
      .enable_kvcache_store(true);
  options.kv_block_size(test_case.kv_block_size);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 80;
  FakePrefetchEngine engine(/*worker_count=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  const auto& host = HierarchyPoolTestPeer::host_leaves(pool);
  BlockManager* linear_leaf = host.at(BlockType::LINEAR).leaf.get();
  const std::vector<int32_t> tokens(test_case.prompt_tokens, 7);
  seed_host_prefix(host.at(BlockType::KV).leaf.get(), tokens);

  Sequence hash_sequence = make_test_sequence(/*index=*/0, tokens);
  std::vector<int32_t> regular_block_ids;
  regular_block_ids.reserve(checkpoint_count);
  if (test_case.seed_regular_checkpoints) {
    // The cache API keeps the final slot live and publishes preceding slots.
    std::vector<Block> regular_blocks =
        linear_leaf->allocate(checkpoint_count + 1);
    ASSERT_EQ(regular_blocks.size(), checkpoint_count + 1);
    for (size_t checkpoint = 0; checkpoint < checkpoint_count; ++checkpoint) {
      regular_block_ids.emplace_back(regular_blocks[checkpoint].id());
    }
    linear_leaf->cache(tokens,
                       regular_blocks,
                       /*existed_shared_blocks_num=*/0,
                       hash_sequence.mm_data(),
                       hash_sequence.block_hashes(test_case.kv_block_size));
    regular_blocks.clear();
  }

  std::vector<Block> tail_blocks = linear_leaf->allocate(1);
  ASSERT_EQ(tail_blocks.size(), 1u);
  const int32_t tail_block_id = tail_blocks.front().id();
  tail_blocks.front().set_hash_value(
      hash_sequence
          .block_hashes(
              test_case.kv_block_size)[tail_tokens / kv_block_size - 1]
          .data);
  linear_leaf->cache(tail_blocks);
  tail_blocks.clear();

  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  bool completed = false;
  auto cleanup = folly::makeGuard([&pool, &engine, sequence] {
    // Fatal assertions must not leave the pool holding unfinished callbacks.
    // Unfinished workers are failed, never reported as successful transfers.
    engine.drain_workers();
    pool.deallocate(sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  });
  pool.prefetch_from_storage(
      request,
      [&completed](std::shared_ptr<Request> /*request*/) { completed = true; });

  ASSERT_TRUE(completed);
  EXPECT_TRUE(sequence->host_kv_state().prefix_cache_matched());
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), tail_tokens);
  const Slice<Block> retained =
      sequence->host_kv_state().blocks(BlockType::LINEAR);
  // Prefetch trim keeps one restore source, the deepest checkpoint.
  ASSERT_EQ(retained.size(), 1u);
  ASSERT_TRUE(retained.front().is_valid());
  EXPECT_EQ(retained.front().id(), tail_block_id);
  EXPECT_TRUE(XXH3Key(retained.front().get_immutable_hash_value()) ==
              hash_sequence.block_hashes(
                  test_case.kv_block_size)[tail_tokens / kv_block_size - 1]);
  pool.deallocate(sequence);
  cleanup.dismiss();

  // Each shorter prompt ends one token beyond a regular boundary, so a hit
  // must restore that exact checkpoint rather than the deeper tail state.
  CompositeBlockManager* host_manager =
      HierarchyPoolTestPeer::host_block_managers(pool).front().get();
  for (size_t checkpoint = 0; checkpoint < checkpoint_count; ++checkpoint) {
    const size_t boundary = (checkpoint + 1) * chunk_stride;
    SCOPED_TRACE(boundary);
    const std::vector<int32_t> shorter_tokens(tokens.begin(),
                                              tokens.begin() + boundary + 1);
    Sequence shorter = make_test_sequence(/*index=*/1, shorter_tokens);
    const auto cleanup_shorter = folly::makeGuard([&pool, &shorter] {
      pool.deallocate(&shorter);
      HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
    });
    host_manager->allocate_shared_for_sequence(&shorter,
                                               shorter.host_kv_state());
    const Slice<Block> source =
        shorter.host_kv_state().blocks(BlockType::LINEAR);
    if (test_case.seed_regular_checkpoints) {
      // A seeded regular checkpoint restores one source. The matched length
      // is a positive multiple of the chunk stride and stops short of the
      // deeper tail that belongs to the long prompt.
      const size_t matched = shorter.host_kv_state().kv_cache_tokens_num();
      EXPECT_GT(matched, 0u);
      EXPECT_EQ(matched % kv_block_size, 0u);
      EXPECT_LE(matched, tail_tokens);
      ASSERT_EQ(source.size(), 1u);
      EXPECT_TRUE(source.front().is_valid());
      EXPECT_NE(source.front().id(), tail_block_id);
    } else {
      EXPECT_EQ(shorter.host_kv_state().kv_cache_tokens_num(), 0u);
      EXPECT_TRUE(source.empty());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    MultiChunkTail,
    LinearTailHostPrefetchTest,
    ::testing::Values(LinearTailPrefetchCase{8, 4, 13, false},
                      LinearTailPrefetchCase{8, 4, 13, true},
                      LinearTailPrefetchCase{8, 4, 21, false},
                      LinearTailPrefetchCase{8, 4, 21, true},
                      LinearTailPrefetchCase{8192, 128, 9000, false},
                      LinearTailPrefetchCase{8192, 128, 9000, true}));

TEST(HierarchyBlockManagerPoolTest,
     PrefillHandoffReusesHostTailAfterBestEffortStoreFailure) {
  constexpr uint32_t kBlockSize = 128;
  const std::vector<int32_t> tokens(kBlockSize, 19);
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .enable_disagg_pd(true)
      .enable_kvcache_store(true)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}});
  options.kv_block_size(static_cast<int32_t>(kBlockSize));
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  HostOffloadStoreResultEngine engine;
  HierarchyBlockManagerPool pool(options, &engine);
  BlockManager& host_linear =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::LINEAR).leaf;
  Sequence first = make_test_sequence(/*index=*/0, tokens);
  const XXH3Key key = first.block_hashes(kBlockSize).front();

  ASSERT_TRUE(pool.allocate(&first, tokens.size()));
  first.kv_state().set_kv_cache_tokens_num(tokens.size());
  first.append_token(23);
  pool.deallocate(&first);
  pool.transfer_blocks();
  ASSERT_EQ(engine.linear_store_attempts(), 1u);
  EXPECT_EQ(engine.linear_store_successes(), 0u);
  ASSERT_EQ(host_linear.probe_prefix_hits({&key, 1}), std::vector<uint8_t>{1});

  // The Store recovers, but the local checkpoint is valid. A second handoff
  // must not repeat D2H or implicitly retry the earlier best-effort put.
  engine.set_store_available();
  Sequence second = make_test_sequence(/*index=*/1, tokens);
  ASSERT_TRUE(pool.allocate(&second, tokens.size()));
  second.kv_state().set_kv_cache_tokens_num(tokens.size());
  second.append_token(23);
  pool.deallocate(&second);
  EXPECT_EQ(HierarchyPoolTestPeer::take_linear_offload_pair(pool), nullptr);
  pool.transfer_blocks();
  EXPECT_EQ(engine.linear_store_attempts(), 1u);
  EXPECT_EQ(engine.linear_store_successes(), 0u);
  EXPECT_EQ(host_linear.probe_prefix_hits({&key, 1}), std::vector<uint8_t>{1});
}

TEST(HierarchyBlockManagerPoolTest,
     DuplicateStoreLinearCheckpointRemainsAnH2DSourceOnly) {
  constexpr uint32_t kBlockSize = 128;
  const std::vector<int32_t> tokens(kBlockSize + 1, 107);
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}})
      .enable_kvcache_store(true);
  options.kv_block_size(static_cast<int32_t>(kBlockSize));
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  FakePrefetchEngine engine(
      /*worker_count=*/1, /*timeout_ms=*/-1, /*batch_size=*/1);
  HierarchyBlockManagerPool pool(options, &engine);
  std::shared_ptr<Request> request = make_test_request(tokens);
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence] {
    engine.drain_workers();
    pool.deallocate(sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  });

  const XXH3Key key = sequence->block_hashes(kBlockSize).front();
  BlockManager& host_linear =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::LINEAR).leaf;

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  // Finish Phase 1 KV -> Phase 2 LINEAR G2H is now in flight.
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 1u);

  // Another request publishes the same LINEAR key while Phase 2 is reading, so
  // Store writes a second physical copy of the key.
  std::vector<Block> published = host_linear.allocate(/*num_blocks=*/1);
  ASSERT_EQ(published.size(), 1u);
  const int32_t published_id = published.front().id();
  published.front().set_hash_value(key.data);
  host_linear.cache(published);
  published.clear();

  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_TRUE(completed);
  pool.allocate_shared(sequence);
  ASSERT_EQ(sequence->kv_cache_tokens_num(), kBlockSize);
  const Slice<Block> host_slots =
      sequence->host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(host_slots.size(), 1u);
  ASSERT_TRUE(host_slots.front().is_valid());
  const int32_t restore_id = host_slots.front().id();
  ASSERT_NE(restore_id, published_id);
  ASSERT_EQ(host_slots.front().ref_count(), 1u);
  ASSERT_EQ(host_linear.probe_prefix_hits({&key, 1}), std::vector<uint8_t>{1});

  // Evict the original mapping before allocation. The retained Store copy
  // still has to remain read-only even when neither the ID nor key is indexed.
  host_linear.reset_prefix_cache();
  ASSERT_TRUE(host_linear.probe_prefix_hits({&key, 1}).empty());
  ASSERT_TRUE(pool.allocate(sequence, tokens.size()));
  ASSERT_EQ(sequence->kv_state().kv_cache_tokens_num(), kBlockSize);
  const std::vector<BlockTransferInfo> loads =
      HierarchyPoolTestPeer::pending_load_infos(pool);
  const auto linear_load = std::find_if(
      loads.begin(), loads.end(), [](const BlockTransferInfo& info) {
        return info.block_type == BlockType::LINEAR;
      });
  ASSERT_NE(linear_load, loads.end());
  EXPECT_EQ(linear_load->transfer_type, TransferType::H2D);
  EXPECT_EQ(linear_load->src_block_id, restore_id);
  EXPECT_EQ(linear_load->dst_block_id,
            sequence->kv_state().blocks(BlockType::LINEAR).front().id());
  EXPECT_EQ(sequence->host_kv_state().blocks(BlockType::LINEAR).front().id(),
            restore_id);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
  HierarchyPoolTestPeer::dispatch_pending_h2d(pool);
}

TEST(HierarchyBlockManagerPoolTest,
     ReleasingChunkedPrefillPublishesCompletedTailLinearCheckpoint) {
  constexpr uint32_t kBlockSize = 128;
  constexpr size_t kTailTokens = 2 * kBlockSize;
  constexpr size_t kPromptTokens = kTailTokens + 1;
  constexpr size_t kLookahead = 1;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(true)
      .num_lookahead_tokens(kLookahead)
      .num_speculative_tokens(1)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}});
  options.kv_block_size(static_cast<int32_t>(kBlockSize));
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  options.block_pools()[BlockType::EMBEDDING] = 64;
  HierarchyBlockManagerPool pool(options, /*engine=*/nullptr);
  Sequence sequence = make_test_sequence(
      /*index=*/0,
      std::vector<int32_t>(kPromptTokens, 19),
      /*enable_schedule_overlap=*/true);
  const auto& host_leaves = HierarchyPoolTestPeer::host_leaves(pool);
  BlockManager& host_kv = *host_leaves.at(BlockType::KV).leaf;
  BlockManager& host_linear = *host_leaves.at(BlockType::LINEAR).leaf;
  const Slice<XXH3Key> hashes = sequence.block_hashes(kBlockSize, kLookahead);
  ASSERT_EQ(hashes.size(), 2u);
  const XXH3Key restore_key = hashes.front();
  const XXH3Key tail_key = hashes.back();
  for (BlockManager* leaf : {&host_kv, &host_linear}) {
    std::vector<Block> blocks = leaf->allocate(/*num_blocks=*/1);
    ASSERT_EQ(blocks.size(), 1u);
    blocks.front().set_hash_value(restore_key.data);
    leaf->cache(blocks);
  }

  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kBlockSize);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool.allocate(&sequence, kTailTokens));
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), kBlockSize);
  ASSERT_EQ(sequence.kv_state().blocks(BlockType::LINEAR).size(), 2u);
  ASSERT_EQ(sequence.host_kv_state().blocks(BlockType::LINEAR).size(), 2u);
  ASSERT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
  HierarchyPoolTestPeer::dispatch_pending_h2d(pool);

  // The tail chunk has run, but the request ends before another allocation
  // can rotate the LINEAR write slot to the front.
  sequence.kv_state().set_kv_cache_tokens_num(kTailTokens);
  ASSERT_EQ(sequence.stage(), SequenceStage::CHUNKED_PREFILL);
  pool.deallocate(&sequence);
  EXPECT_EQ(HierarchyPoolTestPeer::complete_offload_pairs(pool).size(), 2u);
  EXPECT_EQ(host_kv.probe_prefix_hits({&tail_key, 1}), std::vector<uint8_t>{1});
  EXPECT_EQ(host_linear.probe_prefix_hits({&restore_key, 1}),
            std::vector<uint8_t>{1});
  EXPECT_EQ(host_linear.probe_prefix_hits({&tail_key, 1}),
            std::vector<uint8_t>{1});
}

TEST(HierarchyBlockManagerPoolTest,
     PrefillHandoffSavesTailWithoutOverwritingHostRestoreBlock) {
  constexpr uint32_t kBlockSize = 128;
  constexpr size_t kPromptTokens = 2 * kBlockSize;
  constexpr size_t kLookahead = 1;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = 2048;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(true)
      .num_lookahead_tokens(kLookahead)
      .num_speculative_tokens(1)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}});
  options.kv_block_size(static_cast<int32_t>(kBlockSize));
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  options.block_pools()[BlockType::EMBEDDING] = 64;
  HierarchyBlockManagerPool pool(options, /*engine=*/nullptr);
  Sequence sequence = make_test_sequence(
      /*index=*/0,
      std::vector<int32_t>(kPromptTokens, 19),
      /*enable_schedule_overlap=*/true);
  const auto& host_leaves = HierarchyPoolTestPeer::host_leaves(pool);
  BlockManager& host_kv = *host_leaves.at(BlockType::KV).leaf;
  BlockManager& host_linear = *host_leaves.at(BlockType::LINEAR).leaf;
  ASSERT_EQ(sequence.block_hashes(kBlockSize, kLookahead).size(), 1u);
  const XXH3Key old_key = sequence.block_hashes(kBlockSize, kLookahead).front();
  int32_t restore_block_id = -1;
  for (BlockManager* leaf : {&host_kv, &host_linear}) {
    std::vector<Block> blocks = leaf->allocate(1);
    ASSERT_EQ(blocks.size(), 1u);
    blocks.front().set_hash_value(old_key.data);
    leaf->cache(blocks);
    if (leaf == &host_linear) {
      restore_block_id = blocks.front().id();
    }
  }

  pool.allocate_shared(&sequence);
  ASSERT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kBlockSize);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 0u);
  ASSERT_TRUE(pool.allocate(&sequence, kPromptTokens));
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), kBlockSize);
  ASSERT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
  HierarchyPoolTestPeer::dispatch_pending_h2d(pool);
  const Slice<Block> device_linear =
      sequence.kv_state().blocks(BlockType::LINEAR);
  const Slice<Block> host_slots =
      sequence.host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(device_linear.size(), 2u);
  ASSERT_EQ(host_slots.size(), 2u);
  ASSERT_EQ(host_slots.front().id(), restore_block_id);
  EXPECT_FALSE(host_slots.back().is_valid());
  const int32_t tail_device_id = device_linear.back().id();
  ASSERT_NE(tail_device_id, device_linear.front().id());

  // Complete Prefill and commit the first generation before P releases it.
  sequence.kv_state().set_kv_cache_tokens_num(kPromptTokens);
  sequence.append_token(-1);
  sequence.update_last_step_token(Token(23), /*token_offset=*/0);
  ASSERT_EQ(sequence.stage(), SequenceStage::DECODE);
  const auto next_hashes = sequence.block_hashes(kBlockSize, kLookahead);
  ASSERT_GT(next_hashes.size(), 1u);
  const XXH3Key new_key = next_hashes[1];
  ASSERT_NE(old_key.to_hex(), new_key.to_hex());
  pool.deallocate(&sequence);

  std::shared_ptr<OffloadBlockPair> tail_pair =
      HierarchyPoolTestPeer::take_linear_offload_pair(pool);
  ASSERT_NE(tail_pair, nullptr);
  EXPECT_EQ(tail_pair->src.id(), tail_device_id);
  EXPECT_TRUE(tail_pair->dst.is_valid());
  const int32_t tail_host_id = tail_pair->dst.id();
  EXPECT_NE(tail_host_id, restore_block_id);
  EXPECT_EQ(tail_pair->checkpoint_row, 0u);
  EXPECT_EQ(XXH3Key(tail_pair->dst.get_immutable_hash_value()).to_hex(),
            new_key.to_hex());
  EXPECT_TRUE(host_linear.probe_prefix_hits({&new_key, 1}).empty());
  HierarchyPoolTestPeer::enqueue_offload_pair(pool, std::move(tail_pair));
  EXPECT_EQ(HierarchyPoolTestPeer::complete_offload_pairs(pool).size(), 2u);
  EXPECT_EQ(host_kv.probe_prefix_hits({&new_key, 1}), std::vector<uint8_t>{1});

  // Re-probe Host with a cold device: MTP's key also includes the token
  // after the checkpoint, so the replay supplies the same lookahead token.
  CompositeBlockManager& host_manager =
      *HierarchyPoolTestPeer::host_block_managers(pool).front();
  Sequence old_replay = make_test_sequence(
      /*index=*/1, std::vector<int32_t>(kBlockSize + 2, 19));
  host_manager.allocate_shared_for_sequence(&old_replay,
                                            old_replay.host_kv_state());
  EXPECT_EQ(old_replay.host_kv_state().kv_cache_tokens_num(), kBlockSize);
  const Slice<Block> old_linear =
      old_replay.host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(old_linear.size(), 1u);
  EXPECT_EQ(old_linear.front().id(), restore_block_id);

  std::vector<int32_t> tail_tokens(kPromptTokens + 2, 19);
  tail_tokens[kPromptTokens] = 23;
  Sequence tail_replay = make_test_sequence(/*index=*/2, tail_tokens);
  host_manager.allocate_shared_for_sequence(&tail_replay,
                                            tail_replay.host_kv_state());
  EXPECT_EQ(tail_replay.host_kv_state().kv_cache_tokens_num(), kPromptTokens);
  const Slice<Block> tail_linear =
      tail_replay.host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(tail_linear.size(), 1u);
  EXPECT_EQ(tail_linear.front().id(), tail_host_id);
}

TEST(HierarchyBlockManagerPoolTest, PrefillOffloadsOnlyTailLinearCheckpoint) {
  constexpr int32_t kChunkSize = 4096;
  constexpr uint32_t kBlockSize = 128;
  constexpr size_t kTailCheckpoint = 2 * kChunkSize + 1024;
  constexpr size_t kPromptTokens = kTailCheckpoint + 1;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = kChunkSize;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .num_blocks(128)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 16}});
  options.kv_block_size(static_cast<int32_t>(kBlockSize));
  options.block_pools()[BlockType::KV] = 128;
  options.block_pools()[BlockType::LINEAR] = 16;
  HierarchyBlockManagerPool pool(options, /*engine=*/nullptr);
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(kPromptTokens, 7));
  const auto cleanup = folly::makeGuard([&pool, &sequence] {
    pool.deallocate(&sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  });
  ASSERT_TRUE(pool.allocate(&sequence, kPromptTokens));

  size_t previous_kv_blocks = 0;
  for (const size_t cached_tokens : {size_t{kChunkSize},
                                     size_t{2 * kChunkSize},
                                     kTailCheckpoint - 1,
                                     kTailCheckpoint}) {
    SCOPED_TRACE(cached_tokens);
    sequence.kv_state().set_kv_cache_tokens_num(cached_tokens);
    ASSERT_TRUE(pool.allocate(&sequence, kPromptTokens));
    const auto stored = HierarchyPoolTestPeer::complete_offload_pairs(pool);

    const auto hashes = sequence.block_hashes(kBlockSize);
    const size_t kv_blocks = cached_tokens / kBlockSize;
    const bool offloads_linear = cached_tokens == kTailCheckpoint;
    EXPECT_EQ(stored.size(), kv_blocks - previous_kv_blocks + offloads_linear);
    for (size_t i = previous_kv_blocks; i < kv_blocks; ++i) {
      const std::string key(reinterpret_cast<const char*>(hashes[i].data),
                            XXH3_128BITS_HASH_VALUE_LEN);
      EXPECT_EQ(stored.count({BlockType::KV, key}), 1u);
      EXPECT_EQ(stored.count({BlockType::LINEAR, key}),
                offloads_linear && i == kv_blocks - 1 ? 1u : 0u);
    }
    previous_kv_blocks = kv_blocks;
  }
}

TEST(HierarchyBlockManagerPoolTest,
     DecodeLinearOffloadKeepsLiveSlotWithInflightReferences) {
  constexpr int32_t kKvBlockSize = 4;
  constexpr size_t kAcceptedLength = 1;
  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_stride = folly::makeGuard([original_chunk_stride] {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kKvBlockSize;

  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap);
    BlockManagerPool::Options options = make_flat_kv_options();
    options.kv_block_size(kKvBlockSize)
        .host_num_blocks_by_type(
            {{BlockType::KV, 128}, {BlockType::LINEAR, 64}})
        .enable_prefix_cache(false)
        .enable_disagg_pd(true)
        .instance_is_decode(true)
        .enable_kvcache_store(true)
        .num_speculative_tokens(kAcceptedLength)
        .enable_schedule_overlap(overlap);
    options.kv_block_size(kKvBlockSize);
    options.block_pools()[BlockType::KV] = options.num_blocks();
    options.block_pools()[BlockType::LINEAR] = 64;
    options.block_pools()[BlockType::EMBEDDING] = 64;
    HierarchyBlockManagerPool pool(options,
                                   /*engine=*/nullptr);
    CompositeBlockManager* device =
        HierarchyPoolTestPeer::device_composite(pool);
    const auto& host_leaves = HierarchyPoolTestPeer::host_leaves(pool);
    std::map<BlockType, size_t> device_free_before;
    std::map<BlockType, size_t> host_free_before;
    for (const BlockType type : {BlockType::KV, BlockType::LINEAR}) {
      device_free_before.emplace(
          type, device->leaf_entries().at(type).leaf->num_free_blocks());
      host_free_before.emplace(type,
                               host_leaves.at(type).leaf->num_free_blocks());
    }

    Sequence sequence = make_test_sequence(
        /*index=*/0, std::vector<int32_t>(9, 103), overlap);
    auto cleanup = folly::makeGuard([&pool, &sequence] {
      pool.deallocate(&sequence);
      HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
    });
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/9));
    sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
    ASSERT_EQ(sequence.stage(), SequenceStage::DECODE);
    auto append_generated_token = [&sequence, overlap](int32_t token_id) {
      if (overlap) {
        sequence.append_token(/*fake placeholder=*/-1);
        sequence.update_last_step_token(Token(token_id), /*token_offset=*/0);
      } else {
        sequence.append_token(token_id);
      }
    };
    append_generated_token(104);
    append_generated_token(105);
    append_generated_token(106);
    ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 11u);
    sequence.set_accepted_length(0);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
    // 11 cached tokens complete two ordinary KV chunks (block_size 4), which
    // collect_offload_pairs legitimately queues for host offload regardless
    // of LINEAR state. The absence of a LINEAR pair is what this step is
    // actually verifying: no checkpoint has completed yet.
    ASSERT_EQ(HierarchyPoolTestPeer::take_linear_offload_pair(pool), nullptr);

    const Slice<Block> hbm_before =
        sequence.kv_state().blocks(BlockType::LINEAR);
    const Slice<Block> host_before =
        sequence.host_kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(hbm_before.size(), 2u);
    ASSERT_EQ(host_before.size(), 2u);
    EXPECT_FALSE(host_before.front().is_valid());
    EXPECT_FALSE(host_before.back().is_valid());
    const int32_t hbm_checkpoint_id = hbm_before.back().id();
    const int32_t hbm_old_front_id = hbm_before.front().id();
    // The pipeline lag puts the completed checkpoint at front under overlap.
    const int32_t expected_hbm_checkpoint_id =
        overlap ? hbm_old_front_id : hbm_checkpoint_id;

    std::vector<Block> inflight_blocks;
    inflight_blocks.reserve(hbm_before.size());
    inflight_blocks.emplace_back(hbm_before.front());
    inflight_blocks.emplace_back(hbm_before.back());
    ASSERT_GT(hbm_before.front().ref_count(), 1u);
    ASSERT_GT(hbm_before.back().ref_count(), 1u);

    append_generated_token(107);
    ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 12u);
    sequence.set_accepted_length(kAcceptedLength);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));

    const Slice<Block> hbm_after =
        sequence.kv_state().blocks(BlockType::LINEAR);
    const Slice<Block> host_after =
        sequence.host_kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(hbm_after.size(), 2u);
    ASSERT_EQ(host_after.size(), 2u);
    EXPECT_FALSE(host_after.front().is_valid());
    EXPECT_FALSE(host_after.back().is_valid());
    EXPECT_EQ(hbm_after.front().id(), hbm_checkpoint_id);
    EXPECT_NE(hbm_after.back().id(), hbm_old_front_id);
    EXPECT_NE(hbm_after.back().id(), hbm_checkpoint_id);
    EXPECT_EQ(hbm_after.back().ref_count(), 1u);

    std::shared_ptr<OffloadBlockPair> pair =
        HierarchyPoolTestPeer::take_linear_offload_pair(pool);
    ASSERT_NE(pair, nullptr);
    EXPECT_EQ(pair->block_type, BlockType::LINEAR);
    EXPECT_TRUE(pair->dst.is_valid());
    EXPECT_EQ(pair->src.id(), expected_hbm_checkpoint_id);
    EXPECT_NE(pair->src.id(), hbm_after.back().id());
    EXPECT_EQ(pair->checkpoint_row, kAcceptedLength);
    EXPECT_EQ(pair->src.ref_count(), overlap ? 2u : 3u);
    EXPECT_EQ(pair->dst.ref_count(), 1u);
    HierarchyPoolTestPeer::enqueue_offload_pair(pool, std::move(pair));

    // Release the sequence, in-flight references, and queue; KV and LINEAR
    // blocks in both tiers should be reclaimed.
    pool.deallocate(&sequence);
    inflight_blocks.clear();
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
    cleanup.dismiss();
    device->reset_prefix_cache();
    HierarchyPoolTestPeer::host_block_managers(pool)
        .front()
        ->reset_prefix_cache();
    EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
    EXPECT_FALSE(pool.has_pending_async_block_release());
    for (const BlockType type : {BlockType::KV, BlockType::LINEAR}) {
      EXPECT_EQ(device->leaf_entries().at(type).leaf->num_free_blocks(),
                device_free_before.at(type));
      EXPECT_EQ(host_leaves.at(type).leaf->num_free_blocks(),
                host_free_before.at(type));
    }
  }
}

// Decode LINEAR window around a checkpoint boundary.
//
// Prefix cache is off here, so the HBM stride is max(KV block, chunk). This
// test pins the chunk to the KV block. Host LINEAR keeps prefix cache and
// uses the KV block, so both tiers share the same grid.
// Decode retains the latest output as the read source and allocates a write
// slot when needed. The completed span is [cached - accepted - 1, cached). At a
// boundary, collect retains the checkpoint source and allocation selects a
// private write slot. An exclusive single HBM slot advances in place below
// the boundary.
TEST(HierarchyBlockManagerPoolTest, DecodeLinearCheckpointWindowFollowsCursor) {
  constexpr int32_t kKvBlockSize = 8;
  constexpr int32_t kPrefillChunkSize = 8;
  constexpr size_t kSpeculativeTokens = 3;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}})
      .enable_prefix_cache(false)
      .enable_disagg_pd(true)
      .instance_is_decode(true)
      .enable_kvcache_store(true)
      .num_speculative_tokens(kSpeculativeTokens)
      .enable_schedule_overlap(false);
  options.kv_block_size(kKvBlockSize);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  options.block_pools()[BlockType::EMBEDDING] = 64;

  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  auto restore_stride = folly::makeGuard([original_chunk_stride]() {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  // Chunk equals the KV block, so prefix-cache-off HBM and prefix-cache-on
  // Host use the same checkpoint grid.
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kPrefillChunkSize;

  HierarchyBlockManagerPool pool(options,
                                 /*engine=*/nullptr);

  auto linear_ids = [](const KVCacheState& state) {
    const Slice<Block> blocks = state.blocks(BlockType::LINEAR);
    std::vector<int32_t> ids;
    ids.reserve(blocks.size());
    for (const Block& block : blocks) {
      ids.emplace_back(block.id());
    }
    return ids;
  };

  // Prompt already covers checkpoint 8. Decode starts with one live slot on
  // each tier. The next boundary under test is 16.
  Sequence overlap_off =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(10, 103));
  ASSERT_TRUE(pool.allocate(&overlap_off, /*num_tokens=*/10));
  overlap_off.kv_state().set_kv_cache_tokens_num(10);
  overlap_off.host_kv_state().set_kv_cache_tokens_num(8);
  ASSERT_EQ(linear_ids(overlap_off.kv_state()).size(), 1u);
  const int32_t hbm_live = linear_ids(overlap_off.kv_state()).front();

  // Overlap off writes the token index. append_token records the index before
  // the increment, so four generated tokens leave HBM cached tokens at 13.
  // 13 plus a 4-token speculative step reaches 17 and crosses 16.
  // cached - accepted is still below 16, so nothing is offloaded.
  overlap_off.kv_state().set_kv_cache_tokens_num(17);
  overlap_off.append_token(104);
  overlap_off.append_token(105);
  overlap_off.append_token(106);
  overlap_off.append_token(107);
  ASSERT_EQ(overlap_off.num_tokens(), 14u);
  ASSERT_EQ(overlap_off.kv_state().kv_cache_tokens_num(), 13u);
  overlap_off.set_accepted_length(0);
  ASSERT_TRUE(pool.allocate(&overlap_off, /*num_tokens=*/17));
  const std::vector<int32_t> hbm_window = linear_ids(overlap_off.kv_state());
  ASSERT_EQ(hbm_window.size(), 2u);
  // Host offload appends the fresh write. The filled slot stays at the front
  // so collect can move it.
  EXPECT_EQ(hbm_window.front(), hbm_live);
  EXPECT_NE(hbm_window.back(), hbm_live);
  // 13 and 8 share a KV block, so the window grows without an offload pair.
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);
  const int32_t hbm_next = hbm_window.back();

  // The new cursor has not crossed a boundary. Host offload preserves the
  // completed result at the front and the exclusive write at the back.
  overlap_off.kv_state().set_kv_cache_tokens_num(14);
  overlap_off.set_accepted_length(0);
  ASSERT_EQ(overlap_off.kv_state().kv_cache_tokens_num() -
                overlap_off.accepted_length(),
            14u);
  ASSERT_TRUE(pool.allocate(&overlap_off, /*num_tokens=*/18));
  ASSERT_EQ(linear_ids(overlap_off.kv_state()).size(), 2u);
  // The exclusive window swaps. The previous write becomes the read source
  // and the other exclusive slot becomes the live write.
  EXPECT_EQ(linear_ids(overlap_off.kv_state()).front(), hbm_next);
  EXPECT_EQ(linear_ids(overlap_off.kv_state()).back(), hbm_live);
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(pool), 0u);

  // n-1 result. append_token records the index before the increment, so two
  // generated tokens leave the cursor at 15. The completed span crosses 16
  // only when the cursor itself is the boundary.
  // D2H retains the completed back slot. Allocation keeps it as the read
  // source and rotates the exclusive previous front into the write position.
  overlap_off.append_token(108);
  overlap_off.append_token(109);
  overlap_off.kv_state().set_kv_cache_tokens_num(16);
  overlap_off.set_accepted_length(0);
  ASSERT_EQ(overlap_off.kv_state().kv_cache_tokens_num(), 16u);
  ASSERT_TRUE(pool.allocate(&overlap_off, /*num_tokens=*/20));
  ASSERT_EQ(linear_ids(overlap_off.kv_state()).size(), 2u);
  EXPECT_EQ(linear_ids(overlap_off.kv_state()).front(), hbm_live);
  EXPECT_EQ(linear_ids(overlap_off.kv_state()).back(), hbm_next);
  EXPECT_EQ(
      overlap_off.kv_state().blocks(BlockType::LINEAR).front().ref_count(), 2u);
  EXPECT_EQ(overlap_off.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  {
    const std::shared_ptr<OffloadBlockPair> pair =
        HierarchyPoolTestPeer::take_linear_offload_pair(pool);
    ASSERT_NE(pair, nullptr);
    EXPECT_EQ(pair->block_type, BlockType::LINEAR);
    EXPECT_TRUE(pair->dst.is_valid());
    EXPECT_EQ(pair->src.id(), hbm_live);
    EXPECT_NE(pair->src.id(),
              overlap_off.kv_state().blocks(BlockType::LINEAR).back().id());
    HierarchyPoolTestPeer::enqueue_offload_pair(pool, pair);
  }
  HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
  EXPECT_EQ(
      overlap_off.kv_state().blocks(BlockType::LINEAR).front().ref_count(), 1u);

  // Overlap on writes the n-2 cursor. update_last_step_token records
  // cur_generated_token_idx_ before incrementing it. After four commits the
  // HBM cache cursor is 13 while num_tokens is already 14. The manager reads
  // overlap from its options, not from the sequence.
  options.enable_schedule_overlap(true);
  HierarchyBlockManagerPool overlap_pool(options,
                                         /*engine=*/nullptr);
  Sequence overlap_on = make_test_sequence(
      /*index=*/1,
      std::vector<int32_t>(10, 203),
      /*enable_schedule_overlap=*/true);
  ASSERT_TRUE(overlap_pool.allocate(&overlap_on, /*num_tokens=*/10));
  overlap_on.kv_state().set_kv_cache_tokens_num(18);
  overlap_on.host_kv_state().set_kv_cache_tokens_num(8);
  ASSERT_EQ(linear_ids(overlap_on.kv_state()).size(), 1u);
  const int32_t overlap_hbm_live = linear_ids(overlap_on.kv_state()).front();

  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(204), /*token_offset=*/0);
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(205), /*token_offset=*/0);
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(206), /*token_offset=*/0);
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(207), /*token_offset=*/0);
  ASSERT_EQ(overlap_on.num_tokens(), 14u);
  ASSERT_EQ(overlap_on.kv_state().kv_cache_tokens_num(), 13u);
  ASSERT_EQ(overlap_on.accepted_length(), 0u);
  ASSERT_TRUE(overlap_pool.allocate(&overlap_on, /*num_tokens=*/18));
  const std::vector<int32_t> overlap_hbm = linear_ids(overlap_on.kv_state());
  ASSERT_EQ(overlap_hbm.size(), 2u);
  EXPECT_EQ(overlap_hbm.front(), overlap_hbm_live);
  EXPECT_NE(overlap_hbm.back(), overlap_hbm_live);
  // 13 and 8 share a KV block, so the overlap window grows without a pair.
  EXPECT_EQ(HierarchyPoolTestPeer::pending_offload_pair_count(overlap_pool),
            0u);

  // Three commits advance the overlap cursor to 16. D2H retains the completed
  // front. Allocation then drops that slot and advances the exclusive back
  // in place.
  const int32_t overlap_hbm_next = overlap_hbm.back();
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(208), /*token_offset=*/0);
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(209), /*token_offset=*/0);
  overlap_on.append_token(/*fake placeholder=*/-1);
  overlap_on.update_last_step_token(Token(210), /*token_offset=*/0);
  ASSERT_EQ(overlap_on.num_tokens(), 17u);
  ASSERT_EQ(overlap_on.kv_state().kv_cache_tokens_num(), 16u);
  ASSERT_EQ(overlap_on.accepted_length(), 0u);
  ASSERT_TRUE(overlap_pool.allocate(&overlap_on, /*num_tokens=*/20));
  const std::vector<int32_t> overlap_hbm_after =
      linear_ids(overlap_on.kv_state());
  ASSERT_EQ(overlap_hbm_after.size(), 1u);
  EXPECT_EQ(overlap_hbm_after.back(), overlap_hbm_next);
  EXPECT_NE(overlap_hbm_after.back(), overlap_hbm_live);
  EXPECT_EQ(overlap_on.kv_state().blocks(BlockType::LINEAR).front().ref_count(),
            1u);
  EXPECT_EQ(overlap_on.kv_state().blocks(BlockType::LINEAR).back().ref_count(),
            1u);
  {
    const std::shared_ptr<OffloadBlockPair> pair =
        HierarchyPoolTestPeer::take_linear_offload_pair(overlap_pool);
    ASSERT_NE(pair, nullptr);
    EXPECT_EQ(pair->block_type, BlockType::LINEAR);
    EXPECT_TRUE(pair->dst.is_valid());
    EXPECT_EQ(pair->src.id(), overlap_hbm_live);
    EXPECT_NE(pair->src.id(), overlap_hbm_after.back());
    HierarchyPoolTestPeer::enqueue_offload_pair(overlap_pool, pair);
  }
  HierarchyPoolTestPeer::release_pending_offload_pairs(overlap_pool);
}

TEST(HierarchyBlockManagerPoolTest,
     OverlapDecodeOffloadsWithEmptyLinearHostSlots) {
  constexpr int32_t kKvBlockSize = 4;
  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_stride = folly::makeGuard([original_chunk_stride] {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kKvBlockSize;

  for (const bool host_has_capacity : {false, true}) {
    SCOPED_TRACE(host_has_capacity);
    BlockManagerPool::Options options = make_flat_kv_options();
    options.kv_block_size(kKvBlockSize)
        .host_num_blocks_by_type(
            {{BlockType::KV, 128}, {BlockType::LINEAR, 16}})
        .enable_prefix_cache(false)
        .enable_disagg_pd(true)
        .instance_is_decode(true)
        .enable_kvcache_store(true)
        .num_speculative_tokens(1)
        .enable_schedule_overlap(true);
    options.kv_block_size(kKvBlockSize);
    options.block_pools()[BlockType::KV] = options.num_blocks();
    options.block_pools()[BlockType::LINEAR] = 16;
    options.block_pools()[BlockType::EMBEDDING] = 64;
    HierarchyBlockManagerPool pool(options, /*engine=*/nullptr);
    BlockManager* host_leaf = HierarchyPoolTestPeer::host_leaves(pool)
                                  .at(BlockType::LINEAR)
                                  .leaf.get();
    const size_t host_free_before = host_leaf->num_free_blocks();
    Sequence sequence = make_test_sequence(
        /*index=*/0,
        std::vector<int32_t>(9, 103),
        /*enable_schedule_overlap=*/true);
    auto cleanup = folly::makeGuard([&pool, &sequence] {
      pool.deallocate(&sequence);
      HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
    });
    ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/9));
    sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
    auto append_generated_token = [&sequence](int32_t token_id) {
      sequence.append_token(/*fake placeholder=*/-1);
      sequence.update_last_step_token(Token(token_id), /*token_offset=*/0);
    };
    append_generated_token(104);
    append_generated_token(105);
    append_generated_token(106);
    sequence.set_accepted_length(0);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
    ASSERT_EQ(sequence.host_kv_state().num_blocks(BlockType::LINEAR), 2u);
    std::vector<Block> host_held;
    if (!host_has_capacity) {
      host_held = exhaust_free_blocks(host_leaf, /*keep_free=*/0);
      ASSERT_EQ(host_leaf->num_free_blocks(), 0u);
    }
    append_generated_token(107);
    sequence.set_accepted_length(1);
    ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 12u);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
    const Slice<Block> repaired =
        sequence.host_kv_state().blocks(BlockType::LINEAR);
    ASSERT_EQ(repaired.size(), 2u);
    EXPECT_FALSE(repaired.front().is_valid());
    EXPECT_FALSE(repaired.back().is_valid());
    EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 12u);
    std::shared_ptr<OffloadBlockPair> pair =
        HierarchyPoolTestPeer::take_linear_offload_pair(pool);
    if (host_has_capacity) {
      ASSERT_NE(pair, nullptr);
      EXPECT_TRUE(pair->dst.is_valid());
      EXPECT_EQ(pair->checkpoint_row, 1u);
    } else {
      EXPECT_EQ(pair, nullptr);
    }
    pair.reset();
    host_held.clear();
    pool.deallocate(&sequence);
    HierarchyPoolTestPeer::release_pending_offload_pairs(pool);
    cleanup.dismiss();
    host_leaf->reset_prefix_cache();
    EXPECT_EQ(host_leaf->num_free_blocks(), host_free_before);
  }
}

TEST(HierarchyBlockManagerPoolTest,
     DecodeLinearCheckpointRowTracksBoundaryOvershoot) {
  constexpr size_t kCheckpointStride = 8;
  constexpr size_t kAcceptedLength = 3;
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(16, 103));
  sequence.set_accepted_length(kAcceptedLength);

  for (size_t hbm_tokens = 8; hbm_tokens <= 10; ++hbm_tokens) {
    sequence.kv_state().set_kv_cache_tokens_num(hbm_tokens);
    const std::optional<size_t> checkpoint_row =
        last_decode_step_checkpoint_row(sequence, kCheckpointStride);
    ASSERT_TRUE(checkpoint_row.has_value());
    // The checkpoint must describe the hashed prefix ending at token 8,
    // even when verification commits tokens beyond that boundary.
    EXPECT_EQ(checkpoint_row.value(), kAcceptedLength - (hbm_tokens - 8));
    EXPECT_TRUE(
        last_decode_step_crosses_checkpoint(sequence, kCheckpointStride));
  }

  sequence.kv_state().set_kv_cache_tokens_num(12);
  EXPECT_FALSE(
      last_decode_step_checkpoint_row(sequence, kCheckpointStride).has_value());
  EXPECT_FALSE(
      last_decode_step_crosses_checkpoint(sequence, kCheckpointStride));

  sequence.kv_state().set_kv_cache_tokens_num(2049);
  EXPECT_EQ(
      last_decode_step_checkpoint_row(sequence, /*checkpoint_stride=*/512),
      kAcceptedLength - 1);
}

TEST(HierarchyBlockManagerPoolTest,
     DecodeLinearOffloadUsesCanonicalMtpCheckpointHash) {
  // Decode checkpoints on a chunk boundary, keyed by its final KV block.
  constexpr int32_t kPrefillChunkSize = 16;
  constexpr int32_t kKvBlockSize = 4;
  // One accepted draft token. The completed span is
  // [cached - accepted - 1, cached) and ends at the chunk boundary at 16.
  constexpr size_t kAcceptedLength = 1;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 64}})
      .enable_prefix_cache(false)
      .num_lookahead_tokens(/*value=*/1)
      .enable_disagg_pd(true)
      .instance_is_decode(true)
      .enable_kvcache_store(true)
      .num_speculative_tokens(kAcceptedLength)
      .enable_schedule_overlap(false);
  options.kv_block_size(kKvBlockSize);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 64;
  options.block_pools()[BlockType::EMBEDDING] = 64;

  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_stride = folly::makeGuard([original_chunk_stride] {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kPrefillChunkSize;

  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(13, 103));
  const auto cleanup = folly::makeGuard([&pool, &sequence] {
    pool.deallocate(&sequence);
    pool.transfer_blocks();
  });
  ASSERT_TRUE(pool.allocate(&sequence, /*num_tokens=*/13));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  ASSERT_EQ(sequence.stage(), SequenceStage::DECODE);
  ASSERT_EQ(sequence.kv_state().num_blocks(BlockType::LINEAR), 1u);

  // append_token records the index before the increment. Three generated
  // tokens leave the cursor at 15. The next speculative step can cross 16,
  // so the HBM window needs two slots.
  sequence.append_token(104);
  sequence.append_token(105);
  sequence.append_token(106);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 15u);
  sequence.set_accepted_length(0);
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 3u);
  EXPECT_EQ(transfer_count(engine, BlockType::LINEAR), 0u);

  const Slice<Block> hbm_before = sequence.kv_state().blocks(BlockType::LINEAR);
  const Slice<Block> host_before =
      sequence.host_kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(hbm_before.size(), 2u);
  ASSERT_EQ(host_before.size(), 2u);
  const int32_t hbm_checkpoint_id = hbm_before.front().id();
  const int32_t hbm_live_id = hbm_before.back().id();
  EXPECT_FALSE(host_before.front().is_valid());
  EXPECT_FALSE(host_before.back().is_valid());

  // The next token commits the checkpoint in the live slot. The offload
  // pins it, so allocation must keep it as the read slot and use the other
  // slot for the next write.
  sequence.append_token(107);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 16u);
  sequence.set_accepted_length(kAcceptedLength);
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  // Overlap retains completed KV blocks after collect has queued the pair.
  // Holding them across transfer_blocks checks that the queued copy still
  // completes while those keepalives are alive.
  const std::vector<Block> inflight = sequence.get_inflight_blocks();

  const auto hbm_after = sequence.kv_state().blocks(BlockType::LINEAR);
  ASSERT_EQ(hbm_after.size(), 2u);
  EXPECT_EQ(hbm_after.front().id(), hbm_live_id);
  EXPECT_EQ(hbm_after.back().id(), hbm_checkpoint_id);
  EXPECT_EQ(sequence.host_kv_state().num_blocks(BlockType::LINEAR), 2u);
  pool.transfer_blocks();
  ASSERT_FALSE(engine.offloads_.empty());
  const auto& infos = engine.offloads_.back().infos;
  const auto checkpoint_kv = std::find_if(
      infos.begin(), infos.end(), [](const BlockTransferInfo& info) {
        return info.block_type == BlockType::KV;
      });
  ASSERT_NE(checkpoint_kv, infos.end());
  EXPECT_EQ(
      XXH3Key(checkpoint_kv->hash_key),
      sequence.block_hashes(
          kKvBlockSize,
          /*num_lookahead_tokens=*/1)[kPrefillChunkSize / kKvBlockSize - 1]);
  const auto linear = std::find_if(
      infos.begin(), infos.end(), [](const BlockTransferInfo& info) {
        return info.block_type == BlockType::LINEAR;
      });
  ASSERT_NE(linear, infos.end());
  EXPECT_EQ(linear->src_block_id, hbm_live_id);
  EXPECT_GT(linear->dst_block_id, 0);
  EXPECT_EQ(linear->checkpoint_row, kAcceptedLength);
  EXPECT_EQ(
      XXH3Key(linear->hash_key),
      sequence.block_hashes(
          kKvBlockSize,
          /*num_lookahead_tokens=*/1)[kPrefillChunkSize / kKvBlockSize - 1]);

  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      original_chunk_stride;
}

TEST(HierarchyBlockManagerPoolTest, DecodeOffloadsKvWithExtraHbmReference) {
  constexpr int32_t kBlockSize = 4;
  constexpr size_t kPreviousBoundary = 8;
  constexpr size_t kCheckpoint = 12;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 16}})
      .num_lookahead_tokens(/*value=*/1)
      .enable_disagg_pd(true)
      .instance_is_decode(true)
      .enable_kvcache_store(true)
      .num_speculative_tokens(1);
  options.kv_block_size(kBlockSize);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 16;
  options.block_pools()[BlockType::EMBEDDING] = 16;
  const int32_t original_chunk_stride =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_stride = folly::makeGuard([original_chunk_stride] {
    SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
        original_chunk_stride;
  });
  SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill() =
      kBlockSize;

  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  const auto shutdown =
      folly::makeGuard([&pool, &engine] { shutdown_pool(pool, engine); });
  Sequence sequence =
      make_test_sequence(/*index=*/0, std::vector<int32_t>(9, 103));
  const auto cleanup = folly::makeGuard([&pool, &sequence] {
    pool.deallocate(&sequence);
    pool.transfer_blocks();
  });
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  sequence.host_kv_state().set_kv_cache_tokens_num(kPreviousBoundary);
  sequence.append_token(104);
  sequence.append_token(105);
  sequence.append_token(106);
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  sequence.append_token(107);
  sequence.set_accepted_length(1);
  ASSERT_EQ(sequence.kv_cache_tokens_num(), kCheckpoint);
  const Block& kv_block = sequence.kv_state().blocks(BlockType::KV)[2];
  const int32_t kv_id = kv_block.id();
  {
    const Block keepalive = kv_block;
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
    EXPECT_EQ(keepalive.ref_count(), 4u);
    pool.transfer_blocks();
    EXPECT_EQ(transfer_count(engine, BlockType::LINEAR), 1u);
    ASSERT_EQ(transfer_count(engine, BlockType::KV), 1u);
    ASSERT_FALSE(engine.offloads_.empty());
    const auto& infos = engine.offloads_.back().infos;
    const auto kv = std::find_if(
        infos.begin(), infos.end(), [](const BlockTransferInfo& info) {
          return info.block_type == BlockType::KV;
        });
    ASSERT_NE(kv, infos.end());
    EXPECT_EQ(kv->src_block_id, kv_id);
    EXPECT_EQ(XXH3Key(kv->hash_key),
              sequence.block_hashes(kBlockSize, /*num_lookahead_tokens=*/1)[2]);
    EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kCheckpoint);
  }
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &sequence);
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 1u);
  EXPECT_EQ(transfer_count(engine, BlockType::LINEAR), 1u);
}

TEST(HierarchyBlockManagerPoolTest, FlatKvDecodeOffloadsFullBlockOnDeallocate) {
  constexpr size_t kBlockSize = 128;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = 4 * kBlockSize;

  auto options = make_flat_kv_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence sequence =
      make_test_sequence(0, std::vector<int32_t>(kBlockSize, 83));
  ASSERT_TRUE(pool.try_allocate(&sequence));
  for (size_t token = 0; token < kBlockSize; ++token) {
    sequence.append_token(84);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  }
  sequence.append_token(85);
  ASSERT_EQ(sequence.kv_state().kv_cache_tokens_num(), 2 * kBlockSize);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kBlockSize);

  pool.deallocate(&sequence);
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 1u);
}

TEST(HierarchyBlockManagerPoolTest, V41DecodeOffloadsCommittedTokenUnit) {
  constexpr size_t kUnit = 256;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = 2 * kUnit;
  auto options = make_v41_options();
  options.instance_is_decode(true).enable_disagg_pd(true);
  options.swa_blocks_per_seq(2);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request = make_test_request(std::vector<int32_t>(kUnit, 83),
                                   /*best_of=*/1,
                                   /*generation_budget=*/kUnit + 2);
  Sequence& source = *request->sequences().front();
  ASSERT_TRUE(pool.try_allocate(&source));
  ASSERT_EQ(source.stage(), SequenceStage::DECODE);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), kUnit);
  pool.transfer_blocks();
  EXPECT_TRUE(engine.offloads_.empty());
  for (size_t token = 0; token <= kUnit; ++token) {
    source.append_token(83);
    ASSERT_TRUE(pool.allocate(&source, source.num_tokens()));
    pool.transfer_blocks();
  }
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 1u);
  EXPECT_GT(transfer_count(engine, BlockType::SWA), 0u);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 2 * kUnit);
  pool.deallocate(&source);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest, DecodeChunkUsesPerLeafHashStride) {
  constexpr uint32_t kKvBlockSize = 8;
  constexpr uint32_t kSwaBlockSize = 4;
  constexpr int32_t kChunkSize = 4 * kKvBlockSize;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = kChunkSize;

  auto options = make_v41_options(kKvBlockSize);
  options.instance_is_decode(true).enable_disagg_pd(true);
  options.swa_block_size(kSwaBlockSize)
      .sliding_window_size(kChunkSize)
      .swa_blocks_per_seq(kChunkSize / kSwaBlockSize);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(kKvBlockSize, 83),
                        /*best_of=*/1,
                        /*generation_budget=*/kChunkSize + kKvBlockSize + 1);
  Sequence& sequence = *request->sequences().front();
  ASSERT_TRUE(pool.try_allocate(&sequence));
  const size_t trigger_tokens = kChunkSize;
  while (sequence.kv_state().kv_cache_tokens_num() < trigger_tokens - 1) {
    sequence.append_token(84);
    ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  }
  pool.transfer_blocks();
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 2u);
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 0u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), 3 * kKvBlockSize);
  engine.offloads_.clear();

  sequence.append_token(85);
  ASSERT_TRUE(pool.allocate(&sequence, sequence.num_tokens()));
  pool.transfer_blocks();
  ASSERT_EQ(engine.offloads_.size(), 1u);
  EXPECT_EQ(sequence.host_kv_state().kv_cache_tokens_num(), kChunkSize);
  EXPECT_EQ(transfer_count(engine, BlockType::KV), 1u);
  EXPECT_EQ(transfer_count(engine, BlockType::SWA), 8u);
  for (const BlockTransferInfo& info : engine.offloads_.front().infos) {
    const bool is_kv = info.block_type == BlockType::KV;
    const uint32_t block_size = is_kv ? kKvBlockSize : kSwaBlockSize;
    const Slice<Block> blocks = sequence.kv_state().blocks(info.block_type);
    const auto source =
        std::find_if(blocks.begin(), blocks.end(), [&info](const Block& block) {
          return block.id() == info.src_block_id;
        });
    ASSERT_NE(source, blocks.end());
    const size_t index = static_cast<size_t>(source - blocks.begin());
    EXPECT_EQ(XXH3Key(info.hash_key), sequence.block_hashes(block_size)[index]);
  }
  pool.deallocate(&sequence);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest,
     V41MultimodalDecodeOffloadsCommittedTokenUnit) {
  constexpr size_t kUnit = 256;
  int32_t& chunk_size =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const auto restore_chunk_size = folly::makeGuard(
      [&chunk_size, original = chunk_size] { chunk_size = original; });
  chunk_size = 2 * kUnit;
  for (const bool enable_disagg_pd : {false, true}) {
    SCOPED_TRACE(enable_disagg_pd ? "PD Decode" : "standalone decode");
    auto options = make_v41_options();
    options.instance_is_decode(enable_disagg_pd)
        .enable_disagg_pd(enable_disagg_pd);
    options.swa_blocks_per_seq(2);
    FakePrefetchEngine engine(2);
    HierarchyBlockManagerPool pool(options, &engine);
    auto shutdown =
        folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
    auto request = make_test_request(
        std::vector<int32_t>(kUnit, 83),
        /*best_of=*/1,
        /*generation_budget=*/kUnit + 2,
        make_image_mm_data(/*offset=*/0,
                           /*length=*/static_cast<int32_t>(kUnit),
                           /*key_byte=*/3));
    Sequence& source = *request->sequences().front();
    if (enable_disagg_pd) {
      ASSERT_TRUE(pool.try_allocate(&source));
    } else {
      ASSERT_TRUE(pool.allocate(&source, source.num_tokens()));
      source.kv_state().set_kv_cache_tokens_num(kUnit);
      ASSERT_TRUE(pool.allocate(&source, source.num_tokens()));
    }
    pool.transfer_blocks();
    ASSERT_EQ(source.stage(), SequenceStage::DECODE);
    ASSERT_EQ(source.host_kv_state().kv_cache_tokens_num(), kUnit);
    if (enable_disagg_pd) {
      EXPECT_TRUE(engine.offloads_.empty());
    }
    const size_t kv_before = transfer_count(engine, BlockType::KV);
    const size_t swa_before = transfer_count(engine, BlockType::SWA);
    for (size_t token = 0; token <= kUnit; ++token) {
      source.append_token(83);
      ASSERT_TRUE(pool.allocate(&source, source.num_tokens()));
      pool.transfer_blocks();
    }
    EXPECT_EQ(transfer_count(engine, BlockType::KV) - kv_before, 1u);
    EXPECT_GT(transfer_count(engine, BlockType::SWA), swa_before);
    EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 2 * kUnit);
    pool.deallocate(&source);
    pool.transfer_blocks();
  }
}

TEST(HierarchyBlockManagerPoolTest, EmptyHostConfigurationRejectsAllocation) {
  auto options = make_flat_kv_options();
  options.host_num_blocks(0).host_num_blocks_by_type({});
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  Sequence source = make_test_sequence(0, std::vector<int32_t>(257, 23));
  EXPECT_DEATH(pool.allocate(&source, 257), "host_manager");
}

TEST(HierarchyBlockManagerPoolTest, ExistingHostBlocksSkipPrefixRematch) {
  auto options = make_flat_kv_options();
  options.enable_kvcache_store(true);
  FakePrefetchEngine engine(2);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  publish_host_prefix(pool, engine, std::vector<int32_t>(129, 43));
  Sequence source = make_test_sequence(0, std::vector<int32_t>(1025, 43));
  pool.allocate_shared(&source);
  ASSERT_EQ(source.host_kv_state().kv_cache_tokens_num(), 128u);
  ASSERT_EQ(source.host_kv_state().num_blocks(BlockType::KV), 1u);
  publish_host_prefix(pool, engine, std::vector<int32_t>(1025, 43));
  pool.allocate_shared(&source);
  EXPECT_EQ(source.host_kv_state().kv_cache_tokens_num(), 128u);
  EXPECT_EQ(source.host_kv_state().num_blocks(BlockType::KV), 1u);
  EXPECT_EQ(source.kv_state().kv_cache_tokens_num(), 0u);
  pool.deallocate(&source);
  pool.transfer_blocks();
}

TEST(HierarchyBlockManagerPoolTest,
     KvSplitUsesPhysicalBlockSizeForHostOffloadLoadAndLinearHash) {
  // Folded HBM kv_block_size=16, kv_split_size=4 => physical block_size=4.
  BlockManagerPool::Options options;
  options.num_blocks(16)
      .kv_block_size(16)
      .kv_split_size(4)
      .block_pools({{BlockType::KV, 16}, {BlockType::LINEAR, 8}})
      .host_num_blocks_by_type({{BlockType::KV, 32}, {BlockType::LINEAR, 8}})
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(false);

  class RecordingRoutedEngine final : public Engine {
   public:
    HostTransferDispatch transfer_kv_blocks(
        const uint32_t,
        const RoutedTransferBatch& batch) override {
      offload_batches.push_back(batch);
      std::vector<folly::SemiFuture<uint32_t>> replies;
      std::vector<size_t> expected;
      for (const auto& stripe : batch.kv_by_stripe) {
        const size_t n = stripe.size() + batch.shared_transfers.size();
        replies.emplace_back(
            folly::makeSemiFuture<uint32_t>(static_cast<uint32_t>(n)));
        expected.push_back(n);
      }
      return {replies.size(), std::move(replies), std::move(expected)};
    }
    ForwardOutput step(std::vector<Batch>&) override { return {}; }
    void update_last_step_result(std::vector<Batch>&) override {}
    std::vector<int64_t> get_active_activation_memory() const override {
      return {};
    }
    std::vector<RoutedTransferBatch> offload_batches;
  };

  RecordingRoutedEngine engine;
  HierarchyBlockManagerPool pool(options, &engine);

  // Verify Host KV leaf uses physical block_size=4, and Host LINEAR leaf keeps
  // stride=16 while hashing on physical block_size=4.
  const auto& leaves = HierarchyPoolTestPeer::host_leaves(pool);
  EXPECT_EQ(leaves.at(BlockType::KV).leaf->block_size(), 4u);
  EXPECT_EQ(leaves.at(BlockType::LINEAR).leaf->block_size(), 16u);
  EXPECT_EQ(leaves.at(BlockType::LINEAR).leaf->options().hash_block_size(), 4);

  // Run a 17-token prompt so one full 16-token HBM block is produced.
  std::vector<int32_t> tokens(17);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(100 + i);
  }
  Sequence producer = make_test_sequence(1, tokens);
  ASSERT_TRUE(pool.allocate(&producer, 17));
  producer.kv_state().set_kv_cache_tokens_num(16);
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &producer);
  pool.transfer_blocks();
  pool.deallocate(&producer);

  // Offload must split the 1 HBM block into 4 per-stripe 4-token KV transfers
  // sharing the same src HBM block id with distinct dst Host block ids and
  // distinct 4-token chained hashes, plus 1 LINEAR checkpoint carrying H_4[3].
  ASSERT_EQ(engine.offload_batches.size(), 1u);
  const RoutedTransferBatch& d2h = engine.offload_batches.front();
  ASSERT_EQ(d2h.kv_by_stripe.size(), 4u);
  ASSERT_EQ(d2h.shared_transfers.size(), 1u);
  const Slice<XXH3Key> expected_phys_hashes = producer.block_hashes(4, 0);
  ASSERT_GE(expected_phys_hashes.size(), 4u);
  const int32_t expected_hbm_kv_id = d2h.kv_by_stripe[0].front().src_block_id;
  std::unordered_set<int32_t> host_ids;
  for (size_t s = 0; s < 4; ++s) {
    ASSERT_EQ(d2h.kv_by_stripe[s].size(), 1u);
    const BlockTransferInfo& info = d2h.kv_by_stripe[s].front();
    EXPECT_EQ(info.src_block_id, expected_hbm_kv_id);
    EXPECT_TRUE(host_ids.insert(info.dst_block_id).second);
    EXPECT_EQ(std::memcmp(info.hash_key,
                          expected_phys_hashes[s].data,
                          XXH3_128BITS_HASH_VALUE_LEN),
              0);
  }
  // LINEAR checkpoint hash must equal H_4[3], matching kv_split_size == 1.
  EXPECT_EQ(d2h.shared_transfers.front().block_type, BlockType::LINEAR);
  EXPECT_EQ(std::memcmp(d2h.shared_transfers.front().hash_key,
                        expected_phys_hashes[3].data,
                        XXH3_128BITS_HASH_VALUE_LEN),
            0);

  // A new sequence with the same prefix hits Host at physical granularity and
  // produces a routed H2D batch with 4 distinct stripes targeting 1 HBM block.
  Sequence consumer = make_test_sequence(2, tokens);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.host_kv_state().kv_cache_tokens_num(), 16u);
  EXPECT_EQ(consumer.host_kv_state().num_blocks(BlockType::KV), 4u);
  ASSERT_TRUE(pool.allocate(&consumer, 17));
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), 16u);
  const RoutedTransferBatch& h2d =
      HierarchyPoolTestPeer::pending_routed_load_batch(pool, 0);
  ASSERT_EQ(h2d.kv_by_stripe.size(), 4u);
  ASSERT_EQ(h2d.shared_transfers.size(), 1u);
  const int32_t consumer_hbm_kv_id = h2d.kv_by_stripe[0].front().dst_block_id;
  for (size_t s = 0; s < 4; ++s) {
    ASSERT_EQ(h2d.kv_by_stripe[s].size(), 1u);
    EXPECT_EQ(h2d.kv_by_stripe[s].front().dst_block_id, consumer_hbm_kv_id);
    EXPECT_EQ(h2d.kv_by_stripe[s].front().src_block_id,
              d2h.kv_by_stripe[s].front().dst_block_id);
  }
  HierarchyPoolTestPeer::dispatch_pending_h2d(pool);
  pool.deallocate(&consumer);
}

TEST(HierarchyBlockManagerPoolTest,
     KvSplitAlignsUnalignedHostHitDownToHbmBlockSize) {
  // Folded HBM kv_block_size=16, kv_split_size=4 => physical block_size=4.
  BlockManagerPool::Options options;
  options.num_blocks(16)
      .kv_block_size(16)
      .kv_split_size(4)
      .block_pools({{BlockType::KV, 16}})
      .host_num_blocks_by_type({{BlockType::KV, 32}})
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(false);
  FakePrefetchEngine engine(1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });

  // Manually publish 6 physical 4-token blocks (= 24 tokens, unaligned to 16)
  // into Host KV leaf, simulating a prefix written by a kv_split_size=1 peer.
  std::vector<int32_t> tokens(25);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(200 + i);
  }
  Sequence seed = make_test_sequence(10, tokens);
  const Slice<XXH3Key> phys_hashes = seed.block_hashes(4, 0);
  ASSERT_GE(phys_hashes.size(), 6u);
  auto& host_mgr = *HierarchyPoolTestPeer::host_block_managers(pool).front();
  std::vector<Block> host_blocks = host_mgr.allocate_blocks(BlockType::KV, 6);
  ASSERT_EQ(host_blocks.size(), 6u);
  for (size_t i = 0; i < 6; ++i) {
    host_blocks[i].set_hash_value(phys_hashes[i].data);
  }
  host_mgr.cache_blocks(BlockType::KV, host_blocks);

  // Consumer matches 24 tokens in Host, but H2D restore must align down to 16.
  Sequence consumer = make_test_sequence(11, tokens);
  pool.allocate_shared(&consumer);
  EXPECT_EQ(consumer.host_kv_state().kv_cache_tokens_num(), 24u);
  ASSERT_TRUE(pool.allocate(&consumer, 25));
  EXPECT_EQ(consumer.kv_state().kv_cache_tokens_num(), 16u);
  const RoutedTransferBatch& h2d =
      HierarchyPoolTestPeer::pending_routed_load_batch(pool, 0);
  EXPECT_EQ(h2d.total_blocks(), 4u);
  HierarchyPoolTestPeer::dispatch_pending_h2d(pool);
  pool.deallocate(&consumer);
}

TEST(HierarchyBlockManagerPoolTest,
     LinearCheckpointAlignSizeOverridesPromptTailAlignment) {
  auto& sched_cfg = SchedulerConfig::get_instance();
  const int32_t saved_align = sched_cfg.linear_checkpoint_align_size();
  auto restore_align = folly::makeGuard([&sched_cfg, saved_align]() {
    sched_cfg.linear_checkpoint_align_size(saved_align);
  });

  // 0 defaults to local folded kv_block_size.
  sched_cfg.linear_checkpoint_align_size(0);
  EXPECT_EQ(sched_cfg.resolve_linear_checkpoint_align_size(16), 16u);

  // Non-zero must be >= folded kv_block_size and a multiple of it.
  sched_cfg.linear_checkpoint_align_size(32);
  EXPECT_EQ(sched_cfg.resolve_linear_checkpoint_align_size(16), 32u);

  // Verify offload places prompt-tail LINEAR checkpoint at 32 (not 48) for a
  // 50-token prompt when local kv_block_size=16 and align_size=32.
  BlockManagerPool::Options options;
  options.num_blocks(16)
      .kv_block_size(16)
      .kv_split_size(4)
      .block_pools({{BlockType::KV, 16}, {BlockType::LINEAR, 8}})
      .host_num_blocks_by_type({{BlockType::KV, 64}, {BlockType::LINEAR, 8}})
      .enable_prefix_cache(true)
      .enable_host_offload(true)
      .enable_kvcache_store(false);
  FakePrefetchEngine engine(1);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });

  std::vector<int32_t> tokens(50);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(300 + i);
  }
  Sequence seq = make_test_sequence(21, tokens);
  ASSERT_TRUE(pool.allocate(&seq, 50));
  // At 32 tokens (matching tail_align=32): LINEAR offload triggers.
  seq.kv_state().set_kv_cache_tokens_num(32);
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &seq);
  pool.transfer_blocks();
  bool saw_linear_at_32 = false;
  for (const auto& capture : engine.offloads_) {
    for (const auto& info : capture.infos) {
      if (info.block_type == BlockType::LINEAR) {
        saw_linear_at_32 = true;
      }
    }
  }
  EXPECT_TRUE(saw_linear_at_32);

  // At 48 tokens (aligned to local 16, but not to align_size=32): no extra
  // LINEAR offload is emitted.
  const size_t offloads_before = engine.offloads_.size();
  seq.kv_state().set_kv_cache_tokens_num(48);
  HierarchyPoolTestPeer::collect_offload_pairs(pool, &seq);
  pool.transfer_blocks();
  for (size_t i = offloads_before; i < engine.offloads_.size(); ++i) {
    for (const auto& info : engine.offloads_[i].infos) {
      EXPECT_NE(info.block_type, BlockType::LINEAR);
    }
  }
  pool.deallocate(&seq);
}

TEST(HierarchyBlockManagerPoolTest,
     ParallelLinearProbeCapsKvStreamingAndFetchesSingleCheckpoint) {
  constexpr int32_t kKvBlockSize = 128;
  // 8 units (1024 tokens), batch_size = 2 -> 4 KV batches.
  constexpr size_t kUnits = 8;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 8}})
      .enable_kvcache_store(true);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 8;

  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/2);
  engine.set_defer_probe(true);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(kUnits * kKvBlockSize + 1, 31));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.request().blocks.size(), kUnits);
  ASSERT_EQ(engine.probe_count(), 1u);
  ASSERT_EQ(engine.probed_blocks().size(), kUnits);
  // Zero LINEAR Host blocks allocated during Phase 1.
  EXPECT_TRUE(sequence->host_kv_state().blocks(BlockType::LINEAR).empty());

  // Probe completes while batch 0 is running: only unit 3 (index 2) has LINEAR.
  std::vector<uint8_t> probe_hits(kUnits, 0);
  probe_hits[2] = 1;
  engine.complete_probe(std::move(probe_hits));

  // Batch 0 covers units [0, 2) -> next_unit_begin = 2 < cap(3) -> CONTINUE.
  auto c0 = engine.result()->record_batch_result(/*worker_index=*/0, 2);
  ASSERT_TRUE(c0.has_value());
  EXPECT_EQ(*c0, PrefetchControl::CONTINUE);
  // Batch 1 covers units [2, 4) -> next_unit_begin = 4 >= cap(3) -> STOP!
  // Batches 2 & 3 (units [4, 8)) are never fetched.
  auto c1 = engine.result()->record_batch_result(/*worker_index=*/0, 2);
  ASSERT_TRUE(c1.has_value());
  EXPECT_EQ(*c1, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);

  // Phase 2 dispatches ONLY 1 LINEAR block for unit 3 (no second probe!).
  ASSERT_FALSE(completed);
  EXPECT_EQ(engine.probe_count(), 1u);
  ASSERT_EQ(engine.request_count(), 2u);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  const BlockTransferInfo& linear_info = engine.request().blocks.front();
  EXPECT_EQ(linear_info.block_type, BlockType::LINEAR);
  EXPECT_TRUE(XXH3Key(linear_info.hash_key) ==
              sequence->block_hashes(kKvBlockSize)[2]);

  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 3u * kKvBlockSize);
  EXPECT_EQ(sequence->host_kv_state().blocks(BlockType::LINEAR).size(), 1u);
  // Unit 4's KV block fetched in batch 1 was still published to Host KV cache.
  BlockManager& host_kv =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  EXPECT_EQ(
      host_kv
          .probe_prefix_hits(sequence->block_hashes(kKvBlockSize).slice(0, 4))
          .size(),
      4u);
}

TEST(HierarchyBlockManagerPoolTest,
     KvDisconnectBeforeDeepestLinearPicksDeepestInsideKvPrefixWithoutReprobe) {
  constexpr int32_t kKvBlockSize = 128;
  constexpr size_t kUnits = 6;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 8}})
      .enable_kvcache_store(true);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 8;

  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/2);
  // LINEAR exists at unit 2 (index 1) and unit 6 (index 5).
  engine.set_probe_hits({0, 1, 0, 0, 0, 1});
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(kUnits * kKvBlockSize + 1, 41));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  EXPECT_EQ(engine.probe_count(), 1u);
  // KV hits only 3 units (misses at unit 4).
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/3);

  // Without re-probing, Master selects unit 2 (deepest LINEAR <= 3).
  ASSERT_FALSE(completed);
  EXPECT_EQ(engine.probe_count(), 1u);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  EXPECT_TRUE(XXH3Key(engine.request().blocks.front().hash_key) ==
              sequence->block_hashes(kKvBlockSize)[1]);

  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 2u * kKvBlockSize);
}

TEST(HierarchyBlockManagerPoolTest,
     ParallelSwaProbeCapsKvToDeepestCompleteWindowAndFetchesMissingTailOnly) {
  constexpr int32_t kBlockSize = 256;
  BlockManagerPool::Options options = make_typed_cache_options();
  options.kv_block_size(kBlockSize)
      .num_blocks(64)
      .enable_kvcache_store(true)
      .host_num_blocks_by_type({{BlockType::SWA, 16}, {BlockType::KV, 128}});
  options.swa_block_size(kBlockSize)
      .sliding_window_size(kBlockSize * 2)
      .swa_blocks_per_seq(2);
  options.block_pools().at(BlockType::KV) = 64;

  FakePrefetchEngine engine(/*worker_count=*/1,
                            /*timeout_ms=*/-1,
                            /*batch_size=*/2);
  // 6 units total; SWA blocks 0,1,2 exist, block 3 misses, blocks 4,5 miss.
  // Deepest complete 2-block window is unit 3 ([1, 3)).
  engine.set_defer_probe(true);
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(6 * kBlockSize + 1, 53));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  ASSERT_NE(engine.result(), nullptr);
  ASSERT_EQ(engine.probed_blocks().size(), 6u);
  engine.complete_probe({1, 1, 1, 0, 0, 0});

  // Batch 0 [0..2) -> CONTINUE; Batch 1 [2..4) -> next_unit_begin=4 >= cap(3)
  // -> STOP!
  auto c0 = engine.result()->record_batch_result(/*worker_index=*/0, 2);
  ASSERT_TRUE(c0.has_value());
  EXPECT_EQ(*c0, PrefetchControl::CONTINUE);
  auto c1 = engine.result()->record_batch_result(/*worker_index=*/0, 2);
  ASSERT_TRUE(c1.has_value());
  EXPECT_EQ(*c1, PrefetchControl::STOP);
  engine.result()->mark_worker_ended(/*worker_index=*/0, /*worker_ok=*/true);

  // Phase 2 fetches only the 2 SWA blocks for [1, 3) (indices 1 and 2).
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 2u);
  const auto swa_hashes = sequence->block_hashes(kBlockSize);
  EXPECT_TRUE(XXH3Key(engine.request().blocks[0].hash_key) == swa_hashes[1]);
  EXPECT_TRUE(XXH3Key(engine.request().blocks[1].hash_key) == swa_hashes[2]);

  engine.finish_worker(/*worker_index=*/0, /*hit_blocks=*/2);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 3u * kBlockSize);
  EXPECT_EQ(
      count_valid_blocks(sequence->host_kv_state().blocks(BlockType::SWA)), 2u);
}

TEST(HierarchyBlockManagerPoolTest,
     Phase2LinearEvictionFallsBackCleanlyAndPublishesKvPrefix) {
  constexpr int32_t kKvBlockSize = 128;
  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 8}})
      .enable_kvcache_store(true);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 8;

  FakePrefetchEngine engine(/*worker_count=*/1);
  engine.set_probe_hits({1, 1});
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(2 * kKvBlockSize + 1, 61));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/2);
  ASSERT_FALSE(completed);
  // Phase 2 LINEAR G2H misses (e.g. unexpected eviction / node failure).
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/0);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 0u);
  EXPECT_TRUE(sequence->host_kv_state().blocks(BlockType::LINEAR).empty());
  // Already fetched KV prefix stays cached in Host KV prefix cache.
  BlockManager& host_kv =
      *HierarchyPoolTestPeer::host_leaves(pool).at(BlockType::KV).leaf;
  EXPECT_EQ(
      host_kv
          .probe_prefix_hits(sequence->block_hashes(kKvBlockSize).slice(0, 2))
          .size(),
      2u);
}

TEST(HierarchyBlockManagerPoolTest,
     ParallelLinearProbeRespectsLinearCheckpointAlignSize) {
  constexpr int32_t kKvBlockSize = 128;
  const int32_t saved_align =
      SchedulerConfig::get_instance().linear_checkpoint_align_size();
  auto restore_align = folly::makeGuard([saved_align]() {
    SchedulerConfig::get_instance().linear_checkpoint_align_size() =
        saved_align;
  });
  SchedulerConfig::get_instance().linear_checkpoint_align_size() = 256;

  BlockManagerPool::Options options = make_flat_kv_options();
  options.kv_block_size(kKvBlockSize)
      .host_num_blocks_by_type({{BlockType::KV, 128}, {BlockType::LINEAR, 8}})
      .enable_kvcache_store(true);
  options.block_pools()[BlockType::KV] = options.num_blocks();
  options.block_pools()[BlockType::LINEAR] = 8;

  FakePrefetchEngine engine(/*worker_count=*/1);
  // 5 units = 640 tokens; aligned multiples of 256 are 256 (unit 2) and 512
  // (unit 4).
  engine.set_probe_hits({1, 1});
  HierarchyBlockManagerPool pool(options, &engine);
  auto shutdown =
      folly::makeGuard([&pool, &engine]() { shutdown_pool(pool, engine); });
  auto request =
      make_test_request(std::vector<int32_t>(5 * kKvBlockSize + 1, 71));
  Sequence* sequence = request->sequences().front().get();
  const auto cleanup = folly::makeGuard([&pool, &engine, sequence]() {
    engine.drain_workers();
    pool.deallocate(sequence);
  });

  bool completed = false;
  pool.prefetch_from_storage(
      request, [&completed](std::shared_ptr<Request>) { completed = true; });
  // Only the 2 aligned candidates (256, 512) are probed, and KV is capped to 4
  // units.
  ASSERT_EQ(engine.probed_blocks().size(), 2u);
  ASSERT_EQ(engine.request().blocks.size(), 4u);
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/4);
  ASSERT_FALSE(completed);
  ASSERT_EQ(engine.request().blocks.size(), 1u);
  EXPECT_TRUE(XXH3Key(engine.request().blocks.front().hash_key) ==
              sequence->block_hashes(kKvBlockSize)[3]);
  engine.finish_worker(/*worker_index=*/0, /*hit_units=*/1);
  ASSERT_TRUE(completed);
  EXPECT_EQ(sequence->host_kv_state().kv_cache_tokens_num(), 512u);
}

}  // namespace
}  // namespace xllm
