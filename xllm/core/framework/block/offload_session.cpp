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

#include "core/framework/block/offload_session.h"

#include <folly/executors/InlineExecutor.h>

#include <unordered_map>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/block/composite_block_manager.h"

namespace xllm {
namespace {
// An RPC error can arrive while the worker still has a DMA or Store request
// in flight. Only a reply from each worker establishes buffer lifetime.
bool host_transfer_succeeded(const std::vector<folly::Try<uint32_t>>& results,
                             size_t workers,
                             const std::vector<size_t>& expected_counts,
                             size_t default_blocks,
                             size_t dp_rank,
                             const char* operation) {
  CHECK_GT(workers, 0U);
  CHECK_EQ(results.size(), workers)
      << operation << " missing worker acknowledgement at dp_rank=" << dp_rank;
  CHECK(expected_counts.empty() || expected_counts.size() == workers);
  bool success = true;
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& result = results[i];
    CHECK(result.hasValue())
        << operation << " completion unknown at dp_rank=" << dp_rank << ": "
        << result.exception().what();
    const size_t expected =
        expected_counts.empty() ? default_blocks : expected_counts[i];
    if (result.value() != expected) {
      LOG(WARNING) << operation << " at dp_rank=" << dp_rank << " completed "
                   << result.value() << " of " << expected << " blocks";
      success = false;
    }
  }
  return success;
}

void publish_host_blocks(const std::vector<Block>& host_blocks,
                         const std::vector<BlockType>& host_block_types,
                         CompositeBlockManager& host_manager) {
  CHECK_EQ(host_blocks.size(), host_block_types.size());
  std::unordered_map<BlockType, std::vector<Block>> blocks_by_type;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    blocks_by_type[host_block_types[i]].emplace_back(host_blocks[i]);
  }
  for (const auto& [type, blocks] : blocks_by_type) {
    VLOG(1) << "[HostCache][OffloadComplete] type="
            << static_cast<int32_t>(type) << " blocks=" << blocks.size()
            << " publish=1";
    host_manager.cache_blocks(type, blocks);
  }
}

}  // namespace

void OffloadSession::add(OffloadBlockPair pair) {
  BlockTransferInfo info(pair.src.id(),
                         pair.dst.id(),
                         pair.dst.get_immutable_hash_value(),
                         TransferType::D2H,
                         pair.block_type);
  info.checkpoint_row = pair.checkpoint_row;
  if (pair.token_stripe >= 0) {
    const size_t stripe = static_cast<size_t>(pair.token_stripe);
    if (routed_batch_.kv_by_stripe.size() <= stripe) {
      routed_batch_.kv_by_stripe.resize(stripe + 1);
    }
    routed_batch_.kv_by_stripe[stripe].emplace_back(std::move(info));
  } else {
    routed_batch_.shared_transfers.emplace_back(std::move(info));
  }
  host_block_types_.emplace_back(pair.block_type);
  device_blocks_.emplace_back(std::move(pair.src));
  host_blocks_.emplace_back(std::move(pair.dst));
}

folly::Future<folly::Unit> OffloadSession::start(
    Engine& engine,
    uint32_t dp_rank,
    CompositeBlockManager& host_manager,
    bool store_enabled) && {
  auto copy = engine.transfer_kv_blocks(dp_rank, routed_batch_);
  return folly::collectAll(std::move(copy.replies))
      .via(&folly::InlineExecutor::instance())
      .thenValue([session = std::move(*this),
                  &engine,
                  dp_rank,
                  &host_manager,
                  store_enabled,
                  expected_workers = copy.target_count,
                  expected_counts = std::move(copy.expected_counts)](
                     std::vector<folly::Try<uint32_t>>&& results) mutable
                     -> folly::Future<folly::Unit> {
        const bool copied = host_transfer_succeeded(results,
                                                    expected_workers,
                                                    expected_counts,
                                                    session.host_blocks_.size(),
                                                    dp_rank,
                                                    "D2H");
        session.device_blocks_.clear();
        if (!copied) {
          return folly::makeFuture();
        }
        publish_host_blocks(
            session.host_blocks_, session.host_block_types_, host_manager);
        if (!store_enabled) {
          return folly::makeFuture();
        }
        session.routed_batch_.set_transfer_type(TransferType::H2G);
        auto put = engine.transfer_kv_blocks(dp_rank, session.routed_batch_);
        return folly::collectAll(std::move(put.replies))
            .via(&folly::InlineExecutor::instance())
            .thenValue([host_blocks = std::move(session.host_blocks_),
                        dp_rank,
                        expected_workers = put.target_count,
                        put_expected_counts = std::move(put.expected_counts)](
                           std::vector<folly::Try<uint32_t>>&& results) {
              host_transfer_succeeded(results,
                                      expected_workers,
                                      put_expected_counts,
                                      host_blocks.size(),
                                      dp_rank,
                                      "H2G");
            });
      });
}

}  // namespace xllm
