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
                             size_t blocks,
                             size_t dp_rank,
                             const char* operation) {
  CHECK_GT(workers, 0U);
  CHECK_EQ(results.size(), workers)
      << operation << " missing worker acknowledgement at dp_rank=" << dp_rank;
  bool success = true;
  for (const auto& result : results) {
    CHECK(result.hasValue())
        << operation << " completion unknown at dp_rank=" << dp_rank << ": "
        << result.exception().what();
    if (result.value() != blocks) {
      LOG(WARNING) << operation << " at dp_rank=" << dp_rank << " completed "
                   << result.value() << " of " << blocks << " blocks";
      success = false;
    }
  }
  return success;
}

void publish_host_blocks(const std::vector<Block>& host_blocks,
                         const std::vector<BlockTransferInfo>& transfer_infos,
                         CompositeBlockManager& host_manager) {
  CHECK_EQ(host_blocks.size(), transfer_infos.size());
  std::unordered_map<BlockType, std::vector<Block>> blocks_by_type;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    blocks_by_type[transfer_infos[i].block_type].emplace_back(host_blocks[i]);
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
  transfer_infos_.emplace_back(pair.src.id(),
                               pair.dst.id(),
                               pair.dst.get_immutable_hash_value(),
                               TransferType::D2H,
                               pair.block_type);
  transfer_infos_.back().checkpoint_row = pair.checkpoint_row;
  device_blocks_.emplace_back(std::move(pair.src));
  host_blocks_.emplace_back(std::move(pair.dst));
}

folly::Future<folly::Unit> OffloadSession::start(
    Engine& engine,
    uint32_t dp_rank,
    CompositeBlockManager& host_manager,
    bool store_enabled) && {
  auto copy = engine.transfer_kv_blocks(dp_rank, transfer_infos_);
  return folly::collectAll(std::move(copy.replies))
      .via(&folly::InlineExecutor::instance())
      .thenValue([session = std::move(*this),
                  &engine,
                  dp_rank,
                  &host_manager,
                  store_enabled,
                  expected_workers = copy.target_count](
                     std::vector<folly::Try<uint32_t>>&& results) mutable
                     -> folly::Future<folly::Unit> {
        const bool copied = host_transfer_succeeded(results,
                                                    expected_workers,
                                                    session.host_blocks_.size(),
                                                    dp_rank,
                                                    "D2H");
        session.device_blocks_.clear();
        if (!copied) {
          return folly::makeFuture();
        }
        publish_host_blocks(
            session.host_blocks_, session.transfer_infos_, host_manager);
        if (!store_enabled) {
          return folly::makeFuture();
        }
        for (BlockTransferInfo& info : session.transfer_infos_) {
          info.transfer_type = TransferType::H2G;
        }
        auto put = engine.transfer_kv_blocks(dp_rank, session.transfer_infos_);
        return folly::collectAll(std::move(put.replies))
            .via(&folly::InlineExecutor::instance())
            .thenValue([host_blocks = std::move(session.host_blocks_),
                        dp_rank,
                        expected_workers = put.target_count](
                           std::vector<folly::Try<uint32_t>>&& results) {
              host_transfer_succeeded(results,
                                      expected_workers,
                                      host_blocks.size(),
                                      dp_rank,
                                      "H2G");
            });
      });
}

}  // namespace xllm
