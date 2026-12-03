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

#pragma once

#include <folly/futures/Future.h>

#include <vector>

#include "core/framework/block/block.h"
#include "core/framework/model/model_input_params.h"

namespace xllm {

class CompositeBlockManager;
class Engine;

// OffloadBlockPair carries the src/dst blocks (device + host) plus the block
// type so the completion callback can publish success to the correct Host leaf.
struct OffloadBlockPair {
  Block src;
  Block dst;
  BlockType block_type = BlockType::KV;
  size_t checkpoint_row = 0;
};

// One dispatched batch keeps its device and Host blocks alive until their
// respective transfers complete.
class OffloadSession final {
 public:
  void add(OffloadBlockPair pair);
  [[nodiscard]] folly::Future<folly::Unit> start(
      Engine& engine,
      uint32_t dp_rank,
      CompositeBlockManager& host_manager,
      bool store_enabled) &&;

 private:
  std::vector<BlockTransferInfo> transfer_infos_;
  std::vector<Block> device_blocks_;
  std::vector<Block> host_blocks_;
};

}  // namespace xllm
