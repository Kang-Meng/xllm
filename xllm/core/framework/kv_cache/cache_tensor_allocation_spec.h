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

#include <glog/logging.h>
#include <torch/types.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "framework/block/block.h"
#include "framework/kv_cache/kv_cache_tensor_role.h"

namespace xllm {

// One owned execution tensor bound to a scheduling resource. block_shape
// excludes the pool capacity dimension; its physical rows need not equal the
// resource's original-token span. Aliases are views, not additional owners.
struct CacheTensorAllocationSpec {
  BlockType block_type = BlockType::KV;
  KVCacheTensorRole role = KVCacheTensorRole::INVALID;
  std::vector<int64_t> block_shape;
  torch::ScalarType dtype = torch::kBFloat16;
};

// One replicated sequence-slot tensor. Shape excludes the leading slot axis.
// Checkpoints, when present, are part of a slot and move with it as a unit.
struct RequestStateSpec {
  int64_t layer_id = 0;
  KVCacheTensorRole role = KVCacheTensorRole::INVALID;
  std::vector<int64_t> shape;
  torch::ScalarType dtype = torch::kFloat32;
  int64_t initial_value = 0;
};

inline int64_t request_state_slot_bytes(const RequestStateSpec& spec) {
  CHECK(!spec.shape.empty());
  int64_t bytes = static_cast<int64_t>(torch::elementSize(spec.dtype));
  for (int64_t dim : spec.shape) {
    CHECK_GT(dim, 0);
    CHECK_LE(bytes, std::numeric_limits<int64_t>::max() / dim);
    bytes *= dim;
  }
  return bytes;
}

}  // namespace xllm
