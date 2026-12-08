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
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/framework/block/block.h"
#include "core/util/tensor_helper.h"

namespace xllm {

struct TypedBlockTableEntry {
  BlockType block_type = BlockType::KV;
  torch::Tensor table;  // int32, 2D: [num_sequences, cols_for_type]
};

class TypedBlockTables {
 public:
  bool empty() const { return entries_.empty(); }
  size_t size() const { return entries_.size(); }

  const std::vector<TypedBlockTableEntry>& entries() const { return entries_; }
  auto begin() const { return entries_.begin(); }
  auto end() const { return entries_.end(); }
  auto begin() { return entries_.begin(); }
  auto end() { return entries_.end(); }

  void reserve(size_t n) { entries_.reserve(n); }

  bool contains(BlockType type) const { return find(type) != nullptr; }

  const torch::Tensor* find(BlockType type) const {
    for (const auto& entry : entries_) {
      if (entry.block_type == type) {
        return &entry.table;
      }
    }
    return nullptr;
  }

  torch::Tensor* find_mutable(BlockType type) {
    for (auto& entry : entries_) {
      if (entry.block_type == type) {
        return &entry.table;
      }
    }
    return nullptr;
  }

  const torch::Tensor& at(BlockType type) const {
    const torch::Tensor* found = find(type);
    CHECK(found != nullptr)
        << "TypedBlockTables missing BlockType=" << static_cast<int32_t>(type);
    return *found;
  }

  torch::Tensor get_or_empty(BlockType type) const {
    const torch::Tensor* found = find(type);
    return found != nullptr ? *found : torch::Tensor();
  }

  void set(BlockType type, torch::Tensor table) {
    if (table.defined()) {
      CHECK_EQ(table.dim(), 2) << "TypedBlockTables entry for BlockType="
                               << static_cast<int32_t>(type)
                               << " must be 2D, got dim=" << table.dim();
      CHECK_EQ(table.scalar_type(), torch::kInt32)
          << "TypedBlockTables entry for BlockType="
          << static_cast<int32_t>(type) << " must be int32, got "
          << table.scalar_type();
    }
    for (auto& entry : entries_) {
      if (entry.block_type == type) {
        entry.table = std::move(table);
        return;
      }
    }
    auto it = std::lower_bound(entries_.begin(),
                               entries_.end(),
                               type,
                               [](const TypedBlockTableEntry& e, BlockType t) {
                                 return static_cast<int8_t>(e.block_type) <
                                        static_cast<int8_t>(t);
                               });
    entries_.insert(it, TypedBlockTableEntry{type, std::move(table)});
  }

  void erase(BlockType type) {
    entries_.erase(std::remove_if(entries_.begin(),
                                  entries_.end(),
                                  [type](const TypedBlockTableEntry& e) {
                                    return e.block_type == type;
                                  }),
                   entries_.end());
  }

  void clear() { entries_.clear(); }

  TypedBlockTables to(const torch::Device& device,
                      bool non_blocking = true) const {
    TypedBlockTables out;
    out.entries_.reserve(entries_.size());
    for (const auto& entry : entries_) {
      out.entries_.push_back(TypedBlockTableEntry{
          entry.block_type, safe_to(entry.table, device, non_blocking)});
    }
    return out;
  }

  TypedBlockTables to_cpu(bool non_blocking = true) const {
    TypedBlockTables out;
    out.entries_.reserve(entries_.size());
    for (const auto& entry : entries_) {
      if (!entry.table.defined()) {
        out.entries_.push_back(
            TypedBlockTableEntry{entry.block_type, torch::Tensor()});
      } else if (entry.table.device().is_cpu()) {
        out.entries_.push_back(
            TypedBlockTableEntry{entry.block_type, entry.table});
      } else {
        out.entries_.push_back(TypedBlockTableEntry{
            entry.block_type,
            safe_to(entry.table,
                    entry.table.options().device(torch::kCPU),
                    non_blocking)});
      }
    }
    return out;
  }

 private:
  std::vector<TypedBlockTableEntry> entries_;
};

}  // namespace xllm
