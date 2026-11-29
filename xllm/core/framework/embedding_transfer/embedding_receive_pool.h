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

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/encoder_result.h"
#include "core/platform/stream_event.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

// Worker-side protocol in embedding_transfer.h. The final view records a
// stream event before reuse. Shutdown drains writes and pending events.
class EmbeddingReceivePool final {
 public:
  using RecordReleaseEvent =
      std::function<std::function<StreamEventQueryStatus()>()>;

  struct Options {
    RegisteredSlabPool::Options slab;
    uint32_t rank = 0;
    // Registration runs under the receive mutex and must not reenter the pool.
    std::function<bool(RegisteredSlabPool::Options&, std::string&)> open_memory;
    // The final tensor deleter calls this outside the pool mutex. An empty
    // query is valid only when no device read can still access the buffer;
    // serving always records an NPU event, and host-only tests leave it unset.
    RecordReleaseEvent record_release_event;
  };

  struct Acquisition {
    std::string request_uid;
    std::vector<uint32_t> mm_item_indices;
  };

  struct ReportResult {
    bool should_ack = false;
    std::optional<EmbeddingTargetWriteState> write_state = std::nullopt;
  };

  explicit EmbeddingReceivePool(Options options);
  ~EmbeddingReceivePool();

  // Returns false if the memory backend cannot open or after shutdown.
  // Prepare, finish, report and acquisition require a successful init.
  bool init();
  EmbeddingReceivePreparation prepare(
      std::vector<EmbeddingItemDescriptor> items,
      const std::string& request_uid,
      int64_t prepare_deadline_unix_ms);
  // Returns true once acquisition is closed and all target writes have ended.
  bool finish(const std::string& request_uid,
              int64_t prepare_deadline_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices);
  // Returns tensor views in acquisition order, then item order within each
  // acquisition. The scheduler must ensure every item is readable and keep the
  // receive open until this call returns.
  std::vector<torch::Tensor> acquire_received_embeddings(
      std::span<const Acquisition> acquisitions);
  void shutdown(std::chrono::milliseconds timeout);
  // Ignores a report routed to another rank, leaving it unacknowledged.
  ReportResult report(const EmbeddingTargetReport& report);

 private:
  class State;

  const std::shared_ptr<State> state_;
};

}  // namespace xllm
