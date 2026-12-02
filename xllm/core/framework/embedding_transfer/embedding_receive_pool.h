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
    // Required. Registration runs under the receive mutex and must not
    // reenter the pool.
    std::function<bool(RegisteredSlabPool::Options&, std::string&)> open_memory;
    // Required. The final tensor deleter calls this outside the pool mutex.
    // The returned query may be empty only when no device read can still
    // access the buffer; serving records an NPU event here.
    RecordReleaseEvent record_release_event;
  };

  struct Acquisition {
    // Attach id of the scheduled sequence (its internal request id).
    std::string attach_id;
    uint32_t mm_item_index = 0;
  };

  explicit EmbeddingReceivePool(Options options);
  ~EmbeddingReceivePool();

  // Returns false if the memory backend cannot open or after shutdown.
  // Prepare, finish, report and acquisition require a successful init.
  // Columns and dtype describe one embedding row of the local model and are
  // fixed for the lifetime of the pool.
  bool init(int64_t columns, torch::ScalarType dtype);
  // `attach_id` is the scheduled sequence's internal request id; acquisition
  // uses it (plus item index) to find this receive exactly.
  EmbeddingReceivePreparation prepare(const std::string& request_uid,
                                      const std::string& attach_id,
                                      int64_t late_prepare_fence_unix_ms,
                                      std::vector<EmbeddingReceiveItem> items);
  // Returns true once acquisition is closed and all target writes have ended.
  bool finish(const std::string& request_uid,
              int64_t late_prepare_fence_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices);
  // Returns one tensor view per acquisition, in the same order. An absent
  // value means no prepared receive matches that (attach_id, mm_item_index),
  // which is the normal case for locally processed media. The scheduler must
  // ensure every matched item is readable and keep the receive open until this
  // call returns.
  std::vector<std::optional<torch::Tensor>> acquire_received_embeddings(
      std::span<const Acquisition> acquisitions);
  void shutdown(std::chrono::milliseconds timeout);
  // Returns one ack per delivered report, in input order. A report routed to
  // another rank is dropped without an ack; a report with no matching receive
  // item is still acknowledged with no write state.
  std::vector<EmbeddingTargetAck> report_batch(
      std::span<const EmbeddingTargetReport> reports);

 private:
  class State;

  const std::shared_ptr<State> state_;
};

}  // namespace xllm
