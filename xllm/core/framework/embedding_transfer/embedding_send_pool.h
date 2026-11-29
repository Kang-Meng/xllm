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

#include <folly/Expected.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/platform/device.h"
#include "core/util/registered_slab_pool.h"
#include "core/util/threadpool.h"

namespace xllm {

class EmbeddingSendPool final {
 public:
  // Serving stages on NPU. A CPU pool copies synchronously on the staging
  // thread and exists for host-only tests.
  explicit EmbeddingSendPool(RegisteredSlabPool::Options options);

  // Reserve buffers in output_indices order and retain the producer tensors
  // through producer_event. Return the submission status and deliver the
  // buffers through on_ready after the copies complete.
  Status stage_async(const std::vector<torch::Tensor>& tensors,
                     std::vector<size_t> output_indices,
                     const MMBatchData& cpu_inputs,
                     const MMBatchData& device_inputs,
                     StreamEventPtr producer_event,
                     std::function<void(std::vector<torch::Tensor>)> on_ready);
  void shutdown();

 private:
  folly::Expected<std::vector<torch::Tensor>, Status> allocate(
      const std::vector<torch::Tensor>& tensors,
      std::span<const size_t> output_indices);
  StreamEventPtr copy(const std::vector<torch::Tensor>& tensors,
                      std::span<const size_t> output_indices,
                      std::vector<torch::Tensor>& destinations,
                      const StreamEventPtr& producer_event);

  std::mutex staging_mutex_;
  const torch::Device device_;
  RegisteredSlabPool pool_;
  std::unique_ptr<Stream> copy_stream_;
  // The staging worker can enqueue completions until it has drained.
  std::unique_ptr<ThreadPool> completion_pool_;
  std::unique_ptr<ThreadPool> thread_pool_;
};

}  // namespace xllm
