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

#include "core/framework/weight_streaming/weight_stream_runtime.h"

#include <ATen/record_function.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "core/framework/weight_streaming/weight_stream_backend.h"
#include "core/util/threadpool.h"

namespace xllm {
namespace {
struct Group final {
  int32_t begin = 0;
  int32_t end = 0;
  size_t slot = 0;
  std::shared_ptr<WeightStreamEvent> ready;
  std::shared_ptr<WeightStreamEvent> consumed;
  // A queued wait retains the dependency even after the old forward retires.
  std::shared_ptr<WeightStreamEvent> previous_consumer;
};

}  // namespace

class WeightStreamRuntime::Impl final {
 public:
  torch::Device device_;
  int32_t total_;
  int32_t resident_;
  int32_t buffer_layers_;
  std::unique_ptr<WeightStreamBackend> backend_;
  int32_t registered_layers_ = 0;
  std::vector<std::shared_ptr<WeightStreamEvent>> last_consumed_;
  bool sealed_ = false;
  bool closed_ = false;
  std::mutex mutex_;
  std::weak_ptr<WeightForwardContext::Impl> active_;
  std::deque<std::shared_ptr<WeightForwardContext::Impl>> pending_;
  // Reuse the implementation, not the PD sender's task queue.
  std::unique_ptr<ThreadPool> load_pool_;

  Impl(torch::Device target, int32_t count, int32_t prefix, int32_t limit)
      : device_(target),
        total_(count),
        resident_(prefix),
        buffer_layers_(limit) {
    if (prefix < 0 || prefix >= count || limit < 1) {
      throw std::invalid_argument(
          "invalid weight streaming prefix/buffer configuration");
    }
    backend_ = make_weight_stream_backend(device_);
    const size_t slots = backend_->slot_count();
    if (slots == 0) {
      throw std::logic_error("weight streaming backend has no slots");
    }
    last_consumed_.resize(slots);
    load_pool_ = std::make_unique<ThreadPool>(
        /*num_threads=*/1, /*cpu_binding=*/false, "WeightStreamRuntime.loader");
  }
  ~Impl();
  void _stop_loader();
};

class WeightForwardContext::Impl final {
 public:
  std::shared_ptr<WeightStreamRuntime::Impl> runtime_;
  std::vector<Group> groups_;
  std::shared_ptr<WeightStreamEvent> load_retired_;
  std::shared_ptr<WeightStreamEvent> retired_;
  int32_t group_layers_;
  std::optional<c10::Stream> compute_stream_;
  std::mutex mutex_;
  std::mutex finish_mutex_;
  std::condition_variable progress_;
  std::exception_ptr load_failure_;
  bool queued_ = false;
  bool cancelled_ = false;
  bool load_done_ = false;
  bool finished_ = false;

  explicit Impl(std::shared_ptr<WeightStreamRuntime::Impl> owner)
      : runtime_(std::move(owner)),
        group_layers_(std::min(runtime_->buffer_layers_,
                               runtime_->total_ - runtime_->resident_)) {
    const int32_t streamed = runtime_->total_ - runtime_->resident_;
    groups_.reserve((streamed - 1) / group_layers_ + 1);
    const size_t slots = runtime_->last_consumed_.size();
    for (int32_t begin = runtime_->resident_; begin < runtime_->total_;
         begin += group_layers_) {
      Group group;
      group.begin = begin;
      group.end = std::min(begin + group_layers_, runtime_->total_);
      const size_t index = groups_.size();
      group.slot = index % slots;
      if (index < slots) {
        group.previous_consumer = runtime_->last_consumed_[group.slot];
      }
      groups_.emplace_back(std::move(group));
    }
  }

  void _load(size_t index) {
    auto& group = groups_[index];
    auto& backend = *runtime_->backend_;
    if (group.previous_consumer) {
      backend.wait_on_copy(*group.previous_consumer);
    }
    RECORD_FUNCTION("xllm::weight_streaming_load", std::vector<c10::IValue>());
    auto ready = backend.copy_group_async(index, group.slot);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      group.ready = std::move(ready);
    }
    progress_.notify_all();
  }

  void _submit_all() {
    try {
      c10::DeviceGuard guard(runtime_->device_);
      runtime_->backend_->enter_copy_context();
      const size_t slots = runtime_->last_consumed_.size();
      for (size_t index = 0; index < groups_.size(); ++index) {
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (index >= slots) {
            progress_.wait(lock, [&] {
              return cancelled_ || groups_[index - slots].consumed;
            });
          }
          if (cancelled_) {
            break;
          }
          if (index >= slots) {
            groups_[index].previous_consumer = groups_[index - slots].consumed;
          }
        }
        _load(index);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      load_failure_ = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      load_done_ = true;
    }
    progress_.notify_all();
  }

  void _cancel() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (finished_) {
        return;
      }
      cancelled_ = true;
    }
    progress_.notify_all();
  }

  void _finish(bool success) {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    if (finished_) {
      return;
    }
    if (!queued_) {
      finished_ = true;
      return;
    }
    const bool complete =
        std::all_of(groups_.begin(), groups_.end(), [](const Group& group) {
          return group.consumed != nullptr;
        });
    if (!success || !complete) {
      cancelled_ = true;
      progress_.notify_all();
    }
    // The loader must stop submitting before the copy-tail retirement marker.
    // Waiting for submission is not waiting for the GPU copies to complete.
    progress_.wait(lock, [&] { return load_done_; });
    const auto failure = load_failure_;
    const bool completed_normally =
        success && complete && !failure && !cancelled_;
    auto& backend = *runtime_->backend_;
    const c10::Stream stream =
        compute_stream_ ? *compute_stream_ : backend.current_compute_stream();
    lock.unlock();
    load_retired_ = backend.record_copy_event();
    backend.wait_on_compute(stream, *load_retired_);
    retired_ = backend.record_compute_event(stream);
    {
      std::lock_guard<std::mutex> runtime_lock(runtime_->mutex_);
      if (completed_normally) {
        for (const auto& group : groups_) {
          runtime_->last_consumed_[group.slot] = group.consumed;
        }
      } else {
        // An interrupted group may have no consumer event. Guard every slot
        // with the combined compute and copy tail before the next forward.
        std::fill(runtime_->last_consumed_.begin(),
                  runtime_->last_consumed_.end(),
                  retired_);
      }
      std::lock_guard<std::mutex> context_lock(mutex_);
      finished_ = true;
    }
    if (success && failure) {
      std::rethrow_exception(failure);
    }
  }
};

void WeightStreamRuntime::Impl::_stop_loader() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& context : pending_) {
      context->_cancel();
    }
  }
  // Queued plans must be cancelled before the pool drains and joins.
  // Destroy the pool before retiring GPU work or releasing backing storage.
  load_pool_.reset();
}

WeightStreamRuntime::Impl::~Impl() { _stop_loader(); }

WeightStreamRuntime::WeightStreamRuntime(torch::Device device,
                                         int32_t total_layers,
                                         int32_t resident_layers,
                                         int32_t buffer_layers)
    : impl_(std::make_shared<Impl>(std::move(device),
                                   total_layers,
                                   resident_layers,
                                   buffer_layers)) {}
WeightStreamRuntime::~WeightStreamRuntime() {
  try {
    close();
  } catch (const std::exception& error) {
    LOG(ERROR) << "Weight streaming teardown failed: " << error.what();
  }
}

void WeightStreamRuntime::append_layer(
    int32_t layer_id,
    const std::vector<torch::Tensor>& weights) {
  auto& owner = *impl_;
  if (owner.sealed_ || owner.closed_) {
    throw std::invalid_argument(
        "weight storage has already been sealed or closed");
  }
  if (layer_id != owner.registered_layers_ || layer_id >= owner.total_) {
    throw std::invalid_argument(
        "weights must be registered once in layer order");
  }
  if (layer_id < owner.resident_) {
    owner.backend_->register_resident_layer(weights);
  } else {
    const int32_t streamed = layer_id - owner.resident_ + 1;
    const bool group_complete =
        streamed % owner.buffer_layers_ == 0 || layer_id + 1 == owner.total_;
    owner.backend_->stage_layer(weights, group_complete);
  }
  ++owner.registered_layers_;
}

void WeightStreamRuntime::seal_and_allocate_buffers() {
  auto& owner = *impl_;
  if (owner.sealed_ || owner.closed_ ||
      owner.registered_layers_ != owner.total_) {
    throw std::invalid_argument("incomplete decoder weight staging");
  }
  const WeightStreamMemoryUsage memory = owner.backend_->allocate_slots();
  owner.sealed_ = true;
  LOG(INFO) << "Weight streaming ready: resident_layers=" << owner.resident_
            << ", buffer_layers="
            << std::min(owner.buffer_layers_, owner.total_ - owner.resident_)
            << ", resident_weight_bytes=" << memory.resident_bytes
            << ", pinned_bytes=" << memory.pinned_bytes
            << ", device_slot_bytes=" << memory.slot_bytes;
}

std::vector<torch::Tensor> WeightStreamRuntime::layer_weights(
    int32_t layer_id) {
  std::lock_guard<std::mutex> lock(impl_->mutex_);
  if (!impl_->sealed_ || impl_->closed_ || layer_id < impl_->resident_ ||
      layer_id >= impl_->total_) {
    throw std::invalid_argument("invalid streamed layer binding");
  }
  const size_t local = static_cast<size_t>(layer_id - impl_->resident_);
  const size_t group = local / impl_->buffer_layers_;
  return impl_->backend_->bind_layer(local,
                                     group % impl_->last_consumed_.size());
}

std::shared_ptr<WeightForwardContext> WeightStreamRuntime::begin() {
  std::lock_guard<std::mutex> lock(impl_->mutex_);
  if (!impl_->sealed_ || impl_->closed_) {
    throw std::invalid_argument(
        "uninitialized/closed weight streaming forward");
  }
  if (auto active = impl_->active_.lock()) {
    std::lock_guard<std::mutex> context_lock(active->mutex_);
    if (!active->finished_) {
      throw std::logic_error(
          "previous weight forward has not finished submission");
    }
  }
  c10::DeviceGuard guard(impl_->device_);
  while (!impl_->pending_.empty()) {
    const auto previous = impl_->pending_.front();
    std::lock_guard<std::mutex> context_lock(previous->mutex_);
    if (!previous->finished_ || !previous->retired_->query() ||
        !previous->load_retired_->query()) {
      break;
    }
    impl_->pending_.pop_front();
  }
  auto context = std::make_shared<WeightForwardContext::Impl>(impl_);
  auto forward =
      std::shared_ptr<WeightForwardContext>(new WeightForwardContext(context));
  VLOG(1) << "Weight streaming group_layers=" << context->group_layers_
          << ", first_slot=0";
  impl_->pending_.push_back(context);
  try {
    impl_->load_pool_->schedule([context] { context->_submit_all(); });
  } catch (...) {
    impl_->pending_.pop_back();
    throw;
  }
  {
    std::lock_guard<std::mutex> context_lock(context->mutex_);
    context->queued_ = true;
  }
  impl_->active_ = context;
  return forward;
}

void WeightForwardContext::wait_layer(int32_t layer_id) {
  auto& context = *impl_;
  c10::DeviceGuard guard(context.runtime_->device_);
  if (layer_id < 0 || layer_id >= context.runtime_->total_) {
    throw std::out_of_range("invalid layer readiness boundary");
  }
  if (layer_id < context.runtime_->resident_ ||
      (layer_id - context.runtime_->resident_) % context.group_layers_ != 0) {
    return;
  }
  const int32_t index =
      (layer_id - context.runtime_->resident_) / context.group_layers_;
  auto& group = context.groups_[index];
  auto& backend = *context.runtime_->backend_;
  const c10::Stream stream = backend.current_compute_stream();
  std::unique_lock<std::mutex> lock(context.mutex_);
  context.compute_stream_ = stream;
  // The event must have been recorded before a stream wait is submitted.
  // This Host wait only waits for publication, not for DMA completion.
  context.progress_.wait(lock, [&] {
    return group.ready || context.load_failure_ || context.cancelled_;
  });
  if (context.load_failure_) {
    std::rethrow_exception(context.load_failure_);
  }
  if (context.cancelled_ || context.finished_) {
    throw std::logic_error("layer readiness was cancelled");
  }
  lock.unlock();
  backend.wait_on_compute(stream, *group.ready);
}

void WeightForwardContext::record_layer(int32_t layer_id) {
  auto& context = *impl_;
  c10::DeviceGuard guard(context.runtime_->device_);
  if (layer_id < 0 || layer_id >= context.runtime_->total_) {
    throw std::out_of_range("invalid layer progress boundary");
  }
  if (layer_id < context.runtime_->resident_) {
    return;
  }
  auto& group = context.groups_[(layer_id - context.runtime_->resident_) /
                                context.group_layers_];
  if (layer_id + 1 != group.end) {
    return;
  }
  auto& backend = *context.runtime_->backend_;
  const c10::Stream stream = backend.current_compute_stream();
  {
    std::lock_guard<std::mutex> lock(context.mutex_);
    if (context.cancelled_ || context.finished_ || group.consumed) {
      throw std::logic_error("invalid layer progress publication");
    }
    context.compute_stream_ = stream;
    group.consumed = backend.record_compute_event(stream);
  }
  context.progress_.notify_all();
}

void WeightForwardContext::cancel_pending_copies() { impl_->_cancel(); }

void WeightForwardContext::finish(bool success) {
  c10::DeviceGuard guard(impl_->runtime_->device_);
  impl_->_finish(success);
}
WeightForwardContext::WeightForwardContext(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
WeightForwardContext::~WeightForwardContext() {
  try {
    finish(false);
  } catch (const std::exception& error) {
    LOG(ERROR) << "Failed to retire decoder weight context: " << error.what();
  }
}

void WeightStreamRuntime::close() {
  {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    if (impl_->closed_) {
      return;
    }
    impl_->closed_ = true;
  }
  c10::DeviceGuard guard(impl_->device_);
  impl_->_stop_loader();
  for (const auto& context : impl_->pending_) {
    context->_finish(false);
    context->retired_->synchronize();
  }
  impl_->backend_->synchronize_copy();
  std::lock_guard<std::mutex> lock(impl_->mutex_);
  impl_->pending_.clear();
  impl_->last_consumed_.clear();
  impl_->backend_->release_storage();
}
}  // namespace xllm
