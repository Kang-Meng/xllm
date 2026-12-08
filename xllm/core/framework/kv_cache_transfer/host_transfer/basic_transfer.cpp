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

#include "framework/kv_cache_transfer/host_transfer/basic_transfer.h"

#include <glog/logging.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "framework/kv_cache_transfer/host_transfer/transfer_utils.h"
#include "platform/batch_memcpy.h"
#include "platform/device.h"
#include "platform/layer_synchronizer.h"
#include "util/blockingconcurrentqueue.h"

namespace xllm {
namespace {

constexpr int32_t kStreamTimeoutMs = 60000;
constexpr size_t kCopyStreamCount = 6;

// Stage only fragmented Host blocks. Each leased stream owns its storage so
// simultaneous loads and offloads cannot reuse each other's DMA buffers.
constexpr int64_t kStagingBytes = 8 * 1024 * 1024;

struct CopyStreamState {
  std::unique_ptr<Stream> stream;
  HostPageAlignedRegion region;
  torch::Tensor staging;
};

using CopyStreamQueue =
    moodycamel::BlockingConcurrentQueue<std::unique_ptr<CopyStreamState>>;

class CopyStreamLease final {
 public:
  explicit CopyStreamLease(CopyStreamQueue* streams) : streams_(streams) {
    streams_->wait_dequeue(stream_);
  }

  ~CopyStreamLease() { streams_->enqueue(std::move(stream_)); }

  CopyStreamLease(const CopyStreamLease&) = delete;
  CopyStreamLease& operator=(const CopyStreamLease&) = delete;

  Stream* get() const { return stream_->stream.get(); }

  torch::Tensor& staging(int64_t block_bytes) {
    torch::Tensor& buffer = stream_->staging;
    if (!buffer.defined() || buffer.numel() < block_bytes) {
      create_host_page_aligned_tensor({std::max(block_bytes, kStagingBytes)},
                                      torch::kUInt8,
                                      &buffer,
                                      &stream_->region);
    }
    return buffer;
  }

  void drain_or_die(const char* reason) const {
    try {
      const int32_t result = get()->synchronize();
      if (result != 0) {
        LOG(FATAL) << "Failed to drain Host KV copy stream: reason=" << reason
                   << ", result=" << result;
      }
    } catch (const std::exception& error) {
      LOG(FATAL) << "Failed to drain Host KV copy stream: reason=" << reason
                 << ", error=" << error.what();
    }
  }

 private:
  CopyStreamQueue* streams_ = nullptr;
  std::unique_ptr<CopyStreamState> stream_;
};

class BlockCopyBatch final {
 public:
  BlockCopyBatch(BatchMemcpy& backend,
                 CopyStreamLease& stream,
                 bool is_load,
                 size_t estimated_blocks)
      : backend_(backend), stream_(stream), is_load_(is_load) {
    host_.reserve(estimated_blocks);
    device_.reserve(estimated_blocks);
  }

  bool append(torch::Tensor host,
              torch::Tensor device,
              const std::vector<HostCacheCopyRegion>& regions) {
    if (device.is_cpu()) {
      copy_host_block(static_cast<uint8_t*>(host.data_ptr()),
                      static_cast<uint8_t*>(device.data_ptr()),
                      regions,
                      is_load_);
      return true;
    }
    const int64_t bytes = static_cast<int64_t>(device.nbytes());
    const HostCacheCopyRegion& first = regions.front();
    if (regions.size() == 1 && first.rows == 1 &&
        (is_load_ || first.write_host) && first.device_offset == 0 &&
        first.bytes == static_cast<size_t>(bytes)) {
      host = host.view({-1}).narrow(
          0, first.host_offset / host.element_size(), device.numel());
    } else {
      // Flush before growing or reusing the staging allocation.
      if (used_ > 0 && bytes > capacity_ - used_ && !flush()) {
        return false;
      }
      torch::Tensor& staging = stream_.staging(bytes);
      capacity_ = staging.numel();
      torch::Tensor local = staging.narrow(0, used_, bytes);
      auto* canonical = static_cast<uint8_t*>(host.data_ptr());
      uint8_t* packed = local.data_ptr<uint8_t>();
      if (is_load_) {
        copy_host_block(canonical, packed, regions, true);
      } else {
        scatters_.push_back({canonical, packed, &regions});
      }
      host = std::move(local);
      used_ += bytes;
    }
    host_.emplace_back(std::move(host));
    device_.emplace_back(std::move(device));
    return true;
  }

  bool flush() {
    if (host_.empty()) {
      return true;
    }
    const bool ok = is_load_
                        ? backend_.submit_h2d(host_, device_, stream_.get())
                        : backend_.copy_d2h(device_, host_, stream_.get());
    if (!ok) {
      stream_.drain_or_die("block copy failed");
      return false;
    }
    if (used_ > 0 && is_load_) {
      stream_.drain_or_die("H2D staging buffer reuse");
    }
    for (const Scatter& scatter : scatters_) {
      copy_host_block(scatter.host, scatter.packed, *scatter.regions, false);
    }
    scatters_.clear();
    host_.clear();
    device_.clear();
    used_ = 0;
    return true;
  }

 private:
  struct Scatter {
    uint8_t* host;
    uint8_t* packed;
    const std::vector<HostCacheCopyRegion>* regions;
  };
  BatchMemcpy& backend_;
  CopyStreamLease& stream_;
  bool is_load_;
  int64_t used_ = 0;
  int64_t capacity_ = 0;
  std::vector<torch::Tensor> host_;
  std::vector<torch::Tensor> device_;
  std::vector<Scatter> scatters_;
};

bool copy_blocks(const HostKVLayout& layout,
                 const std::vector<HostKVMapping>& mappings,
                 const LayerRange& range,
                 bool is_load,
                 BatchMemcpy& backend,
                 CopyStreamLease& stream) {
  BlockCopyBatch batch(
      backend,
      stream,
      is_load,
      mappings.size() * static_cast<size_t>(range.end - range.begin));
  std::unordered_map<const HostKVLayerLayout*,
                     std::unordered_map<size_t, BlockTypeTensorMap>>
      device_tensor_cache;
  for (const HostKVMapping& mapping : mappings) {
    const HostKVGroupLayout& group = layout.group(mapping.group_id);
    for (const HostKVLayerLayout& layer : group.layers) {
      if (layer.absolute_layer_id < range.begin ||
          layer.absolute_layer_id >= range.end) {
        continue;
      }
      auto& cached_offsets = device_tensor_cache[&layer];
      auto tensor_it = cached_offsets.find(mapping.checkpoint_row);
      if (tensor_it == cached_offsets.end()) {
        tensor_it = cached_offsets
                        .emplace(mapping.checkpoint_row,
                                 get_device_transfer_tensors(
                                     layer, mapping.checkpoint_row))
                        .first;
      }
      const BlockTypeTensorMap& device_tensors = tensor_it->second;
      for (const auto& [role, device_tensor] : device_tensors) {
        if (!is_load && group.offload_read_only_roles.contains(role)) {
          continue;
        }
        auto host_it = group.host_roles.find(role);
        if (host_it == group.host_roles.end()) {
          continue;
        }
        torch::Tensor device_block = device_tensor[mapping.device_block_id];
        torch::Tensor host_block =
            host_it->second[mapping.host_block_id][layer.group_layer_slot];
        const std::vector<HostCacheCopyRegion>& regions =
            group.role_block_regions.at(role);
        if (!batch.append(
                std::move(host_block), std::move(device_block), regions)) {
          return false;
        }
      }
    }
  }
  return batch.flush();
}

}  // namespace

class BasicHostKVTransfer::Impl final {
 public:
  Impl(const HostKVLayout& layout,
       const Device& device,
       const Stream& compute_stream,
       uint32_t layer_copy_batches,
       std::unique_ptr<BatchMemcpy> batch_memcpy)
      : layout_(layout),
        device_(device),
        compute_stream_(compute_stream),
        layers_per_event_(
            get_layers_per_event(layout.num_layers(), layer_copy_batches)),
        ranges_(build_layer_ranges(layout.num_layers(), layers_per_event_)),
        batch_memcpy_(std::move(batch_memcpy)) {
    if (batch_memcpy_ == nullptr) {
      batch_memcpy_ = create_batch_memcpy(device_);
    } else {
      batch_memcpy_->init(device_.index());
    }
    CHECK(batch_memcpy_ != nullptr) << "Host KV batch memcpy is unavailable.";
    for (size_t index = 0; index < kCopyStreamCount; ++index) {
      auto state = std::make_unique<CopyStreamState>();
      state->stream = device_.get_stream_from_pool(kStreamTimeoutMs);
      streams_.enqueue(std::move(state));
    }
  }

  HostKVLoadHandle prepare_load(bool draft) const {
    const uint32_t count = event_count() + static_cast<uint32_t>(draft);
    HostKVLoadHandle handle{create_layer_synchronizer(count),
                            layers_per_event()};
    if (draft) {
      handle.draft_event_index = event_count();
    }
    return handle;
  }

  uint32_t event_count() const { return static_cast<uint32_t>(ranges_.size()); }

  uint32_t layers_per_event() const { return layers_per_event_; }

  bool load(const HostKVRequest& request, const HostKVLoadHandle& handle) {
    CopyStreamLease stream(&streams_);
    for (size_t index = 0; index < ranges_.size(); ++index) {
      if (!copy_blocks(layout_,
                       request.target_mappings,
                       ranges_[index],
                       /*is_load=*/true,
                       *batch_memcpy_,
                       stream)) {
        return false;
      }
      if (!handle.synchronizer->record_stream(static_cast<int64_t>(index),
                                              stream.get())) {
        stream.drain_or_die("layer-ready event recording failed");
        return false;
      }
    }
    if (request.draft_mappings.empty()) {
      return true;
    }
    const uint32_t draft_event = handle.draft_event_index.value_or(
        static_cast<uint32_t>(ranges_.size()));
    return load_draft_on_stream(
        request.draft_mappings, handle.synchronizer, draft_event, stream);
  }

  bool load_draft(const std::vector<HostKVMapping>& draft_mappings,
                  const std::shared_ptr<LayerSynchronizer>& synchronizer,
                  uint32_t draft_event_index) {
    CopyStreamLease stream(&streams_);
    return load_draft_on_stream(
        draft_mappings, synchronizer, draft_event_index, stream);
  }

  bool load_draft_on_stream(
      const std::vector<HostKVMapping>& draft_mappings,
      const std::shared_ptr<LayerSynchronizer>& synchronizer,
      uint32_t draft_event_index,
      CopyStreamLease& stream) {
    for (const LayerRange& range : ranges_) {
      if (!copy_blocks(layout_,
                       draft_mappings,
                       range,
                       /*is_load=*/true,
                       *batch_memcpy_,
                       stream)) {
        return false;
      }
    }
    if (!synchronizer->record_stream(static_cast<int64_t>(draft_event_index),
                                     stream.get())) {
      stream.drain_or_die("draft cache completion event recording failed");
      return false;
    }
    return true;
  }

  bool offload(const HostKVRequest& request) {
    CopyStreamLease stream(&streams_);
    stream.get()->wait_stream(compute_stream_);
    // DSA kernels write mapped Host KV on the producer stream. The CPU must
    // wait for those writes before reading it.
    if (layout_.has_host_backed_roles()) {
      stream.drain_or_die("producer writes to mapped Host KV");
    }
    const auto offload_mappings =
        [this, &stream](const std::vector<HostKVMapping>& mappings) {
          for (const LayerRange& range : ranges_) {
            if (!copy_blocks(layout_,
                             mappings,
                             range,
                             /*is_load=*/false,
                             *batch_memcpy_,
                             stream)) {
              return false;
            }
          }
          return true;
        };
    return offload_mappings(request.target_mappings) &&
           offload_mappings(request.draft_mappings);
  }

  void drain() {
    if (drained_) {
      return;
    }
    drained_ = true;
    std::unique_ptr<CopyStreamState> stream;
    while (streams_.try_dequeue(stream)) {
      if (stream != nullptr && stream->stream->synchronize() != 0) {
        LOG(FATAL) << "Failed to drain Basic Host KV copy stream.";
      }
    }
  }

 private:
  const HostKVLayout& layout_;
  Device device_;
  const Stream& compute_stream_;
  uint32_t layers_per_event_ = 1;
  std::vector<LayerRange> ranges_;
  std::unique_ptr<BatchMemcpy> batch_memcpy_;
  CopyStreamQueue streams_;
  bool drained_ = false;
};

BasicHostKVTransfer::BasicHostKVTransfer(
    HostKVLayout layout,
    const Device& device,
    const Stream& compute_stream,
    uint32_t layer_copy_batches,
    std::unique_ptr<BatchMemcpy> batch_memcpy)
    : HostKVTransfer(std::move(layout)),
      impl_(std::make_unique<Impl>(this->layout(),
                                   device,
                                   compute_stream,
                                   layer_copy_batches,
                                   std::move(batch_memcpy))) {}

BasicHostKVTransfer::~BasicHostKVTransfer() { drain(); }

HostKVLoadHandle BasicHostKVTransfer::prepare_load(bool draft) {
  return impl_->prepare_load(draft);
}

void BasicHostKVTransfer::drain() { impl_->drain(); }

uint32_t BasicHostKVTransfer::load_event_count() const {
  return impl_->event_count();
}

uint32_t BasicHostKVTransfer::layers_per_event() const {
  return impl_->layers_per_event();
}

bool BasicHostKVTransfer::load_impl(const HostKVRequest& request,
                                    const HostKVLoadHandle& handle) {
  return impl_->load(request, handle);
}

bool BasicHostKVTransfer::load_draft_impl(
    const std::vector<HostKVMapping>& draft_mappings,
    const std::shared_ptr<LayerSynchronizer>& synchronizer,
    uint32_t draft_event_index) {
  return impl_->load_draft(draft_mappings, synchronizer, draft_event_index);
}

bool BasicHostKVTransfer::offload_impl(const HostKVRequest& request) {
  return impl_->offload(request);
}

}  // namespace xllm
