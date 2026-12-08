/* Copyright 2025-2026 The xLLM Authors.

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

#include "framework/kv_cache/kv_cache.h"

#include <glog/logging.h>

#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#if defined(USE_NPU)
#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif
#endif

#include "framework/kv_cache/deepseek_v4_kv_cache_impl.h"
#include "framework/kv_cache/indexed_kv_cache_impl.h"
#include "framework/kv_cache/linear_attention_kv_cache_impl.h"
#include "framework/kv_cache/quantized_kv_cache_impl.h"
#include "platform/sleepable_allocator.h"
#include "util/tensor_helper.h"
#include "util/utils.h"

namespace xllm {
namespace {

std::unique_ptr<KVCacheImpl> create_kv_cache_impl(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options,
    int64_t layer_id) {
  CHECK_GE(layer_id, 0) << "KV cache layer_id must be non-negative.";

  const bool mla_packed_c8 = create_options.mla_packed_c8();
#if !defined(USE_MLU)
  // NPU SFA C8 (packed int8 nope + bf16 rope + fp32 scale) is currently the
  // only quant path wired on non-MLU. Every other non-MLU quant use is
  // hard-rejected so callers do not silently fall through to unsupported
  // shapes. On MLU the classic quant path stays legal; mla_packed_c8() is
  // gated to NPU by util::enable_mla_packed_c8() so this branch is dead there.
  CHECK(!create_options.enable_kv_cache_quant() || mla_packed_c8)
      << util::kNonMluKvCacheQuantRejectMsg;
#endif

  const bool is_linear_layer =
      create_options.enable_linear_attention() &&
      is_linear_attention_layer(layer_id,
                                create_options.full_attention_interval(),
                                create_options.layer_types());
  if (is_linear_layer) {
    return std::make_unique<LinearAttentionKVCacheImpl>(kv_cache_shape,
                                                        create_options);
  }

  // SFA C8 packs int8 nope + bf16 rope + fp32 scale into a single byte tensor
  // that must flow through IndexedKVCacheImpl (K==V alias, no separate scale
  // slab). Route it before the generic quant fallbacks so an unusual gate
  // combination (for example indexer cache eliminated by a future platform)
  // cannot drop it into QuantizedKVCacheImpl by accident.
  //
  // IndexedKVCacheImpl requires an index cache shape. GLM-5.2 has an indexer
  // by construction (index_n_heads > 0), so this CHECK just makes that
  // invariant local rather than letting a future non-indexed model type slip
  // through supports_mla_kv_cache_quant() into a FATAL deeper in
  // create_indexed_kv_cache_tensors().
  if (mla_packed_c8) {
    CHECK(create_options.enable_lighting_indexer())
        << "SFA C8 packed KV cache requires an indexer (index_n_heads > 0).";
    return std::make_unique<IndexedKVCacheImpl>(kv_cache_shape, create_options);
  }

  if (create_options.enable_kv_cache_quant() &&
      !create_options.enable_lighting_indexer()) {
    return std::make_unique<QuantizedKVCacheImpl>(kv_cache_shape,
                                                  create_options);
  }

  bool enable_indexer_cache = create_options.enable_lighting_indexer();
  const std::vector<bool>& indexer_cache_enabled_layers =
      create_options.indexer_cache_enabled_layers();
  if (!indexer_cache_enabled_layers.empty()) {
    CHECK_EQ(indexer_cache_enabled_layers.size(),
             static_cast<size_t>(create_options.num_layers()))
        << "Indexer cache layer mask must match num_layers.";
    enable_indexer_cache =
        enable_indexer_cache &&
        indexer_cache_enabled_layers[static_cast<size_t>(layer_id)];
  }

  if (enable_indexer_cache) {
    return std::make_unique<IndexedKVCacheImpl>(kv_cache_shape, create_options);
  }

  if (create_options.enable_kv_cache_quant()) {
    return std::make_unique<QuantizedKVCacheImpl>(kv_cache_shape,
                                                  create_options);
  }

  return std::make_unique<KVCacheImpl>(kv_cache_shape, create_options);
}

std::unique_ptr<KVCacheImpl> create_host_kv_cache_impl(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options,
    BlockType type,
    int64_t layer_count) {
  // Host prefix-cache offload allocates key/value pairs with the model dtype
  // and ignores the packed C8 byte layout. validate_host_cache_options()
  // already rejects `--kv_cache_dtype != auto` for host offload; mirror that
  // guarantee here so a stray host ctor invocation cannot silently allocate
  // 1312 B/token host tensors that would then diverge from the device 656 B
  // packed rows.
  CHECK(!create_options.mla_packed_c8())
      << "Host KV cache offload does not support the SFA C8 packed layout; "
         "set --max_host_memory_utilization=0 or --kv_cache_dtype=auto.";
  CHECK(!kv_cache_shape.has_grouped_cache_layout())
      << "Grouped Host tensors must be constructed from persistent cache "
         "views.";

  switch (type) {
    case BlockType::LINEAR:
      return std::make_unique<LinearAttentionKVCacheImpl>(
          kv_cache_shape, create_options, type, layer_count);
    case BlockType::KV:
      if (create_options.enable_lighting_indexer()) {
        return std::make_unique<IndexedKVCacheImpl>(
            kv_cache_shape, create_options, type, layer_count);
      }
      return std::make_unique<KVCacheImpl>(
          kv_cache_shape, create_options, type, layer_count);
    default:
      LOG(FATAL) << "Unsupported non-DSV4 host block type: "
                 << static_cast<int32_t>(type);
  }
}

// Allocate standard key/value KV cache for all layers on a single VMM-backed
// SleepableAllocator region (RL deep-sleep mode). Each layer's K/V tensor is a
// view into the region at aligned offsets, so sleep()/wake_up() release and
// re-acquire the whole region's physical HBM at once.
void allocate_sleepable_kv_caches(std::vector<KVCache>& kv_caches,
                                  const KVCacheShape& kv_cache_shape,
                                  const KVCacheCreateOptions& create_options) {
  CHECK(kv_cache_shape.has_key_cache_shape() &&
        kv_cache_shape.has_value_cache_shape())
      << "Sleep mode requires key and value cache shapes.";
  CHECK(!kv_cache_shape.has_index_cache_shape() &&
        !kv_cache_shape.has_conv_cache_shape() &&
        !kv_cache_shape.has_ssm_cache_shape())
      << "Sleep mode only supports standard key/value KV cache.";
  CHECK(!create_options.enable_linear_attention() &&
        !create_options.enable_lighting_indexer() &&
        !create_options.enable_kv_cache_quant())
      << "Sleep mode does not support linear/indexer/quantized KV cache.";

  CHECK(!kv_cache_shape.has_kpool_tail_shape() ||
        create_options.layer_cache_owned().empty())
      << "Compressed KPool requires owned layer caches.";
  const int64_t num_layers = create_options.num_layers();
  const std::vector<int64_t>& k_shape = kv_cache_shape.key_cache_shape();
  const std::vector<int64_t>& v_shape = kv_cache_shape.value_cache_shape();
  const size_t elt_size = torch::elementSize(create_options.dtype());

  auto numel_of = [](const std::vector<int64_t>& shape) {
    return std::accumulate(
        shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
  };
  constexpr size_t kTensorAlign = 512;
  auto align_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
  const size_t k_stride = align_up(numel_of(k_shape) * elt_size, kTensorAlign);
  const size_t v_stride = align_up(numel_of(v_shape) * elt_size, kTensorAlign);
  const size_t total_bytes =
      (k_stride + v_stride) * static_cast<size_t>(num_layers);

  // Map the (large) KV region in 1 GiB physical chunks rather than a single
  // huge handle: a single multi-GiB aclrtMallocPhysical is more failure-prone
  // under HBM fragmentation than several smaller chunks.
  constexpr size_t kKvChunkBytes = 1ULL << 30;  // 1 GiB
  void* base = SleepableAllocator::get_instance().reserve_and_map(
      MemTag::KV_CACHE, create_options.device(), total_bytes, kKvChunkBytes);

  uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  for (int64_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
    torch::Tensor k_tensor = get_tensor_from_blob(
        k_shape, create_options.dtype(), reinterpret_cast<void*>(addr));
    addr += k_stride;
    torch::Tensor v_tensor = get_tensor_from_blob(
        v_shape, create_options.dtype(), reinterpret_cast<void*>(addr));
    addr += v_stride;
#if defined(USE_NPU)
    k_tensor = at_npu::native::npu_format_cast(k_tensor, ACL_FORMAT_ND);
    v_tensor = at_npu::native::npu_format_cast(v_tensor, ACL_FORMAT_ND);
#endif
    kv_caches.emplace_back(KVCacheTensors{k_tensor, v_tensor});
  }

  LOG(INFO) << "Allocated sleepable KV cache: num_layers=" << num_layers
            << ", total_bytes=" << total_bytes << ", base=" << base;
}

// One scratch layer for non-owners. Empty indexer mask exposes the superset
// ABI.
KVCache create_layerwise_scratch_cache(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options) {
  KVCacheCreateOptions scratch_options = create_options;
  scratch_options.indexer_cache_enabled_layers(std::vector<bool>{});
  scratch_options.layer_cache_owned(std::vector<bool>{});
  scratch_options.enable_linear_attention(false);
  return KVCache(kv_cache_shape,
                 scratch_options,
                 /*layer_id=*/0,
                 /*owns_layer_cache=*/false);
}

}  // namespace

KVCache::KVCache() : impl_(std::make_unique<KVCacheImpl>()) {}

KVCache::KVCache(const KVCacheTensors& tensors)
    : impl_(std::make_unique<KVCacheImpl>(tensors)) {}

KVCache::KVCache(const IndexedKVCacheTensors& tensors)
    : impl_(std::make_unique<IndexedKVCacheImpl>(tensors)) {}

KVCache::KVCache(const LinearAttentionKVCacheTensors& tensors)
    : impl_(std::make_unique<LinearAttentionKVCacheImpl>(tensors)) {}

KVCache::KVCache(const QuantizedKVCacheTensors& tensors)
    : impl_(std::make_unique<QuantizedKVCacheImpl>(tensors)) {}

KVCache::KVCache(const DeepSeekV4KVCacheTensors& tensors)
    : impl_(std::make_unique<DeepSeekV4KVCacheImpl>(tensors)) {}

KVCache::KVCache(const KVCacheShape& kv_cache_shape,
                 const KVCacheCreateOptions& create_options,
                 int64_t layer_id,
                 bool owns_layer_cache)
    : owns_layer_cache_(owns_layer_cache),
      impl_(create_kv_cache_impl(kv_cache_shape, create_options, layer_id)) {}

KVCache::KVCache(const KVCacheShape& kv_cache_shape,
                 const KVCacheCreateOptions& create_options,
                 BlockType type,
                 int64_t layer_count)
    : impl_(create_host_kv_cache_impl(kv_cache_shape,
                                      create_options,
                                      type,
                                      layer_count)) {}

torch::Tensor KVCache::get_k_cache() const { return impl_->get_k_cache(); }

torch::Tensor KVCache::get_v_cache() const { return impl_->get_v_cache(); }

torch::Tensor KVCache::get_kpool_tail() const {
  return impl_->get_kpool_tail();
}

bool KVCache::has_request_state() const {
  return get_ssm_cache().defined() || get_kpool_tail().defined() ||
         !request_states_.empty();
}

torch::Tensor KVCache::get_index_cache() const {
  return impl_->get_index_cache();
}

std::vector<KVCacheTensor> KVCache::get_cache_tensors() const {
  auto tensors = impl_->get_cache_tensors();
  tensors.reserve(tensors.size() + request_states_.size());
  for (const auto& [role, state] : request_states_) {
    tensors.emplace_back(KVCacheTensor{
        role, state.tensor, cache_group_id(BlockType::LINEAR), true});
  }
  return tensors;
}

void KVCache::allocate_request_state(const RequestStateSpec& spec,
                                     int64_t num_slots,
                                     const KVCacheCreateOptions& options) {
  CHECK_GT(num_slots, kPaddingLinearStateId);
  CHECK(owns_layer_cache_);
  CHECK(spec.role != KVCacheTensorRole::INVALID);
  CHECK(!request_states_.contains(spec.role));
  CHECK_GT(request_state_slot_bytes(spec), 0);
  CHECK(request_states_.empty() || request_state_slots() == num_slots);
  std::vector<int64_t> shape;
  shape.reserve(spec.shape.size() + 1);
  shape.emplace_back(num_slots);
  shape.insert(shape.end(), spec.shape.begin(), spec.shape.end());
  auto allocator = options.tensor_allocator();
  if (!allocator) {
    allocator = default_kv_tensor_allocator();
  }
  auto tensor =
      allocator->allocate(spec.role, shape, spec.dtype, options.device());
  CHECK(tensor.is_contiguous());
  CHECK(tensor.sizes().vec() == shape);
  CHECK(tensor.scalar_type() == spec.dtype);
  CHECK(tensor.device() == options.device());
  tensor.fill_(spec.initial_value);
  request_states_.emplace(spec.role,
                          RequestState{std::move(tensor), spec.initial_value});
}

torch::Tensor KVCache::get_request_state(KVCacheTensorRole role) const {
  const auto it = request_states_.find(role);
  CHECK(it != request_states_.end())
      << "Missing framework request state: " << role.to_string();
  return it->second.tensor;
}

int64_t KVCache::request_state_slots() const {
  return request_states_.empty()
             ? 0
             : request_states_.begin()->second.tensor.size(0);
}

void KVCache::reset_request_state_slot(int64_t slot) const {
  if (request_states_.empty()) {
    return;
  }
  CHECK_GE(slot, 0);
  CHECK_LT(slot, request_state_slots());
  for (const auto& [role, state] : request_states_) {
    state.tensor.select(0, slot).fill_(state.initial_value);
  }
}

void allocate_request_states(std::vector<KVCache>& kv_caches,
                             const std::vector<RequestStateSpec>& specs,
                             int64_t num_slots,
                             const KVCacheCreateOptions& options) {
  for (const auto& spec : specs) {
    CHECK_GE(spec.layer_id, 0);
    CHECK_LT(spec.layer_id, kv_caches.size());
    kv_caches[spec.layer_id].allocate_request_state(spec, num_slots, options);
  }
}

std::optional<torch::Tensor> KVCache::get_k_cache_scale() const {
  return impl_->get_k_cache_scale();
}

std::optional<torch::Tensor> KVCache::get_v_cache_scale() const {
  return impl_->get_v_cache_scale();
}

std::optional<torch::Tensor> KVCache::get_indexer_cache_scale() const {
  return impl_->get_indexer_cache_scale();
}

torch::Tensor KVCache::get_conv_cache() const {
  return impl_->get_conv_cache();
}

torch::Tensor KVCache::get_ssm_cache() const { return impl_->get_ssm_cache(); }

torch::Tensor KVCache::get_swa_cache() const { return impl_->get_swa_cache(); }

BlockTypeTensorMap KVCache::get_block_type_tensors(BlockType type) const {
  return impl_->get_block_type_tensors(type);
}

BlockTypeTensorMap KVCache::get_block_type_tensors(
    BlockType type,
    size_t checkpoint_row) const {
  return impl_->get_block_type_tensors(type, checkpoint_row);
}

torch::Tensor KVCache::get_compress_kv_state() const {
  return impl_->get_compress_kv_state();
}

torch::Tensor KVCache::get_compress_score_state() const {
  return impl_->get_compress_score_state();
}

torch::Tensor KVCache::get_compress_index_kv_state() const {
  return impl_->get_compress_index_kv_state();
}

torch::Tensor KVCache::get_compress_index_score_state() const {
  return impl_->get_compress_index_score_state();
}

torch::Tensor KVCache::get_compress_state() const {
  return impl_->get_compress_state();
}

torch::Tensor KVCache::get_compress_index_state() const {
  return impl_->get_compress_index_state();
}

std::vector<std::vector<int64_t>> KVCache::get_shapes() {
  return impl_->get_shapes();
}

bool KVCache::empty() const { return impl_->empty(); }

KVCache KVCache::create_shared_view() const {
  KVCache view;
  view.owns_layer_cache_ = false;
  view.impl_ = impl_;
  return view;
}

void KVCache::swap_blocks(torch::Tensor& src_tensor,
                          torch::Tensor& dst_tensor) {
  if (!owns_layer_cache_) {
    return;
  }
  impl_->swap_blocks(src_tensor, dst_tensor);
}

void allocate_kv_caches(std::vector<KVCache>& kv_caches,
                        const KVCacheShape& kv_cache_shape,
                        const KVCacheCreateOptions& create_options) {
  CHECK(kv_caches.empty()) << "KV caches are already initialized.";

  CHECK(!kv_cache_shape.has_kpool_tail_shape() ||
        create_options.layer_cache_owned().empty())
      << "Compressed KPool requires owned layer caches.";
  const int64_t num_layers = create_options.num_layers();
  kv_caches.reserve(num_layers);
  const std::vector<bool>& layer_cache_owned =
      create_options.layer_cache_owned();
  if (!layer_cache_owned.empty()) {
    CHECK_EQ(layer_cache_owned.size(), static_cast<size_t>(num_layers))
        << "Layer cache ownership mask must match num_layers.";
  }

  if (util::is_deepseek_v4_model_type(create_options.model_type())) {
    for (int64_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
      kv_caches.emplace_back(
          create_dsv4_cache_tensors(kv_cache_shape, create_options, layer_idx));
    }
    return;
  }

  if (create_options.enable_sleep_mode()) {
    CHECK(layer_cache_owned.empty())
        << "Sleep mode does not support layerwise split.";
    allocate_sleepable_kv_caches(kv_caches, kv_cache_shape, create_options);
    return;
  }

  if (layer_cache_owned.empty()) {
    for (int64_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
      kv_caches.emplace_back(kv_cache_shape,
                             create_options,
                             layer_idx,
                             /*owns_layer_cache=*/true);
    }
    return;
  }

  // Views share the scratch impl, so the tensors stay alive after this local
  // scratch object goes out of scope.
  const KVCache scratch_cache =
      create_layerwise_scratch_cache(kv_cache_shape, create_options);
  for (int64_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
    if (!layer_cache_owned[static_cast<size_t>(layer_idx)]) {
      kv_caches.emplace_back(scratch_cache.create_shared_view());
      continue;
    }
    kv_caches.emplace_back(kv_cache_shape,
                           create_options,
                           layer_idx,
                           /*owns_layer_cache=*/true);
  }
}

}  // namespace xllm
