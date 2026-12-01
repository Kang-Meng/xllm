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

#include "framework/kv_cache/kv_cache_utils.h"

#include <glog/logging.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>

#include "core/framework/config/kv_cache_config.h"
#include "core/framework/model/model_args.h"
#include "framework/block/block_utils.h"
#include "framework/kv_cache/cache_layout_builder.h"
#include "framework/kv_cache/kv_cache_shape.h"
#include "util/utils.h"
#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>

#include "platform/npu/npu_host_registration.h"
#endif
#if defined(USE_MLU)
#include "platform/mlu/mlu_host_memory.h"
#endif

namespace xllm {
namespace {

size_t get_tensor_nbytes(const std::vector<int64_t>& dims,
                         torch::ScalarType dtype) {
  size_t count = 1;
  for (int64_t dim : dims) {
    CHECK_GE(dim, 0) << "tensor dim must be non-negative";
    const size_t dim_size = static_cast<size_t>(dim);
    if (dim_size > 0) {
      CHECK_LE(count, std::numeric_limits<size_t>::max() / dim_size)
          << "tensor element count overflow";
    }
    count *= dim_size;
  }
  const size_t elem_size = static_cast<size_t>(torch::elementSize(dtype));
  CHECK_GT(elem_size, static_cast<size_t>(0)) << "tensor dtype size is zero";
  CHECK_LE(count, std::numeric_limits<size_t>::max() / elem_size)
      << "tensor byte size overflow";
  return count * elem_size;
}

#if defined(USE_NPU)
void free_acl_tensor(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  const auto acl_ret = aclrtFree(ptr);
  CHECK(acl_ret == ACL_SUCCESS)
      << "aclrtFree failed, ret=" << std::hex << acl_ret << ", ptr=" << ptr;
}

class DsaDecodeHostKVAllocator final : public KVCacheTensorAllocator {
 public:
  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    CHECK(role == KVCacheTensorRole::KEY || role == KVCacheTensorRole::VALUE);
    CHECK(device.is_privateuseone());
    CHECK_EQ(dtype, torch::kBFloat16);
    CHECK_EQ(shape.size(), 4);
    CHECK(shape[0] > 0 && shape[1] == 128 && shape[2] == 1 &&
          shape[3] == (role == KVCacheTensorRole::KEY ? 512 : 64));
    const c10::DeviceGuard guard(device);
    const size_t bytes = get_tensor_nbytes(shape, dtype);
    const size_t alignment = host_page_size();
    CHECK_LE(bytes, std::numeric_limits<size_t>::max() - 2 * (alignment - 1));
    const size_t mapped_bytes = (bytes + alignment - 1) / alignment * alignment;
    void* allocation = nullptr;
    CHECK_EQ(aclrtMallocHost(&allocation, mapped_bytes + alignment - 1),
             ACL_SUCCESS)
        << "Cannot allocate DSA Host KV, bytes=" << bytes;
    const uintptr_t base = reinterpret_cast<uintptr_t>(allocation);
    void* address = reinterpret_cast<void*>(
        base + (alignment - base % alignment) % alignment);
    void* alias = nullptr;
    CHECK_EQ(aclrtHostRegister(
                 address, mapped_bytes, ACL_HOST_REGISTER_MAPPED, &alias),
             ACL_SUCCESS)
        << "Cannot map DSA Host KV, bytes=" << mapped_bytes;
    CHECK_NE(alias, nullptr);
    std::shared_ptr<void> storage(address, [device, allocation](void* mapped) {
      const c10::DeviceGuard release_guard(device);
      CHECK_EQ(aclrtHostUnregister(mapped), ACL_SUCCESS)
          << "Cannot release DSA Host KV with a live device mapping.";
      CHECK_EQ(aclrtFreeHost(allocation), ACL_SUCCESS);
    });
    return torch::from_blob(
        address,
        shape,
        [storage = std::move(storage)](void*) {},
        torch::dtype(dtype).device(torch::kCPU));
  }
};
#endif

// Per-token fp32 scale tensor, shaped as the cache shape with the trailing
// (head_dim) dimension removed.
torch::Tensor alloc_scale(const std::vector<int64_t>& cache_shape,
                          const torch::Device& device) {
  std::vector<int64_t> scale_shape(cache_shape.begin(), cache_shape.end() - 1);
  return torch::zeros(scale_shape,
                      torch::dtype(torch::kFloat32).device(device));
}

torch::Tensor alloc_cache_tensor(KVCacheTensorRole role,
                                 const std::vector<int64_t>& shape,
                                 torch::ScalarType dtype,
                                 const KVCacheCreateOptions& create_options) {
  std::shared_ptr<KVCacheTensorAllocator> allocator =
      create_options.tensor_allocator();
  if (allocator == nullptr) {
    allocator = default_kv_tensor_allocator();
  }
  return allocator->allocate(role, shape, dtype, create_options.device());
}

}  // namespace

#if defined(USE_NPU)
torch::Tensor alloc_npu_huge_page_tensor(const std::vector<int64_t>& dims,
                                         torch::ScalarType dtype,
                                         aclFormat format) {
  void* buffer = nullptr;
  const size_t nbytes = get_tensor_nbytes(dims, dtype);
  // aclrtMalloc rejects zero-byte buffers; preserve the requested empty shape.
  if (nbytes == 0) {
    auto empty_tensor = torch::empty(dims,
                                     torch::dtype(dtype).device(torch::Device(
                                         c10::DeviceType::PrivateUse1)));
    auto* empty_storage = static_cast<torch_npu::NPUStorageImpl*>(
        empty_tensor.storage().unsafeGetStorageImpl());
    empty_storage->npu_desc_.npu_format_ = format;
    return empty_tensor;
  }
  auto acl_ret = aclrtMalloc(&buffer, nbytes, ACL_MEM_MALLOC_HUGE_ONLY);
  CHECK(acl_ret == ACL_SUCCESS)
      << "aclrtMalloc KV cache failed, ret=" << std::hex << acl_ret
      << ", nbytes=" << nbytes;

  constexpr c10::DeviceType device_type = c10::DeviceType::PrivateUse1;
  auto tensor = torch::empty(
      {0}, torch::TensorOptions().dtype(dtype).device(device_type));
  torch::DataPtr data_ptr(buffer, buffer, free_acl_tensor, tensor.device());

  auto* storage_create = c10::GetStorageImplCreate(device_type);
  auto* allocator = c10::GetAllocator(device_type);
  torch::Storage storage = storage_create(c10::StorageImpl::use_byte_size_t(),
                                          c10::SymInt(nbytes),
                                          std::move(data_ptr),
                                          allocator,
                                          true);

  tensor.set_(storage, 0, dims);
  auto* tensor_storage = static_cast<torch_npu::NPUStorageImpl*>(
      tensor.storage().unsafeGetStorageImpl());
  tensor_storage->npu_desc_.npu_format_ = format;
  return tensor;
}
#endif

bool KVCacheCreateOptions::mla_packed_c8() const {
  return util::enable_mla_packed_c8(enable_kv_cache_quant(), model_type());
}

bool is_linear_attention_layer(int64_t layer_idx,
                               int64_t full_attention_interval,
                               const std::vector<std::string>& layer_types) {
  if (!layer_types.empty()) {
    if (layer_idx < 0 ||
        layer_idx >= static_cast<int64_t>(layer_types.size())) {
      return false;
    }
    const std::string& layer_type = layer_types[static_cast<size_t>(layer_idx)];
    // Full, sparse and sliding attention use paged KV, not Conv/SSM state.
    if (is_paged_kv_layer_type(layer_type)) {
      return false;
    }
    // Only an explicit linear marker flips the layer to the conv/ssm cache.
    // Unknown tags defer to the interval heuristic below instead of guessing
    // linear — a wrong guess flips the whole KV layout and corrupts serving.
    if (layer_type == "linear_attention") {
      return true;
    }
  }
  if (full_attention_interval <= 1) {
    return false;
  }
  return (layer_idx + 1) % full_attention_interval != 0;
}

bool use_npu_nz_kv_cache_layout(const std::string& model_type) {
  return (model_type == "deepseek_v3" || model_type == "deepseek_v3_mtp") &&
         ::xllm::KVCacheConfig::get_instance().enable_prefix_cache();
}

KVCacheTensors create_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options) {
  KVCacheTensors tensors;
  // GLM-5.2 SFA C8 packs [int8 nope | bf16 rope | fp32 scale] into a single
  // byte tensor. The kernels dereference the whole 656B row through a single
  // int8 pointer, and K==V, so allocate one tensor and alias value_cache to
  // it.
  const bool mla_packed_c8 = create_options.mla_packed_c8();
#if defined(USE_MLU)
  tensors.key_cache = alloc_cache_tensor(KVCacheTensorRole::KEY,
                                         kv_cache_shape.key_cache_shape(),
                                         create_options.dtype(),
                                         create_options);
  if (kv_cache_shape.has_value_cache_shape()) {
    tensors.value_cache = alloc_cache_tensor(KVCacheTensorRole::VALUE,
                                             kv_cache_shape.value_cache_shape(),
                                             create_options.dtype(),
                                             create_options);
  }
#elif defined(USE_NPU)
  const aclFormat npu_format_type =
      get_npu_kv_cache_format(create_options.model_type());
  const torch::ScalarType key_dtype =
      mla_packed_c8 ? torch::kChar : create_options.dtype();
  const auto& allocator = create_options.tensor_allocator();
  const auto allocate = [&](KVCacheTensorRole role,
                            const std::vector<int64_t>& shape,
                            torch::ScalarType dtype) {
    if (allocator != nullptr) {
      return allocator->allocate(role, shape, dtype, create_options.device());
    }
    if (create_options.enable_kv_cache_huge_page_allocator()) {
      return alloc_npu_huge_page_tensor(shape, dtype, npu_format_type);
    }
    return at_npu::native::npu_format_cast(
        torch::empty(shape,
                     torch::dtype(dtype).device(create_options.device())),
        npu_format_type);
  };
  tensors.key_cache = allocate(
      KVCacheTensorRole::KEY, kv_cache_shape.key_cache_shape(), key_dtype);
  if (!mla_packed_c8 && kv_cache_shape.has_value_cache_shape()) {
    tensors.value_cache = allocate(KVCacheTensorRole::VALUE,
                                   kv_cache_shape.value_cache_shape(),
                                   create_options.dtype());
  }
  // MLA SFA C8 aliases value_cache to key_cache so K == V share the packed
  // int8 byte tensor. Set the alias once after allocation instead of
  // re-copying it inside every huge-page / non-huge-page branch.
  if (mla_packed_c8) {
    tensors.value_cache = tensors.key_cache;
  }
#else
  tensors.key_cache = alloc_cache_tensor(KVCacheTensorRole::KEY,
                                         kv_cache_shape.key_cache_shape(),
                                         create_options.dtype(),
                                         create_options);

  // deepseek_v3 model has no value cache on mlu device
  if (!kv_cache_shape.value_cache_shape().empty()) {
    tensors.value_cache = alloc_cache_tensor(KVCacheTensorRole::VALUE,
                                             kv_cache_shape.value_cache_shape(),
                                             create_options.dtype(),
                                             create_options);
  }
#endif
  return tensors;
}

IndexedKVCacheTensors create_indexed_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options) {
  CHECK(kv_cache_shape.has_index_cache_shape())
      << "index_cache_shape must be initialized.";
  IndexedKVCacheTensors tensors;
  if (kv_cache_shape.has_kpool_tail_shape()) {
    CHECK(!create_options.enable_indexer_cache_quant());
    CHECK_EQ(create_options.dtype(), torch::kBFloat16);
#if defined(USE_NPU)
    const aclFormat npu_format_type =
        get_npu_kv_cache_format(create_options.model_type());
    if (create_options.enable_kv_cache_huge_page_allocator()) {
      tensors.kpool_tail = alloc_npu_huge_page_tensor(
          kv_cache_shape.kpool_tail_shape(), torch::kFloat32, npu_format_type);
      tensors.kpool_tail.zero_();
    } else {
      tensors.kpool_tail = at_npu::native::npu_format_cast(
          torch::zeros(
              kv_cache_shape.kpool_tail_shape(),
              torch::dtype(torch::kFloat32).device(create_options.device())),
          npu_format_type);
    }
    // A finite gate marks a circular-tail row as initialized. Invalid or
    // unwritten rows stay at -inf so pool completion can reject stale slots.
    tensors.kpool_tail.select(/*dim=*/1, /*index=*/1)
        .fill_(-std::numeric_limits<float>::infinity());
#else
    tensors.kpool_tail = alloc_cache_tensor(KVCacheTensorRole::KPOOL_TAIL,
                                            kv_cache_shape.kpool_tail_shape(),
                                            torch::kBFloat16,
                                            create_options);
#endif
  }
  const bool mla_packed_c8 = create_options.mla_packed_c8();
  if (create_options.enable_kv_cache_quant() && !mla_packed_c8) {
    QuantizedKVCacheTensors quantized_tensors =
        create_quantized_kv_cache_tensors(kv_cache_shape, create_options);
    tensors.kv_cache_tensors = quantized_tensors.kv_cache_tensors;
    tensors.key_cache_scale = quantized_tensors.key_cache_scale;
    tensors.value_cache_scale = quantized_tensors.value_cache_scale;
  } else {
    // SFA C8 packs int8 nope + bf16 rope + fp32 scale into a single byte
    // tensor via create_kv_cache_tensors (K==V, no per-token scale tensor).
    tensors.kv_cache_tensors =
        create_kv_cache_tensors(kv_cache_shape, create_options);
  }

#if defined(USE_MLU)
  const torch::ScalarType index_dtype =
      create_options.enable_indexer_cache_quant() ? torch::kChar
                                                  : create_options.dtype();
  tensors.index_cache = alloc_cache_tensor(KVCacheTensorRole::INDEX,
                                           kv_cache_shape.index_cache_shape(),
                                           index_dtype,
                                           create_options);
#elif defined(USE_NPU)
  const torch::ScalarType index_dtype =
      create_options.enable_indexer_cache_quant() ? torch::kChar
                                                  : create_options.dtype();
  const aclFormat npu_format_type =
      get_npu_kv_cache_format(create_options.model_type());
  if (create_options.enable_kv_cache_huge_page_allocator()) {
    tensors.index_cache = alloc_npu_huge_page_tensor(
        kv_cache_shape.index_cache_shape(), index_dtype, npu_format_type);
  } else {
    tensors.index_cache = at_npu::native::npu_format_cast(
        torch::empty(kv_cache_shape.index_cache_shape(),
                     torch::dtype(index_dtype).device(create_options.device())),
        npu_format_type);
  }
#else
  tensors.index_cache = torch::zeros(
      kv_cache_shape.index_cache_shape(),
      torch::dtype(create_options.dtype()).device(create_options.device()));
#endif
  if (create_options.enable_indexer_cache_quant()) {
#if !defined(USE_MLU) && !defined(USE_NPU)
    CHECK(false) << "Indexer cache INT8 is unsupported on this backend.";
#endif
    if (kv_cache_shape.has_index_cache_scale_shape()) {
#if defined(USE_MLU)
      tensors.index_cache_scale =
          alloc_cache_tensor(KVCacheTensorRole::INDEX_SCALE,
                             kv_cache_shape.index_cache_scale_shape(),
                             torch::kFloat32,
                             create_options);
#elif defined(USE_NPU)
      tensors.index_cache_scale = torch::zeros(
          kv_cache_shape.index_cache_scale_shape(),
          torch::dtype(torch::kFloat16).device(create_options.device()));
#else
      tensors.index_cache_scale = torch::zeros(
          kv_cache_shape.index_cache_scale_shape(),
          torch::dtype(torch::kFloat32).device(create_options.device()));
#endif
    } else {
#if defined(USE_MLU)
      std::vector<int64_t> scale_shape(
          kv_cache_shape.index_cache_shape().begin(),
          kv_cache_shape.index_cache_shape().end() - 1);
      tensors.index_cache_scale =
          alloc_cache_tensor(KVCacheTensorRole::INDEX_SCALE,
                             scale_shape,
                             torch::kFloat32,
                             create_options);
#else
      tensors.index_cache_scale = alloc_scale(
          kv_cache_shape.index_cache_shape(), create_options.device());
#endif
    }
  }
  return tensors;
}

QuantizedKVCacheTensors create_quantized_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options) {
#if !defined(USE_MLU)
  // MLA SFA C8 flows through create_indexed_kv_cache_tensors + the packed
  // shape from KVCacheShape (int8 dtype, K==V, no scale). Everything else on
  // non-MLU stays rejected.
  CHECK(!create_options.enable_kv_cache_quant() ||
        create_options.mla_packed_c8())
      << util::kNonMluKvCacheQuantRejectMsg;
#endif

  QuantizedKVCacheTensors tensors;
  KVCacheCreateOptions quantized_options = create_options;
  quantized_options.dtype(torch::kChar);
  tensors.kv_cache_tensors =
      create_kv_cache_tensors(kv_cache_shape, quantized_options);

  const std::vector<int64_t>& key_cache_shape =
      kv_cache_shape.key_cache_shape();
  std::vector<int64_t> key_scale_shape(key_cache_shape.begin(),
                                       key_cache_shape.end() - 1);

  // float32 scale tensor for quantized KV cache (int8)
  tensors.key_cache_scale = alloc_cache_tensor(KVCacheTensorRole::KEY_SCALE,
                                               key_scale_shape,
                                               torch::kFloat32,
                                               create_options);
  if (!kv_cache_shape.value_cache_shape().empty()) {
    const std::vector<int64_t>& value_cache_shape =
        kv_cache_shape.value_cache_shape();
    std::vector<int64_t> value_scale_shape(value_cache_shape.begin(),
                                           value_cache_shape.end() - 1);
    tensors.value_cache_scale =
        alloc_cache_tensor(KVCacheTensorRole::VALUE_SCALE,
                           value_scale_shape,
                           torch::kFloat32,
                           create_options);
  }

  return tensors;
}

LinearAttentionKVCacheTensors create_linear_attention_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options) {
  CHECK(kv_cache_shape.has_conv_cache_shape())
      << "conv_cache_shape must be initialized.";
  CHECK(kv_cache_shape.has_ssm_cache_shape())
      << "ssm_cache_shape must be initialized.";
  LinearAttentionKVCacheTensors tensors;

#if defined(USE_NPU)
  if (create_options.enable_kv_cache_huge_page_allocator()) {
    tensors.conv_cache =
        alloc_npu_huge_page_tensor(kv_cache_shape.conv_cache_shape(),
                                   create_options.dtype(),
                                   ACL_FORMAT_ND);
    tensors.conv_cache.zero_();
    tensors.ssm_cache =
        alloc_npu_huge_page_tensor(kv_cache_shape.ssm_cache_shape(),
                                   create_options.ssm_dtype(),
                                   ACL_FORMAT_ND);
    tensors.ssm_cache.zero_();
  } else {
    tensors.conv_cache = at_npu::native::npu_format_cast(
        torch::zeros(kv_cache_shape.conv_cache_shape(),
                     torch::dtype(create_options.dtype())
                         .device(create_options.device())),
        ACL_FORMAT_ND);
    tensors.ssm_cache = at_npu::native::npu_format_cast(
        torch::zeros(kv_cache_shape.ssm_cache_shape(),
                     torch::dtype(create_options.ssm_dtype())
                         .device(create_options.device())),
        ACL_FORMAT_ND);
  }
#else
  tensors.conv_cache = alloc_cache_tensor(KVCacheTensorRole::CONV,
                                          kv_cache_shape.conv_cache_shape(),
                                          create_options.dtype(),
                                          create_options);
  tensors.ssm_cache = alloc_cache_tensor(KVCacheTensorRole::SSM,
                                         kv_cache_shape.ssm_cache_shape(),
                                         create_options.ssm_dtype(),
                                         create_options);
#endif

  return tensors;
}

#if defined(USE_NPU)
aclFormat get_npu_kv_cache_format(const std::string& model_type) {
  return use_npu_nz_kv_cache_layout(model_type) ? ACL_FORMAT_FRACTAL_NZ
                                                : ACL_FORMAT_ND;
}

std::shared_ptr<KVCacheTensorAllocator> dsa_decode_host_kv_allocator() {
  return std::make_shared<DsaDecodeHostKVAllocator>();
}
#endif

namespace {

#if !defined(USE_MLU)
void release_host_region(void*& base_ptr, size_t& total_bytes) {
  if (base_ptr == nullptr || total_bytes == 0) {
    base_ptr = nullptr;
    total_bytes = 0;
    return;
  }
#if defined(USE_NPU)
  aclrtHostUnregister(base_ptr);
#endif
  munlock(base_ptr, total_bytes);
  munmap(base_ptr, total_bytes);
  base_ptr = nullptr;
  total_bytes = 0;
}
#endif

}  // namespace

HostPageAlignedRegion::HostPageAlignedRegion() = default;

HostPageAlignedRegion::HostPageAlignedRegion(size_t bytes) {
  if (bytes == 0) {
    return;
  }
#if defined(USE_MLU)
  mlu_region_ = std::make_unique<mlu::MLUHostMemoryRegion>(bytes);
  base_ptr = mlu_region_->data();
  total_bytes = mlu_region_->size();
#else
  const size_t page_size = static_cast<size_t>(host_page_size());
  CHECK_LE(bytes, std::numeric_limits<size_t>::max() - (page_size - 1))
      << "Host region byte count overflows page rounding: bytes=" << bytes
      << ", page_size=" << page_size;
  total_bytes = ((bytes + page_size - 1) / page_size) * page_size;

  base_ptr = mmap(nullptr,
                  total_bytes,
                  PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS,
                  -1,
                  0);
  CHECK(base_ptr != MAP_FAILED)
      << "Failed to mmap host memory, size=" << total_bytes;
  if (mlock(base_ptr, total_bytes) != 0) {
    const int32_t err = errno;
    munmap(base_ptr, total_bytes);
    base_ptr = nullptr;
    total_bytes = 0;
    LOG(FATAL) << "mlock failed, errno=" << err << " (" << strerror(err)
               << "). Run: ulimit -l unlimited";
  }

#if defined(USE_NPU)
  void* mapped_ptr = nullptr;
  const aclError ret = aclrtHostRegister(
      base_ptr, total_bytes, ACL_HOST_REGISTER_MAPPED, &mapped_ptr);
  if (ret != ACL_SUCCESS) {
    munlock(base_ptr, total_bytes);
    munmap(base_ptr, total_bytes);
    base_ptr = nullptr;
    total_bytes = 0;
  }
  CHECK_EQ(ret, ACL_SUCCESS) << "aclrtHostRegister fail: " << ret;
#endif
#endif
}

HostPageAlignedRegion::HostPageAlignedRegion(
    HostPageAlignedRegion&& other) noexcept
    : base_ptr(other.base_ptr),
      total_bytes(other.total_bytes)
#if defined(USE_MLU)
      ,
      mlu_region_(std::move(other.mlu_region_))
#endif
{
  other.base_ptr = nullptr;
  other.total_bytes = 0;
}

HostPageAlignedRegion& HostPageAlignedRegion::operator=(
    HostPageAlignedRegion&& other) noexcept {
  if (this == &other) {
    return *this;
  }
#if !defined(USE_MLU)
  release_host_region(base_ptr, total_bytes);
#else
  mlu_region_ = std::move(other.mlu_region_);
#endif
  base_ptr = other.base_ptr;
  total_bytes = other.total_bytes;
  other.base_ptr = nullptr;
  other.total_bytes = 0;
  return *this;
}

HostPageAlignedRegion::~HostPageAlignedRegion() {
#if !defined(USE_MLU)
  release_host_region(base_ptr, total_bytes);
#endif
}

int64_t scale_host_block_count(int64_t block_count, double host_blocks_factor) {
  CHECK_GT(block_count, 0) << "block_count must be positive.";
  CHECK(std::isfinite(host_blocks_factor))
      << "host_blocks_factor must be finite.";
  CHECK_GE(host_blocks_factor, 0.0)
      << "host_blocks_factor must be non-negative.";
  const double factor = std::max(host_blocks_factor, 1.0);
  const long double scaled_block_count =
      static_cast<long double>(block_count) * static_cast<long double>(factor);
  CHECK_LE(scaled_block_count,
           static_cast<long double>(std::numeric_limits<int64_t>::max()))
      << "scaled host block count exceeds the int64 limit.";
  return std::max<int64_t>(block_count,
                           static_cast<int64_t>(scaled_block_count));
}

int64_t prefill_host_linear_block_count(int64_t host_kv_block_count,
                                        int64_t kv_block_size,
                                        int64_t chunk_size) {
  CHECK_GT(host_kv_block_count, 0) << "host KV block count must be positive.";
  CHECK_GT(kv_block_size, 0) << "KV block size must be positive.";
  CHECK_GT(chunk_size, 0)
      << "max_tokens_per_chunk_for_prefill must be positive to size the "
         "prefill Host linear pool.";
  CHECK_LE(host_kv_block_count,
           std::numeric_limits<int64_t>::max() / kv_block_size)
      << "Host KV token capacity exceeds the int64 limit.";
  const int64_t host_token_capacity = host_kv_block_count * kv_block_size;
  const int64_t linear_blocks = host_token_capacity / chunk_size;
  CHECK_GT(linear_blocks, 1)
      << "prefill Host linear pool needs more than one slot; host KV holds "
      << host_token_capacity << " tokens and chunk size is " << chunk_size;
  return linear_blocks;
}

int64_t dsv4_host_swa_block_count(int64_t checkpoint_block_count,
                                  double host_blocks_factor,
                                  int64_t window_size,
                                  int64_t block_size,
                                  int64_t cache_unit_size) {
  CHECK_GT(cache_unit_size, 0);
  const int64_t unit_size = cache_unit_size;
  CHECK_GT(block_size, 0);
  CHECK_EQ(unit_size % block_size, 0);
  const int64_t window_blocks = get_swa_blocks_per_seq(window_size, block_size);
  const int64_t blocks_per_unit = unit_size / block_size;
  const int64_t blocks_per_checkpoint =
      std::min(window_blocks, blocks_per_unit);
  const int64_t host_checkpoint_blocks =
      scale_host_block_count(checkpoint_block_count, host_blocks_factor);
  CHECK_LE(host_checkpoint_blocks,
           std::numeric_limits<int64_t>::max() / blocks_per_checkpoint);
  return host_checkpoint_blocks * blocks_per_checkpoint;
}

std::optional<std::string> validate_host_cache_options(
    const HostCacheValidationOptions& options) {
  if (!std::isfinite(options.host_blocks_factor) ||
      options.host_blocks_factor < 0.0) {
    std::ostringstream error;
    error << "Invalid host prefix-cache offload configuration "
          << "(host_blocks_factor=" << options.host_blocks_factor
          << "): --host_blocks_factor must be finite and non-negative.";
    return error.str();
  }

  if (options.host_blocks_factor <= 1.0) {
    return std::nullopt;
  }

  std::vector<std::string> violations;
  violations.reserve(10);
  const long double host_block_count =
      static_cast<long double>(options.device_block_count) *
      static_cast<long double>(options.host_blocks_factor);
  if (options.device_block_count <= 0 ||
      host_block_count >
          static_cast<long double>(std::numeric_limits<uint32_t>::max())) {
    violations.emplace_back(
        "requested host block count exceeds the uint32 block-manager limit; "
        "reduce --host_blocks_factor");
  }
  if (!options.supports_host_kv_offload) {
    violations.emplace_back(
        "the current platform has no host KV offload copy/synchronization "
        "provider");
  }
  const bool has_linear_cache_shape =
      options.has_conv_cache_shape && options.has_ssm_cache_shape;
  const bool enable_offload_only_decode =
      options.enable_disagg_pd && options.enable_kvcache_store &&
      options.instance_role == InstanceRole::DECODE && !has_linear_cache_shape;
  if (!options.enable_prefix_cache && !enable_offload_only_decode) {
    violations.emplace_back(
        "prefix caching is disabled for this engine; host offload requires "
        "an engine configuration that supports prefix caching");
  }
  if (options.enable_disagg_pd) {
  } else if (options.instance_role != InstanceRole::DEFAULT) {
    violations.emplace_back(
        "host offload outside disaggregated serving requires the DEFAULT "
        "instance role");
  }

  // Quantized KV caches add scale tensors whose host offload and restore
  // lifecycle is not supported consistently by the common path yet.
  if (options.kv_cache_dtype != "auto") {
    violations.emplace_back(
        "quantized KV cache scales are not transferred to host memory; set "
        "--kv_cache_dtype=auto");
  }
  if (!options.has_key_cache_shape) {
    violations.emplace_back("KV cache has no key-cache tensor to offload");
  }
  if (options.has_grouped_cache_layout &&
      !options.supports_grouped_cache_offload) {
    std::ostringstream violation;
    violation << "model \"" << options.model_type
              << "\" uses a grouped cache layout (for example SWA/KV) that "
                 "host offload "
                 "does not support";
    violations.emplace_back(violation.str());
  }
  if (options.has_conv_cache_shape != options.has_ssm_cache_shape) {
    std::ostringstream violation;
    violation << "model \"" << options.model_type
              << "\" has a partial linear-attention cache layout; Host "
                 "offload requires both conv and SSM tensors";
    violations.emplace_back(violation.str());
  }
  // FRACTAL_NZ pools (NPU deepseek_v3 family with prefix cache, see
  // use_npu_nz_kv_cache_layout) keep an interleaved physical layout that the
  // zero-copy fold views cannot refold, so kv split indexer pages or a
  // replicated draft pool cannot be host-offloaded over that layout. The
  // fold path rejects such tensors as an internal invariant backstop; this
  // rule must also fire here, before workers allocate caches.
  if (options.is_npu_platform && options.needs_transfer_folding &&
      use_npu_nz_kv_cache_layout(options.model_type)) {
    std::ostringstream violation;
    violation << "model \"" << options.model_type
              << "\" allocates FRACTAL_NZ KV pools on NPU under prefix "
                 "caching; host offload does not support kv split / "
                 "replicated draft pools over that layout";
    violations.emplace_back(violation.str());
  }

  if (violations.empty()) {
    return std::nullopt;
  }

  std::ostringstream error;
  error << "Invalid host prefix-cache offload configuration "
        << "(host_blocks_factor=" << options.host_blocks_factor << "): ";
  for (size_t i = 0; i < violations.size(); ++i) {
    if (i != 0) {
      error << "; ";
    }
    error << violations[i];
  }
  error << ". Fix the listed settings or disable offload with "
           "--host_blocks_factor=0.";
  return error.str();
}

std::vector<int64_t> build_host_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor) {
  CHECK(!base_shape.empty()) << "base_shape must not be empty.";
  std::vector<int64_t> host_shape = base_shape;
  host_shape[0] = scale_host_block_count(host_shape[0], host_blocks_factor);
  return host_shape;
}

std::vector<int64_t> build_host_group_tensor_shape(
    const std::vector<int64_t>& base_shape,
    double host_blocks_factor,
    int64_t layer_count) {
  CHECK_GT(layer_count, 0) << "layer_count must be positive.";
  std::vector<int64_t> host_shape =
      build_host_tensor_shape(base_shape, host_blocks_factor);
  host_shape.insert(host_shape.begin() + 1, layer_count);
  return host_shape;
}

std::vector<int64_t> fold_shape_for_host_transfer(
    const std::vector<int64_t>& shape,
    KVCacheTensorRole::Value role,
    int64_t replicated_block_pages) {
  // One row-count source of truth: physical_rows_per_resource() encodes the
  // same rule the Mooncake manifest path records, so the host transfer and
  // the manifest cannot drift apart. LINEAR roles never reach the fold (they
  // pre-view their checkpoint stride), so the stride stays 1 here.
  const int64_t pages =
      physical_rows_per_resource(role,
                                 std::max<int64_t>(replicated_block_pages, 1),
                                 /*ssm_checkpoint_stride=*/1);
  // P=1 pools keep the raw shape; folding below needs at least a
  // [rows, per-row-dims...] layout to merge rows into dim 1.
  if (pages <= 1) {
    return shape;
  }
  CHECK_GE(shape.size(), 2)
      << "a folded cache shape needs at least [rows, tokens] for role "
      << static_cast<int32_t>(role);
  CHECK_EQ(shape[0] % pages, 0)
      << "cache shape rows must be divisible by pages-per-block for role "
      << static_cast<int32_t>(role);
  std::vector<int64_t> folded = shape;
  folded[0] /= pages;
  folded[1] *= pages;
  return folded;
}

#if defined(USE_NPU)
namespace {
// A view() only rewrites the logical descriptor of a cache tensor. Pools
// allocated in FRACTAL_NZ (deepseek_v3 / deepseek_v3_mtp with prefix cache,
// see get_npu_kv_cache_format()) still report contiguous logical strides,
// but their physical storage stays interleaved, so every host/device copy
// through a folded view mis-addresses rows. Casting to ND inside the fold
// would not make the combination correct either: npu_format_cast
// materializes a copy, and the folded tensor is registered once as the
// pool's transfer tensor, so later pool writes would stay invisible to
// every D2H and an H2D would land in the copy. Folding such a pool must
// fail here instead of silently corrupting transfers.
bool has_foldable_storage_format(const torch::Tensor& tensor) {
  if (!tensor.device().is_privateuseone()) {
    return true;
  }
  return at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND;
}
}  // namespace
#endif

torch::Tensor fold_tensor_rows_for_transfer(const torch::Tensor& tensor,
                                            KVCacheTensorRole::Value role,
                                            int64_t replicated_block_pages) {
  const int64_t pages =
      physical_rows_per_resource(role,
                                 std::max<int64_t>(replicated_block_pages, 1),
                                 /*ssm_checkpoint_stride=*/1);
  if (pages <= 1 || !tensor.defined() || tensor.numel() == 0) {
    return tensor;
  }
  CHECK(tensor.is_contiguous())
      << "host transfer folding requires a contiguous cache tensor for role "
      << static_cast<int32_t>(role);
#if defined(USE_NPU)
  CHECK(has_foldable_storage_format(tensor))
      << "host transfer folding requires an ND-format NPU cache tensor for "
         "role "
      << static_cast<int32_t>(role)
      << ": a FRACTAL_NZ pool (deepseek_v3/deepseek_v3_mtp with prefix "
         "cache) keeps an interleaved physical layout that a view cannot "
         "refold; kv split / replicated draft pool offload is unsupported "
         "for that combination";
#endif
  const std::vector<int64_t> folded_shape = fold_shape_for_host_transfer(
      tensor.sizes().vec(), role, replicated_block_pages);
  return tensor.view(folded_shape);
}

void create_host_page_aligned_tensor(const std::vector<int64_t>& dims,
                                     torch::ScalarType dtype,
                                     torch::Tensor* tensor,
                                     HostPageAlignedRegion* region) {
  CHECK(tensor != nullptr) << "tensor must not be null.";
  CHECK(region != nullptr) << "region must not be null.";
  const size_t tensor_bytes = get_tensor_nbytes(dims, dtype);
  CHECK_GT(tensor_bytes, static_cast<size_t>(0))
      << "host cache tensor bytes must be positive.";

  *region = HostPageAlignedRegion(tensor_bytes);
  std::memset(region->base_ptr, 0, region->total_bytes);
  *tensor = torch::from_blob(
      region->base_ptr,
      dims,
      torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCPU)));
  CHECK(tensor->is_contiguous()) << "host cache tensor must be contiguous.";
}

}  // namespace xllm
