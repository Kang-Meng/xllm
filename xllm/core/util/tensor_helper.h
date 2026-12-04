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

#pragma once

#include <c10/core/TensorOptions.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/util/slice.h"

namespace xllm {

template <typename T = int32_t>
inline Slice<T> tensor_slice(const torch::Tensor& tensor) {
  CHECK(tensor.defined()) << "tensor_slice requires a defined tensor";
  CHECK(tensor.device().is_cpu()) << "tensor_slice requires a CPU tensor";
  CHECK(tensor.is_contiguous()) << "tensor_slice requires contiguous storage";
  return {tensor.const_data_ptr<T>(), static_cast<size_t>(tensor.numel())};
}

template <typename T>
constexpr torch::ScalarType get_scalar_type() {
  return c10::CppTypeToScalarType<T>::value;
}

namespace detail {

template <typename T>
inline torch::Tensor make_cpu_tensor(const std::vector<T>& values,
                                     bool pinned) {
  torch::Tensor tensor = torch::empty({static_cast<int64_t>(values.size())},
                                      torch::TensorOptions()
                                          .dtype(get_scalar_type<T>())
                                          .device(/*device=*/torch::kCPU)
                                          .pinned_memory(pinned));
  if constexpr (std::is_same_v<T, bool>) {
    std::copy(values.begin(), values.end(), tensor.data_ptr<bool>());
  } else if (!values.empty()) {
    std::memcpy(tensor.data_ptr<T>(), values.data(), values.size() * sizeof(T));
  }
  return tensor;
}

}  // namespace detail

template <typename T>
inline torch::Tensor create_2d_tensor(const std::vector<std::vector<T>>& vec) {
  if (vec.empty()) {
    return {};
  }
  const size_t outer_size = vec.size();
  const size_t inner_size = vec.front().size();
  CHECK(std::all_of(
      vec.begin() + 1,
      vec.end(),
      [inner_size](const auto& values) { return values.size() == inner_size; }))
      << "create_2d_tensor requires rectangular rows";
  torch::Tensor tensor = torch::empty(
      {static_cast<int64_t>(outer_size), static_cast<int64_t>(inner_size)},
      torch::TensorOptions()
          .dtype(get_scalar_type<T>())
          .device(/*device=*/torch::kCPU)
          .pinned_memory(/*pinned_memory=*/true));
  if (inner_size != 0) {
    T* dst = tensor.data_ptr<T>();
    for (const auto& values : vec) {
      std::memcpy(dst, values.data(), inner_size * sizeof(T));
      dst += inner_size;
    }
  }
  return tensor;
}

inline torch::Tensor safe_to(const torch::Tensor& t,
                             const torch::TensorOptions& options,
                             bool non_blocking = false) {
  return t.defined() ? t.to(options, non_blocking) : t;
}

inline torch::Tensor clone_contiguous_detached_tensor(
    const torch::Tensor& tensor) {
  return tensor.detach().clone(torch::MemoryFormat::Contiguous);
}

template <typename T>
inline torch::Tensor make_cpu_tensor(const std::vector<T>& values) {
  return detail::make_cpu_tensor(values, /*pinned=*/false);
}

template <typename T>
inline torch::Tensor make_pinned_cpu_tensor(const std::vector<T>& values) {
  return detail::make_cpu_tensor(values, /*pinned=*/true);
}

template <typename T>
inline torch::Tensor async_h2d_tensor(const std::vector<T>& values,
                                      const torch::Device& device) {
  if (device.is_cpu()) {
    return make_cpu_tensor(values);
  }
  return make_pinned_cpu_tensor(values).to(device, /*non_blocking=*/true);
}

inline std::vector<char> get_the_bytes(std::string filename) {
  std::ifstream input(filename, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                          (std::istreambuf_iterator<char>()));

  input.close();
  return bytes;
}

inline torch::Tensor load_tensor(std::string filename) {
  std::vector<char> f = get_the_bytes(filename);
  torch::IValue x = torch::pickle_load(f);
  torch::Tensor my_tensor = x.toTensor();
  return my_tensor;
}

inline bool file_exists(const std::string& path) {
  std::ifstream file(path);
  return file.good();
}

inline bool tensor_batch_signature_matches(const torch::Tensor& lhs,
                                           const torch::Tensor& rhs) {
  if (!lhs.defined() || !rhs.defined()) {
    return lhs.defined() == rhs.defined();
  }
  if (lhs.scalar_type() != rhs.scalar_type() || lhs.device() != rhs.device() ||
      lhs.dim() != rhs.dim()) {
    return false;
  }
  for (int64_t i = 0; i < lhs.dim(); ++i) {
    if (lhs.size(i) != rhs.size(i)) {
      return false;
    }
  }
  return true;
}

inline torch::Tensor safe_concat(const torch::Tensor& t1,
                                 const torch::Tensor& t2,
                                 const uint32_t dim) {
  if (t1.defined() && t2.defined()) {
    return torch::cat({t1, t2}, dim);
  } else if (!t1.defined()) {
    return t2;
  } else {
    return t1;
  }
}

// Shared compatibility check for materialized concatenation and size previews.
inline bool can_concat_tensors(const std::vector<torch::Tensor>& vec,
                               int64_t dim = 0) {
  if (vec.empty()) {
    return false;
  }

  const auto& ref = vec[0];
  if (!ref.defined()) {
    return false;
  }

  const int64_t ndim = ref.dim();
  if (ndim == 0) {
    return false;
  }

  if (dim < 0) {
    dim += ndim;
  }

  if (dim < 0 || dim >= ndim) {
    return false;
  }

  for (size_t i = 1; i < vec.size(); ++i) {
    const auto& t = vec[i];
    if (!t.defined()) {
      return false;
    }

    if (t.dtype() != ref.dtype() || t.device() != ref.device() ||
        t.dim() != ref.dim()) {
      return false;
    }

    for (int64_t d = 0; d < ndim; ++d) {
      if (d == dim) {
        continue;
      }
      if (t.size(d) != ref.size(d)) {
        return false;
      }
    }
  }
  return true;
}

inline bool safe_concat(const std::vector<torch::Tensor>& vec,
                        torch::Tensor& tar,
                        int64_t dim = 0) {
  if (!can_concat_tensors(vec, dim)) {
    return false;
  }
  tar = torch::cat(vec, dim);
  return true;
}

// save torch tensor to .pt file as pickle format, which is same as torch.save
// in python. .pt file can be loaded by torch.load in python. file_path must end
// with ".pt".
inline void save_tensor_as_pickle(const torch::Tensor& tensor,
                                  const std::string& file_path) {
  std::vector<char> pickled = torch::pickle_save(tensor);
  std::ofstream ofs(file_path, std::ios::binary);
  CHECK(ofs.good()) << "Cannot open file: " << file_path;
  ofs.write(pickled.data(), static_cast<std::streamsize>(pickled.size()));
  CHECK(ofs.good()) << "Write failed to: " << file_path;
}

// Computes the new shape for tensor view casting between dtypes by bytes, for
// use with from_blob.
inline std::vector<int64_t> compute_view_shape(const torch::Tensor& src,
                                               int64_t src_size,
                                               int64_t target_size) {
  std::vector<int64_t> new_sizes = src.sizes().vec();

  if (src_size == target_size) {
    // No size change, just return original shape
    return new_sizes;
  } else if (src_size > target_size) {
    // Splitting: each element will be split into more elements of smaller dtype
    // (e.g., BFloat16 -> char)
    int64_t ratio = src_size / target_size;
    if (new_sizes.empty()) {
      // Scalar tensor: introduce new dimension of length ratio
      new_sizes.push_back(ratio);
    } else {
      // For normal tensors: expand the last dimension accordingly
      // e.g. [8, 2048] -> [8, 4096]
      new_sizes.back() *= ratio;
    }
  } else {
    // Merging: multiple small dtype elements become one larger dtype element
    // (e.g., char -> BFloat16)
    int64_t ratio = target_size / src_size;

    // Ensure tensor is not scalar
    CHECK(!new_sizes.empty()) << "Cannot merge views for a scalar tensor.";

    int64_t last_dim = new_sizes.back();
    // Last dim size must be divisible by merge ratio
    CHECK(last_dim % ratio == 0)
        << "Last dimension size (" << last_dim
        << ") must be divisible by type ratio (" << ratio
        << ") when viewing as a larger dtype.";
    new_sizes.back() = last_dim / ratio;
  }
  return new_sizes;
}

// Simulates the Python tensor.view(dtype) functionality.
// Reinterprets a raw byte tensor (usually uint8) as a tensor of the target data
// type. Note: The input tensor must be contiguous in memory.
inline torch::Tensor view_as_dtype(const torch::Tensor& src,
                                   torch::ScalarType target_dtype) {
  // If the source type already matches the target type, just return as is.
  if (src.scalar_type() == target_dtype) {
    return src;
  }

  // core constraint: require the input tensor to be contiguous for raw memory
  // reinterpretation. use CHECK to enforce contiguity; if failed, the caller
  // must ensure .contiguous() is called beforehand.
  CHECK(src.is_contiguous())
      << "view_as_dtype expects a contiguous tensor. Please call .contiguous() "
         "before passing it in.";

  // calculate the source and target element sizes in bytes.
  int64_t src_element_size = src.element_size();
  int64_t target_element_size = torch::elementSize(target_dtype);
  std::vector<int64_t> new_shape =
      compute_view_shape(src, src_element_size, target_element_size);

  // we pass in a lambda, capture 'src' (by value, increase reference count)
  // when the returned tensor is destroyed, this lambda will be called, thus
  // releasing the reference to src. this makes the new tensor truly own the
  // "share" of the underlying storage, like python's view is safe.
  auto deleter = [src](void*) {
    // this empty lambda just captures src, can keep the memory alive.
    // src will automatically reduce reference count when the lambda is
    // destroyed
  };

  // Create a zero-copy view on the same memory.
  //    Notes:
  //    - data_ptr() directly points to the src tensor's memory.
  //    - The returned tensor does NOT own the memory.
  //    - The src tensor's lifetime MUST cover the returned tensor.
  return torch::from_blob(
      src.data_ptr(), new_shape, deleter, src.options().dtype(target_dtype));
}

inline torch::Tensor to_cpu_contiguous(
    const torch::Tensor& tensor,
    std::optional<torch::ScalarType> dtype = std::nullopt) {
  if (!tensor.defined()) {
    return tensor;
  }
  return tensor
      .to(torch::TensorOptions()
              .device(/*device=*/torch::kCPU)
              .dtype(dtype.value_or(tensor.scalar_type())))
      .contiguous();
}

template <typename T>
inline std::vector<T> tensor_to_vector(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) {
    return {};
  }
  const torch::Tensor cpu_tensor =
      to_cpu_contiguous(tensor, get_scalar_type<T>());
  const T* data_ptr = cpu_tensor.data_ptr<T>();
  const size_t size = static_cast<size_t>(cpu_tensor.numel());
  return std::vector<T>(data_ptr, data_ptr + size);
}

inline std::optional<torch::ScalarType> try_get_scalar_type_from_string(
    const std::string& dtype_str) {
  static const std::unordered_map<std::string, torch::ScalarType> kDtypeMap = {
      {"float16", torch::kFloat16},
      {"bfloat16", torch::kBFloat16},
      {"float32", torch::kFloat32},
      {"float64", torch::kFloat64},
      {"int8", torch::kInt8},
      {"int16", torch::kInt16},
      {"int32", torch::kInt32},
      {"int64", torch::kInt64},
      {"uint8", torch::kUInt8},
      {"bool", torch::kBool},
  };

  auto it = kDtypeMap.find(dtype_str);
  if (it == kDtypeMap.end()) {
    return std::nullopt;
  }
  return it->second;
}

inline torch::Tensor get_tensor_from_blob(const std::vector<int64_t>& dims,
                                          const torch::ScalarType dtype,
                                          const void* dev_addr) {
#if defined(USE_NPU)
  c10::DeviceType device_type = c10::DeviceType::PrivateUse1;
  torch::TensorOptions option =
      torch::TensorOptions().dtype(dtype).device(device_type);

  auto tensor = torch::empty({0}, option);
  auto address = const_cast<void*>(dev_addr);
  torch::DataPtr c10_data_ptr(address, address, [](void*) {}, tensor.device());

  size_t tensor_nbytes = at::detail::computeStorageNbytesContiguous(
      dims, tensor.dtype().itemsize());
  if (tensor_nbytes == 0) {
    return torch::empty(dims, option);
  }

  torch::Storage storage;
  auto fptr = c10::GetStorageImplCreate(device_type);
  auto allocator = c10::GetAllocator(device_type);

  storage = fptr(c10::StorageImpl::use_byte_size_t(),
                 c10::SymInt(tensor_nbytes),
                 std::move(c10_data_ptr),
                 allocator,
                 /*resizable=*/true);

  tensor.set_(storage, 0, dims);
  return tensor;
#elif defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_MLU) || \
    defined(USE_DCU)
#if defined(USE_CUDA) || defined(USE_DCU)
  constexpr auto device_type = torch::kCUDA;
#else
  constexpr auto device_type = torch::kPrivateUse1;
#endif
  const auto options = torch::TensorOptions()
                           .dtype(dtype)
                           .device(device_type)
                           .requires_grad(/*requires_grad=*/false);
  return torch::from_blob(const_cast<void*>(dev_addr), dims, options);
#else
  LOG(FATAL)
      << "get_tensor_from_blob only supports NPU, CUDA, MUSA, MLU and DCU";
#endif
}

inline torch::Tensor get_tensor_from_blob(const std::vector<int64_t>& dims,
                                          const torch::ScalarType dtype,
                                          const void* dev_addr,
                                          const torch::Tensor& owner) {
#if defined(USE_CUDA) || defined(USE_MUSA) || defined(USE_MLU) || \
    defined(USE_DCU)
  CHECK(owner.defined())
      << "get_tensor_from_blob requires a valid owner tensor";

#if defined(USE_CUDA) || defined(USE_DCU)
  constexpr auto device_type = torch::kCUDA;
#else
  constexpr auto device_type = torch::kPrivateUse1;
#endif
  const auto options = torch::TensorOptions()
                           .dtype(dtype)
                           .device(device_type)
                           .requires_grad(/*requires_grad=*/false);
  auto owner_ref = owner;
  auto deleter = [owner_ref](void*) {};
  return torch::from_blob(const_cast<void*>(dev_addr), dims, deleter, options);
#else
  (void)owner;
  return get_tensor_from_blob(dims, dtype, dev_addr);
#endif
}

inline int32_t get_dtype_size(torch::ScalarType dtype) {
  return static_cast<int32_t>(torch::elementSize(dtype));
}

inline torch::ScalarType resolve_ssm_dtype(
    const std::string& mamba_ssm_dtype_str,
    torch::ScalarType default_dtype) {
  if (mamba_ssm_dtype_str.empty()) {
    return default_dtype;
  }
  auto parsed = try_get_scalar_type_from_string(mamba_ssm_dtype_str);
  if (parsed) {
    return parsed.value();
  }
  LOG(WARNING) << "Failed to parse mamba_ssm_dtype='" << mamba_ssm_dtype_str
               << "', falling back to default_dtype: " << default_dtype;
  return default_dtype;
}

inline int64_t resolve_ssm_dtype_size(const std::string& mamba_ssm_dtype_str,
                                      int64_t default_dtype_size) {
  if (mamba_ssm_dtype_str.empty()) {
    return default_dtype_size;
  }
  auto parsed = try_get_scalar_type_from_string(mamba_ssm_dtype_str);
  if (parsed) {
    return get_dtype_size(parsed.value());
  }
  LOG(WARNING) << "Failed to parse mamba_ssm_dtype='" << mamba_ssm_dtype_str
               << "', falling back to default dtype size";
  return default_dtype_size;
}

inline std::vector<int64_t> get_tensor_shape(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) {
    return {};
  }
  c10::IntArrayRef sizes = tensor.sizes();
  return std::vector<int64_t>(sizes.begin(), sizes.end());
}
}  // namespace xllm
