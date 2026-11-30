/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <aclnn/acl_meta.h>
#include <c10/core/DeviceGuard.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"

namespace xllm::joyo_v2 {

inline torch::Tensor batch_expert_matmul_nz(const torch::Tensor& input,
                                            const torch::Tensor& nz_weight) {
  TORCH_CHECK(input.device().is_privateuseone() &&
                  input.device() == nz_weight.device() &&
                  input.scalar_type() == torch::kBFloat16 &&
                  nz_weight.scalar_type() == torch::kBFloat16 &&
                  input.is_contiguous() && nz_weight.is_contiguous(),
              "Expert NZ BMM requires contiguous BF16 tensors on the same NPU");
  TORCH_CHECK(input.dim() == 3 && nz_weight.dim() == 5 &&
                  input.size(0) == nz_weight.size(0) && input.size(2) > 0 &&
                  input.size(2) == nz_weight.size(2) * 16 &&
                  nz_weight.size(3) == 16 && nz_weight.size(4) == 16,
              "Expert NZ BMM expects [E, M, K] and [E, N1, K1, 16, 16]");

  const auto n = nz_weight.size(1) * 16;
  auto output =
      torch::empty({input.size(0), input.size(1), n}, input.options());
  if (output.numel() == 0) {
    return output;
  }

  using GetWorkspace = int (*)(const aclTensor*,
                               const aclTensor*,
                               aclTensor*,
                               int8_t,
                               uint64_t*,
                               aclOpExecutor**);
  using Execute = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
  using xllm::kernel::npu::aclnn::detail::get_op_api_func;
  static const auto get_workspace =
      get_op_api_func<GetWorkspace>("aclnnBatchMatMulWeightNzGetWorkspaceSize");
  static const auto execute =
      get_op_api_func<Execute>("aclnnBatchMatMulWeightNz");
  TORCH_CHECK(
      get_workspace && execute,
      "The installed CANN runtime must provide aclnnBatchMatMulWeightNz");

  const c10::DeviceGuard guard(input.device());
  using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
  const auto make_nd = [](const torch::Tensor& tensor) {
    return AclTensor(aclCreateTensor(tensor.sizes().data(),
                                     tensor.dim(),
                                     ACL_BF16,
                                     tensor.strides().data(),
                                     0,
                                     ACL_FORMAT_ND,
                                     tensor.sizes().data(),
                                     tensor.dim(),
                                     tensor.data_ptr()),
                     aclDestroyTensor);
  };
  auto x = make_nd(input);
  auto y = make_nd(output);
  const auto k = input.size(2);
  const std::array<int64_t, 3> weight_shape{input.size(0), k, n};
  const std::array<int64_t, 3> weight_strides{k * n, n, 1};
  AclTensor w(aclCreateTensor(weight_shape.data(),
                              weight_shape.size(),
                              ACL_BF16,
                              weight_strides.data(),
                              0,
                              ACL_FORMAT_FRACTAL_NZ,
                              nz_weight.sizes().data(),
                              nz_weight.dim(),
                              nz_weight.data_ptr()),
              aclDestroyTensor);
  TORCH_CHECK(x && w && y, "Failed to create CANN expert NZ BMM descriptors");

  constexpr int8_t kKeepDtype = 0;
  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  const auto prepare_status = get_workspace(
      x.get(), w.get(), y.get(), kKeepDtype, &workspace_size, &executor);
  TORCH_CHECK(prepare_status == ACL_SUCCESS,
              "aclnnBatchMatMulWeightNzGetWorkspaceSize failed: ",
              aclGetRecentErrMsg());
  TORCH_CHECK(workspace_size <=
                  static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
              "CANN expert NZ BMM workspace size exceeds int64");

  auto workspace = torch::empty({static_cast<int64_t>(workspace_size)},
                                input.options().dtype(torch::kUInt8));
  const auto stream = c10_npu::getCurrentNPUStream(input.device().index());
  // Submit after the framework's queued work on this stream.
  const auto status = execute(workspace_size ? workspace.data_ptr() : nullptr,
                              workspace_size,
                              executor,
                              stream.stream(true));
  TORCH_CHECK(status == ACL_SUCCESS,
              "aclnnBatchMatMulWeightNz failed: ",
              aclGetRecentErrMsg());
  for (const auto& tensor : {input, nz_weight, output, workspace}) {
    if (tensor.numel() != 0) {
      c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(),
                                                 stream);
    }
  }
  return output;
}

}  // namespace xllm::joyo_v2
