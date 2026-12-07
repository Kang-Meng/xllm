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

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace xllm {
namespace {
TEST(WeightStreamRuntimeTest, PackedFormatsAndAddressesSurviveReuseAndAbort) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  // Construct before the first tensor materializes the device context.
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/6,
                              /*resident_layers=*/1,
                              /*buffer_layers=*/2);
  // The last group has just one layer, but needs more bytes than either full
  // group. Its weights must still fit and survive reuse of the first slot.
  const auto weight_rows = [](int32_t layer) -> int32_t {
    return layer == 5 ? 512 : 16 * (layer + 1);
  };
  for (int32_t layer = 0; layer < 6; ++layer) {
    auto weight = torch::full(
        {weight_rows(layer), 17},
        layer,
        torch::TensorOptions().dtype(torch::kBFloat16).device(device));
    weight = at_npu::native::npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ);
    auto scale = torch::full(
        {16},
        layer + 0.5,
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto quant_weight =
        torch::full({weight_rows(layer), 17},
                    layer + 1,
                    torch::TensorOptions().dtype(torch::kInt8).device(device));
    quant_weight =
        at_npu::native::npu_format_cast(quant_weight, ACL_FORMAT_FRACTAL_NZ);
    auto encoded_scale =
        torch::full({16},
                    layer + 101,
                    torch::TensorOptions().dtype(torch::kInt64).device(device));
    runtime.append_layer(layer, {weight, scale, quant_weight, encoded_scale});
  }
  runtime.seal_and_allocate_buffers();
  std::vector<std::vector<torch::Tensor>> fixed_weights(6);
  for (int32_t layer = 1; layer < 6; ++layer) {
    fixed_weights[layer] = runtime.layer_weights(layer);
  }
  // Submit without a device-wide synchronization. Fixed groups must keep
  // each layer's address stable and still wait for the slot's last consumer.
  std::vector<std::vector<torch::Tensor>> outputs;
  outputs.reserve(10);
  std::vector<void*> addresses;
  addresses.reserve(5);
  for (int32_t iteration = 0; iteration < 2; ++iteration) {
    auto frame = runtime.begin();
    for (int32_t layer = 0; layer < 6; ++layer) {
      frame->wait_layer(layer);
      const auto& weights = fixed_weights[layer];
      if (layer > 0) {
        if (iteration == 0) {
          addresses.push_back(weights[0].data_ptr());
        } else {
          EXPECT_EQ(weights[0].data_ptr(), addresses[layer - 1]);
        }
        outputs.emplace_back(std::vector<torch::Tensor>{weights[0].clone(),
                                                        weights[1].clone(),
                                                        weights[2].clone(),
                                                        weights[3].clone()});
      }
      frame->record_layer(layer);
    }
    frame->finish(true);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const int32_t layer = static_cast<int32_t>(i % 5) + 1;
    const auto expected = torch::full(
        {weight_rows(layer), 17}, layer, torch::dtype(torch::kBFloat16));
    EXPECT_TRUE(torch::equal(outputs[i][0].cpu(), expected));
    EXPECT_EQ(outputs[i][1].scalar_type(), torch::kFloat32);
    EXPECT_DOUBLE_EQ(outputs[i][1].cpu()[0].item<double>(), layer + 0.5);
    EXPECT_EQ(outputs[i][2].scalar_type(), torch::kInt8);
    EXPECT_TRUE(torch::equal(
        outputs[i][2].cpu(),
        torch::full(
            {weight_rows(layer), 17}, layer + 1, torch::dtype(torch::kInt8))));
    EXPECT_EQ(outputs[i][3].scalar_type(), torch::kInt64);
    EXPECT_EQ(outputs[i][3].cpu()[0].item<int64_t>(), layer + 101);
  }
  auto interrupted = runtime.begin();
  torch::Tensor partial_output;
  EXPECT_THROW(
      [&] {
        auto retire = folly::makeGuard([&] { interrupted->finish(false); });
        interrupted->wait_layer(0);
        interrupted->record_layer(0);
        interrupted->wait_layer(1);
        partial_output = fixed_weights[1][0].clone();
        throw std::runtime_error("model execution failed");
      }(),
      std::runtime_error);
  auto resumed = runtime.begin();
  for (int32_t layer = 0; layer < 6; ++layer) {
    resumed->wait_layer(layer);
    resumed->record_layer(layer);
  }
  resumed->finish(true);
  EXPECT_TRUE(
      torch::equal(partial_output.cpu(),
                   torch::ones({32, 17}, torch::dtype(torch::kBFloat16))));
  // Shutdown must also release a loader waiting for an unpublished boundary.
  auto closing = runtime.begin();
  closing->wait_layer(1);
  auto closing_output = fixed_weights[1][0].clone();
  runtime.close();
  EXPECT_TRUE(
      torch::equal(closing_output.cpu(),
                   torch::ones({32, 17}, torch::dtype(torch::kBFloat16))));
  EXPECT_THROW(runtime.begin(), std::invalid_argument);
}
TEST(WeightStreamRuntimeTest,
     ZeroResidentPrefixLoadsTheFirstLayerAndReusesSlots) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/3,
                              /*resident_layers=*/0,
                              /*buffer_layers=*/1);
  for (int32_t layer = 0; layer < 3; ++layer) {
    runtime.append_layer(
        layer,
        {torch::full(
            {16}, layer + 1, torch::dtype(torch::kBFloat16).device(device))});
  }
  runtime.seal_and_allocate_buffers();
  std::vector<torch::Tensor> weights;
  weights.reserve(3);
  for (int32_t layer = 0; layer < 3; ++layer) {
    weights.emplace_back(runtime.layer_weights(layer).front());
  }
  std::vector<torch::Tensor> outputs;
  outputs.reserve(6);
  for (int32_t iteration = 0; iteration < 2; ++iteration) {
    auto forward = runtime.begin();
    for (int32_t layer = 0; layer < 3; ++layer) {
      forward->wait_layer(layer);
      outputs.emplace_back(weights[layer].clone());
      forward->record_layer(layer);
    }
    forward->finish(true);
  }
  for (size_t index = 0; index < outputs.size(); ++index) {
    EXPECT_TRUE(torch::equal(outputs[index].cpu(),
                             torch::full({16},
                                         static_cast<int32_t>(index % 3) + 1,
                                         torch::dtype(torch::kBFloat16))));
  }
  runtime.close();
}
TEST(WeightStreamRuntimeTest, LoadsOnlyTheCurrentForwardAndRecoversAfterAbort) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/4,
                              /*resident_layers=*/0,
                              /*buffer_layers=*/1);
  for (int32_t layer = 0; layer < 4; ++layer) {
    runtime.append_layer(
        layer,
        {torch::full(
            {16}, layer + 1, torch::dtype(torch::kBFloat16).device(device))});
  }
  runtime.seal_and_allocate_buffers();
  std::vector<torch::Tensor> weights;
  weights.reserve(4);
  for (int32_t layer = 0; layer < 4; ++layer) {
    weights.emplace_back(runtime.layer_weights(layer).front());
  }
  auto first = runtime.begin();
  for (int32_t layer = 0; layer < 4; ++layer) {
    first->wait_layer(layer);
    first->record_layer(layer);
  }
  first->finish(true);
  // Until the next begin(), both slots still contain this forward's final
  // groups; finishing a forward must not enqueue next-forward H2D.
  ASSERT_EQ(aclrtSynchronizeDevice(), ACL_SUCCESS);
  EXPECT_TRUE(torch::equal(
      weights[0].cpu(), torch::full({16}, 3, torch::dtype(torch::kBFloat16))));
  EXPECT_TRUE(torch::equal(
      weights[1].cpu(), torch::full({16}, 4, torch::dtype(torch::kBFloat16))));

  auto interrupted = runtime.begin();
  interrupted->wait_layer(0);
  auto partial = weights[0].clone();
  interrupted->record_layer(0);
  interrupted->wait_layer(1);
  // Slot A may already have been reused for group 2. Interrupt before the
  // remaining consumers are recorded and check that the next begin() reloads
  // the right weights without racing outstanding work from this forward.
  interrupted->cancel_pending_copies();
  EXPECT_THROW(interrupted->wait_layer(1), std::logic_error);
  interrupted->finish(false);
  auto resumed = runtime.begin();
  std::vector<torch::Tensor> outputs;
  outputs.reserve(4);
  for (int32_t layer = 0; layer < 4; ++layer) {
    resumed->wait_layer(layer);
    outputs.emplace_back(weights[layer].clone());
    resumed->record_layer(layer);
  }
  resumed->finish(true);
  EXPECT_TRUE(torch::equal(partial.cpu(),
                           torch::ones({16}, torch::dtype(torch::kBFloat16))));
  for (size_t index = 0; index < outputs.size(); ++index) {
    EXPECT_TRUE(torch::equal(outputs[index].cpu(),
                             torch::full({16},
                                         static_cast<int32_t>(index) + 1,
                                         torch::dtype(torch::kBFloat16))));
  }
  runtime.close();
}
TEST(WeightStreamRuntimeTest, CanClosePartiallyPackedInitialization) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/6,
                              /*resident_layers=*/1,
                              /*buffer_layers=*/2);
  // One pinned group and one unfinished group must both be released, even
  // though initialization never reaches HBM-buffer allocation.
  auto weight =
      torch::ones({16, 17}, torch::dtype(torch::kBFloat16).device(device));
  for (int32_t layer = 0; layer < 4; ++layer) {
    runtime.append_layer(layer, {weight});
  }
  EXPECT_THROW(runtime.seal_and_allocate_buffers(), std::invalid_argument);
  runtime.close();
  runtime.close();
  EXPECT_THROW(runtime.append_layer(4, {weight}), std::invalid_argument);
  EXPECT_THROW(runtime.begin(), std::invalid_argument);
}
}  // namespace
}  // namespace xllm
