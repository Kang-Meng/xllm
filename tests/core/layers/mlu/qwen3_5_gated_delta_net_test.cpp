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

#include "layers/mlu/qwen3_5/qwen3_5_gated_delta_net.h"

#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <string>
#include <unordered_map>
#include <vector>

#include "common/constants.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/platform.h"
#include "util/net.h"

namespace xllm {
namespace layer {
namespace {

// Qwen3.5 GatedDeltaNet layer dimensions chosen so every downstream MLU
// kernel lands on a pre-compiled algo variant:
//   * conv channels = head_k_dim * num_k_heads * 2 + head_k_dim * num_v_heads
//     = 128 * 4 * 2 + 128 * 8 = 2048  (in causal_conv1d algo table)
//   * num_k_heads = 4 (in chunk algo table), num_v_heads = 8 (gating + chunk)
//   * K = V = 128 (qwen3.5), so the recurrent state K/V layout is unambiguous.
constexpr int64_t kHiddenSize = 512;
constexpr int64_t kNumKHeads = 4;
constexpr int64_t kNumVHeads = 8;
constexpr int64_t kHeadKDim = 128;
constexpr int64_t kHeadVDim = 128;
constexpr int64_t kConvKernel = 4;
constexpr int64_t kKSize = kNumKHeads * kHeadKDim;  // 512
constexpr int64_t kVSize = kNumVHeads * kHeadVDim;  // 1024
constexpr int64_t kChannels = kKSize * 2 + kVSize;  // 2048
constexpr int64_t kConvStateLen = kConvKernel - 1;  // 3
constexpr int64_t kNumStateSlots = 8;

TEST(Qwen3_5GatedDeltaNetSplitTest, SplitMixedQkvPreservesOffsets) {
  const int64_t num_tokens = 2;
  const int64_t num_k_heads = 2;
  const int64_t num_v_heads = 1;
  const int64_t head_k_dim = 3;
  const int64_t head_v_dim = 4;
  const int64_t q_size = num_k_heads * head_k_dim;
  const int64_t k_size = num_k_heads * head_k_dim;
  const int64_t v_size = num_v_heads * head_v_dim;
  const int64_t channels = q_size + k_size + v_size;
  torch::Tensor mixed_qkv =
      torch::arange(num_tokens * channels, torch::kFloat32)
          .view({num_tokens, channels});

  auto [q, k, v] = split_mixed_qkv(
      mixed_qkv, num_k_heads, num_v_heads, head_k_dim, head_v_dim);

  torch::Tensor expected_q =
      mixed_qkv.slice(/*dim=*/1, /*start=*/0, /*end=*/q_size)
          .contiguous()
          .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor expected_k =
      mixed_qkv.slice(/*dim=*/1, /*start=*/q_size, /*end=*/q_size + k_size)
          .contiguous()
          .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor expected_v =
      mixed_qkv
          .slice(/*dim=*/1,
                 /*start=*/q_size + k_size,
                 /*end=*/q_size + k_size + v_size)
          .contiguous()
          .view({1, num_tokens, num_v_heads, head_v_dim});

  EXPECT_TRUE(torch::equal(q, expected_q));
  EXPECT_TRUE(torch::equal(k, expected_k));
  EXPECT_TRUE(torch::equal(v, expected_v));
  EXPECT_TRUE(q.is_contiguous());
  EXPECT_TRUE(k.is_contiguous());
  EXPECT_TRUE(v.is_contiguous());
}

TEST(Qwen3_5GatedDeltaNetSplitTest, BuildRebasedSsmStateIndicesCreatesGroups) {
  torch::Tensor linear_state_indices =
      torch::tensor({2, 0, -1, 5}, torch::dtype(torch::kInt32));

  torch::Tensor indices =
      build_rebased_ssm_state_indices(linear_state_indices,
                                      /*checkpoint_stride=*/3,
                                      /*q_max_seq_len=*/3);

  torch::Tensor expected =
      torch::tensor({{6, 7, 8}, {0, 0, 0}, {0, 0, 0}, {15, 16, 17}},
                    torch::dtype(torch::kInt32));
  EXPECT_TRUE(torch::equal(indices, expected));
  EXPECT_TRUE(indices.is_contiguous());
}

class Qwen3_5GatedDeltaNetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() == 0) {
      GTEST_SKIP() << "MLU device is required";
    }
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    torch::Device device(Platform::type_torch(), 0);
    Device xllm_device(device);
    xllm_device.set_seed(42);
    device_ = device;

    model_args_.model_type() = "qwen3_5";
    model_args_.hidden_size() = kHiddenSize;
    model_args_.rms_norm_eps() = 1e-6f;
    model_args_.linear_num_key_heads() = kNumKHeads;
    model_args_.linear_num_value_heads() = static_cast<int32_t>(kNumVHeads);
    model_args_.linear_key_head_dim() = static_cast<int32_t>(kHeadKDim);
    model_args_.linear_value_head_dim() = static_cast<int32_t>(kHeadVDim);
    model_args_.linear_conv_kernel_dim() = static_cast<int32_t>(kConvKernel);

    options_ = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

    int32_t listen_port = net::get_local_free_port();
    process_group_ = create_process_group(
        0, 1, 1, listen_port, false, "localhost", "tp_group", device);
    parallel_args_.tp_group_ = process_group_.get();

    // conv_cache: [slots, state_len, channels]; ssm_cache: [slots, V, K, V_dim]
    // (fp32, per qwen3.5 mamba_ssm_dtype default "float32").
    auto conv_cache =
        torch::zeros({kNumStateSlots, kConvStateLen, kChannels}, options_);
    auto ssm_cache = torch::zeros(
        {kNumStateSlots, kNumVHeads, kHeadKDim, kHeadVDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    kv_cache_ = KVCache(LinearAttentionKVCacheTensors{conv_cache, ssm_cache});

    InitTestWeights();
  }

  void InitTestWeights() {
    const std::string seed_prefix = "qwen3_5_gdn_test.";
    auto seeded = [&](const std::string& name, torch::IntArrayRef shape) {
      return test::seeded_tensor(seed_prefix + name,
                                 shape,
                                 torch::typeMetaToScalarType(options_.dtype()),
                                 options_.device());
    };
    // Normalize weights by sqrt(fan_in) for stable activations.
    auto normed = [&](const std::string& name, torch::IntArrayRef shape) {
      auto w = seeded(name, shape);
      return w / torch::sqrt(torch::tensor(w.size(1), options_));
    };

    // conv1d.weight is stored as [out, 1, in] and squeezed to [out, in].
    weight_dict_["linear_attn.conv1d.weight"] =
        seeded("conv1d.weight", {kChannels, 1, kConvKernel});
    weight_dict_["linear_attn.in_proj_qkv.weight"] =
        normed("in_proj_qkv.weight", {kKSize * 2 + kVSize, kHiddenSize});
    weight_dict_["linear_attn.in_proj_z.weight"] =
        normed("in_proj_z.weight", {kVSize, kHiddenSize});
    weight_dict_["linear_attn.in_proj_b.weight"] =
        normed("in_proj_b.weight", {kNumVHeads, kHiddenSize});
    weight_dict_["linear_attn.in_proj_a.weight"] =
        normed("in_proj_a.weight", {kNumVHeads, kHiddenSize});
    weight_dict_["linear_attn.out_proj.weight"] =
        normed("out_proj.weight", {kHiddenSize, kVSize});
    weight_dict_["linear_attn.norm.weight"] =
        torch::ones({kHeadVDim}, options_);
    weight_dict_["linear_attn.dt_bias"] = torch::ones({kNumVHeads}, options_);
    weight_dict_["linear_attn.A_log"] = seeded("A_log", {kNumVHeads});
  }

  // Build (batch, token_block_offset, tot) for the GDN conv kernel.
  struct ConvBatchMeta {
    torch::Tensor batch;
    torch::Tensor token_block_offset;
    int32_t tot = 0;
  };

  ConvBatchMeta MakeConvBatchMeta(const torch::Tensor& q_cu_seq_lens) {
    constexpr int32_t block_size = 64;
    constexpr int32_t pad_slot_id = -1;
    constexpr int64_t default_max_num_programs = 1024;

    auto seqlens = q_cu_seq_lens.diff();
    auto nums = (seqlens + block_size - 1) / block_size;
    nums = nums.to(torch::kLong);
    int32_t tot = nums.sum().item<int32_t>();
    torch::Tensor range_batch = torch::arange(nums.size(0), nums.options());
    torch::Tensor mlist_tensor = torch::repeat_interleave(range_batch, nums);
    int64_t mlist_len = mlist_tensor.size(0);
    int64_t max_num_programs =
        std::max(default_max_num_programs, mlist_len) * 2;

    auto opts = torch::dtype(torch::kInt32).device(device_);
    torch::Tensor batch_ptr =
        torch::full({max_num_programs}, pad_slot_id, opts);
    torch::Tensor token_block_offset_ptr =
        torch::full({max_num_programs}, pad_slot_id, opts);
    std::vector<torch::Tensor> vec;
    vec.reserve(nums.size(0));
    for (int64_t i = 0; i < nums.size(0); ++i) {
      vec.emplace_back(torch::arange(nums[i].item<int64_t>(), nums.options()));
    }
    torch::Tensor offsetlist = torch::cat(vec, -1).to(torch::kInt32);
    batch_ptr.narrow(0, 0, mlist_len).copy_(mlist_tensor);
    token_block_offset_ptr.narrow(0, 0, mlist_len).copy_(offsetlist);
    return {batch_ptr, token_block_offset_ptr, tot};
  }

  torch::Tensor MakeChunkIndices(const torch::Tensor& cu_seqlens,
                                 int64_t chunk_size) {
    auto lengths = cu_seqlens.narrow(0, 1, cu_seqlens.size(0) - 1) -
                   cu_seqlens.narrow(0, 0, cu_seqlens.size(0) - 1);
    torch::Tensor num_chunks = (lengths + chunk_size - 1) / chunk_size;
    num_chunks = num_chunks.to(torch::kLong);
    torch::Tensor cumsum = torch::cumsum(num_chunks, 0);
    int64_t total = cumsum[-1].item<int64_t>();
    torch::Tensor arange_total = torch::arange(total, cu_seqlens.options());
    torch::Tensor zeros = torch::zeros({1}, cumsum.options());
    torch::Tensor prefix =
        torch::cat({zeros, cumsum.slice(/*dim=*/0, /*start=*/0, /*end=*/-1)});
    torch::Tensor repeats_prefix = torch::repeat_interleave(prefix, num_chunks);
    torch::Tensor indices = arange_total - repeats_prefix;
    torch::Tensor mask = indices == 0;
    torch::Tensor col0 = mask.cumsum(0) - 1;
    return torch::stack({col0, indices}, /*dim=*/1)
        .to(cu_seqlens)
        .to(torch::kInt32);
  }

  AttentionMetadata MakePrefillMetadata(int64_t batch_size, int64_t seq_len) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens =
        torch::arange(0, (batch_size + 1) * seq_len, seq_len, opts_int);
    metadata.chunk_indices = MakeChunkIndices(metadata.q_cu_seq_lens, 64);
    auto conv_meta = MakeConvBatchMeta(metadata.q_cu_seq_lens);
    metadata.batch = conv_meta.batch;
    metadata.token_block_offset = conv_meta.token_block_offset;
    metadata.tot = conv_meta.tot;
    metadata.has_initial_states = torch::zeros(
        {batch_size},
        torch::TensorOptions().dtype(torch::kBool).device(device_));
    metadata.max_query_len = seq_len;
    metadata.max_seq_len = seq_len;
    metadata.total_kv_len = batch_size * seq_len;
    metadata.compute_dtype = "half";
    metadata.is_prefill = true;
    metadata.is_chunked_prefill = false;
    metadata.is_dummy = false;
    return metadata;
  }

  AttentionMetadata MakeDecodeMetadata(int64_t batch_size) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens = torch::arange(0, batch_size + 1, 1, opts_int);
    metadata.max_query_len = 1;
    metadata.max_seq_len = 1;
    metadata.total_kv_len = batch_size;
    metadata.compute_dtype = "half";
    metadata.is_prefill = false;
    metadata.is_chunked_prefill = false;
    metadata.is_dummy = false;
    return metadata;
  }

  AttentionMetadata MakeSpecVerifyMetadata(int64_t batch_size,
                                           int64_t q_max_seq_len) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    AttentionMetadata metadata;
    metadata.q_cu_seq_lens = torch::arange(
        0, (batch_size + 1) * q_max_seq_len, q_max_seq_len, opts_int);
    metadata.q_seq_lens = torch::full({batch_size}, q_max_seq_len, opts_int);
    metadata.q_seq_lens_vec.assign(static_cast<size_t>(batch_size),
                                   static_cast<int32_t>(q_max_seq_len));
    metadata.max_query_len = q_max_seq_len;
    metadata.max_seq_len = q_max_seq_len;
    metadata.total_kv_len = batch_size * q_max_seq_len;
    metadata.compute_dtype = "half";
    metadata.is_prefill = false;
    metadata.is_chunked_prefill = true;
    metadata.is_dummy = false;
    return metadata;
  }

  KVCache MakeSpecVerifyKvCache(int64_t q_max_seq_len) {
    const int64_t conv_rows = 4;
    const int64_t conv_state_len = (q_max_seq_len - 1) + (kConvKernel - 1);
    torch::Tensor conv_cache =
        torch::zeros({conv_rows, conv_state_len, kChannels}, options_);
    torch::Tensor ssm_cache = torch::zeros(
        {conv_rows * q_max_seq_len, kNumVHeads, kHeadKDim, kHeadVDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(device_));
    return KVCache(LinearAttentionKVCacheTensors{conv_cache, ssm_cache});
  }

  ModelInputParams MakeSpecVerifyInputParams(
      const std::vector<int64_t>& accepted_lengths) {
    auto opts_int = torch::dtype(torch::kInt32).device(device_);
    ModelInputParams input_params;
    input_params.is_spec_verify = true;
    input_params.num_accepted_tokens =
        torch::tensor(accepted_lengths, opts_int);
    input_params.num_accepted_tokens_host = accepted_lengths;
    input_params.embedding.linear_state_ids.reserve(accepted_lengths.size());
    for (size_t i = 0; i < accepted_lengths.size(); ++i) {
      input_params.embedding.linear_state_ids.emplace_back(
          static_cast<int32_t>(i) + 1);
    }
    return input_params;
  }

  void ExpectSpecVerifySsmCheckpointsWritten(
      const KVCache& kv_cache,
      const ModelInputParams& input_params,
      int64_t q_max_seq_len) {
    std::vector<int64_t> checkpoint_rows;
    checkpoint_rows.reserve(input_params.embedding.linear_state_ids.size() *
                            static_cast<size_t>(q_max_seq_len));
    for (const int32_t state_id : input_params.embedding.linear_state_ids) {
      ASSERT_GT(state_id, kPaddingLinearStateId)
          << "Spec Verify tests must use real linear state rows";
      for (int64_t offset = 0; offset < q_max_seq_len; ++offset) {
        checkpoint_rows.emplace_back(
            static_cast<int64_t>(state_id) * q_max_seq_len + offset);
      }
    }

    torch::Tensor row_indices = torch::tensor(
        checkpoint_rows,
        torch::TensorOptions().dtype(torch::kLong).device(device_));
    torch::Tensor selected_rows = kv_cache.get_ssm_cache().index({row_indices});
    torch::Tensor row_sums =
        selected_rows.to(torch::kFloat32)
            .abs()
            .view({static_cast<int64_t>(checkpoint_rows.size()), -1})
            .sum(/*dim=*/1)
            .cpu();
    for (int64_t i = 0; i < row_sums.size(0); ++i) {
      EXPECT_GT(row_sums.index({i}).item<float>(), 0.0f)
          << "Spec Verify must rewrite every rebased SSM checkpoint row";
    }
  }

  Qwen3_5GatedDeltaNet MakeLayer() {
    auto layer = Qwen3_5GatedDeltaNet(
        model_args_, QuantArgs(), parallel_args_, options_);
    layer->to(device_);
    const std::string prefix = "linear_attn.";
    StateDict state_dict(weight_dict_, prefix);
    layer->load_state_dict(state_dict.get_dict_with_prefix(prefix));
    layer->verify_loaded_weights(prefix);
    return layer;
  }

  torch::Tensor MakeHidden(int64_t num_tokens) {
    auto raw =
        test::seeded_tensor("qwen3_5_gdn_test.hidden",
                            {num_tokens, kHiddenSize},
                            torch::typeMetaToScalarType(options_.dtype()),
                            options_.device());
    return (raw - 0.5f) * (std::sqrt(12.0f) * 0.02f);
  }

  ModelArgs model_args_;
  ParallelArgs parallel_args_{0, 1, nullptr};
  torch::TensorOptions options_;
  torch::Device device_ = torch::kCPU;
  std::unordered_map<std::string, torch::Tensor> weight_dict_;
  std::unique_ptr<ProcessGroup> process_group_ = nullptr;
  KVCache kv_cache_;
};

TEST_F(Qwen3_5GatedDeltaNetTest, RejectsInvalidHeadRatioAtConstruction) {
  model_args_.linear_num_value_heads() = 5;
  EXPECT_DEATH(
      Qwen3_5GatedDeltaNet(model_args_, QuantArgs(), parallel_args_, options_),
      "Unsupported BangC GDN head config");
}

// Prefill path exercises causal_conv1d_fn + bangc::gdn_prefill.
// MLU parallel reductions in these kernels can be mildly
// non-deterministic, so we validate shape, finiteness, and determinism rather
// than exact golden values.
TEST_F(Qwen3_5GatedDeltaNetTest, PrefillForward) {
  auto layer = MakeLayer();
  const int64_t batch_size = 1;
  const int64_t seq_len = 128;  // multiple of chunk_size (64)
  const int64_t num_tokens = batch_size * seq_len;

  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakePrefillMetadata(batch_size, seq_len);

  ModelInputParams input_params;
  input_params.embedding.linear_state_ids = {1};

  KVCache sequential(LinearAttentionKVCacheTensors{
      kv_cache_.get_conv_cache().clone(), kv_cache_.get_ssm_cache().clone()});
  auto output = layer->forward(hidden, metadata, kv_cache_, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  auto out_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "Prefill output must be finite";
  std::vector<torch::Tensor> rows;
  rows.reserve(num_tokens);
  for (int64_t row = 0; row < num_tokens; ++row) {
    auto step = MakeDecodeMetadata(1);
    rows.emplace_back(layer->forward(
        hidden.narrow(0, row, 1), step, sequential, input_params));
  }
  const auto expected = torch::cat(rows).to(torch::kFloat32);
  EXPECT_TRUE(
      torch::allclose(output.to(torch::kFloat32), expected, 0.02, 0.002));
  const double norm = torch::norm(expected, 2.0).item<double>();
  ASSERT_GT(norm, 0.0);
  EXPECT_LE(
      torch::norm(output.to(torch::kFloat32) - expected, 2.0).item<double>() /
          norm,
      0.02);
}

TEST_F(Qwen3_5GatedDeltaNetTest, PrefillStoresSsmStateAtCheckpointGroupBase) {
  constexpr int64_t kCheckpointStride = 4;
  constexpr int64_t kStateId = 2;
  constexpr int64_t kSequenceLength = 128;
  const int64_t state_base = kStateId * kCheckpointStride;

  auto layer = MakeLayer();
  auto hidden = MakeHidden(kSequenceLength);
  auto metadata = MakePrefillMetadata(/*batch_size=*/1, kSequenceLength);
  auto spec_kv_cache = MakeSpecVerifyKvCache(kCheckpointStride);
  ModelInputParams input_params;
  input_params.embedding.linear_state_ids = {kStateId};

  layer->forward(hidden, metadata, spec_kv_cache, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  torch::Tensor logical_row =
      spec_kv_cache.get_ssm_cache().select(/*dim=*/0, /*index=*/kStateId);
  torch::Tensor base_row =
      spec_kv_cache.get_ssm_cache().select(/*dim=*/0, /*index=*/state_base);
  EXPECT_EQ(logical_row.abs().sum().item<float>(), 0.0f);
  EXPECT_GT(base_row.abs().sum().item<float>(), 0.0f);
}

// Decode path exercises causal_conv1d_update_decode + bangc::gdn_decode.
TEST_F(Qwen3_5GatedDeltaNetTest, DecodeForward) {
  auto layer = MakeLayer();
  const int64_t batch_size = 2;
  const int64_t num_tokens = batch_size;

  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakeDecodeMetadata(batch_size);

  ModelInputParams input_params;
  input_params.embedding.linear_state_ids = {1, 2};

  auto output = layer->forward(hidden, metadata, kv_cache_, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  auto out_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(out_cpu).all().item<bool>())
      << "Decode output must be finite";
}

TEST_F(Qwen3_5GatedDeltaNetTest, DecodeSlotsRespectLayerCapacity) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/1);
  auto metadata = MakeDecodeMetadata(/*batch_size=*/1);
  ModelInputParams params;
  constexpr int32_t kSlot = 5;
  params.embedding.linear_state_ids = {kSlot};
  auto small_cache = MakeSpecVerifyKvCache(/*q_max_seq_len=*/1);
  layer->forward(hidden, metadata, small_cache, params);
  EXPECT_EQ(small_cache.get_ssm_cache().count_nonzero().item<int64_t>(), 0);
  layer->forward(hidden, metadata, kv_cache_, params);
  EXPECT_GT(kv_cache_.get_ssm_cache()[kSlot].count_nonzero().item<int64_t>(),
            0);
  EXPECT_EQ(kv_cache_.get_ssm_cache()[kPaddingLinearStateId]
                .count_nonzero()
                .item<int64_t>(),
            0);
}

TEST_F(Qwen3_5GatedDeltaNetTest, SpecVerifyPrefersInputParamsOverPrefillFlag) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/4);
  auto metadata = MakeSpecVerifyMetadata(/*batch_size=*/2, /*q_max_seq_len=*/2);
  metadata.is_prefill = true;
  auto input_params = MakeSpecVerifyInputParams({1, 2});
  auto spec_kv_cache = MakeSpecVerifyKvCache(/*q_max_seq_len=*/2);

  auto output = layer->forward(hidden, metadata, spec_kv_cache, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({4, kHiddenSize}));
  ExpectSpecVerifySsmCheckpointsWritten(
      spec_kv_cache, input_params, /*q_max_seq_len=*/2);
}

TEST_F(Qwen3_5GatedDeltaNetTest, SpecVerifyRejectsTokenExpandedDecode) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/2);
  auto metadata = MakeDecodeMetadata(/*batch_size=*/2);
  auto input_params = MakeSpecVerifyInputParams({1, 1});

  EXPECT_DEATH(layer->forward(hidden, metadata, kv_cache_, input_params),
               "Spec Verify requires chunked-prefill Dense Validate Span");
}

TEST_F(Qwen3_5GatedDeltaNetTest, UnsupportedVerifyWidthPreservesCaches) {
  constexpr int64_t kWidth = 5;
  auto layer = MakeLayer();
  auto hidden = MakeHidden(kWidth);
  auto metadata = MakeSpecVerifyMetadata(/*batch_size=*/1, kWidth);
  auto params = MakeSpecVerifyInputParams({1});
  auto cache = MakeSpecVerifyKvCache(kWidth);
  auto conv_before = cache.get_conv_cache().clone();
  auto ssm_before = cache.get_ssm_cache().clone();
  try {
    layer->forward(hidden, metadata, cache, params);
    FAIL() << "Expected width 5 to be rejected";
  } catch (const c10::Error& error) {
    EXPECT_NE(std::string(error.what()).find("width in [1, 4]"),
              std::string::npos)
        << error.what();
  }
  EXPECT_TRUE(torch::equal(cache.get_conv_cache(), conv_before));
  EXPECT_TRUE(torch::equal(cache.get_ssm_cache(), ssm_before));
}

class Qwen3_5GatedDeltaNetSpecVerifyTest
    : public Qwen3_5GatedDeltaNetTest,
      public ::testing::WithParamInterface<int64_t> {};

std::string spec_verify_width_name(
    const ::testing::TestParamInfo<int64_t>& info) {
  return "Width" + std::to_string(info.param);
}

TEST_P(Qwen3_5GatedDeltaNetSpecVerifyTest, ReturnsFullDenseValidateSpan) {
  constexpr int64_t kBatchSize = 2;
  const int64_t q_max_seq_len = GetParam();
  const int64_t num_tokens = kBatchSize * q_max_seq_len;

  auto layer = MakeLayer();
  auto hidden = MakeHidden(num_tokens);
  auto metadata = MakeSpecVerifyMetadata(kBatchSize, q_max_seq_len);
  auto input_params = MakeSpecVerifyInputParams({1, q_max_seq_len});
  auto spec_kv_cache = MakeSpecVerifyKvCache(q_max_seq_len);

  auto output = layer->forward(hidden, metadata, spec_kv_cache, input_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  ASSERT_EQ(output.sizes(), torch::IntArrayRef({num_tokens, kHiddenSize}));
  ASSERT_EQ(output.scalar_type(), options_.dtype());
  torch::Tensor output_cpu = output.flatten().to(torch::kFloat32).cpu();
  ASSERT_TRUE(torch::isfinite(output_cpu).all().item<bool>())
      << "Spec Verify width " << q_max_seq_len << " output must be finite";
  ExpectSpecVerifySsmCheckpointsWritten(
      spec_kv_cache, input_params, q_max_seq_len);
}

TEST_F(Qwen3_5GatedDeltaNetTest, VirtualVerifyRequestsLeaveStateUnchanged) {
  constexpr int64_t kWidth = 3;
  auto layer = MakeLayer();
  torch::Tensor hidden = MakeHidden(/*num_tokens=*/4 * kWidth);
  auto compact_meta = MakeSpecVerifyMetadata(/*batch_size=*/2, kWidth);
  auto padded_meta = MakeSpecVerifyMetadata(/*batch_size=*/4, kWidth);
  auto compact_params = MakeSpecVerifyInputParams({1, kWidth});
  auto padded_params = MakeSpecVerifyInputParams({1, kWidth, 1, 1});
  padded_params.embedding.linear_state_ids = {1, 2, 0, 0};
  auto compact_cache = MakeSpecVerifyKvCache(kWidth);
  auto padded_cache = MakeSpecVerifyKvCache(kWidth);
  padded_cache.get_conv_cache().select(0, 0).fill_(7);
  padded_cache.get_ssm_cache().narrow(0, 0, kWidth).fill_(7);

  torch::Tensor expected = layer->forward(hidden.narrow(0, 0, 2 * kWidth),
                                          compact_meta,
                                          compact_cache,
                                          compact_params);
  torch::Tensor actual =
      layer->forward(hidden, padded_meta, padded_cache, padded_params);
  Device xllm_device(device_);
  xllm_device.synchronize_default_stream();

  EXPECT_TRUE(torch::allclose(actual.narrow(0, 0, 2 * kWidth),
                              expected,
                              /*rtol=*/1e-3,
                              /*atol=*/1e-3));
  EXPECT_TRUE(torch::equal(
      padded_cache.get_conv_cache().select(0, 0),
      torch::full_like(padded_cache.get_conv_cache().select(0, 0), 7)));
  EXPECT_TRUE(torch::equal(
      padded_cache.get_ssm_cache().narrow(0, 0, kWidth),
      torch::full_like(padded_cache.get_ssm_cache().narrow(0, 0, kWidth), 7)));
  EXPECT_TRUE(torch::equal(padded_cache.get_conv_cache().narrow(0, 1, 2),
                           compact_cache.get_conv_cache().narrow(0, 1, 2)));
  EXPECT_TRUE(torch::equal(
      padded_cache.get_ssm_cache().narrow(0, kWidth, 2 * kWidth),
      compact_cache.get_ssm_cache().narrow(0, kWidth, 2 * kWidth)));
}

TEST_F(Qwen3_5GatedDeltaNetTest, RejectsLowPrecisionSsmCache) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/1);
  auto metadata = MakeDecodeMetadata(/*batch_size=*/1);
  ModelInputParams params;
  params.embedding.linear_state_ids = {1};
  for (torch::ScalarType dtype : {torch::kBFloat16, torch::kFloat16}) {
    KVCache cache(LinearAttentionKVCacheTensors{
        kv_cache_.get_conv_cache(), kv_cache_.get_ssm_cache().to(dtype)});
    EXPECT_DEATH(layer->forward(hidden, metadata, cache, params),
                 "requires float32 ssm_cache");
  }
}

TEST_F(Qwen3_5GatedDeltaNetTest, RejectsNoncontiguousSsmSlots) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/1);
  auto metadata = MakeDecodeMetadata(/*batch_size=*/1);
  ModelInputParams params;
  params.embedding.linear_state_ids = {1};
  auto storage =
      torch::zeros({2 * kNumStateSlots, kNumVHeads, kHeadVDim, kHeadKDim},
                   kv_cache_.get_ssm_cache().options());
  auto strided = storage.slice(/*dim=*/0,
                               /*start=*/0,
                               /*end=*/2 * kNumStateSlots,
                               /*step=*/2);
  KVCache cache(
      LinearAttentionKVCacheTensors{kv_cache_.get_conv_cache(), strided});
  EXPECT_DEATH(layer->forward(hidden, metadata, cache, params),
               "requires contiguous ssm_cache");
}

TEST_F(Qwen3_5GatedDeltaNetTest, PrefillPreservesNegativePaddingSlot) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/8);
  auto metadata = MakePrefillMetadata(/*batch_size=*/2, /*seq_len=*/4);
  ModelInputParams params;
  params.embedding.linear_state_ids = {-1, 1};
  auto conv_pad = kv_cache_.get_conv_cache()[kPaddingLinearStateId];
  auto ssm_pad = kv_cache_.get_ssm_cache()[kPaddingLinearStateId];
  conv_pad.fill_(3);
  ssm_pad.fill_(7);

  auto output = layer->forward(hidden, metadata, kv_cache_, params);
  EXPECT_TRUE(torch::isfinite(output).all().item<bool>());
  EXPECT_TRUE(conv_pad.eq(3).all().item<bool>());
  EXPECT_TRUE(ssm_pad.eq(7).all().item<bool>());
}

TEST_F(Qwen3_5GatedDeltaNetTest, PrefillAfterEmptyRequestUsesActiveSlot) {
  auto layer = MakeLayer();
  auto hidden = MakeHidden(/*num_tokens=*/4);
  AttentionMetadata metadata{};
  metadata.is_prefill = true;
  metadata.q_cu_seq_lens = torch::tensor(
      {0, 0, 4}, torch::TensorOptions().dtype(torch::kInt32).device(device_));
  auto conv_meta = MakeConvBatchMeta(metadata.q_cu_seq_lens);
  metadata.batch = conv_meta.batch;
  metadata.token_block_offset = conv_meta.token_block_offset;
  metadata.tot = conv_meta.tot;
  metadata.has_initial_states = torch::zeros({2}, options_.dtype(torch::kBool));
  metadata.max_query_len = 4;
  ModelInputParams params;
  params.embedding.linear_state_ids = {static_cast<int32_t>(kNumStateSlots), 2};

  auto output = layer->forward(hidden, metadata, kv_cache_, params);
  auto reference = MakeSpecVerifyKvCache(/*q_max_seq_len=*/1);
  auto active_meta = MakePrefillMetadata(/*batch_size=*/1, /*seq_len=*/4);
  params.embedding.linear_state_ids = {2};
  auto expected = layer->forward(hidden, active_meta, reference, params);
  EXPECT_TRUE(torch::allclose(output, expected, /*rtol=*/1e-3, /*atol=*/1e-3));
  auto state = kv_cache_.get_ssm_cache()[2];
  EXPECT_GT(state.count_nonzero().item<int64_t>(), 0);
  EXPECT_TRUE(torch::allclose(state,
                              reference.get_ssm_cache()[2],
                              /*rtol=*/1e-3,
                              /*atol=*/1e-3));
}

TEST_F(Qwen3_5GatedDeltaNetTest, SpecVerifyGraphReplayRespectsUpdatedPadding) {
  constexpr int64_t kWidth = 2;
  auto layer = MakeLayer();
  Device xllm_device(device_);
  auto graph_kv = MakeSpecVerifyKvCache(kWidth);
  auto conv_cache = graph_kv.get_conv_cache();
  auto ssm_cache = graph_kv.get_ssm_cache();
  ssm_cache.select(0, 0).fill_(7.0f);
  torch::Tensor ssm0_before = ssm_cache.select(0, 0).clone();
  auto hidden = MakeHidden(/*num_tokens=*/2 * kWidth);
  auto metadata = MakeSpecVerifyMetadata(/*batch_size=*/2, kWidth);
  auto input_params = MakeSpecVerifyInputParams({1, kWidth});
  input_params.embedding.linear_state_indices = torch::tensor(
      {1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(device_));

  // Warmup eager run before capture.
  layer->forward(hidden, metadata, graph_kv, input_params);
  xllm_device.synchronize_default_stream();

  // Reset caches (keeping sentinel on row 0) and capture MLU Graph on a side
  // stream so setup writes are strictly ordered with capture & replay.
  torch_mlu::MLUStream capture_stream = torch_mlu::getStreamFromPool();
  torch_mlu::MLUGraph graph;
  torch::Tensor graph_out;
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(capture_stream);
    conv_cache.zero_();
    ssm_cache.zero_();
    ssm_cache.select(0, 0).fill_(7.0f);
    graph.capture_begin();
    graph_out = layer->forward(hidden, metadata, graph_kv, input_params);
    graph.capture_end();
  }
  capture_stream.synchronize();

  // Replay with changed padding pattern: request 1 becomes padding (0)!
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(capture_stream);
    conv_cache.zero_();
    ssm_cache.zero_();
    ssm_cache.select(0, 0).fill_(7.0f);
    input_params.embedding.linear_state_indices.copy_(torch::tensor(
        {1, 0}, torch::TensorOptions().dtype(torch::kInt32).device(device_)));
    graph.replay();
  }
  capture_stream.synchronize();

  EXPECT_TRUE(torch::equal(ssm_cache.select(0, 0).cpu(), ssm0_before.cpu()));
  EXPECT_TRUE(
      torch::isfinite(graph_out.to(torch::kFloat32).cpu()).all().item<bool>());
  EXPECT_GT(ssm_cache.select(0, kWidth).abs().sum().item<float>(), 0.0f);
  // Request 2 (slot 2) must remain zero on replay because it was switched to
  // padding 0!
  EXPECT_EQ(ssm_cache.select(0, 2 * kWidth).abs().max().item<float>(), 0.0f);
}

INSTANTIATE_TEST_SUITE_P(DenseValidateWidths,
                         Qwen3_5GatedDeltaNetSpecVerifyTest,
                         ::testing::Values(int64_t{2}, int64_t{3}, int64_t{4}),
                         spec_verify_width_name);

}  // namespace
}  // namespace layer
}  // namespace xllm
