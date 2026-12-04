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

#include <absl/container/flat_hash_map.h>
#include <acl/acl.h>
#include <torch/torch.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "core/common/macros.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/causal_lm.h"
#include "core/framework/model/model_input_params.h"
#include "core/layers/npu/buffer/atb_workspace.h"
#include "core/runtime/acl_graph_persistent_param.h"
#include "executor_impl.h"
#include "executor_impl_factory.h"
#include "options.h"

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#endif

#include "acl_graph_bucket_policy.h"
#include "torch_npu/csrc/core/npu/NPUGraph.h"

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace xllm::npu {

struct AclGraphTaskUpdateContext;

// Mix the per-sequence LoRA routing vector into a graph cache key. Adapter
// branches and weight tensors are fixed during capture, so a base warmup
// graph (or another adapter's graph) must never be replayed for a LoRA
// request. Batches whose ids are all zero (no adapter) keep the original key
// unchanged, so non-LoRA graph caching and the static-MTP key lookup are not
// affected.
uint64_t adapter_aware_graph_key(uint64_t base_key,
                                 const std::vector<uint64_t>& adapter_ids);

struct StaticGraphTaskSignature {
  int64_t linear_state_id = 0;
  int64_t num_accepted_tokens = 0;
  int64_t query_start_loc_begin = 0;
  int64_t query_start_loc_end = 0;

  bool operator==(const StaticGraphTaskSignature&) const = default;
};

inline std::optional<StaticGraphTaskSignature> make_static_graph_task_signature(
    const ModelInputParams& params) {
  if (params.parallel.query_start_loc.size() != 2 ||
      params.embedding.linear_state_ids.size() != 1 ||
      params.num_accepted_tokens_host.size() != 1) {
    return std::nullopt;
  }
  return StaticGraphTaskSignature{
      .linear_state_id = params.embedding.linear_state_ids.front(),
      .num_accepted_tokens = params.num_accepted_tokens_host.front(),
      .query_start_loc_begin = params.parallel.query_start_loc.front(),
      .query_start_loc_end = params.parallel.query_start_loc.back(),
  };
}

inline StaticGraphTaskSignature make_static_graph_task_signature(
    const SpecVerifyGraphTaskSignal& signal) {
  return StaticGraphTaskSignature{
      .linear_state_id = signal.linear_state_id,
      .num_accepted_tokens = signal.num_accepted_tokens,
      .query_start_loc_begin = 0,
      .query_start_loc_end = signal.spec_width,
  };
}

// ACL graph executor using libtorch NPUGraph for memory management
// NPUGraph provides mempool to manage temporary tensors during forward pass
class AclGraph {
 public:
  AclGraph(GraphPersistentParam& persistent_param,
           c10::DeviceIndex device_index,
           const c10_npu::NPUStream& capture_stream,
           AtbGraphWorkspace& atb_workspace)
      : atb_workspace_(atb_workspace),
        persistent_param_(persistent_param),
        device_index_(device_index) {
    initialize_streams(device_index, capture_stream);
  }

  ~AclGraph();

  // Capture computation graph for given bucket num_tokens
  bool capture(CausalLM* model,
               const runtime::Options& options,
               const torch::Tensor& tokens,
               const torch::Tensor& positions,
               const ModelInputParams& params,
               std::vector<KVCache>& kv_cache,
               uint32_t bucket_num_tokens,
               c10_npu::MempoolId_t graph_pool);

  // Replay captured graph with new input data
  ModelOutput replay(CausalLM* model,
                     const torch::Tensor& tokens,
                     const torch::Tensor& positions,
                     std::vector<KVCache>& kv_cache,
                     const ModelInputParams& params);

  void prepare_replay_inputs(const torch::Tensor& tokens,
                             const torch::Tensor& positions,
                             std::vector<KVCache>& kv_cache,
                             const ModelInputParams& params,
                             bool return_graph_params = false);

  bool prepare_static_mtp_graph_tasks(const SpecVerifyGraphTaskSignal& signal,
                                      const c10_npu::NPUStream& signal_stream);

  torch::Tensor get_hidden_states(uint32_t actual_num_tokens = 0) const {
    return persistent_param_.hidden_states(actual_num_tokens);
  }

 private:
  // Print graph held tensors for debugging
  void print_graph_tensors() const;

  // Initialize capture stream if not already initialized
  void initialize_streams(c10::DeviceIndex device_index,
                          const c10_npu::NPUStream& capture_stream);
  void make_graph_wait_for_current_stream(aclrtStream current_stream);
  void make_current_stream_wait_for_graph(aclrtStream current_stream);
  void prepare_model_graph_metadata(CausalLM* model,
                                    const torch::Tensor& positions,
                                    ModelInputParams& params);
  void update_spec_verify_attention_tiling(const ModelInputParams& params);
  bool has_fused_infer_attention_graph_tasks() const;
  bool has_paged_attention_graph_tasks() const;

  bool update_graph_tasks(const ModelInputParams& params,
                          bool update_causal_conv1d_tasks);
  void signal_static_causal_conv1d_tasks(
      const c10_npu::NPUStream& signal_stream);
  bool static_graph_task_signature_matches(
      const ModelInputParams& params) const;
  void capture_static_graph_task_signature(const ModelInputParams& params);

  // The slot owns scratch and destroys its graphs before releasing it.
  AtbGraphWorkspace& atb_workspace_;

  // NPUGraph with mempool for managing temporary tensors during forward pass
  c10_npu::NPUGraph graph_;
  uint32_t num_tokens_;

  // Reference to persistent parameters (shared across multiple AclGraph
  // instances)
  GraphPersistentParam& persistent_param_;
  std::unique_ptr<ModelGraphMetadataState> model_graph_metadata_state_;

  // Fallback non-default stream for capture when callers are on default stream.
  std::optional<c10_npu::NPUStream> capture_stream_;
  aclrtStream graph_stream_ = nullptr;
  aclrtEvent replay_input_ready_event_ = nullptr;
  aclrtEvent replay_done_event_ = nullptr;
  c10::DeviceIndex device_index_;
  std::shared_ptr<AclGraphTaskUpdateContext> graph_task_context_;
  std::optional<c10_npu::NPUStream> update_stream_;
  // Own the source tokens and padded host metadata until this slot's replay
  // consumes the release/acquire publication. Token storage/size checks bind
  // the prepared input; batch_id is an additional consistency check, not an
  // independent generation counter. Device ordering still requires events.
  struct PreparedGraphInputs {
    ModelInputParams params;
    torch::Tensor tokens;
    uint64_t batch_id = 0;
  };
  std::optional<PreparedGraphInputs> prepared_graph_inputs_;
  std::atomic<bool> replay_inputs_prepared_{false};
  bool first_hybrid_replay_after_capture_ = false;
  std::optional<StaticGraphTaskSignature> static_graph_task_signature_;
  std::mutex graph_task_mutex_;
  std::optional<std::array<const void*, 12>>
      spec_verify_input_addresses_at_capture_;
  torch::Tensor graph_paged_attention_tiling_data_;
  std::optional<kernel::npu::PagedAttentionTilingLayout>
      spec_verify_paged_attention_tiling_layout_;
  int64_t spec_verify_block_size_ = 0;
  int64_t spec_verify_kv_split_core_count_ = 0;
};

// Executor implementation using ACL graph optimization
// Uses NPUGraph mempool to reduce memory allocation overhead during inference
class AclGraphExecutorImpl : public ExecutorImpl {
 public:
  AclGraphExecutorImpl(CausalLM* model,
                       const ModelArgs& args,
                       const torch::Device& device,
                       const runtime::Options& options);

  ~AclGraphExecutorImpl() override = default;

  // Execute model with graph optimization for decode phase
  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  const ModelInputParams& params) override;

  void prepare_graph_input(const torch::Tensor& tokens,
                           const torch::Tensor& positions,
                           std::vector<KVCache>& kv_caches,
                           const ModelInputParams& params) override;

  bool prepare_static_mtp_graph_tasks(const SpecVerifyGraphTaskSignal& signal,
                                      const Stream& signal_stream) override;

 private:
  // not own
  CausalLM* model_;

  ModelArgs args_;
  torch::Device device_;
  runtime::Options options_;

  // Resolved once per runner; the default path keeps this empty.
  std::vector<int32_t> graph_capture_sizes_;

  struct GraphSlot {
    std::unique_ptr<GraphPersistentParam> persistent_param;
    c10_npu::MempoolId_t graph_pool{0, 0};
    std::optional<c10_npu::NPUStream> graph_capture_stream;
    // Like graph_pool, scratch is shared only within a serial execution slot.
    // Declare it before graphs so their destructors synchronize before release.
    std::unique_ptr<AtbGraphWorkspace> atb_workspace;
    absl::flat_hash_map<uint64_t, std::shared_ptr<AclGraph>> graphs;
    // LRU shared by spec-verify and raw-shape-specialized DP-EP decode graphs.
    std::deque<uint64_t> specialized_graph_keys;
    bool is_prepared = false;
  };
  std::array<GraphSlot, 2> graph_slots_;
  absl::flat_hash_map<uint64_t, uint64_t> spec_verify_attention_plan_classes_;
  std::vector<PagedAttentionPlanDescriptor>
      spec_verify_attention_plan_descriptors_;
  std::mutex graph_slots_mutex_;
  int32_t graph_slot_count_ = 2;
  int32_t next_replay_slot_ = 0;
  int32_t last_started_replay_slot_ = -1;

  // Select from effective capture sizes, or use the existing default policy.
  uint32_t get_bucket_num_tokens(uint32_t num_tokens) const;

  uint64_t get_graph_key(uint32_t bucket_num_tokens,
                         const ModelInputParams& params,
                         uint64_t attention_plan_class = 0) const;
  std::optional<uint64_t> find_spec_verify_attention_plan_class(
      uint64_t lookup_key);
};
REGISTER_EXECUTOR("npu", AclGraphExecutorImpl);
}  // namespace xllm::npu
