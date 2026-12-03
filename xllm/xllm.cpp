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

#include <absl/strings/str_join.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "api_service/api_service.h"
#include "core/common/global_flags.h"
#include "core/common/instance_name.h"
#include "core/common/metrics.h"
#include "core/common/options.h"
#include "core/common/types.h"
#include "core/distributed_runtime/master.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/beam_search_config.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/help_formatter.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/constraint/xgrammar_support.h"
#include "core/framework/lora/lora_config.h"
#include "core/framework/lora/lora_runtime.h"
#include "core/framework/model/model_args.h"
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
#include "core/framework/kv_cache_transfer/mooncake_transfer_engine.h"
#endif
#include "core/platform/device_name_utils.h"
#if defined(USE_MLU)
#include "core/kernels/mlu/bangc/include/deepseek_v41_constants.h"
#endif
#if defined(USE_NPU)
#include "core/platform/npu/npu_python_runtime.h"
#endif
#include "core/util/net.h"
#include "core/util/python_runtime.h"
#include "core/util/utils.h"
#include "core/util/verbose_trace_logger.h"
#include "function_call/function_call_parser.h"
#include "models/model_registry.h"
#include "parser/reasoning_parser.h"
#include "server/xllm_server_registry.h"
using namespace xllm;

namespace {

void validate_jev_config(const ModelArgs& model_args) {
  const ModelConfig& model_config = ModelConfig::get_instance();
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  const SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const SpeculativeConfig& speculative_config =
      SpeculativeConfig::get_instance();
  const DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  const ParallelConfig& parallel_config = ParallelConfig::get_instance();

  if ((model_args.model_type() == "qwen3_5_text" ||
       model_args.model_type() == "qwen3_5_moe_text") &&
      model_args.jev_prompt_attention() == "bidirectional") {
    CHECK(!model_config.enable_qwen3_reranker())
        << "Bidirectional Jev prompt attention requires "
           "--enable_qwen3_reranker=false; current value="
        << model_config.enable_qwen3_reranker();
#if !defined(USE_CUDA) && !defined(USE_NPU)
    LOG(FATAL)
        << "Bidirectional Jev prompt attention requires a CUDA or NPU build.";
#endif
    bool supported_impl =
        ModelConfig::is_python_model_impl(model_config.model_impl());
#if defined(USE_NPU) && !defined(USE_CUDA)
    supported_impl = supported_impl || model_config.model_impl().empty() ||
                     model_config.model_impl() == "native";
#endif
    CHECK_EQ(model_config.backend(), "llm")
        << "Bidirectional Jev prompt attention requires --backend=llm.";
    CHECK(supported_impl) << "Bidirectional Jev prompt attention requires "
                             "--model_impl=python or python_v2 "
                             "(or native/default on NPU); current model_impl='"
                          << model_config.model_impl() << "'.";
    CHECK(!kv_cache_config.enable_prefix_cache())
        << "Bidirectional Jev prompt attention requires "
           "--enable_prefix_cache=false; current value="
        << kv_cache_config.enable_prefix_cache();
    CHECK(!kv_cache_config.enable_in_batch_prefix_cache())
        << "Bidirectional Jev prompt attention requires "
           "--enable_in_batch_prefix_cache=false; current value="
        << kv_cache_config.enable_in_batch_prefix_cache();
    CHECK(!scheduler_config.enable_chunked_prefill())
        << "Bidirectional Jev prompt attention requires "
           "--enable_chunked_prefill=false; current value="
        << scheduler_config.enable_chunked_prefill();
    CHECK_NE(scheduler_config.priority_strategy(), "multi_slo_and_prio")
        << "Bidirectional Jev prompt attention requires a --priority_strategy "
           "other than multi_slo_and_prio, which forces chunked prefill.";
    CHECK(!scheduler_config.enable_mix_batch())
        << "Bidirectional Jev prompt attention requires "
           "--enable_mix_batch=false; current value="
        << scheduler_config.enable_mix_batch();
    CHECK(!scheduler_config.enable_schedule_overlap())
        << "Bidirectional Jev prompt attention requires "
           "--enable_schedule_overlap=false; current value="
        << scheduler_config.enable_schedule_overlap();
    CHECK(speculative_config.draft_model().empty())
        << "Bidirectional Jev prompt attention does not support speculative "
           "decoding; clear --draft_model. Current draft_model='"
        << speculative_config.draft_model() << "'.";
    CHECK_EQ(speculative_config.num_speculative_tokens(), 0)
        << "Bidirectional Jev prompt attention requires "
           "--num_speculative_tokens=0.";
    CHECK(!disagg_pd_config.enable_disagg_pd())
        << "Bidirectional Jev prompt attention requires "
           "--enable_disagg_pd=false; current value="
        << disagg_pd_config.enable_disagg_pd();
    CHECK_EQ(disagg_pd_config.instance_role(), "DEFAULT")
        << "Bidirectional Jev prompt attention requires "
           "--instance_role=DEFAULT.";
    CHECK_EQ(parallel_config.cp_size(), 1)
        << "Bidirectional Jev prompt attention requires --cp_size=1.";
    CHECK_EQ(parallel_config.kv_split_size_effective(), 1)
        << "Bidirectional Jev prompt attention does not support KV-sharded "
           "attention; configure parallelism so kv_split_size_effective=1.";
  }
}

void initialize_configs() {
  BeamSearchConfig::get_instance().initialize();
  DisaggPDConfig::get_instance().initialize();
  DistributedConfig::get_instance().initialize();
  DiTConfig::get_instance().initialize();
  EPLBConfig::get_instance().initialize();
  ExecutionConfig::get_instance().initialize();
  KernelConfig::get_instance().initialize();
  KVCacheConfig::get_instance().initialize();
  KVCacheStoreConfig::get_instance().initialize();
  LoadConfig::get_instance().initialize();
  LoRAConfig::get_instance().load_from_flags();
  ModelConfig::get_instance().initialize();
  MultimodalConfig::get_instance().initialize();
  ParallelConfig::get_instance().initialize();
  ProfileConfig::get_instance().initialize();
  SchedulerConfig::get_instance().initialize();
  ServiceConfig::get_instance().initialize();
  SpeculativeConfig::get_instance().initialize();
}

Options create_options(const std::string& instance_name, bool is_local) {
  const ServiceConfig& service_config = ServiceConfig::get_instance();
  const ModelConfig& model_config = ModelConfig::get_instance();
  const MultimodalConfig& mm_config = MultimodalConfig::get_instance();
  const KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  const KVCacheStoreConfig& kv_cache_store_config =
      KVCacheStoreConfig::get_instance();
  const BeamSearchConfig& beam_search_config = BeamSearchConfig::get_instance();
  const SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  const ParallelConfig& parallel_config = ParallelConfig::get_instance();
  const EPLBConfig& eplb_config = EPLBConfig::get_instance();
  const DistributedConfig& distributed_config =
      DistributedConfig::get_instance();
  const DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  const SpeculativeConfig& speculative_config =
      SpeculativeConfig::get_instance();
  const ProfileConfig& profile_config = ProfileConfig::get_instance();
  const ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  const KernelConfig& kernel_config = KernelConfig::get_instance();
  const DiTConfig& dit_config = DiTConfig::get_instance();
  const LoadConfig& load_config = LoadConfig::get_instance();
  const LoRAConfig& lora_config = LoRAConfig::get_instance();

#if !defined(USE_NPU)
  CHECK(!speculative_config.enable_mtp_draft_body_tp1())
      << "enable_mtp_draft_body_tp1 is only supported on the NPU backend";
#endif

  Options options;
#if defined(USE_NPU)
  options.npu_kernel_backend(kernel_config.npu_kernel_backend());
  options.enable_flashcomm1(kernel_config.enable_flashcomm1())
      .flashcomm1_min_prefill_tokens(
          kernel_config.flashcomm1_min_prefill_tokens())
      .enable_mmrs_fusion(kernel_config.enable_mmrs_fusion())
      .mmrs_comm_mode(kernel_config.mmrs_comm_mode());
#endif
  options.model_path(model_config.model())
      .model_id(model_config.model_id())
      .task_type(model_config.task())
      .enable_return_mm_full_embeddings(
          mm_config.enable_return_mm_full_embeddings())
      .capture_hidden_state_layer(model_config.capture_hidden_state_layer())
      .enable_return_embedding_modality_tags(
          mm_config.enable_return_embedding_modality_tags())
      .draft_model_path(speculative_config.draft_model())
      .backend(model_config.backend())
      .enable_lora(lora_config.enable_lora)
      .max_loras(lora_config.max_loras)
      .max_cpu_loras(lora_config.max_cpu_loras)
      .max_lora_rank(lora_config.max_lora_rank)
      .lora_target_modules(lora_config.lora_target_modules)
      .lora_modules(lora_config.lora_modules)
      .allow_runtime_lora_updating(lora_config.allow_runtime_lora_updating)
      .max_loras_per_batch(lora_config.max_loras_per_batch)
      .lora_drain_wait_thresh(lora_config.lora_drain_wait_thresh)
      .model_impl(model_config.model_impl())
      .limit_image_per_prompt(mm_config.limit_image_per_prompt())
      .embedding_send_pool_size(mm_config.embedding_send_pool_size())
      .max_encoder_cache_size(mm_config.max_encoder_cache_size())
      .max_processor_cache_items(mm_config.max_processor_cache_items())
      .block_size(kv_cache_config.block_size())
      .max_cache_size(kv_cache_config.max_cache_size())
      .max_memory_utilization(kv_cache_config.max_memory_utilization())
      .enable_prefix_cache(kv_cache_config.enable_prefix_cache())
      .max_linear_state_cache_slots(
          kv_cache_config.max_linear_state_cache_slots())
      .max_tokens_per_batch(scheduler_config.max_tokens_per_batch())
      .max_seqs_per_batch(scheduler_config.max_seqs_per_batch())
      .max_tokens_per_chunk_for_prefill(
          scheduler_config.max_tokens_per_chunk_for_prefill())
      .num_speculative_tokens(speculative_config.num_speculative_tokens())
      .speculative_algorithm(speculative_config.speculative_algorithm())
      .enable_probabilistic_draft(
          speculative_config.enable_probabilistic_draft())
      .synthetic_acceptance_rates(speculative_config.acceptance_rate_per_pos())
      .speculative_suffix_cache_max_depth(
          speculative_config.speculative_suffix_cache_max_depth())
      .speculative_suffix_max_cached_requests(
          speculative_config.speculative_suffix_max_cached_requests())
      .enable_mtp_draft_body_tp1(speculative_config.enable_mtp_draft_body_tp1())
      .num_request_handling_threads(
          service_config.num_request_handling_threads())
      .communication_backend(parallel_config.communication_backend())
      .enable_eplb(eplb_config.enable_eplb())
      .redundant_experts_num(eplb_config.redundant_experts_num())
      .eplb_update_interval(eplb_config.eplb_update_interval())
      .eplb_min_peak_load_improvement(
          eplb_config.eplb_min_peak_load_improvement())
      .rank_tablefile(eplb_config.rank_tablefile())
      .expert_parallel_degree(eplb_config.expert_parallel_degree())
      .enable_chunked_prefill(scheduler_config.enable_chunked_prefill())
      .master_node_addr(distributed_config.master_node_addr())
      .instance_role(InstanceRole(disagg_pd_config.instance_role()))
      .transfer_listen_port(
          static_cast<uint16_t>(disagg_pd_config.transfer_listen_port()))
      .nnodes(distributed_config.nnodes())
      .node_rank(distributed_config.node_rank())
      .dp_size(parallel_config.dp_size())
      .cp_size(parallel_config.cp_size())
      .ep_size(parallel_config.ep_size())
      .tp_size(static_cast<int32_t>(parallel_config.tp_size()))
      .sp_size(static_cast<int32_t>(parallel_config.sp_size()))
      .cfg_size(static_cast<int32_t>(parallel_config.cfg_size()))
      .vae_size(static_cast<int32_t>(parallel_config.vae_size()))
      .text_encoder_tp_size(
          static_cast<int32_t>(parallel_config.text_encoder_tp_size()))
      .instance_name(instance_name)
      .enable_disagg_pd(disagg_pd_config.enable_disagg_pd())
      .enable_schedule_overlap(scheduler_config.enable_schedule_overlap())
      .kv_cache_transfer_mode(disagg_pd_config.kv_cache_transfer_mode())
      .etcd_addr(distributed_config.etcd_addr())
      .etcd_namespace(distributed_config.etcd_namespace())
      .enable_service_routing(distributed_config.enable_service_routing() ||
                              disagg_pd_config.enable_disagg_pd())
      .tool_call_parser(model_config.tool_call_parser())
      .reasoning_parser(model_config.reasoning_parser())
      .priority_strategy(scheduler_config.priority_strategy())
      .enable_online_preempt_offline(
          scheduler_config.enable_online_preempt_offline())
      .host_blocks_factor(kv_cache_store_config.host_blocks_factor())
      .enable_kvcache_store(kv_cache_store_config.enable_kvcache_store())
      .prefetch_timeout(kv_cache_store_config.prefetch_timeout())
      .prefetch_batch_size(kv_cache_store_config.prefetch_batch_size())
      .prefetch_valid_blocks_per_batch(
          kv_cache_store_config.prefetch_valid_blocks_per_batch())
      .layers_wise_copy_batchs(kv_cache_store_config.layers_wise_copy_batchs())
      .store_protocol(kv_cache_store_config.store_protocol())
      .store_rdma_devices(kv_cache_store_config.store_rdma_devices())
      .store_master_server_address(
          kv_cache_store_config.store_master_server_address())
      .store_metadata_server(kv_cache_store_config.store_metadata_server())
      .store_local_hostname(kv_cache_store_config.store_local_hostname())
      .enable_multi_stream_parallel(
          parallel_config.enable_multi_stream_parallel())
      .enable_profile_step_time(profile_config.enable_profile_step_time())
      .enable_profile_token_budget(profile_config.enable_profile_token_budget())
      .enable_latency_aware_schedule(
          profile_config.enable_latency_aware_schedule())
      .profile_max_prompt_length(profile_config.profile_max_prompt_length())
      .enable_profile_kv_blocks(profile_config.enable_profile_kv_blocks())
      .disable_ttft_profiling(profile_config.disable_ttft_profiling())
      .enable_forward_interruption(profile_config.enable_forward_interruption())
      .enable_graph(execution_config.enable_graph())
      .enable_graph_mode_decode_no_padding(
          execution_config.enable_graph_mode_decode_no_padding())
      .enable_prefill_piecewise_graph(
          execution_config.enable_prefill_piecewise_graph())
      .max_tokens_for_graph_mode(execution_config.max_tokens_for_graph_mode())
      .max_global_ttft_ms(profile_config.max_global_ttft_ms())
      .max_global_tpot_ms(profile_config.max_global_tpot_ms())
      .max_requests_per_batch(dit_config.max_requests_per_batch())
      .dit_vae_image_size(dit_config.dit_vae_image_size())
      .dit_cache_policy(dit_config.dit_cache_policy())
      .dit_enable_text_encoder(dit_config.dit_enable_text_encoder())
      .dit_h3_task_type(dit_config.dit_h3_task_type())
      .dit_laser_attention_enabled(dit_config.dit_laser_attention_enabled())
      .enable_manual_loader(load_config.enable_manual_loader())
      .enable_rolling_load(load_config.enable_rolling_load())
      .rolling_load_num_cached_layers(
          load_config.rolling_load_num_cached_layers())
      .rolling_load_num_rolling_slots(
          load_config.rolling_load_num_rolling_slots())
      .enable_shm(execution_config.enable_shm())
      .input_shm_size(execution_config.input_shm_size())
      .output_shm_size(execution_config.output_shm_size())
      .beam_width(beam_search_config.beam_width())
      .kv_cache_dtype(kv_cache_config.kv_cache_dtype())
      .is_local(is_local);

  return options;
}

}  // namespace

#if defined(USE_NPU)
namespace {

// Select the device this process's worker runs on. Multi-process serving gives
// every process all visible cards and identifies its own through node_rank, so
// resolving from node_rank keeps each process on a single card. Mirrors
// master.cpp.
int32_t resolve_python_runtime_device_index() {
  const auto& distributed_config = DistributedConfig::get_instance();
  const int32_t visible_device_count =
      DeviceNameUtils::parse_devices("auto").size();
  return DeviceNameUtils::get_device_idx(distributed_config.node_rank(),
                                         distributed_config.nnodes(),
                                         visible_device_count);
}

void init_npu_python_runtime() {
  npu::initialize_python_runtime(resolve_python_runtime_device_index());
}

}  // namespace
#endif

namespace {

// After the first quit is observed, another SIGINT/SIGTERM requests immediate
// failure instead of waiting for HTTP draining or owner cleanup.
void exit_on_terminal_signal(int /*signum*/) { std::_Exit(1); }

void replace_terminal_signal_handlers() {
  struct sigaction action = {};
  action.sa_handler = exit_on_terminal_signal;
  sigemptyset(&action.sa_mask);
  if (sigaction(SIGINT, &action, nullptr) != 0 ||
      sigaction(SIGTERM, &action, nullptr) != 0) {
    std::_Exit(1);
  }
}

void prepare_terminal_shutdown() {
  // Establish the terminal signal policy before arming so repeated quits also
  // report failure while the HTTP server drains and joins.
  replace_terminal_signal_handlers();
  arm_shutdown_deadline();
}

[[noreturn]] void shutdown_serving_process(std::unique_ptr<Master>& master,
                                           int32_t exit_code) {
  // Bound owner destruction, transport shutdown, Python cleanup and flushing
  // with one deadline. All resource users stop while their runtime stays live.
  prepare_terminal_shutdown();
  master.reset();
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU) || \
    defined(USE_MUSA)
  MooncakeTransferEngineCore::get_instance().shutdown();
#endif
  exit_without_python_teardown(exit_code);
}

void validate_rerank_config(const ModelConfig& model_config,
                            ParallelConfig& parallel_config,
                            DisaggPDConfig& disagg_pd_config,
                            SchedulerConfig& scheduler_config,
                            SpeculativeConfig& speculative_config) {
  if (!model_config.enable_qwen3_reranker()) {
    return;
  }

  CHECK_EQ(parallel_config.dp_size(), 1)
      << "Qwen3 rerank requires --dp_size=1.";
  CHECK_EQ(parallel_config.cp_size(), 1)
      << "Qwen3 rerank requires --cp_size=1.";
  if (disagg_pd_config.enable_disagg_pd()) {
    LOG(WARNING) << "Qwen3 rerank requires standalone scheduling; forcing "
                    "enable_disagg_pd=false.";
    disagg_pd_config.enable_disagg_pd(false);
  }
  if (scheduler_config.enable_schedule_overlap()) {
    LOG(WARNING) << "Qwen3 rerank requires non-overlap scheduling; forcing "
                    "enable_schedule_overlap=false.";
    scheduler_config.enable_schedule_overlap(false);
  }
  if (speculative_config.num_speculative_tokens() != 0) {
    LOG(WARNING) << "Qwen3 rerank does not use speculative decoding; forcing "
                    "num_speculative_tokens=0.";
    speculative_config.num_speculative_tokens(0);
  }
  if (!speculative_config.draft_model().empty()) {
    LOG(WARNING) << "Qwen3 rerank does not use a draft model; clearing "
                    "draft_model.";
    speculative_config.draft_model("");
  }
}

}  // namespace

void validate_config(const std::string& model_type) {
  ModelConfig& model_config = ModelConfig::get_instance();
  MultimodalConfig& mm_config = MultimodalConfig::get_instance();
  LoadConfig& load_config = LoadConfig::get_instance();
  KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  KVCacheStoreConfig& kv_cache_store_config =
      KVCacheStoreConfig::get_instance();
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  SpeculativeConfig& speculative_config = SpeculativeConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();

  const std::string& structured_output_backend =
      ServiceConfig::get_instance().structured_output_backend();
  CHECK(structured_output_backend == "builtin" ||
        structured_output_backend == "xgrammar")
      << "structured_output_backend must be builtin or xgrammar";
  if (ServiceConfig::get_instance().use_xgrammar()) {
#if !defined(USE_XGRAMMAR) || !defined(USE_NPU)
    LOG(FATAL)
        << "XGrammar requires a build with USE_XGRAMMAR=ON and USE_NPU=ON";
#else
    CHECK_GE(ServiceConfig::get_instance().xgrammar_cache_max_memory_bytes(),
             -1)
        << "xgrammar_cache_max_memory_bytes must be >= 0 or -1 (unlimited)";
    const DistributedConfig& distributed_config =
        DistributedConfig::get_instance();
    CHECK(
        (model_config.backend() == "llm" || model_config.backend() == "vlm") &&
        model_config.task() == "generate")
        << "XGrammar requires backend=llm or vlm and task=generate";
    CHECK(model_config.model_impl() == "native" ||
          ModelConfig::is_python_model_impl(model_config.model_impl()))
        << "XGrammar requires model_impl=native, python, or python_v2";
    if (model_config.model_impl() == "native") {
      // The native NPU lm_head uses column-parallel vocab shards and does not
      // gather full-vocabulary logits before the framework sampler. Keep the
      // native single-device guard until that gather exists. Python executors
      // return full-vocabulary logits to the sampler, so their DP/CP/TP and
      // multi-node topologies remain allowed.
      CHECK(distributed_config.nnodes() == 1 &&
            distributed_config.node_rank() == 0 &&
            parallel_config.dp_size() == 1 && parallel_config.cp_size() == 1 &&
            parallel_config.tp_size() <= 1 &&
            DeviceNameUtils::parse_devices("auto").size() == 1)
          << "Native XGrammar requires one visible NPU, nnodes=1, node_rank=0, "
             "dp_size=1, cp_size=1 and tp_size<=1";
    }
    // The sampler enforces an explicit mask-vs-logits width check. Python
    // model executors return full-vocabulary logits to that sampler, so their
    // data, expert, context and tensor parallelism as well as multi-node
    // topologies are allowed; the width guard remains the correctness net.
    XGrammarSupportInputs support_inputs;
    support_inputs.num_speculative_tokens =
        speculative_config.num_speculative_tokens();
    support_inputs.speculative_algorithm =
        speculative_config.speculative_algorithm();
    support_inputs.enable_service_routing =
        distributed_config.enable_service_routing();
    support_inputs.enable_prefix_cache = kv_cache_config.enable_prefix_cache();
    const std::vector<std::string> unsupported =
        xgrammar_unsupported_features(support_inputs);
    // Speculative decoding, schedule overlap, graph, and prefill piecewise
    // graph are supported since the constraint state-machine migration (the
    // eager sampler applies the constraint mask outside the captured graph);
    // the rest stay gated until verified.
    CHECK(unsupported.empty())
        << "XGrammar does not yet support these enabled features: "
        << absl::StrJoin(unsupported, ", ")
        << "; disable them or use structured_output_backend=builtin";
#endif
  }

  ModelArgs model_args;
  if (!model_type.empty()) {
    JsonReader model_config_json;
    const std::filesystem::path model_config_path =
        std::filesystem::path(model_config.model()) / "config.json";
    CHECK(model_config_json.parse(model_config_path.string()))
        << "Failed to parse model config: " << model_config_path;

    std::string resolved_model_type;
    std::string error_message;
    CHECK(resolve_model_registration_name(
        model_type, &resolved_model_type, &error_message))
        << error_message;
    const auto model_args_loader =
        ModelRegistry::get_model_args_loader(resolved_model_type);
    CHECK(model_args_loader != nullptr)
        << "Failed to find model args loader for model type "
        << resolved_model_type;
    CHECK(model_args_loader(model_config_json, &model_args))
        << "Failed to load model args for model type " << resolved_model_type;
  }

  validate_jev_config(model_args);
  validate_rerank_config(model_config,
                         parallel_config,
                         disagg_pd_config,
                         scheduler_config,
                         speculative_config);

  if (kv_cache_store_config.enable_kvcache_store()) {
    CHECK(kv_cache_config.enable_prefix_cache())
        << "KV cache Store requires --enable_prefix_cache=true.";
    CHECK_GT(kv_cache_store_config.host_blocks_factor(), 1.0)
        << "KV cache Store requires --host_blocks_factor > 1.";
  }

  if (model_config.backend().empty()) {
    LOG(FATAL) << "Model is not supported currently, model type: "
               << model_type;
  }
  if (mm_config.max_encoder_cache_size() < 0) {
    LOG(FATAL) << "max_encoder_cache_size must be >= 0.";
  }
  if (mm_config.max_processor_cache_items() < 0) {
    LOG(FATAL) << "max_processor_cache_items must be >= 0.";
  }
  if (mm_config.fps_min_frames() < 0) {
    LOG(FATAL) << "fps_min_frames must be >= 0.";
  }
  if (mm_config.fps_max_frames() < 0) {
    LOG(FATAL) << "fps_max_frames must be >= 0.";
  }
  if (mm_config.fps_max_frames() < mm_config.fps_min_frames()) {
    LOG(FATAL) << "fps_max_frames must be greater than or equal to "
                  "fps_min_frames.";
  }
  if (mm_config.video_max_token_num() == 0 ||
      mm_config.video_max_token_num() < -1) {
    LOG(FATAL) << "video_max_token_num must be -1 or greater than 0.";
  }
  if (mm_config.audio_max_upload_file_mb() <= 0) {
    LOG(FATAL) << "audio_max_upload_file_mb must be positive.";
  }
  if (mm_config.audio_max_decode_duration_s() < 0) {
    LOG(FATAL) << "audio_max_decode_duration_s must be >= 0 (0 disables the "
                  "limit).";
  }
#if defined(USE_MLU)
  // Disable enable_schedule_overlap for VLM models on MLU backend
  if (scheduler_config.enable_schedule_overlap() &&
      model_config.backend() == "vlm") {
    LOG(WARNING) << "enable_schedule_overlap is not supported for VLM models "
                    "on MLU backend. "
                 << "Disabling enable_schedule_overlap.";
    scheduler_config.enable_schedule_overlap(false);
  }
  if (util::is_deepseek_v41_model_type(model_args.model_type())) {
    CHECK_EQ(kv_cache_config.block_size(),
             kernel::mlu::bangc::kDeepseekV41MluKVBlockSize)
        << "MLU DeepSeek V4.1 requires block_size "
        << kernel::mlu::bangc::kDeepseekV41MluKVBlockSize << ", got "
        << kv_cache_config.block_size();
  } else if (kv_cache_config.block_size() != 16 &&
             kv_cache_config.block_size() != 1 &&
             model_config.backend() != "dit") {
    LOG(FATAL) << "MLU requires block_size 1 or 16.";
  }
  if (disagg_pd_config.enable_disagg_pd()) {
    if (model_config.backend() != "llm" && model_config.backend() != "vlm") {
      LOG(FATAL) << "MLU disaggregated PD requires backend=llm or "
                    "backend=vlm.";
    }
    disagg_pd_config.normalize_mlu(kv_cache_config, scheduler_config);
  }
#endif

#if defined(USE_DCU)
  if (disagg_pd_config.enable_disagg_pd()) {
    if (scheduler_config.enable_schedule_overlap()) {
      LOG(WARNING) << "enable_schedule_overlap is not supported for "
                      "disaggregated PD on DCU backend. "
                   << "Disabling enable_schedule_overlap.";
      scheduler_config.enable_schedule_overlap(false);
    }
    if (model_config.backend() != "llm") {
      LOG(FATAL) << "DCU disaggregated PD only supports backend=llm.";
    }
    disagg_pd_config.normalize_dcu(scheduler_config);
  }
#endif

#if defined(USE_NPU)
  if (speculative_config.num_speculative_tokens() > 0 &&
      execution_config.enable_graph_double_buffer()) {
    LOG(WARNING) << "enable_graph_double_buffer is not compatible with "
                    "speculative decoding. "
                 << "Disabling enable_graph_double_buffer.";
    execution_config.enable_graph_double_buffer(false);
  }
  if (load_config.enable_rolling_load() &&
      !load_config.enable_manual_loader()) {
    LOG(WARNING) << "enable_rolling_load requires "
                    "enable_manual_loader; forcing enable_manual_loader=true.";
    load_config.enable_manual_loader(true);
  }
  if (load_config.enable_rolling_load() &&
      load_config.rolling_load_num_cached_layers() < 1) {
    LOG(FATAL) << "rolling_load_num_cached_layers must be >= 1.";
  }
  if (load_config.enable_rolling_load() &&
      load_config.rolling_load_num_rolling_slots() < -1) {
    LOG(FATAL) << "rolling_load_num_rolling_slots must be >= -1.";
  }
  if (load_config.enable_rolling_load() &&
      load_config.rolling_load_num_rolling_slots() >= 0 &&
      load_config.rolling_load_num_rolling_slots() >
          load_config.rolling_load_num_cached_layers()) {
    LOG(FATAL) << "rolling_load_num_rolling_slots must be <= "
               << "rolling_load_num_cached_layers.";
  }
#else
  if (load_config.enable_manual_loader()) {
    LOG(FATAL) << "enable_manual_loader is only supported on NPU.";
  }
  if (load_config.enable_rolling_load()) {
    LOG(FATAL) << "enable_rolling_load is only supported on NPU.";
  }
#endif

  model_config.normalize_cpp_chat_template(model_type);
}

int run() {
  ModelConfig& model_config = ModelConfig::get_instance();
  KVCacheConfig& kv_cache_config = KVCacheConfig::get_instance();
  BeamSearchConfig& beam_search_config = BeamSearchConfig::get_instance();
  SchedulerConfig& scheduler_config = SchedulerConfig::get_instance();
  ParallelConfig& parallel_config = ParallelConfig::get_instance();
  DistributedConfig& distributed_config = DistributedConfig::get_instance();
  ServiceConfig& service_config = ServiceConfig::get_instance();
  ExecutionConfig& execution_config = ExecutionConfig::get_instance();

  // check if model path exists
  if (!std::filesystem::exists(model_config.model())) {
    LOG(FATAL) << "Model path " << model_config.model() << " does not exist.";
  }

  std::filesystem::path model_path =
      std::filesystem::path(model_config.model()).lexically_normal();
  const std::string default_model_name = xllm::util::get_model_name(model_path);
  const std::string model_repository_name =
      xllm::util::get_model_repository_name(model_path);

  if (model_config.model_id().empty()) {
    // use last part of the path as model id
    model_config.model_id(default_model_name);
  }

  if (model_config.backend().empty()) {
    model_config.backend(xllm::util::get_model_backend(model_path));
  }

  const std::string local_ip = net::get_local_ip_addr();
  if (service_config.host().empty()) {
    // set the host to the local IP when the host is empty
    service_config.host(local_ip);
  }

  const std::string master_ip =
      net::extract_ip(distributed_config.master_node_addr());
  const bool is_local = !service_config.host().empty() &&
                        master_ip == net::extract_ip(service_config.host());

  LOG(INFO) << "set worker role to "
            << (is_local ? "local worker" : "remote worker");

  // if max_tokens_per_chunk_for_prefill is not set, set its value to
  // max_tokens_per_batch
  if (scheduler_config.max_tokens_per_chunk_for_prefill() < 0) {
    scheduler_config.max_tokens_per_chunk_for_prefill(
        scheduler_config.max_tokens_per_batch());
  }

// disable block copy kernel on unsupported backends
#if !defined(USE_NPU) && !defined(USE_CUDA) && !defined(USE_MUSA)
  beam_search_config.enable_block_copy_kernel(false);
#endif
  std::string model_type = "";
  if (model_config.backend() != "dit") {
    model_type = xllm::util::get_model_type(model_path, model_config.backend());
    model_config.tool_call_parser(
        function_call::FunctionCallParser::get_parser_auto(
            model_config.tool_call_parser(), model_type));
    model_config.reasoning_parser(ReasoningParser::get_parser_auto(
        model_config.reasoning_parser(), model_type));
  }

  // validate config before creating master
  validate_config(model_type);

  if (distributed_config.node_rank() == 0 &&
      execution_config.random_seed() < 0) {
    execution_config.random_seed(std::random_device{}() % (1 << 30));
  }

  if (distributed_config.node_rank() == 0) {
    config::dump_startup_config();
  }

  // Create Master
  Options options = create_options(
      service_config.host() + ":" + std::to_string(service_config.port()),
      is_local);

  InstanceName::name()->set_name(options.instance_name().value_or(""));

  // master node
  std::unique_ptr<Master> master =
      create_master(model_config.backend(), options);
  master->run();

  // supported models
  std::vector<std::string> model_names = {model_config.model_id()};
  std::vector<std::string> model_repository_names = {model_repository_name};
  std::string model_version = default_model_name;
  std::vector<std::string> model_versions = {model_version};

  if (distributed_config.node_rank() == 0) {
    auto api_service = std::make_unique<APIService>(
        master.get(), model_names, model_repository_names, model_versions);
    auto xllm_server =
        ServerRegistry::get_instance().register_server("HttpServer");

    const auto on_quit = [&master] {
      prepare_terminal_shutdown();
      if (auto* vlm_master = dynamic_cast<VLMMaster*>(master.get())) {
        vlm_master->prepare_embedding_shutdown();
      }
    };
    if (!xllm_server->start(std::move(api_service), on_quit)) {
      LOG(ERROR) << "Failed to start brpc server on port "
                 << service_config.port();
      shutdown_serving_process(master, /*exit_code=*/1);
    }
  } else {
    // No HTTP server on this rank. Stay alive until SIGINT/SIGTERM so
    // the destructor can stop the idle thread instead of hanging on it.
    master->wait();
  }

  shutdown_serving_process(master, /*exit_code=*/0);
}

int main(int argc, char** argv) {
  // Check for --help flag before parsing other flags
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      HelpFormatter::print_help();
      return 0;
    }
  }

  FLAGS_alsologtostderr = true;
  FLAGS_minloglevel = 0;
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging("xllm");
  initialize_configs();

  xllm::LoRARuntime::instance().init(xllm::LoRAConfig::get_instance());

  const ServiceConfig& service_config = ServiceConfig::get_instance();
  const DistributedConfig& distributed_config =
      DistributedConfig::get_instance();
  const std::string verbose_trace_log_path =
      resolve_verbose_trace_log_path(service_config.verbose_trace_log_path(),
                                     distributed_config.nnodes(),
                                     distributed_config.node_rank());
  VerboseTraceLogger::get_instance().initialize(
      service_config.enable_verbose_trace_log(),
      verbose_trace_log_path,
      service_config.verbose_trace_log_max_size_mb(),
      service_config.verbose_trace_log_max_files());

  // Check if model path is provided
  if (::xllm::ModelConfig::get_instance().model().empty()) {
    HelpFormatter::print_error("--model flag is required");
    return 1;
  }

#if defined(USE_NPU)
  init_npu_python_runtime();
#endif

  return run();
}
