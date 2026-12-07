# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    LayerCache,
    LayerCacheInput,
    normalize_layer_caches,
)
from xllm.python.layers.attention import Attention
from xllm.python.lora_routing import (
    has_adapter_routing,
    set_lora_routing,
    set_slot_active,
)
from xllm.python.model_executor.execution_context import (
    LayerCacheAwareExecutionMetadataBuilder,
)
from xllm.python.model_executor.execution_pipeline import ExecutionPipelineProvider, create_execution_pipeline
from xllm.python.model_executor.forward_context import (
    EplbRuntimeState,
    LayerLoadContext,
    LayerLoadSynchronizer,
    LayerSynchronizer,
    WeightStreamSynchronizer,
)
from xllm.python.model_executor.input_batch import (
    InputBatch,
    InputBatchMetadata,
)
from xllm.python.model_executor.model_input import ModelInput
from xllm.python.model_executor.model_output import ModelOutput
from xllm.python.model_executor.mtp_topk import MtpTopkReuse
from xllm.python.model_executor.runner import RunnerConfig, draft_query_width
from xllm.python.model_executor.runners.base import BaseRunner, ModelExecutionOutput
from xllm.python.model_executor.runners.eager import EagerRunner
from xllm.python.model_executor.sampling_metadata import ModelSamplingInput
from xllm.python.models.multimodal import MultimodalInputs
from xllm.python.platform import current_platform
from xllm.python.registry import get_execution_metadata_builder_classes

if TYPE_CHECKING:
    from collections.abc import Callable

    from xllm.python.models.aux_hidden_capture import AuxHiddenCapture


_QWEN3_5_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})


def _validate_qwen3_5_dcp_config(
    config: dict,
    dcp_size: int,
) -> None:
    tp_size = int(config.get("tp_size", 1))
    if dcp_size > tp_size or tp_size % dcp_size:
        raise ValueError(f"Qwen3.5 DCP size must divide TP size: dcp_size={dcp_size}, tp_size={tp_size}")
    num_kv_heads_value = config.get("n_kv_heads")
    if num_kv_heads_value is None:
        num_kv_heads_value = config.get("num_key_value_heads")
    if num_kv_heads_value is None:
        raise ValueError("Qwen3.5 DCP requires the global KV-head count")
    num_kv_heads = int(num_kv_heads_value)
    if num_kv_heads <= 0:
        raise ValueError("Qwen3.5 DCP requires a positive global KV-head count")
    if num_kv_heads >= tp_size:
        kv_head_replicas = 1
    else:
        if tp_size % num_kv_heads:
            raise ValueError(
                "Qwen3.5 DCP requires TP size to be divisible by the global "
                f"KV-head count: tp_size={tp_size}, num_kv_heads={num_kv_heads}"
            )
        kv_head_replicas = tp_size // num_kv_heads
    if kv_head_replicas % dcp_size:
        raise ValueError(
            "Qwen3.5 DCP size must divide the replicated KV-head group: "
            f"dcp_size={dcp_size}, kv_head_replicas={kv_head_replicas}"
        )
    if bool(config.get("enable_disagg_pd", False)):
        raise NotImplementedError("Qwen3.5 Python DCP does not yet support disaggregated P/D")


def _create_attention_backend(
    first_attention: Attention,
    device: torch.device,
    dtype: torch.dtype,
    config: dict[str, Any] | None = None,
    max_num_reqs: int = 1,
    acl_graph_enabled: bool = False,
    block_query_graph_metadata: bool = False,
) -> AttentionBackend:
    config = config or {}
    model_type = config.get("model_type", "")
    num_decoding_tokens = 1 if config.get("is_draft_engine") else int(config.get("num_speculative_tokens", 0)) + 1
    # DeepSeek-V4.1 is NPU-only: reject on any other platform before the generic
    # CUDA/NPU backend selection can return a backend it must not run on.
    if model_type == "deepseek_v41" and not current_platform.is_npu():
        raise NotImplementedError(
            f"DeepSeek-V4.1 runs on NPU only; no attention backend available for device type '{device.type}'"
        )
    if model_type.startswith("deepseek_v4") and current_platform.is_npu():
        # The DSpark draft is a V4.1-family model (its classes live in
        # xllm/python/models/deepseek_v41_dspark.py and reuse the V4.1 decoder),
        # so it needs the same CSA2 backend as the deepseek_v41 target. The C++
        # side routes --model_impl=python drafts to this name.
        if model_type in ("deepseek_v41", "deepseek_v41_dspark"):
            # The V4.1 CSA2 backend is NPU-only; its pure-torch reference tail
            # runs eagerly on NPU, and the decode ACL-graph path can route
            # its indexer chain through the official QLI v3 op.
            from xllm.python.attention.csa2_attention import Csa2AttentionBackend

            return Csa2AttentionBackend.from_model_config(
                first_attention,
                config,
                device,
                dtype,
                acl_graph_enabled=acl_graph_enabled,
            )
        from xllm.python.attention.dsa_attention import DsaAttentionBackend

        return DsaAttentionBackend(
            compress_ratios=list(config.get("compress_ratios", [])),
            window_size=int(config.get("window_size", 128)),
            n_layers=int(config.get("n_layers", config.get("num_hidden_layers", 0))),
            num_heads=first_attention.num_heads,
            attn_head_dim=first_attention.head_dim,
            index_topk=int(config.get("index_topk", 512)),
            index_n_heads=int(config.get("index_n_heads", 64)),
            index_head_dim=int(config.get("index_head_dim", 128)),
            rope_head_dim=int(config.get("qk_rope_head_dim", 64)),
            device=device,
            dtype=dtype,
            num_speculative_tokens=int(config.get("num_speculative_tokens", 0))
            if model_type == "deepseek_v4_dspark"
            else 0,
        )
    if current_platform.is_npu():
        dcp_group = distributed.dcp_group(device)
        if isinstance(first_attention.attention_window, int) and dcp_group is not None and dcp_group.size() > 1:
            raise NotImplementedError("anchor-window attention requires an unsharded KV pool")
        if int(config.get("cp_size", 1)) == 1 and dcp_group is not None and dcp_group.size() > 1:
            if str(model_type) in _QWEN3_5_MODEL_TYPES:
                if current_platform.get_ascend_soc_generation() == "a5":
                    raise NotImplementedError(
                        "Qwen3.5 Python DCP is not supported on Ascend950 because "
                        "its TND attention fallback does not return softmax LSE"
                    )
                _validate_qwen3_5_dcp_config(config, dcp_group.size())
                from xllm.python.attention.dense_dcp_backend import (
                    DenseDcpAttentionBackend,
                )

                return DenseDcpAttentionBackend(
                    num_heads=first_attention.num_heads,
                    num_kv_heads=first_attention.num_kv_heads,
                    head_dim=first_attention.head_dim,
                    scale=first_attention.scale,
                    sliding_window=first_attention.sliding_window,
                    device=device,
                    dtype=dtype,
                    dcp_group=dcp_group,
                    num_decoding_tokens=num_decoding_tokens,
                )
            # Only an MLA model has a latent KV for the DCP backend to shard.
            # The DFlash2 draft is GQA: it is not sharded at all but keeps a
            # full replica of its own pool, read through the expanded block
            # table, so it skips this branch and falls through to the plain
            # paged backend below. A dense target has no such replica, so it
            # still has to refuse.
            if bool(config.get("enable_mla", False)):
                from xllm.python.attention.sfa_dcp_backend import (
                    SfaDcpAttentionBackend,
                    dcp_layer_options,
                )

                index_topk = dcp_layer_options(first_attention)
                return SfaDcpAttentionBackend(
                    num_heads=first_attention.num_heads,
                    num_kv_heads=first_attention.num_kv_heads,
                    head_dim=first_attention.head_dim,
                    scale=first_attention.scale,
                    sliding_window=first_attention.sliding_window,
                    device=device,
                    dtype=dtype,
                    dcp_group=dcp_group,
                    index_topk=index_topk,
                    max_num_reqs=max(max_num_reqs, 1),
                    num_decoding_tokens=num_decoding_tokens,
                )
            if not bool(config.get("is_draft_engine", False)):
                raise NotImplementedError(f"Dense DCP attention is not supported for model type '{model_type}'")
        from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend

        is_mla = bool(config.get("enable_mla", False))
        tokens_per_sequence = draft_query_width(config)
        dflash_xfia_enabled = bool(config.get("dflash_xfia_enabled", False))
        use_xfia_decode = False
        if (
            model_type in ("DFlashDraftModel", "DFlash2DraftModel", "DSparkDraftModel")
            and dflash_xfia_enabled
            and not block_query_graph_metadata
        ):
            import xllm_runtime

            # C++ enable_dflash_proposal_xfia already applied the prelaunch gate.
            # Confirm the device here so a stale config cannot enable XFIA off A3.
            use_xfia_decode = xllm_runtime.is_ascend_a3()
        # Block-query models finalize device-only mode after loading, before KV binding.
        draft_graph_options = {}
        if block_query_graph_metadata:
            window = first_attention.attention_window
            draft_graph_options = {
                "draft_query_width": tokens_per_sequence,
                "draft_graph_window_size": window if isinstance(window, int) else None,
            }
        return NpuPagedAttentionBackend(
            num_heads=first_attention.num_heads,
            num_kv_heads=first_attention.num_kv_heads,
            head_dim=first_attention.head_dim,
            scale=first_attention.scale,
            sliding_window=first_attention.sliding_window,
            is_mla=is_mla,
            device=device,
            dtype=dtype,
            num_decoding_tokens=num_decoding_tokens,
            xfia_query_width=tokens_per_sequence,
            use_xfia_decode=use_xfia_decode,
            prefill_kv_owner_group=distributed.named_group("prefill_kv_owner", device) if is_mla else None,
            **draft_graph_options,
        )
    if current_platform.is_cuda():
        from xllm.python.attention.flashinfer import FlashInferBackend

        return FlashInferBackend(
            num_heads=first_attention.num_heads,
            num_kv_heads=first_attention.num_kv_heads,
            head_dim=first_attention.head_dim,
            scale=first_attention.scale,
            sliding_window=first_attention.sliding_window,
            device=device,
            dtype=dtype,
        )
    raise NotImplementedError(f"No attention backend available for device type '{device.type}'")


class ModelExecutor:
    def __init__(
        self,
        model: nn.Module,
        config: dict[str, Any],
        max_seqs_per_batch: int,
        acl_graph_decode_batch_size_limit: int | None = None,
    ) -> None:
        self.model = model
        # The model's Engram restore capability is fixed after construction;
        # cache it so non-V4.1 models avoid an exception-based probe per step.
        self._restore_engram_history = self._resolve_engram_restore(self.model)
        self._layer_caches: list[LayerCache] | None = None
        is_spec_draft = bool(config.get("is_draft_engine", False))
        self._is_spec_draft = is_spec_draft
        model_type = str(config.get("model_type", ""))
        self._draft_query_width = draft_query_width(config)
        self._requires_framework_kpool_tail = bool(config.get("requires_framework_kpool_tail", False))

        attention_layers = [module for module in model.modules() if isinstance(module, Attention)]
        if not attention_layers:
            raise ValueError("Python model does not contain an Attention layer")

        # GLM-Next mixes DSA (MLA) and KDA (linear-attention) layers with
        # different head/dim configs; the paged backend only serves the DSA
        # layers, so it is built from the first DSA layer and the "identical
        # config across all layers" check is skipped. Non-GLM-Next models keep
        # the upstream behavior: backend from the first layer plus the
        # identical-config check. DSA layers are tagged with the
        # ``is_glm_next_mla`` class attribute so this dispatch does not have to
        # import glm5_next (that import pulls KDA kernel transitive deps and
        # fails on builds without them).
        dsa_layers = [layer for layer in attention_layers if getattr(layer, "is_glm_next_mla", False)]
        # Hybrid models may declare attention_kind without GLM-specific tags.
        # Existing untagged models retain the identical-configuration contract.
        if not dsa_layers and any(getattr(layer, "attention_kind", None) == "linear" for layer in attention_layers):
            dsa_layers = [layer for layer in attention_layers if getattr(layer, "attention_kind", None) == "mla"]
            if dsa_layers:
                expected_config = self._attention_config(dsa_layers[0])
                if any(self._attention_config(layer) != expected_config for layer in dsa_layers[1:]):
                    raise ValueError("Attention backend requires identical MLA configuration across hybrid layers")
        has_kda_layers = any(getattr(layer, "is_glm_next_kda", False) for layer in attention_layers)
        if dsa_layers:
            first_attention = dsa_layers[0]
        else:
            first_attention = attention_layers[0]
            expected_config = self._attention_config(first_attention)
            for layer in attention_layers[1:]:
                if self._attention_config(layer) != expected_config:
                    raise ValueError("Attention backend requires identical attention configuration across all layers")

        first_parameter = next(model.parameters())
        device = first_parameter.device
        self._num_attention_layers = len(attention_layers)
        if "python_graph_backend" in config:
            logger.warning(
                "python_graph_backend has been removed and is ignored. Set "
                "enable_graph=true to request graph execution; torch.compile "
                "backends are no longer supported."
            )
        graph_enabled = bool(config.get("enable_graph", False))
        if graph_enabled and not (current_platform.is_npu() or current_platform.is_cuda()):
            raise NotImplementedError("Python graph execution requires CUDA or NPU")
        self.attention_backend = _create_attention_backend(
            first_attention,
            device,
            first_parameter.dtype,
            config,
            max_seqs_per_batch,
            acl_graph_enabled=graph_enabled and current_platform.is_npu(),
            block_query_graph_metadata=is_spec_draft and bool(getattr(model, "uses_block_query_graph_metadata", False)),
        )

        self._configure_bidirectional_prompt_attention(config, device)

        execution_metadata_builders = tuple(
            builder
            for builder_class in get_execution_metadata_builder_classes(model_type)
            if (builder := builder_class.from_config(config)) is not None
        )
        self._execution_metadata_builders = execution_metadata_builders
        self.layerwise_split_size = int(config.get("layerwise_split_size", 1))
        self.layerwise_split_rank = int(config.get("layerwise_split_rank", 0))
        if self.layerwise_split_size > 1 and config.get("model_type") != "glm_moe_dsa":
            raise NotImplementedError("Python layerwise split is supported only for GLM5.2")
        self._static_kernel = None
        self._disable_graph_warmup = bool(config.get("disable_graph_warmup", False))
        if config.get("enable_static_kernel", False):
            if not current_platform.is_npu() or not graph_enabled:
                raise ValueError("Static Kernel requires NPU graph execution")
            from xllm.python.model_executor.static_kernel import StaticKernelWorker

            self._static_kernel = StaticKernelWorker(config, device, is_spec_draft=is_spec_draft)
        self.dp_size = int(config.get("dp_size", 1))
        runner_config = RunnerConfig(
            device=device,
            model_config=config,
            enable_graph=graph_enabled,
            max_seqs_per_batch=max_seqs_per_batch,
            acl_graph_decode_batch_size_limit=acl_graph_decode_batch_size_limit,
        )
        restore_history = (
            partial(self._restore_engram_history, self.attention_backend)
            if self._restore_engram_history is not None
            else None
        )
        self.execution_pipeline = create_execution_pipeline(
            model if isinstance(model, ExecutionPipelineProvider) else model.model,
            execution_metadata_builders,
            runner_config,
            attention_backend=self.attention_backend,
            restore_history=restore_history,
        )
        self._mtp_topk_reuse = (
            MtpTopkReuse()
            if bool(getattr(self.execution_pipeline.entry_runner.model, "supports_mtp_topk_reuse", False))
            else None
        )

    @property
    def eager_runner(self) -> EagerRunner:
        return self.execution_pipeline.entry_runner.eager_runner

    @eager_runner.setter
    def eager_runner(self, runner: EagerRunner) -> None:
        self.execution_pipeline.entry_runner.eager_runner = runner

    @property
    def decode_graph_runner(self) -> BaseRunner | None:
        return self.execution_pipeline.entry_runner.graph_runner

    @decode_graph_runner.setter
    def decode_graph_runner(self, runner: BaseRunner | None) -> None:
        self.execution_pipeline.entry_runner.graph_runner = runner

    def _configure_bidirectional_prompt_attention(self, config: dict[str, Any], device: torch.device) -> None:
        if str(config.get("model_type", "")) not in _QWEN3_5_MODEL_TYPES:
            return
        if config.get("jev_prompt_attention") != "bidirectional":
            return

        if device.type == "cuda":
            from xllm.python.attention.flashinfer import FlashInferBackend

            if not isinstance(self.attention_backend, FlashInferBackend):
                raise NotImplementedError("bidirectional prompt attention requires the CUDA FlashInfer backend")
            self.attention_backend.enable_prefix_bidir(device)
        elif device.type in ("npu", "privateuseone"):
            from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend

            if not isinstance(self.attention_backend, NpuPagedAttentionBackend):
                raise NotImplementedError("bidirectional prompt attention requires the NPU paged backend")
            self.attention_backend.enable_prefix_bidir()
        else:
            raise NotImplementedError("bidirectional prompt attention requires CUDA or NPU")

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return self.model.supports_device_only_decode_inputs(kv_page_size)

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        if self._layer_caches is not None:
            raise RuntimeError("Decode input mode must be selected before KV binding and graph warmup")
        self.attention_backend.set_device_only_decode_inputs(enabled, self._draft_query_width)

    @staticmethod
    def _attention_config(layer: Attention) -> tuple[int, int, int, float, int]:
        return (
            layer.num_heads,
            layer.num_kv_heads,
            layer.head_dim,
            layer.scale,
            layer.sliding_window,
        )

    def bind_kv_caches(
        self,
        kv_caches: list[LayerCacheInput],
        dsa_offload_budget: tuple[int, int, int, int] | None = None,
    ) -> None:
        layer_caches = normalize_layer_caches(kv_caches)
        attention_layers = [layer for layer in self.model.modules() if isinstance(layer, Attention)]
        required_layers = max(layer.layer_id for layer in attention_layers) + 1
        if len(layer_caches) < required_layers:
            raise ValueError("cache layer count does not match the model layer layout")
        if self._layer_caches is not None:
            return
        if dsa_offload_budget is not None:
            from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend

            if not isinstance(self.attention_backend, NpuPagedAttentionBackend):
                raise ValueError("Decode DSA Host KV requires NPU paged attention.")
            rows, topk, selection_tokens, page_size = dsa_offload_budget
            self.attention_backend.configure_decode_host_kv(attention_layers, rows, topk, (selection_tokens, page_size))
        if self._requires_framework_kpool_tail:
            indexed_caches = [cache for cache in layer_caches if cache.index is not None]
            if not indexed_caches or any(cache.kpool_tail is None for cache in indexed_caches):
                raise ValueError("model requires a framework-managed kPool tail for every indexer layer")
        for builder in self._execution_metadata_builders:
            if isinstance(builder, LayerCacheAwareExecutionMetadataBuilder):
                builder.bind_layer_caches(layer_caches)
        if dsa_offload_budget is not None:
            self.attention_backend.bind_kv_caches(layer_caches, host_main_kv=True)
        else:
            self.attention_backend.bind_kv_caches(layer_caches)
        self.eager_runner.bind_layer_caches(layer_caches)
        if self.decode_graph_runner is not None:
            self.decode_graph_runner.bind_layer_caches(layer_caches)
        self._layer_caches = layer_caches

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        layer_synchronizer: LayerSynchronizer | None,
    ) -> bool:
        """Project target context into the draft's bound layer caches."""
        if self._layer_caches is None:
            message = "KV caches must be bound before writing draft context"
            raise RuntimeError(message)
        write_context = cast("Callable[..., torch.Tensor | None]", self.model.write_context_kv)
        return write_context(target_hidden, positions, slots, self._layer_caches, layer_synchronizer) is not None

    @staticmethod
    def _resolve_engram_restore(model: nn.Module) -> Any | None:
        """Find the optional Engram hook on the model or its body wrapper."""
        for candidate in (model, getattr(model, "model", None)):
            hook = getattr(candidate, "restore_engram_history", None)
            if hook is not None:
                return hook
        return None

    @staticmethod
    def _resolve_aux_hidden_capture(model: nn.Module) -> AuxHiddenCapture | None:
        """Locate the target's aux-hidden capture, if the model owns one.

        The executor holds the top-level ``...ForCausalLM`` bridge while the
        capture lives on its ``.model`` body (``DeepseekV41Model``), so look
        through the body when the wrapper does not expose it directly. Models
        without a drafter capture return None.
        """
        for candidate in (model, getattr(model, "model", None)):
            capture = getattr(candidate, "aux_hidden_capture", None)
            if capture is not None:
                return capture
        return None

    def _attach_persistent_aux_hidden_states(
        self,
        output: ModelExecutionOutput,
        rows: int,
        graph_rows: int | None = None,
    ) -> ModelExecutionOutput:
        """Publish a persistent aux-hidden capture as the output's second Tensor.

        A graph-captured target must return a single Tensor, so the capture is
        written into a persistent buffer as a side channel instead of riding in
        the returned tuple. Hand it back to the C++ bridge here so both the
        eager prefill/fallback and the graph replay expose the aux rows the
        drafter's ``main_proj`` consumes.

        Slice to the REAL local row count: the persistent buffer is sized by
        the padded graph shape (or the captured forward's shape), whose tail
        rows are scratch. A transient capture already returns its tuple, and a
        model without capture keeps its output unchanged.

        ``graph_rows`` is the row count of the buffer the ACL graph actually
        captured. An interleaved 1-row forward (e.g. the empty DP shard's dummy
        row) can replace ``capture.buffer`` with a SMALLER buffer while the
        graph replay -- which does not re-run Python -- still produces a
        ``rows``-row output. Slicing ``[:rows]`` off that smaller buffer clamps
        to its row count and yields a 1-row source against a ``rows``-element
        index (the gather_v3 range assertion). Pick the captured buffer for the
        graph replay instead.
        """
        capture = self._resolve_aux_hidden_capture(getattr(self, "model", None))
        if capture is None or not isinstance(output, torch.Tensor):
            return output
        if not capture.enabled or not capture.persistent_buffer:
            return output
        buffer = capture.buffer
        if graph_rows is not None and graph_rows > 0:
            graph_buffer = capture.persistent_buffer_for(graph_rows)
            if graph_buffer is not None:
                buffer = graph_buffer
        if buffer is None:
            return output
        return output, buffer[:rows]

    @torch.inference_mode()
    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        expert_load_data: torch.Tensor | None = None,
        eplb_decode_token_mask: torch.Tensor | None = None,
        is_graph_warmup: bool = False,
        input_batch_metadata: InputBatchMetadata | None = None,
        layer_load_synchronizer: LayerLoadSynchronizer | None = None,
        layers_per_event: int = 1,
        draft_load_event_index: int | None = None,
        multimodal_inputs: MultimodalInputs | None = None,
        sampling_input: ModelSamplingInput | None = None,
        mtp_draft_step: int = 0,
        adapter_ids: list[int] | None = None,
        q_seq_lens: list[int] | None = None,
        dsa_offload_sequence_ids: list[int] | None = None,
        weight_stream_synchronizer: WeightStreamSynchronizer | None = None,
    ) -> ModelExecutionOutput:
        set_lora_routing(adapter_ids, q_seq_lens)
        # Eager/prefill never replay a captured graph, so the per-variant flag
        # the decode runner sets is not enough: without this, prefill would
        # compute (and write KV) from base weights while decode applies the
        # delta. The graph runner still overrides this per variant.
        set_slot_active(has_adapter_routing())
        if self._layer_caches is None:
            raise RuntimeError("KV caches are not bound")
        if multimodal_inputs is not None and input_embedding is not None:
            raise ValueError("multimodal inputs and speculative hidden states cannot share a forward")
        if self.layerwise_split_size > 1 and (metadata.is_prefill or metadata.is_chunked_prefill):
            raise NotImplementedError("Python GLM5.2 layerwise split is decode-only")

        if getattr(self.attention_backend, "uses_host_main_kv", False):
            if is_graph_warmup or metadata.is_dummy:
                sequence_ids = ()
                query_widths = ()
            else:
                if input_batch_metadata is None:
                    raise ValueError("Host KV requires request-scoped execution metadata.")
                sequence_ids = tuple(dsa_offload_sequence_ids or ())
                query_widths = tuple(input_batch_metadata.num_scheduled_tokens)
                if not sequence_ids:
                    raise ValueError("Host KV requires a live sequence identity for every query group.")
            self.attention_backend.prepare_kv_offload_requests(sequence_ids, query_widths)

        mtp_reuse = self._mtp_topk_reuse
        if mtp_reuse is not None:
            is_prefill = metadata.is_prefill or metadata.is_chunked_prefill or metadata.is_mixed
            # Draft replay/extend can use chunked attention with decode row semantics.
            if metadata.is_chunked_prefill and input_batch_metadata is not None and input_batch_metadata.is_prefilling:
                is_prefill = any(input_batch_metadata.is_prefilling)
            if is_prefill:
                # Clear a previous iteration, but never retain an unused prefill selection.
                mtp_reuse.input_for_step(0, input_ids.numel())
                mtp_reuse = None
        # A sampler with no selected rows denotes the full-row idle/warmup layout;
        # omitting the sampler itself is invalid before any draft state is changed.
        if mtp_reuse is not None and sampling_input is None:
            raise RuntimeError("MTP top-k reuse requires upstream sampling row selection")
        mtp_topk_indices = (
            mtp_reuse.input_for_step(mtp_draft_step, input_ids.numel()) if mtp_reuse is not None else None
        )

        eplb = None
        if expert_load_data is not None:
            eplb = EplbRuntimeState(
                expert_load_data=expert_load_data,
                decode_token_mask=eplb_decode_token_mask,
                is_graph_warmup=is_graph_warmup,
            )
        input_batch = None
        if self._execution_metadata_builders:
            if input_batch_metadata is None:
                raise RuntimeError("execution metadata builders require upstream InputBatch metadata")
            input_batch = InputBatch.from_runtime(
                input_ids,
                positions,
                input_batch_metadata,
                is_dummy=bool(getattr(metadata, "is_dummy", False)),
                sampling=sampling_input,
            )

        layer_load_context = (
            LayerLoadContext(layer_load_synchronizer, layers_per_event) if layer_load_synchronizer is not None else None
        )
        if self._is_spec_draft and layer_load_context is not None:
            if draft_load_event_index is None:
                layer_load_context.synchronize_all_layers()
            else:
                layer_load_context.synchronize_event(draft_load_event_index)
            layer_load_context = None
        inputs = ModelInput(
            input_ids=input_ids,
            positions=positions,
            metadata=metadata,
            input_embedding=input_embedding,
            mtp_topk_indices=mtp_topk_indices,
            layer_synchronizer=layer_synchronizer,
            eplb=eplb,
            input_batch=input_batch,
            layer_load_context=layer_load_context,
            weight_stream_synchronizer=weight_stream_synchronizer,
            multimodal_inputs=multimodal_inputs,
            adapter_ids=adapter_ids,
            q_seq_lens=q_seq_lens,
        )
        if (
            self._static_kernel is not None
            and is_graph_warmup
            and (
                metadata.is_spec_verify
                or any(metadata.dp_is_decode)
                or not (metadata.is_prefill or metadata.is_chunked_prefill or metadata.is_mixed or metadata.is_dummy)
            )
        ):
            output, graph_inputs = self._static_kernel.prepare(
                lambda: self.execution_pipeline.execute(inputs), self.execution_pipeline.runners
            )
            if graph_inputs and not self._disable_graph_warmup:
                output = self.execution_pipeline.execute(inputs)
        else:
            output = self.execution_pipeline.execute(inputs)
        if mtp_reuse is not None:
            if not isinstance(output, ModelOutput) or output.mtp_topk_indices is None:
                raise RuntimeError("MTP draft did not publish its top-k selection")
            mtp_reuse.finish_step(
                mtp_draft_step, output.mtp_topk_indices, sampling_input.parameters.selected_token_idxes
            )
        return self._attach_persistent_aux_hidden_states(
            output,
            input_ids.numel(),
            graph_rows=self.execution_pipeline.entry_runner.last_graph_rows,
        )
