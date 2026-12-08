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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.model_executor.runtime_input import RuntimeInput
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.models.multimodal import MultimodalInputs
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.registrations import DFLASH2_REGISTRATION, QWEN3_5_MTP_REGISTRATION


def _optional(value: object) -> torch.Tensor | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("MUSA runtime tensor slots must be tensors or None")
    return value


def _host_values(value: object) -> tuple[int, ...] | None:
    """C++ exposes absent host twins as empty vectors, not None."""
    if value is None:
        return None
    return tuple(int(item) for item in value) or None  # type: ignore[union-attr]


def _attention_metadata_view(metadata: object) -> AttentionMetadataView:
    has_kv_shard = getattr(metadata, "has_kv_shard", False)
    if callable(has_kv_shard):
        has_kv_shard = has_kv_shard()
    kv_split_size = getattr(metadata, "kv_split_size", 1)
    if callable(kv_split_size):
        kv_split_size = kv_split_size()
    if bool(has_kv_shard) or int(kv_split_size) > 1:
        raise NotImplementedError(
            "python_v2 does not support DCP KV-shard metadata; refusing to silently "
            "ignore local slot mapping or KV shard rank"
        )
    slot_mapping_host = _host_values(getattr(metadata, "new_cache_slots_host_values", None))
    kv_seq_lens_host = _host_values(getattr(metadata, "kv_seq_lens_host_values", None))
    kv_seq_lens = _optional(getattr(metadata, "kv_seq_lens", None))
    q_cu_seq_lens_host = _host_values(getattr(metadata, "q_cu_seq_lens_host_values", None))
    q_cu_seq_lens = _optional(getattr(metadata, "q_cu_seq_lens", None))
    return AttentionMetadataView(
        slot_mapping=metadata.slot_mapping,
        block_table=_optional(getattr(metadata, "block_table", None)),
        kv_seq_lens=kv_seq_lens,
        linear_state_indices=_optional(getattr(metadata, "linear_state_indices", None)),
        linear_state_read_indices=_optional(getattr(metadata, "linear_state_read_indices", None)),
        linear_state_write_indices=_optional(getattr(metadata, "linear_state_write_indices", None)),
        has_initial_state=_optional(getattr(metadata, "has_initial_state", None)),
        num_accepted_tokens=_optional(getattr(metadata, "num_accepted_tokens", None)),
        q_cu_seq_lens=q_cu_seq_lens,
        is_prefill=bool(getattr(metadata, "is_prefill", False)),
        is_chunked_prefill=bool(getattr(metadata, "is_chunked_prefill", False)),
        is_spec_verify=bool(getattr(metadata, "is_spec_verify", False)),
        use_dflash_proposal_attention=bool(getattr(metadata, "use_dflash_proposal_attention", False)),
        q_cu_seq_lens_host_values=q_cu_seq_lens_host,
        kv_seq_lens_host_values=kv_seq_lens_host,
        slot_mapping_host_values=slot_mapping_host,
    )


def _dp_execution_context(metadata: object) -> DpExecutionContext | None:
    counts = tuple(int(value) for value in getattr(metadata, "dp_execution_token_counts", ()))
    decode = tuple(bool(value) for value in getattr(metadata, "dp_is_decode", ()))
    if not counts and not decode:
        return None
    return DpExecutionContext(counts, decode)


def _input_batch(request: RuntimeInput) -> InputBatch:
    batch_metadata = request.input_batch_metadata
    if batch_metadata is None:
        raise RuntimeError("python_v2 executor requires input batch metadata")
    num_reqs = int(batch_metadata.num_reqs)
    num_tokens = int(batch_metadata.num_tokens)
    return InputBatch(
        input_ids=request.input_ids,
        positions=request.positions,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        num_scheduled_tokens=tuple(int(value) for value in batch_metadata.num_scheduled_tokens),
        num_computed_tokens=tuple(int(value) for value in batch_metadata.num_computed_tokens),
        query_start_loc=tuple(int(value) for value in batch_metadata.query_start_loc),
        is_prefilling=tuple(bool(value) for value in batch_metadata.is_prefilling),
        num_tokens_after_padding=int(request.input_ids.numel()),
        is_dummy=bool(getattr(request.metadata, "is_dummy", False)),
        sampling=request.sampling_input,
    )


class _LayerLoadSynchronizer(Protocol):
    def synchronize_layer(self, event_index: int) -> bool: ...

    def size(self) -> int: ...


@dataclass(slots=True)
class _LayerLoadContext:
    synchronizer: _LayerLoadSynchronizer
    layers_per_event: int
    event_count: int | None = None
    _completed_events: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if self.layers_per_event <= 0:
            raise ValueError("Host-load layers_per_event must be positive")
        if self.event_count is None:
            self.event_count = self.synchronizer.size()
        if not 0 < self.event_count <= self.synchronizer.size():
            raise ValueError("Host-load event count is out of range")

    def synchronize_event(self, event_index: int) -> None:
        if event_index in self._completed_events:
            return
        if event_index < 0 or event_index >= self.event_count:
            raise ValueError(f"Host-load event index out of range: {event_index}")
        if self.synchronizer.synchronize_layer(event_index) is False:
            raise RuntimeError(f"MUSA layer load interrupted at event {event_index}")
        self._completed_events.add(event_index)

    def synchronize_layer(self, layer_id: int) -> None:
        if layer_id < 0:
            raise ValueError("Host-load layer_id must be non-negative")
        self.synchronize_event(layer_id // self.layers_per_event)

    def synchronize_all_layers(self) -> None:
        for event_index in range(self.event_count):
            self.synchronize_event(event_index)


class MusaExecutor:
    def __init__(
        self,
        model: nn.Module,
        config: dict[str, object],
        max_seqs_per_batch: int,
        acl_graph_decode_batch_size_limit: int | None = None,
        *,
        distributed_groups: Mapping[str, object] | None = None,
    ) -> None:
        # Keep the existing C++ constructor ABI; NPU graph limits do not apply.
        del acl_graph_decode_batch_size_limit
        config = dict(config)
        config.setdefault("device", "musa")
        config.setdefault("max_seqs_per_batch", int(max_seqs_per_batch))
        speculative_tokens = int(config.get("num_speculative_tokens", 0) or 0)
        if speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        is_draft = bool(config.get("is_draft_engine", False))
        is_dflash2 = str(config.get("model_type")) in DFLASH2_REGISTRATION.model_types
        if is_draft and not is_dflash2 and str(config.get("model_type")) not in QWEN3_5_MTP_REGISTRATION.model_types:
            raise NotImplementedError("python_v2 MUSA supports Qwen3.5 MTP and DFlash2 drafts only")
        if any(int(config.get(name, 1)) > 1 for name in ("cp_size", "kv_split_size", "layerwise_split_size")):
            raise NotImplementedError("python_v2 MUSA base supports TP with replicated KV caches only")
        default_width = model.draft_query_width if is_dflash2 else (1 if is_draft else speculative_tokens + 1)
        query_width = int(
            config.get(
                "decode_tokens_per_req", config.get("query_width", config.get("draft_query_width", default_width))
            )
        )
        if query_width <= 0 or (is_draft and not is_dflash2 and query_width != 1):
            raise ValueError("MTP drafts require single-token decode; target query width must be positive")
        if is_dflash2 and (not is_draft or query_width != model.draft_query_width):
            raise ValueError("DFlash2 requires a draft engine with the model's complete query block")
        config["query_width"] = query_width
        device_type = str(config["device"]).split(":", 1)[0]
        if device_type not in ("cpu", "musa"):
            raise ValueError("MUSA executor requires a CPU validation device or a MUSA device")
        if device_type == "musa":
            import torch_musa  # noqa: F401

        for name, group in (distributed_groups or {}).items():
            distributed.register_group(name, group, device=str(config["device"]))
        tp_size = int(config.get("tp_size", 1))
        if tp_size < 1:
            raise ValueError("tp_size must be positive")
        if tp_size > 1:
            group = distributed.tp_group(str(config["device"]))
            if group.size() != tp_size or group.rank() != int(config.get("tp_rank", 0)):
                raise ValueError("MUSA TP process group does not match the model configuration")
        self.model = model
        self._is_draft = is_draft
        if is_draft:
            config.update(n_layers=model.cfg.n_layers, layer_types=model.cfg.layer_types)
        self._graph_enabled = bool(config.get("enable_graph", False))
        self._graph_warmup_pending = False
        self._cache_binding: tuple[object, ...] | None = None
        self.executor = ModelExecutor.from_model(model, config, platform="musa")

    def bind_kv_caches(self, kv_caches: Sequence[object]) -> None:
        caches = normalize_layer_caches(kv_caches)
        binding = tuple(
            None
            if tensor is None
            else (tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device)
            for cache in caches
            for tensor in (cache.key, cache.value, cache.conv, cache.ssm)
        )
        self.executor.bind_kv_caches(caches)
        if self._graph_enabled and binding != self._cache_binding:
            self.reset_graphs()
        self._cache_binding = binding

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        del kv_page_size
        return False

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        if enabled:
            raise NotImplementedError("python_v2 MUSA base requires ready host batch metadata")

    def reset_graphs(self) -> None:
        self.executor.reset_graphs()
        self._graph_warmup_pending = False

    def warmup(self, inputs: ModelInput) -> None:
        self.executor.warmup(inputs)

    @torch.inference_mode()
    def execute(self, request: RuntimeInput) -> object:
        input_embedding = request.input_embedding
        if request.multimodal_inputs is not None:
            if not isinstance(request.multimodal_inputs, MultimodalInputs):
                raise TypeError("MUSA VLM requires prepared MultimodalInputs")
            if input_embedding is not None or request.multimodal_inputs.deepstack_input_embeds is not None:
                raise ValueError("Qwen3.5 VLM accepts one prepared embedding stream without DeepStack")
            input_embedding = request.multimodal_inputs.inputs_embeds
        if request.expert_load_data is not None or request.eplb_decode_token_mask is not None:
            raise NotImplementedError("python_v2 MUSA EPLB execution has not been migrated")
        if request.mtp_draft_step < 0 or (request.mtp_draft_step and not self._is_draft):
            raise ValueError("mtp_draft_step requires an MTP draft executor")
        if request.adapter_ids is None:
            if request.q_seq_lens is not None:
                raise ValueError("q_seq_lens requires adapter_ids")
        elif any(int(adapter_id) != 0 for adapter_id in request.adapter_ids):
            raise NotImplementedError("python_v2 MUSA LoRA execution has not been migrated")

        batch = _input_batch(request)
        if request.draft_load_event_index is not None and (
            request.layer_load_synchronizer is None
            or request.draft_load_event_index <= 0
            or request.draft_load_event_index + 1 != request.layer_load_synchronizer.size()
        ):
            raise ValueError("Host-load draft event must follow the target events")
        load_context = (
            _LayerLoadContext(
                request.layer_load_synchronizer,
                request.layers_per_event,
                None if self._is_draft else request.draft_load_event_index,
            )
            if request.layer_load_synchronizer is not None
            else None
        )
        if self._is_draft and load_context is not None:
            if request.draft_load_event_index is None:
                load_context.synchronize_all_layers()
            else:
                load_context.synchronize_event(request.draft_load_event_index)
            load_context = None
        model_input = ModelInput(
            input_ids=request.input_ids,
            positions=request.positions,
            input_batch=batch,
            input_embedding=input_embedding,
            metadata=_attention_metadata_view(request.metadata),
            dp_context=_dp_execution_context(request.metadata),
            layer_synchronizer=request.layer_synchronizer,
            layer_load_context=load_context,
        )
        if request.is_graph_warmup:
            warmup_output = self.executor.warmup_one(model_input)
            self._graph_warmup_pending = self._graph_enabled
            return warmup_output
        if self._graph_warmup_pending:
            self.executor.validate_graph_capture()
            self._graph_warmup_pending = False
        return self.executor.execute_model(model_input)


__all__ = ["MusaExecutor"]
