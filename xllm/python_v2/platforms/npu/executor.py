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

"""NPU implementation of the platform-neutral python_v2 runtime entry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.model_executor.runtime_input import RuntimeInput
from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.ops.distributed import communication as v2_distributed


def _optional(value: object) -> object | None:
    return None if value is None else value


def _host_values(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    return tuple(int(item) for item in value)  # type: ignore[union-attr]


def _attention_metadata_view(metadata: object) -> AttentionMetadataView:
    """Translate the C++ Python metadata view into NPU execution semantics."""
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
    num_tokens = int(metadata.slot_mapping.numel())
    slot_mapping_host = _host_values(getattr(metadata, "new_cache_slots_host_values", None))
    if slot_mapping_host is not None and len(slot_mapping_host) != num_tokens:
        slot_mapping_host = None
    kv_seq_lens_host = _host_values(getattr(metadata, "kv_seq_lens_host_values", None))
    kv_seq_lens = _optional(getattr(metadata, "kv_seq_lens", None))
    if kv_seq_lens_host is not None and kv_seq_lens is not None and len(kv_seq_lens_host) != kv_seq_lens.numel():
        kv_seq_lens_host = None
    q_cu_seq_lens_host = _host_values(getattr(metadata, "q_cu_seq_lens_host_values", None))
    q_cu_seq_lens = _optional(getattr(metadata, "q_cu_seq_lens", None))
    if q_cu_seq_lens_host is not None and q_cu_seq_lens is not None:
        if len(q_cu_seq_lens_host) != q_cu_seq_lens.numel():
            q_cu_seq_lens_host = None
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
        num_tokens_after_padding=num_tokens,
        is_dummy=bool(getattr(request.metadata, "is_dummy", False)),
        sampling=request.sampling_input,
    )


def _layer_cache(cache: object) -> LayerCache:
    if isinstance(cache, LayerCache):
        return cache
    if not isinstance(cache, tuple) or len(cache) < 5:
        raise TypeError("The C++ KV cache tuple must contain key/value/conv/ssm slots")
    key, value, _, conv, ssm = cache[:5]
    return LayerCache(
        key=None if key is None or getattr(key, "numel", lambda: 0)() == 0 else key,
        value=None if value is None or getattr(value, "numel", lambda: 0)() == 0 else value,
        conv=None if conv is None or getattr(conv, "numel", lambda: 0)() == 0 else conv,
        ssm=None if ssm is None or getattr(ssm, "numel", lambda: 0)() == 0 else ssm,
    )


def _query_width(config: dict[str, object]) -> int:
    """Resolve the fixed execution query width from the runtime contract."""
    explicit = config.get("decode_tokens_per_req", config.get("query_width", config.get("draft_query_width")))
    if explicit is not None:
        width = int(explicit)
        if width <= 0:
            raise ValueError("query_width must be positive")
        return width

    num_speculative_tokens = int(config.get("num_speculative_tokens", 0) or 0)
    model_type = str(config.get("model_type", "")).lower()
    if bool(config.get("is_draft_engine", False)):
        if "dspark" in model_type:
            return max(num_speculative_tokens, 1)
        if "dflash" in model_type:
            return num_speculative_tokens + 1
        return 1
    return num_speculative_tokens + 1


class NpuExecutor:
    """Parse C++ NPU views and execute the existing python_v2 NPU pipeline."""

    def __init__(
        self,
        model: nn.Module,
        config: dict[str, object],
        max_seqs_per_batch: int,
        acl_graph_decode_batch_size_limit: int | None = None,
        *,
        distributed_groups: Mapping[str, object] | None = None,
    ) -> None:
        config = dict(config)
        config.setdefault("max_seqs_per_batch", int(max_seqs_per_batch))
        if acl_graph_decode_batch_size_limit is not None:
            config.setdefault(
                "acl_graph_decode_batch_size_limit",
                int(acl_graph_decode_batch_size_limit),
            )
        config.setdefault("query_width", _query_width(config))
        self._enable_graph = bool(config.get("enable_graph", False))
        for name, group in (distributed_groups or {}).items():
            v2_distributed.register_group(name, group)
        self.model = model
        self.executor = ModelExecutor.from_model(model, config)
        self._graph_warmup_pending = False

    def bind_kv_caches(self, kv_caches: Sequence[object]) -> None:
        self.executor.bind_kv_caches([_layer_cache(cache) for cache in kv_caches])

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        del kv_page_size
        return False

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        del enabled

    def reset_graphs(self) -> None:
        self.executor.reset_graphs()

    def warmup(self, inputs: ModelInput) -> None:
        self.executor.warmup(inputs)

    @torch.inference_mode()
    def execute(self, request: RuntimeInput) -> object:
        if request.multimodal_inputs is not None:
            raise NotImplementedError("python_v2 executor does not support multimodal inputs")
        if request.adapter_ids is None:
            if request.q_seq_lens is not None:
                raise ValueError("q_seq_lens requires adapter_ids")
        elif any(int(adapter_id) != 0 for adapter_id in request.adapter_ids):
            raise NotImplementedError("python_v2 executor does not support LoRA routing")

        batch = _input_batch(request)
        model_input = ModelInput(
            input_ids=request.input_ids,
            positions=request.positions,
            input_batch=batch,
            input_embedding=request.input_embedding,
            metadata=_attention_metadata_view(request.metadata),
            dp_context=_dp_execution_context(request.metadata),
            layer_synchronizer=request.layer_synchronizer,
        )
        if request.is_graph_warmup:
            if not self._enable_graph:
                return self.executor.execute_model(model_input)
            warmup_output = self.executor.warmup_one(model_input)
            self._graph_warmup_pending = True
            return warmup_output
        if self._graph_warmup_pending:
            self.executor.validate_graph_capture()
            self._graph_warmup_pending = False
        return self.executor.execute_model(model_input)


__all__ = ["NpuExecutor"]
