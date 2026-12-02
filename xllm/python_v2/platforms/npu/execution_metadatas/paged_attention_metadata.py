# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Execution metadata for NPU paged attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.ops.cache import LayerCache, normalize_layer_caches
from xllm.python_v2.utils.utils import merge_text_config

from ..attention_metadata_view import AttentionMetadataView


def _causal_mask(device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(2048, 2048, dtype=torch.int8, device=device), diagonal=1)


@dataclass(frozen=True, slots=True)
class PagedAttentionMetadata:
    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    caches: Mapping[int, tuple[torch.Tensor, torch.Tensor]]
    actual_seq_lengths: Sequence[int]
    actual_seq_lengths_kv: Sequence[int]
    query_widths: Sequence[int]
    is_prefill: bool
    is_spec_verify: bool
    causal_mask: torch.Tensor
    graph: PagedAttentionGraphMetadata | None = None


@dataclass
class PagedAttentionGraphMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    actual_seq_lengths: tuple[int, ...]
    actual_seq_lengths_kv: tuple[int, ...]
    query_width: int


class PagedAttentionMetadataBuilder:
    """Validate request facts and bind target-layer K/V caches."""

    metadata_type = PagedAttentionMetadata

    def __init__(
        self,
        layer_ids: Sequence[int],
        *,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        max_model_len: int,
    ) -> None:
        self._layer_ids = tuple(layer_ids)
        self._num_kv_heads = num_kv_heads
        self._head_dim = head_dim
        self._dtype = dtype
        self._max_model_len = max_model_len
        self._max_blocks_per_sequence = 0
        self._caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PagedAttentionMetadataBuilder | None:
        normalized = merge_text_config(config)
        num_layers = int(normalized.get("n_layers", normalized.get("num_hidden_layers", 0)))
        layer_types_value = normalized.get("layer_types")
        if (
            layer_types_value is not None
            and isinstance(layer_types_value, Sequence)
            and not isinstance(layer_types_value, (str, bytes))
        ):
            layer_types = tuple(str(value) for value in layer_types_value)
        else:
            interval = int(normalized.get("full_attention_interval", 4))
            layer_types = tuple(
                "full_attention" if (layer_id + 1) % interval == 0 else "linear_attention"
                for layer_id in range(num_layers)
            )
        if len(layer_types) != num_layers:
            raise ValueError("Paged attention layer_types must contain one entry per layer")
        layer_ids = tuple(layer_id for layer_id, kind in enumerate(layer_types) if kind == "full_attention")
        if not layer_ids:
            return None
        tp_size = int(normalized.get("tp_size", 1))
        n_kv_heads = int(normalized.get("n_kv_heads", normalized.get("num_key_value_heads", 0)))
        head_dim = int(normalized.get("head_dim", 0))
        if tp_size <= 0 or n_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("Paged attention TP size, KV heads, and head_dim must be positive")
        if n_kv_heads >= tp_size:
            if n_kv_heads % tp_size:
                raise ValueError("Paged attention KV heads must be divisible by tp_size")
            local_kv_heads = n_kv_heads // tp_size
        else:
            if tp_size % n_kv_heads:
                raise ValueError("Paged attention tp_size must be divisible by replicated KV heads")
            local_kv_heads = 1
        dtype_value = normalized.get("dtype") or normalized.get("torch_dtype") or "bfloat16"
        dtype = dtype_value if isinstance(dtype_value, torch.dtype) else getattr(torch, str(dtype_value), None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unknown paged attention dtype: {dtype_value!r}")
        max_model_len = int(normalized.get("max_model_len", normalized.get("max_position_embeddings", 0)))
        if max_model_len <= 0:
            raise ValueError("Paged attention requires a positive max model length")
        return cls(
            layer_ids,
            num_kv_heads=local_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            max_model_len=max_model_len,
        )

    def bind_kv_caches(self, caches: Sequence[LayerCache | tuple[torch.Tensor | None, ...]]) -> None:
        normalized = normalize_layer_caches(caches)
        bound: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        page_shape: tuple[int, int, int, int] | None = None
        for layer_id in self._layer_ids:
            if layer_id >= len(normalized):
                raise ValueError(f"paged attention cache is missing for layer {layer_id}")
            cache = normalized[layer_id]
            if cache.key is None or cache.value is None:
                raise ValueError(f"paged attention K/V cache is missing for layer {layer_id}")
            if cache.key.ndim != 4 or cache.key.shape != cache.value.shape:
                raise ValueError("Paged attention caches require [pages, page_size, kv_heads, head_dim]")
            if cache.key.shape[2:] != (self._num_kv_heads, self._head_dim):
                raise ValueError("Paged attention cache geometry does not match the model")
            if cache.key.dtype != self._dtype or cache.value.dtype != self._dtype:
                raise ValueError("Paged attention cache dtype does not match the model")
            if cache.key.device != cache.value.device:
                raise ValueError("Paged attention cache tensors are on different devices")
            if page_shape is None:
                page_shape = tuple(cache.key.shape)
            elif page_shape != tuple(cache.key.shape):
                raise ValueError("Paged attention layers use inconsistent cache geometry")
            bound[layer_id] = (cache.key, cache.value)
        self._caches = bound
        self._max_blocks_per_sequence = (self._max_model_len + page_shape[1] - 1) // page_shape[1]

    def build(self, input_batch: InputBatch, metadata: object | None) -> PagedAttentionMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("Paged attention requires AttentionMetadataView")
        if not self._caches:
            raise ValueError("Paged attention caches have not been bound")
        device = input_batch.input_ids.device
        dummy_layout = input_batch.is_dummy and input_batch.num_reqs == 0
        query_lengths = (
            (input_batch.num_tokens,)
            if dummy_layout
            else tuple(int(value) for value in input_batch.num_scheduled_tokens)
        )
        query_ends = (input_batch.num_tokens,) if dummy_layout else tuple(input_batch.query_start_loc[1:])

        block_table = metadata.block_table
        page_size: int | None = None
        page_count: int | None = None
        if block_table is not None:
            block_table = block_table.to(torch.int32)

        kv_lengths_tensor = metadata.kv_seq_lens
        if kv_lengths_tensor is None:
            kv_lengths = query_lengths
        else:
            kv_lengths = metadata.kv_seq_lens_host_values
            if kv_lengths is None:
                if dummy_layout:
                    kv_lengths = query_lengths
                elif device.type != "cpu":
                    raise ValueError("NPU paged attention metadata requires host KV lengths")
                else:
                    kv_lengths = tuple(int(value) for value in kv_lengths_tensor.tolist())
            if len(kv_lengths) != len(query_lengths):
                raise ValueError("Paged attention requires one KV length per query sequence")
            if any(kv < query for kv, query in zip(kv_lengths, query_lengths)):
                raise ValueError("KV length must contain the complete query block")
        if block_table is None and any(kv != query for kv, query in zip(kv_lengths, query_lengths)):
            raise ValueError("Paged attention cached-prefix requires a block table")

        first_key_cache = next(iter(self._caches.values()))[0]
        page_count, page_size = first_key_cache.shape[:2]
        slots = metadata.slot_mapping_host_values
        if slots is None and device.type == "cpu":
            slots = tuple(int(value) for value in metadata.slot_mapping.tolist())
        if slots is not None:
            minimum_slot = -1 if dummy_layout else 0
            valid_slots = tuple(slot for slot in slots if slot >= 0)
            if any(slot < minimum_slot or slot >= page_count * page_size for slot in slots) or len(valid_slots) != len(
                set(valid_slots)
            ):
                raise ValueError("Paged attention query slots must be unique and within cache capacity")
        if block_table is not None:
            block_rows = metadata.block_table_host_values
            if block_rows is None and device.type == "cpu":
                block_rows = tuple(tuple(int(value) for value in row) for row in block_table.tolist())
            request_starts = (0,) if dummy_layout else input_batch.query_start_loc[:-1]
            for request, (start, query_width, kv_length) in enumerate(zip(request_starts, query_lengths, kv_lengths)):
                pages_needed = (kv_length + page_size - 1) // page_size
                if pages_needed > block_table.shape[1]:
                    raise ValueError("Paged attention KV length exceeds the block table")
                if block_rows is None:
                    continue
                page_ids = block_rows[request][:pages_needed]
                if any(page < 0 or page >= page_count for page in page_ids):
                    raise ValueError("Paged attention block table references an invalid cache page")
                expected_slots = tuple(
                    page_ids[position // page_size] * page_size + position % page_size
                    for position in range(kv_length - query_width, kv_length)
                )
                if not dummy_layout and slots is not None and slots[start : start + query_width] != expected_slots:
                    raise ValueError("Paged attention query slots disagree with block table and KV lengths")

        # FIA's non-paged TND path consumes cumulative KV boundaries; paged paths consume per-sequence lengths.
        actual_seq_lengths_kv = query_ends if block_table is None else kv_lengths
        return PagedAttentionMetadata(
            slot_mapping=metadata.slot_mapping,
            block_table=block_table,
            caches=self._caches,
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            query_widths=query_lengths,
            is_prefill=metadata.is_prefill or any(input_batch.is_prefilling),
            is_spec_verify=metadata.is_spec_verify,
            causal_mask=_causal_mask(device),
        )

    def allocate_persistent(
        self,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> PagedAttentionMetadata:
        current = self.build(input_batch, metadata)
        if current.is_prefill:
            raise NotImplementedError("Paged attention ACL Graph supports decode only")
        if current.block_table is None:
            raise ValueError("Paged attention graph decode requires a block table")
        query_widths = tuple(current.query_widths)
        if not query_widths or len(set(query_widths)) != 1:
            raise ValueError("Paged attention graph requires one uniform query width")
        query_width = query_widths[0]
        if input_batch.num_tokens_after_padding % query_width:
            raise ValueError("Paged attention graph token capacity must contain complete query blocks")
        request_capacity = input_batch.num_tokens_after_padding // query_width
        if request_capacity < input_batch.num_reqs:
            raise ValueError("Paged attention graph capacity must cover every real request")
        block_table = torch.zeros(
            (request_capacity, self._max_blocks_per_sequence),
            dtype=torch.int32,
            device=input_batch.input_ids.device,
        )
        block_table[: input_batch.num_reqs, : current.block_table.shape[1]].copy_(current.block_table)
        slot_mapping = torch.full(
            (input_batch.num_tokens_after_padding,),
            -1,
            dtype=torch.int32,
            device=input_batch.input_ids.device,
        )
        slot_mapping[: input_batch.num_tokens].copy_(current.slot_mapping)
        graph = PagedAttentionGraphMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            actual_seq_lengths=tuple((index + 1) * query_width for index in range(request_capacity)),
            actual_seq_lengths_kv=tuple(current.actual_seq_lengths_kv)
            + (query_width,) * (request_capacity - input_batch.num_reqs),
            query_width=query_width,
        )
        return replace(current, graph=graph)

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> None:
        if not isinstance(persistent_metadata, PagedAttentionMetadata):
            raise TypeError("Paged attention graph received invalid persistent metadata")
        graph = persistent_metadata.graph
        if graph is None:
            raise TypeError("Paged attention metadata was not graph-compatible")
        current = self.build(input_batch, metadata)
        if current.is_prefill:
            raise NotImplementedError("Paged attention ACL Graph supports decode only")
        if current.block_table is None:
            raise ValueError("Paged attention graph decode requires a block table")
        query_widths = tuple(current.query_widths)
        if query_widths != (graph.query_width,) * len(query_widths):
            raise ValueError("Paged attention graph query width changed after capture")
        request_capacity = graph.block_table.shape[0]
        if input_batch.num_tokens_after_padding != request_capacity * graph.query_width:
            raise ValueError("Paged attention graph token capacity changed after capture")
        if input_batch.num_reqs > request_capacity:
            raise ValueError("Paged attention graph request count exceeds captured capacity")
        if current.block_table.shape[1] > graph.block_table.shape[1]:
            raise ValueError("Paged attention graph block-table width changed after capture")
        graph.block_table.zero_()
        graph.block_table[: input_batch.num_reqs, : current.block_table.shape[1]].copy_(current.block_table)
        graph.slot_mapping.fill_(-1)
        graph.slot_mapping[: input_batch.num_tokens].copy_(current.slot_mapping)
        graph.actual_seq_lengths = tuple((index + 1) * graph.query_width for index in range(request_capacity))
        graph.actual_seq_lengths_kv = tuple(current.actual_seq_lengths_kv) + (graph.query_width,) * (
            request_capacity - input_batch.num_reqs
        )
