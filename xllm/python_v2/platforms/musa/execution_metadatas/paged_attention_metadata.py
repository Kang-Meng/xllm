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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


@dataclass(slots=True)
class PagedAttentionMetadata:
    caches: Mapping[int, tuple[torch.Tensor, torch.Tensor]]
    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    kv_seq_lens: torch.Tensor
    cu_seqlens: torch.Tensor
    query_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]
    max_query_len: int
    max_seq_len: int
    is_prefill: bool
    is_graph: bool = False
    schedulers: dict[tuple[object, ...], torch.Tensor] = field(default_factory=dict)

    def reset_step(self) -> None:
        self.schedulers.clear()


class PagedAttentionMetadataBuilder:
    metadata_type = PagedAttentionMetadata

    def __init__(
        self, layer_ids: Sequence[int], kv_heads: int, head_dim: int, max_model_len: int, *, query_width: int = 1
    ) -> None:
        self._query_width = query_width
        self._layer_ids = tuple(layer_ids)
        self._geometry = (kv_heads, head_dim)
        self._max_model_len = max_model_len
        self._max_blocks = 0
        self._caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PagedAttentionMetadataBuilder | None:
        config = merge_text_config(config)
        kinds = derive_layer_types(config)
        ids = tuple(i for i, kind in enumerate(kinds) if kind == "full_attention")
        if not ids:
            return None
        tp = int(config.get("tp_size", 1))
        heads = int(config.get("n_kv_heads", config.get("num_key_value_heads", 0)))
        query_heads = int(config.get("n_heads", config.get("num_attention_heads", 0)))
        dim = int(config.get("head_dim", int(config.get("hidden_size", 0)) // max(query_heads, 1)))
        if tp <= 0 or heads <= 0 or dim <= 0 or (heads >= tp and heads % tp) or (heads < tp and tp % heads):
            raise ValueError("Invalid MUSA paged attention head geometry")
        maximum = int(config.get("max_model_len", config.get("max_position_embeddings", 262144)))
        if maximum <= 0:
            raise ValueError("max_model_len must be positive")
        return cls(ids, max(1, heads // tp), dim, maximum, query_width=int(config.get("query_width", 1)))

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        normalized = normalize_layer_caches(caches)
        bound: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        shape = None
        for layer in self._layer_ids:
            if layer >= len(normalized):
                raise ValueError(f"Paged attention cache is missing for layer {layer}")
            key, value = normalized[layer].key, normalized[layer].value
            if key is None or value is None or key.ndim != 4 or key.shape != value.shape:
                raise ValueError("Paged attention requires matching [pages, page_size, kv_heads, head_dim] caches")
            if key.shape[2:] != self._geometry or min(key.shape[:2]) <= 0:
                raise ValueError("Paged attention cache geometry disagrees with the model")
            if (
                key.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
                or key.dtype != value.dtype
                or key.device != value.device
            ):
                raise ValueError("MUSA paged K/V caches must share a supported dtype and device")
            if shape is not None and tuple(key.shape) != shape:
                raise ValueError("Paged attention layers have inconsistent cache shapes")
            shape = tuple(key.shape)
            bound[layer] = key, value
        self._caches = bound
        self._max_blocks = (self._max_model_len + shape[1] - 1) // shape[1]

    def build(self, input_batch: InputBatch, metadata: object | None) -> PagedAttentionMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("Paged attention requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("Paged attention caches must be bound before execution")
        device = input_batch.input_ids.device
        if any(key.device != device for key, _ in self._caches.values()):
            raise ValueError("Paged attention cache device disagrees with the input")
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        widths = (input_batch.num_tokens,) if dummy else input_batch.num_scheduled_tokens
        if not widths or any(width <= 0 for width in widths):
            raise ValueError("Paged attention requires nonempty queries")
        lengths = metadata.kv_seq_lens_host_values
        if lengths is None:
            lengths = (
                widths
                if dummy
                else tuple(
                    computed + scheduled
                    for computed, scheduled in zip(input_batch.num_computed_tokens, widths, strict=True)
                )
            )
        if len(lengths) != len(widths) or any(
            kv < query or kv > self._max_model_len for kv, query in zip(lengths, widths)
        ):
            raise ValueError("KV lengths must contain each complete query and fit max_model_len")
        block_table = metadata.block_table
        if block_table is not None and (block_table.ndim != 2 or block_table.shape[0] != len(widths)):
            raise ValueError("Paged attention block table must have one row per query")
        if block_table is not None:
            page_size = next(iter(self._caches.values()))[0].shape[1]
            if max(lengths) > block_table.shape[1] * page_size:
                raise ValueError("Paged attention block table does not cover the KV lengths")
        if block_table is None and lengths != widths:
            raise ValueError("Cached-prefix attention requires a block table")
        if metadata.slot_mapping.device != device or metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError("Paged attention cache slots must use integer tensors on the input device")
        for tensor in (metadata.kv_seq_lens, metadata.q_cu_seq_lens, block_table):
            if tensor is not None and (tensor.device != device or tensor.dtype not in (torch.int32, torch.int64)):
                raise ValueError("Paged attention indices must use integer tensors on the input device")
        if metadata.slot_mapping.shape != (input_batch.num_tokens,):
            raise ValueError("Paged attention requires one cache slot per token")
        kv = metadata.kv_seq_lens
        if kv is None:
            kv = torch.tensor(lengths, dtype=torch.int32, device=device)
        if kv.shape != (len(widths),):
            raise ValueError("Paged attention requires one KV length per query")
        cu = metadata.q_cu_seq_lens
        boundaries = (0, input_batch.num_tokens) if dummy else input_batch.query_start_loc
        if cu is None:
            cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
        if cu.shape != (len(widths) + 1,):
            raise ValueError("Paged attention cumulative query boundaries have invalid shape")
        return PagedAttentionMetadata(
            self._caches,
            metadata.slot_mapping.to(torch.int32).contiguous(),
            None if block_table is None else block_table.to(torch.int32).contiguous(),
            kv.to(torch.int32).contiguous(),
            cu.to(torch.int32).contiguous(),
            tuple(widths),
            tuple(lengths),
            max(widths),
            max(lengths),
            not metadata.is_spec_verify
            and (metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)),
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> PagedAttentionMetadata:
        current = self.build(input_batch, metadata)
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        width = self._query_width
        if current.is_prefill or (not dummy and any(query != width for query in current.query_lengths)):
            raise NotImplementedError("MUSA decode graphs require fixed-width queries")
        if current.block_table is None:
            raise ValueError("Paged decode graph requires a block table")
        rows, device = input_batch.num_tokens_after_padding, input_batch.input_ids.device
        if rows % width:
            raise ValueError("Paged attention graph capacities must contain complete queries")
        requests = rows // width
        return PagedAttentionMetadata(
            self._caches,
            torch.full((rows,), -1, dtype=torch.int32, device=device),
            torch.zeros(requests, self._max_blocks, dtype=torch.int32, device=device),
            torch.full((requests,), width, dtype=torch.int32, device=device),
            torch.arange(requests + 1, dtype=torch.int32, device=device) * width,
            (width,) * requests,
            (width,) * requests,
            width,
            self._max_model_len,
            False,
            True,
        )

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        if not isinstance(persistent_metadata, PagedAttentionMetadata) or not persistent_metadata.is_graph:
            raise TypeError("Paged attention received invalid graph metadata")
        current = self.build(input_batch, metadata)
        rows = persistent_metadata.slot_mapping.numel()
        dummy = input_batch.is_dummy and input_batch.num_reqs == 0
        if current.is_prefill or (
            not dummy and current.query_lengths != (self._query_width,) * len(current.query_lengths)
        ):
            raise ValueError("Prefill cannot update a decode graph")
        if input_batch.num_tokens_after_padding != rows or current.block_table is None:
            raise ValueError("Paged attention graph capacity or block-table availability changed")
        if current.block_table.shape[1] > self._max_blocks:
            raise ValueError("Paged attention block table exceeds graph capacity")
        requests = current.block_table.shape[0]
        persistent_metadata.block_table[requests:].zero_()
        persistent_metadata.block_table[:requests, : current.block_table.shape[1]].copy_(current.block_table)
        persistent_metadata.slot_mapping.fill_(-1)
        persistent_metadata.slot_mapping[: input_batch.num_tokens].copy_(current.slot_mapping)
        persistent_metadata.kv_seq_lens.fill_(self._query_width)
        persistent_metadata.kv_seq_lens[:requests].copy_(
            torch.full_like(current.kv_seq_lens, self._query_width) if dummy else current.kv_seq_lens
        )
