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

from typing import Protocol

import torch
import torch.nn.functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context, wait_for_layer_load
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadata,
)
from xllm.python_v2.platforms.musa.ops.attention import fa3_kernels as kernels
from xllm.python_v2.platforms.musa.ops.cache import reshape_paged_cache


class AttentionParameters(Protocol):
    layer_id: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float
    causal: bool


class PagedFA3Kernel:
    def execute(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: AttentionParameters) -> torch.Tensor:
        metadata = get_execution_context(PagedAttentionMetadata)
        if metadata is None:
            raise RuntimeError("Paged attention metadata is unavailable")
        return self._execute(q, k, v, layer, metadata)

    def _execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        window: tuple[int, int] = (-1, -1),
    ) -> torch.Tensor:
        key_cache, value_cache = metadata.caches[layer.layer_id]
        q = q.view(-1, layer.num_heads, layer.head_dim)
        k, v = (part.view(-1, layer.num_kv_heads, layer.head_dim) for part in (k, v))
        reshape_paged_cache(metadata.slot_mapping, k, v, key_cache, value_cache)
        if q.device.type == "cpu":
            return self._execute_cpu(q, k, v, key_cache, value_cache, layer, metadata, window)
        geometry = (layer.num_heads, layer.num_kv_heads, layer.head_dim, key_cache.dtype, layer.causal, window)
        if not metadata.is_prefill and metadata.max_query_len == 1 and layer.causal and window == (-1, -1):
            scheduler = None
            # A captured scheduler cannot be recomputed as live KV lengths grow.
            if not metadata.is_graph and metadata.max_seq_len > 512:
                if geometry not in metadata.schedulers:
                    metadata.schedulers[geometry] = kernels.prepare_paged_decode_scheduler(
                        q,
                        metadata.kv_seq_lens,
                        metadata.max_seq_len,
                        layer.num_kv_heads,
                        key_cache.shape[1],
                        kv_dtype=key_cache.dtype,
                    )
                scheduler = metadata.schedulers[geometry]
            if metadata.block_table is None:
                raise ValueError("Paged decode requires a block table")
            output = kernels.paged_decode_attention(
                q, key_cache, value_cache, metadata.kv_seq_lens, metadata.block_table, layer.scale, scheduler
            )
        elif not metadata.is_graph and metadata.kv_lengths == metadata.query_lengths and key_cache.dtype == q.dtype:
            output = kernels.packed_prefill_attention(
                q, k, v, metadata.cu_seqlens, metadata.max_query_len, layer.scale, layer.causal, window
            )
        else:
            if metadata.block_table is None:
                raise ValueError("Cached-prefix attention requires a block table")
            if not metadata.is_graph and geometry not in metadata.schedulers:
                metadata.schedulers[geometry] = kernels.prepare_paged_prefill_scheduler(
                    q,
                    metadata.kv_seq_lens,
                    metadata.cu_seqlens,
                    metadata.max_query_len,
                    metadata.max_seq_len,
                    layer.num_kv_heads,
                    key_cache.shape[1],
                    layer.causal,
                    window,
                    kv_dtype=key_cache.dtype,
                )
            output = kernels.paged_prefill_attention(
                q,
                key_cache,
                value_cache,
                metadata.kv_seq_lens,
                metadata.block_table,
                metadata.cu_seqlens,
                metadata.max_query_len,
                layer.scale,
                layer.causal,
                None if metadata.is_graph else metadata.schedulers[geometry],
                window,
                num_splits=1 if metadata.is_graph else 0,
            )
        return output.reshape(-1, layer.num_heads * layer.head_dim)

    @staticmethod
    def _execute_cpu(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        window: tuple[int, int],
    ) -> torch.Tensor:
        outputs = []
        start = 0
        for request, (width, length) in enumerate(zip(metadata.query_lengths, metadata.kv_lengths, strict=True)):
            if metadata.block_table is None:
                keys, values = k[start : start + width], v[start : start + width]
            else:
                pages = metadata.block_table[request, : (length + key_cache.shape[1] - 1) // key_cache.shape[1]].long()
                keys = key_cache.index_select(0, pages).flatten(0, 1)[:length].to(q.dtype)
                values = value_cache.index_select(0, pages).flatten(0, 1)[:length].to(q.dtype)
            repeats = layer.num_heads // layer.num_kv_heads
            keys = keys.repeat_interleave(repeats, dim=1).transpose(0, 1)
            values = values.repeat_interleave(repeats, dim=1).transpose(0, 1)
            query_positions = torch.arange(width)[:, None] + length - width
            key_positions = torch.arange(length)[None, :]
            visible = torch.ones((width, length), dtype=torch.bool)
            if layer.causal:
                visible &= key_positions <= query_positions
            if window[0] >= 0:
                visible &= key_positions >= query_positions - window[0]
            if window[1] >= 0:
                visible &= key_positions <= query_positions + window[1]
            output = F.scaled_dot_product_attention(
                q[start : start + width].transpose(0, 1),
                keys,
                values,
                attn_mask=visible,
                scale=layer.scale,
            )
            outputs.append(output.transpose(0, 1))
            start += width
        return torch.cat(outputs).reshape(-1, layer.num_heads * layer.head_dim)


class PlannedPagedFA3Kernel(PagedFA3Kernel):
    def execute(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: AttentionParameters) -> torch.Tensor:
        wait_for_layer_load(layer.layer_id)
        metadata = get_execution_context(PlannedPagedAttentionMetadata)
        if metadata is None:
            raise RuntimeError("DFlash paged attention metadata is unavailable")
        window = getattr(layer, "attention_window", None) or (-1, -1)
        return self._execute(q, k, v, layer, metadata, window)
