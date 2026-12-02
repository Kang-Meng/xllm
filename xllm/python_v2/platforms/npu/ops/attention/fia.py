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

"""NPU paged FIA attention for full, causal and windowed policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch

from xllm.python_v2.model_executor.forward_context import (
    get_execution_context,
    get_graph_capture_context,
    wait_for_layer_load,
)
from xllm.python_v2.platforms.npu.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadata,
    SlidingWindowAttentionPlan,
)
from xllm.python_v2.platforms.npu.runners.acl_graph import graph_entry_resource, register_graph_task

from .. import cache as cache_ops

_SPARSE_MODE_NONE = 0
_SPARSE_MODE_RIGHT_DOWN_CAUSAL = 3


class AttentionParameters(Protocol):
    layer_id: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float
    causal: bool
    attention_window: tuple[int, int] | None


class PagedFIAKernel:
    """Execute NPU paged FIA in eager mode or as independently updatable graph tasks."""

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionParameters,
    ) -> torch.Tensor:
        wait_for_layer_load(layer.layer_id)

        graph_output = self._execute_graph_attention(q, k, v, layer)
        if graph_output is not None:
            return graph_output

        metadata = get_execution_context(PlannedPagedAttentionMetadata)
        if metadata is not None:
            return self._execute_with_attention_plan(q, k, v, layer, metadata)

        metadata = get_execution_context(PagedAttentionMetadata)
        if metadata is not None:
            return self._execute_with_paged_metadata(q, k, v, layer, metadata)

        raise RuntimeError("A paged FIA attention metadata is required")

    def _execute_graph_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionParameters,
    ) -> torch.Tensor | None:
        planned = get_execution_context(PlannedPagedAttentionMetadata)
        if planned is not None and planned.graph is not None and layer.attention_window is None:
            if get_graph_capture_context() is None:
                raise RuntimeError("Paged FIA graph task requires capture metadata")
            key_cache, value_cache = self.write_planned_kv_cache(
                k,
                v,
                layer,
                planned,
                slot_mapping=planned.graph.slot_mapping,
            )
            return self._full_planned_graph_attention(q, key_cache, value_cache, layer, planned)

        metadata = get_execution_context(PagedAttentionMetadata)
        if metadata is None or metadata.graph is None or metadata.is_prefill:
            return None
        if get_graph_capture_context() is None:
            raise RuntimeError("Paged FIA graph task requires capture metadata")
        _, _, key_cache, value_cache = self.write_paged_kv_cache(
            k,
            v,
            layer,
            metadata,
            slot_mapping=metadata.graph.slot_mapping,
        )
        return self._full_target_graph_attention(q, key_cache, value_cache, layer, metadata)

    def _execute_with_attention_plan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionParameters,
        metadata: PlannedPagedAttentionMetadata,
    ) -> torch.Tensor:
        if not metadata.plan.requests:
            return q.new_empty((0, layer.num_heads * layer.head_dim))
        key_cache, value_cache = self.write_planned_kv_cache(k, v, layer, metadata)
        if q.device.type not in ("npu", "privateuseone"):
            raise RuntimeError("Paged FIA attention requires an NPU device")
        if layer.attention_window is None:
            return self._execute_full_attention_from_plan(q, key_cache, value_cache, layer, metadata)
        plan = metadata.plan.windows[layer.layer_id] if metadata.plan.windows is not None else None
        if plan is None:
            raise RuntimeError("Planned paged attention eager window plan is missing")
        return self._execute_window_attention_from_plan(q, key_cache, value_cache, layer, plan)

    def write_planned_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: AttentionParameters,
        metadata: PlannedPagedAttentionMetadata,
        slot_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = metadata.kv_caches[layer.layer_id]
        slots = metadata.input_metadata.slot_mapping if slot_mapping is None else slot_mapping
        cache_ops.reshape_paged_cache(slots, k, v, key_cache, value_cache)
        return key_cache, value_cache

    def _execute_full_attention_from_plan(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        layer: AttentionParameters,
        metadata: PlannedPagedAttentionMetadata,
    ) -> torch.Tensor:
        """Execute full draft attention with one FIA call for the whole batch."""
        block_table = metadata.input_metadata.block_table
        if block_table is None:
            raise RuntimeError("Paged attention requires a block table")
        page_size = key_cache.shape[1]
        output = self._launch_fia(
            query,
            key_cache.view(key_cache.shape[0], page_size, -1),
            value_cache.view(value_cache.shape[0], page_size, -1),
            num_heads=layer.num_heads,
            num_kv_heads=layer.num_kv_heads,
            scale=layer.scale,
            block_table=block_table,
            block_size=page_size,
            actual_seq_lengths=tuple(plan.end for plan in metadata.plan.requests),
            actual_seq_lengths_kv=tuple(plan.kv_length for plan in metadata.plan.requests),
            causal_mask=None,
            causal=layer.causal,
        )
        return output.reshape(query.shape[0], layer.num_heads * layer.head_dim)

    def _execute_window_attention_from_plan(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        layer: AttentionParameters,
        plan: SlidingWindowAttentionPlan,
    ) -> torch.Tensor:
        """Execute one batched FIA call from a builder-owned window plan."""
        requests, width = plan.visible.shape[:2]
        if query.shape[0] != requests * width:
            raise ValueError("Planned paged attention window plan does not match the query rows")
        flat_keys = key_cache.view(-1, layer.num_kv_heads, layer.head_dim)
        flat_values = value_cache.view(-1, layer.num_kv_heads, layer.head_dim)
        keys = flat_keys.index_select(0, plan.slot_indices.reshape(-1)).view(
            requests,
            plan.capacity,
            layer.num_kv_heads,
            layer.head_dim,
        )
        values = flat_values.index_select(0, plan.slot_indices.reshape(-1)).view(
            requests,
            plan.capacity,
            layer.num_kv_heads,
            layer.head_dim,
        )
        keys.masked_fill_(~plan.valid[..., None, None], 0)
        values.masked_fill_(~plan.valid[..., None, None], 0)
        output, _ = torch.ops.npu.npu_fused_infer_attention_score(
            query.view(requests, width, layer.num_heads, layer.head_dim),
            keys,
            values,
            atten_mask=(~plan.visible)[:, None, :, :].contiguous(),
            num_heads=layer.num_heads,
            num_key_value_heads=layer.num_kv_heads,
            input_layout="BSND",
            scale=layer.scale,
            sparse_mode=_SPARSE_MODE_NONE,
            softmax_lse_flag=False,
        )
        return output.reshape(query.shape[0], layer.num_heads * layer.head_dim)

    def _supports_fia_v2(self) -> bool:
        return hasattr(torch.ops.npu, "npu_fused_infer_attention_score_v2")

    def _launch_fia(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        num_heads: int,
        num_kv_heads: int,
        scale: float,
        block_table: torch.Tensor | None,
        block_size: int | None,
        actual_seq_lengths: Sequence[int],
        actual_seq_lengths_kv: Sequence[int],
        causal_mask: torch.Tensor | None,
        causal: bool = False,
    ) -> torch.Tensor:
        sparse_mode = _SPARSE_MODE_RIGHT_DOWN_CAUSAL if causal_mask is not None or causal else _SPARSE_MODE_NONE
        kwargs = {
            "pse_shift": None,
            "atten_mask": causal_mask,
            "actual_seq_lengths": actual_seq_lengths,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
            "num_heads": num_heads,
            "scale": scale,
            "input_layout": "TND",
            "num_key_value_heads": num_kv_heads,
            "sparse_mode": sparse_mode,
            "softmax_lse_flag": False,
        }
        if block_table is not None:
            kwargs["block_table"] = block_table
            kwargs["block_size"] = block_size
        output, _ = torch.ops.npu.npu_fused_infer_attention_score(query, key, value, **kwargs)
        return output

    def _execute_with_paged_metadata(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
    ) -> torch.Tensor:
        """Execute full target attention over paged KV."""
        num_tokens = query.shape[0]
        query_3d = query.view(num_tokens, layer.num_heads, layer.head_dim).contiguous()
        key_3d, value_3d, key_cache, value_cache = self.write_paged_kv_cache(key, value, layer, metadata)

        if metadata.block_table is None:
            if not metadata.is_prefill:
                raise RuntimeError("Paged attention decode requires a block table")
            output = self._launch_fia(
                query_3d,
                key_3d,
                value_3d,
                num_heads=layer.num_heads,
                num_kv_heads=layer.num_kv_heads,
                scale=layer.scale,
                block_table=None,
                block_size=None,
                actual_seq_lengths=metadata.actual_seq_lengths,
                actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
                causal_mask=metadata.causal_mask if layer.causal else None,
            )
            return output.reshape(num_tokens, layer.num_heads * layer.head_dim)

        page_size = key_cache.shape[1]
        key_pages = key_cache.view(key_cache.shape[0], page_size, -1)
        value_pages = value_cache.view(value_cache.shape[0], page_size, -1)
        if (
            not metadata.is_prefill
            and metadata.query_widths
            and all(width == 1 for width in metadata.query_widths)
            and self._supports_fia_v2()
        ):
            output, _ = torch.ops.npu.npu_fused_infer_attention_score_v2(
                query_3d,
                key_pages,
                value_pages,
                query_rope=None,
                key_rope=None,
                pse_shift=None,
                atten_mask=None,
                actual_seq_qlen=metadata.actual_seq_lengths,
                actual_seq_kvlen=metadata.actual_seq_lengths_kv,
                block_table=metadata.block_table,
                num_query_heads=layer.num_heads,
                softmax_scale=layer.scale,
                input_layout="TND",
                num_key_value_heads=layer.num_kv_heads,
                sparse_mode=_SPARSE_MODE_NONE,
                block_size=page_size,
                return_softmax_lse=False,
            )
        else:
            output = self._launch_fia(
                query_3d,
                key_pages,
                value_pages,
                num_heads=layer.num_heads,
                num_kv_heads=layer.num_kv_heads,
                scale=layer.scale,
                block_table=metadata.block_table,
                block_size=page_size,
                actual_seq_lengths=metadata.actual_seq_lengths,
                actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
                causal_mask=(
                    metadata.causal_mask if layer.causal and (metadata.is_prefill or metadata.is_spec_verify) else None
                ),
            )
        return output.reshape(num_tokens, layer.num_heads * layer.head_dim)

    def _full_planned_graph_attention(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        layer: AttentionParameters,
        metadata: PlannedPagedAttentionMetadata,
    ) -> torch.Tensor:
        graph = metadata.graph
        if graph is None:
            raise RuntimeError("Paged FIA graph task requires persistent metadata")

        import torch_npu

        page_size = key_cache.shape[1]
        key_pages = key_cache.view(key_cache.shape[0], page_size, -1)
        value_pages = value_cache.view(value_cache.shape[0], page_size, -1)
        output = graph_entry_resource(
            ("fia_output", layer.layer_id),
            lambda: torch.empty_like(query),
        )
        lse = graph_entry_resource(
            ("fia_lse", layer.layer_id),
            lambda: torch.empty(0, dtype=query.dtype, device=query.device),
        )
        sparse_mode = 3 if layer.causal else 0
        workspace = graph_entry_resource(
            ("fia_workspace", layer.layer_id),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                query=query,
                key=key_pages,
                value=value_pages,
                pse_shift=None,
                atten_mask=None,
                actual_seq_lengths=graph.actual_seq_lengths,
                actual_seq_lengths_kv=graph.actual_seq_lengths_kv,
                block_table=graph.block_table,
                num_heads=layer.num_heads,
                scale=layer.scale,
                input_layout="TND",
                num_key_value_heads=layer.num_kv_heads,
                sparse_mode=sparse_mode,
                block_size=page_size,
                softmax_lse_flag=False,
            ),
        )

        def invoke() -> None:
            torch.ops.npu.npu_fused_infer_attention_score.out(
                query,
                key_pages,
                value_pages,
                pse_shift=None,
                atten_mask=None,
                actual_seq_lengths=graph.actual_seq_lengths,
                actual_seq_lengths_kv=graph.actual_seq_lengths_kv,
                block_table=graph.block_table,
                num_heads=layer.num_heads,
                scale=layer.scale,
                input_layout="TND",
                num_key_value_heads=layer.num_kv_heads,
                sparse_mode=sparse_mode,
                block_size=page_size,
                softmax_lse_flag=False,
                workspace=workspace,
                out=[output, lse],
            )

        register_graph_task(invoke, {}, invoke)
        return output.reshape(query.shape[0], layer.num_heads * layer.head_dim)

    def _full_target_graph_attention(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
    ) -> torch.Tensor:
        graph = metadata.graph
        if graph is None or graph.block_table is None:
            raise RuntimeError("Paged attention graph requires persistent metadata")

        import torch_npu

        num_tokens = query.shape[0]
        query_3d = query.view(num_tokens, layer.num_heads, layer.head_dim).contiguous()
        page_size = key_cache.shape[1]
        key_pages = key_cache.view(key_cache.shape[0], page_size, -1)
        value_pages = value_cache.view(value_cache.shape[0], page_size, -1)
        output = graph_entry_resource(
            ("paged_fia_output", layer.layer_id),
            lambda: torch.empty_like(query_3d),
        )
        lse = graph_entry_resource(
            ("paged_fia_lse", layer.layer_id),
            lambda: torch.empty(0, dtype=query.dtype, device=query.device),
        )
        use_v2 = graph.query_width == 1 and hasattr(torch.ops.npu, "npu_fused_infer_attention_score_v2")
        if use_v2:
            self._capture_target_fia_v2(
                query_3d,
                key_pages,
                value_pages,
                layer,
                metadata,
                output,
                lse,
            )
        else:
            self._capture_target_fia_v1(
                query_3d,
                key_pages,
                value_pages,
                layer,
                metadata,
                output,
                lse,
            )
        return output.reshape(num_tokens, layer.num_heads * layer.head_dim)

    def _capture_target_fia_v2(
        self,
        query: torch.Tensor,
        key_pages: torch.Tensor,
        value_pages: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        output: torch.Tensor,
        lse: torch.Tensor,
    ) -> None:
        import torch_npu

        graph = metadata.graph
        if graph is None:
            raise RuntimeError("Paged attention graph requires persistent metadata")
        page_size = key_pages.shape[1]

        def kwargs() -> dict[str, object]:
            return {
                "query_rope": None,
                "key_rope": None,
                "pse_shift": None,
                "atten_mask": None,
                "actual_seq_qlen": graph.actual_seq_lengths,
                "actual_seq_kvlen": graph.actual_seq_lengths_kv,
                "block_table": graph.block_table,
                "num_query_heads": layer.num_heads,
                "softmax_scale": layer.scale,
                "input_layout": "TND",
                "num_key_value_heads": layer.num_kv_heads,
                "sparse_mode": 0,
                "block_size": page_size,
                "return_softmax_lse": False,
            }

        workspace = graph_entry_resource(
            ("paged_fia_v2_workspace", layer.layer_id),
            lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                query,
                key_pages,
                value_pages,
                **kwargs(),
            ),
        )

        def invoke() -> None:
            torch.ops.npu.npu_fused_infer_attention_score_v2.out(
                query,
                key_pages,
                value_pages,
                **kwargs(),
                workspace=workspace,
                out=[output, lse],
            )

        register_graph_task(invoke, {}, invoke)

    def _capture_target_fia_v1(
        self,
        query: torch.Tensor,
        key_pages: torch.Tensor,
        value_pages: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        output: torch.Tensor,
        lse: torch.Tensor,
    ) -> None:
        import torch_npu

        graph = metadata.graph
        if graph is None:
            raise RuntimeError("Paged attention graph requires persistent metadata")
        page_size = key_pages.shape[1]
        causal_mask = metadata.causal_mask if metadata.is_spec_verify else None
        sparse_mode = 3 if causal_mask is not None else 0

        def kwargs() -> dict[str, object]:
            return {
                "pse_shift": None,
                "atten_mask": causal_mask,
                "actual_seq_lengths": graph.actual_seq_lengths,
                "actual_seq_lengths_kv": graph.actual_seq_lengths_kv,
                "block_table": graph.block_table,
                "num_heads": layer.num_heads,
                "scale": layer.scale,
                "input_layout": "TND",
                "num_key_value_heads": layer.num_kv_heads,
                "sparse_mode": sparse_mode,
                "block_size": page_size,
                "softmax_lse_flag": False,
            }

        workspace = graph_entry_resource(
            ("paged_fia_workspace", layer.layer_id),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                query=query,
                key=key_pages,
                value=value_pages,
                **kwargs(),
            ),
        )

        def invoke() -> None:
            torch.ops.npu.npu_fused_infer_attention_score.out(
                query,
                key_pages,
                value_pages,
                **kwargs(),
                workspace=workspace,
                out=[output, lse],
            )

        register_graph_task(invoke, {}, invoke)

    def write_paged_kv_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer: AttentionParameters,
        metadata: PagedAttentionMetadata,
        slot_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key_cache, value_cache = metadata.caches[layer.layer_id]
        num_tokens = key.shape[0]
        key_3d = key.view(num_tokens, layer.num_kv_heads, layer.head_dim).contiguous()
        value_3d = value.view(num_tokens, layer.num_kv_heads, layer.head_dim).contiguous()
        slots = metadata.slot_mapping if slot_mapping is None else slot_mapping
        cache_ops.write_paged_cache(slots, key_3d, value_3d, key_cache, value_cache)
        return key_3d, value_3d, key_cache, value_cache


__all__ = [
    "AttentionParameters",
    "PagedFIAKernel",
]
