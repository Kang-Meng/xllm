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

"""Execution metadata for planned paged attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.ops.cache import LayerCache, normalize_layer_caches
from xllm.python_v2.utils.utils import merge_text_config

from ..attention_metadata_view import AttentionMetadataView


@dataclass(frozen=True)
class PagedAttentionRequestPlan:
    start: int
    end: int
    kv_length: int
    pages: torch.Tensor
    query_positions: torch.Tensor
    key_positions: torch.Tensor


@dataclass(frozen=True)
class SlidingWindowAttentionPlan:
    capacity: int
    slot_indices: torch.Tensor
    valid: torch.Tensor
    visible: torch.Tensor


@dataclass(frozen=True)
class PagedAttentionPlan:
    requests: tuple[PagedAttentionRequestPlan, ...]
    windows: tuple[SlidingWindowAttentionPlan | None, ...]


@dataclass
class PlannedPagedAttentionMetadata:
    input_metadata: AttentionMetadataView
    plan: PagedAttentionPlan
    kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]]
    graph: PagedAttentionGraphMetadata | None = None
    query_width: int = 1


@dataclass
class PagedAttentionGraphMetadata:
    block_table: torch.Tensor
    kv_seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    query_seq_lens: torch.Tensor
    query_width: int
    actual_seq_lengths: tuple[int, ...]
    actual_seq_lengths_kv: tuple[int, ...]


class PlannedPagedAttentionMetadataBuilder:
    metadata_type = PlannedPagedAttentionMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PlannedPagedAttentionMetadataBuilder:
        normalized = merge_text_config(config)
        n_layers = int(normalized.get("n_layers", normalized.get("num_hidden_layers", 0)))
        n_kv_heads = int(normalized.get("n_kv_heads", normalized.get("num_key_value_heads", 0)))
        head_dim = int(normalized.get("head_dim", 0))
        tp_size = int(normalized.get("tp_size", 1))
        if n_layers <= 0 or n_kv_heads <= 0 or head_dim <= 0 or tp_size <= 0:
            raise ValueError("Paged attention geometry must be positive")
        if n_kv_heads >= tp_size:
            if n_kv_heads % tp_size:
                raise ValueError("Paged attention KV heads must be divisible by tp_size")
            local_kv_heads = n_kv_heads // tp_size
        else:
            if tp_size % n_kv_heads:
                raise ValueError("planned paged attention TP size must be divisible by replicated KV heads")
            local_kv_heads = 1
        query_width = int(
            normalized.get("query_width") or normalized.get("draft_query_width") or normalized.get("block_size") or 1
        )
        layer_types = tuple(normalized.get("layer_types") or ())
        sliding_window = int(normalized.get("sliding_window", 0))
        block_size = int(normalized.get("block_size", query_width))
        has_query_window = bool(normalized.get("dflash2_selector_top_k") or normalized.get("selector_top_k"))
        layer_windows = (
            tuple(
                None
                if layer_type != "sliding_attention"
                else (
                    sliding_window - 1,
                    block_size - 1 if has_query_window else 0,
                    not has_query_window,
                )
                for layer_type in layer_types
            )
            or (None,) * n_layers
        )
        max_model_len = int(normalized.get("max_model_len", normalized.get("max_position_embeddings", 0)))
        if max_model_len < 0:
            raise ValueError("Planned paged attention max model length must be nonnegative")
        require_host_kv_lengths = not layer_types or any(layer_type == "full_attention" for layer_type in layer_types)
        return cls(
            expected_geometry=(n_layers, local_kv_heads, head_dim),
            query_width=query_width,
            max_model_len=max_model_len,
            require_host_kv_lengths=require_host_kv_lengths,
            layer_windows=layer_windows,
        )

    def __init__(
        self,
        caches: Sequence[LayerCache | tuple[torch.Tensor | None, ...]] = (),
        *,
        expected_geometry: tuple[int, int, int] | None = None,
        query_width: int = 1,
        max_model_len: int = 0,
        require_host_kv_lengths: bool = False,
        layer_windows: Sequence[tuple[int, int, bool] | None] | None = None,
    ) -> None:
        if query_width <= 0:
            raise ValueError("Planned paged attention graph query width must be positive")
        if max_model_len < 0:
            raise ValueError("Planned paged attention max model length must be nonnegative")
        self._caches: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        self._max_model_len = max_model_len
        self._max_blocks_per_sequence = 0
        if caches:
            self.bind_kv_caches(caches)
        self._expected_geometry = expected_geometry
        self._query_width = query_width
        self._require_host_kv_lengths = require_host_kv_lengths
        self._layer_windows = tuple(layer_windows or ())

    def bind_kv_caches(self, caches: Sequence[LayerCache | tuple[torch.Tensor | None, ...]]) -> None:
        normalized = normalize_layer_caches(caches)
        bound: list[tuple[torch.Tensor, torch.Tensor]] = []
        page_shape: tuple[int, ...] | None = None
        for layer_id, cache in enumerate(normalized):
            if cache.key is None or cache.value is None:
                raise ValueError(f"Planned paged attention K/V cache is missing for layer {layer_id}")
            if cache.key.ndim != 4 or cache.key.shape != cache.value.shape:
                raise ValueError(
                    "Planned paged attention caches require matching [pages, page_size, heads, dim] tensors"
                )
            if page_shape is None:
                page_shape = tuple(cache.key.shape)
            elif page_shape != tuple(cache.key.shape):
                raise ValueError("Planned paged attention layers use inconsistent cache geometry")
            bound.append((cache.key, cache.value))
        self._caches = tuple(bound)
        if page_shape is not None and self._max_model_len > 0:
            self._max_blocks_per_sequence = (self._max_model_len + page_shape[1] - 1) // page_shape[1]

    def _validate_request_facts(
        self,
        input_batch: InputBatch,
        metadata: AttentionMetadataView,
        shape: tuple[int, ...],
    ) -> tuple[tuple[int, ...], tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None, torch.Tensor]:
        lengths = metadata.kv_seq_lens_host_values
        if lengths is None:
            if metadata.kv_seq_lens.device.type != "cpu":
                raise ValueError("NPU planned paged attention metadata requires host KV lengths")
            lengths = tuple(int(value) for value in metadata.kv_seq_lens.tolist())
        execution_rows = max(input_batch.num_reqs, int(input_batch.is_dummy))
        if len(lengths) != execution_rows:
            raise ValueError("planned paged attention KV lengths must match the request count")

        slots = metadata.slot_mapping_host_values
        if slots is None and metadata.slot_mapping.device.type == "cpu":
            slots = tuple(int(value) for value in metadata.slot_mapping.tolist())
        if slots is None and metadata.slot_mapping.device.type != "cpu":
            raise ValueError("NPU planned paged attention metadata requires host slot mapping")
        if slots is not None and len(slots) != input_batch.num_tokens:
            raise ValueError("planned paged attention query slots must match the token count")

        block_rows = metadata.block_table_host_values
        if block_rows is None and metadata.block_table.device.type == "cpu":
            block_rows = tuple(tuple(int(value) for value in row) for row in metadata.block_table.tolist())
        if block_rows is None and metadata.block_table.device.type != "cpu":
            raise ValueError("NPU planned paged attention metadata requires host block table")
        if block_rows is not None and len(block_rows) != execution_rows:
            raise ValueError("planned paged attention block table must match the request count")
        block_table = metadata.block_table.to(torch.long)

        if slots is not None:
            dummy_layout = input_batch.is_dummy and input_batch.num_reqs == 0
            minimum_slot = -1 if dummy_layout else 0
            if any(slot < minimum_slot or slot >= shape[0] * shape[1] for slot in slots) or (
                not dummy_layout and len(slots) != len(set(slots))
            ):
                raise ValueError("planned paged attention query slots must be unique and within cache capacity")
        return lengths, slots, block_rows, block_table

    def build(self, input_batch: InputBatch, metadata: object | None) -> PlannedPagedAttentionMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("NPU planned paged attention requires AttentionMetadataView")
        if metadata.block_table is None or metadata.kv_seq_lens is None:
            raise ValueError("Planned paged attention requires a block table and KV lengths")
        if not self._caches:
            raise ValueError("Paged attention KV caches have not been bound")
        shape = self._caches[0][0].shape
        for key, value in self._caches:
            if key.ndim != 4 or key.shape != value.shape or key.shape != shape:
                raise ValueError("Paged attention KV caches require matching [pages, page_size, heads, dim] tensors")
            if key.device != input_batch.input_ids.device or value.device != key.device or key.dtype != value.dtype:
                raise ValueError("Paged attention KV cache device/dtype mismatch")
        if len(shape) != 4 or shape[0] < 1 or shape[1] < 1:
            raise ValueError("Paged attention KV caches must have nonzero page capacity")
        if self._expected_geometry is not None and self._expected_geometry != (len(self._caches), shape[2], shape[3]):
            raise ValueError("Paged attention KV cache geometry does not match the model")
        lengths, slots, block_rows, block_table = self._validate_request_facts(input_batch, metadata, shape)
        plans = []
        for request, (start, end) in enumerate(zip(input_batch.query_start_loc, input_batch.query_start_loc[1:])):
            length = lengths[request]
            pages_needed = (length + shape[1] - 1) // shape[1]
            if length < end - start or pages_needed > metadata.block_table.shape[1]:
                raise ValueError("Paged attention KV length must contain the query block and fit the block table")
            pages = block_table[request, :pages_needed]
            if block_rows is not None:
                page_ids = block_rows[request][:pages_needed]
                if any(page < 0 or page >= shape[0] for page in page_ids):
                    raise ValueError("planned paged attention block table references an invalid cache page")
                if slots is not None:
                    expected_slots = [
                        page_ids[position // shape[1]] * shape[1] + position % shape[1]
                        for position in range(length - (end - start), length)
                    ]
                    if slots[start:end] != tuple(expected_slots):
                        raise ValueError("planned paged attention query slots disagree with block table and KV lengths")
            query_positions = torch.arange(end - start, device=input_batch.input_ids.device) + length - (end - start)
            key_positions = torch.arange(length, device=input_batch.input_ids.device)
            plans.append(PagedAttentionRequestPlan(start, end, length, pages, query_positions, key_positions))
        window_plans = self._build_window_plans(
            block_table,
            metadata.kv_seq_lens,
            max((plan.end - plan.start for plan in plans), default=0),
        )
        query_width = max((plan.end - plan.start for plan in plans), default=self._query_width)
        return PlannedPagedAttentionMetadata(
            input_metadata=metadata,
            plan=PagedAttentionPlan(requests=tuple(plans), windows=window_plans),
            kv_caches=self._caches,
            query_width=query_width,
        )

    def _copy_window_plans(
        self,
        current: tuple[SlidingWindowAttentionPlan | None, ...],
        refreshed: tuple[SlidingWindowAttentionPlan | None, ...],
    ) -> None:
        if len(current) != len(refreshed):
            raise ValueError("planned paged attention window plans changed shape after capture")
        for old, new in zip(current, refreshed):
            if (old is None) != (new is None):
                raise ValueError("planned paged attention window plans changed shape after capture")
            if old is None or new is None:
                continue
            if old.capacity != new.capacity:
                raise ValueError("planned paged attention window capacity changed after capture")
            for name in ("slot_indices", "valid", "visible"):
                destination = getattr(old, name)
                source = getattr(new, name)
                if (
                    destination.shape != source.shape
                    or destination.dtype != source.dtype
                    or destination.device != source.device
                ):
                    raise ValueError(f"planned paged attention window {name} changed shape after capture")
                destination.copy_(source)

    def _build_window_plans(
        self,
        block_table: torch.Tensor,
        kv_lengths: torch.Tensor,
        query_width: int,
    ) -> tuple[SlidingWindowAttentionPlan | None, ...]:
        if query_width <= 0 or not self._layer_windows or not self._caches:
            return tuple(None for _ in self._layer_windows)
        page_size = self._caches[0][0].shape[1]
        cache_tokens = self._caches[0][0].shape[0] * page_size
        lengths = kv_lengths.to(torch.int64)
        requests = lengths.numel()
        plans: list[SlidingWindowAttentionPlan | None] = []
        for window_spec in self._layer_windows:
            if window_spec is None:
                plans.append(None)
                continue
            preceding, following, causal = window_spec
            capacity = min(cache_tokens, preceding + query_width)
            offsets = torch.arange(capacity, device=lengths.device)
            positions = lengths[:, None] - capacity + offsets[None, :]
            valid = positions >= 0
            logical = positions.clamp_min(0)
            page_columns = torch.div(logical, page_size, rounding_mode="floor").clamp_max(block_table.shape[1] - 1)
            pages = block_table.gather(1, page_columns).to(torch.int64).clamp_min(0)
            slots = pages * page_size + logical.remainder(page_size)
            query_positions = lengths[:, None] - query_width + torch.arange(query_width, device=lengths.device)[None, :]
            visible = valid[:, None, :]
            if causal:
                visible = visible & (positions[:, None, :] <= query_positions[:, :, None])
            visible = visible & (positions[:, None, :] >= query_positions[:, :, None] - preceding)
            visible = visible & (positions[:, None, :] <= query_positions[:, :, None] + following)
            plans.append(SlidingWindowAttentionPlan(capacity, slots, valid, visible))
        return tuple(plans)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> PlannedPagedAttentionMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("NPU planned paged attention graph requires AttentionMetadataView")
        if metadata.block_table is None or metadata.kv_seq_lens is None:
            raise ValueError("Planned paged attention graph requires a block table and KV lengths")
        if not self._caches:
            raise ValueError("Paged attention KV caches have not been bound")
        if self._expected_geometry is not None:
            shape = self._caches[0][0].shape
            if self._expected_geometry != (len(self._caches), shape[2], shape[3]):
                raise ValueError("Planned paged attention graph KV cache geometry does not match the model")
        cache_shape = self._caches[0][0].shape
        for key, value in self._caches:
            if key.shape != value.shape or key.shape != cache_shape:
                raise ValueError("Planned paged attention graph KV caches must share one geometry")
            if key.device != input_batch.input_ids.device or value.device != key.device:
                raise ValueError("Planned paged attention graph KV caches must use the input device")
        self._validate_request_facts(input_batch, metadata, cache_shape)
        query_width = self._query_width
        if query_width <= 1:
            raise ValueError("Planned paged attention graph requires a complete proposal query block")
        token_capacity = input_batch.num_tokens_after_padding
        if token_capacity <= 0 or token_capacity % query_width:
            raise ValueError("Planned paged attention graph token capacity must contain complete query blocks")
        request_capacity = token_capacity // query_width
        if request_capacity < input_batch.num_reqs:
            raise ValueError("Planned paged attention graph capacity must cover every real request")
        device = input_batch.input_ids.device
        host_kv_lengths = metadata.kv_seq_lens_host_values
        if host_kv_lengths is None:
            if self._require_host_kv_lengths:
                raise ValueError("Planned paged attention graph requires host KV lengths")
            host_kv_lengths = (0,) * input_batch.num_reqs
        block_table_width = max(metadata.block_table.shape[1], self._max_blocks_per_sequence)
        block_table = torch.zeros(
            (request_capacity, block_table_width),
            dtype=torch.int32,
            device=device,
        )
        block_table[: input_batch.num_reqs, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        kv_seq_lens = torch.zeros((request_capacity,), dtype=torch.int32, device=device)
        kv_seq_lens[: input_batch.num_reqs].copy_(metadata.kv_seq_lens)
        kv_seq_lens[input_batch.num_reqs :].fill_(query_width)
        slot_mapping = torch.full((token_capacity,), -1, dtype=torch.int32, device=device)
        slot_mapping[: input_batch.num_tokens].copy_(metadata.slot_mapping)
        graph_metadata = PagedAttentionGraphMetadata(
            block_table=block_table,
            kv_seq_lens=kv_seq_lens,
            slot_mapping=slot_mapping,
            query_seq_lens=(torch.arange(1, request_capacity + 1, dtype=torch.int32, device=device) * query_width),
            query_width=query_width,
            actual_seq_lengths=tuple((index + 1) * query_width for index in range(request_capacity)),
            actual_seq_lengths_kv=host_kv_lengths + (query_width,) * (request_capacity - input_batch.num_reqs),
        )
        plan = PagedAttentionPlan(
            requests=(),
            windows=self._build_window_plans(graph_metadata.block_table, graph_metadata.kv_seq_lens, query_width),
        )
        return PlannedPagedAttentionMetadata(
            input_metadata=metadata,
            plan=plan,
            kv_caches=self._caches,
            graph=graph_metadata,
            query_width=query_width,
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> None:
        if not isinstance(persistent_metadata, PlannedPagedAttentionMetadata):
            raise TypeError("Paged attention received invalid persistent metadata")
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("NPU planned paged attention graph requires AttentionMetadataView")
        if metadata.block_table is None or metadata.kv_seq_lens is None:
            raise ValueError("Planned paged attention graph requires a block table and KV lengths")
        graph = persistent_metadata.graph
        if graph is None:
            raise TypeError("planned paged attention persistent metadata was not graph-compatible")
        request_capacity = graph.block_table.shape[0]
        if input_batch.num_tokens_after_padding != request_capacity * graph.query_width:
            raise ValueError("Planned paged attention graph token capacity changed after capture")
        if input_batch.num_reqs > request_capacity:
            raise ValueError("Planned paged attention graph request count exceeds captured capacity")
        if metadata.block_table.shape[1] > graph.block_table.shape[1]:
            raise ValueError("Planned paged attention graph block-table width changed after capture")
        if not self._caches:
            raise ValueError("Planned paged attention graph KV caches have not been bound")
        self._validate_request_facts(input_batch, metadata, self._caches[0][0].shape)
        graph.block_table.zero_()
        graph.block_table[: input_batch.num_reqs, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        graph.kv_seq_lens.zero_()
        graph.kv_seq_lens[: input_batch.num_reqs].copy_(metadata.kv_seq_lens)
        graph.kv_seq_lens[input_batch.num_reqs :].fill_(graph.query_width)
        graph.slot_mapping.fill_(-1)
        graph.slot_mapping[: input_batch.num_tokens].copy_(metadata.slot_mapping)
        host_kv_lengths = metadata.kv_seq_lens_host_values
        if host_kv_lengths is None:
            if self._require_host_kv_lengths:
                raise ValueError("Planned paged attention graph requires host KV lengths")
            host_kv_lengths = (0,) * input_batch.num_reqs
        graph.actual_seq_lengths = tuple((index + 1) * graph.query_width for index in range(request_capacity))
        graph.actual_seq_lengths_kv = host_kv_lengths + (graph.query_width,) * (request_capacity - input_batch.num_reqs)
        refreshed_windows = self._build_window_plans(graph.block_table, graph.kv_seq_lens, graph.query_width)
        self._copy_window_plans(persistent_metadata.plan.windows, refreshed_windows)
