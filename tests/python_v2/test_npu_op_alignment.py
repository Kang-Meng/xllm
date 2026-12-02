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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PagedAttentionPlan,
    PagedAttentionRequestPlan,
    PlannedPagedAttentionMetadata,
    PlannedPagedAttentionMetadataBuilder,
    SlidingWindowAttentionPlan,
)
from xllm.python_v2.platforms.npu.ops.attention.fia import PagedFIAKernel
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.ops.convolution import BlockGroupedConv
from xllm.python_v2.platforms.npu.ops.selector import CandidateSelector


def test_planned_fia_skips_empty_dp_dummy_attention() -> None:
    heads = 2
    head_dim = 4
    key_cache = torch.zeros(2, 4, heads, head_dim)
    value_cache = torch.zeros_like(key_cache)
    metadata = PlannedPagedAttentionMetadata(
        input_metadata=AttentionMetadataView(
            slot_mapping=torch.zeros(4, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            kv_seq_lens=torch.tensor([4], dtype=torch.int32),
        ),
        plan=PagedAttentionPlan(requests=(), windows=(None,)),
        kv_caches=((key_cache, value_cache),),
        query_width=4,
    )
    layer = SimpleNamespace(
        layer_id=0,
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=False,
        attention_window=(3, 3),
    )
    tokens = torch.zeros(4, heads * head_dim)

    output = PagedFIAKernel()._execute_with_attention_plan(tokens, tokens, tokens, layer, metadata)

    assert output.shape == (0, heads * head_dim)


def test_planned_full_fia_flattens_attention_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    heads = 2
    head_dim = 4
    key_cache = torch.zeros(2, 4, heads, head_dim)
    value_cache = torch.zeros_like(key_cache)
    metadata = PlannedPagedAttentionMetadata(
        input_metadata=AttentionMetadataView(
            slot_mapping=torch.arange(4, dtype=torch.int32),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            kv_seq_lens=torch.tensor([4], dtype=torch.int32),
        ),
        plan=PagedAttentionPlan(
            requests=(PagedAttentionRequestPlan(0, 4, 4, torch.tensor([0]), torch.arange(4), torch.arange(4)),),
            windows=(None,),
        ),
        kv_caches=((key_cache, value_cache),),
        query_width=4,
    )
    layer = SimpleNamespace(
        layer_id=0,
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=True,
        attention_window=None,
    )
    kernel = PagedFIAKernel()
    monkeypatch.setattr(
        kernel,
        "_launch_fia",
        lambda query, *args, **kwargs: torch.zeros(query.shape[0], heads, head_dim),
    )

    output = kernel._execute_full_attention_from_plan(
        torch.zeros(4, heads, head_dim), key_cache, value_cache, layer, metadata
    )

    assert output.shape == (4, heads * head_dim)


def test_dflash2_grouped_conv_and_selector_match_reference() -> None:
    torch.manual_seed(7)
    hidden_size = 8
    taps = 2
    group_size = 2
    block_size = 4
    top_k = 3
    vocab_size = 8
    conv = BlockGroupedConv(
        hidden_size,
        taps,
        group_size,
        block_size,
        torch.float32,
        torch.device("cpu"),
    )
    selector = CandidateSelector(
        hidden_size,
        vocab_size,
        4,
        top_k,
        torch.float32,
        torch.device("cpu"),
    )

    hidden = torch.randn(block_size, hidden_size)
    delta = torch.randn(block_size, taps, hidden_size // group_size)
    base = torch.randn(taps, hidden_size)
    blocks = hidden.view(1, block_size, hidden_size // group_size, group_size)
    coefficients = (base.view(1, taps, hidden_size // group_size, group_size) + delta.unsqueeze(-1)).view(
        1, block_size, taps, hidden_size // group_size, group_size
    )
    expected_conv = coefficients[:, :, 0] * blocks
    for tap in range(1, taps):
        expected_conv[:, tap:] += coefficients[:, tap:, tap] * blocks[:, : block_size - tap]
    torch.testing.assert_close(
        conv._convolve(hidden, delta, base),
        expected_conv.reshape(block_size, hidden_size),
    )

    selector_hidden = torch.randn(2, 3, hidden_size)
    unary_logits = torch.randn(2, 3, vocab_size)
    anchors = torch.tensor([1, 5])
    candidate_ids, edge_logits = selector(selector_hidden, unary_logits, anchors)
    values, expected_ids = torch.topk(unary_logits, top_k, dim=-1)
    projected = selector.hidden_projection(selector_hidden).float()
    successors = F.embedding(expected_ids, selector.successor_codebook).float()
    predecessor_ids = torch.cat((anchors.view(-1, 1, 1).expand(-1, 1, top_k), expected_ids[:, :-1]), dim=1)
    predecessors = F.embedding(predecessor_ids, selector.predecessor_codebook).float()
    expected_edges = torch.einsum("blpr,blcr->blpc", predecessors * projected.unsqueeze(2), successors)
    expected_edges = expected_edges + values.float().unsqueeze(-2)

    torch.testing.assert_close(candidate_ids, expected_ids)
    torch.testing.assert_close(edge_logits, expected_edges)


def test_dflash2_grouped_conv_accepts_empty_dp_dummy_hidden() -> None:
    conv = BlockGroupedConv(
        hidden_size=8,
        taps=2,
        group_size=2,
        block_size=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    hidden = torch.empty(0, 8)

    convolved, coefficients = conv.prepare(hidden)
    output = conv.finish(convolved, coefficients)

    assert convolved.shape == (0, 8)
    assert output.shape == (0, 8)


def test_dflash_npu_attention_fia_path_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fused_infer_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        atten_mask: torch.Tensor | None,
        num_heads: int,
        num_key_value_heads: int,
        input_layout: str,
        scale: float,
        sparse_mode: int,
        softmax_lse_flag: bool,
    ) -> tuple[torch.Tensor, None]:
        del num_heads, num_key_value_heads, input_layout, sparse_mode, softmax_lse_flag
        scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float()) * scale
        if atten_mask is not None:
            scores = scores.masked_fill(atten_mask, -torch.inf)
        return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1).to(value.dtype), value), None

    monkeypatch.setattr(
        torch.ops.npu,
        "npu_fused_infer_attention_score",
        fused_infer_attention,
        raising=False,
    )
    query = torch.randn(4, 2, 8)
    key_cache = torch.randn(2, 4, 2, 8)
    value_cache = torch.randn(2, 4, 2, 8)
    query_positions = torch.arange(4, 8)
    key_positions = torch.arange(8)
    layer = SimpleNamespace(
        layer_id=0,
        num_heads=2,
        num_kv_heads=2,
        head_dim=8,
        scale=8**-0.5,
        causal=False,
        attention_window=(3, 3),
    )

    positions = torch.arange(1, 8)
    visible = (positions[None, :] >= query_positions[:, None] - 3) & (
        positions[None, :] <= query_positions[:, None] + 3
    )
    plan = SlidingWindowAttentionPlan(
        capacity=7,
        slot_indices=positions[None, :],
        valid=torch.ones((1, 7), dtype=torch.bool),
        visible=visible[None],
    )
    output = PagedFIAKernel()._execute_window_attention_from_plan(query, key_cache, value_cache, layer, plan)

    scores = torch.einsum("thd,shd->hts", query.float(), key_cache.reshape(8, 2, 8).float()) * layer.scale
    visible = (key_positions[None, :] >= query_positions[:, None] - 3) & (
        key_positions[None, :] <= query_positions[:, None] + 3
    )
    scores.masked_fill_(~visible[None], -torch.inf)
    expected = torch.einsum("hts,shd->thd", scores.softmax(-1).to(query.dtype), value_cache.reshape(8, 2, 8))
    torch.testing.assert_close(output, expected.reshape(4, 16))


def test_dflash_window_graph_attention_uses_persistent_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fused_infer_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        atten_mask: torch.Tensor | None,
        num_heads: int,
        num_key_value_heads: int,
        input_layout: str,
        scale: float,
        sparse_mode: int,
        softmax_lse_flag: bool,
    ) -> tuple[torch.Tensor, None]:
        del num_heads, num_key_value_heads, input_layout, sparse_mode, softmax_lse_flag
        calls.append((tuple(query.shape), tuple(key.shape)))
        scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float()) * scale
        if atten_mask is not None:
            scores = scores.masked_fill(atten_mask, -torch.inf)
        return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1).to(value.dtype), value), None

    monkeypatch.setattr(
        torch.ops.npu,
        "npu_fused_infer_attention_score",
        fused_infer_attention,
        raising=False,
    )
    requests = 2
    width = 4
    heads = 2
    head_dim = 8
    page_size = 4
    key_cache = torch.randn(4, page_size, heads, head_dim)
    value_cache = torch.randn_like(key_cache)
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    kv_lengths = torch.tensor([6, 7], dtype=torch.int32)
    slots = torch.tensor([2, 3, 4, 5, 11, 12, 13, 14], dtype=torch.int32)
    input_ids = torch.arange(requests * width, dtype=torch.int32)
    batch = InputBatch(
        input_ids=input_ids,
        positions=input_ids,
        num_reqs=requests,
        num_tokens=requests * width,
        num_scheduled_tokens=(width, width),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, width, requests * width),
        is_prefilling=(False, False),
        num_tokens_after_padding=requests * width,
    )
    metadata = AttentionMetadataView(slot_mapping=slots, block_table=block_table, kv_seq_lens=kv_lengths)
    builder = PlannedPagedAttentionMetadataBuilder(
        [LayerCache(key=key_cache, value=value_cache)],
        expected_geometry=(1, heads, head_dim),
        query_width=width,
        layer_windows=((3, 3, False),),
    )
    attention_metadata = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(attention_metadata, batch, metadata)
    query = torch.randn(requests * width, heads, head_dim)
    layer = SimpleNamespace(
        layer_id=0,
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=False,
        attention_window=(3, 3),
    )

    assert attention_metadata.graph is not None
    plan = attention_metadata.plan.windows[0]
    assert plan is not None
    output = PagedFIAKernel()._execute_window_attention_from_plan(query, key_cache, value_cache, layer, plan)
    assert calls == [((requests, width, heads, head_dim), (requests, 3 + width, heads, head_dim))]

    capacity = 3 + width
    graph_keys = []
    graph_values = []
    graph_masks = []
    for request in range(requests):
        positions = torch.arange(kv_lengths[request] - capacity, kv_lengths[request])
        valid = positions >= 0
        logical = positions.clamp_min(0)
        page_rows = block_table[request]
        pages = page_rows[logical // page_size].long()
        request_slots = pages * page_size + logical % page_size
        keys = key_cache.reshape(-1, heads, head_dim).index_select(0, request_slots)
        values = value_cache.reshape(-1, heads, head_dim).index_select(0, request_slots)
        keys.masked_fill_(~valid[:, None, None], 0)
        values.masked_fill_(~valid[:, None, None], 0)
        graph_keys.append(keys)
        graph_values.append(values)
        query_positions = torch.arange(kv_lengths[request] - width, kv_lengths[request])
        visible = (
            valid[None, :]
            & (positions[None, :] >= query_positions[:, None] - 3)
            & (positions[None, :] <= query_positions[:, None] + 3)
        )
        graph_masks.append(~visible)

    scores = (
        torch.einsum(
            "bqhd,bkhd->bhqk",
            query.view(requests, width, heads, head_dim).float(),
            torch.stack(graph_keys).float(),
        )
        * layer.scale
    )
    scores.masked_fill_(torch.stack(graph_masks)[:, None], -torch.inf)
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1).to(query.dtype), torch.stack(graph_values))
    torch.testing.assert_close(output, expected.reshape(requests * width, heads * head_dim))


def test_planned_attention_graph_metadata_uses_bucketed_capacity() -> None:
    width = 4
    real_requests = 2
    request_capacity = 3
    heads = 2
    head_dim = 8
    page_size = 4
    key_cache = torch.zeros(6, page_size, heads, head_dim)
    value_cache = torch.zeros_like(key_cache)
    batch = InputBatch(
        input_ids=torch.arange(request_capacity * width, dtype=torch.int32),
        positions=torch.arange(request_capacity * width, dtype=torch.int32),
        num_reqs=real_requests,
        num_tokens=real_requests * width,
        num_scheduled_tokens=(width,) * real_requests,
        num_computed_tokens=(0,) * real_requests,
        query_start_loc=tuple(index * width for index in range(real_requests + 1)),
        is_prefilling=(False,) * real_requests,
        num_tokens_after_padding=request_capacity * width,
    )
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([2, 3, 4, 5, 7, 8, 9, 10], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([6, 7], dtype=torch.int32),
        slot_mapping_host_values=(2, 3, 4, 5, 7, 8, 9, 10),
        block_table_host_values=((0, 1), (1, 2)),
        kv_seq_lens_host_values=(6, 7),
    )
    builder = PlannedPagedAttentionMetadataBuilder(
        [LayerCache(key=key_cache, value=value_cache)],
        expected_geometry=(1, heads, head_dim),
        query_width=width,
        max_model_len=12,
        require_host_kv_lengths=True,
        layer_windows=((3, 3, False),),
    )

    persistent = builder.allocate_persistent(batch, metadata)

    assert persistent.graph is not None
    assert persistent.graph.block_table.shape == (request_capacity, 3)
    assert persistent.graph.kv_seq_lens.tolist() == [6, 7, 4]
    assert persistent.graph.slot_mapping.tolist() == [2, 3, 4, 5, 7, 8, 9, 10, -1, -1, -1, -1]
    assert persistent.graph.actual_seq_lengths == (4, 8, 12)
    assert persistent.graph.actual_seq_lengths_kv == (6, 7, 4)
    assert persistent.plan.windows[0] is not None

    update_batch = InputBatch(
        input_ids=torch.arange(request_capacity * width, dtype=torch.int32),
        positions=torch.arange(request_capacity * width, dtype=torch.int32),
        num_reqs=request_capacity,
        num_tokens=request_capacity * width,
        num_scheduled_tokens=(width,) * request_capacity,
        num_computed_tokens=(0,) * request_capacity,
        query_start_loc=tuple(index * width for index in range(request_capacity + 1)),
        is_prefilling=(False,) * request_capacity,
        num_tokens_after_padding=request_capacity * width,
    )
    update = AttentionMetadataView(
        slot_mapping=torch.tensor([2, 3, 4, 5, 11, 12, 13, 14, 20, 21, 22, 23], dtype=torch.int32),
        block_table=torch.tensor([[0, 1, 0], [2, 3, 0], [4, 5, 0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([6, 7, 8], dtype=torch.int32),
        slot_mapping_host_values=(2, 3, 4, 5, 11, 12, 13, 14, 20, 21, 22, 23),
        block_table_host_values=((0, 1, 0), (2, 3, 0), (4, 5, 0)),
        kv_seq_lens_host_values=(6, 7, 8),
    )
    builder.update_persistent(persistent, update_batch, update)

    assert persistent.graph.kv_seq_lens.tolist() == [6, 7, 8]
    assert persistent.graph.slot_mapping.tolist() == [2, 3, 4, 5, 11, 12, 13, 14, 20, 21, 22, 23]
    assert persistent.graph.actual_seq_lengths_kv == (6, 7, 8)


def test_dflash_full_graph_uses_host_kv_lengths_without_tensor_copy() -> None:
    requests = 2
    width = 4
    heads = 2
    head_dim = 8
    key_cache = torch.randn(2, 4, heads, head_dim, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    block_table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    kv_seq_lens = torch.tensor([6, 7], dtype=torch.int32)
    slots = torch.tensor([2, 3, 0, 1, 5, 6, 7, 4], dtype=torch.int32)
    input_ids = torch.arange(requests * width, dtype=torch.int32)
    batch = InputBatch(
        input_ids=input_ids,
        positions=input_ids,
        num_reqs=requests,
        num_tokens=requests * width,
        num_scheduled_tokens=(width, width),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, width, requests * width),
        is_prefilling=(False, False),
        num_tokens_after_padding=requests * width,
    )
    builder = PlannedPagedAttentionMetadataBuilder(
        [LayerCache(key=key_cache, value=value_cache)],
        expected_geometry=(1, heads, head_dim),
        query_width=width,
        require_host_kv_lengths=True,
    )
    with pytest.raises(ValueError, match="requires host KV lengths"):
        builder.allocate_persistent(
            batch,
            AttentionMetadataView(slot_mapping=slots, block_table=block_table, kv_seq_lens=kv_seq_lens),
        )

    metadata = AttentionMetadataView(
        slot_mapping=slots,
        block_table=block_table,
        kv_seq_lens=kv_seq_lens,
        kv_seq_lens_host_values=(6, 7),
    )
    attention_metadata = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(
        attention_metadata,
        batch,
        AttentionMetadataView(
            slot_mapping=slots,
            block_table=block_table,
            kv_seq_lens=kv_seq_lens,
            kv_seq_lens_host_values=(7, 8),
        ),
    )
    assert attention_metadata.graph is not None
    assert attention_metadata.graph.actual_seq_lengths_kv == (7, 8)
