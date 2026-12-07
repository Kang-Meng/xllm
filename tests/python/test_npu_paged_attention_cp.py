# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import sys
import types
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch

# CPU metadata/ownership tests only. Restore the optional import placeholder
# immediately, so later real-device suites cannot mistake it for torch_npu.
if "torch_npu" not in sys.modules and find_spec("torch_npu") is None:
    sys.modules["torch_npu"] = types.ModuleType("torch_npu")
    try:
        from xllm.python.attention import npu_paged_attention as npu_paged_attention_module
    finally:
        del sys.modules["torch_npu"]
else:
    from xllm.python.attention import npu_paged_attention as npu_paged_attention_module
from xllm.python.attention.backend import LayerCache, resolve_linear_state_io_indices  # noqa: E402
from xllm.python.attention.kv_shard_layout import (  # noqa: E402
    KVShardLayout,
    localize_pool_write_block_table,
    replicate_pool_write_block_table,
)
from xllm.python.attention.npu_paged_attention import (  # noqa: E402
    NpuPagedAttentionBackend,
    _build_stable_sfa_page_layout,
)
from xllm.python.model_executor.cp_utils import (  # noqa: E402
    build_cp_context,
    cp_index_write_mode,
    cp_shard_rows,
)
from xllm.python.model_executor.runners.decode_acl_graph import (  # noqa: E402
    _StaticAttentionMetadata,
)


def _run_dense_cp_prefill(
    plan: SimpleNamespace,
    peer_rows: list[int],
    slots: list[int],
    expected_prefix_rows: list[int],
) -> None:
    """Run the real dense backend and shard/restore with CPU platform stand-ins."""
    backend = object.__new__(NpuPagedAttentionBackend)
    backend.num_heads, backend.num_kv_heads, backend.head_dim = 4, 2, 3
    backend.scale = 3**-0.5
    backend._causal_mask = torch.ones(8, 8, dtype=torch.bool).triu(1)
    tokens = len(slots)
    global_k = torch.arange(tokens * 6, dtype=torch.float32).view(tokens, 2, 3) + 1
    global_v = global_k + 1000
    global_q = torch.arange(tokens * 12, dtype=torch.float32).view(tokens, 4, 3) + 100
    local_q = cp_shard_rows(global_q, plan)
    # Strided K/V inputs occur when projections share a wider buffer.
    local_k = cp_shard_rows(global_k, plan).repeat_interleave(2, dim=-1)[..., ::2]
    local_v = cp_shard_rows(global_v, plan).repeat_interleave(2, dim=-1)[..., ::2]
    assert not local_k.is_contiguous() and not local_v.is_contiguous()
    peer = torch.tensor(peer_rows)
    peer_k = global_k[peer.clamp_min(0)] * (peer >= 0)[:, None, None]
    peer_v = global_v[peer.clamp_min(0)] * (peer >= 0)[:, None, None]
    k_cache = torch.full((max(slots) + 2, 1, 2, 3), -1.0)
    v_cache = torch.full_like(k_cache, -1.0)
    slot_mapping = torch.tensor(slots)

    def all_gather(value: torch.Tensor, dim: int, size: int, group: str) -> torch.Tensor:
        assert (dim, size, group) == (0, 2, "cp")
        assert value.is_contiguous()
        assert value.shape == (plan.total_local, 4, 3)
        torch.testing.assert_close(value[:, :2], local_k)
        torch.testing.assert_close(value[:, 2:], local_v)
        return torch.cat((torch.cat((peer_k, peer_v), dim=1), value), dim=0)

    def write_cache(
        mapping: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> None:
        assert key.is_contiguous() and value.is_contiguous()
        torch.testing.assert_close(mapping, slot_mapping)
        # Full global token order, with K and V still distinct, on every rank.
        torch.testing.assert_close(key, global_k)
        torch.testing.assert_close(value, global_v)
        key_cache.view(-1, 2, 3).index_copy_(0, mapping, key)
        value_cache.view(-1, 2, 3).index_copy_(0, mapping, value)

    def fia(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        torch.testing.assert_close(query, global_q[[2, 3, 4, 6]])
        torch.testing.assert_close(key, global_k[expected_prefix_rows])
        torch.testing.assert_close(value, global_v[expected_prefix_rows])
        assert kwargs["actual_seq_lengths"] == [2, 3, 4]
        assert kwargs["actual_seq_lengths_kv"] == [4, 9, 11]
        assert kwargs["num_heads"] == 4 and kwargs["num_key_value_heads"] == 2
        assert kwargs["input_layout"] == "TND" and kwargs["sparse_mode"] == 3
        assert kwargs["atten_mask"] is backend._causal_mask
        return query + 7, None

    with (
        patch.object(
            npu_paged_attention_module.distributed, "all_gather", side_effect=all_gather, create=True
        ) as gather,
        patch.object(
            npu_paged_attention_module.kernels, "reshape_paged_cache", side_effect=write_cache, create=True
        ) as write,
        patch.object(torch.ops.npu, "npu_fused_infer_attention_score", side_effect=fia, create=True) as attention,
    ):
        output = backend._prefill_cp(
            local_q, local_k, local_v, SimpleNamespace(slot_mapping=slot_mapping), plan, k_cache, v_cache
        )

    assert gather.call_count == 1 and write.call_count == 1
    assert attention.call_count == (1 if expected_prefix_rows else 0)
    expected = torch.zeros(plan.total_local, 4, 3)
    expected[plan.query_index] = local_q[plan.query_index] + 7
    torch.testing.assert_close(output, expected.view(plan.total_local, 12))
    expected_k_cache = torch.full_like(k_cache, -1.0)
    expected_v_cache = torch.full_like(v_cache, -1.0)
    expected_k_cache[slot_mapping, 0] = global_k
    expected_v_cache[slot_mapping, 0] = global_v
    torch.testing.assert_close(k_cache, expected_k_cache)
    torch.testing.assert_close(v_cache, expected_v_cache)


def test_dense_cp_prefill_packs_kv_and_restores_ragged_causal_prefixes() -> None:
    # Production zigzag contract for lengths [5, 2], CP=2, rank=1.
    # Rank 0 owns [0,1,pad,pad;5,pad], rank 1 [2,3,4,pad;6,pad].
    # The three real segments attend seq0[:4], seq0[:5], seq1[:2].
    plan = SimpleNamespace(
        cp_size=2,
        total_local=6,
        shard_gather_index=torch.tensor([2, 3, 4, 0, 6, 0]),
        shard_valid_mask=torch.tensor([True, True, True, False, True, False]),
        restore_index=torch.tensor([0, 1, 6, 7, 8, 4, 10]),
        query_index=torch.tensor([0, 1, 2, 4]),
        q_cu_seqlens=[2, 3, 4],
        kv_gather_index=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6]),
        kv_cu_seqlens=[4, 9, 11],
    )
    _run_dense_cp_prefill(plan, [0, 1, -1, -1, 5, -1], [6, 2, 8, 1, 5, 3, 7], [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6])


def test_dense_cp_prefill_padding_rank_still_gathers_and_writes_full_cache() -> None:
    # Production contract for lengths [1, 1], CP=2, rank=1: no real queries.
    plan = SimpleNamespace(
        cp_size=2,
        total_local=4,
        shard_gather_index=torch.zeros(4, dtype=torch.int64),
        shard_valid_mask=torch.zeros(4, dtype=torch.bool),
        restore_index=torch.tensor([0, 2]),
        query_index=torch.empty(0, dtype=torch.int64),
        q_cu_seqlens=[],
        kv_gather_index=torch.empty(0, dtype=torch.int64),
        kv_cu_seqlens=[],
    )
    _run_dense_cp_prefill(plan, [0, -1, 1, -1], [3, 1], [])


def test_decode_prepare_does_not_require_cp_metadata_fields() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._is_mla = True
    backend._kv_owner_representatives = torch.tensor([0])
    backend._materialized_block_table = torch.tensor([[0]], dtype=torch.int32)
    backend._sfa_page_layout = _build_stable_sfa_page_layout(
        torch.tensor([[0]], dtype=torch.int32),
    )

    backend._prepare_kv_shard_materialization(SimpleNamespace(is_prefill=False, is_chunked_prefill=False))

    assert backend._kv_owner_representatives is None
    assert backend._materialized_block_table is None
    assert backend._sfa_page_layout is None


def test_mla_index_context_accepts_decode_graph_static_metadata() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    slot_mapping = torch.arange(2, dtype=torch.int64)
    backend._metadata = _StaticAttentionMetadata(
        slot_mapping=slot_mapping,
        paged_kv_indptr=torch.arange(3, dtype=torch.int32),
        paged_kv_indices=torch.arange(2, dtype=torch.int32),
        paged_kv_last_page_len=torch.ones(2, dtype=torch.int32),
    )
    backend._block_table_i32 = torch.arange(2, dtype=torch.int32).view(2, 1)
    backend._mla_actual_seq_q = torch.arange(1, 3, dtype=torch.int32)
    backend._mla_actual_seq_kv = torch.arange(1, 3, dtype=torch.int32)
    backend._kv_caches = [
        SimpleNamespace(
            index=torch.zeros(2, 1, 1),
            index_scale=None,
            kpool_tail=None,
        )
    ]
    backend._kpool_cache_triton_compatible = (False,)

    with patch(
        "xllm.python.attention.npu_paged_attention.get_forward_context",
        return_value=SimpleNamespace(cp_context=None),
    ):
        context = backend.mla_index_context(SimpleNamespace(layer_id=0))

    assert context.slot_mapping.data_ptr() == slot_mapping.data_ptr()


def test_owner_local_index_write_redirects_non_owned_slots_to_padding() -> None:
    block_size = 2
    cache = torch.full((3, block_size, 1, 1), -1.0)
    slots = torch.tensor([2, -1, 3, -1, 4], dtype=torch.int64)
    values = torch.arange(5, dtype=torch.float32).view(-1, 1)

    NpuPagedAttentionBackend._update_mla_index_cache(
        cache,
        None,
        slots,
        values,
        None,
    )

    torch.testing.assert_close(cache.view(-1)[block_size:], torch.tensor([0.0, 2.0, 4.0, -1.0]))


def test_quantized_index_write_uses_shared_padding_slots() -> None:
    block_size = 2
    cache = torch.arange(12, dtype=torch.int8).view(3, block_size, 1, 2)
    scale_cache = torch.arange(6, dtype=torch.float16).view(3, block_size, 1)
    slots = torch.tensor([2, -1, 3, -1, 5], dtype=torch.int64)
    values = torch.arange(50, 60, dtype=torch.int8).view(-1, 2)
    scales = torch.arange(100, 105, dtype=torch.float16).view(-1, 1)
    expected_cache = cache.clone().view(-1, 2)
    expected_scale_cache = scale_cache.clone().view(-1, 1)
    expected_cache[2] = values[0]
    expected_cache[3] = values[2]
    expected_cache[5] = values[4]
    expected_scale_cache[2] = scales[0]
    expected_scale_cache[3] = scales[2]
    expected_scale_cache[5] = scales[4]

    NpuPagedAttentionBackend._update_mla_index_cache(
        cache,
        scale_cache,
        slots,
        values,
        scales,
    )

    torch.testing.assert_close(cache.view(-1, 2)[block_size:], expected_cache[block_size:])
    torch.testing.assert_close(
        scale_cache.view(-1, 1)[block_size:],
        expected_scale_cache[block_size:],
    )


@pytest.mark.parametrize(
    ("cache_dtype", "with_scales"),
    [
        pytest.param(torch.float32, False, id="float"),
        pytest.param(torch.int8, True, id="w8a8"),
    ],
)
def test_all_invalid_index_write_only_updates_padding_block(
    cache_dtype: torch.dtype,
    with_scales: bool,
) -> None:
    block_size = 2
    cache = torch.arange(12, dtype=cache_dtype).view(3, block_size, 1, 2)
    original_cache = cache.clone()
    scale_cache = torch.arange(6, dtype=torch.float16).view(3, block_size, 1) if with_scales else None
    original_scale_cache = scale_cache.clone() if scale_cache is not None else None
    slots = torch.full((4,), -1, dtype=torch.int64)
    values = torch.arange(40, 48, dtype=cache_dtype).view(4, 2)
    scales = torch.arange(50, 54, dtype=torch.float16).view(4, 1) if with_scales else None

    NpuPagedAttentionBackend._update_mla_index_cache(
        cache,
        scale_cache,
        slots,
        values,
        scales,
    )

    torch.testing.assert_close(
        cache.view(-1, 2)[block_size:],
        original_cache.view(-1, 2)[block_size:],
    )
    if scale_cache is not None and original_scale_cache is not None:
        torch.testing.assert_close(
            scale_cache.view(-1, 1)[block_size:],
            original_scale_cache.view(-1, 1)[block_size:],
        )


def test_proper_divisor_materialization_selects_one_replica_per_owner() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._is_mla = True
    backend._prefill_kv_owner_group = SimpleNamespace(size=lambda: 4)
    backend.device = torch.device("cpu")
    backend._block_table_i32 = torch.tensor([[3, 7, -1]], dtype=torch.int32)
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        has_kv_shard=True,
        kv_split_size=2,
        kv_split_rank=0,
    )
    cp_context = SimpleNamespace(cp_size=4)

    def all_gather(tensor: torch.Tensor, dim: int, world_size: int, group_name: str) -> torch.Tensor:
        assert dim == 0
        assert world_size == 4
        assert group_name == "cp"
        if tensor.shape == (1,):
            return torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        return torch.cat([tensor + rank * 100 for rank in range(4)], dim=0)

    cache = torch.arange(16, dtype=torch.float32).view(8, 2, 1)
    with (
        patch.object(npu_paged_attention_module, "_warned_cp_owner_group_skip_reasons", set()),
        patch.object(npu_paged_attention_module.logger, "warning") as warn,
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=4,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=all_gather,
            create=True,
        ),
    ):
        backend._prepare_kv_shard_materialization(metadata)
        backend._prepare_kv_shard_materialization(metadata)
        materialized, block_table = backend._materialize_cp_cache(cache, metadata, cp_context)

    skip_logs = [
        call.args for call in warn.call_args_list if call.args[0].startswith("Prefill KV owner dedup skipped:")
    ]
    assert len(skip_logs) == 1
    assert skip_logs[0][1] == "group width differs from KV split size"
    assert backend._cp_sfa_block_table is None
    assert block_table.tolist() == [[0, 1, 2, 3, -1, -1]]
    torch.testing.assert_close(materialized[0], cache[3])
    torch.testing.assert_close(materialized[1], cache[3] + 200)
    torch.testing.assert_close(materialized[2], cache[7])
    torch.testing.assert_close(materialized[3], cache[7] + 200)


def test_kv1_materialization_keeps_persistent_cache_view() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._is_mla = True
    backend._uses_sparse_mla_with_rope = False
    backend.device = torch.device("cpu")
    backend._block_table_i32 = torch.tensor([[3, 1, -1]], dtype=torch.int32)
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        has_kv_shard=True,
        kv_split_size=1,
        kv_split_rank=0,
    )
    cp_context = SimpleNamespace(cp_size=4)
    cache = torch.arange(8, dtype=torch.float32).view(4, 2, 1)

    with patch(
        "xllm.python.attention.npu_paged_attention.distributed.all_gather",
        create=True,
    ) as all_gather:
        backend._prepare_kv_shard_materialization(metadata)
        materialized, block_table = backend._materialize_cp_cache(cache, metadata, cp_context)

    all_gather.assert_not_called()
    assert materialized.data_ptr() == cache.data_ptr()
    assert block_table.data_ptr() == backend._block_table_i32.data_ptr()


def test_stable_sfa_layout_handles_multiple_sequences_and_invalid_tail() -> None:
    materialized_block_table = torch.tensor(
        [
            [4, 7, -1],
            [9, -1, -1],
            [3, 2, 8],
        ],
        dtype=torch.int32,
    )

    layout = _build_stable_sfa_page_layout(materialized_block_table)

    assert layout.source_page_ids.tolist() == [4, 7, 9, 3, 2, 8]
    assert layout.target_page_ids.tolist() == [1, 0, 3, 7, 6, 8]
    assert layout.block_table.tolist() == [
        [1, 0, -1],
        [3, -1, -1],
        [7, 6, 8],
    ]
    assert layout.page_count == 9
    # Even an already ordered table needs materialization to zero its padding.
    assert not _build_stable_sfa_page_layout(layout.block_table, allow_cache_view=True).use_cache_view


@pytest.mark.parametrize("device_type", ["cpu", "npu"])
def test_build_cp_context_materializes_mla_segment_lengths_on_device(
    monkeypatch: pytest.MonkeyPatch, device_type: str
) -> None:
    from xllm.python.model_executor import cp_utils

    q_cu_seqlens = [2, 5]
    segment_kv_seq_lens = [4, 9]
    op_result = (
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([True, True]),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        q_cu_seqlens,
        [4, 9],
        torch.tensor([0, 1], dtype=torch.int64),
        segment_kv_seq_lens,
        2,
    )
    device = torch.device("cpu")
    requested_device = device if device_type == "cpu" else SimpleNamespace(type="npu")
    tensor, arange = torch.tensor, torch.arange

    def host_tensor(*args: object, **kwargs: object) -> torch.Tensor:
        kwargs["device"] = device
        return tensor(*args, **kwargs)

    def host_arange(*args: object, **kwargs: object) -> torch.Tensor:
        kwargs["device"] = device
        return arange(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", host_tensor)
    monkeypatch.setattr(torch, "arange", host_arange)
    hccl = MagicMock(side_effect=AssertionError("geometry construction must not query HCCL"))
    monkeypatch.setattr(cp_utils.distributed, "cp_hccl_info", hccl, raising=False)

    with patch.object(
        torch.ops.xllm_ops,
        "build_cp_context",
        return_value=op_result,
        create=True,
    ):
        context = build_cp_context([2, 3], [4, 5], 2, 0, requested_device)

    assert context.q_cu_seqlens is q_cu_seqlens
    assert context.segment_kv_seq_lens is segment_kv_seq_lens
    assert context.q_cu_seqlens_tensor.dtype == torch.int32
    assert context.q_cu_seqlens_tensor.device == device
    assert context.q_cu_seqlens_tensor.tolist() == q_cu_seqlens
    assert context.segment_kv_seq_lens_tensor.dtype == torch.int32
    assert context.segment_kv_seq_lens_tensor.device == device
    assert context.segment_kv_seq_lens_tensor.tolist() == segment_kv_seq_lens
    torch.testing.assert_close(
        context.rank_major_index.index_select(0, context.restore_index),
        torch.arange(context.restore_index.numel()),
    )
    assert context.rank_major_index.shape == (context.cp_size * context.total_local,)
    assert context.hccl_comm_name is None
    hccl.assert_not_called()
    hccl.side_effect = None
    hccl.return_value = ("cp-test", 0, 2)
    monkeypatch.setattr(cp_utils.distributed, "cp_mmrs_supported", lambda device, comm_mode: True, raising=False)
    prepared = cp_utils.prepare_cp_mmrs_context(context, device)
    assert prepared.hccl_comm_name == "cp-test"
    assert prepared.rank_major_index is context.rank_major_index
    assert context.hccl_comm_name is None
    hccl.return_value = ("wrong-group", 1, 2)
    with pytest.raises(RuntimeError, match="does not match"):
        cp_utils.prepare_cp_mmrs_context(context, device)


def test_materialization_rejects_incomplete_owner_distribution() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._is_mla = True
    backend._prefill_kv_owner_group = SimpleNamespace(size=lambda: 2)
    backend.device = torch.device("cpu")
    backend._block_table_i32 = torch.tensor([[0]], dtype=torch.int32)
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        has_kv_shard=True,
        kv_split_size=2,
        kv_split_rank=0,
    )

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=4,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            return_value=torch.tensor([0, 0, 0, 1], dtype=torch.int64),
            create=True,
        ),
        pytest.raises(RuntimeError, match="KV owner distribution"),
    ):
        backend._prepare_kv_shard_materialization(metadata)


def _nope_cp_partition_context() -> SimpleNamespace:
    """A cp_size=2 plan over 6 global tokens where this rank owns global rows
    ``[0, 2, 3, 4, 5]`` and local row 2 is padding, spread over three
    ``(sequence, half)`` segments.

    ``query_index`` selects local rows and ``shard_index`` maps each of them to
    its global row, so ``query_index`` is not the identity and neither is
    ``shard_index``; in particular ``shard_index[query_index]`` (the real
    global rows) differs from ``query_index`` itself -- local row 1 is global
    row 2, while global row 1 belongs to the peer rank. A bug that drops the
    real-row selection, or that indexes the global query with the local
    ``query_index``, changes which rows are attended and is observable in the
    assertions below.
    """
    return SimpleNamespace(
        query_index=torch.tensor([0, 1, 3, 4, 5], dtype=torch.int64),
        shard_index=torch.tensor([0, 2, -1, 3, 4, 5], dtype=torch.int64),
        segment_seq_indices=torch.tensor([0, 0, 1], dtype=torch.int64),
        q_cu_seqlens_tensor=torch.tensor([2, 3, 5], dtype=torch.int32),
        segment_kv_seq_lens_tensor=torch.tensor([10, 12, 7], dtype=torch.int32),
        total_local=6,
    )


def _nope_cp_partition_backend(nope_cache: torch.Tensor) -> NpuPagedAttentionBackend:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._cp_sfa_block_table = None
    backend._metadata = SimpleNamespace(
        has_kv_shard=False,
        kv_split_size=1,
        slot_mapping=torch.arange(6, dtype=torch.int64),
    )
    backend._block_table_i32 = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    backend._kv_caches = [SimpleNamespace(key=nope_cache, value=None)]
    backend._mla_actual_seq_q = torch.tensor([3, 6], dtype=torch.int32)
    backend._mla_actual_seq_kv = torch.tensor([12, 7], dtype=torch.int32)
    return backend


@pytest.mark.parametrize(
    "local_output,local_query,local_topk", [(False, False, False), (True, False, False), (True, True, True)]
)
def test_mla_nope_cp_partitions_query_and_skips_rope_cache(
    local_output: bool, local_query: bool, local_topk: bool
) -> None:
    """Partitioned NoPE CP path: the model's **global** latent/query/topk reach
    the backend unchanged, the sparse kernel runs on this rank's real global
    rows only, and the result is scattered back into the global layout the
    model's ``cp_shard_rows`` then reslices.
    """
    nope_cache = torch.zeros(4, 8, 2)
    backend = _nope_cp_partition_backend(nope_cache)
    cp_context = _nope_cp_partition_context()
    real_rows = cp_context.shard_index.index_select(0, cp_context.query_index)
    q_latent = torch.arange(12, dtype=torch.float32).view(6, 1, 2)
    k_latent = torch.ones(6, 1, 2)
    topk = torch.arange(6, dtype=torch.int32).view(6, 1)
    layer = SimpleNamespace(layer_id=0, qk_rope_head_dim=0)

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=cp_context),
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True) as reshape,
        patch.object(backend, "_mla_sparse", side_effect=lambda query, *_args: torch.ones_like(query)) as sparse,
    ):
        query = q_latent
        if local_query:
            query = q_latent.index_select(0, cp_context.shard_index.clamp_min(0))
        output = backend.execute_mla(
            query,
            None,
            k_latent,
            None,
            layer,
            topk.index_select(0, cp_context.shard_index.clamp_min(0)) if local_topk else topk,
            cp_local_output=local_output,
            cp_local_query=local_query,
            cp_local_topk=local_topk,
        )

    # The global latent is written straight through the global slot mapping.
    reshape.assert_called_once_with(
        backend._metadata.slot_mapping,
        k_latent,
        k_latent,
        nope_cache,
        nope_cache,
    )
    sparse_args = sparse.call_args.args
    assert sparse_args[0].shape == (5, 1, 2)  # only this rank's real global rows
    torch.testing.assert_close(sparse_args[0], q_latent.index_select(0, real_rows))
    assert sparse_args[1] is None  # q_pe
    assert sparse_args[3] is None  # rope cache
    torch.testing.assert_close(sparse_args[4], topk.index_select(0, real_rows))
    torch.testing.assert_close(
        sparse_args[5],
        torch.tensor([[0, 1], [0, 1], [2, 3]], dtype=torch.int32),
    )
    assert sparse_args[6] is cp_context.q_cu_seqlens_tensor
    assert sparse_args[7] is cp_context.segment_kv_seq_lens_tensor
    # Global-layout return: computed rows filled, the peer-owned row zero.
    assert output.shape == q_latent.shape
    output_rows = cp_context.query_index if local_output else real_rows
    padding_row = 2 if local_output else 1
    torch.testing.assert_close(output.index_select(0, output_rows), torch.ones(5, 1, 2))
    torch.testing.assert_close(output[padding_row], torch.zeros(1, 2))


@pytest.mark.parametrize("local_query", [False, True])
def test_mla_cp_local_output_keeps_noncontiguous_global_queries_in_local_order(local_query: bool) -> None:
    backend = _nope_cp_partition_backend(torch.zeros(4, 8, 2))
    context = _nope_cp_partition_context()
    context.total_local = 3
    context.shard_index = torch.tensor([3, 0, 5])
    context.query_index = torch.tensor([0, 2, 1])
    query = torch.arange(12, dtype=torch.float32).view(6, 1, 2)
    with patch.object(backend, "_mla_sparse", side_effect=lambda q, *_args: q * 2):
        result = backend._mla_cp_partitioned_query(
            query.index_select(0, context.shard_index) if local_query else query,
            torch.zeros(6, 1, 1, dtype=torch.int32),
            backend._kv_caches[0].key,
            backend._block_table_i32,
            context,
            0,
            local_output=True,
            local_query=local_query,
        )
    torch.testing.assert_close(result, query.index_select(0, context.shard_index) * 2)


def test_mla_nope_cp_empty_rank_skips_sparse_and_keeps_cache_write() -> None:
    nope_cache = torch.zeros(4, 8, 2)
    backend = _nope_cp_partition_backend(nope_cache)
    cp_context = _nope_cp_partition_context()
    cp_context.query_index = torch.zeros(0, dtype=torch.int64)
    q_latent = torch.zeros(6, 1, 2)
    k_latent = torch.ones(6, 1, 2)
    topk = torch.arange(6, dtype=torch.int32).view(6, 1)
    layer = SimpleNamespace(layer_id=0, qk_rope_head_dim=0)

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=cp_context),
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True) as reshape,
        patch.object(backend, "_mla_sparse", create=True) as sparse,
    ):
        output = backend.execute_mla(q_latent, None, k_latent, None, layer, topk)

    sparse.assert_not_called()
    reshape.assert_called_once_with(
        backend._metadata.slot_mapping,
        k_latent,
        k_latent,
        nope_cache,
        nope_cache,
    )
    assert output.shape == q_latent.shape
    assert torch.equal(output, torch.zeros_like(q_latent))


@pytest.mark.parametrize("local_output", [False, True])
def test_mla_nope_cp_partition_helper_returns_global_zeros_for_empty_rank(local_output: bool) -> None:
    """An all-padding rank owns no real global row, so the helper itself must
    skip the sparse kernel and return a zero tensor in the global layout the
    model reslices."""
    nope_cache = torch.zeros(4, 8, 2)
    backend = _nope_cp_partition_backend(nope_cache)
    cp_context = _nope_cp_partition_context()
    cp_context.query_index = torch.zeros(0, dtype=torch.int64)
    cp_context.total_local = 2
    q_latent = torch.arange(12, dtype=torch.float32).view(6, 1, 2)

    with patch.object(backend, "_mla_sparse", create=True) as sparse:
        output = backend._mla_cp_partitioned_query(
            q_latent,
            torch.zeros(6, 1, 1, dtype=torch.int32),
            nope_cache,
            backend._block_table_i32,
            cp_context,
            0,
            local_output=local_output,
        )

    sparse.assert_not_called()
    assert output.shape == ((2, 1, 2) if local_output else q_latent.shape)
    assert torch.equal(output, torch.zeros_like(output))


@pytest.mark.parametrize(
    ("next_pages", "expect_cache_view"),
    [
        ([[4, 2], [5, 1]], False),
        ([[1, 0], [3, 2]], True),
        ([[0, -1], [3, 2]], False),
    ],
    ids=["remap-new-pages", "reuse-canonical-pages", "materialize-padded-pages"],
)
def test_mla_cp_uses_one_paged_sequence_per_zigzag_segment_and_reuses_lengths(
    next_pages: list[list[int]], expect_cache_view: bool
) -> None:
    backend = NpuPagedAttentionBackend(
        num_heads=1,
        num_kv_heads=1,
        head_dim=2,
        scale=1.0,
        sliding_window=0,
        is_mla=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    has_padding = -1 in next_pages[0]
    initial_table = torch.tensor([[3, -1 if has_padding else 2], [0, 1]], dtype=torch.int32)
    first_kv_len = 8 if has_padding else 12
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        has_kv_shard=False,
        kv_split_size=1,
        local_slot_mapping=None,
        slot_mapping=torch.arange(6, dtype=torch.int64),
        block_table=initial_table,
        q_cu_seq_lens=torch.tensor([0, 3, 6], dtype=torch.int32),
        kv_seq_lens=torch.tensor([first_kv_len, 15], dtype=torch.int32),
    )
    nope_cache = torch.empty(6, 8, 2)
    rope_cache = torch.empty(6, 8, 1)
    layer_cache = LayerCache(nope_cache, rope_cache, index=torch.empty_like(rope_cache))
    backend.bind_kv_caches([layer_cache, layer_cache])

    q_cu_seqlens_tensor = torch.tensor([2, 3, 5], dtype=torch.int32)
    segment_kv_seq_lens = [first_kv_len - 2, first_kv_len, 15]
    segment_kv_seq_lens_tensor = torch.tensor(segment_kv_seq_lens, dtype=torch.int32)
    cp_context = SimpleNamespace(
        query_index=torch.tensor([0, 1, 3, 4, 5], dtype=torch.int64),
        segment_seq_indices=torch.tensor([0, 0, 1], dtype=torch.int64),
        q_cu_seqlens=[2, 3, 5],
        q_cu_seqlens_tensor=q_cu_seqlens_tensor,
        segment_kv_seq_lens=segment_kv_seq_lens,
        segment_kv_seq_lens_tensor=segment_kv_seq_lens_tensor,
    )
    q_latent = torch.zeros(6, 1, 2)
    q_pe = torch.zeros(6, 1, 1)
    k_latent = torch.zeros(6, 1, 2)
    k_pe = torch.zeros(6, 1, 1)
    topk = torch.arange(6, dtype=torch.int32).view(6, 1)
    # A canonical table with padding still requires the unused page to be zeroed.
    expected_first_row = [0, -1] if has_padding else [1, 0]
    expected_table = torch.tensor([expected_first_row, expected_first_row, [3, 2]], dtype=torch.int32)
    expected_values = torch.tensor([1.0, 0.0, 4.0, 3.0] if has_padding else [2.0, 1.0, 4.0, 3.0])
    expected_nope = expected_values.view(4, 1, 1).expand(4, 8, 2)
    expected_rope = (expected_values * 10).view(4, 1, 1).expand(4, 8, 1)
    logical_values = torch.arange(1.0, 5.0)

    with (
        patch.object(npu_paged_attention_module.distributed, "cp_world_size", return_value=2, create=True),
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=cp_context),
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.cp_gather_kv",
            side_effect=lambda tensor, _context: tensor,
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True) as reshape,
        patch.object(
            backend,
            "_mla_sparse",
            side_effect=lambda query, *_args: torch.ones_like(query),
        ) as sparse,
    ):
        for block_table, use_cache_view in (
            (initial_table, False),
            (torch.tensor(next_pages, dtype=torch.int32), expect_cache_view),
        ):
            # Simulate the same logical KV being placed on different physical pages.
            physical_values = torch.full((6,), -1.0)
            page_ids = block_table.flatten().long()
            valid_pages = page_ids >= 0
            physical_values[page_ids[valid_pages]] = logical_values[valid_pages]
            physical_nope = physical_values.view(6, 1, 1).expand_as(nope_cache)
            physical_rope = (physical_values * 10).view(6, 1, 1).expand_as(rope_cache)
            nope_cache.copy_(physical_nope)
            rope_cache.copy_(physical_rope)
            metadata.block_table = block_table
            backend.prepare(metadata)

            for layer_id in range(2):
                output = backend.execute_mla(
                    q_latent,
                    q_pe,
                    k_latent,
                    k_pe,
                    SimpleNamespace(layer_id=layer_id, qk_rope_head_dim=1),
                    topk,
                )
                args = sparse.call_args.args
                torch.testing.assert_close(args[5], expected_table)
                torch.testing.assert_close(args[2], expected_nope)
                torch.testing.assert_close(args[3], expected_rope)
                assert (args[2].data_ptr() == nope_cache.data_ptr()) == use_cache_view
                assert (args[3].data_ptr() == rope_cache.data_ptr()) == use_cache_view
                assert args[6] is q_cu_seqlens_tensor
                assert args[7] is segment_kv_seq_lens_tensor
                assert reshape.call_args.args[0] is metadata.slot_mapping
                torch.testing.assert_close(output[cp_context.query_index], torch.ones(5, 1, 2))
                torch.testing.assert_close(output[2], torch.zeros(1, 2))

            assert backend.indexer_block_table() is block_table
            torch.testing.assert_close(nope_cache, physical_nope)
            torch.testing.assert_close(rope_cache, physical_rope)

        # A dummy step has no CP context even with the same CP group.
        metadata.is_dummy = True
        backend.prepare(metadata)
        assert backend._sfa_page_layout is None

    assert sparse.call_count == 4


# ---------------------------------------------------------------------------
# KV-split write-mode and owner-shard materialization suite (from the
# cp-kv-split branch): the XLLM_CP_INDEX_WRITE_MODE switch, the
# owner-sharded latent-cache write with materialized logical reads, the
# page-grouping geometry, and the cross-mode drift guards.
# ---------------------------------------------------------------------------

_SHARD_CP_SIZE = 4
_SHARD_KV_SPLIT = 2
_SHARD_RANK = 0
# cp_size=4 with kv_split_size=2: owners 0 and 1 are each held by two CP ranks,
# so the owner -> CP-rank mapping is not the identity and picking the wrong
# replica is observable.
_SHARD_OWNER_BY_CP_RANK = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
# page_size=2 and kv_split_size=2 => a logical block covers 4 tokens. Rank 0
# owns the first half of every logical block; the peer half is not written.
_SHARD_GLOBAL_SLOTS = torch.arange(12, dtype=torch.int64)
_SHARD_LOCAL_SLOTS = torch.tensor([0, 1, -1, -1, 2, 3, -1, -1, 4, 5, -1, -1], dtype=torch.int64)


@pytest.fixture(autouse=True)
def _pin_cp_index_write_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the CP index-write mode switch instead of inheriting the ambient
    environment, so an exported ``XLLM_CP_INDEX_WRITE_MODE`` cannot turn the
    m7 shard-battery tests here into spurious failures: those tests pin the
    sharded geometry this branch landed with. The replicated-mode tests
    override this with ``"replicated"`` through the same ``monkeypatch``
    instance, and the switch-semantics test deletes the variable to probe the
    shipped default.
    """
    monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", "sharded")


def _replicated_index_context(
    backend: NpuPagedAttentionBackend,
) -> object:
    """Build the index context under a live CP forward context."""
    with patch(
        "xllm.python.attention.npu_paged_attention.get_forward_context",
        return_value=SimpleNamespace(cp_context=_shard_cp_context()),
    ):
        return backend.mla_index_context(SimpleNamespace(layer_id=0))


def _replicated_shard_backend(
    monkeypatch: pytest.MonkeyPatch,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    slots: torch.Tensor,
) -> tuple[NpuPagedAttentionBackend, SimpleNamespace]:
    """A prepared shard backend with the write mode pinned to replicated.

    ``prepare`` still gathers the owner vector over the CP group (the latent
    caches stay owner-sharded in both modes), so the same CP stubs the sharded
    tests use are installed here.
    """
    monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", "replicated")
    metadata = _shard_metadata(slots, block_table)
    metadata.q_cu_seq_lens = torch.tensor([0, 8, 12], dtype=torch.int32)
    metadata.kv_seq_lens = _REPLICATED_KV_SEQ_LENS
    metadata.local_slot_mapping = KVShardLayout(
        physical_dim=2,
        dcp_size=_SHARD_KV_SPLIT,
        dcp_rank=_SHARD_RANK,
    ).localize_slots(slots)
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=_SHARD_CP_SIZE,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=_shard_all_gather,
            create=True,
        ),
    ):
        backend = _shard_prepared_backend(index_cache, metadata)
    backend._kv_caches = [
        SimpleNamespace(
            key=index_cache,
            value=None,
            index=index_cache,
            index_scale=None,
            kpool_tail=None,
        )
    ]
    backend._kpool_cache_triton_compatible = (False,)
    return backend, metadata


def _run_shard_execute(
    backend: NpuPagedAttentionBackend, cp_context: SimpleNamespace
) -> tuple[torch.Tensor, MagicMock, MagicMock]:
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=cp_context),
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True) as reshape,
        patch.object(
            backend,
            "_mla_sparse",
            side_effect=lambda query, *_args: torch.ones_like(query),
        ) as sparse,
    ):
        output = backend.execute_mla(
            torch.zeros(6, 1, 2),
            None,
            torch.ones(6, 1, 2),
            None,
            SimpleNamespace(layer_id=0, qk_rope_head_dim=0),
            torch.arange(6, dtype=torch.int32).view(6, 1),
        )
    return output, reshape, sparse


def _shard_all_gather(tensor: torch.Tensor, dim: int, world_size: int, group_name: str) -> torch.Tensor:
    """CP all-gather stub: the owner vector, or one page set per CP rank.

    Each rank's pages are offset by ``rank * 1000`` so a wrong owner
    representative selects visibly different pages.
    """
    assert dim == 0
    assert group_name == "cp"
    if world_size == _SHARD_KV_SPLIT:
        if tensor.shape == (1,):
            return torch.tensor([1, 0], dtype=torch.int64)
        return torch.cat((tensor + 2000, tensor))
    assert world_size == _SHARD_CP_SIZE
    if tensor.shape == (1,):
        return _SHARD_OWNER_BY_CP_RANK
    return torch.cat([tensor + rank * 1000 for rank in range(_SHARD_CP_SIZE)], dim=0)


def _shard_cp_context() -> SimpleNamespace:
    """The shared 6-token query plan, widened to the 4-rank CP group the owner
    shard tests run on (kv_split_size=2 => two holders per owner)."""
    context = _nope_cp_partition_context()
    context.cp_size = _SHARD_CP_SIZE
    return context


def _shard_metadata(slot_mapping: torch.Tensor, block_table: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        is_mixed=False,
        has_kv_shard=True,
        kv_split_size=_SHARD_KV_SPLIT,
        kv_split_rank=_SHARD_RANK,
        slot_mapping=slot_mapping,
        local_slot_mapping=_SHARD_LOCAL_SLOTS,
        block_table=block_table,
        q_cu_seq_lens=torch.tensor([0, 6, 12], dtype=torch.int32),
        kv_seq_lens=torch.tensor([12, 12], dtype=torch.int32),
    )


def _shard_prepared_backend(
    nope_cache: torch.Tensor,
    metadata: SimpleNamespace,
    owner_group: torch.distributed.ProcessGroup | None = None,
) -> NpuPagedAttentionBackend:
    """A backend driven through the real ``prepare`` -> ``execute_mla`` flow.

    Only the state ``__init__``/``bind_kv_caches`` would have set is filled in by
    hand; the shard materialization itself is *not* stubbed, so
    ``_kv_owner_representatives``, ``_materialized_block_table`` and the page
    layout all come from the production preparation path.
    """
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._prefix_bidir_enabled = False
    backend.device = torch.device("cpu")
    backend._is_mla = True
    backend._uses_sparse_mla = True
    backend._uses_sparse_mla_with_rope = False
    backend._kv_caches = [SimpleNamespace(key=nope_cache, value=None)]
    # prepare() reads these unconditionally (XFIA decode stays off, no KDA
    # speculative checkpointing, and the logical-block fallback needs a page
    # size).
    backend._use_xfia_decode = False
    backend._device_only_decode_inputs = False
    backend._linear_state_checkpoint_stride = None
    backend._page_size = 2
    backend._block_table_i32 = None
    backend._kv_owner_representatives = None
    backend._materialized_block_table = None
    backend._sfa_page_layout = None
    backend._prefill_kv_owner_group = owner_group
    backend._mla_quant_indexer_metadata = {}
    backend._mla_cp_quant_indexer_metadata = {}
    backend._mla_actual_seq_q = None
    backend._mla_actual_seq_kv = None
    backend._mla_actual_seq_q_host = None
    backend._mla_actual_seq_kv_host = None
    backend._mla_max_seqlen_q = 0
    backend._mla_max_seqlen_k = 0
    backend._actual_seq_q = []
    backend._actual_seq_kv = []
    backend._actual_seq_lens = None
    backend.prepare(metadata)
    return backend


@pytest.mark.parametrize("has_queries", [True, False])
@pytest.mark.parametrize("use_cp_group", [False, True], ids=["owner-subgroup", "full-cp"])
def test_mla_rope_prefill_reads_gathered_owner_pages_directly(has_queries: bool, use_cp_group: bool) -> None:
    block_table = torch.tensor([[3, 7, -1], [3, -1, -1]], dtype=torch.int32)
    metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, block_table)
    latent_cache = torch.arange(16, dtype=torch.float32).view(8, 1, 2)
    rope_cache = torch.arange(8, dtype=torch.float32).view(8, 1, 1)
    gather_group = SimpleNamespace(size=lambda: _SHARD_KV_SPLIT)
    cp_context = _shard_cp_context()
    gathered_pages = []
    if not has_queries:
        cp_context.query_index = cp_context.query_index[:0]

    def gather_owners(output: torch.Tensor, local: torch.Tensor, *, group: object) -> None:
        assert group is gather_group
        assert output.shape[0] == local.shape[0] * _SHARD_KV_SPLIT
        owner_pages = (local + 2000, local) if use_cp_group else (local, local + 2000)
        output.copy_(torch.cat(owner_pages))
        gathered_pages.append(output)

    with (
        patch.object(
            npu_paged_attention_module.distributed, "cp_world_size", return_value=_SHARD_CP_SIZE, create=True
        ) as cp_world_size,
        patch.object(
            npu_paged_attention_module.distributed, "cp_process_group", return_value=gather_group, create=True
        ),
        patch.object(
            npu_paged_attention_module.distributed, "all_gather", side_effect=_shard_all_gather, create=True
        ) as cp_gather,
        patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather_owners) as gather,
        patch.object(npu_paged_attention_module, "cp_gather_kv", side_effect=lambda value, context: value),
        patch.object(
            npu_paged_attention_module, "get_forward_context", return_value=SimpleNamespace(cp_context=cp_context)
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True),
    ):
        reference = _shard_prepared_backend(latent_cache, metadata)
        reference_latent, _ = reference._materialize_cp_cache(latent_cache, metadata, cp_context)
        reference_rope, _ = reference._materialize_cp_cache(rope_cache, metadata, cp_context)
        expected = reference._materialize_sfa_layout(reference_latent, reference_rope)
        if use_cp_group:
            cp_world_size.return_value = cp_context.cp_size = _SHARD_KV_SPLIT
        backend = _shard_prepared_backend(latent_cache, metadata, owner_group=None if use_cp_group else gather_group)
        backend._kv_caches[0].value = rope_cache
        cp_gather.reset_mock()
        with patch.object(backend, "_mla_cp_sparse_scatter") as sparse:
            output = backend.execute_mla(
                torch.zeros(6, 1, 2),
                torch.zeros(6, 1, 1),
                torch.ones(6, 1, 2),
                torch.ones(6, 1, 1),
                SimpleNamespace(layer_id=0, qk_rope_head_dim=1),
                torch.zeros(6, 1, dtype=torch.int32),
            )
        assert gather.call_count == 2
        cp_gather.assert_not_called()
        if not has_queries:
            sparse.assert_not_called()
            torch.testing.assert_close(output, torch.zeros(6, 1, 2))
            return
        args = sparse.call_args.args
        direct_table = args[5]
        expected_nope, expected_rope, expected_table = expected
        valid_pages = expected_table >= 0
        expected_pages = (
            [[6, 0, 7, 1, -1, -1], [9, 3, -1, -1, -1, -1]]
            if use_cp_group
            else [[0, 6, 1, 7, -1, -1], [3, 9, -1, -1, -1, -1]]
        )
        assert direct_table.tolist() == expected_pages
        for actual, gathered, reference in zip(
            (args[2], args[3]), gathered_pages, (expected_nope, expected_rope), strict=True
        ):
            assert actual.data_ptr() == gathered.data_ptr()
            torch.testing.assert_close(
                actual[direct_table[valid_pages]], reference[expected_table[valid_pages]], rtol=0, atol=0
            )


def test_cp_index_write_mode_ships_replicated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CP indexer-cache write mode defaults to replicated and only an
    explicit, recognized value changes it.

    Replicated is the default because the NPU index cache is full-size per
    rank anyway (the sharded mode saved zero memory), the indexer input is the
    CP-merged global stream on every rank so every rank can persist every
    stripe bit-identically, and the replicated layout removes the per-layer
    cross-rank index gather while unlocking the equal-width D(kv_split)
    transfer topology. Unset, empty, or unrecognized values keep that default
    rather than silently flipping it -- an empty string is what an unset shell
    variable expands to.
    """
    monkeypatch.delenv("XLLM_CP_INDEX_WRITE_MODE", raising=False)
    assert cp_index_write_mode() == "replicated"
    for value in ("replicated", "REPLICATED", " replicated "):
        monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", value)
        assert cp_index_write_mode() == "replicated", value
    for value in ("sharded", "SHARDED", " sharded "):
        monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", value)
        assert cp_index_write_mode() == "sharded", value
    for value in ("", "   ", "bogus", "owner-sharded", "1", "default"):
        monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", value)
        assert cp_index_write_mode() == "replicated", value
    # The strip set is exactly the ASCII whitespace, mirroring the C++
    # reader's absl::StripAsciiWhitespace: a non-ASCII blank (full-width
    # space U+3000, common from CJK input methods) is NOT stripped on either
    # side, so the value stays unrecognized and keeps the default. Python
    # once used str.strip(), whose full Unicode set would read "sharded"
    # here while the C++ registration and transfer defenses read the
    # replicated default -- an owner-sharded instance declaring replicated.
    for value in ("\u3000SHARDED\u3000", "\xa0sharded"):
        monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", value)
        assert cp_index_write_mode() == "replicated", value.encode("unicode_escape").decode()


def test_gather_index_history_materializes_owner_shards() -> None:
    """The uncompressed kPool history walk must read the reconstructed logical
    index cache: the local cache holds one owner page per logical block at the
    first page of the block's index-page group (row ``block_table[b] *
    kv_split_size``), so walking it with the logical table would read a
    fraction of every block."""
    block_table = torch.tensor([[3, 7]], dtype=torch.int32)
    metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, block_table)
    # Two logical blocks of page_size * kv_split_size = 4 tokens each.
    metadata.kv_seq_lens = torch.tensor([8], dtype=torch.int32)
    # Sixteen pages: block 3's owner page is row 6 and block 7's is row 14.
    index_cache = torch.arange(32, dtype=torch.float32).view(16, 2, 1, 1)
    owner_group = SimpleNamespace(size=lambda: _SHARD_KV_SPLIT)

    def gather_owners(output: torch.Tensor, local: torch.Tensor, *, group: object) -> None:
        assert group is owner_group
        torch.testing.assert_close(local, index_cache[[6, 14]])
        output.copy_(torch.cat((local, local + 2000)))

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context_or_none",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=_SHARD_CP_SIZE,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=_shard_all_gather,
            create=True,
        ),
        patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather_owners) as gather,
    ):
        backend = _shard_prepared_backend(index_cache, metadata, owner_group=owner_group)
        backend._kv_caches = [SimpleNamespace(index=index_cache)]
        history = backend.gather_index_history(SimpleNamespace(layer_id=0), batch_size=1)

    gather.assert_called_once()
    # Logical token order across the reconstructed pages: logical block 3 (owner
    # 0 -> CP rank 0 page 6, owner 1 -> CP rank 2 page 6) then logical block 7
    # (pages 14). Reading the local pages with the logical table instead (rows
    # 3 and 7, the pre-fix latent-cache rows) returns [6, 7, 14, 15, 0, 0, 0,
    # 0], so this pins both the gather row and the materialization.
    torch.testing.assert_close(
        history.reshape(-1),
        torch.tensor([12.0, 13.0, 2012.0, 2013.0, 28.0, 29.0, 2028.0, 2029.0]),
    )


def test_linear_state_slots_are_replicated_not_owner_localized() -> None:
    """R5: ``BlockType::LINEAR`` (KDA conv/ssm state and the kPool tail) is a
    per-sequence resource, not a kv-split block type.

    ``Glm5NextKdaAttention.forward`` merges to global rows with ``cp_merge_rows``
    before ``execute_linear``, so every CP rank runs the conv1d/delta-rule over
    the same global stream and writes the same values into its own replica of
    the same per-sequence slot. The state ids therefore must reach the state I/O
    unlocalized: sharding them would need a cross-owner reduction per step and a
    defined owner for the accumulator, and no such mechanism exists. This pins
    that contract by checking the ids are not the ones localization would
    produce.
    """
    slots = torch.tensor([2, 4, 6], dtype=torch.int64)
    metadata = SimpleNamespace(
        is_prefill=True,
        is_chunked_prefill=False,
        is_spec_verify=False,
        linear_state_indices=slots,
        linear_state_read_indices=slots,
        linear_state_write_indices=slots,
    )

    read_indices, write_indices = resolve_linear_state_io_indices(metadata)

    assert read_indices is slots
    assert write_indices is slots
    # What routing them through the KV shard layout would have produced.
    localized = KVShardLayout(physical_dim=2, dcp_size=2, dcp_rank=0).localize_slots(slots)
    torch.testing.assert_close(localized, torch.tensor([-1, 2, -1], dtype=torch.int64))
    assert not torch.equal(read_indices, localized)

    # The kPool tail rides on the same per-sequence ids and is exposed to the
    # indexer verbatim.
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._metadata = SimpleNamespace(
        has_kv_shard=True,
        kv_split_size=2,
        is_prefill=True,
        is_chunked_prefill=False,
        is_spec_verify=False,
        slot_mapping=_SHARD_GLOBAL_SLOTS,
        local_slot_mapping=_SHARD_LOCAL_SLOTS,
        linear_state_indices=slots,
        linear_state_read_indices=slots,
        linear_state_write_indices=slots,
    )
    backend._block_table_i32 = torch.tensor([[3]], dtype=torch.int32)
    backend._page_size = 2
    backend._mla_actual_seq_q = torch.tensor([6], dtype=torch.int32)
    backend._mla_actual_seq_kv = torch.tensor([12], dtype=torch.int32)
    backend._kv_caches = [
        SimpleNamespace(index=torch.zeros(8, 2, 1, 1), index_scale=None, kpool_tail=torch.zeros(4, 2, 4, 1))
    ]
    backend._kpool_cache_triton_compatible = (False,)
    backend._materialized_block_table = torch.zeros(1, 2, dtype=torch.int32)

    with patch(
        "xllm.python.attention.npu_paged_attention.get_forward_context",
        return_value=SimpleNamespace(cp_context=None),
    ):
        context = backend.mla_index_context(SimpleNamespace(layer_id=0))

    # The paged index write is owner-local AND grouped: latent page p expands
    # to index page p * kv_split_size (the first page of the block's group),
    # never the global mapping and never the raw latent rows. The state slots
    # are neither localized nor regrouped.
    assert context.slot_mapping is not _SHARD_GLOBAL_SLOTS
    assert context.slot_mapping is not _SHARD_LOCAL_SLOTS
    torch.testing.assert_close(
        context.slot_mapping,
        torch.tensor([0, 1, -1, -1, 4, 5, -1, -1, 8, 9, -1, -1], dtype=torch.int64),
    )
    assert context.kpool_tail_read_indices is slots
    assert context.kpool_tail_write_indices is slots


# ---------------------------------------------------------------------------
# Replicated index-write mode (XLLM_CP_INDEX_WRITE_MODE=replicated, default)
# ---------------------------------------------------------------------------
# 2 sequences of 8 and 4 tokens (logical blocks of page_size * kv_split = 4
# tokens): sequence 0 spans logical blocks at entries 3 and 7, sequence 1 the
# one at entry 5. The global slot mapping below is exactly what the engine
# derives from those tables, and it is IDENTICAL to the slot mapping a
# kv_split_size == 1 launch derives from the page-granular table
# [[6, 7, 14, 15], [10, 11, -1, -1]] -- the kv1 counterpart used by the
# roundtrip test.
_REPLICATED_BLOCK_TABLE = torch.tensor([[3, 7], [5, -1]], dtype=torch.int32)
_REPLICATED_KV1_BLOCK_TABLE = torch.tensor([[6, 7, 14, 15], [10, 11, -1, -1]], dtype=torch.int32)
_REPLICATED_GLOBAL_SLOTS = torch.tensor([12, 13, 14, 15, 28, 29, 30, 31, 20, 21, 22, 23], dtype=torch.int64)
_REPLICATED_KV_SEQ_LENS = torch.tensor([8, 4], dtype=torch.int32)


def test_localize_pool_write_block_table_marks_peer_pages_invalid() -> None:
    """A pool page holds block_size/index_kpool pools, so one logical block spans
    kv_split_size physical pool pages grouped under the block's resource. The
    write view points every owned column at the FIRST page of that group --
    ``entry * kv_split_size``, the page the PD transfer plan's page-level
    overlap moves -- and invalidates the peer columns, which is what the
    existing ``physical_blocks >= 0`` guard in both pool writers consumes."""
    block_table = torch.tensor([[3, 7, -1]], dtype=torch.int32)

    localized = localize_pool_write_block_table(block_table, dcp_size=2, dcp_rank=0)

    torch.testing.assert_close(
        localized,
        torch.tensor([[6, -1, 14, -1, -1, -1]], dtype=torch.int32),
    )
    peer = localize_pool_write_block_table(block_table, dcp_size=2, dcp_rank=1)
    torch.testing.assert_close(
        peer,
        torch.tensor([[-1, 6, -1, 14, -1, -1]], dtype=torch.int32),
    )
    # kv_split_size == 1 keeps the caller's table object, so the full-replica
    # launch passes exactly what it passed before.
    assert localize_pool_write_block_table(block_table, dcp_size=1, dcp_rank=0) is block_table


def test_mla_index_context_expands_shard_slots_to_index_page_grouping() -> None:
    """A paged index write under an owner shard must address the index cache's
    page grouping, not the latent cache's rows: the latent slot mapping stores
    one page per logical block while the index cache groups ``kv_split_size``
    pages under each block, and the PD transfer plan moves page 0 of every
    group. The context's slot mapping therefore expands latent page ``p`` to
    index page ``p * kv_split_size``; without a shard it stays the caller's
    mapping object."""
    block_table = torch.tensor([[3, 7, -1], [5, -1, -1]], dtype=torch.int32)
    metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, block_table)
    index_cache = torch.full((16, 2, 1, 1), -7.0)

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=_SHARD_CP_SIZE,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=_shard_all_gather,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
    ):
        backend = _shard_prepared_backend(index_cache, metadata)
        backend._kv_caches = [
            SimpleNamespace(
                key=index_cache,
                value=None,
                index=index_cache,
                index_scale=None,
                kpool_tail=None,
            )
        ]
        backend._kpool_cache_triton_compatible = (False,)
        context = backend.mla_index_context(SimpleNamespace(layer_id=0))

    # Latent pages 0, 1, 2 expand to index pages 0, 2, 4 (the first page of
    # each block's group); peer-owned slots stay invalid, so the scatter's
    # padding redirect still targets the shared padding page 0.
    torch.testing.assert_close(
        context.slot_mapping,
        torch.tensor([0, 1, -1, -1, 4, 5, -1, -1, 8, 9, -1, -1], dtype=torch.int64),
    )

    # The write closure consumes the expanded mapping: owned rows land on the
    # block's group-first pages while every peer page keeps its padding value.
    values = torch.arange(12, dtype=torch.float32).view(12, 1)
    context.update_index_cache(values, None)
    flat = index_cache.view(-1)
    written = values.view(-1)
    torch.testing.assert_close(flat[1], written[1])
    torch.testing.assert_close(flat[4:6], written[4:6])
    torch.testing.assert_close(flat[8:10], written[8:10])
    torch.testing.assert_close(flat[2:4], torch.full((2,), -7.0))
    torch.testing.assert_close(flat[6:8], torch.full((2,), -7.0))
    torch.testing.assert_close(flat[10:16], torch.full((6,), -7.0))


def test_mla_index_context_replicated_write_uses_global_slots_and_writes_every_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicated mode: the paged index write consumes the GLOBAL slot mapping
    (the natural row of global logical slot s is s itself) and persists every
    stripe's page of every logical block, so no peer page keeps a stale row --
    the exact opposite of the sharded mode, where only the owner's group-first
    page is written and the peer pages stay stale."""
    index_cache = torch.full((16, 2, 1, 1), -7.0)
    backend, _ = _replicated_shard_backend(
        monkeypatch,
        index_cache,
        _REPLICATED_BLOCK_TABLE,
        _REPLICATED_GLOBAL_SLOTS,
    )
    context = _replicated_index_context(backend)

    # The write mapping is the global one, object for object: no owner
    # localization, no page-grouping remap.
    assert context.slot_mapping is _REPLICATED_GLOBAL_SLOTS
    # The pool-write table is the natural-row expansion: stripe j of logical
    # block entry e addresses page e * kv_split + j, never the group-first
    # page the sharded mode lands on.
    torch.testing.assert_close(
        context.localize_pool_block_table(_REPLICATED_BLOCK_TABLE),
        torch.tensor([[6, 7, 14, 15], [10, 11, -1, -1]], dtype=torch.int32),
    )

    # The write closure scatters every token row at its natural row: pages 6,
    # 7 (block 3), 14, 15 (block 7) and 10, 11 (block 5) are all written. In
    # sharded mode rank 0 would write only pages 6, 14 and 10, leaving 7, 15
    # and 11 stale at -7.
    values = torch.arange(12, dtype=torch.float32).view(12, 1)
    context.update_index_cache(values, None)
    flat = index_cache.view(-1)
    torch.testing.assert_close(flat[12:16], values[0:4].view(-1))
    torch.testing.assert_close(flat[28:32], values[4:8].view(-1))
    torch.testing.assert_close(flat[20:24], values[8:12].view(-1))
    # No stale peer rows anywhere in the referenced groups.
    assert not bool((flat[[14, 15, 30, 31, 22, 23]] == -7.0).any())


def test_mla_nope_cp_kv1_flow_is_bit_identical_to_the_legacy_write() -> None:
    """``kv_split_size == 1`` must be untouched: the same prepared flow writes the
    global slot mapping, gathers nothing, and hands the sparse kernel the same
    cache and page-table objects the legacy path used."""
    block_table = torch.tensor([[3, 7, -1], [5, -1, -1]], dtype=torch.int32)
    global_slots = _SHARD_GLOBAL_SLOTS
    metadata = _shard_metadata(global_slots, block_table)
    metadata.has_kv_shard = False
    metadata.kv_split_size = 1
    metadata.local_slot_mapping = None
    nope_cache = torch.arange(8, dtype=torch.float32).view(8, 1, 1)

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            create=True,
        ) as all_gather,
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            create=True,
        ) as cp_world_size,
    ):
        backend = _shard_prepared_backend(nope_cache, metadata)
        output, reshape, sparse = _run_shard_execute(backend, _shard_cp_context())

    # No owner bookkeeping and no gather: the identity materialization path.
    all_gather.assert_not_called()
    cp_world_size.assert_not_called()
    assert backend._kv_owner_representatives is None
    assert backend._materialized_block_table is None
    assert backend._sfa_page_layout is None

    reshape.assert_called_once()
    assert reshape.call_args.args[0] is global_slots
    sparse_args = sparse.call_args.args
    assert sparse_args[2] is nope_cache
    # The same logical page table the legacy path sliced, column for column,
    # now cut to the partition plan's (sequence, half) segments.
    torch.testing.assert_close(
        sparse_args[5],
        backend._block_table_i32.index_select(0, torch.tensor([0, 0, 1])),
    )
    torch.testing.assert_close(
        sparse_args[5],
        torch.tensor([[3, 7, -1], [3, 7, -1], [5, -1, -1]], dtype=torch.int32),
    )
    assert output.shape == (6, 1, 2)


def test_mla_nope_cp_owner_shard_rejects_unprepared_materialization() -> None:
    """The sharded path must fail loudly when preparation never ran: silently
    attending the local pages would read one owner stripe as if it were the
    whole sequence."""
    nope_cache = torch.zeros(8, 1, 1)
    backend = object.__new__(NpuPagedAttentionBackend)
    backend._metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, torch.tensor([[3]], dtype=torch.int32))
    backend._block_table_i32 = torch.tensor([[3]], dtype=torch.int32)
    backend._kv_caches = [SimpleNamespace(key=nope_cache, value=None)]
    backend._mla_actual_seq_q = torch.tensor([6], dtype=torch.int32)
    backend._mla_actual_seq_kv = torch.tensor([12], dtype=torch.int32)
    backend._kv_owner_representatives = None
    backend._materialized_block_table = None
    backend._cp_sfa_block_table = None

    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
        patch.object(torch.ops.xllm_ops, "reshape_paged_cache", create=True),
        pytest.raises(RuntimeError, match="KV shard materialization was not prepared"),
    ):
        backend.execute_mla(
            torch.zeros(6, 1, 2),
            None,
            torch.ones(6, 1, 2),
            None,
            SimpleNamespace(layer_id=0, qk_rope_head_dim=0),
            torch.arange(6, dtype=torch.int32).view(6, 1),
        )


@pytest.mark.parametrize(
    ("path", "has_queries"),
    [("compatibility", True), ("owner-subgroup", True), ("full-cp", True), ("full-cp", False)],
)
def test_mla_nope_cp_writes_local_and_reads_logical_kv_pages(path: str, has_queries: bool) -> None:
    block_table = torch.tensor([[3, 7, -1], [5, -1, -1]], dtype=torch.int32)
    metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, block_table)
    nope_cache = (torch.arange(8, dtype=torch.float32) * 10 + 1).view(8, 1, 1)
    cp_context = _shard_cp_context()
    use_cp_group = path == "full-cp"
    if use_cp_group:
        cp_context.cp_size = _SHARD_KV_SPLIT
    if not has_queries:
        cp_context.query_index = cp_context.query_index[:0]
    gather_group = SimpleNamespace(size=lambda: _SHARD_KV_SPLIT)
    gathered_pages = []

    def gather_owners(output: torch.Tensor, local: torch.Tensor, *, group: object) -> None:
        assert group is gather_group
        assert output.shape[0] == local.shape[0] * _SHARD_KV_SPLIT
        owner_pages = (local + 2000, local) if use_cp_group else (local, local + 2000)
        output.copy_(torch.cat(owner_pages))
        gathered_pages.append(output)

    with (
        patch.object(
            npu_paged_attention_module.distributed, "cp_world_size", return_value=cp_context.cp_size, create=True
        ),
        patch.object(
            npu_paged_attention_module.distributed, "cp_process_group", return_value=gather_group, create=True
        ),
        patch.object(npu_paged_attention_module.distributed, "all_gather", side_effect=_shard_all_gather, create=True),
        patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather_owners),
    ):
        backend = _shard_prepared_backend(
            nope_cache, metadata, owner_group=gather_group if path == "owner-subgroup" else None
        )
        output, reshape, sparse = _run_shard_execute(backend, cp_context)

    direct_read = path != "compatibility"
    assert len(gathered_pages) == int(direct_read)
    if not direct_read:
        assert torch.equal(backend._kv_owner_representatives, torch.tensor([0, 2]))

    # (a) the write goes through the owner-local mapping, slot for slot.
    reshape.assert_called_once()
    written = reshape.call_args.args[0]
    assert written is metadata.local_slot_mapping
    assert not torch.equal(written, metadata.slot_mapping)
    torch.testing.assert_close(written, _SHARD_LOCAL_SLOTS)
    # Rank 0 owns the first two tokens of every logical block and nothing else.
    assert int((written >= 0).sum().item()) == 6

    if not has_queries:
        sparse.assert_not_called()
        torch.testing.assert_close(output, torch.zeros(6, 1, 2))
        return

    sparse_args = sparse.call_args.args
    pages, kernel_table = sparse_args[2], sparse_args[5]
    assert sparse_args[3] is None
    assert pages.shape == (12, 1, 1)
    reference_pages = torch.tensor([31.0, 2031.0, 71.0, 2071.0, 1.0, 2001.0, 51.0, 2051.0, 1.0, 2001.0, 1.0, 2001.0])
    reference_table = torch.tensor(
        [[0, 1, 2, 3, -1, -1], [0, 1, 2, 3, -1, -1], [6, 7, -1, -1, -1, -1]], dtype=torch.int32
    )
    if direct_read:
        assert pages.data_ptr() == gathered_pages[0].data_ptr()
    else:
        torch.testing.assert_close(pages.flatten(), reference_pages)
        torch.testing.assert_close(kernel_table, reference_table)
    valid_pages = reference_table >= 0
    assert torch.equal(kernel_table[~valid_pages], reference_table[~valid_pages])
    torch.testing.assert_close(
        pages[kernel_table[valid_pages]].flatten(), reference_pages[reference_table[valid_pages]], rtol=0, atol=0
    )
    # The partitioned segment lengths still drive SFA, unchanged by the shard.
    assert sparse_args[6] is cp_context.q_cu_seqlens_tensor
    assert sparse_args[7] is cp_context.segment_kv_seq_lens_tensor
    assert output.shape == (6, 1, 2)


def test_replicated_index_materialization_is_identity_and_skips_the_cp_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicated mode: the INDEX materialization must be the identity -- the
    full-replica layout is already physically local, so the per-DSA-layer
    cross-rank all_gather the sharded mode pays is pure overhead and must not
    run. The latent caches (pages_per_block == 1) keep gathering in both
    modes."""
    index_cache = torch.arange(32, dtype=torch.float32).view(16, 2, 1, 1)
    backend, metadata = _replicated_shard_backend(
        monkeypatch,
        index_cache,
        _REPLICATED_BLOCK_TABLE,
        _REPLICATED_GLOBAL_SLOTS,
    )
    assert backend._replicated_index_block_table is not None
    torch.testing.assert_close(
        backend._replicated_index_block_table,
        torch.tensor([[6, 7, 14, 15], [10, 11, -1, -1]], dtype=torch.int32),
    )

    # The INDEX materialize returns the local cache and the physically
    # expanded table without a single collective.
    with patch(
        "xllm.python.attention.npu_paged_attention.distributed.all_gather",
        create=True,
    ) as gather_spy:
        materialized, scale, table = backend._materialize_mla_index_cache(
            index_cache,
            None,
            metadata,
            _shard_cp_context(),
        )
    gather_spy.assert_not_called()
    assert materialized is index_cache
    assert scale is None
    assert table is backend._replicated_index_block_table

    # The context's read table is the same physical expansion, and the
    # context advertises the shard views (the read still needs the expanded
    # table even though the cache is a full replica).
    context = _replicated_index_context(backend)
    assert context.has_kv_shard is True
    assert context.materialized_block_table is backend._replicated_index_block_table
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context_or_none",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            create=True,
        ) as gather_spy,
    ):
        materialized_context, _, context_table = context.materialize_index_cache()
        history = backend.gather_index_history(SimpleNamespace(layer_id=0), batch_size=2)
    gather_spy.assert_not_called()
    assert materialized_context is index_cache
    assert context_table is backend._replicated_index_block_table
    # The history walk reads the local pages through the expanded table:
    # sequence 0 walks pages 6, 7, 14, 15 and sequence 1 pages 10, 11 (padded
    # to the batch max KV length with zeros, as on the kv1 path).
    torch.testing.assert_close(
        history.reshape(-1),
        torch.tensor([12.0, 13.0, 14.0, 15.0, 28.0, 29.0, 30.0, 31.0, 20.0, 21.0, 22.0, 23.0, 0.0, 0.0, 0.0, 0.0]),
    )


def test_replicated_index_roundtrip_matches_kv1_full_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write-read roundtrip: with the SAME global slot mapping and equivalent
    block tables, a replicated kv_split_size == 2 launch writes and reads the
    index cache exactly like the kv_split_size == 1 full-replica launch --
    identical cache bytes and identical gathered history. This is the
    correctness contract that makes the replicated layout a drop-in for the
    full replica (and what lets any single PD transfer writer supply every
    valid page)."""
    values = torch.arange(12, dtype=torch.float32).view(12, 1) * 10 + 1

    replicated_cache = torch.full((16, 2, 1, 1), -7.0)
    backend, _ = _replicated_shard_backend(
        monkeypatch,
        replicated_cache,
        _REPLICATED_BLOCK_TABLE,
        _REPLICATED_GLOBAL_SLOTS,
    )
    context = _replicated_index_context(backend)
    assert context.slot_mapping is _REPLICATED_GLOBAL_SLOTS
    context.update_index_cache(values, None)
    with patch(
        "xllm.python.attention.npu_paged_attention.get_forward_context_or_none",
        return_value=SimpleNamespace(cp_context=_shard_cp_context()),
    ):
        replicated_history = backend.gather_index_history(SimpleNamespace(layer_id=0), batch_size=2)

    # The kv1 full-replica counterpart: page-granular block table, no shard
    # metadata, the same global slot mapping.
    kv1_cache = torch.full((16, 2, 1, 1), -7.0)
    kv1_metadata = _shard_metadata(_REPLICATED_GLOBAL_SLOTS, _REPLICATED_KV1_BLOCK_TABLE)
    kv1_metadata.has_kv_shard = False
    kv1_metadata.kv_split_size = 1
    kv1_metadata.local_slot_mapping = None
    kv1_metadata.q_cu_seq_lens = torch.tensor([0, 8, 12], dtype=torch.int32)
    kv1_metadata.kv_seq_lens = _REPLICATED_KV_SEQ_LENS
    kv1_backend = _shard_prepared_backend(kv1_cache, kv1_metadata)
    kv1_backend._kv_caches = [
        SimpleNamespace(
            key=kv1_cache,
            value=None,
            index=kv1_cache,
            index_scale=None,
            kpool_tail=None,
        )
    ]
    kv1_backend._kpool_cache_triton_compatible = (False,)
    with patch(
        "xllm.python.attention.npu_paged_attention.get_forward_context",
        return_value=SimpleNamespace(cp_context=None),
    ):
        kv1_context = kv1_backend.mla_index_context(SimpleNamespace(layer_id=0))
    assert kv1_context.slot_mapping is _REPLICATED_GLOBAL_SLOTS
    kv1_context.update_index_cache(values, None)
    kv1_history = kv1_backend.gather_index_history(SimpleNamespace(layer_id=0), batch_size=2)

    torch.testing.assert_close(replicated_cache, kv1_cache)
    torch.testing.assert_close(replicated_history, kv1_history)


def test_replicated_read_rejects_shard_prepared_under_sharded_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mode drift between ``prepare`` and the index context must fail loudly.

    If the shard materialization ran while the switch said ``sharded`` (no
    replicated table built) but the context is requested under ``replicated``,
    reading the owner-sharded cache through the full-replica view would
    silently drop every peer stripe; the context refuses instead."""
    index_cache = torch.full((16, 2, 1, 1), -7.0)
    monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", "sharded")
    # Prepare under the sharded mode: the same backend shape the shard tests
    # use, with only the owner bookkeeping and the gathered table built.
    metadata = _shard_metadata(_REPLICATED_GLOBAL_SLOTS, _REPLICATED_BLOCK_TABLE)
    metadata.q_cu_seq_lens = torch.tensor([0, 8, 12], dtype=torch.int32)
    metadata.kv_seq_lens = _REPLICATED_KV_SEQ_LENS
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=_SHARD_CP_SIZE,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=_shard_all_gather,
            create=True,
        ),
    ):
        backend = _shard_prepared_backend(index_cache, metadata)
    backend._kv_caches = [
        SimpleNamespace(
            key=index_cache,
            value=None,
            index=index_cache,
            index_scale=None,
            kpool_tail=None,
        )
    ]
    backend._kpool_cache_triton_compatible = (False,)
    assert backend._materialized_block_table is not None
    assert backend._replicated_index_block_table is None

    monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", "replicated")
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=_shard_cp_context()),
        ),
        pytest.raises(RuntimeError, match="replicated index views were not prepared"),
    ):
        backend.mla_index_context(SimpleNamespace(layer_id=0))


def test_sharded_write_mode_warns_once_about_equal_width_decode_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sharded writes leave every peer index page stale, so the equal-width
    D(kv_split SfaDcp) link -- which plans 1:1 and transfers EVERY page of
    each INDEX resource -- would hand the decode stale rows with no error
    anywhere. The link admission cannot see this python-side switch (the
    instance metadata carries no write mode), so the loudest available guard
    is the shard preparation's once-per-process warning; pin that it fires
    exactly once no matter how many prefill batches prepare."""
    monkeypatch.setenv("XLLM_CP_INDEX_WRITE_MODE", "sharded")
    npu_paged_attention_module._sharded_write_transfer_warning_emitted = False
    index_cache = torch.zeros(8, 1, 1)
    metadata = _shard_metadata(_SHARD_GLOBAL_SLOTS, torch.tensor([[3, 7, -1], [5, -1, -1]], dtype=torch.int32))
    with (
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.cp_world_size",
            return_value=_SHARD_CP_SIZE,
            create=True,
        ),
        patch(
            "xllm.python.attention.npu_paged_attention.distributed.all_gather",
            side_effect=_shard_all_gather,
            create=True,
        ),
        patch.object(npu_paged_attention_module, "logger") as logger_spy,
    ):
        _shard_prepared_backend(index_cache, metadata)
        _shard_prepared_backend(index_cache, metadata)
    logger_spy.warning.assert_called_once()
    assert npu_paged_attention_module._sharded_write_transfer_warning_emitted is True


def test_cp_local_mla_rejects_host_offload_before_execution() -> None:
    backend = _nope_cp_partition_backend(torch.zeros(4, 8, 2))
    with (
        patch.object(NpuPagedAttentionBackend, "uses_host_main_kv", new_callable=PropertyMock, return_value=True),
        patch(
            "xllm.python.attention.npu_paged_attention.get_forward_context",
            return_value=SimpleNamespace(cp_context=_nope_cp_partition_context()),
        ),
        patch.object(backend, "_execute_kv_offload") as offload,
        pytest.raises(ValueError, match="host KV offload"),
    ):
        backend.execute_mla(
            torch.zeros(6, 1, 2),
            None,
            None,
            None,
            SimpleNamespace(layer_id=0, qk_rope_head_dim=0),
            cp_local_output=True,
        )
    offload.assert_not_called()
