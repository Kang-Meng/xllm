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

"""Empty-DP coverage for the NPU ACL decode-graph runner."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.dsa_metadata import build_cache_specs
from xllm.python.attention.expanded_decode_metadata import resolve_expanded_decode_metadata
from xllm.python.model_executor.model_input import ModelInput
from xllm.python.model_executor.runners.decode_acl_graph import (
    DecodeAclGraphRunner,
)


def _decode_metadata(is_dummy: bool, accepted: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        slot_mapping=torch.tensor([-1 if is_dummy else 4], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        paged_kv_indices=torch.tensor([0 if is_dummy else 1], dtype=torch.int32),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32),
        block_table=torch.tensor([[0 if is_dummy else 1]], dtype=torch.int32),
        kv_seq_lens=torch.ones(1, dtype=torch.int32),
        kv_seq_lens_host_values=[1],
        kv_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        linear_state_indices=torch.tensor([0 if is_dummy else 3], dtype=torch.int32),
        num_accepted_tokens=None if accepted is None else torch.tensor([accepted], dtype=torch.int32),
        expanded_decode_metadata=None,
        multi_block_tables=(),
        new_cache_slots_host_values=[] if is_dummy else [4],
        is_prefill=False,
        is_chunked_prefill=False,
        is_dummy=is_dummy,
    )


def _linear_runner(num_speculative_tokens: int = 3, linear: bool = True) -> DecodeAclGraphRunner:
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        SimpleNamespace(page_size=4, is_mla=False),
        torch.device("cpu"),
        max_batch=8,
        max_model_len=8,
        dp_size=2,
        num_speculative_tokens=num_speculative_tokens,
    )
    if linear:
        runner.bind_layer_caches([LayerCache(None, None, conv=torch.zeros(8, 1, 3), ssm=torch.zeros(8, 1, 1, 1))])
    return runner


@pytest.mark.parametrize("starts_empty", [True, False])
def test_accepted_buffer_survives_empty_and_busy_dp_transitions(starts_empty: bool) -> None:
    runner = _linear_runner()
    input_ids = torch.ones(1, dtype=torch.int32)
    positions = torch.zeros_like(input_ids)
    initial = _decode_metadata(starts_empty, None if starts_empty else 4)
    entry = runner._allocate_entry(4, input_ids, initial, expanded=None)
    counts = entry.static_metadata.num_accepted_tokens
    assert counts is not None
    address = counts.data_ptr()
    with patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True):
        for metadata in (
            initial,
            _decode_metadata(True),
            _decode_metadata(False, 3),
            _decode_metadata(True, 4),
            _decode_metadata(False, 2),
        ):
            runner._fill_entry(
                entry,
                input_ids,
                positions,
                metadata,
                input_embedding=None,
                expanded=None,
            )
            expected = 1 if metadata.is_dummy else int(metadata.num_accepted_tokens[0])
            assert counts.tolist() == [expected, 1, 1, 1]
            assert counts.data_ptr() == address
            assert entry.static_metadata.linear_state_indices.tolist() == [0 if metadata.is_dummy else 3, 0, 0, 0]


def test_speculative_linear_graph_rejects_missing_acceptance_on_first_real_batch() -> None:
    runner = _linear_runner()
    input_ids = torch.ones(1, dtype=torch.int32)
    metadata = _decode_metadata(False)
    entry = runner._allocate_entry(4, input_ids, metadata, expanded=None)
    with (
        patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True),
        pytest.raises(RuntimeError, match="accepted-token metadata is missing"),
    ):
        runner._fill_entry(
            entry,
            input_ids,
            input_ids,
            metadata,
            input_embedding=None,
            expanded=None,
        )


@pytest.mark.parametrize("num_speculative_tokens,linear", [(0, True), (3, False), (7, False)])
@pytest.mark.parametrize("starts_empty", [True, False])
def test_non_recurrent_or_non_speculative_graph_does_not_require_acceptance_across_dp_transitions(
    num_speculative_tokens: int, linear: bool, starts_empty: bool
) -> None:
    runner = _linear_runner(num_speculative_tokens, linear)
    input_ids = torch.ones(1, dtype=torch.int32)
    metadata = _decode_metadata(starts_empty)
    entry = runner._allocate_entry(4, input_ids, metadata, expanded=None)
    assert entry.static_metadata.num_accepted_tokens is None
    with patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True):
        for current_metadata in (metadata, _decode_metadata(False), _decode_metadata(True), _decode_metadata(False)):
            runner._fill_entry(
                entry,
                input_ids,
                input_ids,
                current_metadata,
                input_embedding=None,
                expanded=None,
            )
            assert entry.static_metadata.num_accepted_tokens is None


def test_dsa_graph_empty_rank_uses_reserved_block_zero() -> None:
    _, group_infos = build_cache_specs([1, 4, 128], 128, 3)
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        SimpleNamespace(
            page_size=128,
            is_mla=False,
            group_infos=group_infos,
        ),
        torch.device("cpu"),
        max_batch=4,
        max_model_len=512,
    )
    static_metadata = SimpleNamespace(
        multi_block_tables=(
            torch.full((4, 4), 99, dtype=torch.int32),
            torch.full((4, 2), 99, dtype=torch.int32),
        )
    )
    metadata = SimpleNamespace(multi_block_tables=(), is_dummy=True)

    runner._fill_dsa_block_tables(
        static_metadata,
        metadata,
        torch.zeros((1, 1), dtype=torch.int32),
        batch_size=1,
    )

    for table in static_metadata.multi_block_tables:
        assert torch.all(table == 0)


def _dsa_metadata(tables: tuple = (), *, dummy: bool = True) -> SimpleNamespace:
    """One-row DSA decode batch as the C++ multi-block exporter emits it.

    Busy shards carry ``multi_block_tables`` only (flat ``block_table``
    undefined, ``slot_mapping`` empty); the empty DP shard additionally has no
    manager tables at all (its fake input never reaches the exporter).
    """
    return SimpleNamespace(
        slot_mapping=torch.empty(0, dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        paged_kv_indices=torch.tensor([0], dtype=torch.int32),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32),
        block_table=None,
        kv_seq_lens=torch.ones(1, dtype=torch.int32),
        kv_seq_lens_host_values=[1],
        kv_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        linear_state_indices=None,
        expanded_decode_metadata=None,
        multi_block_tables=tables,
        new_cache_slots_host_values=[] if dummy else [301],
        is_prefill=False,
        is_chunked_prefill=False,
        is_dummy=dummy,
        dp_execution_token_counts=(1, 1),
        dp_is_decode=(1, 1),
        dp_global_kv_max_seq_lens=(1, 1),
    )


def _dsa_runner(**backend_overrides) -> DecodeAclGraphRunner:
    _, group_infos = build_cache_specs([1, 4, 128], 128, 3)
    backend = SimpleNamespace(page_size=128, is_mla=False, group_infos=group_infos, **backend_overrides)
    return DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=4,
        max_model_len=512,
        dp_size=2,
        dp_rank=1,
    )


def test_empty_dp_shard_without_manager_tables_replays_the_graph() -> None:
    """A table-less empty DP shard must not split the group onto eager.

    The empty shard's fake input never reaches the composite block exporter,
    so left as-is it fails the flat-table admission check and takes the eager
    runner while the busy ranks capture/replay the graph -- the asymmetric
    collective schedule that hangs DP>1 (NPUGraph.cpp:223). Normalization
    synthesizes one-row reserved-block-0 manager tables so the shard joins the
    same graph step.
    """
    runner = _dsa_runner()
    input_ids = torch.tensor([1], dtype=torch.int32)
    metadata = _dsa_metadata()

    view = runner._normalize_dsa_metadata(metadata)
    assert view is not metadata
    assert tuple(view.block_table.shape) == (1, 1)
    assert view.slot_mapping.tolist() == [0]
    assert [tuple(table.shape) for table in view.multi_block_tables] == [(1, 1)] * 2
    # Read-through: untouched fields still come from the original metadata.
    assert view.kv_seq_lens_host_values == [1]
    assert view.is_dummy is True

    assert runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), metadata))


def test_empty_dp_shard_normalized_entry_fills_and_keeps_table_zero() -> None:
    """The synthesized empty-shard contract survives a real graph fill."""
    runner = _dsa_runner()
    input_ids = torch.tensor([1], dtype=torch.int32)
    positions = torch.zeros_like(input_ids)
    metadata = runner._normalize_dsa_metadata(_dsa_metadata())

    entry = runner._allocate_entry(4, input_ids, metadata, expanded=None)
    with patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True):
        runner._fill_entry(
            entry,
            input_ids,
            positions,
            metadata,
            input_embedding=None,
            expanded=None,
        )

    for table in entry.static_metadata.multi_block_tables:
        assert torch.all(table == 0)


def test_mismatched_manager_table_count_falls_back_to_eager() -> None:
    runner = _dsa_runner()
    input_ids = torch.tensor([1], dtype=torch.int32)
    metadata = _dsa_metadata((torch.zeros((1, 1), dtype=torch.int32),))

    # Normalization only synthesizes when the export is absent; a partial
    # manager export must stay on the eager runner rather than raise inside
    # the captured fill.
    assert runner._normalize_dsa_metadata(metadata) is metadata
    assert not runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), metadata))


@pytest.mark.parametrize("seq_len,expected", [(16, True), (200, True), (512, True), (513, False), (0, False)])
def test_paged_graph_uses_group_wide_context_bound(seq_len: int, expected: bool) -> None:
    runner = _dsa_runner(requires_paged_decode_graph=True, graph_token_capacity_ceiling=512)
    input_ids = torch.tensor([1], dtype=torch.int32)
    metadata = _dsa_metadata()
    metadata.dp_global_kv_max_seq_lens = (0, seq_len)
    assert runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), metadata)) is expected


def test_csa2_without_paged_kernels_uses_eager() -> None:
    runner = _dsa_runner(requires_paged_decode_graph=True)
    input_ids = torch.tensor([1], dtype=torch.int32)
    assert not runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), _dsa_metadata()))


def test_busy_dsa_rank_admits_without_flat_scheduler_slots() -> None:
    """A composite-block DSA batch must not be rejected for missing flat slots.

    The C++ builder appends nothing to ``new_token_slot_ids`` for sequences
    with composite blocks, so ``slot_mapping`` and
    ``new_cache_slots_host_values`` are empty on every real decode batch while
    the DSA builder derives the slots from the persistent manager tables.
    Requiring a flat slot source here sent busy DP shards to eager while the
    empty shards (whose C++ metadata is fully synthesized) stayed on the graph
    -- the asymmetric collective schedule that hangs DP>1.
    """
    runner = _dsa_runner()
    input_ids = torch.tensor([1], dtype=torch.int32)
    manager_table = torch.tensor([[3]], dtype=torch.int32)
    metadata = _dsa_metadata((manager_table,) * 2, dummy=False)
    metadata.new_cache_slots_host_values = []
    metadata.slot_mapping = torch.empty(0, dtype=torch.int32)

    assert runner._has_effective_slot_mapping(metadata, 1)
    # The DSA flat slots are a zero-reader field; keep the static buffer shaped.
    assert runner._effective_slot_mapping(metadata, 1, torch.device("cpu")).tolist() == [0]
    assert runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), metadata))

    positions = torch.zeros_like(input_ids)
    entry = runner._allocate_entry(4, input_ids, metadata, expanded=None)
    with patch("xllm.python.model_executor.runners.decode_acl_graph.kernels.update_decode_graph_metadata", create=True):
        runner._fill_entry(
            entry,
            input_ids,
            positions,
            metadata,
            input_embedding=None,
            expanded=None,
        )
    # Empty host slots let the DSA builder recompute the slot from the table.
    assert entry.static_metadata.new_cache_slots_host_values == []
    # The live row keeps block 3; its SWA ring block repeats to the capacity
    # columns per the ring-address semantics (b53efb7a7, GPQA 11/30 -> 18/30),
    # while padded rows stay at the reserved block 0 (gatherable) instead of
    # the old -1 pads.
    zero_row = [0] * 4
    assert entry.static_metadata.multi_block_tables[0].tolist() == [[3, 3, 3, 3], zero_row, zero_row, zero_row]
    assert entry.static_metadata.multi_block_tables[1].tolist() == [[3], [0], [0], [0]]


def test_non_dsa_rank_still_requires_a_flat_slot_source() -> None:
    """Without DSA manager tables the flat slot contract stays mandatory."""
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        SimpleNamespace(page_size=4, is_mla=False),
        torch.device("cpu"),
        max_batch=8,
        max_model_len=8,
    )
    metadata = _dsa_metadata()
    metadata.multi_block_tables = ()
    metadata.new_cache_slots_host_values = []

    assert not runner._has_effective_slot_mapping(metadata, 1)
    with pytest.raises(RuntimeError, match="one scheduler cache slot per token"):
        runner._effective_slot_mapping(metadata, 1, torch.device("cpu"))


@pytest.mark.parametrize("graph_capturable", [False, True])
def test_legacy_moe_capability_still_gates_target(graph_capturable: bool) -> None:
    backend = SimpleNamespace(page_size=128, is_mla=False, moe_graph_capturable=graph_capturable)
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=8,
        max_model_len=512,
    )
    assert (
        runner.can_execute(
            ModelInput(
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                _decode_metadata(False),
            )
        )
        is graph_capturable
    )


def test_graph_admission_consumes_model_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = SimpleNamespace(page_size=128, is_mla=False)
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        backend,
        torch.device("cpu"),
        max_batch=8,
        max_model_len=512,
    )
    input_ids = torch.tensor([1], dtype=torch.int32)
    metadata = _decode_metadata(False)

    assert runner.can_execute(ModelInput(input_ids, torch.zeros_like(input_ids), metadata))
    admission = Mock(return_value=True)
    monkeypatch.setattr(runner.model, "can_execute_graph", admission, raising=False)
    inputs = ModelInput(input_ids, torch.zeros_like(input_ids), metadata)
    assert runner.can_execute(inputs)
    admission.assert_called_once_with(inputs)
    admission.return_value = False
    assert not runner.can_execute(inputs)


@pytest.mark.parametrize("num_sequences", [1, 2])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_non_kpool_verify_graph_key_matches_empty_dp(num_sequences: int, dp_size: int) -> None:
    runner = _linear_runner()
    runner.dp_size = dp_size
    active = _decode_metadata(False, 4)
    active.is_spec_verify = True
    active.kpool_query_lens = (4,) * num_sequences
    empty = _decode_metadata(True)
    empty.is_spec_verify = True
    empty.kpool_query_lens = ()

    active_spans = runner._graph_kpool_query_lens(active, num_sequences * 4, 8, 4)
    empty_spans = runner._graph_kpool_query_lens(empty, 1, 8, 4)
    assert active_spans == empty_spans == ()
    assert runner._graph_key(8, True, None, active_spans, verify_width=4) == runner._graph_key(
        8, True, None, empty_spans, verify_width=4
    )


def test_dspark_empty_dp_keeps_native_proposal_rows_and_graph_plan() -> None:
    runner = DecodeAclGraphRunner(
        nn.Identity(),
        SimpleNamespace(page_size=128, is_mla=False, draft_query_width=3),
        torch.device("cpu"),
        max_batch=4,
        max_model_len=512,
        is_spec_draft=True,
        num_speculative_tokens=3,
        model_type="DSparkDraftModel",
    )
    runner.dp_size = 2
    active = _dsa_metadata()
    active.is_dummy = False
    active.is_mixed = False
    active.kv_split_size = 1
    active.use_dflash_proposal_attention = True
    active.block_table = torch.tensor([[4, 7]], dtype=torch.int32)
    active.kv_seq_lens = torch.tensor([132], dtype=torch.int32)
    active.kv_seq_lens_host_values = [132]
    active.slot_mapping = torch.tensor([640, 641, 642], dtype=torch.int64)
    active.dp_is_decode = [True, True]
    active.dp_execution_token_counts = [3, 3]
    active.raw_dp_execution_token_counts = [3, 0]
    active.dp_global_kv_max_seq_lens = [130, 0]
    empty = SimpleNamespace(
        **(
            vars(active)
            | {
                "is_dummy": True,
                "block_table": None,
                "kv_seq_lens": None,
                "kv_seq_lens_host_values": None,
                "slot_mapping": torch.zeros(3, dtype=torch.int64),
            }
        )
    )
    active_view = runner._normalize_metadata(active)
    empty_view = runner._normalize_metadata(empty)
    assert empty_view.slot_mapping.tolist() == [-1, -1, -1]
    assert empty_view.block_table.shape == (3, 1)
    assert active_view.dp_global_kv_max_seq_lens == empty_view.dp_global_kv_max_seq_lens == [132, 0]
    assert active_view.dp_is_decode is active.dp_is_decode
    assert runner._shared_graph_plan(
        active_view, 3, resolve_expanded_decode_metadata(active_view) is not None
    ) == runner._shared_graph_plan(empty_view, 3, resolve_expanded_decode_metadata(empty_view) is not None)
    for metadata in (active_view, empty_view):
        assert runner.can_execute(ModelInput(torch.ones(3, dtype=torch.int32), torch.zeros(3), metadata))
        table, lengths, host, indptr, pages, last = runner._decode_metadata(
            metadata, resolve_expanded_decode_metadata(metadata, block_size=runner.attention_backend.page_size)
        )
        assert table.shape[0] == lengths.numel() == len(host) == last.numel() == 3
        assert indptr.numel() == 4
        assert pages.numel() > 0
    assert active.block_table.shape == (1, 2)
