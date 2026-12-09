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

"""Opt-in, collective layout and cache contracts of approximate SWA replay."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Barrier, local
from types import SimpleNamespace

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, get_forward_context
from xllm.python.models.deepseek_v41 import CSA2LayerPlan, DeepseekV41Config
from xllm.python.models.swa_bounded_replay import (
    run_swa_bounded_consumers,
    should_run_swa_bounded_replay,
    validate_swa_bounded_replay,
)


def _config(**overrides: object) -> DeepseekV41Config:
    return DeepseekV41Config.from_dict(
        dict(
            n_layers=40,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer_id=20,
            **overrides,
        )
    )


def _validate(cfg: DeepseekV41Config) -> None:
    plan = CSA2LayerPlan.build(cfg.n_layers, cfg.compress_ratios, cfg.kv_source_layer_ids, cfg.index_source_layer_ids)
    validate_swa_bounded_replay(cfg, plan)


def test_opt_in_and_unsupported_configurations() -> None:
    cfg = _config()
    assert not cfg.enable_swa_bounded_replay
    _validate(replace(cfg, cp_size=2))
    cfg = replace(cfg, enable_swa_bounded_replay=True)
    _validate(cfg)
    _validate(replace(cfg, cp_size=2, layers_to_capture=[37, 38, 39]))
    for changes in (
        dict(window_size=256),
        dict(candidate_source_layer_id=14),
        dict(engram_layer_ids=[21]),
    ):
        with pytest.raises(ValueError, match="SWA bounded replay"):
            _validate(replace(cfg, **changes))


def test_selection_is_collective_symmetric_and_excludes_graph_decode() -> None:
    metadata = SimpleNamespace(dp_execution_token_counts=(1024, 1, 1, 1))
    context = ForwardContext(None, torch.device("cpu"), metadata, [])
    assert not should_run_swa_bounded_replay(False, context)
    assert should_run_swa_bounded_replay(True, context)
    assert not should_run_swa_bounded_replay(True, replace(context, execution_state=object()))
    metadata.dp_execution_token_counts = (1, 1, 1, 1)
    assert not should_run_swa_bounded_replay(True, context)


@dataclass
class _Dsa:
    seq_lens_q: torch.Tensor
    max_query_len: int
    input_positions: torch.Tensor
    slot_mappings: list[list[torch.Tensor | None]]
    seq_lens: torch.Tensor


@pytest.mark.parametrize("rows,logical_rows", [(1024, 1024), (1, 0)])
def test_compaction_preserves_source_cache_and_final_output_slot(
    rows: int, logical_rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.models import swa_bounded_replay

    monkeypatch.setattr(
        swa_bounded_replay.distributed,
        "dp_all_gather",
        lambda value, counts, rank: torch.tensor([128, 1]),
        raising=False,
    )
    positions = torch.arange(rows)
    compressed_slots = torch.arange(max(1, rows // 2))
    dsa = _Dsa(
        torch.tensor([logical_rows]),
        rows,
        positions,
        [[positions, compressed_slots, None], [positions]],
        torch.tensor([4096]),
    )
    metadata = SimpleNamespace(
        dsa_metadata=dsa,
        dp_execution_token_counts=(1024, 1),
        raw_dp_execution_token_counts=(1024, 0),
    )
    source_cache = torch.randn(9, 16, 8)
    # The compressed cache starts after [window=128 ; current chunk].
    picks = torch.full((1, rows, 2), 128 + rows + 7, dtype=torch.int32)
    picks[:, :, 1] = -1
    shared = SimpleNamespace(
        topk_idxs=picks,
        candidate_blocks=torch.arange(rows),
        candidates=[torch.arange(rows), None],
        key_cache=source_cache,
    )
    backend = SimpleNamespace(_shared_runtime=lambda: shared)
    context = ForwardContext(backend, torch.device("cpu"), metadata, [])
    seen: list[int] = []

    def layer(
        hidden: torch.Tensor,
        pos: torch.Tensor,
        rope: object,
        ids: torch.Tensor,
        pre_mix: torch.Tensor,
        hashes: object,
        mask: object,
        sp_metadata: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        active = get_forward_context()
        assert active.metadata.swa_bounded_replay_active
        assert active.metadata.dp_execution_token_counts == (128, 1)
        assert active.metadata.raw_dp_execution_token_counts == (128, 0)
        assert active.metadata.dsa_metadata.seq_lens is dsa.seq_lens
        compact_slots, other_layer_slots = active.metadata.dsa_metadata.slot_mappings
        torch.testing.assert_close(compact_slots[0], positions[-min(rows, 128) :])
        assert other_layer_slots[0] is compact_slots[0]
        if rows > 1:
            assert compact_slots[1] is compressed_slots
        assert compact_slots[2] is None
        assert active.metadata.dsa_metadata.seq_lens_q.item() == min(logical_rows, 128)
        assert hidden.size(0) == min(rows, 128)
        assert pos[-1].item() == rows - 1
        assert shared.key_cache is source_cache
        assert torch.all(shared.topk_idxs[:, :, 0] == 128 + min(rows, 128) + 7)
        assert torch.all(shared.topk_idxs[:, :, 1] == -1)
        seen.append(hidden.size(0))
        return hidden + 1, pre_mix

    last = SimpleNamespace(hc=SimpleNamespace(hc_pre=lambda h, mix: h[:, 0]))

    class _LastLayer:
        hc = last.hc

        def __call__(self, *args: object, sp_metadata: object = None) -> tuple[torch.Tensor, torch.Tensor]:
            return layer(*args, sp_metadata=sp_metadata)

    model = SimpleNamespace(
        cfg=SimpleNamespace(dp_rank=0, enable_flashcomm1=False),
        aux_hidden_capture=SimpleNamespace(finalize=lambda hidden, buffer: hidden),
        layers=[None] * 21 + [layer] * 18 + [_LastLayer()],
        csa2_plan=SimpleNamespace(mode=lambda index: index),
        _layer_rope_cache=lambda mode: None,
        norm=lambda hidden: hidden,
    )
    hidden = torch.arange(rows, dtype=torch.float32).view(rows, 1, 1)
    output = run_swa_bounded_consumers(model, context, hidden, torch.ones(rows, 1), positions, positions)
    assert len(seen) == 19
    assert output.shape == (rows, 1)
    assert output[-1].item() == rows - 1 + 19
    assert torch.count_nonzero(output[: max(0, rows - 128)]) == 0
    assert dsa.seq_lens_q.item() == logical_rows
    assert metadata.dp_execution_token_counts == (1024, 1)


@pytest.mark.parametrize("persistent,pcp", [(False, False), (True, False), (False, True)])
def test_multiple_requests_keep_each_final_row_and_aux_capture(
    persistent: bool, pcp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.models.aux_hidden_capture import AuxHiddenCapture

    lengths = [200, 3, 180]
    total = sum(lengths)
    positions = torch.arange(total)
    dsa = _Dsa(torch.tensor(lengths), 200, positions, [[positions]], torch.tensor([200, 3, 180]))
    metadata = SimpleNamespace(
        dsa_metadata=dsa, dp_execution_token_counts=(total,), raw_dp_execution_token_counts=(total,)
    )
    topk = torch.full((3, 200, 1), -1, dtype=torch.int32)
    for seq, length in enumerate(lengths):
        topk[seq, :length] = 128 + length + 9
    shared = SimpleNamespace(topk_idxs=topk, candidate_blocks=positions, candidates=[torch.arange(n) for n in lengths])
    context = ForwardContext(SimpleNamespace(_shared_runtime=lambda: shared), torch.device("cpu"), metadata, [])
    if pcp:
        from xllm.python.model_executor.prefill_cp import PrefillCpRuntime
        from xllm.python.models import swa_bounded_replay

        # Simulate the peer contributing the middle request, which has no
        # local queries on this owner.
        def restore(values: torch.Tensor) -> torch.Tensor:
            peer = topk[1, :3] if values.ndim == 2 else positions[200:203].view(-1, 1, 1)
            return torch.cat((values[:200], peer, values[200:]))

        plan = SimpleNamespace(
            context=SimpleNamespace(cp_size=2),
            local_q_lens=(200, 0, 180),
            source_q_lens=tuple(lengths),
            source_indices_host=(0, 1, 2),
            restore=restore,
        )
        context.layer_shared_cache[(type(shared), "pcp")] = SimpleNamespace(
            topk_idxs=topk,
            candidate_blocks=torch.cat((positions[:200], positions[203:])).view(-1, 1, 1),
            candidates=None,
            topk_layer=20,
            candidate_blocks_layer=20,
            candidates_layer=None,
        )
        context.layer_shared_cache[PrefillCpRuntime] = PrefillCpRuntime(plan, torch.tensor(lengths))

        def gather_widths(value: torch.Tensor, dim: int, size: int, group: str) -> torch.Tensor:
            assert (dim, size, group) == (0, 2, "cp")
            return torch.cat((value, value), dim=0)

        monkeypatch.setattr(swa_bounded_replay.distributed, "all_gather", gather_widths, raising=False)
    capture = AuxHiddenCapture((37, 38, 39), persistent_buffer=persistent)
    hidden = positions.float().view(-1, 1, 1)
    aux_buffer = capture.create_buffer(hidden.mean(1))

    class _Layer:
        hc = SimpleNamespace(hc_pre=lambda value, mix: value[:, 0])

        def __call__(self, *args: object, sp_metadata: object = None) -> tuple[torch.Tensor, torch.Tensor]:
            active = get_forward_context().metadata
            assert active.dp_execution_token_counts == (259,)
            assert active.dsa_metadata.seq_lens_q.tolist() == [128, 3, 128]
            for seq, keep in enumerate([128, 3, 128]):
                assert torch.all(shared.topk_idxs[seq, :keep] == 128 + keep + 9)
            if pcp:
                assert shared.topk_layer == shared.candidate_blocks_layer == 20
                torch.testing.assert_close(shared.candidate_blocks.flatten(), kept)
            return args[0] + 1, args[4]

    model = SimpleNamespace(
        cfg=SimpleNamespace(enable_flashcomm1=False),
        layers=[None] * 21 + [_Layer() for _ in range(19)],
        csa2_plan=SimpleNamespace(mode=lambda layer_id: layer_id),
        _layer_rope_cache=lambda mode: None,
        norm=lambda value: value,
        aux_hidden_capture=capture,
    )
    kept = torch.cat((torch.arange(72, 200), torch.arange(200, 203), torch.arange(255, 383)))
    result = run_swa_bounded_consumers(model, context, hidden, torch.ones(total, 1), positions, positions, aux_buffer)
    output, aux = (result, capture.buffer) if persistent else result
    torch.testing.assert_close(output[kept, 0], kept.float() + 19, rtol=0, atol=0)
    # Capture takes the stream entering each layer, so layers 37/38/39 see 16/17/18
    # increments while the output has all 19.
    expected_aux = kept.float().unsqueeze(-1) + torch.tensor([16, 17, 18])
    torch.testing.assert_close(aux[kept], expected_aux, rtol=0, atol=0)
    for dropped in (slice(0, 72), slice(203, 255)):
        assert torch.count_nonzero(output[dropped]) == 0
        assert torch.count_nonzero(aux[dropped]) == 0


@pytest.mark.parametrize("compact,drop", [(False, 0), (True, 896), (True, 0)])
@pytest.mark.parametrize("rank", [None, 0, 1, 2, 3])
def test_smla_visibility_masks_only_the_missing_consumer_prefix(
    compact: bool, drop: int, rank: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend
    from xllm.python.model_executor.forward_context import forward_context

    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size = 128
    backend.scale = 0.5
    monkeypatch.setattr(torch.ops.xllm_ops, "smla_va_metadata", lambda *args, **kwargs: None, raising=False)
    seen: list[torch.Tensor] = []

    def attention(query: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        seen.append(kwargs["ori_topk_length"])
        return query, None

    monkeypatch.setattr(torch.ops.xllm_ops, "smla_va", attention, raising=False)
    context = ForwardContext(
        backend,
        torch.device("cpu"),
        SimpleNamespace(swa_bounded_replay_active=compact, swa_bounded_replay_dropped_rows=(drop,)),
        [],
    )
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=0), attn_sink=None)
    local_rows = 128 if rank is None else 32
    local_end = 1024 if rank is None else 896 + 32 * (rank + 1)
    with forward_context(context):
        backend._smla_attention(
            torch.zeros(local_rows, 2, 8),
            torch.zeros(256, 8),
            layer,
            torch.tensor([local_end]),
            torch.tensor([1024]),
            128,
            local_rows,
            0,
            None,
            SimpleNamespace(),
            torch.zeros(2),
        )
    expected = torch.arange(1, 129, dtype=torch.int32).clamp(max=128) if drop else torch.full((128,), 128)
    if rank is not None:
        expected = expected[rank * 32 : (rank + 1) * 32]
    torch.testing.assert_close(seen[0].flatten(), expected, check_dtype=False)


@pytest.mark.parametrize("drop", [0, 72])
def test_reference_attention_never_reads_dropped_consumer_ring(drop: int) -> None:
    """Reused/NaN ring rows below the replay floor cannot affect a suffix."""
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend
    from xllm.python.model_executor.forward_context import forward_context

    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size = 128
    backend.scale = 1.0
    backend.index_topk = 0
    backend._kv_caches = [SimpleNamespace(swa=torch.full((1, 128, 1), 7.0))]
    backend._resolve_cache_mapping = lambda layer_id, ratio: SimpleNamespace(ori_cache_idx=0)
    reads: list[int] = []

    def gather(*args: object) -> torch.Tensor:
        reads.append(1)
        return torch.full((128, 1), float("nan") if drop else 7.0)

    backend._gather_swa_positions = gather
    metadata = SimpleNamespace(swa_bounded_replay_dropped_rows=(drop,))
    context = ForwardContext(backend, torch.device("cpu"), metadata, [])
    dsa = SimpleNamespace(block_tables=[[torch.tensor([[0]])]], seq_lens=torch.tensor([200]))
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=0), layer_id=0, attn_sink=torch.zeros(1))
    shared = SimpleNamespace(query_layout=None)
    with forward_context(context):
        result = backend._csa2_attention(
            torch.zeros(128, 1, 1), torch.ones(128, 1), layer, dsa, [128], torch.tensor([200]), None, shared
        )
    assert bool(reads) == (drop == 0)
    expected_first = 1.0 / 2 if drop else (72 * 7.0 + 1) / 74
    torch.testing.assert_close(result[0, 0, 0], torch.tensor(expected_first))
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("length", [1, 127, 128, 129, 140, 2048])
def test_replay_selection_uses_one_sliding_window(length: int) -> None:
    context = ForwardContext(None, torch.device("cpu"), SimpleNamespace(dp_execution_token_counts=(length, 1)), [])
    assert should_run_swa_bounded_replay(True, context) == (length > 128)


@pytest.mark.parametrize("lengths", [(1024,), (200, 3, 180), (1, 0, 300, 7), (40, 30), (0,)])
@pytest.mark.parametrize("fused_candidates", [False, True])
@pytest.mark.parametrize("execution_padding", [0, 37])
def test_dsa_cp_replay_redistributes_source_query_metadata(
    lengths: tuple[int, ...], fused_candidates: bool, execution_padding: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllm.python import distributed
    from xllm.python.model_executor.dsa_cp import build_dsa_cp_context
    from xllm.python.models.swa_bounded_replay import _redistribute_dsa_cp_queries

    size = 4
    kept = [min(length, 128) for length in lengths]
    source = [
        build_dsa_cp_context(max(1, sum(lengths)) + execution_padding, lengths, size, rank) for rank in range(size)
    ]
    target = [build_dsa_cp_context(max(1, sum(kept)), kept, size, rank) for rank in range(size)]
    # Each global row carries its identity through a change of TP ownership.
    global_ids = torch.arange(sum(lengths), dtype=torch.int32)
    retained = torch.cat(
        [
            global_ids[sum(lengths[:seq]) + length - keep : sum(lengths[:seq]) + length]
            for seq, (length, keep) in enumerate(zip(lengths, kept))
        ]
    )
    barrier = Barrier(size)
    inputs: dict[int, torch.Tensor] = {}
    # A thread's rank is supplied by the worker; two barriers retain buffers
    # until every reader has consumed the same collective, including empties.
    worker_state = local()

    def gather(value: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        assert dim == 0 and world_size == size
        inputs[worker_state.rank] = value.clone()
        barrier.wait(timeout=20)
        result = torch.cat([inputs[rank] for rank in range(size)], dim=0)
        barrier.wait(timeout=20)
        return result

    monkeypatch.setattr(distributed, "tp_all_gather", gather)

    def run(rank: int) -> None:
        worker_state.rank = rank
        old, new = source[rank], target[rank]
        ids = old.shard(global_ids)
        width = 2 if ids.numel() else 0
        topk = torch.full((len(lengths), max(old.local_q_lens, default=0), width), -1, dtype=torch.int32)
        candidates = []
        offset = 0
        for seq, length in enumerate(old.local_q_lens):
            if length:
                topk[seq, :length, 0] = ids[offset : offset + length] + 128 + length
            candidates.append((ids[offset : offset + length, None] % 2 == 0) if length else None)
            offset += length
        blocks = ids.view(-1, 1, 1) if ids.numel() and fused_candidates else None
        shared = SimpleNamespace(
            topk_idxs=topk,
            candidate_blocks=blocks,
            candidates=None if fused_candidates else candidates,
        )
        _redistribute_dsa_cp_queries(shared, old, new, torch.device("cpu"))
        expected = new.shard(retained)
        offset = 0
        for seq, length in enumerate(new.local_q_lens):
            if length:
                torch.testing.assert_close(
                    shared.topk_idxs[seq, :length, 0], expected[offset : offset + length] + 128 + length
                )
                assert (shared.topk_idxs[seq, :length, 1] == -1).all()
            offset += length
        if fused_candidates and sum(lengths):
            torch.testing.assert_close(shared.candidate_blocks.flatten(), expected)
        elif not fused_candidates and expected.numel():
            actual = torch.cat([value for value in shared.candidates if value is not None], dim=0)
            if expected.numel():
                torch.testing.assert_close(actual[:, 0], expected % 2 == 0)

    with ThreadPoolExecutor(max_workers=size) as pool:
        list(pool.map(run, range(size)))
