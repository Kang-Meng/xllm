"""SP stages gather once and preserve full packed model semantics."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@pytest.fixture
def joyov2_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    from xllm.python import distributed

    monkeypatch.setattr(
        distributed,
        "__path__",
        [str(Path(__file__).parents[2] / "xllm/python/distributed")],
        raising=False,
    )
    from xllm.python.models.dit.transformers import common, joyo_v2

    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", None)
    return joyo_v2


def test_ulysses_rejects_kv_heads_not_divisible_by_sp(
    joyov2_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def group_size(name: str, _device: torch.device) -> int:
        return 3 if name == joyov2_module.SP_GROUP else 1

    monkeypatch.setattr(joyov2_module.collectives, "named_group", lambda *_args: None)
    monkeypatch.setattr(joyov2_module.collectives, "named_group_size", group_size)
    config = {
        "hidden_size": 24,
        "num_attention_heads": 6,
        "num_kv_heads": 2,
        "head_dim": 4,
    }

    with pytest.raises(ValueError, match="attention and KV heads divisible"):
        joyov2_module.JoyOV2Transformer3DModel(
            config,
            sp_group=joyov2_module.SP_GROUP,
            device=torch.device("cpu"),
        )


def _check_refiner(rank: int, world: int, rendezvous: str, modulation: bool, mode: str) -> None:
    # The fresh Gloo worker uses the CPU reference kernels.
    import xllm.python

    xllm.python.kernels = None
    from xllm.python.models.dit.transformers.joyo_v2 import (
        AttentionMeta,
        JoyOV2Transformer3DModel,
        JoyOV2TransformerBlock,
        RopeMeta,
        _build_rope_tables,
    )
    from xllm.python.models.dit.transformers.joyo_v2 import (
        collectives as joyo_collectives,
    )
    from xllm.python.parallel import SequenceParallelMixin, sequence_parallel

    torch.set_num_threads(1)
    torch.manual_seed(17)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    for module in {joyo_collectives, sequence_parallel.collectives}:
        module._groups[("dit_sp", "cpu")] = dist.group.WORLD
    model = JoyOV2Transformer3DModel.__new__(JoyOV2Transformer3DModel)
    torch.nn.Module.__init__(model)
    model._native_qkv_enabled = False
    model._rolling_weights = None
    SequenceParallelMixin.__init__(model, sp_group="dit_sp")
    model._native_qkv_enabled = False
    model._rolling_weights = None
    blocks = torch.nn.ModuleList(
        JoyOV2TransformerBlock(
            hidden_size=32,
            num_heads=8,
            num_kv_heads=4,
            head_dim=4,
            ffn_hidden_size=64,
            norm_eps=1e-6,
            sandwich_norm=True,
            modulation=modulation,
            use_moe=False,
            moe_hidden_size=32,
            num_experts=4,
            top_p=0.5,
            share_expert_dim=32,
            routed_scaling_factor=1.0,
            sp_group="dit_sp",
            sp_mode=mode,
        )
        for _ in range(2)
    )
    embedder = torch.nn.Linear(16, 32)
    with torch.no_grad():
        for parameter in blocks.parameters():
            parameter.uniform_(-0.2, 0.2)
        for lengths in ([5, 4], [1], [3, 1]):
            seqlens = torch.tensor(lengths, dtype=torch.int32)
            hidden = torch.randn(sum(lengths), 16)
            phase = torch.randn(sum(lengths), 2)
            freqs = torch.cat([phase.cos(), phase.sin()], dim=-1)
            timestep = torch.randn(len(lengths), 192) if modulation else None
            position_id = torch.zeros(3, sum(lengths), dtype=torch.int64)
            full_meta = AttentionMeta.from_rope_meta(RopeMeta(seqlens, position_id), 1, freqs=freqs)
            sp_meta = AttentionMeta.from_rope_meta(RopeMeta(seqlens, position_id), world, freqs=freqs)
            full_rope = _build_rope_tables(freqs, hidden.dtype)
            expected = embedder(hidden).unsqueeze(0)
            for block in blocks:
                expected = block(expected, timestep, full_rope, full_meta)

            def check_metadata(
                module: torch.nn.Module,
                args: tuple,
                kwargs: dict[str, torch.Tensor],
                *,
                expected_freqs: torch.Tensor = freqs,
                expected_valid_length: int = sum(lengths),
            ) -> None:
                local_hidden, _, local_rope, block_meta = args
                local_cos, local_sin = local_rope
                assert local_cos.size(0) == 1
                assert local_sin.size(0) == 1
                expected_cos, expected_sin = expected_freqs.chunk(2, dim=-1)
                expected_local_cos = torch.zeros_like(local_cos[0])
                expected_local_sin = torch.zeros_like(local_sin[0])
                global_start = rank * local_hidden.size(1)
                chunk_cos = expected_cos[global_start : global_start + local_hidden.size(1)]
                chunk_sin = expected_sin[global_start : global_start + local_hidden.size(1)]
                expected_local_cos[: chunk_cos.size(0)] = chunk_cos
                expected_local_sin[: chunk_sin.size(0)] = chunk_sin
                torch.testing.assert_close(local_cos[0], expected_local_cos, rtol=0, atol=0)
                torch.testing.assert_close(local_sin[0], expected_local_sin, rtol=0, atol=0)
                assert block_meta.sp_size == world
                assert block_meta.valid_length == expected_valid_length
                if modulation and world > 1:
                    assert kwargs["token_sample_ids"].numel() == local_hidden.size(1)

            embedded_lengths: list[int] = []

            def check_embedding(
                module: torch.nn.Module,
                args: tuple,
                *,
                observed: list[int] = embedded_lengths,
            ) -> None:
                observed.append(args[0].size(0))

            handles = [block.register_forward_pre_hook(check_metadata, with_kwargs=True) for block in blocks]
            embedding_handle = embedder.register_forward_pre_hook(check_embedding)
            with patch.object(model, "_gather", wraps=model._gather) as gather:
                actual = model._run_sp_stage(
                    blocks,
                    hidden,
                    timestep,
                    sp_meta,
                    embedder=embedder,
                )
            assert gather.call_count == (1 if world > 1 else 0)
            embedding_handle.remove()
            local_length = (sum(lengths) + world - 1) // world
            assert embedded_lengths == [local_length]
            assert actual.shape == (1, sum(lengths), 32)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

            # Mix uses the same full-sequence boundary without an embedder.
            embedded = embedder(hidden)
            with patch.object(model, "_gather", wraps=model._gather) as gather:
                actual = model._run_sp_stage(blocks, embedded, timestep, sp_meta)
            assert gather.call_count == (1 if world > 1 else 0)
            for handle in handles:
                handle.remove()
            assert actual.shape == (1, sum(lengths), 32)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["ulysses", "kv_allgather"])
@pytest.mark.parametrize("world", [1, 4])
@pytest.mark.parametrize("modulation", [False, True])
def test_refiner_sp_matches_full_sequence(
    tmp_path: Path, joyov2_module: ModuleType, world: int, modulation: bool, mode: str
) -> None:
    mp.spawn(
        _check_refiner,
        args=(world, (tmp_path / "rendezvous").as_uri(), modulation, mode),
        nprocs=world,
        join=True,
    )


@pytest.mark.parametrize(
    ("lengths", "expected_ids"),
    [
        ([[2, 1], [7, 5], [1, 3]], [0, 1, *range(100, 107), 200, 2, *range(107, 112), 201, 202, 203]),
        ([[1], [1]], [0, 100]),
        ([[0, 2], [3, 4], [0, 1]], [100, 101, 102, 0, 1, 103, 104, 105, 106, 200]),
    ],
)
def test_full_modalities_preserve_sample_order(
    joyov2_module: ModuleType, lengths: list[list[int]], expected_ids: list[int]
) -> None:
    streams = [
        (torch.arange(sum(lens)).float() + stream * 100).unsqueeze(1).expand(-1, 3)
        for stream, lens in enumerate(lengths)
    ]
    packed = joyov2_module.JoyOV2Transformer3DModel._pack_modalities(streams, lengths)
    expected = torch.tensor(expected_ids).float().unsqueeze(1).expand(-1, 3)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


def _check_sp_wrapper(rank: int, world: int, rendezvous: str) -> None:
    from xllm.python.parallel import SequenceParallelMixin, sequence_parallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    sequence_parallel.collectives._groups[("dit_sp", "cpu")] = dist.group.WORLD
    wrapper = SequenceParallelMixin(sp_group="dit_sp")

    def forward(local: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, int]]:
        return {"x": (local["x"] + 5, -1)}

    # Includes a sequence shorter than SP, divisible lengths, and successive
    # requests with different padding so metadata cannot leak between calls.
    for length in (9, 1, 8, 3):
        x = torch.arange(3 * length).reshape(3, length).float()
        gathered, dim = wrapper.sequence_parallel_forward({"x": (x, -1)}, forward)["x"]
        assert dim == -1
        torch.testing.assert_close(gathered, x + 5, rtol=0, atol=0)
    dist.destroy_process_group()


def test_sp_wrapper_gathers_full_outputs(tmp_path: Path, joyov2_module: ModuleType) -> None:
    mp.spawn(_check_sp_wrapper, args=(4, (tmp_path / "wrapper").as_uri()), nprocs=4, join=True)
