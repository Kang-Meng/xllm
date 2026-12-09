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

"""Virtual-request geometry and cache ownership for the V4.1 PCP adapter."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from xllm.python import distributed
from xllm.python.attention.csa2_attention import Csa2AttentionBackend, CSA2SharedRuntime
from xllm.python.attention.dsa_metadata import DsaMetadata
from xllm.python.model_executor.cp_utils import CpContext
from xllm.python.model_executor.prefill_cp import build_prefill_cp_plan


def _context(rank: int) -> CpContext:
    # Hand-worked two-request example: Q=(7,3), prefix=(10,5), PCP=2.
    # Every rank owns two chunks per request, each rounded to widths (2,1).
    rows = [[0, 1, 6, -1, 7, -1], [2, 3, 4, 5, 8, 9]][rank]
    queries = [[0, 1, 2, 4], [0, 1, 2, 3, 4, 5]][rank]
    ends = [[2, 3, 4], [2, 4, 5, 6]][rank]
    sources = [[0, 0, 1], [0, 0, 1, 1]][rank]
    kv_lengths = [[12, 17, 6], [14, 16, 7, 8]][rank]
    shard = torch.tensor(rows)
    restore_index = torch.tensor([0, 1, 6, 7, 8, 9, 2, 4, 10, 11])
    rank_major_index = restore_index.new_zeros(12)
    rank_major_index.index_copy_(0, restore_index, torch.arange(restore_index.numel()))
    return CpContext(
        cp_size=2,
        cp_rank=rank,
        total_local=6,
        shard_index=shard,
        shard_gather_index=shard.clamp_min(0),
        shard_valid_mask=shard >= 0,
        restore_index=restore_index,
        rank_major_index=rank_major_index,
        query_index=torch.tensor(queries),
        q_cu_seqlens=ends,
        q_cu_seqlens_tensor=torch.tensor(ends, dtype=torch.int32),
        kv_gather_index=torch.empty(0, dtype=torch.int64),
        kv_cu_seqlens=[],
        segment_seq_indices=torch.tensor(sources),
        segment_kv_seq_lens=kv_lengths,
        segment_kv_seq_lens_tensor=torch.tensor(kv_lengths, dtype=torch.int32),
        has_prefix=True,
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_virtual_queries_preserve_absolute_causal_positions(rank: int) -> None:
    plan = build_prefill_cp_plan(_context(rank), (7, 3))
    positions = torch.tensor([10, 11, 12, 13, 14, 15, 16, 5, 6, 7])
    local_positions = plan.shard(positions)
    offset = 0
    for length, kv_end in zip(plan.local_q_lens, plan.context.segment_kv_seq_lens):
        torch.testing.assert_close(local_positions[offset : offset + length], torch.arange(kv_end - length, kv_end))
        offset += length


@pytest.mark.parametrize(("rank", "noncontiguous"), [(0, False), (1, False), (1, True)])
def test_restore_gathers_cp_group_and_excludes_padding(
    monkeypatch: pytest.MonkeyPatch, rank: int, noncontiguous: bool
) -> None:
    global_rows = torch.arange(30).view(10, 3)
    plans = [build_prefill_cp_plan(_context(rank), (7, 3)) for rank in (0, 1)]
    gathered = []
    for plan in plans:
        real = plan.shard(global_rows)
        padded = torch.zeros((6, 3), dtype=real.dtype)
        padded.index_copy_(0, plan.context.query_index, real)
        gathered.append(padded)

    plan = plans[rank]
    local = plan.shard(global_rows)
    if noncontiguous:
        local = local.T.contiguous().T

    def gather(value: torch.Tensor, dim: int, size: int, name: str) -> torch.Tensor:
        assert dim == 0 and size == 2 and name == "cp"
        torch.testing.assert_close(value, gathered[rank])
        assert value.is_contiguous()
        if rank == 1 and not noncontiguous:
            assert value is local
        return torch.cat(gathered)

    monkeypatch.setattr(distributed, "all_gather", gather, raising=False)
    torch.testing.assert_close(plan.restore(local), global_rows)


def _metadata() -> DsaMetadata:
    lengths = torch.tensor([17, 8], dtype=torch.int32)
    queries = torch.tensor([7, 3], dtype=torch.int32)
    empty = torch.empty(0, dtype=torch.int32)
    return DsaMetadata(
        layer_id=0,
        seq_lens=lengths,
        seq_lens_q=queries,
        actual_seq_lengths_kv=lengths.cumsum(0),
        actual_seq_lengths_query=queries.cumsum(0),
        kv_cu_seq_lens=torch.tensor([0, 17, 25], dtype=torch.int32),
        max_seqlen_kv=lengths.max(),
        max_seqlen_q=queries.max(),
        max_query_len=7,
        max_seq_len=17,
        input_positions=torch.arange(10),
        c4_pad_positions=empty,
        c128_pad_positions=empty,
        start_pos=lengths - queries,
        block_tables=[[torch.tensor([[2, 4], [7, 9]], dtype=torch.int32)]],
        slot_mappings=[[torch.arange(10)]],
    )


def test_virtual_cache_view_keeps_original_slots_and_tables() -> None:
    source = _metadata()
    plan = build_prefill_cp_plan(_context(0), (7, 3))
    view = plan.query_metadata(source)
    assert view is not source
    assert view.block_tables[0][0].tolist() == [[2, 4], [2, 4], [7, 9]]
    assert source.block_tables[0][0].tolist() == [[2, 4], [7, 9]]
    assert source.seq_lens.tolist() == [17, 8]
    assert view.slot_mappings is source.slot_mappings
    assert view.seq_lens.tolist() == [17, 17, 8]


def test_host_lengths_do_not_require_device_index_readback() -> None:
    plan = build_prefill_cp_plan(_context(0), (7, 3))
    plan = replace(plan, source_requests=plan.source_requests.to("meta"))
    torch.testing.assert_close(plan.expand_requests(torch.tensor([17, 8])), torch.tensor([17, 17, 8]))


def test_rejects_context_that_disagrees_with_native_query_segments() -> None:
    with pytest.raises(ValueError, match="disagree"):
        build_prefill_cp_plan(replace(_context(0), q_cu_seqlens=[4]), (7, 3))


@pytest.mark.parametrize("rank", [0, 1])
def test_csa2_virtual_tail_matches_global_queries(rank: int) -> None:
    torch.manual_seed(47)
    metadata = _metadata()
    q = torch.randn(10, 2, 4)
    kv = torch.randn(10, 4)
    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size = 4
    backend.scale = 0.5
    backend._kv_caches = [SimpleNamespace(swa=None)]
    backend._resolve_cache_mapping = lambda *_: SimpleNamespace(ori_cache_idx=0)
    layer = SimpleNamespace(mode=SimpleNamespace(compress_ratio=0), layer_id=0, attn_sink=torch.randn(2))
    # No historical SWA cache: positions still carry their real prefix offsets.
    metadata.block_tables = []
    expected = backend._csa2_attention(q, kv, layer, metadata, [7, 3], metadata.seq_lens, None, CSA2SharedRuntime())
    plan = build_prefill_cp_plan(_context(rank), (7, 3))
    view = plan.query_metadata(metadata)
    actual = backend._csa2_attention(
        plan.shard(q),
        kv,
        layer,
        view,
        list(plan.local_q_lens),
        plan.context.segment_kv_seq_lens_tensor,
        None,
        CSA2SharedRuntime(),
        plan,
    )
    torch.testing.assert_close(actual, plan.shard(expected))


@pytest.mark.parametrize("scenario", ["plain", "engram", "empty_owner"])
def test_model_pcp_forward_keeps_local_rows_and_restores_outputs(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Two lockstep ranks execute the real model/CSA2 over two prefill chunks.

    The collective is a CPU rendezvous, not an HCCL substitute. Inspect every
    rank's persistent caches as well as global hidden and auxiliary outputs.
    """
    import xllm.python.model_executor.executor as executor
    import xllm.python.model_executor.runners.eager as eager
    from tests.python.test_deepseek_v41_model import (
        _DEEPSEEK_V41_FORWARD_CONFIG,
        _make_csa2_backend,
        _random_init_v41,
        _V41ForwardHarness,
    )
    from xllm.python.model_executor.forward_context import get_forward_context
    from xllm.python.models.deepseek_v41 import DeepseekV41Config, DeepseekV41ForCausalLM, DeepseekV41W8A8MoE

    # The production executor deliberately rejects CPU serving. Bind its real
    # CSA2 implementation explicitly for this CPU kernel-reference harness.
    monkeypatch.setattr(
        executor,
        "_create_attention_backend",
        lambda _attention, _device, _dtype, config, *args, **kwargs: _make_csa2_backend(
            DeepseekV41Config.from_dict(config)
        ),
    )

    config = {
        **_DEEPSEEK_V41_FORWARD_CONFIG,
        "engram_layer_ids": [1] if scenario == "engram" else [],
        "device": "cpu",
        "dtype": torch.float32,
        "layers_to_capture": [1, 4],
    }
    torch.manual_seed(53)
    baseline = DeepseekV41ForCausalLM(config)
    _random_init_v41(baseline)
    reference = _V41ForwardHarness(baseline, config, 2, torch.float32)
    assert baseline.model.aux_hidden_capture.enabled
    ranks = []
    local_rows: list[list[int]] = [[], []]
    for rank in (0, 1):
        rank_config = {**config, "cp_size": 2, "cp_rank": rank}
        model = DeepseekV41ForCausalLM(rank_config)
        model.load_state_dict(baseline.state_dict())
        model.model.layers[0].register_forward_pre_hook(
            lambda _, args, rank=rank: local_rows[rank].append(args[0].size(0))
        )
        if scenario in ("plain", "empty_owner"):
            # Exercise the portable W8A8/EP handoff without substituting the
            # model or attention: its expert math stays the existing CPU MoE.
            # Real EP/HCCL kernel validation is a separate NPU experiment.
            class GlobalRowsMoE(DeepseekV41W8A8MoE):
                def __init__(self, wrapped: torch.nn.Module) -> None:
                    torch.nn.Module.__init__(self)
                    self.wrapped = wrapped
                    self.cfg = replace(wrapped.cfg, ep_size=2)
                    self.moe_tp_size = 1

                def forward(
                    self,
                    hidden: torch.Tensor,
                    input_ids: torch.Tensor | None = None,
                    post_norm: torch.nn.Module | None = None,
                ) -> torch.Tensor:
                    expected_rows = 1 if scenario == "empty_owner" else 10
                    assert hidden.size(0) == expected_rows
                    assert input_ids is None  # W8A8 gates do not consume token IDs.
                    return self.wrapped(hidden, input_ids, post_norm=post_norm)

            for layer in model.model.layers:
                layer.mlp = GlobalRowsMoE(layer.mlp)
        ranks.append(_V41ForwardHarness(model, rank_config, 2, torch.float32))

    def native_plan(q_lens, kv_lens, size, rank, device):
        assert size == 2
        if scenario == "empty_owner":
            assert tuple(q_lens) == (1, 0)
            ctx = _context(rank)
            rows = torch.tensor([0, -1] if rank == 0 else [-1, -1])
            queries = torch.tensor([0] if rank == 0 else [], dtype=torch.int64)
            ends = [1] if rank == 0 else []
            kv_ends = [kv_lens[0]] if rank == 0 else []
            return replace(
                ctx,
                total_local=2,
                shard_index=rows,
                shard_gather_index=rows.clamp_min(0),
                shard_valid_mask=rows >= 0,
                restore_index=torch.tensor([0]),
                rank_major_index=torch.zeros(4, dtype=torch.int64),
                query_index=queries,
                q_cu_seqlens=ends,
                q_cu_seqlens_tensor=torch.tensor(ends, dtype=torch.int32),
                segment_seq_indices=torch.tensor([0] if rank == 0 else [], dtype=torch.int64),
                segment_kv_seq_lens=kv_ends,
                segment_kv_seq_lens_tensor=torch.tensor(kv_ends, dtype=torch.int32),
            )
        assert tuple(q_lens) == (7, 3)
        ctx = _context(rank)
        prefix = [kv_lens[i] - q_lens[i] for i in (0, 1)]
        old_prefix = [10, 5]
        ends = [
            end - old_prefix[src] + prefix[src] for end, src in zip(ctx.segment_kv_seq_lens, ctx.segment_seq_indices)
        ]
        return replace(ctx, segment_kv_seq_lens=ends, segment_kv_seq_lens_tensor=torch.tensor(ends, dtype=torch.int32))

    monkeypatch.setattr(eager, "build_cp_context", native_plan)
    rendezvous = Barrier(2, timeout=20)
    slots: list[torch.Tensor | None] = [None, None]

    def gather(value: torch.Tensor, dim: int, size: int, name: str) -> torch.Tensor:
        assert dim == 0 and size == 2 and name == "cp"
        assert value.is_floating_point()  # No unused token-ID collectives.
        rank = get_forward_context().cp_context.cp_rank
        slots[rank] = value.clone()
        rendezvous.wait()
        result = torch.cat(slots)
        rendezvous.wait()
        return result

    monkeypatch.setattr(distributed, "all_gather", gather, raising=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for chunk in range(2):
            q_lens = [1, 0] if scenario == "empty_owner" else [7, 3]
            ids = (torch.arange(sum(q_lens)) + 11 * chunk) % baseline.cfg.vocab_size
            positions = torch.cat([torch.arange(n) + n * chunk for n in q_lens])
            lengths = [n * (chunk + 1) for n in q_lens]

            def step(
                harness: _V41ForwardHarness,
                ids: torch.Tensor = ids,
                positions: torch.Tensor = positions,
                lengths: list[int] = lengths,
                q_lens: list[int] = q_lens,
                chunk: int = chunk,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                with torch.inference_mode():
                    output = harness.step(
                        ids, positions, lengths, q_lens, is_prefill=chunk == 0, is_chunked_prefill=chunk > 0
                    )
                assert isinstance(output, tuple)
                return output

            expected = step(reference)
            assert expected[1].shape == (sum(q_lens), 2 * baseline.cfg.hidden_size)
            futures = [pool.submit(step, harness) for harness in ranks]
            for future in futures:
                torch.testing.assert_close(future.result(), expected, atol=2e-5, rtol=2e-5)
    assert local_rows == ([[1, 1], [0, 0]] if scenario == "empty_owner" else [[4, 4], [6, 6]])
    for harness in ranks:
        for actual, expected in zip(harness.layer_caches, reference.layer_caches):
            for name in ("swa", "key", "index", "indexer_scale", "compress_kv_state", "compress_score_state"):
                left, right = getattr(actual, name), getattr(expected, name)
                if left is not None:
                    torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)
