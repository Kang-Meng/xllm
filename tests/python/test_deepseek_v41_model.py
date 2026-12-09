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

"""DeepSeek-V4.1 Python model (``deepseek_v41.py``): config parsing, CSA2 plan,
structure, weight loading, forward path, the V4.1 quant kernels inlined in
deepseek_v41 (pure torch; the quant helpers are device-agnostic), and the engram
model integration (decoder routing, graph staging/replay, reconcile, gate).
Pure ``EngramEmbedding`` component tests live in ``test_deepseek_v41_engram.py``.

The forward tests drive :class:`DeepseekV41ForCausalLM` through
:class:`ModelExecutor` with the CSA2 attention backend and synthetic cache /
metadata structures. V4.1 is NPU-only (the backend has no CPU/CUDA path), so
those tests are marked ``npu_only`` and skip elsewhere.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.python._engram_reference import _reference_engram_lookup
from xllm.python import kernels
from xllm.python.attention import csa2_attention
from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa2_attention import (
    Csa2AttentionBackend,
    Csa2LayerContext,
    CSA2SharedRuntime,
    _indexer_score,
    _indexer_topk,
    _quantize_indexer_rows_int8,
    _select_candidate_blocks,
    _v41_compressor_swa_gate,
    _window_visible_idxs,
    apply_interleaved_rope,
)
from xllm.python.attention.dsa_metadata import (
    DSA_CACHE_SLIDING_WINDOW,
    DSA_CACHE_TOKEN,
    DsaMetadata,
    DsaMetadataBuilder,
    build_cache_specs_v41,
)
from xllm.python.model_executor.executor import ModelExecutor
from xllm.python.model_executor.forward_context import (
    AclGraphExecutionState,
    ForwardContext,
    forward_context,
)
from xllm.python.models import deepseek_v4 as v4
from xllm.python.models import deepseek_v41 as dq
from xllm.python.models.deepseek_v41 import (
    CSA2_MODE_FULL,
    CSA2_MODE_REINDEX,
    CSA2_MODE_REUSE,
    CSA2_MODE_SWA,
    V41_QUANT_ASCEND,
    V41_QUANT_FP8,
    V41_QUANT_NONE,
    CSA2LayerMode,
    CSA2LayerPlan,
    DeepseekV41Config,
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    DeepseekV41MoE,
)
from xllm.python.models.deepseek_v41_engram import (
    ENGRAM_IMAGE_SENTINEL_BASE_ID,
    ENGRAM_STORAGE_INT8,
    Engram,
    EngramEmbedding,
    EngramLayout,
    load_quarot_gate_unrotate,
)
from xllm.python.registry import get_model_class


# DeepSeek-V4.1 is NPU-only: ModelExecutor binds the CSA2 attention backend,
# which has no CPU/CUDA implementation. Tests that drive the executor skip on
# hosts without an NPU instead of monkeypatching a backend in.
def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


npu_only = pytest.mark.skipif(
    not _npu_available(),
    reason="DeepSeek-V4.1 requires an NPU attention backend",
)


def _active_device() -> torch.device:
    """NPU when present (the only supported V4.1 platform); CPU for skip-guarded runs."""
    return torch.device("npu:0") if _npu_available() else torch.device("cpu")


# Reference V4.1 Flash config fields (adaptation report 1.4), with the full
# 43-entry compress_ratios layout: [0,0] + [2]*18 + [1]*20 + draft tail [0,0,0].
_DEEPSEEK_V41_CONFIG = {
    "model_type": "deepseek_v41",
    "architectures": ["DeepseekV41ForCausalLM"],
    "hidden_size": 5120,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "head_dim": 512,
    "vocab_size": 129280,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000.0,
    "max_position_embeddings": 1048576,
    "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "type": "yarn"},
    "q_lora_rank": 1280,
    "qk_rope_head_dim": 64,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "compress_rope_theta": 160000.0,
    "window_size": 128,
    "sliding_window": 128,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 512,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "engram_layer_ids": [1, 14],
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_compressed_vocab_size": 99092,
    "engram_pad_token_id": 2,
    "num_nextn_predict_layers": 3,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
    "n_activated_experts": 6,
    "n_routed_experts": 384,
    "moe_intermediate_size": 2304,
    "n_shared_experts": 1,
    "scoring_func": "sqrtsoftplus",
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "swiglu_limit": 10.0,
    "image_token_id": 129264,
    "first_k_dense_replace": 0,
    "tie_word_embeddings": False,
}


# Small geometry for construction / weight-loading tests (6 layers: 0-1 SWA,
# 2-3 encoder CSA2 with Full at 2, 4-5 decoder with Full at 4).
#
# Engram is shrunk to a testable bucket layout: with engram_vocab_size 64 the
# layout draws its primes from 63 upward (67, 71, 73, 79 -> 290 rows), the
# injected token_map covers the 64-id vocabulary and compresses onto 16 ids,
# and layer 1 alone carries the module.
def _engram_test_token_map() -> list[int]:
    return (torch.arange(64) % 16).tolist()


_ENGRAM_TINY_OVERRIDE = {
    "engram_layer_ids": [1],
    "engram_num_embeddings": [290],
    "engram_max_ngram_size": 3,
    "engram_vocab_size": 64,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_compressed_vocab_size": 16,
    "engram_pad_token_id": 0,
    "engram_token_map": _engram_test_token_map(),
}

_DEEPSEEK_V41_TINY_CONFIG = {
    **_DEEPSEEK_V41_CONFIG,
    **_ENGRAM_TINY_OVERRIDE,
    "num_hidden_layers": 6,
    "hidden_size": 128,
    "num_attention_heads": 4,
    "head_dim": 32,
    "q_lora_rank": 32,
    "o_lora_rank": 16,
    "o_groups": 2,
    "qk_rope_head_dim": 8,
    "vocab_size": 64,
    "n_routed_experts": 4,
    "n_activated_experts": 2,
    "moe_intermediate_size": 32,
    "index_n_heads": 2,
    "index_head_dim": 16,
    "index_topk": 4,
    "compress_ratios": [0, 0, 2, 2, 1, 1],
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 4],
}

# Forward-path geometry (contract section 5): head_dim 64 and index_head_dim 32
# satisfy the QDQ group divisibility; index sources [2, 4, 5] make layer 5 a
# Reindex layer consuming layer 4's candidate pool.
_DEEPSEEK_V41_FORWARD_CONFIG = {
    **_DEEPSEEK_V41_TINY_CONFIG,
    "num_attention_heads": 2,
    "head_dim": 64,
    "qk_rope_head_dim": 16,
    "index_head_dim": 32,
    "max_position_embeddings": 64,
    "window_size": 8,
    "sliding_window": 8,
    "index_source_layer_ids": [2, 4, 5],
    "candidate_source_layer_id": 4,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 4,
}


def test_config_from_dict_and_defaults() -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_CONFIG)
    assert cfg.model_type == "deepseek_v41"
    assert cfg.n_layers == 40
    assert cfg.q_lora_rank == 1280
    assert cfg.n_routed_experts == 384
    assert cfg.kv_source_layer_ids == [2, 8, 14, 20]
    assert cfg.index_source_layer_ids == [2, 8, 14, 20, 24, 28, 32, 36]
    assert cfg.candidate_source_layer_id == 20
    assert cfg.engram_layer_ids == [1, 14]
    assert cfg.engram_pad_token_id == 2
    assert cfg.image_token_id == 129264
    # Sparse dict: V4.1 defaults, the n_layers alias, no fabricated cache
    # groups and no hash routing.
    sparse = DeepseekV41Config.from_dict({"model_type": "deepseek_v41", "n_layers": 6})
    assert sparse.n_layers == 6
    assert sparse.rms_norm_eps == 1e-20
    assert sparse.compress_ratios == [0] * 6
    assert sparse.n_hash_layers == 0


@pytest.mark.parametrize("ratio", [-1, 3, 8, 128])
def test_config_rejects_unsupported_compress_ratios(ratio: int) -> None:
    with pytest.raises(ValueError, match="unsupported DeepSeek-V4.1 compression ratio"):
        DeepseekV41Config.from_dict({**_DEEPSEEK_V41_CONFIG, "compress_ratios": [ratio] * 40})


# ---------------------------------------------------------------------------
# CSA2 layer plan (semantics doc section 3)
# ---------------------------------------------------------------------------


def test_csa2_plan_matches_reference_layer_assignment() -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_CONFIG)
    plan = CSA2LayerPlan.build(cfg.n_layers, cfg.compress_ratios, cfg.kv_source_layer_ids, cfg.index_source_layer_ids)
    # No cross-layer CED hidden capture exists in the reference: every
    # kv-source layer compresses its OWN attention input.
    full_layers = {2, 8, 14, 20}
    reindex_layers = {24, 28, 32, 36}
    encoder_group_source = {
        **{layer: 2 for layer in range(2, 8)},
        **{layer: 8 for layer in range(8, 14)},
        **{layer: 14 for layer in range(14, 20)},
        **{layer: 20 for layer in range(20, 40)},
    }
    for layer_id in range(cfg.n_layers):
        mode = plan.mode(layer_id)
        if layer_id in (0, 1):
            assert mode.mode == CSA2_MODE_SWA
            assert mode.compress_ratio == 0
        elif layer_id in full_layers:
            assert mode.mode == CSA2_MODE_FULL
            assert mode.main_kv_source_layer == layer_id
        elif layer_id in reindex_layers:
            assert mode.mode == CSA2_MODE_REINDEX
            assert mode.main_kv_source_layer == 20
        else:
            assert mode.mode == CSA2_MODE_REUSE
            assert mode.main_kv_source_layer == encoder_group_source[layer_id]
        if layer_id >= 2:
            assert mode.compress_ratio == (2 if layer_id < 20 else 1)


@pytest.mark.parametrize(
    ("n_layers", "ratios", "kv_sources", "index_sources"),
    [
        (40, [1] * 40, [45], [45, 2]),  # kv source out of range
        (40, [1] * 40, [2], [8]),  # kv source not an index source
        (40, [1] * 40, [8], [2, 8]),  # index source before any kv source
        (40, [0] * 40, [2], [2, 8]),  # zero ratio on a kv source
    ],
)
def test_csa2_plan_rejects_invalid_source_layouts(
    n_layers: int,
    ratios: list[int],
    kv_sources: list[int],
    index_sources: list[int],
) -> None:
    with pytest.raises(ValueError):
        CSA2LayerPlan.build(n_layers, ratios, kv_sources, index_sources)


# ---------------------------------------------------------------------------
# Module layout / structure (semantics doc sections 2.6, 5, 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 2])
def test_attention_output_projection_weight_packing_preserves_groups(tp_size: int) -> None:
    config = {**_DEEPSEEK_V41_TINY_CONFIG, "tp_size": tp_size, "engram_layer_ids": []}
    cfg = DeepseekV41Config.from_dict(config)
    model = DeepseekV41Model(cfg, torch.float32, torch.device("cpu"), config=config)
    attention = model.layers[0].self_attn
    with torch.no_grad():
        attention.o_a_proj.weight.normal_()
    original = attention.o_a_proj.weight.detach().view(attention.n_local_groups, cfg.o_lora_rank, -1).clone()
    inputs = torch.randn(3, attention.n_local_groups, original.size(-1))
    expected = torch.einsum("tgd,grd->tgr", inputs, original)

    attention._prepare_o_a_bmm_weight()
    packed = attention.o_a_proj.weight
    assert packed.is_contiguous()
    assert packed.shape == (attention.n_local_groups, original.size(-1), cfg.o_lora_rank)
    actual = torch.bmm(inputs.transpose(0, 1), packed).transpose(0, 1)
    torch.testing.assert_close(actual, expected)
    attention._prepare_o_a_bmm_weight()
    assert attention.o_a_proj.weight.data_ptr() == packed.data_ptr()


def test_dsa_cp_rejects_pcp_topology() -> None:
    config = {**_DEEPSEEK_V41_TINY_CONFIG, "enable_dsa_cp": True, "cp_size": 2, "engram_layer_ids": []}
    cfg = DeepseekV41Config.from_dict(config)
    with pytest.raises(ValueError, match="enable_dsa_cp cannot be combined with cp_size"):
        DeepseekV41Model(cfg, torch.float32, torch.device("cpu"), config=config)


def test_dsa_cp_rejects_uneven_head_shards_at_construction() -> None:
    config = {
        **_DEEPSEEK_V41_TINY_CONFIG,
        "enable_dsa_cp": True,
        "tp_size": 2,
        "num_attention_heads": 3,
        "engram_layer_ids": [],
    }
    cfg = DeepseekV41Config.from_dict(config)
    with pytest.raises(ValueError, match="n_heads divisible by tp_size"):
        DeepseekV41Model(cfg, torch.float32, torch.device("cpu"), config=config)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("batch_kind", ["prefill", "chunked_prefill", "decode", "decode_graph", "mixed", "dummy"])
@pytest.mark.parametrize("fc1", [False, True])
def test_dsa_cp_all_batch_types_match_original_tp(
    monkeypatch: pytest.MonkeyPatch, rank: int, batch_kind: str, fc1: bool
) -> None:
    from xllm.python import distributed
    from xllm.python.layers.sequence_parallel import sp_shard
    from xllm.python.layers.sequence_parallel_metadata import SpMetadata
    from xllm.python.model_executor.dsa_cp import get_current_dsa_cp_runtime

    config = {**_DEEPSEEK_V41_TINY_CONFIG, "tp_size": 2, "tp_rank": rank, "engram_layer_ids": []}
    enabled_config = {**config, "enable_dsa_cp": True}
    enabled_model = DeepseekV41Model(
        DeepseekV41Config.from_dict(enabled_config), torch.float32, torch.device("cpu"), config=enabled_config
    )
    baseline_model = DeepseekV41Model(
        DeepseekV41Config.from_dict(config), torch.float32, torch.device("cpu"), config=config
    )
    enabled = enabled_model.layers[0].self_attn
    baseline = baseline_model.layers[0].self_attn
    torch.manual_seed(42)
    with torch.no_grad():
        for parameter in enabled.parameters():
            parameter.uniform_(-0.1, 0.1)
        baseline_state = dict(enabled.state_dict())
        head_width = baseline.q_b_proj.weight.size(0)
        baseline_state["q_b_proj.weight"] = enabled.q_b_proj.weight[rank * head_width : (rank + 1) * head_width]
        heads = baseline.attn_sink.numel()
        baseline_state["attn_sink"] = enabled.attn_sink[rank * heads : (rank + 1) * heads]
        baseline.load_state_dict(baseline_state)

    q_lens = [2, 1] if batch_kind in ("mixed", "prefill", "chunked_prefill") else [1]
    tokens = sum(q_lens)
    backend = object.__new__(Csa2AttentionBackend)
    backend.window_size, backend.scale = 2, enabled.head_dim**-0.5
    backend._kv_caches = [SimpleNamespace(swa=None)]
    backend._resolve_cache_mapping = lambda *_: SimpleNamespace(ori_cache_idx=0)
    backend._current_forward_metadata = lambda: context.metadata
    backend._shared_runtime = CSA2SharedRuntime
    reference = None
    exchange_calls = 0

    def _execute(q: torch.Tensor, kv: torch.Tensor, layer: dq.DeepseekV41Attention) -> torch.Tensor:
        nonlocal reference
        runtime = get_current_dsa_cp_runtime()
        if layer is enabled and batch_kind != "decode_graph":
            assert runtime is not None
            assert q.shape == (runtime.plan.end - runtime.plan.start, enabled.cfg.n_heads, enabled.head_dim)
            ctx = layer._csa2_ctx
            full_q = layer.q_b_proj(ctx.qr).view(tokens, enabled.cfg.n_heads, enabled.head_dim)
            full_q = apply_interleaved_rope(full_q, ctx.positions, ctx.cos_sin_cache)
            reference = backend._csa2_attention(
                full_q,
                kv,
                layer,
                context.metadata.dsa_metadata,
                q_lens,
                context.metadata.dsa_metadata.seq_lens,
                None,
                CSA2SharedRuntime(),
            )
            actual = backend.execute_csa2_layer(q, kv, layer)
            torch.testing.assert_close(actual, runtime.plan.shard(reference))
            return actual
        assert runtime is None
        assert q.shape[1] == heads
        return backend.execute_csa2_layer(q, kv, layer)

    def _exchange(send: torch.Tensor, world_size: int, group_name: str) -> torch.Tensor:
        nonlocal exchange_calls
        exchange_calls += 1
        runtime = get_current_dsa_cp_runtime()
        assert world_size == 2 and group_name == "tp" and reference is not None
        plan = runtime.plan
        padded = reference.new_zeros((plan.tokens_per_rank, enabled.cfg.n_heads, enabled.head_dim))
        padded[: plan.end - plan.start] = plan.shard(reference)
        expected = padded.view(plan.tokens_per_rank, 2, heads, enabled.head_dim).permute(1, 0, 2, 3)
        torch.testing.assert_close(send, expected.reshape(-1, heads, enabled.head_dim))
        received = reference.new_zeros((plan.tokens_per_rank * 2, heads, enabled.head_dim))
        received[:tokens] = reference[:, rank * heads : (rank + 1) * heads]
        return received

    monkeypatch.setattr(distributed, "all_to_all", _exchange, raising=False)
    monkeypatch.setattr(distributed, "tp_all_reduce", lambda x: x)
    projection_layouts = []

    def sp_projection(linear: nn.Module, value: torch.Tensor, layout: SpMetadata) -> torch.Tensor:
        assert value.size(0) == tokens
        projection_layouts.append(layout)
        return sp_shard(linear(value), layout)

    monkeypatch.setattr(dq, "sp_row_parallel_projection", sp_projection)
    metadata = SimpleNamespace(
        is_prefill=batch_kind in ("prefill", "dummy"),
        is_chunked_prefill=batch_kind in ("mixed", "chunked_prefill"),
        is_mixed=batch_kind == "mixed",
        is_dummy=batch_kind == "dummy",
        dsa_graph_mode=batch_kind == "decode_graph",
        dsa_metadata=SimpleNamespace(
            seq_lens_q=torch.tensor(q_lens),
            seq_lens=torch.tensor(q_lens) + 7,
            block_tables=[],
            slot_mappings=[],
            is_acl_graph=batch_kind == "decode_graph",
        ),
    )
    hidden, positions = torch.randn(tokens, enabled.cfg.hidden_size), torch.arange(tokens)
    cos_sin_cache = torch.cat([torch.ones(tokens, 4), torch.zeros(tokens, 4)], dim=-1)
    context = ForwardContext(SimpleNamespace(execute_csa2_layer=_execute), torch.device("cpu"), metadata, [])
    with torch.no_grad(), forward_context(context):
        expected = baseline(hidden, positions, cos_sin_cache)
    context = ForwardContext(SimpleNamespace(execute_csa2_layer=_execute), torch.device("cpu"), metadata, [])
    layout = SpMetadata.from_execution_rows(tokens, 2, rank) if fc1 else None
    with torch.no_grad(), forward_context(context):
        actual = enabled(hidden, positions, cos_sin_cache, sp_metadata=layout)
        torch.testing.assert_close(actual, sp_shard(expected, layout) if fc1 else expected)
    assert exchange_calls == int(batch_kind != "decode_graph")
    assert len(projection_layouts) == int(fc1)


def _tiny_model() -> DeepseekV41Model:
    """Tiny model with the injected engram token map (construction tests)."""
    return DeepseekV41Model(
        DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG),
        torch.float32,
        torch.device("cpu"),
        config=_DEEPSEEK_V41_TINY_CONFIG,
    )


def test_v41_indexer_uses_independent_key_path() -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    attention = _tiny_model().layers[2].self_attn
    indexer = attention.indexer
    assert indexer is not None
    columns = (2 * torch.arange(cfg.index_head_dim) + 1) % cfg.head_dim
    factors = torch.arange(1, cfg.index_head_dim + 1, dtype=torch.float32)
    with torch.no_grad():
        indexer.wk.weight.zero_()
        indexer.wk.weight[torch.arange(cfg.index_head_dim), columns] = factors
        indexer.k_norm.weight.fill_(1.0)
    latent = torch.arange(2 * cfg.head_dim, dtype=torch.float32).reshape(2, cfg.head_dim) / cfg.head_dim
    selected = latent[:, columns] * factors
    expected = torch.nn.functional.rms_norm(selected, (cfg.index_head_dim,), eps=cfg.rms_norm_eps)
    torch.testing.assert_close(attention.indexer_key(latent), expected)


def test_moe_bias_vl_shifts_only_visual_tokens() -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    model = _tiny_model()
    moe = model.layers[2].mlp
    # gate_bias_vl exists but is unloaded until the checkpoint provides it;
    # V4.1 removed hash routing (no tid2eid).
    assert moe.gate_bias_vl.shape == (cfg.n_routed_experts,)
    assert moe.gate_bias_vl_loaded is False

    moe.gate_bias_vl_loaded = True
    with torch.no_grad():
        moe.gate_bias_vl.fill_(1.5)
    gate_input = torch.zeros(2, cfg.hidden_size)
    input_ids = torch.tensor([1, cfg.image_token_id])
    logits, scores = moe._selection_logits(gate_input, input_ids)
    # Only the image token's SELECTION logits shift by bias_vl; the unbiased
    # scores (which carry the routing weights) are modality-independent.
    assert torch.allclose(logits[1], logits[0] + 1.5)
    assert torch.allclose(scores[1], scores[0])
    # Text-only tokens route on the unshifted scores.
    text_logits, _ = moe._selection_logits(gate_input, None)
    assert torch.allclose(text_logits, scores.expand(2, -1))


class _RowIndexRoundingGate(nn.Module):
    """CPU gate with deterministic FP32 roundoff tied to call-local row indices."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.tensor([[0.25, -0.5], [0.75, 0.125]], dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, gate_input: torch.Tensor) -> torch.Tensor:
        assert gate_input.dtype == self.weight.dtype == torch.float32
        logits = torch.nn.functional.linear(gate_input, self.weight)
        row_roundoff = torch.arange(gate_input.shape[0], dtype=torch.float32, device=gate_input.device) * 2**-20
        logits[:, 0] += row_roundoff
        return logits


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41", "deepseek_v41_dspark"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("token_counts", [(3, 1, 0, 2), (0, 0, 0, 0), (3, 1, 1, 2)])
@pytest.mark.parametrize("dp_rank", range(4))
@pytest.mark.parametrize("with_norm", [False, True])
def test_moe_dp_gathers_locally_normalized_hidden_and_precomputed_logits(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    dtype: torch.dtype,
    token_counts: tuple[int, ...],
    dp_rank: int,
    with_norm: bool,
) -> None:
    gate = _RowIndexRoundingGate()
    moe_class = v4.DeepseekV4MoE if model_type == "deepseek_v4" else dq.DeepseekV41W8A8MoE
    moe = moe_class.__new__(moe_class)
    nn.Module.__init__(moe)
    moe.dp_size = 4
    moe.gate = gate
    moe.num_total_experts = gate.weight.shape[0]
    moe.dp_rank = dp_rank
    moe.hash_layer = False
    moe.scoring_func = "sigmoid"
    moe.topk = 1
    moe.routed_scaling = 1.0
    config_class = v4.DeepseekV4Config if model_type == "deepseek_v4" else dq.DeepseekV41Config
    moe.cfg = config_class(model_type=model_type, ep_size=2, tp_size=1, swiglu_limit=0.0)
    compact = min(token_counts) > 0
    if compact:
        moe.cfg.cp_size = 4
    moe.moe_tp_size = 1
    moe.start_expert_id = 0
    moe.num_experts_per_rank = 2
    moe.uses_mx_formats = False
    moe.w4a8_dynamic = False
    moe.shared_expert_gate_is_loaded = False
    for name in (
        "experts_w13",
        "experts_w2",
        "experts_w13_scale",
        "experts_w2_scale",
        "experts_w13_offset",
        "experts_w2_offset",
    ):
        setattr(moe, name, None)
    padded_rows = max(1, max(token_counts))
    raw_inputs = [
        torch.tensor([[0.5, -0.25], [1.25, 0.5], [-0.5, 1.5]], dtype=dtype)[:count] + rank + 2**-12
        for rank, count in enumerate(token_counts)
    ]
    local_ids = [torch.arange(count, dtype=torch.int64) + rank * 10 for rank, count in enumerate(token_counts)]

    norm_inputs: list[torch.Tensor] = []
    gate_inputs: list[torch.Tensor] = []
    gather_kinds: list[str] = []
    reduction_dtypes: list[torch.dtype] = []

    def apply_norm(hidden: torch.Tensor, post_norm: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        norm_inputs.append(hidden.clone())
        normalized = hidden * 0.5
        return normalized, normalized.float()

    original_gate = gate.forward

    def record_gate(gate_input: torch.Tensor) -> torch.Tensor:
        gate_inputs.append(gate_input.clone())
        return original_gate(gate_input)

    def all_gather(tensor: torch.Tensor, **kwargs: object) -> torch.Tensor:
        assert kwargs == {"dim": 0, "world_size": 4, "group_name": "dp"}
        if not gather_kinds:
            expected = torch.nn.functional.pad(
                normalized_inputs[dp_rank], (0, 0, 0, padded_rows - token_counts[dp_rank])
            )
            output = gathered_hidden
            kind = "hidden"
        elif gather_kinds == ["hidden"]:
            expected = torch.nn.functional.pad(local_logits[dp_rank], (0, 0, 0, padded_rows - token_counts[dp_rank]))
            output = gathered_logits
            kind = "logits"
        else:
            raise AssertionError("Precomputed non-hash logits do not need input_ids communication")
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        gather_kinds.append(kind)
        return output.clone()

    def compact_gather(tensor, counts, rank):
        assert compact and tuple(counts) == token_counts and rank == dp_rank
        kind = "hidden" if not gather_kinds else "logits"
        inputs = normalized_inputs if kind == "hidden" else local_logits
        torch.testing.assert_close(tensor, inputs[rank], rtol=0, atol=0)
        gather_kinds.append(kind)
        return torch.cat(inputs), sum(counts[:rank])

    def select_experts(**kwargs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.testing.assert_close(kwargs["x"], gathered_logits, rtol=0, atol=0)
        weights, indices = torch.sigmoid(kwargs["x"]).topk(1, dim=-1)
        return weights, indices, torch.empty(0)

    def run_experts(
        hidden: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *args: object,
        max_rows: int | None = None,
    ) -> torch.Tensor:
        assert max_rows == (2048 if moe.cfg.cp_size > 1 else None)
        torch.testing.assert_close(hidden, gathered_hidden, rtol=0, atol=0)
        expected_weights, expected_indices = torch.sigmoid(gathered_logits).topk(1, dim=-1)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        torch.testing.assert_close(indices, expected_indices.to(torch.int32), rtol=0, atol=0)
        return hidden * weights.to(hidden.dtype)

    def run_shared_experts(hidden: torch.Tensor) -> torch.Tensor:
        torch.testing.assert_close(hidden, gathered_hidden, rtol=0, atol=0)
        return hidden * 0.5

    def reduce_experts(partial: torch.Tensor) -> None:
        reduction_dtypes.append(partial.dtype)
        partial.mul_(2)

    monkeypatch.setattr(moe, "_apply_post_norm", apply_norm)
    monkeypatch.setattr(moe, "_run_shared_experts", run_shared_experts)
    monkeypatch.setattr(gate, "forward", record_gate)
    monkeypatch.setattr(
        v4,
        "distributed",
        SimpleNamespace(
            all_gather=all_gather, gather_dp_execution_tokens=compact_gather, moe_ep_all_reduce=reduce_experts
        ),
    )
    monkeypatch.setattr(
        v4,
        "get_forward_context",
        lambda: SimpleNamespace(metadata=SimpleNamespace(dp_execution_token_counts=token_counts)),
    )
    monkeypatch.setattr(kernels, "moe_gating_top_k_hash", select_experts, raising=False)
    monkeypatch.setattr(kernels, "grouped_moe_with_selected_experts", run_experts, raising=False)
    for step in range(2):
        if step:
            raw_inputs = [hidden + 0.25 for hidden in raw_inputs]
        normalized_inputs = [hidden * 0.5 if with_norm else hidden for hidden in raw_inputs]
        local_logits = [original_gate(hidden.float()) for hidden in normalized_inputs]
        gathered_hidden = torch.cat(
            [
                torch.nn.functional.pad(hidden, (0, 0, 0, padded_rows - count))
                for hidden, count in zip(normalized_inputs, token_counts)
            ]
        )
        gathered_logits = torch.cat(
            [
                torch.nn.functional.pad(logits, (0, 0, 0, padded_rows - count))
                for logits, count in zip(local_logits, token_counts)
            ]
        )
        if compact:
            gathered_hidden = torch.cat(normalized_inputs)
            gathered_logits = torch.cat(local_logits)
        norm_inputs.clear()
        gate_inputs.clear()
        gather_kinds.clear()
        reduction_dtypes.clear()

        output = v4.DeepseekV4MoE.forward(
            moe, raw_inputs[dp_rank], local_ids[dp_rank], nn.Identity() if with_norm else None
        )

        expected_weights = torch.sigmoid(gathered_logits).topk(1, dim=-1).values.to(gathered_hidden.dtype)
        expected_routed = (gathered_hidden * expected_weights).float().mul(2).to(gathered_hidden.dtype)
        expected = expected_routed + gathered_hidden * 0.5
        start = sum(token_counts[:dp_rank]) if compact else dp_rank * padded_rows
        expected = expected[start : start + token_counts[dp_rank]]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert output.shape == (token_counts[dp_rank], raw_inputs[dp_rank].shape[1])
        assert output.dtype == raw_inputs[dp_rank].dtype
        assert gather_kinds == ["hidden", "logits"]
        assert reduction_dtypes == [torch.float32]
        assert len(norm_inputs) == int(with_norm and token_counts[dp_rank] > 0)
        assert len(gate_inputs) == int(token_counts[dp_rank] > 0)
        if gate_inputs:
            torch.testing.assert_close(gate_inputs[0], normalized_inputs[dp_rank].float(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("moe_tp_size", [1, 2])
@pytest.mark.parametrize("ep_size", [2, 0])
def test_w8a8_moe_full_precision_reduction_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, moe_tp_size: int, ep_size: int
) -> None:
    calls: list[str] = []

    class FakeDistributed:
        @staticmethod
        def moe_tp_all_reduce(tensor: torch.Tensor) -> None:
            assert tensor.dtype == dtype
            calls.append("moe_tp")
            tensor.add_(10)

        @staticmethod
        def moe_ep_all_reduce(tensor: torch.Tensor) -> None:
            assert tensor.dtype == dtype
            calls.append("moe_ep")
            tensor.add_(100)

    monkeypatch.setattr(v4, "distributed", FakeDistributed)
    owner = SimpleNamespace(cfg=dq.DeepseekV41Config(ep_size=ep_size, tp_size=16), moe_tp_size=moe_tp_size)
    output = v4.DeepseekV4MoE._reduce_moe_outputs(owner, torch.zeros(2, dtype=dtype), torch.ones(2, dtype=dtype))
    assert calls == (["moe_tp", "moe_ep", "moe_tp"] if moe_tp_size > 1 else ["moe_ep"])
    assert output.dtype == dtype
    torch.testing.assert_close(
        output, torch.full((2,), 121.0 if moe_tp_size > 1 else 101.0, dtype=dtype), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("ep_size", [16, 0])
def test_w8a8_moe_ep_reduction_preserves_identical_dp_slots(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, ep_size: int
) -> None:
    magnitude = 128.0 if dtype == torch.bfloat16 else 2048.0
    partials = (magnitude, -magnitude, 0.25, 0.25)

    class FakeDistributed:
        @staticmethod
        def moe_ep_all_reduce(tensor: torch.Tensor) -> None:
            for slot in range(4):
                order = (0, 2, 3, 1) if slot == 0 else (0, 1, 2, 3)
                for rank in order:
                    tensor[slot].add_(partials[rank])

    monkeypatch.setattr(v4, "distributed", FakeDistributed)
    owner = SimpleNamespace(cfg=dq.DeepseekV41Config(ep_size=ep_size, tp_size=16), moe_tp_size=1)
    routed = torch.zeros(4, 2, dtype=dtype)
    shared = torch.zeros_like(routed)

    output = v4.DeepseekV4MoE._reduce_moe_outputs(owner, routed, shared)

    assert output.dtype == dtype
    assert torch.equal(output, torch.full_like(output, 0.5))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_w8a8_moe_tp_ep_reductions_accumulate_routed_in_fp32(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    calls: list[tuple[str, torch.dtype]] = []

    class FakeDistributed:
        @staticmethod
        def moe_tp_all_reduce(tensor: torch.Tensor) -> None:
            calls.append(("moe_tp", tensor.dtype))
            if len(calls) == 1:
                tensor.add_(0.25)
            else:
                tensor.mul_(2)

        @staticmethod
        def moe_ep_all_reduce(tensor: torch.Tensor) -> None:
            calls.append(("moe_ep", tensor.dtype))
            tensor.add_(-2048.0).add_(0.25)

    monkeypatch.setattr(v4, "distributed", FakeDistributed)
    owner = SimpleNamespace(cfg=dq.DeepseekV41Config(ep_size=2, tp_size=16), moe_tp_size=2)
    routed = torch.full((2,), 2048.0, dtype=dtype)
    shared = torch.ones_like(routed)

    output = v4.DeepseekV4MoE._reduce_moe_outputs(owner, routed, shared)

    reduction_dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
    assert calls == [("moe_tp", reduction_dtype), ("moe_ep", reduction_dtype), ("moe_tp", dtype)]
    assert output.dtype == dtype
    assert torch.equal(output, torch.full_like(output, 2.5))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w8a8_moe_fp32_reduces_all_routed_rows_once(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    calls: list[tuple[str, int, torch.dtype]] = []

    class FakeDistributed:
        @staticmethod
        def moe_tp_all_reduce(tensor: torch.Tensor) -> None:
            calls.append(("moe_tp", tensor.size(0), tensor.dtype))
            if tensor.dtype == torch.float32:
                tensor.add_(0.25)
            else:
                tensor.mul_(2)

        @staticmethod
        def moe_ep_all_reduce(tensor: torch.Tensor) -> None:
            calls.append(("moe_ep", tensor.size(0), tensor.dtype))
            tensor.add_(-2048.0).add_(0.25)

    monkeypatch.setattr(v4, "distributed", FakeDistributed)
    owner = SimpleNamespace(cfg=dq.DeepseekV41Config(ep_size=16, tp_size=16), moe_tp_size=2)
    routed = torch.full((8193, 2), 2048.0, dtype=dtype)
    shared = torch.ones_like(routed)

    output = v4.DeepseekV4MoE._reduce_moe_outputs(owner, routed, shared)

    assert calls == [
        ("moe_tp", 8193, torch.float32),
        ("moe_ep", 8193, torch.float32),
        ("moe_tp", 8193, dtype),
    ]
    assert output.dtype == dtype
    assert torch.equal(output, torch.full_like(output, 2.5))
    assert torch.equal(routed, torch.full_like(routed, 0.5))


@pytest.mark.parametrize("tokens", [0, 1, 6])
@pytest.mark.parametrize("topk,normalize,limit", [(1, True, 2.0), (2, True, 2.0), (2, False, 0.0)])
@pytest.mark.parametrize("ep_size,ep_rank,selected", [(1, 0, 193), (2, 1, 193), (2, 1, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_active_segments_match_all_expert_reference(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    topk: int,
    normalize: bool,
    limit: float,
    ep_size: int,
    ep_rank: int,
    selected: int,
    dtype: torch.dtype,
) -> None:
    from xllm.python import distributed

    torch.manual_seed(41)
    cfg = DeepseekV41Config.from_dict(
        {
            **_DEEPSEEK_V41_TINY_CONFIG,
            "hidden_size": 8,
            "moe_intermediate_size": 6,
            "n_routed_experts": 384,
            "n_activated_experts": topk,
            "norm_topk_prob": normalize,
            "swiglu_limit": limit,
        }
    )
    cfg.ep_size, cfg.ep_rank = ep_size, ep_rank
    moe = DeepseekV41MoE(cfg, 2, dtype, torch.device("cpu"))
    with torch.no_grad():
        for parameter in moe.parameters():
            parameter.normal_(std=0.7)
        moe.e_score_correction_bias.zero_()
        moe.e_score_correction_bias[selected : selected + 2] = 100.0
        moe.gate_bias_vl.zero_()
        moe.gate_bias_vl[selected + 2 : selected + 4] = 100.0
    moe.gate_bias_vl_loaded = True
    hidden = torch.randn(1, tokens, cfg.hidden_size, dtype=dtype)
    input_ids = torch.tensor([cfg.image_token_id if i % 2 else 1 for i in range(tokens)])
    x = hidden.reshape(-1, cfg.hidden_size)
    logits, scores = moe._selection_logits(x, input_ids)
    indices = logits.topk(topk, dim=-1).indices
    weights = scores.gather(1, indices)
    if normalize and topk > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * moe.routed_scaling
    expected = torch.zeros_like(x, dtype=torch.float32)
    active = 0
    for local_slot in range(moe.num_experts_per_rank):
        rows, slots = torch.where(indices == moe.start_expert_id + local_slot)
        if rows.numel() == 0:
            continue
        active += 1
        gate = torch.nn.functional.linear(x[rows], moe.experts_w1[local_slot]).float()
        up = torch.nn.functional.linear(x[rows], moe.experts_w3[local_slot]).float()
        if 0.0 < limit < 1_000_000.0:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        intermediate = weights[rows, slots, None] * (torch.nn.functional.silu(gate) * up)
        output = torch.nn.functional.linear(intermediate.to(dtype), moe.experts_w2[local_slot])
        expected.index_add_(0, rows, output.float())

    reduced: list[torch.Tensor] = []

    def fake_all_reduce(partial: torch.Tensor) -> None:
        reduced.append(partial.clone())
        partial.mul_(2)

    monkeypatch.setattr(distributed, "moe_ep_all_reduce", fake_all_reduce)
    original_where = torch.where
    where_calls = 0

    def counted_where(*args: torch.Tensor) -> tuple[torch.Tensor, ...] | torch.Tensor:
        nonlocal where_calls
        where_calls += 1
        return original_where(*args)

    original_linear = torch.nn.functional.linear
    linear_calls = 0

    def counted_linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        nonlocal linear_calls
        linear_calls += 1
        return original_linear(input, weight, bias)

    monkeypatch.setattr(torch, "where", counted_where)
    monkeypatch.setattr(torch.nn.functional, "linear", counted_linear)
    actual = moe(hidden, input_ids)
    # One visual-bias selection and one local-route filter, independent of E.
    assert where_calls == 2
    # Three projections per active expert, plus routing and shared projections.
    assert linear_calls == 3 * active + 4
    assert active <= min(tokens * topk, 4)
    if ep_size > 1:
        assert len(reduced) == 1
        torch.testing.assert_close(reduced[0], expected)
        expected *= 2
    else:
        assert not reduced
    expected += moe._shared_forward(x).float()
    torch.testing.assert_close(actual, expected.to(dtype).view_as(hidden))


def test_registry_resolves_deepseek_v41() -> None:
    """V4.1 is registered, and NPU-gated: non-NPU platforms fail fast."""
    names = ("deepseek_v41", "DeepseekV41ForCausalLM")
    if _npu_available():
        for name in names:
            assert get_model_class(name).__name__ == "DeepseekV41ForCausalLM"
        return
    for name in names:
        with pytest.raises(NotImplementedError, match="supported platforms: \\['npu'\\]"):
            get_model_class(name)


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_dspark"])
@pytest.mark.parametrize("enable_dsa_cp", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_csa2_factory_uses_model_decode_geometry(
    model_type: str, enable_dsa_cp: bool, tp_size: int, tmp_path: Path
) -> None:
    config = {
        **_DEEPSEEK_V41_TINY_CONFIG,
        "model_type": model_type,
        "model_path": str(tmp_path),
        "enable_dsa_cp": enable_dsa_cp,
        "tp_size": tp_size,
        "tp_rank": 0,
        "engram_layer_ids": [],
        "num_speculative_tokens": 5,
        "num_hidden_layers": 1,
        "compress_ratios": [0],
        "kv_source_layer_ids": [],
        "index_source_layer_ids": [],
        "candidate_source_layer_id": -1,
        "candidate_topk_blocks": 0,
        "candidate_block_size": 0,
        "max_position_embeddings": 1024,
    }
    cfg = DeepseekV41Config.from_dict(config)
    attention = dq.DeepseekV41Attention(
        cfg,
        0,
        torch.bfloat16,
        torch.device("cpu"),
        CSA2LayerMode(layer_id=0, mode=CSA2_MODE_SWA, compress_ratio=0, main_kv_source_layer=-1),
    )
    backend = Csa2AttentionBackend.from_model_config(attention, config, torch.device("cpu"), torch.bfloat16)
    expected_heads = cfg.n_heads // tp_size
    assert attention.decode_num_heads == expected_heads
    assert backend.num_heads == expected_heads
    assert backend._block_query_width == (5 if model_type == "deepseek_v41_dspark" else 0)
    assert backend.quant_mode == V41_QUANT_NONE
    assert backend.moe_graph_capturable is False


def test_attention_backend_rejects_v41_off_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The executor rejects V4.1 before the CUDA branch can return a backend.

    Simulating the CUDA platform is the point: without the entry guard the
    CUDA ``FlashInferBackend`` branch would return a backend for V4.1. Only
    platform detection is patched; no attention backend is faked.
    """
    from xllm.python.model_executor import executor as executor_module

    monkeypatch.setattr(executor_module.current_platform, "is_npu", lambda: False)
    monkeypatch.setattr(executor_module.current_platform, "is_cuda", lambda: True)
    with pytest.raises(NotImplementedError, match="runs on NPU only"):
        executor_module._create_attention_backend(
            first_attention=object(),
            device=torch.device("cuda"),
            dtype=torch.float16,
            config={"model_type": "deepseek_v41"},
        )


# ---------------------------------------------------------------------------
# Weight loading (torch path, "converted" reference layout)
# ---------------------------------------------------------------------------


class _FakeStateDict:
    """Minimal StateDict stand-in for the weight-loading mapping test."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def has(self, name: str) -> bool:
        return name in self._tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


def _build_tiny_checkpoint(cfg: DeepseekV41Config) -> dict[str, torch.Tensor]:
    """Reference (converted) checkpoint layout for the torch load path.

    Plain float tensors with the reference names; no ``.scale`` companions.
    The compressor gate and the indexer key path exist only on the kv-source
    layers, with ``wgate`` absent at ratio 1 and ``wk`` shaped
    ``[index_head_dim, head_dim]``.
    """
    hidden = cfg.hidden_size
    q_lora = cfg.q_lora_rank
    head_dim = cfg.head_dim
    n_heads = cfg.n_heads
    inter = cfg.moe_intermediate_size
    n_experts = cfg.n_routed_experts
    o_lora = cfg.o_lora_rank

    def w(out: int, inp: int) -> torch.Tensor:
        return torch.randn(out, inp)

    tensors: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn(cfg.vocab_size, hidden),
        "norm.weight": torch.ones(hidden),
        "head.weight": torch.randn(cfg.vocab_size, hidden),
    }
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        tensors[p + "attn_norm.weight"] = torch.ones(hidden)
        tensors[p + "ffn_norm.weight"] = torch.ones(hidden)
        for part in ("attn", "ffn"):
            for suffix, shape in (
                ("fn", ((2 + cfg.hc_mult) * cfg.hc_mult, cfg.hc_mult * hidden)),
                ("scale", (3,)),
                ("base", ((2 + cfg.hc_mult) * cfg.hc_mult,)),
            ):
                tensors[p + f"hc_{part}_{suffix}"] = torch.randn(*shape)
        tensors[p + "attn.wq_a.weight"] = w(q_lora, hidden)
        tensors[p + "attn.wq_b.weight"] = w(n_heads * head_dim, q_lora)
        tensors[p + "attn.wkv.weight"] = w(head_dim, hidden)
        tensors[p + "attn.wo_a.weight"] = w(cfg.o_groups * o_lora, (n_heads * head_dim) // cfg.o_groups)
        tensors[p + "attn.wo_b.weight"] = w(hidden, cfg.o_groups * o_lora)
        tensors[p + "attn.q_norm.weight"] = torch.ones(q_lora)
        tensors[p + "attn.kv_norm.weight"] = torch.ones(head_dim)
        tensors[p + "attn.attn_sink"] = torch.zeros(n_heads)
        if i in (2, 4):  # Full layers: compressor (gate only at ratio 2) + indexer.
            tensors[p + "attn.compressor.wkv.weight"] = w(head_dim, hidden)
            if cfg.compress_ratios[i] > 1:
                tensors[p + "attn.compressor.wgate.weight"] = w(head_dim, hidden)
            tensors[p + "attn.compressor.norm.weight"] = torch.ones(head_dim)
            tensors[p + "attn.indexer.wq_b.weight"] = w(cfg.index_n_heads * cfg.index_head_dim, q_lora)
            tensors[p + "attn.indexer.wk.weight"] = w(cfg.index_head_dim, head_dim)
            tensors[p + "attn.indexer.k_norm.weight"] = torch.ones(cfg.index_head_dim)
            tensors[p + "attn.indexer.weights_proj.weight"] = w(cfg.index_n_heads, hidden)
        # MoE: gate + bias + bias_vl, routed + shared experts.
        tensors[p + "ffn.gate.weight"] = torch.randn(n_experts, hidden)
        tensors[p + "ffn.gate.bias"] = torch.randn(n_experts)
        tensors[p + "ffn.gate.bias_vl"] = torch.randn(n_experts)
        for expert in range(n_experts):
            for name, out, inp in (("w1", inter, hidden), ("w2", hidden, inter), ("w3", inter, hidden)):
                tensors[p + f"ffn.experts.{expert}.{name}.weight"] = w(out, inp)
        for name, out, inp in (("w1", inter, hidden), ("w2", hidden, inter), ("w3", inter, hidden)):
            tensors[p + f"ffn.shared_experts.{name}.weight"] = w(out, inp)
        # Engram layer: FP8-E4M3 payload bytes + ue8m0 scales stay raw (uint8),
        # wkv / q / k arrive as plain floats.
        if i in cfg.engram_layer_ids:
            n_hash_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
            head_dim = cfg.engram_head_dim
            rows = cfg.engram_num_embeddings[cfg.engram_layer_ids.index(i)]
            tensors[p + "engram.embed.weight"] = torch.randint(0, 256, (rows, head_dim), dtype=torch.uint8)
            tensors[p + "engram.embed.scale"] = torch.randint(126, 130, (rows, head_dim // 32), dtype=torch.uint8)
            tensors[p + "engram.wkv.weight"] = w(hidden * (cfg.hc_mult + 1), n_hash_cols * head_dim)
            tensors[p + "engram.q_weight"] = w(cfg.hc_mult, hidden)
            tensors[p + "engram.k_weight"] = w(cfg.hc_mult, hidden)
    return tensors


def test_load_weights_maps_v41_checkpoint_layout() -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    lm = DeepseekV41ForCausalLM({**_DEEPSEEK_V41_TINY_CONFIG, "device": "cpu", "dtype": "float32"})
    tensors = _build_tiny_checkpoint(cfg)
    lm.load_weights([_FakeStateDict(tensors)], 0, 1)

    # Attention projections keep the checkpoint layout; the ratio-1 source has
    # no wgate; the indexer key path maps wk + k_norm.
    assert torch.equal(lm.model.layers[0].self_attn.q_a_proj.weight, tensors["layers.0.attn.wq_a.weight"])
    assert lm.model.layers[3].self_attn.attn_sink_loaded
    assert torch.equal(lm.model.layers[2].self_attn.cmp_wkv.weight, tensors["layers.2.attn.compressor.wkv.weight"])
    assert torch.equal(lm.model.layers[2].self_attn.indexer.wk.weight, tensors["layers.2.attn.indexer.wk.weight"])
    # MoE: gate bias + bias_vl + experts.
    assert torch.equal(lm.model.layers[5].mlp.e_score_correction_bias, tensors["layers.5.ffn.gate.bias"])
    assert lm.model.layers[5].mlp.gate_bias_vl_loaded
    assert torch.equal(lm.model.layers[1].mlp.experts_w3[3], tensors["layers.1.ffn.experts.3.w3.weight"])
    assert torch.equal(lm.model.layers[0].mlp.shared_w1.weight, tensors["layers.0.ffn.shared_experts.w1.weight"])
    # Engram layer 1: the table stays quantized (raw bytes) and is not
    # silently dropped; every other layer carries no module.
    eng = lm.model.layers[1].engram
    assert eng is not None
    assert torch.equal(eng.embed_tokens.weight, tensors["layers.1.engram.embed.weight"])
    assert torch.equal(eng.embed_tokens.weight_scale, tensors["layers.1.engram.embed.scale"])
    assert torch.equal(eng.wkv.weight, tensors["layers.1.engram.wkv.weight"])
    assert torch.equal(eng.q_weight, tensors["layers.1.engram.q_weight"])
    assert torch.equal(eng.k_weight, tensors["layers.1.engram.k_weight"])
    for layer_id in (0, 2, 3, 4, 5):
        assert lm.model.layers[layer_id].engram is None
    # Final norm + head (no hc_head).
    assert torch.equal(lm.model.norm.weight, tensors["norm.weight"])
    assert torch.equal(lm.lm_head.weight, tensors["head.weight"])


def test_load_weights_requires_attention_projections() -> None:
    """A missing mandatory attention projection fails the load.

    :class:`DeepseekV41Attention` constructs q_a/q_b/kv/o_a/o_b
    unconditionally, so an export that omits one must raise instead of leaving
    the parameter at uninitialized values.
    """
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    tensors = _build_tiny_checkpoint(cfg)
    del tensors["layers.0.attn.wq_a.weight"]
    lm = DeepseekV41ForCausalLM({**_DEEPSEEK_V41_TINY_CONFIG, "device": "cpu", "dtype": "float32"})
    with pytest.raises(KeyError, match=r"layers\.0\.attn\.wq_a\.weight"):
        lm.load_weights([_FakeStateDict(tensors)], 0, 1)


def test_load_weights_requires_moe_gate() -> None:
    """A MoE layer dispatches on module type, so a missing gate must raise.

    Layer 5 is MoE in the tiny config. Dropping its ``ffn.gate.weight`` must
    surface from ``_load_torch_moe`` instead of silently skipping the MLP
    (the old ``_has(ffn.gate.weight)`` dispatch left the layer uninitialized).
    """
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    tensors = _build_tiny_checkpoint(cfg)
    del tensors["layers.5.ffn.gate.weight"]
    lm = DeepseekV41ForCausalLM({**_DEEPSEEK_V41_TINY_CONFIG, "device": "cpu", "dtype": "float32"})
    with pytest.raises(KeyError, match=r"layers\.5\.ffn\.gate\.weight"):
        lm.load_weights([_FakeStateDict(tensors)], 0, 1)


# ---------------------------------------------------------------------------
# W8A8 (ascend export) loading: a missing weight_offset must be zero-filled
# ---------------------------------------------------------------------------


# Minimal ascend geometry: one SWA (no compressor/indexer) dense layer, so the
# loader stays small; the W8A8DynamicLinear buffers are the point of the test.
_DEEPSEEK_V41_ASCEND_CONFIG = {
    **_DEEPSEEK_V41_CONFIG,
    "num_hidden_layers": 1,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "head_dim": 16,
    "q_lora_rank": 8,
    "o_lora_rank": 4,
    "o_groups": 2,
    "qk_rope_head_dim": 4,
    "vocab_size": 32,
    "moe_intermediate_size": 16,
    "first_k_dense_replace": 1,
    "compress_ratios": [0],
    "kv_source_layer_ids": [],
    "index_source_layer_ids": [],
    "candidate_source_layer_id": -1,
    "candidate_topk_blocks": 0,
    "candidate_block_size": 0,
    "engram_layer_ids": [],
    "max_position_embeddings": 64,
    "window_size": 8,
    "sliding_window": 8,
}


def _make_ascend_lm(tmp_path, monkeypatch: pytest.MonkeyPatch) -> DeepseekV41ForCausalLM:
    """Ascend-mode model; ``quant_model_description.json`` selects the export.

    ``prepare_quant_weight`` is the only kernel hit by
    ``process_weights_after_loading`` on these non-transposed projections, so
    stubbing it keeps the weight-loading test free of NPU kernels.
    """
    from xllm.python import kernels

    monkeypatch.setattr(kernels, "prepare_quant_weight", lambda weight: weight, raising=False)
    (tmp_path / "quant_model_description.json").write_text("{}")
    lm = DeepseekV41ForCausalLM(
        {**_DEEPSEEK_V41_ASCEND_CONFIG, "device": "cpu", "dtype": "float32", "model_path": str(tmp_path)}
    )
    assert lm.quant_mode == "ascend"
    return lm


def _ascend_tensors(omit_attn_offsets: bool = False) -> dict[str, torch.Tensor]:
    """W8A8 export layout for the minimal ascend config (dense, one SWA layer)."""
    cfg = _DEEPSEEK_V41_ASCEND_CONFIG
    hidden = cfg["hidden_size"]
    q_lora = cfg["q_lora_rank"]
    head_dim = cfg["head_dim"]
    n_heads = cfg["num_attention_heads"]
    o_groups = cfg["o_groups"]
    o_lora = cfg["o_lora_rank"]
    inter = cfg["moe_intermediate_size"]
    p = "layers.0."
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn(cfg["vocab_size"], hidden),
        "norm.weight": torch.ones(hidden),
        "head.weight": torch.randn(cfg["vocab_size"], hidden),
    }
    tensors[p + "attn_norm.weight"] = torch.ones(hidden)
    tensors[p + "ffn_norm.weight"] = torch.ones(hidden)
    hc_mult = cfg["hc_mult"]
    for part in ("attn", "ffn"):
        tensors[p + f"hc_{part}_fn"] = torch.randn((2 + hc_mult) * hc_mult, hc_mult * hidden)
        tensors[p + f"hc_{part}_scale"] = torch.randn(3)
        tensors[p + f"hc_{part}_base"] = torch.randn((2 + hc_mult) * hc_mult)

    def w8a8(prefix: str, out: int, inp: int) -> None:
        tensors[prefix + ".weight"] = torch.zeros(out, inp, dtype=torch.int8)
        tensors[prefix + ".weight_scale"] = torch.ones(out, 1)
        if not omit_attn_offsets:
            tensors[prefix + ".weight_offset"] = torch.zeros(out, 1)

    w8a8(p + "attn.wq_a", q_lora, hidden)
    w8a8(p + "attn.wq_b", n_heads * head_dim, q_lora)
    w8a8(p + "attn.wkv", head_dim, hidden)
    tensors[p + "attn.wo_a.weight"] = torch.randn(o_groups * o_lora, (n_heads * head_dim) // o_groups)
    tensors[p + "attn.wo_b.weight"] = torch.randn(hidden, o_groups * o_lora)
    tensors[p + "attn.q_norm.weight"] = torch.ones(q_lora)
    tensors[p + "attn.kv_norm.weight"] = torch.ones(head_dim)
    for name, rows, cols in (
        ("gate_proj", inter, hidden),
        ("up_proj", inter, hidden),
        ("down_proj", hidden, inter),
    ):
        tensors[p + f"ffn.{name}.weight"] = torch.zeros(rows, cols, dtype=torch.int8)
        tensors[p + f"ffn.{name}.weight_scale"] = torch.ones(rows, 1)
        tensors[p + f"ffn.{name}.weight_offset"] = torch.zeros(rows, 1)
    return tensors


def _poison_w8a8_offsets(lm: DeepseekV41ForCausalLM) -> None:
    """Simulate the ``torch.empty`` buffer contents: fill every offset with NaN."""
    for module in lm.modules():
        if hasattr(module, "weight_offset"):
            module.weight_offset.data.fill_(float("nan"))


def _ascend_attn_offsets(lm: DeepseekV41ForCausalLM) -> list[torch.Tensor]:
    attn = lm.model.layers[0].self_attn
    return [getattr(attn, name).weight_offset for name in ("q_a_proj", "q_b_proj", "kv_proj")]


def test_ascend_load_zero_fills_missing_weight_offset(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing ``weight_offset`` is copied in as zeros, not left uninitialized.

    ``W8A8DynamicLinear.weight_offset`` starts as ``torch.empty`` and
    ``process_weights_after_loading`` asserts it is all-zero, so skipping the
    tensor would surface as a spurious ValueError. Pre-filling the buffers with
    NaN makes the uninitialized case deterministic.
    """
    lm = _make_ascend_lm(tmp_path, monkeypatch)
    _poison_w8a8_offsets(lm)
    lm.load_weights([_FakeStateDict(_ascend_tensors(omit_attn_offsets=True))], 0, 1)
    offsets = _ascend_attn_offsets(lm)
    assert all(torch.all(offset == 0) for offset in offsets)
    assert all(offset.dtype == torch.float32 for offset in offsets)
    assert [offset.numel() for offset in offsets] == [8, 32, 16]


def test_ascend_load_rejects_nonzero_weight_offset(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkpoint carrying a non-zero (asymmetric) offset is still rejected."""
    lm = _make_ascend_lm(tmp_path, monkeypatch)
    _poison_w8a8_offsets(lm)
    tensors = _ascend_tensors()
    tensors["layers.0.attn.wq_a.weight_offset"] = torch.ones(8, 1)
    with pytest.raises(ValueError, match="zero weight_offset"):
        lm.load_weights([_FakeStateDict(tensors)], 0, 1)


def test_ascend_load_rejects_missing_weight_and_scale(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The unconditionally-constructed projections require ``weight`` / ``weight_scale``."""
    for missing in ("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.weight_scale"):
        lm = _make_ascend_lm(tmp_path, monkeypatch)
        tensors = _ascend_tensors()
        del tensors[missing]
        with pytest.raises(KeyError):
            lm.load_weights([_FakeStateDict(tensors)], 0, 1)


# V4.1 quant kernels, inlined in deepseek_v41 (semantics doc sections 2.1-2.5)
# ---------------------------------------------------------------------------


def _make_block_quantized(out_dim: int, in_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds a synthetic 32x32-block FP8 weight that round-trips exactly."""
    blocks_out = -(-out_dim // 32)
    blocks_in = -(-in_dim // 32)
    exponents = torch.randint(-8, 9, (blocks_out, blocks_in))
    scale_bytes = (exponents + 127).to(torch.uint8)
    scales = (
        torch.exp2(exponents.double())
        .repeat_interleave(32, dim=0)
        .repeat_interleave(32, dim=1)[:out_dim, :in_dim]
        .float()
    )
    base = (torch.randn(out_dim, in_dim) * 100).clamp(-448, 448)
    base = base.to(torch.float8_e4m3fn).float()
    weight = (base * scales).to(torch.bfloat16)
    quantized = (weight.float() / scales).to(torch.float8_e4m3fn)
    return quantized, scale_bytes, weight


def test_ue8m0_to_scale() -> None:
    scale_bytes = torch.tensor([0x01, 0x7F, 0x80, 0x00, 0xFE], dtype=torch.uint8)
    expected = torch.tensor([2.0**-126, 1.0, 2.0, 2.0**-127, 2.0**127])
    assert torch.equal(dq.ue8m0_to_scale(scale_bytes), expected)
    # int8 view of the same bytes; the NaN exponent byte 0xFF is rejected.
    raw = torch.tensor([0x80, 0x7F], dtype=torch.uint8).view(torch.int8)
    assert torch.equal(dq.ue8m0_to_scale(raw), torch.tensor([2.0, 1.0]))
    with pytest.raises(ValueError):
        dq.ue8m0_to_scale(torch.tensor([0x01, 0xFF, 0x02], dtype=torch.uint8))


def test_dequant_fp8_block_roundtrip_exact() -> None:
    torch.manual_seed(0)
    quantized, scale_bytes, weight = _make_block_quantized(96, 160)
    out = dq.dequant_fp8_block(quantized, scale_bytes)
    assert out.dtype == torch.bfloat16
    assert out.shape == weight.shape
    assert torch.equal(out, weight)
    # Non-multiple-of-32 boundaries clip the last block correctly.
    torch.manual_seed(1)
    quantized, scale_bytes, weight = _make_block_quantized(70, 100)
    out = dq.dequant_fp8_block(quantized, scale_bytes)
    assert out.shape == (70, 100)
    assert torch.equal(out, weight)
    with pytest.raises(ValueError):
        dq.dequant_fp8_block(quantized, scale_bytes[:-1])


def test_fp4_nibble_table_and_unpack_order() -> None:
    table = dq.fp4_nibble_table()
    expected = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    assert table.numel() == 16
    assert torch.equal(table, torch.tensor(expected, dtype=torch.float32))
    assert table.view(torch.int32)[8].item() & 0xFFFFFFFF == 0x80000000  # -0.0 bit pattern
    # LOW nibble is element 2j, HIGH nibble is element 2j+1 (convert.py:31-34).
    packed = torch.tensor([[0x12, 0x21, 0x98, 0x9A, 0x00, 0x77, 0xF0]], dtype=torch.uint8)
    out = dq.unpack_fp4(packed)
    expected_row = [1.0, 0.5, 0.5, 1.0, -0.0, -0.5, -1.0, -0.5, 0.0, 0.0, 6.0, 6.0, 0.0, -6.0]
    assert out.dtype == torch.bfloat16 and out.shape == (1, 14)
    assert torch.equal(out.float(), torch.tensor([expected_row]))


def test_dequant_fp4_group_known_scales() -> None:
    torch.manual_seed(3)
    n, k = 8, 96
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8).view(torch.int8)
    # Group scales 2^0, 2^1, 2^-2 for column blocks [0:32), [32:64), [64:96).
    scale_bytes = torch.tensor([[0x7F, 0x80, 0x7D]] * n, dtype=torch.uint8)
    out = dq.dequant_fp4_group(packed, scale_bytes)
    unpacked = dq.unpack_fp4(packed, dtype=torch.float32)
    scales = torch.tensor([1.0, 2.0, 0.25]).repeat_interleave(32)
    assert out.dtype == torch.bfloat16 and out.shape == (n, k)
    assert torch.equal(out, (unpacked * scales).to(torch.bfloat16))
    # Zero scale bytes decode to 2**-127 (16 packed bytes = 32 elements = one group).
    zero_out = dq.dequant_fp4_group(packed[:, :16], torch.zeros(n, 1, dtype=torch.uint8))
    assert torch.equal(zero_out, (unpacked[:, :32] * 2.0**-127).to(torch.bfloat16))


# ---------------------------------------------------------------------------
# Cache layout (adaptation contract section 2)
# ---------------------------------------------------------------------------


def test_build_cache_specs_v41() -> None:
    caches_info, group_infos = build_cache_specs_v41(
        compress_ratios=[0, 0, 2, 2, 1, 1],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        swa_block_size=128,
        n_layers=6,
    )
    # Group registration order is exact: [SWA, TOKEN(2), TOKEN(1)] -- also when
    # the kv-source input arrives unsorted (groups register by layer id).
    expected_groups = [
        (DSA_CACHE_SLIDING_WINDOW, 1, 128),
        (DSA_CACHE_TOKEN, 2, 64),
        (DSA_CACHE_TOKEN, 1, 128),
    ]
    assert [(g.cache_type, g.ratio, g.physical_dim) for g in group_infos] == expected_groups
    _, unsorted = build_cache_specs_v41(
        compress_ratios=[1, 1, 2, 2, 1, 1],
        kv_source_layer_ids=[4, 2],
        index_source_layer_ids=[2, 4, 5],
        swa_block_size=128,
        n_layers=6,
    )
    assert [(g.cache_type, g.ratio, g.physical_dim) for g in unsorted] == expected_groups

    _, reversed_groups = build_cache_specs_v41(
        compress_ratios=[0, 0, 1, 1, 2, 2],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        swa_block_size=128,
        n_layers=6,
    )
    assert [(g.cache_type, g.ratio, g.physical_dim) for g in reversed_groups] == [
        (DSA_CACHE_SLIDING_WINDOW, 1, 128),
        (DSA_CACHE_TOKEN, 1, 128),
        (DSA_CACHE_TOKEN, 2, 64),
    ]

    def entries(layer_id: int) -> list[tuple[int, int, int]]:
        return [(c.cache_type, c.ratio, c.group_id) for c in caches_info[layer_id]]

    swa = (DSA_CACHE_SLIDING_WINDOW, 1, 0)
    # kv-source ratio-2 layer: key + index + [swa, kv_state, score_state];
    # kv-source ratio-1: key + index + swa (no states); others only swa.
    assert entries(0) == [swa]
    assert entries(3) == [swa]
    assert entries(2) == [(DSA_CACHE_TOKEN, 2, 1), (DSA_CACHE_TOKEN, 2, 1), swa, swa, swa]
    assert entries(4) == [(DSA_CACHE_TOKEN, 1, 2), (DSA_CACHE_TOKEN, 1, 2), swa]

    # The backend resolves the LayerCache slot layout from the same specs.
    backend = _make_csa2_backend(DeepseekV41Config.from_dict(_DEEPSEEK_V41_FORWARD_CONFIG))
    full_r2 = backend._resolve_cache_mapping(2, 2)
    assert (
        full_r2.cmp_cache_idx,
        full_r2.index_cache_idx,
        full_r2.ori_cache_idx,
        full_r2.kv_state_cache_idx,
        full_r2.score_state_cache_idx,
    ) == (0, 1, 2, 3, 4)
    full_r1 = backend._resolve_cache_mapping(4, 1)
    assert (full_r1.cmp_cache_idx, full_r1.index_cache_idx, full_r1.ori_cache_idx) == (0, 1, 2)
    assert (full_r1.kv_state_cache_idx, full_r1.score_state_cache_idx) == (-1, -1)
    reindex = backend._resolve_cache_mapping(5, 1)
    assert (reindex.cmp_cache_idx, reindex.ori_cache_idx) == (-1, 0)


# ---------------------------------------------------------------------------
# Forward-path harness (ModelExecutor + pure-torch CSA2 backend)
# ---------------------------------------------------------------------------

# TOKEN cache block size of the V4.1 layout (contract section 2).
_TOKEN_BLOCK_SIZE = 128
_COMPRESSOR_STATE_ROWS = 32
# SWA ring blocks per sequence (contract: the ring is at least 2 blocks).
_SWA_RING_BLOCKS = 2
# The host-side metadata fields (kv_seq_lens_host / q_seq_lens_host) are CPU
# tensors by production contract: PyAttentionMetadataView::make_host_int32_view
# builds them with torch::kCPU (py_attention_metadata.cpp:481-493). Keep them on
# the host even when the rest of the harness runs on NPU.
_HOST_DEVICE = torch.device("cpu")


def _make_csa2_backend(
    cfg: DeepseekV41Config,
    device: torch.device | None = None,
    *,
    quant_mode: str = V41_QUANT_NONE,
    acl_graph_enabled: bool = False,
    max_model_len: int = 0,
) -> Csa2AttentionBackend:
    return Csa2AttentionBackend(
        compress_ratios=list(cfg.compress_ratios),
        window_size=cfg.window_size,
        n_layers=cfg.n_layers,
        num_heads=cfg.n_heads,
        attn_head_dim=cfg.head_dim,
        index_topk=cfg.index_topk,
        index_n_heads=cfg.index_n_heads,
        index_head_dim=cfg.index_head_dim,
        rope_head_dim=cfg.qk_rope_head_dim,
        device=device or torch.device("cpu"),
        dtype=torch.float32,
        kv_source_layer_ids=list(cfg.kv_source_layer_ids),
        index_source_layer_ids=list(cfg.index_source_layer_ids),
        candidate_source_layer_id=cfg.candidate_source_layer_id,
        candidate_topk_blocks=cfg.candidate_topk_blocks,
        candidate_block_size=cfg.candidate_block_size,
        quant_mode=quant_mode,
        acl_graph_enabled=acl_graph_enabled,
        max_model_len=max_model_len,
    )


# ---------------------------------------------------------------------------
# ACL-graph quant admission + startup capacity check (51361671 A/C)
# ---------------------------------------------------------------------------


def _graph_admission_cfg() -> DeepseekV41Config:
    return DeepseekV41Config.from_dict(_DEEPSEEK_V41_FORWARD_CONFIG)


def test_csa2_acl_graph_capacity_is_checked_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """C: fail at startup, not at the first captured forward.

    A derivable ``max_model_len`` satisfies the check; a non-capturable quant
    mode never reaches it (graph is disabled anyway).
    """
    cfg = _graph_admission_cfg()

    monkeypatch.setattr(Csa2AttentionBackend, "_supports_paged_decode_graph", lambda _: True)
    derived = _make_csa2_backend(
        cfg,
        torch.device("cpu"),
        quant_mode=V41_QUANT_ASCEND,
        acl_graph_enabled=True,
        max_model_len=32768,
    )
    assert derived.graph_token_capacity_ceiling == 32768
    assert derived.moe_graph_capturable is True

    with pytest.raises(RuntimeError, match="static committed-row capacity"):
        _make_csa2_backend(
            cfg,
            torch.device("cpu"),
            quant_mode=V41_QUANT_ASCEND,
            acl_graph_enabled=True,
            max_model_len=0,
        )

    # fp8/none already forces eager: the startup capacity check must not fire.
    for quant_mode in (V41_QUANT_NONE, V41_QUANT_FP8):
        backend = _make_csa2_backend(
            cfg, torch.device("cpu"), quant_mode=quant_mode, acl_graph_enabled=True, max_model_len=0
        )
        assert backend.moe_graph_capturable is False


def _random_init_v41(lm: DeepseekV41ForCausalLM) -> None:
    """Deterministic random weights: RMSNorm ones, biases/sinks zero."""
    with torch.no_grad():
        for name, param in lm.named_parameters():
            if param.dtype == torch.uint8:
                # Engram table bytes: fill E4M3 1.0 payloads and 2^0 scales
                # (uninitialized bytes can decode to NaN).
                fill = 127 if name.endswith("weight_scale") else 0x38
                param.copy_(torch.full_like(param, fill))
                continue
            if name == "model.norm.weight" or name.endswith(("layernorm.weight", "cmp_norm.weight", "k_norm.weight")):
                param.copy_(torch.ones_like(param))
            elif name.endswith(("attn_sink", "e_score_correction_bias", "gate_bias_vl")):
                param.copy_(torch.zeros_like(param))
            else:
                param.normal_(mean=0.0, std=0.05)
            param.requires_grad_(False)


def _allocate_v41_layer_caches(
    cfg: DeepseekV41Config,
    n_seqs: int,
    dtype: torch.dtype,
    device: torch.device | None = None,
    *,
    reserve_token_sink: bool = False,
    swa_blocks_per_seq: int = _SWA_RING_BLOCKS,
    kv_blocks_per_seq: int = 1,
) -> list[LayerCache]:
    """LayerCache tensors for the contract-section-2 layout.

    With ``reserve_token_sink`` every pool carries one extra leading block
    (block 0) that is never written, so real per-sequence blocks are addressed
    1-based. The same reservation applies to SWA and compressor state: native
    decode pooling explicitly treats block 0 as padding.
    """
    device = device or torch.device("cpu")

    swa_blocks = swa_blocks_per_seq * n_seqs + int(reserve_token_sink)

    def swa() -> torch.Tensor:
        return torch.zeros(swa_blocks, cfg.window_size, cfg.head_dim, dtype=dtype, device=device)

    def state() -> torch.Tensor:
        return torch.zeros(swa_blocks, _COMPRESSOR_STATE_ROWS, cfg.head_dim, dtype=torch.float32, device=device)

    token_blocks = kv_blocks_per_seq * n_seqs + int(reserve_token_sink)
    caches: list[LayerCache] = []
    for layer_id in range(cfg.n_layers):
        if layer_id not in cfg.kv_source_layer_ids:
            caches.append(LayerCache(key=None, value=None, swa=swa()))
            continue
        ratio = cfg.compress_ratios[layer_id]
        physical_dim = _TOKEN_BLOCK_SIZE // ratio
        states = ratio > 1
        caches.append(
            LayerCache(
                key=torch.zeros(token_blocks, physical_dim, cfg.head_dim, dtype=dtype, device=device),
                value=None,
                # The NPU platform policy keeps the index plane in INT8 plus an
                # FP16 per-token scale; the pure-Python tests mirror it.
                index=torch.zeros(token_blocks, physical_dim, cfg.index_head_dim, dtype=torch.int8, device=device),
                swa=swa(),
                compress_kv_state=state() if states else None,
                compress_score_state=state() if states else None,
                indexer_scale=torch.zeros(token_blocks, physical_dim, 1, dtype=torch.float16, device=device),
            )
        )
    return caches


class _V41ForwardHarness:
    """Drives one model through ModelExecutor with synthetic paging metadata.

    Each sequence has two SWA ring blocks and its own KV blocks. The layers
    with ratios 1 and 2 address the same KV block ID in their own tensors.
    """

    def __init__(
        self,
        lm: DeepseekV41ForCausalLM,
        config: dict,
        n_seqs: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
        *,
        kv_blocks_per_seq: int = 1,
    ) -> None:
        self.lm = lm
        self.cfg = lm.cfg
        self.n_seqs = n_seqs
        self.dtype = dtype
        self.device = device or torch.device("cpu")
        self.swa_bt = (torch.arange(_SWA_RING_BLOCKS * n_seqs, dtype=torch.int32, device=self.device) + 1).view(
            n_seqs, -1
        )
        # Block 0 of every pool is a reserved zero padding sink, so real
        # per-sequence blocks are addressed 1-based (matching production).
        self.kv_bt = torch.arange(1, kv_blocks_per_seq * n_seqs + 1, dtype=torch.int32, device=self.device).view(
            n_seqs, kv_blocks_per_seq
        )
        self.layer_caches = _allocate_v41_layer_caches(
            self.cfg, n_seqs, dtype, device=self.device, reserve_token_sink=True, kv_blocks_per_seq=kv_blocks_per_seq
        )
        self.executor = ModelExecutor(lm, dict(config), max_seqs_per_batch=n_seqs)
        self.executor.bind_kv_caches(self.layer_caches)
        self.backend = self.executor.attention_backend

    def step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_lens: list[int],
        q_lens: list[int],
        *,
        is_prefill: bool,
        is_chunked_prefill: bool = False,
    ) -> torch.Tensor:
        metadata = SimpleNamespace(
            is_prefill=is_prefill,
            is_chunked_prefill=is_chunked_prefill,
            is_mixed=False,
            is_spec_verify=False,
            multi_block_tables=[self.swa_bt, self.kv_bt],
            kv_seq_lens_host=torch.tensor(kv_lens, dtype=torch.int32, device=_HOST_DEVICE),
            kv_seq_lens_host_values=list(kv_lens),
            q_seq_lens_host=torch.tensor(q_lens, dtype=torch.int32, device=_HOST_DEVICE),
        )
        return self.executor.execute(input_ids, positions, metadata)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.lm.compute_logits(hidden, None).float()


def _make_forward_lm(
    dtype: torch.dtype,
    seed: int,
    device: torch.device | None = None,
) -> DeepseekV41ForCausalLM:
    torch.manual_seed(seed)
    lm = DeepseekV41ForCausalLM({**_DEEPSEEK_V41_FORWARD_CONFIG, "device": str(device or "cpu"), "dtype": dtype})
    _random_init_v41(lm)
    return lm


# ---------------------------------------------------------------------------
# Compressor math (semantics doc section 4)
# ---------------------------------------------------------------------------


def test_compressor_math() -> None:
    lm = _make_forward_lm(torch.float32, seed=11)
    cfg = lm.cfg
    model = lm.model
    backend = _make_csa2_backend(cfg)
    layer_caches = _allocate_v41_layer_caches(cfg, n_seqs=1, dtype=torch.float32)
    backend.bind_kv_caches(layer_caches)
    layer = model.layers[2].self_attn
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    cos_sin = model.compress_rotary.cos_sin_cache

    def build_dsa(kv_len: int, q_len: int, start: int) -> SimpleNamespace:
        return backend._builder.build(
            multi_block_tables=[
                torch.tensor([[0, 1]], dtype=torch.int32),
                torch.tensor([[0]], dtype=torch.int32),
            ],
            kv_seq_lens=[kv_len],
            q_seq_lens=[q_len],
            positions=torch.arange(start, start + q_len, dtype=torch.int64),
            dsa_cos_sin=None,
            is_prefill=False,
            is_chunked_prefill=True,
        )

    def expected_key_row(latent: torch.Tensor, position: int) -> torch.Tensor:
        rotated = apply_interleaved_rope(latent.unsqueeze(0), torch.tensor([position]), cos_sin)
        return rotated[0]

    def expected_index_rows(latent: torch.Tensor, starts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        # The native INT8 plane stores per-row symmetric codes + FP16 scales.
        index_k = layer.indexer_key(latent)
        index_k = apply_interleaved_rope(index_k, torch.tensor(starts), cos_sin)
        return _quantize_indexer_rows_int8(index_k)

    # Step 1: 3 tokens (positions 0-2). Group (0, 1) commits; position 2 is
    # parked in the state ring.
    x1 = torch.randn(3, cfg.hidden_size)
    ctx1 = Csa2LayerContext(
        x=x1,
        qr=torch.randn(3, cfg.q_lora_rank),
        positions=torch.arange(3),
        cos_sin_cache=cos_sin,
    )
    shared = CSA2SharedRuntime()
    backend._run_compressor(layer, ctx1, build_dsa(3, 3, 0), layer_caches[2], mapping, [3], [3], shared)

    kv1, score1 = layer.compress_kv_score(x1)
    gate0 = score1[:2].softmax(dim=0)
    pooled0 = (kv1[:2] * gate0).sum(dim=0)
    latent0 = layer.compress_rmsnorm(pooled0.unsqueeze(0))[0]
    key_cache = layer_caches[2].key
    assert torch.allclose(key_cache[0, 0], expected_key_row(latent0, 0), atol=1e-6)
    exp_codes0, exp_scales0 = expected_index_rows(latent0.unsqueeze(0), [0])
    assert torch.equal(layer_caches[2].index[0, 0], exp_codes0[0])
    assert torch.allclose(layer_caches[2].indexer_scale[0, 0, 0].float(), exp_scales0[0].float())
    # One committed row after 3 tokens (ctx // ratio); the partial group's
    # members are parked in the state ring at their SWA slots.
    assert (key_cache[0, : 3 // 2].abs().sum(dim=-1) > 0).all()
    assert (key_cache[0, 3 // 2 :] == 0).all()
    state_kv = layer_caches[2].compress_kv_state.view(-1, cfg.head_dim)
    state_score = layer_caches[2].compress_score_state.view(-1, cfg.head_dim)
    assert torch.allclose(state_kv[2], kv1[2], atol=1e-6)
    assert torch.allclose(state_score[2], score1[2], atol=1e-6)

    # Step 2: 3 more tokens (positions 3-5). Group (2, 3) completes across the
    # chunk boundary: member 2 comes from the parked state, member 3 is fresh.
    x2 = torch.randn(3, cfg.hidden_size)
    ctx2 = Csa2LayerContext(
        x=x2,
        qr=torch.randn(3, cfg.q_lora_rank),
        positions=torch.arange(3, 6),
        cos_sin_cache=cos_sin,
    )
    backend._run_compressor(layer, ctx2, build_dsa(6, 3, 3), layer_caches[2], mapping, [3], [6], shared)

    kv2, score2 = layer.compress_kv_score(x2)
    members = torch.stack((state_kv[2].clone(), kv2[0]))
    gates = torch.stack((state_score[2].clone(), score2[0])).softmax(dim=0)
    pooled1 = (members * gates).sum(dim=0)
    latent1 = layer.compress_rmsnorm(pooled1.unsqueeze(0))[0]
    gate2 = score2[1:3].softmax(dim=0)
    pooled2 = (kv2[1:3] * gate2).sum(dim=0)
    latent2 = layer.compress_rmsnorm(pooled2.unsqueeze(0))[0]
    # RMSNorm sits AFTER pooling; RoPE uses the group-start position.
    assert torch.allclose(key_cache[0, 1], expected_key_row(latent1, 2), atol=1e-6)
    assert torch.allclose(key_cache[0, 2], expected_key_row(latent2, 4), atol=1e-6)
    exp_codes, exp_scales = expected_index_rows(torch.stack((latent1, latent2)), [2, 4])
    assert torch.equal(layer_caches[2].index[0, 1:3], exp_codes)
    assert torch.allclose(layer_caches[2].indexer_scale[0, 1:3, 0].float(), exp_scales.float())
    assert (key_cache[0, : 6 // 2].abs().sum(dim=-1) > 0).all()
    assert (key_cache[0, 6 // 2 :] == 0).all()

    # Ratio 1 (layer 4): a plain projection, one row per token, no gate.
    layer4 = model.layers[4].self_attn
    mapping4 = backend._resolve_cache_mapping(4, layer4.mode.compress_ratio)
    x = torch.randn(5, cfg.hidden_size)
    ctx = Csa2LayerContext(
        x=x,
        qr=torch.randn(5, cfg.q_lora_rank),
        positions=torch.arange(5),
        cos_sin_cache=cos_sin,
    )
    shared4 = CSA2SharedRuntime()
    backend._run_compressor(layer4, ctx, build_dsa(5, 5, 0), layer_caches[4], mapping4, [5], [5], shared4)
    kv, _ = layer4.compress_kv_score(x)
    latent = layer4.compress_rmsnorm(kv)
    expected = apply_interleaved_rope(latent, torch.arange(5), cos_sin)
    assert torch.allclose(layer_caches[4].key[0, :5], expected, atol=1e-6)
    assert (layer_caches[4].key[0, 5:] == 0).all()
    # Ratio 1 keeps no pooling states and no gate.
    assert not hasattr(layer4, "cmp_wgate")
    assert layer_caches[4].compress_kv_state is None
    assert layer_caches[4].compress_score_state is None


def test_compressor_padded_row_uses_nonnegative_rope_position() -> None:
    """A fully padded row (q_len=1, ctx_len=0) on a ratio-2 layer must not
    drive the compressor RoPE position negative.

    With ``ctx_len == 0`` the row is inert (``commit_mask`` all-False, every
    slot mask ``-1``), but the ratio-2 branch still feeds
    ``group_starts = (group_idx * ratio)`` to ``apply_interleaved_rope``, whose
    ``cos_sin_cache.index_select(0, positions)`` rejects the negative
    ``group_idx = floor(-1 / 2) = -1``. Only an upper clamp used to guard this,
    so the row crashed before the mask could make it a no-op; the fix clamps
    the group-start element to a valid non-negative position. The placeholder
    latent is invalid, so it must stay out of the caches.
    """
    lm = _make_forward_lm(torch.float32, seed=11)
    cfg = lm.cfg
    model = lm.model
    backend = _make_csa2_backend(cfg)
    layer_caches = _allocate_v41_layer_caches(cfg, n_seqs=1, dtype=torch.float32)
    backend.bind_kv_caches(layer_caches)
    layer = model.layers[2].self_attn
    assert layer.mode.compress_ratio == 2
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    cos_sin = model.compress_rotary.cos_sin_cache

    dsa = backend._builder.build(
        multi_block_tables=[
            torch.tensor([[0, 1]], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
        ],
        kv_seq_lens=[0],
        q_seq_lens=[1],
        positions=torch.arange(0, 1, dtype=torch.int64),
        dsa_cos_sin=None,
        is_prefill=False,
        is_chunked_prefill=True,
    )
    ctx = Csa2LayerContext(
        x=torch.randn(1, cfg.hidden_size),
        qr=torch.randn(1, cfg.q_lora_rank),
        positions=torch.arange(0, 1),
        cos_sin_cache=cos_sin,
    )
    key_before = layer_caches[2].key.clone()
    index_before = layer_caches[2].index.clone()

    # Pre-fix this raised IndexError inside apply_interleaved_rope (:758).
    backend._run_compressor(layer, ctx, dsa, layer_caches[2], mapping, [1], [0], CSA2SharedRuntime())

    # The padded row is unwritten: the key/index caches are byte-identical.
    assert torch.equal(layer_caches[2].key, key_before)
    assert torch.equal(layer_caches[2].index, index_before)


def test_compressor_state_ring_read_before_write() -> None:
    """Ring=32 fallback must read the residual BEFORE it re-parks (K2 -> K3).

    Reproduces the ring-32 hazard: with ``prev_ctx`` odd and ``q_len >= ring``,
    the chunk re-parks position ``prev_ctx + ring - 1`` into the same ring slot
    as the residual position ``prev_ctx - 1`` that this forward's group pooling
    must read. If the park scatter runs first (the pre-fix order) it clobbers
    the residual and group 0 pools the wrong member. The Triton kernel keeps the
    read-before-write order, so the torch fallback must match it.
    """
    torch.manual_seed(7)
    # window_size == state ring rows (see kDsv41CompressStateRows = 32);
    # production fixes it at 32, here it is the model's window size.
    fwd_cfg = {**_DEEPSEEK_V41_FORWARD_CONFIG, "window_size": 32, "sliding_window": 32}
    lm = DeepseekV41ForCausalLM({**fwd_cfg, "device": "cpu", "dtype": torch.float32})
    _random_init_v41(lm)
    cfg = lm.cfg
    assert cfg.window_size == 32
    model = lm.model
    backend = _make_csa2_backend(cfg)
    layer_caches = _allocate_v41_layer_caches(cfg, n_seqs=1, dtype=torch.float32)
    backend.bind_kv_caches(layer_caches)
    layer = model.layers[2].self_attn
    assert layer.mode.compress_ratio == 2
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    cos_sin = model.compress_rotary.cos_sin_cache
    state_rows = layer_caches[2].compress_kv_state.size(1)
    assert state_rows == 32
    state_kv = layer_caches[2].compress_kv_state.view(-1, cfg.head_dim)
    state_score = layer_caches[2].compress_score_state.view(-1, cfg.head_dim)

    def build_dsa(kv_len: int, q_len: int, start: int) -> SimpleNamespace:
        # One SWA ring block per sequence (production V4.1: window == block size),
        # so the state slot is exactly ``position % state_rows``.
        return backend._builder.build(
            multi_block_tables=[
                torch.tensor([[0]], dtype=torch.int32),
                torch.tensor([[0]], dtype=torch.int32),
            ],
            kv_seq_lens=[kv_len],
            q_seq_lens=[q_len],
            positions=torch.arange(start, start + q_len, dtype=torch.int64),
            dsa_cos_sin=None,
            is_prefill=False,
            is_chunked_prefill=True,
        )

    def expected_key_row(latent: torch.Tensor, position: int) -> torch.Tensor:
        rotated = apply_interleaved_rope(latent.unsqueeze(0), torch.tensor([position]), cos_sin)
        return rotated[0]

    shared = CSA2SharedRuntime()

    # Step A: position 0 alone (prev_ctx=0, even). No group commits; position 0
    # is parked into ring slot 0 as the residual for the next chunk.
    x_a = torch.randn(1, cfg.hidden_size)
    ctx_a = Csa2LayerContext(
        x=x_a,
        qr=torch.randn(1, cfg.q_lora_rank),
        positions=torch.arange(1),
        cos_sin_cache=cos_sin,
    )
    backend._run_compressor(layer, ctx_a, build_dsa(1, 1, 0), layer_caches[2], mapping, [1], [1], shared)
    kv_a, score_a = layer.compress_kv_score(x_a)
    assert torch.allclose(state_kv[0], kv_a[0], atol=1e-6)
    assert torch.allclose(state_score[0], score_a[0], atol=1e-6)

    # Step B: positions 1..32 (prev_ctx=1 odd, q_len=32 >= ring). Group 0 = (0, 1)
    # completes: member 0 reads step A's parked residual (slot 0), member 1 is
    # fresh row 0. Position 32 re-parks into slot 0 as well.
    x_b = torch.randn(32, cfg.hidden_size)
    ctx_b = Csa2LayerContext(
        x=x_b,
        qr=torch.randn(32, cfg.q_lora_rank),
        positions=torch.arange(1, 33),
        cos_sin_cache=cos_sin,
    )
    backend._run_compressor(layer, ctx_b, build_dsa(33, 32, 1), layer_caches[2], mapping, [32], [33], shared)
    kv_b, score_b = layer.compress_kv_score(x_b)

    # Group 0's pooled row must use the step-A residual, not the step-B position
    # 32 value that lands in the same ring slot.
    members = torch.stack((kv_a[0].clone(), kv_b[0]))
    gates = torch.stack((score_a[0].clone(), score_b[0])).softmax(dim=0)
    pooled0 = (members * gates).sum(dim=0)
    latent0 = layer.compress_rmsnorm(pooled0.unsqueeze(0))[0]
    assert torch.allclose(layer_caches[2].key[0, 0], expected_key_row(latent0, 0), atol=1e-6)

    # Sanity: group 0 did NOT read position 32's projection (the buggy value).
    buggy_members = torch.stack((kv_b[31], kv_b[0]))
    buggy_gates = torch.stack((score_b[31], score_b[0])).softmax(dim=0)
    buggy_latent = layer.compress_rmsnorm((buggy_members * buggy_gates).sum(dim=0).unsqueeze(0))[0]
    assert not torch.allclose(layer_caches[2].key[0, 0], expected_key_row(buggy_latent, 0), atol=1e-4)

    # The re-park still lands in slot 0 (last writer wins), now AFTER the read.
    assert torch.allclose(state_kv[0], kv_b[31], atol=1e-6)
    assert torch.allclose(state_score[0], score_b[31], atol=1e-6)


def test_compressor_state_park_tail_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """q_len > ring must park only the trailing window (one writer per slot).

    The Triton kernel's K3 writes only the last ``min(used_len, CACHE_SIZE)``
    tokens, so each ring slot has a single writer. The torch fallback parks the
    whole chunk, so with ``q_len > state_rows`` the positions ``p`` and
    ``p + state_rows`` address the SAME ring slot inside one scatter; the NPU
    scatter's duplicate-index write order is unspecified. This test spies on the
    park scatter and asserts no slot is targeted twice in a single call (fails
    on the whole-chunk park, passes with the trailing window), plus that the
    trailing residual the next chunk reads stays correct.
    """

    import xllm.python.attention.csa2_attention as csa2_mod

    torch.manual_seed(13)
    fwd_cfg = {**_DEEPSEEK_V41_FORWARD_CONFIG, "window_size": 32, "sliding_window": 32}
    lm = DeepseekV41ForCausalLM({**fwd_cfg, "device": "cpu", "dtype": torch.float32})
    _random_init_v41(lm)
    cfg = lm.cfg
    model = lm.model
    backend = _make_csa2_backend(cfg)
    layer_caches = _allocate_v41_layer_caches(cfg, n_seqs=1, dtype=torch.float32)
    backend.bind_kv_caches(layer_caches)
    layer = model.layers[2].self_attn
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    cos_sin = model.compress_rotary.cos_sin_cache
    state_rows = layer_caches[2].compress_kv_state.size(1)
    assert state_rows == 32
    state_kv = layer_caches[2].compress_kv_state.view(-1, cfg.head_dim)

    def build_dsa(kv_len: int, q_len: int, start: int) -> SimpleNamespace:
        # One SWA ring block per sequence, so a state slot is ``position % 32``.
        return backend._builder.build(
            multi_block_tables=[
                torch.tensor([[0]], dtype=torch.int32),
                torch.tensor([[0]], dtype=torch.int32),
            ],
            kv_seq_lens=[kv_len],
            q_seq_lens=[q_len],
            positions=torch.arange(start, start + q_len, dtype=torch.int64),
            dsa_cos_sin=None,
            is_prefill=False,
            is_chunked_prefill=True,
        )

    recorded: list[tuple[tuple[int, ...], torch.Tensor]] = []
    orig_scatter = csa2_mod._scatter_by_slot

    def spy(cache, slot_mapping, value):  # noqa: ANN001 - mirrors the patched signature
        if slot_mapping is not None and cache is not None:
            recorded.append((tuple(cache.shape), slot_mapping.detach().reshape(-1).clone()))
        return orig_scatter(cache, slot_mapping, value)

    monkeypatch.setattr(csa2_mod, "_scatter_by_slot", spy)

    shared = CSA2SharedRuntime()

    # Step A: position 0 parks ring slot 0 as the residual.
    x_a = torch.randn(1, cfg.hidden_size)
    ctx_a = Csa2LayerContext(
        x=x_a,
        qr=torch.randn(1, cfg.q_lora_rank),
        positions=torch.arange(1),
        cos_sin_cache=cos_sin,
    )
    backend._run_compressor(layer, ctx_a, build_dsa(1, 1, 0), layer_caches[2], mapping, [1], [1], shared)

    # Step B: q_len=40 > state_rows, prev_ctx=1 (odd).
    q_len = 40
    prev_ctx = 1
    x_b = torch.randn(q_len, cfg.hidden_size)
    ctx_b = Csa2LayerContext(
        x=x_b,
        qr=torch.randn(q_len, cfg.q_lora_rank),
        positions=torch.arange(prev_ctx, prev_ctx + q_len),
        cos_sin_cache=cos_sin,
    )
    recorded.clear()
    backend._run_compressor(
        layer,
        ctx_b,
        build_dsa(prev_ctx + q_len, q_len, prev_ctx),
        layer_caches[2],
        mapping,
        [q_len],
        [prev_ctx + q_len],
        shared,
    )

    assert len(recorded) >= 2
    # The park scatter targets the flat state ring plane
    # (_SWA_RING_BLOCKS * state_rows, head_dim); the layer also scatters its
    # key/index token caches (different shapes) through the same helper.
    state_shape = (_SWA_RING_BLOCKS * state_rows, cfg.head_dim)
    park_scatters = [s for (shape, s) in recorded if shape == state_shape]
    assert len(park_scatters) == 2  # kv-state + score-state plane
    for slots in park_scatters:
        valid = slots[slots >= 0].tolist()
        # One writer per ring slot inside a single scatter.
        assert len(valid) == len(set(valid)), f"duplicate park slot in one scatter: {valid}"

    tail_rows = torch.arange(q_len - state_rows, q_len)
    tail_positions = prev_ctx + tail_rows
    tail_parked = tail_positions[(tail_positions + 1) % 2 != 0]
    expected_slots = sorted(torch.unique(tail_parked % state_rows).tolist())
    valid_union = sorted({int(s) for s in torch.cat(park_scatters).tolist() if s >= 0})
    assert valid_union == expected_slots

    # The last parked position (prev_ctx + q_len - 1 = 40, row 39) is the tail
    # residual the next chunk reads; it must survive (last writer is the tail).
    kv_b, _ = layer.compress_kv_score(x_b)
    assert torch.allclose(state_kv[(prev_ctx + q_len - 1) % state_rows], kv_b[q_len - 1], atol=1e-6)


# ---------------------------------------------------------------------------
# Indexer scoring (semantics doc section 5)
# ---------------------------------------------------------------------------


def test_indexer_scoring() -> None:
    # relu-weighted einsum: score[s, t] = sum_h w[s, h] * relu(q[s, h] . k[t]).
    q = torch.tensor([[[1.0, -1.0], [2.0, 0.0]], [[0.0, 2.0], [-1.0, 1.0]]])
    index_k = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    weights = torch.tensor([[0.5, 2.0], [1.0, -0.5]])
    expected = torch.tensor([[4.5, 0.0, 4.0], [0.0, 1.5, 2.0]])
    torch.testing.assert_close(_indexer_score(q, index_k, weights), expected, atol=0, rtol=0)
    lm = _make_forward_lm(torch.float32, seed=22)
    layer = lm.model.layers[2].self_attn
    x = torch.randn(4, lm.cfg.hidden_size)
    scale = layer.indexer.head_dim**-0.5 * layer.indexer.n_heads**-0.5
    assert torch.allclose(layer.indexer_weights(x), layer.indexer.weights_proj(x) * scale)

    # Top-k: picks are re-sorted by position (valid picks ascending, invalid
    # tail last), unreachable picks become -1, valid picks shift by the
    # window-row offset. Positions 3-4 are beyond the visibility count.
    score_row = torch.tensor([[3.0, 1.0, 2.0, float("-inf"), float("-inf")]])
    idxs = _indexer_topk(score_row, torch.tensor([3]), index_topk=4, offset=7)
    assert idxs.tolist() == [[7, 8, 9, -1]]

    # Pool-outside rows hold finite positions inside the visible range (the
    # Reindex pool mask), so a pool smaller than index_topk must drop its
    # -inf-scored picks onto the -1 sentinel instead of letting the
    # visibility check pass them.
    score_pool = torch.tensor([[3.0, float("-inf"), 1.0, 2.0, float("-inf")]])
    idxs_pool = _indexer_topk(score_pool, torch.tensor([5]), index_topk=4, offset=7)
    assert idxs_pool.tolist() == [[7, -1, 9, 10]]

    # Candidate pool: block score = max over its positions, the newest partial
    # block is pinned, unreachable picks are dropped.
    score_pool = torch.tensor(
        [[1.0, 2.0, float("-inf"), float("-inf"), 3.0, 4.0, float("-inf"), float("-inf"), float("-inf"), float("-inf")]]
    )
    pinned = _select_candidate_blocks(score_pool, torch.tensor([6]), topk_blocks=1, block_size=4)
    assert pinned.tolist() == [[False] * 4 + [True] * 4 + [False] * 2]
    both = _select_candidate_blocks(score_pool, torch.tensor([6]), topk_blocks=2, block_size=4)
    assert both.tolist() == [[True] * 8 + [False] * 2]


def test_indexer_causal_visibility_and_candidate_pool() -> None:
    lm = _make_forward_lm(torch.float32, seed=23)
    cfg = lm.cfg
    backend = _make_csa2_backend(cfg)
    cos_sin = lm.model.compress_rotary.cos_sin_cache

    # Full layer 2 (ratio 2): fresh top-k over the shared index cache. Every
    # valid pick must address a compressed group the query has fully passed
    # (t < (p + 1) // ratio) and land inside the window-row offset.
    layer2 = lm.model.layers[2].self_attn
    index_cache = torch.randint(-127, 128, (1, _TOKEN_BLOCK_SIZE, cfg.index_head_dim), dtype=torch.int8)
    index_scale = (torch.rand(1, _TOKEN_BLOCK_SIZE, 1) + 0.1).to(torch.float16)
    shared = CSA2SharedRuntime(
        index_cache=index_cache,
        index_scale=index_scale,
        index_block_table=torch.tensor([[0]], dtype=torch.int32),
        compress_ratio=2,
    )
    q_len, ctx_len = 8, 8
    ctx = Csa2LayerContext(
        x=torch.randn(q_len, cfg.hidden_size),
        qr=torch.randn(q_len, cfg.q_lora_rank),
        positions=torch.arange(q_len),
        cos_sin_cache=cos_sin,
    )
    topk = backend._run_indexer(layer2, ctx, None, [q_len], [ctx_len], shared)
    # The fixed-capacity window is [ring candidates ; chunk], so the
    # compressed region starts after window_size + q_len rows.
    offset = cfg.window_size + q_len
    for query in range(q_len):
        visible = (query + 1) // 2
        picks = topk[0, query]
        valid = picks[picks >= 0] - offset
        assert ((valid >= 0) & (valid < visible)).all()
        assert valid.numel() == min(cfg.index_topk, visible)
    # A Full layer before the candidate source does not build the pool.
    assert shared.candidates is None

    # Candidate-source layer 4 publishes the per-sequence pool.
    layer4 = lm.model.layers[4].self_attn
    shared4 = CSA2SharedRuntime(
        index_cache=torch.randint(-127, 128, (1, _TOKEN_BLOCK_SIZE, cfg.index_head_dim), dtype=torch.int8),
        index_scale=(torch.rand(1, _TOKEN_BLOCK_SIZE, 1) + 0.1).to(torch.float16),
        index_block_table=torch.tensor([[0]], dtype=torch.int32),
        compress_ratio=1,
    )
    backend._run_indexer(layer4, ctx, None, [q_len], [ctx_len], shared4)
    assert shared4.candidates_layer == cfg.candidate_source_layer_id
    assert len(shared4.candidates) == 1

    # Reindex layer 5 re-scores the shared K restricted to the pool. With the
    # query past enough context that visibility no longer truncates the picks,
    # every pick the visibility filter keeps comes from the pool.
    layer5 = lm.model.layers[5].self_attn
    pool = torch.zeros(1, ctx_len, dtype=torch.bool)
    pool[0, [1, 3, 4, 6]] = True
    shared5 = CSA2SharedRuntime(
        index_cache=shared4.index_cache,
        index_scale=shared4.index_scale,
        index_block_table=shared4.index_block_table,
        compress_ratio=1,
        candidates=[pool],
    )
    ctx_late = Csa2LayerContext(
        x=torch.randn(1, cfg.hidden_size),
        qr=torch.randn(1, cfg.q_lora_rank),
        positions=torch.tensor([ctx_len - 1]),
        cos_sin_cache=cos_sin,
    )
    topk5 = backend._run_indexer(layer5, ctx_late, None, [1], [ctx_len], shared5)
    picks = topk5[0, 0]
    assert (picks[picks >= 0] - (cfg.window_size + 1)).tolist() == [1, 3, 4, 6]

    # Regression: a candidate pool smaller than
    # index_topk must not leak pool-outside rows into the picks. The pool
    # holds fewer rows than index_topk while every non-pool row still sits
    # inside the visible range, so the visibility filter alone cannot exclude
    # them -- only the -inf pool mask can, and the picks it cuts must land on
    # the -1 sentinel (which attention masks before reading values, so it
    # reads pool rows + window rows only).
    backend.index_topk = 512
    topk_wide = backend._run_indexer(layer5, ctx_late, None, [1], [ctx_len], shared5)
    picks_wide = topk_wide[0, 0]
    assert picks_wide.numel() == ctx_len
    assert (picks_wide[picks_wide >= 0] - (cfg.window_size + 1)).tolist() == [1, 3, 4, 6]
    assert (picks_wide == -1).sum().item() == ctx_len - 4


# ---------------------------------------------------------------------------
# mHC final merge (semantics doc section 7)
# ---------------------------------------------------------------------------


@npu_only
def test_mhc_final_merge_is_learned_weighted_sum() -> None:
    device = _active_device()
    assert device.type == "npu"
    lm = _make_forward_lm(torch.float32, seed=31, device=device)
    assert lm.model.norm.weight.device.type == "npu"
    # Boost the hc bases so the per-copy coefficients are clearly non-uniform
    # (a near-uniform sigmoid would make the merge indistinguishable from a mean).
    with torch.no_grad():
        for layer in lm.model.layers:
            layer.hc.hc_attn_base.normal_(mean=0.0, std=1.5)
            layer.hc.hc_ffn_base.normal_(mean=0.0, std=1.5)
            layer.hc.hc_attn_scale.fill_(1.0)
            layer.hc.hc_ffn_scale.fill_(1.0)
    harness = _V41ForwardHarness(lm, _DEEPSEEK_V41_FORWARD_CONFIG, n_seqs=1, dtype=torch.float32, device=device)
    assert harness.layer_caches[0].swa.device.type == "npu"

    captured: dict[int, dict[str, torch.Tensor]] = {}
    for layer_id in (4, 5):
        decoder_layer = lm.model.layers[layer_id]
        original = decoder_layer.forward

        def make_wrapper(orig, store):
            def wrapper(
                hidden,
                positions,
                cos_sin_cache,
                input_ids=None,
                pre_mix=None,
                engram_hashes=None,
                engram_mask=None,
                sp_metadata=None,
            ):
                out, ffn_pre = orig(
                    hidden,
                    positions,
                    cos_sin_cache,
                    input_ids,
                    pre_mix,
                    engram_hashes,
                    engram_mask,
                    sp_metadata=sp_metadata,
                )
                store["hidden"] = out.clone()
                store["ffn_pre"] = ffn_pre.clone()
                return out, ffn_pre

            return wrapper

        decoder_layer.forward = make_wrapper(original, captured.setdefault(layer_id, {}))

    input_ids = torch.randint(0, lm.cfg.vocab_size, (5,)).to(device)
    with torch.inference_mode():
        hidden = harness.step(input_ids, torch.arange(5, device=device), [5], [5], is_prefill=True)

    last = captured[5]
    earlier = captured[4]
    # The learned coefficients are per-token and non-uniform.
    assert last["ffn_pre"].shape == (5, lm.cfg.hc_mult)
    assert (last["ffn_pre"].std(dim=-1) > 1e-3).all()

    with torch.inference_mode():
        hc = lm.model.layers[5].hc
        expected = lm.model.norm(hc.hc_pre(last["hidden"], last["ffn_pre"]))
        mean_merge = lm.model.norm(last["hidden"].float().mean(dim=-2))
        earlier_merge = lm.model.norm(hc.hc_pre(last["hidden"], earlier["ffn_pre"]))
    # The final collapse is the learned weighted sum with the LAST block's
    # ffn_pre -- not a mean, not an earlier block's coefficients.
    assert torch.allclose(hidden, expected, atol=1e-5)
    assert not torch.allclose(hidden, mean_merge, atol=1e-3)
    assert not torch.allclose(hidden, earlier_merge, atol=1e-3)


# ---------------------------------------------------------------------------
# Forward smoke + prefill-vs-decode consistency (milestone gate)
# ---------------------------------------------------------------------------


@npu_only
def test_forward_smoke_and_prefill_decode_consistency() -> None:
    device = _active_device()
    assert device.type == "npu"
    lm = _make_forward_lm(torch.bfloat16, seed=41, device=device)
    assert lm.model.norm.weight.device.type == "npu"
    cfg = lm.cfg
    # A prompt one token past the window keeps every query of the prefill chunk
    # inside the window (prompt_len == window_size is the boundary that a
    # chunk-level window bound would still mask identically).
    n_seqs, prompt_len, decode_steps = 2, cfg.window_size + 1, 4
    harness = _V41ForwardHarness(lm, _DEEPSEEK_V41_FORWARD_CONFIG, n_seqs, torch.bfloat16, device=device)
    assert harness.layer_caches[0].swa.device.type == "npu"
    input_ids = torch.randint(0, cfg.vocab_size, (n_seqs, prompt_len)).to(device)

    # -- Prefill: the whole 18-token prompt in one batch (2 seqs x 9 tokens).
    with torch.inference_mode():
        hidden = harness.step(
            input_ids.reshape(-1),
            torch.arange(prompt_len, device=device).repeat(n_seqs),
            [prompt_len] * n_seqs,
            [prompt_len] * n_seqs,
            is_prefill=True,
        )
    assert hidden.shape == (n_seqs * prompt_len, cfg.hidden_size)
    assert torch.isfinite(hidden.float()).all()
    prefill_logits = harness.logits(hidden)
    assert prefill_logits.shape == (n_seqs * prompt_len, cfg.vocab_size)
    assert torch.isfinite(prefill_logits).all()

    # SWA ring writes: positions 0-7 fill the first ring block of each
    # sequence; position 8 opens the second ring block.
    swa = harness.layer_caches[0].swa
    assert (swa[0] == 0).all()
    first_blocks = harness.swa_bt[:, 0].tolist()
    second_blocks = harness.swa_bt[:, 1].tolist()
    for first, second in zip(first_blocks, second_blocks):
        assert (swa[first].abs().sum(dim=-1) > 0).all()
        assert swa[second, 0].abs().sum(dim=-1) > 0
        assert (swa[second, 1:] == 0).all()

    # Committed compressed rows = ctx // ratio for both kv sources. Block 0 is
    # the reserved zero padding sink, so sequence 0's real block is index 1.
    key2 = harness.layer_caches[2].key
    key4 = harness.layer_caches[4].key
    assert (key2[1, : prompt_len // 2].abs().sum(dim=-1) > 0).all()
    assert (key2[1, prompt_len // 2 :] == 0).all()
    assert (key4[1, :prompt_len].abs().sum(dim=-1) > 0).all()
    assert (key4[1, prompt_len:] == 0).all()

    # Reuse layer 3 consumes the group source's top-k object as-is.
    assert lm.model.layers[3].self_attn._csa2_used_topk is lm.model.layers[2].self_attn._csa2_used_topk
    # The candidate pool is published by layer 4 only, and the reindex layer's
    # picks stay inside the pool.
    shared = harness.backend._v41_shared
    assert shared.candidates_layer == cfg.candidate_source_layer_id
    topk5 = lm.model.layers[5].self_attn._csa2_used_topk
    # Layer 5 (ratio 1) ran with q_len = prompt_len, so its compressed picks
    # start after window_size + prompt_len window rows.
    compress_offset = cfg.window_size + prompt_len
    for seq in range(n_seqs):
        pool = shared.candidates[seq]
        for query in range(prompt_len):
            valid = topk5[seq, query] - compress_offset
            for value in valid[valid >= 0].tolist():
                assert pool[query, value]

    # -- Decode: 4 single-token steps per sequence continue the same caches.
    decode_ids = torch.randint(0, cfg.vocab_size, (n_seqs, decode_steps)).to(device)
    for step in range(decode_steps):
        position = prompt_len + step
        with torch.inference_mode():
            step_hidden = harness.step(
                decode_ids[:, step],
                torch.full((n_seqs,), position, device=device),
                [position + 1] * n_seqs,
                [1] * n_seqs,
                is_prefill=False,
            )
        assert step_hidden.shape == (n_seqs, cfg.hidden_size)
        assert torch.isfinite(step_hidden.float()).all()
    # Ring writes for positions 8-12 fill the second ring block rows 0-4
    # (position 8 from the prefill, 9-12 from the decode steps).
    second_block_rows = prompt_len - cfg.window_size + decode_steps
    assert (swa[0] == 0).all()
    for second in second_blocks:
        assert (swa[second, :second_block_rows].abs().sum(dim=-1) > 0).all()
        assert (swa[second, second_block_rows:] == 0).all()
    # Committed rows follow ctx // ratio at ctx = prompt_len + decode_steps.
    # Block 0 is the reserved zero padding sink; sequence 0's block is index 1.
    ctx_len = prompt_len + decode_steps
    assert (key2[1, : ctx_len // 2].abs().sum(dim=-1) > 0).all()
    assert (key2[1, ctx_len // 2 :] == 0).all()
    assert (key4[1, :ctx_len].abs().sum(dim=-1) > 0).all()
    assert (key4[1, ctx_len:] == 0).all()

    # -- Consistency: the same prompt re-run token by token as decode steps
    # with fresh caches reproduces the prefill logits.
    replay = _V41ForwardHarness(lm, _DEEPSEEK_V41_FORWARD_CONFIG, n_seqs, torch.bfloat16, device=device)
    replay_logits = []
    for position in range(prompt_len):
        with torch.inference_mode():
            step_hidden = replay.step(
                input_ids[:, position],
                torch.full((n_seqs,), position, device=device),
                [position + 1] * n_seqs,
                [1] * n_seqs,
                is_prefill=False,
            )
        replay_logits.append(replay.logits(step_hidden))
    for position in range(prompt_len):
        for seq in range(n_seqs):
            expected = prefill_logits[seq * prompt_len + position]
            diff = (replay_logits[position][seq] - expected).abs().max().item()
            assert diff < 2e-2, f"decode replay diverged at position {position} of sequence {seq}: {diff}"


# ---------------------------------------------------------------------------
# Engram host offload (engram_config.cpu_offload)
# ---------------------------------------------------------------------------


@pytest.fixture
def _engram_offload_lookup_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the CPU oracle only when the native lookup op is absent."""
    try:
        torch.empty(1, pin_memory=True)
    except RuntimeError as error:
        if "pin_memory allocator" not in str(error):
            raise
        pytest.skip("this PyTorch build cannot allocate pinned Engram staging")

    import xllm.python.models.deepseek_v41_engram as engram

    try:
        engram._get_engram_lookup_op()
    except RuntimeError:
        monkeypatch.setattr(engram, "_get_engram_lookup_op", lambda: _reference_engram_lookup)


def _int8_engram_payload(head_sizes: list[int], dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows = sum(head_sizes)
    g = torch.Generator().manual_seed(seed)
    payload = torch.randint(-127, 128, (num_rows, dim), dtype=torch.int8, generator=g)
    scales = torch.rand(num_rows, dim // 32, generator=g).float() * 0.05 + 0.01
    return payload, scales


def _make_int8_embedding(
    head_sizes: list[int],
    dim: int,
    payload: torch.Tensor,
    scales: torch.Tensor,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
    offload: bool = False,
) -> EngramEmbedding:
    emb = EngramEmbedding(
        sum(head_sizes),
        dim,
        head_sizes,
        tp_size,
        tp_rank,
        storage=ENGRAM_STORAGE_INT8,
        device=torch.device("cpu"),
        offload=offload,
    )
    with torch.no_grad():
        emb.weight.copy_(payload[emb.vocab_start : emb.vocab_end])
        emb.weight_scale.copy_(scales[emb.vocab_start : emb.vocab_end])
    return emb


def _engram_ids(head_sizes: list[int], num_tokens: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(num_tokens, len(head_sizes), dtype=torch.int64)
    for j, size in enumerate(head_sizes):
        ids[:, j] = torch.randint(0, size, (num_tokens,), generator=g) + sum(head_sizes[:j])
    return ids


# ---------------------------------------------------------------------------
# Engram graph-visible staging stability: the graph block address must not move
# ---------------------------------------------------------------------------


def test_engram_graph_staging_address_stable_across_eager_growth(_engram_offload_lookup_op) -> None:
    """The graph-visible block never moves, even when the eager path grows."""
    head_sizes = [7, 11]
    payload, scales = _int8_engram_payload(head_sizes, 32, 11)
    off = _make_int8_embedding(head_sizes, 32, payload, scales, offload=True)

    ids = _engram_ids(head_sizes, 4, 1)
    graph_rows = off.local_block(ids, graph_visible=True).clone()
    graph_ptr = off._graph_staged_device.data_ptr()
    graph_capacity = off._graph_capacity

    # A much larger eager pass allocates/moves its own block...
    eager_rows = off.local_block(_engram_ids(head_sizes, 300, 2), graph_visible=False)
    assert eager_rows.shape[0] == 300
    assert off._eager_capacity >= 300
    # ...and leaves the graph-visible block (address and capacity) untouched.
    assert off._graph_staged_device.data_ptr() == graph_ptr
    assert off._graph_capacity == graph_capacity

    again = off.local_block(ids, graph_visible=True)
    assert again.data_ptr() == graph_ptr
    assert torch.equal(again, graph_rows)
    # Both staging blocks dequantize bitwise identically.
    assert torch.equal(off.local_block(ids, graph_visible=False), graph_rows)


def test_engram_graph_staging_reserves_the_capacity_hint(_engram_offload_lookup_op) -> None:
    """A runner-supplied bucket hint pre-sizes the block for every later bucket.

    Regression: capture is lazy and buckets warm up ascending, so
    without the hint the block would be fixed at the first (smallest) bucket and
    a larger decode bucket would raise. With the hint the first allocation
    already covers the largest bucket.
    """
    head_sizes = [7, 11]
    payload, scales = _int8_engram_payload(head_sizes, 32, 12)
    off = _make_int8_embedding(head_sizes, 32, payload, scales, offload=True)

    off.set_graph_capacity_hint(512)
    small = off.local_block(_engram_ids(head_sizes, 4, 1), graph_visible=True)
    ptr = off._graph_staged_device.data_ptr()
    assert off._graph_capacity == 512  # the hint, not the 256 floor / 4 rows

    # The later, larger bucket stages into the same pre-sized block.
    larger = off.local_block(_engram_ids(head_sizes, 300, 2), graph_visible=True)
    assert larger.shape[0] == 300
    assert off._graph_staged_device.data_ptr() == ptr
    assert off._graph_capacity == 512
    assert not torch.equal(larger, small)  # not a stale prefix read


def test_engram_graph_staging_fails_loud_beyond_captured_capacity(_engram_offload_lookup_op) -> None:
    """Beyond even the hint the block still raises instead of moving the address."""
    head_sizes = [7, 11]
    payload, scales = _int8_engram_payload(head_sizes, 32, 12)
    off = _make_int8_embedding(head_sizes, 32, payload, scales, offload=True)

    off.set_graph_capacity_hint(512)
    _ = off.local_block(_engram_ids(head_sizes, 4, 1), graph_visible=True)
    ptr = off._graph_staged_device.data_ptr()
    capacity = off._graph_capacity
    assert capacity == 512

    with pytest.raises(RuntimeError, match="graph-visible staging capacity exceeded"):
        off.local_block(_engram_ids(head_sizes, 600, 2), graph_visible=True)
    # The refusal must not have moved or freed the captured address.
    assert off._graph_staged_device.data_ptr() == ptr
    assert off._graph_capacity == capacity
    # The eager path is unaffected by the refusal.
    assert off.local_block(_engram_ids(head_sizes, 600, 3), graph_visible=False).shape[0] == 600


def test_engram_graph_staging_matches_device_path(_engram_offload_lookup_op) -> None:
    """Rows staged into the graph-visible block equal the device-path rows."""
    head_sizes = [7, 11, 13, 5, 3]
    dim = 32
    payload, scales = _int8_engram_payload(head_sizes, dim, 13)
    ref = _make_int8_embedding(head_sizes, dim, payload, scales)
    off = _make_int8_embedding(head_sizes, dim, payload, scales, offload=True)
    ids = _engram_ids(head_sizes, 9, 14)
    assert torch.equal(off.local_block(ids, graph_visible=True), ref.local_block(ids))


def _graph_forward_context() -> ForwardContext:
    """A ``ForwardContext`` that makes ``in_acl_graph()`` true (graph warmup)."""
    return ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        execution_state=AclGraphExecutionState({}),
    )


def test_engram_graph_visible_forward_keeps_the_graph_block(_engram_offload_lookup_op) -> None:
    """Warmup's ``embed(hash_ids)`` must not re-mount onto the eager block.

    Audit reproduction chain: runner pre-graph staging -> warmup layer call
    ``embed(hash_ids)`` under ``in_acl_graph()`` -> capture ``embed(None)``.
    Before the fix ``embed(hash_ids)`` unconditional re-mounted
    ``_staged_local`` to the eager block, so the capture read -- and the
    captured graph baked -- the eager address, which a long-context eager
    prefill then moves.
    """
    layout = _engram_test_layout(layer_id=1)
    off = _make_int8_engram(layout, 48, 2, offload=True)
    ids = torch.zeros(4, layout.n_hash_cols, dtype=torch.int64)
    reference = _make_int8_engram(layout, 48, 2, offload=False)
    with torch.no_grad():
        reference.embed_tokens.weight.copy_(off.embed_tokens.weight)
        reference.embed_tokens.weight_scale.copy_(off.embed_tokens.weight_scale)
    reference.prepare_embeddings(ids)
    expected_rows = reference.embed(None).clone()

    with forward_context(_graph_forward_context()):
        off.prepare_embeddings(ids, graph_visible=True)  # runner pre-graph staging
        graph_ptr = off.embed_tokens._graph_staged_device.data_ptr()
        _ = off.embed(ids)  # warmup decoder layer call (hash_ids is not None)
        capture_rows = off.embed(None)  # capture read
        assert capture_rows.data_ptr() == graph_ptr
        assert off._staged_local_graph is True
        assert (
            off._staged_local.untyped_storage().data_ptr()
            == off.embed_tokens._graph_staged_device.untyped_storage().data_ptr()
        )

    # A long-context eager prefill grows its own block, never the graph's.
    off.prepare_embeddings(torch.zeros(300, layout.n_hash_cols, dtype=torch.int64), graph_visible=False)
    assert off.embed_tokens._eager_staged_device.shape[0] >= 300
    assert off.embed_tokens._graph_staged_device.data_ptr() == graph_ptr

    # Every replay re-stages into the graph block and keeps reading it.
    with forward_context(_graph_forward_context()):
        off.prepare_embeddings(ids, graph_visible=True)
        assert off.embed(None).data_ptr() == graph_ptr
        assert off.embed(ids).data_ptr() == graph_ptr
        assert torch.equal(off.embed(None), expected_rows)
        assert torch.equal(off.embed(ids), expected_rows)


def test_engram_eager_forward_after_graph_staging_uses_the_eager_block(_engram_offload_lookup_op) -> None:
    """An eager forward must not read the graph-visible block."""
    layout = _engram_test_layout(layer_id=1)
    off = _make_int8_engram(layout, 48, 2, offload=True)
    ids = torch.zeros(4, layout.n_hash_cols, dtype=torch.int64)

    with forward_context(_graph_forward_context()):
        off.prepare_embeddings(ids, graph_visible=True)
        _ = off.embed(ids)
        assert off._staged_local_graph is True

    # Outside the graph the same layer call falls back to the eager block.
    assert off.embed(ids).data_ptr() == off.embed_tokens._eager_staged_device.data_ptr()
    assert off._staged_local_graph is False
    assert (
        off._staged_local.untyped_storage().data_ptr()
        == off.embed_tokens._eager_staged_device.untyped_storage().data_ptr()
    )


# ---------------------------------------------------------------------------
# Engram test fixtures
# ---------------------------------------------------------------------------


def _engram_test_layout(layer_id: int) -> EngramLayout:
    return EngramLayout(
        layer_ids=[layer_id],
        num_embeddings=[290],
        max_ngram_size=3,
        n_heads=2,
        head_dim=32,
        vocab_size=64,
        compressed_vocab_size=16,
        pad_token_id=0,
    )


def test_close_host_offload_releases_every_layer_despite_one_failure() -> None:
    """A single layer's close failure must not leak the sibling layers' tables."""
    closed: list[str] = []

    class _Engram:
        def __init__(self, name: str, *, boom: bool = False) -> None:
            self._name = name
            self._boom = boom

        def close_host_offload(self) -> None:
            if self._boom:
                raise RuntimeError(f"{self._name} refuses to close")
            closed.append(self._name)

    class _Layer:
        def __init__(self, engram: object | None) -> None:
            self.engram = engram

    model = type("_Model", (), {})()
    model.layers = [
        _Layer(_Engram("a")),
        _Layer(_Engram("b", boom=True)),
        _Layer(_Engram("c")),
        _Layer(None),  # a non-engram layer is skipped
    ]
    with pytest.raises(RuntimeError, match="layer 1"):
        dq.DeepseekV41Model.close_host_offload(model)
    # The failing layer is reported, but the layers on both sides still closed.
    assert closed == ["a", "c"]


def test_engram_fallback_to_device_refused_after_graph_staging() -> None:
    """``fallback_to_device`` may not run once the graph block is allocated.

    The block's address is baked into a captured ACL graph
    (``_ensure_graph_staging``), so demoting the table to HBM after capture
    would leave every replay reading a freed/reused address. Both production
    call sites (loading-time fallback, post-load reconcile) run before capture,
    so the guard is never expected to fire there -- pinned by the happy path
    below.
    """
    head_sizes = [5, 7]
    dim = 32
    payload, scales = _int8_engram_payload(head_sizes, dim, 6)

    # Happy path: a fresh offload table (no graph block) demotes cleanly.
    fresh = _make_int8_embedding(head_sizes, dim, payload, scales, offload=True)
    assert fresh.fallback_to_device() is True
    assert fresh.offload is False

    # Once a graph-visible block exists the demotion is refused.
    captured = _make_int8_embedding(head_sizes, dim, payload, scales, offload=True)
    captured.set_graph_capacity_hint(16)
    captured._ensure_graph_staging(4)
    assert captured._graph_staged_device is not None
    ptr = captured._graph_staged_device.data_ptr()
    with pytest.raises(RuntimeError, match="before ACL-graph capture"):
        captured.fallback_to_device()
    # The refusal must not have disturbed the captured block.
    assert captured.offload is True
    assert captured._graph_staged_device.data_ptr() == ptr


def _fake_v41_layers(*engrams: Engram | None) -> list[SimpleNamespace]:
    """Minimal ``DeepseekV41DecoderLayer`` stand-ins carrying only ``engram``."""
    return [SimpleNamespace(engram=engram) for engram in engrams]


def test_engram_private_host_copy_failure_logs_traceback_and_falls_back() -> None:
    """Re-copy after demotion; abort startup if the HBM copy also fails."""

    class _Embed:
        def __init__(self) -> None:
            self.offload = True
            self.fallback_calls = 0

        def fallback_to_device(self) -> bool:
            self.fallback_calls += 1
            self.offload = False
            return True

    table = torch.zeros(1, 32, dtype=torch.int8)
    scale = torch.ones(1, 1, dtype=torch.float32)

    def make_self(copy_rows: Any) -> SimpleNamespace:
        return SimpleNamespace(
            _load_engram_ascend_table=lambda *args, **kwargs: (table, scale, 0, 1),
            _copy_engram_rows=copy_rows,
        )

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Capture(level=logging.WARNING)
    dq.logger.addHandler(handler)
    try:
        embed = _Embed()
        copies = 0

        def fail_first(_embed: Any, _table: torch.Tensor, _scale: torch.Tensor, _start: int, _rows: int) -> None:
            nonlocal copies
            copies += 1
            if copies == 1:
                raise RuntimeError("simulated host copy failure")

        dq.DeepseekV41ForCausalLM._load_engram_ascend_private(make_self(fail_first), None, "ck.", 7, embed)
        assert copies == 2
        assert embed.fallback_calls == 1
        assert embed.offload is False

        failed = _Embed()

        def always_fail(_embed: Any, _table: torch.Tensor, _scale: torch.Tensor, _start: int, _rows: int) -> None:
            raise RuntimeError("simulated HBM copy failure")

        with pytest.raises(RuntimeError, match="partially populated"):
            dq.DeepseekV41ForCausalLM._load_engram_ascend_private(make_self(always_fail), None, "ck.", 9, failed)
        assert failed.fallback_calls == 1

    finally:
        dq.logger.removeHandler(handler)
    host_failure = [
        record
        for record in records
        if "host-table load failed" in record.getMessage() and "layer 7" in record.getMessage()
    ]
    assert len(host_failure) == 1
    assert host_failure[0].exc_info is not None
    rendered = logging.Formatter().format(host_failure[0])
    assert "Traceback" in rendered and "simulated host copy failure" in rendered


def test_engram_offload_reconcile_skips_already_demoted_layer() -> None:
    """The layer demoted by the loader must not be demoted a second time.

    ``_load_engram_ascend`` demotes the failed layer before reconcile runs, so
    reconcile must skip it (its ``offload`` is already False) and only demote
    the layers that still offload. Discriminating: without the ``offload``
    guard ``fallback_to_device`` runs on both layers, so the call log is
    ``["a", "b"]`` instead of ``["a"]``.
    """
    layout = _engram_test_layout(layer_id=1)
    off_a = _make_int8_engram(layout, 48, 2, offload=True)
    off_b = _make_int8_engram(layout, 48, 2, offload=True)
    # The failed layer is already demoted by the loader.
    assert off_b.embed_tokens.fallback_to_device() is True
    assert off_b.offload is False

    calls: list[str] = []
    real_a = off_a.embed_tokens.fallback_to_device
    real_b = off_b.embed_tokens.fallback_to_device

    def spy_a() -> bool:
        calls.append("a")
        return real_a()

    def spy_b() -> bool:
        calls.append("b")
        return real_b()

    off_a.embed_tokens.fallback_to_device = spy_a
    off_b.embed_tokens.fallback_to_device = spy_b

    fake = SimpleNamespace(
        engram_offload_active=True, dp_shared_memory=False, layers=_fake_v41_layers(off_a, off_b, None)
    )
    assert dq.DeepseekV41Model._reconcile_engram_offload_active(fake) is True
    assert calls == ["a"], "only the still-offloading layer may be demoted"
    assert off_a.offload is False
    assert fake.engram_offload_active is False


def test_engram_offload_reconcile_keeps_offload_when_all_layers_held() -> None:
    """No per-layer fallback: the model keeps host offload for every layer."""
    layout = _engram_test_layout(layer_id=1)
    off_a = _make_int8_engram(layout, 48, 2, offload=True)
    fake = SimpleNamespace(engram_offload_active=True, dp_shared_memory=False, layers=_fake_v41_layers(off_a, None))
    assert dq.DeepseekV41Model._reconcile_engram_offload_active(fake) is False
    assert fake.engram_offload_active is True
    assert off_a.offload is True
    # Inactive models are never touched.
    inactive = SimpleNamespace(engram_offload_active=False, dp_shared_memory=False, layers=_fake_v41_layers(off_a))
    assert dq.DeepseekV41Model._reconcile_engram_offload_active(inactive) is False


def test_engram_fallback_layer_serves_embed_none_from_staged_rows() -> None:
    """A demoted layer resolves the graph contract (None ids).

    Reproduces the review chain: ``Engram(offload=True)`` ->
    ``fallback_to_device()`` -> graph-visible ``prepare_embeddings`` (writes
    ``_staged_rows``) -> ``embed(None)``. Pre-fix this raised ``no staged rows``;
    post-fix it returns the device-path rows bit-identically.
    """
    layout = _engram_test_layout(layer_id=1)
    dim, hc_mult = 48, 2
    off = _make_int8_engram(layout, dim, hc_mult, offload=True)
    dev = _make_int8_engram(layout, dim, hc_mult, offload=False)
    with torch.no_grad():
        dev.embed_tokens.weight.copy_(off.embed_tokens.weight)
        dev.embed_tokens.weight_scale.copy_(off.embed_tokens.weight_scale)

    assert off.embed_tokens.fallback_to_device() is True
    assert off.offload is False

    ids = torch.zeros(6, layout.n_hash_cols, dtype=torch.int64)
    off.prepare_embeddings(ids, graph_visible=True)
    assert off._staged_local is None
    assert off._staged_rows is not None

    replay_rows = off.embed(None)
    dev.prepare_embeddings(ids)
    assert torch.equal(replay_rows, dev._staged_rows)


def test_engram_mixed_mode_embed_none_checks_staged_row_count() -> None:
    """The mixed-mode ``embed(None)`` branch refuses a wrong-sized staging block.

    That branch (``_staged_rows`` set while ``hash_ids is None``) is
    production-unreachable today -- the all-or-nothing reconcile clears
    ``engram_offload_active`` so the capture never passes ``None`` to a
    fallback layer -- but if a future change revives it, silently returning a
    block sized for a different batch would feed the graph the wrong rows.
    ``forward`` passes the step's token count, so the mismatch is refused; the
    pre-existing ``embed(None)`` callers (no count) keep working.
    """
    layout = _engram_test_layout(layer_id=1)
    eng = _make_int8_engram(layout, 48, 2, offload=False)
    ids = torch.zeros(6, layout.n_hash_cols, dtype=torch.int64)
    eng.prepare_embeddings(ids)
    assert eng._staged_rows is not None and eng._staged_rows.shape[0] == 6

    # Matching token count resolves; a bare ``embed(None)`` (no count) too.
    assert eng.embed(None, num_tokens=6).shape[0] == 6
    assert eng.embed(None).shape[0] == 6

    # A mismatched step token count is refused instead of returning stale rows.
    with pytest.raises(RuntimeError, match="row mismatch"):
        eng.embed(None, num_tokens=3)


def test_engram_embed_re_gathers_for_a_shorter_batch(_engram_offload_lookup_op) -> None:
    """A smaller explicit batch must re-gather, and
    the case must actually discriminate the shape judge.

    ``prepare_embeddings`` and ``embed`` run in the SAME graph-visibility regime
    (the default eager one: ``in_acl_graph()`` is False under plain pytest). If
    ``prepare`` staged with ``graph_visible=True`` while ``embed`` computed
    ``graph_visible=False``, the ``_staged_local_graph != graph_visible`` term
    would be trivially true and force a re-gather regardless of the shape judge
    -- the buggy ``<`` judge would then still pass, leaving the case with no
    discriminating power. Keeping both undirected leaves the shape judge as the
    only trigger, and the direct ``_staged_local`` assertion pins its outcome.
    """
    layout = _engram_test_layout(layer_id=1)
    off = _make_int8_engram(layout, 48, 2, offload=True)
    g = torch.Generator().manual_seed(31)
    long_ids = torch.randint(0, layout.num_embeddings[0], (8, layout.n_hash_cols), generator=g)
    short_ids = torch.randint(0, layout.num_embeddings[0], (3, layout.n_hash_cols), generator=g)

    off.prepare_embeddings(long_ids)
    assert off._staged_local is not None and off._staged_local.shape[0] == 8

    # A shorter explicit call re-gathers instead of returning the 8-row prefix.
    short_rows = off.embed(short_ids)
    assert short_rows.shape[0] == 3
    # Direct consequence of the judge: the staged block itself is rebuilt at 3
    # rows. With the buggy ``<`` judge (``8 < 3`` is False) no re-gather happens
    # and this still holds the 8-row prefix, so the assertion fails there.
    assert off._staged_local.shape[0] == 3
    # Content-level evidence: the rows come from re-gathering ``short_ids``, not
    # the first 3 rows of the ``long_ids`` gather.
    ref = _make_int8_engram(layout, 48, 2, offload=True)
    ref.prepare_embeddings(short_ids)
    assert torch.equal(short_rows, ref.embed(None))


class _EngramRoutingAttnStub(nn.Module):
    """Shape-preserving attention stub so the post-engram path runs on CPU."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((hidden_size,), 0.5), requires_grad=False)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        return hidden * self.scale


class _EngramRoutingMlpStub(nn.Module):
    """Dense-MLP stub: not ``DeepseekV41MoE``, so forward takes one argument."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * 0.25


def _make_engram_routing_decoder_layer() -> DeepseekV41DecoderLayer:
    """A real ``DeepseekV41DecoderLayer`` with a real offloaded ``Engram``.

    The engram routing guard is the code under test, so the layer is real and
    only its attention / MLP -- which need the NPU CSA2 backend -- are stubbed
    with shape-preserving CPU modules. ``hc_*`` parameters start as
    ``torch.empty`` in the constructor, so they are seeded with finite values.
    """
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_TINY_CONFIG)
    layout = EngramLayout(
        layer_ids=[1],
        num_embeddings=[290],
        max_ngram_size=3,
        n_heads=2,
        head_dim=32,
        vocab_size=64,
        compressed_vocab_size=16,
        pad_token_id=0,
    )
    layer = DeepseekV41DecoderLayer(
        cfg,
        1,
        torch.float32,
        torch.device("cpu"),
        CSA2LayerMode(layer_id=1, mode=CSA2_MODE_SWA, compress_ratio=0, main_kv_source_layer=-1),
        engram_layout=layout,
        engram_storage=ENGRAM_STORAGE_INT8,
        engram_offload=True,
    )
    eng = layer.engram
    assert eng is not None
    g = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for name in ("hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base"):
            getattr(layer.hc, name).normal_(0.0, 0.02)
        for name in ("hc_attn_scale", "hc_ffn_scale"):
            getattr(layer.hc, name).fill_(1.0)
        payload = torch.randint(-127, 128, eng.embed_tokens.weight.shape, dtype=torch.int8, generator=g)
        scales = torch.rand(eng.embed_tokens.weight_scale.shape, generator=g).float() * 0.05 + 0.01
        eng.embed_tokens.weight.copy_(payload)
        eng.embed_tokens.weight_scale.copy_(scales)
        eng.wkv.weight.normal_(0.0, 0.05)
        eng.q_weight.normal_(0.0, 0.05)
        eng.k_weight.normal_(0.0, 0.05)
    layer.self_attn = _EngramRoutingAttnStub(cfg.hidden_size)
    layer.mlp = _EngramRoutingMlpStub()
    return layer


def test_decoder_layer_routes_none_hashes_to_staged_rows(_engram_offload_lookup_op) -> None:
    """The offloaded capture/replay call -- ``engram_hashes=None`` plus
    a computed mask -- must still inject engram, reading the pre-graph staged
    rows.

    That guard is the capture production entry: the host gather ran outside the
    graph, so a captured graph passes ``hash_ids=None`` and only the mask. The
    old guard (``engram_hashes is not None``) silently dropped the injection for
    that call, so the capture read nothing and every replay diverged from eager.
    Both halves are pinned here: the mask-only call injects and is bit-identical
    to the explicit-hashes call, while ``(None, None)`` truly skips engram (equal
    to the engram-disabled path).
    """
    layer = _make_engram_routing_decoder_layer()
    eng = layer.engram
    assert eng is not None and eng.offload is True

    hidden_size = layer.input_layernorm.weight.numel()
    hc_mult = layer.hc.hc_mult
    t = 5
    g = torch.Generator().manual_seed(29)
    hashes = torch.randint(
        0,
        eng.embed_tokens.num_embeddings,
        (t, 1, eng.embed_tokens.n_hash_cols),
        generator=g,
    )
    hidden = torch.randn(t, hc_mult, hidden_size, generator=g)
    positions = torch.arange(t, dtype=torch.int64)
    cos_sin_cache = torch.zeros(1)  # the attention stub ignores it
    mask = torch.tensor([True, True, False, True, True])

    # The runner's pre-graph host staging pass fills the rows a replay reads.
    eng.prepare_embeddings(hashes[:, 0], graph_visible=False)

    out_hashes, _ = layer(hidden, positions, cos_sin_cache, None, None, hashes, mask)
    out_none_mask, _ = layer(hidden, positions, cos_sin_cache, None, None, None, mask)
    out_none_none, _ = layer(hidden, positions, cos_sin_cache, None, None, None, None)

    # (None, mask) reads the staged rows: bitwise equal to the explicit ids.
    assert torch.equal(out_none_mask, out_hashes)

    # (None, None) skips engram entirely; the output is the residual path.
    saved = layer.engram
    layer.engram = None
    try:
        ref_none_none, _ = layer(hidden, positions, cos_sin_cache, None, None, None, None)
    finally:
        layer.engram = saved
    assert torch.equal(out_none_none, ref_none_none)

    # Non-vacuity: the mask-only call actually injected (differs from the skip).
    assert not torch.equal(out_none_mask, out_none_none)


def _make_int8_engram(layout: EngramLayout, dim: int, hc_mult: int, offload: bool) -> Engram:
    eng = Engram(
        layout,
        0,
        dim,
        hc_mult,
        rms_norm_eps=1e-6,
        tp_size=1,
        tp_rank=0,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        storage=ENGRAM_STORAGE_INT8,
        offload=offload,
    )
    g = torch.Generator().manual_seed(17)
    with torch.no_grad():
        payload = torch.randint(-127, 128, eng.embed_tokens.weight.shape, dtype=torch.int8, generator=g)
        scales = torch.rand(eng.embed_tokens.weight_scale.shape, generator=g).float() * 0.05 + 0.01
        eng.embed_tokens.weight.copy_(payload)
        eng.embed_tokens.weight_scale.copy_(scales)
        eng.wkv.weight.copy_(torch.randn(eng.wkv.weight.shape, generator=g).bfloat16())
        eng.q_weight.copy_(torch.randn(eng.q_weight.shape, generator=g).bfloat16())
        eng.k_weight.copy_(torch.randn(eng.k_weight.shape, generator=g).bfloat16())
    return eng


def test_engram_offload_forward_without_hash_ids_matches_device(_engram_offload_lookup_op) -> None:
    """A graph-replay forward reads the staged rows (hash_ids=None) bit-identically."""
    layout = EngramLayout(
        layer_ids=[1],
        num_embeddings=[290],
        max_ngram_size=3,
        n_heads=2,
        head_dim=32,
        vocab_size=64,
        compressed_vocab_size=16,
        pad_token_id=0,
    )
    dim, hc_mult = 48, 2
    assert layout.n_hash_cols == 4
    dev = _make_int8_engram(layout, dim, hc_mult, offload=False)
    off = _make_int8_engram(layout, dim, hc_mult, offload=True)
    assert off.offload is True
    # Same table + gate weights on both paths.
    with torch.no_grad():
        off.embed_tokens.weight.copy_(dev.embed_tokens.weight)
        off.embed_tokens.weight_scale.copy_(dev.embed_tokens.weight_scale)
        off.wkv.weight.copy_(dev.wkv.weight)
        off.q_weight.copy_(dev.q_weight)
        off.k_weight.copy_(dev.k_weight)

    t = 4
    hash_ids = torch.zeros(t, layout.n_hash_cols, dtype=torch.int64)
    dev.prepare_embeddings(hash_ids)
    off.prepare_embeddings(hash_ids)
    assert dev._staged_rows is not None
    assert off._staged_local is not None
    # tp_size is 1 here, so the head gather is the identity: the staged local
    # block already equals the fully gathered rows.
    assert torch.equal(off.embed_tokens.gather_heads(off._staged_local), dev._staged_rows)

    hidden = torch.randn(t, hc_mult, dim, generator=torch.Generator().manual_seed(23)).bfloat16()
    out_dev = dev(hidden, hash_ids)
    out_off = off(hidden, None)
    assert torch.equal(out_off, out_dev)

    # Before any staging, the staged-only contract fails fast instead of
    # falling back to a device lookup.
    fresh = _make_int8_engram(layout, dim, hc_mult, offload=True)
    with pytest.raises(RuntimeError, match="no staged rows"):
        fresh.embed(None)


def test_stage_engram_rows_outside_graph_is_noop_when_off() -> None:
    model = _tiny_model()
    assert model.engram_offload_active is False
    input_ids = torch.ones(2, dtype=torch.int64)
    positions = torch.arange(2, dtype=torch.int64)
    assert model.stage_engram_rows_outside_graph(None, SimpleNamespace(), input_ids, positions) is False


def test_stage_engram_rows_reports_success_for_the_capture_gate(_engram_offload_lookup_op) -> None:
    """The staging hook records whether engram is usable this step.

    When the SWA cache is unbound (``hashes is None``) the pass stages nothing
    and reports ``False``; the runner's first-capture gate then refuses the
    capture, so the graph never reads a stale staging block.
    """
    layout = _engram_test_layout(layer_id=1)
    token_ids = torch.tensor([ENGRAM_IMAGE_SENTINEL_BASE_ID, 0, 0, 0], dtype=torch.int64)

    # Cache unbound -> the hook reports not staged (the runner gate refuses it).
    unbound = SimpleNamespace(
        engram_offload_active=True,
        engram_hash=object(),
        layers=_fake_v41_layers(_make_int8_engram(layout, 48, 2, offload=True)),
        cfg=SimpleNamespace(tp_rank=0),
    )
    unbound._compute_engram_hashes = lambda *args: (None, None)
    assert dq.DeepseekV41Model.stage_engram_rows_outside_graph(unbound, None, None, token_ids, token_ids) is False

    # Staging succeeds -> the capture mask is the sentinel complement.
    staged = SimpleNamespace(
        engram_offload_active=True,
        engram_hash=object(),
        layers=_fake_v41_layers(_make_int8_engram(layout, 48, 2, offload=True)),
        cfg=SimpleNamespace(tp_rank=0),
    )
    staged._compute_engram_hashes = lambda *args: (torch.zeros(4, 1, layout.n_hash_cols, dtype=torch.int32), None)
    assert dq.DeepseekV41Model.stage_engram_rows_outside_graph(staged, None, None, token_ids, token_ids) is True
    capture_mask = dq.DeepseekV41Model._engram_capture_mask(staged, token_ids)
    assert capture_mask is not None
    assert capture_mask.tolist() == [False, True, True, True]
    assert torch.equal(capture_mask, ~dq.image_sentinel_mask(token_ids))


def test_stage_engram_rows_makes_one_device_sync_for_all_layers(
    _engram_offload_lookup_op, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pre-graph staging pass drains the device ONCE for every engram layer.

    The per-layer entry (``prepare_embeddings`` -> ``_local_block_offload``)
    synchronizes the whole device after queueing each layer's D2H copies, so the
    old N-layer loop paid N blocking drains where N-1 waited on copies the first
    drain had already retired. The batched two-phase pass must queue every
    layer's D2H, drain once, then run each layer's CPU gather. Discriminating:
    the old per-layer loop makes ``sync_calls == 2`` here, so ``== 1`` fails
    before the fix.

    The batching only pays off if the queued D2H copies are themselves
    non-blocking: a blocking ``copy_`` would stall the host on every layer
    regardless of the drain count. So the test also spies the ``non_blocking``
    argument of every copy whose destination is one of the two pinned host
    staging buffers and asserts it is ``True`` -- dropping ``non_blocking=True``
    from ``stage_ids_offload`` flips these to ``False`` and fails here, while the
    sync count alone would not notice.

    The protective drain inside ``_ensure_host_scratch`` is deliberately NOT
    counted: it only fires when the pinned scratch grows, so the layers are
    pre-warmed (scratch + graph block sized) before the counter is installed.
    """
    import xllm.python.models.deepseek_v41_engram as engram_mod

    layout = _engram_test_layout(layer_id=1)
    first = _make_int8_engram(layout, 48, 2, offload=True)
    second = _make_int8_engram(layout, 48, 2, offload=True)
    second.layer_hash_index = 1  # a distinct hash column for the second layer

    t = 4
    generator = torch.Generator().manual_seed(101)
    hashes = torch.randint(
        0,
        layout.num_embeddings[0],
        (t, 2, layout.n_hash_cols),
        generator=generator,
        dtype=torch.int32,
    )

    # Pre-warm the pinned scratch and the graph staging block so the counted
    # pass hits only the batched drain (``_ensure_host_scratch`` syncs only on
    # growth). These warm-up syncs run before the counter is installed.
    for engram in (first, second):
        engram.prepare_embeddings(hashes[:, engram.layer_hash_index], graph_visible=True)

    sync_calls = 0
    real_sync = engram_mod._sync_accelerator

    def _counting_sync(device: torch.device | None) -> None:
        nonlocal sync_calls
        sync_calls += 1
        real_sync(device)

    monkeypatch.setattr(engram_mod, "_sync_accelerator", _counting_sync)

    # Spy the D2H ``non_blocking`` argument: the sync count alone would still
    # pass if the queued copies stayed blocking. Identify the D2H copies by
    # destination storage -- only the two per-layer pinned host staging buffers
    # count; the H2D upload (NPU destination) and the reference layers below
    # (different storages) are filtered out. The buffers exist after the
    # pre-warm above and are not reallocated by the counted pass.
    host_storages = {engram.embed_tokens._ids_host.untyped_storage().data_ptr() for engram in (first, second)} | {
        engram.embed_tokens._owned_host.untyped_storage().data_ptr() for engram in (first, second)
    }
    d2h_non_blocking: list[bool] = []
    real_copy = torch.Tensor.copy_

    def _spy_copy(self: torch.Tensor, src: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        non_blocking = kwargs.get("non_blocking", args[0] if args else False)
        if self.device.type == "cpu" and self.untyped_storage().data_ptr() in host_storages:
            d2h_non_blocking.append(bool(non_blocking))
        return real_copy(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", _spy_copy)

    model = SimpleNamespace(
        engram_offload_active=True,
        engram_hash=object(),
        layers=_fake_v41_layers(first, second),
        cfg=SimpleNamespace(tp_rank=0),
    )
    model._compute_engram_hashes = lambda *args: (hashes, None)

    token_ids = torch.zeros(t, dtype=torch.int64)
    assert dq.DeepseekV41Model.stage_engram_rows_outside_graph(model, None, None, token_ids, token_ids) is True
    assert sync_calls == 1
    # Two layers x (ids + owned): every queued D2H copy must be non-blocking.
    assert d2h_non_blocking == [True, True, True, True]

    # Parity + publication: each layer's published block is bit-identical to the
    # per-layer ``prepare_embeddings`` path and points at the persistent
    # graph-visible block (not the growable eager one).
    for column, engram in enumerate((first, second)):
        reference = _make_int8_engram(layout, 48, 2, offload=True)
        with torch.no_grad():
            reference.embed_tokens.weight.copy_(engram.embed_tokens.weight)
            reference.embed_tokens.weight_scale.copy_(engram.embed_tokens.weight_scale)
        reference.prepare_embeddings(hashes[:, column].to(torch.int64), graph_visible=True)

        assert engram._staged_local is not None
        assert engram._staged_local_graph is True
        assert torch.equal(engram.embed(None), reference.embed(None))
        staging = engram.embed_tokens._graph_staged_device
        assert staging is not None
        assert engram._staged_local.untyped_storage().data_ptr() == staging.untyped_storage().data_ptr()


def test_stage_engram_rows_builds_dsa_metadata_for_the_first_capture(_engram_offload_lookup_op) -> None:
    """The FIRST ACL graph capture must still inject Engram.

    The runner calls this staging hook BEFORE ``_capture``; on that first pass
    ``metadata.dsa_metadata`` has not been built yet, because the capture's
    warmup forward (which runs inside ``_capture``) is what normally builds it.
    The hook must build the DSA metadata itself, or the hashing pass finds no
    SWA group, reports "not staged", and the capture branch bakes an Engram-less
    graph that every replay reuses (ACL replay never re-runs Python). This case
    reproduces the first-capture ordering at the hook boundary.

    Discriminating: removing the DSA build makes ``swa_group_metadata(None)``
    return None, so staging reports False and this case fails.
    """
    layout = _engram_test_layout(layer_id=1)
    token_ids = torch.tensor([ENGRAM_IMAGE_SENTINEL_BASE_ID, 0, 0, 0], dtype=torch.int64)
    positions = torch.arange(4, dtype=torch.int32)

    class _Metadata:
        def __init__(self) -> None:
            # The runner's ``attention_backend.prepare(graph_mode=True)`` set
            # this before handing the metadata over; DSA metadata is still
            # absent on the first capture.
            self.dsa_graph_mode = True
            self.dsa_metadata = None
            self.dsa_positions = None

    class _Dsa:
        seq_lens_q = torch.ones(4, dtype=torch.int32)

    class _SwaGroup:
        cache = torch.zeros(64, dtype=torch.int32)
        block_size = 4
        slot_mapping = torch.zeros(4, dtype=torch.int32)
        block_table = torch.zeros(4, 1, dtype=torch.int32)

    class _Backend:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def reset_forward(self, metadata) -> None:
            self.calls.append("reset_forward")
            # Mirror the real backend reset_forward (csa_attention.py): it also
            # clears dsa_positions/dsa_graph_mode. Without those the metadata
            # restoration mutations (graph-flag restore, positions-after-reset
            # ordering) would go unexercised in these cases; the builder-order
            # case asserts the restored state.
            metadata.dsa_metadata = None
            metadata.dsa_positions = None
            metadata.dsa_graph_mode = False

        def prepare_dsa_metadata_for_forward(self, metadata) -> None:
            self.calls.append("prepare_dsa_metadata_for_forward")
            metadata.dsa_metadata = _Dsa()

        def swa_group_metadata(self, dsa):
            # Real backends return no SWA group while the DSA metadata is
            # absent, which is what makes the un-built path skip engram.
            return _SwaGroup() if dsa is not None else None

    class _Hash:
        def ensure_cache(self, cache, block_size) -> bool:
            return True

        def __call__(self, *args, **kwargs) -> torch.Tensor:
            return torch.zeros(4, 1, layout.n_hash_cols, dtype=torch.int32)

    engram = _make_int8_engram(layout, 48, 2, offload=True)
    backend = _Backend()
    metadata = _Metadata()
    model = SimpleNamespace(
        engram_offload_active=True,
        engram_hash=_Hash(),
        layers=_fake_v41_layers(engram),
        cfg=SimpleNamespace(tp_rank=0),
    )
    # Delegate through the class (call-time lookup) exactly like the real bound
    # methods, so the whole first-capture hook is the production code path and a
    # class-level mutation of the DSA builder is observable.
    model._build_dsa_metadata_for_forward = lambda backend, metadata, positions: (
        dq.DeepseekV41Model._build_dsa_metadata_for_forward(model, backend, metadata, positions)
    )
    model._compute_engram_hashes = lambda backend, metadata, input_ids, positions: (
        dq.DeepseekV41Model._compute_engram_hashes(model, backend, metadata, input_ids, positions)
    )

    assert metadata.dsa_metadata is None
    staged = dq.DeepseekV41Model.stage_engram_rows_outside_graph(model, backend, metadata, token_ids, positions)
    # The hook built the metadata (via the same path ``forward`` uses) before
    # hashing, then staged the rows into the graph-visible block.
    assert backend.calls == ["reset_forward", "prepare_dsa_metadata_for_forward"]
    assert metadata.dsa_metadata is not None
    assert staged is True
    assert engram._staged_local is not None

    # The capture branch therefore enters Engram (mask is the sentinel
    # complement); staging succeeded, so there is no skip path to fall into.
    capture_mask = dq.DeepseekV41Model._engram_capture_mask(model, token_ids)
    assert capture_mask is not None
    assert capture_mask.tolist() == [False, True, True, True]


def test_build_dsa_metadata_for_forward_matches_the_forward_path() -> None:
    """The extracted builder reproduces the forward branch verbatim.

    ``forward`` now delegates its first-build branch to
    ``_build_dsa_metadata_for_forward`` and the offload staging hook calls the
    same method, so every consumer of a freshly built DSA metadata sees the
    identical reset/build/flag sequence.
    """

    class _Metadata:
        def __init__(self) -> None:
            self.dsa_graph_mode = True
            self.dsa_metadata = None
            self.dsa_positions = None

    class _Backend:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def reset_forward(self, metadata) -> None:
            self.calls.append("reset_forward")
            # Mirror the real backend reset_forward (csa_attention.py): it also
            # clears dsa_positions/dsa_graph_mode, so the graph-flag and positions
            # restoration the builder performs is actually exercised here.
            metadata.dsa_metadata = None
            metadata.dsa_positions = None
            metadata.dsa_graph_mode = False

        def prepare_dsa_metadata_for_forward(self, metadata) -> None:
            self.calls.append("prepare_dsa_metadata_for_forward")
            metadata.dsa_metadata = object()

    backend = _Backend()
    metadata = _Metadata()
    model = SimpleNamespace()
    dq.DeepseekV41Model._build_dsa_metadata_for_forward(model, backend, metadata, torch.arange(4, dtype=torch.int32))
    assert backend.calls == ["reset_forward", "prepare_dsa_metadata_for_forward"]
    assert metadata.dsa_metadata is not None
    # Positions are normalized to int64, and the graph flag survives the build.
    assert metadata.dsa_positions.dtype == torch.int64
    assert metadata.dsa_graph_mode is True

    # A missing builder stays a loud error, never a silent skip. Since the
    # builder is called directly (EAFP), a backend without it raises the
    # AttributeError naming the missing method rather than a hand-rolled
    # RuntimeError.


@pytest.mark.parametrize("repeated_block", [False, True])
def test_engram_gate_quarot_unrotation(repeated_block: bool) -> None:
    layout = EngramLayout(
        layer_ids=[1],
        num_embeddings=[290],
        max_ngram_size=3,
        n_heads=2,
        head_dim=32,
        vocab_size=64,
        compressed_vocab_size=16,
        pad_token_id=0,
    )
    dim, hc_mult, tokens = 64, 2, 2
    block_dim = 32 if repeated_block else dim
    # An exact permutation rotation avoids lossy BF16 inverse comparisons.
    rotation = torch.eye(block_dim).roll(1, dims=1)
    full_rotation = torch.block_diag(rotation, rotation) if repeated_block else rotation

    def make(unrotate: torch.Tensor | None) -> Engram:
        eng = Engram(
            layout,
            0,
            dim,
            hc_mult,
            rms_norm_eps=1e-6,
            tp_size=1,
            tp_rank=0,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            storage=ENGRAM_STORAGE_INT8,
            gate_unrotate=unrotate,
        )
        with torch.no_grad():
            eng.embed_tokens.weight.zero_()
            eng.embed_tokens.weight[:, 0] = 1
            eng.embed_tokens.weight_scale.fill_(1.0)
            eng.wkv.weight.zero_()
            eng.wkv.weight[0, 0] = 1.0
            eng.wkv.weight[dim, 0] = 1.0
            eng.wkv.weight[hc_mult * dim :, 0] = 2.0
            eng.q_weight.zero_()
            eng.q_weight[:, 0] = 0.125
            eng.k_weight.zero_()
            eng.k_weight[:, 0] = 1.0
        return eng

    hidden = torch.zeros(tokens, hc_mult, dim, dtype=torch.bfloat16)
    hidden[:, :, 0] = 1.0
    rotated_hidden = (hidden.float() @ full_rotation).bfloat16()
    ids = torch.zeros(tokens, layout.n_hash_cols, dtype=torch.int64)
    # With one unit key/hidden coordinate the normalized gate dot is scalar.
    dot = 1.0 / (1.0 + dim * 1e-6)
    contribution = 2.0 / (1.0 + math.exp(-math.sqrt(dot)))
    plain = make(None)
    plain.prepare_embeddings(ids)
    expected_plain = (hidden.float() + contribution).bfloat16()
    assert torch.equal(plain(hidden, None), expected_plain)
    rotated = make(rotation.T.contiguous())
    rotated.prepare_embeddings(ids)
    expected_rotated = (rotated_hidden.float() + contribution).bfloat16()
    assert torch.equal(rotated(rotated_hidden, None), expected_rotated)
    assert not torch.equal(plain(rotated_hidden, None), expected_rotated)


def test_load_quarot_gate_unrotate(tmp_path, monkeypatch) -> None:
    """Q.T loads from optional/quarot.safetensors only for rotated checkpoints."""
    import json as _json
    import sys

    import safetensors.torch as _st
    from safetensors import SafetensorError

    model_path = tmp_path / "eco"
    (model_path / "optional").mkdir(parents=True)
    g = torch.Generator().manual_seed(7)
    q = torch.linalg.qr(torch.randn(64, 64, generator=g))[0]

    def write_config(rotated: bool) -> None:
        (model_path / "config.json").write_text(
            _json.dumps({"engram_rotation_config": {"value_projection_rotated": rotated}})
        )

    # Unrotated config -> None (no optional file needed).
    write_config(False)
    assert load_quarot_gate_unrotate(str(model_path), torch.device("cpu")) is None

    # Rotated config without the quarot file stays None only for missing
    # config; with the file present the transpose must load exactly.
    write_config(True)
    _st.save_file({"global_rotation": q.contiguous()}, str(model_path / "optional" / "quarot.safetensors"))
    loaded = load_quarot_gate_unrotate(str(model_path), torch.device("cpu"))
    assert loaded is not None
    assert loaded.dtype == torch.float32
    assert torch.equal(loaded, q.t().contiguous().to(torch.float32))

    # A bf16-saved rotation matrix loads with the header-derived dtype and is
    # still returned as fp32.
    q_bf = q.to(torch.bfloat16)
    _st.save_file({"global_rotation": q_bf.contiguous()}, str(model_path / "optional" / "quarot.safetensors"))
    loaded_bf = load_quarot_gate_unrotate(str(model_path), torch.device("cpu"))
    assert loaded_bf is not None
    assert loaded_bf.dtype == torch.float32
    assert torch.equal(loaded_bf, q_bf.t().contiguous().to(torch.float32))

    # Manual header-parse branch (safetensors import unavailable): both fp32
    # and bf16 payloads decode exactly.
    for q_saved in (q.contiguous(), q_bf.contiguous()):
        _st.save_file({"global_rotation": q_saved}, str(model_path / "optional" / "quarot.safetensors"))
        monkeypatch.setitem(sys.modules, "safetensors.torch", None)
        loaded_manual = load_quarot_gate_unrotate(str(model_path), torch.device("cpu"))
        monkeypatch.undo()
        assert loaded_manual is not None
        assert loaded_manual.dtype == torch.float32
        assert torch.equal(loaded_manual, q_saved.t().contiguous().to(torch.float32))

    # Corrupt quarot payload with safetensors available must raise instead of
    # silently falling back to the manual parser.
    (model_path / "optional" / "quarot.safetensors").write_bytes(b"garbage-bytes")
    with pytest.raises(SafetensorError):
        load_quarot_gate_unrotate(str(model_path), torch.device("cpu"))


@pytest.mark.parametrize("layout", ["repeated", "off_diagonal", "different_block"])
def test_load_quarot_gate_unrotate_compacts_only_exact_repeated_blocks(tmp_path, layout: str) -> None:
    """Compression must preserve every checkpoint entry, including off-block ones."""
    import json

    import safetensors.torch as st

    (tmp_path / "optional").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"engram_rotation_config": {"value_projection_rotated": True}}))
    block = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(17)))[0]
    rotation = torch.block_diag(block, block)
    if layout == "off_diagonal":
        rotation[0, 32] = 1e-7
    elif layout == "different_block":
        rotation[32, 32] += 1e-4
    st.save_file({"global_rotation": rotation}, str(tmp_path / "optional/quarot.safetensors"))

    loaded = load_quarot_gate_unrotate(str(tmp_path), torch.device("cpu"))

    expected = block.T.contiguous() if layout == "repeated" else rotation.T.contiguous()
    assert torch.equal(loaded, expected)


def test_engram_gate_math_and_mask_passthrough() -> None:
    lm = _make_forward_lm(torch.float32, seed=43)
    cfg = lm.cfg
    eng = lm.model.layers[1].engram
    assert eng is not None
    with torch.no_grad():
        eng.q_weight.normal_(0.0, 0.05)
        eng.k_weight.normal_(0.0, 0.05)
        eng.wkv.weight.normal_(0.0, 0.05)
    # A deterministic table row: ue8m0 scale 2^0 dequantizes e4m3 payloads.
    rows, dim = eng.embed_tokens.weight.shape
    eng.embed_tokens.weight.zero_()
    payload = torch.tensor([0x38, 0xC0], dtype=torch.uint8)  # 1.0 and -1.0
    eng.embed_tokens.weight[:, 0] = payload[0]
    eng.embed_tokens.weight[:, 1] = payload[1]
    eng.embed_tokens.weight_scale.fill_(127)  # 2^0

    t, hc, hidden = 2, cfg.hc_mult, cfg.hidden_size
    hash_ids = torch.zeros(t, eng.embed_tokens.n_hash_cols, dtype=torch.int64)
    hidden_states = torch.randn(t, hc, hidden)

    def reference() -> torch.Tensor:
        rows_gathered = eng.embed_tokens.lookup(hash_ids).to(eng.wkv.weight.dtype)
        kv = eng.wkv(rows_gathered.flatten(-2))
        keys = kv[:, : hc * hidden].view(t, hc, hidden).float()
        value = kv[:, hc * hidden :].float()
        h = hidden_states.float()
        q = eng.q_weight.float()
        k = eng.k_weight.float()
        eps = cfg.rms_norm_eps
        h_rms = torch.rsqrt(h.square().mean(-1) + eps)
        k_rms = torch.rsqrt(keys.square().mean(-1) + eps)
        dot = (h * q * k * keys).sum(-1) * h_rms * k_rms * hidden**-0.5
        gate_input = dot.abs().clamp_min(1e-6).sqrt()
        gate_input = torch.where(dot < 0.0, -gate_input, gate_input)
        gate = torch.sigmoid(gate_input)
        return h + gate.unsqueeze(-1) * value.unsqueeze(1)

    out = eng(hidden_states, hash_ids)
    assert torch.allclose(out, reference(), atol=1e-4)

    # token_mask False shuts the gate: those rows pass through untouched.
    mask = torch.tensor([True, False])
    out_masked = eng(hidden_states, hash_ids, mask)
    assert torch.allclose(out_masked[0], out[0], atol=1e-6)
    assert torch.allclose(out_masked[1], hidden_states[1], atol=1e-6)

    # Image sentinels break n-grams and close the gate in the model mask.


@npu_only
def test_engram_forward_updates_hash_cache_and_staged_rows() -> None:
    """The model wires hashing, staging and the gated injection end to end."""
    device = _active_device()
    assert device.type == "npu"
    lm = _make_forward_lm(torch.float32, seed=45, device=device)
    assert lm.model.norm.weight.device.type == "npu"
    cfg = lm.cfg
    n_seqs, prompt_len = 1, 6
    harness = _V41ForwardHarness(lm, _DEEPSEEK_V41_FORWARD_CONFIG, n_seqs, torch.float32, device=device)
    assert harness.layer_caches[0].swa.device.type == "npu"
    input_ids = torch.randint(0, cfg.vocab_size, (n_seqs, prompt_len)).to(device)
    with torch.inference_mode():
        hidden = harness.step(
            input_ids.reshape(-1),
            torch.arange(prompt_len, device=device),
            [prompt_len],
            [prompt_len],
            is_prefill=True,
        )
    assert torch.isfinite(hidden).all()
    # The engram hash state is wired through the model and its slot cache
    # was sized from the bound SWA cache.
    assert lm.model.engram_hash is not None
    assert lm.model.engram_hash._cache is not None
    assert lm.model.engram_hash._cache.numel() == harness.layer_caches[0].swa.numel() // cfg.head_dim
    # The slot cache holds the chunk's compressed ids (dead tokens excluded).
    state = lm.model.engram_hash
    comp = state.token_map[input_ids.reshape(-1).to(torch.int64)]
    flat_cache = state._cache
    for pos, value in enumerate(comp.tolist()):
        slot = int(harness.swa_bt[0, pos // cfg.window_size]) * cfg.window_size + pos % cfg.window_size
        assert int(flat_cache[slot]) == value
    # Every engram layer staged its rows before the decoder loop, and the
    # staged rows are the dequantized table lookups of the hash ids.
    eng = lm.model.layers[1].engram
    assert eng is not None and eng._staged_rows is not None
    n_hash_cols = cfg.engram_n_heads * (cfg.engram_max_ngram_size - 1)
    assert eng._staged_rows.shape == (prompt_len, n_hash_cols, cfg.engram_head_dim)
    assert torch.isfinite(eng._staged_rows.float()).all()
    # Hash ids stay inside the layer's prime bucket ranges.
    hashes = state(
        input_ids.reshape(-1),
        torch.arange(prompt_len, device=device),
        torch.tensor([0, prompt_len], device=device),
        torch.zeros(prompt_len, dtype=torch.bool, device=device),
        None,
        None,
        None,
        0,
    )
    assert (hashes >= 0).all() and (hashes < cfg.engram_num_embeddings[0]).all()


# ---------------------------------------------------------------------------
# Fused V4.1 compressor: SWA ring-block gate + decode scope (perf)
# ---------------------------------------------------------------------------


def test_v41_compressor_swa_gate_uses_config_ring_blocks() -> None:
    """The gate keys on the config ring count, not the physical table width."""
    table = torch.tensor([[7], [9]], dtype=torch.int32)
    wide = torch.tensor([[7, 0, 0, 0], [9, 0, 0, 0]], dtype=torch.int32)
    # Production ring (one block per sequence) admits the fused op even when
    # the ACL-graph read table is padded to the graph capacity.
    block_table, reason = _v41_compressor_swa_gate(SimpleNamespace(block_tables=[[table]]), 0, 0, 1)
    assert block_table is table and reason is None
    block_table, reason = _v41_compressor_swa_gate(SimpleNamespace(block_tables=[[wide]]), 0, 0, 1)
    assert block_table is wide and reason is None
    # A genuine multi-block ring keeps the torch path and names the count.
    _, reason = _v41_compressor_swa_gate(SimpleNamespace(block_tables=[[table]]), 0, 0, 2)
    assert reason == "swa ring blocks per sequence 2 != 1"
    # A missing count is 0 (conservative fallback).
    # An absent table and an empty placeholder are the "table missing" arm.
    _, reason = _v41_compressor_swa_gate(SimpleNamespace(block_tables=[[table]]), -1, 0, 1)
    assert reason == "no swa block table"
    _, reason = _v41_compressor_swa_gate(SimpleNamespace(block_tables=[[torch.empty(0)]]), 0, 0, 1)
    assert reason == "no swa block table"


def test_v41_compressor_swa_ring_blocks_derivation() -> None:
    """_swa_ring_blocks = (window - 1) // swa_block + 1 (block_utils.cpp)."""
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_FORWARD_CONFIG)
    backend = _make_csa2_backend(cfg)
    assert backend._swa_ring_blocks == 1
    backend.bind_kv_caches([SimpleNamespace(swa=torch.zeros(2, 128, 8))])
    assert backend._swa_ring_blocks == 1

    def with_window(window: int) -> Csa2AttentionBackend:
        return _make_csa2_backend(SimpleNamespace(**{**vars(cfg), "window_size": window}))

    wide_window = with_window(256)
    assert wide_window.window_size == 256
    assert wide_window.group_infos[0].physical_dim == wide_window.page_size == 128
    assert wide_window._swa_ring_blocks == 2
    wide_window.bind_kv_caches([SimpleNamespace(swa=torch.zeros(2, 128, 8))])
    assert wide_window._swa_ring_blocks == 2
    wider_window = with_window(384)
    wider_window.bind_kv_caches([SimpleNamespace(swa=torch.zeros(2, 128, 8))])
    assert wider_window._swa_ring_blocks == 3
    # A block smaller than the window also widens the ring.
    small_block = with_window(128)
    small_block.bind_kv_caches([SimpleNamespace(swa=torch.zeros(2, 64, 8))])
    assert small_block._swa_ring_blocks == 2


def test_v41_compressor_gate_is_decode_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any q_len > 1 row falls back to torch before the ring-block gate."""
    lm = _make_forward_lm(torch.float32, seed=17)
    cfg = lm.cfg
    model = lm.model
    backend = _make_csa2_backend(cfg)
    layer_caches = _allocate_v41_layer_caches(cfg, n_seqs=1, dtype=torch.float32)
    backend.bind_kv_caches(layer_caches)
    layer = model.layers[2].self_attn
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    dsa = backend._builder.build(
        multi_block_tables=[
            torch.tensor([[0, 1]], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
        ],
        kv_seq_lens=[3],
        q_seq_lens=[3],
        positions=torch.arange(3, dtype=torch.int64),
        dsa_cos_sin=None,
        is_prefill=False,
        is_chunked_prefill=True,
    )
    reasons: list[str] = []
    op_calls: list[int] = []
    monkeypatch.setattr(csa2_attention, "_v41_compressor_triton_reason", lambda *a, **k: None)
    monkeypatch.setattr(csa2_attention, "_v41_compressor_pool_triton", lambda *a, **k: op_calls.append(1))
    monkeypatch.setattr(csa2_attention, "_log_v41_compressor_fallback", reasons.append)
    ctx = Csa2LayerContext(
        x=torch.randn(3, cfg.hidden_size),
        qr=torch.randn(3, cfg.q_lora_rank),
        positions=torch.arange(3),
        cos_sin_cache=model.compress_rotary.cos_sin_cache,
    )
    backend._run_compressor(layer, ctx, dsa, layer_caches[2], mapping, [3], [3], CSA2SharedRuntime())
    assert reasons == ["non-decode row"]
    assert op_calls == []


@pytest.mark.parametrize("position", [8, 15, 16, 23])
def test_v41_compressor_uses_current_position_state_block(monkeypatch: pytest.MonkeyPatch, position: int) -> None:
    """A released first SWA block must not disable later compressor commits."""
    lm = _make_forward_lm(torch.float32, seed=17)
    cfg = lm.cfg
    backend = _make_csa2_backend(cfg)
    caches = _allocate_v41_layer_caches(cfg, n_seqs=2, dtype=torch.float32)
    backend.bind_kv_caches(caches)
    layer = lm.model.layers[2].self_attn
    mapping = backend._resolve_cache_mapping(2, layer.mode.compress_ratio)
    dsa = backend._builder.build(
        multi_block_tables=[
            torch.tensor([[-1, 1, 2]], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
        ],
        kv_seq_lens=[position + 1],
        q_seq_lens=[1],
        positions=torch.tensor([position]),
        dsa_cos_sin=None,
        is_prefill=False,
        is_chunked_prefill=True,
    )
    blocks: list[int] = []

    def pool(*args: object, block_id: torch.Tensor, **kwargs: object) -> None:
        blocks.append(int(block_id))

    monkeypatch.setattr(csa2_attention, "_v41_compressor_triton_reason", lambda *args: None)
    monkeypatch.setattr(csa2_attention, "_v41_compressor_pool_triton", pool)
    ctx = Csa2LayerContext(
        x=torch.randn(1, cfg.hidden_size),
        qr=torch.randn(1, cfg.q_lora_rank),
        positions=torch.tensor([position]),
        cos_sin_cache=lm.model.compress_rotary.cos_sin_cache,
    )
    backend._run_compressor(layer, ctx, dsa, caches[2], mapping, [1], [position + 1], CSA2SharedRuntime())
    assert blocks == [position // cfg.window_size]


def test_v41_compressor_swa_table_column0_matches_across_widths() -> None:
    """Column 0 is the sequence's ring block in eager and graph-width tables."""
    caches_info, group_infos = build_cache_specs_v41(
        compress_ratios=[0, 2],
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        swa_block_size=128,
        n_layers=2,
    )
    builder = DsaMetadataBuilder(caches_info, group_infos)
    ring = torch.tensor([[7], [9]], dtype=torch.int32)  # width-1 eager source
    cap = 16
    wide = torch.zeros((2, cap), dtype=torch.int32)  # graph-capacity table
    wide[:, 0] = ring[:, 0]

    def build(swa_bt: torch.Tensor, enable_graph: bool, capacity: int) -> DsaMetadata:
        return builder.build(
            multi_block_tables=[swa_bt, torch.zeros((2, 1), dtype=torch.int32)],
            kv_seq_lens=[5, 5],
            q_seq_lens=[1, 1],
            positions=torch.full((2,), 4, dtype=torch.int64) if enable_graph else torch.empty(0, dtype=torch.int64),
            dsa_cos_sin=None,
            is_prefill=False,
            is_chunked_prefill=True,
            enable_graph=enable_graph,
            graph_block_table_capacity_cols=capacity,
        )

    eager = build(ring, False, 0)
    graph = build(wide, True, cap)
    # Layer 1's SWA read table is cache entry 2 (key, index, swa, kv_state, ...).
    assert eager.block_tables[1][2][:, 0].tolist() == [7, 9]
    assert graph.block_tables[1][2][:, 0].tolist() == [7, 9]


def test_v41_decoder_waits_for_host_load_before_any_layer_compute() -> None:
    model = _tiny_model()
    layer = model.layers[3]
    cfg = model.cfg
    waited: list[int] = []

    def synchronize(layer_id: int) -> None:
        waited.append(layer_id)
        raise RuntimeError("host restore failed")

    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        layer_load_context=SimpleNamespace(synchronize_layer=synchronize),
    )
    with forward_context(context), pytest.raises(RuntimeError, match="host restore failed"):
        layer(
            torch.ones(1, cfg.hc_mult, cfg.hidden_size),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, cfg.qk_rope_head_dim),
        )
    assert waited == [3]


# ---------------------------------------------------------------------------
# 1017 mixed attention precision and exponent-only Engram scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dense_projections", [("wq_a", "wkv"), ("wq_a",), ("wkv",), ("wq_b",)])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("enable_dsa_cp", [False, True])
def test_1017_ascend_load_preserves_float_attention(
    tmp_path, monkeypatch, dense_projections, tp_size, enable_dsa_cp
) -> None:
    import json

    labels = {f"layers.0.attn.{name}.weight": "FLOAT" for name in dense_projections}
    (tmp_path / "quant_model_description.json").write_text(json.dumps(labels))
    monkeypatch.setattr(kernels, "prepare_quant_weight", lambda weight: weight, raising=False)
    lm = DeepseekV41ForCausalLM(
        {
            **_DEEPSEEK_V41_ASCEND_CONFIG,
            "device": "cpu",
            "dtype": "bfloat16",
            "model_path": str(tmp_path),
            "tp_size": tp_size,
            "enable_dsa_cp": enable_dsa_cp,
        }
    )
    tensors = _ascend_tensors(omit_attn_offsets=True)
    names = {"wq_a": "q_a_proj", "wq_b": "q_b_proj", "wkv": "kv_proj"}
    for name in dense_projections:
        prefix = f"layers.0.attn.{name}"
        tensors[prefix + ".weight"] = torch.randn(tensors[prefix + ".weight"].shape, dtype=torch.bfloat16)
        del tensors[prefix + ".weight_scale"]
    lm.load_weights([_FakeStateDict(tensors)], 0, tp_size)
    attn = lm.model.layers[0].self_attn
    for name, parameter in names.items():
        projection = getattr(attn, parameter)
        assert isinstance(projection, nn.Linear) == (name in dense_projections)
        assert projection.weight.dtype == (torch.bfloat16 if name in dense_projections else torch.int8)
        expected = tensors[f"layers.0.attn.{name}.weight"]
        if name == "wq_b" and not attn.enable_dsa_cp:
            expected = expected[: expected.shape[0] // tp_size]
        assert torch.equal(projection.weight, expected)


@pytest.mark.parametrize("declare_float", [True, False])
def test_1017_ascend_rejects_attention_precision_mismatch(tmp_path, monkeypatch, declare_float) -> None:
    import json

    labels = {"layers.0.attn.wq_a.weight": "FLOAT"} if declare_float else {}
    (tmp_path / "quant_model_description.json").write_text(json.dumps(labels))
    monkeypatch.setattr(kernels, "prepare_quant_weight", lambda weight: weight, raising=False)
    lm = DeepseekV41ForCausalLM(
        {**_DEEPSEEK_V41_ASCEND_CONFIG, "device": "cpu", "dtype": "float32", "model_path": str(tmp_path)}
    )
    tensors = _ascend_tensors()
    if not declare_float:
        tensors["layers.0.attn.wq_a.weight"] = tensors["layers.0.attn.wq_a.weight"].float()
    match = "unquantized attention" if declare_float else "expects int8 weights"
    with pytest.raises(ValueError, match=match):
        lm.load_weights([_FakeStateDict(tensors)], 0, 1)


def test_1017_attention_keeps_bf16_inputs_out_of_merged_int8_quant(monkeypatch) -> None:
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_ASCEND_CONFIG)
    cfg.unquantized_attn_projections = frozenset({(0, "wq_a"), (0, "wq_b"), (0, "wkv")})
    attn = dq.DeepseekV41Attention(
        cfg, 0, torch.float32, torch.device("cpu"), CSA2LayerPlan.build(1, [0], [], []).mode(0), V41_QUANT_ASCEND
    )
    monkeypatch.setattr(dq, "_merged_attn_quant_supported", lambda _: True)
    monkeypatch.setattr(
        kernels, "dynamic_quant", lambda _: pytest.fail("BF16 projections must not quantize hidden"), raising=False
    )
    captured = []

    def execute(query, kv, layer):
        captured.append((query.clone(), kv.clone()))
        return query

    monkeypatch.setattr(
        dq,
        "get_forward_context",
        lambda: SimpleNamespace(attention_backend=SimpleNamespace(execute_csa2_layer=execute)),
    )
    hidden = torch.randn(3, cfg.hidden_size)
    positions = torch.zeros(3, dtype=torch.int64)
    cache = torch.cat([torch.ones(1, cfg.qk_rope_head_dim // 2), torch.zeros(1, cfg.qk_rope_head_dim // 2)], dim=-1)
    output = attn(hidden, positions, cache)
    assert output.shape == hidden.shape
    query, kv = captured[0]
    expected_query = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hidden))).view_as(query)
    torch.testing.assert_close(query, expected_query)
    torch.testing.assert_close(kv, attn.kv_a_layernorm(attn.kv_proj(hidden)))


@pytest.mark.parametrize(
    "scale_dtype",
    [
        torch.uint8,
        pytest.param(
            getattr(torch, "float8_e8m0fnu", None),
            marks=pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="UE8M0 dtype unavailable"),
        ),
        torch.float32,
    ],
)
@pytest.mark.parametrize("offload", [False, True])
def test_1017_engram_load_decodes_only_own_tp_rows_in_chunks(monkeypatch, scale_dtype, offload) -> None:
    from xllm.python.models.weight_utils import W8A8WeightLoader

    heads = [6, 8]
    embed = EngramEmbedding(
        sum(heads), 64, heads, 2, 1, storage=ENGRAM_STORAGE_INT8, device=torch.device("cpu"), offload=offload
    )
    table = torch.randint(-127, 127, (sum(heads), 64), dtype=torch.int8)
    encoded = torch.full((sum(heads), 2), 121, dtype=torch.uint8)
    encoded[:6] = 255  # Another rank's NaNs must never be decoded locally.
    scale = encoded.view(scale_dtype) if scale_dtype != torch.float32 else torch.full((sum(heads), 2), 0.015625)
    loader = W8A8WeightLoader(
        nn.Module(),
        [_FakeStateDict({"layers.1.engram.embed.weight": table, "layers.1.engram.embed.scale": scale})],
        2,
        1,
    )
    lm = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(lm)
    monkeypatch.setattr(dq, "_ENGRAM_TABLE_LOAD_CHUNK_ROWS", 3)
    decode = dq.ue8m0_to_scale
    decoded_chunks = []

    def decode_chunk(raw):
        decoded_chunks.append(raw.shape[0])
        return decode(raw)

    monkeypatch.setattr(dq, "ue8m0_to_scale", decode_chunk)
    copy_tensor = torch.Tensor.copy_
    payload_chunks = []

    def copy_chunk(destination, source, *args, **kwargs):
        if destination.dtype == torch.int8:
            payload_chunks.append(destination.shape[0])
        return copy_tensor(destination, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_chunk)
    lm._load_engram_ascend_private(loader, "layers.1.", 1, embed)
    assert payload_chunks == [3, 3, 2]
    assert torch.equal(embed.weight, table[6:])
    torch.testing.assert_close(embed.weight_scale, torch.full((8, 2), 0.015625))
    assert decoded_chunks == ([] if scale_dtype == torch.float32 else [3, 3, 2])


def test_1017_engram_rejects_local_nan_scale_and_bad_group_shapes() -> None:
    table = torch.zeros(4, 64, dtype=torch.int8)
    with pytest.raises(ValueError, match="group-32 shapes"):
        DeepseekV41ForCausalLM._validate_engram_table_dtypes(1, table, torch.zeros(4, 1, dtype=torch.uint8))
    with pytest.raises(NotImplementedError, match="UE8M0"):
        DeepseekV41ForCausalLM._validate_engram_table_dtypes(1, table, torch.zeros(4, 2, dtype=torch.float16))
    embed = EngramEmbedding(4, 64, [4], 1, 0, storage=ENGRAM_STORAGE_INT8, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="NaN"):
        DeepseekV41ForCausalLM._copy_engram_rows(embed, table, torch.full((4, 2), 255, dtype=torch.uint8), 0, 4)


def test_1017_attention_metadata_handles_prefixed_indexer_and_invalid_schema(tmp_path) -> None:
    import json

    config = {"model_path": str(tmp_path)}
    path = tmp_path / "quant_model_description.json"
    path.write_text(
        json.dumps({"model.layers.0.attn.indexer.wq_b.weight": " BF16 ", "mtp.0.attn.wq_a.weight": "FLOAT"})
    )
    target = dq._v41_unquantized_attn_projections(config, V41_QUANT_ASCEND, 1)
    draft = dq._v41_unquantized_attn_projections(config, V41_QUANT_ASCEND, 1, "mtp")
    assert target == frozenset({(0, "indexer.wq_b")})
    assert draft == frozenset({(0, "wq_a")})
    assert not dq._v41_unquantized_attn_projections(config, V41_QUANT_NONE, 1)
    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_ASCEND_CONFIG)
    cfg.unquantized_attn_projections = target
    mode = CSA2LayerMode(0, CSA2_MODE_FULL, 2, 0)
    attn = dq.DeepseekV41Attention(cfg, 0, torch.bfloat16, torch.device("cpu"), mode, V41_QUANT_ASCEND)
    assert isinstance(attn.indexer.wq_b, nn.Linear)
    assert attn.indexer.wq_b.weight.dtype == torch.bfloat16
    attn.indexer.process_weights_after_loading()
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        dq._v41_unquantized_attn_projections(config, V41_QUANT_ASCEND, 1)


@pytest.mark.parametrize("invalid_scale", [False, True])
def test_1017_engram_shared_load_propagates_decode_result(monkeypatch, invalid_scale) -> None:
    from xllm.python.models.weight_utils import W8A8WeightLoader

    embed = EngramEmbedding(4, 64, [4], 1, 0, storage=ENGRAM_STORAGE_INT8, device=torch.device("cpu"))
    states = []
    embed._shared_storage = SimpleNamespace(
        mark_loaded=lambda: states.append("loaded"), mark_failed=lambda: states.append("failed")
    )
    embed._dp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    table = torch.ones(4, 64, dtype=torch.int8)
    scale = torch.full((4, 2), 255 if invalid_scale else 122, dtype=torch.uint8)
    loader = W8A8WeightLoader(
        nn.Module(),
        [_FakeStateDict({"layers.1.engram.embed.weight": table, "layers.1.engram.embed.scale": scale})],
        1,
        0,
    )
    lm = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(lm)
    monkeypatch.setattr(dq, "engram_all_gather_object", lambda outputs, value: outputs.__setitem__(0, value))
    monkeypatch.setattr(dq, "engram_barrier", lambda **_: states.append("barrier"))
    if invalid_scale:
        with pytest.raises(RuntimeError, match="NaN"):
            lm._load_engram_ascend_shared(loader, "layers.1.", 1, embed)
        assert states == ["barrier", "failed"]
    else:
        lm._load_engram_ascend_shared(loader, "layers.1.", 1, embed)
        torch.testing.assert_close(embed.weight_scale, torch.full((4, 2), 0.03125))
        assert states == ["barrier", "loaded"]


@pytest.mark.parametrize("metadata", ["none", "missing", "empty", "float"])
@pytest.mark.parametrize("explicit_precision", [False, True])
def test_1017_model_derives_precision_without_mutating_caller_config(
    tmp_path: Path, metadata: str, explicit_precision: bool
) -> None:
    import json
    from dataclasses import replace

    cfg = DeepseekV41Config.from_dict(_DEEPSEEK_V41_ASCEND_CONFIG)
    explicit = frozenset({(0, "wq_a")}) if explicit_precision else frozenset()
    cfg.unquantized_attn_projections = explicit
    before = replace(cfg)
    config = None if metadata == "none" else {"model_path": str(tmp_path)}
    if metadata in ("empty", "float"):
        description = {"model.layers.0.attn.wkv.weight": " BF16 "} if metadata == "float" else {}
        (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    model = DeepseekV41Model(cfg, torch.bfloat16, torch.device("cpu"), V41_QUANT_ASCEND, config)
    expected = explicit | (frozenset({(0, "wkv")}) if metadata == "float" else frozenset())
    assert cfg == before
    assert model.cfg is not cfg
    assert model.cfg.unquantized_attn_projections == expected
    attn = model.layers[0].self_attn
    assert isinstance(attn.q_a_proj, nn.Linear) == explicit_precision
    assert isinstance(attn.kv_proj, nn.Linear) == (metadata == "float")
    assert attn.q_a_proj.weight.dtype == (torch.bfloat16 if explicit_precision else torch.int8)
    assert attn.kv_proj.weight.dtype == (torch.bfloat16 if metadata == "float" else torch.int8)
