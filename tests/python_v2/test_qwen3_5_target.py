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

import importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from xllm.python_v2.model_executor.execution_pipeline import (
    PipelineBuildContext,
    SingleModelExecutionPipeline,
    create_single_model_pipeline,
)
from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.forward_context import AclGraphCaptureContext, ForwardContext, set_forward_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.npu.execution_metadatas.gdn_metadata import (
    GdnDecodeMetadata,
    GdnMetadata,
    GdnMetadataBuilder,
    GdnPrefillMetadata,
    GdnSpecVerifyMetadata,
    GdnStateCache,
)
from xllm.python_v2.platforms.npu.execution_metadatas.paged_attention_metadata import (
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.npu.models import qwen3_5 as qwen3_5_model
from xllm.python_v2.platforms.npu.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
from xllm.python_v2.platforms.npu.ops import cache as cache_ops
from xllm.python_v2.platforms.npu.ops import normalization as normalization_ops
from xllm.python_v2.platforms.npu.ops.attention import gdn as qwen3_5_gdn_ops
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.pipelines.dflash_pipeline import create_dflash_pipeline
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory
from xllm.python_v2.registry import build_metadata_builders, get_pipeline_registration
from xllm.python_v2.runtime import initialize_runtime

qwen3_5_attention = importlib.import_module("xllm.python_v2.platforms.npu.ops.attention.fia")

if TYPE_CHECKING:
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
        GdnMetadataBuilder as MusaGdnMetadataBuilder,
    )
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
        GdnSpecVerifyMetadata as MusaGdnSpecVerifyMetadata,
    )


def _config(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "partial_rotary_factor": 0.5,
        "rope_parameters": {"mrope_section": [1, 1, 0], "mrope_interleaved": True},
        "max_position_embeddings": 32,
        "vocab_size": 32,
        "layer_types": ["full_attention", "linear_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "attn_output_gate": True,
        "tp_size": 1,
        "tp_rank": 0,
        "dtype": "float32",
        "device": "cpu",
    }
    values.update(overrides)
    return values


def _gemma_rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * (weight.float() + 1.0)).to(value.dtype)


def _fused_add_gemma_rms_norm(
    value: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    summed = value + residual
    return _gemma_rms_norm(summed, weight, eps), summed


def _dense_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer: object,
) -> torch.Tensor:
    num_heads = int(layer.num_heads)
    num_kv_heads = int(layer.num_kv_heads)
    head_dim = int(layer.head_dim)
    num_tokens = query.shape[0]
    q = query.view(num_tokens, num_heads, head_dim).transpose(0, 1)
    k = key.view(num_tokens, num_kv_heads, head_dim).transpose(0, 1)
    v = value.view(num_tokens, num_kv_heads, head_dim).transpose(0, 1)
    repeats = num_heads // num_kv_heads
    k = k.repeat_interleave(repeats, dim=0)
    v = v.repeat_interleave(repeats, dim=0)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * float(layer.scale)
    if bool(layer.causal):
        mask = torch.ones(num_tokens, num_tokens, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    output = torch.matmul(scores.softmax(-1).to(v.dtype), v)
    return output.transpose(0, 1).reshape(num_tokens, num_heads * head_dim)


@pytest.fixture
def cpu_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(normalization_ops, "gemma_rms_norm", _gemma_rms_norm)
    monkeypatch.setattr(normalization_ops, "fused_add_gemma_rms_norm", _fused_add_gemma_rms_norm)
    monkeypatch.setattr(
        qwen3_5_model.PagedFIAKernel,
        "execute",
        lambda self, query, key, value, layer: _dense_attention(query, key, value, layer),
    )


def _batch(
    *,
    num_tokens: int = 1,
    query_widths: tuple[int, ...] = (1,),
    capacity: int | None = None,
) -> InputBatch:
    padded_tokens = num_tokens if capacity is None else capacity
    return InputBatch(
        input_ids=torch.arange(padded_tokens, dtype=torch.long),
        positions=torch.arange(padded_tokens, dtype=torch.long),
        num_reqs=len(query_widths),
        num_tokens=num_tokens,
        num_tokens_after_padding=padded_tokens,
        num_scheduled_tokens=query_widths,
        num_computed_tokens=(0,) * len(query_widths),
        query_start_loc=tuple(index for index in range(0, num_tokens + 1, query_widths[0]))
        if len(query_widths) > 1
        else (0, num_tokens),
        is_prefilling=(False,) * len(query_widths),
        is_padding=None,
        is_dummy=False,
    )


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
def test_gdn_prefill_fused_convolution_preserves_precision_and_state() -> None:
    from mate.gdn_kernels.tilelang.gdn_l2norm import gdn_l2norm_

    from xllm.python_v2.platforms.musa.ops.attention.causal_conv1d import (
        causal_conv1d_prefill,
        gdn_prefill_conv_norm,
    )
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_packing import (
        prepare_gdn_prefill_gates,
        prepare_gdn_prefill_inputs,
    )

    torch.manual_seed(123)
    device = torch.device("musa")
    heads, key_heads = 2, 2
    lengths = (0, 1, 2, 8, 9, 129)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    tokens, channels = bounds[-1], (key_heads * 2 + heads) * 128
    projection = torch.randn(tokens, channels + heads * 2, dtype=torch.bfloat16, device=device)
    x, a, b = projection[:, :channels], projection[:, -heads:], projection[:, -heads * 2 : -heads]
    a.copy_(torch.linspace(-100, 100, tokens * heads, device=device).reshape(tokens, heads))
    b.copy_(a)
    weight = torch.randn(channels, 4, dtype=torch.bfloat16, device=device) * 0.1
    bias = torch.randn(heads, device=device)
    a_log = torch.randn(heads, device=device) * 0.1
    initial = torch.randn(7, 6, channels, dtype=torch.bfloat16, device=device)
    state = initial.clone()
    slots = torch.tensor([5, -1, 4, 1, 2, 3], dtype=torch.int32, device=device)
    warm = torch.tensor([True, True, False, True, False, True], device=device)
    cu = torch.tensor(bounds, dtype=torch.int32, device=device)

    def _reference() -> tuple[torch.Tensor, ...]:
        reference_state = initial.clone()
        mixed = causal_conv1d_prefill(x, weight, reference_state[:, :3], slots, warm, cu)
        query, key, value = mixed.split((key_heads * 128, key_heads * 128, heads * 128), dim=-1)
        query, key = (part.contiguous().view(1, tokens, key_heads, 128) for part in (query, key))
        gdn_l2norm_(query)
        gdn_l2norm_(key)
        values = prepare_gdn_prefill_inputs(mixed, a, b, bias, a_log, key_heads, 128, 128, True)
        unnormalized = prepare_gdn_prefill_inputs(mixed, a, b, bias, a_log, key_heads, 128, 128)
        torch.testing.assert_close(values[4], b.sigmoid().float(), rtol=0, atol=0)
        for actual, baseline in zip(unnormalized[3:], values[3:], strict=True):
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        for actual, baseline in zip(values[:3], (query.squeeze(0), key.squeeze(0), value.view(tokens, heads, 128))):
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        return (*values, reference_state)

    def _fused() -> tuple[torch.Tensor, ...]:
        state.copy_(initial)
        q, k, v = gdn_prefill_conv_norm(x, weight, state[:, :3], slots, warm, cu, key_heads)
        g, beta = prepare_gdn_prefill_gates(a, b, bias, a_log)
        return q, k, v, g, beta, state

    def _check(actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> None:
        for value, baseline in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, baseline, rtol=0, atol=0)
        torch.testing.assert_close(state[:, 3:], initial[:, 3:], rtol=0, atol=0)

    expected = _reference()
    _check(_fused(), expected)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = _fused()
    projection.add_(0.125)
    initial.add_(0.125)
    slots[3] = 6
    graph.replay()
    _check(captured, _reference())

    single_cu = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
    single_warm = torch.tensor([True, True], device=device)
    for owner in (4, -1):
        single_slots = torch.tensor([5, owner], dtype=torch.int32, device=device)
        reference_state = initial.clone()
        fused_state = initial.clone()
        mixed = causal_conv1d_prefill(x[:1], weight, reference_state[:, :3], single_slots, single_warm, single_cu)
        actual = gdn_prefill_conv_norm(
            x[:1], weight, fused_state[:, :3], single_slots, single_warm, single_cu, key_heads
        )
        expected = prepare_gdn_prefill_inputs(mixed, a[:1], b[:1], bias, a_log, key_heads, 128, 128, True)
        for value, baseline in zip(actual, expected[:3], strict=True):
            torch.testing.assert_close(value, baseline, rtol=0, atol=0)
        torch.testing.assert_close(fused_state, reference_state, rtol=0, atol=0)
        torch.testing.assert_close(reference_state[5], initial[5], rtol=0, atol=0)
        if owner < 0:
            torch.testing.assert_close(mixed, torch.zeros_like(mixed), rtol=0, atol=0)
            torch.testing.assert_close(reference_state, initial, rtol=0, atol=0)


def test_gdn_gate_projection_keeps_cpu_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.fp8_linear import MusaMixedGDNProjection
    from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear

    def _unexpected_native(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        raise AssertionError("CPU gates must stay on the original projection")

    monkeypatch.setattr(torch.ops.xllm_ops, "gdn_gate_projection", _unexpected_native, raising=False)
    ba = ColumnParallelLinear(5120, 48, 2, dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        ba.weight.normal_(std=0.01)
    projection = MusaMixedGDNProjection(torch.nn.Identity(), ba)
    hidden = torch.randn(4, 5120, dtype=torch.bfloat16)
    _, actual = projection(hidden, verify_query_width=4)
    torch.testing.assert_close(actual, ba(hidden), rtol=0, atol=0)
    assert set(projection.state_dict()) == {"ba.weight"}


def _musa_verify_builder(
    width: int, device: torch.device, *, key_heads: int = 1, value_heads: int = 1
) -> MusaGdnMetadataBuilder:
    from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadataBuilder
    from xllm.python_v2.platforms.musa.ops.cache import LayerCache

    conv_dim = (2 * key_heads + value_heads) * 128
    builder = GdnMetadataBuilder((0,), conv_dim, value_heads, 128, 128, query_width=width)
    builder.bind_kv_caches(
        [
            LayerCache(
                conv=torch.zeros(4, width + 2, conv_dim, dtype=torch.bfloat16, device=device),
                ssm=torch.zeros(4 * width, value_heads, 128, 128, dtype=torch.float32, device=device),
            )
        ]
    )
    return builder


def test_gdn_verify_shared_indices_refresh_padded_graph_capacity() -> None:
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView

    for width in (4, 8):
        builder = _musa_verify_builder(width, torch.device("cpu"))
        batch = _batch(num_tokens=3 * width, query_widths=(width,) * 3)
        metadata = AttentionMetadataView(
            slot_mapping=torch.zeros(3 * width, dtype=torch.int32),
            block_table=None,
            kv_seq_lens=None,
            linear_state_read_indices=torch.tensor([1, 0, 2], dtype=torch.int32),
            linear_state_write_indices=torch.tensor([2, 3, 0], dtype=torch.int32),
            has_initial_state=torch.tensor([False, True, False]),
            num_accepted_tokens=torch.tensor([width, 1, 2], dtype=torch.int32),
            is_spec_verify=True,
        )
        current = builder.build(batch, metadata)
        assert current.has_initial_state.tolist() == [True, False, True]
        assert current.checkpoint_read_indices.tolist() == [2 * width - 1, 0, -1]
        assert current.checkpoint_read_indices.dtype == torch.int32
        assert current.conv_state_indices.tolist() == [2, 3, -1]
        assert current.conv_num_accepted_tokens.tolist() == [width, 1, 2]
        assert current.conv_state_indices.dtype == current.conv_num_accepted_tokens.dtype == torch.int64

        persistent = builder.allocate_persistent(batch, metadata)
        buffers = (
            persistent.checkpoint_read_indices,
            persistent.conv_state_indices,
            persistent.conv_num_accepted_tokens,
        )
        pointers = tuple(value.data_ptr() for value in buffers)
        builder.update_persistent(persistent, batch, metadata)
        for actual, expected in zip(
            buffers,
            (current.checkpoint_read_indices, current.conv_state_indices, current.conv_num_accepted_tokens),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected)

        smaller = _batch(num_tokens=width, query_widths=(width,), capacity=3 * width)
        metadata = replace(
            metadata,
            linear_state_read_indices=torch.tensor([2], dtype=torch.int32),
            linear_state_write_indices=torch.tensor([1], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([2], dtype=torch.int32),
        )
        builder.update_persistent(persistent, smaller, metadata)
        assert persistent.checkpoint_read_indices.tolist() == [2 * width + 1, -1, -1]
        assert persistent.conv_state_indices.tolist() == [1, -1, -1]
        assert persistent.conv_num_accepted_tokens.tolist() == [2, 1, 1]
        assert tuple(value.data_ptr() for value in buffers) == pointers


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
@pytest.mark.parametrize("width", (4, 8))
def test_gdn_verify_shared_indices_replay_changed_acceptance_and_slots(width: int) -> None:
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.ops.attention.gdn import Qwen3_5GatedDeltaNet

    torch.manual_seed(42)
    device = torch.device("musa")
    cfg = SimpleNamespace(**_config(linear_num_key_heads=8, linear_num_value_heads=24, weight_quant_method=""))
    layer = Qwen3_5GatedDeltaNet(cfg, 0, torch.bfloat16, device)
    with torch.no_grad():
        layer.conv1d_weight.normal_(std=0.1)
        layer.dt_bias.zero_()
        layer.A_log.zero_()
    builder = _musa_verify_builder(width, device, key_heads=8, value_heads=24)
    batch = _batch(num_tokens=4 * width, query_widths=(width,) * 4)
    batch = replace(batch, input_ids=batch.input_ids.to(device), positions=batch.positions.to(device))
    metadata = AttentionMetadataView(
        slot_mapping=torch.zeros(4 * width, dtype=torch.int32, device=device),
        block_table=None,
        kv_seq_lens=None,
        linear_state_read_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device),
        linear_state_write_indices=torch.tensor([2, 1, 0, 0], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1, width, 1, 1], dtype=torch.int32, device=device),
        is_spec_verify=True,
    )
    persistent = builder.allocate_persistent(batch, metadata)
    builder.update_persistent(persistent, batch, metadata)
    cache = persistent.state_caches[0]
    initial_conv, initial_ssm = torch.randn_like(cache.conv_state), torch.randn_like(cache.ssm_state)
    qkv = torch.randn(4, width, layer.conv_dim, dtype=torch.bfloat16, device=device) * 0.1
    a = torch.zeros(4, width, layer.num_v_heads, dtype=torch.bfloat16, device=device)
    b = torch.zeros_like(a)

    def run(indices: MusaGdnSpecVerifyMetadata) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache.conv_state.copy_(initial_conv)
        cache.ssm_state.copy_(initial_ssm)
        output = layer._spec_verify(qkv, a, b, indices, cache)
        return output, cache.conv_state.clone(), cache.ssm_state.clone()

    with torch.no_grad():
        expected = run(builder.build(batch, metadata))
        run(persistent)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            actual = run(persistent)
        graph.replay()
        for value, baseline in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, baseline, rtol=0, atol=0)
        metadata.linear_state_read_indices.copy_(torch.tensor([2, 0, 0, 0], dtype=torch.int32, device=device))
        metadata.linear_state_write_indices.copy_(torch.tensor([3, 1, 0, 0], dtype=torch.int32, device=device))
        metadata.num_accepted_tokens.copy_(torch.tensor([width - 1, 1, 1, 1], dtype=torch.int32, device=device))
        qkv.add_(0.125)
        builder.update_persistent(persistent, batch, metadata)
        expected = run(builder.build(batch, metadata))
        graph.replay()
        for value, baseline in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, baseline, rtol=0, atol=0)
        torch.testing.assert_close(actual[1][0], initial_conv[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[2][:width], initial_ssm[:width], rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
def test_gdn_gate_projection_selects_only_qualified_verify_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.fp8_linear import MusaMixedGDNProjection
    from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, prepare_column_parallel_weight

    class _Qkv(torch.nn.Module):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden

        def forward_quantized(self, quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
            return quantized

    device = torch.device("musa", 0)
    calls: list[tuple[int, int]] = []
    for tp, columns in ((2, 48), (4, 24)):
        ba = ColumnParallelLinear(5120, columns, tp, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            ba.weight.normal_(std=0.01)
            ba.weight.data = prepare_column_parallel_weight(ba.weight.data)
        projection = MusaMixedGDNProjection(_Qkv(), ba)

        def _native(value: torch.Tensor, weight: torch.Tensor, gate: ColumnParallelLinear = ba) -> torch.Tensor:
            assert weight.is_contiguous()
            torch.testing.assert_close(weight, gate.weight, rtol=0, atol=0)
            calls.append((weight.shape[0], value.shape[0]))
            return gate(value)

        monkeypatch.setattr(torch.ops.xllm_ops, "gdn_gate_projection", _native)
        for width, rows in ((1, 4), (2, 4), (4, 65), (4, 128), (4, 4), (8, 64)):
            hidden = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device)
            _, actual = projection(hidden, verify_query_width=width)
            torch.testing.assert_close(actual, ba(hidden), rtol=0, atol=0)
        hidden = torch.randn(4, 10240, dtype=torch.bfloat16, device=device)[:, ::2]
        projection(hidden, verify_query_width=4)
        hidden = hidden.contiguous()
        _, actual = projection.forward_quantized(hidden, hidden, torch.ones(1, device=device), verify_query_width=4)
        torch.testing.assert_close(actual, ba(hidden), rtol=0, atol=0)
        assert set(projection.state_dict()) == {"ba.weight"}
    assert calls == [(48, 4), (48, 64), (48, 4), (24, 4), (24, 4)]


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
def test_gdn_gate_projection_matches_oracle_and_replays_on_current_stream() -> None:
    torch.manual_seed(1207)
    device = torch.device("musa", 0)
    stream = torch.musa.Stream(device=device)
    for columns, rows in ((48, 4), (48, 64), (24, 128)):
        hidden = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device) * 0.3
        weight = torch.randn(columns, 5120, dtype=torch.bfloat16, device=device) * 0.03
        stream.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(stream):
            torch.ops.xllm_ops.gdn_gate_projection(hidden, weight)
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                actual = torch.ops.xllm_ops.gdn_gate_projection(hidden, weight)
            hidden.neg_()
            graph.replay()
        stream.synchronize()
        oracle = (hidden.cpu().double() @ weight.cpu().double().t()).to(torch.bfloat16)
        # BF16 rounding at a tie may differ by one ULP from the FP64 oracle.
        torch.testing.assert_close(actual.cpu(), oracle, rtol=0.008, atol=1e-5)
        with torch.musa.stream(stream):
            eager = torch.ops.xllm_ops.gdn_gate_projection(hidden, weight)
        stream.synchronize()
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
def test_gdn_fp8_gated_norm_preserves_rounding_and_graph_replay() -> None:
    from xllm.python_v2.platforms.musa.ops.normalization import rms_norm_gated, rms_norm_gated_fp8
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_fp8

    torch.manual_seed(321)
    rows, heads = 129, 3
    storage = torch.randn(rows, heads * 128 + 256, dtype=torch.bfloat16, device="musa")
    value = storage[:, 128:-128].view(rows, heads, 128)
    gate_storage = torch.randn_like(storage)
    gate = gate_storage[:, 128:-128].view(rows, heads, 128)
    weight = torch.randn(128, dtype=torch.bfloat16, device="musa")
    value[0].zero_()
    gate[1].fill_(-100)
    gate[2].fill_(100)

    def _reference(x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = rms_norm_gated(x, z, weight, 1e-6)
        return quantize_fp8(normalized.reshape(x.shape[0], heads * 128))

    def _check(actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> None:
        torch.testing.assert_close(actual[0].view(torch.uint8), expected[0].view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        assert torch.isfinite(actual[1]).all()

    _check(rms_norm_gated_fp8(value[:1], gate[:1], weight, 1e-6), _reference(value[:1], gate[:1]))
    _check(rms_norm_gated_fp8(value, gate, weight, 1e-6), _reference(value, gate))
    empty = rms_norm_gated_fp8(value[:0], gate[:0], weight, 1e-6)
    assert empty[0].shape == (0, heads * 128) and empty[1].shape == (0, heads)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = rms_norm_gated_fp8(value, gate, weight, 1e-6)
    storage.add_(0.125)
    gate_storage.neg_()
    graph.replay()
    _check(captured, _reference(value, gate))


@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA device required")
def test_gemma_fp8_input_norm_preserves_hidden_residual_and_graph_replay() -> None:
    from xllm.python_v2.platforms.musa.ops.normalization import (
        GemmaRMSNorm,
        fused_add_gemma_rms_norm,
        gemma_rms_norm,
    )
    from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_fp8

    torch.manual_seed(456)

    def _check_case(rows: int, width: int, add_residual: bool) -> None:
        norm = GemmaRMSNorm(width, 1e-6, dtype=torch.bfloat16, device="musa")
        norm.weight.data.normal_(0, 0.1)
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        initial = torch.randn_like(x)
        residual = initial.clone() if add_residual else None

        def _reference() -> tuple[torch.Tensor, ...]:
            if add_residual:
                hidden, skip = fused_add_gemma_rms_norm(x.clone(), initial.clone(), norm.weight, norm.eps)
            else:
                hidden, skip = gemma_rms_norm(x, norm.weight, norm.eps), x
            return *quantize_fp8(hidden), hidden, skip

        def _fused(keep_hidden: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
            if residual is not None:
                residual.copy_(initial)
            return norm.forward_quantized(x, residual, keep_hidden=keep_hidden)

        def _check(actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> None:
            torch.testing.assert_close(actual[0].view(torch.uint8), expected[0].view(torch.uint8), rtol=0, atol=0)
            for value, baseline in zip(actual[1:], expected[1:], strict=True):
                torch.testing.assert_close(value, baseline, rtol=0, atol=0)

        expected = _reference()
        original = x.clone()
        _check(_fused(), expected)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        without_hidden = _fused(False)
        assert without_hidden[2] is None
        _check((without_hidden[0], without_hidden[1], expected[2], without_hidden[3]), expected)
        if add_residual:
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph):
                captured = _fused()
            x.add_(0.125)
            initial.add_(0.125)
            graph.replay()
            _check(captured, _reference())

    for rows, width, add_residual in ((2, 6144, False), (257, 4096, False), (2, 8192, True)):
        _check_case(rows, width, add_residual)


def test_qwen3_5_config_parses_nested_text_config() -> None:
    config = Qwen3_5Config.from_dict(
        {
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "num_hidden_layers": 4,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "intermediate_size": 17408,
                "vocab_size": 248320,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "rope_theta": 10_000_000,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": True,
                },
            },
            "rope_scaling": -1,
            "tie_word_embeddings": False,
        }
    )

    assert config.hidden_size == 5120
    assert config.n_layers == 4
    assert config.full_attention_layer_ids == (3,)
    assert config.linear_attention_layer_ids == (0, 1, 2)
    assert config.rope_scaling_mrope_section == [11, 11, 10]
    assert config.rope_theta == 10_000_000


def test_qwen3_5_config_and_builders_reject_invalid_layer_layout() -> None:
    factories = (Qwen3_5Config.from_dict, GdnMetadataBuilder.from_config, PagedAttentionMetadataBuilder.from_config)
    for factory in factories:
        with pytest.raises(ValueError, match="full_attention_interval must be positive"):
            factory(_config(full_attention_interval=0))
        with pytest.raises(TypeError, match="layer_types must be a sequence"):
            factory(_config(layer_types="full_attention"))


def test_qwen3_5_full_attention_forward_uses_model_owned_graph(cpu_ops: None) -> None:
    del cpu_ops
    model = Qwen3_5ForCausalLM(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    with torch.no_grad(), set_forward_context(ForwardContext({})):
        hidden = model(torch.tensor([1, 2, 3, 4]), torch.arange(4))
    assert hidden.shape == (4, 8)
    assert model.compute_logits(hidden, None).shape == (4, 32)


def test_qwen3_5_gdn_decode_uses_fused_mega_kernel(
    monkeypatch: pytest.MonkeyPatch,
    cpu_ops: None,
) -> None:
    del cpu_ops
    model = Qwen3_5ForCausalLM(_config(dtype="bfloat16", num_hidden_layers=1, layer_types=["linear_attention"]))
    gdn = model.model.layers[0].linear_attn
    calls: list[tuple[object, ...]] = []

    def mega_decode(*args: object) -> torch.Tensor:
        calls.append(args)
        return torch.zeros(1, gdn.value_dim, dtype=torch.bfloat16)

    monkeypatch.setattr(qwen3_5_gdn_ops, "mega_gdn_decode", mega_decode)
    conv_state = torch.zeros(2, 3, gdn.conv_dim, dtype=torch.bfloat16)
    ssm_state = torch.zeros(2, gdn.num_v_heads, gdn.key_head_dim, gdn.value_head_dim, dtype=torch.float32)
    indices = torch.ones(1, dtype=torch.int32)
    context = ForwardContext(
        {
            GdnMetadata: GdnDecodeMetadata(
                state_caches={0: GdnStateCache(conv_state=conv_state, ssm_state=ssm_state)},
                read_state_indices=indices,
                write_state_indices=indices,
            )
        }
    )
    with torch.no_grad(), set_forward_context(context):
        hidden = model(torch.tensor([1]), torch.tensor([0]))
    assert hidden.shape == (1, 8)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][9], indices)
    torch.testing.assert_close(calls[0][10], indices)


def test_qwen3_5_gdn_prefill_and_spec_verify_use_phase_specific_kernels(
    monkeypatch: pytest.MonkeyPatch,
    cpu_ops: None,
) -> None:
    del cpu_ops
    model = Qwen3_5ForCausalLM(_config(dtype="bfloat16", num_hidden_layers=1, layer_types=["linear_attention"]))
    gdn = model.model.layers[0].linear_attn
    calls: list[str] = []

    def mega_prefill(*args: object) -> torch.Tensor:
        calls.append("prefill")
        return torch.zeros(2, gdn.value_dim, dtype=torch.bfloat16)

    def mega_verify(*args: object) -> torch.Tensor:
        calls.append("verify")
        return torch.zeros(2, gdn.value_dim, dtype=torch.bfloat16)

    monkeypatch.setattr(qwen3_5_gdn_ops, "mega_gdn_prefill", mega_prefill)
    monkeypatch.setattr(qwen3_5_gdn_ops, "mega_gdn_mtp_decode", mega_verify)
    index = torch.ones(1, dtype=torch.int32)
    prefill_cache = GdnStateCache(
        conv_state=torch.zeros(2, 3, gdn.conv_dim, dtype=torch.bfloat16),
        ssm_state=torch.zeros(2, gdn.num_v_heads, gdn.key_head_dim, gdn.value_head_dim, dtype=torch.float32),
    )
    prefill = GdnPrefillMetadata(
        state_caches={0: prefill_cache},
        conv_read_indices=torch.tensor([-1], dtype=torch.int32),
        conv_write_indices=index,
        ssm_read_indices=torch.tensor([-1], dtype=torch.int32),
        ssm_write_indices=index,
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
        num_matrices=gdn.num_v_heads,
    )
    with torch.no_grad(), set_forward_context(ForwardContext({GdnMetadata: prefill})):
        model(torch.tensor([1, 2]), torch.arange(2))

    verify_cache = GdnStateCache(
        conv_state=torch.zeros(2, 4, gdn.conv_dim, dtype=torch.bfloat16),
        ssm_state=torch.zeros(2, gdn.num_v_heads, gdn.key_head_dim, gdn.value_head_dim, dtype=torch.float32),
    )
    verify = GdnSpecVerifyMetadata(
        state_caches={0: verify_cache},
        read_state_indices=index,
        write_state_indices=index,
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
    )
    with torch.no_grad(), set_forward_context(ForwardContext({GdnMetadata: verify})):
        model(torch.tensor([1, 2]), torch.arange(2))

    assert calls == ["prefill", "verify"]


def test_qwen3_5_paged_attention_writes_cache_then_calls_fia(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[tuple[object, ...]] = []
    fia_calls: list[dict[str, object]] = []
    monkeypatch.setattr(cache_ops, "write_paged_cache", lambda *args: writes.append(args))

    def fake_launch_fia(
        self: object,
        *args: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del self
        fia_calls.append(kwargs)
        return args[0]

    monkeypatch.setattr(qwen3_5_attention.PagedFIAKernel, "_launch_fia", fake_launch_fia)
    key_cache = torch.zeros(2, 2, 1, 4, dtype=torch.float32)
    attention_metadata = PagedAttentionMetadata(
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        caches={0: (key_cache, key_cache.clone())},
        actual_seq_lengths=(2,),
        actual_seq_lengths_kv=(2,),
        query_widths=(2,),
        is_prefill=True,
        is_spec_verify=False,
        causal_mask=torch.ones(2, 2, dtype=torch.int8),
    )
    layer = type(
        "Layer", (), {"layer_id": 0, "num_heads": 2, "num_kv_heads": 1, "head_dim": 4, "scale": 0.5, "causal": True}
    )()
    query = torch.randn(2, 8)
    key = torch.randn(2, 4)
    value = torch.randn(2, 4)
    with set_forward_context(ForwardContext({PagedAttentionMetadata: attention_metadata})):
        output = qwen3_5_attention.PagedFIAKernel().execute(query, key, value, layer)

    assert output.shape == query.shape
    assert len(writes) == 1
    assert len(fia_calls) == 1
    assert fia_calls[0]["block_table"] is attention_metadata.block_table


def test_qwen3_5_captures_hidden_plus_residual(cpu_ops: None) -> None:
    del cpu_ops
    model = Qwen3_5ForCausalLM(_config(num_hidden_layers=1, layer_types=["full_attention"], layers_to_capture=[0]))
    with torch.no_grad(), set_forward_context(ForwardContext({})):
        hidden, aux = model(torch.tensor([1, 2]), torch.arange(2))
    assert hidden.shape == (2, 8)
    assert aux.shape == (2, 8)


def test_qwen3_5_attention_builder_prepares_paged_metadata() -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    cache = LayerCache(
        key=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
        value=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
    )
    builder.bind_kv_caches([cache])
    batch = _batch(num_tokens=2, query_widths=(2,))
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2], dtype=torch.int32),
        is_prefill=True,
    )

    attention_metadata = builder.build(batch, metadata)

    assert attention_metadata.actual_seq_lengths == (2,)
    assert attention_metadata.actual_seq_lengths_kv == (2,)
    assert attention_metadata.block_table is not None
    assert attention_metadata.causal_mask.dtype == torch.int8


def test_qwen3_5_attention_builder_preserves_empty_dp_dummy_row() -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    builder.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(2, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(2, 2, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    batch = replace(
        _batch(),
        input_ids=torch.tensor([0], dtype=torch.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        num_reqs=0,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_dummy=True,
    )
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([-1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1], dtype=torch.int32),
        kv_seq_lens_host_values=(1,),
        slot_mapping_host_values=(-1,),
        block_table_host_values=((0,),),
    )
    metadata.validate_for_batch(batch)

    attention_metadata = builder.build(batch, metadata)

    assert attention_metadata.actual_seq_lengths == (1,)
    assert attention_metadata.actual_seq_lengths_kv == (1,)
    assert attention_metadata.query_widths == (1,)


def test_qwen3_5_attention_builder_uses_cumulative_kv_lengths_for_batched_prefill() -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    builder.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(2, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(2, 2, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        block_table=None,
        kv_seq_lens=torch.tensor([2, 2], dtype=torch.int32),
        kv_seq_lens_host_values=(2, 2),
        slot_mapping_host_values=(0, 1, 2, 3),
        is_prefill=True,
    )

    attention_metadata = builder.build(_batch(num_tokens=4, query_widths=(2, 2)), metadata)

    assert attention_metadata.actual_seq_lengths == (2, 4)
    assert attention_metadata.actual_seq_lengths_kv == (2, 4)


def test_qwen3_5_executor_binds_hybrid_layer_caches() -> None:
    config = _config(
        model_type="qwen3_5_text",
        dtype="bfloat16",
        num_hidden_layers=2,
        layer_types=["full_attention", "linear_attention"],
    )
    cfg = Qwen3_5Config.from_dict(config)
    conv_dim = (
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )
    executor = ModelExecutor.from_config(config)

    executor.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
            ),
            LayerCache(
                conv=torch.zeros(2, 3, conv_dim, dtype=torch.bfloat16),
                ssm=torch.zeros(2, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            ),
        ]
    )


def test_model_input_validates_execution_metadata_for_batch() -> None:
    batch = _batch(num_tokens=2, query_widths=(1, 1))
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1, 2], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 1, 2], dtype=torch.int32),
        q_cu_seq_lens_host_values=(0, 1, 2),
        kv_seq_lens_host_values=(1, 2),
        slot_mapping_host_values=(0, 1),
        block_table_host_values=((0,), (1,)),
    )
    ModelInput(batch.input_ids, batch.positions, batch, metadata=metadata)

    with pytest.raises(ValueError, match="slot_mapping"):
        ModelInput(
            batch.input_ids,
            batch.positions,
            batch,
            metadata=replace(metadata, slot_mapping=torch.tensor([0], dtype=torch.int32)),
        )
    with pytest.raises(ValueError, match="q_cu_seq_lens"):
        ModelInput(
            batch.input_ids,
            batch.positions,
            batch,
            metadata=replace(metadata, q_cu_seq_lens_host_values=(0, 1, 3)),
        )


def test_qwen3_5_target_gdn_graph_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    cpu_ops: None,
) -> None:
    del cpu_ops
    config = _config(
        model_type="qwen3_5_text",
        dtype="bfloat16",
        num_hidden_layers=2,
        layer_types=["full_attention", "linear_attention"],
        enable_graph=True,
    )
    cfg = Qwen3_5Config.from_dict(config)
    conv_dim = (
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )
    registration = get_pipeline_registration("npu", "qwen3_5_text")
    model = Qwen3_5ForCausalLM(config)
    builders = build_metadata_builders(registration.models[0].metadata_builder_classes, config)
    captures: list[object] = []

    class Graph:
        replay_calls = 0
        reset_calls = 0

        def replay(self) -> None:
            self.replay_calls += 1

        def reset(self) -> None:
            self.reset_calls += 1

    def capture(forward):
        graph = Graph()
        captures.append(graph)
        return graph, forward()

    pipeline = create_single_model_pipeline(
        PipelineBuildContext(
            config,
            {"main": model},
            {"main": builders},
            (),
            RunnerConfig(
                torch.device("cpu"),
                config,
                enable_graph=True,
                max_seqs_per_batch=1,
            ),
            NpuRunnerBackendFactory(capture),
        )
    )
    executor = ModelExecutor({"main": model}, {"main": builders}, pipeline)
    gdn = model.model.layers[1].linear_attn
    monkeypatch.setattr(
        qwen3_5_gdn_ops,
        "mega_gdn_decode",
        lambda *args: torch.zeros(1, gdn.value_dim, dtype=torch.bfloat16),
    )
    executor.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
            ),
            LayerCache(
                conv=torch.zeros(2, 3, conv_dim, dtype=torch.bfloat16),
                ssm=torch.zeros(2, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            ),
        ]
    )
    batch = _batch()
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2], dtype=torch.int32),
        linear_state_indices=torch.tensor([0], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32),
        q_cu_seq_lens_host_values=(0, 1),
        kv_seq_lens_host_values=(2,),
        slot_mapping_host_values=(1,),
        block_table_host_values=((0,),),
    )
    inputs = ModelInput(batch.input_ids, batch.positions, batch, metadata=metadata)

    executor.warmup(inputs)
    assert len(captures) == 1
    assert executor.pipeline.runner.execution_mode == "graph"

    executor.execute_model(inputs)
    assert executor.pipeline.runner.execution_mode == "graph"
    assert isinstance(captures[0], Graph)
    assert captures[0].replay_calls == 1

    executor.reset_graphs()
    assert captures[0].reset_calls == 1
    assert executor.pipeline.runner.execution_mode is None

    executor.warmup(inputs)
    assert len(captures) == 2


def test_qwen3_5_attention_builder_uses_supplied_host_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    builder.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2], dtype=torch.int32),
        q_cu_seq_lens=torch.tensor([0, 2], dtype=torch.int32),
        is_prefill=True,
        q_cu_seq_lens_host_values=(0, 2),
        kv_seq_lens_host_values=(2,),
        slot_mapping_host_values=(0, 1),
        block_table_host_values=((0,),),
    )

    def reject_tolist(self: torch.Tensor) -> list:
        del self
        raise AssertionError("host metadata must be supplied without Tensor.tolist()")

    monkeypatch.setattr(torch.Tensor, "tolist", reject_tolist)
    attention_metadata = builder.build(_batch(num_tokens=2, query_widths=(2,)), metadata)

    assert attention_metadata.actual_seq_lengths == (2,)
    assert attention_metadata.actual_seq_lengths_kv == (2,)


def test_qwen3_5_attention_builder_prepares_persistent_graph_metadata() -> None:
    cfg = Qwen3_5Config.from_dict(
        _config(num_hidden_layers=1, layer_types=["full_attention"], max_position_embeddings=8)
    )
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    builder.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(8, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(8, 2, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    batch = _batch(num_tokens=2, query_widths=(1, 1))
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([1, 6], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        slot_mapping_host_values=(1, 6),
        block_table_host_values=((0, 1), (2, 3)),
        kv_seq_lens_host_values=(2, 3),
        is_chunked_prefill=True,
    )

    persistent = builder.allocate_persistent(batch, metadata)

    assert persistent.graph is not None
    assert persistent.graph.actual_seq_lengths == (1, 2)
    assert persistent.graph.actual_seq_lengths_kv == (2, 3)

    updated = AttentionMetadataView(
        slot_mapping=torch.tensor([5, 0], dtype=torch.int32),
        block_table=torch.tensor([[3, 2, 1], [1, 0, 3]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4, 3], dtype=torch.int32),
        slot_mapping_host_values=(5, 0),
        block_table_host_values=((3, 2, 1), (1, 0, 3)),
        kv_seq_lens_host_values=(4, 3),
    )
    builder.update_persistent(persistent, batch, updated)

    assert persistent.graph is not None
    assert persistent.graph.block_table.shape == (2, 4)
    torch.testing.assert_close(persistent.graph.block_table[:, :3], updated.block_table)
    assert torch.count_nonzero(persistent.graph.block_table[:, 3]) == 0
    torch.testing.assert_close(persistent.graph.slot_mapping, updated.slot_mapping)
    assert persistent.graph.actual_seq_lengths_kv == (4, 3)

    with pytest.raises(NotImplementedError, match="decode only"):
        builder.allocate_persistent(
            _batch(num_tokens=2, query_widths=(2,)),
            AttentionMetadataView(
                slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
                block_table=torch.tensor([[0]], dtype=torch.int32),
                kv_seq_lens=torch.tensor([2], dtype=torch.int32),
                slot_mapping_host_values=(0, 1),
                block_table_host_values=((0,),),
                kv_seq_lens_host_values=(2,),
                is_prefill=True,
            ),
        )


def test_qwen3_5_attention_graph_metadata_uses_bucketed_capacity() -> None:
    cfg = Qwen3_5Config.from_dict(
        _config(num_hidden_layers=1, layer_types=["full_attention"], max_position_embeddings=8)
    )
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "bfloat16", "device": "cpu"})
    assert builder is not None
    builder.bind_kv_caches(
        [
            LayerCache(
                key=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(4, 2, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    batch = _batch(num_tokens=2, query_widths=(1, 1), capacity=4)
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([1, 6], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        slot_mapping_host_values=(1, 6),
        block_table_host_values=((0, 1), (2, 3)),
        kv_seq_lens_host_values=(2, 3),
        is_chunked_prefill=True,
    )

    persistent = builder.allocate_persistent(batch, metadata)

    assert persistent.graph is not None
    assert persistent.graph.block_table.shape == (4, 4)
    assert persistent.graph.slot_mapping.tolist() == [1, 6, -1, -1]
    assert persistent.graph.actual_seq_lengths == (1, 2, 3, 4)
    assert persistent.graph.actual_seq_lengths_kv == (2, 3, 1, 1)

    update_batch = _batch(num_tokens=3, query_widths=(1, 1, 1), capacity=4)
    update = AttentionMetadataView(
        slot_mapping=torch.tensor([1, 6, 7], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3], [1, 3]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        slot_mapping_host_values=(1, 6, 7),
        block_table_host_values=((0, 1), (2, 3), (1, 3)),
        kv_seq_lens_host_values=(2, 3, 4),
    )
    builder.update_persistent(persistent, update_batch, update)

    assert persistent.graph is not None
    assert persistent.graph.slot_mapping.tolist() == [1, 6, 7, -1]
    assert persistent.graph.actual_seq_lengths_kv == (2, 3, 4, 1)


def test_paged_fia_graph_capture_uses_target_decode_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    builder = PagedAttentionMetadataBuilder.from_config({**vars(cfg), "dtype": "float32", "device": "cpu"})
    assert builder is not None
    cache = LayerCache(
        key=torch.zeros(2, 2, 1, 4, dtype=torch.float32),
        value=torch.zeros(2, 2, 1, 4, dtype=torch.float32),
    )
    builder.bind_kv_caches([cache])
    batch = _batch()
    persistent = builder.allocate_persistent(
        batch,
        AttentionMetadataView(
            slot_mapping=torch.tensor([1], dtype=torch.int32),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            kv_seq_lens=torch.tensor([2], dtype=torch.int32),
            slot_mapping_host_values=(1,),
            block_table_host_values=((0,),),
            kv_seq_lens_host_values=(2,),
        ),
    )
    kernel = qwen3_5_attention.PagedFIAKernel()
    monkeypatch.setattr(
        kernel,
        "write_paged_kv_cache",
        lambda key, value, layer, metadata, slot_mapping=None: (
            key.view(1, 1, 4),
            value.view(1, 1, 4),
            cache.key,
            cache.value,
        ),
    )
    captures: list[tuple[object, ...]] = []

    def capture_target(*args: object) -> None:
        captures.append(args)

    monkeypatch.setattr(kernel, "_capture_target_fia_v1", capture_target)
    monkeypatch.setattr(kernel, "_capture_target_fia_v2", capture_target)
    layer = SimpleNamespace(
        layer_id=0,
        num_heads=1,
        num_kv_heads=1,
        head_dim=4,
        scale=0.5,
        causal=True,
        attention_window=None,
    )
    query = torch.randn(1, 1, 4)
    key = torch.randn(1, 1, 4)
    value = torch.randn(1, 1, 4)
    context = ForwardContext(
        {PagedAttentionMetadata: persistent},
        graph_capture_context=AclGraphCaptureContext(),
    )

    with set_forward_context(context):
        output = kernel.execute(query, key, value, layer)

    assert output is not None
    assert output.shape == (1, 4)
    assert len(captures) == 1


def test_qwen3_5_target_graph_execution_is_decode_only() -> None:
    model = Qwen3_5ForCausalLM(_config(num_hidden_layers=1, layer_types=["full_attention"]))
    batch = _batch()
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([1], dtype=torch.int32),
        kv_seq_lens_host_values=(1,),
    )

    assert model.can_execute_graph(SimpleNamespace(input_batch=batch, metadata=metadata))
    assert not model.can_execute_graph(
        SimpleNamespace(
            input_batch=replace(batch, is_prefilling=(True,)),
            metadata=replace(metadata, is_prefill=True),
        )
    )
    assert model.can_execute_graph(
        SimpleNamespace(
            input_batch=batch,
            metadata=replace(metadata, is_chunked_prefill=True),
        )
    )
    assert not model.can_execute_graph(
        SimpleNamespace(
            input_batch=replace(batch, is_prefilling=(True,)),
            metadata=replace(metadata, is_chunked_prefill=True),
        )
    )
    assert not model.can_execute_graph(
        SimpleNamespace(
            input_batch=batch,
            metadata=replace(metadata, kv_seq_lens_host_values=None),
        )
    )


def test_qwen3_5_gdn_builder_binds_linear_state_and_builds_decode_metadata() -> None:
    cfg = Qwen3_5Config.from_dict(_config(num_hidden_layers=1, layer_types=["linear_attention"]))
    builder = GdnMetadataBuilder.from_config({**vars(cfg), "device": "cpu"})
    assert builder is not None
    conv_dim = (
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )
    builder.bind_kv_caches(
        [
            LayerCache(
                conv=torch.zeros(2, 3, conv_dim, dtype=torch.bfloat16),
                ssm=torch.zeros(2, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            )
        ]
    )
    indices = torch.ones(1, dtype=torch.int32)
    metadata = AttentionMetadataView(
        slot_mapping=torch.tensor([0], dtype=torch.int32),
        block_table=None,
        kv_seq_lens=None,
        linear_state_indices=indices,
        is_chunked_prefill=True,
    )

    gdn_metadata = builder.build(_batch(), metadata)

    assert isinstance(gdn_metadata, GdnDecodeMetadata)
    torch.testing.assert_close(gdn_metadata.read_state_indices, indices)
    torch.testing.assert_close(gdn_metadata.write_state_indices, indices)


def test_qwen3_5_loads_real_checkpoint_names_and_fused_projections(cpu_ops: None) -> None:
    del cpu_ops
    config = _config(dtype="bfloat16")
    model = Qwen3_5ForCausalLM(config)
    hidden = int(config["hidden_size"])
    head_dim = int(config["head_dim"])
    q_rows = int(config["num_attention_heads"]) * head_dim
    kv_rows = int(config["num_key_value_heads"]) * head_dim
    intermediate = int(config["intermediate_size"])
    value_dim = int(config["linear_num_value_heads"]) * int(config["linear_value_head_dim"])
    key_dim = int(config["linear_num_key_heads"]) * int(config["linear_key_head_dim"])
    conv_dim = 2 * key_dim + value_dim
    root = "model.language_model."
    tensors: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.zeros(int(config["vocab_size"]), hidden, dtype=torch.bfloat16),
        root + "embed_tokens.weight": torch.zeros(int(config["vocab_size"]), hidden, dtype=torch.bfloat16),
        root + "norm.weight": torch.zeros(hidden, dtype=torch.bfloat16),
    }
    for layer_id, layer_type in enumerate(config["layer_types"]):  # type: ignore[union-attr]
        prefix = root + f"layers.{layer_id}."
        tensors[prefix + "input_layernorm.weight"] = torch.zeros(hidden, dtype=torch.bfloat16)
        tensors[prefix + "post_attention_layernorm.weight"] = torch.zeros(hidden, dtype=torch.bfloat16)
        tensors[prefix + "mlp.gate_proj.weight"] = torch.zeros(intermediate, hidden, dtype=torch.bfloat16)
        tensors[prefix + "mlp.up_proj.weight"] = torch.zeros(intermediate, hidden, dtype=torch.bfloat16)
        tensors[prefix + "mlp.down_proj.weight"] = torch.zeros(hidden, intermediate, dtype=torch.bfloat16)
        if layer_type == "full_attention":
            tensors[prefix + "self_attn.q_proj.weight"] = torch.zeros(2 * q_rows, hidden, dtype=torch.bfloat16)
            tensors[prefix + "self_attn.k_proj.weight"] = torch.zeros(kv_rows, hidden, dtype=torch.bfloat16)
            tensors[prefix + "self_attn.v_proj.weight"] = torch.zeros(kv_rows, hidden, dtype=torch.bfloat16)
            tensors[prefix + "self_attn.o_proj.weight"] = torch.zeros(hidden, q_rows, dtype=torch.bfloat16)
            tensors[prefix + "self_attn.q_norm.weight"] = torch.zeros(head_dim, dtype=torch.bfloat16)
            tensors[prefix + "self_attn.k_norm.weight"] = torch.zeros(head_dim, dtype=torch.bfloat16)
        else:
            tensors[prefix + "linear_attn.in_proj_qkv.weight"] = torch.zeros(conv_dim, hidden, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.in_proj_z.weight"] = torch.zeros(value_dim, hidden, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.in_proj_b.weight"] = torch.zeros(2, hidden, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.in_proj_a.weight"] = torch.zeros(2, hidden, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.conv1d.weight"] = torch.zeros(conv_dim, 1, 4, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.A_log"] = torch.zeros(2, dtype=torch.float32)
            tensors[prefix + "linear_attn.dt_bias"] = torch.zeros(2, dtype=torch.float32)
            tensors[prefix + "linear_attn.norm.weight"] = torch.zeros(128, dtype=torch.bfloat16)
            tensors[prefix + "linear_attn.out_proj.weight"] = torch.zeros(hidden, value_dim, dtype=torch.bfloat16)

    model.load_weights([tensors])

    full_attention = model.model.layers[0].self_attn
    assert full_attention.qkv_proj.weight.shape == (2 * q_rows + 2 * kv_rows, hidden)
    linear_attention = model.model.layers[1].linear_attn
    assert linear_attention.in_proj_qkvz.weight.shape == (conv_dim + value_dim, hidden)
    assert linear_attention.conv1d_weight.shape == (4, conv_dim)


def test_qwen3_5_is_registered_with_target_metadata_builders() -> None:
    initialize_runtime("npu")
    registration = get_pipeline_registration("npu", "qwen3_5_text")
    builders = build_metadata_builders(registration.models[0].metadata_builder_classes, _config())

    assert registration.models[0].model_class is Qwen3_5ForCausalLM
    assert {builder.metadata_type for builder in builders} == {
        PagedAttentionMetadataBuilder.metadata_type,
        GdnMetadataBuilder.metadata_type,
    }


def test_qwen3_5_target_pipeline_remains_single_model_under_speculation() -> None:
    initialize_runtime("npu")
    factory = get_pipeline_registration("npu", "qwen3_5_text").pipeline_factory
    model = torch.nn.Identity()
    backend_factory = NpuRunnerBackendFactory()
    non_speculative_config = {"num_speculative_tokens": 0, "speculative_algorithm": "MTP"}
    speculative_config = {"num_speculative_tokens": 4, "speculative_algorithm": "DFlash"}
    non_speculative_runner_config = RunnerConfig(torch.device("cpu"), non_speculative_config)
    speculative_runner_config = RunnerConfig(torch.device("cpu"), speculative_config)
    non_speculative = factory(
        PipelineBuildContext(
            non_speculative_config,
            {"main": model},
            {"main": ()},
            (),
            non_speculative_runner_config,
            backend_factory,
        )
    )
    speculative_target = factory(
        PipelineBuildContext(
            speculative_config,
            {"main": model},
            {"main": ()},
            (),
            speculative_runner_config,
            backend_factory,
        )
    )
    assert len(non_speculative.runners) == 1
    assert len(speculative_target.runners) == 1


def test_qwen3_5_target_executor_accepts_dflash_startup_config(cpu_ops: None) -> None:
    del cpu_ops
    config = _config(
        model_type="qwen3_5_text",
        num_hidden_layers=1,
        layer_types=["full_attention"],
        layers_to_capture=[0],
        num_speculative_tokens=4,
        speculative_algorithm="DFlash",
    )

    executor = ModelExecutor.from_config(config)

    assert isinstance(executor.pipeline, SingleModelExecutionPipeline)
    assert executor.model.cfg.layers_to_capture == (0,)


def test_qwen3_5_dflash_draft_registration_aliases_target_runtime() -> None:
    initialize_runtime("npu")
    registrations = [
        get_pipeline_registration("npu", model_type)
        for model_type in ("qwen3_dflash", "DFlashDraftModel", "DFlashQwen3Model")
    ]

    assert all(registration.pipeline_factory is create_dflash_pipeline for registration in registrations)
    assert len({registration.models[0].model_class for registration in registrations}) == 1


def test_python_v2_does_not_import_legacy_python_package() -> None:
    forbidden = ("from xllm.python ", "from xllm.python.", "import xllm.python")
    offenders: list[str] = []
    for path in Path("xllm/python_v2").rglob("*.py"):
        # The top-level executor is the sole C++ ABI boundary and may reuse the
        # legacy output/distributed interfaces it translates.
        if path == Path("xllm/python_v2/python_v2_executor.py"):
            continue
        source = path.read_text()
        if any(token in source for token in forbidden):
            offenders.append(str(path))
    assert offenders == []
