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

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_pipeline import PipelineBuildContext
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.model_executor.model_output import DraftDecoderOutput, ModelOutput, StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadata,
)
from xllm.python_v2.platforms.npu.models.base import PyModelBase
from xllm.python_v2.platforms.npu.models.speculative.qwen3_dflash import DFlashQwen3ForCausalLM
from xllm.python_v2.platforms.npu.ops.attention.fia import PagedFIAKernel
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed
from xllm.python_v2.platforms.npu.pipelines.dflash_pipeline import (
    DFlashDecoderStage,
    DFlashExecutionPipeline,
    create_dflash_pipeline,
)
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory


@dataclass
class _SamplingInput:
    is_unconstrained_greedy: bool = True
    return_draft_logits: bool = False


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(11, 4)
        self.projection = nn.Linear(4, 4)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.projection(self.embed(input_ids)) + positions[:, None] * 0.001


class _Head(nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 11, bias=False)
        self.rows: list[int] = []

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        self.rows.append(hidden.shape[0])
        return super().forward(hidden)


class _CpuCapturedGraph:
    """Lifecycle double, not evidence of native NPU graph execution."""

    def __init__(self, forward: Callable[[], StageOutput], output: StageOutput) -> None:
        self._forward = forward
        self._output = output

    def replay(self) -> None:
        _copy_output(self._output, self._forward())


def _copy_optional(destination: torch.Tensor | None, source: torch.Tensor | None) -> None:
    assert (destination is None) == (source is None)
    if destination is not None and source is not None:
        destination.copy_(source)


def _copy_output(destination: StageOutput, source: StageOutput) -> None:
    if isinstance(destination, torch.Tensor):
        destination.copy_(source)
    elif isinstance(destination, tuple):
        for target, value in zip(destination, source):
            target.copy_(value)
    elif isinstance(destination, DraftDecoderOutput):
        assert isinstance(source, DraftDecoderOutput)
        destination.hidden_states.copy_(source.hidden_states)
        _copy_optional(destination.proposal_logits, source.proposal_logits)
        _copy_optional(destination.token_logits, source.token_logits)
        assert (destination.candidates is None) == (source.candidates is None)
        if destination.candidates is not None and source.candidates is not None:
            destination.candidates.token_ids.copy_(source.candidates.token_ids)
            destination.candidates.edge_logits.copy_(source.candidates.edge_logits)
    else:
        assert isinstance(destination, ModelOutput) and isinstance(source, ModelOutput)
        assert (destination.draft_proposal is None) == (source.draft_proposal is None)
        if destination.draft_proposal is not None and source.draft_proposal is not None:
            destination.draft_proposal.token_ids.copy_(source.draft_proposal.token_ids)
            _copy_optional(destination.draft_proposal.draft_probs, source.draft_proposal.draft_probs)
        _copy_optional(destination.draft_confidence_probs, source.draft_confidence_probs)
        _copy_optional(destination.hidden_states, source.hidden_states)


def _capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
    output = forward()
    return _CpuCapturedGraph(forward, output), output


class _Model(PyModelBase):
    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.draft_query_width = width
        self.cfg = SimpleNamespace(vocab_size=11)
        self.vocab_size = 11
        self.model = _Backbone()
        self.lm_head = _Head()
        generator = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)

    def run_backbone(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None
    ) -> torch.Tensor:
        return self.model(input_ids, positions, input_embedding)

    def compute_dflash_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden, None)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return True


def _inputs(requests: int = 2, width: int = 4, *, constrained: bool = False, offset: int = 0) -> ModelInput:
    tokens = (torch.arange(requests * width) + offset) % 11
    positions = torch.arange(tokens.numel())
    sampling = _SamplingInput(is_unconstrained_greedy=not constrained)
    batch = InputBatch(
        tokens,
        positions,
        requests,
        tokens.numel(),
        (width,) * requests,
        (0,) * requests,
        tuple(i * width for i in range(requests + 1)),
        (False,) * requests,
        tokens.numel(),
        sampling=sampling,
    )
    return ModelInput(tokens, positions, batch, metadata=SimpleNamespace(use_dflash_proposal_attention=True))


class _ForeignPredictionSource:
    draft_query_width = 4
    vocab_size = 11

    def run_backbone(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None
    ) -> torch.Tensor:
        return torch.stack((input_ids.float(), positions.float()), dim=-1)

    def compute_dflash_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(hidden, (0, self.vocab_size - hidden.shape[-1]))

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return False


def test_dflash_pipeline_maps_capture_buckets_to_proposal_width() -> None:
    pipeline = _pipeline(_Model(), graph=True, graph_capture_sizes=(4, 8))

    assert pipeline.decoder_runner.config.query_width == 4
    assert pipeline.decoder_runner.config.graph_capture_sizes == (4, 8)
    assert pipeline.proposal_runner.config.query_width == 3
    assert pipeline.proposal_runner.config.graph_capture_sizes == (3, 6)


def test_dflash_decoder_stage_skips_empty_dp_dummy_rows() -> None:
    model = _Model()
    stage = DFlashDecoderStage(model)

    output = stage(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))

    assert output.proposal_logits is not None
    assert output.proposal_logits.shape == (0, model.vocab_size)
    assert output.hidden_states.shape == (0, 0)


def test_dflash_decoder_stage_derives_query_blocks_from_padded_rows() -> None:
    model = _Model(width=4)
    stage = DFlashDecoderStage(model)
    input_ids = torch.arange(16) % 5
    positions = torch.arange(16)

    output = stage(input_ids, positions)

    assert output.hidden_states.shape == (16, 4)
    assert output.proposal_logits is not None
    assert output.proposal_logits.shape == (12, model.vocab_size)


def test_acl_graph_hides_bucket_rows_at_the_backend_boundary() -> None:
    model = _Model(width=4)
    pipeline = _pipeline(model, graph=True, graph_capture_sizes=(16,))
    pipeline.decoder_runner.warmup(_inputs(requests=4, width=4))
    inputs = _inputs(requests=3, width=4, offset=5)
    original_ids = inputs.input_ids.clone()
    original_positions = inputs.positions.clone()

    with torch.no_grad():
        output = pipeline.decoder_runner.execute(inputs)

    assert isinstance(output, DraftDecoderOutput)
    assert output.hidden_states.shape == (12, 4)
    assert output.proposal_logits is not None
    assert output.proposal_logits.shape == (9, model.vocab_size)
    torch.testing.assert_close(inputs.input_ids, original_ids)
    torch.testing.assert_close(inputs.positions, original_positions)


def test_dflash_pipeline_executes_a_non_qwen_model_implementation() -> None:
    model = _ForeignPredictionSource()
    pipeline = create_dflash_pipeline(
        _pipeline_context(
            model,
            RunnerConfig(torch.device("cpu"), max_seqs_per_batch=4),
            NpuRunnerBackendFactory(),
        )
    )
    with torch.no_grad():
        output = pipeline.execute(_inputs(requests=2))
    assert output.draft_proposal.token_ids.shape == (2, 3)
    assert output.draft_proposal.draft_probs is None
    assert pipeline.decoder_runner.execution_mode == "eager"


def _pipeline(
    model: _Model,
    *,
    graph: bool = False,
    dp_size: int = 1,
    graph_capture_sizes: tuple[int, ...] = (),
) -> DFlashExecutionPipeline:
    pipeline = create_dflash_pipeline(
        _pipeline_context(
            model,
            RunnerConfig(
                torch.device("cpu"),
                {"dp_size": dp_size},
                enable_graph=graph,
                max_seqs_per_batch=4,
                graph_capture_sizes=graph_capture_sizes,
            ),
            NpuRunnerBackendFactory(_capture if graph else None),
        )
    )
    assert isinstance(pipeline, DFlashExecutionPipeline)
    assert len(pipeline.runners) == 2
    return pipeline


def _pipeline_context(model, runner_config, backend_factory) -> PipelineBuildContext:
    query_width = int(model.draft_query_width)
    return PipelineBuildContext(
        config={"draft_query_width": query_width},
        models={"draft": model},
        model_builders={"draft": ()},
        pipeline_builders=(),
        runner_config=runner_config,
        backend_factory=backend_factory,
    )


def _reference(model: _Model, inputs: ModelInput) -> torch.Tensor:
    requests = inputs.input_batch.num_reqs
    hidden = model.model(inputs.input_ids, inputs.positions).view(requests, model.draft_query_width, -1)[:, 1:]
    logits = model.compute_logits(hidden.reshape(-1, hidden.shape[-1]), None)
    return logits.argmax(-1).view(requests, model.draft_query_width - 1)


@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("requests", [1, 3])
def test_pipeline_preserves_parallel_greedy_sampling(width: int, requests: int) -> None:
    model = _Model(width)
    inputs = _inputs(requests, width)
    with torch.no_grad():
        expected = _reference(model, inputs)
        model.lm_head.rows.clear()
        output = _pipeline(model).execute(inputs)
    assert isinstance(output, ModelOutput)
    torch.testing.assert_close(output.draft_proposal.token_ids, expected)
    assert output.draft_proposal.draft_probs is None
    assert model.lm_head.rows == [requests * (width - 1)]


def test_graph_replay_recovers_padded_request_counts() -> None:
    model = _Model()
    pipeline = _pipeline(model, graph=True)
    with torch.no_grad():
        for offset, requests in enumerate((4, 3, 2, 3, 1)):
            inputs = _inputs(requests, offset=offset)
            expected = _reference(model, inputs)
            pipeline.warmup(inputs)
            output = pipeline.execute(inputs)
            assert output.draft_proposal is not None
            torch.testing.assert_close(output.draft_proposal.token_ids, expected)
            assert output.draft_proposal.draft_probs is None
            assert pipeline.decoder_runner.execution_mode == "graph"
            assert pipeline.proposal_runner.execution_mode == "graph"


def test_constrained_sampling_is_rejected() -> None:
    inputs = _inputs(constrained=True)
    with torch.no_grad(), pytest.raises(ValueError, match="unconstrained greedy"):
        _pipeline(_Model()).execute(inputs)


@pytest.mark.parametrize("graph", [False, True])
def test_dummy_executes_the_normal_draft_pipeline(
    graph: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(distributed, "dp_all_true", lambda value, **kwargs: value)
    model = _Model(width=4)
    pipeline = _pipeline(model, graph=graph, dp_size=2 if graph else 1)
    inputs = _inputs(requests=1, width=4)
    dummy_batch = replace(
        inputs.input_batch,
        num_reqs=0,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_dummy=True,
    )
    inputs = replace(
        inputs,
        input_batch=dummy_batch,
        metadata=SimpleNamespace(use_dflash_proposal_attention=True),
        dp_context=(DpExecutionContext((4, 4), (True, True)) if graph else None),
    )

    with torch.no_grad():
        if graph:
            pipeline.warmup(inputs)
        output = pipeline.execute(inputs)

    assert output.draft_proposal is not None
    expected_requests = 0 if graph else 1
    assert output.draft_proposal.token_ids.shape == (expected_requests, 3)
    assert model.lm_head.rows == ([3, 3] if graph else [3])


@pytest.mark.parametrize("dummy", [True, False])
def test_unsampled_eager_call_still_runs_the_decoder_pipeline(dummy: bool) -> None:
    model = _Model()
    inputs = _inputs(1)
    inputs = replace(inputs, input_batch=replace(inputs.input_batch, is_dummy=dummy, sampling=None))
    pipeline = _pipeline(model)
    with torch.no_grad():
        output = pipeline.execute(inputs)
        torch.testing.assert_close(output, model.model(inputs.input_ids, inputs.positions))
    assert model.lm_head.rows
    assert pipeline.proposal_runner.execution_mode is None


@pytest.mark.parametrize("dummy", [True, False])
def test_unsampled_graph_warmup_keeps_head_for_later_proposals(dummy: bool) -> None:
    model = _Model()
    pipeline = _pipeline(model, graph=True)
    inputs = _inputs(4)
    warmup = replace(inputs, input_batch=replace(inputs.input_batch, is_dummy=dummy, sampling=None))
    with torch.no_grad():
        pipeline.warmup(warmup)
        assert bool(model.lm_head.rows)
        current = _inputs(3, offset=2)
        pipeline.warmup(current)
        output = pipeline.execute(current)
        assert output.draft_proposal is not None
        torch.testing.assert_close(
            output.draft_proposal.token_ids[: current.input_batch.num_reqs],
            _reference(model, current),
        )


def test_idle_batch_skips_proposal_without_cross_rank_coordination() -> None:
    pipeline = _pipeline(_Model(), graph=True)
    inputs = _inputs(1)
    inputs = replace(inputs, input_batch=replace(inputs.input_batch, sampling=None, is_dummy=True))
    with torch.no_grad():
        assert isinstance(pipeline.execute(inputs), torch.Tensor)
    assert pipeline.proposal_runner.execution_mode is None


def test_decoder_stage_keeps_shared_model_alive_after_external_reference_drops() -> None:
    import gc

    model = _Model()
    pipeline = _pipeline(model)
    expected = _reference(model, _inputs())
    del model
    gc.collect()
    output = pipeline.execute(_inputs())
    torch.testing.assert_close(output.draft_proposal.token_ids, expected)


def test_invalid_query_and_sampling_modes_are_rejected() -> None:
    pipeline = _pipeline(_Model())
    with pytest.raises(ValueError, match="complete query blocks"):
        pipeline.execute(_inputs(width=3))
    for probabilities, greedy in ((True, True), (False, False)):
        inputs = _inputs()
        inputs.input_batch.sampling.return_draft_logits = probabilities
        inputs.input_batch.sampling.is_unconstrained_greedy = greedy
        with torch.no_grad(), pytest.raises(ValueError, match="unconstrained greedy|draft logits"):
            pipeline.execute(inputs)


def _dense_reference(model: DFlashQwen3ForCausalLM, inputs: ModelInput) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent single-layer, no-history reference for the real-model smoke case."""
    backbone = model.model
    layer = backbone.layers[0]
    attention = layer.self_attn

    def normalize(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + model.cfg.rms_norm_eps) * weight

    hidden = torch.nn.functional.embedding(inputs.input_ids, backbone.embed_tokens.weight)
    normalized = normalize(hidden, layer.input_layernorm.weight)
    qkv = torch.nn.functional.linear(normalized, attention.qkv_proj.weight)
    q, k, v = qkv.split((4, 4, 4), dim=-1)
    q = normalize(q, attention.q_norm.weight)
    k = normalize(k, attention.k_norm.weight)
    half_cos, half_sin = backbone.rotary.cos_sin_cache[inputs.positions].chunk(2, -1)
    cos, sin = torch.cat((half_cos, half_cos), -1), torch.cat((half_sin, half_sin), -1)

    def rotate(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, -1)
        return value * cos + torch.cat((-second, first), -1) * sin

    q, k = rotate(q).view(2, 4, 4), rotate(k).view(2, 4, 4)
    scores = torch.bmm(q, k.transpose(1, 2)) * 0.5
    attended = torch.bmm(scores.softmax(-1), v.view(2, 4, 4)).view(8, 4)
    residual = hidden + torch.nn.functional.linear(attended, attention.o_proj.weight)
    normalized = normalize(residual, layer.post_attention_layernorm.weight)
    gate, up = torch.nn.functional.linear(normalized, layer.mlp.gate_up_proj.weight).chunk(2, -1)
    mlp = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, layer.mlp.down_proj.weight)
    hidden = normalize(residual + mlp, backbone.norm.weight)
    proposal_hidden = hidden.view(2, 4, 4)[:, 1:].reshape(6, 4)
    return torch.nn.functional.linear(proposal_hidden, model.get_lm_head().weight), hidden


def test_pipeline_factory_is_the_only_model_to_pipeline_composition_boundary() -> None:
    import inspect

    from xllm.python_v2.platforms.npu.pipelines.dflash_pipeline import DFlashExecutionPipeline
    from xllm.python_v2.registry import get_pipeline_registration
    from xllm.python_v2.runtime import initialize_runtime

    initialize_runtime("npu")
    registration = get_pipeline_registration("npu", "qwen3_dflash")
    assert registration.pipeline_factory is create_dflash_pipeline
    assert registration.metadata_builder_classes == ()
    parameters = inspect.signature(DFlashExecutionPipeline.__init__).parameters
    assert "model" not in parameters
    assert {"decoder_stage", "proposal_stage"} <= set(parameters)
    assert not hasattr(DFlashQwen3ForCausalLM, "create_execution_pipeline")


@pytest.mark.parametrize("model_type", ["qwen3_dflash", "DFlashDraftModel", "DFlashQwen3Model"])
def test_dflash_registry_exposes_platform_sampling_builder(
    model_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.model_executor.executor import ModelExecutor
    from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView

    config = {
        "model_type": model_type,
        "device": "cpu",
        "dtype": "float32",
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 8,
        "max_position_embeddings": 16,
        "vocab_size": 11,
        "draft_query_width": 4,
    }
    executor = ModelExecutor.from_config(config)
    model = executor.model
    model.model.embed_tokens = nn.Embedding(11, 4)
    model.model.lm_head = nn.Linear(4, 11, bias=False)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    caches = [
        LayerCache(
            key=torch.zeros(4, 4, 1, 4),
            value=torch.zeros(4, 4, 1, 4),
        )
    ]
    executor.bind_kv_caches(caches)
    assert executor.pipeline.proposal_runner.metadata_builders == ()
    inputs = _inputs(requests=2)
    metadata = AttentionMetadataView(
        slot_mapping=torch.arange(8, dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4, 4], dtype=torch.int32),
    )
    inputs = replace(inputs, metadata=metadata)

    def dense_attention(
        self: PagedFIAKernel,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: object,
    ) -> torch.Tensor:
        del self
        graph_metadata = get_execution_context(PlannedPagedAttentionMetadata)
        assert graph_metadata is not None
        PagedFIAKernel().write_planned_kv_cache(k, v, layer, graph_metadata)
        width = graph_metadata.query_width
        num_requests = q.shape[0] // width
        query = q.view(num_requests, width, layer.num_heads, layer.head_dim)
        key = k.view(num_requests, width, layer.num_kv_heads, layer.head_dim)
        value = v.view(num_requests, width, layer.num_kv_heads, layer.head_dim)
        repeats = layer.num_heads // layer.num_kv_heads
        key = key.repeat_interleave(repeats, dim=2)
        value = value.repeat_interleave(repeats, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", query, key) * layer.scale
        output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), value)
        return output.reshape(q.shape[0], layer.num_heads * layer.head_dim)

    monkeypatch.setattr(PagedFIAKernel, "execute", dense_attention)
    with torch.no_grad():
        expected_logits, expected_hidden = _dense_reference(model, inputs)
        decoder_output = executor.pipeline.decoder_runner.execute(inputs)
        assert isinstance(decoder_output, DraftDecoderOutput)
        assert decoder_output.proposal_logits is not None
        torch.testing.assert_close(decoder_output.proposal_logits, expected_logits)
        torch.testing.assert_close(decoder_output.hidden_states, expected_hidden)
        output = executor.execute_model(inputs)
        torch.testing.assert_close(output.draft_proposal.token_ids, expected_logits.argmax(-1).view(2, 3))
    assert output.draft_proposal.token_ids.shape == (2, 3)
    assert output.draft_proposal.draft_probs is None
    assert torch.isfinite(caches[0].key).all()
    assert torch.count_nonzero(caches[0].key[:2]) > 0
