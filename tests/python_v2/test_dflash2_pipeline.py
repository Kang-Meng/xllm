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

from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import import_module

import pytest
import torch

from scripts.logger import logger
from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.execution_pipeline import PipelineBuildContext
from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import ModelOutput, StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.npu.execution_metadatas.dflash2_candidate_metadata import (
    DFlash2CandidateMetadataBuilder,
)
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.npu.models.speculative.qwen3_dflash2 import (
    DFlash2Qwen3Config,
    DFlash2Qwen3ForCausalLM,
)
from xllm.python_v2.platforms.npu.ops.cache import LayerCache
from xllm.python_v2.platforms.npu.pipelines.dflash2_pipeline import (
    DFlash2DecoderStage,
    DFlash2ExecutionPipeline,
    create_dflash2_pipeline,
)
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory
from xllm.python_v2.registry import get_pipeline_registration
from xllm.python_v2.runtime import initialize_runtime


@dataclass
class _SamplingInput:
    return_draft_logits: bool = False
    is_unconstrained_greedy: bool = True


class _DraftModel:
    draft_query_width = 4
    vocab_size = 11
    dtype = torch.float32

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        self.calls.append("backbone")
        return torch.stack(
            (input_ids.float(), positions.float(), input_ids.float() + 1, positions.float() + 1),
            dim=-1,
        )

    def compute_dflash2_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        self.calls.append("logits")
        return torch.nn.functional.one_hot(hidden[:, 0].long() % self.vocab_size, self.vocab_size).float()

    def dflash2_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls.append("selector")
        values, candidate_ids = torch.topk(unary_logits, k=2, dim=-1)
        edge_logits = values.unsqueeze(-2).expand(-1, -1, 2, -1)
        return candidate_ids, edge_logits

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return False


def _inputs() -> ModelInput:
    tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    positions = torch.arange(tokens.numel())
    sampling = _SamplingInput()
    batch = InputBatch(
        input_ids=tokens,
        positions=positions,
        num_reqs=2,
        num_tokens=tokens.numel(),
        num_scheduled_tokens=(4, 4),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, 4, 8),
        is_prefilling=(False, False),
        num_tokens_after_padding=tokens.numel(),
        sampling=sampling,
    )
    return ModelInput(tokens, positions, batch)


class _CpuCapturedGraph:
    def replay(self) -> None:
        return None


def _pipeline(
    model: _DraftModel,
    capture: Callable[[Callable[[], StageOutput]], tuple[_CpuCapturedGraph, StageOutput]] | None = None,
    *,
    graph_capture_sizes: tuple[int, ...] = (),
    platform: str = "npu",
    decoder_builders: tuple[ExecutionMetadataBuilder, ...] = (),
) -> DFlash2ExecutionPipeline:
    candidate_module = import_module(
        f"xllm.python_v2.platforms.{platform}.execution_metadatas.dflash2_candidate_metadata"
    )
    pipeline_module = import_module(f"xllm.python_v2.platforms.{platform}.pipelines.dflash2_pipeline")
    factory_module = import_module(f"xllm.python_v2.platforms.{platform}.runners.factory")
    factory = getattr(factory_module, "NpuRunnerBackendFactory" if platform == "npu" else "MusaRunnerBackendFactory")
    candidate_builder = candidate_module.DFlash2CandidateMetadataBuilder(4, 2)
    return pipeline_module.create_dflash2_pipeline(
        PipelineBuildContext(
            config={"draft_query_width": 4, "dflash2_selector_top_k": 2},
            models={"draft": model},
            model_builders={"draft": decoder_builders},
            pipeline_builders=(candidate_builder,),
            runner_config=RunnerConfig(
                torch.device("cpu"),
                model_config={"is_draft_engine": True},
                enable_graph=capture is not None,
                max_seqs_per_batch=4,
                graph_capture_sizes=graph_capture_sizes,
            ),
            backend_factory=factory(capture),
        )
    )


def test_dflash2_pipeline_maps_capture_buckets_to_proposal_width() -> None:
    def capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
        return _CpuCapturedGraph(), forward()

    pipeline = _pipeline(_DraftModel(), capture, graph_capture_sizes=(4, 8))

    assert pipeline.decoder_runner.config.query_width == 4
    assert pipeline.decoder_runner.config.graph_capture_sizes == (4, 8)
    assert pipeline.proposal_runner.config.query_width == 3
    assert pipeline.proposal_runner.config.graph_capture_sizes == (3, 6)


def test_dflash2_pipeline_selects_one_candidate_path_per_request() -> None:
    model = _DraftModel()
    output = _pipeline(model).execute(_inputs())

    assert isinstance(output, ModelOutput)
    assert output.draft_proposal is not None
    assert output.draft_proposal.token_ids.shape == (2, 3)
    assert output.draft_proposal.draft_probs is None
    assert model.calls == ["backbone", "logits", "selector"]


def test_dflash2_warmup_materializes_proposal_before_target_verification() -> None:
    def capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
        output = forward()
        assert isinstance(output, ModelOutput) and output.draft_proposal is not None
        output.draft_proposal.token_ids.fill_(-1)

        class DeferredGraph(_CpuCapturedGraph):
            def replay(self) -> None:
                value = forward()
                assert isinstance(value, ModelOutput) and value.draft_proposal is not None
                output.draft_proposal.token_ids.copy_(value.draft_proposal.token_ids)

        return DeferredGraph(), output

    pipeline = _pipeline(_DraftModel(), capture, graph_capture_sizes=(8,), platform="musa")
    inputs = _inputs()
    for offset in (0, 1):
        tokens = inputs.input_ids + offset
        current = replace(inputs, input_ids=tokens, input_batch=replace(inputs.input_batch, input_ids=tokens))
        expected = _pipeline(_DraftModel(), platform="musa").execute(current)
        actual = pipeline.warmup_one(current)
        assert isinstance(actual, ModelOutput) and actual.draft_proposal is not None
        torch.testing.assert_close(actual.draft_proposal.token_ids, expected.draft_proposal.token_ids)


def test_dflash2_dflash2_candidate_metadata_keeps_addresses_and_resets_padding() -> None:
    builder = DFlash2CandidateMetadataBuilder(4, 2)
    inputs = _inputs()
    candidates = torch.arange(12).view(6, 2)
    batch = replace(
        inputs.input_batch,
        input_ids=torch.zeros(18, dtype=torch.int64),
        positions=torch.zeros(18, dtype=torch.int64),
        num_tokens=6,
        num_scheduled_tokens=(3, 3),
        query_start_loc=(0, 3, 6),
        num_tokens_after_padding=18,
        hidden_states=candidates,
    )
    persistent = builder.allocate_persistent(batch, inputs.metadata)
    address = persistent.candidate_ids.data_ptr()
    current = batch

    builder.update_persistent(persistent, current, inputs.metadata)

    torch.testing.assert_close(persistent.candidate_ids[:6], candidates)
    assert torch.count_nonzero(persistent.candidate_ids[6:]) == 0
    assert persistent.candidate_ids.data_ptr() == address


def test_dflash2_rejects_non_greedy_draft_sampling() -> None:
    inputs = _inputs()
    inputs.input_batch.sampling.is_unconstrained_greedy = False
    with torch.no_grad(), pytest.raises(ValueError, match="unconstrained greedy"):
        _pipeline(_DraftModel()).execute(inputs)

    inputs = _inputs()
    inputs.input_batch.sampling.return_draft_logits = True
    with torch.no_grad(), pytest.raises(ValueError, match="draft logits"):
        _pipeline(_DraftModel()).execute(inputs)


@pytest.mark.parametrize("platform", ("npu", "musa"))
def test_dflash2_decoder_graph_requirement_matches_platform_policy(platform: str) -> None:
    model = _DraftModel()

    def capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
        return _CpuCapturedGraph(), forward()

    pipeline = _pipeline(model, capture, graph_capture_sizes=(16,), platform=platform)
    pipeline.warmup(_inputs())
    pipeline.validate_graph_capture()
    output = pipeline.execute(_inputs())

    assert isinstance(output, ModelOutput)
    assert pipeline.decoder_runner.execution_mode == "eager"
    assert pipeline.proposal_runner.execution_mode == "graph"
    assert output.draft_proposal.token_ids.shape == (2, 3)


def test_dflash2_validates_capture_coverage_after_graph_warmup() -> None:
    def capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
        return _CpuCapturedGraph(), forward()

    pipeline = _pipeline(_DraftModel(), capture, graph_capture_sizes=(8, 16), platform="musa")
    pipeline.warmup_one(_inputs())
    assert pipeline.decoder_runner.execution_mode == "eager"
    with pytest.raises(RuntimeError, match=r"missing=\[12\] captured=\[6\]"):
        pipeline.validate_graph_capture()


def test_dflash2_rejects_non_draft_blocks_before_attention_routing() -> None:
    metadata_module = import_module("xllm.python_v2.platforms.musa.attention_metadata_view")
    model = _DraftModel()
    pipeline = _pipeline(model, platform="musa")
    inputs = _inputs()
    metadata = metadata_module.AttentionMetadataView(
        slot_mapping=torch.arange(8, dtype=torch.int32), block_table=None, kv_seq_lens=None
    )
    inputs = replace(inputs, metadata=metadata)
    uneven = replace(
        inputs, input_batch=replace(inputs.input_batch, num_scheduled_tokens=(3, 5), query_start_loc=(0, 3, 8))
    )
    with pytest.raises(ValueError, match="one complete query block per request"):
        pipeline.execute(uneven)
    with pytest.raises(ValueError, match="target verification metadata"):
        pipeline.execute(replace(inputs, metadata=replace(metadata, is_spec_verify=True)))
    assert model.calls == []
    assert not metadata.use_dflash_proposal_attention


def test_dflash2_graph_trims_decoder_blocks_marked_as_chunked_prefill() -> None:
    metadata_module = import_module("xllm.python_v2.platforms.musa.attention_metadata_view")
    planned_module = import_module("xllm.python_v2.platforms.musa.execution_metadatas.planned_paged_attention_metadata")
    cache_module = import_module("xllm.python_v2.platforms.musa.ops.cache")

    class GraphDraftModel(_DraftModel):
        def can_execute_graph(self, inputs: ModelInput) -> bool:
            return bool(inputs.metadata.use_dflash_proposal_attention)

    def capture(forward: Callable[[], StageOutput]) -> tuple[_CpuCapturedGraph, StageOutput]:
        return _CpuCapturedGraph(), forward()

    builder = planned_module.PlannedPagedAttentionMetadataBuilder.from_config(_dflash2_config())
    builder.bind_kv_caches(
        [
            cache_module.LayerCache(
                key=torch.zeros(4, 4, 1, 4, dtype=torch.bfloat16),
                value=torch.zeros(4, 4, 1, 4, dtype=torch.bfloat16),
            )
        ]
    )
    pipeline = _pipeline(
        GraphDraftModel(), capture, graph_capture_sizes=(16,), platform="musa", decoder_builders=(builder,)
    )
    inputs = _inputs()
    inputs = replace(
        inputs,
        input_batch=replace(inputs.input_batch, is_prefilling=(True, True)),
        metadata=metadata_module.AttentionMetadataView(
            slot_mapping=torch.arange(8, dtype=torch.int32),
            block_table=torch.tensor([[0], [1]], dtype=torch.int32),
            kv_seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            is_chunked_prefill=True,
        ),
    )
    pipeline.warmup(inputs)
    output = pipeline.execute(inputs)
    assert output.draft_proposal.token_ids.shape == (2, 3)
    assert pipeline.decoder_runner.execution_mode == "graph"
    assert pipeline.proposal_runner.execution_mode == "graph"
    assert not inputs.metadata.use_dflash_proposal_attention


def _dflash2_config() -> dict[str, object]:
    return {
        "device": "cpu",
        "dtype": "float32",
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 8,
        "max_position_embeddings": 16,
        "vocab_size": 8,
        "use_sliding_window": True,
        "sliding_window": 8,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "dflash_config": {
            "block_size": 4,
            "conv_group_size": 2,
            "conv_kernel_size": 2,
            "selector_rank": 2,
            "selector_top_k": 2,
        },
    }


def test_dflash2_config_derives_block_size_from_runtime_width() -> None:
    config = _dflash2_config()
    config.pop("dflash_config")
    config.update(
        {
            "model_type": "DFlash2DraftModel",
            "is_draft_engine": True,
            "num_speculative_tokens": 7,
            "dflash2_conv_group_size": 2,
            "dflash2_conv_kernel_size": 2,
            "dflash2_selector_rank": 2,
            "dflash2_selector_top_k": 2,
        }
    )

    parsed = DFlash2Qwen3Config.from_dict(config)
    parsed.validate()
    assert parsed.dflash2_block_size == 8


@pytest.mark.parametrize("top_k", (32, 64))
def test_dflash2_config_warns_for_unfused_selector(top_k: int, caplog: pytest.LogCaptureFixture) -> None:
    model_module = import_module("xllm.python_v2.platforms.musa.models.speculative.qwen3_dflash2")
    config = _dflash2_config()
    config["vocab_size"] = 64
    config["dflash_config"]["selector_top_k"] = top_k
    parsed = model_module.DFlash2Qwen3Config.from_dict(config)
    logger.addHandler(caplog.handler)
    try:
        parsed.validate()
    finally:
        logger.removeHandler(caplog.handler)

    if top_k > 32:
        assert len(caplog.records) == 1
        assert "selector_top_k=64" in caplog.text
        assert "iterative PyTorch path" in caplog.text
    else:
        assert not caplog.records


@pytest.mark.parametrize("platform", ("npu", "musa"))
def test_dflash2_registration_builds_nested_checkpoint_config(platform: str) -> None:
    initialize_runtime(platform)
    registration = get_pipeline_registration(platform, "DFlash2DraftModel")
    pipeline_module = import_module(f"xllm.python_v2.platforms.{platform}.pipelines.dflash2_pipeline")
    planned_module = import_module(
        f"xllm.python_v2.platforms.{platform}.execution_metadatas.planned_paged_attention_metadata"
    )
    candidate_module = import_module(
        f"xllm.python_v2.platforms.{platform}.execution_metadatas.dflash2_candidate_metadata"
    )
    assert registration.pipeline_factory is pipeline_module.create_dflash2_pipeline
    assert planned_module.PlannedPagedAttentionMetadataBuilder in registration.models[0].metadata_builder_classes
    assert candidate_module.DFlash2CandidateMetadataBuilder in registration.metadata_builder_classes

    executor = ModelExecutor.from_config(
        {"model_type": "DFlash2DraftModel", "full_attention_interval": 0, **_dflash2_config()}, platform=platform
    )
    assert isinstance(executor.pipeline, pipeline_module.DFlash2ExecutionPipeline)
    model = executor.models["draft"]
    assert model.draft_query_width == 4
    assert model.model.layers[0].self_attn.attention_window == (7, 3)
    assert not model.model.layers[0].self_attn.causal


def test_dflash2_decoder_stage_skips_empty_dp_dummy_rows() -> None:
    model = _DraftModel()
    stage = DFlash2DecoderStage(model)

    output = stage(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))

    assert output.hidden_states.shape == (0, 0)
    assert model.calls == []


def test_dflash2_decoder_stage_derives_query_blocks_from_padded_rows() -> None:
    model = _DraftModel()
    stage = DFlash2DecoderStage(model)
    input_ids = torch.arange(16)
    positions = torch.arange(16)

    output = stage(input_ids, positions)

    assert output.hidden_states.shape == (16, 4)
    assert output.candidates is not None
    assert output.candidates.token_ids.shape == (4, 3, 2)
    assert output.candidates.edge_logits.shape == (4, 3, 2, 2)
    assert model.calls == ["backbone", "logits", "selector"]


def test_dflash2_planned_attention_accepts_empty_dp_dummy_slots() -> None:
    builder = PlannedPagedAttentionMetadataBuilder.from_config(_dflash2_config())
    builder.bind_kv_caches([LayerCache(key=torch.zeros(4, 4, 1, 4), value=torch.zeros(4, 4, 1, 4))])
    batch = InputBatch(
        input_ids=torch.zeros(4, dtype=torch.int64),
        positions=torch.zeros(4, dtype=torch.int64),
        num_reqs=0,
        num_tokens=4,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        num_tokens_after_padding=4,
        is_dummy=True,
    )
    metadata = AttentionMetadataView(
        slot_mapping=torch.zeros(4, dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        kv_seq_lens=torch.tensor([4], dtype=torch.int32),
        kv_seq_lens_host_values=(4,),
        slot_mapping_host_values=(0, 0, 0, 0),
        block_table_host_values=((0,),),
    )

    planned = builder.build(batch, metadata)

    assert planned.plan.requests == ()


@pytest.mark.parametrize("platform", ["npu", "musa"])
def test_dflash2_loads_convolution_and_selector_weights(platform: str) -> None:
    config = _dflash2_config()
    config["layer_types"] = ["sliding_attention"]
    model_module = import_module(f"xllm.python_v2.platforms.{platform}.models.speculative.qwen3_dflash2")
    model = model_module.DFlash2Qwen3ForCausalLM(config)
    base_kernel = torch.zeros((2, 2, 4))
    base_kernel[0, 0].fill_(1)
    base_kernel[1, 0].fill_(1)
    base_kernel[1, 1].fill_(2)
    tensors = {
        "fc.weight": torch.ones((4, 4)),
        "hidden_norm.weight": torch.ones(4),
        "layers.0.attention_conv.base_kernel": base_kernel.clone(),
        "layers.0.attention_conv.kernel_projection.weight": torch.zeros((8, 4)),
        "layers.0.input_layernorm.weight": torch.ones(4),
        "layers.0.mlp.down_proj.weight": torch.zeros((4, 8)),
        "layers.0.mlp.gate_proj.weight": torch.zeros((8, 4)),
        "layers.0.mlp.up_proj.weight": torch.zeros((8, 4)),
        "layers.0.mlp_conv.base_kernel": base_kernel.clone(),
        "layers.0.mlp_conv.kernel_projection.weight": torch.zeros((8, 4)),
        "layers.0.post_attention_layernorm.weight": torch.ones(4),
        "layers.0.self_attn.k_norm.weight": torch.ones(4),
        "layers.0.self_attn.k_proj.weight": torch.zeros((4, 4)),
        "layers.0.self_attn.o_proj.weight": torch.zeros((4, 4)),
        "layers.0.self_attn.q_norm.weight": torch.ones(4),
        "layers.0.self_attn.q_proj.weight": torch.zeros((4, 4)),
        "layers.0.self_attn.v_proj.weight": torch.zeros((4, 4)),
        "candidate_selector.hidden_projection.weight": torch.arange(8, dtype=torch.float32).view(2, 4),
        "candidate_selector.predecessor_codebook": torch.arange(16, dtype=torch.float32).view(8, 2),
        "candidate_selector.successor_codebook": torch.arange(16, 32, dtype=torch.float32).view(8, 2),
        "norm.weight": torch.ones(4),
    }

    model.load_weights([tensors])

    conv = model.model.layers[0].attention_conv
    hidden = torch.arange(16, dtype=torch.float32).view(4, 4) + 1
    convolution_input, _ = conv.prepare(hidden)
    torch.testing.assert_close(convolution_input, hidden)
    expected = hidden.clone()
    expected[1:] += 2 * hidden[:-1]
    torch.testing.assert_close(conv.finish(hidden, torch.zeros((4, 2, 2))), expected)
    torch.testing.assert_close(
        model.model.candidate_selector.successor_codebook,
        tensors["candidate_selector.successor_codebook"],
    )
