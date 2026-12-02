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

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from tests.python_v2.test_dflash_pipeline import _capture
from xllm.python_v2.model_executor.execution_pipeline import PipelineBuildContext
from xllm.python_v2.model_executor.executor import ModelExecutor
from xllm.python_v2.model_executor.graph_warmup import GraphWarmupPlan
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.npu.execution_metadatas.dspark_proposal_hidden_state_metadata import (
    DSparkProposalHiddenStateMetadataBuilder,
)
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.npu.models.speculative.qwen3_dspark import Qwen3DSparkForCausalLM
from xllm.python_v2.platforms.npu.pipelines.dspark_pipeline import (
    DSparkDecoderStage,
    DSparkExecutionPipeline,
    DSparkProposalStage,
    create_dspark_pipeline,
)
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory
from xllm.python_v2.registry import get_pipeline_registration
from xllm.python_v2.runtime import initialize_runtime


@dataclass
class _SamplingInput:
    return_draft_logits: bool = False
    return_confidence: bool = True
    is_unconstrained_greedy: bool = True


class _DraftModel:
    query_width = 3
    vocab_size = 7

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        self.calls.append("backbone")
        return torch.stack((input_ids.float(), positions.float()), dim=-1)

    def compute_dspark_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        self.calls.append("logits")
        return torch.nn.functional.one_hot(hidden[..., 0].long() % self.vocab_size, self.vocab_size).float()

    def markov_bias(self, previous_tokens: torch.Tensor) -> torch.Tensor:
        self.calls.append("markov")
        preferred = (previous_tokens + 1) % self.vocab_size
        return torch.nn.functional.one_hot(preferred, self.vocab_size).float() * 4

    def confidence_probs(self, hidden: torch.Tensor, previous_tokens: torch.Tensor | None) -> torch.Tensor:
        self.calls.append("confidence")
        return torch.sigmoid(hidden[..., 0] + previous_tokens)

    def map_draft_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return token_ids

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return False

    def can_execute_proposal_graph(self, inputs: ModelInput) -> bool:
        return True


def _inputs(width: int = 3, requests: int = 2) -> ModelInput:
    tokens = torch.arange(requests * width, dtype=torch.int64)
    positions = torch.arange(tokens.numel())
    sampling = _SamplingInput()
    batch = InputBatch(
        input_ids=tokens,
        positions=positions,
        num_reqs=requests,
        num_tokens=tokens.numel(),
        num_tokens_after_padding=tokens.numel(),
        num_scheduled_tokens=(width,) * requests,
        num_computed_tokens=(0,) * requests,
        query_start_loc=tuple(index * width for index in range(requests + 1)),
        is_prefilling=(False,) * requests,
        is_padding=None,
        is_dummy=False,
        sampling=sampling,
    )
    return ModelInput(tokens, positions, batch)


def _pipeline(model: _DraftModel, *, graph_capture_sizes: tuple[int, ...] = ()) -> DSparkExecutionPipeline:
    return create_dspark_pipeline(
        PipelineBuildContext(
            config={"draft_query_width": model.query_width},
            models={"draft": model},
            model_builders={"draft": ()},
            pipeline_builders=(DSparkProposalHiddenStateMetadataBuilder(),),
            runner_config=RunnerConfig(
                torch.device("cpu"),
                enable_graph=bool(graph_capture_sizes),
                max_seqs_per_batch=4,
                graph_capture_sizes=graph_capture_sizes,
            ),
            backend_factory=NpuRunnerBackendFactory(_capture if graph_capture_sizes else None),
        )
    )


def test_dspark_pipeline_runs_markov_sampling_and_confidence() -> None:
    model = _DraftModel()
    output = _pipeline(model).execute(_inputs())

    assert output.draft_proposal is not None
    assert output.draft_proposal.token_ids.shape == (2, 3)
    assert output.draft_proposal.draft_probs is None
    assert output.draft_confidence_probs is not None
    assert output.draft_confidence_probs.shape == (2, 3)
    assert model.calls == ["backbone", "logits"] + ["markov"] * 3 + ["confidence"]


def test_dspark_proposal_graph_admits_confidence_without_draft_logits() -> None:
    model = _DraftModel()
    model.can_execute_proposal_graph = lambda inputs: True
    stage = DSparkProposalStage(model)
    inputs = _inputs()
    inputs.input_batch.sampling.return_confidence = True

    assert stage.can_execute_graph(inputs)

    inputs.input_batch.sampling.return_draft_logits = True
    assert not stage.can_execute_graph(inputs)


def test_dspark_rejects_non_greedy_draft_sampling() -> None:
    inputs = _inputs()
    inputs.input_batch.sampling.is_unconstrained_greedy = False
    with torch.no_grad(), pytest.raises(ValueError, match="unconstrained greedy"):
        _pipeline(_DraftModel()).execute(inputs)


def test_dspark_decoder_stage_skips_empty_dp_dummy_rows() -> None:
    model = _DraftModel()
    stage = DSparkDecoderStage(model)

    output = stage(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))

    assert output.token_logits is not None
    assert output.token_logits.shape == (0, model.vocab_size)
    assert output.hidden_states.shape == (0, 0)
    assert model.calls == []


def test_dspark_graph_warmup_is_owned_by_proposal_runner() -> None:
    model = _DraftModel()
    pipeline = _pipeline(model, graph_capture_sizes=(6, 12))

    pipeline.warmup_one(_inputs(width=3, requests=2))
    pipeline.warmup_one(_inputs(width=3, requests=4))
    pipeline.validate_graph_capture()

    assert pipeline.decoder_runner.execution_mode == "eager"
    assert pipeline.decoder_runner.last_graph_rows is None
    assert pipeline.proposal_runner.graph_runner is not None
    assert pipeline.proposal_runner.graph_runner.captured_token_capacities == (6, 12)
    assert pipeline.proposal_runner.last_graph_rows == 12


def test_dspark_graph_warmup_returns_none_for_unmapped_capacity() -> None:
    model = _DraftModel()
    stage = DSparkProposalStage(model)
    plan = GraphWarmupPlan.from_token_rows((6, 12), query_width=3, max_requests=4)
    inputs = _inputs(width=1, requests=13)
    inputs = replace(
        inputs,
        input_embedding=torch.zeros((13, model.vocab_size)),
        input_batch=replace(inputs.input_batch, hidden_states=torch.zeros((13, 2))),
    )

    assert stage.graph_warmup_input(inputs, plan) is None


def test_dspark_registration_exposes_pipeline_owned_metadata() -> None:
    initialize_runtime("npu")
    registration = get_pipeline_registration("npu", "DSparkDraftModel")

    assert registration.pipeline_factory is create_dspark_pipeline
    assert registration.models[0].model_class.__name__ == "Qwen3DSparkForCausalLM"
    assert PlannedPagedAttentionMetadataBuilder in registration.models[0].metadata_builder_classes
    assert DSparkProposalHiddenStateMetadataBuilder in registration.metadata_builder_classes


def test_dspark_draft_executor_builds_from_registration() -> None:
    initialize_runtime("npu")
    executor = ModelExecutor.from_config(
        {
            "model_type": "DSparkDraftModel",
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
            "draft_vocab_size": 4,
            "markov_rank": 2,
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "draft_query_width": 3,
            "tp_size": 1,
            "tp_rank": 0,
            "dp_size": 1,
            "dp_rank": 0,
        }
    )

    assert isinstance(executor.pipeline, DSparkExecutionPipeline)
    assert executor.models["draft"].draft_vocab_size == 4


def test_qwen3_dspark_reads_checkpoint_nested_config_and_block_size() -> None:
    config = {
        "device": "cpu",
        "dtype": "float32",
        "block_size": 16,
        "transformer_layer_config": {
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 8,
            "max_position_embeddings": 16,
            "vocab_size": 8,
            "layer_types": ["full_attention"],
        },
        "draft_vocab_size": 4,
        "markov_rank": 2,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
    }

    attention_builder = PlannedPagedAttentionMetadataBuilder.from_config(config)
    model = Qwen3DSparkForCausalLM(config)

    assert isinstance(attention_builder, PlannedPagedAttentionMetadataBuilder)
    assert model.query_width == 16


def test_qwen3_dspark_facade_exposes_vocabulary_sharing_contract() -> None:
    config = {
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
        "draft_vocab_size": 4,
        "markov_rank": 2,
        "draft_query_width": 3,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "layer_types": ["full_attention"],
    }
    lm_head = torch.nn.Linear(4, 8, bias=False)
    embed_tokens = torch.nn.Embedding(8, 4)
    source = SimpleNamespace(get_lm_head=lambda: lm_head, get_token_embedding=lambda: embed_tokens)
    model = Qwen3DSparkForCausalLM(config)

    model.share_lm_head(source)
    model.share_embed_tokens(source)

    assert model.get_lm_head() is lm_head
    assert model.get_token_embedding() is embed_tokens
    assert model.can_execute_proposal_graph(_inputs())


def test_qwen3_dspark_loads_reduced_vocab_heads_and_markov_map() -> None:
    config = {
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
        "draft_vocab_size": 4,
        "markov_rank": 2,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "draft_query_width": 3,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "layer_types": ["full_attention"],
    }
    model = Qwen3DSparkForCausalLM(config)
    tensors = {
        "model.embed_tokens.weight": torch.zeros(8, 4),
        "model.layers.0.input_layernorm.weight": torch.ones(4),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(4),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.k_proj.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.v_proj.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(4),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(4),
        "model.layers.0.mlp.gate_proj.weight": torch.zeros(8, 4),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(8, 4),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(4, 8),
        "model.norm.weight": torch.ones(4),
        "fc.weight": torch.zeros(4, 4),
        "hidden_norm.weight": torch.ones(4),
        "lm_head.weight": torch.arange(16, dtype=torch.float32).view(4, 4),
        "markov_head.markov_w1.weight": torch.arange(16, dtype=torch.float32).view(8, 2),
        "markov_head.markov_w2.weight": torch.arange(8, dtype=torch.float32).view(4, 2),
        "confidence_head.proj.weight": torch.arange(6, dtype=torch.float32).view(1, 6),
        "confidence_head.proj.bias": torch.ones(1),
        "d2t": torch.tensor([0, 2, 4, 6], dtype=torch.long),
    }

    model.load_weights([tensors])

    assert model.get_lm_head() is not None
    assert model.get_lm_head().weight.shape == (4, 4)
    torch.testing.assert_close(model.model.hot_token_ids, torch.tensor([0, 3, 6, 9]))
    torch.testing.assert_close(
        model.model.markov_head.markov_w2.weight,
        tensors["markov_head.markov_w2.weight"],
    )
