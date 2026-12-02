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

"""Model-independent DSpark execution stages and pipeline composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Protocol, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, PipelineBuildContext
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.graph_warmup import GraphWarmupPlan
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import (
    DraftDecoderOutput,
    DraftProposal,
    ModelOutput,
    StageOutput,
)
from xllm.python_v2.model_executor.runner import RunnerBackendFactory, RunnerConfig
from xllm.python_v2.platforms.npu.execution_metadatas.dspark_proposal_hidden_state_metadata import (
    DSparkProposalHiddenStateMetadata,
    DSparkProposalHiddenStateMetadataBuilder,
)


class DSparkModelForCausalLM(Protocol):
    @property
    def query_width(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor: ...

    def compute_dspark_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def markov_bias(self, previous_tokens: torch.Tensor) -> torch.Tensor: ...

    def confidence_probs(self, hidden: torch.Tensor, previous_tokens: torch.Tensor | None) -> torch.Tensor: ...

    def map_draft_tokens(self, token_ids: torch.Tensor) -> torch.Tensor: ...

    def can_execute_graph(self, inputs: ModelInput) -> bool: ...

    def can_execute_proposal_graph(self, inputs: ModelInput) -> bool: ...


class DSparkDecoderStage(nn.Module):
    def __init__(self, model: DSparkModelForCausalLM) -> None:
        super().__init__()
        self._model = model

    @property
    def model(self) -> DSparkModelForCausalLM:
        return self._model

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return False

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> DraftDecoderOutput:
        if input_ids.numel() == 0:
            return DraftDecoderOutput(
                hidden_states=input_ids.new_empty((0, 0)),
                token_logits=input_ids.new_empty((0, self._model.vocab_size)),
            )
        hidden = self._model.run_backbone(input_ids, positions, input_embedding)
        return DraftDecoderOutput(
            hidden_states=hidden,
            token_logits=self._model.compute_dspark_logits(hidden),
        )


class DSparkProposalStage(nn.Module):
    def __init__(self, model: DSparkModelForCausalLM) -> None:
        super().__init__()
        self._model = model

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        return (
            sampling is not None
            and sampling.is_unconstrained_greedy
            and not sampling.return_draft_logits
            and self._model.can_execute_proposal_graph(inputs)
        )

    def graph_warmup_input(self, inputs: ModelInput, plan: GraphWarmupPlan | None) -> ModelInput | None:
        width = self._model.query_width
        if plan is not None and plan.query_width != width:
            raise ValueError("DSpark graph warmup width does not match the proposal model")
        sampling = inputs.input_batch.sampling
        input_embedding = inputs.input_embedding
        if sampling is None or input_embedding is None:
            raise ValueError("DSpark graph warmup requires sampling input and proposal logits")
        requests = inputs.input_batch.num_reqs
        if plan is not None:
            bucket = plan.bucket_for(inputs.input_batch.num_tokens_after_padding)
            if bucket is None:
                return None
        rows = requests * width
        input_ids = inputs.input_ids.new_zeros((rows,))
        positions = torch.arange(rows, device=inputs.positions.device, dtype=inputs.positions.dtype)
        logits = input_embedding.new_zeros((rows, *input_embedding.shape[1:]))
        hidden_states = inputs.input_batch.hidden_states
        warmup_hidden_states = (
            None if hidden_states is None else hidden_states.new_zeros((rows, *hidden_states.shape[1:]))
        )
        batch = InputBatch(
            input_ids=input_ids,
            positions=positions,
            num_reqs=requests,
            num_tokens=rows,
            num_scheduled_tokens=(width,) * requests,
            num_computed_tokens=(0,) * requests,
            query_start_loc=tuple(index * width for index in range(requests + 1)),
            is_prefilling=(False,) * requests,
            num_tokens_after_padding=rows,
            sampling=sampling,
            is_padding=None,
            hidden_states=warmup_hidden_states,
        )
        metadata = SimpleNamespace(
            use_dflash_proposal_attention=True,
            kv_seq_lens_host_values=(0,) * requests,
        )
        return replace(
            inputs,
            input_ids=input_ids,
            positions=positions,
            input_batch=batch,
            input_embedding=logits,
            metadata=metadata,
            layer_synchronizer=None,
            layer_load_context=None,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> ModelOutput:
        proposal = get_execution_context(DSparkProposalHiddenStateMetadata)
        if proposal is None or input_embedding is None:
            raise RuntimeError("DSpark proposal requires logits and proposal metadata")

        width = self._model.query_width
        num_sequences = input_ids.numel() // width
        logits = input_embedding.reshape(num_sequences, width, input_embedding.shape[-1])
        anchor_tokens = input_ids.reshape(num_sequences, width)[:, 0].long()
        previous_tokens = anchor_tokens
        sampled_steps: list[torch.Tensor] = []
        for token_index in range(width):
            step_logits = logits[:, token_index, :] + self._model.markov_bias(previous_tokens)
            sampled_tokens = step_logits.argmax(dim=-1)
            sampled_tokens = self._model.map_draft_tokens(sampled_tokens)
            sampled_steps.append(sampled_tokens)
            previous_tokens = sampled_tokens

        token_ids = torch.stack(sampled_steps, dim=1)
        confidence = None
        if proposal.hidden_states is not None:
            previous_matrix = torch.cat((anchor_tokens[:, None], token_ids[:, :-1]), dim=1)
            hidden = proposal.hidden_states.reshape(num_sequences, width, proposal.hidden_states.shape[-1])
            confidence = self._model.confidence_probs(hidden, previous_matrix)
        return ModelOutput(
            draft_proposal=DraftProposal(token_ids=token_ids),
            draft_confidence_probs=confidence,
        )


def _required_builder(
    builders: Sequence[ExecutionMetadataBuilder],
    builder_type: type[ExecutionMetadataBuilder],
) -> ExecutionMetadataBuilder:
    matches = tuple(builder for builder in builders if isinstance(builder, builder_type))
    if len(matches) != 1:
        raise ValueError(f"DSpark execution requires exactly one {builder_type.__name__}")
    return matches[0]


def create_dspark_pipeline(context: PipelineBuildContext) -> DSparkExecutionPipeline:
    model = cast(DSparkModelForCausalLM, context.models["draft"])
    proposal_builder = cast(
        DSparkProposalHiddenStateMetadataBuilder,
        _required_builder(context.pipeline_builders, DSparkProposalHiddenStateMetadataBuilder),
    )
    return DSparkExecutionPipeline(
        decoder_stage=DSparkDecoderStage(model),
        proposal_stage=DSparkProposalStage(model),
        decoder_builders=context.model_builders["draft"],
        proposal_builders=(proposal_builder,),
        runner_config=context.runner_config,
        backend_factory=context.backend_factory,
    )


class DSparkExecutionPipeline(ExecutionPipeline):
    def __init__(
        self,
        decoder_stage: DSparkDecoderStage,
        proposal_stage: DSparkProposalStage,
        decoder_builders: Sequence[ExecutionMetadataBuilder],
        proposal_builders: Sequence[ExecutionMetadataBuilder],
        runner_config: RunnerConfig,
        backend_factory: RunnerBackendFactory,
    ) -> None:
        super().__init__(runner_config, backend_factory)
        self._model = decoder_stage.model
        self.decoder_runner = self.register_runner(
            decoder_stage,
            decoder_builders,
            query_width=self._model.query_width,
        )
        self.proposal_runner = self.register_runner(
            proposal_stage,
            proposal_builders,
            query_width=self._model.query_width,
            graph_capture_sizes=(),
        )

    def execute(self, inputs: ModelInput) -> StageOutput:
        has_proposal = self._validate_inputs(inputs)
        output = cast(DraftDecoderOutput, self.decoder_runner.execute(inputs))
        if not isinstance(output, DraftDecoderOutput):
            raise TypeError("DSpark decoder must return hidden states and token logits")
        if not has_proposal:
            return output.hidden_states
        if output.token_logits is None:
            raise RuntimeError("DSpark decoder must return token logits for sampling")
        return self.proposal_runner.execute(self._proposal_inputs(inputs, output.token_logits, output.hidden_states))

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        has_proposal = self._validate_inputs(inputs)
        output = cast(DraftDecoderOutput, self.decoder_runner.warmup(inputs))
        if not isinstance(output, DraftDecoderOutput):
            raise TypeError("DSpark decoder must return hidden states and token logits")
        if has_proposal:
            if output.token_logits is None:
                raise RuntimeError("DSpark decoder must return token logits for sampling")
            return self.proposal_runner.warmup(self._proposal_inputs(inputs, output.token_logits, output.hidden_states))
        return output.hidden_states

    def _validate_inputs(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        has_proposal = sampling is not None
        if has_proposal and not sampling.is_unconstrained_greedy:
            raise ValueError("DSpark draft sampling supports only unconstrained greedy")
        if has_proposal and sampling.return_draft_logits:
            raise ValueError("DSpark draft sampling does not support draft logits")
        width = self._model.query_width
        if width <= 0:
            raise ValueError("DSpark query width must be positive")
        if inputs.input_ids.numel() % width:
            raise ValueError("DSpark input must contain complete query blocks")
        return has_proposal

    def _proposal_inputs(
        self,
        inputs: ModelInput,
        logits: torch.Tensor,
        hidden: torch.Tensor,
    ) -> ModelInput:
        batch = inputs.input_batch
        proposal_batch = replace(
            batch,
            hidden_states=hidden if batch.sampling.return_confidence else None,
        )
        return replace(
            inputs,
            input_embedding=logits,
            input_batch=proposal_batch,
            metadata=None,
            dp_context=inputs.dp_context,
            layer_synchronizer=None,
            layer_load_context=None,
        )


__all__ = [
    "DSparkDecoderStage",
    "DSparkExecutionPipeline",
    "DSparkModelForCausalLM",
    "DSparkProposalStage",
    "create_dspark_pipeline",
]
