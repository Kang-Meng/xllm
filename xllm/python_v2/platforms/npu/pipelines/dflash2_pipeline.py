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

"""Model-independent DFlash2 decoder and candidate-path execution pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, PipelineBuildContext
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import (
    DraftCandidates,
    DraftDecoderOutput,
    DraftProposal,
    ModelOutput,
    StageOutput,
)
from xllm.python_v2.model_executor.runner import RunnerBackendFactory, RunnerConfig
from xllm.python_v2.platforms.npu.execution_metadatas.dflash2_candidate_metadata import (
    DFlash2CandidateMetadata,
    DFlash2CandidateMetadataBuilder,
)


class DFlash2ModelForCausalLM(Protocol):
    @property
    def draft_query_width(self) -> int: ...

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor: ...

    def compute_dflash2_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def dflash2_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def can_execute_graph(self, inputs: ModelInput) -> bool: ...


class DFlash2DecoderStage(nn.Module):
    """Run the DFlash2 backbone, proposal LM head, and candidate selector."""

    def __init__(self, model: DFlash2ModelForCausalLM) -> None:
        super().__init__()
        if model.draft_query_width <= 1:
            raise ValueError("DFlash2 query width must include an anchor and proposal positions")
        self._model = model
        self._query_width = model.draft_query_width

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return self._model.can_execute_graph(inputs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> DraftDecoderOutput:
        if input_ids.numel() == 0:
            return DraftDecoderOutput(hidden_states=input_ids.new_empty((0, 0)))
        requests, remainder = divmod(input_ids.numel(), self._query_width)
        if remainder:
            raise ValueError("Draft input must contain complete query blocks")
        hidden = self._model.run_backbone(input_ids, positions, input_embedding)
        steps = self._query_width - 1
        proposal_hidden = hidden.view(requests, self._query_width, -1)[:, 1:].reshape(requests * steps, -1)
        logits = self._model.compute_dflash2_logits(proposal_hidden).view(requests, steps, -1)
        candidate_ids, edge_logits = self._model.dflash2_candidates(
            proposal_hidden.view(requests, steps, -1),
            logits,
            input_ids.view(requests, self._query_width)[:, 0],
        )
        return DraftDecoderOutput(
            hidden_states=hidden,
            candidates=DraftCandidates(candidate_ids, edge_logits),
        )


class DFlash2ProposalStage(nn.Module):
    """Select one greedy candidate path through the selector edges."""

    def __init__(self, builder: DFlash2CandidateMetadataBuilder) -> None:
        super().__init__()
        self._builder = builder

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        return (
            sampling is not None
            and sampling.is_unconstrained_greedy
            and not sampling.return_draft_logits
            and self._builder.can_execute_graph(inputs.input_batch)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> ModelOutput:
        candidates = get_execution_context(DFlash2CandidateMetadata)
        if candidates is None or input_embedding is None:
            raise RuntimeError("DFlash2 proposal requires selector edges and candidate path metadata")
        steps = self._builder.num_steps
        if input_ids.numel() % steps:
            raise ValueError("DFlash2 proposal rows must contain complete selector paths")
        requests = input_ids.numel() // steps
        top_k = self._builder.top_k
        candidate_ids = candidates.candidate_ids.view(requests, steps, top_k)
        edge_rows = input_embedding.view(requests, steps, top_k, top_k).reshape(-1, top_k)
        previous_indices = torch.zeros(requests, dtype=torch.long, device=input_ids.device)
        batch_offsets = torch.arange(requests, device=input_ids.device) * (steps * top_k)
        tokens = torch.empty((requests, steps), dtype=candidate_ids.dtype, device=input_ids.device)
        for step in range(steps):
            transition_logits = edge_rows.index_select(0, previous_indices + batch_offsets + step * top_k)
            previous_indices = transition_logits.argmax(dim=-1)
            tokens[:, step] = candidate_ids[:, step].gather(1, previous_indices[:, None]).squeeze(1)
        return ModelOutput(draft_proposal=DraftProposal(tokens))


def _required_builder(
    builders: Sequence[ExecutionMetadataBuilder],
    builder_type: type[ExecutionMetadataBuilder],
) -> ExecutionMetadataBuilder:
    matches = tuple(builder for builder in builders if isinstance(builder, builder_type))
    if len(matches) != 1:
        raise ValueError(f"DFlash2 execution requires exactly one {builder_type.__name__}")
    return matches[0]


def _proposal_capture_sizes(capture_sizes: Sequence[int], query_width: int) -> tuple[int, ...]:
    proposal_width = query_width - 1
    if proposal_width <= 0:
        raise ValueError("Proposal query width must be positive")
    sizes = []
    for size in capture_sizes:
        if size % query_width:
            raise ValueError("graph_capture_sizes must align to the decoder query width")
        sizes.append((size // query_width) * proposal_width)
    return tuple(sizes)


def create_dflash2_pipeline(context: PipelineBuildContext) -> DFlash2ExecutionPipeline:
    model = cast(DFlash2ModelForCausalLM, context.models["draft"])
    candidate_builder = cast(
        DFlash2CandidateMetadataBuilder,
        _required_builder(context.pipeline_builders, DFlash2CandidateMetadataBuilder),
    )
    query_width = model.draft_query_width
    if candidate_builder.query_width != query_width:
        raise ValueError("DFlash2 model and candidate path query widths must match")
    return DFlash2ExecutionPipeline(
        decoder_stage=DFlash2DecoderStage(model),
        proposal_stage=DFlash2ProposalStage(candidate_builder),
        decoder_builders=context.model_builders["draft"],
        proposal_builders=(candidate_builder,),
        query_width=query_width,
        runner_config=context.runner_config,
        backend_factory=context.backend_factory,
    )


class DFlash2ExecutionPipeline(ExecutionPipeline):
    def __init__(
        self,
        decoder_stage: DFlash2DecoderStage,
        proposal_stage: DFlash2ProposalStage,
        decoder_builders: Sequence[ExecutionMetadataBuilder],
        proposal_builders: Sequence[ExecutionMetadataBuilder],
        query_width: int,
        runner_config: RunnerConfig,
        backend_factory: RunnerBackendFactory,
    ) -> None:
        super().__init__(runner_config, backend_factory)
        if query_width <= 1:
            raise ValueError("DFlash2 query width must include an anchor and proposal positions")
        self._query_width = query_width
        proposal_capture_sizes = _proposal_capture_sizes(runner_config.graph_capture_sizes, self._query_width)
        self.decoder_runner = self.register_runner(
            decoder_stage,
            decoder_builders,
            query_width=self._query_width,
        )
        self.proposal_runner = self.register_runner(
            proposal_stage,
            proposal_builders,
            query_width=self._query_width - 1,
            graph_capture_sizes=proposal_capture_sizes,
        )

    def validate_graph_capture(self) -> None:
        # Speculative decoders may intentionally stay eager; the greedy proposal
        # stage must cover every configured capture bucket.
        self.proposal_runner.validate_graph_capture()

    def execute(self, inputs: ModelInput) -> StageOutput:
        has_proposal = self._validate_inputs(inputs)
        output = cast(DraftDecoderOutput, self.decoder_runner.execute(inputs))
        if not isinstance(output, DraftDecoderOutput):
            raise TypeError("DFlash2 decoder must return hidden states and optional candidates")
        if not has_proposal:
            return output.hidden_states
        if output.candidates is None:
            raise RuntimeError("DFlash2 decoder must return candidates for proposal execution")
        return self.proposal_runner.execute(self._prepare_proposal_inputs(inputs, output.candidates))

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        has_proposal = self._validate_inputs(inputs)
        output = cast(DraftDecoderOutput, self.decoder_runner.warmup(inputs))
        if not isinstance(output, DraftDecoderOutput):
            raise TypeError("DFlash2 decoder must return hidden states and optional candidates")
        if has_proposal:
            if output.candidates is None:
                raise RuntimeError("DFlash2 decoder must return candidates for proposal execution")
            return self.proposal_runner.warmup(self._prepare_proposal_inputs(inputs, output.candidates))
        return output.hidden_states

    def _validate_inputs(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        has_proposal = sampling is not None
        if has_proposal and not sampling.is_unconstrained_greedy:
            raise ValueError("DFlash2 draft sampling supports only unconstrained greedy")
        if has_proposal and sampling.return_draft_logits:
            raise ValueError("DFlash2 draft sampling does not support draft logits")
        if inputs.input_ids.numel() % self._query_width:
            raise ValueError("DFlash2 input must contain complete query blocks")
        return has_proposal

    def _prepare_proposal_inputs(self, inputs: ModelInput, candidates: DraftCandidates) -> ModelInput:
        batch = inputs.input_batch
        steps = self._query_width - 1
        requests = candidates.token_ids.shape[0] if candidates.token_ids.numel() else batch.num_reqs
        block_input_ids = inputs.input_ids[: requests * self._query_width]
        block_positions = inputs.positions[: requests * self._query_width]
        input_ids = block_input_ids.view(requests, self._query_width)[:, :-1].reshape(-1)
        positions = block_positions.view(requests, self._query_width)[:, 1:].reshape(-1)
        computed = tuple(
            batch.num_computed_tokens[index] + 1 if index < len(batch.num_computed_tokens) else 0
            for index in range(requests)
        )
        proposal_batch = replace(
            batch,
            input_ids=input_ids,
            positions=positions,
            num_reqs=requests,
            num_tokens=requests * steps,
            num_tokens_after_padding=requests * steps,
            num_scheduled_tokens=(steps,) * requests,
            num_computed_tokens=computed,
            query_start_loc=tuple(index * steps for index in range(requests + 1)),
            is_prefilling=(False,) * requests,
            is_padding=None,
            hidden_states=candidates.token_ids.flatten(0, 1),
        )
        return replace(
            inputs,
            input_ids=input_ids,
            positions=positions,
            input_embedding=candidates.edge_logits.flatten(0, 1),
            input_batch=proposal_batch,
            metadata=None,
            dp_context=(
                inputs.dp_context.scaled(source_width=self._query_width, target_width=steps)
                if inputs.dp_context is not None
                else None
            ),
            layer_synchronizer=None,
            layer_load_context=None,
        )


__all__ = [
    "DFlash2DecoderStage",
    "DFlash2ExecutionPipeline",
    "DFlash2ModelForCausalLM",
    "DFlash2ProposalStage",
    "create_dflash2_pipeline",
]
