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

"""Model-independent DFlash execution stages and pipeline composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, PipelineBuildContext
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import (
    DraftDecoderOutput,
    DraftProposal,
    ModelOutput,
    StageOutput,
)
from xllm.python_v2.model_executor.runner import RunnerBackendFactory, RunnerConfig


class DFlashModelForCausalLM(Protocol):
    """Compute contract a DFlash-compatible model exposes to its stages."""

    @property
    def draft_query_width(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor: ...

    def compute_dflash_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def can_execute_graph(self, inputs: ModelInput) -> bool: ...


class DFlashDecoderStage(nn.Module):
    """Run a DFlash source backbone and compute proposal-position logits."""

    def __init__(self, model: DFlashModelForCausalLM) -> None:
        super().__init__()
        if model.draft_query_width <= 1:
            raise ValueError("DFlash query width must include an anchor and proposal tokens")
        self._model = model
        self._query_width = model.draft_query_width
        self._vocab_size = model.vocab_size

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        return self._model.can_execute_graph(inputs)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> DraftDecoderOutput:
        if input_ids.numel() == 0:
            return DraftDecoderOutput(
                hidden_states=input_ids.new_empty((0, 0)),
                proposal_logits=input_ids.new_empty((0, self._vocab_size)),
            )
        num_query_blocks, remainder = divmod(input_ids.numel(), self._query_width)
        if remainder:
            raise ValueError("Draft input must contain complete query blocks")
        hidden = self._model.run_backbone(input_ids, positions, input_embedding)
        proposal_hidden = hidden.view(num_query_blocks, self._query_width, -1)[:, 1:].reshape(
            num_query_blocks * (self._query_width - 1), -1
        )
        return DraftDecoderOutput(
            hidden_states=hidden,
            proposal_logits=self._model.compute_dflash_logits(proposal_hidden),
        )


class DFlashProposalStage(nn.Module):
    """Select DFlash draft tokens greedily without executing the backbone."""

    def __init__(self, num_steps: int) -> None:
        super().__init__()
        self._num_steps = num_steps

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        return sampling is not None and sampling.is_unconstrained_greedy and not sampling.return_draft_logits

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> ModelOutput:
        if input_embedding is None:
            raise RuntimeError("DFlash proposal requires logits")
        tokens = input_embedding.argmax(dim=-1)
        return ModelOutput(draft_proposal=DraftProposal(tokens.view(-1, self._num_steps)))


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


def create_dflash_pipeline(context: PipelineBuildContext) -> DFlashExecutionPipeline:
    """Compose any DFlash model implementation into decoder and proposal stages."""
    model = cast(DFlashModelForCausalLM, context.models["draft"])
    model_builders = context.model_builders["draft"]
    query_width = model.draft_query_width
    return DFlashExecutionPipeline(
        decoder_stage=DFlashDecoderStage(model),
        proposal_stage=DFlashProposalStage(query_width - 1),
        decoder_builders=model_builders,
        proposal_builders=(),
        query_width=query_width,
        runner_config=context.runner_config,
        backend_factory=context.backend_factory,
    )


class DFlashExecutionPipeline(ExecutionPipeline):
    def __init__(
        self,
        decoder_stage: DFlashDecoderStage,
        proposal_stage: DFlashProposalStage,
        decoder_builders: Sequence[ExecutionMetadataBuilder],
        proposal_builders: Sequence[ExecutionMetadataBuilder],
        query_width: int,
        runner_config: RunnerConfig,
        backend_factory: RunnerBackendFactory,
    ) -> None:
        super().__init__(runner_config, backend_factory)
        if query_width <= 1:
            raise ValueError("DFlash query width must include an anchor and proposal tokens")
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
            raise TypeError("DFlash decoder must return hidden states and proposal logits")
        if not has_proposal:
            return output.hidden_states
        if output.proposal_logits is None:
            raise RuntimeError("DFlash decoder must return proposal logits for sampling")
        return self.proposal_runner.execute(self._proposal_inputs(inputs, output.proposal_logits))

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        has_proposal = self._validate_inputs(inputs)
        output = cast(DraftDecoderOutput, self.decoder_runner.warmup(inputs))
        if not isinstance(output, DraftDecoderOutput):
            raise TypeError("DFlash decoder must return hidden states and proposal logits")
        if has_proposal:
            if output.proposal_logits is None:
                raise RuntimeError("DFlash decoder must return proposal logits for sampling")
            return self.proposal_runner.warmup(self._proposal_inputs(inputs, output.proposal_logits))
        return output.hidden_states

    def _validate_inputs(self, inputs: ModelInput) -> bool:
        sampling = inputs.input_batch.sampling
        has_proposal = sampling is not None
        if has_proposal and not sampling.is_unconstrained_greedy:
            raise ValueError("DFlash draft sampling supports only unconstrained greedy")
        if has_proposal and sampling.return_draft_logits:
            raise ValueError("DFlash draft sampling does not support draft logits")
        if inputs.input_ids.numel() % self._query_width:
            raise ValueError("DFlash input must contain complete query blocks")
        return has_proposal

    def _proposal_inputs(self, inputs: ModelInput, logits: torch.Tensor) -> ModelInput:
        batch = inputs.input_batch
        steps = self._query_width - 1
        requests = logits.shape[0] // steps if logits.numel() else batch.num_reqs
        block_input_ids = inputs.input_ids[: requests * self._query_width]
        block_positions = inputs.positions[: requests * self._query_width]
        input_ids = block_input_ids.view(requests, self._query_width)[:, 1:].reshape(-1)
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
            hidden_states=None,
        )
        return replace(
            inputs,
            input_ids=input_ids,
            positions=positions,
            input_embedding=logits,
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
