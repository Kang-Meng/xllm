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

from dataclasses import dataclass

import torch


@dataclass
class DraftProposal:
    token_ids: torch.Tensor
    draft_probs: torch.Tensor | None = None


@dataclass
class DraftCandidates:
    token_ids: torch.Tensor
    edge_logits: torch.Tensor


@dataclass
class DraftDecoderOutput:
    """Typed draft output whose fields have distinct token or request row scopes."""

    hidden_states: torch.Tensor
    candidates: DraftCandidates | None = None
    proposal_logits: torch.Tensor | None = None
    token_logits: torch.Tensor | None = None


@dataclass
class ModelOutput:
    draft_proposal: DraftProposal | None = None
    draft_confidence_probs: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None


StageOutput = torch.Tensor | tuple[torch.Tensor, ...] | DraftDecoderOutput | ModelOutput
