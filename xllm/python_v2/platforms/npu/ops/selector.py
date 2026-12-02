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

"""Top-k candidate edge scoring for block-diffusion proposals."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CandidateSelector(nn.Module):
    """Score edges between adjacent top-k token candidates for each position."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if min(hidden_size, vocab_size, rank, top_k) <= 0:
            raise ValueError("candidate selector geometry must be positive")
        if top_k > vocab_size:
            raise ValueError("candidate selector top_k must not exceed vocab_size")
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False, dtype=dtype, device=device)
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank, dtype=dtype, device=device))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank, dtype=dtype, device=device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.dim() != 3 or unary_logits.dim() != 3:
            raise ValueError("candidate selector expects [batch, steps, *] inputs")
        if unary_logits.shape[:2] != hidden_states.shape[:2]:
            raise ValueError("candidate selector hidden and logits positions must match")
        if unary_logits.size(-1) != self.successor_codebook.size(0):
            raise ValueError("candidate selector logits width does not match vocab_size")
        if anchor_token_ids.shape != hidden_states.shape[:1]:
            raise ValueError("candidate selector requires one anchor token per request")

        values, candidate_ids = torch.topk(unary_logits, self.top_k, dim=-1)
        hidden = self.hidden_projection(hidden_states).float()
        successors = F.embedding(candidate_ids, self.successor_codebook).float()
        anchor = anchor_token_ids.view(-1, 1, 1).expand(-1, 1, self.top_k)
        predecessor_ids = torch.cat((anchor, candidate_ids[:, :-1, :]), dim=1)
        predecessors = F.embedding(predecessor_ids, self.predecessor_codebook).float()
        pair_scores = torch.einsum(
            "blpr,blcr->blpc",
            predecessors.mul_(hidden.unsqueeze(2)),
            successors,
        )
        return candidate_ids, pair_scores.add_(values.float().unsqueeze(-2))


__all__ = ["CandidateSelector"]
