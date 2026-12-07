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


def greedy_candidate_path(edge_logits: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
    if candidate_ids.ndim != 3 or edge_logits.ndim != 4:
        raise ValueError("DFlash2 paths require [requests, steps, top_k] candidate blocks")
    requests, steps, top_k = candidate_ids.shape
    if steps <= 0 or top_k <= 0 or edge_logits.shape != (requests, steps, top_k, top_k):
        raise ValueError("DFlash2 selector edges must match the candidate blocks")
    if candidate_ids.dtype != torch.int64 or edge_logits.device != candidate_ids.device:
        raise ValueError("DFlash2 candidate ids must be int64 on the selector device")
    tokens = candidate_ids.new_empty((requests, steps))
    if requests == 0:
        return tokens
    if candidate_ids.device.type == "musa" and top_k <= 32:
        from xllm.python_v2.platforms.musa.ops.tilelang.selector import greedy_path_kernel

        greedy_path_kernel(steps, top_k)(edge_logits.float().contiguous(), candidate_ids.contiguous(), tokens)
        return tokens
    edge_rows = edge_logits.reshape(-1, top_k)
    previous = torch.zeros(requests, dtype=torch.long, device=candidate_ids.device)
    offsets = torch.arange(requests, device=candidate_ids.device) * (steps * top_k)
    for step in range(steps):
        logits = edge_rows.index_select(0, previous + offsets + step * top_k)
        previous = logits.argmax(dim=-1)
        tokens[:, step] = candidate_ids[:, step].gather(1, previous[:, None]).squeeze(1)
    return tokens


__all__ = ["CandidateSelector", "greedy_candidate_path"]
