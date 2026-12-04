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


@dataclass(frozen=True)
class InputBatch:
    """Authoritative step semantics; padded capacity never replaces real counts."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    num_reqs: int
    num_tokens: int
    num_scheduled_tokens: tuple[int, ...]
    num_computed_tokens: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    is_prefilling: tuple[bool, ...]
    num_tokens_after_padding: int
    is_dummy: bool = False
    sampling: object | None = None
    is_padding: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.num_reqs < 0 or self.num_tokens < 0 or self.num_tokens_after_padding < self.num_tokens:
            raise ValueError("Invalid request/token counts or padded capacity")
        if any(
            len(value) != self.num_reqs
            for value in (self.num_scheduled_tokens, self.num_computed_tokens, self.is_prefilling)
        ):
            raise ValueError("Per-request fields must match num_reqs")
        if any(count < 0 for count in (*self.num_scheduled_tokens, *self.num_computed_tokens)):
            raise ValueError("Per-request token counts cannot be negative")
        expected = [0]
        for count in self.num_scheduled_tokens:
            expected.append(expected[-1] + count)
        # An empty DP rank may carry one materialized dummy token with no
        # request-scoped scheduled tokens. The legacy Python executor accepts
        # this layout explicitly; python_v2 must preserve the same contract.
        dummy_layout = self.is_dummy and self.num_reqs == 0 and self.num_tokens > 0
        if tuple(expected) != self.query_start_loc or (expected[-1] != self.num_tokens and not dummy_layout):
            raise ValueError("Query boundaries must agree with scheduled token counts")
        if self.input_ids.ndim != 1 or self.input_ids.numel() != self.num_tokens_after_padding:
            raise ValueError("Input IDs must match padded token capacity")
        valid_positions = self.positions.ndim == 1 or (self.positions.ndim == 2 and self.positions.shape[0] == 3)
        if not valid_positions or self.positions.shape[-1] != self.num_tokens_after_padding:
            raise ValueError("Positions must match padded token capacity")
        if self.is_padding is not None and (
            self.is_padding.dtype != torch.bool or self.is_padding.shape != self.input_ids.shape
        ):
            raise ValueError("Padding mask must be a token-aligned boolean tensor")
