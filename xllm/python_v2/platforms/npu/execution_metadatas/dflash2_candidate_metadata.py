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

"""Execution metadata for DFlash2 proposal candidate tokens."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.utils.utils import merge_text_config


@dataclass
class DFlash2CandidateMetadata:
    candidate_ids: torch.Tensor


class DFlash2CandidateMetadataBuilder:
    """Manage the candidate path tensor consumed by DFlash2 proposal execution."""

    metadata_type = DFlash2CandidateMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DFlash2CandidateMetadataBuilder:
        normalized = merge_text_config(config)
        query_width = int(
            normalized.get("query_width") or normalized.get("draft_query_width") or normalized.get("block_size") or 0
        )
        top_k = int(normalized.get("dflash2_selector_top_k") or normalized.get("selector_top_k") or 0)
        return cls(query_width=query_width, top_k=top_k)

    def __init__(self, query_width: int, top_k: int) -> None:
        if query_width <= 1:
            raise ValueError("DFlash2 candidate metadata query width must include an anchor and proposal positions")
        if top_k <= 0:
            raise ValueError("DFlash2 candidate metadata top_k must be positive")
        self.query_width = query_width
        self.num_steps = query_width - 1
        self.top_k = top_k

    def can_execute_graph(self, input_batch: InputBatch) -> bool:
        return input_batch.sampling is not None and self._has_valid_inputs(input_batch)

    def _has_valid_inputs(self, input_batch: InputBatch) -> bool:
        candidates = input_batch.hidden_states
        if candidates is None:
            return False
        requests = input_batch.num_reqs
        if input_batch.num_tokens != requests * self.num_steps:
            return False
        if any(count != self.num_steps for count in input_batch.num_scheduled_tokens):
            return False
        if candidates.shape != (input_batch.num_tokens, self.top_k):
            return False
        return candidates.device == input_batch.input_ids.device

    def build(self, input_batch: InputBatch, metadata: object | None) -> DFlash2CandidateMetadata:
        if not self._has_valid_inputs(input_batch):
            raise ValueError("DFlash2 candidate metadata requires token candidates with selector width")
        assert input_batch.hidden_states is not None
        return DFlash2CandidateMetadata(candidate_ids=input_batch.hidden_states)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> DFlash2CandidateMetadata:
        _, remainder = divmod(input_batch.num_tokens_after_padding, self.num_steps)
        if remainder:
            raise ValueError("DFlash2 candidate metadata graph padding must preserve complete candidate blocks")
        candidates = input_batch.hidden_states
        if candidates is None:
            raise ValueError("DFlash2 candidate metadata graph execution requires decoded candidate tokens")
        return DFlash2CandidateMetadata(
            candidate_ids=candidates.new_zeros((input_batch.num_tokens_after_padding, self.top_k))
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> None:
        if not isinstance(persistent_metadata, DFlash2CandidateMetadata):
            raise TypeError("DFlash2 candidate metadata received invalid persistent metadata")
        if not self._has_valid_inputs(input_batch):
            raise ValueError("DFlash2 candidate metadata graph execution requires valid candidate inputs")
        assert input_batch.hidden_states is not None
        persistent_metadata.candidate_ids[: input_batch.num_tokens].copy_(input_batch.hidden_states)
        persistent_metadata.candidate_ids[input_batch.num_tokens :].zero_()


__all__ = ["DFlash2CandidateMetadata", "DFlash2CandidateMetadataBuilder"]
