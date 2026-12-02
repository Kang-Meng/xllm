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

"""Execution metadata for DSpark proposal hidden states."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch


@dataclass(frozen=True)
class DSparkProposalHiddenStateMetadata:
    hidden_states: torch.Tensor | None


class DSparkProposalHiddenStateMetadataBuilder:
    metadata_type = DSparkProposalHiddenStateMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DSparkProposalHiddenStateMetadataBuilder:
        del config
        return cls()

    def build(self, input_batch: InputBatch, metadata: object | None) -> DSparkProposalHiddenStateMetadata:
        return DSparkProposalHiddenStateMetadata(input_batch.hidden_states)

    def allocate_persistent(
        self,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> DSparkProposalHiddenStateMetadata:
        hidden = input_batch.hidden_states
        if hidden is None:
            return DSparkProposalHiddenStateMetadata(None)
        return DSparkProposalHiddenStateMetadata(
            hidden.new_zeros((input_batch.num_tokens_after_padding, *hidden.shape[1:]))
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> None:
        if not isinstance(persistent_metadata, DSparkProposalHiddenStateMetadata):
            raise TypeError("DSpark proposal hidden state received invalid persistent metadata")
        hidden = input_batch.hidden_states
        if (persistent_metadata.hidden_states is None) != (hidden is None):
            raise ValueError("DSpark proposal hidden-state inputs changed after capture")
        if hidden is not None:
            persistent_metadata.hidden_states[: input_batch.num_tokens].copy_(hidden)
            persistent_metadata.hidden_states[input_batch.num_tokens :].zero_()


__all__ = ["DSparkProposalHiddenStateMetadata", "DSparkProposalHiddenStateMetadataBuilder"]
