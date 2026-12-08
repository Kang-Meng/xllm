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
from typing import Protocol, runtime_checkable

import torch

from .input_batch import InputBatch


class LayerSynchronizer(Protocol):
    def record_event(self, layer_id: int) -> bool | None: ...


class LayerLoadContext(Protocol):
    def synchronize_layer(self, layer_id: int) -> None: ...

    def synchronize_all_layers(self) -> None: ...


@runtime_checkable
class ModelInputMetadata(Protocol):
    def validate_for_batch(self, input_batch: InputBatch) -> None: ...


@dataclass(frozen=True)
class DpExecutionContext:
    """Stable DP execution shape facts carried across stage handoffs."""

    token_counts: tuple[int, ...]
    is_decode: tuple[bool, ...]

    def __post_init__(self) -> None:
        if any(count < 0 for count in self.token_counts):
            raise ValueError("DP execution token counts cannot be negative")
        if self.is_decode and len(self.is_decode) != len(self.token_counts):
            raise ValueError("DP token counts and decode flags must have matching lengths")

    def scaled(self, *, source_width: int, target_width: int) -> DpExecutionContext:
        if source_width <= 0 or target_width <= 0:
            raise ValueError("DP execution widths must be positive")
        scaled_counts = []
        for count in self.token_counts:
            blocks, remainder = divmod(count, source_width)
            if remainder:
                raise ValueError("DP execution token count must contain complete query blocks")
            scaled_counts.append(blocks * target_width)
        return DpExecutionContext(tuple(scaled_counts), self.is_decode)


@dataclass(frozen=True)
class ModelInput:
    input_ids: torch.Tensor
    positions: torch.Tensor
    input_batch: InputBatch
    input_embedding: torch.Tensor | None = None
    metadata: object | None = None
    dp_context: DpExecutionContext | None = None
    layer_synchronizer: LayerSynchronizer | None = None
    layer_load_context: LayerLoadContext | None = None

    def __post_init__(self) -> None:
        if self.input_ids is not self.input_batch.input_ids or self.positions is not self.input_batch.positions:
            raise ValueError("ModelInput tensors must match the authoritative InputBatch tensors")
        if self.input_ids.dtype not in (torch.int32, torch.int64) or self.positions.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Token IDs and positions must use integer tensors")
        if self.input_ids.device != self.positions.device:
            raise ValueError("Token IDs and positions must be on the same device")
        if self.input_embedding is not None and (
            self.input_embedding.ndim < 2
            or self.input_embedding.shape[0] != self.input_ids.numel()
            or self.input_embedding.device != self.input_ids.device
        ):
            raise ValueError("Intermediate features must be token-aligned and on the input device")
        if isinstance(self.metadata, ModelInputMetadata):
            self.metadata.validate_for_batch(self.input_batch)
