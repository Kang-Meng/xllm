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

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import torch.nn as nn
from typing_extensions import Self

from .input_batch import InputBatch
from .model_input import ModelInput


class ExecutionMetadataBuilder(Protocol):
    metadata_type: type[object]

    def build(self, input_batch: InputBatch, metadata: object | None) -> object: ...
    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> object: ...
    def update_persistent(
        self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None
    ) -> None: ...


class ConfigurableExecutionMetadataBuilder(ExecutionMetadataBuilder, Protocol):
    """An execution metadata builder created from immutable model configuration."""

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Self | None: ...


@runtime_checkable
class GraphExecutionSupport(Protocol):
    def can_execute_graph(self, inputs: ModelInput) -> bool: ...


@runtime_checkable
class KVCacheBindable(Protocol):
    def bind_kv_caches(self, caches: Sequence[object]) -> None: ...


def can_execute_graph(model: nn.Module, inputs: ModelInput) -> bool:
    return model.can_execute_graph(inputs) if isinstance(model, GraphExecutionSupport) else True


def validate_builders(builders: Sequence[ExecutionMetadataBuilder]) -> None:
    types = [builder.metadata_type for builder in builders]
    if any(not isinstance(kind, type) for kind in types) or len(types) != len(set(types)):
        raise ValueError("Metadata builders must declare unique context types")


def validate_metadata(builder: ExecutionMetadataBuilder, value: object) -> None:
    if not isinstance(value, builder.metadata_type):
        raise TypeError(f"Builder must produce {builder.metadata_type.__name__}")
