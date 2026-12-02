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
from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn as nn

from .execution_context import ExecutionMetadataBuilder, validate_builders
from .model_input import ModelInput
from .model_output import StageOutput


@dataclass(frozen=True)
class RunnerConfig:
    device: torch.device
    model_config: Mapping[str, object] = field(default_factory=dict)
    enable_graph: bool = False
    max_seqs_per_batch: int = 1
    graph_capture_sizes: tuple[int, ...] = ()
    query_width: int = 1

    def __post_init__(self) -> None:
        if self.max_seqs_per_batch <= 0:
            raise ValueError("max_seqs_per_batch must be positive")
        if self.query_width <= 0:
            raise ValueError("query_width must be positive")
        sizes = tuple(self.graph_capture_sizes)
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("graph_capture_sizes must contain positive integers")
        if len(set(sizes)) != len(sizes) or tuple(sorted(sizes)) != sizes:
            raise ValueError("graph_capture_sizes must be sorted and unique")
        object.__setattr__(self, "graph_capture_sizes", sizes)


class ExecutionBackend(Protocol):
    last_graph_rows: int | None

    def can_execute(self, inputs: ModelInput) -> bool: ...
    def warmup(self, inputs: ModelInput) -> StageOutput: ...
    def reset_graphs(self) -> None: ...
    def execute(self, inputs: ModelInput) -> StageOutput: ...


class RunnerBackendFactory(Protocol):
    def create(
        self, model: nn.Module, builders: Sequence[ExecutionMetadataBuilder], config: RunnerConfig
    ) -> tuple[ExecutionBackend, ExecutionBackend | None]: ...


class Runner:
    """Execution policy only; platform factories own backend implementation."""

    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
        factory: RunnerBackendFactory,
    ) -> None:
        validate_builders(builders)
        self.model = model
        self.metadata_builders = tuple(builders)
        self.config = config
        self.eager_runner, self.graph_runner = factory.create(model, self.metadata_builders, config)
        self.execution_mode: str | None = None
        self.last_graph_rows: int | None = None
        self._graph_warmup_used = False

    @torch.inference_mode()
    def warmup(self, inputs: ModelInput) -> StageOutput:
        self.execution_mode = None
        graph = self.graph_runner
        can_warmup = getattr(graph, "can_warmup", graph.can_execute if graph is not None else None)
        if graph is None or can_warmup is None or not can_warmup(inputs):
            self.execution_mode = "eager"
            self.last_graph_rows = None
            return self.eager_runner.warmup(inputs)
        warmup = getattr(graph, "warmup", None)
        if warmup is None:
            output = graph.execute(inputs)
        else:
            output = warmup(inputs)
        self.execution_mode = "graph"
        self._graph_warmup_used = True
        self.last_graph_rows = graph.last_graph_rows
        return output

    def validate_graph_capture(self) -> None:
        if (
            not self._graph_warmup_used
            or not self.config.enable_graph
            or not self.config.graph_capture_sizes
            or self.graph_runner is None
        ):
            return
        captured = set(getattr(self.graph_runner, "captured_token_capacities", ()))
        missing = set(self.config.graph_capture_sizes) - captured
        if missing:
            raise RuntimeError(
                "Graph warmup did not cover configured capture sizes: "
                f"missing={sorted(missing)} captured={sorted(captured)}"
            )

    def reset_graphs(self) -> None:
        if self.graph_runner is not None:
            reset = getattr(self.graph_runner, "reset_graphs", None)
            if reset is not None:
                reset()
        self.execution_mode = None
        self.last_graph_rows = None
        self._graph_warmup_used = False

    @torch.inference_mode()
    def execute(self, inputs: ModelInput) -> StageOutput:
        self.execution_mode = None
        self.last_graph_rows = None
        graph = self.graph_runner
        use_graph = graph is not None and graph.can_execute(inputs)
        if use_graph:
            can_replay = getattr(graph, "can_replay", None)
            if can_replay is not None and not can_replay(inputs):
                use_graph = False
        backend = graph if use_graph else self.eager_runner
        assert backend is not None
        output = backend.execute(inputs)
        self.execution_mode = "graph" if use_graph else "eager"
        self.last_graph_rows = backend.last_graph_rows
        return output
