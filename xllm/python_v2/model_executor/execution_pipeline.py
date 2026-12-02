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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import torch.nn as nn

from .execution_context import ExecutionMetadataBuilder
from .model_input import ModelInput
from .model_output import StageOutput
from .runner import Runner, RunnerBackendFactory, RunnerConfig

WarmupInputs = ModelInput | Sequence[ModelInput]


def _iter_warmup_inputs(inputs: WarmupInputs) -> tuple[ModelInput, ...]:
    values = (inputs,) if isinstance(inputs, ModelInput) else tuple(inputs)
    if not values:
        raise ValueError("warmup requires at least one ModelInput")
    return values


class ExecutionPipeline:
    """Own an ordered set of peer runners; concrete pipelines define their roles."""

    def __init__(self, config: RunnerConfig, backend_factory: RunnerBackendFactory) -> None:
        self._runner_config = config
        self._backend_factory = backend_factory
        self._runners: list[Runner] = []

    @property
    def runners(self) -> tuple[Runner, ...]:
        return tuple(self._runners)

    def register_runner(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        *,
        query_width: int | None = None,
        graph_capture_sizes: Sequence[int] | None = None,
    ) -> Runner:
        runner_config = self._runner_config
        updates: dict[str, object] = {}
        if query_width is not None:
            if query_width <= 0:
                raise ValueError("Runner query_width must be positive")
            updates["query_width"] = query_width
        if graph_capture_sizes is not None:
            updates["graph_capture_sizes"] = tuple(graph_capture_sizes)
        if updates:
            runner_config = replace(runner_config, **updates)
        runner = Runner(model, builders, runner_config, self._backend_factory)
        self._runners.append(runner)
        return runner

    def warmup(self, inputs: WarmupInputs) -> None:
        for model_input in _iter_warmup_inputs(inputs):
            self._warmup_one(model_input)
        self.validate_graph_capture()

    def warmup_one(self, inputs: ModelInput) -> StageOutput:
        """Capture one shape without requiring all configured buckets yet."""
        return self._warmup_one(inputs)

    def validate_graph_capture(self) -> None:
        for runner in self._runners:
            runner.validate_graph_capture()

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        raise NotImplementedError

    def reset_graphs(self) -> None:
        for runner in self._runners:
            runner.reset_graphs()

    def execute(self, inputs: ModelInput) -> StageOutput:
        raise NotImplementedError


class SingleModelExecutionPipeline(ExecutionPipeline):
    """One-stage pipeline for models that do not provide their own orchestration."""

    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
        backend_factory: RunnerBackendFactory,
    ) -> None:
        super().__init__(config, backend_factory)
        self.runner = self.register_runner(model, builders)

    def execute(self, inputs: ModelInput) -> StageOutput:
        return self.runner.execute(inputs)

    def _warmup_one(self, inputs: ModelInput) -> StageOutput:
        return self.runner.warmup(inputs)


@dataclass(frozen=True)
class PipelineBuildContext:
    """Resources declared by a pipeline registration and ready for composition."""

    config: Mapping[str, object]
    models: Mapping[str, nn.Module]
    model_builders: Mapping[str, tuple[ExecutionMetadataBuilder, ...]]
    pipeline_builders: tuple[ExecutionMetadataBuilder, ...]
    runner_config: RunnerConfig
    backend_factory: RunnerBackendFactory


def create_single_model_pipeline(context: PipelineBuildContext) -> SingleModelExecutionPipeline:
    if len(context.models) != 1:
        raise ValueError("Single-model pipeline registration must declare exactly one model")
    if context.pipeline_builders:
        raise ValueError("Single-model pipeline registration must not declare pipeline metadata builders")
    name = next(iter(context.models))
    return SingleModelExecutionPipeline(
        context.models[name],
        context.model_builders[name],
        context.runner_config,
        context.backend_factory,
    )


class PipelineFactory(Protocol):
    def __call__(self, context: PipelineBuildContext) -> ExecutionPipeline: ...
