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

import torch
import torch.nn as nn

from xllm.python_v2.registry import build_metadata_builders, get_pipeline_registration
from xllm.python_v2.runtime import initialize_runtime

from .execution_context import ExecutionMetadataBuilder, KVCacheBindable
from .execution_pipeline import ExecutionPipeline, PipelineBuildContext, WarmupInputs
from .model_input import ModelInput
from .model_output import StageOutput
from .runner import RunnerConfig


def _parse_graph_capture_sizes(config: Mapping[str, object]) -> tuple[int, ...]:
    value = config.get("graph_capture_sizes", ())
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("graph_capture_sizes must be a sequence of positive integers")
    sizes = tuple(value)
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("graph_capture_sizes must be a sequence of positive integers")
    return sizes


def _parse_query_width(config: Mapping[str, object]) -> int:
    value = config.get("query_width", config.get("num_decoding_tokens", 1))
    width = int(value)
    if width <= 0:
        raise ValueError("query_width must be positive")
    return width


class ModelExecutor:
    def __init__(
        self,
        models: Mapping[str, nn.Module],
        model_builders: Mapping[str, Sequence[ExecutionMetadataBuilder]],
        pipeline: ExecutionPipeline,
    ) -> None:
        self.models = dict(models)
        self.model_builders = {name: tuple(builders) for name, builders in model_builders.items()}
        self.pipeline = pipeline

    @property
    def model(self) -> nn.Module:
        if len(self.models) != 1:
            raise RuntimeError("Execution pipeline owns multiple model resources")
        return next(iter(self.models.values()))

    @classmethod
    def from_model(
        cls,
        models: Mapping[str, nn.Module] | nn.Module,
        config: Mapping[str, object],
        *,
        platform: str = "npu",
    ) -> ModelExecutor:
        """Build a pipeline around already-loaded model resources."""
        initialize_runtime(platform)
        registration = get_pipeline_registration(platform, str(config["model_type"]))
        if isinstance(models, nn.Module):
            if len(registration.models) != 1:
                raise ValueError("Multi-resource pipelines require a model mapping")
            resources = {registration.models[0].name: models}
        else:
            resources = dict(models)
        expected = {resource.name for resource in registration.models}
        if set(resources) != expected:
            raise ValueError(f"Pipeline model resources must be {sorted(expected)}")

        model_builders = {
            resource.name: build_metadata_builders(resource.metadata_builder_classes, config)
            for resource in registration.models
        }
        pipeline_builders = build_metadata_builders(registration.metadata_builder_classes, config)
        runner_config = RunnerConfig(
            torch.device(str(config.get("device", platform))),
            config,
            bool(config.get("enable_graph", False)),
            int(config.get("max_seqs_per_batch", 1)),
            graph_capture_sizes=_parse_graph_capture_sizes(config),
            query_width=_parse_query_width(config),
        )
        context = PipelineBuildContext(
            config=config,
            models=resources,
            model_builders=model_builders,
            pipeline_builders=pipeline_builders,
            runner_config=runner_config,
            backend_factory=registration.backend_factory(),
        )
        return cls(resources, model_builders, registration.pipeline_factory(context))

    @classmethod
    def from_config(cls, config: Mapping[str, object], *, platform: str = "npu") -> ModelExecutor:
        initialize_runtime(platform)
        registration = get_pipeline_registration(platform, str(config["model_type"]))
        models: dict[str, nn.Module] = {}
        model_builders = {}
        for resource in registration.models:
            models[resource.name] = resource.model_class(dict(config))
            model_builders[resource.name] = build_metadata_builders(
                resource.metadata_builder_classes,
                config,
            )
        pipeline_builders = build_metadata_builders(registration.metadata_builder_classes, config)
        runner_config = RunnerConfig(
            torch.device(str(config.get("device", platform))),
            config,
            bool(config.get("enable_graph", False)),
            int(config.get("max_seqs_per_batch", 1)),
            graph_capture_sizes=_parse_graph_capture_sizes(config),
            query_width=_parse_query_width(config),
        )
        backend_factory = registration.backend_factory()
        context = PipelineBuildContext(
            config=config,
            models=models,
            model_builders=model_builders,
            pipeline_builders=pipeline_builders,
            runner_config=runner_config,
            backend_factory=backend_factory,
        )
        pipeline = registration.pipeline_factory(context)
        return cls(models, model_builders, pipeline)

    def bind_kv_caches(
        self,
        caches: Mapping[str, Sequence[object]] | Sequence[object],
    ) -> None:
        if isinstance(caches, Mapping):
            bindings = dict(caches)
            unknown = set(bindings) - set(self.models)
            if unknown:
                raise ValueError(f"Unknown model cache bindings: {sorted(unknown)}")
        else:
            if len(self.models) != 1:
                raise ValueError("Multi-model executors require cache bindings keyed by model name")
            bindings = {next(iter(self.models)): caches}

        bound = False
        for model_name, builders in self.model_builders.items():
            bindable = tuple(builder for builder in builders if isinstance(builder, KVCacheBindable))
            if not bindable:
                continue
            if model_name not in bindings:
                raise ValueError(f"Missing KV cache binding for model resource '{model_name}'")
            model_caches = bindings[model_name]
            for builder in bindable:
                builder.bind_kv_caches(model_caches)
            bound = True
        if not bound:
            raise RuntimeError("No cache-aware metadata builders are registered")

    def warmup(self, inputs: WarmupInputs) -> None:
        self.pipeline.warmup(inputs)

    def warmup_one(self, inputs: ModelInput) -> StageOutput:
        return self.pipeline.warmup_one(inputs)

    def validate_graph_capture(self) -> None:
        self.pipeline.validate_graph_capture()

    def reset_graphs(self) -> None:
        self.pipeline.reset_graphs()

    def execute_model(self, inputs: ModelInput) -> StageOutput:
        return self.pipeline.execute(inputs)
