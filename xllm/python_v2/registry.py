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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import (
    ConfigurableExecutionMetadataBuilder,
    ExecutionMetadataBuilder,
)
from xllm.python_v2.model_executor.execution_pipeline import PipelineFactory
from xllm.python_v2.model_executor.runner import RunnerBackendFactory


@dataclass(frozen=True)
class ModelResource:
    """One model instance consumed by a registered execution pipeline."""

    name: str
    model_class: type[nn.Module]
    metadata_builder_classes: tuple[type[ConfigurableExecutionMetadataBuilder], ...] = ()


@dataclass(frozen=True)
class PipelineRegistration:
    """Complete execution composition selected by one or more model types."""

    model_types: tuple[str, ...]
    models: tuple[ModelResource, ...]
    metadata_builder_classes: tuple[type[ConfigurableExecutionMetadataBuilder], ...]
    backend_factory: Callable[[], RunnerBackendFactory]
    pipeline_factory: PipelineFactory


_PIPELINES: dict[tuple[str, str], PipelineRegistration] = {}


def register_pipeline(platform: str, registration: PipelineRegistration) -> None:
    if not registration.model_types or len(set(registration.model_types)) != len(registration.model_types):
        raise ValueError("Pipeline registration requires non-empty, unique model types")
    if not registration.models:
        raise ValueError("Pipeline registration requires at least one model resource")
    resource_names = tuple(resource.name for resource in registration.models)
    if not all(resource_names) or len(set(resource_names)) != len(resource_names):
        raise ValueError("Pipeline model resources require non-empty, unique names")
    for model_type in registration.model_types:
        if not model_type:
            raise ValueError("Pipeline registration contains an empty model type")
        key = (platform, model_type)
        if key in _PIPELINES:
            raise ValueError(f"Pipeline already registered: {platform}/{model_type}")
        _PIPELINES[key] = registration


def build_metadata_builders(
    builder_classes: Sequence[type[ConfigurableExecutionMetadataBuilder]],
    config: Mapping[str, object],
) -> tuple[ExecutionMetadataBuilder, ...]:
    builders: list[ExecutionMetadataBuilder] = []
    for builder_class in builder_classes:
        builder = builder_class.from_config(config)
        if builder is not None:
            builders.append(builder)
    return tuple(builders)


def get_pipeline_registration(platform: str, model_type: str) -> PipelineRegistration:
    try:
        return _PIPELINES[(platform, model_type)]
    except KeyError:
        raise ValueError(f"Unsupported python_v2 pipeline: {platform}/{model_type}") from None


def get_model_class(platform: str, model_type: str) -> type[nn.Module]:
    """Resolve the single model class owned by a registered execution pipeline."""
    registration = get_pipeline_registration(platform, model_type)
    if len(registration.models) != 1:
        raise ValueError(
            "python_v2 model loading requires exactly one model resource for "
            f"{platform}/{model_type}; got {len(registration.models)}"
        )
    return registration.models[0].model_class
