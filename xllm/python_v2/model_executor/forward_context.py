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

from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from .model_input import LayerLoadContext, LayerSynchronizer

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class AclGraphTask:
    event: object
    handle: object
    update: Callable[[], None]


@dataclass(slots=True)
class AclGraphCaptureContext:
    stream: object | None = None
    tasks: list[AclGraphTask] | None = None
    resources: dict[Hashable, Any] | None = None
    capturing: bool = False

    def __post_init__(self) -> None:
        if self.tasks is None:
            self.tasks = []
        if self.resources is None:
            self.resources = {}


@dataclass(frozen=True)
class ForwardContext:
    execution_contexts: Mapping[type[object], object]
    layer_synchronizer: LayerSynchronizer | None = None
    layer_load_context: LayerLoadContext | None = None
    graph_capture_context: AclGraphCaptureContext | None = None


_CURRENT: ContextVar[ForwardContext | None] = ContextVar("python_v2_forward_context", default=None)


def get_forward_context() -> ForwardContext:
    context = _CURRENT.get()
    if context is None:
        raise RuntimeError("Model execution requires a forward context")
    return context


def get_execution_context(metadata_type: type[T]) -> T | None:
    value = get_forward_context().execution_contexts.get(metadata_type)
    if value is not None and not isinstance(value, metadata_type):
        raise TypeError(f"Invalid execution context for {metadata_type.__name__}")
    return cast(T | None, value)


def get_graph_capture_context() -> AclGraphCaptureContext | None:
    return get_forward_context().graph_capture_context


@contextmanager
def set_forward_context(context: ForwardContext) -> Iterator[None]:
    token = _CURRENT.set(context)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def record_layer_event(layer_id: int) -> None:
    synchronizer = get_forward_context().layer_synchronizer
    if synchronizer is not None and synchronizer.record_event(layer_id) is False:
        raise RuntimeError(f"Layer execution interrupted at layer {layer_id}")


def wait_for_layer_load(layer_id: int) -> None:
    context = get_forward_context().layer_load_context
    if context is not None:
        context.synchronize_layer(layer_id)
