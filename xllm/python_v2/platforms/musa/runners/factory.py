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

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.runner import ExecutionBackend, RunnerConfig

from .eager import EagerRunner
from .musa_graph import Capture, MusaGraphRunner


@runtime_checkable
class _TpNormInitializable(Protocol):
    def initialize_tp_norm(self, config: RunnerConfig) -> None: ...


class MusaRunnerBackendFactory:
    def __init__(self, capture: Capture | None = None) -> None:
        self._capture = capture

    def create(
        self, model: nn.Module, builders: Sequence[ExecutionMetadataBuilder], config: RunnerConfig
    ) -> tuple[ExecutionBackend, ExecutionBackend | None]:
        if isinstance(model, _TpNormInitializable):
            model.initialize_tp_norm(config)
        eager = EagerRunner(model, builders)
        graph = (
            MusaGraphRunner(model, builders, config, self._capture)
            if config.enable_graph
            and not bool(config.model_config.get("disable_graph_warmup", False))
            and (config.device.type == "musa" or self._capture is not None)
            else None
        )
        return eager, graph
