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

import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder
from xllm.python_v2.model_executor.runner import ExecutionBackend, RunnerConfig

from .eager import EagerRunner


class MusaRunnerBackendFactory:
    def create(
        self, model: nn.Module, builders: Sequence[ExecutionMetadataBuilder], config: RunnerConfig
    ) -> tuple[ExecutionBackend, ExecutionBackend | None]:
        if config.enable_graph:
            raise NotImplementedError("python_v2 MUSA graph execution has not been migrated")
        return EagerRunner(model, builders), None
