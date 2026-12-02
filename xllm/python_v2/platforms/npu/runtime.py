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

"""Install the explicit NPU model registration table."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from xllm.python_v2.registry import register_pipeline

from .registrations import NPU_REGISTRATIONS

if TYPE_CHECKING:
    from xllm.python_v2.model_executor.runtime_input import PlatformExecutor

_INITIALIZED = False


def initialize_runtime() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    for registration in NPU_REGISTRATIONS:
        register_pipeline("npu", registration)
    _INITIALIZED = True


def create_executor(
    model: object,
    config: dict[str, object],
    max_seqs_per_batch: int,
    acl_graph_decode_batch_size_limit: int | None = None,
    *,
    distributed_groups: Mapping[str, object] | None = None,
) -> PlatformExecutor:
    from .executor import NpuExecutor

    return NpuExecutor(
        model,  # type: ignore[arg-type]
        config,
        max_seqs_per_batch,
        acl_graph_decode_batch_size_limit,
        distributed_groups=distributed_groups,
    )
