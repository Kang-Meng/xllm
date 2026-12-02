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

"""Platform-neutral request envelope shared by runtime executors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from .model_input import ModelInput


@dataclass(frozen=True, slots=True)
class RuntimeInput:
    """Opaque C++ invocation data passed through the common Python entry."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    metadata: object
    input_embedding: torch.Tensor | None = None
    layer_synchronizer: object | None = None
    expert_load_data: torch.Tensor | None = None
    eplb_decode_token_mask: torch.Tensor | None = None
    is_graph_warmup: bool = False
    input_batch_metadata: object | None = None
    layer_load_synchronizer: object | None = None
    layers_per_event: int = 1
    draft_load_event_index: int | None = None
    multimodal_inputs: object | None = None
    sampling_input: object | None = None
    mtp_draft_step: int = 0
    adapter_ids: object | None = None
    q_seq_lens: object | None = None


class PlatformExecutor(Protocol):
    """Platform-specific implementation behind the common C++ entry."""

    def bind_kv_caches(self, kv_caches: Sequence[object]) -> None: ...

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool: ...

    def set_device_only_decode_inputs(self, enabled: bool) -> None: ...

    def reset_graphs(self) -> None: ...

    def warmup(self, inputs: ModelInput) -> None: ...

    def execute(self, inputs: RuntimeInput) -> object: ...


__all__ = ["PlatformExecutor", "RuntimeInput"]
