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

import torch
import torch.nn.functional as F


def silu_and_mul(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 0 or value.shape[-1] % 2:
        raise ValueError("silu_and_mul requires an even last dimension")
    if value.device.type == "musa":
        return torch.ops.xllm_ops.silu_and_mul(value)
    gate, up = value.chunk(2, dim=-1)
    return F.silu(gate) * up
