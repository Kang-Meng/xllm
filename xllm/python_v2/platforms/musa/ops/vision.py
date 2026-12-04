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

"""MUSA vision rotary with FP32 intermediates, matching Qwen3-VL."""

from __future__ import annotations

import torch

from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import packed_prefill_attention as packed_prefill_attention


def vision_rotary_mul(value: torch.Tensor, cos_full: torch.Tensor, sin_full: torch.Tensor) -> torch.Tensor:
    cos = cos_full.reshape(value.shape[0], 1, value.shape[-1]).float()
    sin = sin_full.reshape_as(cos).float()
    value_fp32 = value.float()
    first, second = value_fp32.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (value_fp32 * cos + rotated * sin).to(value.dtype)
