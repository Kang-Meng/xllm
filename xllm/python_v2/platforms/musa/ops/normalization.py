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

import torch
import torch.nn as nn


def rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if value.device.type == "musa":
        return torch.ops.xllm_ops.rms_norm(value, weight, eps)
    fp32 = value.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(value.dtype)


def fused_add_rms_norm(
    value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if value.device.type == "musa":
        return torch.ops.xllm_ops.fused_add_rms_norm(value, residual, weight, eps)
    summed = value + residual
    return rms_norm(summed, weight, eps), summed


class RMSNorm(nn.Module):
    """RMSNorm with optional fused residual-add, matching xLLM's apply_norm.

    - ``forward(x)`` -> normed x
    - ``forward(x, residual)`` -> (normed(x + residual), x + residual)
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return rms_norm(x, self.weight, self.eps)
        return fused_add_rms_norm(x, residual, self.weight, self.eps)


def gemma_rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Base eager Gemma normalization with FP32 additive-gamma arithmetic."""
    if value.device.type == "musa":
        return torch.ops.xllm_ops.gemma_rms_norm(value, weight, eps)
    fp32 = value.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(value.dtype)


def fused_add_gemma_rms_norm(
    value: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve FP32 residual addition before the Gemma normalization."""
    if value.device.type == "musa":
        return torch.ops.xllm_ops.fused_add_gemma_rms_norm(value, residual, weight, eps)
    summed = value.float() + residual.float()
    return gemma_rms_norm(summed, weight, eps).to(value.dtype), summed.to(value.dtype)


def rms_norm_gated(value: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if value.device.type == "musa":
        if value.shape[-1] == 128 and value.dtype == gate.dtype == weight.dtype == torch.bfloat16:
            from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import fused_gated_norm_kernel

            output = torch.empty(value.shape, dtype=value.dtype, device=value.device)
            fused_gated_norm_kernel(value.shape[1])(value, gate, weight, output, eps)
            return output
        return torch.ops.xllm_ops.gated_layer_norm(value, weight, gate, eps)
    fp32 = value.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float() * torch.nn.functional.silu(gate.float())).to(value.dtype)


class GemmaRMSNorm(nn.Module):
    """Checkpoint-compatible additive-gamma RMSNorm."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype, device=device))

    def forward(
        self,
        value: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return gemma_rms_norm(value, self.weight, self.eps)
        return fused_add_gemma_rms_norm(value, residual, self.weight, self.eps)
