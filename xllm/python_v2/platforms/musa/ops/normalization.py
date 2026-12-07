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


def quantize_gemma_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    keep_hidden: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.device.type != "musa"
        or x.shape[0] == 0
        or not 0 < x.shape[1] <= 8192
        or x.shape[1] % 128
    ):
        raise ValueError("MUSA fused Gemma FP8 norm requires BF16 rows with aligned K <= 8192")
    if weight.shape != (x.shape[1],) or weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("MUSA fused Gemma FP8 norm requires a matching BF16 weight")
    if residual is not None and (
        residual.shape != x.shape
        or residual.dtype != x.dtype
        or residual.device != x.device
        or not residual.is_contiguous()
    ):
        raise ValueError("MUSA fused Gemma FP8 norm requires a matching contiguous residual")
    return torch.ops.xllm_ops.gemma_rms_norm_fp8(x.contiguous(), weight.contiguous(), eps, residual, keep_hidden)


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
        return torch.ops.xllm_ops.rms_norm_gated(value, weight, gate, eps)
    fp32 = value.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float() * torch.nn.functional.silu(gate.float())).to(value.dtype)


def rms_norm_gated_fp8(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize H=128 gated norm after its original BF16 rounding."""
    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import fused_gated_norm_fp8_kernel

    if (
        x.ndim != 3
        or x.shape[-1] != 128
        or z.shape != x.shape
        or x.dtype != torch.bfloat16
        or z.dtype != x.dtype
        or weight.dtype != x.dtype
        or weight.shape != (128,)
        or x.stride(-1) != 1
        or z.stride(-1) != 1
        or x.stride(-2) != 128
        or z.stride(-2) != 128
        or z.device != x.device
        or weight.device != x.device
        or not weight.is_contiguous()
    ):
        raise ValueError("MUSA FP8 gated normalization requires BF16 H=128 inputs and a dense weight")
    rows, heads = x.shape[:2]
    quantized = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, heads), dtype=torch.float32, device=x.device)
    if rows > 0:
        fused_gated_norm_fp8_kernel(heads)(x, z, weight, quantized, scales, eps)
    return quantized.view(rows, heads * 128), scales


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

    def forward_quantized(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        keep_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        skip = x if residual is None else residual
        quantized, scales, hidden = quantize_gemma_rms_norm(x, self.weight, self.eps, residual, keep_hidden=keep_hidden)
        return quantized, scales, hidden, skip
