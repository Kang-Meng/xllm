# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused post-wkv gate adapted from vLLM Ascend with xLLM operation order."""

import torch
import triton
import triton.language as tl

from xllm.python.layers.deepseek_v4.common import ENGRAM_GATE_CLAMP


@triton.jit
def _engram_gate_kernel(
    hidden,
    gate_hidden,
    kv,
    q,
    k,
    mask,
    output,
    hidden_stride_t,
    hidden_stride_h,
    gate_stride_t,
    gate_stride_h,
    kv_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    mask_stride,
    HAS_MASK: tl.constexpr,
    HAS_GATE_HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    CLAMP: tl.constexpr,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    valid = col < DIM
    if HAS_GATE_HIDDEN:
        score_h = tl.load(gate_hidden + token * gate_stride_t + branch * gate_stride_h + col, valid, 0).to(tl.float32)
    else:
        score_h = tl.load(hidden + token * hidden_stride_t + branch * hidden_stride_h + col, valid, 0).to(tl.float32)
    key = tl.load(kv + token * kv_stride_t + branch * DIM + col, valid, 0).to(tl.float32)
    qw = tl.load(q + branch * q_stride_h + col * q_stride_d, valid, 0).to(tl.float32)
    kw = tl.load(k + branch * k_stride_h + col * k_stride_d, valid, 0).to(tl.float32)
    # Match the unfused FP32 operation order; do not contract the residual FMA.
    dot = tl.sum(((score_h * qw) * kw) * key, 0)
    dot = dot * tl.rsqrt(tl.sum(score_h * score_h, 0) / DIM + EPS)
    dot = dot * tl.rsqrt(tl.sum(key * key, 0) / DIM + EPS) * (DIM**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP))
    negative = dot < 0.0
    gate = tl.sigmoid(tl.where(negative, -magnitude, magnitude))
    if HAS_MASK:
        active = tl.load(mask + token * mask_stride) != 0
        gate = tl.where(active, gate, 0.0)
    value = tl.load(kv + token * kv_stride_t + HC * DIM + col, valid, 0).to(tl.float32)
    # Keep the residual out of UB until scoring reductions have finished.
    h = tl.load(hidden + token * hidden_stride_t + branch * hidden_stride_h + col, valid, 0).to(tl.float32)
    tl.store(output + (token * HC + branch) * DIM + col, h + gate * value, valid)


def fused_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    eps: float,
    *,
    clamp: float = ENGRAM_GATE_CLAMP,
    gate_hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse RMS/dot/gate/residual, keeping wkv projection outside this kernel."""
    # gate_hidden is the restored FP32 basis; hidden remains the residual basis.
    if gate_hidden is not None:
        if gate_hidden.shape != hidden.shape or gate_hidden.stride(-1) != 1:
            raise ValueError("gate_hidden must match hidden with contiguous channels")
        if gate_hidden.dtype != torch.float32 or gate_hidden.device != hidden.device:
            raise ValueError("gate_hidden must be FP32 on the hidden device")
    score_input = hidden if gate_hidden is None else gate_hidden
    tokens, branches, dim = hidden.shape
    if hidden.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("fused Engram gate requires contiguous hidden/key channels")
    output = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    if tokens:
        # Strided channel gathers can exceed A3 UB capacity during lowering.
        q_weight = q_weight.contiguous()
        k_weight = k_weight.contiguous()
        _engram_gate_kernel[(tokens, branches)](
            hidden,
            score_input,
            kv,
            q_weight,
            k_weight,
            hidden if token_mask is None else token_mask,
            output,
            hidden.stride(0),
            hidden.stride(1),
            score_input.stride(0),
            score_input.stride(1),
            kv.stride(0),
            *q_weight.stride(),
            *k_weight.stride(),
            0 if token_mask is None else token_mask.stride(0),
            HAS_MASK=token_mask is not None,
            HAS_GATE_HIDDEN=gate_hidden is not None,
            EPS=eps,
            CLAMP=clamp,
            DIM=dim,
            HC=branches,
            BLOCK=triton.next_power_of_2(dim),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output
