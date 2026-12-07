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

"""Prepare dense convolution Q/K/V and precision-preserving GDN gate inputs."""

import math

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@T.macro
def _compute_prefill_gate(a: T.float32, bias: T.float32, a_log: T.float32) -> T.float32:
    value = a + bias
    # Match MUSA torch's FP32 exp and softplus, including its rounded 1+exp
    # and threshold. expf/log1pf change the gate values despite equivalence.
    softplus = T.if_then_else(
        value > 20.0, value, T.call_extern("float32", "logf", 1.0 + T.call_extern("float32", "__expf", value))
    )
    return -T.call_extern("float32", "__expf", a_log) * softplus


@T.macro
def _compute_prefill_beta(b: T.float32) -> T.float32:
    sigmoid = 1.0 / (1.0 + T.call_extern("float32", "expf", -b))
    # Preserve the BF16 sigmoid rounding before promotion for MATE.
    return T.cast(T.cast(sigmoid, "bfloat16"), "float32")


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _prefill_gate_kernel(heads: int) -> object:
    tokens = T.dynamic("tokens")
    a_stride = T.dynamic("a_stride")
    b_stride = T.dynamic("b_stride")

    @T.prim_func
    def _kernel(
        a: T.StridedTensor((tokens, heads), (a_stride, 1), "bfloat16"),
        b: T.StridedTensor((tokens, heads), (b_stride, 1), "bfloat16"),
        bias: T.Tensor((heads,), "float32"),
        a_log: T.Tensor((heads,), "float32"),
        g: T.Tensor((tokens, heads), "float32"),
        beta: T.Tensor((tokens, heads), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * heads, 256), threads=256) as (block,):
            index = block * 256 + T.get_thread_binding()
            row, head = index // heads, index % heads
            if row < tokens:
                g[row, head] = _compute_prefill_gate(T.cast(a[row, head], "float32"), bias[head], a_log[head])
                beta[row, head] = _compute_prefill_beta(T.cast(b[row, head], "float32"))

    return _kernel


def prepare_gdn_prefill_gates(
    a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor, a_log: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.empty_like(a, dtype=torch.float32)
    beta = torch.empty_like(b, dtype=torch.float32)
    if a.numel() > 0:
        _prefill_gate_kernel(a.shape[1])(a, b, dt_bias, a_log, g, beta)
    return g, beta


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _pack_prefill_kernel(key_width: int, value_width: int, value_heads: int) -> object:
    tokens = T.dynamic("tokens")
    gate_stride = T.dynamic("gate_stride")
    width = key_width * 2 + value_width
    block_size = min(2048, math.gcd(key_width, value_width))

    @T.prim_func
    def _kernel(
        mixed_qkv: T.Tensor((tokens, width), "bfloat16"),
        a: T.StridedTensor((tokens, value_heads), (gate_stride, 1), "bfloat16"),
        b: T.StridedTensor((tokens, value_heads), (gate_stride, 1), "bfloat16"),
        bias: T.Tensor((value_heads,), "float32"),
        a_log: T.Tensor((value_heads,), "float32"),
        q: T.Tensor((tokens, key_width), "bfloat16"),
        k: T.Tensor((tokens, key_width), "bfloat16"),
        v: T.Tensor((tokens, value_width), "bfloat16"),
        g: T.Tensor((tokens, value_heads), "float32"),
        beta_fp32: T.Tensor((tokens, value_heads), "float32"),
    ) -> None:
        with T.Kernel(tokens * T.ceildiv(width, block_size), threads=256) as (block,):
            values = T.alloc_fragment((block_size,), "bfloat16")
            key_blocks = key_width // block_size
            value_blocks = value_width // block_size
            if block < tokens * key_blocks:
                q_token = block // key_blocks
                q_column = (block % key_blocks) * block_size
                T.copy(mixed_qkv[q_token, q_column : q_column + block_size], values)
                T.copy(values, q[q_token, q_column : q_column + block_size])
                if q_column == 0:
                    for head in T.Parallel(value_heads):
                        g[q_token, head] = _compute_prefill_gate(
                            T.cast(a[q_token, head], "float32"), bias[head], a_log[head]
                        )
                        beta_fp32[q_token, head] = _compute_prefill_beta(T.cast(b[q_token, head], "float32"))
            elif block < tokens * key_blocks * 2:
                k_block = block - tokens * key_blocks
                k_token = k_block // key_blocks
                k_column = (k_block % key_blocks) * block_size
                T.copy(mixed_qkv[k_token, k_column + key_width : k_column + key_width + block_size], values)
                T.copy(values, k[k_token, k_column : k_column + block_size])
            else:
                v_block = block - tokens * key_blocks * 2
                v_token = v_block // value_blocks
                v_column = (v_block % value_blocks) * block_size
                T.copy(mixed_qkv[v_token, v_column + key_width * 2 : v_column + key_width * 2 + block_size], values)
                T.copy(values, v[v_token, v_column : v_column + block_size])

    return _kernel


@tilelang.jit(
    pass_configs=_PASS_CONFIG,
    compile_flags=[
        "-O3",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
        "-mllvm",
        "-mtgpu-combine-fop-instr=1",
    ],
)
def _pack_normalized_prefill_kernel(key_width: int, value_width: int, value_heads: int) -> object:
    tokens = T.dynamic("tokens")
    gate_stride = T.dynamic("gate_stride")
    width = key_width * 2 + value_width
    heads = width // 128
    key_heads = key_width // 128

    @T.prim_func
    def _kernel(
        mixed_qkv: T.Tensor((tokens, width), "bfloat16"),
        a: T.StridedTensor((tokens, value_heads), (gate_stride, 1), "bfloat16"),
        b: T.StridedTensor((tokens, value_heads), (gate_stride, 1), "bfloat16"),
        bias: T.Tensor((value_heads,), "float32"),
        a_log: T.Tensor((value_heads,), "float32"),
        q: T.Tensor((tokens, key_width), "bfloat16"),
        k: T.Tensor((tokens, key_width), "bfloat16"),
        v: T.Tensor((tokens, value_width), "bfloat16"),
        g: T.Tensor((tokens, value_heads), "float32"),
        beta_fp32: T.Tensor((tokens, value_heads), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * heads, 16), threads=64) as (block,):
            tid = T.get_thread_binding()
            lane = tid % 4
            row = block * 16 + tid // 4
            token = row // heads
            head = row % heads
            # Match MATE: 32 serial products per lane, followed by two XOR reductions.
            x = T.alloc_local((32,), "float32")
            norm = T.alloc_local((1,), "float32")
            if row < tokens * heads:
                norm[0] = 0.0
                for i in T.vectorized(32):
                    x[i] = T.cast(mixed_qkv[token, head * 128 + lane * 32 + i], "float32")
                    norm[0] += x[i] * x[i]
                for offset in T.unroll(2):
                    norm[0] += T.shfl_xor(norm[0], 2 >> offset)
                # Keep each vectorized store inside its head guard; TileLang
                # otherwise hoists Q copies and lets other heads overwrite them.
                if head < key_heads:
                    for i in T.vectorized(32):
                        q[token, head * 128 + lane * 32 + i] = T.cast(x[i] * T.rsqrt(norm[0] + 1e-6), "bfloat16")
                elif head < key_heads * 2:
                    for i in T.vectorized(32):
                        k[token, (head - key_heads) * 128 + lane * 32 + i] = T.cast(
                            x[i] * T.rsqrt(norm[0] + 1e-6), "bfloat16"
                        )
                else:
                    for i in T.vectorized(32):
                        v[token, (head - key_heads * 2) * 128 + lane * 32 + i] = T.cast(x[i], "bfloat16")
                if head == 0:
                    for gate in T.serial(T.ceildiv(value_heads, 4)):
                        gate_head = gate * 4 + lane
                        if gate_head < value_heads:
                            g[token, gate_head] = _compute_prefill_gate(
                                T.cast(a[token, gate_head], "float32"), bias[gate_head], a_log[gate_head]
                            )
                            beta_fp32[token, gate_head] = _compute_prefill_beta(T.cast(b[token, gate_head], "float32"))

    return _kernel


def prepare_gdn_prefill_inputs(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    key_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    normalize_qk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if normalize_qk and (key_head_dim != 128 or value_head_dim != 128 or mixed_qkv.dtype != torch.bfloat16):
        raise ValueError("fused GDN Q/K normalization requires BF16 heads of width 128")
    tokens = mixed_qkv.shape[0]
    value_heads = a.shape[-1]
    key_width = key_heads * key_head_dim
    value_width = value_heads * value_head_dim
    q = torch.empty((tokens, key_heads, key_head_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    k = torch.empty_like(q)
    v = torch.empty((tokens, value_heads, value_head_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    g = torch.empty_like(a, dtype=torch.float32)
    beta_fp32 = torch.empty_like(b, dtype=torch.float32)
    kernel = _pack_normalized_prefill_kernel if normalize_qk else _pack_prefill_kernel
    kernel(key_width, value_width, value_heads)(
        mixed_qkv,
        a,
        b,
        dt_bias,
        a_log,
        q.view(tokens, key_width),
        k.view(tokens, key_width),
        v.view(tokens, value_width),
        g,
        beta_fp32,
    )
    return q, k, v, g, beta_fp32
