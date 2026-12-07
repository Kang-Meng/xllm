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

"""Dynamic E4M3 activation quantization and block-scaled MUSA GEMM."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _quantize_kernel(hidden_size: int, is_swiglu: bool = False, vector_width: int = 4) -> object:
    import tilelang
    import tilelang.language as T

    from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG

    tokens = T.dynamic("tokens")
    groups = hidden_size // 128
    lanes_per_group = 128 // vector_width
    groups_per_block = 256 // lanes_per_group
    shuffle_steps = lanes_per_group.bit_length() - 1

    @T.prim_func
    def _kernel(
        x: T.Tensor((tokens, hidden_size * (2 if is_swiglu else 1)), "bfloat16"),
        quantized: T.Tensor((tokens, hidden_size), "float8_e4m3fn"),
        scales: T.Tensor((tokens, groups), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * groups, groups_per_block), threads=256) as (block,):
            thread = T.get_thread_binding()
            group = block * groups_per_block + thread // lanes_per_group
            lane = thread % lanes_per_group
            if group < tokens * groups:
                token = group // groups
                column = (group % groups) * 128 + lane * vector_width
                values = T.alloc_local((vector_width,), "float32")
                maximum = T.alloc_local((1,), "float32")
                maximum[0] = 1e-10
                for i in T.vectorized(vector_width):
                    values[i] = T.cast(x[token, column + i], "float32")
                    if is_swiglu:
                        up = T.cast(x[token, hidden_size + column + i], "float32")
                        # Match the native SwiGLU's single BF16 output rounding
                        # before finding each activation group's scale.
                        values[i] = T.cast(T.cast(values[i] / (1.0 + T.exp(-values[i])) * up, "bfloat16"), "float32")
                for i in range(vector_width):
                    maximum[0] = T.max(maximum[0], T.abs(values[i]))
                for shift in T.unroll(shuffle_steps):
                    maximum[0] = T.max(maximum[0], T.shfl_xor(maximum[0], (lanes_per_group // 2) >> shift))
                scale = maximum[0] / 448.0
                if lane == 0:
                    scales[token, group % groups] = scale
                for i in T.vectorized(vector_width):
                    quantized[token, column + i] = T.cast(
                        T.min(448.0, T.max(-448.0, values[i] / scale)), "float8_e4m3fn"
                    )

    return tilelang.compile(_kernel, target="musa", pass_configs=_PASS_CONFIG)


def quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each row's 128-element groups, retaining FP32 (not UE8M0) scales."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128:
        raise ValueError("MUSA FP8 activations require a BF16 matrix with K divisible by 128")
    x = x.contiguous()
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((x.shape[0], x.shape[1] // 128), dtype=torch.float32, device=x.device)
    _quantize_kernel(x.shape[1], vector_width=8 if x.shape[0] >= 128 else 4)(x, quantized, scales)
    return quantized, scales


def quantize_swiglu_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse SwiGLU and per-128 quantization without a BF16 activation buffer."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 256:
        raise ValueError("MUSA FP8 SwiGLU requires packed BF16 gate/up groups divisible by 128")
    x = x.contiguous()
    hidden = x.shape[1] // 2
    quantized = torch.empty((x.shape[0], hidden), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((x.shape[0], hidden // 128), dtype=torch.float32, device=x.device)
    _quantize_kernel(hidden, True, 8 if x.shape[0] >= 128 else 4)(x, quantized, scales)
    return quantized, scales


def fp8_linear_quantized(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume already quantized row groups using the existing MATE GEMM."""
    from mate.deep_gemm import fp8_gemm_nt

    if output is None:
        output = torch.empty((quantized.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=quantized.device)
    fp8_gemm_nt((quantized, scales), (weight, weight_scales), output, backend="mudnn")
    return output


def fp8_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor, *, output: torch.Tensor | None = None
) -> torch.Tensor:
    """Execute FP8 x FP8 GEMM, without materializing a BF16 weight matrix."""
    quantized, scales = quantize_fp8(x.reshape(-1, x.shape[-1]))
    output = fp8_linear_quantized(quantized, scales, weight, weight_scales, output=output)
    return output.view(*x.shape[:-1], weight.shape[0])
