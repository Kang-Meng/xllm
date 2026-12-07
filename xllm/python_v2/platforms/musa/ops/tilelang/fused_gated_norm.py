# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.5 H=128 gated RMSNorm with optional fused FP8 quantization.

Normalization, weight multiplication and SiLU use FP32 intermediates, rounding
to BF16 before storing or selecting FP8 scales. Token strides may include
packed projection fields.
"""

import tilelang
import tilelang.language as T

_LOG2_E = 1.4426950408889634

_PASS_CONFIG = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
}


@T.macro
def _gated_norm_values(
    x: T.Buffer,
    z: T.Buffer,
    weight: T.Buffer,
    token: T.int32,
    head: T.int32,
    lane: T.int32,
    eps: T.float32,
    values: T.Buffer,
) -> None:
    xf = T.alloc_local((4,), "float32")
    sum_sq = T.alloc_local((1,), "float32")
    sum_sq[0] = 0.0
    for index in T.vectorized(4):
        xf[index] = T.cast(x[token, head, lane * 4 + index], "float32")
    for index in range(4):
        sum_sq[0] += xf[index] * xf[index]
    for shift in T.unroll(5):
        sum_sq[0] += T.shfl_xor(sum_sq[0], 16 >> shift)
    rstd = T.rsqrt(sum_sq[0] / 128 + eps)
    for index in T.vectorized(4):
        column = lane * 4 + index
        zf = T.cast(z[token, head, column], "float32")
        normalized = xf[index] * rstd * T.cast(weight[column], "float32") * zf / (1.0 + T.exp2(-zf * _LOG2_E))
        # Preserve the separate norm's BF16 rounding before scale selection.
        values[index] = T.cast(T.cast(normalized, "bfloat16"), "float32")


@T.macro
def _gated_norm_row(
    x: T.Buffer,
    z: T.Buffer,
    weight: T.Buffer,
    out: T.Buffer,
    token: T.int32,
    head: T.int32,
    lane: T.int32,
    eps: T.float32,
) -> None:
    values = T.alloc_local((4,), "float32")
    _gated_norm_values(x, z, weight, token, head, lane, eps, values)
    for index in T.vectorized(4):
        out[token, head, lane * 4 + index] = T.cast(values[index], "bfloat16")


@tilelang.jit(pass_configs=_PASS_CONFIG)
def fused_gated_norm_kernel(heads: int) -> object:
    tokens = T.dynamic("tokens")
    x_stride = T.dynamic("x_stride")
    z_stride = T.dynamic("z_stride")

    @T.prim_func
    def _kernel(
        x: T.StridedTensor((tokens, heads, 128), (x_stride, 128, 1), "bfloat16"),
        z: T.StridedTensor((tokens, heads, 128), (z_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        out: T.Tensor((tokens, heads, 128), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * heads, 8), threads=256) as (block,):
            thread = T.get_thread_binding()
            row = block * 8 + thread // 32
            lane = thread % 32
            if row < tokens * heads:
                token = row // heads
                head = row % heads
                _gated_norm_row(x, z, weight, out, token, head, lane, eps)

    return _kernel


@T.macro
def _gated_norm_quant_row(
    x: T.Buffer,
    z: T.Buffer,
    weight: T.Buffer,
    quantized: T.Buffer,
    scales: T.Buffer,
    token: T.int32,
    head: T.int32,
    lane: T.int32,
    eps: T.float32,
) -> None:
    values = T.alloc_local((4,), "float32")
    maximum = T.alloc_local((1,), "float32")
    maximum[0] = 1e-10
    _gated_norm_values(x, z, weight, token, head, lane, eps, values)
    for index in range(4):
        maximum[0] = T.max(maximum[0], T.abs(values[index]))
    for shift in T.unroll(5):
        maximum[0] = T.max(maximum[0], T.shfl_xor(maximum[0], 16 >> shift))
    scale = maximum[0] / 448.0
    if lane == 0:
        scales[token, head] = scale
    for index in T.vectorized(4):
        quantized[token, head, lane * 4 + index] = T.cast(
            T.min(448.0, T.max(-448.0, values[index] / scale)), "float8_e4m3fn"
        )


@tilelang.jit(pass_configs=_PASS_CONFIG)
def fused_gated_norm_fp8_kernel(heads: int) -> object:
    tokens = T.dynamic("tokens")
    x_stride = T.dynamic("x_stride")
    z_stride = T.dynamic("z_stride")

    @T.prim_func
    def _kernel(
        x: T.StridedTensor((tokens, heads, 128), (x_stride, 128, 1), "bfloat16"),
        z: T.StridedTensor((tokens, heads, 128), (z_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        quantized: T.Tensor((tokens, heads, 128), "float8_e4m3fn"),
        scales: T.Tensor((tokens, heads), "float32"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * heads, 8), threads=256) as (block,):
            thread = T.get_thread_binding()
            row = block * 8 + thread // 32
            if row < tokens * heads:
                _gated_norm_quant_row(x, z, weight, quantized, scales, row // heads, row % heads, thread % 32, eps)

    return _kernel
