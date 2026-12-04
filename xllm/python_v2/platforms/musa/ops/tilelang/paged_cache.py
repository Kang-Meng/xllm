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

"""Copy strided K/V projections into paged caches in a single launch."""

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _store_kernel(heads: int, head_dim: int, dtype: str, cache_dtype: str, slot_dtype: str) -> object:
    tokens = T.dynamic("tokens")
    slots = T.dynamic("slots")
    key_strides = tuple(T.dynamic(f"key_stride_{i}") for i in range(3))
    value_strides = tuple(T.dynamic(f"value_stride_{i}") for i in range(3))
    width = heads * head_dim

    @T.prim_func
    def _kernel(
        indices: T.Tensor((tokens,), slot_dtype),
        keys: T.StridedTensor((tokens, heads, head_dim), key_strides, dtype),
        values: T.StridedTensor((tokens, heads, head_dim), value_strides, dtype),
        key_cache: T.Tensor((slots, width), cache_dtype),
        value_cache: T.Tensor((slots, width), cache_dtype),
    ) -> None:
        with T.Kernel(T.ceildiv(width, 1024), tokens, threads=256) as (block, token):
            for offset in T.Parallel(1024):
                column = block * 1024 + offset
                if column < width and indices[token] >= 0:
                    if cache_dtype == "float8_e4m3fn" and dtype != cache_dtype:
                        key_cache[indices[token], column] = T.cast(
                            T.min(
                                448.0,
                                T.max(-448.0, T.cast(keys[token, column // head_dim, column % head_dim], "float32")),
                            ),
                            cache_dtype,
                        )
                        value_cache[indices[token], column] = T.cast(
                            T.min(
                                448.0,
                                T.max(-448.0, T.cast(values[token, column // head_dim, column % head_dim], "float32")),
                            ),
                            cache_dtype,
                        )
                    else:
                        key_cache[indices[token], column] = keys[token, column // head_dim, column % head_dim]
                        value_cache[indices[token], column] = values[token, column // head_dim, column % head_dim]

    return _kernel


def store_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    if key_cache.dtype != value_cache.dtype or keys.dtype != values.dtype:
        raise ValueError("MUSA paged K/V must use matching key/value dtypes")
    if key_cache.dtype != keys.dtype and (keys.dtype != torch.bfloat16 or key_cache.dtype != torch.float8_e4m3fn):
        raise ValueError("MUSA paged writes only support same-dtype copies or BF16 to FP8 E4M3")
    heads, head_dim = keys.shape[1:]
    slots = slot_mapping.to(device=key_cache.device)
    _store_kernel(
        heads,
        head_dim,
        str(keys.dtype).removeprefix("torch."),
        str(key_cache.dtype).removeprefix("torch."),
        str(slots.dtype).removeprefix("torch."),
    )(
        slots,
        keys,
        values,
        key_cache.view(-1, heads * head_dim),
        value_cache.view(-1, heads * head_dim),
    )


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _query_cast_kernel(heads: int, head_dim: int) -> object:
    tokens = T.dynamic("tokens")
    strides = tuple(T.dynamic(f"stride_{i}") for i in range(3))
    width = heads * head_dim

    @T.prim_func
    def _kernel(
        query: T.StridedTensor((tokens, heads, head_dim), strides, "bfloat16"),
        output: T.Tensor((tokens, heads, head_dim), "float8_e4m3fn"),
    ) -> None:
        with T.Kernel(T.ceildiv(width, 1024), tokens, threads=256) as (block, token):
            for offset in T.Parallel(1024):
                column = block * 1024 + offset
                if column < width:
                    output[token, column // head_dim, column % head_dim] = T.cast(
                        T.min(
                            448.0, T.max(-448.0, T.cast(query[token, column // head_dim, column % head_dim], "float32"))
                        ),
                        "float8_e4m3fn",
                    )

    return _kernel


def cast_fp8_query(query: torch.Tensor) -> torch.Tensor:
    """Saturating E4M3 conversion with unit descale, including strided Q views."""
    if query.ndim != 3 or query.dtype != torch.bfloat16:
        raise ValueError("MUSA FP8 attention requires a BF16 [tokens, heads, dim] query")
    output = torch.empty(query.shape, dtype=torch.float8_e4m3fn, device=query.device)
    _query_cast_kernel(query.shape[1], query.shape[2])(query, output)
    return output
