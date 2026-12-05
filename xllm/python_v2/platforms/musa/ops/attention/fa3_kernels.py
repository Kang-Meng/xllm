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

"""MUSA paged-cache writes with persistent graph input addresses."""

import torch


def prepare_paged_query(q: torch.Tensor, cache_dtype: torch.dtype) -> torch.Tensor:
    if cache_dtype == torch.float8_e4m3fn:
        from xllm.python_v2.platforms.musa.ops.tilelang.paged_cache import cast_fp8_query

        return cast_fp8_query(q)
    if q.dtype != cache_dtype:
        raise ValueError("MUSA paged attention query/cache dtypes must agree outside FP8 E4M3")
    return q


def reshape_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.paged_cache import store_paged_cache

    store_paged_cache(slot_mapping, keys, values, key_cache, value_cache)


def prepare_paged_decode_scheduler(
    q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    page_size: int,
    *,
    kv_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    from flash_attn_interface import get_scheduler_metadata

    return get_scheduler_metadata(
        batch_size=q.shape[0],
        max_seqlen_q=1,
        max_seqlen_k=max_seq_len,
        num_heads_q=q.shape[1],
        num_heads_kv=num_kv_heads,
        headdim=q.shape[2],
        headdim_v=q.shape[2],
        cache_seqlens=kv_seq_lens,
        qkv_dtype=q.dtype if kv_dtype is None else kv_dtype,
        page_size=page_size,
        causal=True,
        num_splits=0,
    )


def paged_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    scheduler_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    from flash_attn_interface import flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        prepare_paged_query(q, key_cache.dtype).unsqueeze(1),
        key_cache,
        value_cache,
        cache_seqlens=kv_seq_lens,
        page_table=block_table,
        softmax_scale=scale,
        causal=True,
        num_splits=0 if scheduler_metadata is not None else 1,
        scheduler_metadata=scheduler_metadata,
    ).squeeze(1)


def prepare_paged_prefill_scheduler(
    q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    num_kv_heads: int,
    page_size: int,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
    *,
    num_splits: int = 0,
    kv_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    from flash_attn_interface import get_scheduler_metadata

    return get_scheduler_metadata(
        batch_size=kv_seq_lens.numel(),
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_seq_len,
        num_heads_q=q.shape[1],
        num_heads_kv=num_kv_heads,
        headdim=q.shape[2],
        headdim_v=q.shape[2],
        cache_seqlens=kv_seq_lens,
        qkv_dtype=q.dtype if kv_dtype is None else kv_dtype,
        cu_seqlens_q=cu_seqlens_q,
        page_size=page_size,
        causal=causal,
        window_size=window_size,
        num_splits=num_splits,
    )


def paged_prefill_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    scale: float,
    causal: bool,
    scheduler_metadata: torch.Tensor | None,
    window_size: tuple[int, int] = (-1, -1),
    *,
    num_splits: int = 0,
) -> torch.Tensor:
    from flash_attn_interface import flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        prepare_paged_query(q, key_cache.dtype),
        key_cache,
        value_cache,
        cache_seqlens=kv_seq_lens,
        page_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_query_len,
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
    )


def packed_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    scale: float,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    from flash_attn_interface import flash_attn_varlen_func

    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_query_len,
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
    )
