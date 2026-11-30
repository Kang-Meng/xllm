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

"""NPU paged-attention support kernels.

Both operators are capturable: they read only their arguments, so a decode
graph can replay them without re-planning.
"""

from __future__ import annotations

import torch

# Full bidirectional window (INT32_MAX), matching C++ kSwaIntMax.
_FULL_ATTENTION_WINDOW = 2147483647

reshape_paged_cache = torch.ops.xllm_ops.reshape_paged_cache
update_decode_graph_metadata = torch.ops.xllm_ops.update_decode_graph_metadata


def laser_attention_tnd(q, k, v, query_ends: list[int], kv_ends: list[int] | None = None) -> torch.Tensor:
    """Run packed attention, with separate query and KV ends for sequence shards."""
    return torch.ops.xllm_ops.laser_attention_tnd(q, k, v, query_ends, kv_ends)


def vision_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    actual_seq_qlen: list[int],
    actual_seq_kvlen: list[int],
    num_heads: int,
    scale: float,
    input_layout: str = "TND",
) -> torch.Tensor:
    """Run fused self-attention for ViT blocks via ``torch_npu.npu_fusion_attention``.

    Args:
        q, k, v: Query/key/value in the layout specified by ``input_layout``.
        actual_seq_qlen: Cumulative query sequence lengths.
        actual_seq_kvlen: Cumulative key/value sequence lengths.
        num_heads: Number of attention heads.
        scale: Attention scaling factor.
        input_layout: Tensor layout (default ``"TND"``).

    Returns:
        Attention output with same shape as ``q``.
    """
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen,
        head_num=num_heads,
        scale=scale,
        input_layout=input_layout,
    )[0]


def packed_infer_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    actual_seq_lengths: list[int],
    num_heads: int,
    num_key_value_heads: int,
    scale: float,
    input_layout: str = "TND",
) -> torch.Tensor:
    """Run bidirectional packed self-attention using fused infer attention.

    Cumulative sequence lengths keep media items independent. This uses the
    infer-attention operator, distinct from ``vision_fusion_attention``.
    """
    import torch_npu

    # No mask or paged KV: sparse_mode=0 selects dense attention, and the
    # full window states the bidirectional contract explicitly.
    return torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key.contiguous(),
        value=value.contiguous(),
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        scale=scale,
        input_layout=input_layout,
        sparse_mode=0,
        pre_tokens=_FULL_ATTENTION_WINDOW,
        next_tokens=_FULL_ATTENTION_WINDOW,
    )[0]


def batch_matmul_transpose(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project MLA input [T,H,D] with weight [H,D,O] into [T,H,O]."""
    return torch.ops.npu.npu_transpose_batchmatmul(
        x,
        weight,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
    )


def fusion_attention_bsnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Run unmasked BSND attention on one dense sample or batch."""
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        head_num=q.size(2),
        input_layout="BSND",
        scale=q.size(-1) ** -0.5,
    )[0]


__all__ = [
    "reshape_paged_cache",
    "update_decode_graph_metadata",
    "vision_fusion_attention",
    "packed_infer_attention",
    "fusion_attention_bsnd",
    "batch_matmul_transpose",
]
