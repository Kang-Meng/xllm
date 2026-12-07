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

from collections.abc import Sequence

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.normalization import rms_norm


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sizes = (num_heads * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim)
    if qkv.device.type == "musa":
        if cos is not None or sin is not None:
            raise ValueError("MUSA fused QK RoPE requires the rotary cache and position ids")
        fused = torch.ops.xllm_ops.fused_qk_norm_rope(
            qkv,
            num_heads,
            num_kv_heads,
            num_kv_heads,
            head_dim,
            eps,
            q_weight,
            k_weight,
            cache,
            False,
            positions,
        )
        q, k, v = fused.split(sizes, dim=-1)
        return q.view(-1, num_heads, head_dim), k.view(-1, num_kv_heads, head_dim), v.view(-1, num_kv_heads, head_dim)
    q, k, v = qkv.split(sizes, dim=-1)
    q = rms_norm(q.reshape(-1, num_heads, head_dim), q_weight, eps)
    k = rms_norm(k.reshape(-1, num_kv_heads, head_dim), k_weight, eps)
    if cos is None or sin is None:
        half_cos, half_sin = cache.index_select(0, positions.to(torch.long)).chunk(2, dim=-1)
        cos = torch.cat((half_cos, half_cos), dim=-1).unsqueeze(1)
        sin = torch.cat((half_sin, half_sin), dim=-1).unsqueeze(1)

    def rotate(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return value * cos + torch.cat((-second, first), dim=-1) * sin

    return rotate(q), rotate(k), v.reshape(-1, num_kv_heads, head_dim)


class PartialRotaryEmbedding(nn.Module):
    """Rotary table that applies RoPE to a leading slice of each head."""

    def __init__(
        self,
        head_dim: int,
        rotary_dim: int,
        max_position: int,
        rope_theta: float,
        dtype: torch.dtype,
        device: torch.device,
        *,
        mrope_section: Sequence[int] = (),
        mrope_interleaved: bool = False,
    ) -> None:
        super().__init__()
        if rotary_dim <= 0 or rotary_dim % 2 or rotary_dim > head_dim:
            raise ValueError("partial rotary dimension must be positive, even, and within head_dim")
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.mrope_section = tuple(mrope_section)
        self.mrope_interleaved = mrope_interleaved
        half = rotary_dim // 2
        if self.mrope_section and (len(self.mrope_section) != 3 or sum(self.mrope_section) != half):
            raise ValueError("mRoPE sections must cover the half rotary dimension")
        axis = torch.zeros(half, dtype=torch.long, device=device)
        if self.mrope_section:
            if mrope_interleaved:
                for index, count in enumerate(self.mrope_section[1:], 1):
                    axis[index : count * 3 : 3] = index
            else:
                start = 0
                for index, count in enumerate(self.mrope_section):
                    axis[start : start + count] = index
                    start += count
        self.register_buffer("_mrope_axes", axis, persistent=False)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
        )
        positions = torch.arange(max_position, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer(
            "cos_sin_cache",
            torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype),
            persistent=False,
        )

    def build_mrope_cos_sin(self, positions: torch.Tensor) -> torch.Tensor:
        """Gather the three-axis rows consumed by the fused mRoPE operator."""
        if positions.dim() == 1:
            return self.cos_sin_cache.index_select(0, positions.to(torch.long)).repeat(1, 3)
        positions_t = positions.permute(1, 0).contiguous()
        gathered = self.cos_sin_cache.index_select(0, positions_t.reshape(-1).to(torch.long))
        return gathered.view(positions.size(1), -1)

    @staticmethod
    def _rotate_half(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def forward(self, positions: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        rotary, passthrough = value.split((self.rotary_dim, self.head_dim - self.rotary_dim), dim=-1)
        half = self.rotary_dim // 2
        if positions.ndim == 1:
            cached = self.cos_sin_cache.index_select(0, positions.to(torch.long))
        else:
            if positions.ndim != 2 or positions.shape[0] != 3 or not self.mrope_section:
                raise ValueError("mRoPE positions require [3, tokens] and three configured sections")
            cached_axes = self.cos_sin_cache.index_select(0, positions.to(torch.long).reshape(-1)).view(
                3, positions.shape[1], -1
            )
            columns = torch.arange(half, device=positions.device)
            cos_half = cached_axes[self._mrope_axes, :, columns].transpose(0, 1)
            sin_half = cached_axes[self._mrope_axes, :, columns + half].transpose(0, 1)
            cached = torch.cat((cos_half, sin_half), dim=-1)
        cos = torch.cat((cached[..., :half], cached[..., :half]), dim=-1).unsqueeze(1)
        sin = torch.cat((cached[..., half:], cached[..., half:]), dim=-1).unsqueeze(1)
        rotated = rotary * cos + self._rotate_half(rotary) * sin
        return torch.cat((rotated, passthrough), dim=-1)
