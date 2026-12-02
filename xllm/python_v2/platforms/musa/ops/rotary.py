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


class RotaryEmbedding(nn.Module):
    """Holds the NEOX-style RoPE cos/sin cache in the exact layout the fused
    ``xllm_ops.fused_qk_norm_rope`` kernel expects.

    ``cos_sin_cache`` is a single ``[max_position, head_dim]`` tensor whose first
    ``head_dim/2`` columns are ``cos(freqs)`` and last ``head_dim/2`` are
    ``sin(freqs)`` (``freqs = outer(positions, inv_freq)``). This matches C++
    ``MRotaryEmbedding::precomputed_cos_sin_cache()`` so both paths use identical
    rotary tables. Built on ``device`` in the model dtype to match C++ exactly.
    """

    cos_sin_cache: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        rope_theta: float,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(max_position, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # [max_position, head_dim/2]
        cos_half = freqs.cos()  # [max_position, head_dim/2]
        sin_half = freqs.sin()
        if dtype is not None:
            cos_half = cos_half.to(dtype)
            sin_half = sin_half.to(dtype)

        cos_sin_cache = torch.cat([cos_half, sin_half], dim=-1)
        self.register_buffer("cos_sin_cache", cos_sin_cache.contiguous(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index into the cache and return per-token (cos, sin).

        Returns cos/sin as ``[1, num_tokens, 1, head_dim]``.
        """
        num_tokens = positions.size(0)
        cos_half, sin_half = self.cos_sin_cache.index_select(0, positions.to(torch.long)).chunk(2, dim=-1)
        cos = torch.cat((cos_half, cos_half), dim=-1).view(1, num_tokens, 1, self.head_dim)
        sin = torch.cat((sin_half, sin_half), dim=-1).view(1, num_tokens, 1, self.head_dim)
        return cos, sin


def gather_half_rope_cos_sin(cos_sin_cache: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-token ``(cos_half, sin_half)`` rows from a cache built by
    :class:`RotaryEmbedding` (first half cos, second half sin)."""
    cos_sin = cos_sin_cache.index_select(0, positions.to(torch.long))
    half = cos_sin.size(-1) // 2
    return cos_sin[..., :half], cos_sin[..., half:]


def apply_rotary_half(x: torch.Tensor, half_cos: torch.Tensor, half_sin: torch.Tensor) -> torch.Tensor:
    """NEOX rotate-half RoPE from half-width cos/sin rows.

    ``x``: [num_tokens, num_heads, head_dim]; ``half_cos``/``half_sin``:
    [num_tokens, head_dim // 2] (as returned by :func:`gather_half_rope_cos_sin`),
    broadcast over heads.
    """
    cos = half_cos.unsqueeze(1)
    sin = half_sin.unsqueeze(1)
    half = half_cos.size(-1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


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
    ) -> None:
        super().__init__()
        if rotary_dim <= 0 or rotary_dim % 2 or rotary_dim > head_dim:
            raise ValueError("partial rotary dimension must be positive, even, and within head_dim")
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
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
        cached = self.cos_sin_cache.index_select(0, positions.to(torch.long))
        half = self.rotary_dim // 2
        cos = torch.cat((cached[..., :half], cached[..., :half]), dim=-1).unsqueeze(1)
        sin = torch.cat((cached[..., half:], cached[..., half:]), dim=-1).unsqueeze(1)
        rotated = rotary * cos + self._rotate_half(rotary) * sin
        return torch.cat((rotated, passthrough), dim=-1)
