# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Grouped block-wise dynamic convolution operators."""

from __future__ import annotations

import torch
import torch.nn as nn


class BlockGroupedConv(nn.Module):
    """Apply an N-tap dynamic grouped convolution within proposal blocks."""

    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or taps <= 0 or block_size <= 0:
            raise ValueError("block convolution geometry must be positive")
        if taps > block_size:
            raise ValueError("block convolution taps must not exceed block size")
        if group_size <= 0 or hidden_size % group_size:
            raise ValueError("block convolution group size must divide hidden size")
        self.taps = taps
        self.group_size = group_size
        self.block_size = block_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.empty(2, taps, hidden_size, dtype=dtype, device=device))
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            dtype=dtype,
            device=device,
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden).view(hidden.size(0), 2, self.taps, self.num_groups)
        return self._convolve(hidden, coefficients[:, 0], self.base_kernel[0]), coefficients[:, 1]

    def finish(self, hidden: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return self._convolve(hidden, coefficients, self.base_kernel[1])

    def _convolve(self, hidden: torch.Tensor, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden.size(0)
        if num_tokens == 0:
            return hidden.new_empty((0, self.num_groups * self.group_size))
        if num_tokens % self.block_size:
            raise ValueError("block convolution rows must contain complete blocks")
        num_blocks = num_tokens // self.block_size
        blocks = hidden.view(num_blocks, self.block_size, self.num_groups, self.group_size)
        coefficients = base.view(1, self.taps, self.num_groups, self.group_size) + delta.unsqueeze(-1)
        coefficients = coefficients.view(
            num_blocks,
            self.block_size,
            self.taps,
            self.num_groups,
            self.group_size,
        )
        output = coefficients[:, :, 0] * blocks
        for tap in range(1, self.taps):
            output[:, tap:] += coefficients[:, tap:, tap] * blocks[:, : self.block_size - tap]
        return output.reshape(num_tokens, self.num_groups * self.group_size)


__all__ = ["BlockGroupedConv"]
