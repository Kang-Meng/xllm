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

"""Causal convolution with MUSA history-major cache ownership."""

import torch


def gdn_prefill_conv_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    key_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GDN prefill: width-4 causal conv, SiLU, Q/K L2 norm and QKV split."""
    return torch.ops.xllm_ops.gdn_prefill_conv_norm(
        x, weight, conv_state, state_indices, has_initial_state, cu_seqlens, key_heads
    )


def causal_conv1d_spec_verify(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.causal_conv1d_spec_verify(
        x.transpose(1, 2), weight, conv_state.transpose(1, 2), state_indices, num_accepted_tokens
    ).transpose(1, 2)


def causal_conv1d_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.causal_conv1d_prefill(
        x,
        weight,
        conv_state.transpose(-1, -2),
        state_indices,
        has_initial_state,
        cu_seqlens,
    )


def causal_conv1d_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Update one token per sequence; multi-token queries use the prefill op."""
    return torch.ops.xllm_ops.causal_conv1d_decode(
        x,
        conv_state.transpose(-1, -2),
        weight,
        state_indices,
        cu_seqlens,
    )
