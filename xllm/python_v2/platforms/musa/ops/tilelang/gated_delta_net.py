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

"""MUSA GDN launchers with [batch, heads, value, key] recurrent state."""

from __future__ import annotations

import torch


def fused_gdn_prefill_post_conv(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_key_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    normalize_qk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_packing import prepare_gdn_prefill_inputs

    return prepare_gdn_prefill_inputs(
        mixed_qkv, a, b, dt_bias, a_log, num_key_heads, key_head_dim, value_head_dim, normalize_qk
    )


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qk_normalized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from mate.gdn_kernels.tilelang.gdn_kkt_solve import kkt_solve
    from mate.gdn_kernels.tilelang.gdn_l2norm import gdn_l2norm_

    q4, k4, v4 = (part.contiguous().unsqueeze(0) for part in (q, k, v))
    g4, beta4 = g.contiguous().unsqueeze(0), beta.float().contiguous().unsqueeze(0)
    cu = cu_seqlens.to(torch.int32).contiguous()
    if not qk_normalized:
        gdn_l2norm_(q4)
        gdn_l2norm_(k4)
    a = kkt_solve(k=k4, b=beta4, cu_seqlens=cu)
    output, final_state = torch.empty_like(v4), torch.empty_like(initial_state)
    chunk_size, scale = 64, q.shape[-1] ** -0.5
    inputs = (q4, k4, v4, a, g4, beta4, initial_state, cu, output, final_state)
    from mate.gdn_kernels.tilelang.gdn_prefill import tilelang_fused_chunk_gdn_prefill

    use_state_indices, use_initial_state_mask = False, False
    # cu placeholders have the post2 ABI's seqlen shape/dtype only in this mode.
    kernel = tilelang_fused_chunk_gdn_prefill(
        H=v.shape[1],
        Hg=q.shape[1],
        DK=q.shape[-1],
        DV=v.shape[-1],
        chunk_size=chunk_size,
        scale=scale,
        accum_dtype="float32",
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=torch.float32,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        o_dtype=output.dtype,
        seqlen_dtype=torch.int32,
        use_initial_state=True,
        use_state_indices=use_state_indices,
        use_initial_state_mask=use_initial_state_mask,
        store_final_state=True,
        is_varlen=True,
        is_log_space=True,
        contiguous_states=True,
    )
    kernel(*inputs, cu, cu)
    return output.squeeze(0), final_state


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    from mate.gdn_kernels.tilelang.gdn_mtp import run_gated_delta_rule_mtp_vk_fp32

    rows, num_value_heads = a.shape
    value_head_dim, key_head_dim = initial_state.shape[-2:]
    key_dim = (mixed_qkv.shape[-1] - num_value_heads * value_head_dim) // 2
    num_key_heads = key_dim // key_head_dim
    q, k, v = mixed_qkv.split((key_dim, key_dim, num_value_heads * value_head_dim), dim=-1)
    out = torch.empty((rows, 1, num_value_heads, value_head_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    # Keep single-token decode and verification in the same MATE kernel
    # family: their Q normalization/scale association otherwise differs.
    run_gated_delta_rule_mtp_vk_fp32(
        q.reshape(rows, 1, num_key_heads, key_head_dim),
        k.reshape(rows, 1, num_key_heads, key_head_dim),
        v.reshape(rows, 1, num_value_heads, value_head_dim),
        initial_state,
        a_log,
        a.reshape(rows, 1, num_value_heads),
        dt_bias,
        b.reshape(rows, 1, num_value_heads),
        state_indices=state_indices.to(torch.int32).contiguous(),
        output=out,
        intermediate_states_buffer=None,
        scale=scale,
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.squeeze(1)


def gated_delta_rule_spec_verify(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    from mate.gdn_kernels.tilelang.gdn_mtp import run_gated_delta_rule_mtp_vk_fp32

    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import publish_gdn_verify_checkpoints

    requests, width, value_heads = a.shape
    value_dim, key_dim = state.shape[-2:]
    key_features = (mixed_qkv.shape[-1] - value_heads * value_dim) // 2
    key_heads = key_features // key_dim
    q, k, v = mixed_qkv.split((key_features, key_features, value_heads * value_dim), dim=-1)
    intermediate = torch.empty((requests, width, *state.shape[1:]), dtype=state.dtype, device=state.device)
    output = torch.empty((requests, width, value_heads, value_dim), dtype=mixed_qkv.dtype, device=state.device)
    # Read accepted checkpoints before publishing any of this step's candidates.
    accepted_indices = torch.where(
        write_indices > 0,
        torch.where(read_indices > 0, read_indices * width + num_accepted_tokens - 1, 0),
        -1,
    )
    run_gated_delta_rule_mtp_vk_fp32(
        q.reshape(requests, width, key_heads, key_dim).contiguous(),
        k.reshape(requests, width, key_heads, key_dim).contiguous(),
        v.reshape(requests, width, value_heads, value_dim).contiguous(),
        state,
        a_log,
        a.contiguous(),
        dt_bias,
        b.contiguous(),
        state_indices=accepted_indices.to(torch.int32).contiguous(),
        output=output,
        intermediate_states_buffer=intermediate,
        scale=scale,
        disable_state_update=True,
        use_qk_l2norm=True,
    )
    publish_gdn_verify_checkpoints(intermediate, state, write_indices)
    return output.reshape(requests * width, value_heads, value_dim)
