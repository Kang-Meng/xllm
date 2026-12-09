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

"""NPU mixture-of-experts kernels."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch_npu

from xllm.python.kernels_npu.constants import FRACTAL_NZ_FORMAT

# Absolute import (not a relative one): several test suites load this
# module by file path, where relative imports have no package context.
from xllm.python.kernels_npu.mxfp import (
    E8M0,
    FP4_X2,
    clipped_swiglu,
    dynamic_mx_quant,
    has_mx_dtypes,
)
from xllm.python.kernels_npu.weight_layout import format_cast_nz

# The installed torch_npu runtime uses 1 for int8. Keep this named instead of
# using a magic value at the call site.
_TORCH_INT8_DTYPE = 1


def has_dispatch_ffn_combine() -> bool:
    """Whether the installed operator package supplies fused W8A8 MoE."""
    return torch.ops.xllm_ops.has_dispatch_ffn_combine()


def dispatch_ffn_combine(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    active_mask: torch.Tensor,
    group: str,
    max_output_size: int,
    swiglu_limit: float,
) -> torch.Tensor:
    """Dispatch, run clamped W8A8 experts and combine to each source row."""
    output, _ = torch.ops.xllm_ops.dispatch_ffn_combine(
        hidden,
        weight1,
        weight2,
        expert_ids,
        scale1,
        scale2,
        weights,
        active_mask,
        group,
        max_output_size,
        swiglu_limit,
    )
    return output


def pack_expert_weight_nz(weight: torch.Tensor) -> torch.Tensor:
    """Pack CPU BF16 [E, N, K] weights for CANN's NZ batch matmul."""
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16 or weight.ndim != 3:
        raise ValueError("expert NZ packing expects a CPU BF16 [E, N, K] weight")
    experts, n, k = weight.shape
    if not n or not k or n % 16 or k % 16:
        raise ValueError("expert NZ weight dimensions must be positive and aligned to 16")
    return weight.contiguous().view(experts, n // 16, 16, k // 16, 16).permute(0, 1, 3, 4, 2).contiguous()


def batch_expert_matmul_nz(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply a batch of expert matrices stored as [E, N1, K1, 16, 16]."""
    return torch.ops.xllm_ops.batch_expert_matmul_nz(value, weight)


def permute_expert_slots(tokens: torch.Tensor, slots: torch.Tensor, experts: int, capacity: int) -> torch.Tensor:
    """Pack transported token rows into [expert, capacity, hidden] order."""
    packed, _ = torch_npu.npu_moe_token_permute(tokens, slots.to(torch.int32).view(-1, 1), num_out_tokens=slots.numel())
    return packed.view(experts, capacity, tokens.size(1))


def weight_expert_slots(output: torch.Tensor, weights: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Apply routing weights and restore token transport order."""
    if slots.numel() == 0:
        return torch.empty_like(output)
    return torch_npu.npu_moe_token_unpermute(output, slots.to(torch.int32), probs=weights.to(output.dtype).view(-1, 1))


def grouped_expert_matmul(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply per-expert views [E,C,K] and [E,K,N]."""
    experts, capacity, _ = value.shape
    return torch_npu.npu_grouped_matmul(
        value.unbind(0),
        weight.unbind(0),
        split_item=3,
        group_type=0,
    )[0].view(experts, capacity, -1)


def encode_mega_moe_scale(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Pack caller-prepared FP32 scale/offset into aclnnMegaMoe's int64 encoding."""
    if scale.shape != offset.shape:
        raise ValueError(
            f"MegaMoE weight scale and offset shapes must match: {tuple(scale.shape)} != {tuple(offset.shape)}"
        )
    original_shape = scale.shape
    encoded = torch_npu.npu_trans_quant_param(
        scale.contiguous().reshape(-1),
        offset.contiguous().reshape(-1),
        round_mode=0,
    )
    if encoded.dtype != torch.int64:
        raise RuntimeError(f"MegaMoE encoded weight scale must use int64 storage, got {encoded.dtype}")
    return encoded.reshape(original_shape).contiguous()


def _grouped_matmul_swiglu_quant_v2(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    group_list_type: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the W8A8 GMM v2 path with va-compatible arguments."""
    return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x=x,
        weight=[weight],
        weight_scale=[weight_scale],
        x_scale=x_scale,
        group_list=group_list,
        dequant_mode=0,
        dequant_dtype=0,
        quant_mode=0,
        quant_dtype=_TORCH_INT8_DTYPE,
        group_list_type=group_list_type,
    )


def dequant_swiglu_quant(
    x: torch.Tensor,
    weight_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    quant_scale: torch.Tensor | None = None,
    quant_offset: torch.Tensor | None = None,
    group_index: torch.Tensor | None = None,
    activate_left: bool = True,
    quant_mode: int = 1,
    swiglu_mode: int = 1,
    clamp_limit: float = 0.0,
    glu_alpha: float = 1.0,
    glu_bias: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the fused dequantization, SwiGLU, and dynamic quantization."""
    return torch.ops.xllm_ops.dequant_swiglu_quant(
        x,
        weight_scale,
        activation_scale,
        bias,
        quant_scale,
        quant_offset,
        group_index,
        activate_left,
        quant_mode,
        swiglu_mode,
        clamp_limit,
        glu_alpha,
        glu_bias,
    )


def moe_gating_top_k_hash(
    x: torch.Tensor,
    k: int,
    bias: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    tid2eid: torch.Tensor | None,
    k_group: int,
    group_count: int,
    routed_scaling_factor: float,
    eps: float,
    group_select_mode: int,
    renorm: int,
    norm_type: int,
    out_flag: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select experts with the DeepSeek-V4 hash-routing gate."""
    return torch.ops.xllm_ops.moe_gating_top_k_hash(
        x,
        k,
        bias,
        input_ids,
        tid2eid,
        k_group,
        group_count,
        routed_scaling_factor,
        eps,
        group_select_mode,
        renorm,
        norm_type,
        out_flag,
    )


def supports_cutlass_moe(device: torch.device) -> bool:
    """Return whether ``device`` has the native expert GEMMs.

    Args:
        device: Device the MoE layer will run on.

    Returns:
        Always ``False``; NPU routes grouped experts through
        :func:`grouped_moe` instead.
    """
    del device
    return False


def prepare_grouped_moe_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay out grouped expert weights for the grouped-matmul kernels.

    Args:
        w13: Gate and up projections of every expert.
        w2: Down projection of every expert.

    Returns:
        The two weights in the fractal-NZ format the grouped kernels expect.
    """
    return (
        format_cast_nz(w13),
        format_cast_nz(w2),
    )


@torch.library.custom_op("xllm_python::grouped_moe", mutates_args=())
def grouped_moe(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    topk_group: int,
    num_expert_groups: int,
    renormalize: bool,
    routed_scaling_factor: float,
    active_expert_range: list[int] | None = None,
    *,
    expert_tokens_num_type: int = 0,
    group_list_type: int = 0,
) -> torch.Tensor:
    """Route and run grouped quantized experts as one fused operator.

    Args:
        hidden_states: Hidden states of shape ``[num_tokens, hidden_size]``.
        gating_output: Router logits of shape ``[num_tokens, num_experts]``.
        w13: Quantized gate and up projections of every expert.
        w2: Quantized down projection of every expert.
        w13_scale: FP32 dequantization scales of ``w13``, prepared by the caller.
        w2_scale: BF16 dequantization scales of ``w2``, prepared by the caller.
        correction_bias: Router bias added before group selection.
        topk: Experts selected per token.
        topk_group: Groups selected per token.
        num_expert_groups: Expert groups the router splits experts into.
        renormalize: Whether to rescale the selected weights to sum to one.
        routed_scaling_factor: Model-specific scale applied to selected routing
            weights before expert computation.
        active_expert_range: ``[start, end)`` of global expert indices handled
            by this rank.  Defaults to ``[0, num_experts]`` (all experts).

    Returns:
        Hidden states of shape ``[num_tokens, hidden_size]``.
    """
    if correction_bias is not None and correction_bias.dtype != gating_output.dtype:
        correction_bias = correction_bias.to(gating_output.dtype)
    topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(
        gating_output,
        k=topk,
        bias=correction_bias,
        k_group=topk_group,
        group_count=num_expert_groups,
        group_select_mode=1,
        renorm=1 if renormalize else 0,
        norm_type=1,
        routed_scaling_factor=routed_scaling_factor,
        eps=1e-20,
    )
    num_tokens = hidden_states.shape[0]
    num_experts = gating_output.shape[1]
    expert_range = active_expert_range if active_expert_range is not None else [0, num_experts]
    sorted_hidden_i8, expanded_row_idx, group_list, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=num_tokens * topk,
        expert_num=num_experts,
        # GMM v2 consumes cumulative expert-token offsets.
        expert_tokens_num_type=expert_tokens_num_type,
        expert_tokens_num_flag=True,
        active_expert_range=expert_range,
        quant_mode=1,
    )
    num_local_experts = expert_range[1] - expert_range[0]
    if group_list.numel() > num_local_experts:
        group_list = group_list[:num_local_experts]
    act_i8, act_pt = _grouped_matmul_swiglu_quant_v2(
        sorted_hidden_i8,
        w13,
        w13_scale,
        pertoken_scale,
        group_list,
        group_list_type=group_list_type,
    )
    output = torch.ops.npu.npu_grouped_matmul(
        x=[act_i8],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[act_pt],
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    if expert_range[0] != 0 or expert_range[1] != num_experts:
        local_mask = (topk_ids >= expert_range[0]) & (topk_ids < expert_range[1])
        topk_weights = topk_weights * local_mask
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=output,
        sorted_indices=expanded_row_idx.abs(),
        probs=topk_weights.to(output.dtype),
    )


def _group_gemm(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    per_token_scale: torch.Tensor | None,
    group_list: torch.Tensor,
    split_item: int,
    group_type: int,
    group_list_type: int,
    output_dtype: torch.dtype | None,
) -> torch.Tensor:
    outputs = torch.ops.npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=None if scale is None else [scale],
        per_token_scale=None if per_token_scale is None else [per_token_scale],
        group_list=group_list,
        split_item=split_item,
        group_type=group_type,
        group_list_type=group_list_type,
        output_dtype=output_dtype,
    )
    return outputs[0]


def grouped_moe_bf16_staged(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_total_experts: int,
    start_expert_id: int,
    num_experts_per_rank: int,
    before_gmm2: Callable[[], None] | None = None,
    before_combine: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run BF16 experts, exposing the shared branch's launch milestones."""
    active_expert_range = [
        start_expert_id,
        start_expert_id + num_experts_per_rank,
    ]
    expanded_hidden, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=hidden_states.shape[0] * topk_ids.shape[1],
        expert_num=num_total_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=active_expert_range,
        quant_mode=-1,
    )
    group_list = group_list[:num_experts_per_rank]
    gate_up = _group_gemm(
        x=expanded_hidden,
        weight=w13,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=hidden_states.dtype,
    )
    from xllm.python import kernels as _kernels

    activated = _kernels.silu_and_mul(gate_up)
    if before_gmm2 is not None:
        before_gmm2()
    expert_output = _group_gemm(
        x=activated,
        weight=w2,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=hidden_states.dtype,
    )
    if before_combine is not None:
        before_combine()
    has_remote_experts = num_experts_per_rank != num_total_experts
    if has_remote_experts:
        # Mode 3 consumes the gather map unchanged and skips -1 routes. The
        # view is metadata only: row offsets still address the flat FFN buffer.
        return torch_npu.npu_moe_finalize_routing(
            expert_output.view(topk_ids.shape[1], hidden_states.shape[0], hidden_states.shape[1]),
            None,
            None,
            None,
            topk_weights,
            expanded_row_idx,
            None,
            drop_pad_mode=3,
        )
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=expert_output,
        sorted_indices=expanded_row_idx,
        probs=topk_weights,
    )


@torch.library.custom_op("xllm_python::grouped_moe_bf16", mutates_args=())
def grouped_moe_bf16(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_total_experts: int,
    start_expert_id: int,
    num_experts_per_rank: int,
) -> torch.Tensor:
    return grouped_moe_bf16_staged(
        hidden_states,
        topk_weights,
        topk_ids,
        w13,
        w2,
        num_total_experts,
        start_expert_id,
        num_experts_per_rank,
    )


@grouped_moe_bf16.register_fake
def _grouped_moe_bf16_fake(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_total_experts: int,
    start_expert_id: int,
    num_experts_per_rank: int,
) -> torch.Tensor:
    del (
        topk_weights,
        topk_ids,
        w13,
        w2,
        num_total_experts,
        start_expert_id,
        num_experts_per_rank,
    )
    return torch.empty_like(hidden_states)


def _grouped_moe_with_selected_experts_impl(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_offset: torch.Tensor | None = None,
    w2_offset: torch.Tensor | None = None,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Run grouped quantized experts with pre-computed routing (no gate).

    The routing and W8A8 grouped-matmul sequence mirrors the native NPU
    ``FusedMoEImpl::select_experts`` and ``forward_expert`` paths. The caller
    supplies BF16 hidden states, INT32 expert IDs, FP32 gate/up scales, and
    BF16 down scales.
    """
    num_tokens = hidden_states.shape[0]
    expert_num, local_expert_count = _ep_local_expert_counts(num_total_experts, num_experts_per_rank, w13.shape[0])
    active_range = [start_expert_id, start_expert_id + local_expert_count]
    if start_expert_id < 0 or active_range[1] > expert_num:
        raise ValueError(f"active expert range {active_range} is outside [0, {expert_num})")
    if w13.shape[0] != local_expert_count or w2.shape[0] != local_expert_count:
        raise ValueError("local expert count must match the first dimension of w13 and w2")
    expanded_hidden, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=num_tokens * topk_ids.size(-1),
        expert_num=expert_num,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=active_range,
        quant_mode=-1,
    )
    from xllm.python import kernels as _kernels

    sorted_hidden_i8, pertoken_scale = _kernels.dynamic_quant(expanded_hidden)
    if pertoken_scale is None:
        raise RuntimeError("dynamic_quant did not return a per-token scale")
    if expert_tokens.numel() < local_expert_count:
        raise RuntimeError("npu_moe_init_routing_v2 returned fewer groups than local experts")
    group_list = expert_tokens[:local_expert_count]
    gemm1_out = _group_gemm(
        x=sorted_hidden_i8,
        weight=w13,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=torch.int32,
    )
    act_i8, act_pt = _kernels.dequant_swiglu_quant(
        x=gemm1_out,
        weight_scale=w13_scale,
        activation_scale=pertoken_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=group_list,
        activate_left=True,
        quant_mode=1,
        swiglu_mode=1,
        clamp_limit=swiglu_limit,
        glu_alpha=1.0,
        glu_bias=0.0,
    )
    del w13_offset, w2_offset
    output = _group_gemm(
        x=act_i8,
        weight=w2,
        scale=w2_scale,
        per_token_scale=act_pt,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=hidden_states.dtype,
    )
    local_mask = (topk_ids >= active_range[0]) & (topk_ids < active_range[1])
    local_topk_weights = topk_weights * local_mask
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=output,
        sorted_indices=expanded_row_idx.abs(),
        probs=local_topk_weights.to(output.dtype),
    )


def _ep_local_expert_counts(num_total_experts: int, num_experts_per_rank: int, local_rows: int) -> tuple[int, int]:
    """Resolve ``(expert_num, local_expert_count)`` for the EP-sharded experts.

    Single source of truth for the EP expert window. ``local_expert_count`` fixes
    the ``[start_expert_id, start_expert_id + local_expert_count)`` range this
    module masks ``topk_weights`` with (``local_mask`` below), so anything that
    has to reason about that mask -- including a caller checking whether its own
    mask will be re-applied here -- must resolve the same numbers through this
    helper instead of re-deriving the fallbacks. A non-positive count falls back
    to ``local_rows`` (``w13.shape[0]``), the long-standing kernel behaviour that
    ``DeepseekV4MoE``'s reuse guard rejects.
    """
    expert_num = num_total_experts if num_total_experts > 0 else local_rows
    local_expert_count = num_experts_per_rank if num_experts_per_rank > 0 else local_rows
    return expert_num, local_expert_count


@torch.library.custom_op("xllm_python::grouped_moe_with_selected_experts", mutates_args=())
def grouped_moe_with_selected_experts(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_offset: torch.Tensor | None = None,
    w2_offset: torch.Tensor | None = None,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
    *,
    max_rows: int | None = None,
) -> torch.Tensor:
    # Routing expands each token by top-k before quantization. Bound the
    # temporary buffers when requested while preserving token order.
    if max_rows is not None and hidden_states.shape[0] > max_rows:
        output = torch.empty_like(hidden_states)
        for start in range(0, hidden_states.shape[0], max_rows):
            rows = slice(start, start + max_rows)
            output[rows] = _grouped_moe_with_selected_experts_impl(
                hidden_states[rows],
                topk_weights[rows],
                topk_ids[rows],
                w13,
                w2,
                w13_scale,
                w2_scale,
                w13_offset,
                w2_offset,
                num_total_experts,
                start_expert_id,
                num_experts_per_rank,
                swiglu_limit,
            )
        return output
    return _grouped_moe_with_selected_experts_impl(
        hidden_states,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        w13_offset,
        w2_offset,
        num_total_experts,
        start_expert_id,
        num_experts_per_rank,
        swiglu_limit,
    )


@grouped_moe.register_fake
def _grouped_moe_fake(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    topk_group: int,
    num_expert_groups: int,
    renormalize: bool,
    routed_scaling_factor: float,
    active_expert_range: list[int] | None = None,
    *,
    expert_tokens_num_type: int = 0,
    group_list_type: int = 0,
) -> torch.Tensor:
    del (
        gating_output,
        w13,
        w2,
        w13_scale,
        w2_scale,
        correction_bias,
        topk,
        topk_group,
        num_expert_groups,
        renormalize,
        routed_scaling_factor,
        active_expert_range,
        expert_tokens_num_type,
        group_list_type,
    )
    return torch.empty_like(hidden_states)


@grouped_moe_with_selected_experts.register_fake
def _grouped_moe_with_selected_experts_fake(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_offset: torch.Tensor | None = None,
    w2_offset: torch.Tensor | None = None,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
    *,
    max_rows: int | None = None,
) -> torch.Tensor:
    del topk_weights, topk_ids, w13, w2, w13_scale, w2_scale, w13_offset, w2_offset
    del num_total_experts, start_expert_id, num_experts_per_rank, swiglu_limit, max_rows
    return torch.empty_like(hidden_states)


def _moe_with_selected_experts_mxfp4_impl(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Run MXFP4 experts with pre-computed routing (no gate).

    Mirrors :func:`_grouped_moe_with_selected_experts_impl` for DeepSeek-V4
    official FP8 checkpoints: packed-fp4 weights with ue8m0 antiquant scales
    and MXFP8 activations. ``w13``/``w2`` must already be in the layouts
    produced by :func:`xllm.python.kernels_npu.mxfp.prepare_weight_mxfp4` /
    :func:`xllm.python.kernels_npu.mxfp.prepare_scale_mxfp4` (NZ-cast transposed weight and strided
    scale view).
    """
    if not has_mx_dtypes():
        raise RuntimeError(
            "moe_with_selected_experts_mxfp4 requires MX dtypes "
            "(torch_npu.float8_e8m0fnu / float4_e2m1fn_x2); this CANN build "
            "is too old. Use a W8A8 checkpoint or upgrade the runtime."
        )
    num_tokens = hidden_states.shape[0]
    expert_num = num_total_experts if num_total_experts > 0 else w13.shape[0]
    local_expert_count = num_experts_per_rank if num_experts_per_rank > 0 else w13.shape[0]
    active_range = [start_expert_id, start_expert_id + local_expert_count]
    if start_expert_id < 0 or active_range[1] > expert_num:
        raise ValueError(f"active expert range {active_range} is outside [0, {expert_num})")
    if w13.shape[0] != local_expert_count or w2.shape[0] != local_expert_count:
        raise ValueError("local expert count must match the first dimension of w13 and w2")
    expanded_hidden, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=num_tokens * topk_ids.size(-1),
        expert_num=expert_num,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=active_range,
        quant_mode=-1,
    )
    quantized, pertoken_scale = dynamic_mx_quant(expanded_hidden)
    if expert_tokens.numel() < local_expert_count:
        raise RuntimeError("npu_moe_init_routing_v2 returned fewer groups than local experts")
    # The antiquant grouped matmul expects the prefix-sum group list
    # (group_list_type=0), unlike the quant path's per-group counts (type 1).
    group_list = torch.cumsum(expert_tokens[:local_expert_count].to(torch.int64), 0)
    gate_up = torch_npu.npu_grouped_matmul(
        x=[quantized],
        weight=[w13],
        scale=None,
        antiquant_scale=[w13_scale],
        per_token_scale=[pertoken_scale],
        bias=None,
        split_item=2,
        group_type=0,
        group_list=group_list,
        group_list_type=0,
        output_dtype=torch.bfloat16,
        per_token_scale_dtype=E8M0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=FP4_X2,
    )[0]
    act = clipped_swiglu(gate_up, swiglu_limit)
    act_quant, act_scale = dynamic_mx_quant(act)
    output = torch_npu.npu_grouped_matmul(
        x=[act_quant],
        weight=[w2],
        scale=None,
        antiquant_scale=[w2_scale],
        per_token_scale=[act_scale],
        bias=None,
        split_item=2,
        group_type=0,
        group_list=group_list,
        group_list_type=0,
        output_dtype=hidden_states.dtype,
        per_token_scale_dtype=E8M0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=FP4_X2,
    )[0]
    local_mask = (topk_ids >= active_range[0]) & (topk_ids < active_range[1])
    local_topk_weights = topk_weights * local_mask
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=output,
        sorted_indices=expanded_row_idx.abs(),
        probs=local_topk_weights.to(output.dtype),
    )


@torch.library.custom_op("xllm_python::moe_with_selected_experts_mxfp4", mutates_args=())
def moe_with_selected_experts_mxfp4(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    return _moe_with_selected_experts_mxfp4_impl(
        hidden_states,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        num_total_experts,
        start_expert_id,
        num_experts_per_rank,
        swiglu_limit,
    )


@moe_with_selected_experts_mxfp4.register_fake
def _moe_with_selected_experts_mxfp4_fake(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_total_experts: int = -1,
    start_expert_id: int = 0,
    num_experts_per_rank: int = -1,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    del topk_weights, topk_ids, w13, w2, w13_scale, w2_scale
    del num_total_experts, start_expert_id, num_experts_per_rank, swiglu_limit
    return torch.empty_like(hidden_states)


def _validate_ep_moe_w8a8_inputs(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    global_bs: int,
    x_active_mask: torch.Tensor | None,
) -> None:
    if hidden.ndim < 2:
        raise ValueError(f"EP MoE hidden must have at least 2 dimensions, got {hidden.ndim}")
    if hidden.shape[-1] == 0:
        raise ValueError("EP MoE hidden size must be greater than zero")
    if hidden.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"EP MoE hidden must use bfloat16 or float16, got {hidden.dtype}")
    if topk_ids.ndim < 2 or topk_ids.shape[-1] == 0:
        raise ValueError("EP MoE topk_ids must have at least 2 dimensions and a non-empty top-k dimension")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "EP MoE topk_weights and topk_ids shapes must match: "
            f"{tuple(topk_weights.shape)} != {tuple(topk_ids.shape)}"
        )
    num_tokens = hidden.numel() // hidden.shape[-1]
    if topk_ids.numel() != num_tokens * topk_ids.shape[-1]:
        raise ValueError(
            "EP MoE routing token count must match hidden: "
            f"expected {num_tokens}, got {topk_ids.numel() // topk_ids.shape[-1]}"
        )
    if topk_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"EP MoE topk_ids must use an integer dtype, got {topk_ids.dtype}")
    if not torch.is_floating_point(topk_weights):
        raise TypeError(f"EP MoE topk_weights must use a floating-point dtype, got {topk_weights.dtype}")
    if not group_ep:
        raise ValueError("EP MoE group_ep must be non-empty")
    if ep_size <= 1:
        raise ValueError(f"EP MoE ep_size must be greater than one, got {ep_size}")
    if ep_rank < 0 or ep_rank >= ep_size:
        raise ValueError(f"EP MoE ep_rank {ep_rank} is outside [0, {ep_size})")
    if num_experts <= 0 or num_experts % ep_size != 0:
        raise ValueError(f"EP MoE num_experts must be positive and divisible by ep_size: {num_experts} / {ep_size}")
    if global_bs != 0:
        raise ValueError("EP MoE currently requires uniform source rows and global_bs=0")

    local_experts = num_experts // ep_size
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("EP MoE weights must have expert, input, and output dimensions")
    if w13.shape[0] != local_experts or w2.shape[0] != local_experts:
        raise ValueError(
            f"EP MoE weights must contain {local_experts} local experts, got {w13.shape[0]} and {w2.shape[0]}"
        )
    if w13.dtype != torch.int8 or w2.dtype != torch.int8:
        raise TypeError(f"EP MoE W8A8 weights must use int8, got {w13.dtype} and {w2.dtype}")
    if w13.shape[1] != hidden.shape[-1] or w2.shape[2] != hidden.shape[-1] or w13.shape[2] != 2 * w2.shape[1]:
        raise ValueError("EP MoE weight dimensions must match hidden size and paired gate/up projections")
    if w13_scale.shape != (local_experts, w13.shape[2]) or w2_scale.shape != (local_experts, w2.shape[2]):
        raise ValueError("EP MoE scale shapes must match each local expert's output channels")
    if not torch.is_floating_point(w13_scale) or not torch.is_floating_point(w2_scale):
        raise TypeError(
            f"EP MoE requires ordinary floating-point W8A8 scales; got {w13_scale.dtype} and {w2_scale.dtype}"
        )

    tensors = {
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "w13": w13,
        "w2": w2,
        "w13_scale": w13_scale,
        "w2_scale": w2_scale,
    }
    for name, tensor in tensors.items():
        if tensor.device != hidden.device:
            raise ValueError(f"EP MoE {name} must be on {hidden.device}, got {tensor.device}")

    if x_active_mask is not None:
        if x_active_mask.ndim != 1 or x_active_mask.numel() != num_tokens:
            raise ValueError(f"EP MoE x_active_mask must be 1D with {num_tokens} elements")
        if x_active_mask.dtype != torch.bool:
            raise TypeError(f"EP MoE x_active_mask must use bool, got {x_active_mask.dtype}")
        if x_active_mask.device != hidden.device:
            raise ValueError(f"EP MoE x_active_mask must be on {hidden.device}, got {x_active_mask.device}")


def _ep_grouped_bf16(
    expanded: torch.Tensor,
    expert_token_nums: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Compute BF16 experts for rows already grouped by local expert."""
    if expanded.shape[0] == 0:
        return expanded.new_empty((0, w2.shape[-1]))

    from xllm.python import kernels as _kernels

    # Dispatch and GMM both use per-expert counts, not cumulative offsets.
    group_list = expert_token_nums.to(torch.int64).contiguous()
    gate_up = _group_gemm(
        x=expanded,
        weight=w13,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=expanded.dtype,
    )
    activated = _kernels.silu_and_mul(gate_up)
    return _group_gemm(
        x=activated,
        weight=w2,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=expanded.dtype,
    )


@torch.library.custom_op("xllm_python::ep_moe_bf16", mutates_args=())
def ep_moe_bf16(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    x_active_mask: torch.Tensor,
) -> torch.Tensor:
    """Dispatch BF16 source rows, compute local experts, and combine to source.

    The caller supplies uniform padded source rows and owns capacity admission,
    source ownership, shared experts, and output cropping. Every rank participates
    even when its source mask is empty or its local experts receive no work.
    """
    expert_ids = topk_ids.to(torch.int32).contiguous()
    # Preserve Qwen's BF16 routing-weight rounding before MC2's FP32 interface.
    expert_scales = topk_weights.to(hidden.dtype).to(torch.float32).contiguous()
    active_mask = x_active_mask.to(torch.bool).contiguous()
    dispatch_output = torch_npu.npu_moe_distribute_dispatch_v2(
        x=hidden.contiguous(),
        expert_ids=expert_ids,
        scales=None,
        x_active_mask=active_mask,
        expert_scales=None,
        group_ep=group_ep,
        ep_world_size=ep_size,
        ep_rank_id=ep_rank,
        moe_expert_num=num_experts,
        group_tp="",
        tp_world_size=0,
        tp_rank_id=0,
        expert_shard_type=0,
        shared_expert_num=1,
        shared_expert_rank_num=0,
        quant_mode=0,
        global_bs=0,
        expert_token_nums_type=1,
        comm_alg="",
    )
    expanded, _, assist_info, expert_token_nums, ep_recv_counts, tp_recv_counts, _ = dispatch_output[:7]
    expert_output = _ep_grouped_bf16(expanded, expert_token_nums, w13, w2)
    return torch_npu.npu_moe_distribute_combine_v2(
        expand_x=expert_output,
        expert_ids=expert_ids,
        assist_info_for_combine=assist_info,
        ep_send_counts=ep_recv_counts,
        expert_scales=expert_scales,
        tp_send_counts=tp_recv_counts,
        x_active_mask=active_mask,
        expand_scales=None,
        shared_expert_x=None,
        group_ep=group_ep,
        ep_world_size=ep_size,
        ep_rank_id=ep_rank,
        moe_expert_num=num_experts,
        group_tp="",
        tp_world_size=0,
        tp_rank_id=0,
        expert_shard_type=0,
        shared_expert_num=1,
        shared_expert_rank_num=0,
        global_bs=0,
        comm_quant_mode=0,
        comm_alg="",
    )


@ep_moe_bf16.register_fake
def _ep_moe_bf16_fake(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    x_active_mask: torch.Tensor,
) -> torch.Tensor:
    del topk_weights, topk_ids, w13, w2, group_ep, ep_size, ep_rank, num_experts, x_active_mask
    return torch.empty_like(hidden)


def _ep_grouped_w8a8(
    quantized_expand_x: torch.Tensor,
    input_scale: torch.Tensor,
    expert_token_nums: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    output_dtype: torch.dtype,
    swiglu_limit: float,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    """Common expert math; GLM5.2 uses standard SwiGLU (mode 0)."""
    from xllm.python import kernels as _kernels

    if quantized_expand_x.dtype != torch.int8 or input_scale.dtype != torch.float32:
        raise TypeError("W8A8 dispatch must return INT8 activations and FP32 per-token scales")
    if input_scale.numel() != quantized_expand_x.shape[0]:
        raise ValueError("W8A8 dispatch scale rows must match expanded activations")
    if quantized_expand_x.shape[0] == 0:
        return torch.empty((0, w2.shape[-1]), dtype=output_dtype, device=quantized_expand_x.device)
    # expert_token_nums_type=1 and group_list_type=1 are per-expert counts.
    group_list = expert_token_nums.to(torch.int64).contiguous()
    gemm1_out = _group_gemm(
        x=quantized_expand_x,
        weight=w13,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=torch.int32,
    )
    act_i8, act_scale = _kernels.dequant_swiglu_quant(
        x=gemm1_out,
        weight_scale=w13_scale,
        activation_scale=input_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=group_list,
        activate_left=True,
        quant_mode=1,
        swiglu_mode=swiglu_mode,
        clamp_limit=swiglu_limit,
        glu_alpha=1.0,
        glu_bias=0.0,
    )
    del gemm1_out
    expert_output = _group_gemm(
        x=act_i8,
        weight=w2,
        scale=w2_scale.to(output_dtype),
        per_token_scale=act_scale,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=output_dtype,
    )
    return expert_output


def _ep_moe_w8a8_impl(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    global_bs: int = 0,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    """Run routed W8A8 experts with separate MC2 dispatch and combine.

    Every rank must participate, including ranks whose source mask is all false
    or whose local experts receive zero tokens. The caller owns token sharding,
    the final routed scaling, shared experts, and restoration to the TP layout.
    This initial path uses uniform padded source rows (``global_bs=0``).
    """
    from xllm.python import kernels as _kernels

    _validate_ep_moe_w8a8_inputs(
        hidden,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        group_ep,
        ep_size,
        ep_rank,
        num_experts,
        global_bs,
        x_active_mask,
    )
    original_shape = hidden.shape
    topk = topk_ids.shape[-1]
    hidden_2d = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    topk_ids_2d = topk_ids.reshape(-1, topk).to(torch.int32).contiguous()
    # Preserve router precision for the FP32 scales required by combine.
    # Do not apply routed scaling here.
    topk_weights_2d = topk_weights.reshape(-1, topk).to(torch.float32).contiguous()
    active_mask = x_active_mask.contiguous() if x_active_mask is not None else None

    if hidden_2d.shape[0] > 512:
        raise ValueError("A3 MC2 dispatch supports at most 512 source rows per rank")
    dispatch_output = torch_npu.npu_moe_distribute_dispatch_v2(
        x=hidden_2d,
        expert_ids=topk_ids_2d,
        scales=None,
        x_active_mask=active_mask,
        expert_scales=None,
        group_ep=group_ep,
        ep_world_size=ep_size,
        ep_rank_id=ep_rank,
        moe_expert_num=num_experts,
        group_tp="",
        tp_world_size=0,
        tp_rank_id=0,
        expert_shard_type=0,
        shared_expert_num=1,
        shared_expert_rank_num=0,
        # Keep the model's input quantizer. MC2's fused quantizer makes
        # different half-tie choices on real BF16 hidden states; valid
        # quantization cells alone did not prevent model-quality regression.
        quant_mode=0,
        global_bs=global_bs,
        expert_token_nums_type=1,
        comm_alg="",
    )
    (
        expand_x,
        _dynamic_scale,
        assist_info_for_combine,
        expert_token_nums,
        ep_recv_counts,
        tp_recv_counts,
        _expand_scales,
    ) = dispatch_output[:7]

    if expand_x.shape[0]:
        quantized_x, input_scale = _kernels.dynamic_quant(expand_x)
        if input_scale is None:
            raise RuntimeError("dynamic_quant did not return a per-token scale")
    else:
        quantized_x = torch.empty_like(expand_x, dtype=torch.int8)
        input_scale = torch.empty(0, dtype=torch.float32, device=hidden.device)
    expert_output = _ep_grouped_w8a8(
        quantized_x,
        input_scale,
        expert_token_nums,
        w13,
        w2,
        w13_scale,
        w2_scale,
        hidden.dtype,
        swiglu_limit,
        swiglu_mode=swiglu_mode,
    )
    routed_output = torch_npu.npu_moe_distribute_combine_v2(
        expand_x=expert_output,
        expert_ids=topk_ids_2d,
        assist_info_for_combine=assist_info_for_combine,
        ep_send_counts=ep_recv_counts,
        expert_scales=topk_weights_2d,
        tp_send_counts=tp_recv_counts,
        x_active_mask=active_mask,
        expand_scales=None,
        shared_expert_x=None,
        group_ep=group_ep,
        ep_world_size=ep_size,
        ep_rank_id=ep_rank,
        moe_expert_num=num_experts,
        group_tp="",
        tp_world_size=0,
        tp_rank_id=0,
        expert_shard_type=0,
        shared_expert_num=1,
        shared_expert_rank_num=0,
        global_bs=global_bs,
        comm_quant_mode=0,
        comm_alg="",
    )
    return routed_output.reshape(original_shape)


@torch.library.custom_op("xllm_python::ep_moe_w8a8", mutates_args=())
def ep_moe_w8a8(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    global_bs: int = 0,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    """Return the routed W8A8 expert result produced by EP2 dispatch/combine."""
    return _ep_moe_w8a8_impl(
        hidden,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        group_ep,
        ep_size,
        ep_rank,
        num_experts,
        global_bs,
        x_active_mask,
        swiglu_limit,
        swiglu_mode,
    )


@ep_moe_w8a8.register_fake
def _ep_moe_w8a8_fake(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    group_ep: str,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    global_bs: int = 0,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    del (
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        group_ep,
        ep_size,
        ep_rank,
        num_experts,
        global_bs,
        x_active_mask,
        swiglu_limit,
    )
    return torch.empty_like(hidden)


def _alltoall_variable_rows(
    tensor: torch.Tensor,
    send_splits: list[int],
    recv_splits: list[int],
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    """Exchange variable rows, including zero-work ranks on HCCL.

    The A3 HCCL device-unfold implementation rejects an empty destination
    offset map. Give empty edges a single transport-only row, then discard
    those rows before expert computation. Real expert counts remain unchanged.
    """
    transport_send = [max(1, count) for count in send_splits]
    transport_recv = [max(1, count) for count in recv_splits]
    if transport_send != send_splits:
        pieces = []
        offset = 0
        for count in send_splits:
            pieces.append(tensor[offset : offset + count] if count else tensor.new_zeros((1, tensor.shape[1])))
            offset += count
        tensor = torch.cat(pieces, dim=0)
    received = tensor.new_empty((sum(transport_recv), tensor.shape[1]))
    torch.distributed.all_to_all_single(
        received,
        tensor,
        output_split_sizes=transport_recv,
        input_split_sizes=transport_send,
        group=group,
    )
    if transport_recv == recv_splits:
        return received
    pieces = []
    offset = 0
    for count, capacity in zip(recv_splits, transport_recv):
        pieces.append(received[offset : offset + count])
        offset += capacity
    return torch.cat(pieces, dim=0)


@torch.library.custom_op("xllm_python::ep_moe_bf16_alltoall", mutates_args=())
def ep_moe_bf16_alltoall(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Exchange valid BF16 source rows and return weighted outputs; eager only."""
    from xllm.python.distributed import moe_ep_group
    from xllm.python.model_executor.forward_context import in_acl_graph

    if in_acl_graph():
        raise ValueError("Variable-size All-to-AllV requires eager execution")
    group = moe_ep_group(hidden.device)
    ep_size = group.size()
    local_experts = num_experts // ep_size
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(hidden.dtype).contiguous()
    if hidden.shape[0]:
        expanded, row_map, counts, _ = torch_npu.npu_moe_init_routing_v2(
            hidden,
            ids,
            scale=None,
            active_num=ids.numel(),
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
        )
        counts = counts[:num_experts].to(torch.int64).contiguous()
    else:
        counts = torch.zeros(num_experts, dtype=torch.int64, device=hidden.device)
        row_map = torch.empty(0, dtype=torch.int32, device=hidden.device)
        expanded = hidden.new_empty((0, hidden.shape[1]))

    received_counts = torch.empty_like(counts)
    torch.distributed.all_to_all_single(received_counts, counts, group=group)
    # PyTorch's variable split-size ABI requires host counts in eager mode.
    host_counts = torch.stack((counts, received_counts)).cpu().reshape(2, ep_size, local_experts)
    send_splits = host_counts[0].sum(1).tolist()
    recv_splits = host_counts[1].sum(1).tolist()
    received = _alltoall_variable_rows(expanded, send_splits, recv_splits, group)

    # Reuse the source-major/expert-minor ordering and AiCore sort of W8A8 A2AV.
    expert_ids = torch.arange(local_experts, dtype=torch.float32, device=hidden.device).repeat(ep_size)
    recv_experts = torch.repeat_interleave(expert_ids, received_counts, output_size=sum(recv_splits))
    order = torch.argsort(recv_experts, stable=True)
    grouped = received.index_select(0, order)
    group_list = received_counts.reshape(ep_size, local_experts).sum(0)
    expert_output = _ep_grouped_bf16(grouped, group_list, w13, w2)
    unsorted = torch.empty_like(expert_output)
    unsorted.index_copy_(0, order, expert_output)
    returned = _alltoall_variable_rows(unsorted, recv_splits, send_splits, group)
    if hidden.shape[0]:
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=returned,
            sorted_indices=row_map.abs().to(torch.int32),
            probs=weights,
        )
    return torch.empty_like(hidden)


@ep_moe_bf16_alltoall.register_fake
def _ep_moe_bf16_alltoall_fake(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    return torch.empty_like(hidden)


def _ep_moe_w8a8_alltoall_impl(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    """Quantized variable-size EP exchange; eager only, all ranks participate."""
    from xllm.python import kernels as _kernels
    from xllm.python.distributed import moe_ep_group
    from xllm.python.model_executor.forward_context import in_acl_graph

    if in_acl_graph():
        raise ValueError("Variable-size All-to-AllV requires eager execution")
    if swiglu_mode not in (0, 1):
        raise ValueError("AllToAllV SwiGLU mode must be 0 (standard) or 1 (clamped)")
    _validate_ep_moe_w8a8_inputs(
        hidden,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        "moe_ep",
        ep_size,
        ep_rank,
        num_experts,
        0,
        x_active_mask,
    )
    group = moe_ep_group(hidden.device)
    if group is None:
        raise RuntimeError(f"MoE EP group is not initialized for {hidden.device}")
    if group.size() != ep_size or group.rank() != ep_rank:
        raise ValueError("All-to-AllV process group does not match the configured EP layout")
    flat = hidden.reshape(-1, hidden.shape[-1])
    mask = x_active_mask
    if mask is None:
        mask = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)
    active = flat[mask]
    ids = topk_ids.reshape(flat.shape[0], -1)[mask].to(torch.int32).contiguous()
    weights = topk_weights.reshape(flat.shape[0], -1)[mask].to(torch.float32).contiguous()
    local_experts = num_experts // ep_size
    width = flat.shape[-1]

    if active.shape[0]:
        # Use the same input quantizer as MC2/selected experts. Routing's
        # fused quantization is not a numerical substitute at half ties.
        expanded, row_map, counts, _ = torch_npu.npu_moe_init_routing_v2(
            active,
            ids,
            scale=None,
            active_num=ids.numel(),
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
        )
        quantized, scales = _kernels.dynamic_quant(expanded)
        if scales is None:
            raise RuntimeError("dynamic_quant did not return a per-token scale")
        counts = counts[:num_experts].to(torch.int64).contiguous()
        packed = torch.cat((quantized, scales.contiguous().view(torch.int8).reshape(-1, 4)), dim=1)
        del expanded, quantized, scales, _
    else:
        counts = torch.zeros(num_experts, dtype=torch.int64, device=flat.device)
        row_map = torch.empty(0, dtype=torch.int32, device=flat.device)
        packed = torch.empty((0, width + 4), dtype=torch.int8, device=flat.device)

    # Exchange only destination expert counts, not the full routing histogram.
    received_counts = torch.empty_like(counts)
    torch.distributed.all_to_all_single(received_counts, counts, group=group)
    # One host transfer is necessary for PyTorch's variable split-size ABI.
    # This is eager communication preparation, never backend selection.
    host_counts = torch.stack((counts, received_counts)).cpu().reshape(2, ep_size, local_experts)
    send_splits = host_counts[0].sum(1).tolist()
    recv_splits = host_counts[1].sum(1).tolist()
    recv_rows = sum(recv_splits)
    received = _alltoall_variable_rows(packed, send_splits, recv_splits, group)
    del packed

    # AllToAll emits source-major/expert-minor blocks. Group them by expert for
    # the same GEMMs used by MC2, then undo this permutation before returning.
    # Expert IDs are small exact integers in FP32. Integer ArgSort falls back
    # to AiCPU on this runtime; FP32 keeps this permutation on AiCore.
    expert_ids = torch.arange(local_experts, dtype=torch.float32, device=flat.device).repeat(ep_size)
    recv_experts = torch.repeat_interleave(expert_ids, received_counts, output_size=recv_rows)
    order = torch.argsort(recv_experts, stable=True)
    received_i8 = received[:, :width].contiguous().index_select(0, order)
    received_scale = received[:, width:].contiguous().view(torch.float32).reshape(-1).index_select(0, order)
    del received
    group_list = received_counts.reshape(ep_size, local_experts).sum(0)
    expert_output = _ep_grouped_w8a8(
        received_i8,
        received_scale,
        group_list,
        w13,
        w2,
        w13_scale,
        w2_scale,
        hidden.dtype,
        swiglu_limit,
        swiglu_mode,
    )
    unsorted = torch.empty_like(expert_output)
    unsorted.index_copy_(0, order, expert_output)
    returned = _alltoall_variable_rows(unsorted, recv_splits, send_splits, group)
    output = torch.zeros_like(flat)
    if active.shape[0]:
        restored = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=returned,
            sorted_indices=row_map.abs().to(torch.int32),
            probs=weights,
        )
        output[mask] = restored
    return output.reshape(hidden.shape)


@torch.library.custom_op("xllm_python::ep_moe_w8a8_alltoall", mutates_args=())
def ep_moe_w8a8_alltoall(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    return _ep_moe_w8a8_alltoall_impl(
        hidden,
        topk_weights,
        topk_ids,
        w13,
        w2,
        w13_scale,
        w2_scale,
        ep_size,
        ep_rank,
        num_experts,
        x_active_mask,
        swiglu_limit,
        swiglu_mode,
    )


@ep_moe_w8a8_alltoall.register_fake
def _ep_moe_w8a8_alltoall_fake(
    hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    ep_size: int,
    ep_rank: int,
    num_experts: int,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    swiglu_mode: int = 1,
) -> torch.Tensor:
    return torch.empty_like(hidden)


def moe_fused_topk(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    scoring_func: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the routed experts of every token.

    Args:
        gating_output: Router logits of shape ``[num_tokens, num_experts]``.
        topk: Experts selected per token.
        renormalize: Whether to rescale the selected weights to sum to one.
        scoring_func: Router scoring function, ``"softmax"`` or ``"sigmoid"``.

    Returns:
        Routing weights and expert indices, both ``[num_tokens, topk]``.
    """
    if scoring_func != "softmax":
        raise NotImplementedError("NPU moe_fused_topk currently supports softmax routing only")
    weights, expert_ids, _ = torch_npu.npu_moe_gating_top_k_softmax_v2(
        gating_output,
        k=topk,
        finished=None,
        renorm=1 if renormalize else 0,
        output_softmax=False,
    )
    return weights, expert_ids


def cutlass_fused_moe(
    input: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    fc1_expert_weights: torch.Tensor,
    fc2_expert_weights: torch.Tensor,
    tp_size: int,
    tp_rank: int,
    ep_size: int,
    ep_rank: int,
) -> torch.Tensor:
    """Run the routed experts through the CUTLASS grouped GEMMs.

    Args:
        input: Hidden states of shape ``[num_tokens, hidden_size]``.
        token_selected_experts: Expert index per token and slot.
        token_final_scales: Routing weight per token and slot.
        fc1_expert_weights: Gate and up projections of every expert.
        fc2_expert_weights: Down projection of every expert.
        tp_size: Tensor-parallel world size.
        tp_rank: Tensor-parallel rank.
        ep_size: Expert-parallel world size.
        ep_rank: Expert-parallel rank.

    Returns:
        Hidden states of shape ``[num_tokens, hidden_size]``.
    """
    del (
        input,
        token_selected_experts,
        token_final_scales,
        fc1_expert_weights,
        fc2_expert_weights,
        tp_size,
        tp_rank,
        ep_size,
        ep_rank,
    )
    raise NotImplementedError("cutlass_fused_moe is a CUDA library kernel; the NPU equivalent is grouped_moe")


def fused_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Run unquantized experts over pre-computed routing.

    Args:
        hidden_states: Hidden states of shape ``[num_tokens, hidden_size]``.
        topk_ids: Expert index per token and slot.
        topk_weights: Routing weight per token and slot.
        w13: Gate and up projections of every expert.
        w2: Down projection of every expert.

    Returns:
        Hidden states of shape ``[num_tokens, hidden_size]``.
    """
    del hidden_states, topk_ids, topk_weights, w13, w2
    raise NotImplementedError(
        "fused_moe has no NPU kernel; see kernels_cuda/triton/fused_moe.py for the reference implementation"
    )


@torch.library.custom_op("xllm_python::moe_gate_routing", mutates_args=())
def moe_gate_routing(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    topk_group: int,
    num_expert_groups: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate routing: select top-k experts per token from logits."""
    if correction_bias is not None and correction_bias.dtype != gating_output.dtype:
        correction_bias = correction_bias.to(gating_output.dtype)
    topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(
        gating_output,
        k=topk,
        bias=correction_bias,
        k_group=topk_group,
        group_count=num_expert_groups,
        group_select_mode=1,
        renorm=1 if renormalize else 0,
        norm_type=1,
        routed_scaling_factor=routed_scaling_factor,
        eps=1e-20,
    )
    return topk_weights, topk_ids


@torch.library.custom_op("xllm_python::mega_moe", mutates_args=())
def mega_moe(
    context: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    num_experts: int,
    ep_size: int,
    ccl_buffer_size: int,
    num_max_tokens_per_rank: int,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Fuse EP dispatch, experts and combine without mutating caller inputs.

    The native operator may rewrite inactive routing IDs when an active mask
    is supplied. Clone at this Python custom-op boundary so PyTorch graph
    capture and replay preserve the functional API. Direct native callers
    must supply their own private routing storage.
    """
    if not math.isfinite(swiglu_limit) or not 0 <= swiglu_limit <= torch.finfo(torch.float32).max:
        raise ValueError("MegaMoe SwiGLU limit must be finite, nonnegative and fit float32")
    if (w13_scale is None) != (w2_scale is None):
        raise ValueError("MegaMoe weight scales must be provided for both projections or neither")
    mask_bool: torch.Tensor | None = None
    if x_active_mask is not None:
        if (
            x_active_mask.shape != hidden_states.shape[:1]
            or x_active_mask.dtype not in (torch.int8, torch.bool)
            or x_active_mask.device != hidden_states.device
        ):
            raise ValueError("MegaMoe active mask must have one INT8/BOOL value per source row on the same device")
        # Keep mutation isolation inside this functional custom op, not in
        # the native launch callback's queue-retained tensor captures.
        topk_ids = topk_ids.clone()
        mask_bool = x_active_mask if x_active_mask.dtype == torch.bool else x_active_mask.bool()
        x_active_mask = x_active_mask.to(torch.int8).contiguous()
    use_w8a8 = w13_scale is not None
    weight1 = [w13] if use_w8a8 else list(w13.unbind(dim=0))
    weight2 = [w2] if use_w8a8 else list(w2.unbind(dim=0))
    weight_scales1 = [w13_scale] if w13_scale is not None else []
    weight_scales2 = [w2_scale] if w2_scale is not None else []
    output, _ = torch.ops.xllm_ops.mega_moe(
        context,
        hidden_states,
        topk_ids,
        topk_weights,
        weight1,
        weight2,
        weight_scales1,
        weight_scales2,
        num_experts,
        ep_size,
        ccl_buffer_size,
        num_max_tokens_per_rank,
        x_active_mask,
        swiglu_limit,
    )
    if mask_bool is not None:
        output.masked_fill_(~mask_bool.unsqueeze(-1), 0)
    return output


@mega_moe.register_fake
def _mega_moe_python_fake(
    context: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    num_experts: int,
    ep_size: int,
    ccl_buffer_size: int,
    num_max_tokens_per_rank: int,
    x_active_mask: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    del (
        context,
        topk_ids,
        topk_weights,
        w13,
        w2,
        w13_scale,
        w2_scale,
        num_experts,
        ep_size,
        ccl_buffer_size,
        num_max_tokens_per_rank,
        x_active_mask,
        swiglu_limit,
    )
    return torch.empty_like(hidden_states)


@moe_gate_routing.register_fake
def _moe_gate_routing_fake(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    topk_group: int,
    num_expert_groups: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = gating_output.shape[0]
    topk_weights = torch.empty(num_tokens, topk, dtype=gating_output.dtype, device=gating_output.device)
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=gating_output.device)
    return topk_weights, topk_ids


@torch.library.custom_op("xllm_python::moe_expert_compute", mutates_args=())
def moe_expert_compute(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Dispatch, compute, and combine experts without gating.

    The caller supplies INT32 expert IDs, FP32 gate/up scales, and BF16 down
    scales. Routing weights are converted to BF16 only for the final combine.
    """
    num_tokens = hidden_states.shape[0]
    num_experts = w13.shape[0]
    sorted_hidden_i8, expanded_row_idx, group_list, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=num_tokens * topk,
        expert_num=num_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=1,
    )
    act_i8, act_pt = _grouped_matmul_swiglu_quant_v2(
        sorted_hidden_i8,
        w13,
        w13_scale,
        pertoken_scale,
        group_list,
    )
    output = torch.ops.npu.npu_grouped_matmul(
        x=[act_i8],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[act_pt],
        split_item=2,
        group_list_type=0,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=output,
        sorted_indices=expanded_row_idx.abs(),
        probs=topk_weights.to(output.dtype),
    )


@moe_expert_compute.register_fake
def _moe_expert_compute_fake(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


@torch.library.custom_op("xllm_python::moe_token_dispatch", mutates_args=())
def moe_token_dispatch(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch tokens using caller-provided INT32 expert IDs."""
    num_tokens = hidden_states.shape[0]
    return torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=num_tokens * topk,
        expert_num=num_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=1,
    )


@moe_token_dispatch.register_fake
def _moe_token_dispatch_fake(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    active_num = hidden_states.shape[0] * topk
    sorted_hidden_i8 = hidden_states.new_empty((active_num, hidden_states.shape[1]), dtype=torch.int8)
    expanded_row_idx = topk_ids.new_empty((active_num,), dtype=torch.int32)
    group_list = topk_ids.new_empty((num_experts,), dtype=torch.int64)
    pertoken_scale = hidden_states.new_empty((active_num, 1), dtype=torch.float32)
    return sorted_hidden_i8, expanded_row_idx, group_list, pertoken_scale


@torch.library.custom_op("xllm_python::moe_gmm1", mutates_args=())
def moe_gmm1(
    sorted_hidden_i8: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    pertoken_scale: torch.Tensor,
    group_list: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _grouped_matmul_swiglu_quant_v2(sorted_hidden_i8, w13, w13_scale, pertoken_scale, group_list)


@moe_gmm1.register_fake
def _moe_gmm1_fake(
    sorted_hidden_i8: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    pertoken_scale: torch.Tensor,
    group_list: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    active_num = sorted_hidden_i8.shape[0]
    inter_size = w13.shape[1] // 2
    act_i8 = sorted_hidden_i8.new_empty((active_num, inter_size), dtype=torch.int8)
    act_pt = pertoken_scale.new_empty((active_num, 1), dtype=torch.float32)
    return act_i8, act_pt


@torch.library.custom_op("xllm_python::moe_gmm2_combine", mutates_args=())
def moe_gmm2_combine(
    act_i8: torch.Tensor,
    act_pertoken_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Run down projection with BF16 scales and combine with dynamic weights."""
    output = torch.ops.npu.npu_grouped_matmul(
        x=[act_i8],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[act_pertoken_scale],
        split_item=2,
        group_list_type=0,
        group_type=0,
        group_list=group_list,
        output_dtype=torch.bfloat16,
    )[0]
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=output,
        sorted_indices=expanded_row_idx.abs(),
        probs=topk_weights.to(output.dtype),
    )


@moe_gmm2_combine.register_fake
def _moe_gmm2_combine_fake(
    act_i8: torch.Tensor,
    act_pertoken_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    group_list: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    return topk_weights.new_empty((topk_weights.shape[0], w2.shape[-1]), dtype=torch.bfloat16)


__all__ = [
    "grouped_moe_bf16",
    "grouped_moe_bf16_staged",
    "ep_moe_bf16_alltoall",
    "grouped_expert_matmul",
    "ep_moe_w8a8",
    "dequant_swiglu_quant",
    "moe_gating_top_k_hash",
    "supports_cutlass_moe",
    "prepare_grouped_moe_weights",
    "grouped_moe",
    "moe_gate_routing",
    "mega_moe",
    "has_dispatch_ffn_combine",
    "dispatch_ffn_combine",
    "encode_mega_moe_scale",
    "moe_expert_compute",
    "grouped_moe_with_selected_experts",
    "moe_with_selected_experts_mxfp4",
    "moe_fused_topk",
    "cutlass_fused_moe",
    "fused_moe",
    "moe_token_dispatch",
    "moe_gmm1",
    "moe_gmm2_combine",
]
