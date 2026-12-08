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

"""JoyOV2 transformer (T2VA triple-stream Expert-Chosen MoE DiT).

Port of ``xllm/models/dit/transformers/transformer_joyo_v2.h``. The 200B
checkpoint cannot fit on a single device. Embeddings and dense FFNs retain
the C++ ``dit_tp`` shards. Attention uses ``dit_sp`` for Ulysses or KV
AllGather, and every refiner or mix stack scatters its input once and gathers
its final output once. Routed experts use ``dit_ep``; expert matrices and
shared experts use ``dit_moe_tp`` within each CFG cohort. SP and EP must have
identical ordered members for EP ReduceScatter to return SP shards. With
rolling load, DiT blocks stream from pinned host storage into reusable slots.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module, util
from types import ModuleType
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python import kernels
from xllm.python.distributed import collectives
from xllm.python.models.dit.dit_component_base import DiTComponentBase, prefixed, require_loaded
from xllm.python.models.dit.transformers.common import RMSNorm
from xllm.python.models.dit.transformers.joyo_rolling_weights import JoyORollingWeights
from xllm.python.npu_streams import gate_stream
from xllm.python.parallel import SequenceParallelMixin

# Named process groups bridged by the C++ shell (see py_dit_model.cpp).
TP_GROUP = "dit_tp"
EP_GROUP = "dit_ep"
MOE_TP_GROUP = "dit_moe_tp"
SP_GROUP = "dit_sp"
_HAS_TRITON = util.find_spec("triton") is not None
_SHARED_EXPERT_STREAMS = threading.local()
_MOE_PREP_STREAMS = threading.local()


def _moe_side_stream(device: torch.device, pool: threading.local) -> torch.Stream:
    streams = getattr(pool, "by_device", None)
    if streams is None:
        streams = pool.by_device = {}
    if device not in streams:
        streams[device] = torch.npu.Stream(device=device)
    return streams[device]


def _shared_expert_stream(device: torch.device) -> torch.Stream:
    return _moe_side_stream(device, _SHARED_EXPERT_STREAMS)


def _expert_bucket_order(peer_counts: list[list[int]]) -> tuple[list[int], list[int]]:
    """Transpose contiguous (peer, expert) blocks and return both row orders."""
    buckets: list[list[int]] = [[] for _ in peer_counts[0]]
    offset = 0
    for counts in peer_counts:
        for bucket, count in zip(buckets, counts):
            bucket.extend(range(offset, offset + count))
            offset += count
    order = [index for bucket in buckets for index in bucket]
    inverse = [0] * len(order)
    for position, index in enumerate(order):
        inverse[index] = position
    return order, inverse


# (cos, sin), each [1, S, head_dim // 2].
RopeInput = tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
ReshardMode = Literal["none", "ulysses", "kv_allgather"]


class RopeMeta(NamedTuple):
    """Per-stream rope metadata (seqlens [n], position_id [3, S])."""

    # Request-level lengths use int64 for token-to-sample indexing.
    seqlens: torch.Tensor
    position_id: torch.Tensor
    # Reuse builder lengths; None supports manually constructed metadata.
    lens: tuple[int, ...] | None = None


class PackedRopeMeta(NamedTuple):
    """Rope metadata for the packed T2VA forward (C++ JoyOV2PackedRopeMeta)."""

    text: RopeMeta
    pixel: RopeMeta | None
    audio: RopeMeta | None
    mix: RopeMeta


@lru_cache(maxsize=2)
def _triton_operator_module(name: Literal["fused_rmsnorm", "expert_choice_routing"]) -> ModuleType:
    packaged = f"xllm.python.kernels_npu.triton.{name}"
    if util.find_spec(packaged) is not None:
        return import_module(packaged)
    return import_module(f"third_party.torch_npu_ops.triton_npu.triton_src.{name}")


class ECFusedMeta(NamedTuple):
    segment_ids: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    sqrt_count: torch.Tensor


class ECRoutingMeta(NamedTuple):
    """Request-level columns and sample offsets shared by the EC layers."""

    sample_offsets: torch.Tensor
    kept_columns: torch.Tensor
    fused: ECFusedMeta | None


@dataclass(frozen=True)
class AttentionMeta:
    """Per-stream metadata shared by RoPE and attention.

    ``lengths`` is the single source of truth for real per-sample lengths.
    ``sample_ids`` maps each real token to its sample, and ``sp_size`` is the
    effective sequence-parallel width. ``cu_seqlens`` includes SP padding as
    a trailing pseudo-sample for attention.
    """

    lengths: tuple[int, ...]
    position_id: torch.Tensor
    sp_size: int
    sample_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    # Host boundaries of actual samples. SP padding is transport-only.
    cu_host: tuple[int, ...]
    freqs: torch.Tensor | None = None
    ec_routing: ECRoutingMeta | None = None

    @classmethod
    def from_rope_meta(
        cls,
        rope_meta: RopeMeta,
        sp_size: int = 1,
        freqs: torch.Tensor | None = None,
        *,
        ec_top_p: float | None = None,
        routing_pack: bool = False,
    ) -> AttentionMeta:
        """Build attention metadata from the stream's rope metadata."""
        if sp_size < 1:
            raise ValueError(f"sp_size must be positive, got {sp_size}")
        lengths = rope_meta.lens
        if lengths is None:
            lengths = tuple(int(v) for v in rope_meta.seqlens.detach().to("cpu", torch.int64).tolist())
        if not lengths:
            raise ValueError("attention metadata requires at least one sequence")

        total_length = sum(lengths)
        if tuple(rope_meta.position_id.shape) != (3, total_length):
            raise ValueError(
                f"position_id shape {tuple(rope_meta.position_id.shape)} does not match 3 x {total_length} tokens"
            )
        sample_ids = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int64, device=rope_meta.seqlens.device),
            rope_meta.seqlens.to(torch.int64),
            output_size=total_length,
        )
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        real_bounds = tuple(bounds)
        padding = (-total_length) % sp_size
        if padding:
            bounds.append(total_length + padding)
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=rope_meta.seqlens.device)
        return cls(
            lengths=lengths,
            position_id=rope_meta.position_id,
            sp_size=sp_size,
            sample_ids=sample_ids,
            cu_seqlens=cu_seqlens,
            cu_host=real_bounds,
            freqs=freqs,
            ec_routing=_build_ec_routing_meta(lengths, sample_ids, ec_top_p, with_fusion=routing_pack)
            if ec_top_p is not None and len(lengths) > 1
            else None,
        )

    @property
    def valid_length(self) -> int:
        """Number of real tokens before SP padding."""
        return sum(self.lengths)


class PackedAttentionMeta(NamedTuple):
    """Attention metadata for each packed T2VA stream."""

    text: AttentionMeta
    pixel: AttentionMeta
    audio: AttentionMeta | None
    mix: AttentionMeta


def _first_cfg_refiner_meta(meta: AttentionMeta) -> AttentionMeta | None:
    """Build the single-latent view used by CFG-invariant video/audio refiners."""
    lengths = meta.lengths
    if len(lengths) != 2 or lengths[0] != lengths[1]:
        return None
    length = lengths[0]
    bounds = [0, length]
    padding = (-length) % meta.sp_size
    if padding:
        bounds.append(length + padding)
    return AttentionMeta(
        lengths=(length,),
        position_id=meta.position_id[:, :length],
        sp_size=meta.sp_size,
        sample_ids=meta.sample_ids[:length],
        cu_seqlens=meta.cu_seqlens.new_tensor(bounds),
        cu_host=(0, length),
        freqs=meta.freqs[:length] if meta.freqs is not None else None,
    )


def tp_group_size(device: torch.device | str | None) -> int:
    if device is None:
        return 1
    return collectives.named_group_size(TP_GROUP, device)


def tp_group_rank(device: torch.device | str | None) -> int:
    if device is None:
        return 0
    return collectives.named_group_rank(TP_GROUP, device)


def _group_size_rank(group: torch.distributed.ProcessGroup | None) -> tuple[int, int]:
    """Size and rank of a process group. An unregistered group is size 1, rank 0."""
    if group is None:
        return 1, 0
    return group.size(), group.rank()


def _shard_column(weight: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """[out, in] full weight -> this rank's contiguous output slice."""
    return weight.chunk(world, dim=0)[rank]


def _shard_row(weight: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """[out, in] full weight -> this rank's input-dim slice."""
    return weight.chunk(world, dim=1)[rank]


def _shard_sections(
    weight: torch.Tensor,
    sections: list[int],
    rank: int,
    world: int,
) -> torch.Tensor:
    """Shard each packed output section independently, then concatenate.

    Mirrors ``ColumnParallelLinear::load_state_dict(shard_tensor_count=N)``:
    a packed [gate|up] (or [Q|KV|gate]) weight is N logical tensors, each
    column-sharded on its own, NOT one flat split of the packed dim.
    """
    parts: list[torch.Tensor] = []
    start = 0
    for size in sections:
        parts.append(weight[start : start + size].chunk(world, dim=0)[rank])
        start += size
    return torch.cat(parts, dim=0)


def _load_norm_weight(norm: RMSNorm, state_dicts: list, name: str = "weight") -> None:
    """RMSNorm has no load_weights; fetch its single weight directly."""
    for state_dict in state_dicts:
        if state_dict.has(name):
            norm.weight.data.copy_(state_dict.get_tensor(name))
            return
    raise RuntimeError(f"weights are not loaded for {type(norm).__name__}: ['{name}']")


class ColumnParallelLinear(nn.Module):
    """Column-sharded Linear with optional output all-gather.

    Python counterpart of ``layer::ColumnParallelLinear`` for the shapes the
    JoyOV2 model uses (no bias except on the embedders / out projections).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = True,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if out_features % tp_size:
            raise ValueError(f"ColumnParallelLinear out_features {out_features} not divisible by tp_size {tp_size}")
        self.tp_size = tp_size
        self.gather_output = gather_output and tp_size > 1
        self.linear = nn.Linear(in_features, out_features // tp_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if self.gather_output:
            y = collectives.all_gather(y, -1, self.tp_size, TP_GROUP)
        return y

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_column(tensor, rank, world))
                    else:
                        self.linear.bias.data.copy_(tensor.chunk(world, dim=0)[rank])
                    loaded[name] = True
        require_loaded(loaded, prefix)


class MergedColumnParallelLinear(nn.Module):
    """Packed column-parallel Linear whose output is several logical sections.

    The local weight is the per-rank concatenation of each section's slice
    (e.g. [Q|KV|gate] with sizes [q_dim, kv_dim, gate_dim]). No gather: the
    caller consumes the local shard directly (attention / shared experts).
    """

    def __init__(
        self,
        in_features: int,
        sections: list[int],
        bias: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        for section in sections:
            if section % tp_size:
                raise ValueError(f"MergedColumnParallelLinear section {section} not divisible by tp_size {tp_size}")
        self.sections = list(sections)
        self.tp_size = tp_size
        self.linear = nn.Linear(in_features, sum(section // tp_size for section in sections), bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_sections(tensor, self.sections, rank, world))
                    else:
                        self.linear.bias.data.copy_(
                            _shard_sections(tensor.unsqueeze(0), self.sections, rank, world).squeeze(0)
                        )
                    loaded[name] = True
        require_loaded(loaded, prefix)


class RowParallelLinear(nn.Module):
    """Row-sharded Linear over a parallelized input with result reduction."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if in_features % tp_size:
            raise ValueError(f"RowParallelLinear in_features {in_features} not divisible by tp_size {tp_size}")
        self.tp_size = tp_size
        self.linear = nn.Linear(in_features // tp_size, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if self.tp_size > 1:
            collectives.all_reduce_(y, TP_GROUP)
        return y

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_row(tensor, rank, world))
                    else:
                        # Row-parallel bias is replicated (added after the
                        # reduction on every rank).
                        self.linear.bias.data.copy_(tensor)
                    loaded[name] = True
        require_loaded(loaded, prefix)


def apply_rotary_neox(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """NeoX RoPE; x: [B,S,H,D], cos/sin: [S,D/2]."""
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(2)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(2)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _build_rope_tables(freqs: torch.Tensor, dtype: torch.dtype) -> RopeInput:
    """Split packed RoPE into contiguous [1, S, head_dim // 2] cos/sin tables."""
    cos, sin = freqs.chunk(2, dim=-1)
    return (
        cos.unsqueeze(0).to(dtype).contiguous(),
        sin.unsqueeze(0).to(dtype).contiguous(),
    )


def sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor | tuple[int, ...],
    enable_gqa: bool = False,
    query_offset: int = 0,
) -> torch.Tensor:
    """Per-sample SDPA over packed [sample0|sample1|...] (SGLang _sdpa_varlen).

    Full-sequence SDPA would let CFG pos/neg attend across samples and
    collapse generation into noise. q/k/v: [B=1, H, S, D]; K/V may keep
    fewer GQA heads when enable_gqa is set.
    """
    if q.size(0) != 1:
        raise ValueError(f"sdpa_varlen expects batch 1, got {q.size(0)}")
    # Tensor input supports direct callers; model execution uses host bounds.
    bounds = cu_seqlens if isinstance(cu_seqlens, tuple) else cu_seqlens.to("cpu", torch.int64).tolist()
    outs = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if end <= start:
            raise ValueError(f"sdpa_varlen empty sample {i}: [{start}, {end})")
        query_start = max(start, query_offset) - query_offset
        query_end = min(end, query_offset + q.size(2)) - query_offset
        if query_start < query_end:
            outs.append(
                F.scaled_dot_product_attention(
                    q[:, :, query_start:query_end],
                    k[:, :, start:end],
                    v[:, :, start:end],
                    enable_gqa=enable_gqa,
                )
            )
    tail = min(q.size(2), max(0, query_offset + q.size(2) - bounds[-1]))
    if tail:
        outs.append(q.new_zeros((q.size(0), q.size(1), tail, q.size(3))))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)


def build_packed_attention_meta(
    rope_meta: PackedRopeMeta,
    sp_size: int,
    compute_freqs: Callable[[torch.Tensor], torch.Tensor],
    *,
    ec_top_p: float | None = None,
    routing_pack: bool = False,
) -> PackedAttentionMeta:
    """Build metadata and RoPE tables once per request."""
    if rope_meta.pixel is None:
        raise ValueError("pixel rope metadata is required")

    return PackedAttentionMeta(
        text=AttentionMeta.from_rope_meta(rope_meta.text, sp_size, freqs=compute_freqs(rope_meta.text.position_id)),
        pixel=AttentionMeta.from_rope_meta(rope_meta.pixel, sp_size, freqs=compute_freqs(rope_meta.pixel.position_id)),
        audio=(
            AttentionMeta.from_rope_meta(rope_meta.audio, sp_size, freqs=compute_freqs(rope_meta.audio.position_id))
            if rope_meta.audio is not None
            else None
        ),
        mix=AttentionMeta.from_rope_meta(
            rope_meta.mix,
            sp_size,
            freqs=compute_freqs(rope_meta.mix.position_id),
            ec_top_p=ec_top_p,
            routing_pack=routing_pack,
        ),
    )


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class JoyOV2Modulate(nn.Module):
    """Add the modulation table and split into factor [N, H] tensors."""

    def __init__(self, hidden_size: int, factor: int = 6) -> None:
        super().__init__()
        self.factor = factor
        self.hidden_size = hidden_size
        # The transformer casts this parameter to the model dtype.
        self.modulate_table = nn.Parameter(
            torch.zeros(1, factor * hidden_size),
            requires_grad=False,
        )

    def forward(self, timestep_emb: torch.Tensor) -> list[torch.Tensor]:
        fused = (self.modulate_table + timestep_emb).view(-1, self.factor, self.hidden_size)
        return list(fused.unbind(dim=1))

    def load_weights(self, state_dicts: list) -> None:
        loaded = False
        for state_dict in state_dicts:
            if state_dict.has("modulate_table"):
                self.modulate_table.data.copy_(state_dict.get_tensor("modulate_table"))
                loaded = True
        if not loaded:
            raise RuntimeError("weight is not loaded for modulate_table")


def _swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.device.type == "npu":
        return kernels.silu_and_mul(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


class JoyOV2DenseFFN(nn.Module):
    """SwiGLU FFN with TP-sharded w1 (packed [gate|up]) and w2."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if ffn_hidden_size % tp_size:
            raise ValueError(f"ffn_hidden_size {ffn_hidden_size} not divisible by tp_size {tp_size}")
        local = ffn_hidden_size // tp_size
        self.w1 = nn.Linear(hidden_size, 2 * local, bias=False)
        self.w2 = nn.Linear(local, hidden_size, bias=False)
        self.tp_size = tp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w1(x)  # [B,S,2F/tp]: gate half then up half
        y = self.w2(_swiglu(gate_up))
        if self.tp_size > 1:
            collectives.all_reduce_(y, TP_GROUP)
        return y

    def load_weights(self, state_dicts: list, rank: int, world: int) -> None:
        loaded = {"w1.weight": False, "w2.weight": False}
        for state_dict in state_dicts:
            if not loaded["w1.weight"] and state_dict.has("w1.weight"):
                # Checkpoint packs [gate|up]; TP shards each half independently.
                ffn = self.w2.in_features * world
                self.w1.weight.data.copy_(_shard_sections(state_dict.get_tensor("w1.weight"), [ffn, ffn], rank, world))
                loaded["w1.weight"] = True
            if not loaded["w2.weight"] and state_dict.has("w2.weight"):
                self.w2.weight.data.copy_(_shard_row(state_dict.get_tensor("w2.weight"), rank, world))
                loaded["w2.weight"] = True
        require_loaded(loaded, type(self).__name__)


class JoyOV2MoEFeedForward(nn.Module):
    """Expert-Chosen MoE + sigmoid-gated shared expert.

    Routed experts are split across ``dit_ep``. Each routed expert matrix and
    the shared expert are sharded across ``dit_moe_tp``.

    ``tp == 1`` and ``moe_tp == 1`` keep every expert matrix whole and follow the
    SP token path: gather on ``dit_sp``, then ReduceScatter on ``dit_ep`` when
    ``ep == sp``, or scatter on ``dit_sp`` when ``ep == 1``. Any other
    topology requires ``ep == sp`` and ``moe_tp == tp`` so each MoE TP group stays
    on one SP token shard.
    """

    def __init__(
        self,
        hidden_size: int,
        moe_hidden_size: int,
        num_experts: int,
        top_p: float,
        share_expert_dim: int,
        routed_scaling_factor: float,
        ep_group: torch.distributed.ProcessGroup | None = None,
        moe_tp_group: torch.distributed.ProcessGroup | None = None,
        expert_weight_nz: bool = False,
        overlap_dispatch: bool = False,
    ) -> None:
        super().__init__()
        ep_size, ep_rank = _group_size_rank(ep_group)
        moe_tp_size, moe_tp_rank = _group_size_rank(moe_tp_group)
        if num_experts % ep_size:
            raise ValueError(f"num_experts {num_experts} not divisible by ep_size {ep_size}")
        if moe_hidden_size % moe_tp_size:
            raise ValueError(f"moe_hidden_size {moe_hidden_size} not divisible by moe_tp_size {moe_tp_size}")
        if share_expert_dim % moe_tp_size:
            raise ValueError(f"share_expert_dim {share_expert_dim} not divisible by moe_tp_size {moe_tp_size}")
        self.hidden_size = hidden_size
        self.moe_hidden_size = moe_hidden_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.moe_tp_size = moe_tp_size
        self.moe_tp_rank = moe_tp_rank
        self.local_moe_hidden = moe_hidden_size // moe_tp_size
        self.top_p = top_p
        self.share_expert_dim = share_expert_dim
        self.routed_scaling_factor = routed_scaling_factor
        self._expert_weight_nz = expert_weight_nz
        self._overlap_dispatch = overlap_dispatch

        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Diffusers layout: experts.w1 [E, 2*H_moe, H] / experts.w2 [E, H, H_moe].
        self.experts_w1 = nn.Parameter(
            torch.empty(self.num_local_experts, self.local_moe_hidden * 2, hidden_size),
            requires_grad=False,
        )
        self.experts_w2 = nn.Parameter(
            torch.empty(self.num_local_experts, hidden_size, self.local_moe_hidden),
            requires_grad=False,
        )
        self._expert_w1 = None if self._expert_weight_nz else self.experts_w1.transpose(1, 2)
        self._expert_w2 = None if self._expert_weight_nz else self.experts_w2.transpose(1, 2)
        self.shared_w1 = MergedColumnParallelLinear(
            hidden_size, [share_expert_dim, share_expert_dim], tp_size=moe_tp_size
        )
        self.shared_w2 = RowParallelLinear(share_expert_dim, hidden_size, tp_size=moe_tp_size)
        self.shared_gate = nn.Linear(hidden_size, 1, bias=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> JoyOV2MoEFeedForward:
        super()._apply(fn, recurse)
        # Rebuild prepared weight views after moving parameters.
        self.refresh_expert_weight_views()
        return self

    def refresh_expert_weight_views(self) -> None:
        if not self._expert_weight_nz:
            self._expert_w1 = self.experts_w1.transpose(1, 2)
            self._expert_w2 = self.experts_w2.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, S, D], S already SP-sharded when sp_size > 1
        lengths: tuple[int, ...],
        sample_ids: torch.Tensor,
        sp_size: int = 1,
        tp_size: int = 1,
        *,
        routing_meta: ECRoutingMeta | None = None,
    ) -> torch.Tensor:
        b, s, d = hidden_states.shape
        # tp=1 keeps expert matrices whole: ep==sp reduce-scatters the routed
        # partials back onto the SP shard, and ep==1 keeps the replicated
        # full-sequence result. JoyOV2Transformer3DModel validated this
        # topology against the groups at construction.
        sp_aligned = tp_size == 1 and self.moe_tp_size == 1
        x_local = hidden_states.reshape(-1, d)
        if x_local.device.type == "npu" and sp_aligned and self.ep_size == sp_size and sp_size > 1:
            if not self._overlap_dispatch:
                main = torch.npu.current_stream(x_local.device)
                side = _shared_expert_stream(x_local.device)
                side.wait_stream(main)
                x_local.record_stream(side)
                try:
                    with torch.npu.stream(side):
                        shared = self._shared_expert_forward(x_local)
                    routed, _ = self._route_from_token_owners(x_local, lengths, sample_ids, routing_meta)
                finally:
                    # Protect activations and any rolling weight owners on failure too.
                    main.wait_stream(side)
                shared.record_stream(main)
            else:
                routed, shared = self._route_from_token_owners(
                    x_local,
                    lengths,
                    sample_ids,
                    routing_meta,
                    overlap_dispatch=True,
                )
            return (routed * self.routed_scaling_factor + shared).view(b, s, d)

        shared = self._shared_expert_forward(x_local)
        # Row gathers land in one buffer; collectives.gather would cat the
        # full-sequence hidden states a second time.
        x = collectives.all_gather(x_local, 0, sp_size, SP_GROUP) if sp_size > 1 else x_local
        num_valid = sum(lengths)
        if num_valid > x.size(0):
            raise ValueError(f"lengths sum {num_valid} exceeds gathered tokens {x.size(0)}")
        x_valid = x[:num_valid]
        gate_prob = torch.sigmoid(self.gate(x_valid).to(torch.float32))
        expert_token_ids, expert_token_weights = expert_chosen_routing(
            gate_prob,
            lengths,
            sample_ids,
            self.top_p,
            routing_meta=routing_meta,
        )

        start = self.ep_rank * self.num_local_experts
        end = start + self.num_local_experts
        local_ids = expert_token_ids[start:end]
        local_weights = expert_token_weights[start:end]
        if self.moe_tp_size > 1:
            # Expert outputs are reduced by capacity position, so every MoE TP
            # shard must use exactly the same token order and route weights.
            # Replicated SP reductions can differ slightly across TP lanes;
            # even tiny differences can reorder nearly tied gate scores.
            local_ids = local_ids.contiguous()
            local_weights = local_weights.contiguous()
            collectives.broadcast_(local_ids, 0, MOE_TP_GROUP)
            collectives.broadcast_(local_weights, 0, MOE_TP_GROUP)
        routed = torch.zeros_like(x)
        expert_out = self._local_expert_compute(x_valid[local_ids], local_weights)
        routed.index_add_(0, local_ids.reshape(-1), expert_out.reshape(-1, d))

        if self.ep_size > 1:
            routed = collectives.reduce_scatter(routed, self.ep_size, EP_GROUP)
        elif sp_size > 1:
            routed = collectives.scatter(routed, 0, sp_size, SP_GROUP)

        return (routed * self.routed_scaling_factor + shared).view(b, s, d)

    def _route_from_token_owners(
        self,
        x: torch.Tensor,
        lengths: tuple[int, ...],
        sample_ids: torch.Tensor,
        routing_meta: ECRoutingMeta | None,
        *,
        overlap_dispatch: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather gate scores, then exchange only the selected hidden states and their slots."""
        group = collectives.named_group(EP_GROUP, x.device)
        local_rows, hidden_size = x.shape
        gate_prob = torch.sigmoid(self.gate(x).float())
        gate_prob = collectives.all_gather(gate_prob, 0, self.ep_size, EP_GROUP)[: sum(lengths)]
        first = local_rows * self.ep_rank
        shared = None
        if routing_meta is not None and routing_meta.fused is not None:
            local_ids, route_weights, metadata, send_counts, capacity = _fused_ec_routing(
                gate_prob.contiguous(),
                routing_meta,
                local_rows,
                first,
                self.ep_size,
            )
            if capacity == 0:
                return torch.zeros_like(x), self._shared_expert_forward(x) if overlap_dispatch else None
            slots = metadata[:, 0] * capacity + metadata[:, 1]
        else:
            ids, weights = expert_chosen_routing(
                gate_prob,
                lengths,
                sample_ids,
                self.top_p,
                routing_meta=routing_meta,
            )
            capacity = ids.size(1)
            if capacity == 0:
                return torch.zeros_like(x), self._shared_expert_forward(x) if overlap_dispatch else None
            ids = ids.flatten()
            positions = torch.nonzero((ids >= first) & (ids < first + local_rows)).flatten()
            local_ids = ids.index_select(0, positions) - first
            # nonzero preserves expert-major order, so destinations are contiguous.
            rows_per_peer = self.num_local_experts * capacity
            dest = positions // rows_per_peer
            slots = positions.remainder(rows_per_peer)
            route_weights = weights.flatten().index_select(0, positions)
            send_counts = torch.zeros(self.ep_size, dtype=torch.int64, device=x.device)
            send_counts.scatter_add_(0, dest, torch.ones_like(dest))
        if x.dtype == torch.bfloat16 and self.num_local_experts * capacity < 16777215:
            return self._dispatch_bucketed(
                x,
                group,
                local_ids,
                slots,
                route_weights,
                send_counts,
                capacity,
                overlap_dispatch,
            )
        recv_counts = torch.empty_like(send_counts)
        torch.distributed.all_to_all_single(recv_counts, send_counts, group=group)
        send_splits, recv_splits = torch.stack((send_counts, recv_counts)).cpu().tolist()
        recv_rows = sum(recv_splits)
        recv_slots = slots.new_empty(recv_rows)
        recv_tokens = x.new_empty((recv_rows, hidden_size))
        selected = x.index_select(0, local_ids)
        dispatch = torch.distributed.all_to_all_single(
            recv_tokens,
            selected,
            recv_splits,
            send_splits,
            group=group,
            async_op=overlap_dispatch,
        )
        if overlap_dispatch:
            try:
                shared = self._shared_expert_forward(x)
            finally:
                dispatch.wait()
        torch.distributed.all_to_all_single(recv_slots, slots, recv_splits, send_splits, group=group)

        total_slots = self.num_local_experts * capacity
        if recv_rows != total_slots:
            raise RuntimeError(f"JoyOV2 expert transport received {recv_rows} rows for {total_slots} slots")
        expert_input = x.new_empty((total_slots, hidden_size))
        expert_input.index_copy_(0, recv_slots, recv_tokens)
        expert_out = self._project_experts(expert_input.view(self.num_local_experts, capacity, hidden_size))
        send_output = expert_out.flatten(0, 1).index_select(0, recv_slots)
        recv_output = x.new_empty(selected.shape, dtype=send_output.dtype)
        torch.distributed.all_to_all_single(recv_output, send_output, send_splits, recv_splits, group=group)
        contribution = recv_output * route_weights.to(recv_output.dtype).unsqueeze(-1)
        routed = torch.zeros_like(x).index_add_(0, local_ids, contribution.to(x.dtype))
        return routed, shared

    def _dispatch_bucketed(
        self,
        x: torch.Tensor,
        group: torch.distributed.ProcessGroup,
        local_ids: torch.Tensor,
        slots: torch.Tensor,
        route_weights: torch.Tensor,
        send_counts: torch.Tensor,
        capacity: int,
        overlap_dispatch: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Overlap dispatch preparation and per-expert W2 with EP communication."""
        dist = torch.distributed
        main = torch.npu.current_stream(x.device)
        prep = _moe_side_stream(x.device, _MOE_PREP_STREAMS)
        experts, width = self.num_local_experts, x.size(1)
        pending: list[dist.Work] = []
        hist_work = None
        shared = None

        def wait_pending() -> None:
            while pending:
                pending[-1].wait()
                pending.pop()

        try:
            prep.wait_stream(main)
            for tensor in (x, local_ids, send_counts, slots):
                tensor.record_stream(prep)
            with torch.npu.stream(prep):
                selected = x.index_select(0, local_ids)
                selected_ready = prep.record_event()

            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts, group=group)
            send_splits, recv_splits = torch.stack((send_counts, recv_counts)).cpu().tolist()
            recv_rows = sum(recv_splits)
            if recv_rows != experts * capacity:
                raise RuntimeError(f"JoyOV2 expert transport received {recv_rows} rows for {experts * capacity} slots")
            recv_tokens = x.new_empty((recv_rows, width))
            recv_slots = slots.new_empty(recv_rows)
            recv_weights = route_weights.new_empty(recv_rows)
            all_histograms = send_counts.new_empty(self.ep_size * self.ep_size * experts)

            main.wait_event(selected_ready)
            selected.record_stream(main)
            for recv, send in ((recv_tokens, selected), (recv_slots, slots), (recv_weights, route_weights)):
                pending.append(dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group, async_op=True))
            all_histograms.record_stream(prep)
            with torch.npu.stream(prep):
                peers = torch.repeat_interleave(
                    torch.arange(self.ep_size, dtype=torch.int64, device=x.device),
                    send_counts,
                    output_size=local_ids.numel(),
                )
                keys = peers * experts + torch.div(slots, capacity, rounding_mode="floor")
                histogram = send_counts.new_zeros(self.ep_size * experts)
                histogram.scatter_add_(0, keys, torch.ones_like(keys))
                hist_work = dist.all_gather_into_tensor(all_histograms, histogram, group=group, async_op=True)
            if overlap_dispatch:
                shared = self._shared_expert_forward(x)
            wait_pending()

            # Prepare per-expert return metadata while W1 runs on the compute stream.
            prep.wait_stream(main)
            for tensor in (recv_slots, recv_weights):
                tensor.record_stream(prep)
            expert_input = kernels.permute_expert_slots(recv_tokens, recv_slots, experts, capacity)
            del selected, recv_tokens
            if self._expert_weight_nz:
                matmul = kernels.batch_expert_matmul_nz
                w1, w2 = self.experts_w1, self.experts_w2
            else:
                matmul = kernels.grouped_expert_matmul
                w1, w2 = self._expert_w1, self._expert_w2
                expert_input = expert_input.to(self.experts_w1.dtype)
            activated = _swiglu(matmul(expert_input, w1)).contiguous()

            with torch.npu.stream(prep):
                hist_work.wait()
                hist_work = None
                my_recv = all_histograms.view(self.ep_size, self.ep_size, experts)[:, self.ep_rank, :]
                send_hist, recv_hist = torch.stack((histogram.view(self.ep_size, experts), my_recv)).cpu().tolist()
                _, inverse = _expert_bucket_order(send_hist)
                recv_order, _ = _expert_bucket_order(recv_hist)
                inverse_order = torch.tensor(inverse, dtype=torch.int64, device=x.device)
                recv_order_tensor = torch.tensor(recv_order, dtype=torch.int64, device=x.device)
                bucket_slots = (
                    recv_slots.index_select(0, recv_order_tensor).remainder_(capacity).view(experts, capacity)
                )
                bucket_weights = recv_weights.index_select(0, recv_order_tensor).view(experts, capacity)
            send_by_expert = [list(bucket) for bucket in zip(*send_hist)]
            recv_by_expert = [list(bucket) for bucket in zip(*recv_hist)]
            if len(inverse) != local_ids.numel() or any(sum(bucket) != capacity for bucket in recv_by_expert):
                raise RuntimeError("JoyOV2 EP bucket metadata disagrees with expert capacity")

            reply_buffer = x.new_empty((local_ids.numel(), width))
            reply_buffer.record_stream(prep)
            send_buffers: list[torch.Tensor] = []
            offset = 0
            for expert, (send_counts_e, recv_counts_e) in enumerate(zip(send_by_expert, recv_by_expert)):
                out = matmul(activated[expert : expert + 1], w2[expert : expert + 1])[0]
                prep.wait_stream(main)
                out.record_stream(prep)
                with torch.npu.stream(prep):
                    back = kernels.weight_expert_slots(out, bucket_weights[expert], bucket_slots[expert])
                    count = sum(send_counts_e)
                    reply = reply_buffer.narrow(0, offset, count)
                    pending.append(
                        dist.all_to_all_single(
                            reply,
                            back,
                            send_counts_e,
                            recv_counts_e,
                            group=group,
                            async_op=True,
                        )
                    )
                send_buffers.append(back)
                offset += count

            wait_pending()
            main.wait_stream(prep)
            inverse_order.record_stream(main)
            # Restore the regular combine's accumulation order for BF16.
            contribution = reply_buffer.index_select(0, inverse_order)
            return torch.zeros_like(x).index_add_(0, local_ids, contribution), shared
        finally:
            wait_pending()
            if hist_work is not None:
                hist_work.wait()
            main.wait_stream(prep)

    def _shared_expert_forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.shared_w1(x)  # [T,2I]: gate half then up half
        hidden = _swiglu(gate_up)
        # RowParallelLinear is tied to dit_tp. The shared expert is sharded
        # over dit_moe_tp, so invoke its local projection and reduce explicitly.
        # The gate must see the fully reduced out.
        out = self.shared_w2.linear(hidden)
        if self.moe_tp_size > 1:
            collectives.all_reduce_(out, MOE_TP_GROUP)
        return torch.sigmoid(self.shared_gate(out)) * out

    def _local_expert_compute(
        self,
        expert_input: torch.Tensor,  # [E_loc, C, D]
        expert_weights: torch.Tensor,  # [E_loc, C]
    ) -> torch.Tensor:
        in_dtype = expert_input.dtype
        out = self._project_experts(expert_input)
        out = out * expert_weights.unsqueeze(-1).to(out.dtype)
        if self.moe_tp_size > 1:
            collectives.all_reduce_(out, MOE_TP_GROUP)
        return out.to(in_dtype)

    def _project_experts(self, expert_input: torch.Tensor) -> torch.Tensor:
        if self._expert_weight_nz:
            bmm = kernels.batch_expert_matmul_nz
            projected = bmm(expert_input.to(torch.bfloat16).contiguous(), self.experts_w1)
            return bmm(_swiglu(projected).contiguous(), self.experts_w2)
        matmul = (
            getattr(kernels, "grouped_expert_matmul", torch.bmm) if expert_input.device.type == "npu" else torch.bmm
        )
        projected = matmul(expert_input.to(self.experts_w1.dtype), self._expert_w1)
        return matmul(_swiglu(projected), self._expert_w2)

    def _load_expert_weight(self, parameter: nn.Parameter, local_weight: torch.Tensor) -> None:
        if self._expert_weight_nz:
            if parameter.dtype != torch.bfloat16 or any(size % 16 for size in local_weight.shape[-2:]):
                raise ValueError("JoyOV2 expert NZ requires BF16 weights and K/N aligned to 16")
            packed = kernels.pack_expert_weight_nz(local_weight.to("cpu", torch.bfloat16))
            parameter.data = packed.to(parameter.device)
        else:
            parameter.data.copy_(local_weight)

    def load_weights(
        self,
        state_dicts: list,
        rank: int,
        world: int,
    ) -> None:
        del rank, world
        loaded = {
            "gate.weight": False,
            "experts.w1": False,
            "experts.w2": False,
            "shared_expert.gate.weight": False,
        }
        for state_dict in state_dicts:
            if not loaded["gate.weight"] and state_dict.has("gate.weight"):
                self.gate.weight.data.copy_(state_dict.get_tensor("gate.weight"))
                loaded["gate.weight"] = True
            if not loaded["experts.w1"] and state_dict.has("experts.w1"):
                w1 = state_dict.get_tensor("experts.w1")
                if w1.size(0) != self.num_experts:
                    raise RuntimeError(f"experts.w1 expert count {w1.size(0)} != {self.num_experts}")
                start = self.ep_rank * self.num_local_experts
                local = w1[start : start + self.num_local_experts]
                self._load_expert_weight(self.experts_w1, _shard_expert_w1(local, self.moe_tp_rank, self.moe_tp_size))
                loaded["experts.w1"] = True
            if not loaded["experts.w2"] and state_dict.has("experts.w2"):
                w2 = state_dict.get_tensor("experts.w2")
                if w2.size(0) != self.num_experts:
                    raise RuntimeError(f"experts.w2 expert count {w2.size(0)} != {self.num_experts}")
                start = self.ep_rank * self.num_local_experts
                local = w2[start : start + self.num_local_experts]
                self._load_expert_weight(self.experts_w2, _shard_expert_w2(local, self.moe_tp_rank, self.moe_tp_size))
                loaded["experts.w2"] = True
            if not loaded["shared_expert.gate.weight"] and state_dict.has("shared_expert.gate.weight"):
                self.shared_gate.weight.data.copy_(state_dict.get_tensor("shared_expert.gate.weight"))
                loaded["shared_expert.gate.weight"] = True
        require_loaded(loaded, type(self).__name__)
        self.shared_w1.load_full(prefixed(state_dicts, "shared_expert."), "w1", self.moe_tp_rank, self.moe_tp_size)
        self.shared_w2.load_full(prefixed(state_dicts, "shared_expert."), "w2", self.moe_tp_rank, self.moe_tp_size)


def _shard_expert_w1(w1: torch.Tensor, moe_tp_rank: int, moe_tp_size: int) -> torch.Tensor:
    """Slice packed [gate|up] on the MoE-hidden axis."""
    if moe_tp_size == 1:
        return w1
    half = w1.size(1) // 2
    local = half // moe_tp_size
    start = moe_tp_rank * local
    gate = w1[:, start : start + local]
    up = w1[:, half + start : half + start + local]
    return torch.cat([gate, up], dim=1)


def _shard_expert_w2(w2: torch.Tensor, moe_tp_rank: int, moe_tp_size: int) -> torch.Tensor:
    """Slice w2's contracting MoE-hidden dimension."""
    if moe_tp_size == 1:
        return w2
    local = w2.size(2) // moe_tp_size
    start = moe_tp_rank * local
    return w2[:, :, start : start + local]


def _build_ec_routing_meta(
    lengths: tuple[int, ...],
    sample_ids: torch.Tensor,
    top_p: float,
    dtype: torch.dtype = torch.float32,
    *,
    with_fusion: bool = False,
) -> ECRoutingMeta:
    kept_cols: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    start = 0
    for length in lengths:
        end = start + min(math.ceil(length * top_p), length)
        starts.append(start)
        ends.append(end)
        kept_cols.extend(range(start, end))
        start += length
    device = sample_ids.device
    fused = None
    if with_fusion and len(lengths) == 2 and device.type == "npu":
        fused = ECFusedMeta(
            sample_ids.to(torch.int32).contiguous(),
            torch.tensor(starts, dtype=torch.int32, device=device),
            torch.tensor(ends, dtype=torch.int32, device=device),
            torch.arange(49, dtype=torch.float32, device=device).pow(0.5),
        )
    # Offsets larger than the sigmoid score range [0, 1] keep samples
    # in separate bands when sorting all tokens by expert score.
    return ECRoutingMeta(
        sample_ids.unsqueeze(0).to(dtype) * 2.0,
        torch.tensor(kept_cols, dtype=torch.int64, device=device),
        fused,
    )


def _fused_ec_routing(gate, meta, local_rows, first, ep_size):
    """Route with the Python Triton interfaces and cached request metadata."""
    fused = meta.fused
    assert fused is not None
    capacity = meta.kept_columns.numel()
    ops = _triton_operator_module("expert_choice_routing")
    sort_key = (gate.transpose(0, 1) - meta.sample_offsets).contiguous()
    values, ids = torch.sort(sort_key, dim=1, descending=True, stable=True)
    mask, thresholds, tie = ops.ec_owner_mask_thresholds(
        values,
        ids,
        meta.kept_columns,
        fused.starts,
        fused.ends,
        first,
        local_rows,
        ep_size,
    )
    positions = torch.nonzero(mask).flatten()
    mapped = ops.ec_owner_map(gate, ids, meta.kept_columns, positions, first, ep_size)
    weights = mapped.raw_weights
    if positions.numel():
        sums, counts = ops.ec_owner_statistics(
            gate,
            thresholds,
            tie,
            fused.segment_ids,
            first,
            local_rows,
            ep_size,
        )
        weights = ops.ec_normalize_weights(mapped.local_token_ids, weights, sums, counts, fused.sqrt_count)
    send_counts = mapped.block_counts.sum(dim=1, dtype=torch.int32).to(torch.int64)
    return mapped.local_token_ids, weights, mapped.expert_slots, send_counts, capacity


def expert_chosen_routing(
    gate_prob: torch.Tensor,  # [S, E] fp32
    lengths: tuple[int, ...],
    sample_ids: torch.Tensor,
    top_p: float,
    *,
    routing_meta: ECRoutingMeta | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert-Chosen routing -> (expert_token_ids [E, C], weights [E, C])."""
    gate_t = gate_prob.transpose(0, 1)  # [E, S]
    num_tokens = gate_t.size(1)
    if sample_ids.numel() != num_tokens:
        raise ValueError(f"sample_ids length {sample_ids.numel()} != tokens {num_tokens}")

    if len(lengths) > 1:
        if routing_meta is None:
            routing_meta = _build_ec_routing_meta(lengths, sample_ids.to(gate_t.device), top_p, gate_t.dtype)
        # Offsets keep each sample's block contiguous in the sort order.
        sort_key = gate_t - routing_meta.sample_offsets
        _, expert_token_ids = torch.sort(sort_key, dim=1, descending=True, stable=True)
        expert_token_ids = expert_token_ids.index_select(1, routing_meta.kept_columns)
        expert_token_weights = gate_t.gather(1, expert_token_ids)
    else:
        tokens_per_expert = math.ceil(num_tokens * top_p)
        expert_token_weights, expert_token_ids = torch.topk(gate_t, tokens_per_expert, dim=1, largest=True, sorted=True)

    # Normalize weights per token over its selected experts...
    token_weight_sums = torch.zeros(num_tokens, dtype=expert_token_weights.dtype, device=expert_token_weights.device)
    token_weight_sums.scatter_add_(0, expert_token_ids.reshape(-1), expert_token_weights.reshape(-1))
    expert_token_weights = expert_token_weights / token_weight_sums[expert_token_ids].clamp_min(1e-9)
    # ...then scale by selected-expert count^0.5 (Joytron default).
    token_counts = torch.zeros_like(token_weight_sums)
    token_counts.scatter_add_(
        0,
        expert_token_ids.reshape(-1),
        torch.ones(
            expert_token_ids.numel(),
            dtype=expert_token_weights.dtype,
            device=expert_token_weights.device,
        ),
    )
    expert_token_weights = expert_token_weights * token_counts[expert_token_ids].pow(0.5)
    return expert_token_ids, expert_token_weights


class JoyOV2Attention(nn.Module):
    """Packed-QKV attention with a parallel per-head sigmoid gate branch.

    The checkpoint packs [Q | KV per-head interleaved K_iV_i | per-Q-head gate
    scalar] into ``to_qkv``. The gate tail is loaded into ``to_gate`` so that
    its projection and sigmoid can run on an auxiliary NPU stream; only the
    fused QKV frontend keeps it packed. Q/K are RMSNorm'd and RoPE'd (neox)
    on the local sequence shard, K/V stay compact under Ulysses or are
    all-gathered, the attention runs per sample, the output is resharded back
    and gated. ``to_out`` is row-parallel over the head shard.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        norm_eps: float,
        sp_group: str | None,
        tp_size: int = 1,
        sp_mode: str = "ulysses",
        a3_attention: bool = False,
        enable_qkv_frontend: bool = False,
        enable_split_qkv_rope: bool = False,
    ) -> None:
        super().__init__()
        if sp_mode not in ("ulysses", "kv_allgather"):
            raise ValueError(f"Unsupported JoyOV2 sequence mode: {sp_mode}")
        if num_heads % tp_size or num_kv_heads % tp_size:
            raise ValueError(f"heads ({num_heads}, {num_kv_heads}) not divisible by tp_size {tp_size}")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.local_heads = num_heads // tp_size
        self.local_kv_heads = num_kv_heads // tp_size
        self.local_q_size = self.local_heads * self.head_dim
        self.local_kv_size = self.local_kv_heads * self.head_dim * 2
        self.sp_group = sp_group
        self.tp_size = tp_size
        self.sp_mode = sp_mode
        self._a3_attention = a3_attention
        self._fuse_qkv_frontend = enable_qkv_frontend and (
            hidden_size,
            self.local_heads,
            self.local_kv_heads,
            head_dim,
            norm_eps,
        ) == (6144, 48, 16, 128, 1e-6)

        # Topology-derived constants: TP shards both head counts by the same
        # factor, so the GQA ratio is invariant. Resolve them once here instead
        # of recomputing from tensor shapes on every forward.
        if num_heads % num_kv_heads:
            raise ValueError(f"Q heads {num_heads} must be divisible by KV heads {num_kv_heads}")
        self.q_per_kv = num_heads // num_kv_heads
        self.q_group_size = self.q_per_kv * head_dim
        self.packed_qkv_sections = (self.q_group_size, head_dim, head_dim)

        qkv_sections = [num_heads * head_dim, num_kv_heads * head_dim * 2]
        if self._fuse_qkv_frontend:
            qkv_sections.append(num_heads)
        self.to_qkv = MergedColumnParallelLinear(hidden_size, qkv_sections, tp_size=tp_size)
        self.to_gate = (
            None
            if self._fuse_qkv_frontend
            else ColumnParallelLinear(
                hidden_size,
                num_heads,
                bias=False,
                gather_output=False,
                tp_size=tp_size,
            )
        )
        self.to_out = RowParallelLinear(num_heads * head_dim, hidden_size, tp_size=tp_size)
        self.norm_q = RMSNorm(head_dim, norm_eps)
        self.norm_k = RMSNorm(head_dim, norm_eps)
        # The fused split consumes JoyOV2's interleaved [Q | K0V0 | K1V1 | ...]
        # packing directly, so checkpoint weights and the fallback path match.
        self._split_qkv_rope = self._split_qkv_rope_fused if enable_split_qkv_rope else self._split_qkv_rope_fallback
        # Reused per-layer buffer for the gate projection output; avoids one
        # fresh [b, s, heads, 1] allocation per layer per step.
        self._gate_out_buf: tuple[tuple[int, int, int, int], torch.Tensor] | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> JoyOV2Attention:
        self._gate_out_buf = None
        return super()._apply(fn, recurse)

    def _project_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Project the per-head gate on the current stream."""
        b, s = x.size(0), x.size(1)
        return torch.sigmoid(self.to_gate(x)).view(b, s, self.local_heads, 1)

    def _gate_out_view(self, x: torch.Tensor, b: int, s: int) -> torch.Tensor:
        """Return a reusable [b, s, local_heads, 1] gate buffer for this layer.

        The buffer is written on the auxiliary stream and read on the main
        stream after the two streams are joined, so one slot per layer is enough.
        """
        shape = (b, s, self.local_heads, 1)
        cached = self._gate_out_buf
        if cached is None or cached[0] != shape or cached[1].dtype != x.dtype or cached[1].device != x.device:
            cached = (shape, torch.empty(shape, dtype=x.dtype, device=x.device))
            self._gate_out_buf = cached
        return cached[1]

    def _split_qkv_rope_fused(
        self,
        qkv: torch.Tensor,
        rope: RopeInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split packed QKV, normalize Q/K, and apply NeoX RoPE in one kernel."""
        b, s = qkv.size(0), qkv.size(1)
        cos, sin = rope[:2]
        q_out, k_out, v_out = kernels.split_qkv_norm_rope(
            qkv,
            cos,
            sin,
            self.norm_q.weight,
            self.norm_k.weight,
            self.local_heads,
            self.local_kv_heads,
            self.norm_q.eps,
            kv_interleaved=True,
        )
        return (
            q_out.view(b, s, self.local_heads, self.head_dim),
            k_out.view(b, s, self.local_kv_heads, self.head_dim),
            v_out.view(b, s, self.local_kv_heads, self.head_dim),
        )

    def _split_qkv_rope_fallback(
        self,
        qkv: torch.Tensor,
        rope: RopeInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split packed QKV, normalize Q/K, and apply NeoX RoPE in eager mode."""
        b, s = qkv.size(0), qkv.size(1)
        cos, sin = rope[:2]
        q, kv = qkv.split([self.local_q_size, self.local_kv_size], dim=-1)
        q = q.view(b, s, self.local_heads, self.head_dim)
        kv_view = kv.view(b, s, self.local_kv_heads, self.head_dim * 2)
        k, v = kv_view.chunk(2, dim=-1)
        v = v.contiguous()
        q = self.norm_q(q.reshape(-1, self.head_dim)).view(b, s, self.local_heads, self.head_dim)
        k = self.norm_k(k.reshape(-1, self.head_dim)).view(b, s, self.local_kv_heads, self.head_dim)
        return apply_rotary_neox(q, cos[0], sin[0]), apply_rotary_neox(k, cos[0], sin[0]), v

    def _reshard_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sp_size: int,
        reshard_mode: ReshardMode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Reshard Q/K/V for Ulysses or gather full K/V for AllGather SP."""
        if reshard_mode == "ulysses":
            b, s = q.shape[:2]
            # GQA maps each KV head to q_per_kv consecutive query heads.
            # Pack each group as [Q_0 | ... | Q_(R-1) | K | V], R=q_per_kv,
            # without repeating K/V: [B, s, Hkv, (R+2)*D].
            if (
                _HAS_TRITON
                and q.device.type == "npu"
                and b == 1
                and self.head_dim == 128
                and q.dtype == torch.bfloat16
                and self.local_heads // sp_size <= 8
            ):
                from xllm.python.kernels_npu.triton.ulysses_qkv import pack_ulysses_qkv

                send = pack_ulysses_qkv(q, k, v, sp_size)
                recv = torch.empty_like(send)
                group = collectives.named_group(self.sp_group, q.device)
                torch.distributed.all_to_all_single(recv, send, group=group)
                packed_qkv = recv.flatten(0, 1).unsqueeze(0)
            else:
                q_grouped = q.reshape(b, s, self.local_kv_heads, self.q_group_size)
                packed_qkv = torch.cat((q_grouped, k, v), dim=-1)
                packed_qkv = collectives.all_to_all_4D(packed_qkv, 2, 1, self.sp_group)
            # Unpack features and restore Q's head axis in its original order.
            q_grouped, k, v = packed_qkv.split(self.packed_qkv_sections, dim=-1)
            # Only the sequence length and the per-rank KV head count depend on
            # SP; the GQA ratio is the constant resolved in __init__.
            q = q_grouped.reshape(b, packed_qkv.size(1), packed_qkv.size(2) * self.q_per_kv, self.head_dim)
            # Split views retain packed strides; restore the contiguous layout
            # returned by the original separate collectives for attention.
            return q.contiguous(), k.contiguous(), v.contiguous(), 0
        if reshard_mode == "kv_allgather":
            query_offset = collectives.named_group_rank(self.sp_group, q.device) * q.size(1)
            packed = torch.cat((k, v), dim=2)
            if packed.size(0) == 1:
                gathered = collectives.all_gather(packed.squeeze(0), 0, sp_size, self.sp_group).unsqueeze(0)
            else:
                gathered = collectives.all_gather(packed, 1, sp_size, self.sp_group)
            k, v = gathered.chunk(2, dim=2)
            return q, k, v, query_offset
        return q, k, v, 0

    def _reshard_mode(self, sp_size: int) -> ReshardMode:
        """Return the attention layout for the current SP configuration."""
        if sp_size == 1:
            return "none"
        if self.sp_mode == "ulysses":
            return "ulysses"
        return "kv_allgather"

    def _run_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """Dispatch packed attention according to the configured backend."""
        if q.device.type == "npu" and q.dtype in (torch.bfloat16, torch.float16):
            if self._a3_attention and q.dtype == torch.bfloat16 and q.size(0) == 1:
                return self._run_laser_attention(q, k, v, attn_meta, query_offset, reshard_mode)
            return self._run_fusion_attention(q, k, v, attn_meta, query_offset, reshard_mode)

        q_bhsd = q.transpose(1, 2)
        k_bhsd = k.transpose(1, 2)
        v_bhsd = v.transpose(1, 2)
        enable_gqa = q_bhsd.size(1) != k_bhsd.size(1)
        allow_varlen = (
            len(attn_meta.lengths) > 1 or k.size(1) != attn_meta.cu_host[-1] or reshard_mode == "kv_allgather"
        )
        if allow_varlen:
            out = sdpa_varlen(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                attn_meta.cu_host,
                enable_gqa=enable_gqa,
                query_offset=query_offset,
            )
        else:
            out = F.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                enable_gqa=enable_gqa,
            )
        return out.transpose(1, 2).contiguous()

    @staticmethod
    def _run_laser_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """The A3 kernel selects Laser or FA per sample using its unpadded key length."""
        bounds = attn_meta.cu_host[: len(attn_meta.lengths) + 1]
        q, k, v = (tensor.squeeze(0) for tensor in (q, k, v))
        if reshard_mode == "kv_allgather":
            # Clip cumulative offsets to the query shard; KV offsets stay global.
            query_ends = [min(q.size(0), max(0, end - query_offset)) for end in bounds]
            kv_ends = bounds
        else:
            query_ends = [0, *(end for start, end in zip(bounds[:-1], bounds[1:], strict=True) if end > start)]
            kv_ends = None
        valid = query_ends[-1]
        valid_out = (
            kernels.laser_attention_tnd(
                q[:valid].contiguous(), k[: bounds[-1]].contiguous(), v[: bounds[-1]].contiguous(), query_ends, kv_ends
            )
            if valid
            else q[:0]
        )
        if valid_out.size(0) < q.size(0):
            pad = q.new_zeros((q.size(0) - valid_out.size(0), q.size(1), q.size(2)))
            valid_out = torch.cat((valid_out, pad), dim=0)
        return valid_out.unsqueeze(0)

    @staticmethod
    def _run_fusion_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """Run BSND fusion with the same sample and query-shard boundaries."""
        bounds = attn_meta.cu_host
        lengths = attn_meta.lengths
        if (
            reshard_mode != "kv_allgather"
            and len(lengths) > 1
            and lengths[0] > 0
            and lengths.count(lengths[0]) == len(lengths)
            and q.size(1) == bounds[-1]
        ):
            batch_shape = (len(lengths), lengths[0])
            q, k, v = (tensor.squeeze(0).unflatten(0, batch_shape) for tensor in (q, k, v))
            return kernels.fusion_attention_bsnd(q, k, v).flatten(0, 1).unsqueeze(0)

        if len(bounds) > 2 or k.size(1) != bounds[-1] or reshard_mode == "kv_allgather":
            query_limit = query_offset + q.size(1)
            outputs = []
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                if end <= start:
                    raise ValueError(f"fusion attention empty sample: [{start}, {end})")
                query_start = max(start, query_offset) - query_offset
                query_end = min(end, query_limit) - query_offset
                if query_start < query_end:
                    outputs.append(
                        kernels.fusion_attention_bsnd(q[:, query_start:query_end], k[:, start:end], v[:, start:end])
                    )
            tail = min(q.size(1), max(0, query_limit - bounds[-1]))
            if tail:
                outputs.append(q.new_zeros((q.size(0), tail, q.size(2), q.size(3))))
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        else:
            out = kernels.fusion_attention_bsnd(q, k, v)
        return out

    def forward(
        self,
        x: torch.Tensor,  # [B, S, H]
        rope: RopeInput,
        attn_meta: AttentionMeta,
    ) -> torch.Tensor:
        """Run gated attention over one SP-local sequence shard."""
        sp_size = attn_meta.sp_size
        reshard_mode = self._reshard_mode(sp_size)
        b, s = x.size(0), x.size(1)
        use_gate_stream = False

        if (
            self._fuse_qkv_frontend
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and b == 1
            and 0 < s <= 2**31 - 1
            and len(rope) == 3
        ):
            q, k, v, gate = kernels.qkv_projection_rmsnorm_rope_gate(
                x.contiguous(),
                self.to_qkv.linear.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                rope[2],
                self.local_heads,
                self.local_kv_heads,
            )
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            gate_s = gate.unsqueeze(-1)
        elif self.to_gate is None:
            qkv, gate = self.to_qkv(x).split((self.local_q_size + self.local_kv_size, self.local_heads), dim=-1)
            q, k, v = self._split_qkv_rope(qkv.contiguous(), rope)
            gate_s = torch.sigmoid(gate).unsqueeze(-1)
        else:
            qkv = self.to_qkv(x)
            use_gate_stream = x.device.type == "npu"
            if use_gate_stream:
                gs = gate_stream(x.device)
                cur = torch.npu.current_stream(x.device)
                gs.wait_stream(cur)
                with torch.npu.stream(gs):
                    gate_s = self._gate_out_view(x, b, s)
                    torch.sigmoid(self.to_gate(x), out=gate_s.view(b, s, self.local_heads))
            else:
                gate_s = self._project_gate(x)
            q, k, v = self._split_qkv_rope(qkv, rope)
        q, k, v, query_offset = self._reshard_qkv(q, k, v, sp_size, reshard_mode)

        out = self._run_attention(q, k, v, attn_meta, query_offset, reshard_mode)

        if reshard_mode == "ulysses":
            out = collectives.all_to_all_4D(out, 1, 2, self.sp_group)

        if use_gate_stream:
            cur.wait_stream(gs)
        out = out.reshape(b, out.size(1), self.local_heads, self.head_dim)
        out.mul_(gate_s)
        return self.to_out(out.reshape(b, s, self.local_q_size))

    def load_weights(self, state_dicts: list, rank: int, world: int) -> None:
        self.to_qkv.load_full(state_dicts, "to_qkv", rank, world)
        self._load_gate_weight(state_dicts, "to_qkv", rank, world)
        self.to_out.load_full(state_dicts, "to_out", rank, world)
        loaded = {"norm_q.weight": False, "norm_k.weight": False}
        params = {
            "norm_q.weight": self.norm_q.weight,
            "norm_k.weight": self.norm_k.weight,
        }
        for state_dict in state_dicts:
            for name in loaded:
                if not loaded[name] and state_dict.has(name):
                    params[name].data.copy_(state_dict.get_tensor(name))
                    loaded[name] = True
        require_loaded(loaded, type(self).__name__)

    def _load_gate_weight(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        """Extract the packed checkpoint's trailing gate section for this rank."""
        packed_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim + self.num_heads
        loaded = False
        for state_dict in state_dicts:
            full = f"{prefix}.weight"
            if not loaded and state_dict.has(full):
                tensor = state_dict.get_tensor(full)
                if tensor.size(0) != packed_out:
                    raise RuntimeError(f"packed QKV+gate weight has {tensor.size(0)} rows, expected {packed_out}")
                if self.to_gate is not None:
                    gate = tensor[(self.num_heads + 2 * self.num_kv_heads) * self.head_dim :]
                    self.to_gate.linear.weight.data.copy_(_shard_column(gate, rank, world))
                loaded = True
        require_loaded({"weight": loaded}, f"{prefix}.gate")


class JoyOV2TransformerBlock(nn.Module):
    """Single JoyOV2 block: modulated attention + sandwich norms + FFN/MoE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_hidden_size: int,
        norm_eps: float,
        sandwich_norm: bool,
        modulation: bool,
        use_moe: bool,
        moe_hidden_size: int,
        num_experts: int,
        top_p: float,
        share_expert_dim: int,
        routed_scaling_factor: float,
        sp_group: str | None,
        tp_size: int = 1,
        sp_mode: str = "ulysses",
        ep_group: torch.distributed.ProcessGroup | None = None,
        moe_tp_group: torch.distributed.ProcessGroup | None = None,
        expert_weight_nz: bool = False,
        overlap_dispatch: bool = False,
        a3_attention: bool = False,
        enable_qkv_frontend: bool = False,
        enable_split_qkv_rope: bool = False,
        ada_rms_norm: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.sandwich_norm = sandwich_norm
        self.modulation = modulation
        self.use_moe = use_moe
        self.tp_size = tp_size
        self._fuse_rms = hidden_size == 6144 and norm_eps == 1e-6
        self._ada_rms_norm = ada_rms_norm

        self.norm1 = RMSNorm(hidden_size, norm_eps)
        self.norm2 = RMSNorm(hidden_size, norm_eps)
        if sandwich_norm:
            self.norm1_post = RMSNorm(hidden_size, norm_eps)
            self.norm2_post = RMSNorm(hidden_size, norm_eps)
        if modulation:
            self.mod = JoyOV2Modulate(hidden_size, 6)
        self.attn = JoyOV2Attention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            norm_eps,
            sp_group,
            tp_size,
            sp_mode,
            a3_attention=a3_attention,
            enable_qkv_frontend=enable_qkv_frontend,
            enable_split_qkv_rope=enable_split_qkv_rope,
        )
        if use_moe:
            self.ff = JoyOV2MoEFeedForward(
                hidden_size,
                moe_hidden_size,
                num_experts,
                top_p,
                share_expert_dim,
                routed_scaling_factor,
                ep_group,
                moe_tp_group,
                expert_weight_nz=expert_weight_nz,
                overlap_dispatch=overlap_dispatch,
            )
        else:
            self.ff = JoyOV2DenseFFN(hidden_size, ffn_hidden_size, tp_size)

    def _rms_norm_modulate(
        self, x: torch.Tensor, norm: RMSNorm, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        if self._ada_rms_norm is not None:
            return self._ada_rms_norm(x, scale, shift, norm.weight, norm.eps)

        x_float = x.float()
        normalized = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + norm.eps)
        normalized = (normalized * norm.weight.float()).to(x.dtype)
        return normalized * (1 + scale) + shift

    def forward(
        self,
        x: torch.Tensor,  # [B, S, H]
        timestep_emb: torch.Tensor | None,  # [N, 6H]
        rope: RopeInput,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale_msa = gate_msa = shift_msa = None
        scale_mlp = gate_mlp = shift_mlp = None
        modulated = False
        if self.modulation and timestep_emb is not None:
            mods = self.mod(timestep_emb)
            scale_msa, gate_msa, shift_msa, scale_mlp, gate_mlp, shift_mlp = mods
            modulated = True

        s = x.size(1)
        sample_ids = token_sample_ids if token_sample_ids is not None else attn_meta.sample_ids
        ops = (
            _triton_operator_module("fused_rmsnorm")
            if _HAS_TRITON and self._fuse_rms and x.device.type == "npu" and x.dtype == torch.bfloat16
            else None
        )
        use_fused_rms = ops is not None and ops.supports_device(x.device)

        def expand(t: torch.Tensor) -> torch.Tensor:
            if sample_ids.numel() != s:
                raise ValueError(f"sample_ids length {sample_ids.numel()} != seq {s}")
            return t.index_select(0, sample_ids).unsqueeze(0)

        if modulated and use_fused_rms:
            if sample_ids.numel() != s:
                raise ValueError(f"sample_ids length {sample_ids.numel()} != seq {s}")
            attn_in = ops.indexed_rmsnorm_modulate(
                x.contiguous(),
                self.norm1.weight,
                scale_msa,
                shift_msa,
                sample_ids.contiguous(),
            )
        elif modulated:
            attn_in = self._rms_norm_modulate(x, self.norm1, expand(scale_msa), expand(shift_msa))
        else:
            attn_in = self.norm1(x)
        attn_out = self.attn(attn_in, rope, attn_meta)

        if use_fused_rms and self.sandwich_norm:
            if modulated:
                h, ffn_in = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
                    attn_out.contiguous(),
                    self.norm1_post.weight,
                    gate_msa,
                    x.contiguous(),
                    self.norm2.weight,
                    scale_mlp,
                    shift_mlp,
                    sample_ids.contiguous(),
                )
            else:
                h, ffn_in = ops.rmsnorm_add_rmsnorm(
                    attn_out.contiguous(),
                    self.norm1_post.weight,
                    x.contiguous(),
                    self.norm2.weight,
                )
        else:
            if self.sandwich_norm:
                attn_out = self.norm1_post(attn_out)
            if modulated:
                attn_out = attn_out * expand(gate_msa)
            h = x + attn_out
            if modulated:
                ffn_in = self._rms_norm_modulate(h, self.norm2, expand(scale_mlp), expand(shift_mlp))
            else:
                ffn_in = self.norm2(h)
        if self.use_moe:
            ffn_out = self.ff(
                ffn_in,
                attn_meta.lengths,
                attn_meta.sample_ids,
                sp_size=attn_meta.sp_size,
                tp_size=self.tp_size,
                routing_meta=attn_meta.ec_routing,
            )
        else:
            ffn_out = self.ff(ffn_in)
        if use_fused_rms and self.sandwich_norm:
            if modulated:
                return ops.indexed_rmsnorm_gate_add(
                    ffn_out.contiguous(),
                    self.norm2_post.weight,
                    gate_mlp,
                    h.contiguous(),
                    sample_ids.contiguous(),
                )
            return ops.rmsnorm_add(ffn_out.contiguous(), self.norm2_post.weight, h.contiguous())
        if self.sandwich_norm:
            ffn_out = self.norm2_post(ffn_out)
        if modulated:
            ffn_out = ffn_out * expand(gate_mlp)
        return h + ffn_out

    def load_weights(
        self,
        state_dicts: list,
        rank: int,
        world: int,
    ) -> None:
        loaded = {"norm1.weight": False, "norm2.weight": False}
        if self.sandwich_norm:
            loaded["norm1_post.weight"] = False
            loaded["norm2_post.weight"] = False
        params = {
            "norm1.weight": self.norm1.weight,
            "norm2.weight": self.norm2.weight,
        }
        if self.sandwich_norm:
            params["norm1_post.weight"] = self.norm1_post.weight
            params["norm2_post.weight"] = self.norm2_post.weight
        for state_dict in state_dicts:
            for name in loaded:
                if not loaded[name] and state_dict.has(name):
                    params[name].data.copy_(state_dict.get_tensor(name))
                    loaded[name] = True
        require_loaded(loaded, type(self).__name__)
        if self.modulation:
            self.mod.load_weights(prefixed(state_dicts, "mod."))
        self.attn.load_weights(prefixed(state_dicts, "attn."), rank, world)
        self.ff.load_weights(prefixed(state_dicts, "ff."), rank, world)


class JoyOV2Transformer3DModel(DiTComponentBase, SequenceParallelMixin):
    """T2VA triple-stream DiT: 3 refiner streams + packed mix MoE layers."""

    def __init__(
        self,
        config: dict,
        sp_group: str | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        sp_mode: str = "ulysses",
    ) -> None:
        DiTComponentBase.__init__(self)
        SequenceParallelMixin.__init__(self, sp_group=sp_group)
        self._dtype = dtype if dtype is not None else torch.bfloat16
        self._device = device
        self._rolling_weights: JoyORollingWeights | None = None
        self._rolling_order: dict[bool, tuple[nn.Module, ...]] = {}
        self._request_attn_meta: PackedAttentionMeta | None = None
        self._cached_text_input: torch.Tensor | None = None
        self._cached_text_emb: torch.Tensor | None = None
        self._cfg_pixel_meta: AttentionMeta | None = None
        self._cfg_audio_meta: AttentionMeta | None = None
        use_npu_ops = device is not None and device.type == "npu"
        self._native_qkv_enabled = use_npu_ops and kernels.supports_qkv_projection_rmsnorm_rope_gate(device)
        # Fused operators ship per SoC. Resolve them once here; the blocks
        # receive the selected path instead of re-deciding per forward.
        ada_rms_norm = kernels.ada_rms_norm if use_npu_ops and kernels.supports_ada_rms_norm(device) else None
        fused_split_qkv = (
            use_npu_ops
            and getattr(kernels, "split_qkv_norm_rope", None) is not None
            and kernels.supports_split_qkv_norm_rope(device)
        )
        if use_npu_ops and ada_rms_norm is None:
            logger.warning("ada_rms_norm is enabled but unavailable on %s; using the eager modulation", device)
        if use_npu_ops and not fused_split_qkv:
            logger.warning("split_qkv_norm_rope is enabled but unavailable on %s; using the eager QKV split", device)

        self.hidden_size = int(config.get("hidden_size", 6144))
        self.num_heads = int(config.get("num_attention_heads", 48))
        self.num_kv_heads = int(config.get("num_kv_heads", 16))
        self.head_dim = int(config.get("head_dim", 128))
        self.num_layers = int(config.get("num_layers", 51))
        self.num_encoder_layers = int(config.get("num_encoder_layers", 2))
        self.num_experts = int(config.get("num_experts", 48))
        self.moe_hidden_size = int(config.get("moe_hidden_size", 4096))
        self.share_expert_dim = int(config.get("share_expert_dim", 8192))
        self.ffn_hidden_size = int(config.get("ffn_hidden_size", 16384))
        self.latent_channels = int(config.get("latent_channels", 128))
        self.text_dim = int(config.get("text_dim", 5120))
        self.rope_theta = float(config.get("rope_theta", 10000.0))
        # The checkpoint stores null for unset optionals (diffusers
        # convention); ModelArgs on the C++ side heals null the same way.
        self.mrope_section = [int(v) for v in (config.get("mrope_section") or [16, 24, 24])]
        # Lazy FP32 cache, excluded from state_dict.
        self._inv_freq: torch.Tensor | None = None
        self.norm_eps = float(config.get("norm_eps", 1e-6))
        self.sandwich_norm = bool(config.get("sandwich_norm", True))
        self.top_p = float(config.get("top_p", 0.125))
        self.routed_scaling_factor = float(config.get("routed_scaling_factor", 10.0))

        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_attention_heads*head_dim ({self.num_heads * self.head_dim}) != hidden_size ({self.hidden_size})"
            )

        tp_size = tp_group_size(device)
        self.tp_size = tp_size
        self.tp_rank = tp_group_rank(device)
        ep_group = collectives.named_group(EP_GROUP, device) if device is not None else None
        moe_tp_group = collectives.named_group(MOE_TP_GROUP, device) if device is not None else None
        sp_size = collectives.named_group_size(sp_group, device) if sp_group is not None and device is not None else 1
        ep_size, _ = _group_size_rank(ep_group)
        moe_tp_size, _ = _group_size_rank(moe_tp_group)
        if tp_size == 1 and moe_tp_size == 1:
            if ep_size not in (1, sp_size):
                raise ValueError("JoyOV2 requires ep=sp or pure SP with ep=moe_tp=1")
        elif ep_size != sp_size or moe_tp_size != tp_size:
            raise ValueError("JoyOV2 requires ep=sp and moe_tp=tp")
        if ep_size > 1 and collectives.named_group_ranks(sp_group, device) != collectives.named_group_ranks(
            EP_GROUP, device
        ):
            raise ValueError("JoyOV2 SP/EP require identical ordered ranks")
        if moe_tp_size > 1 and collectives.named_group_ranks(TP_GROUP, device) != collectives.named_group_ranks(
            MOE_TP_GROUP, device
        ):
            raise ValueError("JoyOV2 tp and moe_tp require identical ordered ranks")
        self.sp_mode = sp_mode
        if self.sp_mode not in ("ulysses", "kv_allgather"):
            raise ValueError(f"Unsupported JoyOV2 sequence mode: {self.sp_mode}")
        if self.sp_mode == "ulysses":
            ulysses_heads = tp_size * sp_size
            if self.num_heads % ulysses_heads or self.num_kv_heads % ulysses_heads:
                raise ValueError("Ulysses requires attention and KV heads divisible by TP size times SP size")
        self.sp_size = sp_size

        a3_attention = expert_weight_nz = overlap_dispatch = self.routing_pack = False
        if use_npu_ops:
            import xllm_runtime

            a3_attention = self.head_dim == 128 and xllm_runtime.is_ascend_a3()
            expert_weight_nz = (
                self._dtype == torch.bfloat16
                and self.hidden_size % 16 == 0
                and (self.moe_hidden_size // moe_tp_size) % 16 == 0
                and xllm_runtime.supports_expert_bmm_nz()
            )
            self.routing_pack = (
                _HAS_TRITON
                and ep_size == sp_size > 1
                and tp_size == moe_tp_size == 1
                and self.num_experts == 48
                and self.top_p > 0
                and _triton_operator_module("expert_choice_routing").supports_device(device)
            )
            overlap_dispatch = (
                sp_mode == "kv_allgather"
                and ep_size == sp_size == 2
                and collectives.named_group_size("dit_cfg", device) == 2
            )

        def column(in_f: int, out_f: int, bias: bool = True) -> ColumnParallelLinear:
            return ColumnParallelLinear(in_f, out_f, bias=bias, gather_output=True, tp_size=tp_size)

        self.x_embedder = column(self.latent_channels, self.hidden_size)
        self.audio_embedder = column(self.latent_channels, self.hidden_size)
        self.context_embedder_norm = RMSNorm(self.text_dim, self.norm_eps)
        self.context_embedder_proj = column(self.text_dim, self.hidden_size)
        # Checkpoint: time_embedder.linear_1 / linear_2 (no bias)
        self.time_embedder_linear_1 = column(256, self.hidden_size, bias=False)
        self.time_embedder_linear_2 = column(self.hidden_size, self.hidden_size * 6, bias=False)
        self.proj_out_norm = RMSNorm(self.hidden_size, self.norm_eps)
        self.proj_out_linear = column(self.hidden_size, self.latent_channels)
        self.audio_proj_out_norm = RMSNorm(self.hidden_size, self.norm_eps)
        self.audio_proj_out_linear = column(self.hidden_size, self.latent_channels)

        def make_block(modulation: bool, use_moe: bool) -> JoyOV2TransformerBlock:
            return JoyOV2TransformerBlock(
                self.hidden_size,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.ffn_hidden_size,
                self.norm_eps,
                self.sandwich_norm,
                modulation,
                use_moe,
                self.moe_hidden_size,
                self.num_experts,
                self.top_p,
                self.share_expert_dim,
                self.routed_scaling_factor,
                sp_group,
                tp_size,
                sp_mode=self.sp_mode,
                ep_group=ep_group,
                moe_tp_group=moe_tp_group,
                expert_weight_nz=expert_weight_nz,
                overlap_dispatch=overlap_dispatch,
                a3_attention=a3_attention,
                enable_qkv_frontend=self._native_qkv_enabled,
                enable_split_qkv_rope=fused_split_qkv,
                ada_rms_norm=ada_rms_norm,
            )

        self.noise_refiner = nn.ModuleList(
            make_block(modulation=True, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        self.context_text_refiner = nn.ModuleList(
            make_block(modulation=False, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        self.audio_refiner = nn.ModuleList(
            make_block(modulation=True, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        # Layer 0 is dense; layers 1..N-1 are Expert-Chosen MoE.
        self.transformer_blocks = nn.ModuleList(
            make_block(modulation=True, use_moe=layer_index > 0) for layer_index in range(self.num_layers)
        )

        self.to(self._dtype)

    def prepare_rolling_load(self, device: torch.device, dtype: torch.dtype | None, num_slots: int) -> None:
        if device.type != "npu":
            raise ValueError("JoyOV2 rolling load requires an NPU")
        if dtype is not None and dtype != self._dtype:
            raise ValueError("JoyOV2 rolling load uses the dtype selected when loading the checkpoint")
        if self._rolling_weights is not None:
            if self._rolling_weights.device == device and self._rolling_weights.num_slots == num_slots:
                return
            raise RuntimeError("JoyOV2 rolling slots cannot change device or count after allocation")

        text_video = (*self.context_text_refiner, *self.noise_refiner)
        audio = tuple(self.audio_refiner)
        mix = tuple(self.transformer_blocks)
        all_blocks = (*text_video, *audio, *mix)
        self._rolling_order = {False: (*text_video, *mix), True: all_blocks}

        def refresh_weight_views(block: nn.Module) -> None:
            if isinstance(block, JoyOV2TransformerBlock) and block.use_moe:
                block.ff.refresh_expert_weight_views()

        self._rolling_weights = JoyORollingWeights(all_blocks, device, num_slots, refresh_weight_views)
        # Block parameters already view the reusable slots. Move only the
        # embeddings, timestep projections and output layers.
        for module in self.children():
            if not isinstance(module, nn.ModuleList):
                module.to(device=device)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> JoyOV2Transformer3DModel:
        if self._rolling_weights is not None:
            raise RuntimeError("JoyOV2 rolling parameters must stay bound to their device slots")
        return super()._apply(fn, recurse)

    # ---- rope ---------------------------------------------------------------

    def _inv_freq_for(self, device: torch.device) -> torch.Tensor:
        """Cache inverse frequencies in FP32 to preserve large-angle precision."""
        inv = self._inv_freq
        if inv is None or inv.device != device:
            inv = 1.0 / (
                self.rope_theta
                ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
            )
            self._inv_freq = inv
        return inv

    def compute_freqs_cis(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Interleaved 3D MRoPE as [S, head_dim] packed [cos|sin]."""
        if position_ids.size(0) != 3:
            raise ValueError(f"MRoPE position_ids must be [3, S], got {position_ids.shape}")
        half = self.head_dim // 2
        inv_freq = self._inv_freq_for(position_ids.device)
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        cos = freqs.cos()
        sin = freqs.sin()

        sec_h = self.mrope_section[1] if len(self.mrope_section) > 1 else 0
        sec_w = self.mrope_section[2] if len(self.mrope_section) > 2 else 0

        def pack(t: torch.Tensor) -> torch.Tensor:
            result = t[0].clone()
            for i in range(sec_h):
                idx = 1 + i * 3
                if idx < half:
                    result[..., idx] = t[1][..., idx]
            for i in range(sec_w):
                idx = 2 + i * 3
                if idx < half:
                    result[..., idx] = t[2][..., idx]
            return result

        return torch.cat([pack(cos), pack(sin)], dim=-1)

    @staticmethod
    def _pack_modalities(
        streams: list[torch.Tensor],
        lengths: list[list[int]],
    ) -> torch.Tensor:
        """Pack refiner outputs in sample-major order, reusing single CFG outputs."""
        samples = []
        for stream, lens in zip(streams, lengths):
            if stream.size(0) == lens[0] and len(lens) == 2 and lens[0] == lens[1]:
                # The pipeline mirrors the updated latent onto both CFG halves.
                # Text-independent refiners return one output for both samples.
                samples.append((stream, stream))
            else:
                samples.append(stream.split(lens, dim=0))
        return torch.cat([chunk for sample in zip(*samples) for chunk in sample], dim=0)

    # ---- forward -------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,  # [S, latent_channels] packed pixels
        text_embeddings: torch.Tensor,  # [T, text_dim] packed text
        timestep: torch.Tensor,  # [N]
        attn_meta: PackedAttentionMeta,
        audio_hidden_states: torch.Tensor | None = None,  # [A, latent_channels]
        *,
        preload_next_step: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rolling = self._rolling_weights
        if rolling is None:
            return self._forward_impl(hidden_states, text_embeddings, timestep, attn_meta, audio_hidden_states)
        text_cached = (
            self._request_attn_meta is attn_meta
            and self._cached_text_input is text_embeddings
            and self._cached_text_emb is not None
        )
        blocks = self._rolling_order[audio_hidden_states is not None]
        if text_cached:
            blocks = blocks[len(self.context_text_refiner) :]
        with rolling.lock:
            rolling.begin_step(blocks, preload_next_step=preload_next_step)
            return self._forward_impl(hidden_states, text_embeddings, timestep, attn_meta, audio_hidden_states)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        text_embeddings: torch.Tensor,
        timestep: torch.Tensor,
        attn_meta: PackedAttentionMeta,
        audio_hidden_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = hidden_states.dtype

        t_emb = timestep_embedding(timestep * 1000.0, 256).to(dtype)
        timestep_emb = self.time_embedder_linear_2(F.silu(self.time_embedder_linear_1(t_emb)))

        text_lens = attn_meta.text.lengths
        pixel_lens = attn_meta.pixel.lengths
        audio_meta = attn_meta.audio
        has_audio = audio_meta is not None
        if has_audio != (audio_hidden_states is not None):
            raise ValueError("audio embeddings and audio metadata must be provided together")
        audio_lens = audio_meta.lengths if has_audio else None

        if self._request_attn_meta is not attn_meta or self._cached_text_input is not text_embeddings:
            self._request_attn_meta = attn_meta
            self._cached_text_input = text_embeddings
            self._cached_text_emb = None
            self._cfg_pixel_meta = _first_cfg_refiner_meta(attn_meta.pixel)
            self._cfg_audio_meta = _first_cfg_refiner_meta(attn_meta.audio) if attn_meta.audio is not None else None

        # Text conditioning is invariant across denoise steps. Cache both the
        # projection and the complete refiner output once per request.
        text_emb = self._cached_text_emb
        if text_emb is None:
            text_emb = self._run_sp_stage(
                self.context_text_refiner,
                text_embeddings,
                None,
                attn_meta.text,
                embedder=lambda value: self.context_embedder_proj(self.context_embedder_norm(value)),
                needs_sample_ids=False,
            )
            self._cached_text_emb = text_emb

        pixel_meta = self._cfg_pixel_meta
        pixel_input = hidden_states[: pixel_lens[0]] if pixel_meta is not None else hidden_states
        pixel_emb = self._run_sp_stage(
            self.noise_refiner,
            pixel_input,
            timestep_emb,
            pixel_meta if pixel_meta is not None else attn_meta.pixel,
            embedder=self.x_embedder,
        )

        audio_emb = None
        if has_audio:
            audio_input = (
                audio_hidden_states[: audio_lens[0]] if self._cfg_audio_meta is not None else audio_hidden_states
            )
            audio_emb = self._run_sp_stage(
                self.audio_refiner,
                audio_input,
                timestep_emb,
                self._cfg_audio_meta if self._cfg_audio_meta is not None else audio_meta,
                embedder=self.audio_embedder,
            )
        lengths = [text_lens, pixel_lens]
        streams = [text_emb.squeeze(0), pixel_emb.squeeze(0)]
        if audio_emb is not None:
            lengths.append(audio_lens)
            streams.append(audio_emb.squeeze(0))
        x = self._pack_modalities(streams, lengths)
        del streams, text_emb, pixel_emb, audio_emb
        x = self._run_sp_stage(self.transformer_blocks, x, timestep_emb, attn_meta.mix)
        pixel_hidden, audio_hidden = self._unpack_modalities(x, lengths)
        pixel_vel = self.proj_out_linear(self.proj_out_norm(pixel_hidden))
        audio_vel = None
        if audio_hidden is not None:
            audio_vel = self.audio_proj_out_linear(self.audio_proj_out_norm(audio_hidden))
        return pixel_vel, audio_vel

    @staticmethod
    def _unpack_modalities(
        x: torch.Tensor,
        lengths: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Unpack sample-major output into packed pixel and audio hidden states."""
        stream_count = len(lengths)
        packed_lengths = [length for sample in zip(*lengths) for length in sample]
        chunks = x.squeeze(0).split(packed_lengths, dim=0)
        pixel_hidden = torch.cat(chunks[1::stream_count], dim=0)
        audio_hidden = None
        if stream_count == 3:
            audio_hidden = torch.cat(chunks[2::stream_count], dim=0)
        return pixel_hidden, audio_hidden

    def _run_blocks(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        timestep_emb: torch.Tensor | None,
        rope: RopeInput,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None,
        *,
        rolling: JoyORollingWeights | None = None,
    ) -> torch.Tensor:
        """Run one layer stack on a full or SP-local sequence shard."""
        for block in layers:
            if rolling is not None:
                rolling.wait_for(block)
            try:
                x = block(x, timestep_emb, rope, attn_meta, token_sample_ids=token_sample_ids)
            finally:
                if rolling is not None:
                    rolling.record_consumed(block)
            if rolling is not None:
                rolling.prefetch_next(block)
        return x

    def _run_stage_locally(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        freqs: torch.Tensor,
        timestep_emb: torch.Tensor | None,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None,
        *,
        embedder: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Embed and run one stage on a full or SP-local sequence shard."""
        embedded = embedder(x) if embedder is not None else x
        if embedded.dim() == 2:
            embedded = embedded.unsqueeze(0)
        rope = _build_rope_tables(freqs, embedded.dtype)
        if self._native_qkv_enabled:
            rope = (*rope, freqs.contiguous())
        return self._run_blocks(
            layers,
            embedded,
            timestep_emb,
            rope,
            attn_meta,
            token_sample_ids=token_sample_ids,
            rolling=self._rolling_weights,
        )

    def _run_sp_stage(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,  # [S, D] or [1, S, H]
        timestep_emb: torch.Tensor | None,
        attn_meta: AttentionMeta,
        *,
        embedder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        needs_sample_ids: bool = True,
    ) -> torch.Tensor:
        """Scatter once, run embedding and blocks locally, then gather once."""
        sequence_dim = x.dim() - 2
        if x.size(sequence_dim) != attn_meta.valid_length:
            raise ValueError(f"stream length {x.size(sequence_dim)} != real length {attn_meta.valid_length}")

        freqs = attn_meta.freqs
        if attn_meta.sp_size == 1:
            return self._run_stage_locally(
                layers,
                x,
                freqs,
                timestep_emb,
                attn_meta,
                token_sample_ids=None,
                embedder=embedder,
            )

        inputs: dict[str, tuple[torch.Tensor, int]] = {
            "x": (x, sequence_dim),
            "freqs": (freqs, 0),
        }
        if needs_sample_ids:
            if attn_meta.sample_ids is None:
                raise ValueError("SP attention metadata is missing sample ids")
            if sequence_dim == 1:
                inputs["sample_ids"] = (attn_meta.sample_ids.unsqueeze(0), 1)
            else:
                inputs["sample_ids"] = (attn_meta.sample_ids, 0)

        def run(local: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, int]]:
            token_sample_ids = local["sample_ids"].reshape(-1) if needs_sample_ids else None
            output = self._run_stage_locally(
                layers,
                local["x"],
                local["freqs"],
                timestep_emb,
                attn_meta,
                token_sample_ids,
                embedder=embedder,
            )
            return {"x": (output, 1)}

        outputs = self.sequence_parallel_forward(inputs, run)
        return outputs["x"][0]

    # ---- weights -------------------------------------------------------------

    def load_weights(self, state_dicts: list) -> None:
        if self._rolling_weights is not None:
            raise RuntimeError("Load JoyOV2 checkpoint weights before allocating rolling slots")
        rank = self.tp_rank
        world = self.tp_size
        self.x_embedder.load_full(state_dicts, "x_embedder", rank, world)
        self.audio_embedder.load_full(state_dicts, "audio_embedder", rank, world)
        self.context_embedder_proj.load_full(prefixed(state_dicts, "context_embedder."), "proj", rank, world)
        _load_norm_weight(
            self.context_embedder_norm,
            prefixed(state_dicts, "context_embedder."),
            "norm.weight",
        )
        self.time_embedder_linear_1.load_full(prefixed(state_dicts, "time_embedder."), "linear_1", rank, world)
        self.time_embedder_linear_2.load_full(prefixed(state_dicts, "time_embedder."), "linear_2", rank, world)
        self.proj_out_linear.load_full(prefixed(state_dicts, "proj_out."), "linear", rank, world)
        _load_norm_weight(self.proj_out_norm, prefixed(state_dicts, "proj_out."), "norm.weight")
        self.audio_proj_out_linear.load_full(prefixed(state_dicts, "audio_proj_out."), "linear", rank, world)
        _load_norm_weight(
            self.audio_proj_out_norm,
            prefixed(state_dicts, "audio_proj_out."),
            "norm.weight",
        )
        for i, block in enumerate(self.noise_refiner):
            block.load_weights(prefixed(state_dicts, f"noise_refiner.{i}."), rank, world)
        for i, block in enumerate(self.context_text_refiner):
            block.load_weights(prefixed(state_dicts, f"context_text_refiner.{i}."), rank, world)
        for i, block in enumerate(self.audio_refiner):
            block.load_weights(prefixed(state_dicts, f"audio_refiner.{i}."), rank, world)
        for i, block in enumerate(self.transformer_blocks):
            block.load_weights(prefixed(state_dicts, f"transformer_blocks.{i}."), rank, world)
