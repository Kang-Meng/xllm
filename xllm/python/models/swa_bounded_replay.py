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

"""Explicitly lossy V4.1 prefill consumer compaction.

Keep the model's 128-row sliding-window suffix in layers 21..39 after source
layer 20 has written the complete main/index caches. Missing consumer SWA
dependencies make this approximate. Only suffix outputs are valid; generation
consumes the final row. Decode, including ACL graph capture/replay, is unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.layers.sequence_parallel import sp_all_gather, sp_shard
from xllm.python.layers.sequence_parallel_metadata import build_flashcomm1_layout
from xllm.python.model_executor.dsa_cp import DsaCpContext, DsaCpRuntime, build_dsa_cp_context
from xllm.python.model_executor.forward_context import ForwardContext, forward_context, record_layer_event
from xllm.python.model_executor.prefill_cp import PrefillCpRuntime

if TYPE_CHECKING:
    from xllm.python.models.deepseek_v41 import CSA2LayerPlan, DeepseekV41Config, DeepseekV41Model

SWA_BOUNDED_FIRST_CONSUMER = 21
SWA_BOUNDED_QUERY_ROWS = 128


class _MetadataView:
    def __init__(self, original: Any, **overrides: Any) -> None:
        self._original = original
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def validate_swa_bounded_replay(cfg: DeepseekV41Config, plan: CSA2LayerPlan) -> None:
    """Reject unsupported configurations before allocating model weights."""
    if not cfg.enable_swa_bounded_replay:
        return
    if (
        cfg.n_layers != 40
        or cfg.window_size != 128
        or cfg.candidate_source_layer_id != 20
        or not plan.mode(20).is_full
        or any(plan.mode(i).main_kv_source_layer != 20 for i in range(SWA_BOUNDED_FIRST_CONSUMER, cfg.n_layers))
        or any(i >= SWA_BOUNDED_FIRST_CONSUMER for i in cfg.engram_layer_ids)
    ):
        raise ValueError("SWA bounded replay requires the V4.1 Flash 40-layer/source-20/window-128 layout")
    logger.warning(
        "Lossy SWA bounded replay enabled: retain 128 query rows in layers 21..39; "
        "prefix hidden states are approximate; decode uses full computation"
    )


def should_run_swa_bounded_replay(enabled: bool, context: ForwardContext) -> bool:
    """Choose the same collective path on active and dummy DP replicas."""
    if not enabled or context.acl_graph is not None or context.execution_state is not None:
        return False
    metadata = context.metadata
    if max(metadata.dp_execution_token_counts, default=0) <= SWA_BOUNDED_QUERY_ROWS:
        return False
    # Empty DP replicas must enter too: shrinking only the active rank gives
    # inconsistent MoE gather sizes.
    return True


def _redistribute_dsa_cp_queries(shared: Any, source: DsaCpContext, target: DsaCpContext, device: torch.device) -> None:
    """Rebase source-local picks and move the retained rows to compact owners."""
    # Removing execution padding can change TP ownership even when every
    # request already fits in the retained window. Use replicated geometry
    # for this decision so all TP peers enter the same collectives.
    if source.num_tokens == target.num_tokens and source.global_q_lens == target.global_q_lens:
        return
    # Empty query owners may not have published a candidate plane. Every TP
    # peer agrees on plane presence before selecting the same collectives.
    planes = torch.tensor(
        [[shared.topk_idxs is not None, shared.candidate_blocks is not None, shared.candidates is not None]],
        dtype=torch.int32,
        device=device,
    )
    has_topk, has_blocks, has_candidates = distributed.tp_all_gather(planes, 0, source.world_size).any(0).cpu().tolist()
    local_rows = sum(source.local_q_lens)
    if has_topk:
        width = 0 if shared.topk_idxs is None else shared.topk_idxs.size(-1)
        picks = torch.full((local_rows, width), -1, dtype=torch.int32, device=device)
        offset = 0
        for seq, length in enumerate(source.local_q_lens):
            if length and shared.topk_idxs is not None:
                original = shared.topk_idxs[seq, :length]
                picks[offset : offset + length] = torch.where(
                    original >= 0, original - SWA_BOUNDED_QUERY_ROWS - length, -1
                )
            offset += length
        picks = source.redistribute_suffix(picks, target, fill_value=-1)
        compact = picks.new_full((len(target.local_q_lens), max(target.local_q_lens, default=0), picks.size(-1)), -1)
        offset = 0
        for seq, length in enumerate(target.local_q_lens):
            segment = picks[offset : offset + length]
            compact[seq, :length] = torch.where(segment >= 0, segment + SWA_BOUNDED_QUERY_ROWS + length, -1)
            offset += length
        shared.topk_idxs = compact
        shared.topk_layer = SWA_BOUNDED_FIRST_CONSUMER - 1
    if has_blocks:
        blocks = shared.candidate_blocks
        if blocks is None:
            blocks = torch.empty((local_rows, 1, 0), dtype=torch.int32, device=device)
        shared.candidate_blocks = source.redistribute_suffix(blocks, target, fill_value=-1)
        shared.candidate_blocks_layer = SWA_BOUNDED_FIRST_CONSUMER - 1
    if has_candidates:
        candidates = shared.candidates
        width = max((p.size(-1) for p in candidates if p is not None), default=0) if candidates else 0
        packed = torch.zeros((local_rows, width), dtype=torch.bool, device=device)
        offset = 0
        for seq, length in enumerate(source.local_q_lens):
            if candidates is not None and candidates[seq] is not None:
                packed[offset : offset + length, : candidates[seq].size(-1)] = candidates[seq]
            offset += length
        packed = source.redistribute_suffix(packed, target)
        shared.candidates = list(packed.split(target.local_q_lens))
        shared.candidates_layer = SWA_BOUNDED_FIRST_CONSUMER - 1


def run_swa_bounded_consumers(
    model: DeepseekV41Model,
    context: ForwardContext,
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    aux_hidden_buffer: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute consumer layers on a suffix, preserving full source caches."""
    metadata = context.metadata
    dsa = metadata.dsa_metadata
    q_lens = dsa.seq_lens_q.tolist()  # Host metadata: no device synchronization.
    original_rows = hidden.shape[0]
    retained_lens = [min(int(n), SWA_BOUNDED_QUERY_ROWS) for n in q_lens]
    drops = [int(n) - keep for n, keep in zip(q_lens, retained_lens)]
    indices = []
    offset = 0
    for length, drop in zip(q_lens, drops):
        indices.extend(range(offset + drop, offset + int(length)))
        offset += int(length)
    # Preserve the framework's dummy row on an empty DP replica.
    if not indices:
        indices = [0]
    rows = torch.tensor(indices, dtype=torch.int64, device=hidden.device)
    hidden = hidden.index_select(0, rows)
    pre_mix = pre_mix.index_select(0, rows)
    positions = positions.index_select(0, rows)
    input_ids = input_ids.index_select(0, rows)
    # Preserve slot-map identity across layers so they reuse the SWA ring write plan.
    row_aligned_slot_maps = {
        id(slots): slots
        for layer_slots in dsa.slot_mappings
        for slots in layer_slots
        if slots is not None and slots.size(0) == original_rows
    }
    compact_slot_maps = {slot_id: slots.index_select(0, rows) for slot_id, slots in row_aligned_slot_maps.items()}
    compact_dsa = replace(
        dsa,
        seq_lens_q=torch.clamp(dsa.seq_lens_q, max=SWA_BOUNDED_QUERY_ROWS),
        max_query_len=min(dsa.max_query_len, SWA_BOUNDED_QUERY_ROWS),
        input_positions=positions,
        # SWA maps have one slot per input row. Compressed source planes
        # can have fewer rows (e.g. ratio 2); consumers never rewrite them.
        slot_mappings=[[compact_slot_maps.get(id(slots), slots) for slots in layer] for layer in dsa.slot_mappings],
    )
    backend = context.attention_backend
    pcp_shared_key = (type(backend._shared_runtime()), "pcp")
    shared = context.layer_shared_cache.get(pcp_shared_key, backend._shared_runtime())
    pcp_runtime = context.layer_shared_cache.get(PrefillCpRuntime)
    if pcp_runtime is not None:
        plan = pcp_runtime.plan
        candidates = shared.candidates
        local_widths = torch.tensor(
            [
                [
                    -1 if shared.topk_idxs is None else shared.topk_idxs.size(-1),
                    -1 if shared.candidate_blocks is None else shared.candidate_blocks.size(-1),
                    -1 if candidates is None else max((p.size(-1) for p in candidates if p is not None), default=0),
                ]
            ],
            dtype=torch.int64,
            device=hidden.device,
        )
        topk_width, blocks_width, candidates_width = (
            distributed.all_gather(local_widths, 0, plan.context.cp_size, "cp").amax(0).cpu().tolist()
        )

        # PCP index planes use virtual-request rows and local query offsets.
        # Replay consumers run replicated global suffixes; restore the planes
        # before applying the ordinary suffix compaction below.
        def restore_plane(values: torch.Tensor, *, rebase: bool = False) -> torch.Tensor:
            pieces = []
            for seq, length in enumerate(plan.local_q_lens):
                part = values[seq, :length]
                if rebase:
                    delta = plan.source_q_lens[plan.source_indices_host[seq]] - length
                    part = torch.where(part >= 0, part + delta, part)
                pieces.append(part)
            packed = torch.cat(pieces, dim=0) if pieces else values.new_empty((0, *values.shape[2:]))
            return plan.restore(packed)

        if topk_width >= 0:
            values = shared.topk_idxs
            if values is None:
                values = torch.full(
                    (len(plan.local_q_lens), max(plan.local_q_lens, default=0), topk_width),
                    -1,
                    dtype=torch.int32,
                    device=hidden.device,
                )
            else:
                values = torch.nn.functional.pad(values, (0, topk_width - values.size(-1)), value=-1)
            restored = restore_plane(values, rebase=True)
            topk = restored.new_full((len(q_lens), max(q_lens, default=0), restored.size(-1)), -1)
            offset = 0
            for seq, length in enumerate(q_lens):
                topk[seq, :length] = restored[offset : offset + length]
                offset += length
            shared.topk_idxs = topk
        if blocks_width >= 0:
            blocks = shared.candidate_blocks
            if blocks is None:
                blocks = torch.full(
                    (sum(plan.local_q_lens), 1, blocks_width), -1, dtype=torch.int32, device=hidden.device
                )
            else:
                blocks = torch.nn.functional.pad(blocks, (0, blocks_width - blocks.size(-1)), value=-1)
            shared.candidate_blocks = plan.restore(blocks)
        if candidates_width >= 0:
            packed = hidden.new_zeros((sum(plan.local_q_lens), candidates_width), dtype=torch.bool)
            offset = 0
            for seq, length in enumerate(plan.local_q_lens):
                picks = None if candidates is None else candidates[seq]
                if picks is not None:
                    packed[offset : offset + length, : picks.size(-1)] = picks
                offset += length
            shared.candidates = list(plan.restore(packed).split(q_lens))
        source_shared = backend._shared_runtime()
        for name in (
            "topk_idxs",
            "topk_layer",
            "candidate_blocks",
            "candidate_blocks_layer",
            "candidates",
            "candidates_layer",
        ):
            setattr(source_shared, name, getattr(shared, name))
        shared = source_shared
    # The source forward still owns its old query partition at this boundary.
    # Consumer layers build a new partition from compact_dsa after cache reset.
    cp_runtime = context.layer_shared_cache.get(DsaCpRuntime)
    if cp_runtime is not None:
        target_plan = build_dsa_cp_context(hidden.size(0), retained_lens, model.cfg.tp_size, model.cfg.tp_rank)
        _redistribute_dsa_cp_queries(shared, cp_runtime.plan, target_plan, hidden.device)
    elif shared.topk_idxs is not None:
        original = shared.topk_idxs
        compact = original.new_full((len(q_lens), max(retained_lens, default=0), original.size(-1)), -1)
        for seq, (drop, keep) in enumerate(zip(drops, retained_lens)):
            picks = original[seq, drop : drop + keep]
            compact[seq, :keep] = torch.where(picks >= 0, picks - drop, picks)
        shared.topk_idxs = compact
    if cp_runtime is None and shared.candidate_blocks is not None:
        shared.candidate_blocks = shared.candidate_blocks.index_select(0, rows)
    if cp_runtime is None and shared.candidates is not None:
        shared.candidates = [
            None if picks is None else picks[drop:].contiguous() for picks, drop in zip(shared.candidates, drops)
        ]
    counts = (hidden.size(0),)
    if len(metadata.dp_execution_token_counts) > 1:
        # Each replica can own several requests. Exchange the resulting row
        # counts instead of assuming every replica retains exactly 128 rows.
        # The .cpu() below synchronizes the collective so subsequent MoE
        # gathers can use the actual per-replica counts on the host.
        local_count = torch.tensor([hidden.size(0)], dtype=torch.int64, device=hidden.device)
        counts = tuple(
            int(n)
            for n in distributed.dp_all_gather(
                local_count, [1] * len(metadata.dp_execution_token_counts), model.cfg.dp_rank
            )
            .cpu()
            .tolist()
        )
    view = _MetadataView(
        metadata,
        dsa_metadata=compact_dsa,
        swa_bounded_replay_active=True,
        swa_bounded_replay_dropped_rows=tuple(drops),
        dp_execution_token_counts=counts,
        raw_dp_execution_token_counts=tuple(
            count if int(raw) else 0 for count, raw in zip(counts, metadata.raw_dp_execution_token_counts)
        ),
    )
    compact_context = replace(context, metadata=view, layer_shared_cache={})
    captured = None
    sp_metadata = build_flashcomm1_layout(model.cfg, compact_context, hidden.size(0))
    if sp_metadata is not None:
        hidden = sp_shard(hidden, sp_metadata)
        pre_mix = sp_shard(pre_mix, sp_metadata)
    with forward_context(compact_context):
        for layer_id in range(SWA_BOUNDED_FIRST_CONSUMER, len(model.layers)):
            # Same capture point as the eager loop: a V4.1 target layer id names
            # the residual stream entering that layer, so capture before it runs.
            if aux_hidden_buffer is not None and model.aux_hidden_capture.should_capture(layer_id):
                if captured is None:
                    captured = hidden.new_zeros((original_rows, hidden.size(-1)))
                values = hidden.mean(dim=1)
                if sp_metadata is not None:
                    values = sp_all_gather(values, sp_metadata)
                captured.index_copy_(0, rows, values)
                model.aux_hidden_capture.capture_layer(layer_id, captured, None, aux_hidden_buffer)
            hidden, pre_mix = model.layers[layer_id](
                hidden,
                positions,
                model._layer_rope_cache(model.csa2_plan.mode(layer_id)),
                input_ids,
                pre_mix,
                None,
                None,
                sp_metadata=sp_metadata,
            )
            record_layer_event(layer_id)
        result = model.norm(model.layers[-1].hc.hc_pre(hidden, pre_mix))
        if sp_metadata is not None:
            result = sp_all_gather(result, sp_metadata)
    # Preserve the executor's output indexing. Prefix logits are unsupported
    # for this opt-in mode; the final generation row remains in its old slot.
    full_result = result.new_zeros((original_rows, result.size(-1)))
    full_result.index_copy_(0, rows, result)
    return model.aux_hidden_capture.finalize(full_result, aux_hidden_buffer)
