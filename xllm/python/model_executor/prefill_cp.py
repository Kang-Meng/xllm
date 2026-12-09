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

"""V4.1 virtual-query view of the framework's native PCP partition.

Keep the global cache metadata unchanged. The existing CpContext owns token
partitioning and restore indices; this adapter names each real head/tail chunk
as a virtual request for CSA2 and QLI. It does not own a second partitioner.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from xllm.python.model_executor.cp_utils import CpContext, cp_merge_rows, cp_real_query_rows
from xllm.python.model_executor.forward_context import get_forward_context, get_forward_context_or_none

if TYPE_CHECKING:
    from xllm.python.attention.dsa_metadata import DsaMetadata


@dataclass(frozen=True)
class PrefillCpPlan:
    context: CpContext
    source_q_lens: tuple[int, ...]
    local_q_lens: tuple[int, ...]
    global_q_lens: tuple[int, ...]
    source_requests: torch.Tensor
    query_indices: torch.Tensor
    global_query_offsets: tuple[int, ...]
    source_indices_host: tuple[int, ...]

    def shard(self, global_rows: torch.Tensor) -> torch.Tensor:
        return global_rows.index_select(0, self.query_indices)

    def expand_requests(self, values: torch.Tensor) -> torch.Tensor:
        indices = self.source_requests
        if values.device != indices.device:
            # DSA lengths can remain on CPU while block tables live on NPU.
            # Recreate the host-known IDs instead of synchronizing device IDs.
            indices = torch.tensor(self.source_indices_host, dtype=torch.int64, device=values.device)
        return values.index_select(0, indices)

    def query_metadata(self, global_metadata: DsaMetadata) -> DsaMetadata:
        """Create a read-only virtual-request view; cache writes keep the source.

        Duplicate block-table rows reference the same persistent cache pages.
        Slot mappings deliberately stay global and must only be consumed by
        cache producers with the original global token stream.
        """
        lengths = self.expand_requests(global_metadata.seq_lens.reshape(-1))
        queries = lengths.new_tensor(self.global_q_lens)
        return replace(
            global_metadata,
            seq_lens=lengths,
            seq_lens_q=queries,
            actual_seq_lengths_kv=lengths.cumsum(0).to(torch.int32),
            actual_seq_lengths_query=queries.cumsum(0).to(torch.int32),
            kv_cu_seq_lens=torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(torch.int32),
            block_tables=[
                [self.expand_requests(table) if table.ndim == 2 else table for table in layer_tables]
                for layer_tables in global_metadata.block_tables
            ],
        )

    def restore(self, real_local_rows: torch.Tensor) -> torch.Tensor:
        """Every CP rank gathers, including ranks owning zero real queries."""
        # Real rows already follow shard order when every local slot is valid.
        if real_local_rows.shape[0] == self.context.total_local:
            return cp_merge_rows(real_local_rows.contiguous(), self.context)
        padded = real_local_rows.new_zeros((self.context.total_local, *real_local_rows.shape[1:]))
        padded.index_copy_(0, self.context.query_index, real_local_rows)
        return cp_merge_rows(padded, self.context)


@dataclass(frozen=True)
class PrefillCpRuntime:
    plan: PrefillCpPlan
    local_context_lengths: torch.Tensor


def get_current_prefill_cp_runtime() -> PrefillCpRuntime | None:
    context = get_forward_context_or_none()
    return None if context is None else context.layer_shared_cache.get(PrefillCpRuntime)


def prepare_prefill_cp_runtime() -> PrefillCpRuntime | None:
    """Install the runner's native prefill plan once for this model forward.

    Host query lengths describe the original requests; the native plan already
    includes cached-prefix lengths in each virtual segment's causal endpoint.
    Decode has no CpContext and must not inherit a previous forward's plan.
    """
    context = get_forward_context()
    if context.cp_context is None:
        return None
    metadata = context.metadata
    if not (metadata.is_prefill or metadata.is_chunked_prefill) or metadata.is_mixed or metadata.is_spec_verify:
        raise ValueError("V4.1 PCP requires an eager, non-mixed prefill batch")
    if context.acl_graph is not None or context.execution_state is not None:
        raise ValueError("V4.1 PCP does not support ACL graph execution")
    lengths = metadata.q_seq_lens_host
    if lengths is None or lengths.device.type != "cpu":
        raise ValueError("V4.1 PCP requires CPU query lengths from the scheduler")
    runtime = get_current_prefill_cp_runtime()
    if runtime is None:
        plan = build_prefill_cp_plan(context.cp_context, tuple(int(n) for n in lengths.tolist()))
        runtime = PrefillCpRuntime(plan, context.cp_context.segment_kv_seq_lens_tensor)
        context.layer_shared_cache[PrefillCpRuntime] = runtime
    return runtime


def build_prefill_cp_plan(context: CpContext, q_lens: tuple[int, ...]) -> PrefillCpPlan:
    """Bind native local segments to original request rows without D2H copies.

    CpContext currently exposes source request IDs on device. The host IDs
    below follow the same real-segment order and are checked against the host
    query counts before entering any collective.
    """
    if any(length < 0 for length in q_lens):
        raise ValueError("PCP query lengths must be nonnegative")
    sources: list[int] = []
    offsets: list[int] = []
    global_lengths: list[int] = []
    local_lengths: list[int] = []
    offset = 0
    for request, length in enumerate(q_lens):
        width = (length + 2 * context.cp_size - 1) // (2 * context.cp_size)
        for chunk in (context.cp_rank, 2 * context.cp_size - 1 - context.cp_rank):
            count = max(0, min(width, length - chunk * width))
            if count:
                sources.append(request)
                offsets.append(offset)
                global_lengths.append(length)
                local_lengths.append(count)
        offset += length
    ends: list[int] = []
    running = 0
    for count in local_lengths:
        running += count
        ends.append(running)
    if ends != context.q_cu_seqlens:
        raise ValueError("PCP virtual-query rows disagree with the native partition")
    return PrefillCpPlan(
        context=context,
        source_q_lens=q_lens,
        local_q_lens=tuple(local_lengths),
        global_q_lens=tuple(global_lengths),
        source_requests=context.segment_seq_indices,
        query_indices=cp_real_query_rows(context),
        global_query_offsets=tuple(offsets),
        source_indices_host=tuple(sources),
    )
