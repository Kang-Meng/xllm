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

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Iterator, Protocol, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import (
    ExecutionMetadataBuilder,
    can_execute_graph,
    validate_metadata,
)
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import DraftCandidates, DraftDecoderOutput, ModelOutput, StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadata
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import prepare_tp_norm_inputs


class CapturedGraph(Protocol):
    def replay(self) -> None: ...
    def reset(self) -> None: ...


Capture = Callable[[Callable[[], StageOutput]], tuple[CapturedGraph, StageOutput]]


@dataclass
class _GraphEntry:
    inputs: ModelInput
    contexts: dict[type[object], object]
    graph: CapturedGraph
    output: StageOutput


def _trim_tensor(value: torch.Tensor | None, rows: int) -> torch.Tensor | None:
    return None if value is None else value[:rows]


def _trim_candidates(
    candidates: DraftCandidates | None,
    requests: int,
) -> DraftCandidates | None:
    if candidates is None:
        return None
    return DraftCandidates(
        token_ids=candidates.token_ids[:requests],
        edge_logits=candidates.edge_logits[:requests],
    )


def _trim_graph_output(
    output: StageOutput,
    inputs: ModelInput,
    query_width: int,
) -> StageOutput:
    """Hide graph bucket rows before output leaves the MUSA backend."""
    batch = inputs.input_batch
    token_count = batch.num_tokens
    request_count = 0 if batch.is_dummy else batch.num_reqs
    proposal_rows = request_count * max(query_width - 1, 0)
    if isinstance(output, DraftDecoderOutput):
        return replace(
            output,
            hidden_states=output.hidden_states[:token_count],
            candidates=_trim_candidates(output.candidates, request_count),
            proposal_logits=_trim_tensor(output.proposal_logits, proposal_rows),
            token_logits=_trim_tensor(output.token_logits, token_count),
        )
    if isinstance(output, ModelOutput):
        proposal = output.draft_proposal
        if proposal is not None:
            proposal = replace(
                proposal,
                token_ids=proposal.token_ids[:request_count],
                draft_probs=_trim_tensor(proposal.draft_probs, request_count),
            )
        return replace(
            output,
            draft_proposal=proposal,
            draft_confidence_probs=_trim_tensor(output.draft_confidence_probs, request_count),
            hidden_states=_trim_tensor(output.hidden_states, token_count),
        )
    if isinstance(output, tuple):
        return tuple(value[:token_count] for value in output)
    return output[:token_count]


class MusaGraphRunner:
    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
        capture: Capture | None = None,
    ) -> None:
        self.model, self.builders, self.config = model, tuple(builders), config
        self._capture = capture or self._capture_musa
        self._entries: dict[tuple[object, ...], _GraphEntry] = {}
        self._lock = Lock()
        self._stream: object | None = None
        self._pool: object | None = None
        self._capture_snapshots: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = ()
        self._dp_size = int(config.model_config.get("dp_size", 1))
        self._dp_rank = int(config.model_config.get("dp_rank", 0))
        if self._dp_size <= 0 or not 0 <= self._dp_rank < self._dp_size:
            raise ValueError("Invalid MUSA graph DP topology")
        self.last_graph_rows: int | None = None

    @property
    def captured_token_capacities(self) -> tuple[int, ...]:
        return tuple(sorted({int(key[0]) for key in self._entries}))

    def _agree(self, value: bool) -> bool:
        return (
            value
            if self._dp_size == 1
            else distributed.dp_all_true(value, device=self.config.device, world_size=self._dp_size)
        )

    def _dp_rows(self, inputs: ModelInput) -> int | None:
        rows = inputs.input_batch.num_tokens
        if self._dp_size == 1:
            return rows
        context = inputs.dp_context
        if context is None or len(context.token_counts) != self._dp_size or len(context.is_decode) != self._dp_size:
            return None
        if context.token_counts[self._dp_rank] != rows and not inputs.input_batch.is_dummy:
            return None
        if any(count < 0 for count in context.token_counts):
            return None
        return max(context.token_counts)

    def _execution_rows(self, inputs: ModelInput) -> int:
        rows = self._dp_rows(inputs)
        if rows is None:
            raise ValueError("MUSA graph requires complete DP metadata consistent with the local batch")
        return rows

    def _bucket(self, rows: int) -> int | None:
        sizes = self.config.graph_capture_sizes
        width = self.config.query_width
        capacity = self.config.max_seqs_per_batch * width
        if sizes:
            return next((size for size in sizes if rows <= size <= capacity and size % width == 0), None)
        if rows <= 0 or rows > capacity:
            return None
        requests = (rows + width - 1) // width
        return min(1 << (requests - 1).bit_length(), self.config.max_seqs_per_batch) * width

    def _eligible(self, inputs: ModelInput) -> bool:
        batch = inputs.input_batch
        width = self.config.query_width
        verify = bool(getattr(inputs.metadata, "is_spec_verify", False))
        proposal = bool(getattr(inputs.metadata, "use_dflash_proposal_attention", False))
        eligible = (
            verify == (width > 1 and not bool(self.config.model_config.get("is_draft_engine", False)))
            and inputs.positions.shape[-1] == batch.num_tokens
            and batch.num_tokens > 0
            and (batch.is_dummy or batch.num_tokens == batch.num_reqs * width)
            and batch.num_scheduled_tokens == (width,) * batch.num_reqs
            and (
                verify
                or proposal
                or (
                    not any(batch.is_prefilling)
                    and not getattr(inputs.metadata, "is_prefill", False)
                    and not getattr(inputs.metadata, "is_chunked_prefill", False)
                )
            )
            and inputs.layer_synchronizer is None
            and can_execute_graph(self.model, inputs)
        )
        rows = self._dp_rows(inputs)
        if inputs.dp_context is not None:
            eligible = eligible and all(inputs.dp_context.is_decode)
        capacity = self._bucket(rows) if rows is not None else None
        return eligible and capacity is not None and batch.num_tokens <= capacity

    def can_warmup(self, inputs: ModelInput) -> bool:
        return self._agree(self._eligible(inputs))

    def can_execute(self, inputs: ModelInput) -> bool:
        """Agree once on both batch eligibility and an existing replay entry."""
        ready = self._eligible(inputs)
        if ready:
            key, _ = self._entry_spec(inputs)
            ready = key in self._entries
        return self._agree(ready)

    def _entry_spec(self, inputs: ModelInput) -> tuple[tuple[object, ...], int]:
        rows = self._bucket(self._execution_rows(inputs))
        if rows is None:
            raise ValueError("MUSA graph input exceeds configured capture capacity")
        tensors = ((inputs.input_ids, 0), (inputs.positions, -1), (inputs.input_embedding, 0))
        key = (
            rows,
            *(
                None
                if value is None
                else (tuple(value.shape[:-1] if axis == -1 else value.shape[1:]), value.dtype, value.device)
                for value, axis in tensors
            ),
        )
        return key, rows

    @contextmanager
    def _lane(self) -> Iterator[None]:
        # Relaxing this capture/replay lock requires a native device read guard around replay.
        with self._lock:
            if self.config.device.type != "musa":
                yield
                return
            if self._stream is None:
                self._stream = torch.musa.Stream(device=self.config.device)
                self._pool = torch.musa.graph_pool_handle()
            caller = torch.musa.current_stream(self.config.device)
            with torch.musa.stream(self._stream):
                self._stream.wait_stream(caller)
                try:
                    yield
                finally:
                    caller.wait_stream(self._stream)

    def _update(self, entry: _GraphEntry, inputs: ModelInput) -> None:
        # Entry keys fix tensor presence and non-token dimensions; DP counts
        # alone do not bound a materialized dummy's tensor length.
        for destination, source, axis in (
            (entry.inputs.input_ids, inputs.input_ids, 0),
            (entry.inputs.positions, inputs.positions, -1),
            (entry.inputs.input_embedding, inputs.input_embedding, 0),
        ):
            if source is None:
                continue
            assert destination is not None
            if source.shape[axis] > destination.shape[axis]:
                raise ValueError("MUSA graph input exceeds its captured shape")
            if self.config.device.type == "musa":
                source.record_stream(self._stream)
            count = source.shape[axis]
            destination.narrow(axis, 0, count).copy_(source)
            destination.narrow(axis, count, destination.shape[axis] - count).zero_()
        padding = entry.inputs.input_batch.is_padding
        padding.fill_(True)
        padding[: inputs.input_batch.num_tokens].fill_(False)
        batch = replace(
            inputs.input_batch,
            input_ids=entry.inputs.input_ids,
            positions=entry.inputs.positions,
            num_tokens_after_padding=entry.inputs.input_ids.numel(),
            is_padding=padding,
        )
        for builder in self.builders:
            builder.update_persistent(entry.contexts[builder.metadata_type], batch, inputs.metadata)

    @staticmethod
    def _snapshot_states(contexts: dict[type[object], object]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        metadata = contexts.get(GdnMetadata)
        snapshots = []
        if isinstance(metadata, GdnMetadata):
            rows = metadata.write_state_indices.to(torch.long).clamp_min(0).unique()
            for cache in metadata.state_caches.values():
                checkpoints = (
                    rows[:, None] * cache.checkpoint_stride + torch.arange(cache.checkpoint_stride, device=rows.device)
                ).reshape(-1)
                for tensor, indices in ((cache.conv_state, rows), (cache.ssm_state, checkpoints)):
                    snapshots.append((tensor, indices, tensor.index_select(0, indices)))
        return snapshots

    @staticmethod
    def _restore_states(snapshots: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        for tensor, indices, saved in snapshots:
            tensor.index_copy_(0, indices, saved)

    def _capture_entry(self, inputs: ModelInput, key: tuple[object, ...], rows: int) -> _GraphEntry:
        tokens = inputs.input_ids.new_zeros(rows)
        positions = inputs.positions.new_zeros(*inputs.positions.shape[:-1], rows)
        embedding = (
            None
            if inputs.input_embedding is None
            else inputs.input_embedding.new_zeros(rows, *inputs.input_embedding.shape[1:])
        )
        batch = replace(
            inputs.input_batch,
            input_ids=tokens,
            positions=positions,
            num_tokens_after_padding=rows,
            is_padding=torch.ones(rows, dtype=torch.bool, device=tokens.device),
        )
        static = replace(
            inputs,
            input_ids=tokens,
            positions=positions,
            input_embedding=embedding,
            input_batch=batch,
            layer_load_context=None,
        )
        contexts = {}
        for builder in self.builders:
            value = builder.allocate_persistent(batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        entry = _GraphEntry(static, contexts, cast(CapturedGraph, None), cast(StageOutput, None))
        self._update(entry, inputs)
        snapshots = self._snapshot_states(contexts)
        context = ForwardContext(contexts)

        def forward() -> StageOutput:
            for value in contexts.values():
                reset = getattr(value, "reset_step", None)
                if reset is not None:
                    reset()
            with set_forward_context(context):
                return cast(StageOutput, self.model(tokens, positions, embedding))

        self._capture_snapshots = snapshots
        try:
            entry.graph, entry.output = self._capture(forward)
        finally:
            self._restore_states(snapshots)
            self._capture_snapshots = ()
        self._entries[key] = entry
        return entry

    def _capture_musa(self, forward: Callable[[], StageOutput]) -> tuple[CapturedGraph, StageOutput]:
        import xllm_runtime

        for _ in range(2):
            self._restore_states(self._capture_snapshots)
            forward()
        self._restore_states(self._capture_snapshots)
        with prepare_tp_norm_inputs() as registration:
            forward()
        self._restore_states(self._capture_snapshots)
        self._stream.synchronize()
        graph = torch.musa.MUSAGraph()
        index = self.config.device.index
        if index is None:
            index = torch.musa.current_device()
        with (
            xllm_runtime.DeviceCaptureGuard(index),
            registration.capture(),
            torch.musa.graph(graph, stream=self._stream, pool=self._pool),
        ):
            output = forward()
        graph._tp_norm_resources = registration.bind()
        return graph, output

    def _trim(self, output: StageOutput, inputs: ModelInput) -> StageOutput:
        return _trim_graph_output(output, inputs, self.config.query_width)

    def _wait_for_host_load(self, inputs: ModelInput) -> None:
        if inputs.layer_load_context is not None:
            inputs.layer_load_context.synchronize_all_layers()

    def warmup(self, inputs: ModelInput) -> StageOutput:
        key, rows = self._entry_spec(inputs)
        with self._lane():
            self._wait_for_host_load(inputs)
            entry = self._entries.get(key)
            if entry is None:
                entry = self._capture_entry(inputs, key, rows)
            else:
                self._update(entry, inputs)
            snapshots = self._snapshot_states(entry.contexts)
            entry.graph.replay()
            self._restore_states(snapshots)
            self.last_graph_rows = rows
            return self._trim(entry.output, inputs)

    def execute(self, inputs: ModelInput) -> StageOutput:
        key, rows = self._entry_spec(inputs)
        with self._lane():
            if key not in self._entries:
                raise RuntimeError("MUSA graph must be warmed up before replay")
            self._wait_for_host_load(inputs)
            entry = self._entries[key]
            self._update(entry, inputs)
            entry.graph.replay()
            self.last_graph_rows = rows
            return self._trim(entry.output, inputs)

    def reset_graphs(self) -> None:
        with self._lock:
            if self.config.device.type == "musa":
                torch.musa.synchronize(self.config.device)
            for entry in self._entries.values():
                entry.graph.reset()
            self._entries.clear()
            self._stream = self._pool = None
            self.last_graph_rows = None
