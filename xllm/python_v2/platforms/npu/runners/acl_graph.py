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

from collections.abc import Callable, Hashable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Protocol, TypeVar, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import (
    ExecutionMetadataBuilder,
    can_execute_graph,
    validate_metadata,
)
from xllm.python_v2.model_executor.forward_context import (
    AclGraphCaptureContext,
    AclGraphTask,
    ForwardContext,
    get_graph_capture_context,
    set_forward_context,
)
from xllm.python_v2.model_executor.graph_warmup import GraphWarmupInputProvider, GraphWarmupPlan
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import (
    DraftCandidates,
    DraftDecoderOutput,
    ModelOutput,
    StageOutput,
)
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed


class CapturedGraph(Protocol):
    def replay(self) -> None: ...


Capture = Callable[[Callable[[], StageOutput]], tuple[CapturedGraph, StageOutput]]

_CAPTURE_LOCKS: dict[int, AbstractContextManager[object]] = {}
_CAPTURE_LOCKS_GUARD = Lock()

T = TypeVar("T")


@dataclass
class _GraphEntry:
    inputs: ModelInput
    contexts: dict[type[object], object]
    graph: CapturedGraph
    output: StageOutput
    tasks: tuple[AclGraphTask, ...]
    resources: dict[object, object]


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
    """Hide graph bucket rows before output leaves the ACL backend."""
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


def graph_entry_resource(key: Hashable, factory: Callable[[], T]) -> T:
    """Return a persistent resource owned by the active graph entry.

    The cache is intentionally generic: it may hold operator workspaces,
    output/LSE buffers, or other tensors whose address must remain stable
    across capture and replay. Transient per-step tensors do not belong here.
    """
    capture = get_graph_capture_context()
    if capture is None:
        return factory()
    assert capture.resources is not None
    if key not in capture.resources:
        capture.resources[key] = factory()
    return cast(T, capture.resources[key])


def register_graph_task(
    operation: Callable[..., None],
    kwargs: dict[str, Any],
    update: Callable[[], None],
) -> None:
    capture = get_graph_capture_context()
    if capture is None or not capture.capturing:
        operation(**kwargs)
        return

    assert capture.tasks is not None
    stream = capture.stream or torch.npu.current_stream()
    event = torch.npu.ExternalEvent()
    event.wait(stream)
    event.reset(stream)
    torch.npu.graph_task_group_begin(stream)
    try:
        operation(**kwargs)
    except Exception:
        torch.npu.graph_task_group_end(stream)
        raise
    handle = torch.npu.graph_task_group_end(stream)
    capture.tasks.append(AclGraphTask(event=event, handle=handle, update=update))


class AclGraphRunner:
    """Graph-only lifecycle. Failed capture/replay is never retried as eager."""

    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
        capture: Capture | None = None,
    ) -> None:
        self.model = model
        self.builders = tuple(builders)
        self.config = config
        self._dp_size = int(config.model_config.get("dp_size", 1))
        self._dp_rank = int(config.model_config.get("dp_rank", 0))
        self._capture = capture or self._capture_npu
        self._warmup_input_provider = model if isinstance(model, GraphWarmupInputProvider) else None
        self._entries: dict[tuple[object, ...], _GraphEntry] = {}
        self.last_graph_rows: int | None = None
        self._exact_batch = any(getattr(builder, "requires_exact_batch", False) for builder in self.builders)
        self._warmup_plan = (
            GraphWarmupPlan.from_token_rows(
                config.graph_capture_sizes,
                query_width=config.query_width,
                max_requests=config.max_seqs_per_batch,
            )
            if config.graph_capture_sizes
            else None
        )
        self._active_capture_context: AclGraphCaptureContext | None = None
        self._update_stream: torch.npu.Stream | None = None
        self._replay_done_event: torch.npu.Event | None = None

    @property
    def captured_token_capacities(self) -> tuple[int, ...]:
        return tuple(sorted({int(key[0]) for key in self._entries}))

    def _token_bucket(self, num_tokens: int, width: int) -> int | None:
        if self._exact_batch:
            return num_tokens
        max_tokens = self.config.max_seqs_per_batch * width
        sizes = self.config.graph_capture_sizes
        if sizes:
            return next(
                (size for size in sizes if size >= num_tokens and size <= max_tokens and size % width == 0),
                None,
            )
        requests = min(1 << (num_tokens // width - 1).bit_length(), self.config.max_seqs_per_batch)
        return requests * width

    def _execution_token_rows(self, inputs: ModelInput) -> int:
        dp_context = inputs.dp_context
        if self._dp_size <= 1:
            return inputs.input_batch.num_tokens
        if dp_context is None:
            raise ValueError("DP execution metadata is required for multi-DP graph execution")
        counts = dp_context.token_counts
        if len(counts) != self._dp_size:
            raise ValueError("DP execution token counts must match the configured DP size")
        if any(count <= 0 for count in counts):
            raise ValueError("All DP execution token counts must be positive")
        local_rows = inputs.input_batch.num_tokens
        if counts[self._dp_rank] != local_rows and not (inputs.input_batch.is_dummy and local_rows == 0):
            raise ValueError("Local DP execution count disagrees with InputBatch")
        return max(counts)

    def _agree(self, value: bool) -> bool:
        if self._dp_size <= 1:
            return value
        return distributed.dp_all_true(value, device=self.config.device, world_size=self._dp_size)

    def can_execute(self, inputs: ModelInput) -> bool:
        batch = inputs.input_batch
        width = self.config.query_width
        real_layout_valid = batch.num_reqs == 0 or (
            batch.num_tokens == batch.num_reqs * width
            and bool(batch.num_scheduled_tokens)
            and all(count == width for count in batch.num_scheduled_tokens)
        )
        dp_is_decode = () if inputs.dp_context is None else inputs.dp_context.is_decode
        try:
            execution_rows = self._execution_token_rows(inputs)
        except ValueError:
            execution_rows = 0
        nonempty_locally = batch.num_tokens > 0 or (batch.is_dummy and self._dp_size > 1)
        eligible = (
            nonempty_locally
            and real_layout_valid
            and batch.num_tokens <= inputs.input_ids.numel()
            and batch.num_tokens == inputs.positions.numel()
            and (not dp_is_decode or all(dp_is_decode))
            and inputs.layer_load_context is None
            and inputs.layer_synchronizer is None
            and self._token_bucket(execution_rows, width) is not None
            and can_execute_graph(self.model, inputs)
        )
        return self._agree(eligible)

    def _entry_spec(self, inputs: ModelInput) -> tuple[tuple[object, ...], int]:
        width = self.config.query_width
        rows = self._token_bucket(self._execution_token_rows(inputs), width)
        if rows is None:
            raise RuntimeError("Graph input does not fit any configured token bucket")
        tensors = (inputs.input_ids, inputs.positions, inputs.input_embedding)
        key = (rows, width, *(None if t is None else (tuple(t.shape[1:]), t.dtype, t.device) for t in tensors))
        return key, rows

    def _capture_entry(self, inputs: ModelInput, key: tuple[object, ...], rows: int) -> _GraphEntry:
        batch = inputs.input_batch
        tensors = (inputs.input_ids, inputs.positions, inputs.input_embedding)
        static = tuple(None if value is None else value.new_zeros((rows, *value.shape[1:])) for value in tensors)
        static_batch = replace(
            batch,
            input_ids=static[0],
            positions=static[1],
            num_tokens_after_padding=rows,
            is_padding=torch.ones(rows, dtype=torch.bool, device=inputs.input_ids.device),
        )
        graph_inputs = replace(
            inputs, input_ids=static[0], positions=static[1], input_embedding=static[2], input_batch=static_batch
        )
        contexts = {}
        for builder in self.builders:
            value = builder.allocate_persistent(static_batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        self._update(graph_inputs, contexts, inputs)
        capture_context = AclGraphCaptureContext()
        context = ForwardContext(contexts, graph_capture_context=capture_context)

        def forward() -> StageOutput:
            with set_forward_context(context):
                return cast(
                    StageOutput,
                    self.model(graph_inputs.input_ids, graph_inputs.positions, graph_inputs.input_embedding),
                )

        # Guards serialize native capture only; CPU test captures are explicit dependencies.
        guard = self._capture_guard() if self.config.device.type == "npu" else nullcontext()
        self._active_capture_context = capture_context
        try:
            with guard:
                graph, output = self._capture(forward)
        finally:
            self._active_capture_context = None
        entry = _GraphEntry(
            graph_inputs,
            contexts,
            graph,
            output,
            tuple(capture_context.tasks or ()),
            capture_context.resources or {},
        )
        self._entries[key] = entry
        return entry

    def _warmup_input(self, inputs: ModelInput) -> ModelInput | None:
        provider = self._warmup_input_provider
        if provider is None:
            return inputs
        return provider.graph_warmup_input(inputs, self._warmup_plan)

    def can_warmup(self, inputs: ModelInput) -> bool:
        warmup_input = self._warmup_input(inputs)
        return warmup_input is not None and self.can_execute(warmup_input)

    def warmup(self, inputs: ModelInput) -> StageOutput:
        warmup_input = self._warmup_input(inputs)
        if warmup_input is None:
            raise RuntimeError("Graph warmup input is not available")
        key, rows = self._entry_spec(warmup_input)
        entry = self._entries.get(key)
        if entry is None:
            entry = self._capture_entry(warmup_input, key, rows)
        self.last_graph_rows = rows
        return _trim_graph_output(entry.output, warmup_input, self.config.query_width)

    def can_replay(self, inputs: ModelInput) -> bool:
        key, _ = self._entry_spec(inputs)
        return self._agree(key in self._entries)

    def reset_graphs(self) -> None:
        # The update stream can still be consuming the task handles and
        # persistent buffers owned by these entries.  Do not tear them down
        # until all device work has quiesced.
        torch.npu.synchronize()
        for entry in self._entries.values():
            reset = getattr(entry.graph, "reset", None)
            if callable(reset):
                reset()
        self._entries.clear()
        self._active_capture_context = None
        self._update_stream = None
        self._replay_done_event = None
        self.last_graph_rows = None

    def execute(self, inputs: ModelInput) -> StageOutput:
        key, rows = self._entry_spec(inputs)
        entry = self._entries.get(key)
        if entry is None:
            raise RuntimeError("Graph entry is not warmed up for the current input shape")
        self._update(entry.inputs, entry.contexts, inputs)
        self._replay(entry)
        self.last_graph_rows = rows
        return _trim_graph_output(entry.output, inputs, self.config.query_width)

    def _update(self, static: ModelInput, contexts: dict[type[object], object], inputs: ModelInput) -> None:
        tensor_pairs = (
            ("input_ids", static.input_ids, inputs.input_ids),
            ("positions", static.positions, inputs.positions),
            ("input_embedding", static.input_embedding, inputs.input_embedding),
        )
        for name, destination, source in tensor_pairs:
            if (destination is None) != (source is None):
                raise ValueError(f"Graph input availability changed for {name}")
            if destination is None or source is None:
                continue
            if source.shape[0] > destination.shape[0]:
                raise ValueError(f"Graph input {name} exceeds captured row capacity")
            destination[: source.shape[0]].copy_(source)
            destination[source.shape[0] :].zero_()
        assert static.input_batch.is_padding is not None
        static.input_batch.is_padding.fill_(True)
        static.input_batch.is_padding[: inputs.input_batch.num_tokens].fill_(False)
        batch = replace(
            inputs.input_batch,
            input_ids=static.input_ids,
            positions=static.positions,
            num_tokens_after_padding=static.input_ids.numel(),
            is_padding=static.input_batch.is_padding,
        )
        for builder in self.builders:
            builder.update_persistent(contexts[builder.metadata_type], batch, inputs.metadata)

    def _replay(self, entry: _GraphEntry) -> None:
        entry.graph.replay()
        if not entry.tasks:
            return
        if self._update_stream is None:
            self._update_stream = torch.npu.Stream(device=self.config.device, priority=-1)
            self._replay_done_event = torch.npu.Event()
        assert self._replay_done_event is not None
        with torch.npu.stream(self._update_stream):
            self._update_stream.wait_event(self._replay_done_event)
            for task in entry.tasks:
                torch.npu.graph_task_update_begin(self._update_stream, task.handle)
                task.update()
                torch.npu.graph_task_update_end(self._update_stream)
                task.event.record(self._update_stream)
        self._replay_done_event.record(torch.npu.current_stream())

    def _capture_guard(self) -> AbstractContextManager[object]:
        device_index = self.config.device.index
        if device_index is None:
            device_index = torch.npu.current_device()
        with _CAPTURE_LOCKS_GUARD:
            return _CAPTURE_LOCKS.setdefault(device_index, Lock())

    def _capture_npu(self, forward: Callable[[], StageOutput]) -> tuple[CapturedGraph, StageOutput]:
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        capture = self._active_capture_context
        if capture is not None:
            capture.stream = stream
        with torch.npu.stream(stream):
            for _ in range(3):
                forward()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        if capture is not None:
            capture.capturing = True
        try:
            with torch.npu.graph(graph, stream=stream):
                output = forward()
        finally:
            if capture is not None:
                capture.capturing = False
        torch.npu.current_stream().wait_stream(stream)
        return graph, output
