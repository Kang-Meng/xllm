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

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from tests.python_v2.test_dflash_pipeline import _capture, _inputs
from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, SingleModelExecutionPipeline
from xllm.python_v2.model_executor.forward_context import (
    ForwardContext,
    get_execution_context,
    get_forward_context,
    set_forward_context,
)
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.model_executor.runner import Runner, RunnerConfig
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed
from xllm.python_v2.platforms.npu.runners.acl_graph import AclGraphRunner
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory


def test_tp_communicator_initialization_releases_partial_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm

    failure = RuntimeError("peer IPC open failed")
    ipc = Mock()
    ipc.allocate.side_effect = (101, 102)
    ipc.handle.side_effect = (b"signals", b"staging")
    ipc.open.side_effect = (201, failure)
    group = Mock()
    group.rank.return_value = 0
    group.size.return_value = 2
    host_group = Mock()
    destroy_group = Mock()
    barrier = Mock()

    def exchange(values: list[object], value: str | bytes, *, group: object) -> None:
        del group
        values[:] = [value, value if isinstance(value, str) else b"peer-" + value]

    monkeypatch.setattr(all_reduce_norm, "_communicators", {})
    monkeypatch.setattr(all_reduce_norm, "_MusaIpc", lambda: ipc)
    monkeypatch.setattr(all_reduce_norm, "tp_group", lambda device: group)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(device=lambda device: nullcontext()), raising=False)
    monkeypatch.setattr(torch.ops.xllm_ops, "tp_norm_signal_size", lambda: 64, raising=False)
    monkeypatch.setattr(all_reduce_norm.dist, "new_group", lambda **kwargs: host_group)
    monkeypatch.setattr(all_reduce_norm.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(all_reduce_norm.dist, "all_gather_object", exchange)
    monkeypatch.setattr(all_reduce_norm.dist, "destroy_process_group", destroy_group)
    monkeypatch.setattr(all_reduce_norm.dist, "barrier", barrier)

    with pytest.raises(RuntimeError, match="peer IPC open failed") as caught:
        all_reduce_norm.get_tp_all_reduce_norm(SimpleNamespace(type="musa", index=0), 128, 2, 1)

    assert caught.value is failure
    ipc.close.assert_called_once_with(201)
    assert [call.args[0] for call in ipc.free.call_args_list] == [101, 102]
    destroy_group.assert_called_once_with(host_group)
    barrier.assert_not_called()
    assert not all_reduce_norm._communicators


def test_tp_projection_output_reuses_storage_outside_graph_capture() -> None:
    from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
        MusaAllReduceNorm,
        prepare_tp_norm_inputs,
    )
    from xllm.python_v2.platforms.musa.ops.linear import RowParallelLinear

    communicator = MusaAllReduceNorm.__new__(MusaAllReduceNorm)
    communicator.max_rows = 4
    communicator._input_buffer = torch.empty(4, 8, dtype=torch.bfloat16)
    projection = RowParallelLinear(8, 8, 1, dtype=torch.bfloat16, device="cpu", reduce_results=False)
    x = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) / 16
    with torch.no_grad():
        projection.weight.copy_(torch.arange(64, dtype=torch.bfloat16).reshape(8, 8) / 64)
        expected = projection(x)
        output = communicator.projection_output(2)
        actual = projection(x, output=output)
        assert actual.data_ptr() == communicator._input_buffer.data_ptr()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert communicator.projection_output(4).data_ptr() == actual.data_ptr()
        assert communicator.projection_output(5) is None
        with prepare_tp_norm_inputs() as registration:
            assert communicator.projection_output(2).data_ptr() == actual.data_ptr()
        with registration.capture():
            assert communicator.projection_output(2) is None
            captured = projection(x, output=communicator.projection_output(2))
            assert captured.data_ptr() != actual.data_ptr()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        assert communicator.projection_output(2).data_ptr() == actual.data_ptr()


def test_tp_norm_cache_incompatible_capacity_keeps_unfused_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm

    device = SimpleNamespace(type="musa", index=0)
    group = Mock()
    group.size.return_value = 2
    cached = SimpleNamespace(hidden=128, max_rows=4)
    monkeypatch.setattr(all_reduce_norm, "_communicators", {(str(device), group): cached})
    monkeypatch.setattr(all_reduce_norm, "tp_group", lambda device: group)

    assert all_reduce_norm.get_tp_all_reduce_norm(device, 128, 2, 4) is cached
    assert all_reduce_norm.get_tp_all_reduce_norm(device, 256, 2, 4) is None
    assert all_reduce_norm.get_tp_all_reduce_norm(device, 128, 2, 5) is None
    assert list(all_reduce_norm._communicators.values()) == [cached]


def test_tp_norm_runner_initializes_model_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import qwen3_5
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    class _TpNormModel(nn.Module):
        initialize_tp_norm = qwen3_5.Qwen3_5ForCausalLM.initialize_tp_norm

        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.cfg = SimpleNamespace(attention_bias=False, hidden_size=128, tp_size=2)
            self.model = SimpleNamespace(
                layers=[
                    SimpleNamespace(layer_type="full_attention", self_attn=SimpleNamespace(o_proj=Mock())),
                    SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace(out_proj=Mock())),
                ]
            )

    communicator = object()
    initialize = Mock(return_value=communicator)
    monkeypatch.setattr(qwen3_5, "get_tp_all_reduce_norm", initialize)
    factory = MusaRunnerBackendFactory()
    for prefill, requests, expected_rows in ((64, 2, 64), (16, 16, 64), (16, 2, 32)):
        model = _TpNormModel()
        config = RunnerConfig(
            torch.device("cpu"),
            model_config={"max_tokens_per_batch": prefill},
            max_seqs_per_batch=requests,
            query_width=4,
            graph_capture_sizes=(4, 8, 32),
        )
        eager, graph = factory.create(model, (), config)
        initialize.assert_called_with(model.device, 128, 2, expected_rows)
        assert eager.model is model and graph is None
        assert all(layer._tp_norm is communicator for layer in model.model.layers)
        assert model.model.layers[0].self_attn.o_proj.reduce_results is False
        assert model.model.layers[1].linear_attn.out_proj.reduce_results is False
    initialize.reset_mock()
    factory.create(nn.Identity(), (), RunnerConfig(torch.device("cpu")))
    initialize.assert_not_called()


@dataclass
class _Mask:
    active: torch.Tensor


class _MaskBuilder:
    metadata_type = _Mask

    def __init__(self) -> None:
        self.allocations = 0
        self.addresses: list[int] = []

    def build(self, input_batch: InputBatch, metadata: object | None) -> _Mask:
        return _Mask(torch.ones(input_batch.num_tokens_after_padding, dtype=torch.bool))

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> _Mask:
        self.allocations += 1
        return _Mask(torch.zeros(input_batch.num_tokens_after_padding, dtype=torch.bool))

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        assert isinstance(persistent_metadata, _Mask)
        persistent_metadata.active.zero_()
        persistent_metadata.active[: input_batch.num_tokens].fill_(True)
        self.addresses.append(persistent_metadata.active.data_ptr())


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        self.calls += 1
        metadata = get_execution_context(_Mask)
        mask = 1 if metadata is None else metadata.active
        return (input_ids + positions) * mask


def test_typed_context_scope_and_duplicate_registration() -> None:
    outer = _Mask(torch.tensor([True]))
    inner = _Mask(torch.tensor([False]))
    with set_forward_context(ForwardContext({_Mask: outer})):
        assert get_execution_context(_Mask) is outer
        with pytest.raises(RuntimeError, match="inner failure"), set_forward_context(ForwardContext({_Mask: inner})):
            assert get_execution_context(_Mask) is inner
            raise RuntimeError("inner failure")
        assert get_execution_context(_Mask) is outer
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(get_forward_context)
            with pytest.raises(RuntimeError, match="requires a forward context"):
                future.result()
    with pytest.raises(RuntimeError, match="requires a forward context"):
        get_forward_context()
    with pytest.raises(ValueError, match="unique context types"):
        Runner(_Model(), (_MaskBuilder(), _MaskBuilder()), RunnerConfig(torch.device("cpu")), NpuRunnerBackendFactory())
    batch = _inputs().input_batch
    with pytest.raises(ValueError, match="Query boundaries"):
        replace(batch, query_start_loc=(0, 3, 8))
    dummy = replace(
        batch,
        input_ids=torch.tensor([0], dtype=torch.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        num_reqs=0,
        num_tokens=1,
        num_tokens_after_padding=1,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_padding=None,
        is_dummy=True,
    )
    assert dummy.num_tokens == 1
    assert dummy.query_start_loc == (0,)


def test_graph_metadata_addresses_and_padding_across_steps() -> None:
    builder = _MaskBuilder()
    runner = Runner(
        _Model(),
        (builder,),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(_capture),
    )
    with torch.no_grad():
        for requests, offset in ((3, 0), (4, 2), (3, 5)):
            inputs = _inputs(requests, width=1, offset=offset)
            runner.warmup(inputs)
            output = runner.execute(inputs)
            assert output.shape == (requests,)
            torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
            assert runner.last_graph_rows == 4
    assert builder.allocations == 1
    assert len(builder.addresses) >= 3 and len(set(builder.addresses)) == 1
    ragged = _inputs(requests=2, width=2)
    ragged_batch = replace(ragged.input_batch, num_scheduled_tokens=(1, 3), query_start_loc=(0, 1, 4))
    runner.execute(replace(ragged, input_batch=ragged_batch))
    assert runner.execution_mode == "eager"


def test_configured_graph_capture_bucket_covers_smaller_batches() -> None:
    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(4,),
    )
    builder = _MaskBuilder()
    pipeline = SingleModelExecutionPipeline(
        _Model(),
        (builder,),
        config,
        NpuRunnerBackendFactory(_capture),
    )
    pipeline.warmup(_inputs(requests=4, width=1))
    assert pipeline.runner.graph_runner is not None
    assert pipeline.runner.graph_runner.captured_token_capacities == (4,)

    with torch.no_grad():
        for requests in (1, 2, 3, 4):
            inputs = _inputs(requests=requests, width=1)
            output = pipeline.execute(inputs)
            assert output.shape == (requests,)
            torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
            assert pipeline.runner.execution_mode == "graph"
            assert pipeline.runner.last_graph_rows == 4


def test_configured_graph_capture_buckets_use_token_rows() -> None:
    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(16,),
        query_width=4,
    )
    pipeline = SingleModelExecutionPipeline(
        _Model(),
        (_MaskBuilder(),),
        config,
        NpuRunnerBackendFactory(_capture),
    )
    pipeline.warmup(_inputs(requests=4, width=4))
    assert pipeline.runner.last_graph_rows == 16

    with torch.no_grad():
        for requests in (1, 2, 4):
            inputs = _inputs(requests=requests, width=4)
            output = pipeline.execute(inputs)
            assert output.shape == (inputs.input_ids.numel(),)
            torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
            assert pipeline.runner.execution_mode == "graph"
            assert pipeline.runner.last_graph_rows == 16


def test_configured_graph_capture_requires_all_buckets() -> None:
    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(1, 2, 4),
    )
    pipeline = SingleModelExecutionPipeline(
        _Model(),
        (_MaskBuilder(),),
        config,
        NpuRunnerBackendFactory(_capture),
    )

    with pytest.raises(RuntimeError, match=r"missing=\[4\]"):
        pipeline.warmup((_inputs(requests=1, width=1), _inputs(requests=2, width=1)))


def test_unwarmed_graph_execution_falls_back_to_eager() -> None:
    model = _Model()
    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(_capture),
    )
    inputs = _inputs(requests=2, width=1)

    output = runner.execute(inputs)
    torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
    assert runner.execution_mode == "eager"
    assert model.calls == 1

    runner.warmup(inputs)
    runner.execute(inputs)
    assert runner.execution_mode == "graph"
    assert model.calls == 3


def test_graph_host_load_precedes_capture_and_replay() -> None:
    from xllm.python_v2.platforms.musa.executor import _LayerLoadContext
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    cache = torch.zeros(1)

    class CacheModel(nn.Module):
        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            assert get_forward_context().layer_load_context is None
            return input_ids + positions + cache

    runner = MusaGraphRunner(CacheModel(), (), RunnerConfig(torch.device("cpu"), enable_graph=True), _capture)
    for step, value in enumerate((11, 23)):
        synchronizer = Mock()
        synchronizer.size.return_value = 2

        def wait(event_index: int, loaded_value: int = value) -> bool:
            assert event_index == 0
            cache.fill_(loaded_value)
            return True

        synchronizer.synchronize_layer.side_effect = wait
        context = _LayerLoadContext(synchronizer, 2, event_count=1)
        inputs = replace(_inputs(requests=1, width=1), layer_load_context=context)
        output = runner.warmup(inputs) if step == 0 else runner.execute(inputs)
        torch.testing.assert_close(output, inputs.input_ids + inputs.positions + value, check_dtype=False)
        context.synchronize_layer(0)
        context.synchronize_layer(1)
        synchronizer.synchronize_layer.assert_called_once_with(0)
        assert all(entry.inputs.layer_load_context is None for entry in runner._entries.values())


def test_host_load_abort_stops_graph_and_draft_execution() -> None:
    from xllm.python_v2.platforms.musa.executor import _LayerLoadContext
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    model = _Model()
    capture = Mock(wraps=_capture)
    runner = MusaGraphRunner(model, (), RunnerConfig(torch.device("cpu"), enable_graph=True), capture)
    synchronizer = Mock()
    synchronizer.size.return_value = 2
    synchronizer.synchronize_layer.return_value = False
    inputs = replace(_inputs(requests=1, width=1), layer_load_context=_LayerLoadContext(synchronizer, 1, 1))
    with pytest.raises(RuntimeError, match="load interrupted at event 0"):
        runner.warmup(inputs)
    capture.assert_not_called()

    runner.warmup(replace(inputs, layer_load_context=None))
    calls = model.calls
    with pytest.raises(RuntimeError, match="load interrupted at event 0"):
        runner.execute(inputs)
    assert model.calls == calls

    with pytest.raises(RuntimeError, match="load interrupted at event 1"):
        _LayerLoadContext(synchronizer, 1).synchronize_event(1)
    assert synchronizer.synchronize_layer.call_args.args == (1,)


def test_replay_updates_registered_graph_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    fake_stream = _FakeStream(events)
    monkeypatch.setattr(
        torch,
        "npu",
        _FakeNpu(fake_stream, events),
        raising=False,
    )
    runner = AclGraphRunner(
        _Model(),
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True),
        _capture,
    )
    runner._update_stream = fake_stream
    runner._replay_done_event = _FakeEvent(events)
    graph = SimpleNamespace(replay=lambda: events.append("replay"))
    entry = SimpleNamespace(graph=graph, tasks=(_FakeTask(events),))
    runner._replay(entry)  # noqa: SLF001 - direct coverage of the task-update branch
    assert events == ["replay", "wait", "begin", "update", "end", "record", "record"]


class _FakeStream:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def wait_event(self, event: object) -> None:
        del event
        self.events.append("wait")

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback


class _FakeEvent:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def record(self, stream: object) -> None:
        del stream
        self.events.append("record")


class _FakeTask:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.handle = object()
        self.event = _FakeEvent(events)

    def update(self) -> None:
        self.events.append("update")


class _FakeNpu:
    def __init__(self, stream: _FakeStream, events: list[str]) -> None:
        self._stream = stream
        self.events = events

    def stream(self, stream: object) -> object:
        del stream
        return self._stream

    def current_stream(self) -> _FakeStream:
        return self._stream

    def graph_task_update_begin(self, stream: object, handle: object) -> None:
        del stream, handle
        self.events.append("begin")

    def graph_task_update_end(self, stream: object) -> None:
        del stream
        self.events.append("end")


def test_capture_and_replay_failures_are_not_retried_as_eager() -> None:
    model = _Model()

    def fail_capture(forward: object) -> object:
        forward()
        raise RuntimeError("capture failed")

    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(fail_capture),
    )
    inputs = _inputs(requests=2, width=1)
    with pytest.raises(RuntimeError, match="capture failed"):
        runner.warmup(inputs)
    assert model.calls == 1
    graph = Mock()
    graph.replay.side_effect = RuntimeError("replay failed")
    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(lambda forward: (graph, forward())),
    )
    runner.warmup(inputs)
    with pytest.raises(RuntimeError, match="replay failed"):
        runner.execute(inputs)
    assert model.calls == 2


class _PeerPipeline(ExecutionPipeline):
    def __init__(self, config: RunnerConfig, factory: NpuRunnerBackendFactory) -> None:
        super().__init__(config, factory)
        self.first_runner = self.register_runner(_Model(), ())
        self.second_runner = self.register_runner(_Model(), ())

    def execute(self, inputs: ModelInput) -> torch.Tensor:
        return self.first_runner.execute(inputs) + self.second_runner.execute(inputs)


def test_pipeline_registers_peer_runners_explicitly_and_single_stage_is_opt_in() -> None:
    config = RunnerConfig(torch.device("cpu"))
    pipeline = _PeerPipeline(config, NpuRunnerBackendFactory())
    assert len(pipeline.runners) == 2
    assert all(type(runner) is Runner for runner in pipeline.runners)
    assert not hasattr(pipeline, "entry_runner")
    inputs = _inputs(requests=1, width=1)
    torch.testing.assert_close(pipeline.execute(inputs), 2 * (inputs.input_ids + inputs.positions))

    single = SingleModelExecutionPipeline(_Model(), (), config, NpuRunnerBackendFactory())
    assert isinstance(single, SingleModelExecutionPipeline)
    assert len(single.runners) == 1
    assert single.runners[0] is single.runner
    torch.testing.assert_close(single.execute(inputs), inputs.input_ids + inputs.positions)


def test_dp_dummy_uses_the_group_wide_graph_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(distributed, "dp_all_true", lambda value, **kwargs: value)
    runner = Runner(
        _Model(),
        (_MaskBuilder(),),
        RunnerConfig(
            torch.device("cpu"),
            {"dp_size": 2, "dp_rank": 0},
            enable_graph=True,
            max_seqs_per_batch=4,
        ),
        NpuRunnerBackendFactory(_capture),
    )
    real = _inputs(requests=4, width=1)
    real = replace(
        real,
        dp_context=DpExecutionContext((4, 4), (True, True)),
    )
    runner.warmup(real)

    source = _inputs(requests=2, width=1)
    dummy_batch = replace(
        source.input_batch,
        num_reqs=0,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_dummy=True,
    )
    dummy = replace(
        source,
        input_batch=dummy_batch,
        dp_context=DpExecutionContext((2, 4), (True, True)),
    )

    with torch.no_grad():
        output = runner.execute(dummy)

    assert runner.execution_mode == "graph"
    assert output.shape == (2,)
    torch.testing.assert_close(output, dummy.input_ids + dummy.positions)
