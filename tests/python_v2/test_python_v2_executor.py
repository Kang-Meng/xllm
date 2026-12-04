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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from xllm.python.model_executor.model_output import ModelOutput
from xllm.python_v2 import python_v2_executor
from xllm.python_v2.model_executor.model_output import DraftProposal
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.model_executor.runtime_input import RuntimeInput
from xllm.python_v2.platforms.musa import executor as musa_executor
from xllm.python_v2.platforms.musa.ops.cache import LayerCache as MusaLayerCache
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.platforms.musa.ops.rotary import RotaryEmbedding, gather_half_rope_cos_sin
from xllm.python_v2.platforms.npu import executor as npu_executor
from xllm.python_v2.platforms.npu.ops.cache import LayerCache


class _FakeModelExecutor:
    def __init__(self) -> None:
        self.caches: tuple[LayerCache, ...] = ()
        self.inputs: object | None = None
        self.warmup_inputs: object | None = None
        self.graph_capture_validated = False
        self.graphs_reset = False

    def bind_kv_caches(self, caches: tuple[LayerCache, ...]) -> None:
        self.caches = caches

    def execute_model(self, inputs: object) -> V2ModelOutput:
        self.inputs = inputs
        return V2ModelOutput(
            draft_proposal=DraftProposal(torch.tensor([[1, 2]]), torch.ones(1, 2, 1)),
            hidden_states=torch.zeros(1, 4),
        )

    def warmup_one(self, inputs: object) -> V2ModelOutput:
        self.warmup_inputs = inputs
        return V2ModelOutput(hidden_states=torch.ones(1, 4))

    def validate_graph_capture(self) -> None:
        self.graph_capture_validated = True

    def reset_graphs(self) -> None:
        self.graphs_reset = True


class _FakePlatformExecutor:
    def __init__(self, output: object) -> None:
        self.output = output
        self.request: RuntimeInput | None = None
        self.caches: object | None = None
        self.device_only_enabled: bool | None = None
        self.reset_count = 0
        self.warmup_inputs: object | None = None

    def bind_kv_caches(self, kv_caches: object) -> None:
        self.caches = kv_caches

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return kv_page_size == 16

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        self.device_only_enabled = enabled

    def reset_graphs(self) -> None:
        self.reset_count += 1

    def warmup(self, inputs: object) -> None:
        self.warmup_inputs = inputs

    def execute(self, inputs: RuntimeInput) -> object:
        self.request = inputs
        return self.output


class _OpaqueMetadata:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"common facade inspected opaque metadata attribute {name!r}")


def _metadata() -> SimpleNamespace:
    zeros = torch.zeros(1, dtype=torch.int32)
    return SimpleNamespace(
        slot_mapping=zeros,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        kv_seq_lens=torch.ones(1, dtype=torch.int32),
        linear_state_indices=None,
        linear_state_read_indices=None,
        linear_state_write_indices=None,
        has_initial_state=None,
        num_accepted_tokens=None,
        q_cu_seq_lens=None,
        q_cu_seq_lens_host_values=None,
        kv_seq_lens_host_values=(1,),
        new_cache_slots_host_values=(0,),
        is_prefill=False,
        is_chunked_prefill=False,
        is_spec_verify=False,
        use_dflash_proposal_attention=False,
        is_dummy=False,
        dp_execution_token_counts=(1,),
        dp_is_decode=(True,),
    )


def _input_batch_metadata() -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        num_scheduled_tokens=(1,),
        num_computed_tokens=(0,),
        query_start_loc=(0, 1),
        is_prefilling=(False,),
    )


def _runtime_input(*, metadata: object | None = None) -> RuntimeInput:
    tokens = torch.tensor([7], dtype=torch.int64)
    return RuntimeInput(
        input_ids=tokens,
        positions=torch.tensor([0]),
        metadata=_metadata() if metadata is None else metadata,
        input_batch_metadata=_input_batch_metadata(),
    )


def test_common_executor_preserves_opaque_data_and_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_output = object()
    platform_executor = _FakePlatformExecutor(sentinel_output)
    captured: dict[str, object] = {}

    def create_executor(
        model: object,
        config: dict[str, object],
        max_seqs: int,
        graph_limit: int | None,
        *,
        distributed_groups: object,
    ) -> object:
        captured.update(
            model=model,
            config=config,
            max_seqs=max_seqs,
            graph_limit=graph_limit,
            distributed_groups=distributed_groups,
        )
        return platform_executor

    runtime = SimpleNamespace(create_executor=create_executor)
    requested_platforms: list[str] = []

    def initialize_runtime(platform: str) -> SimpleNamespace:
        requested_platforms.append(platform)
        return runtime

    monkeypatch.setattr(python_v2_executor, "initialize_runtime", initialize_runtime)
    groups = {"tp": object()}
    monkeypatch.setattr(python_v2_executor, "_runtime_distributed_groups", lambda config: groups)
    model = nn.Identity()
    adapter = python_v2_executor.PythonV2Executor(model, {"platform": "fake-platform"}, 4, 8)

    assert requested_platforms == ["fake-platform"]
    assert adapter.platform == "fake-platform"
    assert captured["model"] is model
    assert captured["max_seqs"] == 4
    assert captured["graph_limit"] == 8
    assert captured["distributed_groups"] is groups

    caches = [object()]
    adapter.bind_kv_caches(caches)
    assert platform_executor.caches is caches

    hidden, positions, slots = torch.zeros(1, 4), torch.tensor([0]), torch.tensor([0])
    synchronizer = object()
    write_context_kv = Mock(return_value=hidden)
    monkeypatch.setattr(model, "write_context_kv", write_context_kv, raising=False)
    assert adapter.write_context_kv(hidden, positions, slots, synchronizer)
    write_context_kv.assert_called_once_with(hidden, positions, slots, caches, synchronizer)
    assert adapter.supports_device_only_decode_inputs(16)
    adapter.set_device_only_decode_inputs(True)
    assert platform_executor.device_only_enabled
    adapter.reset_graphs()
    assert platform_executor.reset_count == 1
    model_input = object()
    adapter.warmup(model_input)  # type: ignore[arg-type]
    assert platform_executor.warmup_inputs is model_input

    opaque = _OpaqueMetadata()
    output = adapter.execute(
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0]),
        opaque,
        input_batch_metadata=object(),
        sampling_input=object(),
    )

    assert output is sentinel_output
    assert platform_executor.request is not None
    assert platform_executor.request.metadata is opaque
    assert platform_executor.request.input_batch_metadata is not None


def test_common_executor_converts_stage_output_for_cpp(monkeypatch: pytest.MonkeyPatch) -> None:
    platform_executor = _FakePlatformExecutor(
        V2ModelOutput(
            draft_proposal=DraftProposal(torch.tensor([[3, 4]]), torch.ones(1, 2, 1)),
            hidden_states=torch.zeros(1, 4),
        )
    )
    runtime = SimpleNamespace(create_executor=lambda *args, **kwargs: platform_executor)
    monkeypatch.setattr(python_v2_executor, "initialize_runtime", lambda platform: runtime)
    monkeypatch.setattr(python_v2_executor, "_runtime_distributed_groups", lambda config: {})
    adapter = python_v2_executor.PythonV2Executor(nn.Identity(), {"model_type": "qwen3_5_text"}, 4)

    output = adapter.execute(
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0]),
        _metadata(),
        input_batch_metadata=_input_batch_metadata(),
    )

    assert isinstance(output, ModelOutput)
    assert output.draft_token_ids.tolist() == [[3, 4]]
    torch.testing.assert_close(output.draft_logits, torch.ones(1, 2, 1))


def test_npu_executor_maps_batch_metadata_and_output(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    captured_config: dict[str, object] = {}

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, kwargs
        captured_config.update(config)
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    executor = npu_executor.NpuExecutor(
        nn.Identity(),
        {"model_type": "qwen3_5_text", "enable_graph": True},
        4,
    )
    assert captured_config["max_seqs_per_batch"] == 4

    key = torch.zeros(1, dtype=torch.float32)
    conv = torch.zeros(1, dtype=torch.float32)
    ssm = torch.zeros(1, dtype=torch.float32)
    executor.bind_kv_caches([(key, key, None, conv, ssm) + (None,) * 7])
    assert fake.caches[0].conv is conv
    assert fake.caches[0].ssm is ssm

    output = executor.execute(_runtime_input())
    assert isinstance(output, V2ModelOutput)
    assert output.draft_proposal is not None
    assert output.draft_proposal.token_ids.tolist() == [[1, 2]]
    torch.testing.assert_close(output.draft_proposal.draft_probs, torch.ones(1, 2, 1))
    assert fake.inputs is not None
    assert fake.inputs.dp_context is not None
    assert fake.inputs.dp_context.token_counts == (1,)
    assert fake.inputs.dp_context.is_decode == (True,)

    warmup_output = executor.execute(
        RuntimeInput(
            input_ids=torch.tensor([7], dtype=torch.int64),
            positions=torch.tensor([0]),
            metadata=_metadata(),
            is_graph_warmup=True,
            input_batch_metadata=_input_batch_metadata(),
        )
    )
    assert isinstance(warmup_output, V2ModelOutput)
    torch.testing.assert_close(warmup_output.hidden_states, torch.ones(1, 4))
    assert fake.warmup_inputs is not None
    assert not fake.graph_capture_validated

    executor.execute(_runtime_input())
    assert fake.graph_capture_validated


def test_npu_executor_rejects_dcp_kv_shard_metadata() -> None:
    metadata = _metadata()
    metadata.has_kv_shard = True
    metadata.kv_split_size = 2
    with pytest.raises(NotImplementedError, match="DCP KV-shard"):
        npu_executor._attention_metadata_view(metadata)


def test_npu_executor_graph_disabled_warmup_executes_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, config, kwargs
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    executor = npu_executor.NpuExecutor(
        nn.Identity(),
        {"model_type": "qwen3_5_text", "enable_graph": False},
        4,
    )
    output = executor.execute(
        RuntimeInput(
            input_ids=torch.tensor([7], dtype=torch.int64),
            positions=torch.tensor([0]),
            metadata=_metadata(),
            is_graph_warmup=True,
            input_batch_metadata=_input_batch_metadata(),
        )
    )
    assert isinstance(output, V2ModelOutput)
    assert fake.inputs is not None
    assert fake.warmup_inputs is None


def test_npu_executor_resolves_dflash_draft_query_width(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    captured: dict[str, object] = {}

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, kwargs
        captured.update(config)
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    npu_executor.NpuExecutor(
        nn.Identity(),
        {
            "model_type": "DFlashDraftModel",
            "is_draft_engine": True,
            "num_speculative_tokens": 15,
        },
        4,
    )

    assert captured["query_width"] == 16


def test_npu_executor_accepts_base_only_adapter_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", lambda *args, **kwargs: fake)
    executor = npu_executor.NpuExecutor(nn.Identity(), {"model_type": "qwen3_5_text"}, 4)
    request = RuntimeInput(
        input_ids=torch.tensor([7], dtype=torch.int64),
        positions=torch.tensor([0]),
        metadata=_metadata(),
        input_batch_metadata=_input_batch_metadata(),
        adapter_ids=[0],
        q_seq_lens=[1],
    )
    assert isinstance(executor.execute(request), V2ModelOutput)


def test_npu_executor_rejects_active_adapter_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", lambda *args, **kwargs: fake)
    executor = npu_executor.NpuExecutor(nn.Identity(), {"model_type": "qwen3_5_text"}, 4)
    request = RuntimeInput(
        input_ids=torch.tensor([7], dtype=torch.int64),
        positions=torch.tensor([0]),
        metadata=_metadata(),
        input_batch_metadata=_input_batch_metadata(),
        adapter_ids=[7],
        q_seq_lens=[1],
    )
    with pytest.raises(NotImplementedError, match="LoRA routing"):
        executor.execute(request)


def test_musa_cache_normalization_matches_native_binding_and_rejects_unsupported_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, value, conv, ssm = (torch.ones(1) for _ in range(4))
    named = MusaLayerCache(key=key, value=value, conv=conv, ssm=ssm)
    canonical = (key, value, conv, ssm)
    native = (key, value, None, conv, ssm)
    caches = (named, canonical, native, native + (None,) * 7)
    normalized = normalize_layer_caches(caches)
    for cache in normalized:
        assert cache.key is key and cache.value is value
        assert cache.conv is conv and cache.ssm is ssm
    assert normalized[0] is named

    fake = _FakeModelExecutor()
    monkeypatch.setattr(musa_executor.ModelExecutor, "from_model", lambda *args, **kwargs: fake)
    executor = musa_executor.MusaExecutor(nn.Identity(), {"device": "cpu", "model_type": "qwen3_5_text"}, 4)
    executor.bind_kv_caches(caches)
    assert fake.caches == normalized
    bound = fake.caches
    for slot in (2, 5, 11):
        invalid = list(native + (None,) * 7)
        invalid[slot] = torch.ones(1)
        with pytest.raises(NotImplementedError, match="MLA or compressed cache slots"):
            executor.bind_kv_caches((canonical, tuple(invalid)))
        assert fake.caches is bound
    empty = normalize_layer_caches(((torch.empty(0),) * 4,))[0]
    assert empty == MusaLayerCache()


def test_musa_dp_context_rejects_unpaired_counts_and_decode_flags() -> None:
    assert musa_executor._dp_execution_context(SimpleNamespace()) is None
    for counts, decode in (((8,), ()), ((), (True,)), ((8, 4), (True,))):
        with pytest.raises(ValueError, match=f"{len(counts)} != {len(decode)}"):
            musa_executor._dp_execution_context(SimpleNamespace(dp_execution_token_counts=counts, dp_is_decode=decode))
    context = musa_executor._dp_execution_context(
        SimpleNamespace(dp_execution_token_counts=(8, 4), dp_is_decode=(True, False))
    )
    assert context.token_counts == (8, 4) and context.is_decode == (True, False)


def test_musa_rotary_accepts_int32_positions_with_int64_results() -> None:
    rotary = RotaryEmbedding(4, 8, 10000, dtype=torch.float32, device="cpu")
    positions = torch.tensor([0, 2, 7], dtype=torch.int32)
    for actual, expected in zip(rotary(positions), rotary(positions.long()), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual = gather_half_rope_cos_sin(rotary.cos_sin_cache, positions)
    expected = gather_half_rope_cos_sin(rotary.cos_sin_cache, positions.long())
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
