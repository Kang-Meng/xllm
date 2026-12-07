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

"""Parallel-layout tests for the GLM-5.2 Python NPU model."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models import deepseek_v32, glm5_2
from xllm.python.models.glm5_2 import Glm52Config, Glm52ForCausalLM
from xllm.python.models.weight_utils import W8A8WeightLoader


def _config(**overrides) -> dict:
    values = {
        "model_type": "glm_moe_dsa",
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "vocab_size": 32,
        "max_position_embeddings": 16,
        "q_lora_rank": 8,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 4,
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 4,
        "first_k_dense_replace": 0,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 8,
        "tp_size": 2,
        "tp_rank": 0,
        "dp_size": 2,
        "dp_rank": 0,
        "cp_size": 1,
        "cp_rank": 0,
        "world_size": 4,
        "moe_tp_size": 1,
        "moe_tp_rank": 0,
        "ep_size": 4,
        "ep_rank": 0,
        "dtype": "float32",
        "device": "cpu",
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"dtype": "float32"}, True),
        ({"weight_quant_method": "w8a8_static"}, True),
        ({"quantize_type": "float"}, True),
        ({"sequence_parallel_enabled": True}, True),
    ],
)
def test_glm_rolling_weight_capability(overrides: dict, expected: bool) -> None:
    config = _config(**overrides)
    assert Glm52ForCausalLM.supports_rolling_weight(config) is expected


def test_glm_inactive_rolling_ignores_storage() -> None:
    storage = SimpleNamespace()
    model = Glm52ForCausalLM(
        _config(
            weight_streaming_active=False,
            weight_streaming_storage=storage,
            weight_streaming_resident_prefix_layers=0,
        )
    )
    assert model.model._weight_storage is None


def test_full_world_ep_partitions_glm_experts() -> None:
    model = Glm52ForCausalLM(_config(ep_rank=3))
    moe = model.model.layers[0].mlp

    assert moe.local_expert_start == 6
    assert moe.local_expert_end == 8
    assert moe.num_local_experts == 2

    moe.allocate_experts_w13_for_loading()
    moe.allocate_experts_w2_for_loading()
    assert moe.experts_w13.shape == (2, 16, 16)
    assert moe.experts_w2.shape == (2, 16, 8)


def test_glm_parallel_world_size_defaults_to_tp_dp_product() -> None:
    values = _config(cp_size=2, cp_rank=1, ep_size=8)
    values.pop("world_size")

    cfg = Glm52Config.from_dict(values)
    cfg.validate()

    assert cfg.world_size == cfg.tp_size * cfg.dp_size * cfg.cp_size == 8
    assert cfg.cp_rank == 1


def test_glm_parallel_world_size_includes_context_parallel() -> None:
    cfg = Glm52Config.from_dict(_config(cp_size=2, cp_rank=1, world_size=8, ep_size=8))

    cfg.validate()

    assert cfg.world_size == cfg.tp_size * cfg.dp_size * cfg.cp_size == 8
    assert cfg.cp_rank == 1


def test_glm_layerwise_split_rank_is_validated() -> None:
    cfg = Glm52Config.from_dict(_config(layerwise_split_size=2, layerwise_split_rank=1))
    cfg.validate()
    assert cfg.layerwise_split_rank == 1

    invalid = Glm52Config.from_dict(_config(layerwise_split_size=2, layerwise_split_rank=2))
    with pytest.raises(ValueError, match="layerwise_split_rank"):
        invalid.validate()


def test_glm_layerwise_split_cannot_overlap_context_parallel() -> None:
    cfg = Glm52Config.from_dict(
        _config(
            cp_size=2,
            cp_rank=0,
            world_size=8,
            ep_size=8,
            layerwise_split_size=2,
        )
    )
    with pytest.raises(ValueError, match="CP and layerwise"):
        cfg.validate()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ep_size": 2}, "ep_size must be 1 or world_size"),
        ({"world_size": 8}, r"world_size must equal tp_size \* dp_size \* cp_size"),
        ({"cp_rank": 2}, "cp_rank must be in"),
        ({"n_routed_experts": 10}, "n_routed_experts must be divisible by ep_size"),
        ({"moe_tp_size": 2}, r"moe_tp_size \* ep_size"),
        ({"ep_rank": 4}, "ep_rank must be in"),
    ],
)
def test_invalid_glm_parallel_topology_is_rejected(overrides: dict, message: str) -> None:
    cfg = Glm52Config.from_dict(_config(**overrides))

    with pytest.raises(ValueError, match=message):
        cfg.validate()


class _RecordingLoader(W8A8WeightLoader):
    latest: _RecordingLoader | None = None

    def __init__(self, model, state_dicts, tp_size: int, tp_rank: int) -> None:
        super().__init__(model, state_dicts, tp_size, tp_rank)
        self.loaded: list[str] = []
        self.shared_shards: list[tuple[str, int, int]] = []
        type(self).latest = self

    def load_tensor(self, name: str) -> torch.Tensor:
        self.loaded.append(name)
        if ".mlp.experts." not in name:
            return torch.zeros(32, 32)
        if name.endswith(("gate_proj.weight", "up_proj.weight")):
            return torch.zeros(8, 16, dtype=torch.int8)
        if name.endswith(("gate_proj.weight_scale", "up_proj.weight_scale")):
            return torch.zeros(8, 1)
        if name.endswith(("gate_proj.weight_offset", "up_proj.weight_offset")):
            return torch.zeros(8, 1)
        if name.endswith("down_proj.weight"):
            return torch.zeros(16, 8, dtype=torch.int8)
        if name.endswith(("down_proj.weight_scale", "down_proj.weight_offset")):
            return torch.zeros(16, 1)
        raise AssertionError(f"unexpected expert tensor: {name}")

    def copy_in(self, name: str, tensor: torch.Tensor) -> None:
        self.loaded.append(name)
        assert tensor.is_contiguous()

    def load_w8a8_projection(self, prefix: str, proj: str, _shard_dims: dict | None = None) -> None:
        self.loaded.append(prefix + proj)

    def load_w8a8_mlp(
        self,
        prefix: str,
        world: int | None = None,
        rank: int | None = None,
    ) -> None:
        self.loaded.append(prefix)
        if ".shared_experts." in prefix:
            self.shared_shards.append((prefix, world, rank))


def test_glm_weight_loader_reads_only_local_ep_experts(monkeypatch) -> None:
    model = Glm52ForCausalLM(_config(ep_rank=2))
    model.model.layers[0].self_attn.process_weights_after_loading = MagicMock()
    model.model.layers[0].mlp.process_experts_w13_after_loading = MagicMock()
    model.model.layers[0].mlp.process_experts_w2_after_loading = MagicMock()
    model.model.layers[0].mlp.shared_experts.process_weights_after_loading = MagicMock()
    monkeypatch.setattr(glm5_2, "W8A8WeightLoader", _RecordingLoader)

    model.load_weights([], tp_rank=0, tp_size=2)

    loader = _RecordingLoader.latest
    assert loader is not None
    expert_names = [name for name in loader.loaded if ".mlp.experts." in name]
    assert expert_names
    assert all(".experts.4." in name or ".experts.5." in name for name in expert_names)
    assert loader.tp_size == 2
    assert loader.tp_rank == 0
    assert loader.shared_shards == [("model.layers.0.mlp.shared_experts.", 1, 0)]


def test_qlinear_loader_rejects_missing_required_w8a8_suffix() -> None:
    """A checkpoint passing the model-level probe but dropping a required
    suffix on another projection must fail loudly with the missing key name,
    not silently leave torch.empty garbage in the W8A8 buffers forward reads.

    The glm5_2 probe only inspects layer-0 q_a_proj; a truncated/mixed export
    that keeps q_a_proj.weight_scale but drops q_b_proj.weight_scale would
    otherwise pass the probe and ship uninitialized scales.
    """
    from xllm.python.layers.qlinear import QLinearWeightLoader

    class _StubLoader(QLinearWeightLoader):
        """Bypasses __init__; answers find() from a fixed key set."""

        def __init__(self, keys: set[str]) -> None:
            self._keys = keys

        def find(self, name: str):
            return object() if name in self._keys else None

        def load_tensor(self, name: str) -> torch.Tensor:
            return torch.zeros(4, 4)

        def shard(self, t, dim, world=None, rank=None):
            return t

        def copy_in(self, name, tensor) -> None:
            pass

    truncated = _StubLoader(
        {
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.q_b_proj.weight_offset",
            # weight_scale deliberately absent
        }
    )
    with pytest.raises(KeyError, match=r"q_b_proj\.weight_scale"):
        truncated.load_w8a8_into_qlinear(
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.",
            "q_b_proj",
            {"weight": 0, "weight_scale": 0, "weight_offset": 0},
            quant_format="dynamic",
        )

    # A truncated export that keeps the scales but drops ``weight`` itself
    # must also fail: the gate fires on any known suffix being present, and
    # the required-set check names the missing weight key (weight is the
    # first entry of both formats' required sets).
    no_weight = _StubLoader(
        {
            "model.layers.0.self_attn.q_b_proj.weight_scale",
            "model.layers.0.self_attn.q_b_proj.weight_offset",
        }
    )
    with pytest.raises(KeyError, match=r"q_b_proj\.weight\b"):
        no_weight.load_w8a8_into_qlinear(
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.",
            "q_b_proj",
            {"weight": 0, "weight_scale": 0, "weight_offset": 0},
            quant_format="dynamic",
        )

    # An unrecognized format string fails with a clear ValueError instead of
    # a bare KeyError from the suffix-table lookup.
    with pytest.raises(ValueError, match="unknown W8A8 quant_format"):
        truncated.load_w8a8_into_qlinear(
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.",
            "q_b_proj",
            None,
            quant_format="int4",
        )

    # A symmetric dynamic export may omit weight_offset: it is outside the
    # dynamic required set and the buffer zero-initializes, so "absent"
    # means symmetric instead of garbage.
    symmetric = _StubLoader(
        {
            "model.layers.0.self_attn.q_b_proj.weight",
            "model.layers.0.self_attn.q_b_proj.weight_scale",
        }
    )
    symmetric.load_w8a8_into_qlinear(
        "model.layers.0.self_attn.q_b_proj",
        "model.layers.0.self_attn.",
        "q_b_proj",
        {"weight": 0, "weight_scale": 0, "weight_offset": 0},
        quant_format="dynamic",
    )

    # Structure-only loads (empty state dicts: not even ``weight`` exists)
    # keep the silent skip so unit-test harnesses can build models.
    empty = _StubLoader(set())
    empty.load_w8a8_into_qlinear(
        "model.layers.0.self_attn.q_b_proj",
        "model.layers.0.self_attn.",
        "q_b_proj",
        None,
        quant_format="static",
    )


def test_glm_weight_probe_rejects_mixed_format(monkeypatch) -> None:
    """A checkpoint whose layer-0 probe projection carries both static
    (deq_scale) and dynamic (weight_scale) suffixes is malformed and must
    fail loudly instead of guessing a format."""
    model = Glm52ForCausalLM(_config())
    monkeypatch.setattr(glm5_2, "W8A8WeightLoader", _RecordingLoader)

    class _FakeStateDict:
        def __init__(self, keys: set[str]) -> None:
            self._keys = keys

        def has(self, name: str) -> bool:
            return name in self._keys

    probe = "model.layers.0.self_attn.q_a_proj."
    sd = _FakeStateDict({probe + "deq_scale", probe + "weight_scale"})
    with pytest.raises(ValueError, match="both"):
        model.load_weights([sd], tp_rank=0, tp_size=1)


def test_qlinear_resolve_quant_format_override_semantics() -> None:
    """The load-time quant_format override rebinds kind, builds the matching
    W8A8 submodule, releases the dead fp weight, and refuses to pin a format
    on an fp projection."""
    from xllm.python.layers.qlinear import QLinear
    from xllm.python.models.deepseek_v32 import W8A8DynamicLinear, W8A8StaticLinear

    cpu = torch.device("cpu")
    q = QLinear(8, 16, device=cpu, dtype=torch.float32, kind="static")
    q.resolve_quant(True, quant_format="dynamic")
    assert q.kind == "dynamic"
    assert isinstance(q._w8a8, W8A8DynamicLinear)
    assert bool(torch.all(q._w8a8.weight_offset == 0))  # symmetric default
    assert q.weight.data.numel() == 0  # dead fp storage released

    q2 = QLinear(16, 8, device=cpu, dtype=torch.float32, kind="dynamic")
    q2.resolve_quant(True, quant_format="static")
    assert q2.kind == "static"
    assert isinstance(q2._w8a8, W8A8StaticLinear)
    assert q2.weight.data.numel() == 0

    fp = QLinear(8, 8, device=cpu, dtype=torch.float32)
    fp.resolve_quant(False)
    assert fp.weight.data.numel() == 8 * 8  # fp path keeps the weight

    with pytest.raises(ValueError, match="has_quant_tensors=True"):
        QLinear(8, 8, device=cpu, dtype=torch.float32).resolve_quant(False, quant_format="dynamic")


def _npu_device() -> object:
    return SimpleNamespace(type="npu")


def _forward_ctx(*, is_prefill: bool, **metadata_fields):
    metadata = SimpleNamespace(is_prefill=is_prefill, is_chunked_prefill=False, **metadata_fields)
    return ForwardContext(
        attention_backend=MagicMock(),
        device=torch.device("cpu"),
        metadata=metadata,
        layer_caches=[],
    )


def _make_mega_moe_layer() -> deepseek_v32.DeepseekV3MoE:
    # Isolate inherited MegaMoE helpers with CPU stubs; this does not exercise
    # GLM transport selection or NPU kernels.
    cfg = Glm52Config.from_dict(_config())
    moe = deepseek_v32.DeepseekV3MoE(cfg, layer_id=0, dtype=torch.float32, device=torch.device("cpu"))
    moe._mega_moe_enabled = True
    moe._mega_moe_ccl_buffer_size = 8192
    moe._mega_moe_num_max_tokens_per_rank = 32
    moe.mega_moe_context = torch.zeros(4, dtype=torch.int32)
    moe.dp_size = 1
    return moe


def test_glm_mega_moe_config_fields_are_parsed() -> None:
    context = torch.zeros(4, dtype=torch.int32)
    cfg = Glm52Config.from_dict(
        _config(
            enable_mega_moe=True,
            expert_parallel_degree=2,
            mega_moe_context=context,
            mega_moe_ccl_buffer_size=8192,
            mega_moe_num_max_tokens_per_rank=32,
        )
    )
    assert cfg.enable_mega_moe
    assert cfg.expert_parallel_degree == 2
    assert cfg.mega_moe_ccl_buffer_size == 8192
    assert cfg.mega_moe_num_max_tokens_per_rank == 32
    assert torch.equal(cfg.mega_moe_context, context)


@pytest.mark.parametrize(
    ("model_type", "overrides", "device_type", "expected"),
    [
        ("glm_moe_dsa", {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2}, "npu", True),
        ("deepseek_v32", {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2}, "npu", False),
        ("glm_moe_dsa", {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2}, "cpu", False),
        ("glm_moe_dsa", {"enable_mega_moe": True, "ep_size": 1, "expert_parallel_degree": 2}, "npu", False),
        ("glm_moe_dsa", {"enable_mega_moe": False, "ep_size": 4, "expert_parallel_degree": 2}, "npu", False),
        ("glm_moe_dsa", {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 1}, "npu", False),
        (
            "glm_moe_dsa",
            {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2, "enable_eplb": True},
            "npu",
            False,
        ),
        (
            "deepseek_v32_mtp",
            {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2},
            "npu",
            False,
        ),
        (
            "glm_moe_dsa_mtp",
            {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2},
            "npu",
            False,
        ),
        (
            "qwen3_moe",
            {"enable_mega_moe": True, "ep_size": 4, "expert_parallel_degree": 2},
            "npu",
            False,
        ),
    ],
)
def test_shared_moe_mega_moe_enable_conditions(
    model_type: str, overrides: dict, device_type: str, expected: bool
) -> None:
    values = _config(model_type=model_type, **overrides)
    cfg = Glm52Config.from_dict(values)
    device = _npu_device() if device_type == "npu" else torch.device("cpu")
    assert deepseek_v32.DeepseekV3MoE._can_enable_mega_moe(cfg, device) is expected


def test_decode_calls_mega_moe_with_shared_weights(monkeypatch) -> None:
    moe = _make_mega_moe_layer()
    grouped = MagicMock()
    mega = MagicMock(return_value=torch.zeros(2, moe.hidden))
    gate = MagicMock(return_value=(torch.ones(2, moe.topk), torch.zeros(2, moe.topk, dtype=torch.int32)))
    ep_reduce = MagicMock()
    monkeypatch.setattr(deepseek_v32.kernels, "grouped_moe", grouped, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "mega_moe", mega, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "moe_gate_routing", gate, raising=False)
    monkeypatch.setattr(deepseek_v32.distributed, "all_reduce_", ep_reduce, raising=False)
    hidden = torch.zeros(2, moe.hidden)
    with forward_context(_forward_ctx(is_prefill=False)):
        use_mega_moe = moe._should_use_mega_moe()
        routed = moe._run_routed_experts(hidden, use_mega_moe)
        moe._combine_expert_outputs(routed, torch.zeros_like(routed), use_mega_moe)
    grouped.assert_not_called()
    mega.assert_called_once()
    args = mega.call_args.args
    assert args[4] is moe.experts_w13
    assert args[5] is moe.experts_w2
    assert args[6] is moe.mega_moe_w13_scale
    assert args[7] is moe.mega_moe_w2_scale
    assert args[6].dtype == torch.int64
    assert args[7].dtype == torch.int64
    ep_calls = [call.args for call in ep_reduce.call_args_list]
    assert all(len(call) < 2 or call[1] != "moe_ep" for call in ep_calls)


def test_load_experts_encodes_scales_without_cloning_nz_weights(monkeypatch) -> None:
    moe = _make_mega_moe_layer()
    loader = _RecordingLoader(moe, [], tp_size=1, tp_rank=0)
    encode = MagicMock(side_effect=lambda scale, offset: torch.zeros(scale.shape, dtype=torch.int64))
    monkeypatch.setattr(deepseek_v32.kernels, "encode_mega_moe_scale", encode, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "format_cast_nz", lambda tensor: tensor, raising=False)
    moe.load_experts(loader, "model.layers.0.mlp.experts.", world=1, rank=0)
    assert not hasattr(moe, "mega_moe_w13")
    assert not hasattr(moe, "mega_moe_w2")
    assert moe.mega_moe_w13_scale.dtype == torch.int64
    assert moe.mega_moe_w2_scale.dtype == torch.int64
    assert moe.experts_w13_scale.dtype == torch.float32
    assert moe.experts_w2_scale_compute.dtype == torch.bfloat16
    assert encode.call_count == 2
    for scale, offset in (call.args for call in encode.call_args_list):
        assert scale.dtype == torch.float32
        assert torch.count_nonzero(offset) == 0
    offset_names = [name for name in loader.loaded if name.endswith("weight_offset")]
    assert len(offset_names) == 3 * moe.num_local_experts
    weight_names = [name for name, _ in moe.named_parameters() if "experts_w" in name]
    assert weight_names == ["experts_w13", "experts_w2"]
    named = dict(moe.named_buffers())
    assert "mega_moe_w13" not in named
    assert "mega_moe_w2" not in named


def test_mega_moe_token_mask_reuses_acl_graph_buffer() -> None:
    moe = _make_mega_moe_layer()
    hidden = torch.zeros(8, moe.hidden)
    graph_mask = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0], dtype=torch.int8)
    with forward_context(
        _forward_ctx(
            is_prefill=False,
            dp_execution_token_counts=(4, 4),
            mega_moe_token_mask=graph_mask,
        )
    ):
        mask = moe._mega_moe_token_mask(hidden)
    assert mask is graph_mask


def test_mega_moe_compact_dp_gather_does_not_need_mask() -> None:
    moe = _make_mega_moe_layer()
    moe.dp_size = 2
    hidden = torch.zeros(4, moe.hidden)
    with forward_context(_forward_ctx(is_prefill=False, dp_execution_token_counts=(3, 1))):
        mask = moe._mega_moe_token_mask(hidden)
    assert mask is None


def test_mega_moe_raises_when_tokens_exceed_comm_cap(monkeypatch) -> None:
    moe = _make_mega_moe_layer()
    moe.dp_size = 1
    moe._mega_moe_num_max_tokens_per_rank = 2
    grouped = MagicMock(return_value=torch.zeros(4, moe.hidden))
    mega = MagicMock()
    monkeypatch.setattr(deepseek_v32.kernels, "grouped_moe", grouped, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "mega_moe", mega, raising=False)
    hidden = torch.zeros(4, moe.hidden)
    with (
        forward_context(_forward_ctx(is_prefill=False)),
        pytest.raises(RuntimeError, match="exceeds the communication cap"),
    ):
        moe._run_routed_experts(hidden, moe._should_use_mega_moe())
    grouped.assert_not_called()
    mega.assert_not_called()


def test_all_decode_dp_uses_mega_moe_without_ep_reduce(monkeypatch) -> None:
    moe = _make_mega_moe_layer()
    moe.dp_size = 2
    grouped = MagicMock()
    mega = MagicMock(return_value=torch.zeros(2, moe.hidden))
    gate = MagicMock(return_value=(torch.ones(2, moe.topk), torch.zeros(2, moe.topk, dtype=torch.int32)))
    ep_reduce = MagicMock()
    monkeypatch.setattr(deepseek_v32.kernels, "grouped_moe", grouped, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "mega_moe", mega, raising=False)
    monkeypatch.setattr(deepseek_v32.kernels, "moe_gate_routing", gate, raising=False)
    monkeypatch.setattr(deepseek_v32.distributed, "all_reduce_", ep_reduce, raising=False)
    hidden = torch.zeros(2, moe.hidden)
    with forward_context(
        _forward_ctx(
            is_prefill=False,
            dp_is_decode=(1, 1),
            dp_execution_token_counts=(1, 1),
        )
    ):
        use_mega_moe = moe._should_use_mega_moe()
        routed = moe._run_routed_experts(hidden, use_mega_moe)
        moe._combine_expert_outputs(routed, torch.zeros_like(routed), use_mega_moe)
    grouped.assert_not_called()
    mega.assert_called_once()
    assert all(len(call.args) < 2 or call.args[1] != "moe_ep" for call in ep_reduce.call_args_list)


def test_standard_glm_streaming_loads_final_quantized_local_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real loaders, TP/EP slicing, packing and release references."""
    import weakref

    from xllm.python.layers.qlinear import QLinear

    monkeypatch.setattr(glm5_2, "_MLA_PROLOG", False)
    format_calls: list[tuple[int, ...]] = []

    def prepare_quant(weight: torch.Tensor) -> torch.Tensor:
        format_calls.append(tuple(weight.shape))
        return weight.t().contiguous()

    monkeypatch.setattr(glm5_2.kernels, "prepare_quant_weight", prepare_quant, raising=False)
    monkeypatch.setattr(glm5_2.kernels, "format_cast_nz", lambda weight: weight, raising=False)
    layout = {"num_hidden_layers": 3, "first_k_dense_replace": 1, "indexer_types": ["full", "shared", "full"]}
    full = Glm52ForCausalLM(_config(**layout, tp_size=1, dp_size=1, world_size=1, ep_size=1))
    for module in full.modules():
        if isinstance(module, QLinear):
            module.resolve_quant(True, quant_format="dynamic")
    checkpoint: dict[str, torch.Tensor] = {}
    for name, tensor in list(full.named_parameters()) + list(full.named_buffers()):
        if tensor.numel() == 0:
            continue
        key = name.replace("._w8a8.", ".")
        value = torch.ones_like(tensor) if not key.endswith(("weight_offset", ".bias")) else torch.zeros_like(tensor)
        if ".gate_up_proj." in key:
            gate, up = value.chunk(2, dim=0)
            checkpoint[key.replace("gate_up_proj", "gate_proj")] = gate
            checkpoint[key.replace("gate_up_proj", "up_proj")] = up
        elif key.endswith("mlp.e_score_correction_bias"):
            checkpoint[key.replace("mlp.e_score", "mlp.gate.e_score")] = value
        else:
            checkpoint[key] = value
    for layer_id in (1, 2):
        for expert_id in range(8):
            prefix = f"model.layers.{layer_id}.mlp.experts.{expert_id}."
            for proj, shape in (("gate_proj", (8, 16)), ("up_proj", (8, 16)), ("down_proj", (16, 8))):
                checkpoint[prefix + proj + ".weight"] = torch.full(shape, expert_id + 1, dtype=torch.int8)
                checkpoint[prefix + proj + ".weight_scale"] = torch.ones(shape[0], 1)
                checkpoint[prefix + proj + ".weight_offset"] = torch.zeros(shape[0], 1)

    class StateDict:
        def __init__(self) -> None:
            self.loaded: list[str] = []

        def has(self, name: str) -> bool:
            return name in checkpoint

        def get_tensor(self, name: str) -> torch.Tensor:
            self.loaded.append(name)
            return checkpoint[name]

    class Storage:
        def __init__(self) -> None:
            self.layers: dict[int, list[torch.Tensor]] = {}
            self.old_references: list[weakref.ReferenceType] = []

        def append_layer(self, layer_id: int, weights: list[torch.Tensor]) -> None:
            assert all(tensor.numel() > 0 for tensor in weights)
            assert all(reference() is None for reference in self.old_references)
            self.layers[layer_id] = [tensor.clone() for tensor in weights]
            if layer_id > 0:
                layer = streamed.model.layers[layer_id]
                self.old_references = [
                    weakref.ref(layer.input_layernorm.weight),
                    weakref.ref(layer.self_attn.q_a_proj._w8a8.weight),
                    weakref.ref(layer.self_attn.q_a_proj._w8a8.weight_scale),
                ]

        def layer_weights(self, layer_id: int) -> list[torch.Tensor]:
            return self.layers[layer_id]

    state = StateDict()
    resident = Glm52ForCausalLM(_config(**layout, ep_rank=2))
    resident.load_weights([state], tp_rank=0, tp_size=2)
    format_count = len(format_calls)
    storage = Storage()
    streamed = Glm52ForCausalLM(
        _config(
            **layout,
            ep_rank=2,
            weight_streaming_active=True,
            weight_streaming_storage=storage,
            weight_streaming_resident_prefix_layers=1,
        )
    )
    state.loaded.clear()
    streamed.load_weights([state], tp_rank=0, tp_size=2)
    assert all(reference() is None for reference in storage.old_references)
    assert len(format_calls) == 2 * format_count
    expert_keys = [name for name in state.loaded if ".mlp.experts." in name]
    assert expert_keys and all(".experts.4." in name or ".experts.5." in name for name in expert_keys)
    assert not streamed.model.layers[0].input_layernorm.weight.is_meta
    for layer in streamed.model.layers[1:]:
        assert all(tensor.is_meta for tensor in layer.weight_binding().tensors())
        assert layer.self_attn._prolog_weight_dq.is_meta
        assert not layer.mlp.mega_moe_context.is_meta
    streamed.bind_streamed_weights()
    assert len(format_calls) == 2 * format_count  # Binding must never repack.
    assert streamed.model._weight_storage is None
    for layer_id, (actual, expected) in enumerate(zip(streamed.model.layers, resident.model.layers)):
        for tensor, reference in zip(
            actual.weight_binding().tensors(), expected.weight_binding().tensors(), strict=True
        ):
            torch.testing.assert_close(tensor, reference)
        assert actual.self_attn._prolog_weight_dq is actual.self_attn.q_a_proj._w8a8.weight
        assert actual.self_attn._prolog_scale_dq.data_ptr() == actual.self_attn.q_a_proj._w8a8.weight_scale.data_ptr()
        if layer_id > 0:
            assert actual.weight_binding().tensors()[0].data_ptr() == storage.layers[layer_id][0].data_ptr()


def test_glm_weights_are_ready_before_norm_and_cache_waits_stay_in_attention() -> None:
    from xllm.python.model_executor.forward_context import wait_for_layer_cache

    model = Glm52ForCausalLM(_config()).model
    layer = model.layers[0]
    layer.weight_streaming_active = True
    calls: list[str] = []

    def norm(hidden: torch.Tensor, residual: torch.Tensor | None = None) -> object:
        calls.append("norm")
        return hidden if residual is None else (hidden, residual)

    def attention(hidden: torch.Tensor, *args: object) -> tuple[torch.Tensor, torch.Tensor]:
        wait_for_layer_cache(0)
        calls.append("attention")
        return hidden, torch.zeros(1, dtype=torch.int32)

    layer.input_layernorm.forward = norm
    layer.self_attn.forward = attention
    layer.post_attention_layernorm.forward = lambda hidden, residual: (hidden, residual)
    layer.mlp.forward = lambda hidden: hidden
    model.norm.forward = lambda hidden, residual: (hidden, residual)
    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=SimpleNamespace(),
        layer_caches=[],
        weight_stream_synchronizer=SimpleNamespace(
            wait_layer=lambda layer_id: calls.append("weights"),
            record_layer=lambda layer_id: calls.append("consumed"),
        ),
        layer_load_context=SimpleNamespace(synchronize_layer=lambda layer_id: calls.append("cache")),
        layer_synchronizer=SimpleNamespace(record_event=MagicMock(return_value=True)),
    )
    with forward_context(context):
        model(torch.tensor([1]), torch.tensor([0]))
    assert calls == ["weights", "norm", "cache", "attention", "consumed"]
    context.layer_synchronizer.record_event.assert_called_once_with(0)


def test_glm_streaming_rejects_static_checkpoint_before_loading() -> None:
    storage = SimpleNamespace(append_layer=MagicMock())
    model = Glm52ForCausalLM(_config(weight_streaming_active=True, weight_streaming_storage=storage))
    with pytest.raises(ValueError, match="standard GLM5.3 dynamic W8A8"):
        model.load_weights([], tp_rank=0, tp_size=2)
    storage.append_layer.assert_not_called()
