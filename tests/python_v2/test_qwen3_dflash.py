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

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xllm.python_v2.platforms.npu.models.qwen3 import Qwen3Model
from xllm.python_v2.platforms.npu.models.speculative.dflash import DFlashContextProjection
from xllm.python_v2.platforms.npu.models.speculative.qwen3_dflash import (
    DFlashQwen3Config,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from xllm.python_v2.platforms.npu.ops import cache, linear, normalization
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed


def _config_dict(**overrides: object) -> dict:
    values = {
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 16,
        "vocab_size": 8,
        "draft_vocab_size": 8,
        "tp_size": 1,
        "tp_rank": 0,
        "dp_size": 1,
        "dp_rank": 0,
        "dtype": "float32",
        "device": "cpu",
    }
    values.update(overrides)
    return values


def _config(**overrides: object) -> DFlashQwen3Config:
    config = DFlashQwen3Config.from_dict(_config_dict(**overrides))
    config.validate()
    return config


class _StateDict:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def has(self, name: str) -> bool:
        return name in self._tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


def test_top_level_and_nested_rope_config_formats_are_supported() -> None:
    top_level_rope = _config(model_type="qwen3", rope_theta=10000.0)
    nested_rope = _config(
        model_type="qwen3",
        rope_theta=None,
        rope_parameters={"rope_theta": 1e7},
    )

    assert top_level_rope.rope_theta == 10000.0
    assert nested_rope.rope_theta == 1e7


def test_dflash_backbone_entrypoints_unwrap_hidden_states() -> None:
    from xllm.python_v2.platforms.musa.models.speculative.qwen3_dflash import (
        DFlashQwen3ForCausalLM as DraftModel,
    )

    hidden = torch.ones(2, 4)

    class TupleBackbone(torch.nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            input_embedding: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return hidden, torch.zeros_like(hidden)

    draft = DraftModel(_config_dict())
    draft.model.backbone = TupleBackbone()
    input_ids = torch.tensor([1, 2])
    positions = torch.tensor([0, 1])
    for run in (draft.run_backbone, draft.model.run_backbone, draft.model):
        torch.testing.assert_close(run(input_ids, positions, None), hidden)


def test_dflash_config_accepts_nested_text_config() -> None:
    config = DFlashQwen3Config.from_dict(
        {
            "model_type": "DFlashDraftModel",
            "draft_query_width": 4,
            "text_config": {
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "intermediate_size": 8,
                "vocab_size": 8,
                "draft_vocab_size": 8,
            },
        }
    )

    assert config.hidden_size == 4
    assert config.n_layers == 1
    assert config.draft_vocab_size == 8


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dp_size": 2, "world_size": 1}, "world_size must equal"),
        ({"dp_size": 2, "dp_rank": 2, "world_size": 2}, "dp_rank must be"),
        ({"tp_rank": 1}, "tp_rank must be"),
        ({"cp_size": 2, "world_size": 4}, "world_size must equal"),
        ({"cp_size": 0}, "parallel sizes must be positive"),
    ],
)
def test_config_rejects_invalid_parallel_settings(
    overrides: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_config_accepts_context_parallel_world_size() -> None:
    config = _config(dp_size=2, cp_size=2, world_size=4)

    assert config.cp_size == 2


def test_config_defaults_world_size_with_cp_dimension() -> None:
    config = _config(dp_size=2, cp_size=2)

    assert config.world_size == 4


def test_config_rejects_reduced_draft_vocabulary() -> None:
    with pytest.raises(ValueError, match="reduced-vocabulary"):
        _config(draft_vocab_size=4)


def test_config_rejects_aux_hidden_capture() -> None:
    with pytest.raises(ValueError, match="does not support layers_to_capture"):
        _config(layers_to_capture=[0])


def test_draft_attention_is_non_causal() -> None:
    model = DFlashQwen3Model(_config(), torch.float32, torch.device("cpu"))

    assert isinstance(model.backbone, Qwen3Model)
    assert model.embed_tokens is None
    assert not model.layers[0].self_attn.causal


def test_context_projection_uses_tensor_parallel_output_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projection = DFlashContextProjection(
        out_features=4,
        tp_size=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    weight = torch.arange(12, dtype=torch.float32).view(4, 3)
    hidden = torch.tensor([[1.0, 2.0, 3.0]])
    rank_zero_output = torch.nn.functional.linear(hidden, weight[:2])
    all_gather = Mock(
        side_effect=lambda local_output, **_: torch.cat(
            (rank_zero_output, local_output),
            dim=-1,
        )
    )
    monkeypatch.setattr(distributed, "all_gather", all_gather, raising=False)

    projection.load_weight(weight, tp_rank=1)
    output = projection(hidden)

    torch.testing.assert_close(projection.weight, weight[2:])
    torch.testing.assert_close(output, torch.nn.functional.linear(hidden, weight))
    all_gather.assert_called_once()
    torch.testing.assert_close(
        all_gather.call_args.args[0],
        torch.nn.functional.linear(hidden, weight[2:]),
    )
    assert all_gather.call_args.kwargs == {"dim": -1, "world_size": 2}


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_context_projection_writes_each_layer_cache(
    monkeypatch: pytest.MonkeyPatch,
    position_dtype: torch.dtype,
) -> None:
    config = _config()
    model = DFlashQwen3Model(config, torch.float32, torch.device("cpu"))
    attention = model.layers[0].self_attn
    with torch.no_grad():
        model.fc.load_weight(torch.eye(config.hidden_size), tp_rank=0)
        model.hidden_norm.weight.fill_(1.0)
        attention.qkv_proj.weight.zero_()
        attention.qkv_proj.weight[attention.q_size : attention.q_size + attention.kv_size].copy_(
            torch.eye(config.hidden_size)
        )
        attention.qkv_proj.weight[attention.q_size + attention.kv_size :].copy_(2.0 * torch.eye(config.hidden_size))
        attention.k_norm.weight.fill_(1.0)
        model._build_context_kv_buffers()
    monkeypatch.setattr(
        normalization,
        "rms_norm",
        lambda hidden, weight, eps: (
            hidden * torch.rsqrt(hidden.float().pow(2).mean(dim=-1, keepdim=True) + eps) * weight
        ),
        raising=False,
    )
    reshape_paged_cache = Mock()
    monkeypatch.setattr(
        cache,
        "reshape_paged_cache",
        reshape_paged_cache,
        raising=False,
    )
    synchronizer = Mock()
    key_cache = torch.empty(1, 1, 1, config.head_dim)
    value_cache = torch.empty_like(key_cache)
    target_hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    projected = model.write_context_kv(
        target_hidden,
        torch.tensor([0], dtype=position_dtype),
        torch.tensor([0], dtype=torch.int32),
        [(key_cache, value_cache, None, None, None)],
        synchronizer,
    )

    reshape_paged_cache.assert_called_once()
    call_args = reshape_paged_cache.call_args.args
    torch.testing.assert_close(
        call_args[2],
        2.0 * projected.view(1, 1, config.head_dim),
    )
    assert call_args[3] is key_cache
    assert call_args[4] is value_cache
    synchronizer.record_event.assert_called_once_with(0)


def test_context_projection_rejects_mrope_positions() -> None:
    model = DFlashQwen3Model(_config(), torch.float32, torch.device("cpu"))

    with pytest.raises(ValueError, match="token-aligned 1-D"):
        model.write_context_kv(
            torch.zeros(2, 4),
            torch.zeros(3, 2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            [],
            None,
        )


def test_context_projection_rejects_position_count_mismatch() -> None:
    model = DFlashQwen3Model(_config(), torch.float32, torch.device("cpu"))

    with pytest.raises(ValueError, match="position/hidden count mismatch"):
        model.write_context_kv(
            torch.zeros(2, 4),
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            [],
            None,
        )


def test_context_projection_rejects_float_positions() -> None:
    model = DFlashQwen3Model(_config(), torch.float32, torch.device("cpu"))

    with pytest.raises(ValueError, match="int32 or int64"):
        model.write_context_kv(
            torch.zeros(2, 4),
            torch.zeros(2, dtype=torch.float32),
            torch.zeros(2, dtype=torch.int32),
            [],
            None,
        )


def _checkpoint_tensors() -> dict[str, torch.Tensor]:
    return {
        "fc.weight": torch.ones(4, 8),
        "hidden_norm.weight": torch.ones(4),
        "layers.0.input_layernorm.weight": torch.ones(4),
        "layers.0.post_attention_layernorm.weight": torch.ones(4),
        "layers.0.self_attn.q_norm.weight": torch.ones(4),
        "layers.0.self_attn.k_norm.weight": torch.ones(4),
        "layers.0.self_attn.q_proj.weight": torch.full((4, 4), 1.0),
        "layers.0.self_attn.k_proj.weight": torch.full((4, 4), 2.0),
        "layers.0.self_attn.v_proj.weight": torch.full((4, 4), 3.0),
        "layers.0.self_attn.o_proj.weight": torch.full((4, 4), 4.0),
        "layers.0.mlp.gate_proj.weight": torch.full((8, 4), 5.0),
        "layers.0.mlp.up_proj.weight": torch.full((8, 4), 6.0),
        "layers.0.mlp.down_proj.weight": torch.full((4, 8), 7.0),
        "norm.weight": torch.ones(4),
    }


def test_checkpoint_weight_names_load_into_fused_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare_row_parallel_weight = Mock(side_effect=lambda weight: (weight, False))
    monkeypatch.setattr(
        linear,
        "prepare_row_parallel_weight",
        prepare_row_parallel_weight,
        raising=False,
    )
    model = DFlashQwen3ForCausalLM(_config_dict())
    tensors = _checkpoint_tensors()

    model.load_weights([_StateDict(tensors)], tp_rank=0, tp_size=1)

    qkv_weight = model.model.layers[0].self_attn.qkv_proj.weight
    torch.testing.assert_close(
        qkv_weight[:4],
        tensors["layers.0.self_attn.q_proj.weight"],
    )
    torch.testing.assert_close(
        qkv_weight[4:8],
        tensors["layers.0.self_attn.k_proj.weight"],
    )
    torch.testing.assert_close(
        qkv_weight[8:12],
        tensors["layers.0.self_attn.v_proj.weight"],
    )
    assert model.model._fused_kv_weight.shape == (8, 4)
    assert model.model.fc.weight.shape == (4, 8)
    assert model.model.embed_tokens is None
    assert model.get_lm_head() is None
    assert prepare_row_parallel_weight.call_count == 2


def test_dflash_mixed_windows_preserve_layer_attention() -> None:
    values = _config_dict(
        num_hidden_layers=2,
        sliding_window=8,
        use_sliding_window=True,
        layer_types=["sliding_attention", "full_attention"],
    )
    cfg = DFlashQwen3Config.from_dict(values)
    cfg.validate()
    model = DFlashQwen3Model(cfg, torch.float32, torch.device("cpu"))
    sliding, full = (layer.self_attn for layer in model.layers)
    assert sliding.causal and sliding.attention_window == (7, 0)
    assert not full.causal and full.attention_window is None


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({}, "use_sliding_window=true"),
        ({"use_sliding_window": False}, "use_sliding_window=true"),
    ],
)
def test_dflash_sliding_rejects_disabled_configuration(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(layer_types=["sliding_attention"], sliding_window=8, **overrides)


def test_sliding_draft_accepts_target_context_parallelism() -> None:
    config = _config(
        cp_size=2, world_size=2, use_sliding_window=True, sliding_window=8, layer_types=["sliding_attention"]
    )
    assert config.cp_size == 2
    assert config.layer_types == ("sliding_attention",)


def test_qwen3_initialization_loads_its_own_checkpoint() -> None:
    tensors = _checkpoint_tensors()
    tensors["embed_tokens.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4)
    weights = {"model." + name: value for name, value in tensors.items()}
    model = Qwen3Model(_config(), torch.float32, torch.device("cpu"), state_dicts=[weights])
    torch.testing.assert_close(model.embed_tokens.weight, tensors["embed_tokens.weight"])
    torch.testing.assert_close(
        model.layers[0].self_attn.qkv_proj.weight,
        torch.cat(
            [
                tensors["layers.0.self_attn.q_proj.weight"],
                tensors["layers.0.self_attn.k_proj.weight"],
                tensors["layers.0.self_attn.v_proj.weight"],
            ]
        ),
    )
    torch.testing.assert_close(model.layers[0].mlp.down_proj.weight, tensors["layers.0.mlp.down_proj.weight"])
    torch.testing.assert_close(model.norm.weight, tensors["norm.weight"])


def test_dflash_initialization_applies_its_tp_layout_and_owns_vocabulary() -> None:
    tensors = _checkpoint_tensors()
    attention = "layers.0.self_attn."
    tensors[attention + "q_proj.weight"] = torch.arange(16, dtype=torch.float32).view(4, 4)
    tensors[attention + "k_proj.weight"] = torch.arange(8, dtype=torch.float32).view(2, 4) + 100
    tensors[attention + "v_proj.weight"] = torch.arange(8, dtype=torch.float32).view(2, 4) + 200
    tensors[attention + "q_norm.weight"] = torch.ones(2)
    tensors[attention + "k_norm.weight"] = torch.ones(2)
    tensors[attention + "q_proj.bias"] = torch.arange(4, dtype=torch.float32)
    tensors[attention + "k_proj.bias"] = torch.arange(2, dtype=torch.float32) + 10
    tensors[attention + "v_proj.bias"] = torch.arange(2, dtype=torch.float32) + 20
    tensors[attention + "o_proj.bias"] = torch.arange(4, dtype=torch.float32) + 30
    tensors[attention + "o_proj.weight"] = torch.arange(16, dtype=torch.float32).view(4, 4)
    tensors["layers.0.mlp.down_proj.weight"] = torch.arange(32, dtype=torch.float32).view(4, 8)
    tensors["embed_tokens.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4)
    tensors["lm_head.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4) + 50
    weights = _StateDict({"model." + name: value for name, value in tensors.items()})
    model = DFlashQwen3ForCausalLM(
        _config_dict(num_attention_heads=2, head_dim=2, tp_size=2, tp_rank=1, world_size=2, attention_bias=True),
        state_dicts=[weights],
    )
    layer = model.model.layers[0]
    # Q is partitioned; the single K/V head is replicated across both TP ranks.
    torch.testing.assert_close(
        layer.self_attn.qkv_proj.weight,
        torch.cat(
            [
                tensors[attention + "q_proj.weight"][2:],
                tensors[attention + "k_proj.weight"],
                tensors[attention + "v_proj.weight"],
            ]
        ),
    )
    torch.testing.assert_close(
        layer.self_attn.qkv_proj.bias,
        torch.cat(
            [
                tensors[attention + "q_proj.bias"][2:],
                tensors[attention + "k_proj.bias"],
                tensors[attention + "v_proj.bias"],
            ]
        ),
    )
    torch.testing.assert_close(layer.self_attn.o_proj.weight, tensors[attention + "o_proj.weight"][:, 2:])
    torch.testing.assert_close(layer.self_attn.o_proj.bias, tensors[attention + "o_proj.bias"])
    torch.testing.assert_close(
        layer.mlp.gate_up_proj.weight,
        torch.cat([tensors["layers.0.mlp.gate_proj.weight"][4:], tensors["layers.0.mlp.up_proj.weight"][4:]]),
    )
    torch.testing.assert_close(layer.mlp.down_proj.weight, tensors["layers.0.mlp.down_proj.weight"][:, 4:])
    torch.testing.assert_close(model.model.fc.weight, tensors["fc.weight"][2:])
    torch.testing.assert_close(model.model.embed_tokens.weight, tensors["embed_tokens.weight"][:, 2:])
    torch.testing.assert_close(model.get_lm_head().weight, tensors["lm_head.weight"][4:])
    assert model.model._fused_kv_weight.shape == (4, 4)


def test_dflash_reference_adaptation_fills_missing_vocab_without_mutating_checkpoint(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    tensors = _checkpoint_tensors()
    original_fc = tensors["fc.weight"].clone()
    model = DFlashQwen3ForCausalLM(_config_dict(), state_dicts=[tensors])
    rotation = torch.tensor([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 0.0]])
    embedding = torch.arange(32, dtype=torch.float32).view(8, 4)
    (tmp_path / "optional").mkdir()
    (tmp_path / "config.json").write_text('{"tie_word_embeddings": true}')
    save_file({"global_rotation": rotation}, str(tmp_path / "optional/quarot.safetensors"))
    save_file({"model.embed_tokens.weight": embedding}, str(tmp_path / "model.safetensors"))
    model.adapt_weights_for_reference_model(str(tmp_path))
    expected = embedding @ rotation.T
    torch.testing.assert_close(model.model.embed_tokens.weight, expected)
    torch.testing.assert_close(model.get_lm_head().weight, expected)
    torch.testing.assert_close(model.model.fc.weight, (original_fc.reshape(-1, 4) @ rotation).reshape_as(original_fc))
    torch.testing.assert_close(tensors["fc.weight"], original_fc)


def test_real_model_owns_vocabulary_and_facade_observes_shared_weights() -> None:
    tensors = _checkpoint_tensors()
    tensors["embed_tokens.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4)
    tensors["lm_head.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4) + 1
    config = _config_dict()
    real = DFlashQwen3Model.from_config(config, state_dicts=[tensors])
    hidden = torch.ones(2, 4)
    expected = torch.nn.functional.linear(hidden, tensors["lm_head.weight"])
    torch.testing.assert_close(real.compute_logits(hidden, None), expected)
    torch.testing.assert_close(real.get_token_embedding().weight, tensors["embed_tokens.weight"])

    facade = DFlashQwen3ForCausalLM(config)
    facade.load_weights([tensors])
    torch.testing.assert_close(facade.compute_logits(hidden, None), expected)
    assert facade.get_lm_head() is facade.model.get_lm_head()
    receiver = DFlashQwen3ForCausalLM(config, state_dicts=[_checkpoint_tensors()])
    receiver.share_weights_from(facade)
    assert receiver.model.lm_head is facade.model.lm_head
    assert receiver.model.embed_tokens is facade.model.embed_tokens
    with torch.no_grad():
        facade.model.lm_head.weight.fill_(2)
    torch.testing.assert_close(receiver.compute_logits(hidden, None), torch.full((2, 8), 8.0))
    # Borrowing must not replace draft-owned modules with another reference's weights.
    receiver.share_weights_from(DFlashQwen3ForCausalLM(config, state_dicts=[tensors]))
    assert receiver.get_lm_head() is facade.get_lm_head()


def test_dflash_facade_exposes_vocabulary_sharing_contract() -> None:
    tensors = _checkpoint_tensors()
    reference = DFlashQwen3ForCausalLM(_config_dict(), state_dicts=[tensors])
    draft = DFlashQwen3ForCausalLM(_config_dict())
    draft.share_lm_head(reference)
    draft.share_embed_tokens(reference)
    assert draft.get_lm_head() is reference.get_lm_head()
    assert draft.get_token_embedding() is reference.get_token_embedding()


def test_backbone_reload_preserves_borrowed_draft_vocabulary() -> None:
    tensors = _checkpoint_tensors()
    reference_weights = _checkpoint_tensors()
    reference_weights["embed_tokens.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4)
    reference_weights["lm_head.weight"] = torch.arange(32, dtype=torch.float32).view(8, 4) + 10
    reference = DFlashQwen3ForCausalLM(_config_dict(), state_dicts=[reference_weights])
    draft = DFlashQwen3ForCausalLM(_config_dict(), state_dicts=[tensors])
    draft.share_weights_from(reference)
    tensors["layers.0.self_attn.q_proj.weight"] = torch.full((4, 4), 9.0)
    # The Qwen3 backbone loader must not demand embed_tokens.weight from this draft checkpoint.
    draft.load_weights([tensors])
    torch.testing.assert_close(draft.model.layers[0].self_attn.qkv_proj.weight[:4], torch.full((4, 4), 9.0))
    assert draft.get_token_embedding() is reference.get_token_embedding()
    assert draft.get_lm_head() is reference.get_lm_head()
    torch.testing.assert_close(reference.get_token_embedding().weight, reference_weights["embed_tokens.weight"])
