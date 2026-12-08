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

"""Regression coverage for GLM vision frequencies and single-round arithmetic."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from xllm.python.models.glm5_next import Glm5NextConfig, Glm5NextMLP
from xllm.python.models.glm5_next_vl import (
    Glm5NextVisionConfig,
    Glm5NextVisionModel,
    Glm5NextVLModel,
    VisionBlock,
    VisionRMSNorm,
    VisionRotaryEmbedding,
    VisionRowParallelLinear,
)


def _rotation_config(model_path: Path, dtype: str = "bfloat16") -> dict:
    return {
        "model_path": str(model_path),
        "device": "cpu",
        "dtype": dtype,
        "hidden_size": 4,
        "vocab_size": 8,
        "num_hidden_layers": 0,
        "vision_config": {
            "depth": 0,
            "hidden_size": 4,
            "num_heads": 1,
            "out_hidden_size": 4,
            "projection_intermediate_size": 8,
            "patch_size": 2,
        },
    }


def _rotation_description() -> dict:
    return {
        "is_rot_used": True,
        "optional": {"quarot": {"rotation_map": {"global_rotation": "optional/quarot.safetensors"}}},
    }


def _write_rotation_checkpoint(path: Path, description: dict, rotation: torch.Tensor) -> None:
    (path / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
    (path / "optional").mkdir(exist_ok=True)
    # A decoy root tensor must never substitute for optional global_rotation.
    save_file({"rot.weight": torch.eye(4)}, path / "rot.safetensors")
    save_file({"global_rotation": rotation}, path / "optional/quarot.safetensors")


@pytest.mark.parametrize("export_kind", ["no_description", "not_rotated", "integrated"])
def test_vision_connector_preserves_unrotated_and_exported_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export_kind: str
) -> None:
    description = _rotation_description()
    if export_kind == "not_rotated":
        description["is_rot_used"] = False
    elif export_kind == "integrated":
        names = [
            "patch_embed.proj.weight",
            "patch_embed.proj.bias",
            "post_layernorm.weight",
            "downsample.weight",
            "downsample.bias",
            "merger.proj.weight",
            "merger.post_projection_norm.weight",
            "merger.post_projection_norm.bias",
            "merger.gate_proj.weight",
            "merger.up_proj.weight",
            "merger.down_proj.weight",
        ]
        description.update({"model.visual." + name: "FLOAT" for name in names})
    # No mapped file: these paths must not try to load or apply Q.
    if export_kind != "no_description":
        (tmp_path / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
    model = Glm5NextVLModel(_rotation_config(tmp_path))
    features = torch.tensor([[1, 2, 3, 4]], dtype=torch.bfloat16)
    monkeypatch.setattr(model.vision_model, "forward", lambda *args: SimpleNamespace(pooler_output=features))
    assert model.encode(torch.empty(0), torch.empty((0, 3), dtype=torch.int64)) is features
    assert model._vision_output_rotation is None


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_separate_vision_connector_rotates_once_in_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    rotation = torch.tensor([[0.8, -0.6, 0, 0], [0.6, 0.8, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
    _write_rotation_checkpoint(tmp_path, _rotation_description(), rotation)
    model = Glm5NextVLModel(_rotation_config(tmp_path, dtype))
    assert model._vision_output_rotation.dtype == torch.float32
    torch.testing.assert_close(model._vision_output_rotation, rotation, rtol=0, atol=0)
    assert "_vision_output_rotation" not in model.state_dict()
    features = torch.randn(32, 4, generator=torch.Generator().manual_seed(42)).to(model.dtype)
    original = features.clone()
    expected = (features.float() @ rotation).to(features.dtype)
    assert not torch.equal(expected, (features.float() @ rotation.T).to(features.dtype))
    if dtype == "bfloat16":
        assert not torch.equal(expected, features @ rotation.bfloat16())
    calls = []

    def _vision_forward(pixels: torch.Tensor, grid: torch.Tensor) -> SimpleNamespace:
        calls.append(pixels.dtype)
        return SimpleNamespace(pooler_output=features)

    monkeypatch.setattr(model.vision_model, "forward", _vision_forward)
    for _ in range(2):
        actual = model.encode(torch.empty(0, dtype=torch.float64), torch.empty((0, 3), dtype=torch.int64))
        assert actual.dtype == features.dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [model.dtype, model.dtype]
    torch.testing.assert_close(features, original, rtol=0, atol=0)
    with torch.no_grad():
        weight = model.model.embed_tokens.weight
        weight.copy_(torch.arange(weight.numel()).reshape_as(weight))
    prepared = model.prepare_multimodal_inputs(
        torch.tensor([0, 1, 2]),
        {"image|embedding": expected[:1], "image|mask": torch.tensor([False, True, False])},
    )
    torch.testing.assert_close(prepared.inputs_embeds[1], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(prepared.inputs_embeds[[0, 2]], model.model.embed_tokens(torch.tensor([0, 2])))
    features = torch.empty(0, 4, dtype=model.dtype)
    assert model.encode(torch.empty(0), torch.empty((0, 3), dtype=torch.int64)).shape == (0, 4)
    features = torch.empty(1, 3, dtype=model.dtype)
    with pytest.raises(ValueError, match="feature width"):
        model.encode(torch.empty(0), torch.empty((0, 3), dtype=torch.int64))


@pytest.mark.parametrize(
    "invalid_kind, message",
    [
        ("partial_visual", "complete FLOAT"),
        ("missing_map", "rotation_map.global_rotation"),
        ("missing_file", "No such file"),
        ("wrong_key", "must contain global_rotation"),
        ("wrong_shape", "must have shape"),
        ("nonfinite", "finite floating-point"),
        ("integer", "finite floating-point"),
    ],
)
def test_separate_vision_connector_rejects_ambiguous_or_invalid_metadata(
    tmp_path: Path, invalid_kind: str, message: str
) -> None:
    description = _rotation_description()
    rotation = torch.eye(4)
    if invalid_kind == "partial_visual":
        description["model.visual.merger.down_proj.weight"] = "FLOAT"
    elif invalid_kind == "missing_map":
        description["optional"] = {}
    elif invalid_kind == "missing_file":
        description["optional"]["quarot"]["rotation_map"]["global_rotation"] = "missing.safetensors"
    elif invalid_kind == "wrong_shape":
        rotation = torch.eye(3)
    elif invalid_kind == "nonfinite":
        rotation[0, 0] = float("nan")
    elif invalid_kind == "integer":
        rotation = rotation.long()
    _write_rotation_checkpoint(tmp_path, description, rotation)
    if invalid_kind == "wrong_key":
        save_file({"rot.weight": torch.eye(4)}, tmp_path / "optional/quarot.safetensors")
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        Glm5NextVLModel(_rotation_config(tmp_path))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vision_frequencies_survive_model_dtype_conversion(dtype: torch.dtype) -> None:
    layer = VisionRotaryEmbedding(32)
    expected = layer.inv_freq.clone()
    parent = nn.Sequential(layer).to(dtype=dtype)
    assert layer.inv_freq.dtype == torch.float32
    torch.testing.assert_close(layer.inv_freq, expected, rtol=0, atol=0)
    positions = torch.tensor([[1023, 997], [47, 31]])
    expected_angles = (positions.unsqueeze(-1) * expected).flatten(1)
    torch.testing.assert_close(layer(positions), expected_angles, rtol=0, atol=0)
    parent.float().to(dtype=dtype)
    torch.testing.assert_close(layer.inv_freq, expected, rtol=0, atol=0)


def test_vision_rms_norm_rounds_after_weight_scaling() -> None:
    generator = torch.Generator().manual_seed(42)
    value = torch.randn(32, 64, generator=generator).bfloat16()
    layer = VisionRMSNorm(64).bfloat16()
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(0.5, 1.5, 64).bfloat16())
    normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + layer.variance_epsilon)
    expected = (normalized * layer.weight.float()).to(value.dtype)
    old_result = normalized.to(value.dtype) * layer.weight
    assert not torch.equal(old_result, expected)
    torch.testing.assert_close(layer(value), expected, rtol=0, atol=0)


@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_vision_residual_norm_uses_unrounded_sum(eps: float, monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import kernels

    def _add_norm(
        value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = value.float() + residual.float()
        normalized = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
        return (normalized * weight.float()).to(value.dtype), total.to(value.dtype)

    monkeypatch.setattr(kernels, "fused_add_rms_norm", _add_norm, raising=False)
    cfg = Glm5NextVisionConfig(hidden_size=32, num_heads=4, intermediate_size=64, rms_norm_eps=eps)
    block = VisionBlock(cfg).bfloat16()
    assert block.norm1.variance_epsilon == block.norm2.variance_epsilon == eps
    generator = torch.Generator().manual_seed(17)
    value = torch.randn(16, 32, generator=generator).bfloat16()
    attention = torch.randn(16, 32, generator=generator).bfloat16()
    monkeypatch.setattr(block.attn, "forward", lambda *args, **kwargs: attention)
    monkeypatch.setattr(block.mlp, "forward", lambda tensor: tensor)
    output = block(value, torch.tensor([0, 16]), (torch.empty(0), torch.empty(0)))
    normalized, residual = _add_norm(value, attention, block.norm2.weight, eps)
    torch.testing.assert_close(output, residual + normalized, rtol=0, atol=0)
    rounded_total = (value + attention).float()
    rounded_norm = (rounded_total * torch.rsqrt(rounded_total.square().mean(-1, keepdim=True) + eps)).bfloat16()
    assert not torch.equal(rounded_norm, normalized)


def test_dense_swiglu_rounds_after_activation_and_multiply() -> None:
    cfg = Glm5NextConfig(hidden_size=8, tp_size=1)
    layer = Glm5NextMLP(cfg, intermediate_size=4, dtype=torch.bfloat16, device=torch.device("cpu"))
    layer.gate_up_proj = nn.Identity()
    layer.down_proj = nn.Identity()
    generator = torch.Generator().manual_seed(42)
    value = (torch.randn(64, 8, generator=generator) * 12).bfloat16()
    gate, up = value.chunk(2, -1)
    gate = gate.clamp(max=cfg.swiglu_limit)
    up = up.clamp(min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
    expected = (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()
    old_result = gate * gate.sigmoid() * up
    assert not torch.equal(old_result, expected)
    torch.testing.assert_close(layer(value), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 1])
def test_vision_row_bias_is_added_before_reduction(rank: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import distributed

    layer = VisionRowParallelLinear(2, 2, 2, tp_rank=rank, bias=True).bfloat16()
    with torch.no_grad():
        layer.weight.fill_(1)
        layer.bias.fill_(0.00390625)
    value = torch.ones(1, 2, dtype=torch.bfloat16)
    partial = torch.nn.functional.linear(value, layer.weight, layer.bias if rank == 0 else None)

    def _all_reduce(output: torch.Tensor) -> None:
        torch.testing.assert_close(output, partial, rtol=0, atol=0)
        output.add_(0.5)

    monkeypatch.setattr(distributed, "tp_all_reduce", _all_reduce, raising=False)
    torch.testing.assert_close(layer(value), partial + 0.5, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 1])
def test_vision_loader_packs_each_gate_up_shard(rank: int) -> None:
    cfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        out_hidden_size=16,
        projection_intermediate_size=32,
        tp_size=2,
        tp_rank=rank,
    )
    full_cfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        out_hidden_size=16,
        projection_intermediate_size=32,
    )
    full_model = Glm5NextVisionModel(full_cfg, dtype=torch.float32, device=torch.device("cpu"))
    weights: dict[str, torch.Tensor] = {}
    for name, parameter in full_model.named_parameters():
        tensor = torch.arange(parameter.numel(), dtype=torch.float32).reshape(parameter.shape)
        if "gate_up_proj" in name:
            gate, up = tensor.chunk(2, dim=0)
            weights[name.replace("gate_up_proj", "gate_proj")] = gate
            weights[name.replace("gate_up_proj", "up_proj")] = up + 10000
        else:
            weights[name] = tensor

    class _StateDict:
        def has(self, name: str) -> bool:
            return name.removeprefix("model.visual.") in weights

        def get_tensor(self, name: str) -> torch.Tensor:
            return weights[name.removeprefix("model.visual.")]

    model = Glm5NextVisionModel(cfg, dtype=torch.float32, device=torch.device("cpu"))
    model.load_weights([_StateDict()])
    for prefix in ["blocks.0.mlp", "merger"]:
        for suffix in ["weight", "bias"]:
            gate_name = f"{prefix}.gate_proj.{suffix}"
            if gate_name not in weights:
                continue
            expected = torch.cat(
                [
                    weights[gate_name].chunk(2, dim=0)[rank],
                    weights[f"{prefix}.up_proj.{suffix}"].chunk(2, dim=0)[rank],
                ]
            )
            actual = model.get_parameter(f"{prefix}.gate_up_proj.{suffix}")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        model.merger.proj.weight,
        weights["merger.proj.weight"].chunk(2, dim=0)[rank],
        rtol=0,
        atol=0,
    )


def _encoder_dp_config(world_size: int = 1, rank: int = 0, enabled: bool = False) -> dict:
    return {
        "device": "cpu",
        "dtype": "float32",
        "hidden_size": 8,
        "vocab_size": 16,
        "num_hidden_layers": 0,
        "tp_size": world_size,
        "tp_rank": rank,
        "enable_mm_encoder_dp": enabled,
        "vision_config": {
            "depth": 1,
            "hidden_size": 8,
            "num_heads": 2,
            "intermediate_size": 16,
            "out_hidden_size": 8,
            "projection_intermediate_size": 16,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
    }


def test_encoder_dp_replicates_vision_without_changing_text_parallelism() -> None:
    config = _encoder_dp_config(world_size=2, rank=1)
    default_config = {key: value for key, value in config.items() if key != "enable_mm_encoder_dp"}
    default = Glm5NextVLModel(default_config)
    disabled = Glm5NextVLModel(config)
    enabled = Glm5NextVLModel({**config, "enable_mm_encoder_dp": True})
    for model in (default, disabled, enabled):
        assert (model.text_cfg.tp_size, model.text_cfg.tp_rank) == (2, 1)
        assert model.lm_head.weight.shape[0] == 8
    for model in (default, disabled):
        assert (model.vision_cfg.tp_size, model.vision_cfg.tp_rank) == (2, 1)
        assert (model.vision_cfg.encoder_dp_size, model.vision_cfg.encoder_dp_rank) == (1, 0)
    assert (enabled.vision_cfg.tp_size, enabled.vision_cfg.tp_rank) == (1, 0)
    assert (enabled.vision_cfg.encoder_dp_size, enabled.vision_cfg.encoder_dp_rank) == (2, 1)
    assert enabled.vision_model.blocks[0].attn.qkv.weight.shape == (24, 8)
    assert disabled.vision_model.blocks[0].attn.qkv.weight.shape == (12, 8)


def test_default_vision_encode_has_no_extra_grid_host_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Glm5NextVLModel(_encoder_dp_config(world_size=2))
    grids = torch.tensor([[1, 4, 4]])
    features = torch.randn(4, 8)

    def _unexpected_tolist() -> None:
        pytest.fail("default encode must not convert grids to a host list before the tower")

    def _unexpected_bool(tensor: torch.Tensor) -> bool:
        pytest.fail("default encode must not read a device reduction before the tower")

    def _vision_forward(pixels: torch.Tensor, grid_thw: torch.Tensor) -> SimpleNamespace:
        assert pixels.dtype == model.vision_model.dtype
        assert grid_thw is grids
        return SimpleNamespace(pooler_output=features)

    monkeypatch.setattr(grids, "tolist", _unexpected_tolist)
    monkeypatch.setattr(torch.Tensor, "__bool__", _unexpected_bool)
    monkeypatch.setattr(model.vision_model, "forward", _vision_forward)
    assert model.encode(torch.randn(16, 24), grids) is features


@pytest.mark.parametrize("encoder_dp", [False, True])
def test_vision_rejects_invalid_grids_before_patch_embedding_or_collectives(
    monkeypatch: pytest.MonkeyPatch, encoder_dp: bool
) -> None:
    from xllm.python import distributed

    model = Glm5NextVLModel(_encoder_dp_config(world_size=2, enabled=encoder_dp))
    pixels = torch.empty((16, 24), dtype=torch.float64)

    def _unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid grids must fail before patch embedding or collectives")

    monkeypatch.setattr(model.vision_model.patch_embed, "forward", _unexpected_call)
    monkeypatch.setattr(distributed, "tp_all_gather", _unexpected_call, raising=False)
    for grid, message in (
        (torch.tensor([1, 4, 4]), r"\[items, 3\]"),
        (torch.tensor([[1, 4]]), r"\[items, 3\]"),
        (torch.tensor([[0, 4, 4]]), "positive"),
        (torch.tensor([[1, -2, 4]]), "positive"),
        (torch.tensor([[1, 3, 4]]), "spatially divisible"),
        (torch.tensor([[1, 4, 3]]), "spatially divisible"),
    ):
        with pytest.raises(ValueError, match=message):
            model.encode(pixels, grid)


@pytest.mark.parametrize(
    "grids, world_size",
    [
        ([[1, 4, 4]] * 16, 4),
        ([[1, 2, 2], [2, 2, 4], [1, 4, 4]], 4),
        ([[1, 2, 2], [2, 2, 4], [1, 4, 4]], 1),
    ],
)
def test_encoder_dp_preserves_media_order_and_features(
    monkeypatch: pytest.MonkeyPatch, grids: list[list[int]], world_size: int
) -> None:
    """Real tiny towers/checkpoint loads; emulate only the rank collective.

    Sixteen equal-size images exercise round-robin assignment. Unequal image
    and video grids exercise padding, inverse permutation and an idle rank.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from xllm.python import distributed, kernels

    barrier = threading.Barrier(world_size, timeout=30)
    local = threading.local()
    pending: dict[int, torch.Tensor] = {}

    def _all_gather(value: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        # A single-rank encoder must never enter a collective.
        assert world_size == 4 and dim == 0
        pending[local.rank] = value.detach().clone()
        barrier.wait()
        result = torch.cat([pending[rank] for rank in range(world_size)])
        barrier.wait()
        return result

    def _unexpected_reduce(value: torch.Tensor) -> None:
        raise AssertionError("replicated ViT must not perform layer TP reductions")

    def _add_norm(
        value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summed = value + residual
        return kernels.rms_norm(summed, weight, eps), summed

    def _attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        actual_seq_lengths: list[int],
        num_heads: int,
        num_key_value_heads: int,
        scale: float,
    ) -> torch.Tensor:
        assert num_heads == num_key_value_heads == 2
        start = 0
        outputs = []
        for end in actual_seq_lengths:
            q, k, v = [tensor[start:end].transpose(0, 1).unsqueeze(0) for tensor in (query, key, value)]
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)
            outputs.append(output.squeeze(0).transpose(0, 1))
            start = end
        return torch.cat(outputs)

    monkeypatch.setattr(kernels, "packed_infer_attention", _attention, raising=False)
    monkeypatch.setattr(kernels, "fused_add_rms_norm", _add_norm, raising=False)
    monkeypatch.setattr(distributed, "tp_all_gather", _all_gather, raising=False)
    monkeypatch.setattr(distributed, "tp_all_reduce", _unexpected_reduce, raising=False)
    torch.manual_seed(42)
    reference = Glm5NextVLModel(_encoder_dp_config())
    with torch.no_grad():
        for parameter in reference.vision_model.parameters():
            parameter.uniform_(-0.2, 0.2)
    reference._vision_output_rotation = torch.randn(8, 8)
    checkpoint = {}
    for name, parameter in reference.vision_model.named_parameters():
        if "gate_up_proj" in name:
            gate, up = parameter.detach().chunk(2, dim=0)
            checkpoint[name.replace("gate_up_proj", "gate_proj")] = gate
            checkpoint[name.replace("gate_up_proj", "up_proj")] = up
        else:
            checkpoint[name] = parameter.detach()

    class _StateDict:
        def has(self, name: str) -> bool:
            return name.removeprefix("model.visual.") in checkpoint

        def get_tensor(self, name: str) -> torch.Tensor:
            return checkpoint[name.removeprefix("model.visual.")]

    models = [Glm5NextVLModel(_encoder_dp_config(world_size, rank, True)) for rank in range(world_size)]
    for model in models:
        model.vision_model.load_weights([_StateDict()])
        model._vision_output_rotation = reference._vision_output_rotation.clone()
        for name, parameter in model.vision_model.named_parameters():
            torch.testing.assert_close(parameter, reference.vision_model.get_parameter(name), rtol=0, atol=0)
    grid = torch.tensor(grids)
    pixels = torch.randn(int(grid.prod(-1).sum()), 24)
    counts = (grid.prod(-1) // 4).tolist()
    data = {"pixel_values": pixels, "image_grid_thw": grid}
    with torch.inference_mode():
        expected = reference.encode_multimodal(data, {"image": counts})["image|embedding"]

    def _encode(rank: int) -> list[torch.Tensor]:
        local.rank = rank
        with torch.inference_mode():
            if world_size == 1:
                features = models[rank]._encode_data_parallel(pixels, grid)
                rotated = features @ models[rank]._vision_output_rotation
                torch.testing.assert_close(rotated, torch.cat(expected), rtol=1e-5, atol=1e-6)
            return models[rank].encode_multimodal(data, {"image": counts})["image|embedding"]

    with ThreadPoolExecutor(max_workers=world_size) as executor:
        futures = [executor.submit(_encode, rank) for rank in range(world_size)]
        for future in futures:
            actual = future.result(timeout=45)
            assert len(actual) == len(expected)
            for output, target in zip(actual, expected):
                torch.testing.assert_close(output, target, rtol=1e-5, atol=1e-6)


def test_encoder_dp_empty_batch_skips_tower_and_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import distributed

    def _unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("an empty global vision batch must not encode or communicate")

    monkeypatch.setattr(distributed, "tp_all_gather", _unexpected_call, raising=False)
    pixels = torch.empty((0, 24), dtype=torch.float64)
    grids = torch.empty((0, 3), dtype=torch.int64)
    for rank in range(4):
        model = Glm5NextVLModel(_encoder_dp_config(world_size=4, rank=rank, enabled=True))
        monkeypatch.setattr(model.vision_model, "forward", _unexpected_call)
        output = model.encode(pixels, grids)
        assert output.shape == (0, model.vision_cfg.out_hidden_size)
        assert output.dtype == model.vision_model.dtype and output.device == pixels.device


def test_encoder_dp_rejects_wrong_local_output_before_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import distributed

    def _unexpected_gather(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid tower output must be rejected before communication")

    model = Glm5NextVLModel(_encoder_dp_config(world_size=2, rank=0, enabled=True))
    monkeypatch.setattr(distributed, "tp_all_gather", _unexpected_gather, raising=False)
    monkeypatch.setattr(model.vision_model, "forward", lambda *args: SimpleNamespace(pooler_output=torch.empty((4, 7))))
    with pytest.raises(ValueError, match="output shape"):
        model.encode(torch.empty((16, 24)), torch.tensor([[1, 4, 4]]))
