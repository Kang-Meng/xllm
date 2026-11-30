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

"""Contracts for the supported Python Joyo pipeline entry point."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xllm.python.distributed as distributed

# tests/python/conftest.py replaces this package with a lightweight stub; point
# it at the source package so that the XVAE (through VaeParallelMixin) and the
# tests share the real collectives module.
distributed.__path__ = [str(Path(__file__).parents[2] / "xllm/python/distributed")]
from .conftest import load_source_module

collectives = load_source_module(
    Path(distributed.__path__[0]) / "collectives.py", "xllm.python.distributed.collectives"
)
sys.modules["xllm.python.distributed.collectives"] = collectives
distributed.collectives = collectives

from xllm.python.model_executor.dit_executor import DiTPipelineExecutor


@pytest.mark.parametrize("policy", ["FBCache", "TaylorSeer", "FBCacheTaylorSeer", "ResidualCache"])
def test_rejects_unsupported_cache_policy_before_component_loading(policy: str) -> None:
    with pytest.raises(ValueError, match="does not support dit_cache_policy"):
        DiTPipelineExecutor({"dit_cache_policy": policy})


def test_execute_calls_pipeline_with_request_only() -> None:
    request = SimpleNamespace(prompts=["a test video"], generation_params=SimpleNamespace(seed=0, guidance_scale=0.0))
    expected = SimpleNamespace(tensors=[], audio_tensors=[])
    seen = []

    def pipeline(value: object) -> object:
        seen.append(value)
        return expected

    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.pipeline = pipeline
    assert executor.execute(request) is expected
    assert seen == [request]


def test_component_precision_does_not_inherit_worker_vae_dtype() -> None:
    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.dtype = torch.float32
    executor.config = {}
    assert executor._resolve_component_dtype({"class_name": "JoyOV2Transformer3DModel", "config": {}}) == torch.bfloat16
    for name in ("AutoencoderKLXVAE", "AutoencoderKLXDAC"):
        assert executor._resolve_component_dtype({"class_name": name, "config": {"dtype": "bfloat16"}}) == torch.float32
    assert (
        executor._resolve_component_dtype(
            {"class_name": "JoyoTextEncoder", "config": {"text_config": {"dtype": "bfloat16"}}}
        )
        == torch.bfloat16
    )


def test_video_vae_override_preserves_audio_precision() -> None:
    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.config = {"vae_dtype": "bfloat16"}
    assert executor._resolve_component_dtype({"class_name": "AutoencoderKLXVAE", "config": {}}) == torch.bfloat16
    assert executor._resolve_component_dtype({"class_name": "AutoencoderKLXDAC", "config": {}}) == torch.float32


@pytest.mark.parametrize("supported", [False, True])
def test_fused_vae_rmsnorm_follows_the_device_support(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    """aclnnRmsNormChannels is selected only on supported devices."""
    import xllm.python.models.dit.autoencoders.common as common

    calls: list[float] = []

    def fused(value: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        calls.append(eps)
        return torch.full_like(value, 7.0)

    kernels = SimpleNamespace(supports_rms_norm_channels=lambda device: supported, rms_norm_channels=fused)
    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", kernels)

    gamma = torch.full((4, 1, 1, 1), 0.5)
    value = torch.randn(1, 4, 2, 3, 3)
    output = common.rms_norm_channels(value, gamma, scale=2.0, owner=SimpleNamespace(_gamma_flat=None))

    if supported:
        assert calls == [1e-12]
        assert torch.all(output == 7.0)
    else:
        assert calls == []
        expected = torch.nn.functional.normalize(value, dim=1, eps=1e-12) * 2.0 * gamma
        torch.testing.assert_close(output, expected)


def _fused_vae_rmsnorm_recorder(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Route the VAE RMSNorm to the fused kernel and record the flat gamma each call receives."""
    import xllm.python.models.dit.autoencoders.common as common

    seen: list[torch.Tensor] = []

    def fused(value: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        seen.append(gamma.clone())
        return value

    kernels = SimpleNamespace(supports_rms_norm_channels=lambda device: True, rms_norm_channels=fused)
    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", kernels)
    return seen


def test_fused_vae_rmsnorm_flat_gamma_follows_device_and_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-dtype device move or an in-place weight reload must not reuse the cached flat gamma."""
    import xllm.python.models.dit.autoencoders.common as common

    seen = _fused_vae_rmsnorm_recorder(monkeypatch)
    gamma = torch.full((4, 1, 1, 1), 0.5)
    value = torch.randn(1, 4, 2, 3, 3)
    owner = SimpleNamespace(_gamma_flat=None)

    common.rms_norm_channels(value, gamma, scale=2.0, owner=owner)
    gamma.fill_(2.0)  # in-place reload keeps dtype and device
    common.rms_norm_channels(value, gamma, scale=2.0, owner=owner)
    assert [flat[0].item() for flat in seen] == [0.5, 2.0]

    common.rms_norm_channels(value.to("meta"), gamma.to("meta"), scale=2.0, owner=owner)
    assert seen[-1].device.type == "meta"


def test_xvae_rmsnorm_drops_flat_gamma_on_migration_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """nn.Module.to() leaves plain attributes behind, so the module drops the cached flat gamma itself."""
    import xllm.python.models.dit.autoencoders.common as common
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import XVAERMSNorm

    seen = _fused_vae_rmsnorm_recorder(monkeypatch)
    norm = XVAERMSNorm(4)
    common.rms_norm_channels(torch.randn(1, 4, 2, 3, 3), norm.gamma, norm.scale, norm)
    assert norm._gamma_flat is not None and seen[-1].device.type == "cpu"

    reloaded = SimpleNamespace(has=lambda key: True, get_tensor=lambda key: torch.full((4, 1, 1, 1), 3.0))
    norm.load_weights([reloaded])
    assert norm._gamma_flat is None
    common.rms_norm_channels(torch.randn(1, 4, 2, 3, 3), norm.gamma, norm.scale, norm)
    assert torch.all(seen[-1] == 3.0)

    norm.to("meta")  # same dtype, another device
    assert norm._gamma_flat is None
    common.rms_norm_channels(torch.empty(1, 4, 2, 3, 3, device="meta"), norm.gamma, norm.scale, norm)
    assert seen[-1].device.type == "meta"


@pytest.mark.parametrize("transpose", [False, True])
def test_xdac_weight_norm_matches_native_sqrt_then_guard(transpose: bool) -> None:
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xdac import (
        WeightNormConv1d,
        WeightNormConvTranspose1d,
    )

    layer = WeightNormConvTranspose1d(2, 2, 3, 1) if transpose else WeightNormConv1d(2, 2, 3)
    with torch.no_grad():
        layer.weight_v.fill_(1e-5)
        layer.weight_g.fill_(0.5)
        layer.bias.zero_()
    value = torch.arange(10.0).reshape(1, 2, 5)
    norm = torch.linalg.vector_norm(layer.weight_v, dim=(1, 2), keepdim=True) + 1e-8
    weight = layer.weight_v * layer.weight_g / norm
    conv = torch.nn.functional.conv_transpose1d if transpose else torch.nn.functional.conv1d
    torch.testing.assert_close(layer(value), conv(value, weight, layer.bias), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("transpose", [False, True])
def test_xdac_manual_convolution_matches_native(transpose):
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xdac import _conv1d_manual, _conv_transpose1d_manual

    x, weight, bias = torch.randn(1, 2, 13), torch.randn(2, 2, 4), torch.randn(2)
    if transpose:
        actual = _conv_transpose1d_manual(x, weight, bias, 2, 1, 0)
        expected = torch.nn.functional.conv_transpose1d(x, weight, bias, 2, 1)
    else:
        actual = _conv1d_manual(x, weight, bias, 2, 1, 1)
        expected = torch.nn.functional.conv1d(x, weight, bias, 2, 1)
    torch.testing.assert_close(actual, expected)
