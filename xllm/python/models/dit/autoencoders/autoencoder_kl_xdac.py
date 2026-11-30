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

"""JoyOV2 audio VAE (AutoencoderKLXDAC) — decoder-only.

Port of ``xllm/models/dit/autoencoders/autoencoder_kl_xdac.h`` (itself a
decoder-only port of the SGLang / diffusers XDAC codec). Latent 128ch, output
stereo waveform, hop length = prod(encoder_rates) = 2048 by default.

The checkpoint stores torch parametrized weight-norm keys
(``*.parametrizations.weight.original0`` / ``original1``); the legacy
``weight_g`` / ``weight_v`` names are accepted as fallback. The decoder defaults to fp32 for audio fidelity.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models.dit.dit_component_base import DiTComponentBase, prefixed, require_loaded

# Match the native XDAC decoder: add the division guard AFTER sqrt.
# torch.nn.utils.weight_norm itself does not add this guard.
_WEIGHT_NORM_EPS = 1e-8


def _load_wn_weight(module: nn.Module, state_dicts: list, loaded: dict) -> None:
    """Load weight-norm factors; prefer parametrizations keys, fall back."""
    g_key = "parametrizations.weight.original0"
    v_key = "parametrizations.weight.original1"
    for state_dict in state_dicts:
        if not loaded[g_key]:
            for key in (g_key, "weight_g"):
                if state_dict.has(key):
                    module.weight_g.data.copy_(state_dict.get_tensor(key))
                    loaded[g_key] = True
                    break
        if not loaded[v_key]:
            for key in (v_key, "weight_v"):
                if state_dict.has(key):
                    module.weight_v.data.copy_(state_dict.get_tensor(key))
                    loaded[v_key] = True
                    break


def _conv1d_manual(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    padding: int,
    dilation: int,
) -> torch.Tensor:
    """Conv1d fallback for Ascend950PR, where the ACL conv op is disabled."""
    batch, _, in_len = x.shape
    out_channels, _, kernel_size = weight.shape
    out_len = (in_len + 2 * padding - (kernel_size - 1) * dilation - 1) // stride + 1
    if padding:
        x = F.pad(x, (padding, padding))
    # Accumulate one tap at a time; F.unfold would materialize [B, C*K, L].
    out = torch.zeros(batch, out_channels, out_len, dtype=x.dtype, device=x.device)
    span = (out_len - 1) * stride + 1
    for k in range(kernel_size):
        out.add_(torch.matmul(weight[:, :, k], x[:, :, k * dilation : k * dilation + span : stride]))
    if bias is not None:
        out.add_(bias.view(1, -1, 1))
    return out


def _conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    padding: int,
    dilation: int,
    groups: int = 1,
) -> torch.Tensor:
    if x.device.type == "npu" and groups == 1:
        return _conv1d_manual(x, weight, bias, stride, padding, dilation)
    return F.conv1d(x, weight, bias, stride, padding, dilation, groups)


def _conv_transpose1d_manual(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    padding: int,
    output_padding: int,
) -> torch.Tensor:
    """ConvTranspose1d fallback for Ascend950PR, where ACL conv is disabled."""
    batch, _, in_len = x.shape
    out_channels = weight.shape[1]
    kernel_size = weight.shape[2]
    full_len = (in_len - 1) * stride + kernel_size + output_padding
    # Keep in sync with nn.ConvTranspose1d's output-size calculation.
    out_len = (in_len - 1) * stride - 2 * padding + kernel_size + output_padding
    # Keep the per-tap matmul so the fp32 accumulation matches the previous
    # implementation bit-for-bit; accumulate directly into strided output
    # slices instead of materializing a [B, K, Lin, Cout] temporary.
    xt = x.transpose(1, 2).contiguous()
    out = torch.zeros(batch, out_channels, full_len, dtype=x.dtype, device=x.device)
    for k in range(kernel_size):
        tap = torch.matmul(xt, weight[:, :, k]).transpose(1, 2)
        out[:, :, k : k + stride * in_len : stride].add_(tap)
    slice_end = padding + out_len
    # full_len includes output_padding, so the requested slice is always in range.
    out = out[:, :, padding:slice_end]
    if bias is not None:
        out = out + bias.view(1, -1, 1)
    return out


def _conv_transpose1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    padding: int,
    output_padding: int,
    groups: int = 1,
) -> torch.Tensor:
    if x.device.type == "npu" and groups == 1:
        return _conv_transpose1d_manual(x, weight, bias, stride, padding, output_padding)
    return F.conv_transpose1d(x, weight, bias, stride, padding, output_padding, groups)


class _Conv1dKernel1(nn.Module):
    """1x1 conv through the shared backend; keeps .weight/.bias for loading."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 1), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_channels), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _conv1d(x, self.weight, self.bias, 1, 0, 1)


def _weight_norm(weight_v: torch.Tensor, weight_g: torch.Tensor) -> torch.Tensor:
    """Derive the conv weight from its weight-norm ``v`` / ``g`` factors."""
    # Preserve the checkpoint path's reduction and multiply/divide order.
    # The value is baked at load time, so this carries no per-request cost.
    norm = weight_v.pow(2).sum(dim=(1, 2), keepdim=True).sqrt() + _WEIGHT_NORM_EPS
    return (weight_v * weight_g / norm).contiguous()


class _WeightNormConv(nn.Module):
    def finalize_weights(self) -> None:
        self.weight_norm = _weight_norm(self.weight_v, self.weight_g)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> _WeightNormConv:
        previous_dtype = self.weight_v.dtype
        super()._apply(fn, recurse)
        if self.weight_norm is not None and self.weight_v.dtype != previous_dtype:
            # Preserve normalization in the configured arithmetic precision.
            self.weight_norm = _weight_norm(self.weight_v, self.weight_g)
        return self


class WeightNormConv1d(_WeightNormConv):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight_g = nn.Parameter(torch.empty(out_channels, 1, 1), requires_grad=False)
        self.weight_v = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_channels), requires_grad=False) if bias else None
        # Bake checkpoint factors once; the buffer follows device/dtype moves.
        self.register_buffer("weight_norm", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_norm is None:
            self.weight_norm = _weight_norm(self.weight_v, self.weight_g)
        return _conv1d(x, self.weight_norm, self.bias, self.stride, self.padding, self.dilation)

    def load_weights(self, state_dicts: list) -> None:
        loaded = {
            "parametrizations.weight.original0": False,
            "parametrizations.weight.original1": False,
        }
        if self.bias is not None:
            loaded["bias"] = False
        _load_wn_weight(self, state_dicts, loaded)
        if self.bias is not None:
            for state_dict in state_dicts:
                if not loaded["bias"] and state_dict.has("bias"):
                    self.bias.data.copy_(state_dict.get_tensor("bias"))
                    loaded["bias"] = True
                    break
        require_loaded(loaded, type(self).__name__)
        self.weight_norm = _weight_norm(self.weight_v, self.weight_g)


class WeightNormConvTranspose1d(_WeightNormConv):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int = 0,
        output_padding: int = 0,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.weight_g = nn.Parameter(torch.empty(in_channels, 1, 1), requires_grad=False)
        self.weight_v = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_channels), requires_grad=False)
        self.register_buffer("weight_norm", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_norm is None:
            self.weight_norm = _weight_norm(self.weight_v, self.weight_g)
        if (
            x.device.type == "npu"
            and x.dtype == torch.float32
            and x.size(2) >= 8192
            and self.stride in (2, 4)
            and self.padding == self.stride // 2
            and self.output_padding == 0
            and self.weight_norm.size(2) == 2 * self.stride
        ):
            return self._phase_conv(x, self.weight_norm)
        return _conv_transpose1d(
            x,
            self.weight_norm,
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
        )

    def _phase_conv(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Express phase-aligned transposed convolution as one stride-1 convolution."""
        stride = self.stride
        padding = self.padding
        length = x.size(2)
        cin, cout, _ = weight.shape
        order = (torch.arange(stride, device=weight.device) + padding).remainder(stride)
        packed = (
            weight.view(cin, cout, 2, stride)
            .index_select(3, order)
            .permute(1, 3, 0, 2)
            .flip((3,))
            .reshape(cout * stride, cin, 2)
        )
        phases = _conv1d(x, packed, self.bias.repeat_interleave(stride), stride=1, padding=1, dilation=1)
        phases = phases.view(x.size(0), cout, stride, length + 1)
        early = phases[:, :, : stride - padding, :length]
        late = phases[:, :, stride - padding :, 1:]
        return torch.cat((early, late), dim=2).transpose(2, 3).reshape(x.size(0), cout, length * stride)

    def load_weights(self, state_dicts: list) -> None:
        loaded = {
            "parametrizations.weight.original0": False,
            "parametrizations.weight.original1": False,
            "bias": False,
        }
        _load_wn_weight(self, state_dicts, loaded)
        for state_dict in state_dicts:
            if not loaded["bias"] and state_dict.has("bias"):
                self.bias.data.copy_(state_dict.get_tensor("bias"))
                loaded["bias"] = True
        require_loaded(loaded, type(self).__name__)
        self.weight_norm = _weight_norm(self.weight_v, self.weight_g)


class Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.reciprocal(self.alpha + 1e-9) * torch.sin(self.alpha * x).pow(2)

    def load_weights(self, state_dicts: list) -> None:
        for state_dict in state_dicts:
            if state_dict.has("alpha"):
                self.alpha.data.copy_(state_dict.get_tensor("alpha"))
                return
        raise RuntimeError(f"weights are not loaded for {type(self).__name__}: ['alpha']")


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.snake1 = Snake1d(dim)
        self.conv1 = WeightNormConv1d(dim, dim, 7, 1, pad, dilation)
        self.snake2 = Snake1d(dim)
        self.conv2 = WeightNormConv1d(dim, dim, 1, 1, 0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.snake2(self.conv1(self.snake1(x))))
        pad = (x.size(-1) - y.size(-1)) // 2
        if pad > 0:
            x = x[..., pad : x.size(-1) - pad]
        return x + y

    def load_weights(self, state_dicts: list) -> None:
        # Checkpoint layout: block.0/1/2/3 = snake, wnconv, snake, wnconv.
        self.snake1.load_weights(prefixed(state_dicts, "block.0."))
        self.conv1.load_weights(prefixed(state_dicts, "block.1."))
        self.snake2.load_weights(prefixed(state_dicts, "block.2."))
        self.conv2.load_weights(prefixed(state_dicts, "block.3."))


class DecoderBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, stride: int) -> None:
        super().__init__()
        pad = int(math.ceil(stride / 2.0))
        out_pad = stride % 2
        self.snake = Snake1d(input_dim)
        self.upsample = WeightNormConvTranspose1d(input_dim, output_dim, 2 * stride, stride, pad, out_pad)
        self.res1 = ResidualUnit(output_dim, 1)
        self.res3 = ResidualUnit(output_dim, 3)
        self.res9 = ResidualUnit(output_dim, 9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.upsample(self.snake(x))
        h = self.res1(h)
        h = self.res3(h)
        return self.res9(h)

    def load_weights(self, state_dicts: list) -> None:
        # Checkpoint layout: block.0=snake, block.1=transpose, block.2/3/4=res.
        self.snake.load_weights(prefixed(state_dicts, "block.0."))
        self.upsample.load_weights(prefixed(state_dicts, "block.1."))
        self.res1.load_weights(prefixed(state_dicts, "block.2."))
        self.res3.load_weights(prefixed(state_dicts, "block.3."))
        self.res9.load_weights(prefixed(state_dicts, "block.4."))


class XDACDecoder(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        channels: int,
        rates: list[int],
        out_channels: int,
    ) -> None:
        super().__init__()
        self.first_conv = WeightNormConv1d(latent_channels, channels, 7, 1, 3, 1)
        layers = []
        for i, rate in enumerate(rates):
            in_dim = channels // (1 << i)
            out_dim = channels // (1 << (i + 1))
            layers.append(DecoderBlock(in_dim, out_dim, rate))
        self.layers = nn.ModuleList(layers)
        final_dim = channels // (1 << len(rates))
        self.out_snake1 = Snake1d(final_dim)
        self.out_conv1 = WeightNormConv1d(final_dim, final_dim, 7, 1, 3, 1)
        self.out_snake2 = Snake1d(final_dim)
        self.out_conv2 = WeightNormConv1d(final_dim, out_channels, 7, 1, 3, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.first_conv(z)
        for layer in self.layers:
            x = layer(x)
        x = self.out_conv1(self.out_snake1(x))
        x = self.out_conv2(self.out_snake2(x))
        return torch.tanh(x)

    def load_weights(self, state_dicts: list) -> None:
        self.first_conv.load_weights(prefixed(state_dicts, "first_conv."))
        for i, layer in enumerate(self.layers):
            layer.load_weights(prefixed(state_dicts, f"layers.{i}."))
        self.out_snake1.load_weights(prefixed(state_dicts, "out.0."))
        self.out_conv1.load_weights(prefixed(state_dicts, "out.1."))
        self.out_snake2.load_weights(prefixed(state_dicts, "out.2."))
        self.out_conv2.load_weights(prefixed(state_dicts, "out.3."))


class AutoencoderKLXDAC(DiTComponentBase):
    """JoyOV2 audio VAE: decode [B, C, T] latents to [B, 2, samples] waveform."""

    def __init__(
        self,
        config: dict,
        vae_group: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        # The audio decoder does not shard its latent sequence.
        del vae_group
        self.compute_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32
        if self.compute_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"unsupported XDAC compute dtype: {self.compute_dtype}")
        DiTComponentBase.__init__(self)

        self.latent_channels = int(config.get("latent_channels", 128))
        self.out_channels = int(config.get("out_channels", 2))
        self.sampling_rate = int(config.get("sampling_rate", 44100))
        self.decoder_dim = int(config.get("decoder_dim", 2048))
        self.encoder_rates = [int(v) for v in (config.get("encoder_rates") or [2, 4, 4, 8, 8])]
        self.decoder_rates = [int(v) for v in (config.get("decoder_rates") or [8, 8, 4, 4, 2])]
        self.latents_mean = [float(v) for v in (config.get("latents_mean") or [])]
        self.latents_std = [float(v) for v in (config.get("latents_std") or [])]

        self.post_quant_conv = _Conv1dKernel1(self.latent_channels, self.latent_channels)
        self.decoder = XDACDecoder(self.latent_channels, self.decoder_dim, self.decoder_rates, self.out_channels)
        self.register_buffer("latents_mean_buf", None)
        self.register_buffer("latents_inv_std_buf", None)
        self.to(dtype=self.compute_dtype)

    @property
    def hop_length(self) -> int:
        hop = 1
        for rate in self.encoder_rates:
            hop *= rate
        return hop if hop > 0 else 2048

    def keep_fp32_modules(self) -> None:
        self.to(dtype=self.compute_dtype)
        self.finalize_weights()

    def finalize_weights(self) -> None:
        """Bake factors on the final decoder device, before the first decode."""
        for module in self.decoder.modules():
            if isinstance(module, _WeightNormConv):
                module.finalize_weights()

    def load_weights(self, state_dicts: list) -> None:
        loaded = {
            "post_quant_conv.weight": False,
            "post_quant_conv.bias": False,
        }
        for state_dict in state_dicts:
            for key in ("post_quant_conv.weight", "post_quant_conv.bias"):
                if not loaded[key] and state_dict.has(key):
                    param = getattr(self.post_quant_conv, key.split(".")[1])
                    param.data.copy_(state_dict.get_tensor(key))
                    loaded[key] = True
        require_loaded(loaded, type(self).__name__)
        self.decoder.load_weights(prefixed(state_dicts, "decoder."))
        for state_dict in state_dicts:
            if state_dict.has("latents_mean_buf"):
                self.latents_mean_buf = state_dict.get_tensor("latents_mean_buf").to(torch.float32).cpu()
            if state_dict.has("latents_inv_std_buf"):
                self.latents_inv_std_buf = state_dict.get_tensor("latents_inv_std_buf").to(torch.float32).cpu()

    def denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        dtype = self.compute_dtype
        if self.latents_mean_buf is not None and self.latents_inv_std_buf is not None:
            inv_std = self.latents_inv_std_buf.to(latents.device, dtype)
            mean = self.latents_mean_buf.to(latents.device, dtype)
            return latents.to(dtype) / inv_std + mean
        if not self.latents_mean or not self.latents_std:
            return latents
        if len(self.latents_mean) != latents.size(1) or len(self.latents_std) != latents.size(1):
            raise ValueError("latents_mean/std length must match latent channels")
        mean = torch.tensor(self.latents_mean, dtype=dtype, device=latents.device).view(1, -1, 1)
        std = torch.tensor(self.latents_std, dtype=dtype, device=latents.device).view(1, -1, 1)
        return latents.to(dtype) * std + mean

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() != 3:
            raise ValueError(f"XDAC decode expects [B,C,T], got {latent.shape}")
        if latent.size(1) != self.latent_channels:
            raise ValueError(f"XDAC decode channel mismatch: {latent.size(1)} vs {self.latent_channels}")
        z = self.post_quant_conv(latent.to(self.compute_dtype))
        return self.decoder(z)
