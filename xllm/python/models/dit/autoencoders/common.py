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

"""Building blocks shared by DiT autoencoders."""

from __future__ import annotations

import torch

_kernels_module = None
_kernels_checked = False


def _kernels():
    """Return the active platform kernel package, or ``None`` when the runtime
    has not been initialized (build tooling, offline unit tests)."""
    global _kernels_module, _kernels_checked
    if not _kernels_checked:
        _kernels_checked = True
        try:
            from xllm.python import kernels as _k

            _kernels_module = _k
        except RuntimeError:
            _kernels_module = None
    return _kernels_module


def rms_norm_channels(
    value: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    owner: torch.nn.Module,
    eps: float = 1e-12,
) -> torch.Tensor:
    """RMSNorm over dim 1 of a ``[B, C, T, H, W]`` tensor.

    ``gamma`` is the raw ``[C, 1, 1, 1]`` channel weight and ``scale`` is
    ``sqrt(C)``. ``owner`` is the module holding the cached ``_gamma_flat`` slot.
    The fused kernel on supported devices needs a flat ``[C]`` weight in ``value``'s dtype, so
    that form is initialized in ``owner`` on first use and rebuilt when
    ``value`` moves to another dtype or device; ``XVAERMSNorm`` also drops the
    cache on weight reload and module migration. The kernel normalizes by the
    channel RMS internally, so ``scale`` only applies to the eager reference
    (it undoes ``F.normalize``'s L2 normalization), which multiplies the raw
    gamma so it broadcasts over dim 1. Both paths stay equivalent.
    """
    kernels = _kernels()
    supported = getattr(kernels, "supports_rms_norm_channels", None)
    if supported is not None and supported(value.device):
        flat = owner._gamma_flat
        if flat is None or flat.dtype != value.dtype or flat.device != value.device:
            owner._gamma_flat = gamma.detach().to(value.dtype).reshape(-1)
        return kernels.rms_norm_channels(value, owner._gamma_flat, eps)
    normed = torch.nn.functional.normalize(value, dim=1, eps=eps)
    return normed * scale * gamma
