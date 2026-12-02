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

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class LayerCache:
    """Named cache slots for one hybrid-attention decoder layer."""

    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    conv: torch.Tensor | None = None
    ssm: torch.Tensor | None = None


def normalize_layer_caches(
    caches: Sequence[LayerCache | tuple[torch.Tensor | None, ...]],
) -> tuple[LayerCache, ...]:
    normalized: list[LayerCache] = []
    for cache in caches:
        if isinstance(cache, LayerCache):
            normalized.append(cache)
            continue
        if len(cache) != 4:
            raise ValueError("layer caches require key, value, conv, and ssm slots")
        normalized.append(LayerCache(*(None if tensor is None or tensor.numel() == 0 else tensor for tensor in cache)))
    return tuple(normalized)


def _torch_paged_cache(
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    slots = slots.reshape(-1)
    valid = slots >= 0
    if not bool(valid.all()):
        slots = slots[valid]
        keys = keys[valid]
        values = values[valid]
    rows = slots.to(torch.long)
    key_cache.view(-1, *keys.shape[1:]).index_copy_(0, rows, keys)
    value_cache.view(-1, *values.shape[1:]).index_copy_(0, rows, values)


def reshape_paged_cache(
    slots: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor
) -> None:
    if key_cache.device.type in ("npu", "privateuseone"):
        try:
            torch.ops.xllm_ops.reshape_paged_cache(slots, keys, values, key_cache, value_cache)
            return
        except RuntimeError:
            warnings.warn(
                "xllm_ops.reshape_paged_cache rejected this NPU cache layout; using torch index_copy_ fallback",
                RuntimeWarning,
                stacklevel=2,
            )
    _torch_paged_cache(slots, keys, values, key_cache, value_cache)


def write_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    """Write through the native operator, falling back for unsupported layouts."""
    try:
        torch.ops.xllm_ops.reshape_paged_cache(slot_mapping, keys, values, key_cache, value_cache)
    except RuntimeError:
        warnings.warn(
            "xllm_ops.reshape_paged_cache rejected this NPU cache layout; using torch index_copy_ fallback",
            RuntimeWarning,
            stacklevel=2,
        )
        _torch_paged_cache(slot_mapping, keys, values, key_cache, value_cache)
