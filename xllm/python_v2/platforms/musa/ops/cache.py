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

from collections.abc import Sequence
from dataclasses import dataclass

import torch


def reshape_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    if keys.device.type == "musa":
        from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import reshape_paged_cache as store

        store(slot_mapping, keys, values, key_cache, value_cache)
        return
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].to(torch.long)
    key_cache.view(-1, *key_cache.shape[2:]).index_copy_(0, slots, keys[valid])
    value_cache.view(-1, *value_cache.shape[2:]).index_copy_(0, slots, values[valid])


@dataclass(frozen=True, slots=True)
class LayerCache:
    """Named cache slots for one hybrid-attention decoder layer."""

    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    conv: torch.Tensor | None = None
    ssm: torch.Tensor | None = None


# PyExecutorImpl::run in core/runtime/py_executor_impl.cpp builds this tuple.
_NATIVE_CACHE_SLOTS = (
    "key",
    "value",
    "index",
    "conv",
    "ssm",
    "swa",
    "compress_kv_state",
    "compress_score_state",
    "compress_index_kv_state",
    "compress_index_score_state",
    "indexer_cache_scale",
    "kpool_tail",
)


def _optional_tensor(value: object) -> torch.Tensor | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("MUSA cache slots must be tensors or None")
    return value if value.numel() else None


def _normalize_layer_cache(cache: object) -> LayerCache:
    if isinstance(cache, LayerCache):
        return cache
    if not isinstance(cache, tuple) or len(cache) not in (4, 5, len(_NATIVE_CACHE_SLOTS)):
        raise TypeError("MUSA layer caches require four named slots or the native C++ cache tuple")
    if len(cache) == 4:
        key, value, conv, ssm = cache
    else:
        key, value, _, conv, ssm = cache[:5]
        unsupported = tuple(
            name
            for name, value in zip(_NATIVE_CACHE_SLOTS[: len(cache)], cache, strict=True)
            if name not in ("key", "value", "conv", "ssm") and _optional_tensor(value) is not None
        )
        if unsupported:
            raise NotImplementedError(
                "python_v2 MUSA base does not support MLA or compressed cache slots: " + ", ".join(unsupported)
            )
    return LayerCache(*(_optional_tensor(value) for value in (key, value, conv, ssm)))


def normalize_layer_caches(
    caches: Sequence[object],
) -> tuple[LayerCache, ...]:
    """Normalize named and 4/5/12-slot caches before binding any builder."""
    return tuple(_normalize_layer_cache(cache) for cache in caches)
