# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration normalization shared by execution metadata builders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def merge_text_config(config: Mapping[str, object]) -> dict[str, object]:
    """Merge nested text/draft configs while preserving top-level overrides."""
    merged = dict(config)
    for nested_key in ("text_config", "transformer_layer_config", "dflash_config"):
        nested = config.get(nested_key)
        if nested is None:
            continue
        if not isinstance(nested, Mapping):
            raise TypeError(f"{nested_key} must be an object")
        for key, value in nested.items():
            merged.setdefault(key, value)
    return merged


def derive_layer_types(config: Mapping[str, object]) -> tuple[str, ...]:
    """Resolve and validate a hybrid model's full/linear attention layout."""
    count = int(config.get("n_layers", config.get("num_hidden_layers", 0)))
    interval = int(config.get("full_attention_interval", 4))
    if interval <= 0:
        raise ValueError("full_attention_interval must be positive")
    supplied = config.get("layer_types")
    if supplied is not None and (not isinstance(supplied, Sequence) or isinstance(supplied, (str, bytes))):
        raise TypeError("layer_types must be a sequence")
    kinds = tuple(
        supplied or ("full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count))
    )
    if len(kinds) != count:
        raise ValueError("layer_types must contain one entry per layer")
    if any(kind not in ("full_attention", "linear_attention") for kind in kinds):
        raise ValueError("Invalid hybrid attention layer type")
    return kinds


__all__ = ["derive_layer_types", "merge_text_config"]
