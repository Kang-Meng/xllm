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

from collections.abc import Mapping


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


__all__ = ["merge_text_config"]
