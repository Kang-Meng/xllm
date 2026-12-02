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

import importlib
from types import ModuleType

_PLATFORMS: dict[str, ModuleType] = {}


def initialize_runtime(platform: str) -> ModuleType:
    """Explicit platform selection; unrelated platforms never load their operators."""
    if not platform.isidentifier():
        raise ValueError(f"Invalid platform name: {platform!r}")
    if platform not in _PLATFORMS:
        module = importlib.import_module(f"xllm.python_v2.platforms.{platform}.runtime")
        module.initialize_runtime()
        _PLATFORMS[platform] = module
    return _PLATFORMS[platform]
