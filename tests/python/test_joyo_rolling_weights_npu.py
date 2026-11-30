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

import pytest
import torch

from xllm.python.models.dit.transformers.joyo_rolling_weights import JoyORollingWeights


@pytest.mark.parametrize("limit_pinned", [False, True])
def test_rolling_weights_survive_slot_reuse(monkeypatch: pytest.MonkeyPatch, limit_pinned: bool) -> None:
    pytest.importorskip("torch_npu")
    torch.npu.set_device(0)
    blocks = tuple(torch.nn.Linear(8, 8, bias=False) for _ in range(4))
    reference = [block.weight.detach().clone() for block in blocks]
    original_empty = torch.empty
    pin_attempts = 0

    def allocate(*args, **kwargs):
        nonlocal pin_attempts
        if kwargs.get("pin_memory"):
            pin_attempts += 1
            if limit_pinned and pin_attempts == 2:
                raise torch.OutOfMemoryError("test pinned allocation limit")
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    rolling = JoyORollingWeights(blocks, torch.device("npu:0"), 2, lambda block: None)
    assert pin_attempts == (2 if limit_pinned else len(blocks))
    for step in range(2):
        rolling.begin_step(blocks, preload_next_step=step == 0)
        observed = []
        for block in blocks:
            rolling.wait_for(block)
            observed.append(block.weight.detach().clone())
            rolling.record_consumed(block)
            rolling.prefetch_next(block)
        for actual, expected in zip(observed, reference, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
