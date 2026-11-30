# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/jd-opensource/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pinned host weights and reusable device slots for the JoyOV2 block stacks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import torch
from torch import nn

from scripts.logger import logger


@dataclass
class _Slot:
    buffers: dict[torch.dtype, torch.Tensor]
    block: nn.Module | None = None
    ready: torch.npu.Event | None = None
    consumed: torch.npu.Event | None = None


class JoyORollingWeights:
    """Prefetch the next block for a slot after its current readers finish."""

    @torch.no_grad()
    def __init__(
        self,
        blocks: tuple[nn.Module, ...],
        device: torch.device,
        num_slots: int,
        after_bind: Callable[[nn.Module], None],
    ) -> None:
        if num_slots < 2 or not blocks:
            raise ValueError("JoyOV2 rolling load requires at least two slots and one block")
        self.device = device
        self.num_slots = num_slots
        self.lock = Lock()
        self._load_stream = torch.npu.Stream(device=device)
        slot_count = min(num_slots, len(blocks))
        self._slot_by_block = {block: i % slot_count for i, block in enumerate(blocks)}
        self._host_weights: dict[nn.Module, dict[torch.dtype, torch.Tensor]] = {}
        self._next_block: dict[nn.Module, nn.Module] = {}
        layouts = {}
        slot_sizes: list[dict[torch.dtype, int]] = [{} for _ in range(slot_count)]
        for block in blocks:
            layout, sizes = self._layout(block)
            layouts[block] = (layout, sizes)
            capacity = slot_sizes[self._slot_by_block[block]]
            for dtype, count in sizes.items():
                capacity[dtype] = max(capacity.get(dtype, 0), count)
        self._slots = [
            _Slot({dtype: torch.empty(count, dtype=dtype, device=device) for dtype, count in capacity.items()})
            for capacity in slot_sizes
        ]
        self._load_stream.wait_stream(torch.npu.current_stream(device))
        for slot in self._slots:
            for buffer in slot.buffers.values():
                buffer.record_stream(self._load_stream)
        pin_weights = True
        for block in blocks:
            layout, sizes = layouts.pop(block)
            host = {}
            for dtype, count in sizes.items():
                try:
                    host[dtype] = torch.empty(count, dtype=dtype, device="cpu", pin_memory=pin_weights)
                except torch.OutOfMemoryError:
                    if not pin_weights:
                        raise
                    # Keep earlier pinned blocks asynchronous when the NPU runtime
                    # exhausts its host allocation budget partway through loading.
                    logger.warning("JoyOV2 rolling weights exhausted pinned host memory; using pageable CPU weights")
                    pin_weights = False
                    host[dtype] = torch.empty(count, dtype=dtype, device="cpu")
            slot = self._slots[self._slot_by_block[block]]
            for name, offset in layout:
                owner_name, _, param_name = name.rpartition(".")
                owner = block.get_submodule(owner_name)
                parameter = owner.get_parameter(param_name)
                count = parameter.numel()
                # Checkpoint transforms (including expert NZ packing) already
                # ran on the host. Transfer the resulting physical layout.
                host[parameter.dtype].narrow(0, offset, count).view(parameter.shape).copy_(parameter)
                view = slot.buffers[parameter.dtype].narrow(0, offset, count).view(parameter.shape)
                owner.register_parameter(param_name, nn.Parameter(view, requires_grad=False))
            self._host_weights[block] = host
            after_bind(block)

    @staticmethod
    def _layout(block: nn.Module) -> tuple[list[tuple[str, int]], dict[torch.dtype, int]]:
        layout: list[tuple[str, int]] = []
        sizes: dict[torch.dtype, int] = {}
        for name, parameter in block.named_parameters():
            if parameter.device.type != "cpu":
                raise ValueError("JoyOV2 rolling load expects checkpoint weights on CPU")
            alignment = 64 // parameter.element_size()
            used = sizes.get(parameter.dtype, 0)
            offset = (used + alignment - 1) // alignment * alignment
            layout.append((name, offset))
            sizes[parameter.dtype] = offset + parameter.numel()
        return layout, sizes

    def begin_step(self, blocks: tuple[nn.Module, ...], *, preload_next_step: bool = False) -> None:
        """Schedule the active stacks in order, including optional audio."""
        first: dict[int, nn.Module] = {}
        last: dict[int, nn.Module] = {}
        self._next_block.clear()
        for block in blocks:
            slot_id = self._slot_by_block[block]
            first.setdefault(slot_id, block)
            previous = last.get(slot_id)
            if previous is not None:
                self._next_block[previous] = block
            last[slot_id] = block
        for slot_id, block in first.items():
            if preload_next_step and last[slot_id] is not block:
                self._next_block[last[slot_id]] = block
            self._prefetch(block)

    def wait_for(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        if slot.block is not block or slot.ready is None:
            raise RuntimeError("JoyOV2 rolling schedule does not match the active block order")
        compute = torch.npu.current_stream(self.device)
        compute.wait_event(slot.ready)
        for buffer in slot.buffers.values():
            buffer.record_stream(compute)

    def record_consumed(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        slot.consumed = torch.npu.current_stream(self.device).record_event()

    def prefetch_next(self, block: nn.Module) -> None:
        next_block = self._next_block.get(block)
        if next_block is not None:
            self._prefetch(next_block)

    def _prefetch(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        if slot.block is block:
            return
        with torch.npu.stream(self._load_stream):
            if slot.consumed is not None:
                self._load_stream.wait_event(slot.consumed)
            for dtype, host in self._host_weights[block].items():
                slot.buffers[dtype][: host.numel()].copy_(host, non_blocking=host.is_pinned())
            slot.ready = self._load_stream.record_event()
        slot.block = block
