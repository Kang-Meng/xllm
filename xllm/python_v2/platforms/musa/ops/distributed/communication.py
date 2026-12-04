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

import torch
import torch.distributed as dist

_GROUPS: dict[tuple[str, str], dist.ProcessGroup] = {}


def _device_key(device: torch.device | str) -> str:
    device = torch.device(device)
    if device.type == "musa" and device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    return str(device)


def register_group(name: str, group: dist.ProcessGroup, *, device: torch.device | str) -> None:
    if name not in {"tp", "dp"}:
        raise ValueError(f"Unsupported MUSA group: {name}")
    key = (name, _device_key(device))
    if key in _GROUPS and _GROUPS[key] is not group:
        raise ValueError(f"MUSA process group {name} on {key[1]} is already registered")
    _GROUPS[key] = group


def tp_group(device: torch.device | str) -> dist.ProcessGroup:
    return _group("tp", device)


def _group(name: str, device: torch.device | str) -> dist.ProcessGroup:
    key = (name, _device_key(device))
    if key not in _GROUPS:
        raise RuntimeError(f"MUSA {name} group on {key[1]} must be explicitly initialized")
    return _GROUPS[key]


def all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    group = _group("tp", value.device)
    if group.size() != world_size:
        raise ValueError("Tensor-parallel group size mismatch")
    outputs = [torch.empty_like(value) for _ in range(world_size)]
    dist.all_gather(outputs, value.contiguous(), group=group)
    return torch.cat(outputs, dim=dim)


def tp_all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    return all_gather(value, dim=dim, world_size=world_size)


def tp_all_reduce(value: torch.Tensor) -> None:
    dist.all_reduce(value, group=_group("tp", value.device))


def dp_all_true(value: bool, *, device: torch.device | str, world_size: int) -> bool:
    """Agree on a device boolean with one all-reduce and a scalar read.

    All DP ranks must call collectives in the same order. Missing peers use
    the initialized c10d group's timeout; the scalar read synchronizes the device.
    """
    group = _group("dp", device)
    if group.size() != world_size:
        raise ValueError("Data-parallel group size mismatch")
    decision = torch.tensor(int(value), dtype=torch.int32, device=device)
    dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=group)
    return bool(decision.item())
