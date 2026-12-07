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

from typing import Protocol, cast

import torch
import torch.nn as nn


class LayerWeightStorage(Protocol):
    """Immutable layer-weight storage contract, independent of model architecture."""

    def append_layer(self, layer_id: int, weights: list[torch.Tensor]) -> None: ...
    def layer_weights(self, layer_id: int) -> list[torch.Tensor]: ...


class LayerWeightBinding:
    """Model-owned weight bindings; Native owns packed storage and transfers."""

    def __init__(self, layer: nn.Module, buffer_names: tuple[str, ...] = ()) -> None:
        self._parameters: list[tuple[nn.Module, str]] = []
        for name, parameter in layer.named_parameters(remove_duplicate=False):
            if parameter.numel() == 0:
                continue
            parent, _, leaf = name.rpartition(".")
            self._parameters.append((layer.get_submodule(parent) if parent else layer, leaf))

        # Models explicitly declare immutable buffers. Runtime scratch and
        # shared communication/rotary buffers must not enter rolling storage.
        self._buffers: list[tuple[nn.Module, str]] = []
        for name in buffer_names:
            if layer.get_buffer(name).numel() == 0:
                continue
            parent, _, leaf = name.rpartition(".")
            self._buffers.append((layer.get_submodule(parent) if parent else layer, leaf))

    def tensors(self) -> list[torch.Tensor]:
        return [cast(nn.Parameter, module._parameters[name]).detach() for module, name in self._parameters] + [
            cast(torch.Tensor, module._buffers[name]).detach() for module, name in self._buffers
        ]

    def move_for_loading(self, device: torch.device) -> None:
        # Do not call layer.to(): rotary and other shared/non-weight buffers
        # must remain on their compute device.
        for module, name in self._parameters:
            parameter = cast(nn.Parameter, module._parameters[name])
            parameter.data = parameter.data.to(device)
        for module, name in self._buffers:
            # Checkpoint loaders cache the Tensor object during initialization.
            # Preserve its identity when moving it back to the compute device.
            buffer = cast(torch.Tensor, module._buffers[name])
            buffer.data = buffer.data.to(device)

    def release_to_placeholders(self) -> None:
        for module, name in self._parameters:
            parameter = cast(nn.Parameter, module._parameters[name])
            module._parameters[name] = nn.Parameter(
                torch.empty(parameter.shape, dtype=parameter.dtype, device="meta"),
                requires_grad=False,
            )

        for module, name in self._buffers:
            buffer = cast(torch.Tensor, module._buffers[name])
            module._buffers[name] = torch.empty(buffer.shape, dtype=buffer.dtype, device="meta")

    def bind(self, tensors: list[torch.Tensor]) -> None:
        parameter_count = len(self._parameters)
        if len(tensors) != parameter_count + len(self._buffers):
            raise RuntimeError("Native weight storage does not match layer weights")
        for (module, name), tensor in zip(self._parameters, tensors[:parameter_count]):
            module._parameters[name] = nn.Parameter(tensor, requires_grad=False)
        for (module, name), tensor in zip(self._buffers, tensors[parameter_count:]):
            module._buffers[name] = tensor
