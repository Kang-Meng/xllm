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

"""MUSA FP8 parallel projections and checkpoint block-scale sharding."""

from collections.abc import Sequence

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear, fp8_linear_quantized

_GDN_GATE_PROJECTION_WEIGHT_SHAPES = ((2, (48, 5120)), (4, (24, 5120)))
# Model/performance acceptance limit; the native kernel supports 128 rows.
_GDN_GATE_PROJECTION_MAX_ACCEPTED_ROWS = 64


def reserve_fp8_weight_storage(module: ColumnParallelLinear | RowParallelLinear) -> None:
    """Replace an unloaded projection's storage, avoiding a full BF16 model allocation."""
    module.weight = nn.Parameter(
        torch.empty(module.weight.shape, device=module.weight.device, dtype=torch.float8_e4m3fn), requires_grad=False
    )


class MusaFP8ColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, original: ColumnParallelLinear, parts: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self._initialize(
            parts,
            shape=tuple(original.weight.shape),
            device=original.weight.device,
            tp_size=original.tp_size,
            gather_output=original.gather_output,
            bias=original.bias,
        )

    @classmethod
    def from_parts(
        cls,
        parts: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        in_features: int,
        out_features_per_partition: int,
        tp_size: int,
        device: torch.device | str,
        gather_output: bool = False,
        bias: nn.Parameter | None = None,
    ) -> "MusaFP8ColumnParallelLinear":
        module = cls.__new__(cls)
        module._initialize(
            parts,
            shape=(out_features_per_partition, in_features),
            device=device,
            tp_size=tp_size,
            gather_output=gather_output,
            bias=bias,
        )
        return module

    def _initialize(
        self,
        parts: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        shape: tuple[int, ...],
        device: torch.device | str,
        tp_size: int,
        gather_output: bool,
        bias: nn.Parameter | None,
    ) -> None:
        nn.Module.__init__(self)
        self.tp_size = tp_size
        self.gather_output = gather_output
        weight = torch.cat([part[0] for part in parts], 0)
        scales = torch.cat([part[1] for part in parts], 0)
        if tuple(weight.shape) != shape:
            raise ValueError("FP8 column projection shape does not match the local parallel layer")
        self.weight = nn.Parameter(weight.to(device=device).contiguous(), requires_grad=False)
        self.register_buffer("weight_scale_inv", scales.to(device=device, dtype=torch.float32).contiguous())
        self.register_parameter("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = fp8_linear(x, self.weight, self.weight_scale_inv)
        return self._finalize(out)

    def forward_quantized(self, quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        out = fp8_linear_quantized(quantized, scales, self.weight, self.weight_scale_inv)
        return self._finalize(out)

    def _finalize(self, out: torch.Tensor) -> torch.Tensor:
        if self.bias is not None:
            out = out + self.bias
        if self.gather_output and self.tp_size > 1:
            out = distributed.tp_all_gather(out, dim=-1, world_size=self.tp_size)
        return out


class MusaFP8RowParallelLinear(RowParallelLinear):
    def __init__(self, original: RowParallelLinear, part: tuple[torch.Tensor, torch.Tensor]) -> None:
        nn.Module.__init__(self)
        self.tp_size = original.tp_size
        self.reduce_results = original.reduce_results
        weight, scales = part
        if weight.shape != original.weight.shape:
            raise ValueError("FP8 row projection shape does not match the local parallel layer")
        self.weight = nn.Parameter(weight.to(device=original.weight.device).contiguous(), requires_grad=False)
        self.register_buffer(
            "weight_scale_inv", scales.to(device=original.weight.device, dtype=torch.float32).contiguous()
        )
        self.register_parameter("bias", original.bias)

    def process_weights_after_loading(self) -> None:
        """FP8 MATE weights retain contiguous checkpoint [N,K] layout."""

    def forward_local(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        return fp8_linear(x, self.weight, self.weight_scale_inv, output=output)

    def forward_quantized(
        self, quantized: torch.Tensor, scales: torch.Tensor, output: torch.Tensor | None = None
    ) -> torch.Tensor:
        output = fp8_linear_quantized(quantized, scales, self.weight, self.weight_scale_inv, output=output)
        return self.forward_reduce(output)


class MusaMixedGDNProjection(nn.Module):
    """Keep checkpoint QKV/Z in FP8 and the sensitive B/A gates in BF16."""

    def __init__(self, qkv_z: MusaFP8ColumnParallelLinear, ba: ColumnParallelLinear) -> None:
        super().__init__()
        self.qkv_z = qkv_z
        self.ba = ba
        weight = ba.weight
        supported = (
            weight.device.type == "musa"
            and weight.dtype == torch.bfloat16
            and (ba.tp_size, tuple(weight.shape)) in _GDN_GATE_PROJECTION_WEIGHT_SHAPES
            and ba.bias is None
            and not ba.gather_output
        )
        self.register_buffer("_gate_weight", weight.detach().contiguous() if supported else None, persistent=False)

    def forward(self, x: torch.Tensor, *, verify_query_width: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qkv_z(x), self._forward_ba(x, verify_query_width)

    def forward_quantized(
        self,
        hidden: torch.Tensor,
        quantized: torch.Tensor,
        scales: torch.Tensor,
        *,
        verify_query_width: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qkv_z.forward_quantized(quantized, scales), self._forward_ba(hidden, verify_query_width)

    def _forward_ba(self, hidden: torch.Tensor, verify_query_width: int) -> torch.Tensor:
        weight = self._gate_weight
        if (
            weight is not None
            # TP4 DFlash2 width 8 has not passed reference model acceptance.
            and (verify_query_width == 4 or (verify_query_width == 8 and self.ba.tp_size == 2))
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= _GDN_GATE_PROJECTION_MAX_ACCEPTED_ROWS
            and hidden.shape[1] == weight.shape[1]
            and hidden.dtype == weight.dtype
            and hidden.device == weight.device
            and hidden.is_contiguous()
        ):
            return torch.ops.xllm_ops.gdn_gate_projection(hidden, weight)
        return self.ba(hidden)
