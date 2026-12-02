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

"""NPU tensor-parallel linear operators.

At ``tp_size==1`` these hold full-size weights and skip all collectives, so they
are numerically identical to plain ``nn.Linear`` and preserve the single-card
byte parity. At ``tp_size>1`` each rank holds a per-partition shard and inserts
the same all-reduce / all-gather the native C++ parallel layers use (via
:mod:`xllm.python_v2.platforms.npu.ops.distributed.communication`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed

_FRACTAL_NZ_FORMAT = 29


def prepare_weights_nz(weight: torch.Tensor) -> torch.Tensor:
    """Cast a device weight into the NPU fractal-NZ matmul layout."""
    if min(weight.shape[-2:]) <= 1 or weight.device.type == "cpu":
        return weight

    import torch_npu

    torch.npu.config.allow_internal_format = True
    if torch_npu.get_npu_format(weight) == _FRACTAL_NZ_FORMAT:
        return weight
    return torch_npu.npu_format_cast(weight, _FRACTAL_NZ_FORMAT)


class ColumnParallelLinear(nn.Module):
    """Linear sharded on the output dim (dim 0): each rank owns
    ``[out_per_partition, in]`` and computes its slice of the output. No
    communication unless ``gather_output`` (then an all-gather along the last
    dim reconstructs the full output — used by lm_head). An optional bias is
    sharded on the output dim like the weight and applied per partition (before
    any gather). Mirrors native ColumnParallelLinear / QKVParallelLinear (which
    set gather_output=False so the following RowParallel all-reduce combines the
    partial outputs).
    """

    def __init__(
        self,
        in_features: int,
        out_features_per_partition: int,
        tp_size: int,
        gather_output: bool = False,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.gather_output = gather_output
        self.weight = nn.Parameter(
            torch.empty(
                out_features_per_partition,
                in_features,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features_per_partition, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = distributed.tp_all_gather(out, dim=-1, world_size=self.tp_size)
        return out


class RowParallelLinear(nn.Module):
    """Linear sharded on the input dim (dim 1): each rank owns
    ``[out, in_per_partition]`` and consumes its slice of an already-partitioned
    input, producing a partial output that is SUM all-reduced across the TP
    group. An optional bias is replicated (full ``out``) and added once AFTER
    the all-reduce, so it is not summed ``tp_size`` times. Mirrors native
    RowParallelLinear (o_proj / down_proj with enable_result_reduction=true).
    """

    def __init__(
        self,
        in_features_per_partition: int,
        out_features: int,
        tp_size: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        reduce_results: bool = True,
        use_checkpoint_layout: bool = False,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self._weight_is_transposed = False
        self._use_checkpoint_layout = use_checkpoint_layout
        self.reduce_results = reduce_results
        if bias and not reduce_results:
            # The bias is replicated and must be added exactly once, which is
            # only possible here when this layer owns the reduction.
            raise ValueError("a deferred reduction cannot be combined with a replicated bias")
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features_per_partition,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def process_weights_after_loading(self) -> None:
        """Prepare the weight layout selected by the active device backend."""
        if self._use_checkpoint_layout or self._weight_is_transposed:
            return
        prepared, is_transposed = prepare_row_parallel_weight(self.weight.data)
        self.weight.data = prepared
        self._weight_is_transposed = is_transposed

    def forward_local(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the local projection before TP reduction and bias."""
        if self._weight_is_transposed:
            return torch.matmul(x, self.weight)
        return torch.nn.functional.linear(x, self.weight)

    def forward_reduce(self, out: torch.Tensor) -> torch.Tensor:
        """Finish a local projection with TP reduction and replicated bias."""
        if self.tp_size > 1 and self.reduce_results:
            distributed.tp_all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_reduce(self.forward_local(x))


def prepare_row_parallel_weight(weight: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if weight.device.type == "cpu":
        return weight, False

    import torch_npu

    transposed = weight.transpose(0, 1).contiguous()
    return torch_npu.npu_format_cast(transposed, _FRACTAL_NZ_FORMAT), True
