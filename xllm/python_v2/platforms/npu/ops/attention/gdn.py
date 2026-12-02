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

"""NPU gated-delta-network operators."""

from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.npu.execution_metadatas.gdn_metadata import (
    MEGA_GDN_MTP_MAX_VERIFY_TOKENS,
    MEGA_GDN_MTP_MIN_VERIFY_TOKENS,
    GdnDecodeMetadata,
    GdnMetadata,
    GdnPrefillMetadata,
    GdnSpecVerifyMetadata,
)
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, RowParallelLinear

_MEGA_GDN_MAX_DECODE_BATCH_SIZE = 32
_MEGA_GDN_FIXED_RMS_NORM_EPS = 1e-6
_SUPPORTED_MEGA_PREFILL_HEAD_COUNTS = frozenset((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64))


def mega_gdn_prefill(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_read_indices: torch.Tensor,
    conv_write_indices: torch.Tensor,
    ssm_read_indices: torch.Tensor,
    ssm_write_indices: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    norm_weight: torch.Tensor,
    num_matrices: int,
) -> torch.Tensor:
    return torch.ops.xllm_ops.mega_gdn_prefill(
        mixed_qkv,
        b,
        a,
        z,
        conv_weight,
        conv_state,
        a_log,
        dt_bias,
        conv_read_indices,
        conv_write_indices,
        ssm_read_indices,
        ssm_write_indices,
        ssm_state,
        cu_seqlens,
        norm_weight,
        num_matrices,
    )


def mega_gdn_decode(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    read_state_indices: torch.Tensor,
    write_state_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    fla_ssm_state_layout: bool = True,
) -> torch.Tensor:
    return torch.ops.xllm_ops.mega_gdn_decode(
        mixed_qkv,
        z,
        b,
        a,
        conv_weight,
        conv_state,
        a_log,
        dt_bias,
        ssm_state,
        read_state_indices,
        write_state_indices,
        norm_weight,
        fla_ssm_state_layout,
    )


def mega_gdn_mtp_decode(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    read_state_indices: torch.Tensor,
    write_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    norm_weight: torch.Tensor,
    fla_ssm_state_layout: bool = True,
) -> torch.Tensor:
    return torch.ops.xllm_ops.mega_gdn_mtp_decode(
        mixed_qkv,
        z,
        b,
        a,
        conv_weight,
        conv_state,
        a_log,
        dt_bias,
        ssm_state,
        read_state_indices,
        write_state_indices,
        num_accepted_tokens,
        norm_weight,
        fla_ssm_state_layout,
    )


class Qwen3_5GdnConfig(Protocol):
    hidden_size: int
    rms_norm_eps: float
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    tp_size: int


def _validate_mega_gdn_head_geometry(num_key_heads: int, num_value_heads: int) -> None:
    if num_value_heads not in _SUPPORTED_MEGA_PREFILL_HEAD_COUNTS:
        raise NotImplementedError(f"Qwen3.5 MegaGdnPrefill does not support {num_value_heads} local value heads")
    if num_key_heads <= 0 or num_key_heads > 16 or num_key_heads & (num_key_heads - 1):
        raise NotImplementedError("Qwen3.5 MegaGdnDecode requires 1 to 16 power-of-two local key heads")
    if num_value_heads % num_key_heads != 0 or num_value_heads // num_key_heads > 4:
        raise NotImplementedError("Qwen3.5 MegaGdn requires one to four value heads per key head")


class Qwen3_5GatedDeltaNet(nn.Module):
    """Qwen3.5 GDN whose graph nodes match native MegaGdn operator boundaries."""

    def __init__(
        self,
        cfg: Qwen3_5GdnConfig,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if not math.isclose(cfg.rms_norm_eps, _MEGA_GDN_FIXED_RMS_NORM_EPS, rel_tol=1e-6, abs_tol=0.0):
            raise NotImplementedError("Qwen3.5 MegaGdn fuses RMSNorm with epsilon 1e-6")
        if dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.5 MegaGdn supports BF16 model weights only")
        if cfg.linear_conv_kernel_dim != 4:
            raise NotImplementedError("Qwen3.5 MegaGdn requires convolution width 4")
        if cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128:
            raise NotImplementedError("Qwen3.5 MegaGdn requires K/V head dimension 128")

        self.cfg = cfg
        self.layer_id = layer_id
        self.num_k_heads = cfg.linear_num_key_heads // cfg.tp_size
        self.num_v_heads = cfg.linear_num_value_heads // cfg.tp_size
        _validate_mega_gdn_head_geometry(self.num_k_heads, self.num_v_heads)
        self.key_head_dim = cfg.linear_key_head_dim
        self.value_head_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.key_head_dim
        self.value_dim = self.num_v_heads * self.value_head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim

        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32, device=device))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32, device=device))
        self.norm_weight = nn.Parameter(torch.ones(self.value_head_dim, dtype=dtype, device=device))
        self.out_proj = RowParallelLinear(
            self.value_dim,
            cfg.hidden_size,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )
        self.in_proj_qkvz = ColumnParallelLinear(
            cfg.hidden_size,
            self.conv_dim + self.value_dim,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )
        self.in_proj_ba = ColumnParallelLinear(
            cfg.hidden_size,
            2 * self.num_v_heads,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )
        self.conv1d_weight = nn.Parameter(torch.empty(self.conv_kernel_size, self.conv_dim, dtype=dtype, device=device))

    def _input_projection_weight_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_weight = self.in_proj_qkvz.weight[: self.conv_dim]
        z_weight = self.in_proj_qkvz.weight[self.conv_dim :]
        b_weight = self.in_proj_ba.weight[: self.num_v_heads]
        a_weight = self.in_proj_ba.weight[self.num_v_heads :]
        return qkv_weight, z_weight, b_weight, a_weight

    def _project_prefill_inputs(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_weight, z_weight, b_weight, a_weight = self._input_projection_weight_views()
        mixed_qkv = torch.nn.functional.linear(hidden, qkv_weight)
        z = torch.nn.functional.linear(hidden, z_weight).view(-1, self.num_v_heads, self.value_head_dim)
        b = torch.nn.functional.linear(hidden, b_weight)
        a = torch.nn.functional.linear(hidden, a_weight)
        return mixed_qkv, a, b, z

    def _decode(
        self,
        hidden: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        read_state_indices: torch.Tensor,
        write_state_indices: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = hidden.shape[0]
        if batch_size <= 0 or read_state_indices.shape != (batch_size,) or write_state_indices.shape != (batch_size,):
            raise ValueError("Qwen3.5 MegaGdnDecode requires one state slot per token")
        mixed_qkvz = self.in_proj_qkvz(hidden)
        mixed_ba = self.in_proj_ba(hidden)
        if mixed_qkvz.dtype != torch.bfloat16 or mixed_ba.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.5 MegaGdnDecode projections must be BF16")
        mixed_qkv, z = mixed_qkvz.split((self.conv_dim, self.value_dim), dim=-1)
        b, a = mixed_ba.split((self.num_v_heads, self.num_v_heads), dim=-1)
        z = z.view(batch_size, self.num_v_heads, self.value_head_dim)
        if conv_state.shape[1] != 3:
            raise ValueError("Qwen3.5 MegaGdnDecode requires a three-token Conv cache")

        read_state_indices = read_state_indices.contiguous()
        write_state_indices = write_state_indices.contiguous()
        outputs = []
        for start in range(0, batch_size, _MEGA_GDN_MAX_DECODE_BATCH_SIZE):
            end = min(start + _MEGA_GDN_MAX_DECODE_BATCH_SIZE, batch_size)
            outputs.append(
                mega_gdn_decode(
                    mixed_qkv[start:end].contiguous(),
                    z[start:end].contiguous(),
                    b[start:end].contiguous(),
                    a[start:end].contiguous(),
                    self.conv1d_weight,
                    conv_state,
                    self.A_log,
                    self.dt_bias,
                    ssm_state,
                    read_state_indices[start:end].contiguous(),
                    write_state_indices[start:end].contiguous(),
                    self.norm_weight,
                    True,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def _spec_verify(
        self,
        hidden: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        read_state_indices: torch.Tensor,
        write_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
    ) -> torch.Tensor:
        accepted = num_accepted_tokens.to(device=hidden.device, dtype=torch.int32)
        batch_size = read_state_indices.numel()
        if batch_size <= 0 or write_state_indices.numel() != batch_size or accepted.numel() != batch_size:
            raise ValueError("Qwen3.5 MegaGdnMtpDecode requires request-scoped state metadata")
        total_tokens = hidden.shape[0]
        if total_tokens % batch_size:
            raise ValueError("Qwen3.5 MegaGdnMtpDecode packs one equal-width block per sequence")
        sequence_length = total_tokens // batch_size
        if not MEGA_GDN_MTP_MIN_VERIFY_TOKENS <= sequence_length <= MEGA_GDN_MTP_MAX_VERIFY_TOKENS:
            raise NotImplementedError("Qwen3.5 MegaGdnMtpDecode verify width is unsupported")
        if conv_state.shape[1] != sequence_length + 2:
            raise ValueError("Qwen3.5 MegaGdnMtpDecode requires an S+2 Conv history")

        mixed_qkvz = self.in_proj_qkvz(hidden)
        mixed_ba = self.in_proj_ba(hidden)
        if mixed_qkvz.dtype != torch.bfloat16 or mixed_ba.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.5 MegaGdnMtpDecode projections must be BF16")
        mixed_qkv, z = mixed_qkvz.split((self.conv_dim, self.value_dim), dim=-1)
        b, a = mixed_ba.split((self.num_v_heads, self.num_v_heads), dim=-1)
        mixed_qkv = mixed_qkv.view(batch_size, sequence_length, self.conv_dim)
        z = z.view(batch_size, sequence_length, self.num_v_heads, self.value_head_dim)
        b = b.view(batch_size, sequence_length, self.num_v_heads)
        a = a.view(batch_size, sequence_length, self.num_v_heads)

        outputs = []
        for start in range(0, batch_size, _MEGA_GDN_MAX_DECODE_BATCH_SIZE):
            end = min(start + _MEGA_GDN_MAX_DECODE_BATCH_SIZE, batch_size)
            outputs.append(
                mega_gdn_mtp_decode(
                    mixed_qkv[start:end].contiguous(),
                    z[start:end].contiguous(),
                    b[start:end].contiguous(),
                    a[start:end].contiguous(),
                    self.conv1d_weight,
                    conv_state,
                    self.A_log,
                    self.dt_bias,
                    ssm_state,
                    read_state_indices[start:end].contiguous(),
                    write_state_indices[start:end].contiguous(),
                    accepted[start:end].contiguous(),
                    self.norm_weight,
                    True,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        metadata = get_execution_context(GdnMetadata)
        if metadata is None:
            raise RuntimeError("Qwen3.5 GDN metadata is unavailable")
        state_cache = metadata.state_caches[self.layer_id]

        if isinstance(metadata, GdnPrefillMetadata):
            mixed_qkv, a, b, z = self._project_prefill_inputs(hidden)
            output = mega_gdn_prefill(
                mixed_qkv.contiguous(),
                b.contiguous(),
                a.contiguous(),
                z.contiguous(),
                self.conv1d_weight,
                state_cache.conv_state,
                self.A_log,
                self.dt_bias,
                metadata.conv_read_indices,
                metadata.conv_write_indices,
                metadata.ssm_read_indices,
                metadata.ssm_write_indices,
                state_cache.ssm_state,
                metadata.cu_seqlens.contiguous(),
                self.norm_weight,
                metadata.num_matrices,
            )
        elif isinstance(metadata, GdnSpecVerifyMetadata):
            tail_padding = metadata.num_tail_padding_tokens
            verify_hidden = hidden[:-tail_padding] if tail_padding else hidden
            output = self._spec_verify(
                verify_hidden,
                state_cache.conv_state,
                state_cache.ssm_state,
                metadata.read_state_indices,
                metadata.write_state_indices,
                metadata.num_accepted_tokens,
            )
            if tail_padding:
                output = torch.nn.functional.pad(output.reshape(-1, self.value_dim), (0, 0, 0, tail_padding))
        elif isinstance(metadata, GdnDecodeMetadata):
            output = self._decode(
                hidden,
                state_cache.conv_state,
                state_cache.ssm_state,
                metadata.read_state_indices,
                metadata.write_state_indices,
            )
        else:
            raise TypeError(f"Qwen3.5 GDN received unsupported metadata: {type(metadata).__name__}")
        return self.out_proj(output.reshape(-1, self.value_dim))


__all__ = [
    "Qwen3_5GatedDeltaNet",
    "mega_gdn_decode",
    "mega_gdn_mtp_decode",
    "mega_gdn_prefill",
]
