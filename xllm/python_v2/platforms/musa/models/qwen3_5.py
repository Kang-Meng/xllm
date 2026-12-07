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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import record_layer_event, wait_for_layer_load
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.ops.activation import silu_and_mul
from xllm.python_v2.platforms.musa.ops.attention.fa3 import PagedFA3Kernel
from xllm.python_v2.platforms.musa.ops.attention.gdn import Qwen3_5GatedDeltaNet
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import MusaAllReduceNorm, get_tp_all_reduce_norm
from xllm.python_v2.platforms.musa.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.musa.ops.fp8_linear import (
    MusaFP8ColumnParallelLinear,
    MusaFP8RowParallelLinear,
    MusaMixedGDNProjection,
    reserve_fp8_weight_storage,
)
from xllm.python_v2.platforms.musa.ops.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    prepare_column_parallel_weight,
)
from xllm.python_v2.platforms.musa.ops.normalization import GemmaRMSNorm
from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

    from xllm.python_v2.model_executor.runner import RunnerConfig


def _resolve_language_model_root(state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> str | None:
    return next(
        (
            prefix
            for prefix in ("model.language_model.", "language_model.model.", "model.", "")
            if lookup_state_tensor(state_dicts, prefix + "norm.weight") is not None
        ),
        None,
    )


def _load_fp8_shard(
    weight: torch.Tensor,
    scales: torch.Tensor,
    dim: int,
    rank: int,
    world_size: int,
    *,
    row_splits: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard weight and its 128x128 scales together, optionally splitting packed QKV first."""
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Invalid FP8 checkpoint shard topology")
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("expected an E4M3 FP8 matrix")
    if any(size % 128 for size in weight.shape) or tuple(scales.shape) != tuple(size // 128 for size in weight.shape):
        raise ValueError("expected aligned 128x128 weight blocks and matching scales")
    if scales.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected BF16 or FP32 block scales")
    splits = tuple(row_splits) if row_splits is not None else (weight.shape[0],)
    if sum(splits) != weight.shape[0] or any(size % 128 for size in splits):
        raise ValueError("packed projection boundaries must align to 128 rows")
    weights, block_scales = [], []
    for part, scale_part in zip(weight.split(splits, 0), scales.split([size // 128 for size in splits], 0)):
        if part.shape[dim] % (128 * world_size):
            raise ValueError("TP/CP shard boundaries must align to 128 elements")
        weights.append(part.narrow(dim, rank * (part.shape[dim] // world_size), part.shape[dim] // world_size))
        block_scales.append(
            scale_part.narrow(dim, rank * (scale_part.shape[dim] // world_size), scale_part.shape[dim] // world_size)
        )
    return torch.cat(weights, 0), torch.cat(block_scales, 0)


@dataclass(frozen=True)
class Qwen3_5Config:
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float = 1e-06
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    rope_scaling_mrope_section: tuple[int, ...] = ()
    rope_scaling_mrope_interleaved: bool = False
    max_position_embeddings: int = 262144
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    attention_bias: bool = False
    attn_output_gate: bool = True
    tie_word_embeddings: bool = False
    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    layers_to_capture: tuple[int, ...] = ()
    jev_prompt_attention: str = "causal"
    weight_quant_method: str = ""

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> Qwen3_5Config:
        d = merge_text_config(config)
        if int(d.get("num_experts", d.get("n_routed_experts", 0))) > 0:
            raise NotImplementedError("This migration supports dense Qwen3.5 models only")
        if any(int(d.get(name, 1)) != 1 for name in ("cp_size", "kv_split_size", "layerwise_split_size", "pp_size")):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 requires replicated KV and no CP or PP")
        quantization = d.get("quantization_config") or {}
        if not isinstance(quantization, Mapping):
            raise TypeError("quantization_config must be an object")
        quant_method = str(
            d.get("weight_quant_method") or d.get("quant_method") or quantization.get("quant_method", "")
        )
        if quant_method not in ("", "fp8"):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 supports BF16 or block-scaled FP8 weights")
        if quant_method == "fp8" and tuple(quantization.get("weight_block_size", (128, 128))) != (128, 128):
            raise NotImplementedError("MUSA Qwen3.5 FP8 requires 128x128 weight blocks")
        if bool(d.get("enable_eplb", False)) or bool(d.get("enable_mega_moe", False)):
            raise NotImplementedError("MUSA python_v2 Qwen3.5 does not support EPLB or MegaMoE")
        layers = int(d.get("n_layers", d.get("num_hidden_layers", 0)))
        kinds = derive_layer_types(d)
        parameters = d.get("rope_parameters") or {}
        scaling = d.get("rope_scaling")
        if not isinstance(parameters, Mapping):
            raise TypeError("rope_parameters must be an object")
        scaling = scaling if isinstance(scaling, Mapping) else {}
        tp, dp = (int(d.get("tp_size", 1)), int(d.get("dp_size", 1)))
        hidden = int(d.get("hidden_size", 0))
        heads = int(d.get("n_heads", d.get("num_attention_heads", 0)))
        cfg = cls(
            hidden_size=hidden,
            n_layers=layers,
            n_heads=heads,
            n_kv_heads=int(d.get("n_kv_heads", d.get("num_key_value_heads", 0))),
            head_dim=int(d.get("head_dim", hidden // max(heads, 1))),
            intermediate_size=int(d.get("intermediate_size", 0)),
            vocab_size=int(d.get("vocab_size", 248320)),
            layer_types=kinds,
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-06)),
            rope_theta=float(d.get("rope_theta", parameters.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(d.get("partial_rotary_factor", parameters.get("partial_rotary_factor", 0.25))),
            rope_scaling_mrope_section=tuple(
                d.get("rope_scaling_mrope_section", parameters.get("mrope_section", scaling.get("mrope_section", ())))
            ),
            rope_scaling_mrope_interleaved=bool(
                d.get(
                    "rope_scaling_mrope_interleaved",
                    parameters.get("mrope_interleaved", scaling.get("mrope_interleaved", False)),
                )
            ),
            max_position_embeddings=int(d.get("max_position_embeddings", 262144)),
            linear_conv_kernel_dim=int(d.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(d.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(d.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(d.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(d.get("linear_num_value_heads", 32)),
            attention_bias=bool(d.get("attention_bias", False)),
            attn_output_gate=bool(d.get("attn_output_gate", True)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            tp_size=tp,
            tp_rank=int(d.get("tp_rank", 0)),
            dp_size=dp,
            dp_rank=int(d.get("dp_rank", 0)),
            layers_to_capture=tuple(d.get("layers_to_capture", ())),
            jev_prompt_attention=str(d.get("jev_prompt_attention", "causal")),
            weight_quant_method=quant_method,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if min(self.hidden_size, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim, self.vocab_size) <= 0:
            raise ValueError("Invalid Qwen3.5 model dimensions")
        if (
            self.tp_size <= 0
            or self.dp_size <= 0
            or (not 0 <= self.tp_rank < self.tp_size)
            or (not 0 <= self.dp_rank < self.dp_size)
        ):
            raise ValueError("Invalid Qwen3.5 TP/DP topology")
        if len(self.layer_types) != self.n_layers or any(
            kind not in ("full_attention", "linear_attention") for kind in self.layer_types
        ):
            raise ValueError("Invalid Qwen3.5 layer layout")
        if self.jev_prompt_attention not in ("causal", "bidirectional"):
            raise ValueError("Invalid Qwen3.5 sparse step or attention mode")
        for count in (
            self.hidden_size,
            self.n_heads,
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.vocab_size,
        ):
            if count % self.tp_size:
                raise ValueError("Qwen3.5 hidden size, heads and vocabulary must divide TP size")
        if (
            min(
                self.linear_num_key_heads,
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
            )
            <= 0
            or self.linear_num_value_heads % self.linear_num_key_heads
        ):
            raise ValueError("GDN requires positive dimensions and an integral value-to-key head ratio")
        if (
            self.n_heads % self.n_kv_heads
            or (self.n_kv_heads >= self.tp_size and self.n_kv_heads % self.tp_size)
            or (self.n_kv_heads < self.tp_size and self.tp_size % self.n_kv_heads)
        ):
            raise ValueError("Invalid Qwen3.5 GQA topology")
        if len(self.rope_scaling_mrope_section) not in (0, 3):
            raise ValueError("mRoPE requires three axis sections")
        rotary = int(self.head_dim * self.partial_rotary_factor)
        if rotary <= 0 or rotary % 2 or rotary > self.head_dim:
            raise ValueError("Invalid Qwen3.5 partial rotary dimension")
        if self.rope_scaling_mrope_section and (
            min(self.rope_scaling_mrope_section) < 0 or sum(self.rope_scaling_mrope_section) != rotary // 2
        ):
            raise ValueError("mRoPE sections must cover the half rotary dimension")
        if len(set(self.layers_to_capture)) != len(self.layers_to_capture) or any(
            i < 0 or i >= self.n_layers for i in self.layers_to_capture
        ):
            raise ValueError("Invalid auxiliary hidden capture layer")
        if self.intermediate_size <= 0 or self.intermediate_size % self.tp_size:
            raise ValueError("Invalid dense MLP intermediate geometry")

    def head_split(self) -> tuple[int, int]:
        return (self.n_heads // self.tp_size, max(1, self.n_kv_heads // self.tp_size))


class Qwen3_5MLP(nn.Module):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        hidden, intermediate, tp = cfg.hidden_size, cfg.intermediate_size, cfg.tp_size
        self.tp_size = tp
        local = intermediate // tp
        self.gate_up_proj = ColumnParallelLinear(hidden, 2 * local, tp, dtype=dtype, device=device)
        self.down_proj = RowParallelLinear(local, hidden, tp, dtype=dtype, device=device)
        if cfg.weight_quant_method == "fp8":
            reserve_fp8_weight_storage(self.gate_up_proj)
            reserve_fp8_weight_storage(self.down_proj)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden)
        return self._forward_down(gate_up)

    def forward_quantized(self, quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward_quantized(quantized, scales)
        return self._forward_down(gate_up)

    def _forward_down(self, gate_up: torch.Tensor) -> torch.Tensor:
        if isinstance(self.down_proj, MusaFP8RowParallelLinear):
            from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import quantize_swiglu_fp8

            return self.down_proj.forward_quantized(*quantize_swiglu_fp8(gate_up))
        return self.down_proj(silu_and_mul(gate_up))


class Qwen3_5Attention(nn.Module):
    def __init__(
        self,
        cfg: Qwen3_5Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__()
        self.cfg, self.layer_id, self.rotary = cfg, layer_id, rotary
        self.num_heads, self.num_kv_heads = cfg.head_split()
        self.head_dim = cfg.head_dim
        self.q_size, self.kv_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.scale, self.causal = self.head_dim**-0.5, cfg.jev_prompt_attention == "causal"
        multiplier = 2 if cfg.attn_output_gate else 1
        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size,
            multiplier * self.q_size + 2 * self.kv_size,
            cfg.tp_size,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.o_proj = RowParallelLinear(
            self.q_size, cfg.hidden_size, cfg.tp_size, bias=cfg.attention_bias, dtype=dtype, device=device
        )
        if cfg.weight_quant_method == "fp8":
            reserve_fp8_weight_storage(self.qkv_proj)
            reserve_fp8_weight_storage(self.o_proj)
        self.q_norm, self.k_norm = (
            GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device) for _ in range(2)
        )
        self.attn = PagedFA3Kernel()

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        *,
        quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        if quantized_input is None:
            qkv = self.qkv_proj(hidden)
        else:
            if not isinstance(self.qkv_proj, MusaFP8ColumnParallelLinear):
                raise ValueError("Quantized attention input requires an FP8 QKV projection")
            qkv = self.qkv_proj.forward_quantized(*quantized_input)
        fused = (
            hidden.device.type == "musa"
            and self.head_dim == 256
            and self.rotary.rotary_dim == 64
            and qkv.dtype == torch.bfloat16
        )
        if fused:
            from xllm.python_v2.platforms.musa.ops.tilelang.gemma_qk_norm_rope import fused_qk_norm_rope

            fused_qk_norm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary.cos_sin_cache,
                positions,
                self.num_heads,
                self.num_kv_heads,
                cfg.attn_output_gate,
                cfg.rms_norm_eps,
                cfg.rope_scaling_mrope_section,
                cfg.rope_scaling_mrope_interleaved,
            )
        if cfg.attn_output_gate:
            q_gate, k, v = qkv.split((2 * self.q_size, self.kv_size, self.kv_size), dim=-1)
            q, gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        else:
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q, gate = q.view(-1, self.num_heads, self.head_dim), None
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        if not fused:
            q, k = self.rotary(positions, self.q_norm(q)), self.rotary(positions, self.k_norm(k))
        attn_output = self.attn.execute(q, k, v, self)
        if gate is not None:
            attn_output = (attn_output.view_as(gate) * torch.sigmoid(gate)).reshape(-1, self.q_size)
        return self.o_proj(attn_output, output=output)


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Qwen3_5Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__()
        self.layer_id, self.layer_type = layer_id, cfg.layer_types[layer_id]
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(cfg, layer_id, dtype, device, rotary)
        else:
            self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_id, dtype, device)
        self.mlp = Qwen3_5MLP(cfg, dtype, device)
        self._tp_norm: MusaAllReduceNorm | None = None

    def forward(
        self, hidden: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wait_for_layer_load(self.layer_id)
        projection = self.self_attn.qkv_proj if self.layer_type == "full_attention" else self.linear_attn.in_proj
        fused_input = (
            isinstance(projection, (MusaFP8ColumnParallelLinear, MusaMixedGDNProjection))
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.shape[0] > 0
            and 0 < hidden.shape[-1] <= 8192
            and hidden.shape[-1] % 128 == 0
        )
        quantized_input = None
        if fused_input:
            quantized, scales, normalized_hidden, residual = self.input_layernorm.forward_quantized(
                hidden, residual, keep_hidden=self.layer_type == "linear_attention"
            )
            if normalized_hidden is not None:
                hidden = normalized_hidden
            quantized_input = quantized, scales
        elif residual is None:
            residual, hidden = hidden, self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        output = None if self._tp_norm is None else self._tp_norm.projection_output(hidden.shape[0])
        hidden = (
            self.self_attn(positions, hidden, quantized_input=quantized_input, output=output)
            if self.layer_type == "full_attention"
            else self.linear_attn(hidden, quantized_input=quantized_input, projection_output=output)
        )
        if self._tp_norm is not None:
            norm = self.post_attention_layernorm
            if (
                self._tp_norm.can_fuse(hidden)
                and hidden.shape[-1] % 128 == 0
                and isinstance(self.mlp.gate_up_proj, MusaFP8ColumnParallelLinear)
            ):
                quantized, scales, residual = self._tp_norm.forward_quantized(hidden, residual, norm.weight, norm.eps)
                return self.mlp.forward_quantized(quantized, scales), residual
            if self._tp_norm.can_fuse(hidden):
                hidden, residual = self._tp_norm.forward(hidden, residual, norm.weight, norm.eps)
                return self.mlp(hidden), residual
            distributed.tp_all_reduce(hidden)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


class Qwen3_5Model(nn.Module):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.dtype, self.device = dtype, device
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // cfg.tp_size, cfg.tp_size, dtype=dtype, device=device
        )
        self.rotary = PartialRotaryEmbedding(
            cfg.head_dim,
            int(cfg.head_dim * cfg.partial_rotary_factor),
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype,
            device,
            mrope_section=cfg.rope_scaling_mrope_section,
            mrope_interleaved=cfg.rope_scaling_mrope_interleaved,
        )
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(cfg, i, dtype, device, self.rotary) for i in range(cfg.n_layers)
        )
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim != 1 and (
            positions.ndim != 2 or positions.shape[0] != 3 or not self.cfg.rope_scaling_mrope_section
        ):
            raise ValueError("Qwen3.5 mRoPE positions require [3, tokens] and three configured sections")
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        if hidden.ndim != 2 or positions.shape[-1] != hidden.shape[0]:
            raise ValueError("Qwen3.5 positions and embeddings must share token rows")
        residual = None
        captures = {layer: slot for slot, layer in enumerate(self.cfg.layers_to_capture)}
        auxiliary = hidden.new_empty(hidden.shape[0], hidden.shape[1] * len(captures)) if captures else None
        for layer_id, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions)
            record_layer_event(layer_id)
            if auxiliary is not None and layer_id in captures:
                torch.add(
                    hidden,
                    residual,
                    out=auxiliary[:, captures[layer_id] * hidden.shape[1] : (captures[layer_id] + 1) * hidden.shape[1]],
                )
        hidden, _ = self.norm(hidden, residual)
        return hidden if auxiliary is None else (hidden, auxiliary)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        """Load the Qwen3.5 backbone using its checkpoint and TP layout."""
        rank = self.cfg.tp_rank if tp_rank is None else tp_rank
        world = self.cfg.tp_size if tp_size is None else tp_size
        if rank != self.cfg.tp_rank or world != self.cfg.tp_size:
            raise ValueError("Checkpoint TP topology does not match model configuration")

        root = _resolve_language_model_root(state_dicts)
        if root is None:
            raise KeyError("Qwen3.5 checkpoint must contain norm.weight under a supported language-model root")

        def tensor(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            value = lookup_state_tensor(state_dicts, root + name)
            if value is None:
                raise KeyError(f"checkpoint tensor not found: {root}{name}")
            if tuple(value.shape) != shape:
                raise ValueError(f"checkpoint tensor {root}{name} has shape {tuple(value.shape)}, expected {shape}")
            return value

        def copy(parameter: torch.Tensor, value: torch.Tensor, name: str) -> None:
            if parameter.shape != value.shape:
                raise ValueError(
                    f"checkpoint tensor {name} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}"
                )
            parameter.copy_(value)

        def shard(value: torch.Tensor, dim: int, shard_rank: int = rank, shard_world: int = world) -> torch.Tensor:
            if value.size(dim) % shard_world:
                raise ValueError(f"checkpoint tensor dimension {dim} is not divisible by tp_size")
            width = value.size(dim) // shard_world
            return value.narrow(dim, shard_rank * width, width)

        def fp8(
            name: str,
            shape: tuple[int, int],
            dim: int,
            shard_rank: int = rank,
            shard_world: int = world,
            row_splits: Sequence[int] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            scales_shape = tuple(size // 128 for size in shape)
            return _load_fp8_shard(
                tensor(name, shape),
                tensor(name.removesuffix(".weight") + ".weight_scale_inv", scales_shape),
                dim,
                shard_rank,
                shard_world,
                row_splits=row_splits,
            )

        hidden = self.cfg.hidden_size
        head_dim = self.cfg.head_dim
        q_rows = self.cfg.n_heads * head_dim
        kv_rows = self.cfg.n_kv_heads * head_dim
        kv_rank = rank if self.cfg.n_kv_heads >= world else rank // (world // self.cfg.n_kv_heads)
        kv_world = world if self.cfg.n_kv_heads >= world else self.cfg.n_kv_heads
        embedding = tensor("embed_tokens.weight", (self.cfg.vocab_size, hidden))
        copy(self.embed_tokens.weight, shard(embedding, 1), "embed_tokens.weight")

        for layer_id, layer in enumerate(self.layers):
            prefix = f"layers.{layer_id}."
            copy(
                layer.input_layernorm.weight,
                tensor(prefix + "input_layernorm.weight", (hidden,)),
                prefix + "input_layernorm.weight",
            )
            copy(
                layer.post_attention_layernorm.weight,
                tensor(prefix + "post_attention_layernorm.weight", (hidden,)),
                prefix + "post_attention_layernorm.weight",
            )
            if layer.layer_type == "full_attention":
                self._load_full_attention(
                    layer,
                    prefix + "self_attn.",
                    tensor,
                    copy,
                    shard,
                    q_rows,
                    kv_rows,
                    kv_rank,
                    kv_world,
                    fp8,
                )
            else:
                self._load_gdn(layer, prefix + "linear_attn.", tensor, copy, shard, fp8)
            self._load_mlp(layer.mlp, prefix + "mlp.", tensor, copy, shard, fp8)
        copy(self.norm.weight, tensor("norm.weight", (hidden,)), "norm.weight")

    def _load_full_attention(
        self,
        layer: Qwen3_5DecoderLayer,
        prefix: str,
        tensor: Any,
        copy: Any,
        shard: Any,
        q_rows: int,
        kv_rows: int,
        kv_rank: int,
        kv_world: int,
        fp8: Any,
    ) -> None:
        module = layer.self_attn
        q_multiplier = 2 if self.cfg.attn_output_gate else 1
        hidden = self.cfg.hidden_size
        if self.cfg.weight_quant_method == "fp8":
            module.qkv_proj = MusaFP8ColumnParallelLinear(
                module.qkv_proj,
                [
                    fp8(prefix + "q_proj.weight", (q_multiplier * q_rows, hidden), 0),
                    fp8(prefix + "k_proj.weight", (kv_rows, hidden), 0, kv_rank, kv_world),
                    fp8(prefix + "v_proj.weight", (kv_rows, hidden), 0, kv_rank, kv_world),
                ],
            )
            module.o_proj = MusaFP8RowParallelLinear(module.o_proj, fp8(prefix + "o_proj.weight", (hidden, q_rows), 1))
        else:
            query = shard(tensor(prefix + "q_proj.weight", (q_multiplier * q_rows, hidden)), 0)
            key = shard(tensor(prefix + "k_proj.weight", (kv_rows, hidden)), 0, kv_rank, kv_world)
            value = shard(tensor(prefix + "v_proj.weight", (kv_rows, hidden)), 0, kv_rank, kv_world)
            copy(module.qkv_proj.weight, torch.cat((query, key, value)), prefix + "qkv_proj.weight")
            copy(
                module.o_proj.weight,
                shard(tensor(prefix + "o_proj.weight", (hidden, q_rows)), 1),
                prefix + "o_proj.weight",
            )
            module.qkv_proj.weight.data = prepare_column_parallel_weight(module.qkv_proj.weight.data)
        if module.qkv_proj.bias is not None:
            q_bias = shard(tensor(prefix + "q_proj.bias", (q_multiplier * q_rows,)), 0)
            k_bias = shard(tensor(prefix + "k_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            v_bias = shard(tensor(prefix + "v_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            copy(module.qkv_proj.bias, torch.cat((q_bias, k_bias, v_bias)), prefix + "qkv_proj.bias")
        if module.o_proj.bias is not None:
            copy(module.o_proj.bias, tensor(prefix + "o_proj.bias", (hidden,)), prefix + "o_proj.bias")
        copy(module.q_norm.weight, tensor(prefix + "q_norm.weight", (self.cfg.head_dim,)), prefix + "q_norm.weight")
        copy(module.k_norm.weight, tensor(prefix + "k_norm.weight", (self.cfg.head_dim,)), prefix + "k_norm.weight")
        module.o_proj.process_weights_after_loading()

    def _load_gdn(self, layer: Qwen3_5DecoderLayer, prefix: str, tensor: Any, copy: Any, shard: Any, fp8: Any) -> None:
        module = layer.linear_attn
        key_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        value_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        conv_dim = 2 * key_dim + value_dim
        hidden = self.cfg.hidden_size
        heads = self.cfg.linear_num_value_heads

        def shard_qkv(value: torch.Tensor) -> torch.Tensor:
            return torch.cat([shard(part, 0) for part in value.split((key_dim, key_dim, value_dim), dim=0)])

        if self.cfg.weight_quant_method == "fp8":
            qkv_z = MusaFP8ColumnParallelLinear.from_parts(
                [
                    fp8(prefix + "in_proj_qkv.weight", (conv_dim, hidden), 0, row_splits=(key_dim, key_dim, value_dim)),
                    fp8(prefix + "in_proj_z.weight", (value_dim, hidden), 0),
                ],
                in_features=hidden,
                out_features_per_partition=module.conv_dim + module.value_dim,
                tp_size=self.cfg.tp_size,
                device=self.device,
            )
            ba = ColumnParallelLinear(
                hidden, 2 * module.num_v_heads, self.cfg.tp_size, dtype=self.dtype, device=self.device
            )
            b = shard(tensor(prefix + "in_proj_b.weight", (heads, hidden)), 0)
            a = shard(tensor(prefix + "in_proj_a.weight", (heads, hidden)), 0)
            if b.dtype != torch.bfloat16 or a.dtype != torch.bfloat16:
                raise ValueError("MUSA FP8 GDN requires BF16 B/A gate weights")
            copy(ba.weight, torch.cat((b, a)), prefix + "in_proj_ba.weight")
            module.in_proj = MusaMixedGDNProjection(qkv_z, ba)
            module.out_proj = MusaFP8RowParallelLinear(
                module.out_proj, fp8(prefix + "out_proj.weight", (hidden, value_dim), 1)
            )
        else:
            qkv, z, b, a = module.in_proj.weight.split(module._projection_sizes, dim=0)
            copy(
                qkv, shard_qkv(tensor(prefix + "in_proj_qkv.weight", (conv_dim, hidden))), prefix + "in_proj_qkv.weight"
            )
            for name, parameter, shape in (
                ("in_proj_z", z, (value_dim, hidden)),
                ("in_proj_b", b, (heads, hidden)),
                ("in_proj_a", a, (heads, hidden)),
            ):
                copy(parameter, shard(tensor(prefix + name + ".weight", shape), 0), prefix + name + ".weight")
            copy(
                module.out_proj.weight,
                shard(tensor(prefix + "out_proj.weight", (hidden, value_dim)), 1),
                prefix + "out_proj.weight",
            )
            module.in_proj.weight.data = prepare_column_parallel_weight(module.in_proj.weight.data)
        copy(
            module.conv1d_weight,
            shard_qkv(tensor(prefix + "conv1d.weight", (conv_dim, 1, self.cfg.linear_conv_kernel_dim)).squeeze(1)),
            prefix + "conv1d.weight",
        )
        copy(module.A_log, shard(tensor(prefix + "A_log", (heads,)), 0), prefix + "A_log")
        copy(module.dt_bias, shard(tensor(prefix + "dt_bias", (heads,)), 0), prefix + "dt_bias")
        copy(
            module.norm_weight,
            tensor(prefix + "norm.weight", (self.cfg.linear_value_head_dim,)),
            prefix + "norm.weight",
        )
        module.out_proj.process_weights_after_loading()

    def _load_mlp(self, module: Qwen3_5MLP, prefix: str, tensor: Any, copy: Any, shard: Any, fp8: Any) -> None:
        intermediate, hidden = self.cfg.intermediate_size, self.cfg.hidden_size
        if self.cfg.weight_quant_method == "fp8":
            module.gate_up_proj = MusaFP8ColumnParallelLinear(
                module.gate_up_proj,
                [fp8(prefix + name + ".weight", (intermediate, hidden), 0) for name in ("gate_proj", "up_proj")],
            )
            module.down_proj = MusaFP8RowParallelLinear(
                module.down_proj, fp8(prefix + "down_proj.weight", (hidden, intermediate), 1)
            )
        else:
            gate = shard(tensor(prefix + "gate_proj.weight", (intermediate, hidden)), 0)
            up = shard(tensor(prefix + "up_proj.weight", (intermediate, hidden)), 0)
            copy(module.gate_up_proj.weight, torch.cat((gate, up)), prefix + "gate_up_proj.weight")
            copy(
                module.down_proj.weight,
                shard(tensor(prefix + "down_proj.weight", (hidden, intermediate)), 1),
                prefix + "down_proj.weight",
            )
            module.gate_up_proj.weight.data = prepare_column_parallel_weight(module.gate_up_proj.weight.data)
        module.down_proj.process_weights_after_loading()


class Qwen3_5ForCausalLM(PyModelBase):
    model_class: type[Qwen3_5Model] = Qwen3_5Model

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        config = merge_text_config(config)
        device = str(config.get("device", "musa"))
        if device.split(":", 1)[0] == "musa":
            import torch_musa  # noqa: F401
        self.device = torch.device(device)
        self.dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        if self.dtype != torch.bfloat16:
            raise NotImplementedError("MUSA Qwen3.5 requires BF16 model activations")
        self.cfg = Qwen3_5Config.from_dict(config)
        self.model = self.model_class(self.cfg, self.dtype, self.device)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.cfg.tp_size,
            self.cfg.tp_size,
            gather_output=True,
            dtype=self.dtype,
            device=self.device,
        )
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, positions, input_embedding)

    def initialize_tp_norm(self, config: RunnerConfig) -> None:
        if self.cfg.attention_bias:
            return
        max_rows = max(
            (
                int(config.model_config.get("max_tokens_per_batch", 2048)),
                config.max_seqs_per_batch * config.query_width,
                *config.graph_capture_sizes,
            )
        )
        communicator = get_tp_all_reduce_norm(self.device, self.cfg.hidden_size, self.cfg.tp_size, max_rows)
        if communicator is None:
            return
        for layer in self.model.layers:
            layer._tp_norm = communicator
            projection = layer.self_attn.o_proj if layer.layer_type == "full_attention" else layer.linear_attn.out_proj
            projection.reduce_results = False

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        """Model operator constraints; MusaGraphRunner owns batch and capture policy."""
        metadata = inputs.metadata
        return (inputs.positions.ndim == 1 or bool(self.cfg.rope_scaling_mrope_section)) and metadata is not None

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        self.model.load_weights(state_dicts, tp_rank, tp_size)
        rank = self.cfg.tp_rank if tp_rank is None else tp_rank
        world = self.cfg.tp_size if tp_size is None else tp_size

        root = _resolve_language_model_root(state_dicts) or ""
        head = lookup_state_tensor(state_dicts, "lm_head.weight")
        if head is None and self.cfg.tie_word_embeddings:
            head = lookup_state_tensor(state_dicts, root + "embed_tokens.weight")
        if head is None:
            raise KeyError("Qwen3.5 checkpoint output-head weight 'lm_head.weight' not found")
        if tuple(head.shape) != (self.cfg.vocab_size, self.cfg.hidden_size):
            raise ValueError("Qwen3.5 LM-head weight shape mismatch")
        rows = self.cfg.vocab_size // world
        self.lm_head.weight.copy_(head.narrow(0, rank * rows, rows))

        self.lm_head.weight.data = prepare_column_parallel_weight(self.lm_head.weight.data)
