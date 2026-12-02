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

"""Qwen3.5 dense-text target model for python_v2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import record_layer_event, wait_for_layer_load
from xllm.python_v2.platforms.npu.ops.activation import silu_and_mul
from xllm.python_v2.platforms.npu.ops.attention.fia import PagedFIAKernel
from xllm.python_v2.platforms.npu.ops.attention.gdn import Qwen3_5GatedDeltaNet
from xllm.python_v2.platforms.npu.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, RowParallelLinear, prepare_weights_nz
from xllm.python_v2.platforms.npu.ops.normalization import GemmaRMSNorm
from xllm.python_v2.platforms.npu.ops.rotary import (
    PartialRotaryEmbedding,
    build_split_qkv_rmsnorm_mrope_gather_pattern,
    has_split_qkv_rmsnorm_mrope_specialization,
    split_qkv_rmsnorm_mrope,
)

from .base import PyModelBase

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


@dataclass
class Qwen3_5Config:
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    rope_scaling_mrope_section: list[int]
    rope_scaling_mrope_interleaved: bool
    max_position_embeddings: int
    vocab_size: int
    layer_types: tuple[str, ...]
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    attention_bias: bool
    attn_output_gate: bool
    tie_word_embeddings: bool
    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    layers_to_capture: tuple[int, ...] = ()
    jev_prompt_attention: str = "causal"
    num_speculative_tokens: int = 0

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> Qwen3_5Config:
        text_config = config.get("text_config")
        if text_config is not None and not isinstance(text_config, Mapping):
            raise TypeError("text_config must be an object")
        source: dict[str, object] = dict(text_config or {})
        for key, value in config.items():
            if key not in {"text_config", "vision_config"}:
                source.setdefault(key, value)

        def pick(*names: str, default: object = None) -> object:
            for name in names:
                value = source.get(name)
                if value is not None:
                    return value
            return default

        n_layers = int(pick("n_layers", "num_hidden_layers", default=0))
        interval = int(pick("full_attention_interval", default=4))
        layer_types = tuple(str(value) for value in pick("layer_types", default=()))
        if not layer_types:
            layer_types = tuple(
                "full_attention" if (layer_id + 1) % interval == 0 else "linear_attention"
                for layer_id in range(n_layers)
            )
        if len(layer_types) != n_layers:
            raise ValueError("layer_types must contain one entry per hidden layer")
        if any(layer_type not in ("full_attention", "linear_attention") for layer_type in layer_types):
            raise ValueError("unsupported Qwen3.5 layer type")
        rope_parameters = source.get("rope_parameters") or {}
        if not isinstance(rope_parameters, dict):
            raise ValueError("rope_parameters must be an object")
        # C++ ModelArgs exposes the legacy scalar ``rope_scaling`` field;
        # model configs use ``rope_parameters`` for the structured values.
        # Ignore that scalar instead of rejecting a valid HF config.
        rope_scaling_value = source.get("rope_scaling")
        rope_scaling = rope_scaling_value if isinstance(rope_scaling_value, dict) else {}
        mrope_section = pick(
            "rope_scaling_mrope_section",
            default=rope_parameters.get("mrope_section", rope_scaling.get("mrope_section", ())),
        )
        mrope_interleaved = pick(
            "rope_scaling_mrope_interleaved",
            default=rope_parameters.get("mrope_interleaved", rope_scaling.get("mrope_interleaved", False)),
        )
        jev_prompt_attention = str(pick("jev_prompt_attention", default="causal"))
        if jev_prompt_attention not in ("causal", "bidirectional"):
            raise ValueError("jev_prompt_attention must be causal or bidirectional")
        return cls(
            hidden_size=int(pick("hidden_size", default=0)),
            n_layers=n_layers,
            n_heads=int(pick("n_heads", "num_attention_heads", default=0)),
            n_kv_heads=int(pick("n_kv_heads", "num_key_value_heads", default=0)),
            head_dim=int(pick("head_dim", default=0)),
            intermediate_size=int(pick("intermediate_size", default=0)),
            rms_norm_eps=float(pick("rms_norm_eps", default=1e-6)),
            rope_theta=float(pick("rope_theta", default=rope_parameters.get("rope_theta", 1e7))),
            partial_rotary_factor=float(
                pick("partial_rotary_factor", default=rope_parameters.get("partial_rotary_factor", 0.25))
            ),
            rope_scaling_mrope_section=[int(value) for value in mrope_section],
            rope_scaling_mrope_interleaved=bool(mrope_interleaved),
            max_position_embeddings=int(pick("max_position_embeddings", default=262144)),
            vocab_size=int(pick("vocab_size", default=0)),
            layer_types=layer_types,
            linear_conv_kernel_dim=int(pick("linear_conv_kernel_dim", default=4)),
            linear_key_head_dim=int(pick("linear_key_head_dim", default=128)),
            linear_value_head_dim=int(pick("linear_value_head_dim", default=128)),
            linear_num_key_heads=int(pick("linear_num_key_heads", default=16)),
            linear_num_value_heads=int(pick("linear_num_value_heads", default=32)),
            attention_bias=bool(pick("attention_bias", default=False)),
            attn_output_gate=bool(pick("attn_output_gate", default=True)),
            tie_word_embeddings=bool(pick("tie_word_embeddings", default=False)),
            tp_size=int(pick("tp_size", default=1)),
            tp_rank=int(pick("tp_rank", default=0)),
            dp_size=int(pick("dp_size", default=1)),
            dp_rank=int(pick("dp_rank", default=0)),
            layers_to_capture=tuple(int(layer_id) for layer_id in pick("layers_to_capture", default=())),
            jev_prompt_attention=jev_prompt_attention,
            num_speculative_tokens=int(pick("num_speculative_tokens", default=0)),
        )

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.n_layers <= 0 or self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("invalid Qwen3.5 model dimensions")
        if self.head_dim <= 0 or self.head_dim % 2 or self.intermediate_size <= 0 or self.vocab_size <= 0:
            raise ValueError("invalid Qwen3.5 head, MLP, or vocabulary dimensions")
        if self.tp_size <= 0 or self.dp_size <= 0:
            raise ValueError("parallel sizes must be positive")
        if not 0 <= self.tp_rank < self.tp_size or not 0 <= self.dp_rank < self.dp_size:
            raise ValueError("parallel ranks must be within their configured sizes")
        for name, count in (
            ("hidden size", self.hidden_size),
            ("attention heads", self.n_heads),
            ("linear key heads", self.linear_num_key_heads),
            ("linear value heads", self.linear_num_value_heads),
            ("dense intermediate size", self.intermediate_size),
            ("vocabulary size", self.vocab_size),
        ):
            if count % self.tp_size:
                raise ValueError(f"{name} must be divisible by tp_size")
        if self.n_kv_heads >= self.tp_size:
            if self.n_kv_heads % self.tp_size:
                raise ValueError("KV heads must be divisible by tp_size")
        elif self.tp_size % self.n_kv_heads:
            raise ValueError("tp_size must be divisible by replicated KV heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("attention heads must be divisible by KV heads")
        if len(self.rope_scaling_mrope_section) not in (0, 3):
            raise ValueError("Qwen3.5 mRoPE sections must be empty or three-axis")
        if self.layers_to_capture and any(not 0 <= layer_id < self.n_layers for layer_id in self.layers_to_capture):
            raise ValueError("layers_to_capture contains an invalid layer id")

    def head_split(self) -> tuple[int, int]:
        num_heads = self.n_heads // self.tp_size
        if self.n_kv_heads >= self.tp_size:
            return num_heads, self.n_kv_heads // self.tp_size
        return num_heads, 1

    @property
    def full_attention_layer_ids(self) -> tuple[int, ...]:
        return tuple(layer_id for layer_id, kind in enumerate(self.layer_types) if kind == "full_attention")

    @property
    def linear_attention_layer_ids(self) -> tuple[int, ...]:
        return tuple(layer_id for layer_id, kind in enumerate(self.layer_types) if kind == "linear_attention")


class _AuxHiddenCapture:
    def __init__(self, layer_ids: tuple[int, ...]) -> None:
        self._slots = {layer_id: index for index, layer_id in enumerate(layer_ids)}

    @property
    def enabled(self) -> bool:
        return bool(self._slots)

    def allocate(self, hidden: torch.Tensor) -> torch.Tensor | None:
        if not self.enabled:
            return None
        return hidden.new_empty((*hidden.shape[:-1], hidden.shape[-1] * len(self._slots)))

    def capture(
        self,
        layer_id: int,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        buffer: torch.Tensor | None,
    ) -> None:
        slot_id = self._slots.get(layer_id)
        if slot_id is None:
            return
        if buffer is None:
            raise RuntimeError("Qwen3.5 auxiliary-hidden buffer is missing")
        hidden_size = hidden.shape[-1]
        slot = buffer.narrow(-1, slot_id * hidden_size, hidden_size)
        if residual is None:
            slot.copy_(hidden)
        else:
            torch.add(hidden, residual, out=slot)


class Qwen3_5MLP(nn.Module):
    def __init__(self, cfg: Qwen3_5Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        local_intermediate = cfg.intermediate_size // cfg.tp_size
        self.gate_up_proj = ColumnParallelLinear(
            cfg.hidden_size,
            2 * local_intermediate,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )
        self.down_proj = RowParallelLinear(
            local_intermediate,
            cfg.hidden_size,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(silu_and_mul(self.gate_up_proj(hidden)))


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
        self.layer_id = layer_id
        self.num_heads, self.num_kv_heads = cfg.head_split()
        self.head_dim = cfg.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5
        self.causal = cfg.jev_prompt_attention == "causal"
        self.output_gate = cfg.attn_output_gate
        rotary_dim = int(self.head_dim * cfg.partial_rotary_factor)
        self._fused_qkv_enabled = (
            device.type in ("npu", "privateuseone")
            and dtype == torch.bfloat16
            and self.output_gate
            and len(cfg.rope_scaling_mrope_section) == 3
            and rotary_dim > 0
            and has_split_qkv_rmsnorm_mrope_specialization(
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        )
        self._weights_reordered = False
        gather_pattern = None
        if self._fused_qkv_enabled:
            gather_pattern = build_split_qkv_rmsnorm_mrope_gather_pattern(
                rotary_dim,
                cfg.rope_scaling_mrope_section,
                cfg.rope_scaling_mrope_interleaved,
                device,
            )
        self.register_buffer("_mrope_gather_pattern", gather_pattern, persistent=False)
        q_multiplier = 2 if self.output_gate else 1
        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size,
            q_multiplier * self.q_size + 2 * self.kv_size,
            cfg.tp_size,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.o_proj = RowParallelLinear(
            self.q_size,
            cfg.hidden_size,
            cfg.tp_size,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.rotary = rotary
        self.attn = PagedFIAKernel()

    def finish_loading(self) -> None:
        """Apply the Q/G row order required by the fused QKV operator."""
        self.o_proj.process_weights_after_loading()
        if not self._fused_qkv_enabled or self._weights_reordered:
            return
        with torch.no_grad():
            hidden_size = self.qkv_proj.weight.shape[1]
            qg_rows = self.qkv_proj.weight[: 2 * self.q_size]
            qg_by_head = qg_rows.view(self.num_heads, 2 * self.head_dim, hidden_size)
            query = qg_by_head[:, : self.head_dim]
            gate = qg_by_head[:, self.head_dim :]
            qg_rows.copy_(torch.cat((query.reshape(self.q_size, hidden_size), gate.reshape(self.q_size, hidden_size))))
            if self.qkv_proj.bias is not None:
                qg_bias = self.qkv_proj.bias[: 2 * self.q_size]
                bias_by_head = qg_bias.view(self.num_heads, 2 * self.head_dim)
                query_bias = bias_by_head[:, : self.head_dim]
                gate_bias = bias_by_head[:, self.head_dim :]
                qg_bias.copy_(torch.cat((query_bias.reshape(self.q_size), gate_bias.reshape(self.q_size))))
            self.q_norm.weight.add_(1.0)
            self.k_norm.weight.add_(1.0)
        self._weights_reordered = True

    def forward(self, positions: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if not self._fused_qkv_enabled:
            return self._forward_standard(positions, hidden)

        mrope_cos_sin = self.rotary.build_mrope_cos_sin(positions)
        qkvg = self.qkv_proj(hidden)
        query, key, value, gate = split_qkv_rmsnorm_mrope(
            qkvg,
            self.q_norm.weight,
            self.k_norm.weight,
            mrope_cos_sin,
            self._mrope_gather_pattern,
            self.q_norm.eps,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )
        num_tokens = qkvg.shape[0]
        output = self.attn.execute(
            query.view(num_tokens, self.q_size),
            key.view(num_tokens, self.kv_size),
            value.view(num_tokens, self.kv_size),
            self,
        )
        output = output * torch.sigmoid(gate.view(num_tokens, self.q_size))
        return self.o_proj(output)

    def _forward_standard(self, positions: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden)
        if self.output_gate:
            q_gate, key, value = qkv.split((2 * self.q_size, self.kv_size, self.kv_size), dim=-1)
            query, gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        else:
            query, key, value = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            query = query.view(-1, self.num_heads, self.head_dim)
            gate = None
        query = self.rotary(positions, self.q_norm(query)).reshape(-1, self.q_size)
        key = self.rotary(positions, self.k_norm(key.view(-1, self.num_kv_heads, self.head_dim))).reshape(
            -1, self.kv_size
        )
        output = self.attn.execute(query, key, value, self)
        if gate is not None:
            output = output * torch.sigmoid(gate.reshape(-1, self.q_size))
        return self.o_proj(output)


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
        self.layer_id = layer_id
        self.layer_type = cfg.layer_types[layer_id]
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(cfg, layer_id, dtype, device, rotary)
        else:
            self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_id, dtype, device)
        self.mlp = Qwen3_5MLP(cfg, dtype, device)

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wait_for_layer_load(self.layer_id)
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(positions, hidden) if self.layer_type == "full_attention" else self.linear_attn(hidden)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


class Qwen3_5Model(nn.Module):
    def __init__(
        self,
        cfg: Qwen3_5Config,
        dtype: torch.dtype,
        device: torch.device,
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.dtype = dtype
        self.device = device
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // cfg.tp_size,
            cfg.tp_size,
            dtype=dtype,
            device=device,
        )
        self.rotary = PartialRotaryEmbedding(
            cfg.head_dim,
            int(cfg.head_dim * cfg.partial_rotary_factor),
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype,
            device,
        )
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(cfg, layer_id, dtype, device, self.rotary) for layer_id in range(cfg.n_layers)
        )
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.aux_hidden_capture = _AuxHiddenCapture(cfg.layers_to_capture)
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        positions = positions.to(torch.int64).contiguous()
        residual: torch.Tensor | None = None
        aux_buffer = self.aux_hidden_capture.allocate(hidden)
        for layer_id, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions)
            record_layer_event(layer_id)
            self.aux_hidden_capture.capture(layer_id, hidden, residual, aux_buffer)
        hidden, _ = self.norm(hidden, residual)
        return hidden if aux_buffer is None else (hidden, aux_buffer)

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

        def lookup(name: str) -> torch.Tensor | None:
            for state in state_dicts:
                if isinstance(state, Mapping):
                    if name in state:
                        return state[name]
                elif state.has(name):
                    return state.get_tensor(name)
            return None

        root = next(
            (
                prefix
                for prefix in ("model.language_model.", "language_model.model.", "model.", "")
                if lookup(prefix + "norm.weight") is not None
            ),
            None,
        )
        if root is None:
            raise KeyError("Qwen3.5 checkpoint must contain norm.weight under a supported language-model root")

        def tensor(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            value = lookup(root + name)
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
                )
            else:
                self._load_gdn(layer, prefix + "linear_attn.", tensor, copy, shard)
            self._load_mlp(layer.mlp, prefix + "mlp.", tensor, copy, shard)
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
    ) -> None:
        module = layer.self_attn
        q_multiplier = 2 if self.cfg.attn_output_gate else 1
        query = shard(tensor(prefix + "q_proj.weight", (q_multiplier * q_rows, self.cfg.hidden_size)), 0)
        key = shard(tensor(prefix + "k_proj.weight", (kv_rows, self.cfg.hidden_size)), 0, kv_rank, kv_world)
        value = shard(tensor(prefix + "v_proj.weight", (kv_rows, self.cfg.hidden_size)), 0, kv_rank, kv_world)
        copy(module.qkv_proj.weight, torch.cat((query, key, value)), prefix + "qkv_proj.weight")
        if module.qkv_proj.bias is not None:
            q_bias = shard(tensor(prefix + "q_proj.bias", (q_multiplier * q_rows,)), 0)
            k_bias = shard(tensor(prefix + "k_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            v_bias = shard(tensor(prefix + "v_proj.bias", (kv_rows,)), 0, kv_rank, kv_world)
            copy(module.qkv_proj.bias, torch.cat((q_bias, k_bias, v_bias)), prefix + "qkv_proj.bias")
        copy(
            module.o_proj.weight,
            shard(tensor(prefix + "o_proj.weight", (self.cfg.hidden_size, q_rows)), 1),
            prefix + "o_proj.weight",
        )
        if module.o_proj.bias is not None:
            copy(module.o_proj.bias, tensor(prefix + "o_proj.bias", (self.cfg.hidden_size,)), prefix + "o_proj.bias")
        copy(module.q_norm.weight, tensor(prefix + "q_norm.weight", (self.cfg.head_dim,)), prefix + "q_norm.weight")
        copy(module.k_norm.weight, tensor(prefix + "k_norm.weight", (self.cfg.head_dim,)), prefix + "k_norm.weight")
        module._weights_reordered = False
        module.finish_loading()

    def _load_gdn(
        self,
        layer: Qwen3_5DecoderLayer,
        prefix: str,
        tensor: Any,
        copy: Any,
        shard: Any,
    ) -> None:
        module = layer.linear_attn
        global_key_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        global_value_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        global_conv_dim = 2 * global_key_dim + global_value_dim

        def shard_qkv(value: torch.Tensor) -> torch.Tensor:
            query, key, val = value.split((global_key_dim, global_key_dim, global_value_dim), dim=0)
            return torch.cat((shard(query, 0), shard(key, 0), shard(val, 0)), dim=0)

        qkvz_weight = module.in_proj_qkvz.weight
        qkv_weight = qkvz_weight[: module.conv_dim]
        z_weight = qkvz_weight[module.conv_dim :]
        b_weight = module.in_proj_ba.weight[: module.num_v_heads]
        a_weight = module.in_proj_ba.weight[module.num_v_heads :]
        copy(
            qkv_weight,
            shard_qkv(tensor(prefix + "in_proj_qkv.weight", (global_conv_dim, self.cfg.hidden_size))),
            prefix + "in_proj_qkv.weight",
        )
        copy(
            z_weight,
            shard(tensor(prefix + "in_proj_z.weight", (global_value_dim, self.cfg.hidden_size)), 0),
            prefix + "in_proj_z.weight",
        )
        copy(
            b_weight,
            shard(tensor(prefix + "in_proj_b.weight", (self.cfg.linear_num_value_heads, self.cfg.hidden_size)), 0),
            prefix + "in_proj_b.weight",
        )
        copy(
            a_weight,
            shard(tensor(prefix + "in_proj_a.weight", (self.cfg.linear_num_value_heads, self.cfg.hidden_size)), 0),
            prefix + "in_proj_a.weight",
        )
        checkpoint_conv = tensor(
            prefix + "conv1d.weight",
            (global_conv_dim, 1, self.cfg.linear_conv_kernel_dim),
        ).squeeze(1)
        copy(module.conv1d_weight, shard_qkv(checkpoint_conv).transpose(0, 1).contiguous(), prefix + "conv1d.weight")
        copy(module.A_log, shard(tensor(prefix + "A_log", (self.cfg.linear_num_value_heads,)), 0), prefix + "A_log")
        copy(
            module.dt_bias,
            shard(tensor(prefix + "dt_bias", (self.cfg.linear_num_value_heads,)), 0),
            prefix + "dt_bias",
        )
        copy(
            module.norm_weight,
            tensor(prefix + "norm.weight", (self.cfg.linear_value_head_dim,)),
            prefix + "norm.weight",
        )
        copy(
            module.out_proj.weight,
            shard(tensor(prefix + "out_proj.weight", (self.cfg.hidden_size, global_value_dim)), 1),
            prefix + "out_proj.weight",
        )
        module.out_proj.process_weights_after_loading()

    def _load_mlp(self, module: Qwen3_5MLP, prefix: str, tensor: Any, copy: Any, shard: Any) -> None:
        intermediate = self.cfg.intermediate_size
        gate = shard(tensor(prefix + "gate_proj.weight", (intermediate, self.cfg.hidden_size)), 0)
        up = shard(tensor(prefix + "up_proj.weight", (intermediate, self.cfg.hidden_size)), 0)
        copy(module.gate_up_proj.weight, torch.cat((gate, up)), prefix + "gate_up_proj.weight")
        copy(
            module.down_proj.weight,
            shard(tensor(prefix + "down_proj.weight", (self.cfg.hidden_size, intermediate)), 1),
            prefix + "down_proj.weight",
        )
        module.down_proj.process_weights_after_loading()


class Qwen3_5ForCausalLM(PyModelBase):
    model: Qwen3_5Model
    lm_head: ColumnParallelLinear

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = Qwen3_5Config.from_dict(config)
        text_config = config.get("text_config")
        text_dtype = text_config.get("dtype") if isinstance(text_config, Mapping) else None
        self.dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype") or text_dtype)
        self.device = torch.device(str(config.get("device", "npu")))
        self.model = Qwen3_5Model(self.cfg, self.dtype, self.device)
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
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # PyModelBase exposes the backbone to the runner and ``compute_logits``
        # to PyCausalLM. Keep that boundary explicit: projecting here would
        # make the C++ logits call consume vocab-sized rows as hidden states.
        return self.model(input_ids, positions, input_embedding)

    def can_execute_graph(self, inputs: object) -> bool:
        input_batch = getattr(inputs, "input_batch", None)
        metadata = getattr(inputs, "metadata", None)
        if input_batch is None or metadata is None:
            return False
        if getattr(metadata, "is_prefill", False) or any(input_batch.is_prefilling):
            return False
        counts = tuple(input_batch.num_scheduled_tokens)
        if not counts or len(set(counts)) != 1 or counts[0] <= 0:
            return False
        if any(layer_type == "full_attention" for layer_type in self.cfg.layer_types):
            if getattr(metadata, "kv_seq_lens_host_values", None) is None:
                return False
        return True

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
        if rank != self.cfg.tp_rank or world != self.cfg.tp_size:
            raise ValueError("Checkpoint TP topology does not match model configuration")

        def lookup(name: str) -> torch.Tensor | None:
            for state in state_dicts:
                if isinstance(state, Mapping):
                    if name in state:
                        return state[name]
                elif state.has(name):
                    return state.get_tensor(name)
            return None

        root = next(
            (
                prefix
                for prefix in ("model.language_model.", "language_model.model.", "model.", "")
                if lookup(prefix + "norm.weight") is not None
            ),
            "",
        )
        head = lookup("lm_head.weight")
        if head is None and self.cfg.tie_word_embeddings:
            head = lookup(root + "embed_tokens.weight")
        if head is None:
            raise KeyError("Qwen3.5 checkpoint output-head weight 'lm_head.weight' not found")
        if tuple(head.shape) != (self.cfg.vocab_size, self.cfg.hidden_size):
            raise ValueError("Qwen3.5 LM-head weight shape mismatch")
        rows = self.cfg.vocab_size // world
        self.lm_head.weight.copy_(head.narrow(0, rank * rows, rows))

        if self.device.type in ("npu", "privateuseone") and self.dtype == torch.bfloat16:
            self.lm_head.weight.data = prepare_weights_nz(self.lm_head.weight.data)
            for layer in self.model.layers:
                if layer.layer_type == "full_attention":
                    layer.self_attn.qkv_proj.weight.data = prepare_weights_nz(layer.self_attn.qkv_proj.weight.data)
                    layer.self_attn.o_proj.weight.data = prepare_weights_nz(layer.self_attn.o_proj.weight.data)
                layer.mlp.gate_up_proj.weight.data = prepare_weights_nz(layer.mlp.gate_up_proj.weight.data)
                layer.mlp.down_proj.weight.data = prepare_weights_nz(layer.mlp.down_proj.weight.data)


__all__ = [
    "Qwen3_5Attention",
    "Qwen3_5Config",
    "Qwen3_5DecoderLayer",
    "Qwen3_5ForCausalLM",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5MLP",
    "Qwen3_5Model",
]
