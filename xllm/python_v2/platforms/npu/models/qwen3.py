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

"""NPU Qwen3 dense model.

Architecture: fused add + RMSNorm carrying (hidden, residual) between layers,
QK-norm before RoPE, gated-SiLU MLP. Tensor parallelism when tp_size>1.

Attention consumes NPU-owned typed metadata. This backbone contains no
execution-mode branches or host-side attention preparation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import record_layer_event
from xllm.python_v2.platforms.npu.ops.activation import silu_and_mul
from xllm.python_v2.platforms.npu.ops.attention.fia import PagedFIAKernel
from xllm.python_v2.platforms.npu.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python_v2.platforms.npu.ops.normalization import RMSNorm
from xllm.python_v2.platforms.npu.ops.rotary import RotaryEmbedding, fused_qk_norm_rope

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


@dataclass
class Qwen3Config:
    hidden_size: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 3072
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    max_position_embeddings: int = 40960
    vocab_size: int = 151936
    tie_word_embeddings: bool = True
    sliding_window: int = 0
    attention_bias: bool = False
    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    layers_to_capture: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict) -> Qwen3Config:
        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in d and d[k] is not None:
                    return d[k]
            return default

        hidden = int(pick("hidden_size", default=1024))
        n_heads = int(pick("n_heads", "num_attention_heads", default=16))
        return cls(
            hidden_size=hidden,
            n_layers=int(pick("n_layers", "num_hidden_layers", default=28)),
            n_heads=n_heads,
            n_kv_heads=int(pick("n_kv_heads", "num_key_value_heads", default=n_heads)),
            head_dim=int(pick("head_dim", default=hidden // n_heads)),
            intermediate_size=int(pick("intermediate_size", default=3072)),
            rms_norm_eps=float(pick("rms_norm_eps", default=1e-6)),
            rope_theta=float(pick("rope_theta", default=1e6)),
            max_position_embeddings=int(pick("max_position_embeddings", default=40960)),
            vocab_size=int(pick("vocab_size", default=151936)),
            tie_word_embeddings=bool(pick("tie_word_embeddings", default=True)),
            sliding_window=int(pick("sliding_window", default=0)),
            attention_bias=bool(pick("attention_bias", default=False)),
            tp_size=int(pick("tp_size", default=1)),
            tp_rank=int(pick("tp_rank", default=0)),
            dp_size=int(pick("dp_size", default=1)),
            dp_rank=int(pick("dp_rank", default=0)),
            layers_to_capture=tuple(int(layer_id) for layer_id in pick("layers_to_capture", default=[])),
        )

    def head_split(self) -> tuple[int, int]:
        """Qwen3 TP layout: partition Q heads and replicate K/V heads when needed."""
        if self.tp_size < 1 or self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("Qwen3 head counts and TP size must be positive")
        if self.n_heads % self.tp_size:
            raise ValueError("Qwen3 query heads must be divisible by tp_size")
        if self.n_kv_heads >= self.tp_size:
            if self.n_kv_heads % self.tp_size:
                raise ValueError("Qwen3 KV heads must be divisible by tp_size")
            return self.n_heads // self.tp_size, self.n_kv_heads // self.tp_size
        if self.tp_size % self.n_kv_heads:
            raise ValueError("Qwen3 TP size must be divisible by replicated KV heads")
        return self.n_heads // self.tp_size, 1


class Qwen3Attention(nn.Module):
    qkv_proj: ColumnParallelLinear
    o_proj: RowParallelLinear
    q_norm: RMSNorm
    k_norm: RMSNorm

    def __init__(
        self,
        cfg: Qwen3Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.cfg = cfg
        num_heads, num_kv_heads = cfg.head_split()
        tp = cfg.tp_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_size = num_heads * self.head_dim
        self.kv_size = num_kv_heads * self.head_dim

        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size,
            self.q_size + 2 * self.kv_size,
            tp,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.o_proj = RowParallelLinear(
            self.q_size,
            cfg.hidden_size,
            tp,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.scale = self.head_dim**-0.5
        self.causal = causal
        self.attention_window: tuple[int, int] | None = None
        self.attn = PagedFIAKernel()

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden)

        q, k, v = fused_qk_norm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            positions,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.eps,
            cos=cos,
            sin=sin,
        )
        attn_out = self.attn.execute(q, k, v, self)
        return self.o_proj(attn_out)


class Qwen3MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        tp_size: int,
        dtype: torch.dtype,
        device: torch.device,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        if intermediate_size % tp_size:
            raise ValueError("intermediate_size must be divisible by tp_size")
        local_intermediate_size = intermediate_size // tp_size
        self.gate_up_proj = ColumnParallelLinear(
            hidden_size,
            2 * local_intermediate_size,
            tp_size,
            dtype=dtype,
            device=device,
        )
        self.down_proj = RowParallelLinear(
            local_intermediate_size,
            hidden_size,
            tp_size,
            dtype=dtype,
            device=device,
            reduce_results=reduce_results,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(silu_and_mul(self.gate_up_proj(hidden_states)))


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Qwen3Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.self_attn = Qwen3Attention(cfg, layer_id, dtype, device, causal=causal)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.mlp = Qwen3MLP(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.tp_size,
            dtype,
            device,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        hidden = self._attn_block(hidden, positions, cos_sin_cache, cos, sin)

        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden = self._mlp_block(hidden)
        return hidden, residual

    # Override seams: subclasses wrap attention/MLP without restating forward().
    def _attn_block(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.self_attn(positions, hidden, cos_sin_cache, cos, sin)

    def _mlp_block(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.mlp(hidden)


class Qwen3Model(nn.Module):
    def __init__(
        self,
        cfg: Qwen3Config,
        dtype: torch.dtype,
        device: torch.device,
        *,
        causal: bool = True,
        create_embedding: bool = True,
        decoder_layer_cls: type[nn.Module] = Qwen3DecoderLayer,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        cfg.head_split()
        tp = cfg.tp_size
        assert cfg.hidden_size % tp == 0
        self._load_embedding_weights = create_embedding
        self.embed_tokens: HiddenParallelEmbedding | None = None
        if create_embedding:
            self.embed_tokens = HiddenParallelEmbedding(
                cfg.vocab_size,
                cfg.hidden_size // tp,
                tp,
                dtype=dtype,
                device=device,
            )
        self.rotary = RotaryEmbedding(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype=dtype,
            device=device,
        )
        self.layers = cast(
            Sequence[Qwen3DecoderLayer],
            nn.ModuleList(decoder_layer_cls(cfg, i, dtype, device, causal=causal) for i in range(cfg.n_layers)),
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embedding is not None:
            hidden = input_embedding
        elif self.embed_tokens is not None:
            hidden = self.embed_tokens(input_ids)
        else:
            raise RuntimeError("input embedding has not been initialized")
        # The fused QK-norm+RoPE kernel requires int64 position ids, but C++
        # passes them as int32. Cast once here instead of once per layer. In the
        # captured decode graph this single cast is recorded inside the graph
        # (its output lives in the graph memory pool), so replay re-casts the
        # updated static_positions correctly.
        positions = positions.to(torch.int64).contiguous()
        residual: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(
                hidden,
                residual,
                positions,
                self.rotary.cos_sin_cache,
                None,
                None,
            )
            record_layer_event(i)
        hidden, _ = self.norm(hidden, residual)
        return hidden

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        """Materialize this Qwen3 backbone using its own checkpoint and TP layout."""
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

        root = next((prefix for prefix in ("", "model.") if lookup(prefix + "norm.weight") is not None), None)
        if root is None:
            raise KeyError("Qwen3 checkpoint must contain norm.weight or model.norm.weight")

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

        hidden = self.cfg.hidden_size
        head_dim = self.cfg.head_dim
        q_rows = self.cfg.n_heads * head_dim
        kv_rows = self.cfg.n_kv_heads * head_dim
        intermediate = self.cfg.intermediate_size
        kv_rank = rank if self.cfg.n_kv_heads >= world else rank // (world // self.cfg.n_kv_heads)
        if self._load_embedding_weights:
            if self.embed_tokens is None:
                raise RuntimeError("Qwen3 embedding has not been initialized")
            embedding = tensor("embed_tokens.weight", (self.cfg.vocab_size, hidden))
            copy(
                self.embed_tokens.weight,
                embedding.narrow(1, rank * (hidden // world), hidden // world),
                "embed_tokens.weight",
            )
        for index, layer in enumerate(self.layers):
            prefix = f"layers.{index}."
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
            attention = layer.self_attn
            name = prefix + "self_attn."
            q = tensor(name + "q_proj.weight", (q_rows, hidden)).narrow(0, rank * attention.q_size, attention.q_size)
            k = tensor(name + "k_proj.weight", (kv_rows, hidden)).narrow(
                0, kv_rank * attention.kv_size, attention.kv_size
            )
            v = tensor(name + "v_proj.weight", (kv_rows, hidden)).narrow(
                0, kv_rank * attention.kv_size, attention.kv_size
            )
            copy(attention.qkv_proj.weight, torch.cat((q, k, v)), name + "qkv_proj.weight")
            output = tensor(name + "o_proj.weight", (hidden, q_rows)).narrow(
                1, rank * attention.q_size, attention.q_size
            )
            copy(attention.o_proj.weight, output, name + "o_proj.weight")
            if attention.qkv_proj.bias is not None:
                q_bias = tensor(name + "q_proj.bias", (q_rows,)).narrow(0, rank * attention.q_size, attention.q_size)
                k_bias = tensor(name + "k_proj.bias", (kv_rows,)).narrow(
                    0, kv_rank * attention.kv_size, attention.kv_size
                )
                v_bias = tensor(name + "v_proj.bias", (kv_rows,)).narrow(
                    0, kv_rank * attention.kv_size, attention.kv_size
                )
                copy(attention.qkv_proj.bias, torch.cat((q_bias, k_bias, v_bias)), name + "qkv_proj.bias")
            if attention.o_proj.bias is not None:
                copy(attention.o_proj.bias, tensor(name + "o_proj.bias", (hidden,)), name + "o_proj.bias")
            copy(attention.q_norm.weight, tensor(name + "q_norm.weight", (head_dim,)), name + "q_norm.weight")
            copy(attention.k_norm.weight, tensor(name + "k_norm.weight", (head_dim,)), name + "k_norm.weight")
            attention.o_proj.process_weights_after_loading()

            name = prefix + "mlp."
            local_intermediate = intermediate // world
            gate = tensor(name + "gate_proj.weight", (intermediate, hidden)).narrow(
                0, rank * local_intermediate, local_intermediate
            )
            up = tensor(name + "up_proj.weight", (intermediate, hidden)).narrow(
                0, rank * local_intermediate, local_intermediate
            )
            copy(layer.mlp.gate_up_proj.weight, torch.cat((gate, up)), name + "gate_up_proj.weight")
            down = tensor(name + "down_proj.weight", (hidden, intermediate)).narrow(
                1, rank * local_intermediate, local_intermediate
            )
            copy(layer.mlp.down_proj.weight, down, name + "down_proj.weight")
            layer.mlp.down_proj.process_weights_after_loading()
        copy(self.norm.weight, tensor("norm.weight", (hidden,)), "norm.weight")
