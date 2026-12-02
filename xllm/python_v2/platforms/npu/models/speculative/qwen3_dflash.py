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

"""Qwen3 DFlash resource composition and PyModelBase interface adapter."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python_v2.model_executor.execution_context import can_execute_graph
from xllm.python_v2.model_executor.model_input import LayerSynchronizer, ModelInput
from xllm.python_v2.platforms.npu.models.base import PyModelBase
from xllm.python_v2.platforms.npu.models.qwen3 import Qwen3Config, Qwen3DecoderLayer, Qwen3Model
from xllm.python_v2.platforms.npu.ops import cache as cache_ops
from xllm.python_v2.platforms.npu.ops.embedding import HiddenParallelEmbedding
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear
from xllm.python_v2.platforms.npu.ops.normalization import RMSNorm

from .dflash import DFlashContextProjection, DFlashModel

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

__all__ = ["DFlashQwen3Config", "DFlashQwen3Model", "DFlashQwen3ForCausalLM"]


def _load_reference_quarot_rotation(
    reference_model_path: str,
) -> torch.Tensor | None:
    if not reference_model_path:
        return None

    rotation_path = Path(reference_model_path) / "optional" / "quarot.safetensors"
    if not rotation_path.is_file():
        return None

    from safetensors import safe_open

    with safe_open(str(rotation_path), framework="pt", device="cpu") as f:
        return f.get_tensor("global_rotation")


@dataclass
class DFlashQwen3Config(Qwen3Config):
    draft_vocab_size: int = 0
    world_size: int = 1
    use_sliding_window: bool = False
    layer_types: tuple[str, ...] = ()
    # Context parallelism is a target-model concern: the draft does not shard
    # the sequence, but it is constructed on the same rank set as the target,
    # so the reflected ``world_size`` still includes the CP dimension. Track it
    # so ``validate`` can accept ``tp * dp * cp == world_size`` instead of
    # rejecting the configuration outright.
    cp_size: int = 1

    @staticmethod
    def _apply_swa_aliases(config: dict, nested: dict) -> dict:
        values = dict(config)
        for name, alias, default in (
            ("use_sliding_window", "use_swa", False),
            ("sliding_window", "swa_window_size", -1),
        ):
            if values.get(name) is None:
                values[name] = nested.get(alias) if nested.get(alias) is not None else default
        return values

    def _allows_reduced_vocab(self) -> bool:
        return False

    @classmethod
    def from_dict(cls, d: dict) -> DFlashQwen3Config:
        normalized_config = dict(d)
        text_config = d.get("text_config")
        if text_config is not None:
            if not isinstance(text_config, Mapping):
                raise TypeError("DFlash text_config must be an object")
            for key, value in text_config.items():
                normalized_config.setdefault(key, value)
        rope_parameters = normalized_config.get("rope_parameters") or {}
        if normalized_config.get("rope_theta") is None:
            normalized_config["rope_theta"] = rope_parameters.get("rope_theta")

        base = Qwen3Config.from_dict(normalized_config)
        draft_vocab_size = int(normalized_config.get("draft_vocab_size") or base.vocab_size)
        cp_size = int(normalized_config.get("cp_size", 1))
        return cls(
            **base.__dict__,
            draft_vocab_size=draft_vocab_size,
            world_size=int(normalized_config.get("world_size", base.tp_size * base.dp_size * cp_size)),
            use_sliding_window=bool(normalized_config.get("use_sliding_window", False)),
            layer_types=tuple(normalized_config.get("layer_types") or ()),
            cp_size=cp_size,
        )

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("invalid Qwen3-style block-diffusion dimensions")
        if self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError("head_dim must be a positive even integer for RoPE")
        if self.intermediate_size <= 0 or self.n_kv_heads <= 0:
            raise ValueError("MLP and KV head dimensions must be positive")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("Query heads must be divisible by KV heads")
        if min(self.tp_size, self.dp_size, self.cp_size) <= 0:
            raise ValueError("parallel sizes must be positive")
        if self.tp_size * self.dp_size * self.cp_size != self.world_size:
            # cp_size defaults to 1 when the config dict omits it, so a CP
            # deployment that supplies world_size without cp_size fails here
            # with a mismatch that looks like a tp/dp error. Name the default.
            raise ValueError(
                "world_size must equal tp_size * dp_size * cp_size "
                "(cp_size defaults to 1 when the config omits it; a CP "
                "deployment must pass cp_size alongside world_size)"
            )
        if not 0 <= self.dp_rank < self.dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("tp_rank must be in [0, tp_size)")
        if self.hidden_size % self.tp_size:
            raise ValueError("hidden_size must be divisible by tp_size")
        output_vocab_size = self.draft_vocab_size or self.vocab_size
        if output_vocab_size % self.tp_size:
            raise ValueError("output vocabulary size must be divisible by tp_size")
        if not self._allows_reduced_vocab() and self.draft_vocab_size != self.vocab_size:
            raise ValueError("reduced-vocabulary block-diffusion drafts are not supported")
        if self.layers_to_capture:
            raise ValueError("DFlash draft model does not support layers_to_capture")
        if self.use_sliding_window and not self.layer_types:
            raise ValueError("DFlash sliding attention requires explicit layer_types")
        if self.layer_types:
            if len(self.layer_types) != self.n_layers:
                raise ValueError("DFlash layer_types must contain one entry per hidden layer")
            if any(layer_type not in ("sliding_attention", "full_attention") for layer_type in self.layer_types):
                raise ValueError("DFlash layer_types must use sliding_attention or full_attention")
            if "sliding_attention" in self.layer_types:
                if not self.use_sliding_window:
                    raise ValueError("sliding_attention layers require use_sliding_window=true")
                if self.sliding_window <= 0:
                    raise ValueError("DFlash sliding attention requires sliding_window > 0")
        self.head_split()


class DFlashQwen3Model(DFlashModel):
    cfg: DFlashQwen3Config

    def __init__(
        self,
        cfg: DFlashQwen3Config,
        dtype: torch.dtype,
        device: torch.device,
        *,
        decoder_layer_cls: type[nn.Module] = Qwen3DecoderLayer,
        draft_query_width: int = 1,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        backbone = Qwen3Model(
            cfg,
            dtype,
            device,
            causal=False,
            create_embedding=False,
            decoder_layer_cls=decoder_layer_cls,
        )
        super().__init__(
            backbone=backbone,
            context_projection=DFlashContextProjection(
                cfg.hidden_size,
                cfg.tp_size,
                dtype,
                device,
            ),
            hidden_norm=RMSNorm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                dtype=dtype,
                device=device,
            ),
            lm_head=None,
            draft_query_width=draft_query_width,
        )
        self.cfg = cfg
        self.dtype = dtype
        self.device = device
        self._configure_sliding_attention(cfg)
        self.register_buffer("_fused_kv_weight", None, persistent=False)
        self.register_buffer("_fused_kv_bias", None, persistent=False)
        self.register_buffer("_k_norm_weights", None, persistent=False)
        if state_dicts is not None:
            self.load_weights(state_dicts)

    @property
    def layers(self) -> Sequence[nn.Module]:
        return self.backbone.layers

    @property
    def rotary(self) -> nn.Module:
        return self.backbone.rotary

    @property
    def norm(self) -> nn.Module:
        return self.backbone.norm

    @property
    def embed_tokens(self) -> nn.Module | None:
        return self.backbone.embed_tokens

    def __setattr__(self, name: str, value: object) -> None:
        if name == "embed_tokens" and hasattr(self, "backbone"):
            self.backbone.embed_tokens = value
            return
        super().__setattr__(name, value)

    def _configure_sliding_attention(self, cfg: DFlashQwen3Config) -> None:
        # Legacy checkpoints omit layer_types and keep non-causal full attention.
        for layer, layer_type in zip(self.layers, cfg.layer_types):
            if layer_type == "sliding_attention":
                attention = layer.self_attn
                attention.causal = True
                attention.attention_window = (cfg.sliding_window - 1, 0)

    def _build_context_kv_buffers(self) -> None:
        kv_weights: list[torch.Tensor] = []
        kv_biases: list[torch.Tensor] = []
        k_norm_weights: list[torch.Tensor] = []
        has_bias = self.layers[0].self_attn.qkv_proj.bias is not None
        for layer in self.layers:
            attention = layer.self_attn
            kv_weights.append(attention.qkv_proj.weight[attention.q_size :])
            if has_bias:
                kv_biases.append(attention.qkv_proj.bias[attention.q_size :])
            k_norm_weights.append(attention.k_norm.weight)
        self._fused_kv_weight = torch.cat(kv_weights, dim=0).detach().contiguous()
        self._fused_kv_bias = torch.cat(kv_biases, dim=0).detach().contiguous() if has_bias else None
        self._k_norm_weights = torch.stack(k_norm_weights, dim=0).detach().float().view(self.cfg.n_layers, 1, 1, -1)

    def _normalize_context_keys(self, keys: torch.Tensor) -> torch.Tensor:
        if self._k_norm_weights is None:
            raise RuntimeError("draft K-norm buffers are not initialized")
        keys_fp32 = keys.float()
        variance = keys_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = keys_fp32 * torch.rsqrt(variance + self.cfg.rms_norm_eps)
        return (normalized * self._k_norm_weights).to(keys.dtype)

    def _apply_context_rope(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        num_layers, num_context, num_kv_heads, head_dim = keys.shape
        flat_keys = keys.reshape(num_layers * num_context, num_kv_heads, head_dim)
        repeated_positions = positions.to(torch.long).repeat(num_layers)
        cache = self.rotary.cos_sin_cache.index_select(0, repeated_positions)
        cos_half, sin_half = cache.chunk(2, dim=-1)
        cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
        sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
        first, second = flat_keys.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return (flat_keys * cos + rotated * sin).view_as(keys)

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor | None, ...]],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        # Accept worker-produced int32 and existing int64 positions. RoPE
        # normalizes both to torch.long; reject floats instead of truncating.
        if positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("draft context positions must use int32 or int64")
        if positions.dim() != 1:
            raise ValueError("draft context positions must be token-aligned 1-D")
        if positions.numel() != target_hidden.size(0):
            raise ValueError("draft context position/hidden count mismatch")
        if len(kv_caches) != self.cfg.n_layers:
            raise ValueError("draft KV cache layer count mismatch")
        if cache_slots.numel() != target_hidden.size(0):
            raise ValueError("draft context cache slot count mismatch")
        if cache_slots.ndim != 1 or cache_slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("draft context slots must be one-dimensional integer indices")
        for cache in kv_caches:
            if len(cache) < 2 or cache[0] is None or cache[1] is None:
                raise RuntimeError("draft KV cache is missing")
            key, value = cache[0], cache[1]
            if (
                key.ndim != 4
                or key.shape != value.shape
                or key.shape[-2:] != (self.layers[0].self_attn.num_kv_heads, self.cfg.head_dim)
            ):
                raise ValueError("draft context KV cache geometry mismatch")
            if key.device != target_hidden.device or value.device != key.device or cache_slots.device != key.device:
                raise ValueError("draft context KV cache device mismatch")
        if self._fused_kv_weight is None or self._k_norm_weights is None:
            raise RuntimeError("draft context KV buffers are not initialized")

        projected_hidden = self.hidden_norm(self.fc(target_hidden))
        all_kv = F.linear(
            projected_hidden,
            self._fused_kv_weight,
            self._fused_kv_bias,
        )
        num_context = projected_hidden.size(0)
        num_kv_heads = self.layers[0].self_attn.num_kv_heads
        all_kv = all_kv.view(
            num_context,
            self.cfg.n_layers,
            2,
            num_kv_heads,
            self.cfg.head_dim,
        ).permute(2, 1, 0, 3, 4)
        all_keys = self._apply_context_rope(
            self._normalize_context_keys(all_kv[0]),
            positions,
        )
        all_values = all_kv[1].contiguous()

        for layer_id, cache in enumerate(kv_caches):
            key_cache, value_cache = cache[0], cache[1]
            if key_cache is None or value_cache is None:
                raise RuntimeError(f"draft KV cache is missing for layer {layer_id}")
            cache_ops.reshape_paged_cache(
                cache_slots,
                all_keys[layer_id].contiguous(),
                all_values[layer_id],
                key_cache,
                value_cache,
            )
            if layer_synchronizer is not None:
                if layer_synchronizer.record_event(layer_id) is False:
                    return None
        return projected_hidden

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> DFlashQwen3Model:
        cfg = DFlashQwen3Config.from_dict(dict(config))
        cfg.validate()
        dtype = config.get("dtype") or config.get("torch_dtype") or "bfloat16"
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError("Unknown DFlash model dtype")
        return cls(
            cfg,
            dtype,
            torch.device(str(config.get("device", "npu"))),
            draft_query_width=int(
                config.get("draft_query_width") or int(config.get("num_speculative_tokens", 0) or 0) + 1
            ),
            state_dicts=state_dicts,
        )

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return False

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        """Use Qwen3 loading for the backbone; initialize only draft-specific additions here."""
        self.backbone.load_weights(state_dicts, tp_rank, tp_size)
        rank, world = self.cfg.tp_rank, self.cfg.tp_size
        hidden = self.cfg.hidden_size

        def lookup(name: str) -> torch.Tensor | None:
            for state in state_dicts:
                if isinstance(state, Mapping):
                    if name in state:
                        return state[name]
                elif state.has(name):
                    return state.get_tensor(name)
            return None

        def copy(parameter: torch.Tensor, value: torch.Tensor, name: str) -> None:
            if parameter.shape != value.shape:
                raise ValueError(
                    f"checkpoint tensor {name} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}"
                )
            parameter.copy_(value)

        # DFlash context/vocabulary tensors may be outside the backbone's root.
        def draft_tensor(name: str) -> torch.Tensor | None:
            for prefix in ("", "model."):
                value = lookup(prefix + name)
                if value is not None:
                    return value
            return None

        fc = draft_tensor("fc.weight")
        if fc is None:
            raise KeyError("DFlash checkpoint tensor not found: fc.weight")
        self.fc.load_weight(fc, rank)
        hidden_norm = draft_tensor("hidden_norm.weight")
        if hidden_norm is None:
            raise KeyError("DFlash checkpoint tensor not found: hidden_norm.weight")
        copy(self.hidden_norm.weight, hidden_norm, "hidden_norm.weight")
        embedding = draft_tensor("embed_tokens.weight")
        if embedding is not None:
            if tuple(embedding.shape) != (self.cfg.vocab_size, hidden):
                raise ValueError("DFlash embedding weight shape mismatch")
            self.embed_tokens = HiddenParallelEmbedding(
                self.cfg.vocab_size, hidden // world, world, dtype=self.dtype, device=self.device
            )
            copy(
                self.embed_tokens.weight,
                embedding.narrow(1, rank * (hidden // world), hidden // world),
                "embed_tokens.weight",
            )
        head = draft_tensor("lm_head.weight")
        if head is not None:
            output_vocab_size = self.cfg.draft_vocab_size or self.cfg.vocab_size
            if tuple(head.shape) != (output_vocab_size, hidden):
                raise ValueError("DFlash LM-head weight shape mismatch")
            rows = output_vocab_size // world
            self.lm_head = ColumnParallelLinear(
                hidden, rows, world, gather_output=True, dtype=self.dtype, device=self.device
            )
            copy(self.lm_head.weight, head.narrow(0, rank * rows, rows), "lm_head.weight")
        self._build_context_kv_buffers()

    @torch.no_grad()
    def adapt_weights_for_reference_model(self, reference_model_path: str) -> None:
        rotation = _load_reference_quarot_rotation(reference_model_path)
        if rotation is None:
            return
        self.fc.apply_input_rotation(rotation)
        embed_names = (
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        )
        if self.embed_tokens is None:
            module = HiddenParallelEmbedding(
                self.cfg.vocab_size,
                self.cfg.hidden_size // self.cfg.tp_size,
                self.cfg.tp_size,
                dtype=self.dtype,
                device=self.device,
            )
            self._load_target_vocab_weight(module.weight, reference_model_path, embed_names, rotation, shard_dim=1)
            self.embed_tokens = module
        if self.lm_head is None:
            module = ColumnParallelLinear(
                self.cfg.hidden_size,
                self.cfg.vocab_size // self.cfg.tp_size,
                self.cfg.tp_size,
                gather_output=True,
                dtype=self.dtype,
                device=self.device,
            )
            head_names = (
                embed_names
                if self._target_ties_word_embeddings(reference_model_path)
                else ("lm_head.weight", "language_model.lm_head.weight", "model.lm_head.weight")
            )
            self._load_target_vocab_weight(module.weight, reference_model_path, head_names, rotation, shard_dim=0)
            self.lm_head = module

    def _target_ties_word_embeddings(self, target_model_path: str | Path) -> bool:
        """Read the target ``config.json``'s ``tie_word_embeddings`` flag.

        The QuaRot rotation is applied before ``lm_head`` shares the embedding
        weight in tied targets, so a tied target may omit ``lm_head.weight``
        entirely. Returns ``False`` when the config is missing or unreadable —
        callers fall back to their existing lm_head-name lookup, which surfaces
        the underlying ``KeyError`` for untied targets that genuinely lack the
        weight.
        """
        config_path = Path(target_model_path) / "config.json"
        if not config_path.is_file():
            return False
        try:
            with config_path.open(encoding="utf-8") as config_file:
                config = json.load(config_file)
        except (OSError, json.JSONDecodeError):
            # Corrupt / unreadable config surfaces later as a KeyError from the
            # lm_head name lookup; the warning here points at the real root cause.
            logger.warning(f"target config.json unreadable, treating as untied: {config_path}")
            return False
        # Multimodal targets keep the language model's flag in text_config. An
        # explicit text flag takes precedence over the enclosing model's default.
        text_config = config.get("text_config") or {}
        return bool(text_config.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

    def _find_target_weight(
        self,
        model_path: Path,
        names: tuple[str, ...],
    ) -> tuple[Path, str]:
        """Locate a target tensor without loading unrelated weight shards."""
        from safetensors import safe_open

        for index_path in sorted(model_path.glob("*.safetensors.index.json")):
            with index_path.open(encoding="utf-8") as index_file:
                weight_map = json.load(index_file)["weight_map"]
            for name in names:
                if name in weight_map:
                    return model_path / weight_map[name], name
        for shard_path in sorted(model_path.glob("*.safetensors")):
            with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                keys = set(shard.keys())
            for name in names:
                if name in keys:
                    return shard_path, name
        raise KeyError(f"target weights have none of {names}: {model_path}")

    def _load_target_vocab_weight(
        self,
        weight: torch.Tensor,
        target_model_path: str,
        names: tuple[str, ...],
        rotation: torch.Tensor,
        shard_dim: int,
    ) -> None:
        """Undo the target's hidden rotation into one draft TP weight shard."""
        tp_rank, tp_size = self.cfg.tp_rank, self.cfg.tp_size
        from safetensors import safe_open

        shard_path, name = self._find_target_weight(Path(target_model_path), names)
        expected_shape = list(weight.shape)
        expected_shape[shard_dim] *= tp_size
        if rotation.shape != (expected_shape[1], expected_shape[1]):
            raise ValueError("target rotation must match the draft hidden size")
        row_offset = 0
        if shard_dim == 0:
            row_offset = tp_rank * weight.size(0)
        else:
            if rotation.size(0) % tp_size:
                raise ValueError("QuaRot hidden size must be divisible by DFlash TP size")
            rows = rotation.size(0) // tp_size
            rotation = rotation.narrow(0, tp_rank * rows, rows)
        rotation_t = rotation.to(device=weight.device, dtype=torch.float32).T

        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            target_slice = shard.get_slice(name)
            if target_slice.get_shape() != expected_shape:
                raise ValueError(f"target {name} has shape {target_slice.get_shape()}, expected {expected_shape}")
            # Chunk rows to bound temporary device memory independently of vocab
            # size; each rank reads only its own slice, so no collective is needed.
            rows_per_chunk = 1024
            for start in range(0, weight.size(0), rows_per_chunk):
                end = min(start + rows_per_chunk, weight.size(0))
                block = target_slice[row_offset + start : row_offset + end]
                if not block.is_floating_point():
                    raise ValueError(f"target {name} must be a floating-point weight")
                aligned = block.to(device=weight.device, dtype=torch.float32) @ rotation_t
                weight[start:end].copy_(aligned)


class DFlashQwen3ForCausalLM(PyModelBase):
    """Serving/pipeline facade. DFlashQwen3Model owns all parameters and loading."""

    model: DFlashQwen3Model

    def __init__(
        self, config: dict, *, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None
    ) -> None:
        super().__init__()
        self.model = DFlashQwen3Model.from_config(config, state_dicts=state_dicts)

    @property
    def cfg(self) -> DFlashQwen3Config:
        return self.model.cfg

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def draft_query_width(self) -> int:
        return self.model.draft_query_width

    @property
    def vocab_size(self) -> int:
        return self.cfg.vocab_size

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = self.model(input_ids, positions, input_embedding)
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("Qwen3 DFlash backbone must return hidden states")
        return hidden

    def compute_dflash_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden, None)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        head = self.get_lm_head()
        requires_host_kv_lengths = any(layer.self_attn.attention_window is None for layer in self.model.layers)
        return (
            bool(getattr(inputs.metadata, "use_dflash_proposal_attention", False))
            and head is not None
            and (not requires_host_kv_lengths or getattr(inputs.metadata, "kv_seq_lens_host_values", None) is not None)
            and can_execute_graph(self.model, inputs)
            and can_execute_graph(head, inputs)
        )

    def get_lm_head(self) -> nn.Module | None:
        return self.model.get_lm_head()

    def get_token_embedding(self) -> nn.Module | None:
        return self.model.get_token_embedding()

    def share_lm_head(self, target_model: PyModelBase) -> None:
        self.model.share_vocabulary(None, target_model.get_lm_head())

    def share_embed_tokens(self, target_model: PyModelBase) -> None:
        self.model.share_vocabulary(target_model.get_token_embedding(), None)

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        return self.model.compute_logits(hidden, selected_idxes)

    def share_weights_from(self, source: PyModelBase) -> None:
        self.model.share_vocabulary(source.get_token_embedding(), source.get_lm_head())

    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        self.model.load_weights(state_dicts, tp_rank, tp_size)

    def adapt_weights_for_reference_model(self, reference_model_path: str) -> None:
        self.model.adapt_weights_for_reference_model(reference_model_path)

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return self.model.supports_device_only_decode_inputs(kv_page_size)

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor | None, ...]],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        return self.model.write_context_kv(
            target_hidden,
            positions,
            cache_slots,
            kv_caches,
            layer_synchronizer,
        )
