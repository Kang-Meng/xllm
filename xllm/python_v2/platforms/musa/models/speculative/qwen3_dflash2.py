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

"""Qwen3 DFlash2 draft with block convolutions and candidate selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.execution_context import can_execute_graph
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.qwen3 import Qwen3DecoderLayer
from xllm.python_v2.platforms.musa.ops.convolution import BlockGroupedConv
from xllm.python_v2.platforms.musa.ops.selector import CandidateSelector

from .qwen3_dflash import DFlashQwen3Config, DFlashQwen3ForCausalLM, DFlashQwen3Model

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


@dataclass
class DFlash2Qwen3Config(DFlashQwen3Config):
    dflash2_block_size: int = 0
    dflash2_conv_group_size: int = 0
    dflash2_conv_kernel_size: int = 0
    dflash2_selector_rank: int = 0
    dflash2_selector_top_k: int = 0

    @classmethod
    def from_dict(cls, config: dict) -> DFlash2Qwen3Config:
        normalized = dict(config)
        transformer_config = config.get("transformer_layer_config")
        if transformer_config is not None:
            if not isinstance(transformer_config, Mapping):
                raise TypeError("transformer_layer_config must be an object")
            for key, value in transformer_config.items():
                normalized.setdefault(key, value)
        nested = config.get("dflash_config") or {}
        if not isinstance(nested, Mapping):
            raise TypeError("dflash_config must be an object")
        base = DFlashQwen3Config.from_dict(cls._apply_swa_aliases(normalized, dict(nested)))
        layer_types = tuple(normalized.get("layer_types") or base.layer_types)
        if not layer_types and base.use_sliding_window:
            layer_types = ("sliding_attention",) * base.n_layers

        def pick(flat_key: str, nested_key: str) -> int:
            if flat_key in normalized:
                return int(normalized[flat_key])
            return int(nested.get(nested_key, 0))

        block_size = pick("dflash2_block_size", "block_size")
        if block_size <= 0 and bool(normalized.get("is_draft_engine", False)):
            # The C++ bridge carries the runtime draft width separately from
            # the checkpoint JSON. A block-diffusion width includes the anchor.
            block_size = int(normalized.get("num_speculative_tokens", 0) or 0) + 1
        return cls(
            **(base.__dict__ | {"layer_types": layer_types}),
            dflash2_block_size=block_size,
            dflash2_conv_group_size=pick("dflash2_conv_group_size", "conv_group_size"),
            dflash2_conv_kernel_size=pick("dflash2_conv_kernel_size", "conv_kernel_size"),
            dflash2_selector_rank=pick("dflash2_selector_rank", "selector_rank"),
            dflash2_selector_top_k=pick("dflash2_selector_top_k", "selector_top_k"),
        )

    def validate(self) -> None:
        super().validate()
        if not self.use_sliding_window:
            raise ValueError("DFlash2 requires use_sliding_window=true")
        if self.layer_types != ("sliding_attention",) * self.n_layers:
            raise ValueError("DFlash2 applies the block window to every layer")
        if self.sliding_window <= 0:
            raise ValueError("DFlash2 requires sliding_window > 0")
        if self.dflash2_block_size <= 0:
            raise ValueError("DFlash2 requires dflash2_block_size > 0")
        if self.dflash2_selector_rank <= 0:
            raise ValueError("DFlash2 requires dflash2_selector_rank > 0")
        if self.dflash2_selector_top_k <= 0:
            raise ValueError("DFlash2 requires dflash2_selector_top_k > 0")
        if self.dflash2_selector_top_k > self.vocab_size:
            raise ValueError("dflash2_selector_top_k must not exceed vocab_size")
        if self.dflash2_conv_kernel_size <= 0:
            raise ValueError("DFlash2 requires dflash2_conv_kernel_size > 0")
        if self.dflash2_conv_kernel_size > self.dflash2_block_size:
            raise ValueError("dflash2_conv_kernel_size must not exceed dflash2_block_size")
        if self.dflash2_conv_group_size <= 0 or self.hidden_size % self.dflash2_conv_group_size:
            raise ValueError("dflash2_conv_group_size must divide hidden_size")
        if self.dflash2_selector_top_k > 32:
            logger.warning(
                "MUSA DFlash2 selector_top_k=%d exceeds the fused greedy selector limit of 32; "
                "proposal execution uses the iterative PyTorch path and may be slower",
                self.dflash2_selector_top_k,
            )


class DFlash2DecoderLayer(Qwen3DecoderLayer):
    """Qwen3 decoder layer bracketed by dynamic block convolutions."""

    def __init__(
        self,
        cfg: DFlash2Qwen3Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        causal: bool = False,
    ) -> None:
        super().__init__(cfg, layer_id, dtype, device, causal=causal)
        self.self_attn.attention_window = (
            cfg.sliding_window - 1,
            cfg.dflash2_block_size - 1,
        )

        def make_conv() -> BlockGroupedConv:
            return BlockGroupedConv(
                cfg.hidden_size,
                cfg.dflash2_conv_kernel_size,
                cfg.dflash2_conv_group_size,
                cfg.dflash2_block_size,
                dtype,
                device,
            )

        self.attention_conv = make_conv()
        self.mlp_conv = make_conv()

    def _attn_block(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden, coefficients = self.attention_conv.prepare(hidden)
        hidden = self.self_attn(positions, hidden, cos_sin_cache, cos, sin)
        return self.attention_conv.finish(hidden, coefficients)

    def _mlp_block(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden, coefficients = self.mlp_conv.prepare(hidden)
        hidden = self.mlp(hidden)
        return self.mlp_conv.finish(hidden, coefficients)


class DFlash2Qwen3Model(DFlashQwen3Model):
    def __init__(
        self,
        cfg: DFlash2Qwen3Config,
        dtype: torch.dtype,
        device: torch.device,
        *,
        draft_query_width: int = 1,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__(
            cfg,
            dtype,
            device,
            decoder_layer_cls=DFlash2DecoderLayer,
            draft_query_width=draft_query_width,
        )
        self.candidate_selector = CandidateSelector(
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.dflash2_selector_rank,
            cfg.dflash2_selector_top_k,
            dtype,
            device,
        )
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def _configure_sliding_attention(self, cfg: DFlashQwen3Config) -> None:
        del cfg

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().load_weights(state_dicts, tp_rank, tp_size)

        def tensor(name: str) -> torch.Tensor:
            for prefix in ("", "model."):
                value = lookup_state_tensor(state_dicts, prefix + name)
                if value is not None:
                    return value
            raise KeyError(f"DFlash2 checkpoint tensor not found: {name}")

        def copy(parameter: torch.Tensor, name: str) -> None:
            value = tensor(name)
            if parameter.shape != value.shape:
                raise ValueError(
                    f"checkpoint tensor {name} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}"
                )
            parameter.copy_(value)

        for index, layer in enumerate(self.layers):
            if not isinstance(layer, DFlash2DecoderLayer):
                raise TypeError("DFlash2 model requires DFlash2 decoder layers")
            prefix = f"layers.{index}."
            for conv_name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, conv_name)
                copy(conv.base_kernel, f"{prefix}{conv_name}.base_kernel")
                copy(conv.kernel_projection.weight, f"{prefix}{conv_name}.kernel_projection.weight")

        selector = self.candidate_selector
        copy(selector.hidden_projection.weight, "candidate_selector.hidden_projection.weight")
        copy(selector.predecessor_codebook, "candidate_selector.predecessor_codebook")
        copy(selector.successor_codebook, "candidate_selector.successor_codebook")

    def select_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.candidate_selector(hidden_states, unary_logits, anchor_token_ids)


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model: DFlash2Qwen3Model

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        PyModelBase.__init__(self)
        cfg = DFlash2Qwen3Config.from_dict(dict(config))
        cfg.validate()
        dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        device = torch.device(str(config.get("device", "musa")))
        query_width = int(config.get("draft_query_width") or cfg.dflash2_block_size)
        if query_width != cfg.dflash2_block_size:
            raise ValueError("DFlash2 draft_query_width must equal dflash2_block_size")
        self.model = DFlash2Qwen3Model(
            cfg,
            dtype,
            device,
            draft_query_width=query_width,
            state_dicts=state_dicts,
        )

    def compute_dflash2_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden, None)

    def dflash2_candidates(
        self,
        hidden_states: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.select_candidates(hidden_states, unary_logits, anchor_token_ids)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        head = self.get_lm_head()
        return (
            bool(getattr(inputs.metadata, "use_dflash_proposal_attention", False))
            and head is not None
            and can_execute_graph(self.model, inputs)
            and can_execute_graph(head, inputs)
            and can_execute_graph(self.model.candidate_selector, inputs)
        )


__all__ = [
    "DFlash2DecoderLayer",
    "DFlash2Qwen3Config",
    "DFlash2Qwen3ForCausalLM",
    "DFlash2Qwen3Model",
]
