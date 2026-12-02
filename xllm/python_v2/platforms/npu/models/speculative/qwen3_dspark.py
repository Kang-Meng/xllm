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

"""Qwen3 DSpark draft model for the python_v2 NPU executor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from xllm.python_v2.model_executor.execution_context import can_execute_graph
from xllm.python_v2.model_executor.model_input import LayerSynchronizer, ModelInput
from xllm.python_v2.platforms.npu.models.base import PyModelBase

from .dspark import DSparkConfidenceHead, DSparkMarkovHead, DSparkModel
from .qwen3_dflash import DFlashQwen3Config, DFlashQwen3Model

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


@dataclass
class Qwen3DSparkConfig(DFlashQwen3Config):
    markov_rank: int = 0
    enable_confidence_head: bool = False
    confidence_head_with_markov: bool = False
    sliding_window_non_causal: bool = False

    @classmethod
    def from_dict(cls, config: dict) -> Qwen3DSparkConfig:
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
        non_causal = config.get("sliding_window_non_causal")
        if non_causal is None:
            non_causal = not bool(nested.get("causal", True)) if nested.get("causal") is not None else False
        layer_types = tuple(config.get("layer_types") or base.layer_types)
        if not layer_types:
            layer_kind = "sliding_attention" if base.use_sliding_window else "full_attention"
            layer_types = (layer_kind,) * base.n_layers
        return cls(
            **(base.__dict__ | {"layer_types": layer_types}),
            markov_rank=int(config.get("markov_rank", 0)),
            enable_confidence_head=bool(config.get("enable_confidence_head", False)),
            confidence_head_with_markov=bool(config.get("confidence_head_with_markov", False)),
            sliding_window_non_causal=bool(non_causal),
        )

    def _allows_reduced_vocab(self) -> bool:
        return True

    def validate(self) -> None:
        super().validate()
        if self.markov_rank <= 0:
            raise ValueError("Qwen3 DSpark requires markov_rank > 0")
        if self.use_sliding_window:
            raise NotImplementedError("python_v2 Qwen3 DSpark sliding-window attention is not migrated")
        if any(layer_type != "full_attention" for layer_type in self.layer_types):
            raise NotImplementedError("python_v2 Qwen3 DSpark supports full-attention draft layers only")


class Qwen3DSparkForCausalLM(PyModelBase):
    model: DSparkModel

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        super().__init__()
        cfg = Qwen3DSparkConfig.from_dict(dict(config))
        cfg.validate()
        self.cfg = cfg
        self.dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        self.device = torch.device(str(config.get("device", "npu")))
        query_width = int(
            config.get("draft_query_width") or config.get("num_speculative_tokens") or config.get("block_size") or 1
        )
        backbone = DFlashQwen3Model(
            cfg,
            self.dtype,
            self.device,
            draft_query_width=query_width,
        )
        self.model = DSparkModel(
            backbone=backbone,
            lm_head=None,
            markov_head=DSparkMarkovHead(
                cfg.vocab_size,
                cfg.draft_vocab_size,
                cfg.markov_rank,
                self.dtype,
                self.device,
            ),
            confidence_head=(
                DSparkConfidenceHead(
                    cfg.hidden_size,
                    cfg.markov_rank,
                    cfg.confidence_head_with_markov,
                    self.device,
                )
                if cfg.enable_confidence_head
                else None
            ),
            query_width=query_width,
            target_vocab_size=cfg.vocab_size,
            draft_vocab_size=cfg.draft_vocab_size,
        )
        if state_dicts is not None:
            self.load_weights(state_dicts)

    @property
    def query_width(self) -> int:
        return self.model.query_width

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @property
    def draft_vocab_size(self) -> int:
        return self.model.draft_vocab_size

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.model.run_backbone(input_ids, positions, input_embedding)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.run_backbone(input_ids, positions, input_embedding)
        return self.compute_logits(hidden, None)

    def compute_dspark_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.compute_dspark_logits(hidden)

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        return self.model.compute_logits(hidden, selected_idxes)

    def markov_bias(self, previous_tokens: torch.Tensor) -> torch.Tensor:
        return self.model.markov_bias(previous_tokens)

    def confidence_probs(
        self,
        hidden: torch.Tensor,
        previous_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.model.confidence_probs(hidden, previous_tokens)

    def has_dspark_confidence_head(self) -> bool:
        return self.model.confidence_head is not None

    def map_draft_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.map_draft_tokens(token_ids)

    def can_execute_graph(self, inputs: object) -> bool:
        return self.model.can_execute_graph(inputs)  # type: ignore[arg-type]

    def can_execute_proposal_graph(self, inputs: object) -> bool:
        model_input = cast(ModelInput, inputs)
        confidence_head = self.model.confidence_head
        return can_execute_graph(self.model.markov_head, model_input) and (
            confidence_head is None or can_execute_graph(confidence_head, model_input)
        )

    def get_lm_head(self) -> torch.nn.Module | None:
        return self.model.get_lm_head()

    def get_token_embedding(self) -> torch.nn.Module | None:
        return self.model.get_token_embedding()

    def share_lm_head(self, target_model: PyModelBase) -> None:
        self.model.share_lm_head(target_model)

    def share_embed_tokens(self, target_model: PyModelBase) -> None:
        self.model.share_embed_tokens(target_model)

    def share_weights_from(self, source: PyModelBase) -> None:
        self.model.share_weights_from(source)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        backbone = self.model.backbone
        if not isinstance(backbone, DFlashQwen3Model):
            raise TypeError("DSpark Qwen backbone must be a DFlashQwen3Model")
        backbone.load_weights(state_dicts, tp_rank, tp_size)
        self.model.lm_head = backbone.lm_head

        def lookup(name: str) -> torch.Tensor | None:
            for state in state_dicts:
                if isinstance(state, Mapping):
                    if name in state:
                        return state[name]
                elif state.has(name):
                    return state.get_tensor(name)
            return None

        def tensor(name: str) -> torch.Tensor:
            value = lookup(name)
            if value is None:
                raise KeyError(f"checkpoint tensor not found: {name}")
            return value

        def copy(parameter: torch.Tensor, name: str) -> None:
            value = tensor(name)
            if parameter.shape != value.shape:
                raise ValueError(
                    f"checkpoint tensor {name} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}"
                )
            parameter.copy_(value)

        copy(self.model.markov_head.markov_w1.weight, "markov_head.markov_w1.weight")
        copy(self.model.markov_head.markov_w2.weight, "markov_head.markov_w2.weight")
        if self.model.confidence_head is not None:
            copy(self.model.confidence_head.proj.weight, "confidence_head.proj.weight")
            if self.model.confidence_head.proj.bias is not None:
                copy(self.model.confidence_head.proj.bias, "confidence_head.proj.bias")
        offsets = lookup("d2t")
        if offsets is not None:
            self.model.hot_token_ids = offsets.to(device=self.device, dtype=torch.long) + torch.arange(
                offsets.numel(),
                device=self.device,
            )

    def adapt_weights_for_reference_model(self, reference_model_path: str) -> None:
        backbone = self.model.backbone
        if not isinstance(backbone, DFlashQwen3Model):
            raise TypeError("DSpark Qwen backbone must be a DFlashQwen3Model")
        backbone.adapt_weights_for_reference_model(reference_model_path)

    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_slots: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor | None, ...]],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor | None:
        backbone = self.model.backbone
        if not isinstance(backbone, DFlashQwen3Model):
            raise TypeError("DSpark Qwen backbone must be a DFlashQwen3Model")
        return backbone.write_context_kv(
            target_hidden,
            positions,
            cache_slots,
            kv_caches,
            layer_synchronizer,
        )


__all__ = ["Qwen3DSparkConfig", "Qwen3DSparkForCausalLM"]
