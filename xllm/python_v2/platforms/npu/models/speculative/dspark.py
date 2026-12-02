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

"""DSpark-owned Markov and confidence heads."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import can_execute_graph
from xllm.python_v2.model_executor.model_input import ModelInput


class VocabularySource(Protocol):
    def get_lm_head(self) -> nn.Module | None: ...

    def get_token_embedding(self) -> nn.Module | None: ...


class DSparkMarkovHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        draft_vocab_size: int,
        markov_rank: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, markov_rank, dtype=dtype, device=device)
        self.markov_w2 = nn.Linear(markov_rank, draft_vocab_size, bias=False, dtype=dtype, device=device)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids)

    def bias(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(self.embed(token_ids))


class DSparkConfidenceHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        markov_rank: int,
        with_markov: bool,
        device: torch.device,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.with_markov = with_markov
        input_size = hidden_size + markov_rank if with_markov else hidden_size
        self.proj = nn.Linear(input_size, 1, bias=bias, dtype=torch.float32, device=device)

    def forward(self, hidden: torch.Tensor, markov_embedding: torch.Tensor | None) -> torch.Tensor:
        if self.with_markov:
            if markov_embedding is None:
                raise ValueError("DSpark confidence head requires Markov embeddings")
            hidden = torch.cat((hidden, markov_embedding), dim=-1)
        return torch.sigmoid(self.proj(hidden.float())).squeeze(-1).to(torch.float32)


class DSparkModel(nn.Module):
    """DSpark resource owner and the compute contract consumed by its pipeline."""

    def __init__(
        self,
        *,
        backbone: nn.Module,
        lm_head: nn.Module | None,
        markov_head: DSparkMarkovHead,
        confidence_head: DSparkConfidenceHead | None,
        query_width: int,
        target_vocab_size: int,
        draft_vocab_size: int,
    ) -> None:
        super().__init__()
        if query_width <= 0:
            raise ValueError("DSpark query width must be positive")
        if target_vocab_size <= 0 or draft_vocab_size <= 0:
            raise ValueError("DSpark vocabulary sizes must be positive")
        self.backbone = backbone
        self.lm_head = lm_head
        self.markov_head = markov_head
        self.confidence_head = confidence_head
        self._query_width = query_width
        self.target_vocab_size = target_vocab_size
        self.draft_vocab_size = draft_vocab_size
        self.register_buffer("hot_token_ids", None, persistent=False)

    @property
    def query_width(self) -> int:
        return self._query_width

    @property
    def vocab_size(self) -> int:
        return self.target_vocab_size

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        output = self.backbone(input_ids, positions, input_embedding)
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("DSpark backbone must return hidden states")
        return hidden

    def compute_dspark_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden, None)

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing logits")
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = hidden.index_select(0, selected_idxes)
        return self.lm_head(hidden)

    def markov_bias(self, previous_tokens: torch.Tensor) -> torch.Tensor:
        return self.markov_head.bias(previous_tokens)

    def confidence_probs(
        self,
        hidden: torch.Tensor,
        previous_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.confidence_head is None:
            raise RuntimeError("DSpark confidence head is not enabled")
        markov_embedding = self.markov_head.embed(previous_tokens) if previous_tokens is not None else None
        return self.confidence_head(hidden, markov_embedding)

    def map_draft_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return token_ids if self.hot_token_ids is None else self.hot_token_ids.index_select(0, token_ids)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        requires_host_kv_lengths = any(
            layer.self_attn.attention_window is None for layer in getattr(self.backbone, "layers", ())
        )
        return (
            self.lm_head is not None
            and (not requires_host_kv_lengths or getattr(inputs.metadata, "kv_seq_lens_host_values", None) is not None)
            and can_execute_graph(self.backbone, inputs)
            and can_execute_graph(self.lm_head, inputs)
            and can_execute_graph(self.markov_head, inputs)
            and (self.confidence_head is None or can_execute_graph(self.confidence_head, inputs))
        )

    def get_lm_head(self) -> nn.Module | None:
        return self.lm_head

    def get_token_embedding(self) -> nn.Module | None:
        return getattr(self.backbone, "embed_tokens", None)

    def share_lm_head(self, source: VocabularySource) -> None:
        if self.lm_head is None:
            self.lm_head = source.get_lm_head()

    def share_embed_tokens(self, source: VocabularySource) -> None:
        if getattr(self.backbone, "embed_tokens", None) is None:
            self.backbone.embed_tokens = source.get_token_embedding()

    def share_weights_from(self, source: VocabularySource) -> None:
        self.share_lm_head(source)
        self.share_embed_tokens(source)


__all__ = [
    "DSparkConfidenceHead",
    "DSparkMarkovHead",
    "DSparkModel",
]
