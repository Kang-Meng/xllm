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

"""Backbone-independent DFlash resources and compute contract."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed


class DFlashContextProjection(nn.Module):
    """Column-parallel projection with checkpoint-defined input width."""

    def __init__(
        self,
        out_features: int,
        tp_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.out_features = out_features
        self.tp_size = tp_size
        self.weight = nn.Parameter(torch.empty(out_features // tp_size, 0, dtype=dtype, device=device))

    def load_weight(self, weight: torch.Tensor, tp_rank: int) -> None:
        if weight.dim() != 2 or weight.size(0) != self.out_features:
            raise ValueError("DFlash fc.weight has an invalid shape")
        if not 0 <= tp_rank < self.tp_size or self.out_features % self.tp_size:
            raise ValueError("DFlash context projection TP layout is invalid")
        width = self.out_features // self.tp_size
        weight = weight.narrow(0, tp_rank * width, width)
        self.weight = nn.Parameter(
            weight.to(dtype=self.weight.dtype, device=self.weight.device).clone(memory_format=torch.contiguous_format)
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.weight.size(1) == 0:
            raise RuntimeError("block-diffusion context projection weight is not loaded")
        if hidden.size(-1) != self.weight.size(1):
            raise ValueError("target auxiliary hidden size does not match the draft fc.weight")
        output = F.linear(hidden, self.weight)
        if self.tp_size > 1:
            output = distributed.all_gather(
                output,
                dim=-1,
                world_size=self.tp_size,
            )
        return output

    def apply_input_rotation(self, rotation: torch.Tensor) -> None:
        """Fuse a reference-model QuaRot basis into every FC input block."""
        hidden_size = rotation.size(0)
        with torch.no_grad():
            weight = self.weight
            flat_weight = weight.float().reshape(-1, hidden_size)
            rotation = rotation.to(device=weight.device, dtype=torch.float32)
            rotated_weight = torch.matmul(flat_weight, rotation).reshape_as(weight)
            self.weight.copy_(rotated_weight)


class DFlashModel(nn.Module):
    """Own DFlash resources over any causal backbone."""

    def __init__(
        self,
        *,
        backbone: nn.Module,
        context_projection: DFlashContextProjection,
        hidden_norm: nn.Module,
        lm_head: nn.Module | None = None,
        draft_query_width: int = 1,
    ) -> None:
        super().__init__()
        if draft_query_width <= 0:
            raise ValueError("DFlash query width must be positive")
        self.backbone = backbone
        self.lm_head = lm_head
        self.fc = context_projection
        self.hidden_norm = hidden_norm
        self.draft_query_width = draft_query_width

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.run_backbone(input_ids, positions, input_embedding)

    def run_backbone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        output = self.backbone(input_ids, positions, input_embedding)
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("DFlash backbone must return hidden states")
        return hidden

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing logits")
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = hidden.index_select(0, selected_idxes)
        return self.lm_head(hidden)

    def get_lm_head(self) -> nn.Module | None:
        return self.lm_head

    def get_token_embedding(self) -> nn.Module | None:
        return getattr(self.backbone, "embed_tokens", None)

    def share_vocabulary(self, embedding: nn.Module | None, lm_head: nn.Module | None) -> None:
        """Only fill missing vocabulary modules; trained draft-owned weights win."""
        if getattr(self.backbone, "embed_tokens", None) is None:
            self.backbone.embed_tokens = embedding
        if self.lm_head is None:
            self.lm_head = lm_head


__all__ = ["DFlashContextProjection", "DFlashModel"]
