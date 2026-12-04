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
from typing import TYPE_CHECKING

import torch

from xllm.python_v2.platforms.musa.models.multimodal import (
    EncoderOutputs,
    EncoderTokenCounts,
    MultimodalData,
    MultimodalInputs,
    encode_batched_vision,
    merge_multimodal_embeddings,
)
from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM
from xllm.python_v2.platforms.musa.models.qwen3_vl import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTransformer,
    load_qwen3_vl_vision_weights,
)
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict


def _vision_config_from_dict(config: Mapping[str, object]) -> Qwen3VLVisionConfig:
    nested = config.get("vision_config") or {}
    if not isinstance(nested, Mapping):
        raise TypeError("vision_config must be an object")
    fields = dict(nested)
    fields.update({name: value for name, value in config.items() if name.startswith("mm_")})
    fields.setdefault("deepstack_visual_indexes", ())
    result = Qwen3VLVisionConfig.from_dict(fields)
    if result.deepstack_visual_indexes:
        raise NotImplementedError("Qwen3.5 vision checkpoints do not support DeepStack mergers")
    if (
        min(
            result.depth,
            result.hidden_size,
            result.num_heads,
            result.patch_size,
            result.spatial_merge_size,
            result.temporal_patch_size,
        )
        <= 0
        or result.hidden_size % result.num_heads
    ):
        raise ValueError("Invalid Qwen3.5 vision geometry")
    return result


class Qwen3_5ForConditionalGeneration(Qwen3_5ForCausalLM):
    cache_multimodal_embeddings = True

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict] | None = None,
    ) -> None:
        config = merge_text_config(config)
        parameters = config.get("rope_parameters") or {}
        if (
            config.get("rope_scaling_mrope_interleaved") is None
            and isinstance(parameters, Mapping)
            and parameters.get("mrope_interleaved") is None
        ):
            config["rope_scaling_mrope_interleaved"] = True
        super().__init__(config)
        self.vision_cfg = _vision_config_from_dict(config)
        if self.vision_cfg.out_hidden_size != self.cfg.hidden_size:
            raise ValueError("Vision merger width must match the language-model hidden size")
        self.vision_model = Qwen3VLVisionTransformer(self.vision_cfg, self.dtype, self.device)
        if state_dicts is not None:
            self.load_weights(state_dicts)

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        pixels = pixel_values.to(dtype=self.dtype, device=self.device)
        grid = grid_thw.to(dtype=torch.int32, device=self.device)
        return self.vision_model(pixels, grid)

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        return encode_batched_vision(self.encode, data, token_counts)

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        embeddings = {name.removesuffix("|embedding") for name in data if name.endswith("|embedding")}
        masks = {name.removesuffix("|mask") for name in data if name.endswith("|mask")}
        if embeddings != masks:
            raise ValueError("Multimodal embeddings and masks must be paired")
        inputs_embeds = self.model.embed_tokens(input_ids)
        if embeddings:
            inputs_embeds = merge_multimodal_embeddings(inputs_embeds, data)
        return MultimodalInputs(inputs_embeds=inputs_embeds)

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        load_qwen3_vl_vision_weights(self.vision_model, state_dicts, depth=self.vision_cfg.depth, deepstack_levels=0)
        super().load_weights(state_dicts, tp_rank, tp_size)
