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

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

MultimodalData = dict[str, torch.Tensor | list[torch.Tensor]]


EncoderTokenCounts = dict[str, list[int]]


EncoderOutputs = dict[str, list[torch.Tensor]]


@dataclass(frozen=True)
class MultimodalInputs:
    inputs_embeds: torch.Tensor
    deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None


def encode_batched_vision(
    encode: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    data: MultimodalData,
    token_counts: EncoderTokenCounts,
    *,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> EncoderOutputs:
    """Run the vision encoder per modality and split it into one chunk per item.

    Every VLM shares the same batched pixel/grid protocol, so the modality
    table, the tensor check and the ``split`` belong here rather than in each
    model. ``transform`` post-processes the encoder output as a whole (before
    the split) for hosts that rotate the projected features.
    """
    outputs: EncoderOutputs = {}
    for modality, pixel_key, grid_key in (
        ("image", "pixel_values", "image_grid_thw"),
        ("video", "pixel_values_videos", "video_grid_thw"),
    ):
        counts = token_counts.get(modality, [])
        if not counts:
            continue
        pixels, grid = data[pixel_key], data[grid_key]
        if not isinstance(pixels, torch.Tensor) or not isinstance(grid, torch.Tensor):
            raise TypeError("batched vision pixels and grids must be tensors")
        features = encode(pixels, grid)
        if transform is not None:
            features = transform(features)
        outputs[f"{modality}|embedding"] = list(features.split(counts, dim=0))
    return outputs


def merge_multimodal_embeddings(
    inputs_embeds: torch.Tensor,
    data: MultimodalData,
    additional_embeds: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """Scatter features into and return the caller-owned 2-D input tensor.

    The caller supplies writable buffers with the same scheduled token count,
    dtype and device. Feature columns correspond to inputs_embeds followed by
    additional_embeds, which are also updated in place.
    Prepared data supplies one feature row per true mask entry.
    Mask indices are resolved once for all destination buffers; their count
    must match the feature rows before any scatter.
    Feature tensors and masks in data are read-only inputs.
    """
    if inputs_embeds.ndim != 2:
        raise ValueError("Multimodal input embeddings must be a 2-D token buffer")
    token_count = inputs_embeds.shape[0]
    destinations = (inputs_embeds, *additional_embeds)
    for index, destination in enumerate(destinations):
        if destination.ndim != 2 or destination.shape[0] != token_count:
            raise ValueError(f"Multimodal destination {index} must be a 2-D buffer with {token_count} token rows")
        if destination.dtype != inputs_embeds.dtype or destination.device != inputs_embeds.device:
            raise ValueError(f"Multimodal destination {index} must share the input embedding dtype and device")
    widths = [destination.shape[1] for destination in destinations]
    feature_width = sum(widths)
    for key, features in data.items():
        if not key.endswith("|embedding"):
            continue
        modality = key.removesuffix("|embedding")
        mask = data[f"{modality}|mask"]
        if not isinstance(features, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise TypeError("prepared multimodal embeddings and masks must be tensors")
        if features.ndim != 2 or features.shape[1] != feature_width:
            raise ValueError(f"{modality} embedding width does not match the input embeddings")
        if mask.ndim != 1 or mask.numel() != token_count or mask.dtype != torch.bool:
            raise ValueError(f"{modality} mask must contain one boolean per scheduled token")
        indices = mask.nonzero(as_tuple=True)[0]
        if indices.numel() != features.shape[0]:
            raise ValueError(f"{modality} embedding rows do not match the scheduled mask")
        indices = indices.to(device=inputs_embeds.device)
        for destination, level_features in zip(destinations, features.to(inputs_embeds.dtype).split(widths, dim=1)):
            destination.index_copy_(0, indices, level_features)
    return inputs_embeds
