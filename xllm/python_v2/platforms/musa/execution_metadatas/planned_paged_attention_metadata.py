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

"""Paged metadata for complete DFlash proposal blocks on MUSA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
)
from xllm.python_v2.utils.utils import merge_text_config


class PlannedPagedAttentionMetadata(PagedAttentionMetadata):
    """FA3 consumes device page tables and lengths directly, including windows."""


class PlannedPagedAttentionMetadataBuilder(PagedAttentionMetadataBuilder):
    metadata_type = PlannedPagedAttentionMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PlannedPagedAttentionMetadataBuilder:
        config = merge_text_config(config)
        layers = int(config.get("n_layers", config.get("num_hidden_layers", 0)))
        width = int(config.get("query_width") or config.get("draft_query_width") or config.get("block_size") or 0)
        if layers <= 0 or width <= 1:
            raise ValueError("DFlash paged metadata requires layers and a complete proposal block")
        config["layer_types"] = ("full_attention",) * layers
        config["full_attention_interval"] = 1
        config["query_width"] = width
        builder = super().from_config(config)
        assert isinstance(builder, cls)
        return builder

    def build(self, input_batch: InputBatch, metadata: object | None) -> PlannedPagedAttentionMetadata:
        planned = super().build(input_batch, metadata)
        if bool(getattr(metadata, "use_dflash_proposal_attention", False)):
            planned = replace(planned, is_prefill=False)
        return planned


__all__ = ["PlannedPagedAttentionMetadata", "PlannedPagedAttentionMetadataBuilder"]
