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

from dataclasses import replace

import pytest
import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext
from xllm.python_v2.platforms.npu.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.npu.execution_metadatas.dflash2_candidate_metadata import (
    DFlash2CandidateMetadataBuilder,
)
from xllm.python_v2.platforms.npu.execution_metadatas.dspark_proposal_hidden_state_metadata import (
    DSparkProposalHiddenStateMetadataBuilder,
)
from xllm.python_v2.platforms.npu.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.npu.ops.cache import LayerCache


@pytest.mark.parametrize(
    ("builder_class", "extra_config"),
    (
        (
            PlannedPagedAttentionMetadataBuilder,
            {"n_layers": 1, "n_kv_heads": 1, "head_dim": 16, "tp_size": 1},
        ),
        (DFlash2CandidateMetadataBuilder, {"dflash2_selector_top_k": 2}),
    ),
)
def test_execution_metadata_builders_use_resolved_query_width(
    builder_class: type,
    extra_config: dict[str, object],
) -> None:
    builder = builder_class.from_config(
        {
            **extra_config,
            "query_width": 16,
            "draft_query_width": 8,
            "block_size": 128,
        }
    )

    actual = getattr(builder, "_query_width", None)
    if actual is None:
        actual = builder.query_width
    assert actual == 16


def _planned_builder() -> PlannedPagedAttentionMetadataBuilder:
    builder = PlannedPagedAttentionMetadataBuilder.from_config(
        {
            "n_layers": 1,
            "n_kv_heads": 1,
            "head_dim": 16,
            "tp_size": 1,
            "query_width": 4,
            "block_size": 4,
            "layer_types": ("sliding_attention",),
            "sliding_window": 8,
        }
    )
    key = torch.zeros((2, 4, 1, 16), dtype=torch.float32)
    builder.bind_kv_caches([LayerCache(key=key, value=key.clone())])
    return builder


def _planned_batch() -> InputBatch:
    return InputBatch(
        input_ids=torch.zeros(8, dtype=torch.int64),
        positions=torch.arange(8),
        num_reqs=2,
        num_tokens=8,
        num_scheduled_tokens=(4, 4),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, 4, 8),
        is_prefilling=(False, False),
        num_tokens_after_padding=8,
        sampling=object(),
    )


def _planned_metadata(
    slots: tuple[int, ...],
    pages: tuple[tuple[int, ...], ...],
    lengths: tuple[int, ...],
) -> AttentionMetadataView:
    return AttentionMetadataView(
        slot_mapping=torch.tensor(slots, dtype=torch.int32),
        block_table=torch.tensor(pages, dtype=torch.int32),
        kv_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        slot_mapping_host_values=slots,
        kv_seq_lens_host_values=lengths,
        block_table_host_values=pages,
    )


def test_planned_paged_attention_validates_graph_request_facts() -> None:
    builder = _planned_builder()
    batch = _planned_batch()
    valid = _planned_metadata((0, 1, 2, 3, 4, 5, 6, 7), ((0, 0), (1, 0)), (4, 4))
    invalid = _planned_metadata((0, 1, 2, 3, 3, 4, 5, 6), ((0, 0), (1, 0)), (4, 4))

    persistent = builder.allocate_persistent(batch, valid)
    with pytest.raises(ValueError, match="unique"):
        builder.update_persistent(persistent, batch, invalid)


def test_planned_paged_attention_updates_window_buffers_in_place() -> None:
    builder = _planned_builder()
    batch = _planned_batch()
    capture = _planned_metadata((0, 1, 2, 3, 4, 5, 6, 7), ((0, 0), (1, 0)), (4, 4))
    replay = _planned_metadata((4, 5, 6, 7, 0, 1, 2, 3), ((1, 0), (0, 0)), (4, 4))

    persistent = builder.allocate_persistent(batch, capture)
    window = persistent.plan.windows[0]
    assert window is not None
    pointer = window.slot_indices.data_ptr()

    builder.update_persistent(persistent, batch, replay)

    updated = persistent.plan.windows[0]
    assert updated is window
    assert updated.slot_indices.data_ptr() == pointer
    assert updated.slot_indices[0, 0].item() == 4
    assert updated.slot_indices[1, 0].item() == 0


def test_persistent_hidden_state_preserves_real_prefix_and_pads_only_capacity() -> None:
    hidden = torch.arange(16, dtype=torch.float32).view(8, 2)
    batch = InputBatch(
        input_ids=torch.arange(12),
        positions=torch.arange(12),
        num_reqs=2,
        num_tokens=8,
        num_scheduled_tokens=(4, 4),
        num_computed_tokens=(0, 0),
        query_start_loc=(0, 4, 8),
        is_prefilling=(False, False),
        num_tokens_after_padding=12,
        sampling=object(),
        hidden_states=hidden,
    )
    builder = DSparkProposalHiddenStateMetadataBuilder()
    persistent = builder.allocate_persistent(batch, None)
    assert persistent.hidden_states is not None

    builder.update_persistent(persistent, batch, None)

    torch.testing.assert_close(persistent.hidden_states[:8], hidden)
    assert torch.count_nonzero(persistent.hidden_states[8:]) == 0
    torch.testing.assert_close(hidden, torch.arange(16, dtype=torch.float32).view(8, 2))


def test_dp_execution_context_scales_stage_token_counts() -> None:
    execution = DpExecutionContext((4, 8), (True, True))

    proposal = execution.scaled(source_width=4, target_width=3)

    assert proposal.token_counts == (3, 6)
    assert proposal.is_decode == (True, True)
