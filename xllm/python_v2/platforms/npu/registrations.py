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

"""Explicit python_v2 pipeline registrations for the NPU platform."""

from __future__ import annotations

from xllm.python_v2.model_executor.execution_pipeline import create_single_model_pipeline
from xllm.python_v2.registry import ModelResource, PipelineRegistration

from .execution_metadatas.dflash2_candidate_metadata import DFlash2CandidateMetadataBuilder
from .execution_metadatas.dspark_proposal_hidden_state_metadata import DSparkProposalHiddenStateMetadataBuilder
from .execution_metadatas.gdn_metadata import GdnMetadataBuilder
from .execution_metadatas.paged_attention_metadata import PagedAttentionMetadataBuilder
from .execution_metadatas.planned_paged_attention_metadata import PlannedPagedAttentionMetadataBuilder
from .models.qwen3_5 import Qwen3_5ForCausalLM
from .models.speculative.qwen3_dflash import DFlashQwen3ForCausalLM
from .models.speculative.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from .models.speculative.qwen3_dspark import Qwen3DSparkForCausalLM
from .pipelines.dflash2_pipeline import create_dflash2_pipeline
from .pipelines.dflash_pipeline import create_dflash_pipeline
from .pipelines.dspark_pipeline import create_dspark_pipeline
from .runners.factory import NpuRunnerBackendFactory

QWEN3_5_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5_text",),
    models=(
        ModelResource(
            name="main",
            model_class=Qwen3_5ForCausalLM,
            metadata_builder_classes=(
                PagedAttentionMetadataBuilder,
                GdnMetadataBuilder,
            ),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=NpuRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)

DFLASH_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_dflash", "DFlashDraftModel", "DFlashQwen3Model"),
    models=(
        ModelResource(
            name="draft",
            model_class=DFlashQwen3ForCausalLM,
            metadata_builder_classes=(PlannedPagedAttentionMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=NpuRunnerBackendFactory,
    pipeline_factory=create_dflash_pipeline,
)

DFLASH2_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_dflash2", "DFlash2DraftModel", "DFlash2Qwen3Model"),
    models=(
        ModelResource(
            name="draft",
            model_class=DFlash2Qwen3ForCausalLM,
            metadata_builder_classes=(PlannedPagedAttentionMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(DFlash2CandidateMetadataBuilder,),
    backend_factory=NpuRunnerBackendFactory,
    pipeline_factory=create_dflash2_pipeline,
)

DSPARK_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_dspark", "DSparkDraftModel", "Qwen3DSparkModel"),
    models=(
        ModelResource(
            name="draft",
            model_class=Qwen3DSparkForCausalLM,
            metadata_builder_classes=(PlannedPagedAttentionMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(DSparkProposalHiddenStateMetadataBuilder,),
    backend_factory=NpuRunnerBackendFactory,
    pipeline_factory=create_dspark_pipeline,
)

NPU_REGISTRATIONS: tuple[PipelineRegistration, ...] = (
    QWEN3_5_REGISTRATION,
    DFLASH_REGISTRATION,
    DFLASH2_REGISTRATION,
    DSPARK_REGISTRATION,
)

__all__ = [
    "DFLASH_REGISTRATION",
    "DFLASH2_REGISTRATION",
    "DSPARK_REGISTRATION",
    "NPU_REGISTRATIONS",
    "QWEN3_5_REGISTRATION",
]
