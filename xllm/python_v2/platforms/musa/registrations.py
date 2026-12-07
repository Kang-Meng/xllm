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

from xllm.python_v2.model_executor.execution_pipeline import create_single_model_pipeline
from xllm.python_v2.platforms.musa.execution_metadatas.dflash2_candidate_metadata import DFlash2CandidateMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import GdnMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM
from xllm.python_v2.platforms.musa.models.qwen3_5_vl import Qwen3_5ForConditionalGeneration
from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
from xllm.python_v2.platforms.musa.models.speculative.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from xllm.python_v2.platforms.musa.pipelines.dflash2_pipeline import create_dflash2_pipeline
from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory
from xllm.python_v2.registry import ModelResource, PipelineRegistration

QWEN3_5_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5_text", "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"),
    models=(
        ModelResource(
            name="main",
            model_class=Qwen3_5ForCausalLM,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, GdnMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)
QWEN3_5_VL_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5", "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"),
    models=(
        ModelResource(
            name="main",
            model_class=Qwen3_5ForConditionalGeneration,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, GdnMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)
QWEN3_5_MTP_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5_mtp", "Qwen3_5MtpForCausalLM"),
    models=(
        ModelResource(
            name="draft", model_class=Qwen3_5MtpForCausalLM, metadata_builder_classes=(PagedAttentionMetadataBuilder,)
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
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
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_dflash2_pipeline,
)
MUSA_REGISTRATIONS: tuple[PipelineRegistration, ...] = (
    QWEN3_5_REGISTRATION,
    QWEN3_5_VL_REGISTRATION,
    QWEN3_5_MTP_REGISTRATION,
    DFLASH2_REGISTRATION,
)

__all__ = ["MUSA_REGISTRATIONS"]
