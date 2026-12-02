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

from collections.abc import Sequence
from typing import cast

import torch.nn as nn

from xllm.python_v2.model_executor.execution_context import ExecutionMetadataBuilder, validate_metadata
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import StageOutput


class EagerRunner:
    last_graph_rows: int | None = None

    def __init__(self, model: nn.Module, builders: Sequence[ExecutionMetadataBuilder]) -> None:
        self.model = model
        self.builders = tuple(builders)

    def can_execute(self, inputs: ModelInput) -> bool:
        return True

    def warmup(self, inputs: ModelInput) -> StageOutput:
        return self.execute(inputs)

    def reset_graphs(self) -> None:
        return None

    def execute(self, inputs: ModelInput) -> StageOutput:
        contexts = {}
        for builder in self.builders:
            value = builder.build(inputs.input_batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        context = ForwardContext(contexts, inputs.layer_synchronizer, inputs.layer_load_context)
        with set_forward_context(context):
            output = self.model(inputs.input_ids, inputs.positions, inputs.input_embedding)
        return cast(StageOutput, output)
