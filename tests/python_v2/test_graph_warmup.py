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

import pytest

from xllm.python_v2.model_executor.graph_warmup import GraphWarmupPlan


def test_graph_warmup_plan_maps_token_rows_for_width_one() -> None:
    plan = GraphWarmupPlan.from_token_rows((1, 2, 4), query_width=1, max_requests=4)

    assert tuple((bucket.token_rows, bucket.request_capacity) for bucket in plan.buckets) == (
        (1, 1),
        (2, 2),
        (4, 4),
    )
    assert plan.bucket_for(3).token_rows == 4


def test_graph_warmup_plan_maps_token_rows_for_query_width() -> None:
    plan = GraphWarmupPlan.from_token_rows((4, 8, 16), query_width=4, max_requests=4)

    assert tuple((bucket.token_rows, bucket.request_capacity) for bucket in plan.buckets) == (
        (4, 1),
        (8, 2),
        (16, 4),
    )
    assert plan.bucket_for(9).token_rows == 16


def test_graph_warmup_plan_rejects_incomplete_query_blocks() -> None:
    with pytest.raises(ValueError, match="complete query blocks"):
        GraphWarmupPlan.from_token_rows((4, 6), query_width=4, max_requests=4)
