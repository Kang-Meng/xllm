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

"""Token-row graph warmup planning shared by execution backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .model_input import ModelInput


@runtime_checkable
class GraphWarmupInputProvider(Protocol):
    """Adapt one runner input to each configured graph warmup bucket."""

    def graph_warmup_input(self, inputs: ModelInput, plan: GraphWarmupPlan | None) -> ModelInput | None: ...


@dataclass(frozen=True, slots=True)
class GraphWarmupBucket:
    """One token-row bucket and its complete-query request capacity."""

    token_rows: int
    request_capacity: int


@dataclass(frozen=True, slots=True)
class GraphWarmupPlan:
    """Validated token-row capture buckets for one runner query width."""

    query_width: int
    buckets: tuple[GraphWarmupBucket, ...]

    @classmethod
    def from_token_rows(
        cls,
        token_rows: Sequence[int],
        *,
        query_width: int,
        max_requests: int,
    ) -> GraphWarmupPlan:
        if query_width <= 0:
            raise ValueError("Graph warmup query_width must be positive")
        if max_requests <= 0:
            raise ValueError("Graph warmup max_requests must be positive")
        capacities = tuple(token_rows)
        if any(type(size) is not int or size <= 0 for size in capacities):
            raise ValueError("Graph warmup token rows must be positive integers")
        if tuple(sorted(set(capacities))) != capacities:
            raise ValueError("Graph warmup token rows must be sorted and unique")
        if any(size % query_width for size in capacities):
            raise ValueError("Graph warmup token rows must contain complete query blocks")
        buckets = tuple(GraphWarmupBucket(size, size // query_width) for size in capacities)
        if any(bucket.request_capacity > max_requests for bucket in buckets):
            raise ValueError("Graph warmup bucket exceeds request capacity")
        return cls(query_width, buckets)

    def bucket_for(self, token_rows: int) -> GraphWarmupBucket | None:
        """Return the smallest configured bucket covering the token rows."""
        return next((bucket for bucket in self.buckets if bucket.token_rows >= token_rows), None)


__all__ = ["GraphWarmupBucket", "GraphWarmupInputProvider", "GraphWarmupPlan"]
