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

"""Warp-local greedy traversal of DFlash2 selector edges."""

import tilelang
import tilelang.language as T

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def greedy_path_kernel(steps: int, top_k: int) -> object:
    if steps <= 0 or not 0 < top_k <= 32:
        raise ValueError("MUSA greedy selector requires positive steps and top_k <= 32")
    requests = T.dynamic("requests")

    @T.prim_func
    def _kernel(
        logits: T.Tensor((requests, steps, top_k, top_k), "float32"),
        candidates: T.Tensor((requests, steps, top_k), "int64"),
        tokens: T.Tensor((requests, steps), "int64"),
    ) -> None:
        with T.Kernel(requests, threads=32) as (request,):
            lane = T.get_thread_binding()
            previous = T.alloc_local((1,), "int32")
            score = T.alloc_local((1,), "float32")
            maximum = T.alloc_local((1,), "float32")
            winner = T.alloc_local((1,), "int32")
            previous[0] = 0
            for step in T.unroll(steps):
                score[0] = -T.infinity("float32")
                if lane < top_k:
                    score[0] = logits[request, step, previous[0], lane]
                maximum[0] = T.if_then_else(T.isnan(score[0]), -T.infinity("float32"), score[0])
                for shift in T.unroll(5):
                    maximum[0] = T.max(maximum[0], T.shfl_xor(maximum[0], 16 >> shift))
                # Torch argmax selects the first NaN, otherwise the first max.
                # Negative indices make any NaN take precedence over +inf.
                winner[0] = T.if_then_else(
                    lane < top_k,
                    T.if_then_else(T.isnan(score[0]), lane - 32, T.if_then_else(score[0] == maximum[0], lane, 32)),
                    32,
                )
                for shift in T.unroll(5):
                    winner[0] = T.min(winner[0], T.shfl_xor(winner[0], 16 >> shift))
                previous[0] = T.if_then_else(winner[0] < 0, winner[0] + 32, winner[0])
                if lane == 0:
                    tokens[request, step] = candidates[request, step, previous[0]]

    return _kernel
