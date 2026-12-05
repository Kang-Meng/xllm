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

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _copy_state_rows_kernel(state_size: int, dtype: str) -> object:
    rows, slots = T.dynamic("rows"), T.dynamic("slots")

    @T.prim_func
    def _kernel(
        source: T.Tensor((rows, state_size), dtype),
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((rows,), "int32"),
        valid: T.Tensor((rows,), "bool"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, 512), rows, threads=256) as (block, row):
            if indices[row] > 0:
                for offset in T.Parallel(512):
                    column = block * 512 + offset
                    if column < state_size:
                        state[indices[row], column] = T.if_then_else(valid[row], source[row, column], T.cast(0, dtype))

    return _kernel


def copy_gdn_state_rows(state: torch.Tensor, read: torch.Tensor, write: torch.Tensor, valid: torch.Tensor) -> None:
    # Gather all sources before writing; compaction can exchange two live slots.
    source = state.index_select(0, read.clamp_min(0).to(torch.long)).contiguous()
    size = source.numel() // read.numel()
    _copy_state_rows_kernel(size, str(state.dtype).removeprefix("torch."))(
        source.view(read.numel(), size), state.view(state.shape[0], size), write, valid
    )


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _gather_state_kernel(state_size: int, dtype: str) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")

    @T.prim_func
    def _kernel(
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((sequences,), "int32"),
        has_initial: T.Tensor((sequences,), "bool"),
        initial: T.Tensor((sequences, state_size), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, 512), sequences, threads=256) as (block, sequence):
            for offset in T.Parallel(512):
                column = block * 512 + offset
                if column < state_size:
                    if indices[sequence] > 0 and has_initial[sequence]:
                        initial[sequence, column] = T.cast(state[indices[sequence], column], "float32")
                    else:
                        initial[sequence, column] = 0.0

    return _kernel


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _finalize_state_kernel(state_size: int, output_width: int, dtype: str) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")
    tokens = T.dynamic("tokens")
    state_blocks = T.ceildiv(state_size, 512)
    output_columns = T.ceildiv(output_width, 512)
    output_blocks = T.ceildiv(tokens, 32) * output_columns

    @T.prim_func
    def _kernel(
        final: T.Tensor((sequences, state_size), "float32"),
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((sequences,), "int32"),
        cu_seqlens: T.Tensor((sequences + 1,), "int32"),
        output: T.Tensor((tokens, output_width), "bfloat16"),
    ) -> None:
        with T.Kernel(state_blocks + output_blocks, sequences, threads=256) as (block, sequence):
            if block < state_blocks:
                if indices[sequence] > 0:
                    for offset in T.Parallel(512):
                        column = block * 512 + offset
                        if column < state_size:
                            state[indices[sequence], column] = T.cast(final[sequence, column], dtype)
            else:
                output_block = block - state_blocks
                tile = output_block // output_columns
                # Valid sequences need no output work. Tile padding by sequence
                # instead of launching a CTA and binary search for every token.
                if indices[sequence] == 0:
                    for offset in T.Parallel(32 * 512):
                        token = cu_seqlens[sequence] + tile * 32 + offset // 512
                        column = (output_block % output_columns) * 512 + offset % 512
                        if token < cu_seqlens[sequence + 1] and column < output_width:
                            output[token, column] = 0.0

    return _kernel


def prepare_gdn_prefill_state(state: torch.Tensor, indices: torch.Tensor, has_initial: torch.Tensor) -> torch.Tensor:
    initial = torch.empty((indices.numel(), *state.shape[1:]), device=state.device, dtype=torch.float32)
    state_size = initial[0].numel()
    _gather_state_kernel(state_size, str(state.dtype).removeprefix("torch."))(
        state.view(state.shape[0], state_size),
        indices,
        has_initial,
        initial.view(indices.numel(), state_size),
    )
    return initial


def finalize_gdn_prefill_state(
    output: torch.Tensor,
    final: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    state_size = final[0].numel()
    output_width = output.shape[1] * output.shape[2]
    _finalize_state_kernel(state_size, output_width, str(state.dtype).removeprefix("torch."))(
        final.view(indices.numel(), state_size),
        state.view(state.shape[0], state_size),
        indices,
        cu_seqlens,
        output.view(output.shape[0], output_width),
    )
    return output


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _publish_verify_checkpoints_kernel(state_size: int, width: int) -> object:
    requests, slots = T.dynamic("requests"), T.dynamic("slots")

    @T.prim_func
    def _kernel(
        intermediate: T.Tensor((requests, width, state_size), "float32"),
        state: T.Tensor((slots, width, state_size), "float32"),
        write_indices: T.Tensor((requests,), "int32"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, 512), width, requests, threads=256) as (block, step, request):
            if write_indices[request] > 0:
                for offset in T.Parallel(512):
                    column = block * 512 + offset
                    if column < state_size:
                        state[write_indices[request], step, column] = intermediate[request, step, column]

    return _kernel


def publish_gdn_verify_checkpoints(
    intermediate: torch.Tensor, state: torch.Tensor, write_indices: torch.Tensor
) -> None:
    """Publish after all accepted-state reads, including when slots exchange owners."""
    requests, width = intermediate.shape[:2]
    state_size = state[0].numel()
    _publish_verify_checkpoints_kernel(state_size, width)(
        intermediate.view(requests, width, state_size),
        state.view(state.shape[0] // width, width, state_size),
        write_indices,
    )
