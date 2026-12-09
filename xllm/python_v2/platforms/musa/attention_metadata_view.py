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

from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch


def _execution_rows(input_batch: InputBatch) -> int:
    """Return materialized request rows, including an empty-DP dummy row."""
    return max(input_batch.num_reqs, int(input_batch.is_dummy))


def _validate_integer_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    ndim: int,
    size: int | None = None,
) -> None:
    if tensor.ndim != ndim or (size is not None and tensor.numel() != size):
        raise ValueError(f"{name} has an invalid shape for the authoritative InputBatch")
    if tensor.device != device:
        raise ValueError(f"{name} must use the input device")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must use an integer dtype")


@dataclass(frozen=True, slots=True)
class AttentionMetadataView:
    """Python view of the attention/cache facts for one model step."""

    slot_mapping: torch.Tensor
    block_table: torch.Tensor | None
    kv_seq_lens: torch.Tensor | None
    linear_state_indices: torch.Tensor | None = None
    linear_state_read_indices: torch.Tensor | None = None
    linear_state_write_indices: torch.Tensor | None = None
    has_initial_state: torch.Tensor | None = None
    num_accepted_tokens: torch.Tensor | None = None
    q_cu_seq_lens: torch.Tensor | None = None
    is_prefill: bool = False
    is_chunked_prefill: bool = False
    is_spec_verify: bool = False
    use_dflash_proposal_attention: bool = False  # Draft-block attention semantics, also required for graph eligibility.
    q_cu_seq_lens_host_values: tuple[int, ...] | None = None
    kv_seq_lens_host_values: tuple[int, ...] | None = None
    slot_mapping_host_values: tuple[int, ...] | None = None
    block_table_host_values: tuple[tuple[int, ...], ...] | None = None

    def validate_for_batch(self, input_batch: InputBatch) -> None:
        device = input_batch.input_ids.device
        execution_rows = _execution_rows(input_batch)
        _validate_integer_tensor(
            "slot_mapping",
            self.slot_mapping,
            device=device,
            ndim=1,
            size=input_batch.num_tokens,
        )
        if self.block_table is not None:
            _validate_integer_tensor(
                "block_table",
                self.block_table,
                device=device,
                ndim=2,
                size=execution_rows * self.block_table.shape[1],
            )
        if self.kv_seq_lens is not None:
            _validate_integer_tensor(
                "kv_seq_lens",
                self.kv_seq_lens,
                device=device,
                ndim=1,
                size=execution_rows,
            )
        if self.q_cu_seq_lens is not None:
            expected_sizes = (input_batch.num_reqs + 1,)
            if input_batch.is_dummy:
                expected_sizes = (1, execution_rows + 1)
            _validate_integer_tensor("q_cu_seq_lens", self.q_cu_seq_lens, device=device, ndim=1)
            if self.q_cu_seq_lens.numel() not in expected_sizes:
                raise ValueError("q_cu_seq_lens has an invalid shape for the authoritative InputBatch")
        for name, tensor in (
            ("linear_state_indices", self.linear_state_indices),
            ("linear_state_read_indices", self.linear_state_read_indices),
            ("linear_state_write_indices", self.linear_state_write_indices),
        ):
            if tensor is not None:
                _validate_integer_tensor(name, tensor, device=device, ndim=1)
        if (
            self.linear_state_read_indices is not None
            and self.linear_state_write_indices is not None
            and self.linear_state_read_indices.shape != self.linear_state_write_indices.shape
        ):
            raise ValueError("linear state read/write indices must have matching shapes")
        if self.has_initial_state is not None:
            if self.has_initial_state.ndim != 1 or self.has_initial_state.numel() != execution_rows:
                raise ValueError("has_initial_state must contain one value per request")
            if self.has_initial_state.device != device:
                raise ValueError("has_initial_state must use the input device")
        if self.num_accepted_tokens is not None:
            _validate_integer_tensor(
                "num_accepted_tokens",
                self.num_accepted_tokens,
                device=device,
                ndim=1,
                size=execution_rows,
            )

        if self.slot_mapping_host_values is not None and len(self.slot_mapping_host_values) != input_batch.num_tokens:
            raise ValueError("Host slot mapping must match the authoritative token count")
        if self.kv_seq_lens_host_values is not None and len(self.kv_seq_lens_host_values) != execution_rows:
            raise ValueError("Host KV lengths must match the authoritative request count")
        if self.q_cu_seq_lens_host_values is not None:
            expected_host_sizes = (input_batch.num_reqs + 1,)
            if input_batch.is_dummy:
                expected_host_sizes = (1, execution_rows + 1)
            if len(self.q_cu_seq_lens_host_values) not in expected_host_sizes:
                raise ValueError("Host q_cu_seq_lens must contain one boundary per request")
            if not input_batch.is_dummy and self.q_cu_seq_lens_host_values[1:] != input_batch.query_start_loc[1:]:
                raise ValueError("Host q_cu_seq_lens disagrees with the authoritative query layout")
        if self.block_table_host_values is not None:
            if len(self.block_table_host_values) != execution_rows:
                raise ValueError("Host block table must match the authoritative request count")
            if self.block_table is not None and any(
                len(row) != self.block_table.shape[1] for row in self.block_table_host_values
            ):
                raise ValueError("Host block-table rows must match the block-table width")


__all__ = ["AttentionMetadataView"]
