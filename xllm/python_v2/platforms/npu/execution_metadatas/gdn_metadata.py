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

"""Execution metadata for NPU gated-delta-network phases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.ops.cache import LayerCache, normalize_layer_caches
from xllm.python_v2.utils.utils import merge_text_config

MEGA_GDN_MTP_MIN_VERIFY_TOKENS = 2
MEGA_GDN_MTP_MAX_VERIFY_TOKENS = 17
_MEGA_GDN_CHUNK_SIZE = 128


@runtime_checkable
class GdnAttentionMetadata(Protocol):
    linear_state_indices: torch.Tensor | None
    linear_state_read_indices: torch.Tensor | None
    linear_state_write_indices: torch.Tensor | None
    has_initial_state: torch.Tensor | None
    num_accepted_tokens: torch.Tensor | None
    q_cu_seq_lens: torch.Tensor | None
    is_prefill: bool
    is_chunked_prefill: bool
    is_spec_verify: bool


@dataclass(frozen=True, slots=True)
class GdnStateCache:
    conv_state: torch.Tensor
    ssm_state: torch.Tensor


@dataclass(frozen=True, slots=True)
class GdnMetadata:
    state_caches: Mapping[int, GdnStateCache]


@dataclass(frozen=True, slots=True)
class GdnPrefillMetadata(GdnMetadata):
    conv_read_indices: torch.Tensor
    conv_write_indices: torch.Tensor
    ssm_read_indices: torch.Tensor
    ssm_write_indices: torch.Tensor
    cu_seqlens: torch.Tensor
    num_matrices: int


@dataclass(frozen=True, slots=True)
class GdnDecodeMetadata(GdnMetadata):
    read_state_indices: torch.Tensor
    write_state_indices: torch.Tensor


@dataclass(frozen=True, slots=True)
class GdnSpecVerifyMetadata(GdnDecodeMetadata):
    num_accepted_tokens: torch.Tensor
    num_tail_padding_tokens: int = 0


def _build_mega_prefill_indices(
    read_state_indices: torch.Tensor,
    write_state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    checkpoint_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if checkpoint_stride <= 0:
        raise ValueError("GDN SSM checkpoint stride must be positive")
    if (
        read_state_indices.dim() != 1
        or write_state_indices.shape != read_state_indices.shape
        or has_initial_state.shape != read_state_indices.shape
    ):
        raise ValueError("GDN state indices and validity must be sequence-scoped")

    conv_read_source = read_state_indices.to(dtype=torch.int32).contiguous()
    conv_write = write_state_indices.to(dtype=torch.int32).contiguous()
    valid_read = has_initial_state.to(dtype=torch.bool) & (conv_read_source > 0)
    invalid = torch.full_like(conv_read_source, -1)
    conv_read = torch.where(valid_read, conv_read_source, invalid).contiguous()
    ssm_write = (conv_write * checkpoint_stride).contiguous()
    ssm_read_source = conv_read_source * checkpoint_stride
    ssm_read = torch.where(valid_read, ssm_read_source, invalid).contiguous()
    return conv_read, conv_write, ssm_read, ssm_write


def _compute_mega_prefill_num_matrices(query_lengths: Sequence[int], num_value_heads: int) -> int:
    if not query_lengths or any(length <= 0 for length in query_lengths):
        raise ValueError("GDN prefill query lengths must be positive")
    return (
        sum((length + _MEGA_GDN_CHUNK_SIZE - 1) // _MEGA_GDN_CHUNK_SIZE for length in query_lengths) * num_value_heads
    )


class GdnMetadataBuilder:
    """Bind layer state once, then build phase-specific operator metadata."""

    metadata_type = GdnMetadata

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> GdnMetadataBuilder | None:
        normalized = merge_text_config(config)
        num_layers = int(normalized.get("n_layers", normalized.get("num_hidden_layers", 0)))
        layer_types_value = normalized.get("layer_types")
        if layer_types_value is not None:
            if not isinstance(layer_types_value, Sequence) or isinstance(layer_types_value, (str, bytes)):
                raise TypeError("GDN layer_types must be a sequence")
            layer_types = tuple(str(layer_type) for layer_type in layer_types_value)
        else:
            layer_types = ()
        if not layer_types:
            full_attention_interval = int(normalized.get("full_attention_interval", 4))
            if full_attention_interval <= 0:
                raise ValueError("GDN full-attention interval must be positive")
            layer_types = tuple(
                "full_attention" if (layer_id + 1) % full_attention_interval == 0 else "linear_attention"
                for layer_id in range(num_layers)
            )
        if len(layer_types) != num_layers:
            raise ValueError("GDN layer_types must contain one entry per layer")

        layer_ids = tuple(
            layer_id for layer_id, layer_type in enumerate(layer_types) if layer_type == "linear_attention"
        )
        if not layer_ids:
            return None
        if int(normalized.get("cp_size", 1)) != 1:
            raise NotImplementedError("GDN NPU GDN requires cp_size=1")
        num_speculative_tokens = int(normalized.get("num_speculative_tokens", 0))
        if num_speculative_tokens != 0 and not (
            MEGA_GDN_MTP_MIN_VERIFY_TOKENS <= num_speculative_tokens + 1 <= MEGA_GDN_MTP_MAX_VERIFY_TOKENS
        ):
            raise NotImplementedError(
                f"GDN MegaGdnMtpDecode supports {MEGA_GDN_MTP_MIN_VERIFY_TOKENS} "
                f"to {MEGA_GDN_MTP_MAX_VERIFY_TOKENS} verify tokens"
            )

        tp_size = int(normalized.get("tp_size", 1))
        if tp_size <= 0:
            raise ValueError("GDN TP size must be positive")
        global_num_key_heads = int(normalized.get("linear_num_key_heads", 16))
        global_num_value_heads = int(normalized.get("linear_num_value_heads", 32))
        if global_num_key_heads % tp_size or global_num_value_heads % tp_size:
            raise ValueError("GDN linear-attention heads must be divisible by TP size")
        num_key_heads = global_num_key_heads // tp_size
        num_value_heads = global_num_value_heads // tp_size
        key_head_dim = int(normalized.get("linear_key_head_dim", 128))
        value_head_dim = int(normalized.get("linear_value_head_dim", 128))
        conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
        return cls(
            layer_ids=layer_ids,
            num_value_heads=num_value_heads,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            conv_dim=conv_dim,
        )

    def __init__(
        self,
        layer_ids: tuple[int, ...],
        num_value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
        conv_dim: int,
    ) -> None:
        if not layer_ids or len(set(layer_ids)) != len(layer_ids) or any(layer_id < 0 for layer_id in layer_ids):
            raise ValueError("GDN layer ids must be non-empty, unique, and non-negative")
        if min(num_value_heads, key_head_dim, value_head_dim, conv_dim) <= 0:
            raise ValueError("GDN geometry must be positive")
        self._layer_ids = layer_ids
        self._num_value_heads = num_value_heads
        self._key_head_dim = key_head_dim
        self._value_head_dim = value_head_dim
        self._conv_dim = conv_dim
        self._checkpoint_stride: int | None = None
        self._state_caches: dict[int, GdnStateCache] | None = None
        self._cache_device: torch.device | None = None

    def bind_kv_caches(
        self,
        layer_caches: Sequence[LayerCache | tuple[torch.Tensor | None, ...]],
    ) -> None:
        caches = normalize_layer_caches(layer_caches)
        checkpoint_stride: int | None = None
        cache_device: torch.device | None = None
        state_caches: dict[int, GdnStateCache] = {}
        for layer_id in self._layer_ids:
            if layer_id >= len(caches):
                raise ValueError(f"GDN cache is missing for layer {layer_id}")
            cache = caches[layer_id]
            conv_state, ssm_state = cache.conv, cache.ssm
            if conv_state is None or ssm_state is None:
                raise ValueError(f"GDN state cache is missing for layer {layer_id}")
            if conv_state.dim() != 3 or conv_state.shape[0] <= 0 or conv_state.shape[2] != self._conv_dim:
                raise ValueError(f"GDN Conv cache has invalid geometry for layer {layer_id}")
            if (
                ssm_state.dim() != 4
                or ssm_state.shape[0] <= 0
                or ssm_state.shape[0] % conv_state.shape[0] != 0
                or ssm_state.shape[1:] != (self._num_value_heads, self._key_head_dim, self._value_head_dim)
            ):
                raise ValueError(f"GDN SSM cache has invalid geometry for layer {layer_id}")
            if conv_state.dtype != torch.bfloat16 or ssm_state.dtype != torch.float32:
                raise ValueError(f"GDN state cache has invalid dtype for layer {layer_id}")
            if conv_state.device != ssm_state.device:
                raise ValueError(f"GDN state caches are on different devices for layer {layer_id}")
            if cache_device is None:
                cache_device = conv_state.device
            elif cache_device != conv_state.device:
                raise ValueError("GDN layers must use one cache device")

            layer_stride = ssm_state.shape[0] // conv_state.shape[0]
            if conv_state.shape[1] != layer_stride + 2:
                raise ValueError(f"GDN Conv history has invalid geometry for layer {layer_id}")
            if checkpoint_stride is None:
                checkpoint_stride = layer_stride
            elif checkpoint_stride != layer_stride:
                raise ValueError("GDN layers must use one checkpoint stride")
            state_caches[layer_id] = GdnStateCache(conv_state=conv_state, ssm_state=ssm_state)

        self._checkpoint_stride = checkpoint_stride
        self._state_caches = state_caches
        self._cache_device = cache_device

    def build(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        if not isinstance(metadata, GdnAttentionMetadata):
            raise TypeError("GDN requires typed attention metadata")
        state_caches = self._require_state_caches(input_batch.input_ids.device)
        if input_batch.is_dummy:
            return self._build_dummy_metadata(input_batch, state_caches)
        read_indices, write_indices = self._resolve_indices(metadata, input_batch.input_ids.device)
        if metadata.is_spec_verify:
            num_accepted = metadata.num_accepted_tokens
            if num_accepted is None:
                raise ValueError("GDN spec verify requires num_accepted_tokens")
            return GdnSpecVerifyMetadata(
                state_caches=state_caches,
                read_state_indices=read_indices,
                write_state_indices=write_indices,
                num_accepted_tokens=num_accepted.to(device=input_batch.input_ids.device, dtype=torch.int32),
            )
        if metadata.is_prefill or any(input_batch.is_prefilling):
            return self._build_prefill_metadata(input_batch, metadata, read_indices, write_indices, state_caches)
        if read_indices.numel() != input_batch.num_tokens:
            raise ValueError("GDN decode requires one state slot per token")
        return GdnDecodeMetadata(
            state_caches=state_caches,
            read_state_indices=read_indices,
            write_state_indices=write_indices,
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        if not isinstance(metadata, GdnAttentionMetadata):
            raise TypeError("GDN requires typed attention metadata")
        device = input_batch.input_ids.device
        state_caches = self._require_state_caches(device)
        if metadata.is_spec_verify:
            request_capacity = self._spec_verify_request_capacity(input_batch)
            width = self._checkpoint_stride
            if width is None or not MEGA_GDN_MTP_MIN_VERIFY_TOKENS <= width <= MEGA_GDN_MTP_MAX_VERIFY_TOKENS:
                raise NotImplementedError("GDN verify width is unsupported by MegaGdnMtpDecode")
            return GdnSpecVerifyMetadata(
                state_caches=state_caches,
                read_state_indices=torch.zeros(request_capacity, dtype=torch.int32, device=device),
                write_state_indices=torch.zeros(request_capacity, dtype=torch.int32, device=device),
                num_accepted_tokens=torch.ones(request_capacity, dtype=torch.int32, device=device),
                num_tail_padding_tokens=input_batch.num_tokens_after_padding % width,
            )
        if metadata.is_prefill or any(input_batch.is_prefilling):
            raise NotImplementedError("GDN ACL Graph supports decode only")
        token_capacity = input_batch.num_tokens_after_padding
        if token_capacity <= 0:
            raise ValueError("GDN graph token capacity must be positive")
        return GdnDecodeMetadata(
            state_caches=state_caches,
            read_state_indices=torch.zeros(token_capacity, dtype=torch.int32, device=device),
            write_state_indices=torch.zeros(token_capacity, dtype=torch.int32, device=device),
        )

    def update_persistent(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
    ) -> None:
        if not isinstance(metadata, GdnAttentionMetadata):
            raise TypeError("GDN requires typed attention metadata")
        if isinstance(persistent_metadata, GdnSpecVerifyMetadata):
            self._update_persistent_spec_verify(persistent_metadata, input_batch, metadata)
            return
        if not isinstance(persistent_metadata, GdnDecodeMetadata):
            raise TypeError("GDN received invalid persistent metadata")
        if metadata.is_prefill or any(input_batch.is_prefilling):
            raise NotImplementedError("GDN ACL Graph supports decode only")
        token_capacity = persistent_metadata.read_state_indices.numel()
        if input_batch.num_tokens_after_padding != token_capacity:
            raise RuntimeError("GDN metadata capacity does not match the execution batch")
        if input_batch.num_tokens <= 0 or input_batch.num_tokens > token_capacity:
            raise ValueError("GDN token count must fit the graph capacity")
        read_indices, write_indices = self._resolve_indices(metadata, persistent_metadata.read_state_indices.device)
        if read_indices.numel() != input_batch.num_tokens:
            raise ValueError("GDN decode requires one state slot per token")
        persistent_metadata.read_state_indices.zero_()
        persistent_metadata.write_state_indices.zero_()
        persistent_metadata.read_state_indices[: input_batch.num_tokens].copy_(read_indices)
        persistent_metadata.write_state_indices[: input_batch.num_tokens].copy_(write_indices)

    def _update_persistent_spec_verify(
        self,
        persistent: GdnSpecVerifyMetadata,
        input_batch: InputBatch,
        metadata: GdnAttentionMetadata,
    ) -> None:
        if not metadata.is_spec_verify:
            raise ValueError("GDN verify graph requires speculative-verify metadata")
        request_capacity = self._spec_verify_request_capacity(input_batch)
        if persistent.read_state_indices.shape != (request_capacity,):
            raise ValueError("GDN verify graph capacity does not match the execution batch")
        if input_batch.is_dummy:
            persistent.read_state_indices.zero_()
            persistent.write_state_indices.zero_()
            persistent.num_accepted_tokens.fill_(1)
            return
        read_indices, write_indices = self._resolve_indices(metadata, input_batch.input_ids.device)
        accepted = metadata.num_accepted_tokens
        if accepted is None or accepted.shape != (input_batch.num_reqs,):
            raise ValueError("GDN verify requires one accepted-token count per request")
        persistent.read_state_indices.zero_()
        persistent.write_state_indices.zero_()
        persistent.num_accepted_tokens.fill_(1)
        persistent.read_state_indices[: input_batch.num_reqs].copy_(read_indices)
        persistent.write_state_indices[: input_batch.num_reqs].copy_(write_indices)
        persistent.num_accepted_tokens[: input_batch.num_reqs].copy_(
            accepted.to(device=input_batch.input_ids.device, dtype=torch.int32)
        )

    def _spec_verify_request_capacity(self, input_batch: InputBatch) -> int:
        width = self._checkpoint_stride
        if width is None:
            raise RuntimeError("GDN state caches must be bound before execution")
        if input_batch.is_dummy:
            if input_batch.num_reqs != 0 or input_batch.num_tokens != 1:
                raise ValueError("GDN requires one execution row for an empty DP shard")
        elif input_batch.num_reqs <= 0:
            raise ValueError("GDN verify requires at least one request")
        if any(count != width for count in input_batch.num_scheduled_tokens):
            raise ValueError("GDN verify width must match the bound cache checkpoint stride")
        return input_batch.num_tokens_after_padding // width

    def _build_dummy_metadata(
        self,
        input_batch: InputBatch,
        state_caches: Mapping[int, GdnStateCache],
    ) -> GdnPrefillMetadata:
        if input_batch.num_reqs != 0 or input_batch.num_tokens != 1:
            raise ValueError("GDN requires one execution row for an empty DP shard")
        device = input_batch.input_ids.device
        read_indices = torch.full((1,), -1, dtype=torch.int32, device=device)
        write_indices = torch.zeros(1, dtype=torch.int32, device=device)
        return GdnPrefillMetadata(
            state_caches=state_caches,
            conv_read_indices=read_indices,
            conv_write_indices=write_indices,
            ssm_read_indices=read_indices,
            ssm_write_indices=write_indices,
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device),
            num_matrices=self._num_value_heads,
        )

    def _build_prefill_metadata(
        self,
        input_batch: InputBatch,
        metadata: GdnAttentionMetadata,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
        state_caches: Mapping[int, GdnStateCache],
    ) -> GdnPrefillMetadata:
        checkpoint_stride = self._checkpoint_stride
        if checkpoint_stride is None:
            raise RuntimeError("GDN state caches must be bound before execution")
        if write_indices.numel() != input_batch.num_reqs:
            raise ValueError("GDN prefill requires one state slot per request")
        has_initial_state = metadata.has_initial_state
        if has_initial_state is None:
            raise RuntimeError("GDN prefill requires initial-state validity")

        device = input_batch.input_ids.device
        conv_read, conv_write, ssm_read, ssm_write = _build_mega_prefill_indices(
            read_indices,
            write_indices,
            has_initial_state.to(device=device, dtype=torch.bool),
            checkpoint_stride,
        )
        source_cu_seqlens = metadata.q_cu_seq_lens
        if source_cu_seqlens is None:
            cu_seqlens = torch.tensor(input_batch.query_start_loc, dtype=torch.int32, device=device)
        else:
            cu_seqlens = source_cu_seqlens.to(device=device, dtype=torch.int32).contiguous()
        return GdnPrefillMetadata(
            state_caches=state_caches,
            conv_read_indices=conv_read,
            conv_write_indices=conv_write,
            ssm_read_indices=ssm_read,
            ssm_write_indices=ssm_write,
            cu_seqlens=cu_seqlens,
            num_matrices=_compute_mega_prefill_num_matrices(input_batch.num_scheduled_tokens, self._num_value_heads),
        )

    def _require_state_caches(self, device: torch.device) -> Mapping[int, GdnStateCache]:
        if self._state_caches is None:
            raise RuntimeError("GDN state caches must be bound before execution")
        if self._cache_device != device:
            raise ValueError("GDN state cache device does not match the input")
        return self._state_caches

    @staticmethod
    def _resolve_indices(metadata: GdnAttentionMetadata, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        write_indices = metadata.linear_state_write_indices
        if write_indices is None:
            write_indices = metadata.linear_state_indices
        read_indices = metadata.linear_state_read_indices
        if write_indices is None:
            raise RuntimeError("GDN requires state indices")
        if read_indices is None:
            read_indices = write_indices
        return (
            read_indices.to(device=device, dtype=torch.int32).contiguous(),
            write_indices.to(device=device, dtype=torch.int32).contiguous(),
        )
