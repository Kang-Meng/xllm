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

import torch

from xllm.python.attention.backend import AttentionMetadata
from xllm.python.model_executor.cp_utils import CpContext, build_cp_context, prepare_cp_mmrs_context
from xllm.python.model_executor.forward_context import (
    EplbRuntimeState,
    ForwardContext,
    LayerLoadContext,
    LayerSynchronizer,
    WeightStreamSynchronizer,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch
from xllm.python.model_executor.model_output import ModelOutput
from xllm.python.model_executor.runners.base import BaseRunner, ModelExecutionOutput
from xllm.python.models.multimodal import MultimodalInputs


def _per_seq_lens_from_metadata(
    metadata: AttentionMetadata,
    *,
    include_prefix: bool,
) -> tuple[list[int], list[int]] | None:
    """Per-sequence query and KV lengths for the packed prefill batch.

    Read the host-side, non-cumulative lengths without a D2H copy. MLA chunked
    prefill keeps the full KV length so its cached prefix is visible; non-MLA
    CP preserves the existing query-only contract by using the query length for
    both values. Returns None when a required field is absent.
    """
    q_lens = metadata.q_seq_lens_host
    kv_lens = metadata.kv_seq_lens_host if include_prefix else q_lens
    if q_lens is None or kv_lens is None:
        return None
    return q_lens.tolist(), kv_lens.tolist()


class EagerRunner(BaseRunner):
    # Context-Parallel config, set by ModelExecutor when cp_size > 1. CP shards
    # the prefill sequence across these ranks; decode is left on the non-CP path.
    cp_size: int = 1
    cp_rank: int = 0
    mmrs_comm_mode: str = "aiv"
    _cp_context_key: tuple[tuple[int, ...], tuple[int, ...], int, int, torch.device] | None = None
    _cp_context: CpContext | None = None
    _cp_mmrs_enabled: bool | None = None

    @property
    def cp_mmrs_enabled(self) -> bool:
        # First queried during CP plan preparation, after weight loading has
        # resolved projection eligibility. It is fixed for this bound model.
        if self._cp_mmrs_enabled is None:
            self._cp_mmrs_enabled = any(
                getattr(module, "requires_cp_mmrs", False) is True for module in self.model.modules()
            )
        return self._cp_mmrs_enabled

    @property
    def model_restores_aux_hidden_under_cp(self) -> bool:
        """Whether the bound model restores the aux-hidden buffer to global
        row order under Context Parallelism, which is what a target-side
        speculative-verification draft (e.g. DFlash2) consumes.

        Having capture layers configured is NOT sufficient: a model may
        capture aux rows yet leave them in CP-sharded order at the model
        exit, and a draft reading sharded rows silently consumes
        token-misaligned hidden. GLM-5.2, GLM-5 Next and DeepSeek-V4
        explicitly restore both buffers before opting into this capability.

        Necessary, NOT sufficient. This attribute is the model-side half of
        the admission only: whether a given model+algorithm pairing may run
        spec-verify under CP is decided solely by the C++ admission
        (master.cpp's CP gates + the SpeculativeConfig predicates), the one
        place that knows the algorithm. A shape this runner sees has already
        passed that admission; this gate then fails closed on any model
        that never proved the aux-restore capability (explicit opt-in class
        attribute; anything else -- including every model that never wired
        the attribute -- stays refused).
        """
        return bool(getattr(self.model, "restores_aux_hidden_under_cp", False))

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: AttentionMetadata,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: LayerSynchronizer | None = None,
        eplb: EplbRuntimeState | None = None,
        input_batch: InputBatch | None = None,
        layer_load_context: LayerLoadContext | None = None,
        multimodal_inputs: MultimodalInputs | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
        weight_stream_synchronizer: WeightStreamSynchronizer | None = None,
    ) -> ModelExecutionOutput:
        cp_context = None
        supports_cp_prefix = self.attention_backend is not None and (
            self.attention_backend.is_mla or getattr(self.attention_backend, "supports_prefill_cp", False)
        )
        is_empty_rank = bool(getattr(metadata, "is_dummy", False))
        is_mla_cp_prefill = (
            not is_empty_rank
            and self.cp_size > 1
            and supports_cp_prefix
            and (metadata.is_prefill or metadata.is_chunked_prefill)
        )
        # B6 (research/b6-spec-verify-v3-cp-safety.md) confirmed the
        # model-level aux-hidden-buffer CP restore -- and, for glm5_next's
        # KDA layers specifically, the sequence-major checkpoint updates
        # DFlash2's target-verify path uses -- are both CP-safe.
        # Gate on the model's explicit CP aux-restore capability rather
        # than capture configuration: only a model that merges the aux
        # buffer back to global row order feeds a draft token-aligned rows.
        # Capture configured but sharded, or absent, must both stay refused.
        if is_mla_cp_prefill and metadata.is_spec_verify and not self.model_restores_aux_hidden_under_cp:
            raise NotImplementedError(
                "Python Context-Parallel does not support this target-side speculative verification path"
            )
        if is_mla_cp_prefill and metadata.is_mixed:
            raise NotImplementedError("Python Context-Parallel does not support mixed batches")

        use_cp_context = (
            self.attention_backend is not None
            and not is_empty_rank
            and self.cp_size > 1
            and (metadata.is_prefill or (supports_cp_prefix and metadata.is_chunked_prefill))
        )
        if use_cp_context:
            seq_lens = _per_seq_lens_from_metadata(
                metadata,
                include_prefix=supports_cp_prefix,
            )
            if seq_lens is None:
                raise RuntimeError("Python Context-Parallel requires host query and KV sequence lengths")
            else:
                q_seq_lens, kv_seq_lens = seq_lens
                context_key = (tuple(q_seq_lens), tuple(kv_seq_lens), self.cp_size, self.cp_rank, self.device)
                # CP indices depend only on geometry. Reusing the previous
                # immutable plan avoids blocking H2D copies between equal
                # prefill chunks; retain just one plan to bound device memory.
                if context_key != self._cp_context_key:
                    self._cp_context = build_cp_context(
                        q_seq_lens,
                        kv_seq_lens,
                        self.cp_size,
                        self.cp_rank,
                        self.device,
                    )
                    if self.cp_mmrs_enabled:
                        self._cp_context = prepare_cp_mmrs_context(self._cp_context, self.device, self.mmrs_comm_mode)
                    self._cp_context_key = context_key
                cp_context = self._cp_context

        execution_contexts = {}
        if self.execution_metadata_builders:
            if input_batch is None:
                raise RuntimeError("execution metadata builders require upstream InputBatch metadata")
            for builder in self.execution_metadata_builders:
                metadata_type = builder.metadata_type
                if metadata_type in execution_contexts:
                    raise RuntimeError(f"duplicate execution metadata builder for {metadata_type.__name__}")
                execution_contexts[metadata_type] = builder.build(input_batch, metadata)

        # Admission and context construction must finish before prepare(). A
        # sharded MLA backend enters CP collectives during prepare, so rejecting
        # unsupported batches afterwards could leave peer ranks deadlocked.
        if self.attention_backend is not None:
            self.attention_backend.prepare(metadata)

        with forward_context(
            ForwardContext(
                self.attention_backend,
                self.device,
                metadata,
                self.layer_caches,
                layer_synchronizer=layer_synchronizer,
                layer_load_context=layer_load_context,
                weight_stream_synchronizer=weight_stream_synchronizer,
                cp_context=cp_context,
                eplb=eplb,
                execution_contexts=execution_contexts,
                mtp_topk_indices=mtp_topk_indices,
            )
        ):
            # Draft-MTP steps carry the target's (or previous draft step's)
            # hidden state as input_embedding; the MTP body fuses it with the
            # token embedding. Regular steps take the 2-arg path.
            if multimodal_inputs is not None:
                output = self.model(input_ids, positions, **multimodal_inputs.forward_kwargs())
            elif input_embedding is None:
                output = self.model(input_ids, positions)
            else:
                output = self.model(input_ids, positions, input_embedding)
        if isinstance(output, ModelOutput) and input_batch is not None:
            if output.aux_hidden_restore_index is not None:
                # The target rows are already packed, and aux padding is
                # interleaved in the CP gather layout.
                return output
            return self._slice_output(output, input_batch.num_tokens, num_reqs=input_batch.num_reqs)
        return output
