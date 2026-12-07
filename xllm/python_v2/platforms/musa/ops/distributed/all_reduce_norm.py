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

"""Node-local MUSA TP reduction with additive-gamma norm and optional FP8 output.

IPC handles are exchanged during initialization and after graph capture.
Eager projections write shared buffers directly; graphs read registered inputs.
Successful communicators are cached for the worker process lifetime.
"""

from __future__ import annotations

import ctypes
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.distributed as dist

from scripts.logger import logger

from .communication import tp_group

# Must match kMaxRanks in xllm/core/kernels/musa/all_reduce_norm.cu.
_MAX_TP_RANKS = 8
_communicators: dict[tuple[str, dist.ProcessGroup], MusaAllReduceNorm] = {}


def _pad_rank_pointers(pointers: list[int]) -> list[int]:
    return pointers + [0] * (_MAX_TP_RANKS - len(pointers))


class _IpcHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_byte * 64)]


class _MusaIpc:
    def __init__(self) -> None:
        self._runtime = ctypes.CDLL("libmusart.so")
        for name, arguments in (
            ("musaMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]),
            ("musaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]),
            ("musaFree", [ctypes.c_void_p]),
            ("musaIpcGetMemHandle", [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]),
            ("musaIpcOpenMemHandle", [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]),
            ("musaIpcCloseMemHandle", [ctypes.c_void_p]),
        ):
            function = getattr(self._runtime, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int
        self._driver = ctypes.CDLL("libmusa.so")
        self._driver.muPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
        self._driver.muPointerGetAttribute.restype = ctypes.c_int

    @staticmethod
    def _check(result: int) -> None:
        if result != 0:
            raise RuntimeError(f"MUSA IPC operation failed: {result}")

    def allocate(self, size: int) -> int:
        pointer = ctypes.c_void_p()
        self._check(self._runtime.musaMalloc(ctypes.byref(pointer), size))
        try:
            self._check(self._runtime.musaMemset(pointer, 0, size))
        except Exception:
            result = self._runtime.musaFree(pointer)
            if result != 0:
                logger.error("MUSA allocation rollback failed: %d", result)
            raise
        return int(pointer.value)

    def handle(self, pointer: int) -> bytes:
        handle = _IpcHandle()
        self._check(self._runtime.musaIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(pointer)))
        return bytes(handle)

    def allocation(self, pointer: int) -> tuple[bytes, int]:
        base = ctypes.c_void_p()
        # IPC exports the allocation base, not a graph-pool tensor's view.
        self._check(self._driver.muPointerGetAttribute(ctypes.byref(base), 11, pointer))
        return self.handle(int(base.value)), pointer - int(base.value)

    def open(self, handle: bytes) -> int:
        pointer = ctypes.c_void_p()
        self._check(self._runtime.musaIpcOpenMemHandle(ctypes.byref(pointer), _IpcHandle.from_buffer_copy(handle), 1))
        return int(pointer.value)

    def close(self, pointer: int) -> None:
        self._check(self._runtime.musaIpcCloseMemHandle(ctypes.c_void_p(pointer)))

    def free(self, pointer: int) -> None:
        self._check(self._runtime.musaFree(ctypes.c_void_p(pointer)))


class _MusaIpcCommunicator:
    def __init__(self, device: torch.device, group: dist.ProcessGroup, host_group: dist.ProcessGroup) -> None:
        self.device = device
        self.rank = group.rank()
        self.world_size = group.size()
        self._group = host_group
        self._ipc = _MusaIpc()
        self._owned: list[int] = []
        self._opened: dict[bytes, int] = {}

    def _exchange(self, value: Any) -> list[Any]:
        values = [None] * self.world_size
        # Object collectives allocate host tensors; keep inference-mode tensors
        # out of Gloo's in-place writes.
        with torch.inference_mode(False):
            dist.all_gather_object(values, value, group=self._group)
        return values

    def _peer_pointer(self, handle: bytes) -> int:
        pointer = self._opened.get(handle)
        if pointer is None:
            with torch.musa.device(self.device):
                pointer = self._ipc.open(handle)
            self._opened[handle] = pointer
        return pointer

    def _shared_buffer(self, size: int) -> torch.Tensor:
        pointer = self._ipc.allocate(size)
        self._owned.append(pointer)
        handles = self._exchange(self._ipc.handle(pointer))
        pointers = [pointer if rank == self.rank else self._peer_pointer(handle) for rank, handle in enumerate(handles)]
        return torch.tensor(_pad_rank_pointers(pointers), dtype=torch.int64)

    def _rollback_buffers(self) -> None:
        with torch.musa.device(self.device):
            for release, pointers in ((self._ipc.close, self._opened.values()), (self._ipc.free, self._owned)):
                for pointer in pointers:
                    try:
                        release(pointer)
                    except Exception:
                        logger.exception("MUSA IPC initialization rollback failed for pointer %d", pointer)
        self._opened.clear()
        self._owned.clear()


class MusaAllReduceNorm(_MusaIpcCommunicator):
    def __init__(
        self, device: torch.device, group: dist.ProcessGroup, host_group: dist.ProcessGroup, hidden: int, max_rows: int
    ) -> None:
        if max_rows <= 0:
            raise ValueError("MUSA TP normalization row capacity must be positive")
        super().__init__(device, group, host_group)
        self.hidden = hidden
        self.max_rows = max_rows
        try:
            # IPC allocations must bind the model device on embedded worker threads.
            with torch.musa.device(self.device):
                self._signals = self._shared_buffer(torch.ops.xllm_ops.tp_norm_signal_size())
                self._staging = self._shared_buffer(max_rows * hidden * 2)
                # TP4 reduces disjoint rows into FP32 before gathering for RMSNorm.
                shard_rows = (max_rows + self.world_size - 1) // self.world_size
                self._partials = (
                    self._shared_buffer(shard_rows * hidden * 4)
                    if self.world_size == 4
                    else torch.zeros(_MAX_TP_RANKS, dtype=torch.int64)
                )
                self._input_buffer = torch.ops.xllm_ops.tp_norm_staging_view(
                    self._staging, self.rank, max_rows, hidden, self.device
                )
        except Exception:
            self._rollback_buffers()
            raise
        logger.info(
            "MUSA fused TP all-reduce/RMSNorm ready: rank=%d tp=%d hidden=%d max_rows=%d",
            self.rank,
            self.world_size,
            hidden,
            max_rows,
        )

    def projection_output(self, rows: int) -> torch.Tensor | None:
        """Borrow the shared input until this stream's next fused reduction.

        Captured GEMMs keep their graph-pool outputs and registered addresses.
        The reduction's peer-read barriers protect reuse on the same stream.
        """
        registration = _graph_input_registration.get()
        if not 0 < rows <= self.max_rows or (registration is not None and registration._capturing):
            return None
        return self._input_buffer[:rows]

    def can_fuse(self, x: torch.Tensor) -> bool:
        return (
            x.device == self.device
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == self.hidden
            and 0 < x.shape[0] <= self.max_rows
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
        )

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output, residual_out, _ = self._forward(x, residual, weight, eps, quantized=False)
        return output, residual_out

    def forward_quantized(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Preserve BF16 norm rounding, then emit FP8 groups without a BF16 buffer."""
        if self.hidden % 128:
            raise ValueError("MUSA fused FP8 normalization requires hidden divisible by 128")
        output, residual_out, scales = self._forward(x, residual, weight, eps, quantized=True)
        assert scales is not None
        return output, scales, residual_out

    def _forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        quantized: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not self.can_fuse(x) or residual.shape != x.shape or not residual.is_contiguous():
            raise ValueError("MUSA fused TP normalization received unsupported inputs")
        if residual.dtype != x.dtype or residual.device != x.device or weight.shape != (self.hidden,):
            raise ValueError("MUSA fused TP normalization requires matching residual and weight")
        if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
            raise ValueError("MUSA fused TP normalization requires a contiguous BF16 weight on the same device")
        registration = _graph_input_registration.get()
        rank_data = self._staging if registration is None else registration.record(self, x)
        return torch.ops.xllm_ops.tp_all_reduce_gemma_rms_norm(
            rank_data,
            self._partials,
            self._signals,
            x,
            residual,
            weight,
            int(self._staging[self.rank]) if rank_data.device.type == "cpu" else 0,
            self.rank,
            self.world_size,
            eps,
            quantized,
        )


class _GraphInputRegistration:
    """Bind per-call pointer tables after capture, before its first replay.

    Input references survive only through registration. The graph owns the
    pool allocations; retaining intermediate tensors afterwards would prevent
    serial target/draft graphs from sharing those allocations.
    """

    def __init__(self) -> None:
        self._shapes: dict[MusaAllReduceNorm, list[tuple[int, ...]]] = {}
        self._rank_data: dict[MusaAllReduceNorm, torch.Tensor] = {}
        self._inputs: dict[MusaAllReduceNorm, list[torch.Tensor]] = {}
        self._capturing = False

    def record(self, communicator: MusaAllReduceNorm, x: torch.Tensor) -> torch.Tensor:
        if not self._capturing:
            self._shapes.setdefault(communicator, []).append(tuple(x.shape))
            return communicator._staging
        inputs = self._inputs.setdefault(communicator, [])
        shapes = self._shapes.get(communicator, ())
        if len(inputs) >= len(shapes) or shapes[len(inputs)] != tuple(x.shape):
            raise RuntimeError("MUSA graph TP normalization differs from its warmup")
        pointers = self._rank_data[communicator][len(inputs)]
        inputs.append(x)
        return pointers

    @contextmanager
    def capture(self) -> Iterator[None]:
        if _graph_input_registration.get() is not None or self._rank_data:
            raise RuntimeError("MUSA TP normalization registration requires a fresh capture context")
        # Keep pointer tables outside the shared graph pool. Allocating them
        # inside a GEMM/MCCL graph produces invalid addresses on MUSA replay.
        self._rank_data = {
            communicator: torch.empty((len(shapes), _MAX_TP_RANKS), dtype=torch.int64, device=communicator.device)
            for communicator, shapes in self._shapes.items()
        }
        self._capturing = True
        token = _graph_input_registration.set(self)
        try:
            yield
        finally:
            _graph_input_registration.reset(token)
            self._capturing = False

    def bind(self) -> tuple[torch.Tensor, ...]:
        for communicator, shapes in self._shapes.items():
            inputs = self._inputs.get(communicator, [])
            if len(inputs) != len(shapes):
                raise RuntimeError("MUSA graph TP normalization call count differs from its warmup")
            with torch.musa.device(communicator.device):
                local = [(tuple(x.shape), x.data_ptr(), *communicator._ipc.allocation(x.data_ptr())) for x in inputs]
                peers = communicator._exchange(local)
                if any(len(entries) != len(local) for entries in peers):
                    raise RuntimeError("MUSA graph TP normalization call counts differ across ranks")
                rank_data = []
                for index, x in enumerate(inputs):
                    records = [entries[index] for entries in peers]
                    if any(shape != tuple(x.shape) for shape, *_ in records):
                        raise RuntimeError("MUSA graph TP normalization call order differs across ranks")
                    pointers = [
                        pointer if rank == communicator.rank else communicator._peer_pointer(handle) + offset
                        for rank, (_, pointer, handle, offset) in enumerate(records)
                    ]
                    rank_data.append(_pad_rank_pointers(pointers))
                self._rank_data[communicator].copy_(torch.tensor(rank_data, dtype=torch.int64))
                torch.musa.current_stream(communicator.device).synchronize()
        self._inputs.clear()
        return tuple(self._rank_data.values())


_graph_input_registration: ContextVar[_GraphInputRegistration | None] = ContextVar(
    "musa_graph_input_registration", default=None
)


@contextmanager
def prepare_tp_norm_inputs() -> Iterator[_GraphInputRegistration]:
    """Count one real eager warmup so graph pointer tables have exact sizes."""
    if _graph_input_registration.get() is not None:
        raise RuntimeError("MUSA TP normalization graph registration cannot be nested")
    registration = _GraphInputRegistration()
    token = _graph_input_registration.set(registration)
    try:
        yield registration
    finally:
        _graph_input_registration.reset(token)


def get_tp_all_reduce_norm(device: torch.device, hidden: int, tp_size: int, max_rows: int) -> MusaAllReduceNorm | None:
    if device.type != "musa" or tp_size not in (2, 4) or not 0 < hidden <= 8192 or hidden % 8:
        return None
    if max_rows <= 0:
        raise ValueError("MUSA TP normalization row capacity must be positive")
    if device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    group = tp_group(device)
    if group.size() != tp_size:
        raise ValueError("MUSA TP normalization group does not match the model")
    key = (str(device), group)
    if key not in _communicators:
        host_group = dist.new_group(
            ranks=dist.get_process_group_ranks(group), backend="gloo", use_local_synchronization=True
        )
        try:
            hosts = [None] * tp_size
            with torch.inference_mode(False):
                dist.all_gather_object(hosts, socket.gethostname(), group=host_group)
            communicator = (
                MusaAllReduceNorm(device, group, host_group, hidden, max_rows) if len(set(hosts)) == 1 else None
            )
        except Exception:
            try:
                dist.destroy_process_group(host_group)
            except Exception:
                logger.exception("MUSA TP normalization host group rollback failed")
            raise
        if communicator is None:
            dist.destroy_process_group(host_group)
            return None
        _communicators[key] = communicator
    communicator = _communicators[key]
    if communicator.hidden != hidden or communicator.max_rows < max_rows:
        return None
    return communicator
