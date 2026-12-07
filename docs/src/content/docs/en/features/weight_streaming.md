---
title: Decoder weight streaming
---

## Scope

Experimental, opt-in weight streaming for disaggregated-PD deployments.
PREFILL and DECODE instances can opt in independently; fused deployments
(`enable_disagg_pd=false`) cannot.
The model adapter declares whether it implements the init and forward contract:

```python
@classmethod
def supports_rolling_weight(cls, config: dict) -> bool:
    ...
```

A positive declaration is necessary but not sufficient. The framework combines
it with the disaggregated-PD, eager execution, CP/KV topology, and runtime
budget checks into one final `weight_streaming_active` decision. The Python
model consumes that decision. The PD role is not part of this check; it does
not change which batches an instance can serve.

```bash
--model_impl=python \
--enable_graph=false \
--enable_weight_streaming=true \
--weight_streaming_resident_prefix_layers=2 \
--weight_streaming_buffer_layers=8
```

The load flags apply to the target model, independent of the speculative
algorithm. The draft follows its normal resident loading path and does not
inherit the target's streaming configuration. Each target forward opens its
own weight context; draft proposals do not trigger target copies. There is no
draft streaming flag in this version.

ACL Graph/static-kernel execution and the legacy ATB `enable_rolling_load`
path are not admitted for streaming models. An algorithm/model combination
that requires graph execution cannot use target weight streaming.
CP/KV split is allowed when the effective KV split divides CP and KV-split
execution uses replicated Index writes. VLM and dtype support are model-adapter
decisions rather than framework-wide type switches. An unsupported target
streaming configuration fails initialization rather than silently disabling it.

## Standard GLM5.3 loading

The GLM adapter constructs each layer on its compute device so that MoE retains
its NPU/EP execution configuration, then stages nonresident layer weights on
CPU immediately. Loading uses the existing checkpoint probe, TP slices and
local EP expert ranges. Quantized modules are resolved and NZ conversion is
completed once, before a layer is appended to Native storage.

Packing includes nonempty Parameters and explicitly declared immutable buffers:
MLA `W_UK`/`W_UV`, indexer Hadamard weights, dynamic-linear scales/offsets, router
correction bias, and routed-expert scales (including encoded MegaMoE scales
when used). Runtime scratch, communication context and shared rotary storage
are not rolled. Empty FP/expert placeholders are not packed.

After packing a nonresident layer, the adapter replaces its tensors with meta
placeholders, releases the checkpoint loaders' cached references and refreshes
prolog aliases. After Native buffer allocation it binds the final views once
and refreshes those aliases again. Neither binding nor forward repeats format
conversion. This release order prevents an old scale/weight alias or loader
cache from retaining the original HBM allocation.

GLM waits for weight readiness before its input norm; Host KV-cache readiness
is still awaited at the attention entry. The model loop publishes layer
completion through the existing forward context, including PD notifications.
It does not decide or submit H2D operations. MoE's existing compute streams join
the main stream before the layer-completion event.

## Storage and execution

`R` may be zero: the first streamed group then supplies layer 0, and computation
must wait for that group's ready event. There is no resident-decoder startup
window, although embedding work can still run before the layer-0 wait.

The first `R` decoder layers remain on the device. Embedding, final norm, rotary,
and output head retain their existing storage. Remaining decoder weights are
loaded and finalized once by the model adapter, including row-parallel layouts
and NZ packing. Native code stores physical bytes, layout descriptors, and
storage aliases in contiguous pinned Host buffers, one per fixed group. The
model-side `LayerWeightStorage` contract describes immutable layer weights,
without imposing a decoder-only architecture; concrete model admission remains the limited scope
listed above.

Streamed layers are partitioned into fixed consecutive groups of `G` layers,
with a shorter final group when necessary. Each device buffer holds the largest
aligned physical byte range among these fixed groups, rather than `G` copies of
the largest individual layer. A group is copied with one asynchronous H2D
operation; old contents are overwritten only after their last consumer.
Immutable weights never need D2H writeback. Runtime H2D and event submission are
Native operations, not Python graph nodes.

Every forward starts with slot 0 and assigns group `i` to slot `i % 2`. With the
same model and fixed `G`, a streamed layer's slot and byte offset remain stable
across forwards. This is not graph support: capture/replay must separately
handle weight-loading and event submission, captured pointers, and storage
lifetimes. A batch-size capture key alone is not a proof of those properties.

During registration, Native packs each completed fixed group directly into
its final pinned Host buffer and releases that group's temporary staging. The
short final group is packed when the last layer is registered. The Native owner
then calls `seal_and_allocate_buffers()` to validate complete registration,
allocate both HBM buffers, and close weight registration. After storage
initialization, the model adapter binds every streamed parameter to its fixed
buffer view once. The decoder forward contains no rolling-weight
context, group decisions, transfer calls, or per-layer parameter rebinding.
Existing generic hooks consume upstream layer readiness and publish layer
progress. The weight-streaming-specific `WeightStreamSynchronizer` exposes
only weight readiness waits and layer progress publication to the model. It
records only the completion boundaries requested by the H2D loader, which owns
transfer scheduling and buffer reuse. Host KV restore and PD push remain
independent consumers with their existing contracts.

A dedicated single-worker `ThreadPool` submits H2D for the current forward.
Once the Worker/executor begins a forward, the loader submits the first two
available groups, starting at the first nonresident layer (`R`). Each later
copy waits for the previous consumer of its slot. For the initial groups, that
consumer may belong to the previous forward. No tail work preloads the next
forward, and the runtime does not depend on how the batch was scheduled.

With `R > 0`, the resident prefix can compute while the first weights for the
streamed suffix are loading. With `R = 0`, layer 0 waits for group 0, not both
startup groups. Before consuming a group, the model waits on the Host only for
its ready event to be published, then adds a compute-stream wait for the H2D
itself. Progress callbacks record consumption and notify the loader; they do
not submit copies.

The Worker/executor owner finishes or cancels each transfer context after model
execution. Cancellation wakes a loader waiting for an unpublished boundary.
Retirement waits for copy submission to stop before fencing the copy and
compute tails. A successful forward leaves each slot guarded by its last
consumer; an interrupted forward guards both slots with the combined tail.
Completed contexts are reclaimed non-blockingly at the next preparation. The
execution owner must quiesce Host model submission before shutdown. Shutdown
cancels waiting plans, joins the loader, and drains device accesses before
freeing storage.

## Fixed capacity and grouping

`R`, `G`, and the two device buffer capacities are fixed at initialization,
before KV capacity estimation. `weight_streaming_buffer_layers` directly sets
`G`, capped by the number of streamed layers. There is no token-based group
selection, workload bucket, timing-feedback policy, or per-batch group-size
field. TP ranks use the same model configuration; Engine and worker transport
do not participate in weight-group planning.

Pinned memory is per rank; there is no cross-process Host sharing. Only the
current fixed group is temporarily staged during initialization; the entire
streamed model is not duplicated into a second Host arena. Group staging,
allocator overhead, and checkpoint storage can still make initialization Host
usage exceed steady-state usage. The device buffers remain allocated at their
fixed capacities.

## Validation

Startup logs report resident decoder bytes, pinned bytes and double-buffer
bytes. VLOG(1) identifies the fixed group size and entry slot.
The Runtime accepts no batch ID; dependencies are carried by the per-forward context and
its events, not by a numeric identity. The profiler
range `xllm::weight_streaming_load` surrounds Native copy submission; NPU traces
must verify actual H2D/compute overlap and event ordering.

Focused coverage includes fixed-group physical range sizing, one-time parameter
binding and aliases, and generic layer progress alongside PD notifications.
The NPU runtime test exercises NZ/FP32 transfers, multiple buffer wraps, stable
per-layer views, no next-forward copies before `begin()`, cancellation while
waiting for progress, and active shutdown. Real-model numeric/state equivalence and TP=1/2
performance require an NPU environment; CPU/mock tests are not overlap evidence.
No decode speedup or 1M-context capacity is promised without deployment-specific
measurement.

## Fixed-size groups

`weight_streaming_buffer_layers` specifies the number of decoder layers in
each transfer group. The final group contains only the remaining layers if
fewer are left. Dynamic grouping is not supported.

Weight streaming remains eager-only. Stable per-layer buffer addresses do not
by themselves make the implementation compatible with graph capture.

## Resource ownership decision (2026-11-26)

Transfer placement and transfer ownership are distinct. Moving H2D into Native
is not sufficient if a model completion callback still chooses and submits the
next load. The model now only fulfills an upstream readiness/progress contract;
load scheduling and storage retirement belong to the execution resource owner.

Fixed grouping permits one-time buffer-view binding during initialization.
The model keeps its checkpoint naming, parallel slicing, and device-format
semantics, but does not interpret rolling-weight groups or slots during forward.
A Worker-side Native loader task consumes the requested progress events and
autonomously submits H2D. Task dispatch reuses the existing single-worker
`ThreadPool` implementation with its own dedicated pool instance, not the PD
sender's queue. The Runtime has no separate work queue or idle-thread loop.
Per-forward progress conditions and copy-stream event waits remain independent
of PD network-send synchronization. Execution owners, rather than model callbacks,
finish or cancel the transfer plan. Without schedule overlap, preparation,
execution, and retirement exceptions travel through the existing step future
unless device accesses cannot be safely retired. With schedule overlap, the
real output is delivered through a separate result slot. If a step fails before
publishing that output, the worker logs the error and exits rather than leaving
the consumer waiting on the slot. No Engine planning, timing telemetry, or
SHM/RPC protocol extension is introduced.

When NPU weight streaming is active, a regular eager step's existing compute
stream synchronization is bounded by `forward_execution_timeout_ms`. This
changes neither the layer-level event waits nor the no-sync scheduling path.
If synchronization fails or times out, the worker stops scheduling further
copies for that forward and exits: the failed wait does not establish that
already submitted DMA or compute has retired, so the buffers cannot be reused.
This bounds that synchronization call, not the entire forward or code paths
that block before it.
