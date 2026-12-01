---
title: "Engram Host Offload"
sidebar:
  order: 83
---

## MLU FP8 Engram

The native MLU DeepSeek-V4.1 implementation keeps FP8 Engram tables and scales in host memory by default. Omitting the flag or passing `{}` shares one complete host table and its scales among the model ranks on each node. Select placement through the server arguments:

```bash
# Private host shards distributed across TP/EP ranks
xllm --engram_config='{"placement":"cpu","replication":"none"}'

# Default: same-host model ranks share one complete FP8 table and its scales across DP/TP
xllm --engram_config='{"placement":"cpu","replication":"per_node"}'

# Generate hashes on MLU for eager prefill, retaining CPU table lookup
xllm --engram_config='{"placement":"cpu","prefill_hash":"device"}'

# Disable offload: keep tables on the MLU device
xllm --engram_config='{"placement":"device"}'
```

By default, the host-table path generates eager-prefill hashes on MLU using the existing device token snapshot, downloads the indices to a pinned buffer, gathers the referenced FP8 rows and scales on CPU, and uploads them for device dequantization, communication and projection. The hashes remain on MLU. Set `prefill_hash=cpu` to explicitly use CPU hashing. Decode, speculative verification, mixed batches and graph replay retain CPU hash generation. A stream host callback refreshes rows during graph replay. The full tables use pageable host memory; only staging buffers are pinned.

`prefill_hash` defaults to `device` and applies only to eager prefill supplied with a device token snapshot. Standalone callers that supply only host tokens retain CPU hashing. This option does not change device-resident table hashing. Small prefill batches can explicitly select `prefill_hash=cpu` to avoid device launch and index-download overhead.

`replication=per_node` requires `placement=cpu`. The model world process group discovers ranks on the same host using the kernel boot ID. Each host's first rank creates anonymous `memfd` storage; its peers map the same storage through `/proc/<pid>/fd/<fd>`. All model ranks on that host share one full table across attention DP/TP groups, and different hosts hold separate complete copies. Same-host ranks must share a PID namespace and have permission to access the leader's file descriptors. Independent server instances with separate world groups do not share tables.

Loading is collective over the model world group. Each rank copies only its row range assigned among the ranks on its host, then initialization waits for all ranks to finish. For one host with attention DP2 × TP4, all eight ranks fill one table together. Storage is released with the last mapping and file descriptor; no named shared-memory file or persistent converted cache is created. Engram-layer eager and graph tests cover this DP2 × TP4 layout; the complete native MLU V4.1 model still requires DP1 until its model/runtime DP integration is added.

The native MLU configuration accepts the string options `placement` (`cpu` or `device`), `replication` (`none` or `per_node`), `communication` (`allreduce` or `reduce_scatter_allgather`) and `prefill_hash` (`cpu` or `device`). Defaults are `placement=cpu`, `replication=per_node`, `communication=reduce_scatter_allgather` and `prefill_hash=device`; `placement=device` selects MLU device storage and defaults to `replication=none`. `reduce_scatter_allgather` applies to non-shared tables with active CP; shared tables retain their existing communication path. When an existing configuration explicitly sets `communication` and omits `replication`, it retains row-sharded tables (`replication=none`).

The shared table keeps the original FP8 E4M3 weight bytes and E8M0 scale bytes. It is never expanded to FP16/BF16 in full. For sufficiently large transfers, TP ranks split the hash heads, upload their selected rows and scales, and gather the packed payload within the TP group before dequantization. Small transfers keep the independent lookup path. The Engram row-result AllReduce is skipped in this mode. Graph replay uses the same shared table and existing host callback.

With TP=8 on one host, the sharded host path requires approximately 23.60 GiB per rank, or 188.83 GiB across the node for the two tables. Node sharing keeps one complete physical table per host regardless of the attention DP/TP split. Every process maps the full shared table, so summing per-process RSS overcounts shared pages; use PSS or node-wide physical memory accounting. Loading and execution buffers are additional. Projection weights remain on MLU. The following sections describe the NPU path, whose defaults and supported table formats differ.

## NPU overview

Under the DeepSeek-V4.1 W8A8 (Eco-Tech int8) export, the Engram n-gram table holds about **27.7 GiB of HBM per card**. `engram_config.cpu_offload` moves that table into **host memory** (pageable CPU memory) to free the HBM budget, at the cost of one NPU->CPU id sync per step plus a CPU int8 dequant and an H2D upload of the touched rows. That path is served by the fused CPU lookup op (`xllm_ops.engram_int8_lookup_cpu`); only the int8 table can be offloaded.

The DeepSeek-V4.1-Flash-1017 W8A8 export uses UE8M0 (safetensors `F8_E8M0`) group-32 scales for its INT8 Engram tables; earlier exports use FP32 scales. Both are supported. Loading decodes only the owning TP rank's rows in bounded chunks, retaining FP32 runtime scales. CPU offload and DP sharing therefore keep the same configuration, memory budget, and lookup-op contract. No offline checkpoint rewrite is required; numerically casting the raw bytes to float is not UE8M0 decoding.

## Configuration (`--engram-config`)

The config is a **raw JSON string** carried by the C++ gflag `engram_config` and parsed in Python (`xllm/python/models/engram_config.py`). The flag is spelled `--engram-config`:

```bash
xllm --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'
```

The NPU path is **off by default**: with no `--engram-config`, `EngramConfig()` is `{"cpu_offload":false,"dp_shared_memory":false}` (equivalent to `{}`) and the HBM path is used; enabling offload requires **passing the flag explicitly** (e.g. `--engram-config '{"cpu_offload":true}'`). A deployment launcher that wants it on by default supplies the flag itself; xLLM does not know about that layer.

## Switch semantics

| Key | Default | Meaning |
|---|---|---|
| `cpu_offload` | `false` | Keep the int8 Engram table in host memory (the offload switch). |
| `dp_shared_memory` | `false` | Node-local DP replicas share **one** host table (saves host memory). **Lookup still runs per rank.** |

What `dp_shared_memory` shares is the **read-only TP-shard table data** (the int8 codes and fp32 scales in host memory), not lookup results: each rank still builds its n-gram hash ids from **its own input and history**, runs its own lookup + dequantize + H2D, and does not share the returned rows (the staging output) either. Lookup results are not shared because the hash ids already differ per rank: sharing them would first have to gather the ids in one place and broadcast them back, adding a round of communication and synchronization, so the design has each rank read its local copy of the shared table directly.

Parsing is **strict**: field values must be real booleans -- `"true"` / `0` / `1` are rejected -- and unknown keys, duplicate JSON keys and invalid JSON all raise.

### Legal configurations (pick one)

```jsonc
{}                                              // everything off: HBM path (unlike the old default, which was on)
{"cpu_offload": true}                           // offload to host memory
{"cpu_offload": true, "dp_shared_memory": true} // host offload + node-local DP-shared host table
```

### Illegal combination

```jsonc
{"dp_shared_memory": true}                       // error: shared requires cpu_offload
{"cpu_offload": false, "dp_shared_memory": true} // ditto
```

`dp_shared_memory=true` with `cpu_offload=false` raises `ValueError` at parse time.

## Constraints

- **TP**: only `TP ∈ {1, 2, 4, 8}`, and the **hash-column count must be divisible by TP**. The column count is `(max_ngram_size - 1) * n_heads` (V4.1 defaults `n_heads=8`, `max_ngram_size=4` => **24 columns**, divisible by 1/2/4/8). A non-dividing shard is rejected.
- **PP / DCP**: Engram currently requires `PP=1` and `DCP=1`.
- **Weight format**: safetensors / dummy only (`load_format ∈ {auto, safetensors, dummy}`). **int8-only boundary**: only the W8A8 (int8) table has a CPU decode path; an fp8/bf16 table requesting `cpu_offload` falls back to HBM, and requesting `dp_shared_memory` is a hard error.
- **DP sharing depends on**: a node-local gloo process group (HCCL has no object collectives) and `/dev/shm` capacity (prechecked against the aggregate footprint at startup).
- **PD disaggregation**: TODO -- once V4.1 Engram is wired into a P/D-disaggregated topology it will require `dp_shared_memory=true`; not enforced at runtime yet.

### Node identity and shared-memory prerequisites

Ranks within one DP shared-memory domain should report a consistent node identity. `hostname` is used only to group the prechecks (e.g. the DP-shared `/dev/shm` capacity estimate) and is **not by itself proof of sharing**: distinct physical nodes must be distinguishable, and the same physical machine with separate `/dev/shm` namespaces (e.g. containers with their own tmpfs mounts) cannot share. The real proof is a successful attach **and** the token read back from the segment tail matching the one the leader wrote (`_verify_segment_token`); the `/dev/shm` capacity check is likewise only a precheck. Note that per-rank `hostname` uniqueness is **not** required -- several ranks on one node sharing the same name is normal.

## Related implementation

- Parsing / validation: `xllm/python/models/engram_config.py`, `xllm/python/models/deepseek_v41.py` (`_validate_engram_config`)
- Offload path: `xllm/python/models/deepseek_v41_engram.py`
- DP-shared host table: `xllm/python/models/engram_shared_memory.py`
