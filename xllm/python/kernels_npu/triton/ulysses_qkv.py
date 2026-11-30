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

"""Pack JoyOV2 GQA groups directly into a single Ulysses send buffer."""

import triton
import triton.language as tl


@triton.jit
def _pack_ulysses_qkv(
    Q,
    K,
    V,
    OUT,
    N: tl.constexpr,
    WORLD: tl.constexpr,
    KV_HEADS: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    VD: tl.constexpr,
    LARGE: tl.constexpr,
    ROWS: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    # One program packs a tile of tokens for one destination, covering all its heads.
    peer = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    if LARGE:
        row = row.to(tl.int64)
        peer = peer.to(tl.int64)
    token = row[:, None, None]
    qh = tl.arange(0, Q_TILE)[None, :, None]
    kh = tl.arange(0, KV_TILE)[None, :, None]
    col = tl.arange(0, D)[None, None, :]
    local = KV_HEADS // WORLD
    q_ok = (token < N) & (qh < local * RATIO)
    kv_ok = (token < N) & (kh < local)
    q = tl.load(Q + token * QS + (peer * local * RATIO + qh) * QH + col * QD, q_ok, other=0)
    k = tl.load(K + token * KS + (peer * local + kh) * KH + col * KD, kv_ok, other=0)
    v = tl.load(V + token * VS + (peer * local + kh) * VH + col * VD, kv_ok, other=0)
    base = OUT + (peer * N + token) * local * (RATIO + 2) * D
    q_dst = ((qh // RATIO) * (RATIO + 2) + qh % RATIO) * D + col
    k_dst = (kh * (RATIO + 2) + RATIO) * D + col
    tl.store(base + q_dst, q, q_ok)
    tl.store(base + k_dst, k, kv_ok)
    tl.store(base + k_dst + D, v, kv_ok)


def pack_ulysses_qkv(q, k, v, sp_size):
    """Map [1, tokens, heads, dim] to [peer, tokens, local_kv_heads, group_width]."""
    _, tokens, kv_heads, dim = k.shape
    ratio = q.size(2) // kv_heads
    local_kv = kv_heads // sp_size
    out = q.new_empty((sp_size, tokens, local_kv, (ratio + 2) * dim))
    if tokens:
        # Storage sizes bound pointer offsets for both dense inputs and strided views.
        large = any(t.untyped_storage().nbytes() // t.element_size() >= 2**31 for t in (q, k, v, out))
        _pack_ulysses_qkv[(triton.cdiv(tokens, 16), sp_size)](
            q,
            k,
            v,
            out,
            tokens,
            sp_size,
            kv_heads,
            ratio,
            dim,
            *q.stride()[1:],
            *k.stride()[1:],
            *v.stride()[1:],
            large,
            16,
            triton.next_power_of_2(local_kv * ratio),
            triton.next_power_of_2(local_kv),
        )
    return out
