# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/jd-opensource/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JoyOV2 attention metadata and SP padding invariants."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xllm.python.distributed as distributed

# These CPU-only checks run before multiprocessing SP tests. Avoid leaving an
# initialized OpenMP team behind, because forking a process with a live team can
# deadlock the child inside its first matmul.
torch.set_num_threads(1)

# tests/python/conftest.py replaces this package with a lightweight stub; point
# it at the source package so the transformer and later distributed tests share
# the real collectives module and its process-group registry.
distributed.__path__ = [str(Path(__file__).parents[2] / "xllm/python/distributed")]
from .conftest import load_source_module

collectives = load_source_module(
    Path(distributed.__path__[0]) / "collectives.py", "xllm.python.distributed.collectives"
)
sys.modules["xllm.python.distributed.collectives"] = collectives
distributed.collectives = collectives

from xllm.python.models.dit.transformers.joyo_v2 import (
    AttentionMeta,
    JoyOV2Transformer3DModel,
    PackedRopeMeta,
    RopeInput,
    RopeMeta,
    build_packed_attention_meta,
    expert_chosen_routing,
    sdpa_varlen,
)


def _rope_meta(lengths: tuple[int, ...]) -> RopeMeta:
    total = sum(lengths)
    return RopeMeta(
        seqlens=torch.tensor(lengths, dtype=torch.int32),
        position_id=torch.zeros((3, total), dtype=torch.int32),
    )


def test_attention_meta_keeps_real_lengths_with_sp_padding() -> None:
    meta = AttentionMeta.from_rope_meta(_rope_meta((3, 4)), sp_size=4)

    assert meta.lengths == (3, 4)
    assert meta.valid_length == 7
    assert meta.sp_size == 4
    assert meta.sample_ids.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert meta.cu_seqlens.tolist() == [0, 3, 7, 8]


def test_attention_meta_builds_sample_ids_without_sp() -> None:
    meta = AttentionMeta.from_rope_meta(_rope_meta((3, 4)))

    assert meta.sp_size == 1
    assert meta.sample_ids.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert meta.cu_seqlens.tolist() == [0, 3, 7]


def test_expert_chosen_routing_keeps_samples_separate() -> None:
    gate_prob = torch.tensor(
        [
            [0.1, 0.9, 0.2, 0.8, 0.3],
            [0.4, 0.2, 0.7, 0.1, 0.6],
        ],
        dtype=torch.float32,
    ).transpose(0, 1)
    sample_ids = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)

    expert_token_ids, _ = expert_chosen_routing(gate_prob, (2, 3), sample_ids, top_p=1.0)

    for expert_tokens in expert_token_ids:
        assert sorted(expert_tokens[:2].tolist()) == [0, 1]
        assert sorted(expert_tokens[2:].tolist()) == [2, 3, 4]


def test_packed_attention_meta_keeps_stream_lengths() -> None:
    text = _rope_meta((3, 4))
    pixel = _rope_meta((5, 5))
    audio = _rope_meta((2, 2))
    mix = _rope_meta((10, 11))
    packed = build_packed_attention_meta(
        PackedRopeMeta(text=text, pixel=pixel, audio=audio, mix=mix),
        sp_size=4,
        compute_freqs=lambda positions: positions.float().T,
    )

    assert packed.text.valid_length == 7
    assert packed.pixel.valid_length == 10
    assert packed.audio is not None
    assert packed.audio.valid_length == 4
    assert packed.mix.valid_length == 21
    for stream in (packed.text, packed.pixel, packed.audio, packed.mix):
        torch.testing.assert_close(stream.freqs, stream.position_id.T.float())


def test_sdpa_varlen_preserves_sample_isolation() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 1, 6, 4)
    k = torch.randn(1, 1, 6, 4)
    v = torch.randn(1, 1, 6, 4)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)

    actual = sdpa_varlen(q, k, v, cu_seqlens)
    expected = torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3]),
            torch.nn.functional.scaled_dot_product_attention(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:]),
        ],
        dim=2,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sdpa_varlen_uses_native_gqa_heads() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 4, 6, 3)
    k = torch.randn(1, 2, 6, 3)
    v = torch.randn(1, 2, 6, 3)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)

    actual = sdpa_varlen(q, k, v, cu_seqlens, enable_gqa=True)
    expected = torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3], enable_gqa=True),
            torch.nn.functional.scaled_dot_product_attention(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:], enable_gqa=True),
        ],
        dim=2,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sdpa_varlen_uses_local_query_window() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 1, 2, 4)
    k = torch.randn(1, 1, 6, 4)
    v = torch.randn(1, 1, 6, 4)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)

    actual = sdpa_varlen(q, k, v, cu_seqlens, query_offset=4)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[:, :, :],
        k[:, :, 3:],
        v[:, :, 3:],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _RopeRecordingBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rope: RopeInput | None = None

    def forward(
        self,
        x: torch.Tensor,
        timestep_emb: torch.Tensor | None,
        rope: RopeInput,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del timestep_emb, attn_meta, token_sample_ids
        self.rope = rope
        return x


def test_run_blocks_forwards_rope_to_every_block() -> None:
    blocks = [_RopeRecordingBlock(), _RopeRecordingBlock()]
    rope = (torch.zeros(1, 4, 4), torch.zeros(1, 4, 4))

    output = JoyOV2Transformer3DModel._run_blocks(
        None,
        blocks,
        torch.zeros(1, 4, 8),
        None,
        rope,
        SimpleNamespace(),
        token_sample_ids=None,
    )

    assert output.shape == (1, 4, 8)
    assert blocks[0].rope is rope
    assert blocks[1].rope is rope


def test_attention_ignores_sp_padding_on_partial_and_padding_only_shards():
    torch.manual_seed(23)
    q = torch.randn(1, 2, 8, 4)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    bounds = (0, 3, 5)
    for start in (0, 4, 6):
        local = q[:, :, start : start + 2]
        out = sdpa_varlen(local, k, v, bounds, query_offset=start)
        expected = torch.zeros_like(local)
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            lo, hi = max(a, start), min(b, start + 2)
            if lo < hi:
                expected[:, :, lo - start : hi - start] = torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, lo:hi], k[:, :, a:b], v[:, :, a:b]
                )
        torch.testing.assert_close(out, expected)


def test_fusion_attention_uses_only_host_bounds_and_real_tokens(monkeypatch):
    from xllm.python.models.dit.transformers import joyo_v2 as joyo

    lengths = (125230, 124678)
    padded = sum(lengths) + 4
    q = torch.empty((1, padded, 6, 128), device="meta")
    k = v = torch.empty((1, padded, 2, 128), device="meta")
    # Device metadata has no backing storage: reading it on the host fails.
    meta = SimpleNamespace(
        lengths=lengths, cu_host=(0, lengths[0], sum(lengths)), cu_seqlens=torch.empty(4, device="meta")
    )
    calls = []

    def record(q, k, v):
        calls.append((q.size(1), k.size(1), v.size(1)))
        return q

    monkeypatch.setattr(joyo.kernels, "fusion_attention_bsnd", record, raising=False)
    out = joyo.JoyOV2Attention._run_fusion_attention(q, k, v, meta, 0, "ulysses")
    assert out.shape == q.shape
    assert calls == [(length, length, length) for length in lengths]
    calls.clear()
    tail = q[:, -4:]
    out = joyo.JoyOV2Attention._run_fusion_attention(tail, k, v, meta, sum(lengths), "kv_allgather")
    assert out.shape == tail.shape and not calls


@pytest.mark.parametrize("supported", [False, True])
def test_fused_operators_follow_the_device_support(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    """ada_rms_norm and split_qkv_norm_rope ship for A5 only; other devices run the eager paths."""
    from xllm.python.models.dit.transformers import joyo_v2 as joyo

    monkeypatch.setitem(
        sys.modules,
        "xllm_runtime",
        SimpleNamespace(
            is_ascend_a3=lambda: not supported,
            supports_expert_bmm_nz=lambda: not supported,
        ),
    )
    # Emulate the validated four-rank CFG2/SP2/EP2 layout without allocating on NPU.
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(joyo.collectives, "named_group", lambda name, device: group if name == "dit_ep" else None)
    monkeypatch.setattr(
        joyo.collectives, "named_group_size", lambda name, device: 2 if name in ("dit_sp", "dit_cfg") else 1
    )
    monkeypatch.setattr(joyo.collectives, "named_group_ranks", lambda name, device: (0, 1))

    queried: list[str] = []

    def probe(name: str):
        return lambda device: queried.append(name) or supported

    def ada_rms_norm(*args):
        raise AssertionError("the transformer must not call the kernel at construction")

    kernels = SimpleNamespace(
        supports_qkv_projection_rmsnorm_rope_gate=lambda device: False,
        split_qkv_norm_rope=lambda *args: None,
        supports_split_qkv_norm_rope=probe("split_qkv_norm_rope"),
        ada_rms_norm=ada_rms_norm,
        supports_ada_rms_norm=probe("ada_rms_norm"),
    )
    monkeypatch.setattr(joyo, "kernels", kernels)
    config = {
        "hidden_size": 256,
        "num_attention_heads": 2,
        "num_kv_heads": 2,
        "head_dim": 128,
        "num_layers": 2,
        "num_encoder_layers": 1,
        "num_experts": 4,
        "moe_hidden_size": 16,
        "share_expert_dim": 8,
        "ffn_hidden_size": 16,
    }
    model = joyo.JoyOV2Transformer3DModel(
        config, device=torch.device("npu"), sp_group="dit_sp", sp_mode="kv_allgather" if supported else "ulysses"
    )

    moe = model.transformer_blocks[-1].ff
    assert moe._overlap_dispatch is supported
    assert moe._expert_weight_nz is not supported
    assert model.transformer_blocks[-1].attn._a3_attention is not supported
    assert sorted(queried) == ["ada_rms_norm", "split_qkv_norm_rope"]
    for block in (*model.noise_refiner, *model.transformer_blocks):
        fused_split = joyo.JoyOV2Attention._split_qkv_rope_fused
        eager_split = joyo.JoyOV2Attention._split_qkv_rope_fallback
        assert (block.attn._split_qkv_rope.__func__ is fused_split) is supported
        assert (block.attn._split_qkv_rope.__func__ is eager_split) is not supported
        assert (block._ada_rms_norm is ada_rms_norm) is supported


@pytest.mark.parametrize(
    "mode,offset,qrows,expected",
    [
        ("ulysses", 0, 8, ([0, 3, 7], None)),
        ("kv_allgather", 4, 4, ([0, 0, 3], (0, 3, 7))),
        ("kv_allgather", 7, 1, None),
    ],
)
def test_laser_receives_unpadded_sample_boundaries(monkeypatch, mode, offset, qrows, expected):
    from xllm.python.models.dit.transformers import joyo_v2 as joyo

    q = torch.randn(1, qrows, 4, 128)
    k = torch.randn(1, 8, 2, 128)
    meta = SimpleNamespace(lengths=(3, 4), cu_host=(0, 3, 7))
    calls = []

    def run(query, key, value, query_ends, kv_ends):
        calls.append((query_ends, kv_ends))
        assert key.size(0) == value.size(0) == 7
        return query

    monkeypatch.setattr(joyo.kernels, "laser_attention_tnd", run, raising=False)
    out = joyo.JoyOV2Attention._run_laser_attention(q, k, k, meta, offset, mode)
    assert calls == ([] if expected is None else [expected])
    valid = 0 if expected is None else expected[0][-1]
    torch.testing.assert_close(out[:, :valid], q[:, :valid])
    assert out.shape == q.shape and torch.count_nonzero(out[:, valid:]) == 0


def test_laser_tnd_fake_keeps_the_eager_fp16_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake rejects what the eager kernel rejects: FP16 has no BF16 fused-attention fallback."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from xllm.python.kernels_npu._custom_op import _laser_attention_tnd_fake as fake

    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(is_ascend_a3=lambda: True))

    def tnd(rows: int, heads: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows, heads, 128, dtype=dtype)

    with FakeTensorMode():
        # 128 keys are below the Laser minimum, so the eager call cannot serve this FP16 segment.
        with pytest.raises(RuntimeError, match="FP16"):
            fake(tnd(128, 3, torch.float16), tnd(128, 1, torch.float16), tnd(128, 1, torch.float16), [0, 128], [0, 128])
        with pytest.raises(RuntimeError, match="FP16"):
            fake(tnd(8192, 3, torch.float16), tnd(8192, 1, torch.float16), tnd(8192, 1, torch.float16), [0, 8192])
        # Laser-sized FP16 segments stay legal and the kernel writes FP32.
        out = fake(
            tnd(8192, 3, torch.float16), tnd(8192, 1, torch.float16), tnd(8192, 1, torch.float16), [0, 8192], [0, 8192]
        )
        assert isinstance(out, FakeTensor) and out.dtype == torch.float32 and out.shape == (8192, 3, 128)
        # A segment without keys returns zeros in that same FP32 dtype.
        out = fake(
            tnd(8320, 3, torch.float16),
            tnd(8192, 1, torch.float16),
            tnd(8192, 1, torch.float16),
            [0, 128, 8320],
            [0, 0, 8192],
        )
        assert isinstance(out, FakeTensor) and out.dtype == torch.float32 and out.shape == (8320, 3, 128)
        # BF16 falls back to fused attention and keeps its dtype.
        out = fake(
            tnd(128, 3, torch.bfloat16), tnd(128, 1, torch.bfloat16), tnd(128, 1, torch.bfloat16), [0, 128], [0, 128]
        )
        assert isinstance(out, FakeTensor) and out.dtype == torch.bfloat16 and out.shape == (128, 3, 128)

    # Without an Ascend910_93 the Laser kernel is unavailable, so FP16 is rejected there as well.
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(is_ascend_a3=lambda: False))
    with FakeTensorMode(), pytest.raises(RuntimeError, match="FP16"):
        fake(
            tnd(8192, 3, torch.float16), tnd(8192, 1, torch.float16), tnd(8192, 1, torch.float16), [0, 8192], [0, 8192]
        )


def test_ulysses_send_buffer_matches_grouped_qkv_npu() -> None:
    pytest.importorskip("torch_npu")
    pytest.importorskip("triton")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    from xllm.python.kernels_npu.triton.ulysses_qkv import pack_ulysses_qkv

    # GQA ratio three, partial final token tile, non-contiguous head channels.
    def values(heads):
        return torch.randn(1, 17, heads, 256, dtype=torch.bfloat16, device="npu")[..., ::2]

    q, k, v = values(48), values(16), values(16)
    reference = torch.cat((q.reshape(1, 17, 16, 3 * 128), k, v), dim=-1)
    reference = reference.view(17, 8, 2, 5 * 128).transpose(0, 1)
    send = pack_ulysses_qkv(q, k, v, 8)
    assert send.is_contiguous()
    torch.testing.assert_close(send, reference, rtol=0, atol=0)
