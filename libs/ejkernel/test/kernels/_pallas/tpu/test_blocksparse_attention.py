# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Tests for TPU Pallas block-sparse attention implementation."""

import random

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._pallas.tpu.blocksparse_attention import blocksparse_attention
from ejkernel.kernels._xla.blocksparse_attention import blocksparse_attention as blocksparse_attention_xla
from ejkernel.types.mask import MaskInfo


def _has_tpu() -> bool:
    try:
        return len(jax.devices("tpu")) > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_tpu(), reason="Pallas TPU tests require TPU backend")


def test_full_attention_shape_and_finite():
    key = jax.random.PRNGKey(0)
    key, kq, kk, kv = jax.random.split(key, 4)

    batch, num_heads, seq_len, head_dim = 1, 4, 128, 64
    q = jax.random.normal(kq, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)

    out = blocksparse_attention(q, k, v, causal=False)

    assert out.shape == q.shape
    assert jnp.isfinite(out).all()


def test_segment_ids_parity_vs_xla():
    key = jax.random.PRNGKey(1)
    key, kq, kk, kv = jax.random.split(key, 4)

    batch, num_heads, seq_len, head_dim = 1, 4, 128, 64
    q = jax.random.normal(kq, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)

    seg = jnp.array([[0] * (seq_len // 2) + [1] * (seq_len // 2)], dtype=jnp.int32)

    out_tpu = blocksparse_attention(q, k, v, q_segment_ids=seg, kv_segment_ids=seg, causal=False)
    out_xla = blocksparse_attention_xla(q, k, v, q_segment_ids=seg, kv_segment_ids=seg, causal=False)

    assert out_tpu.shape == out_xla.shape
    assert jnp.allclose(out_tpu, out_xla, rtol=0.0, atol=0.2)


def test_causal_sliding_window_parity_vs_xla():
    key = jax.random.PRNGKey(2)
    key, kq, kk, kv = jax.random.split(key, 4)

    batch, num_heads, seq_len, head_dim = 1, 4, 128, 64
    q = jax.random.normal(kq, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)

    out_tpu = blocksparse_attention(q, k, v, causal=True, sliding_window=(32, 0))
    out_xla = blocksparse_attention_xla(q, k, v, causal=True, sliding_window=(32, 0))

    assert out_tpu.shape == out_xla.shape
    assert jnp.allclose(out_tpu, out_xla, rtol=0.0, atol=0.2)


def test_softmax_aux_parity_vs_xla():
    key = jax.random.PRNGKey(3)
    key, kq, kk, kv, ks = jax.random.split(key, 5)

    batch, num_heads, seq_len, head_dim = 4, 4, 1024, 128
    q = jax.random.normal(kq, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16)

    num_to_attach = 4
    q_segment_ids = jnp.zeros((batch, seq_len), "i4") - 1

    for i in range(batch):
        mperv = seq_len // 4
        for atc in range(num_to_attach):
            min_go = random.randint((seq_len // 3) // num_to_attach, (seq_len // 2) // num_to_attach)
            q_segment_ids = q_segment_ids.at[i, mperv : mperv + min_go].set(atc)
            mperv += min_go

    info = MaskInfo.from_segments(q_segment_ids=q_segment_ids)

    softmax_aux = jax.random.normal(ks, (4,), dtype=jnp.float32)
    q_segment_ids = info.q_segment_ids
    if q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    q_mask = q_segment_ids >= 0
    out_tpu = blocksparse_attention(
        q,
        k,
        v,
        causal=True,
        softmax_aux=softmax_aux,
        q_segment_ids=info.q_segment_ids,
        kv_segment_ids=info.kv_segment_ids,
    ) * q_mask[:, None, :, None].astype(jnp.bfloat16)
    out_xla = blocksparse_attention_xla(
        q,
        k,
        v,
        causal=True,
        softmax_aux=softmax_aux,
        q_segment_ids=info.q_segment_ids,
        kv_segment_ids=info.kv_segment_ids,
    ) * q_mask[:, None, :, None].astype(jnp.bfloat16)

    assert out_tpu.shape == out_xla.shape
    assert jnp.allclose(out_tpu, out_xla, rtol=0.0, atol=0.2)


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [(8, 8), (16, 2)],
    ids=["mha8:8", "gqa16:2"],
)
@pytest.mark.parametrize("head_dim", [128, 256], ids=["hd128", "hd256"])
def test_causal_parity_vs_f32_xla_head_dim_and_gqa(num_q_heads, num_kv_heads, head_dim):
    """bf16 Pallas Splash vs f32 XLA reference across head_dim and GQA envelope.

    Regression coverage for the Qwen3.6-35B-A3B production envelope
    (GQA 16q:2kv, head_dim=256, causal, bf16, long sequence) which no prior
    Splash test exercised (all were MHA with head_dim <= 128).
    """
    key = jax.random.PRNGKey(42)
    _, kq, kk, kv = jax.random.split(key, 4)

    batch, seq_len = 1, 4096
    q = jax.random.normal(kq, (batch, num_q_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)

    out_tpu = blocksparse_attention(q, k, v, causal=True)
    out_ref = blocksparse_attention_xla(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        causal=True,
    )

    assert out_tpu.shape == out_ref.shape
    err = jnp.abs(out_tpu.astype(jnp.float32) - out_ref)
    max_abs = float(err.max())
    mean_abs = float(err.mean())
    # Healthy bf16-vs-f32 parity is ~0.02-0.05 max / <1e-3 mean at this shape;
    # kernel miscomputation (wrong tiling or head grouping) produces O(1) max
    # and O(1e-2) mean errors.
    assert max_abs < 0.1, f"max abs err {max_abs} (hd={head_dim}, {num_q_heads}:{num_kv_heads})"
    assert mean_abs < 5e-3, f"mean abs err {mean_abs} (hd={head_dim}, {num_q_heads}:{num_kv_heads})"


@pytest.mark.parametrize("fused_backward", [False, True], ids=["split_bwd", "fused_bwd"])
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(24, 4), (4, 1)], ids=["gqa24:4", "gqa4:1"])
def test_packed_segments_fwd_and_bwd_parity_vs_xla(fused_backward, num_q_heads, num_kv_heads):
    """Packed multi-document segments (with padding and non-monotonic IDs) match XLA on fwd and dQ/dK/dV."""
    from ejkernel.ops import BwdParams, FwdParams

    key = jax.random.PRNGKey(123 if not fused_backward else 456)
    _, kq, kk, kv, kcot = jax.random.split(key, 5)

    batch, seq_len, head_dim = 2, 2048, 128
    q = jax.random.normal(kq, (batch, num_q_heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    k = jax.random.normal(kk, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    v = jax.random.normal(kv, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    cot = jax.random.normal(kcot, (batch, num_q_heads, seq_len, head_dim), dtype=jnp.float32) * 0.25

    # Row 0: 4 packed docs + trailing padding (-1/-2) spanning multiple 256-token blocks
    # Row 1: non-monotonic segment IDs [3, 0, 2, 1] + leading/trailing padding
    q_seg = jnp.full((batch, seq_len), -1, dtype=jnp.int32)
    q_seg = q_seg.at[0, 0:300].set(0)
    q_seg = q_seg.at[0, 300:900].set(1)
    q_seg = q_seg.at[0, 900:1450].set(2)
    q_seg = q_seg.at[0, 1450:1700].set(3)
    q_seg = q_seg.at[1, 128:600].set(3)
    q_seg = q_seg.at[1, 600:1100].set(0)
    q_seg = q_seg.at[1, 1100:1600].set(2)
    q_seg = q_seg.at[1, 1600:1900].set(1)
    kv_seg = jnp.where(q_seg < 0, jnp.int32(-2), q_seg)
    valid = (q_seg >= 0)[:, None, :, None].astype(jnp.float32)

    fwd_p = FwdParams(q_blocksize=256, kv_blocksize=256)
    bwd_p = BwdParams(q_blocksize=256, kv_blocksize=256)

    def _loss_pallas(qa, ka, va):
        out = blocksparse_attention(
            qa,
            ka,
            va,
            q_segment_ids=q_seg,
            kv_segment_ids=kv_seg,
            causal=True,
            fwd_params=fwd_p,
            bwd_params=bwd_p,
            fused_backward=fused_backward,
        )
        return jnp.sum(out * valid * cot), out

    def _loss_xla(qa, ka, va):
        out = blocksparse_attention_xla(
            qa,
            ka,
            va,
            q_segment_ids=q_seg,
            kv_segment_ids=kv_seg,
            causal=True,
        )
        return jnp.sum(out * valid * cot), out

    (_, out_p), grads_p = jax.value_and_grad(_loss_pallas, argnums=(0, 1, 2), has_aux=True)(q, k, v)
    (_, out_x), grads_x = jax.value_and_grad(_loss_xla, argnums=(0, 1, 2), has_aux=True)(q, k, v)

    assert jnp.isfinite(out_p).all()
    assert float(jnp.max(jnp.abs((out_p - out_x) * valid))) < 5e-3
    for gp, gx in zip(grads_p, grads_x, strict=True):
        assert jnp.isfinite(gp).all()
        assert float(jnp.max(jnp.abs(gp - gx))) < 1e-2


@pytest.mark.parametrize("fused_backward", [False, True], ids=["split_bwd", "fused_bwd"])
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(3, 1), (6, 1)], ids=["odd3:1", "gqa6:1"])
def test_odd_head_megacore_zigzag_parity_vs_xla(fused_backward, num_q_heads, num_kv_heads):
    """Odd-head SplashAttention megacore zigzag swizzle matches XLA across fwd and dQ/dK/dV."""
    from ejkernel.ops import BwdParams, FwdParams

    key = jax.random.PRNGKey(777 if not fused_backward else 888)
    _, kq, kk, kv, kcot = jax.random.split(key, 5)
    batch, seq_len, head_dim = 1, 1024, 256
    q = jax.random.normal(kq, (batch, num_q_heads, seq_len, head_dim), dtype=jnp.bfloat16) * 0.25
    k = jax.random.normal(kk, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16) * 0.25
    v = jax.random.normal(kv, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16) * 0.25
    cot = jax.random.normal(kcot, (batch, num_q_heads, seq_len, head_dim), dtype=jnp.float32) * 0.1
    fwd_p = FwdParams(q_blocksize=256, kv_blocksize=256)
    bwd_p = BwdParams(q_blocksize=256, kv_blocksize=256)

    def _loss_p(qa, ka, va):
        out = blocksparse_attention(
            qa, ka, va, causal=True, fwd_params=fwd_p, bwd_params=bwd_p, fused_backward=fused_backward
        )
        return jnp.sum(out.astype(jnp.float32) * cot), out

    def _loss_x(qa, ka, va):
        out = blocksparse_attention_xla(qa, ka, va, causal=True)
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (_, out_p), grads_p = jax.value_and_grad(_loss_p, argnums=(0, 1, 2), has_aux=True)(q, k, v)
    (_, out_x), grads_x = jax.value_and_grad(_loss_x, argnums=(0, 1, 2), has_aux=True)(
        q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    )

    assert bool(jnp.isfinite(out_p).all())
    assert float(jnp.max(jnp.abs(out_p.astype(jnp.float32) - out_x))) < 5e-2
    for idx, (gp, gx) in enumerate(zip(grads_p, grads_x, strict=True)):
        assert bool(jnp.isfinite(gp).all()), f"grad[{idx}] non-finite"
        rel_l2 = float(jnp.linalg.norm(gp.astype(jnp.float32) - gx) / jnp.maximum(jnp.linalg.norm(gx), 1e-6))
        assert rel_l2 < 3e-2, f"grad[{idx}] rel_l2={rel_l2:.4e}"


def test_process_mask_analytical_parity_and_64k_speed():
    """Analytical O(QB*KB) process_mask matches brute-force materialization and completes 64K in <1s."""
    import time

    import numpy as np
    from ejkernel.kernels._pallas.tpu.blocksparse_attention._info import process_mask, process_mask_dkv
    from ejkernel.kernels._pallas.tpu.blocksparse_attention._masks import (
        CausalMask,
        ChunkedCausalMask,
        FullMask,
        LocalMask,
        Mask,
        MultiHeadMask,
        _ComputableMask,
    )

    class _OpaqueComputableMask(_ComputableMask):
        """Computable mask subclass bypassing analytical block classification."""

        def __init__(self, inner: _ComputableMask):
            super().__init__(
                shape=inner.shape,
                mask_function=inner.mask_function,
                shard_count=1,
                q_sequence=inner.q_sequence,
            )

        def __eq__(self, other: object):
            return self is other

        def __hash__(self):
            return id(self)

    class _OpaqueDenseMask(Mask):
        """Dense mask wrapper bypassing analytical classification."""

        def __init__(self, inner: Mask):
            self._inner = inner

        @property
        def shape(self):
            return self._inner.shape

        def __getitem__(self, idx):
            return self._inner[idx]

    q_len, kv_len = 512, 512
    zigzag_q = np.concatenate([np.arange(0, 128, dtype=np.int32), np.arange(384, 512, dtype=np.int32)])
    masks = [
        ("causal", CausalMask((q_len, kv_len))),
        ("local", LocalMask((q_len, kv_len), window_size=(95, 0), offset=0)),
        ("chunked", ChunkedCausalMask((q_len, kv_len), chunk_size=128)),
        ("full", FullMask((q_len, kv_len))),
        ("causal_zigzag", CausalMask((256, kv_len), offset=0, q_sequence=zigzag_q)),
        ("local_zigzag", LocalMask((256, kv_len), window_size=(95, 0), offset=0, q_sequence=zigzag_q)),
    ]
    for name, m in masks:
        opaque = _OpaqueComputableMask(m) if isinstance(m, _ComputableMask) else _OpaqueDenseMask(m)
        for is_dkv, fn in ((False, process_mask), (True, process_mask_dkv)):
            fast_info, _ = fn(MultiHeadMask([m]), block_shape=(128, 128))
            slow_info, _ = fn(MultiHeadMask([opaque]), block_shape=(128, 128))
            for field in fast_info._fields:
                fv = getattr(fast_info, field)
                sv = getattr(slow_info, field)
                if fv is None or sv is None:
                    assert fv is sv, f"{name} (is_dkv={is_dkv}) field {field}: {fv} vs {sv}"
                else:
                    np.testing.assert_array_equal(
                        np.asarray(fv),
                        np.asarray(sv),
                        err_msg=f"{name} (is_dkv={is_dkv}) field {field} mismatch",
                    )

    # Regression for 64K DualStream compile stall (>180s dense materialization -> <1s analytical)
    t0 = time.perf_counter()
    info_64k_c, _ = process_mask(MultiHeadMask([CausalMask((65536, 65536))]), block_shape=(1024, 1024))
    info_64k_l, _ = process_mask(
        MultiHeadMask([LocalMask((65536, 65536), window_size=(127, 0), offset=0)]),
        block_shape=(1024, 1024),
    )
    elapsed_s = time.perf_counter() - t0
    assert info_64k_c.block_mask is not None and info_64k_l.block_mask is not None
    assert elapsed_s < 1.0, f"64K process_mask took {elapsed_s:.2f}s (expected <1.0s)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
