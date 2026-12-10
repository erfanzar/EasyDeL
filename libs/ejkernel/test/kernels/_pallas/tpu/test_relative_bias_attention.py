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

"""TPU Pallas Relative-Position-Bias + Per-Token-Sink Attention parity & gradient tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._pallas.tpu.relative_bias_attention import relative_bias_attention as rba_tpu
from ejkernel.kernels._xla.relative_bias_attention import relative_bias_attention as rba_xla
from ejkernel.ops import BwdParams, FwdParams

pytestmark = pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel requires a TPU backend")


def _assert_fwd_bwd_parity(
    *,
    seed: int,
    bsz: int,
    seq_len: int,
    hq: int,
    hkv: int,
    dim: int,
    d_rel: int | None,
    rel_extent: int | None,
    sliding_window: int | tuple[int, int] | None,
    with_segments: bool = False,
    with_sinks: bool = True,
    dtype: jnp.dtype = jnp.bfloat16,
    fwd_atol: float = 1.5e-2,
    bwd_atol: float = 3.0e-2,
):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, dtype)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, dtype)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, dtype)
    rs = None if d_rel is None else jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, dtype)
    rp = (
        None
        if (d_rel is None or rel_extent is None)
        else jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, dtype)
    )
    sinks = None if not with_sinks else jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.25, dtype)
    if with_segments:
        seg = np.zeros((bsz, seq_len), dtype=np.int32)
        seg[0, seq_len // 3 : (2 * seq_len) // 3] = 1
        seg[0, (2 * seq_len) // 3 :] = -1
        if bsz > 1:
            seg[1, seq_len // 2 : seq_len - 32] = 1
            seg[1, seq_len - 32 :] = -1
        seg_j = jnp.asarray(seg)
    else:
        seg_j = None

    out_tpu = rba_tpu(q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=sliding_window)
    out_xla = rba_xla(q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=sliding_window)
    assert out_tpu.shape == q.shape
    assert out_tpu.dtype == q.dtype
    assert np.isfinite(np.asarray(out_tpu)).all()
    np.testing.assert_allclose(
        np.asarray(out_tpu, dtype=np.float32),
        np.asarray(out_xla, dtype=np.float32),
        rtol=2e-2,
        atol=fwd_atol,
    )

    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    def _loss(fn):
        def _f(q_, k_, v_, rs_, rp_, sk_):
            y = fn(q_, k_, v_, rs_, rp_, sk_, seg_j, seg_j, causal=True, sliding_window=sliding_window)
            return jnp.sum(y.astype(jnp.float32) * cotangent)

        return _f

    argnums = [0, 1, 2]
    names = ["dQ", "dK", "dV"]
    if rs is not None and rp is not None:
        argnums.extend([3, 4])
        names.extend(["d_rel_states", "d_rel_proj"])
    if sinks is not None:
        argnums.append(5)
        names.append("d_sink")

    grads_tpu = jax.grad(_loss(rba_tpu), argnums=tuple(argnums))(q, k, v, rs, rp, sinks)
    grads_xla = jax.grad(_loss(rba_xla), argnums=tuple(argnums))(q, k, v, rs, rp, sinks)

    for name, gt, gx in zip(names, grads_tpu, grads_xla, strict=True):
        assert np.isfinite(np.asarray(gt)).all(), f"Non-finite TPU gradient for {name}"
        np.testing.assert_allclose(
            np.asarray(gt, dtype=np.float32),
            np.asarray(gx, dtype=np.float32),
            rtol=3e-2,
            atol=bwd_atol,
            err_msg=f"TPU Pallas vs XLA gradient mismatch on {name}",
        )


@pytest.mark.parametrize("with_segments", [False, True])
def test_tpu_pallas_sliding_near_only_parity(with_segments):
    """Inkling 2 sliding regime (W == R): pure near-window Pallas forward & backward parity vs XLA."""
    _assert_fwd_bwd_parity(
        seed=11 + int(with_segments),
        bsz=2,
        seq_len=512,
        hq=6,
        hkv=2,
        dim=128,
        d_rel=16,
        rel_extent=256,
        sliding_window=256,
        with_segments=with_segments,
        with_sinks=True,
    )


@pytest.mark.parametrize("with_segments", [False, True])
def test_tpu_pallas_full_near_plus_splash_far_parity(with_segments):
    """Inkling 2 full regime (W is None, R=256): merged near Pallas + far SplashAttention fwd & bwd parity."""
    _assert_fwd_bwd_parity(
        seed=21 + int(with_segments),
        bsz=2,
        seq_len=512,
        hq=6,
        hkv=2,
        dim=128,
        d_rel=16,
        rel_extent=256,
        sliding_window=None,
        with_segments=with_segments,
        with_sinks=True,
    )


def test_tpu_pallas_intermediate_window_parity():
    """Intermediate window (W > R): near Pallas + far LocalMask SplashAttention fwd & bwd parity."""
    _assert_fwd_bwd_parity(
        seed=31,
        bsz=1,
        seq_len=640,
        hq=4,
        hkv=2,
        dim=128,
        d_rel=16,
        rel_extent=128,
        sliding_window=384,
        with_segments=True,
        with_sinks=True,
    )


def test_tpu_pallas_unaligned_and_no_rel_bias_parity():
    """Non-128-aligned sequence/head_dim and rel_states=None + sinks still match XLA cleanly on TPU."""
    _assert_fwd_bwd_parity(
        seed=41,
        bsz=1,
        seq_len=300,
        hq=4,
        hkv=2,
        dim=96,
        d_rel=12,
        rel_extent=160,
        sliding_window=None,
        with_segments=True,
        with_sinks=True,
    )
    _assert_fwd_bwd_parity(
        seed=42,
        bsz=1,
        seq_len=256,
        hq=4,
        hkv=2,
        dim=128,
        d_rel=None,
        rel_extent=None,
        sliding_window=None,
        with_segments=False,
        with_sinks=True,
    )


def test_tpu_pallas_decode_and_positions_fallback_parity():
    """Cached decode (q_len=1) with explicit positions seamlessly falls back to XLA with exact parity."""
    rng = np.random.default_rng(51)
    bsz, kv_len, hq, hkv, dim, d_rel, rel_extent = 2, 256, 4, 2, 128, 16, 128
    q = jnp.asarray(rng.standard_normal((bsz, 1, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, kv_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, kv_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, 1, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, 1, hq)) * 0.2, jnp.bfloat16)
    q_pos = jnp.asarray([[100], [210]], dtype=jnp.int32)
    kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (bsz, kv_len))

    out_tpu = rba_tpu(q, k, v, rs, rp, sinks, q_positions=q_pos, kv_positions=kv_pos, causal=True, sliding_window=128)
    out_xla = rba_xla(q, k, v, rs, rp, sinks, q_positions=q_pos, kv_positions=kv_pos, causal=True, sliding_window=128)
    np.testing.assert_allclose(
        np.asarray(out_tpu, dtype=np.float32),
        np.asarray(out_xla, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def test_tpu_pallas_full_attention_fully_masked_far_qblock_zero_nan():
    """Full attention with rel_extent >= bq exercises 100%-masked far SplashAttention Q-blocks (zero 0*NaN)."""
    rng = np.random.default_rng(61)
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 1, 1024, 6, 2, 128, 16, 512
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.25, jnp.bfloat16)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.1, jnp.float32)

    fwd_p = FwdParams(q_blocksize=256, kv_blocksize=256)
    bwd_p = BwdParams(q_blocksize=256, kv_blocksize=256)
    # Q-blocks 0 and 1 (rows 0..511) have zero unmasked keys in the far SplashAttention stream (offset=-512).
    out_tpu = rba_tpu(q, k, v, rs, rp, sinks, causal=True, sliding_window=None, fwd_params=fwd_p, bwd_params=bwd_p)
    out_xla = rba_xla(q, k, v, rs, rp, sinks, causal=True, sliding_window=None)
    assert np.isfinite(np.asarray(out_tpu)).all()
    np.testing.assert_allclose(
        np.asarray(out_tpu, dtype=np.float32),
        np.asarray(out_xla, dtype=np.float32),
        rtol=2e-2,
        atol=1.5e-2,
    )

    grads_tpu = jax.grad(
        lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
            rba_tpu(
                q_, k_, v_, rs_, rp_, sk_, causal=True, sliding_window=None, fwd_params=fwd_p, bwd_params=bwd_p
            ).astype(jnp.float32)
            * cotangent
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)
    grads_xla = jax.grad(
        lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
            rba_xla(q_, k_, v_, rs_, rp_, sk_, causal=True, sliding_window=None).astype(jnp.float32) * cotangent
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)
    for name, gt, gx in zip(
        ("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"),
        grads_tpu,
        grads_xla,
        strict=True,
    ):
        assert np.isfinite(np.asarray(gt)).all(), f"Non-finite gradient for {name} on fully-masked far Q-blocks"
        np.testing.assert_allclose(
            np.asarray(gt, dtype=np.float32),
            np.asarray(gx, dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
            err_msg=f"Gradient mismatch for {name} on fully-masked far Q-blocks",
        )


@pytest.mark.parametrize("sliding_window", [1024, None], ids=["sliding_1024", "full"])
@pytest.mark.parametrize("with_segments", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("with_sinks", [True, False], ids=["sinks", "no_sinks"])
def test_tpu_pallas_wide_tile_inkling2_shapes_parity(sliding_window, with_segments, with_sinks):
    """Wide-tile (512x512 GQA-grouped) near-window Pallas forward & backward parity at Inkling 2 shapes."""
    _assert_fwd_bwd_parity(
        seed=71 + int(with_segments) + 2 * int(with_sinks) + 4 * int(sliding_window is None),
        bsz=1,
        seq_len=2048,
        hq=6,
        hkv=2,
        dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=sliding_window,
        with_segments=with_segments,
        with_sinks=with_sinks,
    )


def test_tpu_pallas_wide_tile_q_offset_halo_parity():
    """Wide-tile (512x512) Pallas parity with non-zero SP halo q_offset=512 (kv_len = q_offset + q_len)."""
    rng = np.random.default_rng(91)
    bsz, q_len, q_offset, hq, hkv, dim, d_rel, rel_extent = 1, 1024, 512, 6, 2, 128, 16, 1024
    kv_len = q_offset + q_len
    q = jnp.asarray(rng.standard_normal((bsz, q_len, hq, dim)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, kv_len, hkv, dim)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, kv_len, hkv, dim)) * 0.2, jnp.bfloat16)
    rs = jnp.asarray(rng.standard_normal((bsz, q_len, hq, d_rel)) * 0.2, jnp.bfloat16)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((bsz, q_len, hq)) * 0.25, jnp.bfloat16)
    q_seg = jnp.zeros((bsz, q_len), dtype=jnp.int32).at[:, 512:].set(1)
    kv_seg = jnp.zeros((bsz, kv_len), dtype=jnp.int32).at[:, q_offset + 512 :].set(1)
    cotangent = jnp.asarray(rng.standard_normal((bsz, q_len, hq, dim)) * 0.1, jnp.float32)

    out_tpu = rba_tpu(q, k, v, rs, rp, sinks, q_seg, kv_seg, causal=True, sliding_window=1024, q_offset=q_offset)
    out_xla = rba_xla(q, k, v, rs, rp, sinks, q_seg, kv_seg, causal=True, sliding_window=1024, q_offset=q_offset)
    np.testing.assert_allclose(np.asarray(out_tpu, np.float32), np.asarray(out_xla, np.float32), rtol=2e-2, atol=1.5e-2)

    grads_tpu = jax.grad(
        lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
            rba_tpu(
                q_, k_, v_, rs_, rp_, sk_, q_seg, kv_seg, causal=True, sliding_window=1024, q_offset=q_offset
            ).astype(jnp.float32)
            * cotangent
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)
    grads_xla = jax.grad(
        lambda q_, k_, v_, rs_, rp_, sk_: jnp.sum(
            rba_xla(
                q_, k_, v_, rs_, rp_, sk_, q_seg, kv_seg, causal=True, sliding_window=1024, q_offset=q_offset
            ).astype(jnp.float32)
            * cotangent
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)
    for name, gt, gx in zip(
        ("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), grads_tpu, grads_xla, strict=True
    ):
        assert np.isfinite(np.asarray(gt)).all(), f"Non-finite gradient for {name}"
        np.testing.assert_allclose(np.asarray(gt, np.float32), np.asarray(gx, np.float32), rtol=3e-2, atol=3e-2)
