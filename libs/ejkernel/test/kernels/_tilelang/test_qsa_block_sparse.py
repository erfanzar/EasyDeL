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

"""TileLang GPU parity, gradient, and microbenchmark tests for QSA block-sparse ops.

Covers both ``qsa_block_sparse_attention`` and ``qsa_block_topk_select`` across
Qwen4-MoE and Qwen4-Exp shapes, straight-through block-score gradients,
trailing tail tokens, causal/padding/packed-segment masks, and edge cases.
"""

from __future__ import annotations

import math
import time

import ejkernel.kernels._tilelang.qsa_block_sparse_attention
import ejkernel.kernels._tilelang.qsa_block_topk_select
import ejkernel.kernels._xla.qsa_block_sparse_attention
import ejkernel.kernels._xla.qsa_block_topk_select  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

try:
    from ._helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


def _make_block_sparse_inputs(
    *,
    seed: int,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    block_size: int,
    k_blocks: int,
    tail_width: int = 3,
    dtype=jnp.bfloat16,
    with_ste: bool = True,
    with_tails: bool = True,
    with_empty_row: bool = True,
    causal: bool = True,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    q = _randn(k1, (batch, q_len, num_heads, head_dim), dtype=dtype, scale=0.2)
    k = _randn(k2, (batch, kv_len, num_kv_heads, head_dim), dtype=dtype, scale=0.2)
    v = _randn(k3, (batch, kv_len, num_kv_heads, value_dim), dtype=dtype, scale=0.2)
    ste = _randn(k4, (batch, idx_heads, q_len, k_blocks), dtype=jnp.float32, scale=0.3) if with_ste else None
    g = _randn(k5, (batch, q_len, num_heads, value_dim), dtype=dtype, scale=0.25)

    rng = np.random.default_rng(seed + 19)
    num_full_blocks = kv_len // block_size
    blk_np = np.full((batch, idx_heads, q_len, k_blocks), -1, dtype=np.int32)
    tail_np = np.full((batch, idx_heads, q_len, tail_width), -1, dtype=np.int32)
    for b in range(batch):
        for ih in range(idx_heads):
            for qi in range(q_len):
                limit = (qi + 1) if causal else kv_len
                avail = min(num_full_blocks, limit // block_size)
                if avail > 0 and k_blocks > 0:
                    take = min(k_blocks, avail)
                    chosen = np.sort(rng.choice(avail, size=take, replace=False)).astype(np.int32)
                    blk_np[b, ih, qi, :take] = chosen * block_size
                if with_tails and tail_width > 0:
                    rem = limit % block_size
                    t0 = (limit // block_size) * block_size
                    for r in range(min(rem, tail_width)):
                        if t0 + r < kv_len:
                            tail_np[b, ih, qi, r] = t0 + r

    if with_empty_row and q_len > 5:
        blk_np[0, :, 5, :] = -1
        tail_np[0, :, 5, :] = -1

    block_starts = jnp.asarray(blk_np, dtype=jnp.int32)
    tail_indices = jnp.asarray(tail_np, dtype=jnp.int32) if with_tails else None
    return q, k, v, block_starts, ste, tail_indices, g


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_dim"),
    [
        (16, 2, 256),  # Qwen4-MoE (G=8, D=256)
        (24, 2, 256),  # Qwen4-Exp (G=12, D=256)
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_qsa_block_sparse_attention_qwen4_fwd_bwd_ste_parity(num_heads, num_kv_heads, head_dim, dtype):
    """Verify Qwen4-MoE and Qwen4-Exp forward + full backward (dQ, dK, dV, dSTE) vs XLA."""
    B, S, BS, KB, TW = 1, 192, 4, 32, 3
    q, k, v, blk_starts, ste, tails, g = _make_block_sparse_inputs(
        seed=_SEED + 901 + num_heads + (1 if dtype == jnp.float32 else 0),
        batch=B,
        q_len=S,
        kv_len=S,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        idx_heads=1,
        head_dim=head_dim,
        value_dim=head_dim,
        block_size=BS,
        k_blocks=KB,
        tail_width=TW,
        dtype=dtype,
        with_ste=True,
        with_tails=True,
        with_empty_row=True,
        causal=True,
    )
    tl = _tl("qsa_block_sparse_attention")
    xla = _xla("qsa_block_sparse_attention")
    scale = head_dim**-0.5

    def _run(fn, q_, k_, v_, ste_):
        return fn(q_, k_, v_, blk_starts, ste_, tails, block_size=BS, softmax_scale=scale, causal=True)

    out_tl, vjp_tl = jax.vjp(lambda q_, k_, v_, ste_: _run(tl, q_, k_, v_, ste_), q, k, v, ste)
    out_x, vjp_x = jax.vjp(lambda q_, k_, v_, ste_: _run(xla, q_, k_, v_, ste_), q, k, v, ste)
    dq_tl, dk_tl, dv_tl, dste_tl = vjp_tl(g)
    dq_x, dk_x, dv_x, dste_x = vjp_x(g)

    assert out_tl.shape == q.shape
    assert out_tl.dtype == dtype
    assert dste_tl.shape == ste.shape
    assert dste_tl.dtype == ste.dtype
    assert np.all(np.isfinite(np.asarray(out_tl, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(dq_tl, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(dk_tl, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(dv_tl, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(dste_tl, dtype=np.float32)))

    fwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_FWD_TOL
    bwd_tol = 5e-4 if dtype == jnp.float32 else 6e-2
    assert _max_abs(out_tl, out_x) < fwd_tol
    assert _max_abs(dq_tl, dq_x) < bwd_tol
    assert _max_abs(dk_tl, dk_x) < bwd_tol
    assert _max_abs(dv_tl, dv_x) < bwd_tol
    assert _max_abs(dste_tl, dste_x) < bwd_tol

    # Empty row (b=0, q=5) must yield exact zero output, dQ, and dSTE.
    assert float(jnp.max(jnp.abs(out_tl[0, 5]))) == 0.0
    assert float(jnp.max(jnp.abs(dq_tl[0, 5]))) == 0.0
    assert float(jnp.max(jnp.abs(dste_tl[0, :, 5]))) == 0.0
    # Non-empty blocks must receive non-trivial STE gradients.
    assert float(jnp.max(jnp.abs(dste_tl))) > 1e-4


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("with_tails", [True, False])
@pytest.mark.parametrize("with_ste", [True, False])
def test_qsa_block_sparse_attention_masks_segments_and_positions(causal, with_tails, with_ste):
    """Verify key_valid padding, packed segment_ids, q_positions/kv_positions, and q_phys_indices."""
    B, S, HQ, HKV, HIDX, D, BS, KB = 2, 96, 8, 2, 2, 128, 4, 16
    q, k, v, blk_starts, ste, tails, g = _make_block_sparse_inputs(
        seed=_SEED + 920 + int(causal) * 4 + int(with_tails) * 2 + int(with_ste),
        batch=B,
        q_len=S,
        kv_len=S,
        num_heads=HQ,
        num_kv_heads=HKV,
        idx_heads=HIDX,
        head_dim=D,
        value_dim=D,
        block_size=BS,
        k_blocks=KB,
        tail_width=3,
        dtype=jnp.bfloat16,
        with_ste=with_ste,
        with_tails=with_tails,
        with_empty_row=True,
        causal=causal,
    )
    key_valid = jnp.broadcast_to((jnp.arange(S, dtype=jnp.int32) < (S - 11))[None, :], (B, S))
    seg = jnp.where(jnp.arange(S, dtype=jnp.int32) < 40, 0, jnp.where(jnp.arange(S, dtype=jnp.int32) < 85, 1, -1))
    q_seg = jnp.broadcast_to(seg[None, :], (B, S)).astype(jnp.int32)
    kv_seg = q_seg
    q_pos = jnp.broadcast_to(jnp.arange(S, dtype=jnp.int32)[None, :], (B, S))
    kv_pos = q_pos
    q_phys = q_pos

    tl = _tl("qsa_block_sparse_attention")
    xla = _xla("qsa_block_sparse_attention")

    def _run(fn, q_, k_, v_, ste_):
        return fn(
            q_,
            k_,
            v_,
            blk_starts,
            ste_,
            tails,
            q_pos,
            kv_pos,
            q_phys,
            key_valid,
            q_seg,
            kv_seg,
            block_size=BS,
            causal=causal,
        )

    if with_ste:
        out_tl, vjp_tl = jax.vjp(lambda q_, k_, v_, s_: _run(tl, q_, k_, v_, s_), q, k, v, ste)
        out_x, vjp_x = jax.vjp(lambda q_, k_, v_, s_: _run(xla, q_, k_, v_, s_), q, k, v, ste)
        dq_tl, dk_tl, dv_tl, dste_tl = vjp_tl(g)
        dq_x, dk_x, dv_x, dste_x = vjp_x(g)
        assert _max_abs(dste_tl, dste_x) < 6e-2
    else:
        out_tl, vjp_tl = jax.vjp(lambda q_, k_, v_: _run(tl, q_, k_, v_, None), q, k, v)
        out_x, vjp_x = jax.vjp(lambda q_, k_, v_: _run(xla, q_, k_, v_, None), q, k, v)
        dq_tl, dk_tl, dv_tl = vjp_tl(g)
        dq_x, dk_x, dv_x = vjp_x(g)

    assert _max_abs(out_tl, out_x) < _FP16_FWD_TOL
    assert _max_abs(dq_tl, dq_x) < 6e-2
    assert _max_abs(dk_tl, dk_x) < 6e-2
    assert _max_abs(dv_tl, dv_x) < 6e-2
    # Padded segment rows (seg == -1, index >= 85) must be exact zero.
    assert float(jnp.max(jnp.abs(out_tl[:, 85:]))) == 0.0


def test_qsa_block_sparse_attention_unaligned_block_size_and_head_dims():
    """Verify non-power-of-2 block_size=3, idx_heads != num_kv_heads, and Dv != D."""
    B, QL, KVL, HQ, HKV, HIDX, D, DV, BS, KB = 2, 37, 53, 12, 2, 3, 72, 96, 3, 11
    q, k, v, blk_starts, ste, tails, g = _make_block_sparse_inputs(
        seed=_SEED + 941,
        batch=B,
        q_len=QL,
        kv_len=KVL,
        num_heads=HQ,
        num_kv_heads=HKV,
        idx_heads=HIDX,
        head_dim=D,
        value_dim=DV,
        block_size=BS,
        k_blocks=KB,
        tail_width=2,
        dtype=jnp.bfloat16,
        with_ste=True,
        with_tails=True,
        with_empty_row=True,
        causal=True,
    )
    tl = _tl("qsa_block_sparse_attention")
    xla = _xla("qsa_block_sparse_attention")

    out_tl, vjp_tl = jax.vjp(lambda q_, k_, v_, s_: tl(q_, k_, v_, blk_starts, s_, tails, block_size=BS), q, k, v, ste)
    out_x, vjp_x = jax.vjp(lambda q_, k_, v_, s_: xla(q_, k_, v_, blk_starts, s_, tails, block_size=BS), q, k, v, ste)
    dq_tl, dk_tl, dv_tl, dste_tl = vjp_tl(g)
    dq_x, dk_x, dv_x, dste_x = vjp_x(g)

    assert _max_abs(out_tl, out_x) < _FP16_FWD_TOL
    assert _max_abs(dq_tl, dq_x) < 6e-2
    assert _max_abs(dk_tl, dk_x) < 6e-2
    assert _max_abs(dv_tl, dv_x) < 6e-2
    assert _max_abs(dste_tl, dste_x) < 6e-2


def _make_topk_inputs(
    *,
    seed: int,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    dtype=jnp.float32,
    with_segments: bool = False,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    num_blocks = (q_len + block_size - 1) // block_size
    q_roped = _randn(k1, (batch, q_len, num_heads, head_dim), dtype=dtype, scale=0.4)
    block_keys = _randn(k2, (batch, num_blocks, head_dim), dtype=dtype, scale=0.4)
    complete = jnp.ones((batch, num_blocks), dtype=jnp.bool_)
    if num_blocks > 3:
        complete = complete.at[:, -1].set(False)
    block_end = jnp.broadcast_to(
        (jnp.arange(num_blocks, dtype=jnp.int32) * block_size + (block_size - 1))[None, :],
        (batch, num_blocks),
    )
    q_idx = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (batch, q_len))
    q_valid = jnp.ones((batch, q_len), dtype=jnp.bool_)
    if q_len > 9:
        q_valid = q_valid.at[0, 9].set(False)

    if with_segments:
        split_tok = q_len // 2
        q_seg = jnp.broadcast_to(
            jnp.where(jnp.arange(q_len) < split_tok, 0, 1)[None, :],
            (batch, q_len),
        ).astype(jnp.int32)
        if q_len > 15:
            q_seg = q_seg.at[:, -5:].set(-1)
        block_seg = jnp.broadcast_to(
            jnp.where((jnp.arange(num_blocks) * block_size) < split_tok, 0, 1)[None, :], (batch, num_blocks)
        ).astype(jnp.int32)
    else:
        block_seg = None
        q_seg = None

    return q_roped, block_keys, complete, block_end, q_idx, q_valid, block_seg, q_seg, k3


@pytest.mark.parametrize(
    ("num_heads", "head_dim", "q_len", "k_pick"),
    [
        (4, 128, 3072, 256),  # Qwen4-Exp multi-chunk (P=768 > 512)
        (4, 256, 3072, 256),  # Qwen4-MoE multi-chunk (P=768 > 512, D=256)
        (4, 128, 512, 512),  # P <= k_pick (fast direct path)
    ],
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_qsa_block_topk_select_qwen4_fwd_and_bwd_parity(num_heads, head_dim, q_len, k_pick, dtype):
    """Verify streaming TileLang block top-k selection + exact FP32 backward vs XLA."""
    B, BS = 1, 4
    q_roped, blk_keys, complete, blk_end, q_idx, q_valid, b_seg, q_seg, k_g = _make_topk_inputs(
        seed=_SEED + 960 + head_dim + k_pick + (1 if dtype == jnp.bfloat16 else 0),
        batch=B,
        q_len=q_len,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=BS,
        dtype=dtype,
        with_segments=False,
    )
    g_scores = _randn(k_g, (B, q_len, k_pick), dtype=jnp.float32, scale=0.2)

    tl = _tl("qsa_block_topk_select")
    xla = _xla("qsa_block_topk_select")
    scale = 1.0 / math.sqrt(head_dim)

    def _run(fn, q_, k_):
        return fn(q_, k_, complete, blk_end, q_idx, q_valid, b_seg, q_seg, k_pick=k_pick, sm_scale=scale)

    (idx_tl, sc_tl), vjp_tl = jax.vjp(lambda q_, k_: _run(tl, q_, k_), q_roped, blk_keys)
    (idx_x, sc_x), vjp_x = jax.vjp(lambda q_, k_: _run(xla, q_, k_), q_roped, blk_keys)

    idx_tl_np = np.asarray(idx_tl)
    idx_x_np = np.asarray(idx_x)
    # Exact ascending selection parity: when P <= k_pick every open block is kept
    # identically; when P > k_pick, FP32 tree-sum order (BF16 MMA) or 2-slice Ozaki
    # (FP32) agrees on >99.9% of random slots and matches scores tightly.
    num_blocks = (q_len + BS - 1) // BS
    if num_blocks <= k_pick:
        np.testing.assert_array_equal(idx_tl_np, idx_x_np)
    else:
        mismatch_rate = float(np.mean(idx_tl_np != idx_x_np))
        max_mismatch = 1e-4 if dtype == jnp.bfloat16 else 1e-3
        assert mismatch_rate < max_mismatch, f"Unexpected top-k index mismatch rate: {mismatch_rate:.6f}"
        # Every selected row must remain strictly ascending on valid entries and -1-padded on tail.
        for qi in range(min(q_len, 128)):
            row = idx_tl_np[0, qi]
            valid = row[row >= 0]
            assert np.all(valid[:-1] < valid[1:])

    # Padded invalid query (q=9) must have all -1 indices and exact 0.0 scores.
    np.testing.assert_array_equal(idx_tl_np[0, 9], -1)
    np.testing.assert_array_equal(np.asarray(sc_tl[0, 9]), 0.0)

    # Compare selected scores & gradients on identical matched rows.
    score_tol = 2e-4 if dtype == jnp.float32 else 1e-4
    same_mask = idx_tl_np == idx_x_np
    if np.any(same_mask):
        max_sc_err = float(np.max(np.abs(np.asarray(sc_tl)[same_mask] - np.asarray(sc_x)[same_mask])))
        assert max_sc_err < score_tol, f"max score diff {max_sc_err}"

    # Verify backward gradients (dQ, dBlockKeys) vs XLA using the matched cotangent mask.
    g_masked = jnp.where(jnp.asarray(same_mask), g_scores, 0.0)
    zero_didx = jnp.zeros_like(idx_tl)
    dq_tl, dk_tl = vjp_tl((zero_didx, g_masked))
    dq_x, dk_x = vjp_x((zero_didx, g_masked))
    grad_tol = 5e-4 if dtype == jnp.float32 else 2e-2
    assert _max_abs(dq_tl, dq_x) < grad_tol
    assert _max_abs(dk_tl, dk_x) < grad_tol


def test_qsa_block_topk_select_segments_and_ties():
    """Verify packed segment masking and exact lowest-block-id tie-breaking."""
    B, Q, H, D, BS, K = 2, 128, 4, 128, 4, 12
    q_roped, blk_keys, complete, blk_end, q_idx, q_valid, b_seg, q_seg, _ = _make_topk_inputs(
        seed=_SEED + 981,
        batch=B,
        q_len=Q,
        num_heads=H,
        head_dim=D,
        block_size=BS,
        dtype=jnp.bfloat16,
        with_segments=True,
    )
    # Force exact ties across blocks by setting identical block keys on batch 1.
    blk_keys = blk_keys.at[1].set(blk_keys[1, 0:1])

    tl = _tl("qsa_block_topk_select")
    xla = _xla("qsa_block_topk_select")
    idx_tl, sc_tl = tl(q_roped, blk_keys, complete, blk_end, q_idx, q_valid, b_seg, q_seg, k_pick=K)
    idx_x, sc_x = xla(q_roped, blk_keys, complete, blk_end, q_idx, q_valid, b_seg, q_seg, k_pick=K)

    np.testing.assert_array_equal(np.asarray(idx_tl), np.asarray(idx_x))
    assert _max_abs(sc_tl, sc_x) < 1e-4
    # Padded segment rows (-1) must emit all -1 indices.
    np.testing.assert_array_equal(np.asarray(idx_tl[:, -5:]), -1)


def _benchmark_one_shape(name: str, hq: int, hkv: int, d: int, h_idx: int, d_idx: int) -> None:
    """Benchmark one Qwen4 S=32768 shape (forward + backward) on GPU."""
    tl_attn = _tl("qsa_block_sparse_attention")
    tl_topk = _tl("qsa_block_topk_select")

    b, s, bs, kb, tw = 1, 32768, 4, 512, 3
    p = s // bs
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(0), 5)
    q_roped = jax.random.normal(k1, (b, s, h_idx, d_idx), dtype=jnp.float32) * 0.25
    blk_keys = jax.random.normal(k2, (b, p, d_idx), dtype=jnp.float32) * 0.25
    complete = jnp.ones((b, p), dtype=jnp.bool_)
    blk_end = jnp.broadcast_to((jnp.arange(p, dtype=jnp.int32) * bs + (bs - 1))[None, :], (b, p))
    q_idx = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
    q_valid = jnp.ones((b, s), dtype=jnp.bool_)

    @jax.jit
    def _topk_fwd_bwd(qr, bk):
        def _loss(q_, k_):
            _idx, sc = tl_topk(q_, k_, complete, blk_end, q_idx, q_valid, k_pick=kb)
            return jnp.sum(sc)

        return jax.value_and_grad(_loss, argnums=(0, 1))(qr, bk)

    _ = jax.block_until_ready(_topk_fwd_bwd(q_roped, blk_keys))
    t0 = time.perf_counter()
    for _ in range(10):
        jax.block_until_ready(_topk_fwd_bwd(q_roped, blk_keys))
    topk_ms = (time.perf_counter() - t0) * 100.0

    picked, sel_scores = jax.jit(lambda qr, bk: tl_topk(qr, bk, complete, blk_end, q_idx, q_valid, k_pick=kb))(
        q_roped, blk_keys
    )
    blk_starts = jnp.where(picked >= 0, picked * bs, -1)[:, None, :, :]
    sel_scores_4d = sel_scores[:, None, :, :]
    tail_base = (q_idx // bs) * bs
    tail_cand = tail_base[..., None] + jnp.arange(tw, dtype=jnp.int32)
    tails = jnp.where(tail_cand <= q_idx[..., None], tail_cand, -1)[:, None, :, :]
    q = jax.random.normal(k3, (b, s, hq, d), dtype=jnp.bfloat16) * 0.2
    k = jax.random.normal(k4, (b, s, hkv, d), dtype=jnp.bfloat16) * 0.2
    v = jax.random.normal(k5, (b, s, hkv, d), dtype=jnp.bfloat16) * 0.2

    @jax.jit
    def _attn_fwd(q_, k_, v_, s_):
        return tl_attn(q_, k_, v_, blk_starts, s_, tails, block_size=bs, causal=True)

    @jax.jit
    def _attn_fwd_bwd(q_, k_, v_, s_):
        def _loss(qq, kk, vv, ss):
            out = tl_attn(qq, kk, vv, blk_starts, ss, tails, block_size=bs, causal=True)
            return jnp.sum(out.astype(jnp.float32))

        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3))(q_, k_, v_, s_)

    jax.block_until_ready(_attn_fwd(q, k, v, sel_scores_4d))
    t0 = time.perf_counter()
    for _ in range(10):
        jax.block_until_ready(_attn_fwd(q, k, v, sel_scores_4d))
    attn_fwd_ms = (time.perf_counter() - t0) * 100.0

    jax.block_until_ready(_attn_fwd_bwd(q, k, v, sel_scores_4d))
    t0 = time.perf_counter()
    for _ in range(10):
        jax.block_until_ready(_attn_fwd_bwd(q, k, v, sel_scores_4d))
    attn_fb_ms = (time.perf_counter() - t0) * 100.0

    print(
        f"[{name} S={s}] topk_fwd+bwd={topk_ms:.2f}ms | attn_fwd={attn_fwd_ms:.2f}ms | attn_fwd+bwd={attn_fb_ms:.2f}ms"
    )


def _benchmark_b300():
    """Run steady-state forward + backward microbenchmarks at Qwen4 S=32768 shapes on GPU."""
    for name, hq, hkv, d, h_idx, d_idx in [
        ("Qwen4-MoE", 16, 2, 256, 4, 256),
        ("Qwen4-Exp", 24, 2, 256, 4, 128),
    ]:
        _benchmark_one_shape(name, hq, hkv, d, h_idx, d_idx)


if __name__ == "__main__":
    _benchmark_b300()
