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

"""TileLang GPU parity & gradient tests for compressed_window_attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.errors import EjkernelRuntimeError
from ejkernel.kernels._registry import Backend, Platform, kernel_registry

from ._helpers import _max_abs, _tl, _xla

_MASK_MIN = float(np.finfo(np.float32).min)


def _dense_inputs(batch, heads, q_len, head_dim, kv_len, dtype, use_sinks, seed=0):
    """Build random prefill inputs with ~30% of KV positions masked out."""
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((batch, heads, q_len, head_dim)) * 0.25, dtype)
    kv = jnp.asarray(rng.standard_normal((batch, kv_len, head_dim)) * 0.25, dtype)
    bias = np.asarray(rng.standard_normal((batch, q_len, kv_len)) * 0.4, np.float32)
    bias[rng.random((batch, q_len, kv_len)) < 0.3] = _MASK_MIN
    sinks = jnp.asarray(rng.standard_normal((heads,)) * 0.5, jnp.float32) if use_sinks else None
    return q, kv, jnp.asarray(bias), sinks


def _sliding_inputs(batch, heads, seq_len, head_dim, window, n_entries, dtype, use_sinks, seed=0):
    """Sliding-window token region (length ``seq_len``) + ``n_entries`` compressed entries."""
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((batch, heads, seq_len, head_dim)) * 0.25, dtype)
    tok = rng.standard_normal((batch, seq_len, head_dim)) * 0.25
    ent = (
        rng.standard_normal((batch, n_entries, head_dim)) * 0.25
        if n_entries
        else np.zeros((batch, 0, head_dim), np.float32)
    )
    kv = jnp.asarray(np.concatenate([tok, ent], axis=1), dtype)
    qi = np.arange(seq_len)[:, None]
    ki = np.arange(seq_len)[None, :]
    vis = (ki <= qi) & (ki > qi - window)
    tb = np.where(vis, 0.0, _MASK_MIN).astype(np.float32)[None].repeat(batch, 0)
    if n_entries:
        eb = (rng.standard_normal((batch, seq_len, n_entries)) * 0.3).astype(np.float32)
        eb[rng.random((batch, seq_len, n_entries)) < 0.4] = _MASK_MIN
        bias = jnp.asarray(np.concatenate([tb, eb], axis=2))
    else:
        bias = jnp.asarray(tb)
    sinks = jnp.asarray(rng.standard_normal((heads,)) * 0.5, jnp.float32) if use_sinks else None
    return q, kv, bias, sinks


def _implicit_inputs(batch, heads, seq_len, head_dim, window, n_entries, dtype, use_sinks, seed=0):
    """Sliding inputs with random padded token keys: dense bias, entry-only bias, and token_valid."""
    q, kv, bias, sinks = _sliding_inputs(batch, heads, seq_len, head_dim, window, n_entries, dtype, use_sinks, seed)
    rng = np.random.default_rng(seed + 100)
    valid = rng.random((batch, seq_len)) > 0.2
    valid[:, 0] = True
    dense = np.asarray(bias).copy()
    dense[:, :, :seq_len] = np.where(valid[:, None, :], dense[:, :, :seq_len], _MASK_MIN)
    return q, kv, jnp.asarray(dense), jnp.asarray(dense[:, :, seq_len:]), jnp.asarray(valid), sinks


def _topk_inputs(batch, heads, seq_len, head_dim, window, n_entries, k_sel, dtype, use_sinks, seed=0):
    """Implicit-mask inputs plus per-query entry_topk (with repeats & -1 padding) and dense bias."""
    q, kv, _, _, valid, _ = _implicit_inputs(batch, heads, seq_len, head_dim, window, n_entries, dtype, True, seed)
    rng = np.random.default_rng(seed + 200)
    ids = rng.integers(0, n_entries, size=(batch, seq_len, k_sel)).astype(np.int32)
    if k_sel >= 2:
        ids[:, :, -1] = ids[:, :, 0]  # repeat must count once
    ids[rng.random((batch, seq_len, k_sel)) < 0.25] = -1
    ids[:, 0, :] = -1  # all-invalid row exercise
    opened = np.zeros((batch, seq_len, n_entries), dtype=bool)
    for b in range(batch):
        for i in range(seq_len):
            sel = ids[b, i][ids[b, i] >= 0]
            opened[b, i, sel] = True
    qi, ki = np.arange(seq_len)[:, None], np.arange(seq_len)[None, :]
    tok_ok = ((ki <= qi) & (ki > qi - window))[None] & np.asarray(valid)[:, None, :]
    dense = np.concatenate(
        [np.where(tok_ok, 0.0, _MASK_MIN), np.where(opened, 0.0, _MASK_MIN)],
        axis=2,
    ).astype(np.float32)
    sinks = jnp.asarray(rng.standard_normal((heads,)) * 0.5, jnp.float32) if use_sinks else None
    return q, kv, jnp.asarray(dense), jnp.asarray(ids), valid, sinks


def _tol_for_dtype(dtype, *, is_bwd: bool = False) -> float:
    if dtype == jnp.bfloat16:
        return 4e-2 if is_bwd else 2e-2
    if dtype == jnp.float16:
        return 2e-2 if is_bwd else 8e-3
    return 5e-3 if is_bwd else 2e-3


def test_compressed_window_attention_registry_and_signatures():
    """TileLang registration exists and matches the canonical XLA/Pallas signature."""
    assert _tl("compressed_window_attention") is not None
    assert _xla("compressed_window_attention") is not None
    assert kernel_registry.get("compressed_window_attention", platform=Platform.TILELANG, backend=Backend.GPU)
    assert kernel_registry.validate_signatures("compressed_window_attention")


@pytest.mark.parametrize(
    ("batch", "heads", "q_len", "head_dim", "kv_len"),
    [
        (2, 4, 16, 32, 40),
        (1, 4, 17, 128, 300),
        (2, 16, 8, 512, 132),
        (1, 16, 128, 512, 192),
        (1, 8, 64, 576, 96),
    ],
)
@pytest.mark.parametrize("use_sinks", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_compressed_window_attention_dense_fwd_bwd(batch, heads, q_len, head_dim, kv_len, use_sinks, dtype):
    """Dense forward and full (dQ, dKV, dBias, dSink) backward match XLA across dtypes & D=512/576."""
    if head_dim == 576 and dtype == jnp.float32:
        pytest.skip("fp32 576 covered by bf16/fp16; keep test suite runtime tight")
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    q, kv, bias, sinks = _dense_inputs(batch, heads, q_len, head_dim, kv_len, dtype, use_sinks, seed=11)
    scale = head_dim**-0.5

    out_tl = jax.jit(lambda a, b, c, d: tl(a, b, c, d, softmax_scale=scale))(q, kv, bias, sinks)
    out_xla = xla(q, kv, bias, sinks, softmax_scale=scale)
    assert out_tl.shape == out_xla.shape
    assert out_tl.dtype == out_xla.dtype
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < _tol_for_dtype(dtype)

    rng = np.random.default_rng(12)
    cot = jnp.asarray(rng.standard_normal(q.shape) * 0.25, dtype)

    if use_sinks:

        def loss_tl(qq, kk, bb, ss):
            return jnp.sum(tl(qq, kk, bb, ss, softmax_scale=scale).astype(jnp.float32) * cot.astype(jnp.float32))

        def loss_xla(qq, kk, bb, ss):
            return jnp.sum(xla(qq, kk, bb, ss, softmax_scale=scale).astype(jnp.float32) * cot.astype(jnp.float32))

        g_tl = jax.jit(jax.grad(loss_tl, argnums=(0, 1, 2, 3)))(q, kv, bias, sinks)
        g_xla = jax.grad(loss_xla, argnums=(0, 1, 2, 3))(q, kv, bias, sinks)
    else:

        def loss_tl(qq, kk, bb):
            return jnp.sum(tl(qq, kk, bb, None, softmax_scale=scale).astype(jnp.float32) * cot.astype(jnp.float32))

        def loss_xla(qq, kk, bb):
            return jnp.sum(xla(qq, kk, bb, None, softmax_scale=scale).astype(jnp.float32) * cot.astype(jnp.float32))

        g_tl = jax.jit(jax.grad(loss_tl, argnums=(0, 1, 2)))(q, kv, bias)
        g_xla = jax.grad(loss_xla, argnums=(0, 1, 2))(q, kv, bias)

    tol_bwd = _tol_for_dtype(dtype, is_bwd=True)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert a.shape == b.shape
        assert jnp.isfinite(a).all()
        scale_ref = max(float(jnp.abs(b.astype(jnp.float32)).max()), 1.0)
        assert _max_abs(a, b) < tol_bwd * scale_ref


@pytest.mark.parametrize(("seq_len", "n_entries", "window"), [(256, 16, 64), (515, 17, 32), (256, 0, 64)])
@pytest.mark.parametrize("use_sinks", [True, False])
def test_compressed_window_attention_band_skip_fwd_bwd(seq_len, n_entries, window, use_sinks):
    """Band-skipped dense forward + backward (including zeroed skipped dBias) match dense XLA."""
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    batch, heads, head_dim = 2, 8, 512
    q, kv, bias, sinks = _sliding_inputs(
        batch, heads, seq_len, head_dim, window, n_entries, jnp.bfloat16, use_sinks, seed=21
    )
    scale = head_dim**-0.5

    out_tl = tl(q, kv, bias, sinks, softmax_scale=scale, window=window, token_kv_len=seq_len)
    out_xla = xla(q, kv, bias, sinks, softmax_scale=scale)
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < 2.5e-2

    cot = jnp.asarray(np.random.default_rng(22).standard_normal(q.shape) * 0.25, jnp.bfloat16)
    args = (q, kv, bias, sinks) if use_sinks else (q, kv, bias)
    argnums = tuple(range(len(args)))

    def _loss(fn, extra, *a):
        s_arg = a[3] if use_sinks else None
        return jnp.sum(fn(a[0], a[1], a[2], s_arg, softmax_scale=scale, **extra).astype(jnp.float32) * cot)

    g_tl = jax.grad(lambda *a: _loss(tl, dict(window=window, token_kv_len=seq_len), *a), argnums=argnums)(*args)
    g_xla = jax.grad(lambda *a: _loss(xla, {}, *a), argnums=argnums)(*args)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert jnp.isfinite(a).all()
        scale_ref = max(float(jnp.abs(b.astype(jnp.float32)).max()), 1.0)
        assert _max_abs(a, b) < 5e-2 * scale_ref


def test_compressed_window_attention_causal_skip_fwd_bwd():
    """Causal tile-skipping dense forward + backward matches dense XLA."""
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    batch, heads, seq_len, head_dim = 2, 8, 256, 128
    q, kv, bias, sinks = _sliding_inputs(
        batch, heads, seq_len, head_dim, window=seq_len, n_entries=0, dtype=jnp.bfloat16, use_sinks=True, seed=31
    )
    scale = head_dim**-0.5
    out_tl = tl(q, kv, bias, sinks, softmax_scale=scale, causal=True)
    out_xla = xla(q, kv, bias, sinks, softmax_scale=scale)
    assert _max_abs(out_tl, out_xla) < 2e-2

    cot = jnp.asarray(np.random.default_rng(32).standard_normal(q.shape) * 0.25, jnp.bfloat16)
    g_tl = jax.grad(
        lambda qq, kk, bb, ss: jnp.sum(tl(qq, kk, bb, ss, softmax_scale=scale, causal=True).astype(jnp.float32) * cot),
        argnums=(0, 1, 2, 3),
    )(q, kv, bias, sinks)
    g_xla = jax.grad(
        lambda qq, kk, bb, ss: jnp.sum(xla(qq, kk, bb, ss, softmax_scale=scale).astype(jnp.float32) * cot),
        argnums=(0, 1, 2, 3),
    )(q, kv, bias, sinks)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert jnp.isfinite(a).all()
        scale_ref = max(float(jnp.abs(b.astype(jnp.float32)).max()), 1.0)
        assert _max_abs(a, b) < 4e-2 * scale_ref


@pytest.mark.parametrize("use_sinks", [True, False])
def test_compressed_window_attention_fully_masked_rows(use_sinks):
    """Fully masked MASK_MIN rows match XLA (zero with sink; uniform KV average without sink)."""
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    q, kv, bias, sinks = _dense_inputs(1, 4, 71, 128, 100, jnp.float32, use_sinks, seed=41)
    kv = kv + jnp.linspace(0.5, 2.0, 100, dtype=jnp.float32)[None, :, None]
    bias = bias.at[:, jnp.asarray([0, 31, 63, 70]), :].set(_MASK_MIN)
    scale = 128**-0.5

    out_tl = tl(q, kv, bias, sinks, softmax_scale=scale)
    out_xla = xla(q, kv, bias, sinks, softmax_scale=scale)
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < 3e-3

    cot = jnp.asarray(np.random.default_rng(42).standard_normal(q.shape) * 0.25, jnp.float32)
    args = (q, kv, bias, sinks) if use_sinks else (q, kv, bias)
    argnums = tuple(range(len(args)))

    def _loss(fn, *a):
        return jnp.sum(fn(a[0], a[1], a[2], a[3] if use_sinks else None, softmax_scale=scale) * cot)

    g_tl = jax.grad(lambda *a: _loss(tl, *a), argnums=argnums)(*args)
    g_xla = jax.grad(lambda *a: _loss(xla, *a), argnums=argnums)(*args)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert jnp.isfinite(a).all()
        scale_ref = max(float(jnp.abs(b).max()), 1.0)
        assert _max_abs(a, b) < 5e-3 * scale_ref


@pytest.mark.parametrize(("seq_len", "n_entries", "window"), [(256, 16, 64), (515, 17, 32), (256, 0, 64)])
@pytest.mark.parametrize("use_sinks", [True, False])
def test_compressed_window_attention_implicit_token_mask_fwd_bwd(seq_len, n_entries, window, use_sinks):
    """Implicit token_valid mode (bool & float32) matches dense XLA in forward & backward."""
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    batch, heads, head_dim = 2, 8, 512
    q, kv, dense, entry_bias, valid, sinks = _implicit_inputs(
        batch, heads, seq_len, head_dim, window, n_entries, jnp.bfloat16, use_sinks, seed=51
    )
    scale = head_dim**-0.5
    valid_f32 = valid.astype(jnp.float32)

    out_tl = tl(
        q,
        kv,
        entry_bias,
        sinks,
        softmax_scale=scale,
        window=window,
        token_kv_len=seq_len,
        token_valid=valid_f32,
    )
    out_xla = xla(q, kv, dense, sinks, softmax_scale=scale)
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < 2.5e-2

    cot = jnp.asarray(np.random.default_rng(52).standard_normal(q.shape) * 0.25, jnp.bfloat16)
    token_part = dense[:, :, :seq_len]
    args = (q, kv, entry_bias, sinks) if use_sinks else (q, kv, entry_bias)
    argnums = tuple(range(len(args)))

    def _loss_tl(*a):
        out = tl(
            a[0],
            a[1],
            a[2],
            a[3] if use_sinks else None,
            softmax_scale=scale,
            window=window,
            token_kv_len=seq_len,
            token_valid=valid,
        )
        return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_xla(*a):
        full_b = jnp.concatenate([token_part, a[2]], axis=2)
        out = xla(a[0], a[1], full_b, a[3] if use_sinks else None, softmax_scale=scale)
        return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32))

    g_tl = jax.grad(_loss_tl, argnums=argnums)(*args)
    g_xla = jax.grad(_loss_xla, argnums=argnums)(*args)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert a.shape == b.shape
        assert jnp.isfinite(a).all()
        if a.size:
            scale_ref = max(float(jnp.abs(b.astype(jnp.float32)).max()), 1.0)
            assert _max_abs(a, b) < 5e-2 * scale_ref


@pytest.mark.parametrize(
    ("seq_len", "n_entries", "k_sel", "head_dim", "dtype"),
    [
        (256, 128, 32, 512, jnp.bfloat16),
        (515, 17, 8, 128, jnp.float32),
        (128, 64, 16, 128, jnp.float16),
    ],
)
@pytest.mark.parametrize("use_sinks", [True, False])
def test_compressed_window_attention_sparse_entry_topk_fwd_bwd(seq_len, n_entries, k_sel, head_dim, dtype, use_sinks):
    """Sparse O(Q * (window + K)) entry_topk forward & zero-atomic CSR backward match dense XLA."""
    tl, xla = _tl("compressed_window_attention"), _xla("compressed_window_attention")
    batch, heads, window = 2, 16, 64
    q, kv, dense, ids, valid, sinks = _topk_inputs(
        batch, heads, seq_len, head_dim, window, n_entries, k_sel, dtype, use_sinks, seed=61
    )
    scale = head_dim**-0.5
    empty_bias = jnp.zeros((batch, seq_len, 0), jnp.float32)
    topk_kw = dict(softmax_scale=scale, window=window, token_kv_len=seq_len, token_valid=valid, entry_topk=ids)

    out_tl = jax.jit(lambda a, b, c, d: tl(a, b, c, d, **topk_kw))(q, kv, empty_bias, sinks)
    out_xla = xla(q, kv, dense, sinks, softmax_scale=scale)
    assert out_tl.shape == out_xla.shape
    assert out_tl.dtype == out_xla.dtype
    assert jnp.isfinite(out_tl).all()
    assert _max_abs(out_tl, out_xla) < _tol_for_dtype(dtype)

    cot = jnp.asarray(np.random.default_rng(62).standard_normal(q.shape) * 0.25, dtype)
    args = (q, kv, sinks) if use_sinks else (q, kv)
    argnums = tuple(range(len(args)))

    def _loss_tl(*a):
        s_arg = a[2] if use_sinks else None
        return jnp.sum(tl(a[0], a[1], empty_bias, s_arg, **topk_kw).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_xla(*a):
        s_arg = a[2] if use_sinks else None
        return jnp.sum(xla(a[0], a[1], dense, s_arg, softmax_scale=scale).astype(jnp.float32) * cot.astype(jnp.float32))

    g_tl = jax.jit(jax.grad(_loss_tl, argnums=argnums))(*args)
    g_xla = jax.grad(_loss_xla, argnums=argnums)(*args)
    tol_bwd = _tol_for_dtype(dtype, is_bwd=True)
    for a, b in zip(g_tl, g_xla, strict=True):
        assert a.shape == b.shape
        assert jnp.isfinite(a).all()
        scale_ref = max(float(jnp.abs(b.astype(jnp.float32)).max()), 1.0)
        assert _max_abs(a, b) < tol_bwd * scale_ref


def test_compressed_window_attention_module_op_gpu_default():
    """Module-level compressed_window_attention defaults to TileLang on NVIDIA GPU for dense & sparse modes."""
    from ejkernel.modules import compressed_window_attention as cwa_op
    from ejkernel.modules.operations.compressed_window_attention import CompressedWindowAttention

    op = CompressedWindowAttention()
    resolved_impl = op.get_impl(op.heuristic_cfg(None))
    assert resolved_impl is _tl("compressed_window_attention")

    batch, heads, seq_len, head_dim, window, n_entries, k_sel = 1, 16, 128, 512, 64, 64, 16
    q, kv, dense, ids, valid, sinks = _topk_inputs(
        batch, heads, seq_len, head_dim, window, n_entries, k_sel, jnp.bfloat16, True, seed=71
    )
    scale = head_dim**-0.5
    empty_bias = jnp.zeros((batch, seq_len, 0), jnp.float32)

    out_auto = cwa_op(
        q,
        kv,
        empty_bias,
        sinks,
        softmax_scale=scale,
        window=window,
        token_kv_len=seq_len,
        token_valid=valid,
        entry_topk=ids,
    )
    out_xla = cwa_op(q, kv, dense, sinks, softmax_scale=scale, platform="xla")
    assert jnp.isfinite(out_auto).all()
    assert _max_abs(out_auto, out_xla) < 2.5e-2


def test_compressed_window_attention_backward_reference_raises():
    """Explicit TileLang call with backward='reference' (forward-mode JVP) raises EjkernelRuntimeError."""
    tl = _tl("compressed_window_attention")
    q, kv, bias, sinks = _dense_inputs(1, 4, 16, 32, 32, jnp.float16, True, seed=81)
    with pytest.raises(EjkernelRuntimeError, match="backward='reference'"):
        tl(q, kv, bias, sinks, backward="reference")
