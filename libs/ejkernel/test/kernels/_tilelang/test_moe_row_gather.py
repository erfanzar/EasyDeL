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

"""TileLang GPU parity & gradient tests for ``moe_row_gather`` and ``moe_row_gather_sum``."""

from __future__ import annotations

import warnings
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations import (
    moe_row_gather,
    moe_row_gather_sum,
    row_gather_sum_unsupported_reason,
    row_gather_unsupported_reason,
)

from ._helpers import _SEED, _max_abs, _randn, _tl, _xla

import_module("ejkernel.kernels._xla.moe_row_gather")
import_module("ejkernel.kernels._tilelang.moe_row_gather")


def _rel_err(a, b) -> float:
    a64 = np.asarray(jnp.asarray(a, jnp.float32), np.float64)
    b64 = np.asarray(jnp.asarray(b, jnp.float32), np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-30))


def test_moe_row_gather_registry_signatures_and_eligibility():
    for name in ("moe_row_gather", "moe_row_gather_sum"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert kernel_registry.validate_signatures(name)
        assert kernel_registry.get(name, platform=Platform.XLA, backend=Backend.ANY) is not None
        assert kernel_registry.get(name, platform=Platform.TILELANG, backend=Backend.GPU) is not None

    assert _tl("moe_row_gather") is not None
    assert _tl("moe_row_gather_sum") is not None

    # Standard GPU shapes are supported; malformed shapes/dtypes report clear reasons.
    x_ok = jax.ShapeDtypeStruct((128, 2688), jnp.bfloat16)
    idx_ok = jax.ShapeDtypeStruct((768,), jnp.int32)
    assert row_gather_unsupported_reason(x_ok, idx_ok) is None
    assert (
        row_gather_unsupported_reason(
            x_ok,
            idx_ok,
            jax.ShapeDtypeStruct((768,), jnp.float32),
            jax.ShapeDtypeStruct((768, 2688), jnp.bfloat16),
        )
        is None
    )
    assert row_gather_unsupported_reason(jax.ShapeDtypeStruct((128,), jnp.bfloat16), idx_ok) is not None
    assert row_gather_unsupported_reason(jax.ShapeDtypeStruct((128, 16), jnp.int32), idx_ok) is not None

    y_ok = jax.ShapeDtypeStruct((768, 2688), jnp.bfloat16)
    idx2_ok = jax.ShapeDtypeStruct((128, 6), jnp.int32)
    w_ok = jax.ShapeDtypeStruct((128, 6), jnp.float32)
    assert row_gather_sum_unsupported_reason(y_ok, idx2_ok, w_ok, jnp.bfloat16, skip_negative=True) is None
    assert row_gather_sum_unsupported_reason(y_ok, jax.ShapeDtypeStruct((128, 0), jnp.int32), w_ok) is not None


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("hidden", [13, 16, 128, 2688])
@pytest.mark.parametrize("src_rows,rows", [(16, 96), (128, 768), (512, 8192)])
def test_moe_row_gather_plain_and_clamping_parity(dtype, hidden, src_rows, rows):
    """Plain row gather matches XLA bit-for-bit, including OOB clamping across decode & large shapes."""
    rng = np.random.default_rng(_SEED + hidden + rows)
    x = jnp.asarray(rng.standard_normal((src_rows, hidden)), jnp.float32).astype(dtype)
    idx_np = rng.integers(0, src_rows, size=(rows,), dtype=np.int32)
    idx_np[0] = -7
    idx_np[1] = src_rows + 5
    idx = jnp.asarray(idx_np, jnp.int32)

    tl, xla = _tl("moe_row_gather"), _xla("moe_row_gather")
    out_tl, dot_tl = jax.jit(lambda a, i: tl(a, i))(x, idx)
    out_xla, dot_xla = jax.jit(lambda a, i: xla(a, i))(x, idx)

    assert dot_tl is None and dot_xla is None
    assert out_tl.shape == (rows, hidden) and out_tl.dtype == dtype
    assert jnp.array_equal(out_tl, out_xla)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("hidden", [13, 37, 256, 2688])
@pytest.mark.parametrize("use_scale", [False, True])
@pytest.mark.parametrize("use_dot", [False, True])
@pytest.mark.parametrize("out_dtype", [None, jnp.float32])
def test_moe_row_gather_scale_dot_and_out_dtype_parity(dtype, hidden, use_scale, use_dot, out_dtype):
    """Fused scale, single-pass row dot product, and out_dtype cast match XLA."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 100 + hidden), 3)
    src_rows, rows = 64, 384
    x = _randn(k0, (src_rows, hidden), dtype=dtype, scale=0.8)
    idx = jax.random.randint(k1, (rows,), -2, src_rows + 2, dtype=jnp.int32)
    scale = _randn(k2, (rows,), dtype=jnp.float32, scale=1.2) if use_scale else None
    dot_with = _randn(k2, (rows, hidden), dtype=dtype, scale=0.7) if use_dot else None

    tl, xla = _tl("moe_row_gather"), _xla("moe_row_gather")
    out_tl, dot_tl = jax.jit(lambda a, i, s, d: tl(a, i, s, d, out_dtype))(x, idx, scale, dot_with)
    out_xla, dot_xla = jax.jit(lambda a, i, s, d: xla(a, i, s, d, out_dtype))(x, idx, scale, dot_with)

    expected_dtype = jnp.dtype(out_dtype or dtype)
    assert out_tl.shape == (rows, hidden) and out_tl.dtype == expected_dtype
    if not use_scale and out_dtype is None:
        assert jnp.array_equal(out_tl, out_xla)
    elif expected_dtype == jnp.float32:
        assert _max_abs(out_tl, out_xla) <= 1e-5
    else:
        ulp = 2.0**-7 if expected_dtype == jnp.bfloat16 else 2.0**-10
        got = np.asarray(out_tl.astype(jnp.float32), np.float64)
        ref = np.asarray(out_xla.astype(jnp.float32), np.float64)
        assert np.all(np.abs(got - ref) <= ulp * np.abs(ref) + 1e-5)

    if use_dot:
        assert dot_tl is not None and dot_xla is not None
        assert dot_tl.shape == (rows,) and dot_tl.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(dot_tl))
        assert _rel_err(dot_tl, dot_xla) < 1e-4
    else:
        assert dot_tl is None


def test_moe_row_gather_int8_out_and_mixed_dot_dtype():
    """Verify int8 code output cast and mixed fp32 x + bf16 dot_with (replicated EP combine backward)."""
    rng = np.random.default_rng(_SEED + 222)
    tl, xla = _tl("moe_row_gather"), _xla("moe_row_gather")

    # 1) Integer-valued bf16 rows cast to int8 on both aligned and odd hidden sizes.
    for hidden in (37, 256, 2688):
        x_codes = jnp.asarray(rng.integers(-120, 120, size=(32, hidden)), jnp.int32).astype(jnp.bfloat16)
        idx = jnp.asarray(rng.integers(0, 32, size=(96,)), jnp.int32)
        out_tl, dot_tl = jax.jit(lambda a, i: tl(a, i, out_dtype=jnp.int8))(x_codes, idx)
        out_xla, _ = jax.jit(lambda a, i: xla(a, i, out_dtype=jnp.int8))(x_codes, idx)
        assert dot_tl is None and out_tl.dtype == jnp.int8
        assert jnp.array_equal(out_tl, out_xla)

    # 2) Mixed fp32 source with bf16 dot_with.
    x_f32 = jnp.asarray(rng.standard_normal((32, 2688)), jnp.float32)
    dw_bf16 = jnp.asarray(rng.standard_normal((192, 2688)), jnp.float32).astype(jnp.bfloat16)
    idx = jnp.asarray(rng.integers(0, 32, size=(192,)), jnp.int32)
    scale = jnp.asarray(rng.uniform(0.1, 1.5, size=(192,)), jnp.float32)
    out_tl, dot_tl = jax.jit(lambda a, i, s, d: tl(a, i, s, d, jnp.bfloat16))(x_f32, idx, scale, dw_bf16)
    out_xla, dot_xla = jax.jit(lambda a, i, s, d: xla(a, i, s, d, jnp.bfloat16))(x_f32, idx, scale, dw_bf16)
    assert out_tl.dtype == jnp.bfloat16 and dot_tl.dtype == jnp.float32
    assert _max_abs(out_tl, out_xla) <= 2e-2
    assert _rel_err(dot_tl, dot_xla) < 1e-4


@pytest.mark.parametrize("hidden", [37, 256, 2688])
@pytest.mark.parametrize("valid_n", [0, 1, 19, 128, 256])
@pytest.mark.parametrize("use_dot", [False, True])
def test_moe_row_gather_valid_rows_and_nan_isolation(hidden, valid_n, use_dot):
    """Prefix-bounded gather isolates NaN tails in ``x[valid_rows:]`` and matches XLA on ``[:valid_rows]``."""
    rng = np.random.default_rng(_SEED + 300 + hidden + valid_n)
    rows = 256
    x_np = rng.standard_normal((rows, hidden)).astype(np.float32)
    if valid_n < rows:
        x_np[valid_n:] = np.nan
    x = jnp.asarray(x_np, jnp.float32).astype(jnp.bfloat16)

    perm_head = rng.permutation(valid_n).astype(np.int32) if valid_n > 0 else np.empty((0,), dtype=np.int32)
    idx = jnp.asarray(np.concatenate([perm_head, np.arange(valid_n, rows, dtype=np.int32)]), jnp.int32)
    vr = jnp.asarray(valid_n, jnp.int32)
    dw = None
    if use_dot:
        dw_np = rng.standard_normal((rows, hidden)).astype(np.float32)
        if valid_n < rows:
            dw_np[valid_n:] = np.nan
        dw = jnp.asarray(dw_np, jnp.float32).astype(jnp.bfloat16)

    tl, xla = _tl("moe_row_gather"), _xla("moe_row_gather")
    out_tl, dot_tl = jax.jit(lambda a, i, d, v: tl(a, i, None, d, None, v))(x, idx, dw, vr)
    out_xla, dot_xla = jax.jit(lambda a, i, d, v: xla(a, i, None, d, None, v))(x, idx, dw, vr)

    assert out_tl.shape == (rows, hidden) and out_tl.dtype == jnp.bfloat16
    if valid_n > 0:
        assert jnp.all(jnp.isfinite(out_tl[:valid_n].astype(jnp.float32)))
        assert jnp.array_equal(out_tl[:valid_n], out_xla[:valid_n])
        if use_dot:
            assert dot_tl is not None and dot_xla is not None
            assert jnp.all(jnp.isfinite(dot_tl[:valid_n]))
            assert _rel_err(dot_tl[:valid_n], dot_xla[:valid_n]) < 1e-4


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("out_dtype", [None, jnp.float32])
@pytest.mark.parametrize("k", [1, 2, 6, 8])
@pytest.mark.parametrize("hidden", [13, 37, 256, 2688])
@pytest.mark.parametrize("tokens", [16, 128, 2048])
def test_moe_row_gather_sum_parity(dtype, out_dtype, k, hidden, tokens):
    """Fused weighted gather-sum matches XLA across dtypes, k=1..8, odd/aligned hidden, and decode/large tokens."""
    rng = np.random.default_rng(_SEED + 500 + hidden + tokens + k)
    src_rows = tokens * k
    y = jnp.asarray(rng.standard_normal((src_rows, hidden)), jnp.float32).astype(dtype)
    idx_np = rng.integers(0, src_rows, size=(tokens, k), dtype=np.int32)
    idx_np[0, 0] = -3
    idx_np[-1, -1] = src_rows + 4
    idx = jnp.asarray(idx_np, jnp.int32)
    w = jnp.asarray(rng.uniform(-0.5, 1.5, size=(tokens, k)), jnp.float32)

    tl, xla = _tl("moe_row_gather_sum"), _xla("moe_row_gather_sum")
    out_tl = jax.jit(lambda a, i, ww: tl(a, i, ww, out_dtype, False))(y, idx, w)
    out_xla = jax.jit(lambda a, i, ww: xla(a, i, ww, out_dtype, False))(y, idx, w)

    expected_dtype = jnp.dtype(out_dtype or dtype)
    assert out_tl.shape == (tokens, hidden) and out_tl.dtype == expected_dtype
    assert jnp.all(jnp.isfinite(out_tl.astype(jnp.float32)))
    if expected_dtype == jnp.float32:
        assert _max_abs(out_tl, out_xla) <= 1e-5
    else:
        # Two independently rounded fp32->bf16/fp16 reductions can straddle a midpoint by 1 ULP,
        # while staying within 0.5 ULP of the exact float64 sum.
        got = np.asarray(out_tl.astype(jnp.float32), np.float64)
        ref_xla = np.asarray(out_xla.astype(jnp.float32), np.float64)
        ulp = 2.0**-7 if expected_dtype == jnp.bfloat16 else 2.0**-10
        assert np.all(np.abs(got - ref_xla) <= ulp * np.abs(ref_xla) + 1e-5)
        y_f64 = np.asarray(y.astype(jnp.float32), np.float64)
        w_f64 = np.asarray(w, np.float64)
        idx_clip = np.clip(idx_np, 0, src_rows - 1)
        ref_f64 = np.zeros((tokens, hidden), dtype=np.float64)
        for j in range(k):
            ref_f64 += y_f64[idx_clip[:, j]] * w_f64[:, j : j + 1]
        assert np.all(np.abs(got - ref_f64) <= (0.5 * ulp) * np.abs(ref_f64) + 1e-5)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("hidden", [13, 256, 2688])
@pytest.mark.parametrize("k", [2, 6, 8])
def test_moe_row_gather_sum_skip_negative_ignores_nan_row0(dtype, hidden, k):
    """Negative indices under ``skip_negative=True`` contribute exact zero without reading NaN row 0."""
    rng = np.random.default_rng(_SEED + 700 + hidden + k)
    tokens = 128
    src_rows = tokens * k
    y_np = rng.standard_normal((src_rows, hidden)).astype(np.float32)
    y_np[0] = np.nan
    y = jnp.asarray(y_np, jnp.float32).astype(dtype)

    idx_np = rng.integers(1, src_rows, size=(tokens, k), dtype=np.int32)
    dead = rng.uniform(size=(tokens, k)) < 0.65
    dead[0, :] = True  # all-dead token must be exact zero
    dead[1, :] = False  # all-live token
    idx_np = np.where(dead, -1, idx_np).astype(np.int32)
    w_np = rng.uniform(0.1, 1.0, size=(tokens, k)).astype(np.float32)

    idx = jnp.asarray(idx_np, jnp.int32)
    w = jnp.asarray(w_np, jnp.float32)

    tl, xla = _tl("moe_row_gather_sum"), _xla("moe_row_gather_sum")
    out_tl = jax.jit(lambda a, i, ww: tl(a, i, ww, jnp.float32, True))(y, idx, w)
    out_xla = jax.jit(lambda a, i, ww: xla(a, i, ww, jnp.float32, True))(y, idx, w)

    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.all(out_tl[0] == 0.0)
    assert _max_abs(out_tl, out_xla) <= 1e-5


@pytest.mark.parametrize("hidden", [2048, 2304, 2560, 2688, 3072])
@pytest.mark.parametrize("k", [5, 6, 8, 10])
def test_moe_row_gather_sum_skip_negative_large_tokens_and_boundary_nans(hidden, k):
    """Full-row multi-tile (BV=128/160/192, HT=2, PRELOAD_K) skip_negative isolates NaN at row 0 & last row."""
    rng = np.random.default_rng(_SEED + 777 + hidden + k)
    tokens = 1024  # triggers full-row HT=2, rpc=2, PAIR_K + PRELOAD_K path
    src_rows = tokens * k
    y_np = rng.standard_normal((src_rows, hidden)).astype(np.float32)
    y_np[0] = np.nan
    y_np[-1] = np.nan
    y = jnp.asarray(y_np, jnp.float32).astype(jnp.bfloat16)

    # Live indices strictly inside [1, src_rows - 1) so only an unguarded clamp/load can touch NaNs.
    idx_np = rng.integers(1, src_rows - 1, size=(tokens, k), dtype=np.int32)
    dead = rng.uniform(size=(tokens, k)) < 0.45
    dead[0, :] = True  # all-dead token must output exact 0.0
    dead[1, :] = False  # all-live token
    neg_sentinels = np.where((np.arange(k)[None, :] % 2) == 0, -1, -7).astype(np.int32)
    idx_np = np.where(dead, neg_sentinels, idx_np).astype(np.int32)
    idx_np[2, 0] = -1024
    w_np = rng.uniform(0.1, 1.0, size=(tokens, k)).astype(np.float32)

    idx = jnp.asarray(idx_np, jnp.int32)
    w = jnp.asarray(w_np, jnp.float32)

    tl, xla = _tl("moe_row_gather_sum"), _xla("moe_row_gather_sum")
    out_tl = jax.jit(lambda a, i, ww: tl(a, i, ww, jnp.bfloat16, True))(y, idx, w)
    out_xla = jax.jit(lambda a, i, ww: xla(a, i, ww, jnp.bfloat16, True))(y, idx, w)

    assert out_tl.shape == (tokens, hidden) and out_tl.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(out_tl.astype(jnp.float32)))
    assert jnp.all(out_tl[0] == 0.0)
    got = np.asarray(out_tl.astype(jnp.float32), np.float64)
    ref = np.asarray(out_xla.astype(jnp.float32), np.float64)
    ulp = 2.0**-7
    assert np.all(np.abs(got - ref) <= ulp * np.abs(ref) + 1e-5)


def test_moe_row_gather_public_ops_and_empty_inputs():
    """Public module ops dispatch cleanly on auto/tilelang/xla and handle 0-row / 0-token inputs."""
    rng = np.random.default_rng(_SEED + 900)
    src_rows, tokens, k, hidden = 96, 16, 6, 2688
    x = jnp.asarray(rng.standard_normal((src_rows, hidden)), jnp.float32).astype(jnp.bfloat16)
    idx1 = jnp.asarray(rng.integers(0, src_rows, size=(tokens * k,)), jnp.int32)
    idx2 = jnp.asarray(rng.integers(0, src_rows, size=(tokens, k)), jnp.int32)
    w = jnp.asarray(rng.uniform(0.1, 1.0, size=(tokens, k)), jnp.float32)

    g_auto, _ = jax.jit(lambda a, i: moe_row_gather(a, i))(x, idx1)
    g_tl, _ = moe_row_gather(x, idx1, platform="tilelang")
    g_xla, _ = moe_row_gather(x, idx1, platform="xla")
    assert jnp.array_equal(g_auto, g_xla)
    assert jnp.array_equal(g_tl, g_xla)

    s_auto = jax.jit(lambda a, i, ww: moe_row_gather_sum(a, i, ww))(x, idx2, w)
    s_tl = moe_row_gather_sum(x, idx2, w, platform="tilelang")
    s_xla = moe_row_gather_sum(x, idx2, w, platform="xla")
    assert _max_abs(s_auto, s_xla) <= 2.5e-2
    assert _max_abs(s_tl, s_xla) <= 2.5e-2

    # Empty 0-row / 0-token inputs
    empty_idx1 = jnp.empty((0,), dtype=jnp.int32)
    empty_dw = jnp.empty((0, hidden), dtype=jnp.bfloat16)
    eo, ed = moe_row_gather(x, empty_idx1, dot_with=empty_dw, platform="tilelang")
    assert eo.shape == (0, hidden) and eo.dtype == jnp.bfloat16
    assert ed is not None and ed.shape == (0,) and ed.dtype == jnp.float32

    empty_idx2 = jnp.empty((0, k), dtype=jnp.int32)
    empty_w = jnp.empty((0, k), dtype=jnp.float32)
    es = moe_row_gather_sum(x, empty_idx2, empty_w, platform="tilelang")
    assert es.shape == (0, hidden) and es.dtype == jnp.bfloat16


@pytest.mark.parametrize("tokens", [16, 128])
@pytest.mark.parametrize("hidden", [128, 2688])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_easydel_kernel_repeat_sort_and_unsort_combine_grad_parity(tokens, hidden, dtype):
    """EasyDeL ``kernel_repeat_sort_activations``, ``kernel_unsort_combine``, ``permute``, and ``unpermute``
    match XLA forward values and ``jax.grad`` gradients end-to-end on GPU."""
    cu = pytest.importorskip("easydel.layers.moe._communication_utils")

    rng = np.random.default_rng(_SEED + 1100 + tokens + hidden)
    k, experts = 6, 128
    x = jnp.asarray(rng.standard_normal((1, tokens, hidden)), jnp.float32).astype(dtype)
    logits = jnp.asarray(rng.standard_normal((tokens, experts)), jnp.float32)
    ct = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.float32)

    assert cu.row_gather_dispatch_unsupported_reason(x[0], k) is None
    assert (
        cu.row_gather_combine_unsupported_reason(
            jax.ShapeDtypeStruct((tokens * k, hidden), dtype),
            jax.ShapeDtypeStruct((tokens, k), jnp.float32),
            dtype,
        )
        is None
    )

    def moe_fn(a, lg, flag):
        xs, sorted_sel, weights, _gs, sorted_experts = cu.permute(
            a,
            lg,
            num_experts_per_tok=k,
            num_experts=experts,
            dtype=dtype,
            row_gather_kernel=flag,
        )
        factor = 1.0 + sorted_experts.astype(jnp.float32)[:, None] / float(experts)
        y = (xs.astype(jnp.float32) * factor).astype(dtype)
        out = cu.unpermute(
            y,
            sorted_sel,
            weights,
            1,
            tokens,
            num_experts_per_tok=k,
            dtype=dtype,
            row_gather_kernel=flag,
        )
        return out[0]

    def loss_fn(flag):
        return lambda a, lg: jnp.sum(moe_fn(a, lg, flag).astype(jnp.float32) * ct)

    out_xla = jax.jit(lambda a, lg: moe_fn(a, lg, False))(x, logits)
    out_auto = jax.jit(lambda a, lg: moe_fn(a, lg, None))(x, logits)
    out_ker = jax.jit(lambda a, lg: moe_fn(a, lg, True))(x, logits)

    rel_tol = 1e-5 if dtype == jnp.float32 else 5e-3
    assert _rel_err(out_auto, out_xla) < rel_tol
    assert _rel_err(out_ker, out_xla) < rel_tol
    assert jnp.array_equal(out_auto, out_ker)

    gx_xla, gl_xla = jax.jit(jax.grad(loss_fn(False), argnums=(0, 1)))(x, logits)
    gx_auto, gl_auto = jax.jit(jax.grad(loss_fn(None), argnums=(0, 1)))(x, logits)
    gx_ker, gl_ker = jax.jit(jax.grad(loss_fn(True), argnums=(0, 1)))(x, logits)

    assert jnp.all(jnp.isfinite(gx_auto.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(gl_auto.astype(jnp.float32)))
    assert _rel_err(gx_auto, gx_xla) < rel_tol
    assert _rel_err(gl_auto, gl_xla) < rel_tol
    assert jnp.array_equal(gx_auto, gx_ker)
    assert jnp.array_equal(gl_auto, gl_ker)
