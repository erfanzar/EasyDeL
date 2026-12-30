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

# ruff: noqa: E402

"""Blackwell SM100/SM103 CUTLASS CuTe DSL parity, NaN-isolation, cache, and gradient tests for ``moe_row_scatter``."""

from __future__ import annotations

import importlib.util
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_has_cutlass = importlib.util.find_spec("cutlass") is not None
if not _has_cutlass:
    pytest.skip("CUTLASS CuTe DSL not installed", allow_module_level=True)
if jax.devices()[0].platform != "gpu":
    pytest.skip("CuTe moe_row_scatter tests require a GPU backend", allow_module_level=True)

from ejkernel.kernels._cute.moe_row_scatter import (
    _sm100_common as _cute_mrs_common,
)
from ejkernel.kernels._cute.moe_row_scatter import (
    has_blackwell_cute_moe_row_scatter_support,
    moe_row_scatter_cute,
    moe_row_scatter_cute_unsupported_reason,
)
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.moe_row_gather import moe_row_scatter as moe_row_scatter_xla
from ejkernel.modules.operations import moe_row_scatter, row_scatter_unsupported_reason

if not has_blackwell_cute_moe_row_scatter_support():
    pytest.skip("Blackwell SM100/SM103 CuTe DSL support is required for moe_row_scatter tests", allow_module_level=True)

_SEED = 9701


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))


def _rel_l2(a: jax.Array, b: jax.Array) -> float:
    a64 = np.asarray(jnp.asarray(a, jnp.float32), np.float64).ravel()
    b64 = np.asarray(jnp.asarray(b, jnp.float32), np.float64).ravel()
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-30))


def _assert_out_close(got: jax.Array, ref: jax.Array, *, exact: bool) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert bool(jnp.all(jnp.isfinite(got.astype(jnp.float32))))
    if exact:
        assert bool(jnp.array_equal(got, ref)), f"exact mismatch max_abs={_max_abs(got, ref):.3e}"
    elif got.dtype == jnp.float32:
        assert _max_abs(got, ref) <= 2e-5
    else:
        ulp = 2.0**-7 if got.dtype == jnp.bfloat16 else 2.0**-10
        g64 = np.asarray(got.astype(jnp.float32), np.float64)
        r64 = np.asarray(ref.astype(jnp.float32), np.float64)
        assert bool(np.all(np.abs(g64 - r64) <= ulp * np.abs(r64) + 1e-5))


def test_moe_row_scatter_registry_signatures_and_eligibility():
    """Registry validates both XLA and CuTe signatures cleanly and reports clear eligibility reasons."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kernel_registry.validate_signatures("moe_row_scatter")
    assert kernel_registry.get("moe_row_scatter", platform=Platform.XLA, backend=Backend.ANY) is not None
    assert kernel_registry.get("moe_row_scatter", platform=Platform.CUTE, backend=Backend.GPU) is not None

    x_ok = jax.ShapeDtypeStruct((128, 2688), jnp.bfloat16)
    dst_ok = jax.ShapeDtypeStruct((128, 6), jnp.int32)
    sc_ok = jax.ShapeDtypeStruct((128, 6), jnp.float32)
    dw_ok = jax.ShapeDtypeStruct((768, 2688), jnp.bfloat16)
    mask_ok = jax.ShapeDtypeStruct((768,), jnp.bool_)

    assert moe_row_scatter_cute_unsupported_reason(x_ok, dst_ok, 768) is None
    assert moe_row_scatter_cute_unsupported_reason(x_ok, dst_ok, 768, sc_ok, dw_ok, valid_out_mask=mask_ok) is None
    assert row_scatter_unsupported_reason(x_ok, dst_ok, 768, sc_ok, dw_ok) is None

    # Odd H and wide scatter_dot report explicit reasons rather than failing silently.
    dst_16 = jax.ShapeDtypeStruct((16, 6), jnp.int32)
    assert moe_row_scatter_cute_unsupported_reason(jax.ShapeDtypeStruct((16, 37), jnp.bfloat16), dst_16, 96) is not None
    assert (
        moe_row_scatter_cute_unsupported_reason(
            jax.ShapeDtypeStruct((16, 6144), jnp.bfloat16),
            dst_16,
            96,
            dot_with=jax.ShapeDtypeStruct((96, 6144), jnp.bfloat16),
        )
        is not None
    )
    # fp32 scatter_dot supports hv <= 512 (H <= 2048); H=2688 (hv=672) reports unsupported cleanly.
    assert (
        moe_row_scatter_cute_unsupported_reason(
            jax.ShapeDtypeStruct((16, 2048), jnp.float32),
            dst_16,
            96,
            dot_with=jax.ShapeDtypeStruct((96, 2048), jnp.bfloat16),
        )
        is None
    )
    assert (
        moe_row_scatter_cute_unsupported_reason(
            jax.ShapeDtypeStruct((16, 2688), jnp.float32),
            dst_16,
            96,
            dot_with=jax.ShapeDtypeStruct((96, 2688), jnp.bfloat16),
        )
        is not None
    )
    # Wide H=6144 without dot_with IS supported on the flat-grid scatter path.
    assert (
        moe_row_scatter_cute_unsupported_reason(
            jax.ShapeDtypeStruct((16, 6144), jnp.bfloat16),
            dst_16,
            96,
        )
        is None
    )
    assert moe_row_scatter_cute_unsupported_reason(jax.ShapeDtypeStruct((128,), jnp.bfloat16), dst_ok, 768) is not None
    assert moe_row_scatter_cute_unsupported_reason(jax.ShapeDtypeStruct((128, 16), jnp.int32), dst_ok, 768) is not None


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("hidden", [16, 2048, 2304, 2560, 2688, 6144])
@pytest.mark.parametrize("k", [1, 2, 6, 8, 10])
def test_moe_row_scatter_bijective_exact_parity(dtype, hidden, k):
    """Bijective token-stationary scatter matches XLA bit-for-bit across all 5 model widths and dtypes."""
    rng = np.random.default_rng(_SEED + hidden + k + (0 if dtype == jnp.bfloat16 else 17))
    tokens = 257 if hidden <= 2688 else 65
    n_out = tokens * k
    x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.7, jnp.float32).astype(dtype)
    dst = jnp.asarray(rng.permutation(n_out).astype(np.int32).reshape((tokens, k)), jnp.int32)

    out_ct, dot_ct = jax.jit(lambda a, d: moe_row_scatter_cute(a, d, n_out))(x, dst)
    out_xla, dot_xla = jax.jit(lambda a, d: moe_row_scatter_xla(a, d, n_out))(x, dst)

    assert dot_ct is None and dot_xla is None
    _assert_out_close(out_ct, out_xla, exact=True)


@pytest.mark.parametrize(
    "x_dtype,sc_dtype,out_dtype",
    [
        (jnp.bfloat16, jnp.float32, None),
        (jnp.bfloat16, jnp.bfloat16, None),
        (jnp.float16, jnp.float16, None),
        (jnp.float32, jnp.float32, jnp.bfloat16),
        (jnp.bfloat16, jnp.float32, jnp.float32),
    ],
)
@pytest.mark.parametrize("has_scale", [False, True])
@pytest.mark.parametrize("k", [3, 6, 10, 20])
def test_moe_row_scatter_scale_and_cast_parity(x_dtype, sc_dtype, out_dtype, has_scale, k):
    """Scaled and dtype-casting scatter matches XLA across odd/even/loop-K widths."""
    rng = np.random.default_rng(_SEED + 200 + k + int(has_scale))
    tokens, hidden = 129, 2688
    n_out = tokens * k
    x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.7, jnp.float32).astype(x_dtype)
    dst = jnp.asarray(rng.permutation(n_out).astype(np.int32).reshape((tokens, k)), jnp.int32)
    scale = jnp.asarray(rng.uniform(-1.2, 1.5, size=(tokens, k)), jnp.float32).astype(sc_dtype) if has_scale else None

    out_ct, dot_ct = jax.jit(lambda a, d, s: moe_row_scatter_cute(a, d, n_out, s, None, out_dtype))(x, dst, scale)
    out_xla, dot_xla = jax.jit(lambda a, d, s: moe_row_scatter_xla(a, d, n_out, s, None, out_dtype))(x, dst, scale)

    assert dot_ct is None and dot_xla is None
    eff_out = x_dtype if out_dtype is None else out_dtype
    _assert_out_close(out_ct, out_xla, exact=(not has_scale and eff_out == x_dtype))


@pytest.mark.parametrize("hidden", [2048, 2560, 2688, 6144])
@pytest.mark.parametrize("k", [3, 6, 10, 20])
@pytest.mark.parametrize("pass_mask", [True, False])
def test_moe_row_scatter_skip_negative_and_padding_zeroer_parity(hidden, k, pass_mask):
    """EP8 ``skip_negative=True`` with explicit mask and auto-mask zeroes unwritten padding rows with zero races."""
    rng = np.random.default_rng(_SEED + 400 + hidden + k + int(pass_mask))
    tokens = 129
    # Non-multiple-of-4 padded output row count exercises both quad and tail zeroer loops.
    n_out = int(tokens * k * 1.25) + 3
    x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.7, jnp.float32).astype(jnp.bfloat16)

    perm = rng.permutation(n_out).astype(np.int32)
    m = tokens * k
    dst_flat = np.full((m,), -1, dtype=np.int32)
    dead = rng.uniform(size=(m,)) < 0.35
    dead[0:k] = False  # all-live token
    dead[k : 2 * k] = True  # all-dead token
    dead[2 * k : 3 * k] = (np.arange(k) % 2) == 0  # mixed token
    live_pos = np.flatnonzero(~dead)[: min(m, n_out)]
    dst_flat[live_pos] = perm[: len(live_pos)]
    dst = jnp.asarray(dst_flat.reshape((tokens, k)), jnp.int32)
    mask_np = np.zeros((n_out,), dtype=np.bool_)
    mask_np[dst_flat[live_pos]] = True
    vmask = jnp.asarray(mask_np, jnp.bool_) if pass_mask else None

    out_ct, _ = jax.jit(lambda a, d, vm: moe_row_scatter_cute(a, d, n_out, skip_negative=True, valid_out_mask=vm))(
        x, dst, vmask
    )
    out_xla, _ = jax.jit(lambda a, d, vm: moe_row_scatter_xla(a, d, n_out, skip_negative=True, valid_out_mask=vm))(
        x, dst, vmask
    )

    _assert_out_close(out_ct, out_xla, exact=True)
    # Explicitly confirm every unwritten padding row is exact zero.
    dead_rows = np.flatnonzero(~mask_np)
    assert dead_rows.size > 0
    assert bool(jnp.all(out_ct[jnp.asarray(dead_rows, jnp.int32)] == 0))


@pytest.mark.parametrize(
    "hidden,k",
    [
        (2048, 8),
        (2048, 10),
        (2304, 8),
        (2560, 10),
        (2688, 6),
        (2688, 1),
        (2048, 16),
        (2048, 20),
    ],
)
@pytest.mark.parametrize("skip_neg", [False, True])
@pytest.mark.parametrize("has_scale", [True, False])
def test_moe_row_scatter_dot_with_and_nan_isolation_parity(hidden, k, skip_neg, has_scale):
    """Fused ``dOut``-stationary scatter + dot matches XLA and isolates NaNs in ``dot_with[0]`` and ``dot_with[-1]``."""
    rng = np.random.default_rng(_SEED + 600 + hidden + k + int(skip_neg) * 31 + int(has_scale) * 7)
    tokens = 129
    n_out = (int(tokens * k * 1.25) + 3) if skip_neg else (tokens * k)
    x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.6, jnp.float32).astype(jnp.bfloat16)
    dw_np = rng.standard_normal((n_out, hidden)).astype(np.float32) * 0.6

    if skip_neg:
        dw_np[0] = np.nan
        dw_np[-1] = np.nan
        avail = np.arange(1, max(2, n_out - 1), dtype=np.int32)
        rng.shuffle(avail)
        m = tokens * k
        dst_flat = np.full((m,), -1, dtype=np.int32)
        dead = rng.uniform(size=(m,)) < 0.35
        if k >= 4:
            dead[0:k] = False
            dead[k : 2 * k] = True
            dead[2 * k : 3 * k] = (np.arange(k) % 2) == 0
        live_pos = np.flatnonzero(~dead)[: min(m, len(avail))]
        dst_flat[live_pos] = avail[: len(live_pos)]
        dst_np = dst_flat.reshape((tokens, k))
        mask_np = np.zeros((n_out,), dtype=np.bool_)
        mask_np[dst_flat[live_pos]] = True
        vmask = jnp.asarray(mask_np, jnp.bool_)
    else:
        dst_np = rng.permutation(n_out).astype(np.int32).reshape((tokens, k))
        vmask = None

    dst = jnp.asarray(dst_np, jnp.int32)
    dw = jnp.asarray(dw_np, jnp.float32).astype(jnp.bfloat16)
    scale = jnp.asarray(rng.uniform(-0.5, 1.5, size=(tokens, k)), jnp.float32) if has_scale else None

    out_ct, dot_ct = jax.jit(lambda a, d, s, w, vm: moe_row_scatter_cute(a, d, n_out, s, w, None, skip_neg, vm))(
        x, dst, scale, dw, vmask
    )
    out_xla, dot_xla = jax.jit(lambda a, d, s, w, vm: moe_row_scatter_xla(a, d, n_out, s, w, None, skip_neg, vm))(
        x, dst, scale, dw, vmask
    )

    assert dot_ct is not None and dot_xla is not None
    assert dot_ct.shape == (tokens, k) and dot_ct.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(dot_ct)))
    if skip_neg and k >= 4:
        assert bool(jnp.all(dot_ct[1] == 0.0))
    _assert_out_close(out_ct, out_xla, exact=(not has_scale))
    assert _rel_l2(dot_ct, dot_xla) < 2e-4


@pytest.mark.parametrize(
    "x_dtype,dw_dtype,out_dtype,hidden",
    [
        (jnp.float32, jnp.bfloat16, jnp.bfloat16, 2048),
        (jnp.bfloat16, jnp.float32, jnp.float32, 2688),
        (jnp.float16, jnp.float16, jnp.float16, 2688),
    ],
)
def test_moe_row_scatter_dot_mixed_dtypes_parity(x_dtype, dw_dtype, out_dtype, hidden):
    """Mixed precision ``x`` / ``dot_with`` / ``out_dtype`` combinations match XLA."""
    rng = np.random.default_rng(_SEED + 750)
    tokens, k = 65, 6
    n_out = tokens * k
    x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.float32).astype(x_dtype)
    dw = jnp.asarray(rng.standard_normal((n_out, hidden)) * 0.5, jnp.float32).astype(dw_dtype)
    dst = jnp.asarray(rng.permutation(n_out).astype(np.int32).reshape((tokens, k)), jnp.int32)
    scale = jnp.asarray(rng.uniform(0.1, 1.4, size=(tokens, k)), jnp.float32)

    assert moe_row_scatter_cute_unsupported_reason(x, dst, n_out, scale, dw, out_dtype) is None
    out_ct, dot_ct = jax.jit(lambda a, d, s, w: moe_row_scatter_cute(a, d, n_out, s, w, out_dtype))(x, dst, scale, dw)
    out_xla, dot_xla = jax.jit(lambda a, d, s, w: moe_row_scatter_xla(a, d, n_out, s, w, out_dtype))(x, dst, scale, dw)

    assert dot_ct is not None and dot_xla is not None
    _assert_out_close(out_ct, out_xla, exact=False)
    assert _rel_l2(dot_ct, dot_xla) < 2e-4


def test_moe_row_scatter_public_op_fallbacks_and_empty_edges():
    """Public ``moe_row_scatter`` falls back cleanly to XLA on odd/unsupported H and handles 0-size edges."""
    rng = np.random.default_rng(_SEED + 888)
    for hidden, x_dt, use_dot in (
        (13, jnp.bfloat16, False),
        (37, jnp.bfloat16, True),
        (6144, jnp.bfloat16, True),
        (2688, jnp.float32, True),
    ):
        tokens, k = 33, 6
        n_out = tokens * k
        x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.6, jnp.float32).astype(x_dt)
        dst = jnp.asarray(rng.permutation(n_out).astype(np.int32).reshape((tokens, k)), jnp.int32)
        sc = jnp.asarray(rng.uniform(0.1, 1.2, size=(tokens, k)), jnp.float32)
        dw = (
            jnp.asarray(rng.standard_normal((n_out, hidden)) * 0.6, jnp.float32).astype(jnp.bfloat16)
            if use_dot
            else None
        )

        assert moe_row_scatter_cute_unsupported_reason(x, dst, n_out, sc, dw) is not None
        og, dg = jax.jit(lambda a, d, s, w, no=n_out: moe_row_scatter(a, d, no, s, w))(x, dst, sc, dw)
        or_, dr = jax.jit(lambda a, d, s, w, no=n_out: moe_row_scatter(a, d, no, s, w, platform="xla"))(x, dst, sc, dw)
        _assert_out_close(og, or_, exact=False)
        if use_dot:
            assert dg is not None and dr is not None and _rel_l2(dg, dr) < 2e-4
        else:
            assert dg is None and dr is None

    # Empty tokens=0 and num_out_rows=0 edges
    eo1, ed1 = moe_row_scatter(
        jnp.empty((0, 2688), jnp.bfloat16),
        jnp.empty((0, 6), jnp.int32),
        16,
        dot_with=jnp.zeros((16, 2688), jnp.bfloat16),
    )
    assert eo1.shape == (16, 2688) and bool(jnp.all(eo1 == 0))
    assert ed1 is not None and ed1.shape == (0, 6) and ed1.dtype == jnp.float32

    eo2, ed2 = moe_row_scatter(
        jnp.ones((4, 2688), jnp.bfloat16),
        jnp.full((4, 6), -1, jnp.int32),
        0,
        dot_with=jnp.empty((0, 2688), jnp.bfloat16),
        skip_negative=True,
    )
    assert eo2.shape == (0, 2688)
    assert ed2 is not None and ed2.shape == (4, 6) and bool(jnp.all(ed2 == 0))


def test_moe_row_scatter_symbolic_cubin_cache_reuse():
    """Dynamic ``(TOK, OUT)`` shapes reuse the exact same compiled CuTe cubin (+0 recompilations)."""
    c_start = None
    for tok in (19, 517, 4099):
        x = jnp.ones((tok, 2688), jnp.bfloat16)
        dst = jnp.arange(tok * 6, dtype=jnp.int32).reshape(tok, 6)
        out, _ = jax.jit(lambda a, d, no=tok * 6: moe_row_scatter(a, d, no, platform="cute"))(x, dst)
        out.block_until_ready()
        if c_start is None:
            c_start = len(_cute_mrs_common._MRS_CUTE_COMPILED_CACHE)
    assert len(_cute_mrs_common._MRS_CUTE_COMPILED_CACHE) == c_start

    c_dot_start = None
    for tok in (19, 517, 2051):
        x = jnp.ones((tok, 2688), jnp.bfloat16)
        dst = jnp.arange(tok * 6, dtype=jnp.int32).reshape(tok, 6)
        sc = jnp.ones((tok, 6), jnp.float32)
        dw = jnp.ones((tok * 6, 2688), jnp.bfloat16)
        out, dot = jax.jit(lambda a, d, s, w, no=tok * 6: moe_row_scatter(a, d, no, s, w, platform="cute"))(
            x, dst, sc, dw
        )
        out.block_until_ready()
        dot.block_until_ready()
        if c_dot_start is None:
            c_dot_start = len(_cute_mrs_common._MRS_CUTE_COMPILED_CACHE)
    assert len(_cute_mrs_common._MRS_CUTE_COMPILED_CACHE) == c_dot_start
