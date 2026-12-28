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

"""TileLang GPU forward & backward parity tests for ``rms_norm`` & ``rms_norm_gated``."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import ejkernel.callib._tilelang_call as tl_call
import ejkernel.kernels._tilelang.rms_norm
import ejkernel.kernels._xla.rms_norm  # noqa: F401
import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules.operations.rms_norm import rms_norm as op_rms_norm
from ejkernel.modules.operations.rms_norm import rms_norm_gated as op_rms_norm_gated

from ._helpers import _SEED, _max_abs, _max_rel, _tl, _xla


def _tol(dtype) -> float:
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.float32):
        return 1e-5
    if dt == jnp.dtype(jnp.float16):
        return 2e-3
    return 1e-2


def _bwd_tol(dtype) -> float:
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.float32):
        return 1e-4
    if dt == jnp.dtype(jnp.float16):
        return 5e-3
    return 2e-2


def _max_ulp_diff(actual: jax.Array, expected: jax.Array, *, zero_atol: float = 0.0) -> int:
    """Return max integer ULP distance between equal-dtype floats (ignoring tiny near-zero diffs <= ``zero_atol``)."""
    dt = jnp.dtype(actual.dtype)
    if dt == jnp.dtype(jnp.float32):
        bits_a = jax.lax.bitcast_convert_type(actual, jnp.int32)
        bits_e = jax.lax.bitcast_convert_type(expected, jnp.int32)
        sign_val = jnp.int32(-2147483648)
        ord_a = jnp.where(bits_a < 0, sign_val - bits_a, bits_a)
        ord_e = jnp.where(bits_e < 0, sign_val - bits_e, bits_e)
        diff = jnp.abs(ord_a.astype(jnp.float64) - ord_e.astype(jnp.float64))
    else:
        bits_a = jax.lax.bitcast_convert_type(actual, jnp.uint16).astype(jnp.int32)
        bits_e = jax.lax.bitcast_convert_type(expected, jnp.uint16).astype(jnp.int32)
        sign_bit = jnp.int32(0x8000)
        ord_a = jnp.where((bits_a & sign_bit) != 0, sign_bit - bits_a, bits_a)
        ord_e = jnp.where((bits_e & sign_bit) != 0, sign_bit - bits_e, bits_e)
        diff = jnp.abs(ord_a - ord_e)
    if zero_atol > 0.0:
        abs_diff = jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32))
        diff = jnp.where(abs_diff <= zero_atol, 0, diff)
    return int(jnp.max(diff))


def _assert_close(
    actual: jax.Array,
    expected: jax.Array,
    tol: float,
    *,
    rel_tol: float | None = None,
    max_ulps: int | None = None,
) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert bool(jnp.all(jnp.isfinite(actual)))
    abs_err = _max_abs(actual, expected)
    if max_ulps is not None and jnp.dtype(actual.dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)):
        ulps = _max_ulp_diff(actual, expected, zero_atol=1e-5)
        if ulps <= max_ulps:
            return
    if rel_tol is not None:
        rel_err = _max_rel(actual, expected)
        assert abs_err < tol or rel_err < rel_tol, f"abs_err={abs_err:.3e} (tol={tol}), rel_err={rel_err:.3e}"
    else:
        assert abs_err < tol, f"abs_err={abs_err:.3e} >= tol={tol}"


@pytest.mark.parametrize(
    ("num_rows", "dim"),
    [
        (1, 2688),
        (16, 2688),
        (4096, 2688),
        (16, 64),
        (16, 128),
        (16, 300),
        (16, 127),
        (16, 2048),
        (16, 4096),
        (16, 5120),
        (16, 6144),
        (16, 7168),
        (16, 8192),
        (8, 16384),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_rms_norm_fwd_and_bwd_parity_shapes(num_rows: int, dim: int, dtype):
    """Verify forward and ``jax.grad`` parity vs XLA across production & unaligned shapes."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + dim + num_rows), 3)
    x = (jax.random.normal(k0, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(dtype)
    w = (jax.random.normal(k1, (dim,), dtype=jnp.float32) * 0.25 + 1.0).astype(dtype)
    dy = (jax.random.normal(k2, (num_rows, dim), dtype=jnp.float32) * 0.1).astype(jnp.float32)

    tl = _tl("rms_norm")
    xla = _xla("rms_norm")

    out_tl = jax.jit(lambda a, b: tl(a, b, eps=1e-6, fp32_scale=True))(x, w)
    out_xla = jax.jit(lambda a, b: xla(a, b, eps=1e-6, fp32_scale=True))(x, w)
    _assert_close(out_tl, out_xla, _tol(dtype), max_ulps=1)

    grads_tl = jax.jit(
        jax.grad(lambda a, b: jnp.sum(tl(a, b, eps=1e-6, fp32_scale=True).astype(jnp.float32) * dy), argnums=(0, 1))
    )(x, w)
    grads_xla = jax.jit(
        jax.grad(lambda a, b: jnp.sum(xla(a, b, eps=1e-6, fp32_scale=True).astype(jnp.float32) * dy), argnums=(0, 1))
    )(x, w)
    _assert_close(grads_tl[0], grads_xla[0], _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)
    _assert_close(grads_tl[1], grads_xla[1], _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)


@pytest.mark.parametrize("scale_offset", [0.0, 1.0])
@pytest.mark.parametrize("fp32_scale", [False, True])
@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_rms_norm_flags_and_rounding_modes(scale_offset: float, fp32_scale: bool, with_scale: bool, dtype):
    """Verify ``scale_offset``, ``fp32_scale``, and ``with_scale=False`` fwd + bwd parity."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 101), 3)
    shape = (2, 16, 2688)
    x = (jax.random.normal(k0, shape, dtype=jnp.float32) * 0.5).astype(dtype)
    w = (jax.random.normal(k1, (2688,), dtype=jnp.float32) * 0.25).astype(dtype) if with_scale else None
    dy = (jax.random.normal(k2, shape, dtype=jnp.float32) * 0.1).astype(jnp.float32)

    tl = _tl("rms_norm")
    xla = _xla("rms_norm")
    kw = dict(eps=1e-6, scale_offset=scale_offset, fp32_scale=fp32_scale)

    out_tl = jax.jit(lambda a, b: tl(a, b, **kw))(x, w)
    out_xla = jax.jit(lambda a, b: xla(a, b, **kw))(x, w)
    _assert_close(out_tl, out_xla, _tol(dtype), max_ulps=1)

    argnums = (0, 1) if with_scale else 0
    g_tl = jax.jit(jax.grad(lambda a, b: jnp.sum(tl(a, b, **kw).astype(jnp.float32) * dy), argnums=argnums))(x, w)
    g_xla = jax.jit(jax.grad(lambda a, b: jnp.sum(xla(a, b, **kw).astype(jnp.float32) * dy), argnums=argnums))(x, w)
    if with_scale:
        _assert_close(g_tl[0], g_xla[0], _bwd_tol(dtype), rel_tol=_bwd_tol(dtype), max_ulps=2)
        _assert_close(g_tl[1], g_xla[1], _bwd_tol(dtype), rel_tol=_bwd_tol(dtype), max_ulps=2)
    else:
        _assert_close(g_tl, g_xla, _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)


@pytest.mark.parametrize(("dim", "group_size"), [(8192, 1024), (2048, 512), (512, 64), (1024, 128)])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_rms_norm_grouped_and_mixed_dtypes(dim: int, group_size: int, dtype):
    """Verify grouped ``RMSNorm`` and mixed ``(x=fp32/bf16, w=fp32, out=bf16)`` parity."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + dim + group_size), 3)
    x = (jax.random.normal(k0, (32, dim), dtype=jnp.float32) * 0.5).astype(dtype)
    w = (jax.random.normal(k1, (dim,), dtype=jnp.float32) * 0.3 + 1.0).astype(jnp.float32)
    dy = (jax.random.normal(k2, (32, dim), dtype=jnp.float32) * 0.1).astype(jnp.float32)

    tl = _tl("rms_norm")
    xla = _xla("rms_norm")
    kw = dict(eps=1e-5, group_size=group_size, fp32_scale=True, output_dtype=jnp.bfloat16)

    out_tl = jax.jit(lambda a, b: tl(a, b, **kw))(x, w)
    out_xla = jax.jit(lambda a, b: xla(a, b, **kw))(x, w)
    _assert_close(out_tl, out_xla, _tol(jnp.bfloat16), max_ulps=1)

    g_tl = jax.jit(jax.grad(lambda a, b: jnp.sum(tl(a, b, **kw).astype(jnp.float32) * dy), argnums=(0, 1)))(x, w)
    g_xla = jax.jit(jax.grad(lambda a, b: jnp.sum(xla(a, b, **kw).astype(jnp.float32) * dy), argnums=(0, 1)))(x, w)
    _assert_close(g_tl[0], g_xla[0], _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)
    _assert_close(g_tl[1], g_xla[1], 1e-4, rel_tol=1e-4)


@pytest.mark.parametrize(("num_rows", "dim"), [(4096, 2688), (131072, 2688), (131072, 4096)])
def test_rms_norm_high_scale_131k_training_parity(num_rows: int, dim: int):
    """Strict 131K-row BF16 training parity vs XLA on ``(131072, 2688)`` & ``(131072, 4096)``.

    Checks exact IEEE FP32 accumulation (``< 1e-5`` when emitting fp32 output and
    fp32 weight grad) as well as BF16 ``out``, ``dx``, and ``dw`` parity
    (``<= 1 ULP`` / ``< 1e-3`` relative error) across multi-wave persistent grids.
    """
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + num_rows + dim), 3)
    x = (jax.random.normal(k0, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    w_bf16 = (jax.random.normal(k1, (dim,), dtype=jnp.float32) * 0.25 + 1.0).astype(jnp.bfloat16)
    w_f32 = w_bf16.astype(jnp.float32)
    dy = (jax.random.normal(k2, (num_rows, dim), dtype=jnp.float32) * 0.01).astype(jnp.bfloat16)

    # 1. Unquantized FP32 output check proves IEEE rsqrt/accumulation accuracy (< 1e-5).
    out_tl_f32 = jax.jit(
        lambda a, b: op_rms_norm(a, b, eps=1e-5, fp32_scale=True, output_dtype=jnp.float32, platform="tilelang")
    )(x, w_f32)
    out_xla_f32 = jax.jit(
        lambda a, b: op_rms_norm(a, b, eps=1e-5, fp32_scale=True, output_dtype=jnp.float32, platform="xla")
    )(x, w_f32)
    _assert_close(out_tl_f32, out_xla_f32, 1e-5)

    # 2. BF16 forward parity (<= 1 ULP).
    out_tl = jax.jit(lambda a, b: op_rms_norm(a, b, eps=1e-5, fp32_scale=True, platform="tilelang"))(x, w_bf16)
    out_xla = jax.jit(lambda a, b: op_rms_norm(a, b, eps=1e-5, fp32_scale=True, platform="xla"))(x, w_bf16)
    _assert_close(out_tl, out_xla, 1e-3, rel_tol=1e-3, max_ulps=1)

    # 3. BF16 backward dx & dw parity (master fp32 weight checks exact Stage-1 + Stage-2 dw accumulation).
    def _loss(platform_name: str):
        def _fn(a, b):
            y = op_rms_norm(a, b, eps=1e-5, fp32_scale=True, platform=platform_name)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32))

        return _fn

    dx_tl_m, dw_tl_f32 = jax.jit(jax.grad(_loss("tilelang"), argnums=(0, 1)))(x, w_f32)
    dx_xla_m, dw_xla_f32 = jax.jit(jax.grad(_loss("xla"), argnums=(0, 1)))(x, w_f32)
    _assert_close(dx_tl_m, dx_xla_m, 1e-3, rel_tol=1e-3, max_ulps=1)
    _assert_close(dw_tl_f32, dw_xla_f32, 5e-4, rel_tol=1e-4)

    dx_tl, dw_tl = jax.jit(jax.grad(_loss("tilelang"), argnums=(0, 1)))(x, w_bf16)
    dx_xla, dw_xla = jax.jit(jax.grad(_loss("xla"), argnums=(0, 1)))(x, w_bf16)
    _assert_close(dx_tl, dx_xla, 1e-3, rel_tol=1e-3, max_ulps=1)
    _assert_close(dw_tl, dw_xla, 1e-3, rel_tol=1e-3, max_ulps=1)


@pytest.mark.parametrize(
    ("num_rows", "dim", "n_groups"),
    [
        (1, 8192, 8),
        (16, 8192, 8),
        (4096, 8192, 8),
        (16, 128, 1),
        (16, 300, 1),
        (16, 127, 1),
        (16, 2048, 4),
        (16, 4096, 8),
        (16, 4096, 1),
        (8, 16384, 1),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_rms_norm_gated_fwd_and_bwd_shapes(num_rows: int, dim: int, n_groups: int, dtype):
    """Verify grouped ``rms_norm_gated`` fwd + bwd parity across Nemotron 3.5 & Qwen shapes."""
    k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + dim + num_rows + n_groups), 4)
    x = (jax.random.normal(k0, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(dtype)
    gate = (jax.random.normal(k1, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(dtype)
    w = (jax.random.normal(k2, (dim,), dtype=jnp.float32) * 0.25 + 1.0).astype(dtype)
    dy = (jax.random.normal(k3, (num_rows, dim), dtype=jnp.float32) * 0.05).astype(jnp.float32)

    tl = _tl("rms_norm_gated")
    xla = _xla("rms_norm_gated")
    kw = dict(eps=1e-5, activation="silu", n_groups=n_groups, norm_before_gate=False, rms_norm=True)

    out_tl = jax.jit(lambda a, g, b: tl(a, g, b, **kw))(x, gate, w)
    out_xla = jax.jit(lambda a, g, b: xla(a, g, b, **kw))(x, gate, w)
    _assert_close(out_tl, out_xla, _tol(dtype), max_ulps=1)

    g_tl = jax.jit(jax.grad(lambda a, g, b: jnp.sum(tl(a, g, b, **kw).astype(jnp.float32) * dy), argnums=(0, 1, 2)))(
        x, gate, w
    )
    g_xla = jax.jit(jax.grad(lambda a, g, b: jnp.sum(xla(a, g, b, **kw).astype(jnp.float32) * dy), argnums=(0, 1, 2)))(
        x, gate, w
    )
    for idx in range(3):
        _assert_close(g_tl[idx], g_xla[idx], _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)


@pytest.mark.parametrize(("num_rows", "dim", "n_groups"), [(131072, 8192, 8), (131072, 4096, 1)])
def test_rms_norm_gated_high_scale_131k_training_parity(num_rows: int, dim: int, n_groups: int):
    """Strict 131K-row BF16 ``rms_norm_gated`` fwd + bwd parity vs XLA."""
    k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + num_rows + dim + n_groups), 4)
    x = (jax.random.normal(k0, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    gate = (jax.random.normal(k1, (num_rows, dim), dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (dim,), dtype=jnp.float32) * 0.25 + 1.0).astype(jnp.float32)
    dy = (jax.random.normal(k3, (num_rows, dim), dtype=jnp.float32) * 0.01).astype(jnp.bfloat16)

    kw = dict(eps=1e-5, activation="silu", n_groups=n_groups, norm_before_gate=False, rms_norm=True)
    out_tl = jax.jit(lambda a, g, b: op_rms_norm_gated(a, g, b, platform="tilelang", **kw))(x, gate, w)
    out_xla = jax.jit(lambda a, g, b: op_rms_norm_gated(a, g, b, platform="xla", **kw))(x, gate, w)
    _assert_close(out_tl, out_xla, 1e-3, rel_tol=1e-3, max_ulps=1)

    def _loss(platform_name: str):
        def _fn(a, g, b, dy_arg):
            y = op_rms_norm_gated(a, g, b, platform=platform_name, **kw)
            return jnp.sum(y.astype(jnp.float32) * dy_arg.astype(jnp.float32))

        return _fn

    dx_tl, dg_tl, dw_tl = jax.jit(jax.grad(_loss("tilelang"), argnums=(0, 1, 2)))(x, gate, w, dy)
    dx_xla, dg_xla, dw_xla = jax.jit(jax.grad(_loss("xla"), argnums=(0, 1, 2)))(x, gate, w, dy)
    _assert_close(dx_tl, dx_xla, 1e-3, rel_tol=1e-3, max_ulps=1)
    _assert_close(dg_tl, dg_xla, 1e-3, rel_tol=1e-3, max_ulps=1)
    _assert_close(dw_tl, dw_xla, 5e-4, rel_tol=1e-4)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("rms_norm_flag", [True, False])
@pytest.mark.parametrize("with_gate", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_rms_norm_gated_all_mode_combinations(
    activation: str,
    norm_before_gate: bool,
    rms_norm_flag: bool,
    with_gate: bool,
    dtype,
):
    """Exhaustive parity matrix over activation, gate order, LayerNorm vs RMSNorm, and gate=None."""
    k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 313), 4)
    shape = (2, 16, 1024)
    x = (jax.random.normal(k0, shape, dtype=jnp.float32) * 0.5).astype(dtype)
    gate = (jax.random.normal(k1, shape, dtype=jnp.float32) * 0.5).astype(dtype) if with_gate else None
    w = (jax.random.normal(k2, (1024,), dtype=jnp.float32) * 0.25 + 1.0).astype(jnp.float32)
    dy = (jax.random.normal(k3, shape, dtype=jnp.float32) * 0.1).astype(jnp.float32)

    kw = dict(
        eps=1e-5,
        activation=activation,
        n_groups=4,
        norm_before_gate=norm_before_gate,
        rms_norm=rms_norm_flag,
    )
    out_tl = jax.jit(lambda a, g, b: op_rms_norm_gated(a, g, b, platform="tilelang", **kw))(x, gate, w)
    out_xla = jax.jit(lambda a, g, b: op_rms_norm_gated(a, g, b, platform="xla", **kw))(x, gate, w)
    _assert_close(out_tl, out_xla, _tol(dtype), max_ulps=1)

    argnums = (0, 1, 2) if with_gate else (0, 2)
    g_tl = jax.jit(
        jax.grad(
            lambda a, g, b: jnp.sum(op_rms_norm_gated(a, g, b, platform="tilelang", **kw).astype(jnp.float32) * dy),
            argnums=argnums,
        )
    )(x, gate, w)
    g_xla = jax.jit(
        jax.grad(
            lambda a, g, b: jnp.sum(op_rms_norm_gated(a, g, b, platform="xla", **kw).astype(jnp.float32) * dy),
            argnums=argnums,
        )
    )(x, gate, w)
    for a, e in zip(g_tl, g_xla, strict=True):
        _assert_close(a, e, _bwd_tol(dtype), rel_tol=1e-3, max_ulps=1)


def test_rms_norm_empty_batch_fallback():
    """Zero-row tensors fall back cleanly to XLA for both forward and backward."""
    x = jnp.zeros((0, 256), dtype=jnp.bfloat16)
    gate = jnp.zeros((0, 256), dtype=jnp.bfloat16)
    w = jnp.ones((256,), dtype=jnp.bfloat16)

    out = _tl("rms_norm")(x, w, eps=1e-6)
    assert out.shape == (0, 256) and out.dtype == jnp.bfloat16

    out_g = _tl("rms_norm_gated")(x, gate, w, eps=1e-6, n_groups=4)
    assert out_g.shape == (0, 256) and out_g.dtype == jnp.bfloat16


@pytest.mark.cpu_ok
def test_rms_norm_registry_signatures_and_ast_contracts():
    """Static verification of registry signatures, priorities, and SM100 TileLang AST rules."""
    kernel_registry.validate_signatures("rms_norm")
    kernel_registry.validate_signatures("rms_norm_gated")

    for algo in ("rms_norm", "rms_norm_gated"):
        tl_specs = [
            s
            for s in kernel_registry.list_implementations(algo)
            if s.platform == Platform.TILELANG and s.backend == Backend.GPU
        ]
        xla_specs = [
            s
            for s in kernel_registry.list_implementations(algo)
            if s.platform == Platform.XLA and s.backend == Backend.ANY
        ]
        assert len(tl_specs) == 1 and tl_specs[0].priority == 200
        assert len(xla_specs) == 1 and xla_specs[0].priority == 0

    rms_dir = Path(__file__).resolve().parents[3] / "ejkernel" / "kernels" / "_tilelang" / "rms_norm"
    kernel_path = rms_dir / "_kernel.py"
    impl_path = rms_dir / "_impl.py"
    kernel_src = kernel_path.read_text()
    impl_src = impl_path.read_text()
    tree = ast.parse(kernel_src, filename=str(kernel_path))

    # Rule 1: NO `from __future__ import annotations` in _kernel.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(alias.name != "annotations" for alias in node.names)

    # Rule 2: NO `ast.IfExp` and NO `T.reduce_sum(..., clear=False)` or `T.rsqrt` inside `@T.prim_func`.
    prim_funcs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(dec, ast.Attribute) and dec.attr == "prim_func" for dec in node.decorator_list)
    ]
    assert len(prim_funcs) >= 10
    for node in prim_funcs:
        if_exps = [sub for sub in ast.walk(node) if isinstance(sub, ast.IfExp)]
        assert not if_exps, f"Found ast.IfExp inside @T.prim_func {node.name}: {[n.lineno for n in if_exps]}"
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                assert sub.func.attr != "rsqrt", f"Use exact IEEE 1.0 / T.sqrt instead of T.rsqrt in {node.name}"
                if sub.func.attr == "reduce_sum":
                    clear_kws = [kw for kw in sub.keywords if kw.arg == "clear"]
                    assert len(clear_kws) == 1 and isinstance(clear_kws[0].value, ast.Constant)
                    assert clear_kws[0].value.value is True, f"T.reduce_sum must pass clear=True in {node.name}"

    # Rule 3: ZERO `tl.enable_fast_math` anywhere in rms_norm kernels/impl.
    assert "enable_fast_math" not in kernel_src
    assert "enable_fast_math" not in impl_src

    # Rule 4: SM100-safe pass configs always disable TMA lowering & warp specialization.
    import ejkernel.kernels._tilelang.rms_norm._impl as rn_impl

    assert rn_impl._SM100_SAFE_PASS_CONFIGS == {
        "tl.disable_tma_lower": True,
        "tl.disable_warp_specialized": True,
    }


@pytest.mark.cpu_ok
def test_rms_norm_tiling_and_persistent_grid_heuristics():
    """Verify power-of-2 fragment tiling and B300 148-SM persistent grid selection."""
    from ejkernel.kernels._tilelang.rms_norm._kernel import _resolve_rms_tiling, resolve_num_row_blocks

    for g, dtype, expected_vec in (
        (127, jnp.bfloat16, 1),
        (64, jnp.bfloat16, 2),
        (128, jnp.bfloat16, 4),
        (256, jnp.bfloat16, 8),
        (300, jnp.bfloat16, 4),
        (1024, jnp.bfloat16, 8),
        (2048, jnp.bfloat16, 8),
        (2688, jnp.bfloat16, 8),
        (4096, jnp.bfloat16, 8),
        (5120, jnp.bfloat16, 8),
        (7168, jnp.bfloat16, 8),
        (8192, jnp.bfloat16, 8),
        (16384, jnp.bfloat16, 8),
        (128, jnp.float32, 4),
        (2688, jnp.float32, 4),
        (4096, jnp.float32, 4),
        (8192, jnp.float32, 4),
    ):
        vec, threads, tiles = _resolve_rms_tiling(g, x_dtype=dtype, is_bwd=False)
        assert vec == expected_vec, f"g={g}, dtype={dtype}: got vec={vec}, expected={expected_vec}"
        assert threads >= 32 and (threads & (threads - 1)) == 0
        if vec >= 2 and g <= 8192:
            assert 1 <= tiles <= 4, f"g={g} should fit in <=4 register tiles, got {tiles}"

    # Persistent grid sizing across B300 148 SMs.
    assert resolve_num_row_blocks(131072, 1, 128, 3) == 592
    assert resolve_num_row_blocks(131072, 1, 256, 2) == 592
    assert resolve_num_row_blocks(131072, 8, 128, 1) == 148
    assert resolve_num_row_blocks(16, 1, 128, 3) == 16
    assert resolve_num_row_blocks(1, 8, 128, 1) == 1


@pytest.mark.cpu_ok
def test_rms_norm_dynamic_prim_func_reuse_across_token_buckets(monkeypatch):
    """One compiled prim_func is shared across all eSurge decode/prefill and 131K N buckets."""
    fake_lang = types.ModuleType("tilelang.language")
    fake_lang.prim_func = lambda fn: fn
    fake_lang.dynamic = lambda name, dtype="int32": (name, dtype)
    fake_pkg = types.ModuleType("tilelang")
    fake_pkg.language = fake_lang
    monkeypatch.setitem(sys.modules, "tilelang", fake_pkg)
    monkeypatch.setitem(sys.modules, "tilelang.language", fake_lang)

    import ejkernel.kernels._tilelang.rms_norm._impl as rn_impl

    monkeypatch.setattr(tl_call, "CAN_USE_TILELANG", True)
    monkeypatch.setattr(tl_call, "_NAMED_CALL_CACHE", {})

    for attr in (
        "_RMS_FWD_PRIM_CACHE",
        "_RMS_FWD_FFI_CACHE",
        "_RMS_BWD_PRIM_CACHE",
        "_RMS_BWD_FFI_CACHE",
        "_GATED_FWD_PRIM_CACHE",
        "_GATED_FWD_FFI_CACHE",
        "_GATED_BWD_PRIM_CACHE",
        "_GATED_BWD_FFI_CACHE",
        "_DW_RED_PRIM_CACHE",
        "_DW_RED_FFI_CACHE",
    ):
        monkeypatch.setattr(rn_impl, attr, {})

    counts: dict[str, int] = {"rf": 0, "rb": 0, "gf": 0, "gb": 0, "dw": 0}
    seen_pass_configs: list[dict | None] = []
    orig_build = rn_impl.build_tilelang_call

    def _spy_build(*args, **kwargs):
        seen_pass_configs.append(kwargs.get("pass_configs"))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(rn_impl, "build_tilelang_call", _spy_build)

    def _stub(key: str):
        def _builder(**kwargs):
            counts[key] += 1
            return object()

        return _builder

    monkeypatch.setattr(rn_impl, "make_rms_norm_fwd_prim_func", _stub("rf"))
    monkeypatch.setattr(rn_impl, "make_rms_norm_bwd_dx_dw_prim_func", _stub("rb"))
    monkeypatch.setattr(rn_impl, "make_rms_norm_gated_fwd_prim_func", _stub("gf"))
    monkeypatch.setattr(rn_impl, "make_rms_norm_gated_bwd_dx_dw_prim_func", _stub("gb"))
    monkeypatch.setattr(rn_impl, "make_dw_reduce_prim_func", _stub("dw"))

    for n_rows in (1, 8, 16, 64, 256, 1024, 4096, 65536, 131072):
        pb = rn_impl.resolve_num_row_blocks(n_rows, 1, 128, 3)
        rn_impl._get_rms_fwd_ffi(
            num_rows=n_rows,
            dim=2688,
            group_size=2688,
            has_weight=True,
            eps=1e-5,
            scale_offset=0.0,
            fp32_scale=True,
            x_dtype=jnp.bfloat16,
            w_dtype=jnp.bfloat16,
            compute_dtype=jnp.float32,
            out_dtype=jnp.bfloat16,
            save_rstd=True,
        )
        rn_impl._get_rms_bwd_ffi(
            num_rows=n_rows,
            num_blocks=pb,
            dim=2688,
            group_size=2688,
            has_weight=True,
            scale_offset=0.0,
            x_dtype=jnp.bfloat16,
            w_dtype=jnp.bfloat16,
            dy_dtype=jnp.bfloat16,
        )
        rn_impl._get_dw_reduce_ffi(num_blocks=pb, dim=2688, w_dtype=jnp.bfloat16)

        pb_g = rn_impl.resolve_num_row_blocks(n_rows, 8, 128, 1)
        rn_impl._get_rms_gated_fwd_ffi(
            num_rows=n_rows,
            dim=8192,
            n_groups=8,
            has_gate=True,
            eps=1e-5,
            activation="silu",
            norm_before_gate=False,
            rms_norm=True,
            x_dtype=jnp.bfloat16,
            gate_dtype=jnp.bfloat16,
            w_dtype=jnp.bfloat16,
            save_stats=True,
        )
        rn_impl._get_rms_gated_bwd_ffi(
            num_rows=n_rows,
            num_blocks=pb_g,
            dim=8192,
            n_groups=8,
            has_gate=True,
            activation="silu",
            norm_before_gate=False,
            rms_norm=True,
            x_dtype=jnp.bfloat16,
            gate_dtype=jnp.bfloat16,
            w_dtype=jnp.bfloat16,
            dy_dtype=jnp.bfloat16,
        )

    assert counts == {"rf": 1, "rb": 1, "gf": 1, "gb": 1, "dw": 1}
    assert len(seen_pass_configs) > 0
    for pc in seen_pass_configs:
        assert pc == {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
