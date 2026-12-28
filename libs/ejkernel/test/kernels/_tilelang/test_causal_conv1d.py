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

"""TileLang parity tests for causal_conv1d."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _FP16_BWD_TOL, _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


def test_causal_conv1d_fwd_bwd():
    B, S, D, W = 2, 192, 128, 4
    key = jax.random.PRNGKey(_SEED + 301)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, S, D), dtype=jnp.bfloat16, scale=0.3)
    w = _randn(k2, (D, W), dtype=jnp.bfloat16, scale=0.25)
    b = _randn(k3, (D,), dtype=jnp.bfloat16, scale=0.1)
    st = _randn(k4, (B, D, W - 1), dtype=jnp.bfloat16, scale=0.2)

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl, st_tl = tl(x, w, b, st, activation="silu", return_conv_state=True)
    y_x, st_x = xla(x, w, b, st, activation="silu", return_conv_state=True)
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL
    assert _max_abs(st_tl, st_x) < _FP16_FWD_TOL

    def loss(fn, x_, w_, b_, st_):
        y, nst = fn(x_, w_, b_, st_, activation="silu", return_conv_state=True)
        return jnp.sum(y.astype(jnp.float32)) + 0.25 * jnp.sum(nst.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4))(tl, x, w, b, st)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4))(xla, x, w, b, st)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b", "state"), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, f"grad d{name} mismatch: {_max_abs(a_tl, a_x)}"


@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("activation", ["silu", None])
@pytest.mark.parametrize("has_seg", [True, False])
def test_causal_conv1d_training_fused_bwd(has_bias, activation, has_seg):
    """Verify zero-dZ fused backward with SPLIT_S > 1 across bias/silu/segment_ids."""
    B, S, D, W = 2, 1024, 256, 4
    seed_off = int(has_bias) * 4 + int(activation is not None) * 2 + int(has_seg)
    key = jax.random.PRNGKey(_SEED + 310 + seed_off)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, S, D), dtype=jnp.bfloat16, scale=0.3)
    w = _randn(k2, (D, W), dtype=jnp.bfloat16, scale=0.25)
    b = _randn(k3, (D,), dtype=jnp.bfloat16, scale=0.1) if has_bias else None
    dy_w = _randn(k4, (B, S, D), dtype=jnp.float32, scale=0.4 / ((B * S) ** 0.5))

    if has_seg:
        seg0 = jnp.array([0] * 250 + [-1] * 10 + [1] * 300 + [2] * 400 + [-1] * 64, dtype=jnp.int32)
        seg1 = jnp.array([-1] * 5 + [0] * 510 + [1] * 509, dtype=jnp.int32)
        seg = jnp.stack([seg0, seg1], axis=0)
    else:
        seg = None

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl = jax.jit(lambda x_, w_, b_: tl(x_, w_, b_, None, seg, activation=activation))(x, w, b)
    y_x = xla(x, w, b, None, seg, activation=activation)
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL

    if has_bias:

        def loss_wb(fn, x_, w_, b_):
            y = fn(x_, w_, b_, None, seg, activation=activation)
            return jnp.sum(y.astype(jnp.float32) * dy_w)

        g_tl = jax.jit(jax.grad(loss_wb, argnums=(1, 2, 3)), static_argnums=(0,))(tl, x, w, b)
        g_x = jax.grad(loss_wb, argnums=(1, 2, 3))(xla, x, w, b)
        names = ("x", "w", "b")
    else:

        def loss_w(fn, x_, w_):
            y = fn(x_, w_, None, None, seg, activation=activation)
            return jnp.sum(y.astype(jnp.float32) * dy_w)

        g_tl = jax.jit(jax.grad(loss_w, argnums=(1, 2)), static_argnums=(0,))(tl, x, w)
        g_x = jax.grad(loss_w, argnums=(1, 2))(xla, x, w)
        names = ("x", "w")

    for a_tl, a_x, name in zip(g_tl, g_x, names, strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, (
            f"fused bwd d{name} mismatch (bias={has_bias}, act={activation}, seg={has_seg}): {_max_abs(a_tl, a_x)}"
        )


def test_causal_conv1d_training_fused_bwd_nonaligned_fp32_dilated():
    """Verify fused split-S backward on non-tile-aligned shapes, dilation>1, and fp32."""
    B, S, D, W, DIL = 2, 700, 130, 4, 2
    key = jax.random.PRNGKey(_SEED + 330)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, S, D), dtype=jnp.float32, scale=0.3)
    w = _randn(k2, (D, W), dtype=jnp.float32, scale=0.25)
    b = _randn(k3, (D,), dtype=jnp.float32, scale=0.1)
    dy_w = _randn(k4, (B, S, D), dtype=jnp.float32, scale=0.25)
    seg0 = jnp.array([0] * 180 + [-1] * 20 + [1] * 300 + [2] * 200, dtype=jnp.int32)
    seg1 = jnp.array([0] * 350 + [-1] * 15 + [1] * 335, dtype=jnp.int32)
    seg = jnp.stack([seg0, seg1], axis=0)

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")

    def loss(fn, x_, w_, b_):
        y = fn(x_, w_, b_, None, seg, dilation=DIL, activation="silu")
        return jnp.sum(y * dy_w)

    g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3)), static_argnums=(0,))(tl, x, w, b)
    g_x = jax.grad(loss, argnums=(1, 2, 3))(xla, x, w, b)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b"), strict=True):
        assert _max_abs(a_tl, a_x) < 1e-4, f"fp32 dilated fused bwd d{name} mismatch: {_max_abs(a_tl, a_x)}"


def test_causal_conv1d_decode_step():
    B, D, W = 8, 256, 4
    key = jax.random.PRNGKey(_SEED + 302)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, 1, D), dtype=jnp.bfloat16, scale=0.3)
    w = _randn(k2, (D, W), dtype=jnp.bfloat16, scale=0.25)
    b = _randn(k3, (D,), dtype=jnp.bfloat16, scale=0.1)
    st = _randn(k4, (B, D, W - 1), dtype=jnp.bfloat16, scale=0.2)

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl, st_tl = tl(x, w, b, st, activation="silu", return_conv_state=True)
    y_x, st_x = xla(x, w, b, st, activation="silu", return_conv_state=True)
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL
    assert _max_abs(st_tl, st_x) < _FP16_FWD_TOL


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("has_seg", [False, True])
def test_causal_conv1d_nemotron35_10240_all_dtypes(dtype, has_seg):
    """Verify Nemotron 3.5 full conv width (C=10240, S=4096, W=4, silu) across bf16/fp16/fp32."""
    B, S, D, W = 1, 4096, 10240, 4
    dtype_off = 0 if dtype == jnp.bfloat16 else (1 if dtype == jnp.float16 else 2)
    key = jax.random.PRNGKey(_SEED + 340 + int(has_seg) * 10 + dtype_off)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, S, D), dtype=dtype, scale=0.3)
    w = _randn(k2, (D, W), dtype=dtype, scale=0.25)
    b = _randn(k3, (D,), dtype=dtype, scale=0.1)
    dy_w = _randn(k4, (B, S, D), dtype=jnp.float32, scale=0.4 / ((B * S) ** 0.5))
    if has_seg:
        seg = jnp.array(
            [0] * 1000 + [-1] * 24 + [1] * 1500 + [2] * 1500 + [-1] * 72,
            dtype=jnp.int32,
        )[None, :]
    else:
        seg = None

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl = jax.jit(lambda x_, w_, b_: tl(x_, w_, b_, None, seg, activation="silu"))(x, w, b)
    y_x = xla(x, w, b, None, seg, activation="silu")
    fwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_FWD_TOL
    bwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_BWD_TOL
    assert _max_abs(y_tl, y_x) < fwd_tol, f"Nemotron 10240 fwd mismatch ({dtype}, seg={has_seg}): {_max_abs(y_tl, y_x)}"

    def loss(fn, x_, w_, b_):
        y = fn(x_, w_, b_, None, seg, activation="silu")
        return jnp.sum(y.astype(jnp.float32) * dy_w)

    g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3)), static_argnums=(0,))(tl, x, w, b)
    g_x = jax.grad(loss, argnums=(1, 2, 3))(xla, x, w, b)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b"), strict=True):
        assert _max_abs(a_tl, a_x) < bwd_tol, (
            f"Nemotron 10240 bwd d{name} mismatch ({dtype}, seg={has_seg}): {_max_abs(a_tl, a_x)}"
        )


@pytest.mark.parametrize("dim", [8192, 2048, 1024])
def test_causal_conv1d_nemotron35_split_channels_bf16(dim):
    """Verify Nemotron 3.5 split Mamba-2 channels (x=8192, B/C=1024, 2048) at S=4096."""
    B, S, W = 1, 4096, 4
    key = jax.random.PRNGKey(_SEED + 360 + dim)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, S, dim), dtype=jnp.bfloat16, scale=0.3)
    w = _randn(k2, (dim, W), dtype=jnp.bfloat16, scale=0.25)
    b = _randn(k3, (dim,), dtype=jnp.bfloat16, scale=0.1)
    dy_w = _randn(k4, (B, S, dim), dtype=jnp.float32, scale=0.4 / ((B * S) ** 0.5))

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl = jax.jit(lambda x_, w_, b_: tl(x_, w_, b_, None, None, activation="silu"))(x, w, b)
    y_x = xla(x, w, b, None, None, activation="silu")
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL

    def loss(fn, x_, w_, b_):
        y = fn(x_, w_, b_, None, None, activation="silu")
        return jnp.sum(y.astype(jnp.float32) * dy_w)

    g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3)), static_argnums=(0,))(tl, x, w, b)
    g_x = jax.grad(loss, argnums=(1, 2, 3))(xla, x, w, b)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b"), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, f"Nemotron split dim={dim} d{name} mismatch: {_max_abs(a_tl, a_x)}"


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("has_seg", [False, True])
def test_causal_conv1d_initial_state_and_segments_all_dtypes(dtype, has_seg):
    """Verify initial_state + return_conv_state + segments across bf16/fp16/fp32 (fwd + bwd)."""
    B, S, D, W = 2, 259, 256, 4
    dtype_off = 0 if dtype == jnp.bfloat16 else (1 if dtype == jnp.float16 else 2)
    key = jax.random.PRNGKey(_SEED + 380 + int(has_seg) * 10 + dtype_off)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    x = _randn(k1, (B, S, D), dtype=dtype, scale=0.3)
    w = _randn(k2, (D, W), dtype=dtype, scale=0.25)
    b = _randn(k3, (D,), dtype=dtype, scale=0.1)
    st = _randn(k4, (B, D, W - 1), dtype=dtype, scale=0.2)
    dy_w = _randn(k5, (B, S, D), dtype=jnp.float32, scale=0.4 / ((B * S) ** 0.5))
    if has_seg:
        seg0 = jnp.array([0] * 100 + [-1] * 9 + [1] * 150, dtype=jnp.int32)
        seg1 = jnp.array([0] * 130 + [1] * 120 + [-1] * 9, dtype=jnp.int32)
        seg = jnp.stack([seg0, seg1], axis=0)
    else:
        seg = None

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl, st_tl = jax.jit(lambda x_, w_, b_, st_: tl(x_, w_, b_, st_, seg, activation="silu", return_conv_state=True))(
        x, w, b, st
    )
    y_x, st_x = xla(x, w, b, st, seg, activation="silu", return_conv_state=True)
    fwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_FWD_TOL
    bwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_BWD_TOL
    assert _max_abs(y_tl, y_x) < fwd_tol
    assert _max_abs(st_tl, st_x) < fwd_tol

    def loss(fn, x_, w_, b_, st_):
        y, nst = fn(x_, w_, b_, st_, seg, activation="silu", return_conv_state=True)
        return jnp.sum(y.astype(jnp.float32) * dy_w) + 0.25 * jnp.sum(nst.astype(jnp.float32))

    g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3, 4)), static_argnums=(0,))(tl, x, w, b, st)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4))(xla, x, w, b, st)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b", "state"), strict=True):
        assert _max_abs(a_tl, a_x) < bwd_tol, (
            f"state+seg d{name} mismatch ({dtype}, seg={has_seg}): {_max_abs(a_tl, a_x)}"
        )


@pytest.mark.parametrize("seq_len", [2, 3, 5, 7, 17, 131])
@pytest.mark.parametrize("width", [1, 2, 4, 5, 8])
def test_causal_conv1d_vec_stream_boundary_lengths_and_widths(seq_len, width):
    """Exercise Phase A/B/C boundaries, non-multiple-of-4 tails, and widths 1..8."""
    B, D = 2, 40  # VEC-aligned (40 % 8 == 0) but not BC-aligned (40 < 256)
    key = jax.random.PRNGKey(_SEED + 410 + seq_len * 13 + width)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = _randn(k1, (B, seq_len, D), dtype=jnp.bfloat16, scale=0.3)
    w = _randn(k2, (D, width), dtype=jnp.bfloat16, scale=0.25)
    b = _randn(k3, (D,), dtype=jnp.bfloat16, scale=0.1)
    dy_w = _randn(k4, (B, seq_len, D), dtype=jnp.float32, scale=0.4 / ((B * seq_len) ** 0.5))
    mid = seq_len // 2
    seg_row = jnp.array([0] * mid + [1] * (seq_len - mid), dtype=jnp.int32)
    seg = jnp.broadcast_to(seg_row[None, :], (B, seq_len))

    tl, xla = _tl("causal_conv1d"), _xla("causal_conv1d")
    y_tl = jax.jit(lambda x_, w_, b_: tl(x_, w_, b_, None, seg, activation="silu"))(x, w, b)
    y_x = xla(x, w, b, None, seg, activation="silu")
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL

    def loss(fn, x_, w_, b_):
        y = fn(x_, w_, b_, None, seg, activation="silu")
        return jnp.sum(y.astype(jnp.float32) * dy_w)

    g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3)), static_argnums=(0,))(tl, x, w, b)
    g_x = jax.grad(loss, argnums=(1, 2, 3))(xla, x, w, b)
    for a_tl, a_x, name in zip(g_tl, g_x, ("x", "w", "b"), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, (
            f"boundary S={seq_len}, W={width} d{name} mismatch: {_max_abs(a_tl, a_x)}"
        )


def test_causal_conv1d_tilelang_registration_and_b300_wave_heuristics():
    """Verify priority=200 GPU registration and B300 148-SM wave-balanced Nemotron 3.5 configs."""
    from ejkernel.kernels._registry import Backend, Platform, kernel_registry
    from ejkernel.kernels._tilelang.causal_conv1d._impl import (
        _MAX_BWD_PARTIALS_BYTES,
        _pick_bwd_vec_config,
        _pick_dwb_reduce_config,
        _pick_fwd_vec_config,
        _pick_vec_split_s,
    )

    specs = [
        spec
        for spec in kernel_registry.list_implementations("causal_conv1d")
        if spec.platform == Platform.TILELANG and spec.backend == Backend.GPU
    ]
    assert len(specs) == 1
    assert specs[0].priority == 200

    for dim in (1024, 2048, 8192, 10240):
        fwd_cfg = _pick_fwd_vec_config(dim, 4, jnp.bfloat16)
        assert fwd_cfg == (8, 128)
        fwd_bc = fwd_cfg[0] * fwd_cfg[1]
        fwd_grid_c = (dim + fwd_bc - 1) // fwd_bc
        fwd_split = _pick_vec_split_s(1, 131072, dim, fwd_bc, min_steps=96)
        assert (fwd_grid_c * fwd_split) % 148 == 0

        bwd_cfg = _pick_bwd_vec_config(dim, 4, jnp.bfloat16, jnp.bfloat16)
        assert bwd_cfg == (4, 128)
        bwd_bc = bwd_cfg[0] * bwd_cfg[1]
        bwd_grid_c = (dim + bwd_bc - 1) // bwd_bc
        max_mem_splits = _MAX_BWD_PARTIALS_BYTES // (4 * 5 * dim)
        bwd_split = _pick_vec_split_s(1, 131072, dim, bwd_bc, min_steps=128, max_total_splits=max_mem_splits)
        assert (bwd_grid_c * bwd_split) % 148 == 0
        assert bwd_split * 5 * dim * 4 <= _MAX_BWD_PARTIALS_BYTES

        red_bc, red_rt = _pick_dwb_reduce_config(dim, bwd_split)
        assert red_rt >= 4
        assert ((dim + red_bc - 1) // red_bc) * 5 >= 148
