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

"""TileLang GPU forward and backward parity tests for ``mhc_collapse`` and ``mhc_expand``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _tl, _xla


@pytest.mark.parametrize(
    "batch,seq,hc,width",
    [
        (1, 1, 4, 640),
        (1, 16, 4, 512),
        (1, 33, 4, 640),
        (1, 33, 4, 1280),
        (1, 33, 4, 2688),
        (2, 33, 4, 5120),
        (1, 7, 4, 37),
        (1, 8, 2, 256),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_mhc_expand_forward_and_vjp_parity(batch: int, seq: int, hc: int, width: int, dtype):
    """Verify exact forward and VJP parity for 128-bit and scalar ``mhc_expand``."""
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 911 + seq + width), 5)
    x = (jax.random.normal(keys[0], (batch, seq, hc, width)) * 0.5).astype(dtype)
    out = (jax.random.normal(keys[1], (batch, seq, width)) * 0.5).astype(dtype)
    post = jax.nn.sigmoid(jax.random.normal(keys[2], (batch, seq, hc), dtype=jnp.float32)) * 2.0
    comb = jax.nn.softmax(jax.random.normal(keys[3], (batch, seq, hc, hc), dtype=jnp.float32), axis=-1)

    tl = _tl("mhc_expand")
    xla = _xla("mhc_expand")

    got = jax.jit(tl)(x, out, post, comb)
    want = jax.jit(xla)(x, out, post, comb)

    assert got.shape == x.shape and got.dtype == dtype
    tol = 1e-5 if dtype == jnp.float32 else 1e-2
    assert _max_abs(got, want) < tol

    if width <= 2688:
        cot = jax.random.normal(keys[4], x.shape, dtype=jnp.float32)
        g_tl = jax.jit(jax.grad(lambda *a: jnp.sum(tl(*a).astype(jnp.float32) * cot), argnums=(0, 1, 2, 3)))(
            x, out, post, comb
        )
        g_x = jax.jit(jax.grad(lambda *a: jnp.sum(xla(*a).astype(jnp.float32) * cot), argnums=(0, 1, 2, 3)))(
            x, out, post, comb
        )
        gtol = 1e-4 if dtype == jnp.float32 else 5e-2
        for a, b in zip(g_tl, g_x, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
                float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
            )
            if dtype == jnp.float32:
                assert _max_abs(a, b) < gtol
            else:
                assert rel < gtol


@pytest.mark.parametrize(
    "batch,seq,hc,width",
    [
        (1, 1, 4, 640),
        (1, 16, 4, 512),
        (1, 33, 4, 640),
        (2, 48, 4, 2048),
        (1, 33, 4, 1280),
        (1, 33, 4, 2688),
        (2, 9, 4, 37),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_mhc_collapse_forward_and_vjp_parity(batch: int, seq: int, hc: int, width: int, dtype):
    """Verify forward and VJP parity for two-stage 128-bit ``mhc_collapse``."""
    mix = hc * (hc + 2)
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 929 + seq + width), 7)
    x = (jax.random.normal(keys[0], (batch, seq, hc, width)) * 0.5).astype(dtype)
    fn = (jax.random.normal(keys[1], (mix, hc, width)) * 0.05).astype(dtype)
    base = (jax.random.normal(keys[2], (mix,)) * 0.2).astype(dtype)
    scale = (jax.random.normal(keys[3], (3,)) * 0.3 + 0.5).astype(dtype)

    tl = _tl("mhc_collapse")
    xla = _xla("mhc_collapse")

    post_tl, comb_tl, col_tl = jax.jit(lambda *a: tl(*a, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6))(x, fn, base, scale)
    post_x, comb_x, col_x = jax.jit(lambda *a: xla(*a, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6))(x, fn, base, scale)

    assert post_tl.shape == (batch, seq, hc) and post_tl.dtype == jnp.float32
    assert comb_tl.shape == (batch, seq, hc, hc) and comb_tl.dtype == jnp.float32
    assert col_tl.shape == (batch, seq, width) and col_tl.dtype == dtype

    gate_tol = 1e-4 if dtype == jnp.float32 else 2e-3
    col_tol = 1e-4 if dtype == jnp.float32 else 2e-2
    assert _max_abs(post_tl, post_x) < gate_tol
    assert _max_abs(comb_tl, comb_x) < gate_tol
    assert _max_abs(col_tl, col_x) < col_tol

    c_post = jax.random.normal(keys[4], post_tl.shape, dtype=jnp.float32)
    c_comb = jax.random.normal(keys[5], comb_tl.shape, dtype=jnp.float32)
    c_col = jax.random.normal(keys[6], col_tl.shape, dtype=jnp.float32)

    def _loss(op, x_, fn_, b_, s_):
        p, c, y = op(x_, fn_, b_, s_, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6)
        return jnp.sum(p * c_post) + jnp.sum(c * c_comb) + jnp.sum(y.astype(jnp.float32) * c_col)

    g_tl = jax.jit(jax.grad(lambda *a: _loss(tl, *a), argnums=(0, 1, 2, 3)))(x, fn, base, scale)
    g_x = jax.jit(jax.grad(lambda *a: _loss(xla, *a), argnums=(0, 1, 2, 3)))(x, fn, base, scale)
    for a, b in zip(g_tl, g_x, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        if dtype == jnp.float32:
            assert _max_abs(a, b) < 1e-4
        else:
            rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
                float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
            )
            assert rel < 5e-2
