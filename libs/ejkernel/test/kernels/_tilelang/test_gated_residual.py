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

"""TileLang GPU forward and backward parity tests for ``gated_residual_*`` operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _tl, _xla


@pytest.mark.parametrize(
    "lead,hc,hidden",
    [
        ((1, 16), 4, 2048),
        ((2, 33), 4, 2560),
        ((64,), 4, 512),
        ((1, 7), 4, 37),
        ((2, 11), 2, 128),
        ((1, 9), 8, 64),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_gated_residual_mix_mean_forward_and_vjp_parity(lead: tuple[int, ...], hc: int, hidden: int, dtype):
    """Verify exact forward and VJP parity for 128-bit and scalar ``gated_residual_mix_mean``."""
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 941 + hc * 17 + hidden), 3)
    up_logits = (jax.random.normal(keys[0], (*lead, hc * hidden)) * 1.5).astype(dtype)
    normed = (jax.random.normal(keys[1], (*lead, hc * hidden)) * 0.5).astype(dtype)
    cot = jax.random.normal(keys[2], (*lead, hidden), dtype=jnp.float32)

    tl = _tl("gated_residual_mix_mean")
    xla = _xla("gated_residual_mix_mean")

    got = jax.jit(lambda u, n: tl(u, n, hc_count=hc))(up_logits, normed)
    want = jax.jit(lambda u, n: xla(u, n, hc_count=hc))(up_logits, normed)

    assert got.shape == (*lead, hidden) and got.dtype == dtype
    tol = 1e-5 if dtype == jnp.float32 else 2e-2
    assert _max_abs(got, want) < tol

    g_tl = jax.jit(jax.grad(lambda u, n: jnp.sum(tl(u, n, hc_count=hc).astype(jnp.float32) * cot), argnums=(0, 1)))(
        up_logits, normed
    )
    g_x = jax.jit(jax.grad(lambda u, n: jnp.sum(xla(u, n, hc_count=hc).astype(jnp.float32) * cot), argnums=(0, 1)))(
        up_logits, normed
    )

    for a, b in zip(g_tl, g_x, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        if dtype == jnp.float32:
            assert _max_abs(a, b) < 1e-4
        else:
            rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
                float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
            )
            assert rel < 2e-2


@pytest.mark.parametrize(
    "lead,hc,hidden",
    [
        ((1, 16), 4, 2048),
        ((2, 33), 4, 2560),
        ((64,), 4, 512),
        ((1, 7), 4, 37),
        ((2, 11), 2, 128),
        ((1, 9), 8, 64),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_gated_residual_inject_forward_and_vjp_parity(lead: tuple[int, ...], hc: int, hidden: int, dtype):
    """Verify exact forward and VJP parity (including zero-copy ``d_hyper``) for ``gated_residual_inject``."""
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 953 + hc * 19 + hidden), 4)
    hyper = (jax.random.normal(keys[0], (*lead, hc * hidden)) * 0.5).astype(dtype)
    sublayer = (jax.random.normal(keys[1], (*lead, hidden)) * 0.5).astype(dtype)
    weights = (2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (*lead, hc)))).astype(dtype)
    cot = jax.random.normal(keys[3], (*lead, hc * hidden), dtype=jnp.float32)

    tl = _tl("gated_residual_inject")
    xla = _xla("gated_residual_inject")

    got = jax.jit(tl)(hyper, sublayer, weights)
    want = jax.jit(xla)(hyper, sublayer, weights)

    assert got.shape == hyper.shape and got.dtype == dtype
    tol = 1e-5 if dtype == jnp.float32 else 2e-2
    assert _max_abs(got, want) < tol

    g_tl = jax.jit(jax.grad(lambda x, y, w: jnp.sum(tl(x, y, w).astype(jnp.float32) * cot), argnums=(0, 1, 2)))(
        hyper, sublayer, weights
    )
    g_x = jax.jit(jax.grad(lambda x, y, w: jnp.sum(xla(x, y, w).astype(jnp.float32) * cot), argnums=(0, 1, 2)))(
        hyper, sublayer, weights
    )

    for a, b in zip(g_tl, g_x, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        if dtype == jnp.float32:
            assert _max_abs(a, b) < 1e-4
        else:
            rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
                float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
            )
            assert rel < 2e-2


@pytest.mark.parametrize(
    "lead,hc,hidden",
    [
        ((1, 16), 4, 2048),
        ((2, 33), 4, 2560),
        ((64,), 4, 512),
        ((1, 7), 4, 37),
        ((2, 11), 2, 128),
        ((1, 9), 8, 64),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("has_weight", [True, False])
def test_gated_residual_inject_rms_norm_forward_and_vjp_parity(
    lead: tuple[int, ...],
    hc: int,
    hidden: int,
    dtype,
    has_weight: bool,
):
    """Verify exact forward and VJP parity for fused ``gated_residual_inject_rms_norm``."""
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 967 + hc * 23 + hidden), 6)
    hyper = (jax.random.normal(keys[0], (*lead, hc * hidden)) * 0.5).astype(dtype)
    sublayer = (jax.random.normal(keys[1], (*lead, hidden)) * 0.5).astype(dtype)
    weights = (2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (*lead, hc)))).astype(dtype)
    norm_weight = (jax.random.normal(keys[3], (hc * hidden,)) * 0.1).astype(dtype) if has_weight else None
    cot_upd = jax.random.normal(keys[4], (*lead, hc * hidden), dtype=jnp.float32)
    cot_norm = jax.random.normal(keys[5], (*lead, hc * hidden), dtype=jnp.float32)

    tl = _tl("gated_residual_inject_rms_norm")
    xla = _xla("gated_residual_inject_rms_norm")
    kw = dict(eps=1e-6, scale_offset=1.0, fp32_scale=False, compute_dtype=jnp.float32, output_dtype=dtype)

    upd_tl, norm_tl = jax.jit(lambda x, y, w, nw: tl(x, y, w, nw, **kw))(hyper, sublayer, weights, norm_weight)
    upd_x, norm_x = jax.jit(lambda x, y, w, nw: xla(x, y, w, nw, **kw))(hyper, sublayer, weights, norm_weight)

    assert upd_tl.shape == hyper.shape and upd_tl.dtype == dtype
    assert norm_tl.shape == hyper.shape and norm_tl.dtype == dtype
    if dtype == jnp.float32:
        assert _max_abs(upd_tl, upd_x) < 1e-5
        assert _max_abs(norm_tl, norm_x) < 1e-5
    else:
        assert _max_abs(upd_tl, upd_x) < 2e-2
        upd_rel = float(jnp.linalg.norm((upd_tl.astype(jnp.float32) - upd_x.astype(jnp.float32)).ravel())) / (
            float(jnp.linalg.norm(upd_x.astype(jnp.float32).ravel())) + 1e-12
        )
        norm_rel = float(jnp.linalg.norm((norm_tl.astype(jnp.float32) - norm_x.astype(jnp.float32)).ravel())) / (
            float(jnp.linalg.norm(norm_x.astype(jnp.float32).ravel())) + 1e-12
        )
        assert upd_rel < 5e-3
        assert norm_rel < 5e-3
        assert bool(jnp.allclose(norm_tl.astype(jnp.float32), norm_x.astype(jnp.float32), rtol=2e-2, atol=2e-2))

    def _loss_tl(x, y, w, nw):
        u, n = tl(x, y, w, nw, **kw)
        return jnp.sum(u.astype(jnp.float32) * cot_upd) + jnp.sum(n.astype(jnp.float32) * cot_norm)

    def _loss_xla(x, y, w, nw):
        u, n = xla(x, y, w, nw, **kw)
        return jnp.sum(u.astype(jnp.float32) * cot_upd) + jnp.sum(n.astype(jnp.float32) * cot_norm)

    argnums = (0, 1, 2, 3) if has_weight else (0, 1, 2)
    g_tl = jax.jit(jax.grad(_loss_tl, argnums=argnums))(hyper, sublayer, weights, norm_weight)
    g_x = jax.jit(jax.grad(_loss_xla, argnums=argnums))(hyper, sublayer, weights, norm_weight)

    for a, b in zip(g_tl, g_x, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        if dtype == jnp.float32:
            assert _max_abs(a, b) < 1e-4
        else:
            rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
                float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
            )
            assert rel < 2e-2


@pytest.mark.parametrize("mode", ["zero_upd", "zero_norm", "scale_offset_0"])
def test_gated_residual_inject_rms_norm_edge_modes(mode: str):
    """Verify edge cotangents (single-branch gradient) and ``scale_offset=0`` parity."""
    lead, hc, hidden, dtype = (1, 24), 4, 2048, jnp.bfloat16
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 983), 6)
    hyper = (jax.random.normal(keys[0], (*lead, hc * hidden)) * 0.5).astype(dtype)
    sublayer = (jax.random.normal(keys[1], (*lead, hidden)) * 0.5).astype(dtype)
    weights = (2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (*lead, hc)))).astype(dtype)
    norm_weight = (1.0 + jax.random.normal(keys[3], (hc * hidden,)) * 0.1).astype(dtype)
    cot_upd = (
        jnp.zeros_like(hyper, dtype=jnp.float32)
        if mode == "zero_upd"
        else jax.random.normal(keys[4], (*lead, hc * hidden), dtype=jnp.float32)
    )
    cot_norm = (
        jnp.zeros_like(hyper, dtype=jnp.float32)
        if mode == "zero_norm"
        else jax.random.normal(keys[5], (*lead, hc * hidden), dtype=jnp.float32)
    )
    scale_offset = 0.0 if mode == "scale_offset_0" else 1.0
    kw = dict(eps=1e-6, scale_offset=scale_offset, fp32_scale=(mode == "scale_offset_0"), compute_dtype=jnp.float32)

    tl = _tl("gated_residual_inject_rms_norm")
    xla = _xla("gated_residual_inject_rms_norm")

    def _loss(fn):
        def _inner(x, y, w, nw):
            u, n = fn(x, y, w, nw, **kw)
            return jnp.sum(u.astype(jnp.float32) * cot_upd) + jnp.sum(n.astype(jnp.float32) * cot_norm)

        return _inner

    g_tl = jax.jit(jax.grad(_loss(tl), argnums=(0, 1, 2, 3)))(hyper, sublayer, weights, norm_weight)
    g_x = jax.jit(jax.grad(_loss(xla), argnums=(0, 1, 2, 3)))(hyper, sublayer, weights, norm_weight)
    for a, b in zip(g_tl, g_x, strict=True):
        rel = float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel())) / (
            float(jnp.linalg.norm(b.astype(jnp.float32).ravel())) + 1e-12
        )
        assert rel < 2e-2
