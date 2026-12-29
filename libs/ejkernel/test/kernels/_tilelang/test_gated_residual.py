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

"""TileLang GPU forward and backward parity tests for ``gated_residual_mix_mean`` and ``gated_residual_inject``."""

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
