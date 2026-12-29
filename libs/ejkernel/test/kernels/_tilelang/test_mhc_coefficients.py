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

"""TileLang GPU forward and backward parity tests for ``mhc_coefficients``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _tl, _xla


@pytest.mark.parametrize("lead", [(1, 1), (1, 64), (2, 129), (4, 16), (8, 512)])
@pytest.mark.parametrize("hc_mult", [2, 4])
def test_mhc_coefficients_forward_and_vjp_parity(lead: tuple[int, ...], hc_mult: int):
    """Verify exact FP32 forward and ``jax.grad`` parity against the XLA reference."""
    mix = hc_mult * (hc_mult + 2)
    keys = jax.random.split(jax.random.PRNGKey(_SEED + 901 + lead[1] + hc_mult), 6)
    logits = jax.random.normal(keys[0], (*lead, mix), dtype=jnp.float32) * 1.2
    base = jax.random.normal(keys[1], (mix,), dtype=jnp.float32) * 0.3
    scale = jax.random.normal(keys[2], (3,), dtype=jnp.float32) * 0.5 + 0.5

    tl = _tl("mhc_coefficients")
    xla = _xla("mhc_coefficients")

    pre_tl, post_tl, comb_tl = jax.jit(lambda l, b, s: tl(l, b, s, hc_mult=hc_mult, n_iters=20, eps=1e-6))(
        logits, base, scale
    )
    pre_x, post_x, comb_x = jax.jit(lambda l, b, s: xla(l, b, s, hc_mult=hc_mult, n_iters=20, eps=1e-6))(
        logits, base, scale
    )

    assert pre_tl.shape == (*lead, hc_mult) and pre_tl.dtype == jnp.float32
    assert post_tl.shape == (*lead, hc_mult) and post_tl.dtype == jnp.float32
    assert comb_tl.shape == (*lead, hc_mult, hc_mult) and comb_tl.dtype == jnp.float32

    assert _max_abs(pre_tl, pre_x) < 1e-5
    assert _max_abs(post_tl, post_x) < 1e-5
    assert _max_abs(comb_tl, comb_x) < 1e-5

    c_pre = jax.random.normal(keys[3], pre_tl.shape, dtype=jnp.float32)
    c_post = jax.random.normal(keys[4], post_tl.shape, dtype=jnp.float32)
    c_comb = jax.random.normal(keys[5], comb_tl.shape, dtype=jnp.float32)

    def _loss(fn, l, b, s):
        p, q, c = fn(l, b, s, hc_mult=hc_mult, n_iters=20, eps=1e-6)
        return jnp.sum(p * c_pre) + jnp.sum(q * c_post) + jnp.sum(c * c_comb)

    g_tl = jax.jit(jax.grad(lambda l, b, s: _loss(tl, l, b, s), argnums=(0, 1, 2)))(logits, base, scale)
    g_x = jax.jit(jax.grad(lambda l, b, s: _loss(xla, l, b, s), argnums=(0, 1, 2)))(logits, base, scale)
    for a, b in zip(g_tl, g_x, strict=True):
        assert _max_abs(a, b) < 1e-4
