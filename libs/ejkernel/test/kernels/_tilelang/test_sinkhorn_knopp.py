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

"""TileLang GPU forward and backward parity tests for ``sinkhorn_knopp``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _SEED, _max_abs, _max_rel, _tl, _xla


@pytest.mark.parametrize("shape", [(1, 1, 4, 4), (1, 64, 4, 4), (2, 129, 4, 4), (1, 16, 8, 8)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_sinkhorn_knopp_forward_and_vjp_parity(shape: tuple[int, ...], dtype):
    """Verify exact forward and ``jax.grad`` parity against the XLA reference."""
    key = jax.random.PRNGKey(_SEED + 809 + shape[1] + shape[2])
    logits = jax.random.normal(key, shape, dtype=jnp.float32) * 1.5
    matrix = (jax.nn.softmax(logits, axis=-1) + 1e-6).astype(dtype)

    tl = _tl("sinkhorn_knopp")
    xla = _xla("sinkhorn_knopp")

    out_tl = jax.jit(lambda x: tl(x, n_iters=20, eps=1e-6))(matrix)
    out_x = jax.jit(lambda x: xla(x, n_iters=20, eps=1e-6))(matrix)

    assert out_tl.shape == shape
    assert out_tl.dtype == dtype
    tol = 1e-5 if dtype == jnp.float32 else 1e-2
    assert _max_abs(out_tl, out_x) < tol

    cotangent = jax.random.normal(jax.random.PRNGKey(_SEED + 811), shape, dtype=jnp.float32)
    grad_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, n_iters=20, eps=1e-6).astype(jnp.float32) * cotangent)))(matrix)
    grad_x = jax.jit(jax.grad(lambda x: jnp.sum(xla(x, n_iters=20, eps=1e-6).astype(jnp.float32) * cotangent)))(matrix)
    assert grad_tl.shape == shape and grad_tl.dtype == dtype
    if dtype == jnp.float32:
        # Gradients can reach |grad|~40-200 on steep softmax inputs (1 FP32 ULP ~ 1.5e-5 at 200);
        # require < 5e-6 relative error (20x tighter than TPU Pallas's 1e-4 * scale) and <= 1e-5 floor.
        scale = max(1.0, float(jnp.abs(grad_x).max()))
        assert _max_abs(grad_tl, grad_x) < 5e-6 * scale
        assert _max_rel(grad_tl, grad_x) < 5e-6
    else:
        assert _max_abs(grad_tl, grad_x) < 3e-2
        # Anchor BF16 grads against true FP32 differentiation on the exact same BF16 inputs.
        grad_f32_ref = jax.jit(jax.grad(lambda x: jnp.sum(xla(x, n_iters=20, eps=1e-6) * cotangent)))(
            matrix.astype(jnp.float32)
        )
        assert _max_rel(grad_tl, grad_f32_ref) < 2e-2
        assert _max_rel(grad_x, grad_f32_ref) < 2e-2


@pytest.mark.parametrize("n_iters", [1, 2, 20])
def test_sinkhorn_knopp_bwd_niters_parity(n_iters: int):
    """Verify native TileLang backward parity across n_iters=1, 2, 20."""
    key = jax.random.PRNGKey(_SEED + 829 + n_iters)
    shape = (2, 257, 4, 4)
    logits = jax.random.normal(key, shape, dtype=jnp.float32) * 1.5
    matrix = jax.nn.softmax(logits, axis=-1) + 1e-6
    cotangent = jax.random.normal(jax.random.PRNGKey(_SEED + 839 + n_iters), shape, dtype=jnp.float32)
    tl, xla = _tl("sinkhorn_knopp"), _xla("sinkhorn_knopp")
    grad_tl = jax.jit(jax.grad(lambda x: jnp.sum(tl(x, n_iters=n_iters, eps=1e-6) * cotangent)))(matrix)
    grad_x = jax.jit(jax.grad(lambda x: jnp.sum(xla(x, n_iters=n_iters, eps=1e-6) * cotangent)))(matrix)
    scale = max(1.0, float(jnp.abs(grad_x).max()))
    assert _max_abs(grad_tl, grad_x) < 5e-6 * scale
    assert _max_rel(grad_tl, grad_x) < 5e-6


def test_sinkhorn_knopp_tiny_eps_matches_xla():
    """Verify sub-1e-12 eps values are not collapsed to 0.0 in the prim cache key."""
    key = jax.random.PRNGKey(_SEED + 823)
    matrix = jax.nn.softmax(jax.random.normal(key, (1, 16, 4, 4), dtype=jnp.float32) * 2.0, axis=-1) + 1e-14
    tl = _tl("sinkhorn_knopp")
    xla = _xla("sinkhorn_knopp")
    for eps in (0.0, 1e-15, 1e-12):
        out_tl = jax.jit(lambda x, e=eps: tl(x, n_iters=20, eps=e))(matrix)
        out_x = jax.jit(lambda x, e=eps: xla(x, n_iters=20, eps=e))(matrix)
        assert _max_abs(out_tl, out_x) < 1e-5
