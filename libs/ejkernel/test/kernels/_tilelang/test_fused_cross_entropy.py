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

"""TileLang parity tests for fused_cross_entropy."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from ._helpers import _FP16_BWD_TOL, _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


def test_fused_cross_entropy_sparse_fwd_bwd():
    rows, vocab = 4, 64
    key = jax.random.PRNGKey(_SEED + 41)
    k_logits, k_targets = jax.random.split(key)
    logits = _randn(k_logits, (rows, vocab), scale=0.2)
    targets = jax.random.randint(k_targets, (rows,), 0, vocab, dtype=jnp.int32)
    weights = jnp.array([1.0, 1.0, 0.0, 1.0], dtype=jnp.float32)
    kwargs = {"reduction": "mean", "block_v": 64, "block_m": 1}
    tl, xla = _tl("fused_cross_entropy"), _xla("fused_cross_entropy")

    loss_tl, correct_tl = tl(logits, targets, weights, **kwargs)
    loss_xla, correct_xla = xla(logits, targets, weights, **kwargs)
    assert _max_abs(loss_tl, loss_xla) < _FP16_FWD_TOL
    assert _max_abs(correct_tl, correct_xla) < _FP16_FWD_TOL

    g_tl = jax.grad(lambda x: tl(x, targets, weights, **kwargs)[0])(logits)
    g_xla = jax.grad(lambda x: xla(x, targets, weights, **kwargs)[0])(logits)
    assert _max_abs(g_tl, g_xla) < _FP16_BWD_TOL


@pytest.mark.parametrize(
    ("vocab", "dtype"),
    [
        (16384, jnp.bfloat16),  # paired chunks + multi-CTA target-skip fast path
        (6144, jnp.bfloat16),  # odd full chunk count (NUM_CHUNK_PAIRS=1 + HAS_ODD_FULL_CHUNK)
        (4300, jnp.bfloat16),  # paired chunks + unaligned remainder
        (2101, jnp.float16),  # non-VEC-aligned vocab
    ],
)
def test_fused_cross_entropy_wide_vocab_fwd_bwd_parity(vocab, dtype):
    """Wide-vocab paired LDG/STG and CTA-uniform target-skip parity vs XLA."""
    rows = 8
    key = jax.random.PRNGKey(_SEED + vocab)
    k_logits, k_targets = jax.random.split(key)
    logits = _randn(k_logits, (rows, vocab), dtype=dtype, scale=0.5)
    targets = jax.random.randint(k_targets, (rows,), 0, vocab, dtype=jnp.int32)
    targets = targets.at[0].set(0).at[1].set(vocab - 1).at[2].set(-100)
    weights = jnp.array([1.0, 1.0, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0], dtype=jnp.float32)
    kwargs = {"reduction": "mean", "ignore_index": -100, "block_v": 2048, "block_m": 1}
    tl, xla = _tl("fused_cross_entropy"), _xla("fused_cross_entropy")

    loss_tl, correct_tl = jax.jit(lambda x: tl(x, targets, weights, **kwargs))(logits)
    loss_xla, correct_xla = jax.jit(lambda x: xla(x, targets, weights, **kwargs))(logits)
    fwd_tol = 2e-2 if dtype == jnp.bfloat16 else _FP16_FWD_TOL
    bwd_tol = 2e-2 if dtype == jnp.bfloat16 else _FP16_BWD_TOL
    assert bool(jnp.isfinite(loss_tl))
    assert _max_abs(loss_tl, loss_xla) < fwd_tol
    assert _max_abs(correct_tl, correct_xla) < 1e-5

    g_tl = jax.jit(jax.grad(lambda x: tl(x, targets, weights, **kwargs)[0]))(logits)
    g_xla = jax.jit(jax.grad(lambda x: xla(x, targets, weights, **kwargs)[0]))(logits)
    assert bool(jnp.isfinite(g_tl).all())
    assert _max_abs(g_tl, g_xla) < bwd_tol


def test_fused_cross_entropy_wide_label_smoothing_z_loss_parity():
    """Wide-vocab paired path with label_smoothing and z_loss fwd+bwd parity vs XLA."""
    rows, vocab = 8, 16384
    key = jax.random.PRNGKey(_SEED + 99)
    k_logits, k_targets = jax.random.split(key)
    logits = _randn(k_logits, (rows, vocab), dtype=jnp.bfloat16, scale=0.4)
    targets = jax.random.randint(k_targets, (rows,), 0, vocab, dtype=jnp.int32).at[3].set(-100)
    weights = jnp.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.5, 1.0], dtype=jnp.float32)
    kwargs = {
        "reduction": "mean",
        "ignore_index": -100,
        "label_smoothing": 0.1,
        "z_loss": 1e-4,
        "block_v": 2048,
        "block_m": 1,
    }
    tl, xla = _tl("fused_cross_entropy"), _xla("fused_cross_entropy")

    loss_tl, correct_tl = jax.jit(lambda x: tl(x, targets, weights, **kwargs))(logits)
    loss_xla, correct_xla = jax.jit(lambda x: xla(x, targets, weights, **kwargs))(logits)
    assert bool(jnp.isfinite(loss_tl))
    assert _max_abs(loss_tl, loss_xla) < 2e-2
    assert _max_abs(correct_tl, correct_xla) < 1e-5

    g_tl = jax.jit(jax.grad(lambda x: tl(x, targets, weights, **kwargs)[0]))(logits)
    g_xla = jax.jit(jax.grad(lambda x: xla(x, targets, weights, **kwargs)[0]))(logits)
    assert bool(jnp.isfinite(g_tl).all())
    assert _max_abs(g_tl, g_xla) < 2e-2
