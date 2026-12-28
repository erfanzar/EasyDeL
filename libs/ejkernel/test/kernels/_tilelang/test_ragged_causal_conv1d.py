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

"""TileLang GPU parity tests for ragged_causal_conv1d."""

from __future__ import annotations

import ejkernel.kernels._tilelang.ragged_causal_conv1d  # noqa: F401
import jax
import jax.numpy as jnp
import pytest

from ._helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("apply_silu", [True, False])
def test_ragged_causal_conv1d_mixed_prefill_decode_parity(dtype, apply_silu):
    """Mixed prefill + decode + empty req + non-monotone trailing qsl + invalid slots."""
    num_tokens, conv_dim, num_slots, d_conv = 192, 256, 12, 4
    key = jax.random.PRNGKey(_SEED + 901)
    k1, k2, k3 = jax.random.split(key, 3)
    x = _randn(k1, (num_tokens, conv_dim), dtype=dtype, scale=0.3)
    conv_state = _randn(k2, (num_slots, conv_dim, d_conv), dtype=dtype, scale=0.2)
    kernel = _randn(k3, (conv_dim, d_conv), dtype=dtype, scale=0.25)

    # 5 valid requests (lengths 1, 0, 75, 2, 80 -> 158 valid tokens, 34 pad tokens)
    # + 2 trailing invalid/non-monotone qsl entries past distribution[2]=5.
    query_start_loc = jnp.array([0, 1, 1, 76, 78, 158, 40, 12], dtype=jnp.int32)
    state_indices = jnp.array([9, 3, 1, -1, 7, 2, 5], dtype=jnp.int32)
    distribution = jnp.array([1, 4, 5], dtype=jnp.int32)

    tl = _tl("ragged_causal_conv1d")
    xla = _xla("ragged_causal_conv1d")
    out_tl, st_tl = tl(
        x,
        jnp.array(conv_state),
        kernel,
        query_start_loc,
        state_indices,
        distribution,
        d_conv=d_conv,
        apply_silu=apply_silu,
    )
    out_xla, st_xla = xla(
        x,
        jnp.array(conv_state),
        kernel,
        query_start_loc,
        state_indices,
        distribution,
        d_conv=d_conv,
        apply_silu=apply_silu,
    )

    tol = 1e-5 if dtype == jnp.float32 else _FP16_FWD_TOL
    assert out_tl.dtype == dtype
    assert st_tl.dtype == dtype
    assert _max_abs(out_tl, out_xla) < tol
    assert _max_abs(st_tl, st_xla) < tol

    # Untouched pool slots (including empty-req slot 3 and trailing slots 2, 5) stay bitwise equal.
    untouched = jnp.array([0, 2, 3, 4, 5, 6, 8, 10, 11], dtype=jnp.int32)
    assert jnp.array_equal(st_tl[untouched], conv_state[untouched])
    # Padding tokens past 158 must be exact zero.
    assert jnp.array_equal(out_tl[158:], jnp.zeros_like(out_tl[158:]))


def test_ragged_causal_conv1d_decode_continuation_and_jit():
    """Verify multi-step prefill -> decode continuation under jax.jit."""
    conv_dim, num_slots, d_conv = 192, 8, 4
    key = jax.random.PRNGKey(_SEED + 902)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x1 = _randn(k1, (10, conv_dim), dtype=jnp.bfloat16, scale=0.3)
    x2 = _randn(k2, (4, conv_dim), dtype=jnp.bfloat16, scale=0.3)
    st0 = _randn(k3, (num_slots, conv_dim, d_conv), dtype=jnp.bfloat16, scale=0.2)
    kernel = _randn(k4, (conv_dim, d_conv), dtype=jnp.bfloat16, scale=0.25)

    tl_jit = jax.jit(lambda *a: _tl("ragged_causal_conv1d")(*a, d_conv=d_conv, apply_silu=True))
    xla_jit = jax.jit(lambda *a: _xla("ragged_causal_conv1d")(*a, d_conv=d_conv, apply_silu=True))

    qsl1 = jnp.array([0, 5, 8, 8], dtype=jnp.int32)
    si1 = jnp.array([6, 2, -1], dtype=jnp.int32)
    dist1 = jnp.array([0, 2, 2], dtype=jnp.int32)

    y1_tl, st1_tl = tl_jit(x1, jnp.array(st0), kernel, qsl1, si1, dist1)
    y1_x, st1_x = xla_jit(x1, jnp.array(st0), kernel, qsl1, si1, dist1)
    assert _max_abs(y1_tl, y1_x) < _FP16_FWD_TOL
    assert _max_abs(st1_tl, st1_x) < _FP16_FWD_TOL

    # Step 2: row-swapped 1-token decode + padding
    qsl2 = jnp.array([0, 1, 2, 2, 2], dtype=jnp.int32)
    si2 = jnp.array([2, 6, -1, -1], dtype=jnp.int32)
    dist2 = jnp.array([2, 2, 2], dtype=jnp.int32)

    y2_tl, st2_tl = tl_jit(x2, jnp.array(st1_tl), kernel, qsl2, si2, dist2)
    y2_x, st2_x = xla_jit(x2, jnp.array(st1_x), kernel, qsl2, si2, dist2)
    assert _max_abs(y2_tl, y2_x) < _FP16_FWD_TOL
    assert _max_abs(st2_tl, st2_x) < _FP16_FWD_TOL


def test_ragged_causal_conv1d_extreme_negative_silu_finite():
    """Verify overflow-free SiLU stays finite and matches XLA for large negative pre-activations."""
    conv_dim, num_slots, d_conv = 128, 4, 4
    x = jnp.full((8, conv_dim), -40.0, dtype=jnp.bfloat16)
    st0 = jnp.full((num_slots, conv_dim, d_conv), -40.0, dtype=jnp.bfloat16)
    kernel = jnp.ones((conv_dim, d_conv), dtype=jnp.bfloat16)
    qsl = jnp.array([0, 7, 8], dtype=jnp.int32)
    si = jnp.array([0, 1], dtype=jnp.int32)
    dist = jnp.array([0, 2, 2], dtype=jnp.int32)

    y_tl, st_tl = _tl("ragged_causal_conv1d")(x, jnp.array(st0), kernel, qsl, si, dist, d_conv=d_conv, apply_silu=True)
    y_x, st_x = _xla("ragged_causal_conv1d")(x, jnp.array(st0), kernel, qsl, si, dist, d_conv=d_conv, apply_silu=True)
    assert jnp.all(jnp.isfinite(y_tl.astype(jnp.float32)))
    assert _max_abs(y_tl, y_x) < _FP16_FWD_TOL
    assert _max_abs(st_tl, st_x) < _FP16_FWD_TOL

    # Also exercise the fused decode kernel path.
    qsl_d = jnp.array([0, 1, 2], dtype=jnp.int32)
    dist_d = jnp.array([2, 2, 2], dtype=jnp.int32)
    yd_tl, std_tl = _tl("ragged_causal_conv1d")(
        x[:2], jnp.array(st_tl), kernel, qsl_d, si, dist_d, d_conv=d_conv, apply_silu=True
    )
    yd_x, std_x = _xla("ragged_causal_conv1d")(
        x[:2], jnp.array(st_x), kernel, qsl_d, si, dist_d, d_conv=d_conv, apply_silu=True
    )
    assert jnp.all(jnp.isfinite(yd_tl.astype(jnp.float32)))
    assert _max_abs(yd_tl, yd_x) < _FP16_FWD_TOL
    assert _max_abs(std_tl, std_x) < _FP16_FWD_TOL
