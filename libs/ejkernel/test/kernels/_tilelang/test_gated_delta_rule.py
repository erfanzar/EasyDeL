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

"""TileLang parity tests for gated_delta_rule."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import kernel_registry
from ejkernel.modules.operations.gated_delta_rule import GatedDeltaRule, gated_delta_rule
from ejkernel.ops.core import Invocation

from ._helpers import (
    _FP16_BWD_TOL,
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def _gdr_tols(dtype):
    dt = jnp.dtype(dtype)
    if dt == jnp.bfloat16:
        return 3.5e-2, 7.5e-2
    if dt == jnp.float16:
        return max(_FP16_FWD_TOL, 1.5e-2), max(_FP16_BWD_TOL, 3.5e-2)
    return 1.5e-3, 5.0e-3


def test_gated_delta_rule_registry_and_gpu_auto_dispatch():
    """Verify 12-param signature parity and GPU default dispatch to TileLang."""
    assert kernel_registry.validate_signatures("gated_delta_rule")
    tl_impl = _tl("gated_delta_rule")
    xla_impl = _xla("gated_delta_rule")
    assert tl_impl is not xla_impl

    B, S, H, D = 1, 64, 4, 64
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 21), 5)
    q = _randn(ks[0], (B, S, H, D), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(ks[1], (B, S, H, D), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(ks[2], (B, S, H, D), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, S, H)) * 0.7 + 0.1).astype(jnp.bfloat16)
    decay = (jax.random.normal(ks[4], (B, S, H)) * 0.1 - 0.35).astype(jnp.bfloat16)

    op = GatedDeltaRule()
    inv = Invocation(op_id="gated_delta_rule", args=(q, k, v, beta, decay), kwargs={"use_chunked": True})
    gpu_cfg = op.heuristic_cfg_gpu(inv)
    assert gpu_cfg.platform == "tilelang"
    assert gpu_cfg.backend == "gpu"
    assert op.get_impl(gpu_cfg) is tl_impl

    o_auto, sf_auto = gated_delta_rule(q, k, v, beta, decay, return_state=True, platform="auto")
    o_ref, sf_ref = xla_impl(q, k, v, beta, decay, chunk_size=64, use_qk_l2norm=True, use_chunked=True)
    fwd_tol, _ = _gdr_tols(jnp.bfloat16)
    assert _max_abs(o_auto, o_ref) < fwd_tol
    assert _max_abs(sf_auto, sf_ref) < fwd_tol


def test_gated_delta_rule_fwd_bwd():
    B, S, H, Dq, Dv = 1, 6, 2, 16, 16
    key = jax.random.PRNGKey(_SEED + 20)
    ks = jax.random.split(key, 5)
    q = _randn(ks[0], (B, S, H, Dq), scale=0.25)
    k = _randn(ks[1], (B, S, H, Dq), scale=0.25)
    v = _randn(ks[2], (B, S, H, Dv), scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, S, H)) * 0.8 + 0.1).astype(jnp.float16)
    decay = (jax.random.normal(ks[4], (B, S, H)) * 0.1 - 0.5).astype(jnp.float16)
    tl, xla = _tl("gated_delta_rule"), _xla("gated_delta_rule")
    o_tl, sf_tl = tl(q, k, v, beta, decay, use_chunked=False, use_qk_l2norm=True)
    o_x, sf_x = xla(q, k, v, beta, decay, use_chunked=False, use_qk_l2norm=True)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL

    def loss(fn, *args):
        y, st = fn(*args, use_chunked=False, use_qk_l2norm=True)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(tl, q, k, v, beta, decay)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(xla, q, k, v, beta, decay)
    for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta decay".split(), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, f"grad d{name} too large"


@pytest.mark.parametrize("seq_len", [64, 128, 256])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_gated_delta_rule_chunked_wy_fwd_bwd(seq_len, dim, dtype):
    """Chunked WY Tensor-Core (SM100 TMEM tcgen05 on Blackwell, SM80/SM90 elsewhere) fwd + jax.grad bwd parity."""
    B, H = 2, 4
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 100 + seq_len + dim), 6)
    q = _randn(ks[0], (B, seq_len, H, dim), dtype=dtype, scale=0.25)
    k = _randn(ks[1], (B, seq_len, H, dim), dtype=dtype, scale=0.25)
    v = _randn(ks[2], (B, seq_len, H, dim), dtype=dtype, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, seq_len, H)) * 0.6 + 0.1).astype(dtype)
    decay = (jax.random.normal(ks[4], (B, seq_len, H)) * 0.08 - 0.35).astype(dtype)
    h0 = _randn(ks[5], (B, H, dim, dim), dtype=jnp.float32, scale=0.1)

    tl, xla = _tl("gated_delta_rule"), _xla("gated_delta_rule")
    o_tl, sf_tl = jax.jit(
        lambda q_, k_, v_, b_, d_, h_: tl(
            q_, k_, v_, b_, d_, initial_state=h_, chunk_size=64, use_chunked=True, use_qk_l2norm=True
        )
    )(q, k, v, beta, decay, h0)
    o_x, sf_x = jax.jit(
        lambda q_, k_, v_, b_, d_, h_: xla(
            q_, k_, v_, b_, d_, initial_state=h_, chunk_size=64, use_chunked=True, use_qk_l2norm=True
        )
    )(q, k, v, beta, decay, h0)
    fwd_tol, bwd_tol = _gdr_tols(dtype)
    assert o_tl.dtype == dtype
    assert sf_tl.dtype == jnp.float32
    assert _max_abs(o_tl, o_x) < fwd_tol
    assert _max_abs(sf_tl, sf_x) < fwd_tol

    def loss(fn, q_, k_, v_, beta_, decay_, h0_):
        y, st = fn(q_, k_, v_, beta_, decay_, initial_state=h0_, chunk_size=64, use_chunked=True, use_qk_l2norm=True)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    g_tl = jax.jit(lambda *a: jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, *a))(q, k, v, beta, decay, h0)
    g_x = jax.jit(lambda *a: jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, *a))(q, k, v, beta, decay, h0)
    for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta decay h0".split(), strict=True):
        assert jnp.all(jnp.isfinite(a_tl.astype(jnp.float32))), f"non-finite grad d{name}"
        assert _max_abs(a_tl, a_x) < bwd_tol, f"chunked grad d{name} diff {_max_abs(a_tl, a_x)} >= {bwd_tol}"


@pytest.mark.parametrize("use_decay", [True, False])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_gated_delta_rule_chunked_grouped_heads_and_flags(use_decay, use_qk_l2norm):
    """Chunked WY grouped heads (Hq=4, Hv=8, Dq=Dv=128) with decay/l2norm toggles and use_input_dtype_state."""
    B, S, Hq, Hv, D = 2, 128, 4, 8, 128
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 500 + (7 if use_decay else 0) + (19 if use_qk_l2norm else 0)), 5)
    qk_scale = 0.25 if use_qk_l2norm else (0.6 / (D**0.5))
    q = _randn(ks[0], (B, S, Hq, D), dtype=jnp.bfloat16, scale=qk_scale)
    k = _randn(ks[1], (B, S, Hq, D), dtype=jnp.bfloat16, scale=qk_scale)
    v = _randn(ks[2], (B, S, Hv, D), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, S, Hv)) * 0.6 + 0.1).astype(jnp.bfloat16)
    decay = (jax.random.normal(ks[4], (B, S, Hv)) * 0.08 - 0.35).astype(jnp.bfloat16) if use_decay else None

    tl, xla = _tl("gated_delta_rule"), _xla("gated_delta_rule")
    o_tl, sf_tl = jax.jit(
        lambda *a: tl(
            *a,
            chunk_size=64,
            use_chunked=True,
            use_qk_l2norm=use_qk_l2norm,
            use_input_dtype_state=True,
        )
    )(q, k, v, beta, decay)
    o_x, sf_x = jax.jit(
        lambda *a: xla(
            *a,
            chunk_size=64,
            use_chunked=True,
            use_qk_l2norm=use_qk_l2norm,
            use_input_dtype_state=True,
        )
    )(q, k, v, beta, decay)
    fwd_tol, bwd_tol = _gdr_tols(jnp.bfloat16)
    assert sf_tl.dtype == jnp.bfloat16
    assert _max_abs(o_tl, o_x) < fwd_tol
    assert _max_abs(sf_tl, sf_x) < fwd_tol

    def loss(fn, q_, k_, v_, beta_, decay_):
        y, st = fn(q_, k_, v_, beta_, decay_, chunk_size=64, use_chunked=True, use_qk_l2norm=use_qk_l2norm)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    if use_decay:
        g_tl = jax.jit(lambda *a: jax.grad(loss, argnums=(1, 2, 3, 4, 5))(tl, *a))(q, k, v, beta, decay)
        g_x = jax.jit(lambda *a: jax.grad(loss, argnums=(1, 2, 3, 4, 5))(xla, *a))(q, k, v, beta, decay)
        for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta decay".split(), strict=True):
            assert _max_abs(a_tl, a_x) < bwd_tol, f"grouped grad d{name} diff too large"
    else:
        g_tl = jax.jit(lambda q_, k_, v_, b_: jax.grad(loss, argnums=(1, 2, 3, 4))(tl, q_, k_, v_, b_, None))(
            q, k, v, beta
        )
        g_x = jax.jit(lambda q_, k_, v_, b_: jax.grad(loss, argnums=(1, 2, 3, 4))(xla, q_, k_, v_, b_, None))(
            q, k, v, beta
        )
        for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta".split(), strict=True):
            assert _max_abs(a_tl, a_x) < bwd_tol, f"grouped no-decay grad d{name} diff too large"
