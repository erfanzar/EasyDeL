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

"""TileLang parity and Blackwell SM100 TMEM tests for ``kda_chunk``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import Platform, kernel_registry
from ejkernel.modules.operations import KdaChunk, KdaChunkConfig, kda_chunk

from ._helpers import _FP16_BWD_TOL, _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


@pytest.mark.parametrize(("k_dim", "v_dim"), [(64, 64), (128, 128), (64, 128), (128, 64)])
@pytest.mark.parametrize("precision", ["highest", "default"])
def test_kda_chunk_fwd_bwd_and_segments(k_dim: int, v_dim: int, precision: str):
    """Verify SM100 TMEM tcgen05 / WGMMA forward + backward parity with packed segments."""
    B, H, L = 1, 4, 128
    key = jax.random.PRNGKey(_SEED + 321 + k_dim + v_dim * 3 + (1 if precision == "default" else 0))
    ks = jax.random.split(key, 6)
    q = _randn(ks[0], (B, H, L, k_dim), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(ks[1], (B, H, L, k_dim), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(ks[2], (B, H, L, v_dim), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, H, L)) * 0.7 + 0.1).astype(jnp.float32)
    decay = (-jax.random.uniform(ks[4], (B, H, L, k_dim)) * 0.6 - 0.05).astype(jnp.float32)
    h0 = _randn(ks[5], (B, H, k_dim, v_dim), dtype=jnp.float32, scale=0.1)
    seg = jnp.concatenate(
        [jnp.zeros((B, 50), jnp.int32), jnp.ones((B, 60), jnp.int32), -jnp.ones((B, 18), jnp.int32)],
        axis=1,
    )

    tl, xla = _tl("kda_chunk"), _xla("kda_chunk")
    o_tl, sf_tl = tl(q, k, v, beta, decay, h0, seg, chunk_size=64, precision=precision)
    o_x, sf_x = xla(q, k, v, beta, decay, h0, seg, chunk_size=64, precision=precision)
    fwd_tol = _FP16_FWD_TOL if precision == "highest" else 3e-2
    bwd_tol = _FP16_BWD_TOL if precision == "highest" else 6e-2
    assert _max_abs(o_tl, o_x) < fwd_tol
    assert _max_abs(sf_tl, sf_x) < fwd_tol

    def loss(fn, q_, k_, v_, b_, g_, h0_):
        y, sf = fn(q_, k_, v_, b_, g_, h0_, seg, chunk_size=64, precision=precision)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(sf.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, k, v, beta, decay, h0)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, k, v, beta, decay, h0)
    for a_tl, a_x, name in zip(g_tl, g_x, ("q", "k", "v", "beta", "decay", "h0"), strict=True):
        assert _max_abs(a_tl, a_x) < bwd_tol, f"grad d{name} mismatch: {_max_abs(a_tl, a_x)}"


@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_kda_chunk_chunk_states_and_unsegmented_fwd_bwd(chunk_size: int, dtype):
    """Verify chunk_size=64/128, return_chunk_states=True, and bf16/fp16/fp32 fwd+bwd parity."""
    B, H, L, K, V = 1, 2, 192, 128, 128
    key = jax.random.PRNGKey(_SEED + 511 + chunk_size)
    ks = jax.random.split(key, 6)
    q = _randn(ks[0], (B, H, L, K), dtype=dtype, scale=0.25)
    k = _randn(ks[1], (B, H, L, K), dtype=dtype, scale=0.25)
    v = _randn(ks[2], (B, H, L, V), dtype=dtype, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, H, L)) * 0.6 + 0.1).astype(jnp.float32)
    decay = (-jax.random.uniform(ks[4], (B, H, L, K)) * 2.5 - 0.05).astype(jnp.float32)
    h0 = _randn(ks[5], (B, H, K, V), dtype=jnp.float32, scale=0.1)

    tl, xla = _tl("kda_chunk"), _xla("kda_chunk")
    o_tl, sf_tl, cs_tl = tl(q, k, v, beta, decay, h0, chunk_size=chunk_size, return_chunk_states=True)
    o_x, sf_x, cs_x = xla(q, k, v, beta, decay, h0, chunk_size=chunk_size, return_chunk_states=True)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL
    assert _max_abs(cs_tl, cs_x) < _FP16_FWD_TOL

    def loss(fn, q_, k_, v_, b_, g_, h0_):
        y, sf, cs = fn(q_, k_, v_, b_, g_, h0_, chunk_size=chunk_size, return_chunk_states=True)
        return jnp.sum(y) + 0.1 * jnp.sum(sf) + 0.05 * jnp.sum(cs)

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, k, v, beta, decay, h0)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, k, v, beta, decay, h0)
    for a_tl, a_x, name in zip(g_tl, g_x, ("q", "k", "v", "beta", "decay", "h0"), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, f"grad d{name} mismatch: {_max_abs(a_tl, a_x)}"


def test_kda_chunk_public_op_gpu_default_dispatch():
    """Verify kda_chunk registers at priority=200 and selects TileLang by default on NVIDIA GPU."""
    assert kernel_registry.validate_signatures("kda_chunk") is True
    op = KdaChunk()
    impl_auto = op.get_impl(KdaChunkConfig(platform="auto"))
    impl_tl = kernel_registry.get("kda_chunk", platform=Platform.TILELANG)
    assert impl_auto is impl_tl

    B, H, L, K, V = 1, 2, 128, 64, 64
    key = jax.random.PRNGKey(_SEED + 777)
    ks = jax.random.split(key, 5)
    q = _randn(ks[0], (B, H, L, K), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(ks[1], (B, H, L, K), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(ks[2], (B, H, L, V), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, H, L)) * 0.6 + 0.1).astype(jnp.float32)
    decay = (-jax.random.uniform(ks[4], (B, H, L, K)) * 0.5 - 0.05).astype(jnp.float32)

    o_auto, sf_auto = kda_chunk(q, k, v, beta, decay, chunk_size=64)
    o_xla, sf_xla = kda_chunk(q, k, v, beta, decay, chunk_size=64, platform="xla")
    assert _max_abs(o_auto, o_xla) < _FP16_FWD_TOL
    assert _max_abs(sf_auto, sf_xla) < _FP16_FWD_TOL


@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_kda_chunk_default_128_unsegmented_l2norm(use_qk_l2norm: bool):
    """Verify aligned unsegmented K=128 V=128 default-precision SM100 fast path for both use_qk_l2norm modes."""
    B, H, L, K, V = 1, 4, 256, 128, 128
    key = jax.random.PRNGKey(_SEED + 919 + (1 if use_qk_l2norm else 0))
    ks = jax.random.split(key, 6)
    q = _randn(ks[0], (B, H, L, K), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(ks[1], (B, H, L, K), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(ks[2], (B, H, L, V), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, H, L)) * 0.6 + 0.1).astype(jnp.float32)
    decay = (-jax.random.uniform(ks[4], (B, H, L, K)) * 0.5 - 0.05).astype(jnp.float32)
    h0 = _randn(ks[5], (B, H, K, V), dtype=jnp.float32, scale=0.1)

    tl, xla = _tl("kda_chunk"), _xla("kda_chunk")
    o_tl, sf_tl = tl(q, k, v, beta, decay, h0, chunk_size=64, use_qk_l2norm=use_qk_l2norm, precision="default")
    o_x, sf_x = xla(q, k, v, beta, decay, h0, chunk_size=64, use_qk_l2norm=use_qk_l2norm, precision="default")
    assert _max_abs(o_tl, o_x) < 3e-2
    assert _max_abs(sf_tl, sf_x) < 3e-2

    def loss(fn, q_, k_, v_, b_, g_, h0_):
        y, sf = fn(q_, k_, v_, b_, g_, h0_, chunk_size=64, use_qk_l2norm=use_qk_l2norm, precision="default")
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(sf.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, k, v, beta, decay, h0)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, k, v, beta, decay, h0)
    for a_tl, a_x, name in zip(g_tl, g_x, ("q", "k", "v", "beta", "decay", "h0"), strict=True):
        assert _max_abs(a_tl, a_x) < 6e-2, f"grad d{name} mismatch: {_max_abs(a_tl, a_x)}"
