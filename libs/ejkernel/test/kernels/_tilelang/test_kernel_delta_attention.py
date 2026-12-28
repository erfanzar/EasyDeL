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

"""TileLang parity and GPU dispatch tests for ``kernel_delta_attention``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import Platform, kernel_registry
from ejkernel.modules.operations import (
    KernelDeltaAttention,
    KernelDeltaAttentionConfig,
    kernel_delta_attention,
)

from ._helpers import (
    _FP16_BWD_TOL,
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def test_kernel_delta_attention_fwd_bwd():
    B, S, H, Dq, Dv = 1, 6, 2, 16, 16
    key = jax.random.PRNGKey(_SEED + 21)
    ks = jax.random.split(key, 5)
    q = _randn(ks[0], (B, S, H, Dq), scale=0.25)
    k = _randn(ks[1], (B, S, H, Dq), scale=0.25)
    v = _randn(ks[2], (B, S, H, Dv), scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, S, H)) * 0.8 + 0.1).astype(jnp.float16)
    decay = (jax.random.normal(ks[4], (B, S, H)) * 0.1 - 0.5).astype(jnp.float16)
    kwargs = {"softmax_scale": 0.3, "use_chunked": False, "use_qk_l2norm": True}
    tl, xla = _tl("kernel_delta_attention"), _xla("kernel_delta_attention")
    o_tl, sf_tl = tl(q, k, v, beta, decay, **kwargs)
    o_x, sf_x = xla(q, k, v, beta, decay, **kwargs)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL

    def loss(fn, *args):
        y, st = fn(*args, **kwargs)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(tl, q, k, v, beta, decay)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(xla, q, k, v, beta, decay)
    for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta decay".split(), strict=True):
        assert _max_abs(a_tl, a_x) < _FP16_BWD_TOL, f"grad d{name} too large"


@pytest.mark.parametrize("dim", [64, 128])
def test_kernel_delta_attention_chunked_sm100_fwd_bwd_and_dispatch(dim: int):
    """Verify chunked KDA parity on D=64/128 and GPU default dispatch to Platform.TILELANG."""
    assert kernel_registry.validate_signatures("kernel_delta_attention") is True
    op = KernelDeltaAttention()
    impl_auto = op.get_impl(KernelDeltaAttentionConfig(platform="auto"))
    impl_tl = kernel_registry.get("kernel_delta_attention", platform=Platform.TILELANG)
    assert impl_auto is impl_tl

    B, S, H = 1, 128, 4
    key = jax.random.PRNGKey(_SEED + 91 + dim)
    ks = jax.random.split(key, 5)
    q = _randn(ks[0], (B, S, H, dim), dtype=jnp.bfloat16, scale=0.25)
    k = _randn(ks[1], (B, S, H, dim), dtype=jnp.bfloat16, scale=0.25)
    v = _randn(ks[2], (B, S, H, dim), dtype=jnp.bfloat16, scale=0.25)
    beta = (jax.random.uniform(ks[3], (B, S, H)) * 0.7 + 0.1).astype(jnp.bfloat16)
    decay = (jax.random.normal(ks[4], (B, S, H)) * 0.1 - 0.5).astype(jnp.bfloat16)

    o_auto, sf_auto = kernel_delta_attention(q, k, v, beta, decay, chunk_size=64, return_state=True)
    o_xla, sf_xla = kernel_delta_attention(q, k, v, beta, decay, chunk_size=64, return_state=True, platform="xla")
    assert _max_abs(o_auto, o_xla) < 3e-2
    assert _max_abs(sf_auto, sf_xla) < 3e-2

    def loss(fn, *args):
        y, st = fn(*args, chunk_size=64, use_chunked=True, use_qk_l2norm=True)
        return jnp.sum(y.astype(jnp.float32)) + 0.125 * jnp.sum(st.astype(jnp.float32))

    tl, xla = _tl("kernel_delta_attention"), _xla("kernel_delta_attention")
    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(tl, q, k, v, beta, decay)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(xla, q, k, v, beta, decay)
    for a_tl, a_x, name in zip(g_tl, g_x, "q k v beta decay".split(), strict=True):
        assert _max_abs(a_tl, a_x) < 6e-2, f"grad d{name} mismatch: {_max_abs(a_tl, a_x)}"
