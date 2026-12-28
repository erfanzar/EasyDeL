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

"""TileLang parity tests for dsa_gather_attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ._helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


def test_dsa_gather_attention_576_and_positions():
    B, N, S, H, D, K, KPOOL = 1, 64, 512, 32, 576, 16, 16
    key = jax.random.PRNGKey(_SEED + 311)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (B, N, H, D), dtype=jnp.bfloat16, scale=0.25)
    lat = _randn(k2, (B, S, D), dtype=jnp.bfloat16, scale=0.25)
    num_pools = S // KPOOL
    idx = jax.random.randint(k3, (B, N, K), 0, num_pools, dtype=jnp.int32)
    idx = idx.at[:, 0, :].set(-1)
    pos = jnp.broadcast_to(jnp.arange(S - N, S, dtype=jnp.int32)[None, :], (B, N))
    pos = pos.at[:, 1].set(-1)

    tl, xla = _tl("dsa_gather_attention"), _xla("dsa_gather_attention")
    o_tl = tl(q, lat, idx, pos, kpool=KPOOL, include_tail=True)
    o_x = xla(q, lat, idx, pos, kpool=KPOOL, include_tail=True)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL


def test_dsa_gather_attention_decode_splitk():
    B, N, S, H, D, K, KPOOL = 2, 1, 1024, 64, 512, 32, 16
    key = jax.random.PRNGKey(_SEED + 312)
    k1, k2, k3 = jax.random.split(key, 3)
    q = _randn(k1, (B, N, H, D), dtype=jnp.bfloat16, scale=0.25)
    lat = _randn(k2, (B, S, D), dtype=jnp.bfloat16, scale=0.25)
    idx = jax.random.randint(k3, (B, N, K), 0, S // KPOOL, dtype=jnp.int32)
    pos = jnp.full((B, N), S - 5, dtype=jnp.int32)

    tl, xla = _tl("dsa_gather_attention"), _xla("dsa_gather_attention")
    o_tl = tl(q, lat, idx, pos, kpool=KPOOL, include_tail=True)
    o_x = xla(q, lat, idx, pos, kpool=KPOOL, include_tail=True)
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL


def test_dsa_gather_attention_bwd_and_fp16():
    """Verify jax.grad (dQ, dLatent) parity vs XLA on bf16/fp16 with positions, -1 indices, and Split-K."""
    for dtype, splitk_case in ((jnp.bfloat16, False), (jnp.float16, True)):
        B, N, S, H, D, K, KPOOL = (1, 1, 512, 64, 512, 16, 16) if splitk_case else (2, 16, 256, 16, 128, 8, 8)
        key = jax.random.PRNGKey(_SEED + 319 + (10 if splitk_case else 0))
        k1, k2, k3 = jax.random.split(key, 3)
        q = _randn(k1, (B, N, H, D), dtype=dtype, scale=0.2)
        lat = _randn(k2, (B, S, D), dtype=dtype, scale=0.2)
        num_pools = S // KPOOL
        idx = jax.random.randint(k3, (B, N, K), 0, num_pools, dtype=jnp.int32)
        if not splitk_case:
            idx = idx.at[0, 0, :].set(-1)
        pos = jnp.broadcast_to(jnp.arange(S - N, S, dtype=jnp.int32)[None, :], (B, N))
        if not splitk_case:
            pos = pos.at[0, 1].set(-1)

        tl, xla = _tl("dsa_gather_attention"), _xla("dsa_gather_attention")

        def loss(fn, q_, lat_, idx_=idx, pos_=pos, kpool_=KPOOL):
            o = fn(q_, lat_, idx_, pos_, kpool=kpool_, include_tail=True).astype(jnp.float32)
            return jnp.sum(o * o) * 1e-2

        o_tl, (dq_tl, dlat_tl) = jax.value_and_grad(loss, argnums=(1, 2))(tl, q, lat)
        o_x, (dq_x, dlat_x) = jax.value_and_grad(loss, argnums=(1, 2))(xla, q, lat)
        assert abs(float(o_tl) - float(o_x)) < 5e-2
        assert _max_abs(dq_tl, dq_x) < 5e-2
        assert _max_abs(dlat_tl, dlat_x) < 5e-2


def test_dsa_gather_attention_public_op_gpu_default():
    """Verify public dsa_gather_attention op routes to differentiable TileLang on NVIDIA GPU by default."""
    from ejkernel.kernels._registry import Platform
    from ejkernel.modules.operations import DsaGatherAttention, DsaGatherAttentionConfig, dsa_gather_attention

    op = DsaGatherAttention()
    impl = op.get_impl(DsaGatherAttentionConfig(platform="auto", backend="any"))
    assert impl is _tl("dsa_gather_attention")

    B, N, S, H, D, K, KPOOL = 1, 8, 128, 16, 64, 4, 16
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 325), 3)
    q = _randn(k1, (B, N, H, D), dtype=jnp.bfloat16, scale=0.2)
    lat = _randn(k2, (B, S, D), dtype=jnp.bfloat16, scale=0.2)
    idx = jax.random.randint(k3, (B, N, K), 0, S // KPOOL, dtype=jnp.int32)

    out_auto = dsa_gather_attention(q, lat, idx, kpool=KPOOL)
    out_xla = dsa_gather_attention(q, lat, idx, kpool=KPOOL, platform=Platform.XLA)
    assert _max_abs(out_auto, out_xla) < _FP16_FWD_TOL
