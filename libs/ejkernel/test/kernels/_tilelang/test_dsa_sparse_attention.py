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

"""TileLang GPU parity and gradient tests for pool-bitmap block-sparse ``dsa_sparse_attention``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._xla.dsa_sparse_attention._tables import pack_pool_bits

from ._helpers import _FP16_FWD_TOL, _SEED, _max_abs, _randn, _tl, _xla


def _make_selection(seed: int, batch: int, seq: int, kpool: int, select_keys: int, n_tails: int = 3):
    """Build a causal pool_mask [B, S, P] and tails [B, S, T] (with -1 & duplicate entries)."""
    rng = np.random.default_rng(seed)
    num_pools = -(-seq // kpool)
    pool_mask = np.zeros((batch, seq, num_pools), dtype=bool)
    tails = -np.ones((batch, seq, n_tails), dtype=np.int32)
    n_sel = max(1, select_keys // kpool)
    for b in range(batch):
        for s in range(seq):
            hi = (s + 1) // kpool
            if hi > 0:
                lo = max(0, hi - 3 * n_sel)
                chosen = rng.choice(np.arange(lo, hi), size=min(n_sel, hi - lo), replace=False)
                pool_mask[b, s, chosen] = True
            t_cnt = int(rng.integers(0, n_tails + 1))
            if t_cnt > 0:
                tails[b, s, :t_cnt] = np.sort(rng.integers(0, s + 1, size=t_cnt))
    # Force an empty-selection query row (must output exact 0 and zero grad)
    if seq > 7:
        pool_mask[0, 7] = False
        tails[0, 7] = -1
    # Force duplicate tail key & key-0 tail (verifies set semantics)
    if seq > 5 and n_tails >= 2:
        tails[0, 5, 0] = 0
        tails[0, 5, 1] = 0
    return jnp.asarray(pool_mask), jnp.asarray(tails)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("packed", [False, True])
def test_dsa_sparse_attention_fwd_and_full_grad_parity(dtype, packed):
    """Verify forward + jax.grad (dQ, dLatent, dStePool) vs XLA across bool/packed masks and dtypes."""
    B, H, S, D, KPOOL = 2, 4, 256, 64, 4
    pm_bool, tails = _make_selection(_SEED + 401, B, S, KPOOL, select_keys=48)
    pm = pack_pool_bits(pm_bool) if packed else pm_bool

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(_SEED + 402), 4)
    q = _randn(k1, (B, H, S, D), dtype=dtype, scale=0.25)
    lat = _randn(k2, (B, S, D), dtype=dtype, scale=0.25)
    # Non-zero ste_pool primal verifies straight-through contract (0 value contribution, non-zero grad)
    ste = _randn(k3, pm_bool.shape, dtype=jnp.float32, scale=0.5)
    g = _randn(k4, (B, H, S, D), dtype=dtype, scale=0.5)

    tl, xla = _tl("dsa_sparse_attention"), _xla("dsa_sparse_attention")
    kw = dict(kpool=KPOOL, mode="sparse", block_q=128, block_kv=128)

    def _run(fn, q_, lat_, ste_):
        return fn(q_, lat_, pm, tails, ste_, **kw)

    out_tl, vjp_tl = jax.vjp(lambda q_, lat_, ste_: _run(tl, q_, lat_, ste_), q, lat, ste)
    out_x, vjp_x = jax.vjp(lambda q_, lat_, ste_: _run(xla, q_, lat_, ste_), q, lat, ste)
    dq_tl, dlat_tl, dste_tl = vjp_tl(g)
    dq_x, dlat_x, dste_x = vjp_x(g)

    fwd_tol = 1e-4 if dtype == jnp.float32 else _FP16_FWD_TOL
    bwd_tol = 5e-4 if dtype == jnp.float32 else 5e-2
    assert _max_abs(out_tl, out_x) < fwd_tol
    assert _max_abs(dq_tl, dq_x) < bwd_tol
    assert _max_abs(dlat_tl, dlat_x) < bwd_tol
    assert _max_abs(dste_tl, dste_x) < bwd_tol
    # Empty query row (b=0, s=7) must yield exact zero output and zero query gradient
    assert float(jnp.max(jnp.abs(out_tl[0, :, 7]))) == 0.0
    assert float(jnp.max(jnp.abs(dq_tl[0, :, 7]))) == 0.0


@pytest.mark.parametrize("mode", ["sparse", "dense", "budget:2"])
@pytest.mark.parametrize("with_tails", [True, False])
def test_dsa_sparse_attention_modes_and_optional_tails(mode, with_tails):
    """Verify sparse, dense, and budget:B modes with and without tails (including non-block-multiple S)."""
    B, H, S, D, KPOOL = 2, 4, 300, 128, 4
    pm_bool, tails_arr = _make_selection(_SEED + 411, B, S, KPOOL, select_keys=40)
    tails = tails_arr if with_tails else None

    k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 412), 2)
    q = _randn(k1, (B, H, S, D), dtype=jnp.bfloat16, scale=0.2)
    lat = _randn(k2, (B, S, D), dtype=jnp.bfloat16, scale=0.2)

    tl, xla = _tl("dsa_sparse_attention"), _xla("dsa_sparse_attention")
    kw = dict(kpool=KPOOL, mode=mode, block_q=128, block_kv=128)
    out_tl = tl(q, lat, pm_bool, tails, None, **kw)
    out_x = xla(q, lat, pm_bool, tails, None, **kw)
    assert _max_abs(out_tl, out_x) < _FP16_FWD_TOL


@pytest.mark.parametrize("head_dim", [512, 576])
def test_dsa_sparse_attention_mla_head_dims_and_grad(head_dim):
    """Verify absorbed MLA latent head dims D=512 and D=576 (multi-slice SMEM) fwd + bwd vs XLA."""
    B, H, S, KPOOL = 1, 8, 256, 8
    pm_bool, tails = _make_selection(_SEED + 421 + head_dim, B, S, KPOOL, select_keys=64, n_tails=7)
    pm_u32 = jax.lax.bitcast_convert_type(pack_pool_bits(pm_bool), jnp.uint32)

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(_SEED + 422 + head_dim), 3)
    q = _randn(k1, (B, H, S, head_dim), dtype=jnp.bfloat16, scale=0.15)
    lat = _randn(k2, (B, S, head_dim), dtype=jnp.bfloat16, scale=0.15)
    ste = _randn(k3, pm_bool.shape, dtype=jnp.float32, scale=0.2)

    tl, xla = _tl("dsa_sparse_attention"), _xla("dsa_sparse_attention")
    kw = dict(kpool=KPOOL, mode="sparse", block_q=128, block_kv=256)

    def loss(fn, q_, lat_, ste_):
        o = fn(q_, lat_, pm_u32, tails, ste_, **kw).astype(jnp.float32)
        return jnp.sum(o * o) * 1e-2

    o_tl, (dq_tl, dlat_tl, dste_tl) = jax.value_and_grad(loss, argnums=(1, 2, 3))(tl, q, lat, ste)
    o_x, (dq_x, dlat_x, dste_x) = jax.value_and_grad(loss, argnums=(1, 2, 3))(xla, q, lat, ste)
    assert abs(float(o_tl) - float(o_x)) < 5e-2
    assert _max_abs(dq_tl, dq_x) < 6e-2
    assert _max_abs(dlat_tl, dlat_x) < 6e-2
    assert _max_abs(dste_tl, dste_x) < 6e-2


def test_dsa_sparse_attention_public_op_gpu_default():
    """Verify public dsa_sparse_attention op routes to TileLang on NVIDIA GPU by default."""
    from ejkernel.kernels._registry import Platform
    from ejkernel.modules.operations import DsaSparseAttention, DsaSparseAttentionConfig, dsa_sparse_attention

    op = DsaSparseAttention()
    impl = op.get_impl(DsaSparseAttentionConfig(platform="auto", backend="any"))
    assert impl is _tl("dsa_sparse_attention")

    B, H, S, D, KPOOL = 1, 4, 128, 64, 4
    pm_bool, tails = _make_selection(_SEED + 431, B, S, KPOOL, select_keys=32)
    k1, k2 = jax.random.split(jax.random.PRNGKey(_SEED + 432), 2)
    q = _randn(k1, (B, H, S, D), dtype=jnp.bfloat16, scale=0.2)
    lat = _randn(k2, (B, S, D), dtype=jnp.bfloat16, scale=0.2)

    out_auto = dsa_sparse_attention(q, lat, pm_bool, tails, kpool=KPOOL)
    out_xla = dsa_sparse_attention(q, lat, pm_bool, tails, kpool=KPOOL, platform=Platform.XLA)
    assert _max_abs(out_auto, out_xla) < _FP16_FWD_TOL
