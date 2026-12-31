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

"""Pure-XLA reference implementation and registry entry for QSA block top-k selection."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry


@kernel_registry.register("qsa_block_topk_select", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def qsa_block_topk_select(
    q_roped: Float[Array, "batch q_len num_heads head_dim"],
    block_keys: Float[Array, "batch num_blocks head_dim"],
    complete: Bool[Array, "batch num_blocks"],
    block_end: Int[Array, "batch num_blocks"],
    q_idx: Int[Array, "batch q_len"],
    q_valid: Bool[Array, "batch q_len"],
    block_seg: Int[Array, "batch num_blocks"] | None = None,
    q_seg: Int[Array, "batch q_len"] | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
) -> tuple[Int[Array, "batch q_len k_pick"], Float[Array, "batch q_len k_pick"]]:
    """Select top-``k_pick`` QSA blocks and return differentiable float32 scores (XLA reference)."""
    b, ql, _, d, p, k_int = *q_roped.shape, block_keys.shape[1], int(k_pick)
    if k_int < 0:
        raise ValueError(f"k_pick must be non-negative, got {k_int}.")
    if b == 0 or ql == 0 or k_int == 0:
        return jnp.zeros((b, ql, k_int), jnp.int32), jnp.zeros((b, ql, k_int), jnp.float32)
    if p == 0:
        return jnp.full((b, ql, k_int), -1, jnp.int32), jnp.zeros((b, ql, k_int), jnp.float32)
    sc_f = float((1.0 / math.sqrt(d)) if sm_scale is None else sm_scale)
    prec = jax.lax.Precision.HIGHEST if precision is None else precision
    has_seg, i32 = (block_seg is not None) and (q_seg is not None), jnp.int32
    cb, be, bsi = complete.astype(jnp.bool_), block_end.astype(i32), (block_seg.astype(i32) if has_seg else None)
    bq = min(max(1, int(q_chunk_size)), ql)
    qp, kk, sl, nc = (-ql) % bq, min(k_int, p), jax.lax.dynamic_slice_in_dim, (ql + (-ql) % bq) // bq

    def _pq(x, v=0):
        return x if qp == 0 else jnp.pad(x, [(0, qp if i == 1 else 0) for i in range(x.ndim)], constant_values=v)

    q_p, qi_p, qv_p = _pq(q_roped), _pq(q_idx.astype(i32), -1), _pq(q_valid.astype(jnp.bool_), False)
    qs_p = _pq(q_seg.astype(i32), -1) if has_seg else None
    q_sg, k_sg = jax.lax.stop_gradient(q_p).astype(jnp.float32), jax.lax.stop_gradient(block_keys).astype(jnp.float32)

    def _sel(ci: Array) -> Array:
        qs = ci * bq
        sc = jnp.sum(jax.nn.relu(jnp.einsum("bqhd,bpd->bqhp", sl(q_sg, qs, bq, 1), k_sg, precision=prec)), axis=2) * sc_f
        op = cb[:, None, :] & (be[:, None, :] <= sl(qi_p, qs, bq, 1)[..., None]) & sl(qv_p, qs, bq, 1)[..., None]
        if has_seg:
            qss = sl(qs_p, qs, bq, 1)[..., None]
            op = op & (bsi[:, None, :] == qss) & (qss >= 0)
        vals, idxs = jax.lax.top_k(jnp.where(op & (~jnp.isnan(sc)) & (sc > -jnp.inf), sc, -jnp.inf), kk)
        sk = jnp.sort(jnp.where(vals > -jnp.inf, idxs.astype(i32), p), axis=-1)
        pk = jnp.where(sk < p, sk, -1).astype(i32)
        return jnp.pad(pk, ((0, 0), (0, 0), (0, k_int - kk)), constant_values=-1) if kk < k_int else pk

    def _scan(fn):
        if nc == 1:
            return fn(jnp.int32(0))
        _, ch = jax.lax.scan(lambda _, i: (None, fn(i)), None, jnp.arange(nc, dtype=i32))
        return jnp.transpose(ch, (1, 0, 2, 3)).reshape(b, ql + qp, k_int)

    picked = jax.lax.stop_gradient(_scan(_sel))
    bi, qf, kf = jnp.arange(b, dtype=i32)[:, None, None], q_p.astype(jnp.float32), block_keys.astype(jnp.float32)

    @jax.checkpoint
    def _sc_sel(ci: Array) -> Array:
        ps = sl(picked, ci * bq, bq, 1)
        dots = jnp.einsum("bqhd,bqkd->bqhk", sl(qf, ci * bq, bq, 1), kf[bi, jnp.clip(ps, 0, p - 1)], precision=prec)
        sc = jnp.sum(jax.nn.relu(dots), axis=2) * sc_f
        return jnp.where((ps >= 0) & jnp.isfinite(sc), sc, 0.0).astype(jnp.float32)

    return picked[:, :ql, :], _scan(_sc_sel)[:, :ql, :]


qsa_block_topk_select_xla = qsa_block_topk_select
__all__ = ("qsa_block_topk_select", "qsa_block_topk_select_xla")
