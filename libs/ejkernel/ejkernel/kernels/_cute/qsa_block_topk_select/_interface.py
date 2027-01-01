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

"""Blackwell SM100 CuTe DSL registry entry and custom_vjp for QSA block top-k selection."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ..qsa_block_sparse_attention._qsa_helpers import get_xla_ref, has_blackwell_cute_qsa_support, sg_i32
from ._sm100_bwd import get_cute_qsa_topk_bwd_ffi
from ._sm100_radix import get_cute_qsa_topk_radix_select_ffi
from ._sm100_score import get_cute_qsa_topk_score_ffi

_DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
has_blackwell_cute_qsa_topk_support = has_blackwell_cute_qsa_support


def _use_cute_sm100_bwd(b: int, ql: int, h: int, d: int, p: int, k: int, q_dt, k_dt) -> bool:
    ok_dt = jnp.dtype(q_dt) in _DTYPES and jnp.dtype(k_dt) in _DTYPES
    ok_d = 0 < b <= 65535 and 1 <= h <= 4 and d in (128, 256) and p > 0 and 0 < k <= 1024
    ok_s = b * ql * h * d < (1 << 30) and b * p * d < (1 << 30)
    return has_blackwell_cute_qsa_topk_support() and ok_dt and ok_d and ok_s


def _run_fwd(q, k, aux, k_pick: int, sm_scale: float, has_seg: bool) -> tuple[Array, Array]:
    b, ql, h, d, p = *(int(x) for x in q.shape), int(k.shape[1])
    kw = {"batch": b, "q_len": ql, "num_heads": h, "head_dim": d, "num_blocks": p, "sm_scale": sm_scale}
    sk, qae = get_cute_qsa_topk_score_ffi(**kw, has_segments=has_seg, q_dtype=q.dtype, k_dtype=k.dtype)(q, k, *aux)
    pk, sc = get_cute_qsa_topk_radix_select_ffi(batch=b, q_len=ql, num_blocks=p, k_pick=k_pick)(sk, qae)
    cn = jax.ad_checkpoint.checkpoint_name
    return cn(jax.lax.stop_gradient(pk), "attn_fwd_out"), cn(sc, "attn_fwd_out")


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _topk_core(q, k, aux, k_pick: int, sm_scale: float, has_seg: bool) -> tuple[Array, Array]:
    return _run_fwd(q, k, aux, k_pick, sm_scale, has_seg)


def _topk_core_fwd(q, k, aux, k_pick: int, sm_scale: float, has_seg: bool):
    out = _run_fwd(q, k, aux, k_pick, sm_scale, has_seg)
    return out, (q, k, out[0])


def _sorted_edges(pk, p):
    """Stable batch-major reverse adjacency, with all invalid picks before key zero."""
    b = pk.shape[0]
    keys = jnp.where(pk >= 0, pk + jnp.arange(b, dtype=jnp.int32)[:, None, None] * p, -1).ravel()
    keys, order = jax.lax.sort_key_val(keys, jnp.arange(keys.size, dtype=jnp.int32), is_stable=True)
    return order, jnp.searchsorted(keys, jnp.arange(b * p + 1, dtype=jnp.int32))


def _topk_core_bwd(k_pick: int, sm_scale: float, has_seg: bool, res, cotangents):
    del has_seg
    q, k, pk = res
    b, ql, h, d, p, ds = *(int(x) for x in q.shape), int(k.shape[1]), cotangents[1]
    if _use_cute_sm100_bwd(b, ql, h, d, p, k_pick, q.dtype, k.dtype):
        rows = b * ql
        kw = {"batch": b, "q_len": ql, "num_heads": h, "head_dim": d, "num_blocks": p, "k_pick": k_pick}
        fn = get_cute_qsa_topk_bwd_ffi(**kw, sm_scale=sm_scale, q_dtype=q.dtype, k_dtype=k.dtype)
        ds_f = ds.astype(jnp.float32).reshape(rows, k_pick)
        # Stable grouping keeps the transpose sparse and gives each key a
        # repeatable query order. Invalid picks precede the first interval.
        order, bounds = _sorted_edges(pk, p)
        dq, parts, _ = fn(q.reshape(rows, h, d), k, pk.reshape(rows, k_pick), ds_f, order, bounds)
        dk = jnp.sum(parts, axis=1).reshape(b, p, d)
        return dq.reshape(b, ql, h, d), dk.astype(k.dtype), None
    bi = jnp.arange(b, dtype=jnp.int32)[:, None, None]

    def _sc(qf, kf):
        dots = jnp.einsum("bqhd,bqkd->bqhk", qf, kf[bi, jnp.clip(pk, 0, p - 1)], precision=jax.lax.Precision.HIGHEST)
        sc = jnp.sum(jax.nn.relu(dots), axis=2) * sm_scale
        return jnp.where((pk >= 0) & jnp.isfinite(sc), sc, 0.0)

    _, vjp = jax.vjp(_sc, q.astype(jnp.float32), k.astype(jnp.float32))
    dq, dk = vjp(ds.astype(jnp.float32))
    return dq.astype(q.dtype), dk.astype(k.dtype), None


_topk_core.defvjp(_topk_core_fwd, _topk_core_bwd)


@kernel_registry.register("qsa_block_topk_select", Platform.CUTE, Backend.GPU, priority=200)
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
    """Differentiable Blackwell SM100 CuTe DSL QSA block top-k selection with XLA fallback."""
    b, ql, h, d, p, k_int = *(int(x) for x in q_roped.shape), int(block_keys.shape[1]), int(k_pick)
    if k_int < 0:
        raise ValueError(f"k_pick must be non-negative, got {k_int}.")
    if b == 0 or ql == 0 or k_int == 0:
        return jnp.empty((b, ql, k_int), jnp.int32), jnp.empty((b, ql, k_int), jnp.float32)
    ok_dt = jnp.dtype(q_roped.dtype) in _DTYPES and jnp.dtype(block_keys.dtype) in _DTYPES
    ok_f = has_blackwell_cute_qsa_topk_support() and ok_dt and 0 < b <= 65535 and 1 <= h <= 16 and 8 <= d <= 256
    if not (ok_f and (d % 8) == 0 and 0 < p <= 16384 and b * ql * p <= 536_870_912 and 0 < k_int <= 2048):
        args = (q_roped, block_keys, complete, block_end, q_idx, q_valid, block_seg, q_seg)
        kw = {"k_pick": k_int, "sm_scale": sm_scale, "precision": precision, "q_chunk_size": int(q_chunk_size)}
        return get_xla_ref("qsa_block_topk_select")(*args, **kw)
    del precision, q_chunk_size
    scale = float((1.0 / math.sqrt(d)) if sm_scale is None else sm_scale)
    has_seg, e2 = (block_seg is not None) and (q_seg is not None), jnp.empty((1, 1), jnp.int32)
    aux = (sg_i32(complete), sg_i32(block_end), sg_i32(q_idx), sg_i32(q_valid))
    aux += (sg_i32(block_seg) if has_seg else e2, sg_i32(q_seg) if has_seg else e2)
    return _topk_core(q_roped, block_keys, aux, k_int, scale, has_seg)


__all__ = ("has_blackwell_cute_qsa_topk_support", "qsa_block_topk_select")
