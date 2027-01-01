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

"""Blackwell SM100 CuTe DSL registry entry and custom_vjp for QSA block-sparse attention."""

from __future__ import annotations

import math
from collections import namedtuple
from functools import partial

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._qsa_helpers import get_xla_ref, has_blackwell_cute_qsa_support, sg_i32
from ._sm100_bwd_dq import get_cute_qsa_bwd_dq_d256_ffi
from ._sm100_dkv import get_cute_qsa_bwd_dkv_d256_ffi
from ._sm100_fwd import get_cute_qsa_fwd_d256_ffi
from ._sm100_mask import get_cute_qsa_build_tile_mask_128_ffi

_MKEYS = "k_blocks block_size tail_width has_tails has_ste ste_dtype causal".split()
_MKEYS += "has_q_pos has_kv_pos has_q_phys has_key_valid has_segments softmax_scale".split()
_QsaMeta = namedtuple("_QsaMeta", _MKEYS)
_CKEYS = ("batch", "q_len", "kv_len", "num_heads", "num_kv_heads", "idx_heads", "dtype")


def _prep_call(q, k, aux, m: _QsaMeta):
    b, ql, hq, d, kv, hkv = *(int(x) for x in q.shape), int(k.shape[1]), int(k.shape[2])
    hidx = int(aux[0].shape[1])
    skip = ("has_ste", "ste_dtype", "has_key_valid", "softmax_scale")
    mkw = {x: getattr(m, x) for x in _MKEYS if x not in skip} | {"has_tails": m.has_tails and m.tail_width > 0}
    mfn = get_cute_qsa_build_tile_mask_128_ffi(batch=b, q_len=ql, kv_len=kv, idx_heads=hidx, **mkw)
    ckw = dict(zip(_CKEYS, (b, ql, kv, hq, hkv, hidx, q.dtype), strict=True))
    ckw |= {x: getattr(m, x) for x in _MKEYS[6:]}
    return (b, ql, kv, hq, hkv, hidx, d), mfn(aux[0], aux[2], aux[4], aux[6], aux[1]), ckw


def _fwd_call(q, k, v, aux, meta: _QsaMeta, save_lse: bool):
    (b, ql, _, hq, _, _, d), m3, ckw = _prep_call(q, k, aux, meta)
    _, _, qp, kvp, _, kvv, qs, kvs = aux
    fn = get_cute_qsa_fwd_d256_ffi(**ckw, save_lse=save_lse)
    out, lse = fn(q.reshape(b * ql, hq, d), k, v, *m3, qp, kvp, kvv, qs, kvs)
    cn = jax.ad_checkpoint.checkpoint_name
    out = cn(out, "attn_fwd_out")
    return out.reshape(b, ql, hq, int(v.shape[-1])), out, (cn(lse, "attn_fwd_lse") if save_lse else None)


@partial(jax.custom_vjp, nondiff_argnums=(5,))
def _qsa_core(q, k, v, sbs, aux, meta: _QsaMeta) -> Array:
    del sbs
    return _fwd_call(q, k, v, aux, meta, False)[0]


def _qsa_core_fwd(q, k, v, sbs, aux, meta: _QsaMeta):
    del sbs
    out4, out3, lse = _fwd_call(q, k, v, aux, meta, True)
    return out4, (q, k, v, aux, out3, lse)


def _qsa_core_bwd(meta: _QsaMeta, res, do: Array):
    q, k, v, aux, out_3d, lse = res
    blk, _, qp, kvp, _, kvv, qs, kvs = aux
    (b, ql, kv, hq, hkv, hidx, d), m3, ckw = _prep_call(q, k, aux, meta)
    dv, rows, ste_act = int(v.shape[-1]), b * ql, meta.has_ste and meta.k_blocks > 0
    do_t = do.astype(q.dtype).reshape(rows, hq, dv)
    delta = jnp.sum(out_3d.astype(jnp.float32) * do_t.astype(jnp.float32), axis=-1)
    z_ste = jnp.zeros((rows, hidx, meta.k_blocks), jnp.float32) if ste_act else jnp.empty((1, 1, 1), jnp.float32)
    dq_fn = get_cute_qsa_bwd_dq_d256_ffi(**ckw, k_blocks=meta.k_blocks, block_size=meta.block_size, has_ste=ste_act)
    dq, dste_f = dq_fn(q.reshape(rows, hq, d), k, v, do_t, lse, delta, *m3, blk, qp, kvp, kvv, qs, kvs, z_ste)
    ng = math.lcm(hidx, hkv)
    qpg, base = hq // ng, b * ng * ((kv + 255) // 256)
    gs = 2 if ((qpg % 2) == 0 and (qpg >= 8 or (base <= 512 and qpg >= 4))) else 1
    dk_fn = jnp.zeros if ((ng // hkv > 1) or (gs > 1)) else jnp.empty
    dkv_fn = get_cute_qsa_bwd_dkv_d256_ffi(**ckw, has_tails=False, g_splits=gs)
    dk0, dv0 = dk_fn((b, kv, hkv, d), jnp.float32), dk_fn((b, kv, hkv, dv), jnp.float32)
    dk, dv_f = dkv_fn(q, k, v, do_t.reshape(b, ql, hq, dv), lse, delta, *m3, *aux[2:], dk0, dv0)
    dste = None
    if meta.has_ste:
        kb = meta.k_blocks
        rs = dste_f.reshape(b, 1, ql, kb) if hidx == 1 else jnp.swapaxes(dste_f.reshape(b, ql, hidx, kb), 1, 2)
        dste = rs.astype(meta.ste_dtype) if kb > 0 else jnp.empty((b, hidx, ql, 0), meta.ste_dtype)
    return dq.reshape(b, ql, hq, d), dk.astype(k.dtype), dv_f.astype(v.dtype), dste, None


_qsa_core.defvjp(_qsa_core_fwd, _qsa_core_bwd)


@kernel_registry.register("qsa_block_sparse_attention", Platform.CUTE, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def qsa_block_sparse_attention(
    query: Float[Array, "batch q_len num_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    softmax_dtype: DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
    kv_token_chunk_size: int = 256,
) -> Float[Array, "batch q_len num_heads value_dim"]:
    """Differentiable Blackwell SM100 CuTe DSL QSA block-gathered sparse attention with XLA fallback."""
    b, ql, hq, d, kv, hkv = *(int(x) for x in query.shape), int(key.shape[1]), int(key.shape[2])
    dv, hidx, kb, bs = int(value.shape[-1]), int(block_starts.shape[1]), int(block_starts.shape[3]), int(block_size)
    if hq % hkv != 0 or hq % hidx != 0 or bs < 1:
        raise ValueError(f"Invalid QSA shapes/block_size: hq={hq}, hkv={hkv}, hidx={hidx}, bs={bs}.")
    t = (kv + 127) // 128
    ok_dt = key.dtype == query.dtype == value.dtype and jnp.dtype(query.dtype) in (jnp.bfloat16, jnp.float16)
    # The online softmax accumulates in FP32, just like the promoted XLA path.
    ok_math = jnp.promote_types(softmax_dtype, jnp.float32) == jnp.float32 and precision in (
        None,
        jax.lax.Precision.DEFAULT,
    )
    ok_c = has_blackwell_cute_qsa_support() and ok_dt and ok_math and b > 0 and ql >= 64 and kv > 0 and d == dv == 256
    if not (ok_c and 0 < kb <= 1024 and t <= 512 and (ql + 127) // 128 <= 512 and b * hidx * t * ql <= 33_554_432):
        a = (query, key, value, block_starts, selected_block_scores, tail_indices, q_positions, kv_positions)
        a += (q_phys_indices, key_valid, q_segment_ids, kv_segment_ids)
        kw = {"block_size": bs, "softmax_scale": softmax_scale, "causal": bool(causal), "softmax_dtype": softmax_dtype}
        kw |= {"precision": precision, "q_chunk_size": int(q_chunk_size)}
        return get_xla_ref("qsa_block_sparse_attention")(*a, **kw, kv_token_chunk_size=int(kv_token_chunk_size))
    rows, i32 = b * ql, jnp.int32
    e1, e2, e3 = jnp.empty((1,), i32), jnp.empty((1, 1), i32), jnp.empty((1, 1, 1), i32)
    tw = int(tail_indices.shape[-1]) if (tail_indices is not None and int(tail_indices.shape[-1]) > 0) else 0
    has_t, hqp, hph, hkv_v = tw > 0, q_positions is not None, q_phys_indices is not None, key_valid is not None
    hkp = hqp and (kv_positions is not None)
    eff_kvs = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    hsg, hst = (q_segment_ids is not None) and (eff_kvs is not None), selected_block_scores is not None

    def _row(x, w):
        return x.reshape(rows, 1, w) if hidx == 1 else jnp.swapaxes(x, 1, 2).reshape(rows, hidx, w)

    aux = (_row(sg_i32(block_starts), kb), _row(sg_i32(tail_indices), tw) if has_t else e3)
    aux += (sg_i32(q_positions).reshape(rows) if hqp else e1, sg_i32(kv_positions) if hkp else e2)
    aux += (sg_i32(q_phys_indices).reshape(rows) if hph else e1, sg_i32(key_valid) if hkv_v else e2)
    aux += (sg_i32(q_segment_ids).reshape(rows) if hsg else e1, sg_i32(eff_kvs) if hsg else e2)
    ste_dt = jnp.dtype(selected_block_scores.dtype) if hst else jnp.dtype(jnp.float32)
    sc = float(d**-0.5 if softmax_scale is None else softmax_scale)
    meta = _QsaMeta(kb, bs, tw, has_t, hst, ste_dt, bool(causal), hqp, hkp, hph, hkv_v, hsg, sc)
    return _qsa_core(query, key, value, selected_block_scores, aux, meta)


__all__ = ("qsa_block_sparse_attention",)
