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

"""Pure-XLA reference implementation and registry entry for QSA block-gathered sparse attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry


def _pad(x: Array | None, ax: int, n: int, v=0):
    if x is None or n == 0:
        return x
    return jnp.pad(x, [(0, n if i == ax else 0) for i in range(x.ndim)], constant_values=v)


@kernel_registry.register("qsa_block_sparse_attention", Platform.XLA, Backend.ANY, priority=0)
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
    """Q-tiled, block-gathered sparse attention with online float32 softmax (XLA reference)."""
    b, ql, hq, d, kv, hkv = *query.shape, key.shape[1], key.shape[2]
    dv, hidx, kb, bs = value.shape[-1], block_starts.shape[1], block_starts.shape[3], int(block_size)
    if hq % hkv != 0 or hq % hidx != 0 or bs < 1:
        raise ValueError(f"Invalid QSA shapes/block_size: hq={hq}, hkv={hkv}, hidx={hidx}, bs={bs}.")
    if ql == 0 or kv == 0:
        return jnp.zeros((b, ql, hq, dv), dtype=query.dtype)
    scale = float(d**-0.5 if softmax_scale is None else softmax_scale)
    adt = jnp.promote_types(softmax_dtype, jnp.float32)
    prec = jax.lax.Precision.HIGHEST if (precision is None and query.dtype == jnp.float32) else precision
    ng, i32 = math.lcm(hidx, hkv), jnp.int32
    qpg, has_g, ar = hq // ng, (1 if hidx == 1 else ng), jnp.arange(ng, dtype=i32)
    kv_gi, idx_gi = ar // (ng // hkv), ar // (ng // hidx)
    ste = None if selected_block_scores is None else selected_block_scores.astype(adt)
    ste = None if ste is None else (ste - jax.lax.stop_gradient(ste))
    eff_kvs = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    bq = min(max(1, int(q_chunk_size)), ql)
    qp, bi, boff, dslice = (-ql) % bq, jnp.arange(b, dtype=i32), jnp.arange(bs, dtype=i32), jax.lax.dynamic_slice_in_dim
    nqc = (ql + qp) // bq
    q_p, blk_p, ste_p = _pad(query, 1, qp), _pad(block_starts, 2, qp, -1), _pad(ste, 2, qp, 0.0)
    tail_p, qp_p = _pad(tail_indices, 2, qp, -1), _pad(q_positions, 1, qp)
    qph_p, qs_p = _pad(q_phys_indices, 1, qp, -1), _pad(q_segment_ids, 1, qp, -1)
    mb = max(1, min(kb, max(1, int(kv_token_chunk_size) // bs))) if kb > 0 else 1
    kp, nmc = ((-kb) % mb if kb > 0 else 0), ((kb + ((-kb) % mb)) // mb if kb > 0 else 0)

    @jax.checkpoint
    def _run_q(ci: Array) -> Array:
        qs = ci * bq
        qt = jnp.transpose(dslice(q_p, qs, bq, axis=1).reshape(b, bq, ng, qpg, d), (0, 2, 3, 1, 4))
        blk_t, ste_t, tail_t = (None if x is None else dslice(x, qs, bq, axis=2) for x in (blk_p, ste_p, tail_p))
        qp_t, qph_t, qs_t = (None if x is None else dslice(x, qs, bq, axis=1) for x in (qp_p, qph_p, qs_p))
        def_qp = (qs + jnp.arange(bq, dtype=jnp.int32))[None, :]

        def _upd(carry, tok: Array, ok: Array, ste_tok: Array | None):
            hp, mp, lp, acc = carry
            v, sf, b4 = ok & (tok >= 0) & (tok < kv), jnp.clip(tok, 0, kv - 1), bi[:, None, None, None]
            v = v if key_valid is None else (v & key_valid[b4, sf])
            if qs_t is not None and eff_kvs is not None:
                kvs, qsb = eff_kvs[b4, sf], qs_t[:, None, :, None]
                v = v & (kvs == qsb) & (kvs >= 0) & (qsb >= 0)
            if causal:
                v = v if qph_t is None else (v & (tok <= qph_t[:, None, :, None]))
                if qp_t is not None:
                    v = v & ((kv_positions[b4, sf] if kv_positions is not None else tok) <= qp_t[:, None, :, None])
                elif qph_t is None:
                    v = v & (tok <= def_qp[:, None, :, None])
            if hidx == 1:
                b3 = bi[:, None, None]
                kt, vt = jnp.moveaxis(key[b3, sf[:, 0]], 3, 1), jnp.moveaxis(value[b3, sf[:, 0]], 3, 1)
                vg, sg = v[:, :, None, :, :], (None if ste_tok is None else ste_tok[:, :, None, :, :])
            else:
                sgi, h4 = (sf if hidx == ng else sf[:, idx_gi]), kv_gi[None, :, None, None]
                kt, vt = key[b4, sgi, h4], value[b4, sgi, h4]
                vg = (v if hidx == ng else v[:, idx_gi])[:, :, None, :, :]
                sg = None if ste_tok is None else (ste_tok if hidx == ng else ste_tok[:, idx_gi])[:, :, None, :, :]
            lg = jnp.einsum("bgqtd,bgtmd->bgqtm", qt, kt, precision=prec, preferred_element_type=adt).astype(adt) * scale
            lg = lg if sg is None else lg + sg
            hc, sl = jnp.any(vg, axis=-1), jnp.where(vg, lg, -1e9)
            cm = jnp.where(hc, jnp.max(sl, axis=-1), 0.0)
            mn = jnp.where(hp & hc, jnp.maximum(mp, cm), jnp.where(hc, cm, mp))
            al = jnp.where(hp, jnp.exp(jnp.where(hp, mp - mn, 0.0)), 0.0)
            el = jnp.where(vg, jnp.exp(jnp.where(vg, sl - mn[..., None], -1e9)), 0.0)
            pv = jnp.einsum("bgqtm,bgtmd->bgqtd", el, vt.astype(adt), precision=prec, preferred_element_type=adt)
            return (hp | hc, mn, lp * al + jnp.sum(el, axis=-1), acc * al[..., None] + pv)

        z = jnp.zeros((b, ng, qpg, bq), adt)
        carry = (jnp.zeros((b, has_g, 1, bq), jnp.bool_), z, z, jnp.zeros((b, ng, qpg, bq, dv), adt))
        if kb > 0:
            bm, sm = _pad(blk_t, 3, kp, -1), _pad(ste_t, 3, kp, 0.0)

            def _step(inn, mi: Array):
                st = dslice(bm, mi * mb, mb, axis=3)
                ok = jnp.broadcast_to(st[..., None] >= 0, (b, hidx, bq, mb, bs)).reshape(b, hidx, bq, mb * bs)
                st_t = None if sm is None else jnp.repeat(dslice(sm, mi * mb, mb, axis=3), bs, axis=-1)
                return _upd(inn, (st[..., None] + boff).reshape(b, hidx, bq, mb * bs), ok, st_t), None

            xs = jnp.arange(nmc, dtype=jnp.int32)
            carry, _ = _step(carry, jnp.int32(0)) if nmc == 1 else jax.lax.scan(_step, carry, xs)
        if tail_t is not None and tail_t.shape[-1] > 0:
            carry = _upd(carry, tail_t, tail_t >= 0, None)
        hf, _, lf, af = carry
        ot = jnp.where(hf[..., None], af / jnp.where(hf[..., None], lf[..., None], 1.0), 0.0)
        return jnp.transpose(ot, (0, 3, 1, 2, 4)).reshape(b, bq, hq, dv).astype(query.dtype)

    if nqc == 1:
        return _run_q(jnp.int32(0))[:, :ql, :, :]
    _, ch = jax.lax.scan(lambda _, i: (None, _run_q(i)), None, jnp.arange(nqc, dtype=i32))
    return jnp.transpose(ch, (1, 0, 2, 3, 4)).reshape(b, ql + qp, hq, dv)[:, :ql, :, :]


qsa_block_sparse_attention_xla = qsa_block_sparse_attention
__all__ = ("qsa_block_sparse_attention", "qsa_block_sparse_attention_xla")
