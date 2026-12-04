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

"""Tiled Relative-Position-Bias + Per-Token-Sink Attention (XLA fallback & reference).

Computes exact fp32-accumulated online-softmax attention without materializing
``[B, H, Q, K]`` score/bias tensors or ``[B, H, Q, rel_extent]`` relative-logit
tables:

.. math::
    S_{ij} = \\frac{Q_i \\cdot K_j}{\\sqrt{D}}
           + \\mathbb{I}[0 \\le p_i - p_j < R] \\, (r_i \\cdot W_{\\text{rel}})_{p_i - p_j}

where ``r_i = rel_states[b, i, h]`` has compact rank ``d_rel`` (e.g. 16) and
``W_rel = rel_proj`` has shape ``[d_rel, R]`` (e.g. ``[16, 1024]``). Optional
per-token / per-head sinks ``softmax_aux`` participate in the softmax maximum
and denominator with zero value vectors.

Both forward and backward (``@jax.custom_vjp``) execute in bounded
``O(B * H * q_chunk_size * kv_chunk_size)`` scratch memory via ``jax.lax.scan``,
skipping masked causal/sliding KV blocks and skipping the relative-bias
gather/scatter on far KV blocks where ``min(q_pos) - max(kv_pos) >= R``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

_NEG_FLOOR = -1e30


def normalize_sliding_window(sliding_window: int | tuple[int, int] | None) -> tuple[int, int] | None:
    """Normalize HF-convention ``sliding_window`` into inclusive ``(w_left, w_right)`` bounds.

    An integer ``W`` denotes window *size* (query plus ``W - 1`` neighbors on each side),
    matching EasyDeL's ``vanilla_attention`` and ``flash_attention`` convention.
    """
    if sliding_window is None:
        return None
    if isinstance(sliding_window, int):
        if sliding_window < 0:
            raise ValueError(f"sliding_window must be non-negative, got {sliding_window}.")
        w = max(int(sliding_window) - 1, 0)
        return (w, w)
    w_left, w_right = int(sliding_window[0]), int(sliding_window[1])
    if w_left < 0 or w_right < 0:
        raise ValueError(f"sliding_window bounds must be non-negative, got {(w_left, w_right)}.")
    return (w_left, w_right)


def normalize_sinks_bthd(
    softmax_aux: Array | None,
    bsz: int,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> Array | None:
    """Normalize 1-D, 2-D, 3-D, or 4-D sinks to ``[B, Hkv, G, Q, S]`` fp32.

    Accepted input layouts:
    - 1-D ``[Hq]`` (per-query-head scalar sink) or ``[S]`` (shared across heads).
    - 2-D ``[Hq|Hkv|1, S]`` (static per-head sinks).
    - 3-D ``[B|1, Q|1, Hq|Hkv|1]`` (per-token single scalar sink, BTH layout).
    - 4-D ``[B|1, Q|1, Hq|Hkv|1, S]`` (per-token multi-sink, BTHS layout).

    All reshaping/broadcasting runs outside ``custom_vjp`` so reverse-mode AD
    automatically reduces sink gradients back to the caller's exact input shape.
    """
    if softmax_aux is None:
        return None
    aux = jnp.asarray(softmax_aux, dtype=jnp.float32)
    num_groups = num_q_heads // num_kv_heads

    def _expand_heads(arr: Array, head_axis: int) -> Array:
        h = arr.shape[head_axis]
        if h == num_q_heads:
            return arr
        if h == 1:
            return arr
        if h == num_kv_heads and num_q_heads % num_kv_heads == 0:
            return jnp.repeat(arr, num_groups, axis=head_axis)
        raise ValueError(
            f"softmax_aux head dim must be 1, num_kv_heads ({num_kv_heads}), or "
            f"num_q_heads ({num_q_heads}); got shape {softmax_aux.shape}."
        )

    if aux.ndim == 1:
        if aux.shape[0] == num_q_heads:
            aux = aux[:, None]
        else:
            aux = aux[None, :]
    if aux.ndim == 2:
        aux = _expand_heads(aux, head_axis=0)
        aux = jnp.broadcast_to(aux[None, None, :, :], (bsz, q_len, num_q_heads, aux.shape[-1]))
    elif aux.ndim == 3:
        if aux.shape[0] not in (1, bsz) or aux.shape[1] not in (1, q_len):
            raise ValueError(
                f"3-D softmax_aux must have shape [B|1, Q|1, Hq|Hkv|1] matching ({bsz}, {q_len}, {num_q_heads}); "
                f"got {softmax_aux.shape}."
            )
        aux = _expand_heads(aux, head_axis=2)
        aux = jnp.broadcast_to(aux[..., None], (bsz, q_len, num_q_heads, 1))
    elif aux.ndim == 4:
        if aux.shape[0] not in (1, bsz) or aux.shape[1] not in (1, q_len):
            raise ValueError(
                f"4-D softmax_aux must have shape [B|1, Q|1, Hq|Hkv|1, S] matching ({bsz}, {q_len}, {num_q_heads}, S); "
                f"got {softmax_aux.shape}."
            )
        aux = _expand_heads(aux, head_axis=2)
        aux = jnp.broadcast_to(aux, (bsz, q_len, num_q_heads, aux.shape[-1]))
    else:
        raise ValueError(f"softmax_aux must be 1-D, 2-D, 3-D, or 4-D; got shape {softmax_aux.shape}.")

    # [B, Q, Hq, S] -> [B, Hkv, G, Q, S]
    return aux.transpose(0, 2, 1, 3).reshape(bsz, num_kv_heads, num_groups, q_len, aux.shape[-1])


def _merge_online(
    has_a: Array,
    m_a: Array,
    l_a: Array,
    acc_a: Array,
    has_b: Array,
    m_b: Array,
    l_b: Array,
    acc_b: Array,
) -> tuple[Array, Array, Array, Array]:
    """Exact fp32 online-softmax merge of two ``(has_valid, max, sum, unnorm_acc)`` tuples."""
    has_new = has_a | has_b
    m_new = jnp.where(
        has_a & has_b,
        jnp.maximum(m_a, m_b),
        jnp.where(has_a, m_a, jnp.where(has_b, m_b, 0.0)),
    )
    scale_a = jnp.where(has_a, jnp.exp(jnp.where(has_a, m_a - m_new, -100.0)), 0.0)
    scale_b = jnp.where(has_b, jnp.exp(jnp.where(has_b, m_b - m_new, -100.0)), 0.0)
    l_new = l_a * scale_a + l_b * scale_b
    acc_new = acc_a * scale_a[..., None] + acc_b * scale_b[..., None]
    return has_new, m_new, l_new, acc_new


def _gather_rel_bias_tile(rel_logits_blk: Array, dist_blk: Array, rel_extent: int) -> Array:
    """Gather bounded backward relative bias ``[B, Hkv, G, bq, bkv]`` from ``[B, Hkv, G, bq, R]``."""
    in_range = (dist_blk >= 0) & (dist_blk < rel_extent)
    gather_idx = jnp.clip(dist_blk, 0, rel_extent - 1)[:, None, None, :, :]
    gather_idx = jnp.broadcast_to(gather_idx, (*rel_logits_blk.shape[:4], dist_blk.shape[-1]))
    gathered = jnp.take_along_axis(rel_logits_blk, gather_idx, axis=-1)
    return jnp.where(in_range[:, None, None, :, :], gathered, jnp.zeros((), dtype=rel_logits_blk.dtype))


def _gather_rel_bias_grad_contiguous(
    ds: Array,
    q_start: Array,
    kv_start: Array,
    bq: int,
    bkv: int,
    rel_extent: int,
) -> Array:
    """Exact scatter-free adjoint of :func:`_gather_rel_bias_tile` for contiguous positions.

    When ``dist[q, k] = (q_start - kv_start) + q - k``, each ``(q, r)`` maps to at most one
    key offset ``k = (q_start - kv_start) + q - r``, so the backward pass is a pure gather
    with zero ``scatter_add`` ops.
    """
    q_idx = jnp.arange(bq, dtype=jnp.int32)[:, None]
    r_idx = jnp.arange(rel_extent, dtype=jnp.int32)[None, :]
    k_idx = (q_start - kv_start) + q_idx - r_idx
    in_k = (k_idx >= 0) & (k_idx < bkv)
    safe_k = jnp.clip(k_idx, 0, bkv - 1)
    gather_k = jnp.broadcast_to(safe_k[None, None, None, :, :], (*ds.shape[:4], rel_extent))
    gathered = jnp.take_along_axis(ds, gather_k, axis=-1)
    return jnp.where(in_k[None, None, None, :, :], gathered, jnp.zeros((), dtype=ds.dtype))


def _gather_rel_bias_grad_general(
    ds: Array,
    dist_blk: Array,
    rel_extent: int,
) -> Array:
    """Exact scatter-free adjoint of :func:`_gather_rel_bias_tile` for arbitrary positions.

    Computes ``sum_{k: dist[b, q, k] == r} ds[b, h, g, q, k]`` via bounded-memory dense
    indicator contractions instead of 5-D ``scatter_add`` (avoiding TPU SparseCore LLVM
    narrow-int SIMD codegen crashes on small shapes).
    """
    bsz, num_kv_heads, num_groups, bq, bkv = ds.shape
    r_chunk = min(rel_extent, 32)
    n_r = math.ceil(rel_extent / r_chunk)
    r_pad = n_r * r_chunk
    k_chunk = min(bkv, 64)
    n_k = math.ceil(bkv / k_chunk)
    k_pad = n_k * k_chunk

    if n_r == 1 and n_k == 1:
        r_vals = jnp.arange(rel_extent, dtype=jnp.int32)
        match = (dist_blk[..., None] == r_vals).astype(jnp.float32)
        return jnp.einsum(
            "bhgqk,bqkr->bhgqr",
            ds,
            match,
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
        )

    ds_p = jnp.pad(ds, ((0, 0), (0, 0), (0, 0), (0, 0), (0, k_pad - bkv))) if k_pad > bkv else ds
    dist_p = jnp.pad(dist_blk, ((0, 0), (0, 0), (0, k_pad - bkv)), constant_values=-1) if k_pad > bkv else dist_blk

    ds_k = ds_p.reshape(bsz, num_kv_heads, num_groups, bq, n_k, k_chunk).transpose(4, 0, 1, 2, 3, 5)
    dist_k = dist_p.reshape(bsz, bq, n_k, k_chunk).transpose(2, 0, 1, 3)

    r_starts = jnp.arange(n_r, dtype=jnp.int32) * r_chunk
    r_offsets = jnp.arange(r_chunk, dtype=jnp.int32)

    def _r_body(_, r_start):
        r_vals = r_start + r_offsets
        valid_r = r_vals < rel_extent

        def _k_body(acc_r, k_xs):
            ds_blk_k, dist_blk_k = k_xs
            match = ((dist_blk_k[..., None] == r_vals) & valid_r).astype(jnp.float32)
            acc_r = acc_r + jnp.einsum(
                "bhgqk,bqkr->bhgqr",
                ds_blk_k,
                match,
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            return acc_r, None

        acc0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq, r_chunk), dtype=jnp.float32)
        acc_r, _ = jax.lax.scan(_k_body, acc0, (ds_k, dist_k))
        return None, acc_r

    _, chunks = jax.lax.scan(_r_body, None, r_starts)
    return chunks.transpose(1, 2, 3, 4, 0, 5).reshape(bsz, num_kv_heads, num_groups, bq, r_pad)[..., :rel_extent]


def _pad_positions(pos: Array, pad_len: int) -> Array:
    """Pad ``[B, L]`` positions by repeating the last position so block min/max bounds remain tight."""
    if pad_len <= 0:
        return pos
    tail = jnp.broadcast_to(pos[:, -1:], (pos.shape[0], pad_len))
    return jnp.concatenate([pos, tail], axis=1)


def _expand_attention_mask(
    attention_mask: Array | None,
    bsz: int,
    num_kv_heads: int,
    num_groups: int,
    q_len: int,
    kv_len: int,
    pad_q: int,
    pad_k: int,
) -> Array | None:
    """Normalize optional boolean mask to ``[B, 1|Hkv, 1|G, q_pad, kv_pad]``."""
    if attention_mask is None:
        return None
    mask = attention_mask.astype(jnp.bool_)
    if mask.ndim == 2:
        mask = mask[:, None, None, :]
    elif mask.ndim == 3:
        mask = mask[:, None, :, :]
    if mask.ndim != 4:
        raise ValueError(f"attention_mask must be 2-D, 3-D, or 4-D; got shape {attention_mask.shape}.")
    mask = jnp.broadcast_to(mask, (bsz, mask.shape[1], q_len, kv_len))
    if pad_q > 0 or pad_k > 0:
        mask = jnp.pad(mask, ((0, 0), (0, 0), (0, pad_q), (0, pad_k)), constant_values=False)
    if mask.shape[1] == 1:
        return mask[:, :, None, :, :]
    if mask.shape[1] == num_kv_heads * num_groups:
        return mask.reshape(bsz, num_kv_heads, num_groups, mask.shape[2], mask.shape[3])
    raise ValueError(
        f"attention_mask head dim must be 1 or num_q_heads ({num_kv_heads * num_groups}); got {attention_mask.shape}."
    )


def _block_valid_mask(
    dist_blk: Array,
    q_seg_blk: Array | None,
    kv_seg_blk: Array | None,
    attn_mask_blk: Array | None,
    *,
    causal: bool,
    window: tuple[int, int] | None,
) -> Array:
    """Build boolean validity mask ``[B, 1|Hkv, 1|G, bq, bkv]`` for one tile."""
    valid = jnp.ones(dist_blk.shape, dtype=jnp.bool_)
    if q_seg_blk is not None and kv_seg_blk is not None:
        valid = valid & (q_seg_blk[:, :, None] >= 0) & (kv_seg_blk[:, None, :] >= 0)
        valid = valid & (q_seg_blk[:, :, None] == kv_seg_blk[:, None, :])
    if causal:
        valid = valid & (dist_blk >= 0)
    if window is not None:
        w_left, w_right = window
        valid = valid & (dist_blk <= w_left) & (dist_blk >= -w_right)
    valid_5d = valid[:, None, None, :, :]
    if attn_mask_blk is not None:
        valid_5d = valid_5d & attn_mask_blk
    return valid_5d


def _tiled_core_make(
    *,
    scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    bq: int,
    bkv: int,
    q_len: int,
    kv_len: int,
    rel_extent: int,
    matmul_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    precision: jax.lax.PrecisionLike,
    q_offset: int = 0,
):
    """Build a ``@jax.custom_vjp`` tiled attention function with O(bq * bkv) memory."""
    q_pad = math.ceil(q_len / bq) * bq
    kv_pad = math.ceil(kv_len / bkv) * bkv
    pad_q = q_pad - q_len
    pad_k = kv_pad - kv_len
    n_q = q_pad // bq
    n_kv = kv_pad // bkv

    def _prepare_padded(q, k, v, rel_states, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask):
        bsz, num_kv_heads, num_groups, _, head_dim = q.shape
        v_dim = v.shape[-1]

        q_p = jnp.pad(q, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else q
        k_p = jnp.pad(k, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k > 0 else k
        v_p = jnp.pad(v, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k > 0 else v

        rs_p = (
            (jnp.pad(rel_states, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else rel_states)
            if rel_states is not None
            else None
        )
        sinks_p = (
            (jnp.pad(sinks, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else sinks)
            if sinks is not None
            else None
        )

        need_seg = (q_seg is not None) or (kv_seg is not None) or (pad_q > 0) or (pad_k > 0)
        if need_seg:
            qs = jnp.zeros((bsz, q_len), dtype=jnp.int32) if q_seg is None else q_seg.astype(jnp.int32)
            if kv_seg is None:
                kvs = qs if q_len == kv_len else jnp.zeros((bsz, kv_len), dtype=jnp.int32)
            else:
                kvs = kv_seg.astype(jnp.int32)
            qs_p = jnp.pad(qs, ((0, 0), (0, pad_q)), constant_values=-1) if pad_q > 0 else qs
            kvs_p = jnp.pad(kvs, ((0, 0), (0, pad_k)), constant_values=-1) if pad_k > 0 else kvs
        else:
            qs_p = kvs_p = None

        qp_p = _pad_positions(q_pos.astype(jnp.int32), pad_q) if q_pos is not None else None
        kp_p = _pad_positions(kv_pos.astype(jnp.int32), pad_k) if kv_pos is not None else None
        am_p = _expand_attention_mask(attn_mask, bsz, num_kv_heads, num_groups, q_len, kv_len, pad_q, pad_k)

        # Reshape into chunk-major layout [n_chunks, ...]
        q_c = q_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq, head_dim).transpose(3, 0, 1, 2, 4, 5)
        k_c = k_p.reshape(bsz, num_kv_heads, n_kv, bkv, head_dim).transpose(2, 0, 1, 3, 4)
        v_c = v_p.reshape(bsz, num_kv_heads, n_kv, bkv, v_dim).transpose(2, 0, 1, 3, 4)
        rs_c = (
            rs_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq, rs_p.shape[-1]).transpose(3, 0, 1, 2, 4, 5)
            if rs_p is not None
            else None
        )
        sinks_c = (
            sinks_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq, sinks_p.shape[-1]).transpose(3, 0, 1, 2, 4, 5)
            if sinks_p is not None
            else None
        )
        qs_c = qs_p.reshape(bsz, n_q, bq).transpose(1, 0, 2) if qs_p is not None else None
        kvs_c = kvs_p.reshape(bsz, n_kv, bkv).transpose(1, 0, 2) if kvs_p is not None else None
        qp_c = qp_p.reshape(bsz, n_q, bq).transpose(1, 0, 2) if qp_p is not None else None
        kp_c = kp_p.reshape(bsz, n_kv, bkv).transpose(1, 0, 2) if kp_p is not None else None
        am_c = (
            am_p.reshape(am_p.shape[0], am_p.shape[1], am_p.shape[2], n_q, bq, n_kv, bkv).transpose(3, 5, 0, 1, 2, 4, 6)
            if am_p is not None
            else None
        )
        return q_c, k_c, v_c, rs_c, sinks_c, qs_c, kvs_c, qp_c, kp_c, am_c

    def _tile_bounds(q_start, kv_start, qp_blk, kp_blk, bsz):
        if qp_blk is None:
            q_pos_blk = jnp.broadcast_to((q_start + jnp.arange(bq, dtype=jnp.int32))[None, :], (bsz, bq))
            q_min = q_start
            q_max = q_start + (bq - 1)
        else:
            q_pos_blk = qp_blk
            q_min = jnp.min(qp_blk)
            q_max = jnp.max(qp_blk)
        if kp_blk is None:
            k_pos_blk = jnp.broadcast_to((kv_start + jnp.arange(bkv, dtype=jnp.int32))[None, :], (bsz, bkv))
            k_min = kv_start
            k_max = kv_start + (bkv - 1)
        else:
            k_pos_blk = kp_blk
            k_min = jnp.min(kp_blk)
            k_max = jnp.max(kp_blk)
        min_dist = q_min - k_max
        max_dist = q_max - k_min
        return q_pos_blk, k_pos_blk, min_dist, max_dist

    def _is_block_active(min_dist, max_dist):
        active = jnp.asarray(True)
        if causal:
            active = active & (max_dist >= 0)
        if window is not None:
            w_left, w_right = window
            active = active & (min_dist <= w_left) & (max_dist >= -w_right)
        return active

    def _fwd_impl(q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask):
        bsz, num_kv_heads, num_groups, _, _ = q.shape
        v_dim = v.shape[-1]
        q_c, k_c, v_c, rs_c, sinks_c, qs_c, kvs_c, qp_c, kp_c, am_c = _prepare_padded(
            q, k, v, rel_states, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask
        )
        q_starts = jnp.arange(n_q, dtype=jnp.int32) * bq + q_offset
        kv_starts = jnp.arange(n_kv, dtype=jnp.int32) * bkv
        scale_f32 = jnp.asarray(scale, dtype=jnp.float32)
        neg_floor = jnp.asarray(_NEG_FLOOR, dtype=jnp.float32)
        has_rel_param = rel_states is not None and rel_proj is not None
        rel_proj_cast = rel_proj.astype(rel_states.dtype) if has_rel_param else None

        def _q_body(carry, q_xs):
            q_blk, rs_blk, sinks_blk, qs_blk, qp_blk, am_q, q_start = q_xs
            q_m = q_blk.astype(matmul_dtype)
            rel_logits_blk = (
                jnp.einsum(
                    "bhgqd,dr->bhgqr",
                    rs_blk,
                    rel_proj_cast,
                    preferred_element_type=jnp.float32,
                    precision=precision,
                )
                if has_rel_param
                else None
            )

            if sinks_blk is not None:
                m0 = jnp.max(sinks_blk, axis=-1)
                l0 = jnp.sum(jnp.exp(sinks_blk - m0[..., None]), axis=-1)
                has0 = jnp.ones((bsz, num_kv_heads, num_groups, bq), dtype=jnp.bool_)
            else:
                m0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq), dtype=jnp.float32)
                l0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq), dtype=jnp.float32)
                has0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq), dtype=jnp.bool_)
            acc0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq, v_dim), dtype=jnp.float32)

            def _kv_body(state, kv_xs):
                k_blk, v_blk, kvs_blk, kp_blk, am_blk, kv_start = kv_xs
                q_pos_blk, k_pos_blk, min_dist, max_dist = _tile_bounds(q_start, kv_start, qp_blk, kp_blk, bsz)
                active = _is_block_active(min_dist, max_dist)

                def _run_block(st):
                    dist_blk = q_pos_blk[:, :, None] - k_pos_blk[:, None, :]
                    scores = (
                        jnp.einsum(
                            "bhgqd,bhkd->bhgqk",
                            q_m,
                            k_blk.astype(matmul_dtype),
                            preferred_element_type=jnp.float32,
                            precision=precision,
                        )
                        * scale_f32
                    )
                    if has_rel_param:
                        has_rel = (min_dist < rel_extent) & (max_dist >= 0)
                        rel_bias = jax.lax.cond(
                            has_rel,
                            lambda: _gather_rel_bias_tile(rel_logits_blk, dist_blk, rel_extent),
                            lambda: jnp.zeros(scores.shape, dtype=jnp.float32),
                        )
                        scores = scores + rel_bias

                    valid_blk = _block_valid_mask(dist_blk, qs_blk, kvs_blk, am_blk, causal=causal, window=window)
                    blk_has = jnp.broadcast_to(jnp.any(valid_blk, axis=-1), (bsz, num_kv_heads, num_groups, bq))
                    blk_m = jnp.where(blk_has, jnp.max(jnp.where(valid_blk, scores, neg_floor), axis=-1), 0.0)
                    blk_exp = jnp.where(
                        valid_blk,
                        jnp.exp(jnp.where(valid_blk, scores - blk_m[..., None], -100.0)),
                        0.0,
                    )
                    blk_l = jnp.sum(blk_exp, axis=-1)
                    blk_acc = jnp.einsum(
                        "bhgqk,bhkd->bhgqd",
                        blk_exp.astype(matmul_dtype),
                        v_blk.astype(matmul_dtype),
                        preferred_element_type=jnp.float32,
                        precision=precision,
                    )
                    return _merge_online(*st, blk_has, blk_m, blk_l, blk_acc)

                return jax.lax.cond(active, _run_block, lambda st: st, state), None

            (has_tot, m_tot, l_tot, acc_tot), _ = jax.lax.scan(
                _kv_body,
                (has0, m0, l0, acc0),
                (k_c, v_c, kvs_c, kp_c, am_q, kv_starts),
            )
            valid_denom = has_tot & (l_tot > 0.0)
            safe_l = jnp.where(valid_denom, l_tot, 1.0)
            out_blk = (acc_tot / safe_l[..., None]).astype(out_dtype)
            lse_blk = jnp.where(valid_denom, m_tot + jnp.log(safe_l), neg_floor)
            return carry, (out_blk, lse_blk, valid_denom)

        _, (out_c, lse_c, has_c) = jax.lax.scan(
            _q_body,
            None,
            (q_c, rs_c, sinks_c, qs_c, qp_c, am_c, q_starts),
        )
        out_p = out_c.transpose(1, 2, 3, 0, 4, 5).reshape(bsz, num_kv_heads, num_groups, q_pad, v_dim)
        lse_p = lse_c.transpose(1, 2, 3, 0, 4).reshape(bsz, num_kv_heads, num_groups, q_pad)
        has_p = has_c.transpose(1, 2, 3, 0, 4).reshape(bsz, num_kv_heads, num_groups, q_pad)
        return out_p[..., :q_len, :], lse_p[..., :q_len], has_p[..., :q_len]

    @jax.custom_vjp
    def _core(q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask):
        out, _, _ = _fwd_impl(q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask)
        return out

    def _core_fwd(q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask):
        out, lse, has_valid = _fwd_impl(q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask)
        return out, (q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask, out, lse, has_valid)

    def _core_bwd(res, do):
        q, k, v, rel_states, rel_proj, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask, out, lse, has_valid = res
        bsz, num_kv_heads, num_groups, _, head_dim = q.shape
        v_dim = v.shape[-1]

        q_c, k_c, v_c, rs_c, _, qs_c, kvs_c, qp_c, kp_c, am_c = _prepare_padded(
            q, k, v, rel_states, sinks, q_seg, kv_seg, q_pos, kv_pos, attn_mask
        )
        do_p = jnp.pad(do, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else do
        out_p = jnp.pad(out, ((0, 0), (0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else out
        lse_p = jnp.pad(lse, ((0, 0), (0, 0), (0, 0), (0, pad_q)), constant_values=_NEG_FLOOR) if pad_q > 0 else lse
        di_p = jnp.sum(out_p.astype(jnp.float32) * do_p.astype(jnp.float32), axis=-1)

        do_c = do_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq, v_dim).transpose(3, 0, 1, 2, 4, 5)
        lse_c = lse_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq).transpose(3, 0, 1, 2, 4)
        di_c = di_p.reshape(bsz, num_kv_heads, num_groups, n_q, bq).transpose(3, 0, 1, 2, 4)

        q_starts = jnp.arange(n_q, dtype=jnp.int32) * bq + q_offset
        kv_starts = jnp.arange(n_kv, dtype=jnp.int32) * bkv
        kv_indices = jnp.arange(n_kv, dtype=jnp.int32)
        scale_f32 = jnp.asarray(scale, dtype=jnp.float32)
        has_rel_param = rel_states is not None and rel_proj is not None
        rel_proj_cast = rel_proj.astype(rel_states.dtype) if has_rel_param else None
        rel_proj_f32 = rel_proj.astype(jnp.float32) if has_rel_param else None

        dk_init = jnp.zeros((n_kv, bsz, num_kv_heads, bkv, head_dim), dtype=jnp.float32)
        dv_init = jnp.zeros((n_kv, bsz, num_kv_heads, bkv, v_dim), dtype=jnp.float32)
        d_rp_init = jnp.zeros(rel_proj.shape, dtype=jnp.float32) if has_rel_param else None

        def _q_bwd_body(carry, q_xs):
            dk_acc, dv_acc, d_rp_acc = carry
            q_blk, do_blk, lse_blk, di_blk, rs_blk, qs_blk, qp_blk, am_q, q_start = q_xs
            q_m = q_blk.astype(matmul_dtype)
            do_m = do_blk.astype(matmul_dtype)

            rel_logits_blk = (
                jnp.einsum(
                    "bhgqd,dr->bhgqr",
                    rs_blk,
                    rel_proj_cast,
                    preferred_element_type=jnp.float32,
                    precision=precision,
                )
                if has_rel_param
                else None
            )
            dq_blk0 = jnp.zeros((bsz, num_kv_heads, num_groups, bq, head_dim), dtype=jnp.float32)
            d_rl_blk0 = (
                jnp.zeros((bsz, num_kv_heads, num_groups, bq, rel_extent), dtype=jnp.float32) if has_rel_param else None
            )

            def _kv_bwd_body(inner_carry, kv_xs):
                k_blk, v_blk, kvs_blk, kp_blk, am_blk, kv_start, kv_idx = kv_xs
                q_pos_blk, k_pos_blk, min_dist, max_dist = _tile_bounds(q_start, kv_start, qp_blk, kp_blk, bsz)
                active = _is_block_active(min_dist, max_dist)

                def _run_bwd_block(ic):
                    dq_b, d_rl_b, dk_c_in, dv_c_in = ic
                    dist_blk = q_pos_blk[:, :, None] - k_pos_blk[:, None, :]
                    k_m = k_blk.astype(matmul_dtype)
                    v_m = v_blk.astype(matmul_dtype)
                    scores = (
                        jnp.einsum(
                            "bhgqd,bhkd->bhgqk",
                            q_m,
                            k_m,
                            preferred_element_type=jnp.float32,
                            precision=precision,
                        )
                        * scale_f32
                    )
                    if has_rel_param:
                        has_rel = (min_dist < rel_extent) & (max_dist >= 0)
                        rel_bias = jax.lax.cond(
                            has_rel,
                            lambda: _gather_rel_bias_tile(rel_logits_blk, dist_blk, rel_extent),
                            lambda: jnp.zeros(scores.shape, dtype=jnp.float32),
                        )
                        scores = scores + rel_bias

                    valid_blk = _block_valid_mask(dist_blk, qs_blk, kvs_blk, am_blk, causal=causal, window=window)
                    p = jnp.where(
                        valid_blk,
                        jnp.exp(jnp.where(valid_blk, scores - lse_blk[..., None], -100.0)),
                        0.0,
                    )
                    dp = jnp.einsum(
                        "bhgqd,bhkd->bhgqk",
                        do_m,
                        v_m,
                        preferred_element_type=jnp.float32,
                        precision=precision,
                    )
                    ds = p * (dp - di_blk[..., None])
                    ds_scaled = ds * scale_f32

                    dq_b = dq_b + jnp.einsum(
                        "bhgqk,bhkd->bhgqd",
                        ds_scaled.astype(matmul_dtype),
                        k_m,
                        preferred_element_type=jnp.float32,
                        precision=precision,
                    )
                    dk_delta = jnp.einsum(
                        "bhgqk,bhgqd->bhkd",
                        ds_scaled.astype(matmul_dtype),
                        q_m,
                        preferred_element_type=jnp.float32,
                        precision=precision,
                    )
                    dv_delta = jnp.einsum(
                        "bhgqk,bhgqd->bhkd",
                        p.astype(matmul_dtype),
                        do_m,
                        preferred_element_type=jnp.float32,
                        precision=precision,
                    )
                    dk_c_out = dk_c_in.at[kv_idx].add(dk_delta)
                    dv_c_out = dv_c_in.at[kv_idx].add(dv_delta)

                    if has_rel_param:

                        def _add_d_rel_logits(cur_rl):
                            if qp_blk is None and kp_blk is None:
                                delta_rl = _gather_rel_bias_grad_contiguous(ds, q_start, kv_start, bq, bkv, rel_extent)
                            else:
                                delta_rl = _gather_rel_bias_grad_general(ds, dist_blk, rel_extent)
                            return cur_rl + delta_rl

                        d_rl_b = jax.lax.cond(has_rel, _add_d_rel_logits, lambda x: x, d_rl_b)

                    return dq_b, d_rl_b, dk_c_out, dv_c_out

                return jax.lax.cond(active, _run_bwd_block, lambda ic: ic, inner_carry), None

            (dq_blk, d_rl_blk, dk_acc, dv_acc), _ = jax.lax.scan(
                _kv_bwd_body,
                (dq_blk0, d_rl_blk0, dk_acc, dv_acc),
                (k_c, v_c, kvs_c, kp_c, am_q, kv_starts, kv_indices),
            )

            if has_rel_param:
                d_rs_blk = jnp.einsum(
                    "bhgqr,dr->bhgqd",
                    d_rl_blk,
                    rel_proj_f32,
                    preferred_element_type=jnp.float32,
                    precision=precision,
                ).astype(rel_states.dtype)
                d_rp_acc = d_rp_acc + jnp.einsum(
                    "bhgqd,bhgqr->dr",
                    rs_blk.astype(jnp.float32),
                    d_rl_blk,
                    preferred_element_type=jnp.float32,
                    precision=precision,
                )
            else:
                d_rs_blk = None

            return (dk_acc, dv_acc, d_rp_acc), (dq_blk.astype(q.dtype), d_rs_blk)

        (dk_c, dv_c, d_rp), (dq_c, d_rs_c) = jax.lax.scan(
            _q_bwd_body,
            (dk_init, dv_init, d_rp_init),
            (q_c, do_c, lse_c, di_c, rs_c, qs_c, qp_c, am_c, q_starts),
        )

        dq = dq_c.transpose(1, 2, 3, 0, 4, 5).reshape(bsz, num_kv_heads, num_groups, q_pad, head_dim)[..., :q_len, :]
        dk = dk_c.transpose(1, 2, 0, 3, 4).reshape(bsz, num_kv_heads, kv_pad, head_dim)[..., :kv_len, :].astype(k.dtype)
        dv = dv_c.transpose(1, 2, 0, 3, 4).reshape(bsz, num_kv_heads, kv_pad, v_dim)[..., :kv_len, :].astype(v.dtype)

        if has_rel_param:
            d_rel_states = (
                d_rs_c.transpose(1, 2, 3, 0, 4, 5)
                .reshape(bsz, num_kv_heads, num_groups, q_pad, rel_states.shape[-1])[..., :q_len, :]
                .astype(rel_states.dtype)
            )
            d_rel_proj = d_rp.astype(rel_proj.dtype)
        else:
            d_rel_states = None
            d_rel_proj = None

        if sinks is not None:
            di = jnp.sum(out.astype(jnp.float32) * do.astype(jnp.float32), axis=-1)
            p_sink = jnp.where(
                has_valid[..., None],
                jnp.exp(jnp.where(has_valid[..., None], sinks - lse[..., None], -100.0)),
                0.0,
            )
            d_sinks = (-p_sink * di[..., None]).astype(sinks.dtype)
        else:
            d_sinks = None

        return (dq, dk, dv, d_rel_states, d_rel_proj, d_sinks, None, None, None, None, None)

    _core.defvjp(_core_fwd, _core_bwd)
    return _core


def relative_bias_attention_xla(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: Array | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    attention_mask: Bool[Array, "batch mask_heads q_len kv_len"] | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 512,
    kv_chunk_size: int = 512,
    q_offset: int = 0,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Tiled O(bq * bkv) XLA implementation of relative-position-bias + sink attention.

    Args:
        query: Query tensor ``[batch, q_len, num_q_heads, head_dim]``.
        key: Key tensor ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Value tensor ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        rel_states: Optional low-rank query relative states ``[batch, q_len, num_q_heads, d_rel]``.
        rel_proj: Optional relative distance projection ``[d_rel, rel_extent]``.
            Must be provided iff ``rel_states`` is provided.
        softmax_aux: Optional 1-D, 2-D, 3-D, or 4-D attention sink logits.
        q_segment_ids: Optional query segment IDs ``[batch, q_len]`` (negative = padding).
        kv_segment_ids: Optional KV segment IDs ``[batch, kv_len]`` (negative = padding).
        q_positions: Optional query positions ``[batch, q_len]`` (defaults to ``q_offset..q_offset+q_len-1``).
        kv_positions: Optional KV positions ``[batch, kv_len]`` (defaults to ``0..kv_len-1``).
        attention_mask: Optional explicit boolean mask ``[batch, 1|Hq, q_len, kv_len]``.
        softmax_scale: Logit scaling factor; defaults to ``head_dim ** -0.5``.
        causal: Apply causal masking ``kv_pos <= q_pos``. Defaults to ``True``.
        sliding_window: Optional HF window size ``W`` or ``(left, right)`` inclusive bounds.
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Query tile size for bounded-memory ``lax.scan``.
        kv_chunk_size: KV tile size for bounded-memory ``lax.scan``.
        q_offset: Non-negative position offset applied to implicit contiguous query
            positions when ``q_positions`` is ``None``.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]`` in ``query.dtype``.
    """
    q_offset = int(q_offset)
    if q_offset < 0:
        raise ValueError(f"q_offset must be non-negative, got {q_offset}.")
    bsz, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    v_dim = value.shape[3]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if (rel_states is None) != (rel_proj is None):
        raise ValueError("rel_states and rel_proj must either both be provided or both be None.")
    if rel_states is not None and rel_proj is not None:
        if rel_states.shape[:3] != (bsz, q_len, num_q_heads):
            raise ValueError(
                f"rel_states leading shape must match (B, Q, Hq)={(bsz, q_len, num_q_heads)}, got {rel_states.shape}."
            )
        if rel_proj.ndim != 2 or rel_proj.shape[0] != rel_states.shape[3]:
            raise ValueError(
                f"rel_proj must have shape (d_rel={rel_states.shape[3]}, rel_extent), got {rel_proj.shape}."
            )

    num_groups = num_q_heads // num_kv_heads
    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    window = normalize_sliding_window(sliding_window)
    out_dtype = query.dtype
    matmul_dtype = jnp.promote_types(query.dtype, key.dtype)
    resolved_precision = jax.lax.Precision.HIGHEST if (precision is None and matmul_dtype == jnp.float32) else precision
    rel_extent = int(rel_proj.shape[1]) if rel_proj is not None else 0

    if q_len == 0 or kv_len == 0:
        return jnp.zeros((bsz, q_len, num_q_heads, v_dim), dtype=out_dtype)

    bq = min(max(1, int(q_chunk_size)), q_len)
    bkv = min(max(1, int(kv_chunk_size)), kv_len)

    # BTHD -> [B, Hkv, G, Q, D] and [B, Hkv, K, D]
    q_grp = query.transpose(0, 2, 1, 3).reshape(bsz, num_kv_heads, num_groups, q_len, head_dim)
    k_bhtd = key.transpose(0, 2, 1, 3)
    v_bhtd = value.transpose(0, 2, 1, 3)
    rs_grp = (
        rel_states.transpose(0, 2, 1, 3).reshape(bsz, num_kv_heads, num_groups, q_len, rel_states.shape[3])
        if rel_states is not None
        else None
    )
    sinks_5d = normalize_sinks_bthd(softmax_aux, bsz, q_len, num_q_heads, num_kv_heads)

    core = _tiled_core_make(
        scale=scale,
        causal=bool(causal),
        window=window,
        bq=bq,
        bkv=bkv,
        q_len=q_len,
        kv_len=kv_len,
        rel_extent=rel_extent,
        matmul_dtype=matmul_dtype,
        out_dtype=out_dtype,
        precision=resolved_precision,
        q_offset=q_offset,
    )
    out_grp = core(
        q_grp,
        k_bhtd,
        v_bhtd,
        rs_grp,
        rel_proj,
        sinks_5d,
        q_segment_ids,
        kv_segment_ids,
        q_positions,
        kv_positions,
        attention_mask,
    )
    return out_grp.reshape(bsz, num_q_heads, q_len, v_dim).transpose(0, 2, 1, 3)
