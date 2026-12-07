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

"""Pure JAX/XLA implementation of Q/K-tiled online-softmax ALiBi attention."""

from __future__ import annotations

import jax
from jax import numpy as jnp
from jaxtyping import Array, Bool, DTypeLike, Float, Int


def alibi_blockwise_attention_xla(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    alibi_slopes: Float[Array, "..."] | None = None,
    alibi_bias: Float[Array, "..."] | None = None,
    attention_mask: Bool[Array, "..."] | None = None,
    q_segment_ids: Int[Array, "..."] | None = None,
    kv_segment_ids: Int[Array, "..."] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    query_chunk_size: int = 128,
    key_chunk_size: int = 512,
    softmax_dtype: DTypeLike = jnp.float32,
    out_dtype: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Exact ``O(query_chunk_size * key_chunk_size)`` tiled online-softmax ALiBi attention.

    Avoids materializing quadratic ``[B, H, Q, K]`` score/bias tensors by scanning
    over query and key/value blocks with rematerialized ``jax.checkpoint`` bodies
    and numerically stable online softmax accumulation.

    Args:
        query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        alibi_slopes: Optional per-head ALiBi slopes ``[num_q_heads]`` or
            ``[batch, num_q_heads]``. Ignored when ``alibi_bias`` is provided.
        alibi_bias: Optional additive bias tensor of shape ``[H, K]``,
            ``[H, Q, K]``, or ``[B|1, H|1, Q|1, K]``.
        attention_mask: Optional boolean mask of shape ``[B, K]``, ``[B, Q, K]``,
            or ``[B, H|1, Q, K]`` where ``True`` marks attendable pairs.
        q_segment_ids: Optional query packed-sequence segment ids ``[B, Q]``
            (or ``[B, 1, Q]``); negative ids denote padding.
        kv_segment_ids: Optional key/value packed-sequence segment ids ``[B, K]``
            (or ``[B, 1, K]``); negative ids denote padding.
        q_positions: Optional query token positions ``[B, Q]`` (defaults to ``0..Q-1``).
        kv_positions: Optional key token positions ``[B, K]`` (defaults to ``0..K-1``).
        softmax_aux: Optional attention sink logits (1D, 2D, or 4D).
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to enforce ``kv_pos <= q_pos`` (automatically disabled
            for single-token decode ``q_len == 1 and kv_len > 1`` when neither
            ``q_positions`` nor ``kv_positions`` is provided, in which case the
            query position defaults to ``kv_len - 1``).
        sliding_window: Optional window size ``int`` (symmetric ``window - 1``)
            or ``(left_window, right_window)`` tuple.
        logits_soft_cap: Optional tanh soft-cap applied after ALiBi bias.
        query_chunk_size: Query tile size for outer scan (default: 128).
        key_chunk_size: Key/value tile size for inner scan (default: 512).
        softmax_dtype: Accumulation dtype for online softmax (default: ``jnp.float32``).
        out_dtype: Output dtype (defaults to ``query.dtype``).
        precision: Optional JAX matmul precision.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]`` in ``out_dtype``.

    Raises:
        ValueError: On head-count divisibility, chunk size, or ``softmax_aux`` shape errors.
    """
    batch_size, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    vhead_dim = value.shape[-1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if query_chunk_size < 1 or key_chunk_size < 1:
        raise ValueError(
            f"query_chunk_size ({query_chunk_size}) and key_chunk_size ({key_chunk_size}) must be positive."
        )

    kv_reps = num_q_heads // num_kv_heads
    acc_dtype = jnp.dtype(softmax_dtype) if softmax_dtype is not None else jnp.float32
    target_dtype = jnp.dtype(out_dtype) if out_dtype is not None else query.dtype
    if q_len == 0 or kv_len == 0:
        return jnp.zeros((batch_size, q_len, num_q_heads, vhead_dim), dtype=target_dtype)

    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    bq = min(int(query_chunk_size), q_len)
    bk = min(int(key_chunk_size), kv_len)
    pad_q = (-q_len) % bq
    pad_k = (-kv_len) % bk
    q_len_pad = q_len + pad_q
    kv_len_pad = kv_len + pad_k
    n_q = q_len_pad // bq
    n_k = kv_len_pad // bk

    q_pad = jnp.pad(query, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
    k_pad = jnp.pad(key, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
    v_pad = jnp.pad(value, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
    k_valid_tail = jnp.arange(kv_len_pad, dtype=jnp.int32) < kv_len

    q_seg: Array | None = q_segment_ids
    kv_seg: Array | None = kv_segment_ids
    if q_seg is not None or kv_seg is not None:
        if q_seg is None:
            q_seg = kv_seg
        if kv_seg is None:
            kv_seg = q_seg
        assert q_seg is not None and kv_seg is not None
        q_seg = jnp.asarray(q_seg, dtype=jnp.int32)
        kv_seg = jnp.asarray(kv_seg, dtype=jnp.int32)
        if q_seg.ndim == 3:
            q_seg = q_seg[:, 0, :]
        if kv_seg.ndim == 3:
            kv_seg = kv_seg[:, 0, :]
        q_seg = jnp.pad(q_seg[:, :q_len], ((0, 0), (0, pad_q)), constant_values=jnp.int32(-1))
        kv_seg = jnp.pad(kv_seg[:, :kv_len], ((0, 0), (0, pad_k)), constant_values=jnp.int32(-1))

    if q_positions is None:
        q_pos_base = (
            jnp.full((1, 1), kv_len - 1, dtype=jnp.int32)
            if (causal and q_len == 1 and kv_len > 1)
            else jnp.arange(q_len, dtype=jnp.int32)[None, :]
        )
        q_pos = jnp.broadcast_to(q_pos_base, (batch_size, q_len))
    else:
        q_pos = jnp.broadcast_to(jnp.asarray(q_positions, dtype=jnp.int32)[:, :q_len], (batch_size, q_len))
    if kv_positions is None:
        kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch_size, kv_len))
    else:
        kv_pos = jnp.broadcast_to(jnp.asarray(kv_positions, dtype=jnp.int32)[:, :kv_len], (batch_size, kv_len))
    q_pos_pad = jnp.pad(q_pos, ((0, 0), (0, pad_q)))
    kv_pos_pad = jnp.pad(kv_pos, ((0, 0), (0, pad_k)))

    dense_mask: Array | None = None
    if attention_mask is not None:
        dm = jnp.asarray(attention_mask, dtype=jnp.bool_)
        if dm.ndim == 2:
            dm = dm[:, None, None, :kv_len]
        elif dm.ndim == 3:
            dm = dm[:, None, :q_len, :kv_len]
        elif dm.ndim == 4:
            dm = dm[:, :, :q_len, :kv_len]
        else:
            raise ValueError(f"attention_mask must be 2D, 3D, or 4D, got shape {dm.shape}.")
        dm_pad_q = pad_q if dm.shape[2] == q_len else 0
        dm_pad_k = pad_k if dm.shape[3] == kv_len else 0
        dense_mask = jnp.pad(dm, ((0, 0), (0, 0), (0, dm_pad_q), (0, dm_pad_k)), constant_values=False)

    bias_pad: Array | None = None
    if alibi_bias is not None:
        b = jnp.asarray(alibi_bias, dtype=acc_dtype)
        if b.ndim == 2:
            b = b[None, :, None, :]
        elif b.ndim == 3:
            b = b[None, :, :, :]
        elif b.ndim != 4:
            raise ValueError(f"alibi_bias must be 2D, 3D, or 4D, got shape {b.shape}.")
        if b.shape[2] > q_len:
            b = b[:, :, :q_len, :]
        if b.shape[3] > kv_len:
            b = b[:, :, :, :kv_len]
        if b.shape[2] not in (1, q_len) or b.shape[3] not in (1, kv_len):
            raise ValueError(
                f"alibi_bias spatial dims must be 1 or >= (q_len={q_len}, kv_len={kv_len}); got shape {b.shape}."
            )
        b_pad_q = pad_q if b.shape[2] == q_len else 0
        b_pad_k = pad_k if b.shape[3] == kv_len else 0
        bias_pad = jnp.pad(b, ((0, 0), (0, 0), (0, b_pad_q), (0, b_pad_k)))

    causal_eff = bool(causal) and not (q_len == 1 and kv_len > 1 and q_positions is None and kv_positions is None)
    if sliding_window is not None:
        if isinstance(sliding_window, tuple):
            left_win, right_win = int(sliding_window[0]), int(sliding_window[1])
        else:
            left_win = right_win = max(int(sliding_window) - 1, 0)
    else:
        left_win = right_win = 0

    slopes_acc: Array | None = None
    if alibi_slopes is not None:
        s_arr = jnp.asarray(alibi_slopes, dtype=acc_dtype)
        if s_arr.ndim == 1:
            slopes_acc = s_arr[None, :, None, None]
        elif s_arr.ndim == 2:
            slopes_acc = s_arr[:, :, None, None]
        else:
            raise ValueError(f"alibi_slopes must be 1D or 2D, got shape {s_arr.shape}.")

    scale_acc = jnp.asarray(scale, dtype=acc_dtype)
    cap_acc = jnp.asarray(logits_soft_cap, dtype=acc_dtype) if logits_soft_cap else None
    neg_inf = jnp.asarray(-jnp.inf, dtype=acc_dtype)
    zero_acc = jnp.asarray(0.0, dtype=acc_dtype)
    denom_floor = jnp.asarray(max(1e-30, float(jnp.finfo(acc_dtype).tiny)), dtype=acc_dtype)

    q_blocks = q_pad.reshape(batch_size, n_q, bq, num_q_heads, head_dim)
    k_blocks = k_pad.reshape(batch_size, n_k, bk, num_kv_heads, head_dim)
    v_blocks = v_pad.reshape(batch_size, n_k, bk, num_kv_heads, vhead_dim)
    q_pos_blocks = q_pos_pad.reshape(batch_size, n_q, bq)
    kv_pos_blocks = kv_pos_pad.reshape(batch_size, n_k, bk)
    k_tail_blocks = k_valid_tail.reshape(n_k, bk)
    q_seg_blocks = q_seg.reshape(batch_size, n_q, bq) if q_seg is not None else None
    kv_seg_blocks = kv_seg.reshape(batch_size, n_k, bk) if kv_seg is not None else None

    aux_lse_pad: Array | None = None
    if softmax_aux is not None:
        aux = jnp.asarray(softmax_aux, dtype=acc_dtype)
        if aux.ndim == 4:
            if aux.shape[0] not in (1, batch_size) or aux.shape[2] not in (1, q_len):
                raise ValueError(
                    f"4-D softmax_aux must match batch ({batch_size}) and q_len ({q_len}) or 1; got shape {aux.shape}."
                )
            if aux.shape[1] in (num_q_heads, 1):
                pass
            elif aux.shape[1] == num_kv_heads and num_q_heads % num_kv_heads == 0:
                aux = jnp.repeat(aux, kv_reps, axis=1)
            else:
                raise ValueError(
                    f"4-D softmax_aux head dim must be 1, num_kv_heads ({num_kv_heads}) or "
                    f"num_q_heads ({num_q_heads}); got shape {aux.shape}."
                )
            aux_lse = jax.scipy.special.logsumexp(aux, axis=-1, keepdims=True).astype(acc_dtype)
            if aux_lse.shape[2] == q_len and pad_q > 0:
                aux_lse_pad = jnp.pad(
                    aux_lse,
                    ((0, 0), (0, 0), (0, pad_q), (0, 0)),
                    constant_values=neg_inf,
                )
            else:
                aux_lse_pad = aux_lse
        else:
            if aux.ndim == 1:
                aux = aux[:, None] if aux.shape[0] == num_q_heads else aux[None, :]
            if aux.ndim != 2:
                raise ValueError(f"softmax_aux must be 1-D, 2-D, or 4-D, got shape {aux.shape}.")
            if aux.shape[0] in (num_q_heads, 1):
                pass
            elif aux.shape[0] == num_kv_heads and num_q_heads % num_kv_heads == 0:
                aux = jnp.repeat(aux, kv_reps, axis=0)
            else:
                raise ValueError(
                    f"softmax_aux rows must be 1, num_kv_heads ({num_kv_heads}) or num_q_heads ({num_q_heads}); "
                    f"got shape {aux.shape}."
                )
            aux_lse_pad = jax.scipy.special.logsumexp(aux, axis=-1, keepdims=True).astype(acc_dtype)[None, :, None, :]

    @jax.checkpoint
    def _q_body(_, q_idx):
        q_tile = q_blocks[:, q_idx].astype(acc_dtype)
        qp_tile = q_pos_blocks[:, q_idx]
        qs_tile = q_seg_blocks[:, q_idx] if q_seg_blocks is not None else None
        q_start = q_idx * bq

        @jax.checkpoint
        def _k_body(carry, k_idx):
            m, denom, acc = carry
            k_tile = k_blocks[:, k_idx].astype(acc_dtype)
            v_tile = v_blocks[:, k_idx].astype(acc_dtype)
            if kv_reps > 1:
                k_tile = jnp.repeat(k_tile, kv_reps, axis=2)
                v_tile = jnp.repeat(v_tile, kv_reps, axis=2)
            kp_tile = kv_pos_blocks[:, k_idx]
            k_start = k_idx * bk

            scores = (
                jnp.einsum("bqhd,bkhd->bhqk", q_tile, k_tile, preferred_element_type=acc_dtype, precision=precision)
                * scale_acc
            )
            if bias_pad is not None:
                b_q_start = 0 if bias_pad.shape[2] == 1 else q_start
                b_q_size = 1 if bias_pad.shape[2] == 1 else bq
                b_k_start = 0 if bias_pad.shape[3] == 1 else k_start
                b_k_size = 1 if bias_pad.shape[3] == 1 else bk
                b_tile = jax.lax.dynamic_slice(
                    bias_pad,
                    (0, 0, b_q_start, b_k_start),
                    (bias_pad.shape[0], bias_pad.shape[1], b_q_size, b_k_size),
                )
                scores = scores + b_tile
            elif slopes_acc is not None:
                rel = (kp_tile[:, None, :] - qp_tile[:, :, None]).astype(acc_dtype)
                scores = scores + slopes_acc * rel[:, None, :, :]

            if cap_acc is not None:
                scores = cap_acc * jnp.tanh(scores / cap_acc)

            valid = k_tail_blocks[k_idx][None, None, None, :]
            if qs_tile is not None and kv_seg_blocks is not None:
                ks_tile = kv_seg_blocks[:, k_idx]
                seg_ok = (
                    (qs_tile[:, :, None] >= 0)
                    & (ks_tile[:, None, :] >= 0)
                    & (qs_tile[:, :, None] == ks_tile[:, None, :])
                )
                valid = valid & seg_ok[:, None, :, :]
            if causal_eff:
                valid = valid & (kp_tile[:, None, None, :] <= qp_tile[:, None, :, None])
            if sliding_window is not None:
                valid = valid & (kp_tile[:, None, None, :] >= qp_tile[:, None, :, None] - left_win)
                valid = valid & (kp_tile[:, None, None, :] <= qp_tile[:, None, :, None] + right_win)
            if dense_mask is not None:
                m_q_start = 0 if dense_mask.shape[2] == 1 else q_start
                m_q_size = 1 if dense_mask.shape[2] == 1 else bq
                m_k_start = 0 if dense_mask.shape[3] == 1 else k_start
                m_k_size = 1 if dense_mask.shape[3] == 1 else bk
                dm_tile = jax.lax.dynamic_slice(
                    dense_mask,
                    (0, 0, m_q_start, m_k_start),
                    (dense_mask.shape[0], dense_mask.shape[1], m_q_size, m_k_size),
                )
                valid = valid & dm_tile

            masked_scores = jnp.where(valid, scores, neg_inf)
            tile_max = jnp.max(masked_scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m, tile_max)
            m_safe = jnp.where(jnp.isfinite(m_new), m_new, zero_acc)
            alpha = jnp.where(jnp.isfinite(m), jnp.exp(m - m_safe), zero_acc)
            probs = jnp.where(valid, jnp.exp(masked_scores - m_safe), zero_acc)
            denom_new = denom * alpha + jnp.sum(probs, axis=-1, keepdims=True)
            acc_new = acc * alpha.transpose(0, 2, 1, 3) + jnp.einsum(
                "bhqk,bkhd->bqhd", probs, v_tile, preferred_element_type=acc_dtype, precision=precision
            )
            return (m_new, denom_new, acc_new), None

        init_m = jnp.full((batch_size, num_q_heads, bq, 1), -jnp.inf, dtype=acc_dtype)
        init_denom = jnp.zeros((batch_size, num_q_heads, bq, 1), dtype=acc_dtype)
        init_acc = jnp.zeros((batch_size, bq, num_q_heads, vhead_dim), dtype=acc_dtype)
        (m_fin, denom_fin, acc_fin), _ = jax.lax.scan(_k_body, (init_m, init_denom, init_acc), jnp.arange(n_k))

        if aux_lse_pad is not None:
            if aux_lse_pad.shape[2] == 1:
                aux_lse = aux_lse_pad
            else:
                aux_lse = jax.lax.dynamic_slice(
                    aux_lse_pad,
                    (0, 0, q_start, 0),
                    (aux_lse_pad.shape[0], aux_lse_pad.shape[1], bq, 1),
                )
            m_total = jnp.maximum(m_fin, aux_lse)
            m_safe = jnp.where(jnp.isfinite(m_total), m_total, zero_acc)
            alpha = jnp.where(jnp.isfinite(m_fin), jnp.exp(m_fin - m_safe), zero_acc)
            aux_exp = jnp.where(jnp.isfinite(aux_lse), jnp.exp(aux_lse - m_safe), zero_acc)
            denom_fin = denom_fin * alpha + aux_exp
            acc_fin = acc_fin * alpha.transpose(0, 2, 1, 3)

        denom_bthd = denom_fin.transpose(0, 2, 1, 3)
        out_tile = jnp.where(denom_bthd > zero_acc, acc_fin / jnp.maximum(denom_bthd, denom_floor), zero_acc)
        return None, out_tile.astype(target_dtype)

    _, out_blocks = jax.lax.scan(_q_body, None, jnp.arange(n_q))
    return out_blocks.transpose(1, 0, 2, 3, 4).reshape(batch_size, q_len_pad, num_q_heads, vhead_dim)[:, :q_len]
