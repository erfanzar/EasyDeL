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

"""Pure JAX/XLA packed compressed-window attention and selected-entry STE gradient hook."""

from __future__ import annotations

import jax
from jax import numpy as jnp
from jaxtyping import Array, Float, Int

_MASK_MIN = float(jnp.finfo(jnp.float32).min)


def attach_selected_entry_ste_xla(
    attn_out: Float[Array, "batch num_heads q_len head_dim"],
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    softmax_aux: Float[Array, "num_heads"],
    token_valid: Array,
    entry_topk: Int[Array, "batch q_len k"],
    selected_scores: Float[Array, "batch q_len k"],
    *,
    softmax_scale: float | None = None,
    window: int = 128,
    precision: jax.lax.PrecisionLike = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    block_q: int = 64,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Attach zero-primal exact STE gradients for top-k selected compressed entries.

    Primal output is ``attn_out`` unchanged. The backward pass computes the exact
    head-summed softmax cotangent w.r.t. ``selected_scores`` ``[B, S, k]`` in
    rematerialized query tiles of size ``block_q``, using
    ``O(B * H * block_q * (window + k))`` memory instead of materializing
    ``[B, S, S]`` or ``[B, S, T]`` dense biases.

    Args:
        attn_out: Primal attention output ``[B, H, S, D]`` to pass through unchanged.
        query: Rotated queries ``[B, H, S, D]``.
        kv: Shared token + compressed-entry KV axis ``[B, S + T, D]``.
        softmax_aux: Per-head sink logits ``[H]``.
        token_valid: Per-key token validity ``[B, S]``.
        entry_topk: Selected compressed-entry indices ``[B, S, k]`` (``-1`` padded).
        selected_scores: Differentiable indexer scores ``[B, S, k]`` corresponding
            to ``entry_topk``.
        softmax_scale: Logit scale; defaults to ``D ** -0.5``.
        window: Sliding-window token span.
        precision: Optional JAX matmul precision.
        q_segment_ids: Optional packed-document segment ids ``[B, S]``
            (negative ids denote padding).
        block_q: Query tile size for rematerialized backward scan.

    Returns:
        ``attn_out`` unchanged in the forward pass, with exact STE cotangents
        flowing to ``selected_scores`` in reverse-mode AD.
    """
    if entry_topk.shape[-1] == 0:
        return attn_out
    scaling = float(query.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    has_seg = q_segment_ids is not None
    seg_arg = q_segment_ids.astype(jnp.int32) if has_seg else jnp.zeros((0,), dtype=jnp.int32)
    score_dtype = selected_scores.dtype

    @jax.custom_vjp
    def _ste(out, q_, kv_, sinks_, valid_, topk_, sel_scores_, seg_):
        del q_, kv_, sinks_, valid_, topk_, sel_scores_, seg_
        return out

    def _fwd(out, q_, kv_, sinks_, valid_, topk_, sel_scores_, seg_):
        del sel_scores_
        return out, (out, q_, kv_, sinks_, valid_, topk_, seg_)

    def _bwd(res, dout):
        out, q_, kv_, sinks_, valid_, topk_, seg_ = res
        batch, heads, seq_len, dim = q_.shape
        num_entries = kv_.shape[1] - seq_len
        k = topk_.shape[-1]
        if num_entries <= 0 or seq_len == 0:
            d_sel = jnp.zeros((batch, seq_len, k), dtype=score_dtype)
            return dout, jnp.zeros_like(q_), jnp.zeros_like(kv_), jnp.zeros_like(sinks_), None, None, d_sel, None

        tile = max(1, min(int(block_q), seq_len))
        tiles = (seq_len + tile - 1) // tile
        pad = tiles * tile - seq_len
        q_pad = jnp.pad(q_, ((0, 0), (0, 0), (0, pad), (0, 0)))
        o_pad = jnp.pad(out, ((0, 0), (0, 0), (0, pad), (0, 0)))
        do_pad = jnp.pad(dout, ((0, 0), (0, 0), (0, pad), (0, 0)))
        topk_pad = jnp.pad(topk_.astype(jnp.int32), ((0, 0), (0, pad), (0, 0)), constant_values=-1)
        seg_pad = jnp.pad(seg_, ((0, 0), (0, pad)), constant_values=-1) if has_seg else None

        tok_kv = kv_[:, :seq_len]
        ent_kv = kv_[:, seq_len:]
        span = min(tile + int(window) - 1, seq_len)
        valid_b = valid_.astype(jnp.bool_)
        sink_col = sinks_.astype(jnp.float32).reshape(1, heads, 1, 1)

        @jax.checkpoint
        def _tile_bwd(tile_idx):
            start = tile_idx * tile
            q_t = jax.lax.dynamic_slice_in_dim(q_pad, start, tile, axis=2)
            o_t = jax.lax.dynamic_slice_in_dim(o_pad, start, tile, axis=2).astype(jnp.float32)
            do_t = jax.lax.dynamic_slice_in_dim(do_pad, start, tile, axis=2).astype(jnp.float32)
            topk_t = jax.lax.dynamic_slice_in_dim(topk_pad, start, tile, axis=1)

            lo = jnp.clip(start - int(window) + 1, 0, seq_len - span)
            k_tok = jax.lax.dynamic_slice_in_dim(tok_kv, lo, span, axis=1)
            key_ok = jax.lax.dynamic_slice_in_dim(valid_b, lo, span, axis=1)
            q_pos = start + jnp.arange(tile, dtype=jnp.int32)[:, None]
            k_pos = lo + jnp.arange(span, dtype=jnp.int32)[None, :]
            tok_ok = ((k_pos <= q_pos) & (k_pos > q_pos - int(window)))[None] & key_ok[:, None, :]
            q_seg_t = None
            if seg_pad is not None:
                q_seg_t = jax.lax.dynamic_slice_in_dim(seg_pad, start, tile, axis=1)
                k_seg_t = jax.lax.dynamic_slice_in_dim(seg_, lo, span, axis=1)
                tok_ok = tok_ok & (k_seg_t[:, None, :] == q_seg_t[:, :, None]) & (k_seg_t[:, None, :] >= 0)
            tok_logits = jnp.einsum("bhqd,bsd->bhqs", q_t, k_tok, precision=precision).astype(jnp.float32) * scaling
            tok_logits = jnp.where(tok_ok[:, None, :, :], tok_logits, _MASK_MIN)

            pick_ok = (topk_t >= 0) & (topk_t < num_entries)
            if q_seg_t is not None:
                pick_ok = pick_ok & (q_seg_t[:, :, None] >= 0)
            safe_idx = jnp.where(pick_ok, jnp.clip(topk_t, 0, num_entries - 1), 0)
            flat_idx = safe_idx.reshape(batch, tile * k)
            k_ent = jnp.take_along_axis(ent_kv, flat_idx[:, :, None], axis=1).reshape(batch, tile, k, dim)
            ent_logits = jnp.einsum("bhqd,bqkd->bhqk", q_t, k_ent, precision=precision).astype(jnp.float32) * scaling
            ent_logits = jnp.where(pick_ok[:, None, :, :], ent_logits, _MASK_MIN)

            sink_t = jnp.broadcast_to(sink_col, (batch, heads, tile, 1))
            all_logits = jnp.concatenate([tok_logits, ent_logits, sink_t], axis=-1)
            max_l = jnp.max(all_logits, axis=-1, keepdims=True)
            lse = max_l + jnp.log(jnp.sum(jnp.exp(all_logits - max_l), axis=-1, keepdims=True))
            p_ent = jnp.where(pick_ok[:, None, :, :], jnp.exp(ent_logits - lse), 0.0)

            delta = jnp.sum(do_t * o_t, axis=-1, keepdims=True)
            dv_dot = jnp.einsum("bhqd,bqkd->bhqk", do_t, k_ent.astype(jnp.float32), precision=precision)
            d_tile = jnp.sum(p_ent * (dv_dot - delta), axis=1)
            return jnp.where(pick_ok, d_tile, 0.0)

        blocks = jax.lax.map(_tile_bwd, jnp.arange(tiles, dtype=jnp.int32))
        d_sel = blocks.transpose(1, 0, 2, 3).reshape(batch, tiles * tile, k)[:, :seq_len, :].astype(score_dtype)
        return dout, jnp.zeros_like(q_), jnp.zeros_like(kv_), jnp.zeros_like(sinks_), None, None, d_sel, None

    _ste.defvjp(_fwd, _bwd)
    return _ste(
        attn_out,
        jax.lax.stop_gradient(query),
        jax.lax.stop_gradient(kv),
        jax.lax.stop_gradient(softmax_aux),
        jnp.asarray(token_valid, dtype=jnp.bool_),
        entry_topk,
        selected_scores,
        seg_arg,
    )


def packed_compressed_window_attention_xla(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    softmax_aux: Float[Array, "num_heads"],
    token_valid: Array,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    entry_topk: Int[Array, "batch q_len k"] | None = None,
    entry_bias: Float[Array, "..."] | None = None,
    selected_scores: Float[Array, "batch q_len k"] | None = None,
    *,
    softmax_scale: float | None = None,
    window: int = 128,
    block_q: int = 64,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Q-tiled ``@jax.checkpoint`` compressed-window attention with packed-document isolation and STE support.

    Processes queries in rematerialized tiles of size ``block_q`` so sliding-window
    tokens never leak across packed documents, neither ``[B, 1, S, S]`` nor dense
    ``[B, 1, S, T]`` selection biases are materialized, and primal outputs and
    ``selected_scores`` STE gradients share the exact same fp32 softmax.

    Args:
        query: Rotated queries ``[B, H, S, D]``.
        kv: Shared KV axis ``[B, S + T, D]`` (token KVs followed by compressed entries).
        softmax_aux: Per-head attention sink logits ``[H]``.
        token_valid: Per-key token validity ``[B, S]``.
        q_segment_ids: Optional packed-document segment ids ``[B, S]`` (negative
            values mark padding). When ``None``, all tokens are treated as one document.
        entry_topk: Optional top-k selected compressed-entry indices ``[B, S, k]``
            (``-1`` padded).
        entry_bias: Optional dense compressed-entry bias ``[B, S, T]`` or
            ``[B, 1, S, T]`` used when ``entry_topk`` is ``None``.
        selected_scores: Optional differentiable indexer scores ``[B, S, k]``
            attached via straight-through estimation ``s - stop_gradient(s)`` onto
            the selected-entry logits.
        softmax_scale: Logit scale; defaults to ``D ** -0.5``.
        window: Sliding-window token span (must be ``>= 1``).
        block_q: Query tile size (must be ``>= 1``).
        precision: Optional JAX matmul precision.

    Returns:
        Attention output ``[B, H, S, D]`` in ``query.dtype``.

    Raises:
        ValueError: If ``window < 1``, ``block_q < 1``, ``kv.shape[1] < q_len``,
            ``selected_scores`` is passed without ``entry_topk``, or
            ``entry_bias`` has unsupported rank.
    """
    batch, heads, seq_len, dim = query.shape
    if window < 1:
        raise ValueError(f"packed_compressed_window_attention requires window >= 1, got {window}.")
    if block_q < 1:
        raise ValueError(f"packed_compressed_window_attention requires block_q >= 1, got {block_q}.")
    if kv.shape[1] < seq_len:
        raise ValueError(f"kv length ({kv.shape[1]}) must be >= query seq_len ({seq_len}).")
    if selected_scores is not None and entry_topk is None:
        raise ValueError("selected_scores requires entry_topk.")
    if seq_len == 0:
        return jnp.zeros((batch, heads, 0, dim), dtype=query.dtype)

    scaling = float(dim**-0.5) if softmax_scale is None else float(softmax_scale)
    num_entries = kv.shape[1] - seq_len
    tile = min(max(1, int(block_q)), seq_len)
    tiles = (seq_len + tile - 1) // tile
    pad = tiles * tile - seq_len

    seg_ids = jnp.zeros((batch, seq_len), dtype=jnp.int32) if q_segment_ids is None else q_segment_ids.astype(jnp.int32)
    q_pad = jnp.pad(query, ((0, 0), (0, 0), (0, pad), (0, 0))) if pad else query
    seg_pad = jnp.pad(seg_ids, ((0, 0), (0, pad)), constant_values=-1) if pad else seg_ids
    topk_pad = (
        (
            jnp.pad(entry_topk.astype(jnp.int32), ((0, 0), (0, pad), (0, 0)), constant_values=-1)
            if pad
            else entry_topk.astype(jnp.int32)
        )
        if entry_topk is not None
        else None
    )
    ste_scores = None
    if selected_scores is not None:
        s_f32 = selected_scores.astype(jnp.float32)
        s_ste = s_f32 - jax.lax.stop_gradient(s_f32)
        ste_scores = jnp.pad(s_ste, ((0, 0), (0, pad), (0, 0)), constant_values=0.0) if pad else s_ste

    ent_bias_pad = None
    if entry_topk is None and num_entries > 0:
        if entry_bias is not None:
            if entry_bias.ndim == 4:
                raw_eb = entry_bias[:, 0].astype(jnp.float32)
            elif entry_bias.ndim == 3:
                raw_eb = entry_bias.astype(jnp.float32)
            else:
                raise ValueError(f"entry_bias must be 3D [B, S, T] or 4D [B, 1, S, T], got shape {entry_bias.shape}.")
        else:
            raw_eb = jnp.zeros((batch, seq_len, num_entries), jnp.float32)
        ent_bias_pad = jnp.pad(raw_eb, ((0, 0), (0, pad), (0, 0)), constant_values=_MASK_MIN) if pad else raw_eb

    tok_kv = kv[:, :seq_len]
    ent_kv = kv[:, seq_len:]
    span = min(tile + int(window) - 1, seq_len)
    valid_b = token_valid.astype(jnp.bool_)
    sink_col = softmax_aux.astype(jnp.float32).reshape(1, heads, 1, 1)

    @jax.checkpoint
    def _tile_fwd(tile_idx: Array) -> Array:
        start = tile_idx * tile
        q_t = jax.lax.dynamic_slice_in_dim(q_pad, start, tile, axis=2)
        q_seg_t = jax.lax.dynamic_slice_in_dim(seg_pad, start, tile, axis=1)

        lo = jnp.clip(start - int(window) + 1, 0, seq_len - span)
        k_tok = jax.lax.dynamic_slice_in_dim(tok_kv, lo, span, axis=1)
        key_ok = jax.lax.dynamic_slice_in_dim(valid_b, lo, span, axis=1)
        k_seg_t = jax.lax.dynamic_slice_in_dim(seg_ids, lo, span, axis=1)
        q_pos = start + jnp.arange(tile, dtype=jnp.int32)[:, None]
        k_pos = lo + jnp.arange(span, dtype=jnp.int32)[None, :]
        tok_ok = (
            ((k_pos <= q_pos) & (k_pos > q_pos - int(window)))[None]
            & key_ok[:, None, :]
            & (k_seg_t[:, None, :] == q_seg_t[:, :, None])
            & (q_seg_t[:, :, None] >= 0)
            & (k_seg_t[:, None, :] >= 0)
        )
        tok_logits = jnp.einsum("bhqd,bsd->bhqs", q_t, k_tok, precision=precision).astype(jnp.float32) * scaling
        tok_safe = jnp.where(tok_ok[:, None, :, :], tok_logits, -1e9)
        sink_t = jnp.broadcast_to(sink_col, (batch, heads, tile, 1))

        if topk_pad is not None and num_entries > 0 and topk_pad.shape[-1] > 0:
            topk_t = jax.lax.dynamic_slice_in_dim(topk_pad, start, tile, axis=1)
            k = topk_t.shape[-1]
            pick_ok = (topk_t >= 0) & (topk_t < num_entries) & (q_seg_t[:, :, None] >= 0)
            safe_idx = jnp.where(pick_ok, jnp.clip(topk_t, 0, num_entries - 1), 0)
            k_ent = jnp.take_along_axis(ent_kv, safe_idx.reshape(batch, tile * k)[:, :, None], axis=1).reshape(
                batch, tile, k, dim
            )
            ent_logits = jnp.einsum("bhqd,bqkd->bhqk", q_t, k_ent, precision=precision).astype(jnp.float32) * scaling
            if ste_scores is not None:
                ste_t = jax.lax.dynamic_slice_in_dim(ste_scores, start, tile, axis=1)
                ent_logits = ent_logits + ste_t[:, None, :, :]
            ent_safe = jnp.where(pick_ok[:, None, :, :], ent_logits, -1e9)
            max_l = jnp.maximum(
                jnp.maximum(jnp.max(tok_safe, axis=-1, keepdims=True), jnp.max(ent_safe, axis=-1, keepdims=True)),
                sink_t,
            )
            p_tok = jnp.where(
                tok_ok[:, None, :, :], jnp.exp(jnp.where(tok_ok[:, None, :, :], tok_safe - max_l, -1e9)), 0.0
            )
            p_ent = jnp.where(
                pick_ok[:, None, :, :], jnp.exp(jnp.where(pick_ok[:, None, :, :], ent_safe - max_l, -1e9)), 0.0
            )
            denom = (
                jnp.sum(p_tok, axis=-1, keepdims=True) + jnp.sum(p_ent, axis=-1, keepdims=True) + jnp.exp(sink_t - max_l)
            )
            out_tok = jnp.einsum("bhqs,bsd->bhqd", p_tok / denom, k_tok.astype(jnp.float32), precision=precision)
            out_ent = jnp.einsum("bhqk,bqkd->bhqd", p_ent / denom, k_ent.astype(jnp.float32), precision=precision)
            return (out_tok + out_ent).astype(query.dtype)

        if ent_bias_pad is not None and num_entries > 0:
            eb_t = jax.lax.dynamic_slice_in_dim(ent_bias_pad, start, tile, axis=1)
            ent_ok = (eb_t > _MASK_MIN * 0.5) & (q_seg_t[:, :, None] >= 0)
            ent_logits = jnp.einsum("bhqd,btd->bhqt", q_t, ent_kv, precision=precision).astype(jnp.float32) * scaling
            ent_logits = ent_logits + eb_t[:, None, :, :]
            ent_safe = jnp.where(ent_ok[:, None, :, :], ent_logits, -1e9)
            max_l = jnp.maximum(
                jnp.maximum(jnp.max(tok_safe, axis=-1, keepdims=True), jnp.max(ent_safe, axis=-1, keepdims=True)),
                sink_t,
            )
            p_tok = jnp.where(
                tok_ok[:, None, :, :], jnp.exp(jnp.where(tok_ok[:, None, :, :], tok_safe - max_l, -1e9)), 0.0
            )
            p_ent = jnp.where(
                ent_ok[:, None, :, :], jnp.exp(jnp.where(ent_ok[:, None, :, :], ent_safe - max_l, -1e9)), 0.0
            )
            denom = (
                jnp.sum(p_tok, axis=-1, keepdims=True) + jnp.sum(p_ent, axis=-1, keepdims=True) + jnp.exp(sink_t - max_l)
            )
            out_tok = jnp.einsum("bhqs,bsd->bhqd", p_tok / denom, k_tok.astype(jnp.float32), precision=precision)
            out_ent = jnp.einsum("bhqt,btd->bhqd", p_ent / denom, ent_kv.astype(jnp.float32), precision=precision)
            return (out_tok + out_ent).astype(query.dtype)

        max_l = jnp.maximum(jnp.max(tok_safe, axis=-1, keepdims=True), sink_t)
        p_tok = jnp.where(tok_ok[:, None, :, :], jnp.exp(jnp.where(tok_ok[:, None, :, :], tok_safe - max_l, -1e9)), 0.0)
        denom = jnp.sum(p_tok, axis=-1, keepdims=True) + jnp.exp(sink_t - max_l)
        return jnp.einsum("bhqs,bsd->bhqd", p_tok / denom, k_tok.astype(jnp.float32), precision=precision).astype(
            query.dtype
        )

    if tiles == 1:
        out = _tile_fwd(jnp.int32(0))
    else:
        _, chunks = jax.lax.scan(lambda _, idx: (None, _tile_fwd(idx)), None, jnp.arange(tiles, dtype=jnp.int32))
        out = chunks.transpose(1, 2, 0, 3, 4).reshape(batch, heads, tiles * tile, dim)
    return out[:, :, :seq_len, :]
