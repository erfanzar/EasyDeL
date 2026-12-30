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

"""XLA reference for the MoE row gathers (dispatch gather and expert-output gather-sum)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array

F32 = jnp.float32


def moe_row_gather_xla(
    x: Array,
    indices: Array,
    scale: Array | None = None,
    dot_with: Array | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    valid_rows: Array | None = None,
    skip_negative: bool = False,
) -> tuple[Array, Array | None]:
    """``out[i] = scale[i] * x[indices[i]]`` and ``dot[i] = <x[indices[i]], dot_with[i]>`` (fp32).

    ``out_dtype`` (default ``x.dtype``) selects the single final cast dtype (e.g. ``float32`` without intermediate
    bf16 rounding, or ``int8`` for integer-valued rows).

    Indices are clamped to ``[0, src_rows)`` (or ``[0, max(min(valid_rows, src_rows) - 1, 0)]`` when ``valid_rows``
    is provided, preventing tail rows at or past ``valid_rows`` from being read). When ``skip_negative=True``,
    negative indices mark inactive rows that output exact zero (and exact ``0.0`` dot product) without leaking
    non-finite values from row 0 or ``dot_with``.

    Args:
        x: ``[src_rows, ...]`` source rows.
        indices: ``[rows]`` integer row ids.
        scale: Optional ``[rows]`` per-row factor, applied in fp32 before casting to ``out_dtype`` (default ``x.dtype``).
        dot_with: Optional ``[rows, ...]``; when given, the fp32 dot of each gathered (unscaled) row with it.
        out_dtype: Optional output dtype override.
        valid_rows: Optional scalar int32 prefix bound.
        skip_negative: Treat negative indices as inactive rows producing exact zero.

    Returns:
        ``(out [rows, ...], dot [rows] or None)``.
    """
    idx_i32 = indices.astype(jnp.int32)
    live = idx_i32 >= 0 if skip_negative else None
    if valid_rows is not None:
        max_src = jnp.maximum(jnp.minimum(jnp.asarray(valid_rows, dtype=jnp.int32), x.shape[0]) - 1, 0)
        clamped_indices = jnp.minimum(jnp.maximum(idx_i32, 0), max_src)
    else:
        clamped_indices = idx_i32
    rows = jnp.take(x, clamped_indices, axis=0, mode="clip")
    live_b = live.reshape((*live.shape, *((1,) * (rows.ndim - 1)))) if live is not None else None
    if live_b is not None:
        rows = jnp.where(live_b, rows, jnp.zeros((), dtype=rows.dtype))
    dot = None
    if dot_with is not None:
        dot = jnp.sum((rows.astype(F32) * dot_with.astype(F32)).reshape(rows.shape[0], -1), axis=-1)
        if live is not None:
            dot = jnp.where(live, dot, jnp.zeros((), dtype=F32))
    target_dtype = x.dtype if out_dtype is None else jnp.dtype(out_dtype)
    if scale is not None:
        scale_f32 = scale.astype(F32)
        if live is not None:
            scale_f32 = jnp.where(live, scale_f32, jnp.zeros((), dtype=F32))
        factor = scale_f32.reshape((*scale.shape, *((1,) * (rows.ndim - 1))))
        rows = (rows.astype(F32) * factor).astype(target_dtype)
        if live_b is not None:
            rows = jnp.where(live_b, rows, jnp.zeros((), dtype=target_dtype))
    elif target_dtype != rows.dtype:
        rows = rows.astype(target_dtype)
        if live_b is not None:
            rows = jnp.where(live_b, rows, jnp.zeros((), dtype=target_dtype))
    return rows, dot


def pack_rows_paired(y: Array, pair_width: int) -> Array:
    """bfloat16 ``[M, H]`` -> int32 ``[M * H / 256, 128]``, columns paired within each ``pair_width`` block.

    Row ``i`` occupies packed rows ``[i * H / 256, (i + 1) * H / 256)``; packed row ``i * H / 256 + n * W / 256 + a``
    (``W = pair_width``), lane ``l`` holds the bits of column ``n * W + a * 128 + l`` (low 16) and of column
    ``n * W + W / 2 + a * 128 + l`` (high 16). With ``W = H`` this is the Pallas ``pack_rows`` layout. Pure bit
    movement.
    """
    m, h = y.shape
    if y.dtype != jnp.bfloat16 or h % pair_width or pair_width % 256:
        raise ValueError(f"pack_rows_paired needs bfloat16 rows and a 256-aligned pair width dividing {h}")
    bits = jax.lax.bitcast_convert_type(y, jnp.uint16).astype(jnp.uint32).reshape(m, h // pair_width, 2, pair_width // 2)
    words = bits[:, :, 0] | (bits[:, :, 1] << 16)
    return jax.lax.bitcast_convert_type(words, jnp.int32).reshape(m * h // 256, 128)


def unpack_rows_paired(packed: Array, hidden: int, pair_width: int) -> Array:
    """Inverse of :func:`pack_rows_paired`: int32 ``[M * H / 256, 128]`` -> bfloat16 ``[M, H]`` (bit for bit)."""
    m = packed.shape[0] * 256 // hidden
    words = jax.lax.bitcast_convert_type(packed, jnp.uint32).reshape(m, hidden // pair_width, pair_width // 2)
    lo = jax.lax.bitcast_convert_type((words & 0xFFFF).astype(jnp.uint16), jnp.bfloat16)
    hi = jax.lax.bitcast_convert_type((words >> 16).astype(jnp.uint16), jnp.bfloat16)
    return jnp.concatenate([lo, hi], axis=-1).reshape(m, hidden)


def moe_row_gather_quantized_xla(codes: Array, scale: Array, indices: Array) -> tuple[Array, Array]:
    """``(codes[indices], scale[indices])``: int8 code rows and their fp32 row scales, gathered together.

    Indices are clamped to ``[0, src_rows)``.

    Args:
        codes: ``[src_rows, hidden]`` int8 codes.
        scale: ``[src_rows]`` fp32 row scales.
        indices: ``[rows]`` integer row ids.

    Returns:
        ``(codes [rows, hidden], scale [rows])``.
    """
    return jnp.take(codes, indices, axis=0, mode="clip"), jnp.take(scale, indices, axis=0, mode="clip")


def moe_row_gather_sum_xla(
    y: Array,
    indices: Array,
    weights: Array,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
) -> Array:
    """``out[t] = sum_j weights[t, j] * y[indices[t, j]]``, accumulated in fp32.

    Indices are clamped to ``[0, src_rows)``. With ``skip_negative`` a negative index marks an inactive slot: its row
    is selected away before the multiply, so it contributes exactly zero whatever its weight and whatever the clamped
    source row holds (a non-finite row that only inactive slots point at never reaches the sum).

    Args:
        y: ``[src_rows, ...]`` source rows.
        indices: ``[tokens, k]`` integer row ids.
        weights: ``[tokens, k]`` combine weights.
        out_dtype: Output dtype (default ``y.dtype``).
        skip_negative: Treat negative indices as inactive slots instead of clamping them to row 0.

    Returns:
        ``[tokens, ...]`` in ``out_dtype``.
    """
    tokens, k = indices.shape
    rows = jnp.take(y, indices.reshape(-1), axis=0, mode="clip").astype(F32)
    rows = rows.reshape((tokens, k, *y.shape[1:]))
    if skip_negative:
        live = (indices >= 0).reshape((tokens, k, *((1,) * (y.ndim - 1))))
        rows = jnp.where(live, rows, 0.0)
    factor = weights.astype(F32).reshape((tokens, k, *((1,) * (y.ndim - 1))))
    return jnp.sum(rows * factor, axis=1).astype(out_dtype or y.dtype)


def moe_row_gather_sum_packed_xla(
    packed: Array,
    indices: Array,
    weights: Array,
    hidden: int,
    pair_width: int,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
) -> Array:
    """:func:`moe_row_gather_sum_xla` of the bfloat16 rows held in ``packed`` (:func:`pack_rows_paired` layout)."""
    y = unpack_rows_paired(packed, hidden, pair_width)
    return moe_row_gather_sum_xla(y, indices, weights, out_dtype, skip_negative)


def moe_row_scatter_xla(
    x: Array,
    dst_indices: Array,
    num_out_rows: int,
    scale: Array | None = None,
    dot_with: Array | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    valid_out_mask: Array | None = None,
) -> tuple[Array, Array | None]:
    """Token-stationary MoE scatter: ``out[dst_indices[t, j]] = scale[t, j] * x[t]`` and optional dot product.

    Each non-negative destination index in ``dst_indices [tokens, k]`` must be unique within ``[0, num_out_rows)``.
    When ``dot_with [num_out_rows, ...]`` is given, returns ``dot [tokens, k]`` (fp32) where
    ``dot[t, j] = <x[t], dot_with[dst_indices[t, j]]>`` (unscaled ``x[t]``). Negative destination entries under
    ``skip_negative=True`` perform no write, produce exact ``0.0`` dot, and never leak non-finite rows from
    ``dot_with[0]``. Unwritten rows (or rows where ``valid_out_mask`` is ``False``) are exact zero.

    Args:
        x: ``[tokens, ...]`` token-stationary source rows.
        dst_indices: ``[tokens, k]`` unique destination row ids in ``[0, num_out_rows)`` (or negative if
            ``skip_negative=True``).
        num_out_rows: Static output row count.
        scale: Optional ``[tokens, k]`` per-slot scale applied in fp32 before casting to ``out_dtype``.
        dot_with: Optional ``[num_out_rows, ...]`` rows for fused fp32 dot product ``dot [tokens, k]``.
        out_dtype: Optional output dtype override (default ``x.dtype``).
        skip_negative: Treat negative destination indices as inactive slots.
        valid_out_mask: Optional ``[num_out_rows]`` boolean mask indicating which output rows receive a live write.

    Returns:
        ``(out [num_out_rows, ...], dot [tokens, k] fp32 or None)``.
    """
    tokens, k = int(dst_indices.shape[0]), int(dst_indices.shape[1])
    n_out = int(num_out_rows)
    trailing = tuple(int(d) for d in x.shape[1:])
    target_dtype = x.dtype if out_dtype is None else jnp.dtype(out_dtype)

    if n_out == 0 or tokens == 0:
        out_empty = jnp.zeros((n_out, *trailing), dtype=target_dtype)
        dot_empty = jnp.zeros((tokens, k), dtype=F32) if dot_with is not None else None
        return out_empty, dot_empty

    dst_i32 = dst_indices.astype(jnp.int32)
    live = dst_i32 >= 0 if skip_negative else None

    dot = None
    if dot_with is not None:
        safe_dst = jnp.clip(dst_i32, 0, n_out - 1)
        dw_gathered = jnp.take(dot_with, safe_dst.reshape(-1), axis=0, mode="clip").reshape((tokens, k, *trailing))
        x_f32 = x.astype(F32).reshape((tokens, 1, -1))
        dw_f32 = dw_gathered.astype(F32).reshape((tokens, k, -1))
        if live is not None:
            dw_f32 = jnp.where(live[:, :, None], dw_f32, jnp.zeros((), dtype=F32))
        dot = jnp.sum(x_f32 * dw_f32, axis=-1)
        if live is not None:
            dot = jnp.where(live, dot, jnp.zeros((), dtype=F32))

    if scale is not None:
        scale_f32 = scale.astype(F32)
        if live is not None:
            scale_f32 = jnp.where(live, scale_f32, jnp.zeros((), dtype=F32))
        factor = scale_f32.reshape((tokens, k, *((1,) * len(trailing))))
        vals = (x.astype(F32)[:, None, ...] * factor).astype(target_dtype)
    else:
        x_cast = x if x.dtype == target_dtype else x.astype(target_dtype)
        vals = jnp.broadcast_to(x_cast[:, None, ...], (tokens, k, *trailing))

    if live is not None:
        scatter_dst = jnp.where(live, dst_i32, jnp.asarray(n_out, dtype=jnp.int32)).reshape(-1)
    else:
        scatter_dst = jnp.clip(dst_i32, 0, n_out - 1).reshape(-1)

    out = (
        jnp.zeros((n_out, *trailing), dtype=target_dtype)
        .at[scatter_dst]
        .set(vals.reshape((tokens * k, *trailing)), unique_indices=True, mode="drop")
    )
    if valid_out_mask is not None:
        mask_b = valid_out_mask.astype(jnp.bool_).reshape((n_out, *((1,) * len(trailing))))
        out = jnp.where(mask_b, out, jnp.zeros((), dtype=target_dtype))
    return out, dot
