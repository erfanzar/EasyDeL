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

"""XLA reference for the MoE row gathers and token-stationary scatter."""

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
    """``out[i] = scale[i] * x[indices[i]]`` and ``dot[i] = <x[indices[i]], dot_with[i]>`` (fp32)."""
    idx_i32 = indices.astype(jnp.int32)
    live = idx_i32 >= 0 if skip_negative else None
    if valid_rows is not None:
        max_src = jnp.maximum(jnp.minimum(jnp.asarray(valid_rows, dtype=jnp.int32), x.shape[0]) - 1, 0)
        clamped = jnp.minimum(jnp.maximum(idx_i32, 0), max_src)
    else:
        clamped = idx_i32
    rows = jnp.take(x, clamped, axis=0, mode="clip")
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
        scale_f32 = (
            jnp.where(live, scale.astype(F32), jnp.zeros((), dtype=F32)) if live is not None else scale.astype(F32)
        )
        factor = scale_f32.reshape((*scale.shape, *((1,) * (rows.ndim - 1))))
        rows = (rows.astype(F32) * factor).astype(target_dtype)
    elif target_dtype != rows.dtype:
        rows = rows.astype(target_dtype)
    if live_b is not None and (scale is not None or target_dtype != x.dtype):
        rows = jnp.where(live_b, rows, jnp.zeros((), dtype=target_dtype))
    return rows, dot


def pack_rows_paired(y: Array, pair_width: int) -> Array:
    """bfloat16 ``[M, H]`` -> int32 ``[M * H / 256, 128]``, columns paired within each ``pair_width`` block."""
    m, h = y.shape
    if y.dtype != jnp.bfloat16 or h % pair_width or pair_width % 256:
        raise ValueError(f"pack_rows_paired needs bfloat16 rows and a 256-aligned pair width dividing {h}")
    bits = jax.lax.bitcast_convert_type(y, jnp.uint16).astype(jnp.uint32).reshape(m, h // pair_width, 2, pair_width // 2)
    words = bits[:, :, 0] | (bits[:, :, 1] << 16)
    return jax.lax.bitcast_convert_type(words, jnp.int32).reshape(m * h // 256, 128)


def unpack_rows_paired(packed: Array, hidden: int, pair_width: int) -> Array:
    """Inverse of :func:`pack_rows_paired`: int32 ``[M * H / 256, 128]`` -> bfloat16 ``[M, H]``."""
    m = packed.shape[0] * 256 // hidden
    words = jax.lax.bitcast_convert_type(packed, jnp.uint32).reshape(m, hidden // pair_width, pair_width // 2)
    lo = jax.lax.bitcast_convert_type((words & 0xFFFF).astype(jnp.uint16), jnp.bfloat16)
    hi = jax.lax.bitcast_convert_type((words >> 16).astype(jnp.uint16), jnp.bfloat16)
    return jnp.concatenate([lo, hi], axis=-1).reshape(m, hidden)


def moe_row_gather_quantized_xla(codes: Array, scale: Array, indices: Array) -> tuple[Array, Array]:
    """``(codes[indices], scale[indices])``: int8 code rows and their fp32 row scales."""
    return jnp.take(codes, indices, axis=0, mode="clip"), jnp.take(scale, indices, axis=0, mode="clip")


def moe_row_gather_sum_xla(
    y: Array,
    indices: Array,
    weights: Array,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
) -> Array:
    """``out[t] = sum_j weights[t, j] * y[indices[t, j]]``, accumulated in fp32."""
    tokens, k = indices.shape
    rows = jnp.take(y, indices.reshape(-1), axis=0, mode="clip").astype(F32).reshape((tokens, k, *y.shape[1:]))
    if skip_negative:
        rows = jnp.where((indices >= 0).reshape((tokens, k, *((1,) * (y.ndim - 1)))), rows, 0.0)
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
    """:func:`moe_row_gather_sum_xla` of bfloat16 rows held in ``packed``."""
    return moe_row_gather_sum_xla(
        unpack_rows_paired(packed, hidden, pair_width), indices, weights, out_dtype, skip_negative
    )


def moe_row_scatter_xla(
    x, dst_indices, num_out_rows, scale=None, dot_with=None, out_dtype=None, skip_negative=False, valid_out_mask=None
):
    """Token-stationary MoE scatter: ``out[dst_indices[t, j]] = scale[t, j] * x[t]`` and optional dot product."""
    tok, k, n_out, tr = (
        int(dst_indices.shape[0]),
        int(dst_indices.shape[1]),
        int(num_out_rows),
        tuple(map(int, x.shape[1:])),
    )
    tdt = x.dtype if out_dtype is None else jnp.dtype(out_dtype)
    if n_out == 0 or tok == 0:
        return jnp.zeros((n_out, *tr), dtype=tdt), (jnp.zeros((tok, k), dtype=F32) if dot_with is not None else None)
    dst_i32 = dst_indices.astype(jnp.int32)
    live, dot = (dst_i32 >= 0 if skip_negative else None), None
    if dot_with is not None:
        dw = (
            jnp.take(dot_with, jnp.clip(dst_i32, 0, n_out - 1).reshape(-1), axis=0, mode="clip")
            .astype(F32)
            .reshape((tok, k, -1))
        )
        dw = jnp.where(live[:, :, None], dw, 0.0) if live is not None else dw
        dot = jnp.sum(x.astype(F32).reshape((tok, 1, -1)) * dw, axis=-1)
        dot = jnp.where(live, dot, 0.0) if live is not None else dot
    if scale is not None:
        sc_f32 = jnp.where(live, scale.astype(F32), 0.0) if live is not None else scale.astype(F32)
        vals = (x.astype(F32)[:, None, ...] * sc_f32.reshape((tok, k, *((1,) * len(tr))))).astype(tdt)
    else:
        vals = jnp.broadcast_to((x if x.dtype == tdt else x.astype(tdt))[:, None, ...], (tok, k, *tr))
    sdst = (jnp.where(live, dst_i32, jnp.int32(n_out)) if live is not None else jnp.clip(dst_i32, 0, n_out - 1)).reshape(
        -1
    )
    out = jnp.zeros((n_out, *tr), dtype=tdt).at[sdst].set(vals.reshape((tok * k, *tr)), unique_indices=True, mode="drop")
    if valid_out_mask is not None:
        out = jnp.where(
            valid_out_mask.astype(jnp.bool_).reshape((n_out, *((1,) * len(tr)))), out, jnp.zeros((), dtype=tdt)
        )
    return out, dot
