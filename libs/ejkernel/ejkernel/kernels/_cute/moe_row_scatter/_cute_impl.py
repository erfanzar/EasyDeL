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

"""JAX dispatch glue for Blackwell SM100 CUTLASS CuTe DSL ``moe_row_scatter``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ejkernel.errors import EjkernelRuntimeError

from ._sm100_common import has_blackwell_cute_moe_row_scatter_support
from ._sm100_scatter import (
    get_cute_moe_row_scatter_dot_ffi,
    get_cute_moe_row_scatter_ffi,
    resolve_cute_scatter_dot_tiling,
    resolve_cute_scatter_tiling,
)

_SUPPORTED_FLOAT_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


def moe_row_scatter_cute_unsupported_reason(
    x,
    dst_indices,
    num_out_rows: int,
    scale=None,
    dot_with=None,
    out_dtype=None,
    *,
    skip_negative: bool = False,
    valid_out_mask=None,
) -> str | None:
    """Return why Blackwell CuTe ``moe_row_scatter`` cannot run for these arguments, or ``None``."""
    _ = skip_negative
    if not has_blackwell_cute_moe_row_scatter_support():
        return "Blackwell SM100/SM103 CUTLASS CuTe DSL support is unavailable"
    if len(x.shape) != 2:
        return f"rank-{len(x.shape)} source (needs [tokens, hidden])"
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if hidden <= 0:
        return f"hidden must be positive, got {hidden}"
    if int(num_out_rows) < 0:
        return f"num_out_rows must be non-negative, got {num_out_rows}"
    x_dt = jnp.dtype(x.dtype)
    if x_dt not in _SUPPORTED_FLOAT_DTYPES:
        return f"dtype {x_dt.name} (needs float16/bfloat16/float32)"
    if len(dst_indices.shape) != 2 or int(dst_indices.shape[0]) != tokens:
        return f"dst_indices shape {tuple(dst_indices.shape)} incompatible with tokens={tokens}"
    k = int(dst_indices.shape[1])
    if k <= 0:
        return f"k must be positive, got {k}"
    if scale is not None:
        if tuple(int(d) for d in scale.shape) != (tokens, k):
            return f"scale shape {tuple(scale.shape)} != ({tokens}, {k})"
        if jnp.dtype(scale.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            return f"scale dtype {jnp.dtype(scale.dtype).name} (needs float16/bfloat16/float32)"
    if dot_with is not None:
        expected = (int(num_out_rows), hidden)
        if tuple(int(d) for d in dot_with.shape) != expected:
            return f"dot_with shape {tuple(dot_with.shape)} != {expected}"
        if jnp.dtype(dot_with.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            return f"dot_with dtype {jnp.dtype(dot_with.dtype).name} (needs float16/bfloat16/float32)"
        vec, _ = resolve_cute_scatter_dot_tiling(hidden, x_dt)
        if vec == 0:
            return f"hidden={hidden} with dtype={x_dt.name} outside CuTe scatter_dot tiling"
    else:
        vec, _, _ = resolve_cute_scatter_tiling(hidden, x_dt)
        if vec == 0:
            return f"hidden={hidden} with dtype={x_dt.name} outside CuTe scatter tiling"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _SUPPORTED_FLOAT_DTYPES:
        return f"out_dtype {jnp.dtype(out_dtype).name} (needs float16/bfloat16/float32)"
    if valid_out_mask is not None and tuple(int(d) for d in valid_out_mask.shape) != (int(num_out_rows),):
        return f"valid_out_mask shape {tuple(valid_out_mask.shape)} != ({int(num_out_rows)},)"
    return None


def moe_row_scatter_cute(
    x: Array,
    dst_indices: Array,
    num_out_rows: int,
    scale: Array | None = None,
    dot_with: Array | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    valid_out_mask: Array | None = None,
) -> tuple[Array, Array | None]:
    """Execute token-stationary ``moe_row_scatter`` on Blackwell SM100 via CUTLASS CuTe DSL."""
    if not has_blackwell_cute_moe_row_scatter_support():
        raise EjkernelRuntimeError("Blackwell SM100/SM103 CUTLASS CuTe DSL support is unavailable for moe_row_scatter.")

    if x.ndim < 2:
        raise EjkernelRuntimeError(f"cute moe_row_scatter expects rank >= 2 source, got shape {tuple(x.shape)}.")
    if dst_indices.ndim != 2 or int(dst_indices.shape[0]) != int(x.shape[0]):
        raise EjkernelRuntimeError(
            f"cute moe_row_scatter expects dst_indices [tokens, k], "
            f"got {tuple(dst_indices.shape)} vs x {tuple(x.shape)}."
        )

    tokens, k = int(dst_indices.shape[0]), int(dst_indices.shape[1])
    n_out = int(num_out_rows)
    trailing_shape = tuple(int(d) for d in x.shape[1:])
    hidden = math.prod(trailing_shape)
    x_dt = jnp.dtype(x.dtype)
    resolved_out_dtype = x_dt if out_dtype is None else jnp.dtype(out_dtype)

    if hidden <= 0 or k <= 0 or n_out < 0:
        raise EjkernelRuntimeError(f"cute moe_row_scatter invalid dims: hidden={hidden}, k={k}, num_out_rows={n_out}.")
    if x_dt not in _SUPPORTED_FLOAT_DTYPES or resolved_out_dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise EjkernelRuntimeError(
            f"cute moe_row_scatter supports float16/bfloat16/float32, got x={x_dt}, out={resolved_out_dtype}."
        )

    if scale is not None:
        if tuple(int(d) for d in scale.shape) != (tokens, k):
            raise EjkernelRuntimeError(f"scale shape {tuple(scale.shape)} != ({tokens}, {k}).")
        if jnp.dtype(scale.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            raise EjkernelRuntimeError(f"cute moe_row_scatter unsupported scale dtype {scale.dtype}.")

    if dot_with is not None:
        expected_dw = (n_out, *trailing_shape)
        if tuple(int(d) for d in dot_with.shape) != expected_dw:
            raise EjkernelRuntimeError(f"dot_with shape {tuple(dot_with.shape)} != {expected_dw}.")
        if jnp.dtype(dot_with.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            raise EjkernelRuntimeError(f"cute moe_row_scatter unsupported dot_with dtype {dot_with.dtype}.")

    if valid_out_mask is not None and tuple(int(d) for d in valid_out_mask.shape) != (n_out,):
        raise EjkernelRuntimeError(f"valid_out_mask shape {tuple(valid_out_mask.shape)} != ({n_out},).")

    if n_out == 0 or tokens == 0:
        out_empty = jnp.zeros((n_out, *trailing_shape), dtype=resolved_out_dtype)
        dot_empty = jnp.zeros((tokens, k), dtype=jnp.float32) if dot_with is not None else None
        return out_empty, dot_empty

    dst_i32 = dst_indices if dst_indices.dtype == jnp.int32 else dst_indices.astype(jnp.int32)
    has_scale = scale is not None
    if has_scale:
        assert scale is not None
        sc_in = scale
        sc_dt = jnp.dtype(scale.dtype)
    else:
        sc_in = jnp.empty((1, k), dtype=jnp.float32)
        sc_dt = jnp.dtype(jnp.float32)

    # Determine whether unwritten output rows must be zeroed via mask-checked zeroer CTAs.
    if valid_out_mask is not None:
        has_mask = True
        mask_u8 = valid_out_mask.astype(jnp.bool_).astype(jnp.uint8)
    elif bool(skip_negative) or (tokens * k != n_out):
        # Build a compact 1-byte/row live-output mask (~0.6 MB vs ~4 GB Out) so zeroer CTAs
        # zero ONLY truly unwritten rows with zero write races and exact XLA parity.
        has_mask = True
        flat_dst = dst_i32.reshape(-1)
        if bool(skip_negative):
            safe_dst = jnp.where(flat_dst >= 0, flat_dst, jnp.asarray(n_out, dtype=jnp.int32))
        else:
            safe_dst = jnp.clip(flat_dst, 0, n_out - 1)
        mask_u8 = jnp.zeros((n_out,), dtype=jnp.uint8).at[safe_dst].set(jnp.uint8(1), mode="drop")
    else:
        has_mask = False
        mask_u8 = jnp.empty((1,), dtype=jnp.uint8)

    x_2d = x.reshape((tokens, hidden))

    if dot_with is not None:
        vec, _ = resolve_cute_scatter_dot_tiling(hidden, x_dt)
        if vec == 0:
            raise EjkernelRuntimeError(f"hidden={hidden}, x_dtype={x_dt} unsupported by CuTe scatter_dot.")
        ffi = get_cute_moe_row_scatter_dot_ffi(
            tokens=tokens,
            k=k,
            num_out_rows=n_out,
            hidden=hidden,
            x_dtype=x_dt,
            sc_dtype=sc_dt,
            dot_dtype=dot_with.dtype,
            out_dtype=resolved_out_dtype,
            has_scale=has_scale,
            skip_negative=bool(skip_negative),
            has_valid_out_mask=has_mask,
        )
        out_raw, dot_out = ffi(x_2d, dst_i32, sc_in, dot_with.reshape((n_out, hidden)), mask_u8)
        return out_raw.reshape((n_out, *trailing_shape)), dot_out

    vec, _, _ = resolve_cute_scatter_tiling(hidden, x_dt)
    if vec == 0:
        raise EjkernelRuntimeError(f"hidden={hidden}, x_dtype={x_dt} unsupported by CuTe scatter.")
    ffi = get_cute_moe_row_scatter_ffi(
        tokens=tokens,
        k=k,
        num_out_rows=n_out,
        hidden=hidden,
        x_dtype=x_dt,
        sc_dtype=sc_dt,
        out_dtype=resolved_out_dtype,
        has_scale=has_scale,
        skip_negative=bool(skip_negative),
        has_valid_out_mask=has_mask,
    )
    out_raw = ffi(x_2d, dst_i32, sc_in, mask_u8)
    return out_raw.reshape((n_out, *trailing_shape)), None


__all__ = (
    "moe_row_scatter_cute",
    "moe_row_scatter_cute_unsupported_reason",
)
