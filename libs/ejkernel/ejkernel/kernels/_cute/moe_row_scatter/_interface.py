# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS CuTe DSL registry entry and dispatch for Blackwell SM100/SM103 ``moe_row_scatter``."""

from __future__ import annotations

import math

import jax.numpy as jnp

from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from .._sm100_utils import has_blackwell_cute_support
from . import _sm100_scatter as _sc

_FDT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_sh = lambda a: tuple(map(int, a.shape))  # noqa: E731


def moe_row_scatter_cute_unsupported_reason(
    x, dst_indices, num_out_rows: int, scale=None, dot_with=None, out_dtype=None, **kw
) -> str | None:
    """Return why Blackwell CuTe ``moe_row_scatter`` cannot run for these arguments, or ``None``."""
    valid_out_mask = kw.get("valid_out_mask")
    if not has_blackwell_cute_support():
        return "Blackwell SM100/SM103 CUTLASS CuTe DSL support is unavailable"
    if len(x.shape) != 2:
        return f"rank-{len(x.shape)} source (needs [tokens, hidden])"
    tok, h, n_out, x_dt = int(x.shape[0]), int(x.shape[1]), int(num_out_rows), jnp.dtype(x.dtype)
    if h <= 0 or n_out < 0 or x_dt not in _FDT:
        return f"invalid x shape={_sh(x)} dtype={x_dt.name} num_out_rows={n_out}"
    if len(dst_indices.shape) != 2 or int(dst_indices.shape[0]) != tok or int(dst_indices.shape[1]) <= 0:
        return f"dst_indices shape {_sh(dst_indices)} incompatible with tokens={tok}"
    k = int(dst_indices.shape[1])
    if scale is not None and (_sh(scale) != (tok, k) or jnp.dtype(scale.dtype) not in _FDT):
        return f"invalid scale {_sh(scale)}/{scale.dtype}"
    if dot_with is not None:
        if _sh(dot_with) != (n_out, h) or jnp.dtype(dot_with.dtype) not in _FDT:
            return f"invalid dot_with {_sh(dot_with)}/{dot_with.dtype}"
        if _sc.resolve_cute_scatter_dot_tiling(h, x_dt)[0] == 0:
            return f"hidden={h} dtype={x_dt.name} outside CuTe scatter_dot tiling"
    elif _sc.resolve_cute_scatter_tiling(h, x_dt)[0] == 0:
        return f"hidden={h} dtype={x_dt.name} outside CuTe scatter tiling"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _FDT:
        return f"out_dtype {jnp.dtype(out_dtype).name} unsupported"
    if valid_out_mask is not None and _sh(valid_out_mask) != (n_out,):
        return f"valid_out_mask shape {_sh(valid_out_mask)} != ({n_out},)"
    return None


@kernel_registry.register("moe_row_scatter", Platform.CUTE, Backend.GPU, priority=20)
def moe_row_scatter_cute(
    x,
    dst_indices,
    num_out_rows: int,
    scale=None,
    dot_with=None,
    out_dtype=None,
    skip_negative=False,
    valid_out_mask=None,
):
    """Execute token-stationary ``moe_row_scatter`` on Blackwell SM100 via CUTLASS CuTe DSL."""
    if x.ndim < 2:
        raise EjkernelRuntimeError(f"cute moe_row_scatter expects rank >= 2 source, got {_sh(x)}.")
    tr = tuple(map(int, x.shape[1:]))
    tok, h, n_out = int(x.shape[0]), math.prod(tr), int(num_out_rows)
    x2, dw2 = x.reshape((tok, h)), None if dot_with is None else dot_with.reshape((n_out, h))
    if dot_with is not None and _sh(dot_with) != (n_out, *tr):
        raise EjkernelRuntimeError(f"dot_with shape {_sh(dot_with)} != {(n_out, *tr)}.")
    rkw = dict(skip_negative=skip_negative, valid_out_mask=valid_out_mask)
    if (
        reason := moe_row_scatter_cute_unsupported_reason(x2, dst_indices, n_out, scale, dw2, out_dtype, **rkw)
    ) is not None:
        raise EjkernelRuntimeError(f"cute moe_row_scatter unsupported: {reason}")
    k, x_dt, sn = int(dst_indices.shape[1]), jnp.dtype(x.dtype), bool(skip_negative)
    out_dt = x_dt if out_dtype is None else jnp.dtype(out_dtype)
    if n_out == 0 or tok == 0:
        z_dot = jnp.zeros((tok, k), dtype=jnp.float32) if dot_with is not None else None
        return jnp.zeros((n_out, *tr), dtype=out_dt), z_dot
    dst = dst_indices if dst_indices.dtype == jnp.int32 else dst_indices.astype(jnp.int32)
    hs, sc_in = scale is not None, (scale if scale is not None else jnp.empty((1, k), dtype=jnp.float32))
    if valid_out_mask is not None:
        hm, mask_u8 = True, valid_out_mask.astype(jnp.bool_).astype(jnp.uint8)
    elif sn or tok * k != n_out:
        hm, flat = True, dst.reshape(-1)
        safe = jnp.where(flat >= 0, flat, jnp.int32(n_out)) if sn else jnp.clip(flat, 0, n_out - 1)
        mask_u8 = jnp.zeros((n_out,), dtype=jnp.uint8).at[safe].set(jnp.uint8(1), mode="drop")
    else:
        hm, mask_u8 = False, jnp.empty((1,), dtype=jnp.uint8)
    if dw2 is not None:
        fn = _sc.get_cute_moe_row_scatter_dot_ffi(tok, k, n_out, h, x_dt, sc_in.dtype, dw2.dtype, out_dt, hs, sn, hm)
        out_raw, dot_out = fn(x2, dst, sc_in, dw2, mask_u8)
        return out_raw.reshape((n_out, *tr)), dot_out
    fn = _sc.get_cute_moe_row_scatter_ffi(tok, k, n_out, h, x_dt, sc_in.dtype, out_dt, hs, sn, hm)
    return fn(x2, dst, sc_in, mask_u8).reshape((n_out, *tr)), None


moe_row_scatter = moe_row_scatter_cute
__all__ = ("moe_row_scatter", "moe_row_scatter_cute", "moe_row_scatter_cute_unsupported_reason")
