# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU registry entries, TVM-FFI dispatch, and eligibility checks for MoE row gathers."""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from . import _kernel as _k

_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100 = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
_FDT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_ODT = _FDT | frozenset({jnp.dtype(jnp.int8)})
_PCACHE, _CCACHE, _LOCK = {}, {}, threading.Lock()


def _src_reason(arr) -> str | None:
    if (b := jax.default_backend()) not in ("gpu", "cuda"):
        return f"backend is {b}, not gpu"
    if not has_tilelang_ffi_support():
        return "TileLang TVM-FFI support is unavailable"
    try:
        nv = any("NVIDIA" in (getattr(d, "device_kind", "") or "").upper() for d in jax.local_devices())
    except Exception:
        nv = False
    if not nv:
        return "GPU device is not NVIDIA"
    if len(arr.shape) != 2 or int(arr.shape[0]) <= 0 or int(arr.shape[1]) <= 0:
        return f"invalid source shape {tuple(arr.shape)}"
    dt, h = jnp.dtype(arr.dtype), int(arr.shape[1])
    return None if (dt in _FDT and _k.can_vectorize_hidden(h, dt)) else f"unsupported dtype={dt.name} hidden={h}"


def row_gather_unsupported_reason(x, indices, scale=None, dot_with=None, out_dtype=None, *, skip_negative=False):
    """Why TileLang ``moe_row_gather`` cannot run for these arguments (``None``: it can)."""
    _ = skip_negative
    if (r := _src_reason(x)) is not None:
        return r
    if len(indices.shape) != 1:
        return f"indices must be 1-D, got {tuple(indices.shape)}"
    rows, h = int(indices.shape[0]), int(x.shape[1])
    if scale is not None and (tuple(map(int, scale.shape)) != (rows,) or jnp.dtype(scale.dtype) not in _FDT):
        return f"invalid scale {tuple(scale.shape)}/{scale.dtype}"
    if dot_with is not None and (tuple(map(int, dot_with.shape)) != (rows, h) or jnp.dtype(dot_with.dtype) not in _FDT):
        return f"invalid dot_with {tuple(dot_with.shape)}/{dot_with.dtype}"
    return None if (out_dtype is None or jnp.dtype(out_dtype) in _ODT) else f"out_dtype {out_dtype} unsupported"


def row_gather_sum_unsupported_reason(y, indices, weights, out_dtype=None, *, skip_negative=False):
    """Why TileLang ``moe_row_gather_sum`` cannot run for these arguments (``None``: it can)."""
    _ = skip_negative
    if (r := _src_reason(y)) is not None:
        return r
    ish, wsh = tuple(map(int, indices.shape)), tuple(map(int, weights.shape))
    if len(ish) != 2 or wsh != ish or ish[1] <= 0:
        return f"indices {ish} and weights {wsh} must both be [tokens, k>0]"
    if jnp.dtype(weights.dtype) not in _FDT or (out_dtype is not None and jnp.dtype(out_dtype) not in _FDT):
        return f"unsupported weights/out dtype ({weights.dtype}, {out_dtype})"
    return None


def _select_bv(hv: int, small_limit: int = 0, rows: int = 0) -> int:
    if small_limit and rows <= small_limit:
        return 64 if (hv >= 64 and rows * ((hv + 63) // 64) >= 592) else 32
    return 32 if hv <= 32 else (64 if hv <= 64 else (128 if (hv <= 128 or 256 < hv <= 384) else 256))


def _get_ffi(pk: tuple, rows: int, make_prim, out_sd):
    ck = (pk, int(rows))
    with _LOCK:
        if (ffi := _CCACHE.get(ck)) is not None:
            return ffi
        if (prim := _PCACHE.get(pk)) is None:
            _PCACHE[pk] = prim = make_prim()
        _CCACHE[ck] = ffi = build_tilelang_call(
            prim, output_shape_dtype=out_sd, pass_configs=_SM100, compile_flags=_FLAGS
        )
        return ffi


@kernel_registry.register("moe_row_gather", Platform.TILELANG, Backend.GPU, priority=20)
def moe_row_gather_tilelang(x, indices, scale=None, dot_with=None, out_dtype=None, valid_rows=None, skip_negative=False):
    """Execute ``moe_row_gather`` on NVIDIA GPU via TileLang (falling back to XLA for unaligned hidden)."""
    if x.ndim < 2 or indices.ndim != 1:
        raise EjkernelRuntimeError(f"moe_row_gather invalid shapes x={tuple(x.shape)} idx={tuple(indices.shape)}.")
    src_rows, tr, rows = int(x.shape[0]), tuple(map(int, x.shape[1:])), int(indices.shape[0])
    hidden, x_dt = math.prod(tr), jnp.dtype(x.dtype)
    out_dt = x_dt if out_dtype is None else jnp.dtype(out_dtype)
    if not (has_tilelang_ffi_support() and x_dt in _FDT and out_dt in _ODT and _k.can_vectorize_hidden(hidden, x_dt)):
        from ..._xla.moe_row_gather import moe_row_gather_xla

        return moe_row_gather_xla(x, indices, scale, dot_with, out_dtype, valid_rows, skip_negative)
    if rows == 0:
        z_dot = jnp.empty((0,), dtype=jnp.float32) if dot_with is not None else None
        return jnp.empty((0, *tr), dtype=out_dt), z_dot
    idx_i32 = indices if indices.dtype == jnp.int32 else indices.astype(jnp.int32)
    hs, hvr, sn = scale is not None, valid_rows is not None, bool(skip_negative)
    sc_f32 = scale.astype(jnp.float32) if hs else jnp.empty((1,), jnp.float32)
    vr_i32 = jnp.asarray(valid_rows, dtype=jnp.int32).reshape((1,)) if hvr else jnp.empty((1,), jnp.int32)
    vec = _k.vec_width_for_dtype(x_dt)
    hv, sd, x_in = hidden // vec, jax.ShapeDtypeStruct, x.reshape((src_rows, hidden // vec, vec))
    if dot_with is not None:
        bv = _select_bv(hv)
        rpc = min(4, max(1, bv // 32)) if (hv <= 1024 and rows > 32768) else 1
        cfg = (hidden, x_dt, dot_with.dtype, out_dt, hs, hvr, sn, bv, rpc)
        pk = ("gd", hidden, str(x_dt), str(jnp.dtype(dot_with.dtype)), str(out_dt), hs, hvr, sn, bv, rpc)
        out_sd = (sd((rows, hv, vec), out_dt), sd((rows,), jnp.float32))
        fn = _get_ffi(pk, rows, lambda: _k.make_moe_row_gather_dot_vec_prim_func(*cfg), out_sd)
        out_raw, dot_out = fn(x_in, idx_i32, sc_f32, dot_with.reshape((rows, hv, vec)), vr_i32)
        return out_raw.reshape((rows, *tr)), dot_out
    bv = _select_bv(hv, 1024, rows)
    rpc = 1 if rows <= 1024 else (8 if (not hs and out_dt == x_dt and rows > 65536) else (2 if rows <= 16384 else 4))
    cfg = (hidden, x_dt, out_dt, hs, hvr, sn, bv, rpc)
    pk = ("g", hidden, str(x_dt), str(out_dt), hs, hvr, sn, bv, rpc)
    ffi = _get_ffi(pk, rows, lambda: _k.make_moe_row_gather_vec_prim_func(*cfg), sd((rows, hv, vec), out_dt))
    return ffi(x_in, idx_i32, sc_f32, vr_i32).reshape((rows, *tr)), None


@kernel_registry.register("moe_row_gather_sum", Platform.TILELANG, Backend.GPU, priority=20)
def moe_row_gather_sum_tilelang(y, indices, weights, out_dtype=None, skip_negative=False):
    """Execute fused ``moe_row_gather_sum`` on NVIDIA GPU via TileLang (falling back to XLA)."""
    if y.ndim < 2 or indices.ndim != 2 or tuple(map(int, weights.shape)) != tuple(map(int, indices.shape)):
        raise EjkernelRuntimeError(f"moe_row_gather_sum invalid shapes y={tuple(y.shape)} idx={tuple(indices.shape)}.")
    src_rows, tr = int(y.shape[0]), tuple(map(int, y.shape[1:]))
    hidden, tokens, k = math.prod(tr), int(indices.shape[0]), int(indices.shape[1])
    y_dt, w_dt = jnp.dtype(y.dtype), jnp.dtype(weights.dtype)
    out_dt = y_dt if out_dtype is None else jnp.dtype(out_dtype)
    ok = has_tilelang_ffi_support() and y_dt in _FDT and w_dt in _FDT and out_dt in _FDT
    if not (ok and k > 0 and _k.can_vectorize_hidden(hidden, y_dt)):
        from ..._xla.moe_row_gather import moe_row_gather_sum_xla

        return moe_row_gather_sum_xla(y, indices, weights, out_dtype, skip_negative)
    if tokens == 0:
        return jnp.empty((0, *tr), dtype=out_dt)
    idx_i32 = indices if indices.dtype == jnp.int32 else indices.astype(jnp.int32)
    vec = _k.vec_width_for_dtype(y_dt)
    hv = hidden // vec
    if tokens <= 512:
        bv, rpc = (64 if (tokens > 64 and hv >= 64) else 32), 1
    else:
        bv = _select_bv(hv)
        rpc = 2 if (hv <= 64 or (k < 4 and tokens <= 8192)) else (8 if (k == 1 and tokens > 65536) else 4)
    cfg = (k, hidden, y_dt, w_dt, out_dt, bool(skip_negative), bv, rpc)
    pk = ("gs", k, hidden, str(y_dt), str(w_dt), str(out_dt), bool(skip_negative), bv, rpc)
    out_sd = jax.ShapeDtypeStruct((tokens, hv, vec), out_dt)
    ffi = _get_ffi(pk, tokens, lambda: _k.make_moe_row_gather_sum_vec_prim_func(*cfg), out_sd)
    return ffi(y.reshape((src_rows, hv, vec)), idx_i32, weights).reshape((tokens, *tr))


moe_row_gather, moe_row_gather_sum = moe_row_gather_tilelang, moe_row_gather_sum_tilelang
__all__ = (
    "moe_row_gather",
    "moe_row_gather_sum",
    "moe_row_gather_sum_tilelang",
    "moe_row_gather_tilelang",
    "row_gather_sum_unsupported_reason",
    "row_gather_unsupported_reason",
)
