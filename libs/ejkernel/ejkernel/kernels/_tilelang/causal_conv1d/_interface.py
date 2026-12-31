# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU TVM-FFI dispatch, ``custom_vjp``, and registry entry for ``causal_conv1d``."""

from __future__ import annotations

import math
import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from . import _kernel as _k

_FLAGS, _FAST = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",), {"tl.enable_fast_math": True}
_ACTS, _DTYPES = (None, "silu", "swish"), (jnp.bfloat16, jnp.float16, jnp.float32)
_MAX_PARTIALS_BYTES, _SM_COUNT = 32 * 1024 * 1024, 148
_CACHE, _LOCK = {}, threading.Lock()


def _pcfg(dt):
    return _FAST if jnp.dtype(dt) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)) else None


def _th(dim: int, vec: int) -> int:
    nv = dim // vec
    return 128 if nv >= 128 else (64 if nv >= 64 else 32)


def _pick_vec(dim: int, width: int, x_dt, dy_dt=None) -> tuple[int, int] | None:
    xb = int(jnp.dtype(x_dt).itemsize)
    if dy_dt is None:
        v = (
            (8 if width <= 4 and dim % 8 == 0 else (4 if dim % 4 == 0 else 0))
            if xb == 2
            else (4 if width <= 4 and dim % 4 == 0 else (2 if dim % 2 == 0 else 0))
        )
    elif xb == 2 and int(jnp.dtype(dy_dt).itemsize) == 2:
        v = 4 if width <= 4 and dim % 4 == 0 else (2 if dim % 2 == 0 else 0)
    else:
        v = 2 if width <= 4 and dim % 2 == 0 else 0
    return (v, _th(dim, v)) if (v > 0 and dim >= v) else None


def _pick_split_s(batch: int, seq: int, dim: int, bc: int, min_steps: int, max_tot: int | None = None) -> int:
    denom = max(1, max(1, (dim + bc - 1) // bc) * max(1, int(batch)))
    max_s = max(1, int(seq) // max(1, int(min_steps)))
    if max_tot is not None:
        max_s = min(max_s, max(1, int(max_tot) // max(1, int(batch))))
    target = _SM_COUNT * (10 if max_tot is not None else 20)
    limit = min(max(1, (target + denom - 1) // denom), max_s)
    if limit <= 1:
        return 1
    wave = _SM_COUNT // math.gcd(_SM_COUNT, denom)
    return (limit // wave) * wave if limit >= wave else limit


def _cached(key: tuple, prim_fn, out_sd, pcfg=None):
    with _LOCK:
        if (val := _CACHE.get(key)) is None:
            p = prim_fn()
            _CACHE[key] = val = build_tilelang_call(
                p, output_shape_dtype=out_sd, pass_configs=pcfg, compile_flags=_FLAGS
            )
        return val


def _fwd_vec(x, weight, bias, seg, use_silu):
    b, s, d = map(int, x.shape)
    w, hb, hs = int(weight.shape[1]), bias is not None, seg is not None
    b_buf = bias if hb else jnp.empty((1,), dtype=x.dtype)
    seg_buf = seg.astype(jnp.int32) if hs else jnp.empty((1, 1), dtype=jnp.int32)
    vec, th = _pick_vec(d, w, x.dtype)
    sp, pcfg = _pick_split_s(b, s, d, th * vec, 96), _pcfg(x.dtype)
    cfg = (b, s, d, w, hb, hs, bool(use_silu), x.dtype, weight.dtype, b_buf.dtype, sp, vec, th)
    key = ("f", *cfg[:7], str(x.dtype), str(weight.dtype), str(b_buf.dtype), sp, vec, th)
    sd = jax.ShapeDtypeStruct((b, s, d), x.dtype)
    return _cached(key, lambda: _k.make_causal_conv1d_fwd_vec_stream_prim_func(*cfg), sd, pcfg)(
        x, weight, b_buf, seg_buf
    )


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def _core(x, weight, bias, seg, use_silu):
    return _fwd_vec(x, weight, bias, seg, use_silu)


def _core_fwd(x, weight, bias, seg, use_silu):
    return _fwd_vec(x, weight, bias, seg, use_silu), (x, weight, bias, seg)


def _core_bwd(use_silu, res, dy):
    x, weight, bias, seg = res
    b, s, d = map(int, x.shape)
    w, hb, hs = int(weight.shape[1]), bias is not None, seg is not None
    b_buf = bias if hb else jnp.empty((1,), dtype=x.dtype)
    seg_buf = seg.astype(jnp.int32) if hs else jnp.empty((1, 1), dtype=jnp.int32)
    w_out = w + 1 if hb else w
    max_sp = max(1, _MAX_PARTIALS_BYTES // max(1, 4 * w_out * d))
    vec, th = _pick_vec(d, w, x.dtype, dy.dtype) or (2, _th(d, 2))
    sp, pcfg, sd = _pick_split_s(b, s, d, th * vec, 128, max_sp), _pcfg(x.dtype), jax.ShapeDtypeStruct
    bcfg = (b, s, d, w, hb, hs, bool(use_silu), x.dtype, weight.dtype, b_buf.dtype, dy.dtype, sp, vec, th)
    bkey = ("b", *bcfg[:7], str(x.dtype), str(weight.dtype), str(b_buf.dtype), str(dy.dtype), sp, vec, th)
    b_out = (sd((b, s, d), x.dtype), sd((b * sp, w_out, d), jnp.float32))
    bfn = _cached(bkey, lambda: _k.make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func(*bcfg), b_out, pcfg)
    dx, partials = bfn(x, weight, b_buf, seg_buf, dy)
    tot_sp = b * sp
    bc, rt = (32, 8) if (tot_sp >= 64 and d <= 2048) else ((64, 4) if tot_sp >= 16 else (64, 1))
    rcfg = (d, w, tot_sp, hb, weight.dtype, b_buf.dtype, bc, rt)
    rkey = ("r", d, w, tot_sp, hb, str(weight.dtype), str(b_buf.dtype), bc, rt)
    r_out = (sd((d, w), weight.dtype), sd((d,) if hb else (1,), b_buf.dtype))
    dw, db_out = _cached(rkey, lambda: _k.make_causal_conv1d_bwd_dwb_reduce_prim_func(*rcfg), r_out)(partials)
    return dx, dw, (db_out if hb else None), None


_core.defvjp(_core_fwd, _core_bwd)


@kernel_registry.register("causal_conv1d", Platform.TILELANG, Backend.GPU, priority=20)
def causal_conv1d(x, weight, bias=None, conv_state=None, segment_ids=None, **kw):
    """Execute vectorized streaming ``causal_conv1d`` on TileLang (falling back cleanly to XLA)."""
    dil, act0, ret_st = kw.get("dilation", 1), kw.get("activation", None), kw.get("return_conv_state", False)
    act = act0.lower() if isinstance(act0, str) else act0
    ok = has_tilelang_ffi_support() and x.ndim == 3 and weight.ndim == 2 and int(dil) == 1
    ok = ok and conv_state is None and not ret_st and act in _ACTS and int(x.shape[1]) > 1
    ok = ok and int(x.shape[2]) == int(weight.shape[0]) and 1 <= int(weight.shape[1]) <= 8
    ok = ok and (bias is None or (bias.shape == (int(x.shape[2]),) and bias.dtype in _DTYPES))
    ok = ok and (segment_ids is None or segment_ids.shape == (int(x.shape[0]), int(x.shape[1])))
    ok = ok and x.dtype in _DTYPES and weight.dtype in _DTYPES
    ok = ok and _pick_vec(int(x.shape[2]), int(weight.shape[1]), x.dtype) is not None
    ok = ok and _pick_vec(int(x.shape[2]), int(weight.shape[1]), x.dtype, x.dtype) is not None
    if not ok:
        from ..._xla.causal_conv1d import causal_conv1d as _xla

        return _xla(x=x, weight=weight, bias=bias, conv_state=conv_state, segment_ids=segment_ids, **kw)
    return _core(x, weight, bias, segment_ids, act in ("silu", "swish"))


causal_conv1d_tilelang = causal_conv1d
__all__ = ("causal_conv1d", "causal_conv1d_tilelang")
