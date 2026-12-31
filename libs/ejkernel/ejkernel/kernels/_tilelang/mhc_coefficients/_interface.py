# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU TVM-FFI glue, ``custom_vjp``, and registry entry for ``mhc_coefficients``."""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.mhc_coefficients._interface import mhc_coefficients as _xla_mhc
from ..._xla.mhc_coefficients._interface import validate_inputs
from . import _kernel as _k

_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_PCFG = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
_PCACHE, _FCACHE, _LOCK = {}, {}, threading.Lock()


def _ffi(kind: str, pk: tuple, n: int, mk, out_sd):
    ck = (kind, pk, int(n))
    with _LOCK:
        if (fn := _FCACHE.get(ck)) is not None:
            return fn
        if (p := _PCACHE.get((kind, pk))) is None:
            _PCACHE[(kind, pk)] = p = mk()
        _FCACHE[ck] = fn = build_tilelang_call(p, output_shape_dtype=out_sd, pass_configs=_PCFG, compile_flags=_FLAGS)
        return fn


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _mhc_core(logits: jax.Array, base: jax.Array, scale: jax.Array, hc: int, iters: int, eps: float):
    lead, mix, s = logits.shape[:-1], hc * (hc + 2), jax.ShapeDtypeStruct
    n = math.prod(lead)
    out = (s((n, hc), jnp.float32), s((n, hc), jnp.float32), s((n, hc, hc), jnp.float32))
    fn = _ffi("f", (hc, iters, eps), n, lambda: _k.make_mhc_fwd_prim_func(hc, iters, eps), out)
    pre, post, comb = fn(logits.reshape(n, mix), base, scale)
    return pre.reshape(*lead, hc), post.reshape(*lead, hc), comb.reshape(*lead, hc, hc)


def _mhc_fwd(logits, base, scale, hc, iters, eps):
    return _mhc_core(logits, base, scale, hc, iters, eps), (logits, base, scale)


def _mhc_bwd(hc: int, iters: int, eps: float, res, g):
    logits, base, scale = res
    lead, mix, c, s = logits.shape[:-1], hc * (hc + 2), _k.BWD_NUM_CTAS, jax.ShapeDtypeStruct
    n = math.prod(lead)
    b_out = (s((n, mix), jnp.float32), s((c, mix + 3), jnp.float32))
    bfn = _ffi("b", (hc, iters, eps, c), n, lambda: _k.make_mhc_bwd_prim_func(hc, iters, eps, c), b_out)
    g0, g1, g2 = g[0].astype(jnp.float32), g[1].astype(jnp.float32), g[2].astype(jnp.float32)
    dl, po = bfn(logits.reshape(n, mix), base, scale, g0.reshape(n, hc), g1.reshape(n, hc), g2.reshape(n, hc, hc))
    rfn = _ffi("r", (hc, c), 0, lambda: _k.make_mhc_bwd_reduce_prim_func(hc, c), s((mix + 3,), jnp.float32))
    d_out = rfn(po)
    return dl.reshape(*lead, mix), d_out[:mix], d_out[mix:]


_mhc_core.defvjp(_mhc_fwd, _mhc_bwd)


@kernel_registry.register("mhc_coefficients", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_coefficients(logits, base, scale, hc_mult: int = 4, n_iters: int = 20, eps: float = 1e-6):
    """Compute fp32 read/write gates and Sinkhorn residual mixer on NVIDIA GPU via TileLang."""
    validate_inputs(logits, base, scale, hc_mult, n_iters, eps)
    hc, iters = int(hc_mult), int(n_iters)
    ok = 1 <= hc <= 8 and math.prod(logits.shape[:-1]) > 0 and _k._choose_bwd_smem_config(hc, iters)[1]
    if not (ok and has_tilelang_ffi_support()):
        return _xla_mhc(logits, base, scale, hc_mult=hc_mult, n_iters=n_iters, eps=eps)
    return _mhc_core(logits, base, scale, hc, iters, float(eps))


__all__ = ("mhc_coefficients",)
