# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU TVM-FFI glue, ``custom_vjp``, and registry entry for ``sinkhorn_knopp``."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.sinkhorn_knopp._interface import sinkhorn_knopp as _xla_sk
from . import _kernel as _k

_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--prec-div=true")
_PCFG = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
_DT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_PCACHE, _FCACHE, _LOCK = {}, {}, threading.Lock()


def _ffi(kind: str, n: int, r: int, c: int, iters: int, eps: float, dt):
    pk = (kind, r, c, iters, eps, str(jnp.dtype(dt)))
    ck = (pk, int(n))
    with _LOCK:
        if (fn := _FCACHE.get(ck)) is not None:
            return fn
        if (p := _PCACHE.get(pk)) is None:
            mk = _k.make_sinkhorn_knopp_fwd_prim_func if kind == "f" else _k.make_sinkhorn_knopp_bwd_prim_func
            _PCACHE[pk] = p = mk(r, c, iters, eps, dt)
        out = jax.ShapeDtypeStruct((int(n), r, c), dt)
        _FCACHE[ck] = fn = build_tilelang_call(p, output_shape_dtype=out, pass_configs=_PCFG, compile_flags=_FLAGS)
        return fn


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _sk_core(matrix: jax.Array, iters: int, eps: float) -> jax.Array:
    orig = matrix.shape
    r, c = int(orig[-2]), int(orig[-1])
    n = int(matrix.size) // (r * c)
    return _ffi("f", n, r, c, iters, eps, matrix.dtype)(matrix.reshape(n, r, c)).reshape(orig)


def _sk_fwd(matrix, iters, eps):
    return _sk_core(matrix, iters, eps), matrix


def _sk_bwd(iters: int, eps: float, res: jax.Array, g: jax.Array):
    orig = res.shape
    r, c = int(orig[-2]), int(orig[-1])
    n = int(res.size) // (r * c)
    fg = (g.astype(res.dtype) if g.dtype != res.dtype else g).reshape(n, r, c)
    return (_ffi("b", n, r, c, iters, eps, res.dtype)(res.reshape(n, r, c), fg).reshape(orig),)


_sk_core.defvjp(_sk_fwd, _sk_bwd)


@kernel_registry.register("sinkhorn_knopp", Platform.TILELANG, Backend.GPU)
def sinkhorn_knopp(matrix: jax.Array, n_iters: int = 20, eps: float = 1e-6) -> jax.Array:
    """Project ``matrix`` onto the doubly-stochastic manifold in one TileLang kernel launch."""
    r, c, iters = int(matrix.shape[-2]), int(matrix.shape[-1]), int(n_iters)
    ok = iters >= 2 and r > 0 and c > 0 and matrix.size > 0 and r * c <= 64
    ok = ok and _k._choose_bwd_ckpt_config(r, c, iters)[1] and jnp.dtype(matrix.dtype) in _DT
    if ok and has_tilelang_ffi_support():
        return _sk_core(matrix, iters, float(eps))
    return _xla_sk(matrix, n_iters=n_iters, eps=eps)


__all__ = ("sinkhorn_knopp",)
