# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang GPU registry entry, dispatch, and caches for MoE route sorting."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from . import _kernel as _k

_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_PCACHE, _CCACHE, _LOCK = {}, {}, threading.Lock()


def _ffi(kind: str, e: int, c: int, p: int, make_prim, out_spec):
    pk, ck = (kind, e, c), ((kind, e, c), p)
    with _LOCK:
        if (fn := _CCACHE.get(ck)) is not None:
            return fn
        if (prim := _PCACHE.get(pk)) is None:
            _PCACHE[pk] = prim = make_prim()
        _CCACHE[ck] = fn = build_tilelang_call(prim, output_shape_dtype=out_spec, compile_flags=_FLAGS)
        return fn


@kernel_registry.register("moe_route_sort", Platform.TILELANG, Backend.GPU, priority=20)
def moe_route_sort_tilelang(sort_keys: jax.Array, num_experts: int):
    """Execute deterministic zero-atomic ``moe_route_sort`` on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for moe_route_sort.")
    if sort_keys.ndim != 1 or not jnp.issubdtype(jnp.dtype(sort_keys.dtype), jnp.integer):
        raise EjkernelRuntimeError(f"moe_route_sort invalid sort_keys {sort_keys.shape} {sort_keys.dtype}.")
    e, p = int(num_experts), int(sort_keys.shape[0])
    if not (1 <= e <= _k.MAX_EXPERTS):
        raise EjkernelRuntimeError(f"tile-lang moe_route_sort requires 1 <= num_experts <= {_k.MAX_EXPERTS}, got {e}.")
    if p == 0:
        return jnp.empty((0,), jnp.int32), jnp.empty((0,), jnp.int32), jax.lax.broadcast(jnp.asarray(0, jnp.int32), (e,))
    keys = jax.lax.stop_gradient(sort_keys if sort_keys.dtype == jnp.int32 else sort_keys.astype(jnp.int32))
    c, nb, sd = (_k.LARGE_NUM_CTAS if p >= _k.LARGE_CTAS_MIN_PAIRS else _k.DEFAULT_NUM_CTAS), e + 1, jax.ShapeDtypeStruct
    s_out, p_out = (sd((c, nb), jnp.int32), sd((e,), jnp.int32)), (sd((p,), jnp.int32), sd((p,), jnp.int32))
    hist_fn = _ffi("h", e, c, 0, lambda: _k.make_moe_route_sort_block_hist_prim_func(e, c), sd((c, nb), jnp.int32))
    scan_fn = _ffi("s", e, c, 0, lambda: _k.make_moe_route_sort_block_scan_prim_func(e, c), s_out)
    scat_fn = _ffi("c", e, c, p, lambda: _k.make_moe_route_sort_block_scatter_prim_func(e, c), p_out)
    block_offsets, group_sizes = scan_fn(hist_fn(keys))
    return (*scat_fn(keys, block_offsets), group_sizes)


moe_route_sort = moe_route_sort_tilelang
__all__ = ("moe_route_sort", "moe_route_sort_tilelang")
