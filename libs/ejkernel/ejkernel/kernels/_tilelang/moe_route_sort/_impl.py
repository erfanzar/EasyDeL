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

"""JAX TVM-FFI dispatch and dynamic-cubin caches for TileLang MoE route sorting."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    DEFAULT_NUM_CTAS,
    LARGE_CTAS_MIN_PAIRS,
    LARGE_NUM_CTAS,
    MAX_EXPERTS,
    SINGLE_CTA_MAX_PAIRS,
    make_moe_route_sort_block_hist_prim_func,
    make_moe_route_sort_block_scan_prim_func,
    make_moe_route_sort_block_scatter_prim_func,
    make_moe_route_sort_single_cta_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)

_SINGLE_PRIM_CACHE: dict[tuple, object] = {}
_SINGLE_CACHE: dict[tuple, callable] = {}
_HIST_PRIM_CACHE: dict[tuple, object] = {}
_HIST_CACHE: dict[tuple, callable] = {}
_SCAN_PRIM_CACHE: dict[tuple, object] = {}
_SCAN_CACHE: dict[tuple, callable] = {}
_SCATTER_PRIM_CACHE: dict[tuple, object] = {}
_SCATTER_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_single_cta_ffi(*, pairs: int, num_experts: int):
    """Build or retrieve the cached single-CTA ``moe_route_sort`` FFI callable."""
    e = int(num_experts)
    p = int(pairs)
    prim_key = (e,)
    call_key = (prim_key, p)
    with _LOCK:
        cached = _SINGLE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SINGLE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_route_sort_single_cta_prim_func(num_experts=e)
            _SINGLE_PRIM_CACHE[prim_key] = prim
        out_spec = (
            jax.ShapeDtypeStruct((p,), jnp.int32),
            jax.ShapeDtypeStruct((p,), jnp.int32),
            jax.ShapeDtypeStruct((e,), jnp.int32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SINGLE_CACHE[call_key] = ffi
        return ffi


def _get_block_hist_ffi(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build or retrieve the cached multi-CTA histogram FFI callable."""
    e = int(num_experts)
    c = int(num_ctas)
    nb = e + 1
    prim_key = (e, c)
    with _LOCK:
        cached = _HIST_CACHE.get(prim_key)
        if cached is not None:
            return cached
        prim = _HIST_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_route_sort_block_hist_prim_func(num_experts=e, num_ctas=c)
            _HIST_PRIM_CACHE[prim_key] = prim
        out_spec = jax.ShapeDtypeStruct((c, nb), jnp.int32)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _HIST_CACHE[prim_key] = ffi
        return ffi


def _get_block_scan_ffi(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build or retrieve the cached multi-CTA block-scan FFI callable."""
    e = int(num_experts)
    c = int(num_ctas)
    nb = e + 1
    prim_key = (e, c)
    with _LOCK:
        cached = _SCAN_CACHE.get(prim_key)
        if cached is not None:
            return cached
        prim = _SCAN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_route_sort_block_scan_prim_func(num_experts=e, num_ctas=c)
            _SCAN_PRIM_CACHE[prim_key] = prim
        out_spec = (
            jax.ShapeDtypeStruct((c, nb), jnp.int32),
            jax.ShapeDtypeStruct((e,), jnp.int32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SCAN_CACHE[prim_key] = ffi
        return ffi


def _get_block_scatter_ffi(*, pairs: int, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build or retrieve the cached multi-CTA scatter FFI callable."""
    e = int(num_experts)
    c = int(num_ctas)
    p = int(pairs)
    prim_key = (e, c)
    call_key = (prim_key, p)
    with _LOCK:
        cached = _SCATTER_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SCATTER_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_route_sort_block_scatter_prim_func(num_experts=e, num_ctas=c)
            _SCATTER_PRIM_CACHE[prim_key] = prim
        out_spec = (
            jax.ShapeDtypeStruct((p,), jnp.int32),
            jax.ShapeDtypeStruct((p,), jnp.int32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SCATTER_CACHE[call_key] = ffi
        return ffi


def moe_route_sort_tilelang(
    sort_keys: Array,
    num_experts: int,
) -> tuple[Array, Array, Array]:
    """Execute deterministic zero-atomic ``moe_route_sort`` on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for moe_route_sort.")
    if sort_keys.ndim != 1:
        raise EjkernelRuntimeError(
            f"tile-lang moe_route_sort expects 1-D sort_keys, got shape {tuple(sort_keys.shape)}."
        )
    if not jnp.issubdtype(jnp.dtype(sort_keys.dtype), jnp.integer):
        raise EjkernelRuntimeError(f"tile-lang moe_route_sort expects integer sort_keys, got dtype {sort_keys.dtype}.")
    num_experts_int = int(num_experts)
    if num_experts_int < 1 or num_experts_int > MAX_EXPERTS:
        raise EjkernelRuntimeError(
            f"tile-lang moe_route_sort requires 1 <= num_experts <= {MAX_EXPERTS}, got {num_experts_int}."
        )

    pairs = int(sort_keys.shape[0])
    if pairs == 0:
        return (
            jnp.empty((0,), dtype=jnp.int32),
            jnp.empty((0,), dtype=jnp.int32),
            jax.lax.broadcast(jnp.asarray(0, dtype=jnp.int32), (num_experts_int,)),
        )

    # All outputs are nondifferentiable integer indices; stop_gradient strips any
    # JVPTracer so jax.grad over training dispatch never hits the FFI JVP guard.
    keys_i32 = jax.lax.stop_gradient(sort_keys if sort_keys.dtype == jnp.int32 else sort_keys.astype(jnp.int32))

    if pairs <= SINGLE_CTA_MAX_PAIRS:
        ffi = _get_single_cta_ffi(pairs=pairs, num_experts=num_experts_int)
        order, positions, group_sizes = ffi(keys_i32)
        return order, positions, group_sizes

    num_ctas = LARGE_NUM_CTAS if pairs >= LARGE_CTAS_MIN_PAIRS else DEFAULT_NUM_CTAS
    hist_ffi = _get_block_hist_ffi(num_experts=num_experts_int, num_ctas=num_ctas)
    scan_ffi = _get_block_scan_ffi(num_experts=num_experts_int, num_ctas=num_ctas)
    scatter_ffi = _get_block_scatter_ffi(pairs=pairs, num_experts=num_experts_int, num_ctas=num_ctas)

    block_counts = hist_ffi(keys_i32)
    block_offsets, group_sizes = scan_ffi(block_counts)
    order, positions = scatter_ffi(keys_i32, block_offsets)
    return order, positions, group_sizes


__all__ = ("moe_route_sort_tilelang",)
