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

"""JAX glue layer for the active-tile Tensor-Core TileLang grouped matmul v3 kernel.

When ``rhs_scale`` and ``rhs_bias`` are both ``None``, dispatches directly to
:func:`~ejkernel.kernels._tilelang._grouped_matmul_impl.grouped_matmul_trainable_tilelang`
for zero-overhead Blackwell grouped GEMM performance. When ``rhs_scale`` or
``rhs_bias`` is provided, shares the same on-device tile-schedule builder and
Tensor-Core forward/backward kernels with full native ``jax.custom_vjp`` for
``lhs``, ``rhs``, ``existing_out``, ``rhs_scale``, and ``rhs_bias``.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from .._grouped_matmul_impl import (
    _build_schedule,
    _run_fwd_with_schedule,
    _select_drhs_tile,
    _select_fwd_tile,
    grouped_matmul_trainable_tilelang,
)
from .._grouped_matmul_impl import (
    _get_rhs_bwd as _get_unscaled_rhs_bwd,
)
from ._kernel import (
    make_bias_bwd_prim_func,
    make_fwd_prim_func,
    make_lhs_bwd_prim_func,
    make_rhs_bwd_prim_func,
    make_scale_bwd_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)

_FFI_CACHE: dict[tuple, callable] = {}
_LHS_BWD_CACHE: dict[tuple, callable] = {}
_RHS_BWD_CACHE: dict[tuple, callable] = {}
_SCALE_BWD_CACHE: dict[tuple, callable] = {}
_BIAS_BWD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_ffi(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    transpose_rhs: bool,
    has_scale: bool,
    has_bias: bool,
    has_existing_out: bool,
    dtype,
    out_dtype,
    scale_dtype,
    bias_dtype,
    existing_dtype,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    threads: int,
    num_stages: int,
):
    """Build (or retrieve from cache) the active-tile v3 forward FFI callable."""
    key = (
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(num_scale_blocks),
        int(block_m),
        int(block_n),
        int(block_k),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        bool(has_scale),
        bool(has_bias),
        bool(has_existing_out),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(scale_dtype)),
        str(jnp.dtype(bias_dtype)),
        str(jnp.dtype(existing_dtype)),
    )
    with _LOCK:
        cached = _FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            num_scale_blocks=num_scale_blocks,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            transpose_rhs=transpose_rhs,
            has_scale=has_scale,
            has_bias=has_bias,
            has_existing_out=has_existing_out,
            dtype=dtype,
            out_dtype=out_dtype,
            scale_dtype=scale_dtype,
            bias_dtype=bias_dtype,
            existing_dtype=existing_dtype,
            threads=threads,
            num_stages=num_stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, n), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FFI_CACHE[key] = ffi
        return ffi


def _get_lhs_bwd(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    transpose_rhs: bool,
    dtype,
    scale_dtype,
    *,
    block_m: int,
    block_k: int,
    block_n: int,
    threads: int,
    num_stages: int,
):
    """Build (or retrieve from cache) the scaled Tensor-Core ``dLhs`` FFI callable."""
    key = (
        "lhs",
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(num_scale_blocks),
        int(block_m),
        int(block_k),
        int(block_n),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(scale_dtype)),
    )
    with _LOCK:
        cached = _LHS_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_lhs_bwd_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            num_scale_blocks=num_scale_blocks,
            block_m=block_m,
            block_k=block_k,
            block_n=block_n,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            scale_dtype=scale_dtype,
            threads=threads,
            num_stages=num_stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((m, k), jnp.dtype(dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _LHS_BWD_CACHE[key] = ffi
        return ffi


def _get_rhs_bwd(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    transpose_rhs: bool,
    dtype,
    out_dtype,
    scale_dtype,
    *,
    block_m: int,
    block_k: int,
    block_n: int,
    threads: int,
    num_stages: int,
):
    """Build (or retrieve from cache) the scaled Tensor-Core ``dRhs`` FFI callable."""
    key = (
        "rhs",
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(num_scale_blocks),
        int(block_m),
        int(block_k),
        int(block_n),
        int(threads),
        int(num_stages),
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(scale_dtype)),
    )
    with _LOCK:
        cached = _RHS_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_rhs_bwd_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            num_scale_blocks=num_scale_blocks,
            block_m=block_m,
            block_k=block_k,
            block_n=block_n,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            out_dtype=out_dtype,
            scale_dtype=scale_dtype,
            threads=threads,
            num_stages=num_stages,
        )
        r1 = n if transpose_rhs else k
        r2 = k if transpose_rhs else n
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, r1, r2), jnp.dtype(out_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RHS_BWD_CACHE[key] = ffi
        return ffi


def _get_scale_bwd(
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    transpose_rhs: bool,
    dtype,
    scale_dtype,
    *,
    block_n: int,
):
    """Build (or retrieve from cache) the active-range ``dScale`` FFI callable."""
    bn = int(block_n)
    key = (
        "scale",
        int(m),
        int(n),
        int(k),
        int(num_groups),
        int(num_scale_blocks),
        bn,
        bool(transpose_rhs),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(scale_dtype)),
    )
    with _LOCK:
        cached = _SCALE_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_scale_bwd_prim_func(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            num_scale_blocks=num_scale_blocks,
            block_n=bn,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            scale_dtype=scale_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, num_scale_blocks, 1, n), jnp.dtype(scale_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SCALE_BWD_CACHE[key] = ffi
        return ffi


def _get_bias_bwd(
    m: int,
    n: int,
    num_groups: int,
    dtype,
    bias_dtype,
    *,
    block_n: int,
):
    """Build (or retrieve from cache) the active-range ``dBias`` FFI callable."""
    bn = int(block_n)
    key = (
        "bias",
        int(m),
        int(n),
        int(num_groups),
        bn,
        str(jnp.dtype(dtype)),
        str(jnp.dtype(bias_dtype)),
    )
    with _LOCK:
        cached = _BIAS_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bias_bwd_prim_func(
            m=m,
            n=n,
            num_groups=num_groups,
            block_n=bn,
            dtype=dtype,
            bias_dtype=bias_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_groups, 1, n), jnp.dtype(bias_dtype)),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BIAS_BWD_CACHE[key] = ffi
        return ffi


def _validate_v3_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    transpose_rhs: bool,
) -> tuple[int, int, int, int, int]:
    """Validate v3 tensor shapes and return ``(m, n, k, num_groups, num_scale_blocks)``."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("grouped_matmulv3_tilelang requires tilelang + jax_tvm_ffi.")
    if lhs.ndim != 2 or rhs.ndim != 3:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmulv3 expects lhs rank 2 and rhs rank 3, got {lhs.shape=} {rhs.shape=}."
        )
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    if group_offset is None and int(group_sizes.shape[0]) != num_groups:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmulv3 group_sizes length must match rhs groups {num_groups}, got {group_sizes.shape}."
        )
    if transpose_rhs:
        if int(rhs.shape[2]) != k:
            raise EjkernelRuntimeError(f"transposed rhs must have shape (groups, n, {k}), got {rhs.shape}.")
    elif int(rhs.shape[1]) != k:
        raise EjkernelRuntimeError(f"rhs must have shape (groups, {k}, n), got {rhs.shape}.")

    num_scale_blocks = 1
    if rhs_scale is not None:
        if (
            rhs_scale.ndim != 4
            or int(rhs_scale.shape[0]) != num_groups
            or int(rhs_scale.shape[2]) != 1
            or int(rhs_scale.shape[3]) != n
        ):
            raise EjkernelRuntimeError(
                f"rhs_scale must have shape ({num_groups}, num_blocks, 1, {n}), got {rhs_scale.shape}."
            )
        num_scale_blocks = int(rhs_scale.shape[1])
        if k % num_scale_blocks != 0:
            raise EjkernelRuntimeError(
                "tile-lang grouped_matmulv3 requires rhs k dimension divisible by rhs_scale blocks."
            )

    if rhs_bias is not None and tuple(rhs_bias.shape) != (num_groups, 1, n):
        raise EjkernelRuntimeError(f"rhs_bias must have shape ({num_groups}, 1, {n}), got {rhs_bias.shape}.")

    if existing_out is not None and tuple(existing_out.shape) != (m, n):
        raise EjkernelRuntimeError(f"existing_out must have shape ({m}, {n}), got {existing_out.shape}.")

    return m, n, k, num_groups, num_scale_blocks


def _grouped_matmulv3_exec(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    block_m: int,
    block_n: int,
    block_k: int,
):
    """Run schedule + active-tile v3 forward GEMM, returning ``(out, schedule_tuple)``."""
    m, n, k, num_groups, num_scale_blocks = _validate_v3_inputs(
        lhs, rhs, group_sizes, group_offset, existing_out, rhs_scale, rhs_bias, transpose_rhs
    )
    bm, bn, bk, threads, num_stages = _select_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
    )
    group_starts, group_ends, tile_group, tile_row_start, tile_row_count, _ = _build_schedule(
        group_sizes,
        group_offset,
        m=m,
        num_groups=num_groups,
        block_m=bm,
    )
    has_scale = rhs_scale is not None
    has_bias = rhs_bias is not None
    has_existing = existing_out is not None
    scale_buf = rhs_scale if has_scale else jnp.empty((num_groups, 1, 1, n), dtype=lhs.dtype)
    bias_buf = rhs_bias if has_bias else jnp.empty((num_groups, 1, n), dtype=lhs.dtype)
    ext_buf = existing_out if has_existing else jnp.empty((m, n), dtype=lhs.dtype)
    rhs_cast = rhs if rhs.dtype == lhs.dtype else rhs.astype(lhs.dtype)

    ffi = _get_ffi(
        m,
        n,
        k,
        num_groups,
        num_scale_blocks,
        transpose_rhs,
        has_scale,
        has_bias,
        has_existing,
        lhs.dtype,
        out_dtype,
        scale_buf.dtype,
        bias_buf.dtype,
        ext_buf.dtype,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        threads=threads,
        num_stages=num_stages,
    )
    out = ffi(
        lhs,
        rhs_cast,
        tile_group,
        tile_row_start,
        tile_row_count,
        scale_buf,
        bias_buf,
        ext_buf,
    )
    return out, (group_starts, group_ends, tile_group, tile_row_start, tile_row_count)


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15))
def _grouped_matmulv3_core(
    lhs,
    rhs,
    group_sizes,
    group_offset,
    existing_out,
    rhs_scale,
    rhs_bias,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    has_scale: bool,
    has_bias: bool,
    bias_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
):
    _ = existing_out_dtype, has_scale, has_bias, bias_dtype
    out, _ = _grouped_matmulv3_exec(
        lhs,
        rhs,
        group_sizes,
        group_offset=group_offset,
        existing_out=existing_out,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        transpose_rhs=transpose_rhs,
        out_dtype=out_dtype,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )
    return out


def _grouped_matmulv3_fwd(
    lhs,
    rhs,
    group_sizes,
    group_offset,
    existing_out,
    rhs_scale,
    rhs_bias,
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    has_scale: bool,
    has_bias: bool,
    bias_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
):
    _ = existing_out_dtype, has_scale, has_bias, bias_dtype
    out, sched = _grouped_matmulv3_exec(
        lhs,
        rhs,
        group_sizes,
        group_offset=group_offset,
        existing_out=existing_out,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        transpose_rhs=transpose_rhs,
        out_dtype=out_dtype,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )
    group_starts, group_ends, tile_group, tile_row_start, tile_row_count = sched
    return out, (
        lhs,
        rhs,
        group_sizes,
        group_offset,
        rhs_scale,
        group_starts,
        group_ends,
        tile_group,
        tile_row_start,
        tile_row_count,
    )


def _grouped_matmulv3_bwd(
    transpose_rhs: bool,
    out_dtype: jnp.dtype,
    existing_out_dtype: jnp.dtype | None,
    has_scale: bool,
    has_bias: bool,
    bias_dtype: jnp.dtype | None,
    block_m: int,
    block_n: int,
    block_k: int,
    residual,
    grad,
):
    _ = out_dtype
    (
        lhs,
        rhs,
        group_sizes,
        group_offset,
        rhs_scale,
        group_starts,
        group_ends,
        tile_group,
        tile_row_start,
        tile_row_count,
    ) = residual
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    grad_cast = grad if grad.dtype == lhs.dtype else grad.astype(lhs.dtype)
    rhs_cast = rhs if rhs.dtype == lhs.dtype else rhs.astype(lhs.dtype)

    fwd_bm, _, _, _, _ = _select_fwd_tile(
        m,
        n,
        k,
        num_groups,
        lhs.dtype,
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
    )
    dlhs_bm, dlhs_bk, dlhs_bn, dlhs_threads, dlhs_stages = _select_fwd_tile(
        m,
        k,
        n,
        num_groups,
        lhs.dtype,
        block_m=fwd_bm,
        block_n=128 if k > 64 else 64,
        block_k=64 if n > 32 else 32,
    )
    if dlhs_bm == fwd_bm:
        dlhs_tg, dlhs_trs, dlhs_trc = tile_group, tile_row_start, tile_row_count
    else:
        _, _, dlhs_tg, dlhs_trs, dlhs_trc, _ = _build_schedule(
            group_sizes,
            group_offset,
            m=m,
            num_groups=num_groups,
            block_m=dlhs_bm,
        )

    if has_scale:
        num_scale_blocks = int(rhs_scale.shape[1])
        dlhs = _get_lhs_bwd(
            m,
            n,
            k,
            num_groups,
            num_scale_blocks,
            bool(transpose_rhs),
            lhs.dtype,
            rhs_scale.dtype,
            block_m=dlhs_bm,
            block_k=dlhs_bk,
            block_n=dlhs_bn,
            threads=dlhs_threads,
            num_stages=dlhs_stages,
        )(grad_cast, rhs_cast, dlhs_tg, dlhs_trs, dlhs_trc, rhs_scale)
    else:
        dlhs = _run_fwd_with_schedule(
            grad_cast,
            rhs_cast,
            dlhs_tg,
            dlhs_trs,
            dlhs_trc,
            None,
            transpose_rhs=not bool(transpose_rhs),
            out_dtype=lhs.dtype,
            block_m=dlhs_bm,
            block_n=dlhs_bk,
            block_k=dlhs_bn,
            threads=dlhs_threads,
            num_stages=dlhs_stages,
        )

    drhs_bm, drhs_bk, drhs_bn, drhs_threads, drhs_stages = _select_drhs_tile(m, n, k, num_groups, lhs.dtype)
    if has_scale:
        num_scale_blocks = int(rhs_scale.shape[1])
        drhs = _get_rhs_bwd(
            m,
            n,
            k,
            num_groups,
            num_scale_blocks,
            bool(transpose_rhs),
            lhs.dtype,
            rhs.dtype,
            rhs_scale.dtype,
            block_m=drhs_bm,
            block_k=drhs_bk,
            block_n=drhs_bn,
            threads=drhs_threads,
            num_stages=drhs_stages,
        )(lhs, grad_cast, group_starts, group_ends, rhs_scale)
    else:
        drhs = _get_unscaled_rhs_bwd(
            m,
            n,
            k,
            num_groups,
            bool(transpose_rhs),
            lhs.dtype,
            out_dtype=rhs.dtype,
            block_m=drhs_bm,
            block_k=drhs_bk,
            block_n=drhs_bn,
            threads=drhs_threads,
            num_stages=drhs_stages,
        )(lhs, grad_cast, group_starts, group_ends)

    dexisting = grad.astype(existing_out_dtype) if existing_out_dtype is not None else None

    dscale = None
    if has_scale:
        num_scale_blocks = int(rhs_scale.shape[1])
        dscale = _get_scale_bwd(
            m,
            n,
            k,
            num_groups,
            num_scale_blocks,
            bool(transpose_rhs),
            lhs.dtype,
            rhs_scale.dtype,
            block_n=min(128, max(32, drhs_bn)),
        )(lhs, rhs_cast, grad_cast, group_starts, group_ends)

    dbias = None
    if has_bias:
        dbias = _get_bias_bwd(
            m,
            n,
            num_groups,
            lhs.dtype,
            bias_dtype,
            block_n=min(128, max(32, drhs_bn)),
        )(grad_cast, group_starts, group_ends)

    return dlhs, drhs, None, None, dexisting, dscale, dbias


_grouped_matmulv3_core.defvjp(_grouped_matmulv3_fwd, _grouped_matmulv3_bwd)


def grouped_matmulv3_tilelang(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type=None,
    group_offset: jax.Array | None = None,
    existing_out: jax.Array | None = None,
    rhs_scale: jax.Array | None = None,
    rhs_bias: jax.Array | None = None,
    transpose_rhs: bool = False,
    block_m: int = 0,
    block_n: int = 0,
    block_k: int = 0,
) -> jax.Array:
    """Public entry-point for active-tile grouped matmul v3 with a native VJP.

    When ``rhs_scale is None`` and ``rhs_bias is None``, dispatches directly to
    :func:`grouped_matmul_trainable_tilelang` for zero-overhead peak Blackwell
    Tensor-Core throughput.

    Args:
        lhs: ``(m, k)`` activation tensor.
        rhs: ``(num_groups, k, n)`` or ``(num_groups, n, k)`` weight tensor.
        group_sizes: ``(num_groups,)`` or ``(num_shards,)`` int32 row counts.
        preferred_element_type: Output dtype (defaults to ``lhs.dtype``).
        group_offset: Optional int32 scalar/1-D shard offset into ``group_sizes``.
        existing_out: Optional ``(m, n)`` tensor to accumulate into.
        rhs_scale: Optional ``(num_groups, num_scale_blocks, 1, n)`` scale.
        rhs_bias: Optional ``(num_groups, 1, n)`` per-group bias.
        transpose_rhs: If ``True``, treat ``rhs`` as ``(num_groups, n, k)``.
        block_m: Optional tile height hint (``<= 0`` selects Blackwell default).
        block_n: Optional tile width hint (``<= 0`` selects Blackwell default).
        block_k: Optional tile depth hint (``<= 0`` selects Blackwell default).

    Returns:
        ``(m, n)`` output tensor in ``preferred_element_type`` (or ``lhs.dtype``).
    """
    if rhs_scale is None and rhs_bias is None:
        return grouped_matmul_trainable_tilelang(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=preferred_element_type,
            group_offset=group_offset,
            existing_out=existing_out,
            transpose_rhs=bool(transpose_rhs),
            block_m=int(block_m),
            block_n=int(block_n),
            block_k=int(block_k),
        )

    out_dtype = lhs.dtype if preferred_element_type is None else jnp.dtype(preferred_element_type)
    existing_out_dtype = jnp.dtype(existing_out.dtype) if existing_out is not None else None
    bias_dtype = jnp.dtype(rhs_bias.dtype) if rhs_bias is not None else None
    return _grouped_matmulv3_core(
        lhs,
        rhs,
        group_sizes,
        group_offset,
        existing_out,
        rhs_scale,
        rhs_bias,
        bool(transpose_rhs),
        out_dtype,
        existing_out_dtype,
        rhs_scale is not None,
        rhs_bias is not None,
        bias_dtype,
        int(block_m),
        int(block_n),
        int(block_k),
    )


__all__ = ["grouped_matmulv3_tilelang"]
