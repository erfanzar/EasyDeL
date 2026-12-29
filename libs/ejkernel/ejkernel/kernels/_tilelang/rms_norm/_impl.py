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

"""JAX TVM-FFI glue and ``custom_vjp`` for True-LDG128 TileLang ``rms_norm`` & ``rms_norm_gated``.

Maintains two-level caches (``_PRIM_CACHE`` keyed on static ``D``/flags/dtypes,
``_FFI_CACHE`` keyed on ``(prim_key, runtime_N[, runtime_PB])``) so one single
compiled cubin serves every eSurge decode/prefill token bucket and 131K training
step with zero bucket recompilation.

Zero-copy reshapes ``(N, D)`` into ``(N, NG, GV, VEC)`` (``VEC = 8`` for
bf16/fp16, ``VEC = 4`` for fp32) so every TileLang ``T.copy`` emits exact
128-bit ``LDG.E.128`` / ``STG.E.128`` with ``tl.disable_tma_lower=True`` and
``tl.disable_warp_specialized=True`` (exact IEEE FP32 math).

Backward uses ``jax.custom_vjp`` saving ONLY ``(x, weight, rstd)`` (plus ``gate``
and ``mean`` for gated LayerNorm) — zero full-size FP32 intermediate buffers are
retained across forward and backward passes.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp
from jax import lax

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    _resolve_packed_mode,
    _resolve_rms_pure_vec_tiling,
    _resolve_rms_tiling,
    _vec_width_for_group,
    make_dw_reduce_prim_func,
    make_rms_norm_bwd_dx_dw_prim_func,
    make_rms_norm_fwd_prim_func,
    make_rms_norm_gated_bwd_dx_dw_prim_func,
    make_rms_norm_gated_fwd_prim_func,
    resolve_num_row_blocks,
    resolve_packed_row_blocks,
    resolve_pure_vec_row_blocks,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_RMS_FWD_PRIM_CACHE: dict[tuple, object] = {}
_RMS_FWD_FFI_CACHE: dict[tuple, callable] = {}
_RMS_BWD_PRIM_CACHE: dict[tuple, object] = {}
_RMS_BWD_FFI_CACHE: dict[tuple, callable] = {}
_GATED_FWD_PRIM_CACHE: dict[tuple, object] = {}
_GATED_FWD_FFI_CACHE: dict[tuple, callable] = {}
_GATED_BWD_PRIM_CACHE: dict[tuple, object] = {}
_GATED_BWD_FFI_CACHE: dict[tuple, callable] = {}
_DW_RED_PRIM_CACHE: dict[tuple, object] = {}
_DW_RED_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pass_configs_for_dtypes(*dtypes) -> dict[str, bool]:
    """Return SM100-safe pass configs (exact IEEE FP32 math, no TMA/warp-spec)."""
    _ = dtypes
    return _SM100_SAFE_PASS_CONFIGS


def _vec_shape(n: int, ng: int, g: int, vec: int) -> tuple[int, ...]:
    """Return the zero-copy kernel tensor shape for ``(n, ng, g)`` at vector width ``vec``."""
    if vec >= 2:
        return (n, ng, g // vec, vec)
    return (n, ng, g)


def _kernel_tensor_shape(n: int, ng: int, g: int, vec: int, pack_mode: str) -> tuple[int, ...]:
    """Return zero-copy tensor shape matching the selected packed or vectorized kernel mode."""
    if pack_mode == "multi_row":
        return (n, g)
    if pack_mode == "group_pack":
        return (n, ng, g)
    return _vec_shape(n, ng, g, vec)


def _dummy_shape(rank: int) -> tuple[int, ...]:
    """Return an all-ones dummy tensor shape of the given rank."""
    return (1,) * rank


def _get_rms_fwd_ffi(
    *,
    num_rows: int,
    dim: int,
    group_size: int,
    has_weight: bool,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    x_dtype,
    w_dtype,
    compute_dtype,
    out_dtype,
    save_rstd: bool,
    threads: int | None = None,
):
    """Return cached dynamic-``N`` TileLang ``RMSNorm`` forward FFI callable."""
    n = int(num_rows)
    d = int(dim)
    g = int(group_size)
    ng = d // g
    vec = _vec_width_for_group(g, x_dtype)
    pack_mode, _, _ = _resolve_packed_mode(d, g, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, out_dtype)
    prim_key = (
        d,
        g,
        bool(has_weight),
        float(eps),
        float(scale_offset),
        bool(fp32_scale),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(compute_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(save_rstd),
        None if threads is None else int(threads),
    )
    call_key = (prim_key, n)
    with _LOCK:
        cached = _RMS_FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _RMS_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rms_norm_fwd_prim_func(
                dim=d,
                group_size=g,
                has_weight=bool(has_weight),
                eps=float(eps),
                scale_offset=float(scale_offset),
                fp32_scale=bool(fp32_scale),
                x_dtype=x_dtype,
                w_dtype=w_dtype,
                compute_dtype=compute_dtype,
                out_dtype=out_dtype,
                save_rstd=bool(save_rstd),
                threads=threads,
            )
            _RMS_FWD_PRIM_CACHE[prim_key] = prim
        out_shape = _kernel_tensor_shape(n, ng, g, vec, pack_mode)
        rstd_shape = (n, ng) if save_rstd else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(out_shape, out_dtype),
                jax.ShapeDtypeStruct(rstd_shape, jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RMS_FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_rms_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
    dim: int,
    group_size: int,
    has_weight: bool,
    scale_offset: float,
    x_dtype,
    w_dtype,
    dy_dtype,
    threads: int | None = None,
):
    """Return cached dynamic-``(N, PB)`` TileLang ``RMSNorm`` Stage-1 backward FFI."""
    n = int(num_rows)
    pb = int(num_blocks)
    d = int(dim)
    g = int(group_size)
    ng = d // g
    vec = _vec_width_for_group(g, x_dtype)
    pack_mode, _, _ = _resolve_packed_mode(d, g, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, dy_dtype)
    prim_key = (
        d,
        g,
        bool(has_weight),
        float(scale_offset),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(dy_dtype)),
        None if threads is None else int(threads),
    )
    call_key = (prim_key, n, pb if has_weight else 1)
    with _LOCK:
        cached = _RMS_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _RMS_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rms_norm_bwd_dx_dw_prim_func(
                dim=d,
                group_size=g,
                has_weight=bool(has_weight),
                scale_offset=float(scale_offset),
                x_dtype=x_dtype,
                w_dtype=w_dtype,
                dy_dtype=dy_dtype,
                threads=threads,
            )
            _RMS_BWD_PRIM_CACHE[prim_key] = prim
        dx_shape = _kernel_tensor_shape(n, ng, g, vec, pack_mode)
        if has_weight:
            dw_partials_shape = _kernel_tensor_shape(pb, ng, g, vec, pack_mode)
        else:
            dw_partials_shape = _dummy_shape(len(dx_shape))
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dx_shape, x_dtype),
                jax.ShapeDtypeStruct(dw_partials_shape, jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RMS_BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_dw_reduce_ffi(*, num_blocks: int, dim: int, w_dtype):
    """Return cached dynamic-``PB`` Stage-2 FP32 weight-gradient reducer FFI."""
    pb = int(num_blocks)
    d = int(dim)
    pass_configs = _pass_configs_for_dtypes(w_dtype)
    prim_key = (d, str(jnp.dtype(w_dtype)))
    call_key = (prim_key, pb)
    with _LOCK:
        cached = _DW_RED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DW_RED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_dw_reduce_prim_func(dim=d, w_dtype=w_dtype)
            _DW_RED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((d,), w_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DW_RED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_rms_gated_fwd_ffi(
    *,
    num_rows: int,
    dim: int,
    n_groups: int,
    has_gate: bool,
    eps: float,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    save_stats: bool,
    threads: int | None = None,
):
    """Return cached dynamic-``N`` TileLang ``RMSNormGated`` forward FFI callable."""
    n = int(num_rows)
    d = int(dim)
    ng = int(n_groups)
    g = d // ng
    vec = _vec_width_for_group(g, x_dtype)
    pack_mode, _, _ = _resolve_packed_mode(d, g, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, gate_dtype)
    prim_key = (
        d,
        ng,
        bool(has_gate),
        float(eps),
        str(activation),
        bool(norm_before_gate),
        bool(rms_norm),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(gate_dtype)),
        str(jnp.dtype(w_dtype)),
        bool(save_stats),
        None if threads is None else int(threads),
    )
    call_key = (prim_key, n)
    with _LOCK:
        cached = _GATED_FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GATED_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rms_norm_gated_fwd_prim_func(
                dim=d,
                n_groups=ng,
                has_gate=bool(has_gate),
                eps=float(eps),
                activation=str(activation),
                norm_before_gate=bool(norm_before_gate),
                rms_norm=bool(rms_norm),
                x_dtype=x_dtype,
                gate_dtype=gate_dtype,
                w_dtype=w_dtype,
                save_stats=bool(save_stats),
                threads=threads,
            )
            _GATED_FWD_PRIM_CACHE[prim_key] = prim
        out_shape = _kernel_tensor_shape(n, ng, g, vec, pack_mode)
        rstd_shape = (n, ng) if save_stats else (1, 1)
        mean_shape = (n, ng) if (save_stats and not rms_norm) else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(out_shape, x_dtype),
                jax.ShapeDtypeStruct(rstd_shape, jnp.float32),
                jax.ShapeDtypeStruct(mean_shape, jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GATED_FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_rms_gated_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
    dim: int,
    n_groups: int,
    has_gate: bool,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    dy_dtype,
    threads: int | None = None,
):
    """Return cached dynamic-``(N, PB)`` TileLang ``RMSNormGated`` Stage-1 backward FFI."""
    n = int(num_rows)
    pb = int(num_blocks)
    d = int(dim)
    ng = int(n_groups)
    g = d // ng
    vec = _vec_width_for_group(g, x_dtype)
    pack_mode, _, _ = _resolve_packed_mode(d, g, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, gate_dtype, dy_dtype)
    prim_key = (
        d,
        ng,
        bool(has_gate),
        str(activation),
        bool(norm_before_gate),
        bool(rms_norm),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(gate_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(dy_dtype)),
        None if threads is None else int(threads),
    )
    call_key = (prim_key, n, pb)
    with _LOCK:
        cached = _GATED_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GATED_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rms_norm_gated_bwd_dx_dw_prim_func(
                dim=d,
                n_groups=ng,
                has_gate=bool(has_gate),
                activation=str(activation),
                norm_before_gate=bool(norm_before_gate),
                rms_norm=bool(rms_norm),
                x_dtype=x_dtype,
                gate_dtype=gate_dtype,
                w_dtype=w_dtype,
                dy_dtype=dy_dtype,
                threads=threads,
            )
            _GATED_BWD_PRIM_CACHE[prim_key] = prim
        dx_shape = _kernel_tensor_shape(n, ng, g, vec, pack_mode)
        if has_gate:
            gate_out_shape = dx_shape
        else:
            gate_out_shape = _dummy_shape(len(dx_shape))
        dw_partials_shape = _kernel_tensor_shape(pb, ng, g, vec, pack_mode)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dx_shape, x_dtype),
                jax.ShapeDtypeStruct(gate_out_shape, gate_dtype),
                jax.ShapeDtypeStruct(dw_partials_shape, jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GATED_BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _prepare_rms_inputs(
    x: jax.Array,
    weight: jax.Array | None,
    group_size: int,
) -> tuple[jax.Array, jax.Array, int, int, int, int, str, int, int]:
    """Build zero-copy kernel views ``(x_view, w_view, n, d, ng, vec, pack_mode, pack_factor, pack_threads)``."""
    d = int(x.shape[-1])
    n = int(x.size) // d
    g = int(group_size)
    ng = d // g
    vec = _vec_width_for_group(g, x.dtype)
    pack_mode, pack_factor, pack_threads = _resolve_packed_mode(d, g, x.dtype)
    if pack_mode == "multi_row":
        x_view = x.reshape(n, g)
        w_view = weight.reshape(g) if weight is not None else x_view[:1, :1].reshape(1)
    elif pack_mode == "group_pack":
        x_view = x.reshape(n, ng, g)
        w_view = weight.reshape(ng, g) if weight is not None else x_view[:1, :1, :1].reshape(1, 1)
    elif vec >= 2:
        gv = g // vec
        x_view = x.reshape(n, ng, gv, vec)
        w_view = weight.reshape(ng, gv, vec) if weight is not None else x_view[:1, :1, :1, :1].reshape(1, 1, 1)
    else:
        x_view = x.reshape(n, ng, g)
        w_view = weight.reshape(ng, g) if weight is not None else x_view[:1, :1, :1].reshape(1, 1)
    return x_view, w_view, n, d, ng, vec, pack_mode, pack_factor, pack_threads


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6, 7))
def _rms_norm_core(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float,
    scale_offset: float,
    group_size: int,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
) -> jax.Array:
    """Fused TileLang ``RMSNorm`` primal (does not emit ``Rstd`` in inference)."""
    orig_shape = x.shape
    x_view, w_view, n, d, _, _, _, _, _ = _prepare_rms_inputs(x, weight, int(group_size))
    has_weight = weight is not None
    comp_dt = jnp.dtype(compute_dtype_str)
    out_dt = jnp.dtype(output_dtype_str)
    ffi = _get_rms_fwd_ffi(
        num_rows=n,
        dim=d,
        group_size=int(group_size),
        has_weight=has_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        x_dtype=x.dtype,
        w_dtype=w_view.dtype,
        compute_dtype=comp_dt,
        out_dtype=out_dt,
        save_rstd=False,
    )
    out_view, _ = ffi(x_view, w_view)
    return out_view.reshape(orig_shape)


def _rms_norm_fwd(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float,
    scale_offset: float,
    group_size: int,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
):
    """VJP forward saving only ``(x, weight, rstd)`` (zero FP32 full activations)."""
    orig_shape = x.shape
    x_view, w_view, n, d, _, _, _, _, _ = _prepare_rms_inputs(x, weight, int(group_size))
    has_weight = weight is not None
    comp_dt = jnp.dtype(compute_dtype_str)
    out_dt = jnp.dtype(output_dtype_str)
    ffi = _get_rms_fwd_ffi(
        num_rows=n,
        dim=d,
        group_size=int(group_size),
        has_weight=has_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        x_dtype=x.dtype,
        w_dtype=w_view.dtype,
        compute_dtype=comp_dt,
        out_dtype=out_dt,
        save_rstd=True,
    )
    out_view, rstd = ffi(x_view, w_view)
    return out_view.reshape(orig_shape), (x, weight, rstd)


def _rms_norm_bwd(
    eps: float,
    scale_offset: float,
    group_size: int,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
    residuals: tuple[jax.Array, jax.Array | None, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array | None]:
    """Two-stage atomic-free true-LDG128 TileLang backward for ``RMSNorm``."""
    _ = eps, fp32_scale, compute_dtype_str, output_dtype_str
    x, weight, rstd = residuals
    x, dy = lax.optimization_barrier((x, dy))

    orig_shape = x.shape
    g = int(group_size)
    x_view, w_view, n, d, ng, vec, pack_mode, pack_factor, pack_threads = _prepare_rms_inputs(x, weight, g)
    dy_dt = dy.dtype if jnp.dtype(dy.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32
    dy_view = dy.astype(dy_dt).reshape(_kernel_tensor_shape(n, ng, g, vec, pack_mode))

    has_weight = weight is not None
    if not has_weight:
        pb = 1
    elif pack_mode != "none":
        pb = resolve_packed_row_blocks(n, ng, pack_mode, pack_factor, pack_threads)
    else:
        _, pure_bv, pure_ht = _resolve_rms_pure_vec_tiling(g, x_dtype=x.dtype)
        if pure_bv > 0:
            pb = resolve_pure_vec_row_blocks(n, ng, pure_bv, pure_ht)
        else:
            _, bwd_threads, bwd_tiles = _resolve_rms_tiling(g, x_dtype=x.dtype, is_bwd=True)
            pb = resolve_num_row_blocks(n, ng, bwd_threads, bwd_tiles)

    bwd_ffi = _get_rms_bwd_ffi(
        num_rows=n,
        num_blocks=pb,
        dim=d,
        group_size=g,
        has_weight=has_weight,
        scale_offset=float(scale_offset),
        x_dtype=x.dtype,
        w_dtype=w_view.dtype,
        dy_dtype=dy_view.dtype,
    )
    dx_view, dw_partials = bwd_ffi(x_view, w_view, dy_view, rstd)

    if not has_weight:
        return dx_view.reshape(orig_shape), None

    red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
    dw = red_ffi(dw_partials.reshape(pb, d))
    return dx_view.reshape(orig_shape), dw


_rms_norm_core.defvjp(_rms_norm_fwd, _rms_norm_bwd)


def _prepare_gated_inputs(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    n_groups: int,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int, int, int, str, int, int]:
    """Build zero-copy kernel views ``(x_view, g_view, w_view, n, d, g, vec, pack_mode, pack_factor, pack_threads)``."""
    d = int(x.shape[-1])
    n = int(x.size) // d
    ng = int(n_groups)
    g = d // ng
    vec = _vec_width_for_group(g, x.dtype)
    pack_mode, pack_factor, pack_threads = _resolve_packed_mode(d, g, x.dtype)
    if pack_mode == "multi_row":
        x_view = x.reshape(n, g)
        g_view = gate.reshape(n, g) if gate is not None else x_view[:1, :1]
        w_view = weight.reshape(g)
    elif pack_mode == "group_pack":
        x_view = x.reshape(n, ng, g)
        g_view = gate.reshape(n, ng, g) if gate is not None else x_view[:1, :1, :1]
        w_view = weight.reshape(ng, g)
    elif vec >= 2:
        gv = g // vec
        x_view = x.reshape(n, ng, gv, vec)
        g_view = gate.reshape(n, ng, gv, vec) if gate is not None else x_view[:1, :1, :1, :1]
        w_view = weight.reshape(ng, gv, vec)
    else:
        x_view = x.reshape(n, ng, g)
        g_view = gate.reshape(n, ng, g) if gate is not None else x_view[:1, :1, :1]
        w_view = weight.reshape(ng, g)
    return x_view, g_view, w_view, n, d, g, vec, pack_mode, pack_factor, pack_threads


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _rms_norm_gated_core(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> jax.Array:
    """Fused TileLang ``RMSNormGated`` primal (does not emit ``Rstd``/``Mean`` in inference)."""
    orig_shape = x.shape
    ng = int(n_groups)
    x_view, g_view, w_view, n, d, _, _, _, _, _ = _prepare_gated_inputs(x, gate, weight, ng)
    has_gate = gate is not None
    ffi = _get_rms_gated_fwd_ffi(
        num_rows=n,
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        eps=float(eps),
        activation=str(activation),
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        x_dtype=x.dtype,
        gate_dtype=g_view.dtype,
        w_dtype=weight.dtype,
        save_stats=False,
    )
    out_view, _, _ = ffi(x_view, g_view, w_view)
    return out_view.reshape(orig_shape)


def _rms_norm_gated_fwd(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
):
    """VJP forward saving only ``(x, gate, weight, rstd, mean)``."""
    orig_shape = x.shape
    ng = int(n_groups)
    x_view, g_view, w_view, n, d, _, _, _, _, _ = _prepare_gated_inputs(x, gate, weight, ng)
    has_gate = gate is not None
    ffi = _get_rms_gated_fwd_ffi(
        num_rows=n,
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        eps=float(eps),
        activation=str(activation),
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        x_dtype=x.dtype,
        gate_dtype=g_view.dtype,
        w_dtype=weight.dtype,
        save_stats=True,
    )
    out_view, rstd, mean_out = ffi(x_view, g_view, w_view)
    mean_res = None if rms_norm else mean_out
    return out_view.reshape(orig_shape), (x, gate, weight, rstd, mean_res)


def _rms_norm_gated_bwd(
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
    residuals: tuple[jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array | None],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Two-stage atomic-free true-LDG128 TileLang backward for ``RMSNormGated``."""
    _ = eps
    x, gate, weight, rstd, mean = residuals
    if gate is not None:
        x, gate, dy = lax.optimization_barrier((x, gate, dy))
    else:
        x, dy = lax.optimization_barrier((x, dy))

    orig_shape = x.shape
    ng = int(n_groups)
    x_view, g_view, w_view, n, d, g, vec, pack_mode, pack_factor, pack_threads = _prepare_gated_inputs(
        x, gate, weight, ng
    )
    dy_dt = dy.dtype if jnp.dtype(dy.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32
    dy_view = dy.astype(dy_dt).reshape(_kernel_tensor_shape(n, ng, g, vec, pack_mode))

    has_gate = gate is not None
    mean_in = rstd[:1, :1] if (rms_norm or mean is None) else mean

    if pack_mode != "none":
        pb = resolve_packed_row_blocks(n, ng, pack_mode, pack_factor, pack_threads)
    else:
        _, bwd_threads, bwd_tiles = _resolve_rms_tiling(g, x_dtype=x.dtype, is_bwd=True)
        pb = resolve_num_row_blocks(n, ng, bwd_threads, bwd_tiles)

    bwd_ffi = _get_rms_gated_bwd_ffi(
        num_rows=n,
        num_blocks=pb,
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        activation=str(activation),
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        x_dtype=x.dtype,
        gate_dtype=g_view.dtype,
        w_dtype=weight.dtype,
        dy_dtype=dy_view.dtype,
    )
    dx_view, dgate_view, dw_partials = bwd_ffi(x_view, g_view, w_view, dy_view, rstd, mean_in)

    red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
    dw = red_ffi(dw_partials.reshape(pb, d))

    dgate = dgate_view.reshape(orig_shape) if has_gate else None
    return dx_view.reshape(orig_shape), dgate, dw


_rms_norm_gated_core.defvjp(_rms_norm_gated_fwd, _rms_norm_gated_bwd)


def rms_norm_tilelang(
    x: jax.Array,
    weight: jax.Array | None = None,
    *,
    eps: float = 1e-6,
    scale_offset: float = 0.0,
    group_size: int | None = None,
    fp32_scale: bool = False,
    compute_dtype=None,
    output_dtype=None,
) -> jax.Array:
    """Execute fused ``RMSNorm`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang rms_norm requires both `tilelang` and `jax_tvm_ffi`.")
    d = int(x.shape[-1])
    gs = d if group_size is None else int(group_size)
    comp_dt = x.dtype if compute_dtype is None else jnp.dtype(compute_dtype)
    out_dt = x.dtype if output_dtype is None else jnp.dtype(output_dtype)
    return _rms_norm_core(
        x,
        weight,
        float(eps),
        float(scale_offset),
        gs,
        bool(fp32_scale),
        str(jnp.dtype(comp_dt)),
        str(jnp.dtype(out_dt)),
    )


def rms_norm_gated_tilelang(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    *,
    eps: float = 1e-6,
    activation: str = "silu",
    n_groups: int = 1,
    norm_before_gate: bool = False,
    rms_norm: bool = True,
) -> jax.Array:
    """Execute fused grouped ``RMSNormGated`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang rms_norm_gated requires both `tilelang` and `jax_tvm_ffi`.")
    return _rms_norm_gated_core(
        x,
        gate,
        weight,
        float(eps),
        str(activation),
        int(n_groups),
        bool(norm_before_gate),
        bool(rms_norm),
    )


__all__ = (
    "_SM100_SAFE_PASS_CONFIGS",
    "_get_dw_reduce_ffi",
    "_get_rms_bwd_ffi",
    "_get_rms_fwd_ffi",
    "_get_rms_gated_bwd_ffi",
    "_get_rms_gated_fwd_ffi",
    "rms_norm_gated_tilelang",
    "rms_norm_tilelang",
)
