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

from ._gated_vec_pure import (
    resolve_gated_pure_vec_mode,
    resolve_gated_pure_vec_row_blocks,
)
from ._kernel import (
    _gated_vec_width,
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
_FAST_MATH_COMPILE_FLAGS: tuple[str, ...] = (
    "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
    "--use_fast_math",
)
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
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_ALL_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


@functools.lru_cache(maxsize=1)
def _has_cute_sm100_rms() -> bool:
    """Return True when Blackwell SM100/SM103 CuTe DSL RMSNorm / RMSNormGated kernels are available."""
    try:
        from ..._cute.rms_norm import has_blackwell_cute_rms_norm_support

        return bool(has_blackwell_cute_rms_norm_support())
    except Exception:
        return False


def _use_cute_sm100_rms_norm(
    *,
    dim: int,
    group_size: int,
    x_dtype,
    w_dtype,
    other_dtype=None,
    compute_dtype=None,
) -> bool:
    """Return True when CuTe SM100 0/1-barrier ``RMSNorm`` fast path applies."""
    if not _has_cute_sm100_rms():
        return False
    if jnp.dtype(x_dtype) not in _LOW_PREC_DTYPES:
        return False
    if jnp.dtype(w_dtype) not in _ALL_PREC_DTYPES:
        return False
    if other_dtype is not None and jnp.dtype(other_dtype) not in _ALL_PREC_DTYPES:
        return False
    if compute_dtype is not None and jnp.dtype(compute_dtype) not in _ALL_PREC_DTYPES:
        return False
    from ..._cute.rms_norm import resolve_cute_rms_tiling

    ng = int(dim) // int(group_size)
    mode, _, _ = resolve_cute_rms_tiling(int(group_size), ng)
    return mode != "none"


def _use_cute_sm100_rms_norm_bwd(
    *,
    dim: int,
    group_size: int,
    x_dtype,
    w_dtype,
    dy_dtype,
) -> bool:
    """Return True when CuTe SM100 ``RMSNorm`` backward fast path applies (independent of Fwd)."""
    return _use_cute_sm100_rms_norm(
        dim=dim,
        group_size=group_size,
        x_dtype=x_dtype,
        w_dtype=w_dtype,
        other_dtype=dy_dtype,
    )


def _use_cute_sm100_rms_norm_gated(
    *,
    dim: int,
    n_groups: int,
    has_gate: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    dy_dtype=None,
) -> bool:
    """Return True when CuTe SM100 0/1-barrier ``RMSNormGated`` fast path applies.

    Measured on B300 (job 38672): CuTe SM100 wins ``1.10x-1.61x`` fwd and
    ``1.45x-1.47x`` bwd on grouped (``n_groups >= 2``) and large-group
    (``dim // n_groups >= 1024``) workloads, while W13 TileLang
    ``multi_row_pure`` wins on ungrouped small-head ``n_groups == 1, D <= 512``
    (Kimi-K3 / Qwen3.5 / Qwen4 ``D=128``). Route strictly to the winner.
    """
    if not _has_cute_sm100_rms():
        return False
    ng = int(n_groups)
    d = int(dim)
    if ng <= 0 or (d % ng) != 0:
        return False
    if ng == 1 and d <= 512:
        return False
    if jnp.dtype(x_dtype) not in _LOW_PREC_DTYPES:
        return False
    if has_gate and jnp.dtype(gate_dtype) not in _LOW_PREC_DTYPES:
        return False
    if jnp.dtype(w_dtype) not in _ALL_PREC_DTYPES:
        return False
    if dy_dtype is not None and jnp.dtype(dy_dtype) not in _ALL_PREC_DTYPES:
        return False
    from ..._cute.rms_norm import resolve_cute_rms_gated_tiling

    mode, _, _ = resolve_cute_rms_gated_tiling(d, ng)
    return mode != "none"


def _use_cute_sm100_rms_norm_gated_f32_128(
    *,
    dim: int,
    n_groups: int,
    has_gate: bool,
    activation: str,
    x_dtype,
    gate_dtype,
    w_dtype,
    dy_dtype=None,
) -> bool:
    """Return True when CuTe SM100 0-barrier ``FP32 D=128 NG=1`` ``RMSNormGated`` fast path applies.

    Directly targets **Kimi-K3** (20 KDA layers) where ``kda_chunk`` emits
    ``float32`` head outputs ``(..., 128)`` paired with ``bfloat16`` gates and
    previously fell through to legacy 1-warp ``rms_norm_gated_{fwd,bwd}_vec_reg``.
    """
    if not _has_cute_sm100_rms():
        return False
    if int(dim) != 128 or int(n_groups) != 1:
        return False
    if str(activation) not in ("silu", "sigmoid"):
        return False
    if jnp.dtype(x_dtype) != jnp.dtype(jnp.float32):
        return False
    if has_gate and jnp.dtype(gate_dtype) not in _ALL_PREC_DTYPES:
        return False
    if jnp.dtype(w_dtype) not in _ALL_PREC_DTYPES:
        return False
    return dy_dtype is None or jnp.dtype(dy_dtype) in _ALL_PREC_DTYPES


def _use_cute_sm100_dw_reduce(*, dim: int, w_dtype) -> bool:
    """Return True when CuTe SM100 single-wave ``DWPartials`` reducer applies."""
    return _has_cute_sm100_rms() and int(dim) >= 128 and (int(dim) % 4) == 0 and jnp.dtype(w_dtype) in _ALL_PREC_DTYPES


def _pass_configs_for_dtypes(*dtypes) -> dict[str, bool]:
    """Return SM100-safe pass configs (exact IEEE FP32 math, no TMA/warp-spec)."""
    _ = dtypes
    return _SM100_SAFE_PASS_CONFIGS


def _gated_compile_flags(x_dtype, gate_dtype, has_gate: bool) -> tuple[str, ...]:
    """Use fast SFU ``MUFU.EX2``/``MUFU.RCP`` for 16-bit gated norms; exact IEEE for fp32."""
    if jnp.dtype(x_dtype).itemsize <= 2 and ((not has_gate) or jnp.dtype(gate_dtype).itemsize <= 2):
        return _FAST_MATH_COMPILE_FLAGS
    return _DEFAULT_COMPILE_FLAGS


def _gated_kernel_tensor_shape(n: int, ng: int, g: int, vec: int) -> tuple[int, ...]:
    """Return zero-copy tensor shape matching the ``rms_norm_gated`` pure-vec or fallback kernel."""
    return _vec_shape(n, ng, g, vec)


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
    vec = _gated_vec_width(d, ng, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, gate_dtype)
    compile_flags = _gated_compile_flags(x_dtype, gate_dtype, bool(has_gate))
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
        out_shape = _gated_kernel_tensor_shape(n, ng, g, vec)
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
            compile_flags=compile_flags,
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
    vec = _gated_vec_width(d, ng, x_dtype, threads=threads)
    pass_configs = _pass_configs_for_dtypes(x_dtype, gate_dtype, dy_dtype)
    compile_flags = _gated_compile_flags(x_dtype, gate_dtype, bool(has_gate))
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
        dx_shape = _gated_kernel_tensor_shape(n, ng, g, vec)
        if has_gate:
            gate_out_shape = dx_shape
        else:
            gate_out_shape = _dummy_shape(len(dx_shape))
        dw_partials_shape = _gated_kernel_tensor_shape(pb, ng, g, vec)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dx_shape, x_dtype),
                jax.ShapeDtypeStruct(gate_out_shape, gate_dtype),
                jax.ShapeDtypeStruct(dw_partials_shape, jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=compile_flags,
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
    """Fused ``RMSNorm`` primal (does not emit ``Rstd`` in inference)."""
    orig_shape = x.shape
    d = int(x.shape[-1])
    n = int(x.size) // d
    g = int(group_size)
    has_weight = weight is not None
    w_dt = weight.dtype if has_weight else x.dtype
    comp_dt = jnp.dtype(compute_dtype_str)
    out_dt = jnp.dtype(output_dtype_str)
    if _use_cute_sm100_rms_norm(
        dim=d, group_size=g, x_dtype=x.dtype, w_dtype=w_dt, other_dtype=out_dt, compute_dtype=comp_dt
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_fwd_ffi

        x_2d = x.reshape(n, d)
        w_1d = weight.reshape(d) if has_weight else x_2d.reshape(-1)[:1]
        cute_ffi = get_cute_rms_norm_fwd_ffi(
            num_rows=n,
            dim=d,
            group_size=g,
            has_weight=has_weight,
            eps=float(eps),
            scale_offset=float(scale_offset),
            fp32_scale=bool(fp32_scale),
            x_dtype=x.dtype,
            w_dtype=w_1d.dtype,
            compute_dtype=comp_dt,
            out_dtype=out_dt,
            save_rstd=False,
        )
        out_2d, _ = cute_ffi(x_2d, w_1d)
        return out_2d.reshape(orig_shape)

    x_view, w_view, n, d, _, _, _, _, _ = _prepare_rms_inputs(x, weight, g)
    ffi = _get_rms_fwd_ffi(
        num_rows=n,
        dim=d,
        group_size=g,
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
    d = int(x.shape[-1])
    n = int(x.size) // d
    g = int(group_size)
    has_weight = weight is not None
    w_dt = weight.dtype if has_weight else x.dtype
    comp_dt = jnp.dtype(compute_dtype_str)
    out_dt = jnp.dtype(output_dtype_str)
    if _use_cute_sm100_rms_norm(
        dim=d, group_size=g, x_dtype=x.dtype, w_dtype=w_dt, other_dtype=out_dt, compute_dtype=comp_dt
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_fwd_ffi

        x_2d = x.reshape(n, d)
        w_1d = weight.reshape(d) if has_weight else x_2d.reshape(-1)[:1]
        cute_ffi = get_cute_rms_norm_fwd_ffi(
            num_rows=n,
            dim=d,
            group_size=g,
            has_weight=has_weight,
            eps=float(eps),
            scale_offset=float(scale_offset),
            fp32_scale=bool(fp32_scale),
            x_dtype=x.dtype,
            w_dtype=w_1d.dtype,
            compute_dtype=comp_dt,
            out_dtype=out_dt,
            save_rstd=True,
        )
        out_2d, rstd = cute_ffi(x_2d, w_1d)
        return out_2d.reshape(orig_shape), (x, weight, rstd)

    x_view, w_view, n, d, _, _, _, _, _ = _prepare_rms_inputs(x, weight, g)
    ffi = _get_rms_fwd_ffi(
        num_rows=n,
        dim=d,
        group_size=g,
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
    """Two-stage atomic-free backward for ``RMSNorm``."""
    _ = eps, fp32_scale, compute_dtype_str, output_dtype_str
    x, weight, rstd = residuals
    x, dy = lax.optimization_barrier((x, dy))

    orig_shape = x.shape
    d = int(x.shape[-1])
    n = int(x.size) // d
    g = int(group_size)
    has_weight = weight is not None
    w_dt = weight.dtype if has_weight else x.dtype
    dy_dt = dy.dtype if jnp.dtype(dy.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32

    if _use_cute_sm100_rms_norm_bwd(dim=d, group_size=g, x_dtype=x.dtype, w_dtype=w_dt, dy_dtype=dy_dt):
        from ..._cute.rms_norm import (
            get_cute_dw_reduce_ffi,
            get_cute_rms_norm_bwd_ffi,
            resolve_cute_rms_bwd_blocks,
        )

        x_2d = x.reshape(n, d)
        w_1d = weight.reshape(d) if has_weight else x_2d.reshape(-1)[:1]
        dy_2d = (dy if dy.dtype == dy_dt else dy.astype(dy_dt)).reshape(n, d)
        pb = resolve_cute_rms_bwd_blocks(n, d, g) if has_weight else 1
        bwd_ffi = get_cute_rms_norm_bwd_ffi(
            num_rows=n,
            num_blocks=pb,
            dim=d,
            group_size=g,
            has_weight=has_weight,
            scale_offset=float(scale_offset),
            x_dtype=x.dtype,
            w_dtype=w_1d.dtype,
            dy_dtype=dy_2d.dtype,
        )
        dx_2d, dw_partials = bwd_ffi(x_2d, w_1d, dy_2d, rstd)
        if not has_weight:
            return dx_2d.reshape(orig_shape), None
        if _use_cute_sm100_dw_reduce(dim=d, w_dtype=weight.dtype):
            red_ffi = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        else:
            red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        dw = red_ffi(dw_partials.reshape(pb, d))
        return dx_2d.reshape(orig_shape), dw

    x_view, w_view, n, d, ng, vec, pack_mode, pack_factor, pack_threads = _prepare_rms_inputs(x, weight, g)
    dy_view = dy.astype(dy_dt).reshape(_kernel_tensor_shape(n, ng, g, vec, pack_mode))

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

    if _use_cute_sm100_dw_reduce(dim=d, w_dtype=weight.dtype):
        from ..._cute.rms_norm import get_cute_dw_reduce_ffi

        red_ffi = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
    else:
        red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
    dw = red_ffi(dw_partials.reshape(pb, d))
    return dx_view.reshape(orig_shape), dw


_rms_norm_core.defvjp(_rms_norm_fwd, _rms_norm_bwd)


def _prepare_gated_inputs(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array,
    n_groups: int,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int, int, int, str, int, int, int]:
    """Build zero-copy kernel views for ``rms_norm_gated``."""
    d = int(x.shape[-1])
    n = int(x.size) // d
    ng = int(n_groups)
    g = d // ng
    vec = _gated_vec_width(d, ng, x.dtype)
    itemsize = int(jnp.dtype(x.dtype).itemsize)
    pure_mode, pure_factor, pure_bv, pure_ht = resolve_gated_pure_vec_mode(d, ng, vec, itemsize)
    if vec >= 2:
        gv = g // vec
        x_view = x.reshape(n, ng, gv, vec)
        g_view = gate.reshape(n, ng, gv, vec) if gate is not None else x_view[:1, :1, :1, :1]
        w_view = weight.reshape(ng, gv, vec)
    else:
        x_view = x.reshape(n, ng, g)
        g_view = gate.reshape(n, ng, g) if gate is not None else x_view[:1, :1, :1]
        w_view = weight.reshape(ng, g)
    return x_view, g_view, w_view, n, d, g, vec, pure_mode, pure_factor, pure_bv, pure_ht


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
    """Fused ``RMSNormGated`` primal (does not emit ``Rstd``/``Mean`` in inference)."""
    orig_shape = x.shape
    d = int(x.shape[-1])
    n = int(x.size) // d
    ng = int(n_groups)
    has_gate = gate is not None
    g_dt = gate.dtype if has_gate else x.dtype
    if _use_cute_sm100_rms_norm_gated_f32_128(
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        activation=activation,
        x_dtype=x.dtype,
        gate_dtype=g_dt,
        w_dtype=weight.dtype,
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_gated_f32_128_fwd_ffi

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        cute_ffi = get_cute_rms_norm_gated_f32_128_fwd_ffi(
            num_rows=n,
            has_gate=has_gate,
            eps=float(eps),
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            save_stats=False,
        )
        out_2d, _, _ = cute_ffi(x_2d, g_2d, w_1d)
        return out_2d.reshape(orig_shape)

    if _use_cute_sm100_rms_norm_gated(
        dim=d, n_groups=ng, has_gate=has_gate, x_dtype=x.dtype, gate_dtype=g_dt, w_dtype=weight.dtype
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_gated_fwd_ffi

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        cute_ffi = get_cute_rms_norm_gated_fwd_ffi(
            num_rows=n,
            dim=d,
            n_groups=ng,
            has_gate=has_gate,
            eps=float(eps),
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            x_dtype=x.dtype,
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            save_stats=False,
        )
        out_2d, _, _ = cute_ffi(x_2d, g_2d, w_1d)
        return out_2d.reshape(orig_shape)

    x_view, g_view, w_view, n, d, _, _, _, _, _, _ = _prepare_gated_inputs(x, gate, weight, ng)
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
    d = int(x.shape[-1])
    n = int(x.size) // d
    ng = int(n_groups)
    has_gate = gate is not None
    g_dt = gate.dtype if has_gate else x.dtype
    if _use_cute_sm100_rms_norm_gated_f32_128(
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        activation=activation,
        x_dtype=x.dtype,
        gate_dtype=g_dt,
        w_dtype=weight.dtype,
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_gated_f32_128_fwd_ffi

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        cute_ffi = get_cute_rms_norm_gated_f32_128_fwd_ffi(
            num_rows=n,
            has_gate=has_gate,
            eps=float(eps),
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            save_stats=True,
        )
        out_2d, rstd, mean_out = cute_ffi(x_2d, g_2d, w_1d)
        mean_res = None if rms_norm else mean_out
        return out_2d.reshape(orig_shape), (x, gate, weight, rstd, mean_res)

    if _use_cute_sm100_rms_norm_gated(
        dim=d, n_groups=ng, has_gate=has_gate, x_dtype=x.dtype, gate_dtype=g_dt, w_dtype=weight.dtype
    ):
        from ..._cute.rms_norm import get_cute_rms_norm_gated_fwd_ffi

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        cute_ffi = get_cute_rms_norm_gated_fwd_ffi(
            num_rows=n,
            dim=d,
            n_groups=ng,
            has_gate=has_gate,
            eps=float(eps),
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            x_dtype=x.dtype,
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            save_stats=True,
        )
        out_2d, rstd, mean_out = cute_ffi(x_2d, g_2d, w_1d)
        mean_res = None if rms_norm else mean_out
        return out_2d.reshape(orig_shape), (x, gate, weight, rstd, mean_res)

    x_view, g_view, w_view, n, d, _, _, _, _, _, _ = _prepare_gated_inputs(x, gate, weight, ng)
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
    """Two-stage atomic-free backward for ``RMSNormGated``."""
    _ = eps
    x, gate, weight, rstd, mean = residuals
    if gate is not None:
        x, gate, dy = lax.optimization_barrier((x, gate, dy))
    else:
        x, dy = lax.optimization_barrier((x, dy))

    orig_shape = x.shape
    d = int(x.shape[-1])
    n = int(x.size) // d
    ng = int(n_groups)
    has_gate = gate is not None
    g_dt = gate.dtype if has_gate else x.dtype
    dy_dt = dy.dtype if jnp.dtype(dy.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32
    mean_in = rstd[:1, :1] if (rms_norm or mean is None) else mean

    if _use_cute_sm100_rms_norm_gated_f32_128(
        dim=d,
        n_groups=ng,
        has_gate=has_gate,
        activation=activation,
        x_dtype=x.dtype,
        gate_dtype=g_dt,
        w_dtype=weight.dtype,
        dy_dtype=dy_dt,
    ):
        from ..._cute.rms_norm import (
            get_cute_dw_reduce_ffi,
            get_cute_rms_norm_gated_f32_128_bwd_ffi,
            resolve_cute_rms_gated_f32_128_bwd_blocks,
        )

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        dy_2d = (dy if dy.dtype == dy_dt else dy.astype(dy_dt)).reshape(n, d)
        pb = resolve_cute_rms_gated_f32_128_bwd_blocks(n)
        bwd_ffi = get_cute_rms_norm_gated_f32_128_bwd_ffi(
            num_rows=n,
            num_blocks=pb,
            has_gate=has_gate,
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            dy_dtype=dy_2d.dtype,
        )
        dx_2d, dgate_2d, dw_partials = bwd_ffi(x_2d, g_2d, w_1d, dy_2d, rstd, mean_in)
        if _use_cute_sm100_dw_reduce(dim=d, w_dtype=weight.dtype):
            red_ffi = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        else:
            red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        dw = red_ffi(dw_partials.reshape(pb, d))
        dgate = dgate_2d.reshape(orig_shape) if has_gate else None
        return dx_2d.reshape(orig_shape), dgate, dw

    if _use_cute_sm100_rms_norm_gated(
        dim=d, n_groups=ng, has_gate=has_gate, x_dtype=x.dtype, gate_dtype=g_dt, w_dtype=weight.dtype, dy_dtype=dy_dt
    ):
        from ..._cute.rms_norm import (
            get_cute_dw_reduce_ffi,
            get_cute_rms_norm_gated_bwd_ffi,
            resolve_cute_rms_gated_bwd_blocks,
        )

        x_2d = x.reshape(n, d)
        g_2d = gate.reshape(n, d) if has_gate else x_2d[:1, :1]
        w_1d = weight.reshape(d)
        dy_2d = (dy if dy.dtype == dy_dt else dy.astype(dy_dt)).reshape(n, d)
        pb = resolve_cute_rms_gated_bwd_blocks(n, d, ng)
        bwd_ffi = get_cute_rms_norm_gated_bwd_ffi(
            num_rows=n,
            num_blocks=pb,
            dim=d,
            n_groups=ng,
            has_gate=has_gate,
            activation=str(activation),
            norm_before_gate=bool(norm_before_gate),
            rms_norm=bool(rms_norm),
            x_dtype=x.dtype,
            gate_dtype=g_2d.dtype,
            w_dtype=weight.dtype,
            dy_dtype=dy_2d.dtype,
        )
        dx_2d, dgate_2d, dw_partials = bwd_ffi(x_2d, g_2d, w_1d, dy_2d, rstd, mean_in)
        if _use_cute_sm100_dw_reduce(dim=d, w_dtype=weight.dtype):
            red_ffi = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        else:
            red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
        dw = red_ffi(dw_partials.reshape(pb, d))
        dgate = dgate_2d.reshape(orig_shape) if has_gate else None
        return dx_2d.reshape(orig_shape), dgate, dw

    x_view, g_view, w_view, n, d, g, vec, pure_mode, pure_factor, pure_bv, pure_ht = _prepare_gated_inputs(
        x, gate, weight, ng
    )
    dy_view = dy.astype(dy_dt).reshape(_gated_kernel_tensor_shape(n, ng, g, vec))

    if pure_mode != "none":
        pb = resolve_gated_pure_vec_row_blocks(
            n,
            ng,
            pure_mode,
            pure_factor,
            pure_bv,
            pure_ht,
            norm_before_gate=bool(norm_before_gate),
        )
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

    if _use_cute_sm100_dw_reduce(dim=d, w_dtype=weight.dtype):
        from ..._cute.rms_norm import get_cute_dw_reduce_ffi

        red_ffi = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=weight.dtype)
    else:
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
