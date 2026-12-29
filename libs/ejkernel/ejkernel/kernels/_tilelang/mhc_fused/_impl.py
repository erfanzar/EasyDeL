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

"""JAX TVM-FFI glue and native ``custom_vjp`` for TileLang ``mhc_collapse`` & ``mhc_expand``."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.mhc_fused._xla_impl_fwd import resolve_hidden_size

from ._kernel import (
    BWD_GATES_NUM_CTAS,
    _pred_vec_layout,
    _reduce_vec_layout,
    _stream_vec_layout,
    make_mhc_collapse_apply_fwd_prim_func,
    make_mhc_collapse_bwd_dpre_prim_func,
    make_mhc_collapse_bwd_dx_prim_func,
    make_mhc_collapse_bwd_gates_prim_func,
    make_mhc_collapse_bwd_reduce_prim_func,
    make_mhc_collapse_gates_fwd_prim_func,
    make_mhc_collapse_project_prim_func,
    make_mhc_collapse_project_single_read_prim_func,
    make_mhc_expand_bwd_prim_func,
    make_mhc_expand_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--use_fast_math")
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SINGLE_READ_MIN_TOKENS = 64

_EXPAND_PRIM_CACHE: dict[tuple, object] = {}
_EXPAND_FFI_CACHE: dict[tuple, callable] = {}
_EXPAND_BWD_PRIM_CACHE: dict[tuple, object] = {}
_EXPAND_BWD_FFI_CACHE: dict[tuple, callable] = {}

_COLLAPSE_PROJ_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_PROJ_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_GATES_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_GATES_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_APPLY_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_APPLY_FFI_CACHE: dict[tuple, callable] = {}

_COLLAPSE_DPRE_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_DPRE_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_BWD_GATES_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_BWD_GATES_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_BWD_RED_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_BWD_RED_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_BWD_DX_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_BWD_DX_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_mhc_expand_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang ``mhc_expand`` forward FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _EXPAND_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _EXPAND_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_expand_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _EXPAND_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _EXPAND_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_expand_bwd_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang ``mhc_expand`` backward FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _pred_vec_layout(w_i, dtype, max_bv=128)
    use_vec = (bv > 0) and (1 <= hc_i <= 4)
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _EXPAND_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _EXPAND_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_expand_bwd_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _EXPAND_BWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        dx_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, w_i)
        do_shape = (n, wv, vec) if use_vec else (n, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dx_shape, dtype),
                jax.ShapeDtypeStruct(do_shape, dtype),
                jax.ShapeDtypeStruct((n, hc_i), jnp.float32),
                jax.ShapeDtypeStruct((n, hc_i, hc_i), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _EXPAND_BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_project_ffi(n_tokens: int, hc: int, width: int, x_dtype, fn_dtype, *, single_read: bool):
    """Return cached dynamic-``N`` TileLang Stage-1 ``mhc_collapse`` projection FFI."""
    hc_i, w_i = int(hc), int(width)
    mix = hc_i * (hc_i + 2)
    sr = bool(single_read)
    prim_key = (hc_i, w_i, str(jnp.dtype(x_dtype)), str(jnp.dtype(fn_dtype)), sr)
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_PROJ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_PROJ_PRIM_CACHE.get(prim_key)
        if prim is None:
            if sr:
                prim = make_mhc_collapse_project_single_read_prim_func(
                    hc=hc_i, width=w_i, x_dtype=x_dtype, fn_dtype=fn_dtype
                )
            else:
                prim = make_mhc_collapse_project_prim_func(hc=hc_i, width=w_i, x_dtype=x_dtype, fn_dtype=fn_dtype)
            _COLLAPSE_PROJ_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_tokens), mix + 1), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_PROJ_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_gates_fwd_ffi(
    n_tokens: int,
    hc: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    *,
    use_fast_exp: bool,
):
    """Return cached dynamic-``N`` TileLang Stage-2a 1-thread-per-token gates FFI."""
    hc_i = int(hc)
    fe = bool(use_fast_exp)
    prim_key = (hc_i, int(hidden_size), int(sinkhorn_iters), float(eps), float(rms_eps), fe)
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_GATES_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_GATES_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_gates_fwd_prim_func(
                hc=hc_i,
                hidden_size=int(hidden_size),
                sinkhorn_iters=int(sinkhorn_iters),
                eps=float(eps),
                rms_eps=float(rms_eps),
                use_fast_exp=fe,
            )
            _COLLAPSE_GATES_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, hc_i), jnp.float32),
                jax.ShapeDtypeStruct((n, hc_i), jnp.float32),
                jax.ShapeDtypeStruct((n, hc_i, hc_i), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_FAST_MATH_COMPILE_FLAGS if fe else _DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_GATES_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_apply_fwd_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang Stage-2b 128-bit collapse apply FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_APPLY_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_APPLY_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_apply_fwd_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _COLLAPSE_APPLY_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        col_shape = (n, wv, vec) if use_vec else (n, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(col_shape, dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_APPLY_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_bwd_dpre_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang Stage-B1 ``dPre`` FFI."""
    hc_i, w_i = int(hc), int(width)
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_DPRE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_DPRE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_bwd_dpre_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _COLLAPSE_DPRE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_tokens), hc_i), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_DPRE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_bwd_gates_ffi(
    n_tokens: int,
    hc: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    num_ctas: int = BWD_GATES_NUM_CTAS,
):
    """Return cached dynamic-``N`` TileLang Stage-B2 RMS+gates+Sinkhorn backward FFI."""
    hc_i = int(hc)
    mix = hc_i * (hc_i + 2)
    c = int(num_ctas)
    prim_key = (hc_i, int(hidden_size), int(sinkhorn_iters), float(eps), float(rms_eps), c)
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_BWD_GATES_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_BWD_GATES_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_bwd_gates_prim_func(
                hc=hc_i,
                hidden_size=int(hidden_size),
                sinkhorn_iters=int(sinkhorn_iters),
                eps=float(eps),
                rms_eps=float(rms_eps),
                num_ctas=c,
            )
            _COLLAPSE_BWD_GATES_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, mix + 1), jnp.float32),
                jax.ShapeDtypeStruct((c, mix), jnp.float32),
                jax.ShapeDtypeStruct((c, 3), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_BWD_GATES_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_bwd_reduce_ffi(hc: int, num_ctas: int = BWD_GATES_NUM_CTAS):
    """Return cached Stage-B2b 1-CTA reducer FFI for ``dBase`` & ``dScale``."""
    hc_i = int(hc)
    mix = hc_i * (hc_i + 2)
    c = int(num_ctas)
    prim_key = (hc_i, c)
    with _LOCK:
        cached = _COLLAPSE_BWD_RED_FFI_CACHE.get(prim_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_BWD_RED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_bwd_reduce_prim_func(hc=hc_i, num_ctas=c)
            _COLLAPSE_BWD_RED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((mix,), jnp.float32),
                jax.ShapeDtypeStruct((3,), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_BWD_RED_FFI_CACHE[prim_key] = ffi
        return ffi


def _get_mhc_collapse_bwd_dx_ffi(n_tokens: int, hc: int, width: int, x_dtype, fn_dtype):
    """Return cached dynamic-``N`` TileLang Stage-B3 fused ``dX`` FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _pred_vec_layout(w_i, x_dtype, fn_dtype, max_bv=128)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(x_dtype)), str(jnp.dtype(fn_dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_BWD_DX_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_BWD_DX_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_bwd_dx_prim_func(hc=hc_i, width=w_i, x_dtype=x_dtype, fn_dtype=fn_dtype)
            _COLLAPSE_BWD_DX_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        dx_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(dx_shape, x_dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_BWD_DX_FFI_CACHE[call_key] = ffi
        return ffi


@jax.custom_vjp
def _mhc_expand_core(x: jax.Array, out: jax.Array, post: jax.Array, comb: jax.Array) -> jax.Array:
    """Run single-launch 128-bit TileLang ``mhc_expand`` with native single-launch TileLang backward."""
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    dtype = x.dtype
    out_c = out.astype(dtype) if out.dtype != dtype else out
    post_f32 = post.astype(jnp.float32) if post.dtype != jnp.float32 else post
    comb_f32 = comb.astype(jnp.float32) if comb.dtype != jnp.float32 else comb

    vec, wv, bv = _stream_vec_layout(width, hc, dtype)
    if bv > 0:
        x_view = x.reshape(n_tokens, hc, wv, vec)
        o_view = out_c.reshape(n_tokens, wv, vec)
    else:
        x_view = x.reshape(n_tokens, hc, width)
        o_view = out_c.reshape(n_tokens, width)

    ffi = _get_mhc_expand_ffi(n_tokens, hc, width, dtype)
    new_x = ffi(x_view, o_view, post_f32.reshape(n_tokens, hc), comb_f32.reshape(n_tokens, hc, hc))
    return new_x.reshape(batch, seq, hc, width)


def _mhc_expand_fwd(x: jax.Array, out: jax.Array, post: jax.Array, comb: jax.Array):
    return _mhc_expand_core(x, out, post, comb), (x, out, post, comb)


def _mhc_expand_bwd(residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g: jax.Array):
    x, out, post, comb = residuals
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    dtype = x.dtype
    out_c = out.astype(dtype) if out.dtype != dtype else out
    g_c = g.astype(dtype) if g.dtype != dtype else g
    post_f32 = post.astype(jnp.float32) if post.dtype != jnp.float32 else post
    comb_f32 = comb.astype(jnp.float32) if comb.dtype != jnp.float32 else comb

    vec, wv, bv = _pred_vec_layout(width, dtype, max_bv=128)
    use_vec = (bv > 0) and (1 <= hc <= 4)
    if use_vec:
        x_view = x.reshape(n_tokens, hc, wv, vec)
        o_view = out_c.reshape(n_tokens, wv, vec)
        g_view = g_c.reshape(n_tokens, hc, wv, vec)
    else:
        x_view = x.reshape(n_tokens, hc, width)
        o_view = out_c.reshape(n_tokens, width)
        g_view = g_c.reshape(n_tokens, hc, width)

    bwd_ffi = _get_mhc_expand_bwd_ffi(n_tokens, hc, width, dtype)
    dx, dout, dpost, dcomb = bwd_ffi(
        x_view,
        o_view,
        post_f32.reshape(n_tokens, hc),
        comb_f32.reshape(n_tokens, hc, hc),
        g_view,
    )
    return (
        dx.reshape(batch, seq, hc, width),
        dout.reshape(batch, seq, width).astype(out.dtype),
        dpost.reshape(batch, seq, hc).astype(post.dtype),
        dcomb.reshape(batch, seq, hc, hc).astype(comb.dtype),
    )


_mhc_expand_core.defvjp(_mhc_expand_fwd, _mhc_expand_bwd)


def _mhc_collapse_run_fwd(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array, jax.Array]:
    """Shared forward execution returning ``((post, comb, collapsed), stats, pre)``."""
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    mix = hc * (hc + 2)
    full_hidden = resolve_hidden_size(width, hidden_size, axis_name)
    base_f32 = base.astype(jnp.float32) if base.dtype != jnp.float32 else base
    scale_f32 = scale.astype(jnp.float32) if scale.dtype != jnp.float32 else scale

    k = hc * width
    p_vec_sr, kv_sr, p_bv_sr = _pred_vec_layout(k, x.dtype, fn.dtype, max_bv=128)
    use_single_read = (n_tokens >= _SINGLE_READ_MIN_TOKENS) and (1 <= hc <= 4) and (p_bv_sr > 0)
    if use_single_read:
        x_proj = x.reshape(n_tokens, kv_sr, p_vec_sr)
        fn_proj = fn.reshape(mix, kv_sr, p_vec_sr)
    else:
        p_vec, kv, p_bv = _reduce_vec_layout(k, x.dtype, fn.dtype)
        if p_bv > 0:
            x_proj = x.reshape(n_tokens, kv, p_vec)
            fn_proj = fn.reshape(mix, kv, p_vec)
        else:
            x_proj = x.reshape(n_tokens, k)
            fn_proj = fn.reshape(mix, k)

    proj_ffi = _get_mhc_collapse_project_ffi(n_tokens, hc, width, x.dtype, fn.dtype, single_read=use_single_read)
    stats = proj_ffi(x_proj, fn_proj)
    if axis_name is not None:
        stats = jax.lax.psum(stats, axis_name)

    use_fast_exp = jnp.dtype(x.dtype) in _LOW_PREC_DTYPES
    gates_ffi = _get_mhc_collapse_gates_fwd_ffi(
        n_tokens,
        hc,
        full_hidden,
        int(sinkhorn_iters),
        float(eps),
        float(rms_eps),
        use_fast_exp=use_fast_exp,
    )
    pre, post, comb = gates_ffi(stats, base_f32, scale_f32)

    r_vec, r_wv, r_bv = _stream_vec_layout(width, hc, x.dtype)
    x_read = x.reshape(n_tokens, hc, r_wv, r_vec) if r_bv > 0 else x.reshape(n_tokens, hc, width)
    apply_ffi = _get_mhc_collapse_apply_fwd_ffi(n_tokens, hc, width, x.dtype)
    collapsed = apply_ffi(pre, x_read)
    outs = (post.reshape(batch, seq, hc), comb.reshape(batch, seq, hc, hc), collapsed.reshape(batch, seq, width))
    return outs, stats, pre


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _mhc_collapse_core(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused 128-bit TileLang ``mhc_collapse`` with native TileLang backward VJP."""
    outs, _, _ = _mhc_collapse_run_fwd(x, fn, base, scale, hidden_size, sinkhorn_iters, eps, rms_eps, axis_name)
    return outs


def _mhc_collapse_fwd(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
):
    outs, stats, pre = _mhc_collapse_run_fwd(x, fn, base, scale, hidden_size, sinkhorn_iters, eps, rms_eps, axis_name)
    return outs, (x, fn, base, scale, stats, pre)


def _mhc_collapse_bwd(
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    g: tuple[jax.Array, jax.Array, jax.Array],
):
    x, fn, base, scale, stats, pre = residuals
    g_post, g_comb, g_col = g
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    mix = hc * (hc + 2)
    full_hidden = resolve_hidden_size(width, hidden_size, axis_name)

    base_f32 = base.astype(jnp.float32) if base.dtype != jnp.float32 else base
    scale_f32 = scale.astype(jnp.float32) if scale.dtype != jnp.float32 else scale
    g_col_x = g_col.astype(x.dtype) if g_col.dtype != x.dtype else g_col

    # Stage B1: dPre[t, h] = <g_col[t], X[t, h]> (partial over hidden shard).
    d_vec, d_wv, d_bv = _pred_vec_layout(width, x.dtype, max_bv=128)
    if d_bv > 0:
        x_dpre = x.reshape(n_tokens, hc, d_wv, d_vec)
        gc_dpre = g_col_x.reshape(n_tokens, d_wv, d_vec)
    else:
        x_dpre = x.reshape(n_tokens, hc, width)
        gc_dpre = g_col_x.reshape(n_tokens, width)
    dpre_ffi = _get_mhc_collapse_bwd_dpre_ffi(n_tokens, hc, width, x.dtype)
    d_pre = dpre_ffi(x_dpre, gc_dpre)

    # Stage B2: Exact RMS + gates + Sinkhorn backward -> dStats, dBase, dScale.
    gates_bwd_ffi = _get_mhc_collapse_bwd_gates_ffi(
        n_tokens, hc, full_hidden, int(sinkhorn_iters), float(eps), float(rms_eps), BWD_GATES_NUM_CTAS
    )
    red_ffi = _get_mhc_collapse_bwd_reduce_ffi(hc, BWD_GATES_NUM_CTAS)
    d_stats, p_base, p_scale = gates_bwd_ffi(
        stats,
        base_f32,
        scale_f32,
        d_pre,
        g_post.astype(jnp.float32).reshape(n_tokens, hc),
        g_comb.astype(jnp.float32).reshape(n_tokens, hc, hc),
    )
    d_base, d_scale = red_ffi(p_base, p_scale)
    if axis_name is not None:
        d_stats = jax.lax.psum(d_stats, axis_name)

    # Stage B3: Fused 128-bit dX + cuBLAS Tensor-Core dFn.
    dx_vec, dx_wv, dx_bv = _pred_vec_layout(width, x.dtype, fn.dtype, max_bv=128)
    if dx_bv > 0:
        x_dx = x.reshape(n_tokens, hc, dx_wv, dx_vec)
        fn_dx = fn.reshape(mix, hc, dx_wv, dx_vec)
        gc_dx = g_col_x.reshape(n_tokens, dx_wv, dx_vec)
    else:
        x_dx = x.reshape(n_tokens, hc, width)
        fn_dx = fn.reshape(mix, hc, width)
        gc_dx = g_col_x.reshape(n_tokens, width)
    dx_ffi = _get_mhc_collapse_bwd_dx_ffi(n_tokens, hc, width, x.dtype, fn.dtype)
    d_x = dx_ffi(x_dx, fn_dx, pre, gc_dx, d_stats)

    d_mixp = d_stats[:, :mix]
    compute_dt = jnp.result_type(x.dtype, fn.dtype)
    d_fn_f32 = jax.lax.dot_general(
        d_mixp.astype(compute_dt),
        x.reshape(n_tokens, hc, width).astype(compute_dt),
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.HIGHEST if compute_dt == jnp.float32 else None,
    )
    return (
        d_x.reshape(batch, seq, hc, width),
        d_fn_f32.astype(fn.dtype),
        d_base.astype(base.dtype),
        d_scale.astype(scale.dtype),
    )


_mhc_collapse_core.defvjp(_mhc_collapse_fwd, _mhc_collapse_bwd)


def mhc_expand_tilelang(
    x: jax.Array,
    out: jax.Array,
    post: jax.Array,
    comb: jax.Array,
) -> jax.Array:
    """Execute ``mhc_expand`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_expand requires both `tilelang` and `jax_tvm_ffi`.")
    return _mhc_expand_core(x, out, post, comb)


def mhc_collapse_tilelang(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    *,
    hidden_size: int | None = None,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    rms_eps: float = 1e-6,
    axis_name: str | tuple[str, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute ``mhc_collapse`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_collapse requires both `tilelang` and `jax_tvm_ffi`.")
    return _mhc_collapse_core(
        x,
        fn,
        base,
        scale,
        hidden_size,
        int(sinkhorn_iters),
        float(eps),
        float(rms_eps),
        axis_name,
    )


__all__ = (
    "_get_mhc_collapse_apply_fwd_ffi",
    "_get_mhc_collapse_bwd_dpre_ffi",
    "_get_mhc_collapse_bwd_dx_ffi",
    "_get_mhc_collapse_bwd_gates_ffi",
    "_get_mhc_collapse_bwd_reduce_ffi",
    "_get_mhc_collapse_gates_fwd_ffi",
    "_get_mhc_collapse_project_ffi",
    "_get_mhc_expand_bwd_ffi",
    "_get_mhc_expand_ffi",
    "mhc_collapse_tilelang",
    "mhc_expand_tilelang",
)
