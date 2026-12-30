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

"""JAX TVM-FFI dispatch, Blackwell occupancy heuristics, and caches for TileLang MoE row gathers."""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    can_vectorize_hidden,
    make_moe_row_gather_dot_gen_prim_func,
    make_moe_row_gather_dot_vec_prim_func,
    make_moe_row_gather_gen_prim_func,
    make_moe_row_gather_sum_gen_prim_func,
    make_moe_row_gather_sum_vec_prim_func,
    make_moe_row_gather_vec_prim_func,
    vec_width_for_dtype,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SUPPORTED_FLOAT_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_SUPPORTED_GATHER_OUT_DTYPES = frozenset(
    {jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32), jnp.dtype(jnp.int8)}
)

_GATHER_PRIM_CACHE: dict[tuple, object] = {}
_GATHER_CACHE: dict[tuple, callable] = {}
_GATHER_DOT_PRIM_CACHE: dict[tuple, object] = {}
_GATHER_DOT_CACHE: dict[tuple, callable] = {}
_GATHER_SUM_PRIM_CACHE: dict[tuple, object] = {}
_GATHER_SUM_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _select_full_row_vec_tiles(hv: int, *, max_tiles: int = 4) -> tuple[int, int]:
    """Choose strictly 4-SMSP-balanced ``(block_v, tiles_per_cta)`` covering full ``hv``.

    Maps every production hidden width up to ``HV <= 1024`` (``H <= 8192`` bf16 /
    ``H <= 4096`` fp32, when ``max_tiles=4``) or ``HV <= 768`` (``H <= 6144`` bf16,
    when ``max_tiles=3``) into ``H_TILES = 1`` CTA using strictly power-of-two
    ``block_v in {32, 64, 128, 256}`` (4 or 8 warps = 1 or 2 warps per Blackwell
    SMSP, avoiding 5-warp ``160`` and 6-warp ``192`` SMSP imbalance):

    * ``HV <= 256`` (Qwen4-MoE / Qwen3.5 ``H=2048``): ``(128, 2)`` (4 warps, 100% active)
    * ``256 < HV <= 384`` (Kimi-K3 ``H=2304``, Qwen4-Exp ``H=2560/3072``, Nemotron 3.5 ``H=2688``):
      ``(128, 3)`` (4 warps = 1 warp/SMSP, paired 2-row 6-load MLP)
    * ``384 < HV <= 512`` (``H=4096``): ``(256, 2)`` (8 warps = 2 warps/SMSP)
    * ``512 < HV <= 768`` (``H=5120/6144``): ``(256, 3)``
    * ``HV > 768`` (``H=8192``): ``(256, 4)``
    """
    if hv <= 32:
        return 32, 1
    if hv <= 64:
        return 64, 1
    if hv <= 128:
        return 128, 1
    if hv <= 256:
        return 128, 2
    if hv <= 384 and max_tiles >= 3:
        return 128, 3
    if hv <= 512:
        return 256, 2
    if hv <= 768 or max_tiles <= 3:
        return 256, 3
    return 256, 4


def _select_gather_vec_config(rows: int, hv: int, *, direct_copy: bool = False) -> tuple[int, int, int]:
    """Choose ``(block_v, rows_per_cta, tiles_per_cta)`` for 128-bit vectorized ``moe_row_gather``.

    * ``rows <= 1024`` (small B300 decode ``B=1..128``): ``tiles_per_cta=1``,
      ``rows_per_cta=1``, ``block_v in {32, 64}`` so ``rows * H_TILES``
      saturates all 148 SMs.
    * ``1024 < rows <= 16384`` (prefill / medium batches): full-row CTA
      (``H_TILES=1`` for ``hv <= 1024``) with ``rows_per_cta=2``.
    * ``rows > 16384`` (131K training batches): full-row CTA with
      ``rows_per_cta=8`` on the large direct-copy path (``rows > 65536``,
      halving CTA launch count while keeping >=220 CTAs/SM across 148 SMs) and
      ``rows_per_cta=4`` otherwise.
    """
    if rows <= 1024:
        rpc = 1
        tiles_64 = (hv + 63) // 64
        if hv >= 64 and rows * tiles_64 >= 592:
            bv = 64
        else:
            bv = 32
        return bv, rpc, 1
    if direct_copy and rows > 65536:
        rpc = 8
    elif rows <= 16384:
        rpc = 2
    else:
        rpc = 4
    bv, ht = _select_full_row_vec_tiles(hv, max_tiles=4)
    return bv, rpc, ht


def _select_gather_dot_vec_config(rows: int, hv: int) -> tuple[int, int, int]:
    """Choose ``(block_v, rows_per_cta, tiles_per_cta)`` for 128-bit fused gather + row dot.

    For ``hv <= 1024`` (covering all production models up to ``H = 8192`` bf16 /
    ``H = 4096`` fp32), uses strictly 4-SMSP-balanced single-pass full-row
    ``T.vectorized`` CTAs (``tiles_per_cta in {1, 2, 3, 4}``, ``block_v in {32, 64, 128, 256}``)
    with ``rows_per_cta <= block_v // 32`` so all ``rows_per_cta`` rows share
    one 2-barrier warp-strided SMEM dot reduction (4x fewer CTA barriers than
    the legacy binary tree). For ``hv > 1024``, uses ``tiles_per_cta = 0``
    (streaming 1-row-per-CTA path).
    """
    if hv <= 1024:
        bv, ht = _select_full_row_vec_tiles(hv, max_tiles=4)
        num_warps = max(1, bv // 32)
        rpc = min(4, num_warps) if rows > 32768 else 1
        return bv, rpc, ht
    return 256, 1, 0


def _select_gather_sum_vec_config(tokens: int, hv: int, *, k: int = 8) -> tuple[int, int, int]:
    """Choose ``(block_v, rows_per_cta, tiles_per_cta)`` for 128-bit vectorized ``moe_row_gather_sum``.

    * ``tokens <= 64`` (small decode ``B=1..64``): ``block_v=32, rpc=1, tpc=1``
      (1 warp, ``BH=256`` bf16) so ``tokens * H_TILES`` saturates all 148 B300 SMs.
    * ``64 < tokens <= 512`` (``B=128..512`` decode): ``block_v=64`` (2 warps),
      ``rpc=1, tpc=1``.
    * ``tokens > 512`` and ``k >= 4`` (training/prefill quad-K gather-sum, both
      ``skip_negative=False`` and ``skip_negative=True``):
      uses ``tiles_per_cta = 1`` with strictly 4-SMSP-balanced power-of-two
      ``block_v in {128, 256}`` (``H=2048 -> BV=256, H_TILES=1`` cutting index/weight
      loads in half; ``H=2304..3072 -> BV=128, H_TILES=3`` with 1 warp/SMSP and
      75-100% active warps; ``H >= 4096 -> BV=256``) and ``rpc = 4``. Keeping
      ``HT = 1`` holds registers to ~40/thread (75-100% SM100 occupancy) while
      issuing 4 back-to-back ``LDG.E.128`` loads per quad.
    * ``k == 1`` EP pack/gather: full-row ``HT <= 3`` with ``rpc = 8`` for ``tokens > 65536``.
    """
    if tokens <= 64:
        return 32, 1, 1
    if tokens <= 512:
        bv = 64 if hv >= 64 else 32
        return bv, 1, 1
    if int(k) >= 4:
        if hv <= 32:
            return 32, 2, 1
        if hv <= 64:
            return 64, 2, 1
        if hv <= 128:
            return 128, 4, 1
        if hv <= 256:
            return 256, 4, 1
        if hv <= 384:
            return 128, 4, 1
        return 256, 4, 1
    if int(k) == 1 and tokens > 65536:
        rpc = 8
    elif tokens <= 8192:
        rpc = 2
    else:
        rpc = 4
    if hv > 768:
        return 256, rpc, 2
    bv, ht = _select_full_row_vec_tiles(hv, max_tiles=3)
    return bv, rpc, ht


def _get_gather_ffi(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
    use_vec: bool,
    skip_negative: bool = False,
):
    """Build or retrieve the cached TileLang ``moe_row_gather`` (no dot) FFI callable."""
    if use_vec:
        vec = vec_width_for_dtype(x_dtype)
        hv = hidden // vec
        direct_copy = (not has_scale) and (jnp.dtype(out_dtype) == jnp.dtype(x_dtype))
        block_dim, rpc, tiles_per_cta = _select_gather_vec_config(rows, hv, direct_copy=direct_copy)
        out_spec = jax.ShapeDtypeStruct((rows, hv, vec), out_dtype)
    else:
        block_dim = 128 if hidden >= 128 else (64 if hidden >= 64 else 32)
        rpc = 4 if rows > 16384 else (2 if rows > 1024 else 1)
        tiles_per_cta = 1
        out_spec = jax.ShapeDtypeStruct((rows, hidden), out_dtype)

    prim_key = (
        int(hidden),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(has_scale),
        bool(has_valid_rows),
        bool(skip_negative),
        bool(use_vec),
        int(block_dim),
        int(rpc),
        int(tiles_per_cta),
    )
    call_key = (prim_key, int(rows))
    with _LOCK:
        cached = _GATHER_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GATHER_PRIM_CACHE.get(prim_key)
        if prim is None:
            if use_vec:
                prim = make_moe_row_gather_vec_prim_func(
                    src_rows=src_rows,
                    rows=rows,
                    hidden=hidden,
                    x_dtype=x_dtype,
                    out_dtype=out_dtype,
                    has_scale=has_scale,
                    has_valid_rows=has_valid_rows,
                    skip_negative=skip_negative,
                    block_v=block_dim,
                    rows_per_cta=rpc,
                    tiles_per_cta=tiles_per_cta,
                )
            else:
                prim = make_moe_row_gather_gen_prim_func(
                    src_rows=src_rows,
                    rows=rows,
                    hidden=hidden,
                    x_dtype=x_dtype,
                    out_dtype=out_dtype,
                    has_scale=has_scale,
                    has_valid_rows=has_valid_rows,
                    skip_negative=skip_negative,
                    block_h=block_dim,
                    rows_per_cta=rpc,
                )
            _GATHER_PRIM_CACHE[prim_key] = prim

        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GATHER_CACHE[call_key] = ffi
        return ffi


def _get_gather_dot_ffi(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    dot_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
    use_vec: bool,
    skip_negative: bool = False,
):
    """Build or retrieve the cached TileLang ``moe_row_gather`` (with fused dot) FFI callable."""
    if use_vec:
        vec = vec_width_for_dtype(x_dtype)
        hv = hidden // vec
        bv, rpc, tiles_per_cta = _select_gather_dot_vec_config(rows, hv)
        out_spec = (
            jax.ShapeDtypeStruct((rows, hv, vec), out_dtype),
            jax.ShapeDtypeStruct((rows,), jnp.float32),
        )
    else:
        bv, rpc, tiles_per_cta = 0, 1, 0
        out_spec = (
            jax.ShapeDtypeStruct((rows, hidden), out_dtype),
            jax.ShapeDtypeStruct((rows,), jnp.float32),
        )

    prim_key = (
        int(hidden),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(dot_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(has_scale),
        bool(has_valid_rows),
        bool(skip_negative),
        bool(use_vec),
        int(bv),
        int(rpc),
        int(tiles_per_cta),
    )
    call_key = (prim_key, int(rows))
    with _LOCK:
        cached = _GATHER_DOT_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GATHER_DOT_PRIM_CACHE.get(prim_key)
        if prim is None:
            if use_vec:
                prim = make_moe_row_gather_dot_vec_prim_func(
                    src_rows=src_rows,
                    rows=rows,
                    hidden=hidden,
                    x_dtype=x_dtype,
                    dot_dtype=dot_dtype,
                    out_dtype=out_dtype,
                    has_scale=has_scale,
                    has_valid_rows=has_valid_rows,
                    skip_negative=skip_negative,
                    block_v=bv,
                    rows_per_cta=rpc,
                    tiles_per_cta=tiles_per_cta,
                )
            else:
                prim = make_moe_row_gather_dot_gen_prim_func(
                    src_rows=src_rows,
                    rows=rows,
                    hidden=hidden,
                    x_dtype=x_dtype,
                    dot_dtype=dot_dtype,
                    out_dtype=out_dtype,
                    has_scale=has_scale,
                    has_valid_rows=has_valid_rows,
                    skip_negative=skip_negative,
                )
            _GATHER_DOT_PRIM_CACHE[prim_key] = prim

        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GATHER_DOT_CACHE[call_key] = ffi
        return ffi


def _get_gather_sum_ffi(
    *,
    src_rows: int,
    tokens: int,
    k: int,
    hidden: int,
    y_dtype,
    w_dtype,
    out_dtype,
    skip_negative: bool,
    use_vec: bool,
):
    """Build or retrieve the cached TileLang ``moe_row_gather_sum`` FFI callable."""
    if use_vec:
        vec = vec_width_for_dtype(y_dtype)
        hv = hidden // vec
        block_dim, rpc, tiles_per_cta = _select_gather_sum_vec_config(tokens, hv, k=k)
        out_spec = jax.ShapeDtypeStruct((tokens, hv, vec), out_dtype)
    else:
        block_dim = 64 if tokens <= 512 else 128
        if hidden < block_dim:
            block_dim = 64 if hidden >= 64 else 32
        rpc = 4 if tokens > 8192 else (2 if tokens > 512 else 1)
        tiles_per_cta = 1
        out_spec = jax.ShapeDtypeStruct((tokens, hidden), out_dtype)

    prim_key = (
        int(k),
        int(hidden),
        str(jnp.dtype(y_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(skip_negative),
        bool(use_vec),
        int(block_dim),
        int(rpc),
        int(tiles_per_cta),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _GATHER_SUM_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GATHER_SUM_PRIM_CACHE.get(prim_key)
        if prim is None:
            if use_vec:
                prim = make_moe_row_gather_sum_vec_prim_func(
                    src_rows=src_rows,
                    tokens=tokens,
                    k=k,
                    hidden=hidden,
                    y_dtype=y_dtype,
                    w_dtype=w_dtype,
                    out_dtype=out_dtype,
                    skip_negative=skip_negative,
                    block_v=block_dim,
                    rows_per_cta=rpc,
                    tiles_per_cta=tiles_per_cta,
                )
            else:
                prim = make_moe_row_gather_sum_gen_prim_func(
                    src_rows=src_rows,
                    tokens=tokens,
                    k=k,
                    hidden=hidden,
                    y_dtype=y_dtype,
                    w_dtype=w_dtype,
                    out_dtype=out_dtype,
                    skip_negative=skip_negative,
                    block_h=block_dim,
                    rows_per_cta=rpc,
                )
            _GATHER_SUM_PRIM_CACHE[prim_key] = prim

        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GATHER_SUM_CACHE[call_key] = ffi
        return ffi


def moe_row_gather_tilelang(
    x: Array,
    indices: Array,
    scale: Array | None = None,
    dot_with: Array | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    valid_rows: Array | None = None,
    skip_negative: bool = False,
) -> tuple[Array, Array | None]:
    """Execute ``moe_row_gather`` on NVIDIA GPU via one fused TileLang kernel."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for moe_row_gather.")

    if x.ndim < 2:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather expects rank >= 2 source, got shape {tuple(x.shape)}.")
    if indices.ndim != 1:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather expects 1-D indices, got shape {tuple(indices.shape)}.")

    x_dt = jnp.dtype(x.dtype)
    if x_dt not in _SUPPORTED_FLOAT_DTYPES:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather supports float16/bfloat16/float32 inputs, got {x.dtype}.")

    resolved_out_dtype = x_dt if out_dtype is None else jnp.dtype(out_dtype)
    if resolved_out_dtype not in _SUPPORTED_GATHER_OUT_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang moe_row_gather supports float16/bfloat16/float32/int8 out_dtype, got {resolved_out_dtype}."
        )

    src_rows = int(x.shape[0])
    trailing_shape = tuple(int(d) for d in x.shape[1:])
    hidden = math.prod(trailing_shape)
    rows = int(indices.shape[0])

    if src_rows <= 0 or hidden <= 0:
        raise EjkernelRuntimeError(
            f"tile-lang moe_row_gather requires positive src_rows and hidden, got shape {tuple(x.shape)}."
        )

    if scale is not None:
        if tuple(int(d) for d in scale.shape) != (rows,):
            raise EjkernelRuntimeError(f"scale shape {tuple(scale.shape)} != ({rows},).")
        if jnp.dtype(scale.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            raise EjkernelRuntimeError(
                f"tile-lang moe_row_gather supports float16/bfloat16/float32 scale, got {scale.dtype}."
            )

    if dot_with is not None:
        expected_dot_shape = (rows, *trailing_shape)
        if tuple(int(d) for d in dot_with.shape) != expected_dot_shape:
            raise EjkernelRuntimeError(f"dot_with shape {tuple(dot_with.shape)} != {expected_dot_shape}.")
        if jnp.dtype(dot_with.dtype) not in _SUPPORTED_FLOAT_DTYPES:
            raise EjkernelRuntimeError(
                f"tile-lang moe_row_gather supports float16/bfloat16/float32 dot_with, got {dot_with.dtype}."
            )

    if rows == 0:
        empty_out = jnp.empty((0, *trailing_shape), dtype=resolved_out_dtype)
        empty_dot = jnp.empty((0,), dtype=jnp.float32) if dot_with is not None else None
        return empty_out, empty_dot

    idx_i32 = indices if indices.dtype == jnp.int32 else indices.astype(jnp.int32)
    has_scale = scale is not None
    if has_scale:
        assert scale is not None
        scale_f32 = scale if scale.dtype == jnp.float32 else scale.astype(jnp.float32)
    else:
        scale_f32 = jnp.empty((1,), dtype=jnp.float32)

    has_valid_rows = valid_rows is not None
    if has_valid_rows:
        vr_i32 = jnp.asarray(valid_rows, dtype=jnp.int32).reshape((1,))
    else:
        vr_i32 = jnp.empty((1,), dtype=jnp.int32)

    use_vec = can_vectorize_hidden(hidden, x_dt)
    if use_vec:
        vec = vec_width_for_dtype(x_dt)
        hv = hidden // vec
        x_in = x.reshape((src_rows, hv, vec))
    else:
        x_in = x.reshape((src_rows, hidden))

    if dot_with is not None:
        dw_in = dot_with.reshape((rows, hv, vec)) if use_vec else dot_with.reshape((rows, hidden))
        ffi = _get_gather_dot_ffi(
            src_rows=src_rows,
            rows=rows,
            hidden=hidden,
            x_dtype=x_dt,
            dot_dtype=dot_with.dtype,
            out_dtype=resolved_out_dtype,
            has_scale=has_scale,
            has_valid_rows=has_valid_rows,
            skip_negative=bool(skip_negative),
            use_vec=use_vec,
        )
        out_raw, dot_out = ffi(x_in, idx_i32, scale_f32, dw_in, vr_i32)
        return out_raw.reshape((rows, *trailing_shape)), dot_out

    ffi = _get_gather_ffi(
        src_rows=src_rows,
        rows=rows,
        hidden=hidden,
        x_dtype=x_dt,
        out_dtype=resolved_out_dtype,
        has_scale=has_scale,
        has_valid_rows=has_valid_rows,
        skip_negative=bool(skip_negative),
        use_vec=use_vec,
    )
    out_raw = ffi(x_in, idx_i32, scale_f32, vr_i32)
    return out_raw.reshape((rows, *trailing_shape)), None


def moe_row_gather_sum_tilelang(
    y: Array,
    indices: Array,
    weights: Array,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
) -> Array:
    """Execute fused ``moe_row_gather_sum`` on NVIDIA GPU via one TileLang kernel."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for moe_row_gather_sum.")

    if y.ndim < 2:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather_sum expects rank >= 2 source, got shape {tuple(y.shape)}.")
    if indices.ndim != 2 or tuple(int(d) for d in weights.shape) != tuple(int(d) for d in indices.shape):
        raise EjkernelRuntimeError(
            f"indices {tuple(indices.shape)} and weights {tuple(weights.shape)} must both be [tokens, k]."
        )

    y_dt = jnp.dtype(y.dtype)
    w_dt = jnp.dtype(weights.dtype)
    if y_dt not in _SUPPORTED_FLOAT_DTYPES:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather_sum supports float16/bfloat16/float32 y, got {y.dtype}.")
    if w_dt not in _SUPPORTED_FLOAT_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang moe_row_gather_sum supports float16/bfloat16/float32 weights, got {weights.dtype}."
        )

    resolved_out_dtype = y_dt if out_dtype is None else jnp.dtype(out_dtype)
    if resolved_out_dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang moe_row_gather_sum supports float16/bfloat16/float32 out_dtype, got {resolved_out_dtype}."
        )

    src_rows = int(y.shape[0])
    trailing_shape = tuple(int(d) for d in y.shape[1:])
    hidden = math.prod(trailing_shape)
    tokens, k = int(indices.shape[0]), int(indices.shape[1])

    if src_rows <= 0 or hidden <= 0:
        raise EjkernelRuntimeError(
            f"tile-lang moe_row_gather_sum requires positive src_rows and hidden, got shape {tuple(y.shape)}."
        )
    if k <= 0:
        raise EjkernelRuntimeError(f"tile-lang moe_row_gather_sum requires positive k, got {k}.")

    if tokens == 0:
        return jnp.empty((0, *trailing_shape), dtype=resolved_out_dtype)

    idx_i32 = indices if indices.dtype == jnp.int32 else indices.astype(jnp.int32)
    use_vec = can_vectorize_hidden(hidden, y_dt)
    if use_vec:
        vec = vec_width_for_dtype(y_dt)
        hv = hidden // vec
        y_in = y.reshape((src_rows, hv, vec))
    else:
        y_in = y.reshape((src_rows, hidden))

    ffi = _get_gather_sum_ffi(
        src_rows=src_rows,
        tokens=tokens,
        k=k,
        hidden=hidden,
        y_dtype=y_dt,
        w_dtype=w_dt,
        out_dtype=resolved_out_dtype,
        skip_negative=bool(skip_negative),
        use_vec=use_vec,
    )
    out_raw = ffi(y_in, idx_i32, weights)
    return out_raw.reshape((tokens, *trailing_shape))


__all__ = (
    "moe_row_gather_sum_tilelang",
    "moe_row_gather_tilelang",
)
