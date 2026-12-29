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

"""JAX glue + ``custom_vjp`` for native TileLang ``causal_conv1d``."""

from __future__ import annotations

import math
import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    make_causal_conv1d_bwd_dstate_prim_func,
    make_causal_conv1d_bwd_dwb_fused_partials_prim_func,
    make_causal_conv1d_bwd_dwb_prim_func,
    make_causal_conv1d_bwd_dwb_reduce_prim_func,
    make_causal_conv1d_bwd_dx_dwb_fused_prim_func,
    make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func,
    make_causal_conv1d_bwd_dx_fused_prim_func,
    make_causal_conv1d_bwd_dx_prim_func,
    make_causal_conv1d_bwd_dz_prim_func,
    make_causal_conv1d_fwd_prim_func,
    make_causal_conv1d_fwd_stream_prim_func,
    make_causal_conv1d_fwd_vec_stream_prim_func,
    make_causal_conv1d_state_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}
_SUPPORTED_ACTIVATIONS = (None, "silu", "swish")
_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)
_MAX_BWD_FUSED_SMEM_BYTES = 96 * 1024
_MAX_BWD_PARTIALS_BYTES = 32 * 1024 * 1024
_B300_SM_COUNT = 148

_FWD_CACHE: dict[tuple, callable] = {}
_FWD_STREAM_CACHE: dict[tuple, callable] = {}
_FWD_VEC_STREAM_CACHE: dict[tuple, callable] = {}
_STATE_CACHE: dict[tuple, callable] = {}
_BWD_DZ_CACHE: dict[tuple, callable] = {}
_BWD_DX_CACHE: dict[tuple, callable] = {}
_BWD_DX_FUSED_CACHE: dict[tuple, callable] = {}
_BWD_DX_DWB_FUSED_CACHE: dict[tuple, callable] = {}
_BWD_DX_DWB_VEC_FUSED_CACHE: dict[tuple, callable] = {}
_BWD_DWB_CACHE: dict[tuple, callable] = {}
_BWD_DWB_PARTIALS_CACHE: dict[tuple, callable] = {}
_BWD_DWB_REDUCE_CACHE: dict[tuple, callable] = {}
_BWD_DSTATE_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pass_configs_for_dtype(dtype) -> dict[str, bool] | None:
    """Enable TileLang fast-math (hardware SFU ``ex2.approx.ftz.f32`` / ``rcp.approx``) for fp16/bf16."""
    if jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return _FAST_MATH_PASS_CONFIGS
    return None


def _pick_fwd_vec_config(dim: int, width: int, x_dtype) -> tuple[int, int] | None:
    """Select ``(vec, threads)`` for zero-SMEM vectorized streaming forward.

    Returns ``None`` when ``dim`` is not divisible by a supported vector width.
    """
    x_bytes = int(jnp.dtype(x_dtype).itemsize)
    if x_bytes == 2:
        if width <= 4 and (dim % 8) == 0:
            vec = 8
        elif (dim % 4) == 0:
            vec = 4
        else:
            return None
    else:
        if width <= 4 and (dim % 4) == 0:
            vec = 4
        elif (dim % 2) == 0:
            vec = 2
        else:
            return None
    if dim < vec:
        return None
    nv = dim // vec
    if nv >= 128:
        threads = 128
    elif nv >= 64:
        threads = 64
    else:
        threads = 32
    return vec, threads


def _pick_bwd_vec_config(dim: int, width: int, x_dtype, dy_dtype) -> tuple[int, int] | None:
    """Select ``(vec, threads)`` for zero-SMEM forward-walking vectorized fused backward.

    Targets <= ~80 regs/thread for 24 warps/SM on Blackwell B300 (zero register spills).
    """
    x_bytes = int(jnp.dtype(x_dtype).itemsize)
    dy_bytes = int(jnp.dtype(dy_dtype).itemsize)
    if x_bytes == 2 and dy_bytes == 2:
        if width <= 4 and (dim % 4) == 0:
            vec = 4
        elif (dim % 2) == 0:
            vec = 2
        else:
            return None
    else:
        if width > 4 or (dim % 2) != 0:
            return None
        vec = 2
    if dim < vec:
        return None
    nv = dim // vec
    if nv >= 128:
        threads = 128
    elif nv >= 64:
        threads = 64
    else:
        threads = 32
    return vec, threads


def _pick_vec_split_s(
    batch: int,
    seq_len: int,
    dim: int,
    block_c: int,
    *,
    min_steps: int = 96,
    max_total_splits: int | None = None,
) -> int:
    """Pick a sequence split factor producing balanced 148-SM Blackwell waves."""
    grid_c = max(1, (dim + block_c - 1) // block_c)
    denom = max(1, grid_c * max(1, int(batch)))
    max_s = max(1, int(seq_len) // max(1, int(min_steps)))
    if max_total_splits is not None:
        max_s = min(max_s, max(1, int(max_total_splits) // max(1, int(batch))))
    target_waves = 10 if max_total_splits is not None else 20
    target_ctas = _B300_SM_COUNT * target_waves
    raw = max(1, (target_ctas + denom - 1) // denom)
    limit = min(raw, max_s)
    if limit <= 1:
        return 1
    wave_step = _B300_SM_COUNT // math.gcd(_B300_SM_COUNT, denom)
    if limit >= wave_step:
        return (limit // wave_step) * wave_step
    return limit


def _pick_dwb_reduce_config(dim: int, split_s: int) -> tuple[int, int]:
    """Select ``(block_c, reduce_threads)`` for parallel split-``S`` partials reduction."""
    if split_s >= 64 and dim <= 2048:
        return 32, 8
    if split_s >= 16:
        return 64, 4
    return 64, 1


def _pick_stream_tile(seq_len: int, dim: int, x_dtype, dy_dtype=None) -> tuple[int, int]:
    """Select ``(block_t, block_c)`` for 1-thread-per-channel streaming fwd / fused bwd."""
    x_bytes = int(jnp.dtype(x_dtype).itemsize)
    dy_bytes = int(jnp.dtype(dy_dtype).itemsize) if dy_dtype is not None else x_bytes
    if x_bytes == 2 and dy_bytes == 2:
        if dim >= 256 and (dim % 256 == 0) and seq_len >= 32:
            return 32, 256
        if seq_len >= 64:
            return 64, 128
        if seq_len >= 32:
            return 32, 128
        return 16, 128
    if seq_len >= 32:
        return 32, 128
    return 16, 128


def _pick_stream_split_s(
    batch: int,
    seq_len: int,
    dim: int,
    block_c: int,
    block_t: int,
    *,
    max_total_splits: int | None = None,
) -> int:
    """Pick a sequence split factor that saturates Blackwell/Hopper SMs with balanced waves."""
    num_tiles = max(1, (seq_len + block_t - 1) // block_t)
    grid_c = max(1, (dim + block_c - 1) // block_c)
    max_s = num_tiles
    if max_total_splits is not None:
        max_s = min(max_s, max(1, int(max_total_splits) // max(1, int(batch))))
    target_ctas = 5120
    denom = max(1, grid_c * max(1, int(batch)))
    raw = max(1, (target_ctas + denom - 1) // denom)
    limit = min(raw, max_s)
    if limit <= 1:
        return 1
    if limit == num_tiles and num_tiles <= 32:
        return num_tiles
    # Snap to the largest power of two <= limit so power-of-two sequence lengths divide evenly.
    return 1 << (limit.bit_length() - 1)


def _pick_tile(seq_len: int) -> tuple[int, int, int]:
    """Select ``(block_s, block_c, threads)`` tuned for prefill/training vs decode."""
    if seq_len <= 1:
        return 1, 128, 128
    if seq_len <= 16:
        return 16, 64, 128
    if seq_len <= 64:
        return 64, 64, 256
    if seq_len >= 4096:
        return 64, 128, 256
    return 128, 64, 256


def _estimate_bwd_dx_fused_smem_bytes(
    block_s: int,
    block_c: int,
    width: int,
    max_lag: int,
    x_dtype,
    use_silu: bool,
    has_bias: bool,
    has_seg: bool,
) -> int:
    """Estimate static SMEM footprint in bytes for ``causal_conv1d_bwd_dx_fused``."""
    x_bytes = int(jnp.dtype(x_dtype).itemsize)
    halo_x_pad = ((block_s + 2 * max_lag + 3) // 4) * 4
    halo_z_pad = ((block_s + max_lag + 3) // 4) * 4
    seg_pad = halo_x_pad if use_silu else halo_z_pad
    total = halo_z_pad * block_c * 4 + width * block_c * 4
    if use_silu:
        total += halo_x_pad * block_c * x_bytes
        if has_bias:
            total += block_c * 4
    if has_seg:
        total += seg_pad * 4
    return total


def _pick_bwd_dx_fused_tile(
    seq_len: int,
    width: int,
    max_lag: int,
    x_dtype,
    use_silu: bool,
    has_bias: bool,
    has_seg: bool,
) -> tuple[int, int, int] | None:
    """Pick an SMEM-safe ``(block_s, block_c, threads)`` tile for fused ``bwd_dx``."""
    bs, bc, threads = _pick_tile(seq_len)
    if bs <= 1:
        return None
    candidates = [(bs, bc, threads)]
    if bc > 64:
        candidates.append((bs, 64, threads))
    if bs > 64:
        candidates.append((64, min(bc, 64), threads))
    for cand_bs, cand_bc, cand_threads in candidates:
        smem = _estimate_bwd_dx_fused_smem_bytes(
            cand_bs,
            cand_bc,
            width,
            max_lag,
            x_dtype,
            use_silu,
            has_bias,
            has_seg,
        )
        if smem <= _MAX_BWD_FUSED_SMEM_BYTES:
            return cand_bs, cand_bc, cand_threads
    return None


def _pick_dwb_split_s(seq_len: int, block_t: int = 64) -> int:
    """Select sequence split factor for fused ``dWeight``/``dBias`` partials."""
    num_tiles = max(1, (seq_len + block_t - 1) // block_t)
    if seq_len <= 512 or num_tiles <= 1:
        return 1
    if seq_len < 2048:
        target = 4
    elif seq_len < 8192:
        target = 8
    else:
        target = 16
    return min(target, num_tiles)


def _get_fwd_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
):
    bs, bc, threads = _pick_tile(seq_len)
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_bias),
        bool(has_state),
        int(state_len),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(st_dtype)),
        bs,
        bc,
        threads,
        bool(pass_configs),
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_fwd_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            has_state=has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            st_dtype=st_dtype,
            block_s=bs,
            block_c=bc,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_fwd_stream_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    split_s: int,
    block_t: int,
    block_c: int,
):
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        bool(has_bias),
        bool(has_state),
        int(state_len),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(st_dtype)),
        int(split_s),
        int(block_t),
        int(block_c),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _FWD_STREAM_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_fwd_stream_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            has_bias=has_bias,
            has_state=has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            st_dtype=st_dtype,
            split_s=split_s,
            block_t=block_t,
            block_c=block_c,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_STREAM_CACHE[key] = ffi
        return ffi


def _get_fwd_vec_stream_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    split_s: int,
    vec: int,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        bool(has_bias),
        bool(has_state),
        int(state_len),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(st_dtype)),
        int(split_s),
        int(vec),
        int(threads),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _FWD_VEC_STREAM_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_fwd_vec_stream_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            has_bias=has_bias,
            has_state=has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            st_dtype=st_dtype,
            split_s=split_s,
            vec=vec,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_VEC_STREAM_CACHE[key] = ffi
        return ffi


def _get_state_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    target_state_len: int,
    has_state: bool,
    has_seg: bool,
    x_dtype,
    st_dtype,
):
    key = (
        batch,
        seq_len,
        dim,
        target_state_len,
        bool(has_state),
        bool(has_seg),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(st_dtype)),
    )
    with _LOCK:
        cached = _STATE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_state_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            target_state_len=target_state_len,
            has_state=has_state,
            has_seg=has_seg,
            x_dtype=x_dtype,
            st_dtype=st_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, dim, target_state_len), st_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_CACHE[key] = ffi
        return ffi


def _get_bwd_dz_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    dy_dtype,
):
    bs, bc, threads = _pick_tile(seq_len)
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_bias),
        bool(has_state),
        int(state_len),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(st_dtype)),
        str(jnp.dtype(dy_dtype)),
        bs,
        bc,
        threads,
        bool(pass_configs),
    )
    with _LOCK:
        cached = _BWD_DZ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dz_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            has_state=has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            st_dtype=st_dtype,
            dy_dtype=dy_dtype,
            block_s=bs,
            block_c=bc,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), jnp.float32),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DZ_CACHE[key] = ffi
        return ffi


def _get_bwd_dx_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_seg: bool,
    has_dnew_state: bool,
    target_state_len: int,
    x_dtype,
    w_dtype,
    dst_dtype,
):
    bs, bc, threads = _pick_tile(seq_len)
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_seg),
        bool(has_dnew_state),
        int(target_state_len),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(dst_dtype)),
        bs,
        bc,
        threads,
    )
    with _LOCK:
        cached = _BWD_DX_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dx_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_seg=has_seg,
            has_dnew_state=has_dnew_state,
            target_state_len=target_state_len,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            dst_dtype=dst_dtype,
            block_s=bs,
            block_c=bc,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DX_CACHE[key] = ffi
        return ffi


def _get_bwd_dwb_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
):
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_bias),
        bool(has_state),
        int(state_len),
        bool(has_seg),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(st_dtype)),
    )
    with _LOCK:
        cached = _BWD_DWB_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dwb_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            has_state=has_state,
            state_len=state_len,
            has_seg=has_seg,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            st_dtype=st_dtype,
        )
        db_shape = (dim,) if has_bias else (1,)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((dim, width), w_dtype),
                jax.ShapeDtypeStruct(db_shape, b_dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DWB_CACHE[key] = ffi
        return ffi


def _get_bwd_dstate_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    state_len: int,
    has_seg: bool,
    has_dnew_state: bool,
    w_dtype,
    st_dtype,
):
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        int(state_len),
        bool(has_seg),
        bool(has_dnew_state),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(st_dtype)),
    )
    with _LOCK:
        cached = _BWD_DSTATE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dstate_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            state_len=state_len,
            has_seg=has_seg,
            has_dnew_state=has_dnew_state,
            w_dtype=w_dtype,
            st_dtype=st_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, dim, state_len), st_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DSTATE_CACHE[key] = ffi
        return ffi


def _get_bwd_dx_fused_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    block_s: int,
    block_c: int,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_bias),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(dy_dtype)),
        int(block_s),
        int(block_c),
        int(threads),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _BWD_DX_FUSED_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dx_fused_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            dy_dtype=dy_dtype,
            block_s=block_s,
            block_c=block_c,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DX_FUSED_CACHE[key] = ffi
        return ffi


def _get_bwd_dx_dwb_fused_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int,
    block_t: int,
    block_c: int,
):
    w_out = width + 1 if has_bias else width
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        bool(has_bias),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(dy_dtype)),
        int(split_s),
        int(block_t),
        int(block_c),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _BWD_DX_DWB_FUSED_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dx_dwb_fused_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            has_bias=has_bias,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            dy_dtype=dy_dtype,
            split_s=split_s,
            block_t=block_t,
            block_c=block_c,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
                jax.ShapeDtypeStruct((batch * split_s, w_out, dim), jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DX_DWB_FUSED_CACHE[key] = ffi
        return ffi


def _get_bwd_dx_dwb_vec_fused_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int,
    vec: int,
    threads: int,
):
    w_out = width + 1 if has_bias else width
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        bool(has_bias),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(dy_dtype)),
        int(split_s),
        int(vec),
        int(threads),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _BWD_DX_DWB_VEC_FUSED_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            has_bias=has_bias,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            dy_dtype=dy_dtype,
            split_s=split_s,
            vec=vec,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, seq_len, dim), x_dtype),
                jax.ShapeDtypeStruct((batch * split_s, w_out, dim), jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DX_DWB_VEC_FUSED_CACHE[key] = ffi
        return ffi


def _get_bwd_dwb_fused_partials_ffi(
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int,
    block_c: int = 64,
    block_t: int = 64,
    threads: int = 256,
):
    w_out = width + 1 if has_bias else width
    pass_configs = _pass_configs_for_dtype(x_dtype)
    key = (
        batch,
        seq_len,
        dim,
        width,
        dilation,
        bool(has_bias),
        bool(has_seg),
        bool(use_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(dy_dtype)),
        int(split_s),
        int(block_c),
        int(block_t),
        int(threads),
        bool(pass_configs),
    )
    with _LOCK:
        cached = _BWD_DWB_PARTIALS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dwb_fused_partials_prim_func(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            has_seg=has_seg,
            use_silu=use_silu,
            x_dtype=x_dtype,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            dy_dtype=dy_dtype,
            split_s=split_s,
            block_c=block_c,
            block_t=block_t,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((split_s, w_out, dim), jnp.float32),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DWB_PARTIALS_CACHE[key] = ffi
        return ffi


def _get_bwd_dwb_reduce_ffi(
    dim: int,
    width: int,
    split_s: int,
    has_bias: bool,
    w_dtype,
    b_dtype,
    block_c: int | None = None,
    reduce_threads: int | None = None,
):
    auto_bc, auto_rt = _pick_dwb_reduce_config(dim, split_s)
    bc = auto_bc if block_c is None else int(block_c)
    rt = auto_rt if reduce_threads is None else int(reduce_threads)
    key = (
        dim,
        width,
        int(split_s),
        bool(has_bias),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        bc,
        rt,
    )
    with _LOCK:
        cached = _BWD_DWB_REDUCE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_causal_conv1d_bwd_dwb_reduce_prim_func(
            dim=dim,
            width=width,
            split_s=split_s,
            has_bias=has_bias,
            w_dtype=w_dtype,
            b_dtype=b_dtype,
            block_c=bc,
            reduce_threads=rt,
        )
        db_shape = (dim,) if has_bias else (1,)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((dim, width), w_dtype),
                jax.ShapeDtypeStruct(db_shape, b_dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DWB_REDUCE_CACHE[key] = ffi
        return ffi


def _fwd_impl(x, weight, bias, conv_state, segment_ids, dilation, use_silu, return_conv_state):
    batch, seq_len, dim = (int(v) for v in x.shape)
    width = int(weight.shape[1])
    max_lag = (width - 1) * int(dilation)

    has_bias = bias is not None
    has_state = conv_state is not None
    state_len = int(conv_state.shape[2]) if has_state else 0
    has_seg = segment_ids is not None

    b_buf = bias if has_bias else jnp.empty((1,), dtype=x.dtype)
    st_buf = conv_state if (has_state and state_len > 0) else jnp.empty((1, 1, 1), dtype=x.dtype)
    seg_buf = segment_ids.astype(jnp.int32) if has_seg else jnp.empty((1, 1), dtype=jnp.int32)
    eff_has_state = has_state and state_len > 0

    if seq_len == 0:
        out = x
    elif int(dilation) == 1 and 1 <= width <= 8 and seq_len > 1:
        vec_cfg = _pick_fwd_vec_config(dim, width, x.dtype)
        if vec_cfg is not None:
            vec, threads = vec_cfg
            split_s = _pick_vec_split_s(batch, seq_len, dim, threads * vec, min_steps=96)
            fwd_ffi = _get_fwd_vec_stream_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                has_bias=has_bias,
                has_state=eff_has_state,
                state_len=state_len,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                st_dtype=st_buf.dtype,
                split_s=split_s,
                vec=vec,
                threads=threads,
            )
        else:
            bt, bc = _pick_stream_tile(seq_len, dim, x.dtype)
            split_s = _pick_stream_split_s(batch, seq_len, dim, bc, bt)
            fwd_ffi = _get_fwd_stream_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                has_bias=has_bias,
                has_state=eff_has_state,
                state_len=state_len,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                st_dtype=st_buf.dtype,
                split_s=split_s,
                block_t=bt,
                block_c=bc,
            )
        out = fwd_ffi(x, weight, b_buf, st_buf, seg_buf)
    else:
        fwd_ffi = _get_fwd_ffi(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=int(dilation),
            has_bias=has_bias,
            has_state=eff_has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=bool(use_silu),
            x_dtype=x.dtype,
            w_dtype=weight.dtype,
            b_dtype=b_buf.dtype,
            st_dtype=st_buf.dtype,
        )
        out = fwd_ffi(x, weight, b_buf, st_buf, seg_buf)

    if not return_conv_state:
        return out

    if has_state:
        target_state_len = state_len
        state_dtype = conv_state.dtype
        if target_state_len == 0 or seq_len == 0:
            return out, conv_state
    else:
        target_state_len = max_lag + 1
        state_dtype = x.dtype

    x_st_buf = x if seq_len > 0 else jnp.empty((batch, 1, dim), dtype=x.dtype)
    seg_st_buf = seg_buf if (has_seg and seq_len > 0) else jnp.empty((1, 1), dtype=jnp.int32)
    st_ffi = _get_state_ffi(
        batch=batch,
        seq_len=seq_len,
        dim=dim,
        target_state_len=target_state_len,
        has_state=eff_has_state,
        has_seg=has_seg and (seq_len > 0),
        x_dtype=x.dtype,
        st_dtype=state_dtype,
    )
    new_state = st_ffi(x_st_buf, st_buf, seg_st_buf)
    return out, new_state


@partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7))
def _causal_conv1d_core(x, weight, bias, conv_state, segment_ids, dilation, use_silu, return_conv_state):
    return _fwd_impl(x, weight, bias, conv_state, segment_ids, dilation, use_silu, return_conv_state)


def _causal_conv1d_fwd(x, weight, bias, conv_state, segment_ids, dilation, use_silu, return_conv_state):
    res = _fwd_impl(x, weight, bias, conv_state, segment_ids, dilation, use_silu, return_conv_state)
    return res, (x, weight, bias, conv_state, segment_ids)


def _causal_conv1d_bwd(dilation, use_silu, return_conv_state, residual, grad_out):
    x, weight, bias, conv_state, segment_ids = residual
    batch, seq_len, dim = (int(v) for v in x.shape)
    width = int(weight.shape[1])
    max_lag = (width - 1) * int(dilation)

    if return_conv_state:
        dy, dnew_state = grad_out
    else:
        dy, dnew_state = grad_out, None

    has_bias = bias is not None
    has_state = conv_state is not None
    state_len = int(conv_state.shape[2]) if has_state else 0
    eff_has_state = has_state and state_len > 0
    has_seg = segment_ids is not None
    target_state_len = state_len if has_state else (max_lag + 1)
    has_dnew = dnew_state is not None and target_state_len > 0

    b_buf = bias if has_bias else jnp.empty((1,), dtype=x.dtype)
    st_buf = conv_state if eff_has_state else jnp.empty((1, 1, 1), dtype=x.dtype)
    seg_buf = segment_ids.astype(jnp.int32) if has_seg else jnp.empty((1, 1), dtype=jnp.int32)
    dnew_buf = dnew_state if has_dnew else jnp.empty((1, 1, 1), dtype=st_buf.dtype)

    if seq_len == 0:
        dx = dy.astype(x.dtype)
        dw = weight * 0
        db = (bias * 0) if has_bias else None
        if not has_state:
            dstate = None
        elif state_len == 0:
            dstate = conv_state
        elif has_dnew:
            dstate = dnew_state.astype(conv_state.dtype)
        else:
            dstate = conv_state * 0
        return dx, dw, db, dstate, None

    if (not has_state) and (not has_dnew) and (int(dilation) == 1) and (1 <= width <= 8) and (seq_len > 1):
        w_out = width + 1 if has_bias else width
        max_mem_splits = max(1, _MAX_BWD_PARTIALS_BYTES // max(1, 4 * w_out * dim))
        vec_cfg = _pick_bwd_vec_config(dim, width, x.dtype, dy.dtype)
        if vec_cfg is not None:
            vec, threads = vec_cfg
            split_s = _pick_vec_split_s(
                batch,
                seq_len,
                dim,
                threads * vec,
                min_steps=128,
                max_total_splits=max_mem_splits,
            )
            dx_dwb_ffi = _get_bwd_dx_dwb_vec_fused_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                has_bias=has_bias,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                dy_dtype=dy.dtype,
                split_s=split_s,
                vec=vec,
                threads=threads,
            )
        else:
            bt, bc = _pick_stream_tile(seq_len, dim, x.dtype, dy.dtype)
            split_s = _pick_stream_split_s(batch, seq_len, dim, bc, bt, max_total_splits=max(128, max_mem_splits))
            dx_dwb_ffi = _get_bwd_dx_dwb_fused_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                has_bias=has_bias,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                dy_dtype=dy.dtype,
                split_s=split_s,
                block_t=bt,
                block_c=bc,
            )
        dx, partials = dx_dwb_ffi(x, weight, b_buf, seg_buf, dy)
        dwb_reduce_ffi = _get_bwd_dwb_reduce_ffi(
            dim=dim,
            width=width,
            split_s=batch * split_s,
            has_bias=has_bias,
            w_dtype=weight.dtype,
            b_dtype=b_buf.dtype,
        )
        dw, db_out = dwb_reduce_ffi(partials)
        db = db_out if has_bias else None
        return dx, dw, db, None, None

    if (not has_state) and (not has_dnew) and (max_lag <= 32) and (width <= 8):
        dx_tile = _pick_bwd_dx_fused_tile(
            seq_len=seq_len,
            width=width,
            max_lag=max_lag,
            x_dtype=x.dtype,
            use_silu=bool(use_silu),
            has_bias=has_bias,
            has_seg=has_seg,
        )
        if dx_tile is not None:
            dx_bs, dx_bc, dx_threads = dx_tile
            dx_fused_ffi = _get_bwd_dx_fused_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                dilation=int(dilation),
                has_bias=has_bias,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                dy_dtype=dy.dtype,
                block_s=dx_bs,
                block_c=dx_bc,
                threads=dx_threads,
            )
            dx = dx_fused_ffi(x, weight, b_buf, seg_buf, dy)

            split_s = _pick_dwb_split_s(seq_len, block_t=64)
            dwb_partials_ffi = _get_bwd_dwb_fused_partials_ffi(
                batch=batch,
                seq_len=seq_len,
                dim=dim,
                width=width,
                dilation=int(dilation),
                has_bias=has_bias,
                has_seg=has_seg,
                use_silu=bool(use_silu),
                x_dtype=x.dtype,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                dy_dtype=dy.dtype,
                split_s=split_s,
                block_c=64,
                block_t=64,
                threads=256,
            )
            partials = dwb_partials_ffi(x, weight, b_buf, seg_buf, dy)

            dwb_reduce_ffi = _get_bwd_dwb_reduce_ffi(
                dim=dim,
                width=width,
                split_s=split_s,
                has_bias=has_bias,
                w_dtype=weight.dtype,
                b_dtype=b_buf.dtype,
                block_c=64,
            )
            dw, db_out = dwb_reduce_ffi(partials)
            db = db_out if has_bias else None
            return dx, dw, db, None, None

    if use_silu or has_seg:
        dz_ffi = _get_bwd_dz_ffi(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=int(dilation),
            has_bias=has_bias,
            has_state=eff_has_state,
            state_len=state_len,
            has_seg=has_seg,
            use_silu=bool(use_silu),
            x_dtype=x.dtype,
            w_dtype=weight.dtype,
            b_dtype=b_buf.dtype,
            st_dtype=st_buf.dtype,
            dy_dtype=dy.dtype,
        )
        dz = dz_ffi(x, weight, b_buf, st_buf, seg_buf, dy)
    else:
        dz = dy.astype(jnp.float32)

    dx_ffi = _get_bwd_dx_ffi(
        batch=batch,
        seq_len=seq_len,
        dim=dim,
        width=width,
        dilation=int(dilation),
        has_seg=has_seg,
        has_dnew_state=has_dnew,
        target_state_len=target_state_len,
        x_dtype=x.dtype,
        w_dtype=weight.dtype,
        dst_dtype=dnew_buf.dtype,
    )
    dx = dx_ffi(dz, weight, seg_buf, dnew_buf)

    dwb_ffi = _get_bwd_dwb_ffi(
        batch=batch,
        seq_len=seq_len,
        dim=dim,
        width=width,
        dilation=int(dilation),
        has_bias=has_bias,
        has_state=eff_has_state,
        state_len=state_len,
        has_seg=has_seg,
        x_dtype=x.dtype,
        w_dtype=weight.dtype,
        b_dtype=b_buf.dtype,
        st_dtype=st_buf.dtype,
    )
    dw, db_out = dwb_ffi(x, st_buf, seg_buf, dz)
    db = db_out if has_bias else None

    if not has_state:
        dstate = None
    elif state_len == 0:
        dstate = conv_state
    else:
        dstate_ffi = _get_bwd_dstate_ffi(
            batch=batch,
            seq_len=seq_len,
            dim=dim,
            width=width,
            dilation=int(dilation),
            state_len=state_len,
            has_seg=has_seg,
            has_dnew_state=has_dnew,
            w_dtype=weight.dtype,
            st_dtype=conv_state.dtype,
        )
        dstate = dstate_ffi(dz, weight, seg_buf, dnew_buf)

    return dx, dw, db, dstate, None


_causal_conv1d_core.defvjp(_causal_conv1d_fwd, _causal_conv1d_bwd)


def causal_conv1d_tilelang(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None = None,
    conv_state: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    *,
    dilation: int = 1,
    activation: str | None = None,
    return_conv_state: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Validate arguments and dispatch dense causal depthwise 1D conv on TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang causal_conv1d requires both `tilelang` and `jax_tvm_ffi`.")

    if x.ndim != 3:
        raise ValueError(f"causal_conv1d expects 3D x [batch, seq, dim], got shape {x.shape}.")
    if weight.ndim != 2:
        raise ValueError(f"causal_conv1d expects 2D weight [dim, width], got shape {weight.shape}.")
    batch, seq_len, dim = x.shape
    w_dim, width = weight.shape
    if w_dim != dim:
        raise ValueError(f"causal_conv1d channel mismatch: x has dim={dim}, weight has dim={w_dim}.")
    if width < 1:
        raise ValueError(f"causal_conv1d requires width >= 1, got {width}.")
    dilation = int(dilation)
    if dilation < 1:
        raise ValueError(f"causal_conv1d requires dilation >= 1, got {dilation}.")
    if bias is not None and bias.shape != (dim,):
        raise ValueError(f"causal_conv1d expects bias shape ({dim},), got {bias.shape}.")
    if conv_state is not None and (conv_state.ndim != 3 or conv_state.shape[0] != batch or conv_state.shape[1] != dim):
        raise ValueError(f"causal_conv1d expects conv_state shape ({batch}, {dim}, state_len), got {conv_state.shape}.")
    if segment_ids is not None and segment_ids.shape != (batch, seq_len):
        raise ValueError(f"causal_conv1d expects segment_ids shape ({batch}, {seq_len}), got {segment_ids.shape}.")

    act = activation.lower() if isinstance(activation, str) else activation
    if act not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported causal_conv1d activation {activation!r}; expected one of {('silu', 'swish')}.")

    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError("TileLang causal_conv1d supports float16/bfloat16/float32 inputs.")
    if bias is not None and bias.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError("TileLang causal_conv1d supports float16/bfloat16/float32 bias.")
    if conv_state is not None and conv_state.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError("TileLang causal_conv1d supports float16/bfloat16/float32 conv_state.")

    use_silu = act in ("silu", "swish")
    return _causal_conv1d_core(
        x,
        weight,
        bias,
        conv_state,
        segment_ids,
        dilation,
        use_silu,
        bool(return_conv_state),
    )
