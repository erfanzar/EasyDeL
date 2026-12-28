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

"""JAX glue for native TileLang single-pass Flash-DSA gather attention (forward + custom VJP backward)."""

from __future__ import annotations

import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support

from ._kernel import (
    _split_head_dim,
    make_dsa_gather_bwd_delta_prim_func,
    make_dsa_gather_bwd_large_d_prim_func,
    make_dsa_gather_bwd_prim_func,
    make_dsa_gather_cast_prim_func,
    make_dsa_gather_fwd_large_d_prim_func,
    make_dsa_gather_fwd_pooled_prim_func,
    make_dsa_gather_fwd_prim_func,
    make_dsa_gather_splitk_reduce_prim_func,
    make_dsa_gather_zero_fill_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_GATHER_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_FWD_CACHE: dict[tuple, callable] = {}
_FWD_POOLED_CACHE: dict[tuple, callable] = {}
_LARGE_D_CACHE: dict[tuple, callable] = {}
_REDUCE_CACHE: dict[tuple, callable] = {}
_DELTA_CACHE: dict[tuple, callable] = {}
_ZERO_FILL_CACHE: dict[tuple, callable] = {}
_CAST_CACHE: dict[tuple, callable] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_BWD_LARGE_D_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _prev_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v.bit_length() - 1)


def _select_launch_params(
    rows: int,
    heads: int,
    dim: int,
    num_selected: int,
    kpool: int,
    *,
    is_fp32: bool,
    use_pooled: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select ``(block_h, block_k, num_splits, num_stages, threads)`` for Blackwell B300/Hopper."""
    if dim <= 256:
        if rows <= 2 and heads >= 64 and not is_fp32:
            bh = 16
        elif rows <= 4:
            bh = 32 if heads >= 32 else 16
        elif heads >= 64:
            bh = 64
        elif heads >= 32:
            bh = 32
        else:
            bh = 16
    elif dim <= 512:
        if rows > 32 and heads >= 64 and not is_fp32:
            bh = 64
        elif heads >= 32:
            bh = 32
        else:
            bh = 16
    else:
        if heads >= 64 and not is_fp32 and (use_pooled or rows > 16):
            bh = 64
        elif heads >= 32:
            bh = 32
        else:
            bh = 16

    width = (num_selected + 1) * kpool
    if use_pooled:
        bk = kpool
    elif width < 32 or (is_fp32 and dim > 128):
        bk = 16
    elif dim <= 256 and not is_fp32 and width >= 64:
        bk = 64
    else:
        bk = 32

    head_tiles = _cdiv(heads, bh)
    base_ctas = rows * head_tiles
    total_sel_keys = num_selected * kpool

    # Saturate Blackwell B300's 148 SMs (~296 target CTAs) for low- and mid-batch decode
    # (including Q=1..64) while avoiding Split-K reduce overhead when base_ctas >= 148.
    if base_ctas < 148 and num_selected >= 4 and total_sel_keys >= 128:
        if rows <= 4:
            min_pools = 2 if (use_pooled and kpool == 16) else 1
            max_by_work = max(1, num_selected // min_pools)
            cap = 64 if rows <= 2 else 32
            raw_splits = min(cap, max_by_work, _cdiv(296, base_ctas))
        else:
            min_keys_per_split = 256 if dim > 256 else 128
            max_by_work = min(num_selected // 2, total_sel_keys // min_keys_per_split)
            raw_splits = min(32, max_by_work, _cdiv(296, base_ctas))
        splits = _prev_pow2(raw_splits) if raw_splits >= 2 else 1
    else:
        splits = 1

    num_stages = 2
    d_pad = max(16, ((int(dim) + 15) // 16) * 16)
    if d_pad <= 256:
        d_min_slice = d_pad
    elif d_pad <= 512:
        d_min_slice = min(256, d_pad - 256)
    else:
        d_min_slice = min(256, d_pad - 512)
    max_warps_qk = max(1, (bh // 16) * (bk // 16))
    max_warps_pv = max(1, (bh // 16) * (d_min_slice // 16))
    max_warps = _prev_pow2(min(max_warps_qk, max_warps_pv))
    desired_warps = 8 if (dim > 256 or (bh >= 64 and dim > 128)) else 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, splits, num_stages, threads


def _select_bwd_params(num_heads: int, head_dim: int, dtype) -> tuple[int, int, int]:
    """Select ``(block_h, block_k, threads)`` for fused TileLang gather backward."""
    elem_b = int(jnp.dtype(dtype).itemsize)
    is_fp32 = elem_b == 4
    d_pad, n_slices, d0, d1, d2 = _split_head_dim(head_dim)

    if head_dim <= 256 and (not is_fp32) and num_heads >= 64:
        bh = 64
    elif num_heads >= 32 and not (is_fp32 and head_dim > 256):
        bh = 32
    else:
        bh = 16
    bk = 16 if (is_fp32 and head_dim > 256) else 32

    def _smem(h_t: int, k_t: int) -> int:
        return ((2 * h_t + k_t) * d_pad + 2 * h_t * k_t) * elem_b + k_t * d0 * 4 + 5 * 1024

    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    while _smem(bh, bk) > smem_budget and bh > 16:
        bh //= 2
    while _smem(bh, bk) > smem_budget and bk > 16:
        bk //= 2

    d_min = d0 if n_slices == 1 else (min(d0, d1) if n_slices == 2 else min(d0, d1, d2))
    max_warps = _prev_pow2(
        min(
            max(1, (bh // 16) * (bk // 16)),
            max(1, (bh // 16) * (d_min // 16)),
            max(1, (bk // 16) * (d_min // 16)),
        )
    )
    desired_warps = 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, threads


def _get_fwd_pooled_ffi(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int,
    num_splits: int,
    threads: int,
    save_lse: bool = False,
):
    key = (
        batch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        num_selected,
        kpool,
        bool(has_positions),
        bool(include_tail),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        block_h,
        num_splits,
        threads,
        bool(save_lse),
    )
    with _LOCK:
        cached = _FWD_POOLED_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_fwd_pooled_prim_func(
            batch=batch,
            seq_q=seq_q,
            seq_kv=seq_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            num_selected=num_selected,
            kpool=kpool,
            has_positions=has_positions,
            include_tail=include_tail,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=block_h,
            num_splits=num_splits,
            threads=threads,
            save_lse=bool(save_lse),
        )
        rows = batch * seq_q
        out_dtype = dtype if num_splits == 1 else jnp.float32
        stat_shape = (rows, num_heads, num_splits) if (num_splits > 1 or save_lse) else (1, 1, 1)
        out_specs = (
            jax.ShapeDtypeStruct((rows, num_heads, num_splits, head_dim), out_dtype),
            jax.ShapeDtypeStruct(stat_shape, jnp.float32),
            jax.ShapeDtypeStruct(stat_shape, jnp.float32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_specs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _FWD_POOLED_CACHE[key] = ffi
        return ffi


def _get_fwd_ffi(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    num_splits: int,
    num_stages: int,
    threads: int,
    save_lse: bool = False,
):
    key = (
        batch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        num_selected,
        kpool,
        bool(has_positions),
        bool(include_tail),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        block_h,
        block_k,
        num_splits,
        num_stages,
        threads,
        bool(save_lse),
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_fwd_prim_func(
            batch=batch,
            seq_q=seq_q,
            seq_kv=seq_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            num_selected=num_selected,
            kpool=kpool,
            has_positions=has_positions,
            include_tail=include_tail,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=block_h,
            block_k=block_k,
            num_splits=num_splits,
            num_stages=num_stages,
            threads=threads,
            save_lse=bool(save_lse),
        )
        rows = batch * seq_q
        out_dtype = dtype if num_splits == 1 else jnp.float32
        stat_shape = (rows, num_heads, num_splits) if (num_splits > 1 or save_lse) else (1, 1, 1)
        out_specs = (
            jax.ShapeDtypeStruct((rows, num_heads, num_splits, head_dim), out_dtype),
            jax.ShapeDtypeStruct(stat_shape, jnp.float32),
            jax.ShapeDtypeStruct(stat_shape, jnp.float32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_specs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_large_d_ffi(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    save_lse: bool = False,
):
    bh = 32 if num_heads >= 32 else 16
    bk = 32
    bd = 128
    key = (
        batch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        num_selected,
        kpool,
        bool(has_positions),
        bool(include_tail),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bh,
        bk,
        bd,
        bool(save_lse),
    )
    with _LOCK:
        cached = _LARGE_D_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_fwd_large_d_prim_func(
            batch=batch,
            seq_q=seq_q,
            seq_kv=seq_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            num_selected=num_selected,
            kpool=kpool,
            has_positions=has_positions,
            include_tail=include_tail,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            block_d=bd,
            save_lse=bool(save_lse),
        )
        rows = batch * seq_q
        lse_shape = (rows, num_heads) if save_lse else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct(lse_shape, jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _LARGE_D_CACHE[key] = ffi
        return ffi


def _get_splitk_reduce_ffi(
    num_rows: int,
    num_heads: int,
    head_dim: int,
    num_splits: int,
    dtype,
    save_lse: bool = False,
):
    block_d = 128 if head_dim >= 128 else 64
    key = (num_rows, num_heads, head_dim, num_splits, str(jnp.dtype(dtype)), block_d, bool(save_lse))
    with _LOCK:
        cached = _REDUCE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_splitk_reduce_prim_func(
            num_rows=num_rows,
            num_heads=num_heads,
            head_dim=head_dim,
            num_splits=num_splits,
            dtype=dtype,
            block_d=block_d,
            save_lse=bool(save_lse),
        )
        lse_shape = (num_rows, num_heads) if save_lse else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct(lse_shape, jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _REDUCE_CACHE[key] = ffi
        return ffi


def _get_delta_ffi(num_rows: int, num_heads: int, head_dim: int, dtype):
    key = (num_rows, num_heads, head_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _DELTA_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_bwd_delta_prim_func(
            num_rows=num_rows,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_rows, num_heads), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DELTA_CACHE[key] = ffi
        return ffi


def _get_zero_fill_ffi(n_elems: int, anchor_dtype):
    key = (int(n_elems), str(jnp.dtype(anchor_dtype)))
    with _LOCK:
        cached = _ZERO_FILL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_zero_fill_prim_func(n_elems=int(n_elems), anchor_dtype=anchor_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ZERO_FILL_CACHE[key] = ffi
        return ffi


def _get_cast_ffi(n_elems: int, in_dtype, out_dtype):
    key = (int(n_elems), str(jnp.dtype(in_dtype)), str(jnp.dtype(out_dtype)))
    with _LOCK:
        cached = _CAST_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_cast_prim_func(n_elems=int(n_elems), in_dtype=in_dtype, out_dtype=out_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CAST_CACHE[key] = ffi
        return ffi


def _get_bwd_ffi(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
):
    bh, bk, threads = _select_bwd_params(num_heads, head_dim, dtype)
    key = (
        batch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        num_selected,
        kpool,
        bool(has_positions),
        bool(include_tail),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bh,
        bk,
        threads,
    )
    with _LOCK:
        cached = _BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_bwd_prim_func(
            batch=batch,
            seq_q=seq_q,
            seq_kv=seq_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            num_selected=num_selected,
            kpool=kpool,
            has_positions=has_positions,
            include_tail=include_tail,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        rows = batch * seq_q
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, seq_kv, head_dim), jnp.float32),
            ),
            input_output_aliases={7: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _BWD_CACHE[key] = ffi
        return ffi


def _get_bwd_large_d_ffi(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
):
    bh = 32 if num_heads >= 32 else 16
    bk = 32
    bd = 128
    key = (
        batch,
        seq_q,
        seq_kv,
        num_heads,
        head_dim,
        num_selected,
        kpool,
        bool(has_positions),
        bool(include_tail),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bh,
        bk,
        bd,
    )
    with _LOCK:
        cached = _BWD_LARGE_D_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_gather_bwd_large_d_prim_func(
            batch=batch,
            seq_q=seq_q,
            seq_kv=seq_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            num_selected=num_selected,
            kpool=kpool,
            has_positions=has_positions,
            include_tail=include_tail,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            block_d=bd,
        )
        rows = batch * seq_q
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, seq_kv, head_dim), jnp.float32),
            ),
            input_output_aliases={7: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_GATHER_PASS_CONFIGS,
        )
        _BWD_LARGE_D_CACHE[key] = ffi
        return ffi


def _run_fwd_impl(
    query: jax.Array,
    latent: jax.Array,
    indices: jax.Array,
    positions: jax.Array | None,
    *,
    kpool: int,
    softmax_scale: float | None,
    include_tail: bool,
    save_lse: bool,
) -> tuple[jax.Array, jax.Array]:
    b, n, h, d = (int(x) for x in query.shape)
    s = int(latent.shape[1])
    k_sel = int(indices.shape[-1])
    kp = int(kpool)
    rows = b * n
    scale = float(d**-0.5 if softmax_scale is None else softmax_scale)
    q_3d = query.reshape(rows, h, d)
    if k_sel > 0:
        idx_2d = indices.astype(jnp.int32).reshape(rows, k_sel)
    else:
        idx_2d = jnp.empty((rows, 1), dtype=jnp.int32)

    has_positions = positions is not None
    pos_1d = positions.astype(jnp.int32).reshape(rows) if has_positions else jnp.empty((1,), dtype=jnp.int32)

    if d > 768:
        ffi = _get_large_d_ffi(
            batch=b,
            seq_q=n,
            seq_kv=s,
            num_heads=h,
            head_dim=d,
            num_selected=k_sel,
            kpool=kp,
            has_positions=has_positions,
            include_tail=bool(include_tail),
            softmax_scale=scale,
            dtype=latent.dtype,
            save_lse=save_lse,
        )
        out, lse = ffi(q_3d, latent, idx_2d, pos_1d)
        return out.reshape(b, n, h, d), lse

    is_fp32 = latent.dtype == jnp.float32
    use_pooled = (
        kp in (16, 32, 64) and s >= kp and (s % kp) == 0 and (d % 16) == 0 and (not is_fp32) and (b * s * d) < (1 << 30)
    )
    bh, bk, splits, num_stages, threads = _select_launch_params(
        rows,
        h,
        d,
        k_sel,
        kp,
        is_fp32=is_fp32,
        use_pooled=use_pooled,
    )
    if use_pooled:
        latent_pools = latent.reshape(b * (s // kp), kp, d)
        fwd_ffi = _get_fwd_pooled_ffi(
            batch=b,
            seq_q=n,
            seq_kv=s,
            num_heads=h,
            head_dim=d,
            num_selected=k_sel,
            kpool=kp,
            has_positions=has_positions,
            include_tail=bool(include_tail),
            softmax_scale=scale,
            dtype=latent.dtype,
            block_h=bh,
            num_splits=splits,
            threads=threads,
            save_lse=save_lse,
        )
        out_part, peak_part, denom_part = fwd_ffi(q_3d, latent_pools, idx_2d, pos_1d)
    else:
        fwd_ffi = _get_fwd_ffi(
            batch=b,
            seq_q=n,
            seq_kv=s,
            num_heads=h,
            head_dim=d,
            num_selected=k_sel,
            kpool=kp,
            has_positions=has_positions,
            include_tail=bool(include_tail),
            softmax_scale=scale,
            dtype=latent.dtype,
            block_h=bh,
            block_k=bk,
            num_splits=splits,
            num_stages=num_stages,
            threads=threads,
            save_lse=save_lse,
        )
        out_part, peak_part, denom_part = fwd_ffi(q_3d, latent, idx_2d, pos_1d)

    if splits == 1:
        lse = peak_part.reshape(rows, h) if save_lse else peak_part.reshape(1, 1)
        return out_part.reshape(b, n, h, d), lse

    reduce_ffi = _get_splitk_reduce_ffi(rows, h, d, splits, latent.dtype, save_lse=save_lse)
    out, lse = reduce_ffi(out_part, peak_part, denom_part)
    return out.reshape(b, n, h, d), lse


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6))
def _dsa_gather_vjp(
    query: jax.Array,
    latent: jax.Array,
    indices: jax.Array,
    positions: jax.Array | None,
    kpool: int,
    softmax_scale: float | None,
    include_tail: bool,
) -> jax.Array:
    out, _ = _run_fwd_impl(
        query,
        latent,
        indices,
        positions,
        kpool=kpool,
        softmax_scale=softmax_scale,
        include_tail=include_tail,
        save_lse=False,
    )
    return out


def _dsa_gather_vjp_fwd(
    query: jax.Array,
    latent: jax.Array,
    indices: jax.Array,
    positions: jax.Array | None,
    kpool: int,
    softmax_scale: float | None,
    include_tail: bool,
):
    out, lse = _run_fwd_impl(
        query,
        latent,
        indices,
        positions,
        kpool=kpool,
        softmax_scale=softmax_scale,
        include_tail=include_tail,
        save_lse=True,
    )
    return out, (query, latent, indices, positions, out, lse)


def _dsa_gather_vjp_bwd(
    kpool: int,
    softmax_scale: float | None,
    include_tail: bool,
    residuals,
    do: jax.Array,
):
    query, latent, indices, positions, out, lse = residuals
    b, n, h, d = (int(x) for x in query.shape)
    s = int(latent.shape[1])
    k_sel = int(indices.shape[-1])
    kp = int(kpool)
    rows = b * n
    scale = float(d**-0.5 if softmax_scale is None else softmax_scale)

    q_3d = query.reshape(rows, h, d)
    o_3d = out.reshape(rows, h, d)
    do_flat = do.reshape(rows * h * d)
    if jnp.dtype(do.dtype) != jnp.dtype(latent.dtype):
        do_3d = _get_cast_ffi(rows * h * d, do.dtype, latent.dtype)(do_flat).reshape(rows, h, d)
    else:
        do_3d = do.reshape(rows, h, d)

    if k_sel > 0:
        idx_2d = indices.astype(jnp.int32).reshape(rows, k_sel)
    else:
        idx_2d = jnp.empty((rows, 1), dtype=jnp.int32)
    has_positions = positions is not None
    pos_1d = positions.astype(jnp.int32).reshape(rows) if has_positions else jnp.empty((1,), dtype=jnp.int32)

    delta = _get_delta_ffi(rows, h, d, latent.dtype)(o_3d, do_3d)
    anchor = latent.reshape(-1)[0:1]
    zero_dlat = _get_zero_fill_ffi(b * s * d, anchor.dtype)(anchor).reshape(b, s, d)

    if d > 768:
        bwd_ffi = _get_bwd_large_d_ffi(
            batch=b,
            seq_q=n,
            seq_kv=s,
            num_heads=h,
            head_dim=d,
            num_selected=k_sel,
            kpool=kp,
            has_positions=has_positions,
            include_tail=bool(include_tail),
            softmax_scale=scale,
            dtype=latent.dtype,
        )
    else:
        bwd_ffi = _get_bwd_ffi(
            batch=b,
            seq_q=n,
            seq_kv=s,
            num_heads=h,
            head_dim=d,
            num_selected=k_sel,
            kpool=kp,
            has_positions=has_positions,
            include_tail=bool(include_tail),
            softmax_scale=scale,
            dtype=latent.dtype,
        )

    dq_3d, dlat_f32 = bwd_ffi(q_3d, latent, do_3d, lse, delta, idx_2d, pos_1d, zero_dlat)
    if jnp.dtype(latent.dtype) != jnp.dtype(jnp.float32):
        dlat = _get_cast_ffi(b * s * d, jnp.float32, latent.dtype)(dlat_f32.reshape(b * s * d)).reshape(b, s, d)
    else:
        dlat = dlat_f32
    return dq_3d.reshape(b, n, h, d), dlat, None, None


_dsa_gather_vjp.defvjp(_dsa_gather_vjp_fwd, _dsa_gather_vjp_bwd)


def dsa_gather_attention_tilelang(
    query: jax.Array,
    latent: jax.Array,
    indices: jax.Array,
    positions: jax.Array | None,
    *,
    kpool: int,
    softmax_scale: float | None,
    include_tail: bool,
) -> jax.Array:
    """Execute differentiable native TileLang single-pass Flash-DSA gather attention."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang dsa_gather_attention requires both `tilelang` and `jax_tvm_ffi`.")

    b, n, h, d = (int(x) for x in query.shape)
    s = int(latent.shape[1])
    if min(b, n, h, d, s) == 0:
        return query.astype(latent.dtype)

    return _dsa_gather_vjp(
        query,
        latent,
        indices,
        positions,
        int(kpool),
        None if softmax_scale is None else float(softmax_scale),
        bool(include_tail),
    )
