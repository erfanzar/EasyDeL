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

"""JAX glue and ``custom_vjp`` for native TileLang pool-bitmap block-sparse DSA attention."""

from __future__ import annotations

import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support

from ..._xla.dsa_sparse_attention._tables import parse_sparse_mode
from ._kernel import (
    _dtype_str,
    _elem_bytes,
    _split_head_dim,
    make_build_active_blocks_prim_func,
    make_bwd_delta_prim_func,
    make_cast_prim_func,
    make_dsa_sparse_bwd_fp32_prim_func,
    make_dsa_sparse_bwd_prim_func,
    make_dsa_sparse_fwd_fp32_prim_func,
    make_dsa_sparse_fwd_prim_func,
    make_pack_pool_bits_prim_func,
    make_zero_fill_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SPARSE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_PACK_CACHE: dict[tuple, callable] = {}
_ACTIVE_CACHE: dict[tuple, callable] = {}
_FWD_CACHE: dict[tuple, callable] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_DELTA_CACHE: dict[tuple, callable] = {}
_ZERO_FILL_CACHE: dict[tuple, callable] = {}
_CAST_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _prev_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v.bit_length() - 1)


def _select_tile_params(head_dim: int, dtype) -> tuple[int, int, int]:
    """Select SMEM-safe shared ``(bm, bn, threads)`` for both sparse forward and fused backward."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    if is_fp32:
        return 32, 32, 128

    d_pad, n_slices, d0, d1, d2 = _split_head_dim(head_dim, ts)

    if head_dim <= 256:
        bm, bn = 64, 32
    else:
        bm, bn = 32, 32

    def _bwd_smem(m_t: int, n_t: int) -> int:
        return ((2 * m_t + n_t) * d_pad + 2 * m_t * n_t) * elem_b + n_t * d0 * 4 + m_t * n_t * 4 + 4 * 1024

    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    while _bwd_smem(bm, bn) > smem_budget and bm > 16:
        bm //= 2
    while _bwd_smem(bm, bn) > smem_budget and bn > 16:
        bn //= 2

    d_min = d0 if n_slices == 1 else (min(d0, d1) if n_slices == 2 else min(d0, d1, d2))
    # Cap warps to bm // 16 so FullRow (n_warp == 1) stays active for every tile
    # size (e.g. BM=64 -> 4 warps / 128 threads; BM=32 -> 2 warps / 64 threads),
    # keeping intra-warp softmax reductions and S_frag/O_acc row layouts aligned.
    max_warps = _prev_pow2(
        min(
            max(1, bm // 16),
            max(1, (bm // 16) * (bn // 16)),
            max(1, (bm // 16) * (d_min // 16)),
            max(1, (bn // 16) * (d_min // 16)),
        )
    )
    threads = max(32, min(4, max_warps) * 32)
    return bm, bn, threads


def _get_pack_ffi(batch: int, seq_len: int, num_pools: int):
    num_words = max(1, (num_pools + 31) // 32)
    key = (batch, seq_len, num_pools)
    with _LOCK:
        cached = _PACK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_pack_pool_bits_prim_func(batch=batch, seq_len=seq_len, num_pools=num_pools)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len, num_words), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PACK_CACHE[key] = ffi
        return ffi


def _get_active_blocks_ffi(
    *,
    batch: int,
    seq_len: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    block_q: int,
    block_kv: int,
    bm: int,
    bn: int,
    mode_kind: str,
    budget: int,
):
    n_bm = (seq_len + bm - 1) // bm
    n_bn = (seq_len + bn - 1) // bn
    key = (batch, seq_len, num_words, num_tails, bool(has_tails), kpool, block_q, block_kv, bm, bn, mode_kind, budget)
    with _LOCK:
        cached = _ACTIVE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_build_active_blocks_prim_func(
            batch=batch,
            seq_len=seq_len,
            num_words=num_words,
            num_tails=num_tails,
            has_tails=has_tails,
            kpool=kpool,
            block_q=block_q,
            block_kv=block_kv,
            bm=bm,
            bn=bn,
            mode_kind=mode_kind,
            budget=budget,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, n_bm), jnp.int32),
                jax.ShapeDtypeStruct((batch, n_bm, n_bn), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _ACTIVE_CACHE[key] = ffi
        return ffi


def _get_fwd_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    bm: int,
    bn: int,
    softmax_scale: float,
    dtype,
    threads: int,
):
    key = (
        batch,
        num_heads,
        seq_len,
        head_dim,
        num_words,
        num_tails,
        bool(has_tails),
        kpool,
        bm,
        bn,
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        threads,
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
            prim = make_dsa_sparse_fwd_fp32_prim_func(
                batch=batch,
                num_heads=num_heads,
                seq_len=seq_len,
                head_dim=head_dim,
                num_words=num_words,
                num_tails=num_tails,
                has_tails=has_tails,
                kpool=kpool,
                bm=bm,
                bn=bn,
                softmax_scale=softmax_scale,
                threads=threads,
            )
        else:
            prim = make_dsa_sparse_fwd_prim_func(
                batch=batch,
                num_heads=num_heads,
                seq_len=seq_len,
                head_dim=head_dim,
                num_words=num_words,
                num_tails=num_tails,
                has_tails=has_tails,
                kpool=kpool,
                bm=bm,
                bn=bn,
                softmax_scale=softmax_scale,
                dtype=dtype,
                threads=threads,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_heads, seq_len, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_bwd_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    num_ste_pools: int,
    has_ste: bool,
    bm: int,
    bn: int,
    softmax_scale: float,
    dtype,
    threads: int,
):
    key = (
        batch,
        num_heads,
        seq_len,
        head_dim,
        num_words,
        num_tails,
        bool(has_tails),
        kpool,
        num_ste_pools,
        bool(has_ste),
        bm,
        bn,
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        threads,
    )
    with _LOCK:
        cached = _BWD_CACHE.get(key)
        if cached is not None:
            return cached
        if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
            prim = make_dsa_sparse_bwd_fp32_prim_func(
                batch=batch,
                num_heads=num_heads,
                seq_len=seq_len,
                head_dim=head_dim,
                num_words=num_words,
                num_tails=num_tails,
                has_tails=has_tails,
                kpool=kpool,
                num_ste_pools=num_ste_pools,
                has_ste=has_ste,
                bm=bm,
                bn=bn,
                softmax_scale=softmax_scale,
                threads=threads,
            )
        else:
            prim = make_dsa_sparse_bwd_prim_func(
                batch=batch,
                num_heads=num_heads,
                seq_len=seq_len,
                head_dim=head_dim,
                num_words=num_words,
                num_tails=num_tails,
                has_tails=has_tails,
                kpool=kpool,
                num_ste_pools=num_ste_pools,
                has_ste=has_ste,
                bm=bm,
                bn=bn,
                softmax_scale=softmax_scale,
                dtype=dtype,
                threads=threads,
            )
        ste_shape = (batch, seq_len, num_ste_pools) if has_ste else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_heads, seq_len, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, seq_len, head_dim), jnp.float32),
                jax.ShapeDtypeStruct(ste_shape, jnp.float32),
            ),
            input_output_aliases={9: 1, 10: 2},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _BWD_CACHE[key] = ffi
        return ffi


def _get_delta_ffi(batch: int, num_heads: int, seq_len: int, head_dim: int, dtype):
    key = (batch, num_heads, seq_len, head_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _DELTA_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_delta_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len), jnp.float32),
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
        prim = make_zero_fill_prim_func(n_elems=int(n_elems), anchor_dtype=anchor_dtype)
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
        prim = make_cast_prim_func(n_elems=int(n_elems), in_dtype=in_dtype, out_dtype=out_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CAST_CACHE[key] = ffi
        return ffi


def _zero_f32(anchor: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
    a1 = anchor.reshape(-1)[0:1]
    return _get_zero_fill_ffi(n_elems, a1.dtype)(a1).reshape(shape)


def _cast_flat(x: jax.Array, out_dtype) -> jax.Array:
    if jnp.dtype(x.dtype) == jnp.dtype(out_dtype):
        return x
    n_elems = 1
    for dim in x.shape:
        n_elems *= int(dim)
    return _get_cast_ffi(n_elems, x.dtype, out_dtype)(x.reshape(n_elems)).reshape(x.shape)


@partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14))
def _dsa_sparse_core(
    query: jax.Array,
    latent: jax.Array,
    pool_bits: jax.Array,
    tails_buf: jax.Array,
    active_count: jax.Array,
    active_list: jax.Array,
    ste_pool: jax.Array | None,
    kpool: int,
    softmax_scale: float,
    has_tails: bool,
    ste_num_pools: int,
    ste_dtype,
    bm: int,
    bn: int,
    threads: int,
) -> jax.Array:
    _ = (ste_pool, ste_num_pools, ste_dtype)
    b, h, s, d = (int(x) for x in query.shape)
    w = int(pool_bits.shape[-1])
    t_tails = int(tails_buf.shape[-1]) if has_tails else 1
    fwd_ffi = _get_fwd_ffi(
        batch=b,
        num_heads=h,
        seq_len=s,
        head_dim=d,
        num_words=w,
        num_tails=t_tails,
        has_tails=has_tails,
        kpool=kpool,
        bm=bm,
        bn=bn,
        softmax_scale=softmax_scale,
        dtype=latent.dtype,
        threads=threads,
    )
    out, _ = fwd_ffi(query, latent, pool_bits, tails_buf, active_count, active_list)
    return out


def _dsa_sparse_core_fwd(
    query: jax.Array,
    latent: jax.Array,
    pool_bits: jax.Array,
    tails_buf: jax.Array,
    active_count: jax.Array,
    active_list: jax.Array,
    ste_pool: jax.Array | None,
    kpool: int,
    softmax_scale: float,
    has_tails: bool,
    ste_num_pools: int,
    ste_dtype,
    bm: int,
    bn: int,
    threads: int,
):
    _ = (ste_pool, ste_num_pools, ste_dtype)
    b, h, s, d = (int(x) for x in query.shape)
    w = int(pool_bits.shape[-1])
    t_tails = int(tails_buf.shape[-1]) if has_tails else 1
    fwd_ffi = _get_fwd_ffi(
        batch=b,
        num_heads=h,
        seq_len=s,
        head_dim=d,
        num_words=w,
        num_tails=t_tails,
        has_tails=has_tails,
        kpool=kpool,
        bm=bm,
        bn=bn,
        softmax_scale=softmax_scale,
        dtype=latent.dtype,
        threads=threads,
    )
    out, lse = fwd_ffi(query, latent, pool_bits, tails_buf, active_count, active_list)
    return out, (query, latent, pool_bits, tails_buf, active_count, active_list, out, lse)


def _dsa_sparse_core_bwd(
    kpool: int,
    softmax_scale: float,
    has_tails: bool,
    ste_num_pools: int,
    ste_dtype,
    bm: int,
    bn: int,
    threads: int,
    residuals,
    do: jax.Array,
):
    query, latent, pool_bits, tails_buf, active_count, active_list, out, lse = residuals
    b, h, s, d = (int(x) for x in query.shape)
    w = int(pool_bits.shape[-1])
    t_tails = int(tails_buf.shape[-1]) if has_tails else 1
    has_ste = int(ste_num_pools) > 0
    p_ste = int(ste_num_pools) if has_ste else 1

    do_t = _cast_flat(do, latent.dtype)
    delta = _get_delta_ffi(b, h, s, d, latent.dtype)(out, do_t)
    zero_dlat = _zero_f32(latent, (b, s, d))
    zero_dste = _zero_f32(latent, (b, s, p_ste) if has_ste else (1, 1, 1))

    bwd_ffi = _get_bwd_ffi(
        batch=b,
        num_heads=h,
        seq_len=s,
        head_dim=d,
        num_words=w,
        num_tails=t_tails,
        has_tails=has_tails,
        kpool=kpool,
        num_ste_pools=p_ste,
        has_ste=has_ste,
        bm=bm,
        bn=bn,
        softmax_scale=softmax_scale,
        dtype=latent.dtype,
        threads=threads,
    )
    dq, dlat_f32, dste_f32 = bwd_ffi(
        query,
        latent,
        do_t,
        lse,
        delta,
        pool_bits,
        tails_buf,
        active_count,
        active_list,
        zero_dlat,
        zero_dste,
    )
    dlat = _cast_flat(dlat_f32, latent.dtype)
    dste = _cast_flat(dste_f32, ste_dtype) if has_ste else None
    return dq, dlat, None, None, None, None, dste


_dsa_sparse_core.defvjp(_dsa_sparse_core_fwd, _dsa_sparse_core_bwd)


def dsa_sparse_attention_tilelang(
    query: jax.Array,
    latent: jax.Array,
    pool_mask: jax.Array,
    tails: jax.Array | None,
    ste_pool: jax.Array | None,
    *,
    kpool: int,
    softmax_scale: float | None,
    mode: str,
    block_q: int,
    block_kv: int,
) -> jax.Array:
    """Execute differentiable native TileLang pool-bitmap block-sparse DSA attention."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang dsa_sparse_attention requires both `tilelang` and `jax_tvm_ffi`.")

    b, h, s, d = (int(x) for x in query.shape)
    if min(b, h, s, d) == 0:
        return query.astype(latent.dtype)

    scale = float(d**-0.5 if softmax_scale is None else softmax_scale)
    mode_kind, budget = parse_sparse_mode(mode)
    bm, bn, threads = _select_tile_params(d, latent.dtype)

    if pool_mask.dtype == jnp.bool_:
        num_pools = int(pool_mask.shape[-1])
        if num_pools == 0:
            pool_bits = jax.lax.bitcast_convert_type(_zero_f32(latent, (b, s, 1)), jnp.int32)
        else:
            pool_bits = _get_pack_ffi(b, s, num_pools)(pool_mask.astype(jnp.uint8))
    elif pool_mask.dtype == jnp.uint32:
        pool_bits = jax.lax.bitcast_convert_type(pool_mask, jnp.int32)
    else:
        pool_bits = pool_mask.astype(jnp.int32)
    pool_bits = jax.lax.stop_gradient(pool_bits)

    has_tails = (tails is not None) and (int(tails.shape[-1]) > 0)
    if has_tails:
        tails_buf = jax.lax.stop_gradient(tails.astype(jnp.int32))
        num_tails = int(tails_buf.shape[-1])
    else:
        tails_buf = pool_bits[0:1, 0:1, 0:1]
        num_tails = 1

    active_ffi = _get_active_blocks_ffi(
        batch=b,
        seq_len=s,
        num_words=int(pool_bits.shape[-1]),
        num_tails=num_tails,
        has_tails=has_tails,
        kpool=int(kpool),
        block_q=int(block_q),
        block_kv=int(block_kv),
        bm=bm,
        bn=bn,
        mode_kind=mode_kind,
        budget=budget,
    )
    active_count, active_list = active_ffi(pool_bits, tails_buf)
    active_count = jax.lax.stop_gradient(active_count)
    active_list = jax.lax.stop_gradient(active_list)

    ste_num_pools = 0 if ste_pool is None else int(ste_pool.shape[-1])
    ste_dtype = jnp.float32 if ste_pool is None else jnp.dtype(ste_pool.dtype)

    return _dsa_sparse_core(
        query,
        latent,
        pool_bits,
        tails_buf,
        active_count,
        active_list,
        ste_pool,
        int(kpool),
        scale,
        has_tails,
        ste_num_pools,
        ste_dtype,
        bm,
        bn,
        threads,
    )
