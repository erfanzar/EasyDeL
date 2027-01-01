# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""JAX glue around TileLang fused cross-entropy prim_funcs (single-shard, Split-V, dense, vocab-parallel)."""

from __future__ import annotations

import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    make_ce_bwd_dense_prim_func,
    make_ce_bwd_prim_func,
    make_ce_dlogits_prim_func,
    make_ce_fwd_dense_prim_func,
    make_ce_fwd_only_prim_func,
    make_ce_fwd_splitv_part_prim_func,
    make_ce_fwd_splitv_reduce_prim_func,
    make_ce_partial_stats_prim_func,
    make_fused_ce_prim_func,
)

_DEFAULT_COMPILE_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_COMPILE_FLAGS = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--use_fast_math")
_SM100_SAFE_PASS_CONFIGS = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
_FAST_MATH_PASS_CONFIGS = {"tl.enable_fast_math": True, **_SM100_SAFE_PASS_CONFIGS}
_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()
_DEFAULT_BLOCK_V, _DEFAULT_BLOCK_M, _DEFAULT_THREADS = 2048, 1, 256


def _is_low_prec(dtype) -> bool:
    return jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))


def _pass_configs_for_dtype(dtype) -> dict[str, bool]:
    return _FAST_MATH_PASS_CONFIGS if _is_low_prec(dtype) else _SM100_SAFE_PASS_CONFIGS


def _compile_flags_for_dtype(dtype) -> tuple[str, ...]:
    return _FAST_MATH_COMPILE_FLAGS if _is_low_prec(dtype) else _DEFAULT_COMPILE_FLAGS


def _vec_width_for_dtype(dtype) -> int:
    return 8 if int(jnp.dtype(dtype).itemsize) == 2 else 4


def _default_block_v(vocab_size: int) -> int:
    return 256 if vocab_size <= 1024 else (1024 if vocab_size <= 8192 else 2048)


def _threads_for_ce(block_v: int) -> int:
    return 256 if block_v >= 2048 else 128


def _split_v_for_ce_fwd(num_rows: int, vocab_size: int, threads: int, vec: int, use_vec_3d: bool) -> int:
    """Choose Split-V factor for small ``N`` and wide ``V`` to saturate all GPU SMs."""
    if not use_vec_3d or num_rows <= 0 or num_rows > 1024 or vocab_size < 32768:
        return 1
    chunks_total = (vocab_size // vec + threads - 1) // threads
    if chunks_total < 16:
        return 1
    split_v = 4 if num_rows > 512 else (8 if num_rows >= 256 else 16)
    while split_v > 1 and chunks_total < split_v * 4:
        split_v //= 2
    if split_v <= 1:
        return 1
    cps = (chunks_total + split_v - 1) // split_v
    return (chunks_total + cps - 1) // cps


def _cached_ffi(tag: str, key: tuple, make_prim, kw: dict, out_sd, pass_cfg=None, flags=_DEFAULT_COMPILE_FLAGS):
    ck = (tag, *key)
    with _LOCK:
        if (ffi := _CACHE.get(ck)) is not None:
            return ffi
        prim = make_prim(**kw)
        _CACHE[ck] = ffi = build_tilelang_call(
            prim, output_shape_dtype=out_sd, pass_configs=pass_cfg, compile_flags=flags
        )
        return ffi


def _ce_tile_params(n: int, v: int, block_v: int, block_m: int, threads: int):
    bv = int(block_v) if int(block_v) > 0 else _default_block_v(v)
    bm0 = int(block_m) if int(block_m) > 0 else _DEFAULT_BLOCK_M
    return bv, (1 if n % bm0 != 0 else bm0), (int(threads) if int(threads) > 0 else _threads_for_ce(bv))


def _get_fwd_3d(n: int, v: int, sv: int, dt, ign: int, ls: float, zl: float, *, threads: int):
    pc, fl, s, f32 = _pass_configs_for_dtype(dt), _compile_flags_for_dtype(dt), jax.ShapeDtypeStruct, jnp.float32
    nsl = float(ls) > 0.0
    sl_sh = (n, sv) if (sv > 1 and nsl) else (1, 1)
    s1 = (s((n,), f32), s((n,), f32), s((n,), f32), s((1, 1), f32))
    sm = (s((n, sv), f32), s((n, sv), f32), s((n, sv), jnp.int32), s(sl_sh, f32))
    ign_k, ls_k, zl_k = (int(ign), float(ls), float(zl)) if sv == 1 else (0, nsl, 0.0)
    key = (n, v, sv, threads, str(jnp.dtype(dt)), ign_k, ls_k, zl_k, bool(pc), fl)
    kw = dict(num_rows=n, vocab_size=v, split_v=sv, dtype=dt, ignore_index=int(ign))
    kw.update(label_smoothing=float(ls), z_loss=float(zl), threads=threads)
    return _cached_ffi("f3d", key, make_ce_fwd_splitv_part_prim_func, kw, s1 if sv == 1 else sm, pc, fl)


def _get_fwd_splitv_reduce(n: int, v: int, sv: int, dt, ign: int, ls: float, zl: float):
    pc, fl, s, f32 = _pass_configs_for_dtype(dt), _compile_flags_for_dtype(dt), jax.ShapeDtypeStruct, jnp.float32
    key = (n, v, sv, str(jnp.dtype(dt)), int(ign), float(ls), float(zl), bool(pc), fl)
    kw = dict(num_rows=n, vocab_size=v, split_v=sv, dtype=dt, ignore_index=int(ign))
    kw.update(label_smoothing=float(ls), z_loss=float(zl))
    return _cached_ffi("fred", key, make_ce_fwd_splitv_reduce_prim_func, kw, (s((n,), f32),) * 3, pc, fl)


def _run_ce_fwd_only(logits_2d, targets_1d, weights_1d, *, ignore_index, label_smoothing, z_loss, block_v, block_m):
    """Dispatch single-launch or 2-stage Split-V TileLang CE forward."""
    n, v, dt = *logits_2d.shape, logits_2d.dtype
    vec, bv = _vec_width_for_dtype(dt), int(block_v) if int(block_v) > 0 else _default_block_v(v)
    th, t_i32 = _threads_for_ce(bv), targets_1d.astype(jnp.int32)
    if (v % vec) == 0:
        l_in, sv = logits_2d.reshape(n, v // vec, vec), _split_v_for_ce_fwd(n, v, th, vec, True)
        ffi = _get_fwd_3d(n, v, sv, dt, ignore_index, label_smoothing, z_loss, threads=th)
        if sv == 1:
            return ffi(l_in, t_i32, weights_1d)[:3]
        parts = ffi(l_in, jnp.empty((1,), jnp.int32), weights_1d)
        rfn = _get_fwd_splitv_reduce(n, v, sv, dt, ignore_index, label_smoothing, z_loss)
        return rfn(l_in, t_i32, weights_1d, *parts)
    fn = _get_fwd_only(n, v, dt, ignore_index, label_smoothing, z_loss, block_v=int(block_v), block_m=int(block_m))
    return fn(logits_2d, t_i32, weights_1d)


def _get_fwd(n: int, v: int, dt, ign: int):
    bv, pc, s = _default_block_v(v), _pass_configs_for_dtype(dt), jax.ShapeDtypeStruct
    key = (n, v, bv, str(jnp.dtype(dt)), int(ign), bool(pc))
    kw = dict(num_rows=n, vocab_size=v, block_v=bv, dtype=dt, ignore_index=int(ign))
    return _cached_ffi("fwd", key, make_fused_ce_prim_func, kw, (s((n,), jnp.float32), s((n, v), dt)), pc)


def _get_fwd_only(n, v, dt, ign, ls=0.0, zl=0.0, *, block_v, block_m, threads=0, use_vec_3d=False):
    bv, bm, th = _ce_tile_params(n, v, block_v, block_m, threads)
    if bool(use_vec_3d) and ((v % _vec_width_for_dtype(dt)) == 0):
        ffi = _get_fwd_3d(n, v, 1, dt, ign, ls, zl, threads=th)
        return lambda l_in, t_in, w_in: ffi(l_in, t_in, w_in)[:3]
    pc, fl, s, f32 = _pass_configs_for_dtype(dt), _compile_flags_for_dtype(dt), jax.ShapeDtypeStruct, jnp.float32
    key = (n, v, bv, bm, th, str(jnp.dtype(dt)), int(ign), float(ls), float(zl), bool(pc), fl)
    kw = dict(num_rows=n, vocab_size=v, block_v=bv, dtype=dt, ignore_index=int(ign))
    kw.update(label_smoothing=float(ls), z_loss=float(zl), block_m=bm, threads=th, use_vec_3d=False)
    return _cached_ffi("fonly", key, make_ce_fwd_only_prim_func, kw, (s((n,), f32),) * 3, pc, fl)


def _get_bwd(n, v, dt, ign, ls=0.0, zl=0.0, *, block_v, block_m, threads=0, use_vec_3d=False):
    bv, bm, th = _ce_tile_params(n, v, block_v, block_m, threads)
    pc, fl, vec = _pass_configs_for_dtype(dt), _compile_flags_for_dtype(dt), _vec_width_for_dtype(dt)
    v3 = bool(use_vec_3d) and ((v % vec) == 0)
    key = (n, v, bv, bm, th, str(jnp.dtype(dt)), int(ign), float(ls), float(zl), bool(pc), fl, v3)
    out_sd = jax.ShapeDtypeStruct((n, v // vec, vec) if v3 else (n, v), dt)
    kw = dict(num_rows=n, vocab_size=v, block_v=bv, dtype=dt, ignore_index=int(ign))
    kw.update(label_smoothing=float(ls), z_loss=float(zl), block_m=bm, threads=th, use_vec_3d=v3)
    return _cached_ffi("bwd", key, make_ce_bwd_prim_func, kw, out_sd, pc, fl)


def _get_fwd_dense(n: int, v: int, dt, zl: float = 0.0):
    bv, bm, th, pc = _default_block_v(v), _DEFAULT_BLOCK_M, _DEFAULT_THREADS, _pass_configs_for_dtype(dt)
    key = (n, v, bv, bm, th, str(jnp.dtype(dt)), float(zl), bool(pc))
    kw = dict(num_rows=n, vocab_size=v, block_v=bv, dtype=dt, z_loss=float(zl), block_m=bm, threads=th)
    return _cached_ffi("fd", key, make_ce_fwd_dense_prim_func, kw, (jax.ShapeDtypeStruct((n,), jnp.float32),) * 2, pc)


def _get_bwd_dense(n: int, v: int, dt, zl: float = 0.0):
    bv, bm, th, pc = _default_block_v(v), _DEFAULT_BLOCK_M, _DEFAULT_THREADS, _pass_configs_for_dtype(dt)
    key = (n, v, bv, bm, th, str(jnp.dtype(dt)), float(zl), bool(pc))
    kw = dict(num_rows=n, vocab_size=v, block_v=bv, dtype=dt, z_loss=float(zl), block_m=bm, threads=th)
    return _cached_ffi("bd", key, make_ce_bwd_dense_prim_func, kw, jax.ShapeDtypeStruct((n, v), dt), pc)


def _get_partial_stats(n: int, vl: int, dt):
    bv, pc, s, f32 = _default_block_v(vl), _pass_configs_for_dtype(dt), jax.ShapeDtypeStruct, jnp.float32
    key = (n, vl, bv, str(jnp.dtype(dt)), bool(pc))
    kw = dict(num_rows=n, vocab_local=vl, block_v=bv, dtype=dt)
    return _cached_ffi("ps", key, make_ce_partial_stats_prim_func, kw, (s((n,), f32),) * 3, pc)


def _get_dlogits(n: int, vl: int, dt):
    bv, pc = _default_block_v(vl), _pass_configs_for_dtype(dt)
    key = (n, vl, bv, str(jnp.dtype(dt)), bool(pc))
    kw = dict(num_rows=n, vocab_local=vl, block_v=bv, dtype=dt)
    return _cached_ffi("dl", key, make_ce_dlogits_prim_func, kw, jax.ShapeDtypeStruct((n, vl), dt), pc)


def _flatten_logits(logits: jax.Array) -> tuple[jax.Array, tuple[int, ...]]:
    if logits.ndim < 2:
        raise ValueError(f"fused_cross_entropy expects rank>=2 logits; got shape {logits.shape}")
    return logits.reshape(-1, logits.shape[-1]), logits.shape[:-1]


def _per_token_weights(targets: jax.Array, weights: jax.Array | None, ignore_index: int) -> jax.Array:
    mask = (targets != ignore_index).astype(jnp.float32)
    return mask if weights is None else weights.astype(jnp.float32) * mask


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _fused_ce_core(logits_2d, targets_1d, weights_1d, ignore_index, label_smoothing, z_loss, block_v, block_m):
    kw = dict(
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        z_loss=z_loss,
        block_v=int(block_v),
        block_m=int(block_m),
    )
    loss, _lse, correct = _run_ce_fwd_only(logits_2d, targets_1d, weights_1d, **kw)
    return loss, correct


def _ce_fwd(logits_2d, targets_1d, weights_1d, ignore_index, label_smoothing, z_loss, block_v, block_m):
    kw = dict(
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        z_loss=z_loss,
        block_v=int(block_v),
        block_m=int(block_m),
    )
    loss, lse, correct = _run_ce_fwd_only(logits_2d, targets_1d, weights_1d, **kw)
    return (loss, correct), (logits_2d, jax.ad_checkpoint.checkpoint_name(lse, "ce_lse"), targets_1d, weights_1d)


def _ce_bwd(ignore_index, label_smoothing, z_loss, block_v, block_m, residual, dy):
    logits_2d, lse, targets_1d, weights_1d = residual
    n, v, vec = *logits_2d.shape, _vec_width_for_dtype(logits_2d.dtype)
    v3 = (v % vec) == 0
    bkw = dict(block_v=int(block_v), block_m=int(block_m), use_vec_3d=v3)
    bwd_ffi = _get_bwd(n, v, logits_2d.dtype, ignore_index, label_smoothing, z_loss, **bkw)
    l_in = logits_2d.reshape(n, v // vec, vec) if v3 else logits_2d
    dlogits = bwd_ffi(l_in, lse.astype(jnp.float32), targets_1d.astype(jnp.int32), weights_1d, dy[0].astype(jnp.float32))
    return (dlogits.reshape(n, v) if v3 else dlogits, None, None)


_fused_ce_core.defvjp(_ce_fwd, _ce_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _fused_ce_core_dense(
    logits_2d: jax.Array, soft_targets_2d: jax.Array, weights_1d: jax.Array, z_loss: float
) -> jax.Array:
    n, v = logits_2d.shape
    return _get_fwd_dense(n, v, logits_2d.dtype, z_loss)(logits_2d, soft_targets_2d.astype(logits_2d.dtype), weights_1d)[
        0
    ]


def _ce_dense_fwd(logits_2d, soft_targets_2d, weights_1d, z_loss):
    n, v, soft_cast = *logits_2d.shape, soft_targets_2d.astype(logits_2d.dtype)
    loss, lse = _get_fwd_dense(n, v, logits_2d.dtype, z_loss)(logits_2d, soft_cast, weights_1d)
    return loss, (logits_2d, soft_cast, jax.ad_checkpoint.checkpoint_name(lse, "ce_lse"), weights_1d)


def _ce_dense_bwd(z_loss, residual, dy):
    logits_2d, soft_targets_2d, lse, weights_1d = residual
    n, v = logits_2d.shape
    bwd_ffi = _get_bwd_dense(n, v, logits_2d.dtype, z_loss)
    dlogits = bwd_ffi(logits_2d, soft_targets_2d, lse.astype(jnp.float32), weights_1d, dy.astype(jnp.float32))
    dsoft = (-(weights_1d * dy).astype(jnp.float32)[:, None] * (logits_2d.astype(jnp.float32) - lse[:, None])).astype(
        soft_targets_2d.dtype
    )
    return (dlogits, dsoft, None)


_fused_ce_core_dense.defvjp(_ce_dense_fwd, _ce_dense_bwd)


def _tp_stats(logits_2d, targets_1d, weights_1d, vocab_start_arr, vocab_axis):
    n, v_local = logits_2d.shape
    local_max, local_se, local_tl = _get_partial_stats(n, v_local, logits_2d.dtype)(
        logits_2d, targets_1d.astype(jnp.int32), vocab_start_arr
    )
    global_max = jax.lax.pmax(local_max, vocab_axis)
    global_se = jax.lax.psum(local_se * jnp.exp(local_max - global_max), vocab_axis)
    global_tl = jax.lax.psum(local_tl, vocab_axis)
    per_row = ((jnp.log(global_se) + global_max) - global_tl) * weights_1d
    return per_row.astype(jnp.float32), global_max, global_se


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def _fused_ce_core_tp(logits_2d, targets_1d, weights_1d, vocab_start_arr, vocab_axis) -> jax.Array:
    return _tp_stats(logits_2d, targets_1d, weights_1d, vocab_start_arr, vocab_axis)[0]


def _ce_tp_fwd(logits_2d, targets_1d, weights_1d, vocab_start_arr, vocab_axis):
    per_row, global_max, global_se = _tp_stats(logits_2d, targets_1d, weights_1d, vocab_start_arr, vocab_axis)
    return per_row, (logits_2d, global_max, global_se, targets_1d, vocab_start_arr, weights_1d)


def _ce_tp_bwd(vocab_axis, residual, dy):
    _ = vocab_axis
    logits_2d, global_max, global_se, targets_1d, vocab_start_arr, weights_1d = residual
    n, v_local = logits_2d.shape
    fn = _get_dlogits(n, v_local, logits_2d.dtype)
    sw = (weights_1d * dy).astype(jnp.float32)
    dl = fn(
        logits_2d,
        global_max.astype(jnp.float32),
        global_se.astype(jnp.float32),
        targets_1d.astype(jnp.int32),
        vocab_start_arr,
        sw,
    )
    return (dl, None, None, None)


_fused_ce_core_tp.defvjp(_ce_tp_fwd, _ce_tp_bwd)


def fused_cross_entropy_tilelang(
    logits: jax.Array,
    targets: jax.Array,
    weights: jax.Array | None = None,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    soft_targets: jax.Array | None = None,
    reduction: str = "mean",
    vocab_parallel_axis: str | None = None,
    block_v: int = 0,
    block_m: int = 0,
) -> jax.Array:
    """Tile-lang fused cross-entropy with analytic backward (sparse, dense soft-target, and vocab-parallel)."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang fused_cross_entropy requires both `tilelang` and `jax_tvm_ffi`.")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError(f"Invalid reduction '{reduction}'; expected one of none/sum/mean.")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1); got {label_smoothing}")
    if z_loss < 0.0:
        raise ValueError(f"z_loss must be non-negative; got {z_loss}")

    flat_logits, leading = _flatten_logits(logits)
    if soft_targets is not None:
        if label_smoothing > 0.0:
            raise ValueError("`label_smoothing` cannot combine with `soft_targets`.")
        if vocab_parallel_axis is not None:
            raise ValueError("Dense (soft-target) CE does not support vocab-parallel mode yet.")
        if soft_targets.shape != logits.shape:
            raise ValueError(f"soft_targets.shape={soft_targets.shape} must equal logits.shape={logits.shape}")
        flat_soft = soft_targets.reshape(-1, soft_targets.shape[-1])
        flat_weights = (
            jnp.ones(flat_logits.shape[0], dtype=jnp.float32)
            if weights is None
            else weights.reshape(-1).astype(jnp.float32)
        )
        per_row_loss = _fused_ce_core_dense(flat_logits, flat_soft, flat_weights, float(z_loss))
        per_row_correct = jnp.full(flat_logits.shape[0], -1.0, dtype=jnp.float32)
    else:
        flat_targets = targets.reshape(-1)
        flat_weights = _per_token_weights(flat_targets, None if weights is None else weights.reshape(-1), ignore_index)
        if vocab_parallel_axis is None:
            ce_a = (ignore_index, float(label_smoothing), float(z_loss), int(block_v), int(block_m))
            per_row_loss, per_row_correct = _fused_ce_core(flat_logits, flat_targets, flat_weights, *ce_a)
        else:
            if label_smoothing > 0.0 or z_loss > 0.0:
                raise NotImplementedError("label_smoothing / z_loss are not yet wired through vocab-parallel CE.")
            v_local = flat_logits.shape[-1]
            tp_idx = jax.lax.axis_index(vocab_parallel_axis).astype(jnp.int32)
            vocab_start_arr = (tp_idx * jnp.asarray(v_local, dtype=jnp.int32))[None]
            per_row_loss = _fused_ce_core_tp(
                flat_logits, flat_targets, flat_weights, vocab_start_arr, vocab_parallel_axis
            )
            per_row_correct = jnp.full(flat_logits.shape[0], -1.0, dtype=jnp.float32)

    if reduction == "none":
        return per_row_loss.reshape(leading), per_row_correct.reshape(leading)
    total = jnp.sum(per_row_loss)
    loss_out = total if reduction == "sum" else total / jnp.maximum(jnp.sum(flat_weights), 1e-8)
    return loss_out, per_row_correct.reshape(leading)
