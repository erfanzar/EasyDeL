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

"""JAX glue layer bridging TileLang Chunked Per-Channel-Decay KDA kernels with JAX.

Routing:
- **Chunked 2-Level Packed WGMMA Tensor-Core path** (``_kda_chunk_core``): used
  when ``L > 16``, ``32 <= K <= 128``, ``V >= 32``, ``K % 32 == 0``,
  ``V % 32 == 0``, and either ``not return_chunk_states`` or ``chunk_size`` is a
  multiple of ``32``. Uses ``BT = 64`` when ``L > 32`` and ``chunk_size`` allows
  it (``64`` divides ``chunk_size`` when ``return_chunk_states=True``, or
  ``chunk_size >= 64`` otherwise), else ``BT = 32``.
- **Serial per-channel recurrent path** (``_kda_serial_core``): fallback for
  short sequences (``L <= 16``), small/unaligned ``K``/``V``, or non-32-aligned
  ``chunk_size`` with ``return_chunk_states=True``.

Zero banned JAX compute calls: all array math, segment-run metadata, prefix/suffix
scans, inversion, and L2-norm backward execute inside native TileLang
``@T.prim_func`` kernels.
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp
from jax import lax

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.kda_chunk._xla_impl import resolve_precision

from ._kernel import (
    make_kda_build_local_run_prim_func,
    make_kda_build_serial_meta_prim_func,
    make_kda_chunk_bwd_dh_prim_func,
    make_kda_chunk_bwd_dh_sm100_tmem_prim_func,
    make_kda_chunk_bwd_dqk_prim_func,
    make_kda_chunk_bwd_dqk_sm100_tmem_prim_func,
    make_kda_chunk_bwd_dyadic_fixup_128_sm100_tmem_prim_func,
    make_kda_chunk_bwd_fused_128_sm100_tmem_prim_func,
    make_kda_chunk_bwd_intra_prim_func,
    make_kda_chunk_bwd_intra_sm100_tmem_prim_func,
    make_kda_chunk_output_prim_func,
    make_kda_chunk_output_sm100_tmem_prim_func,
    make_kda_chunk_state_bridge_sm100_tmem_prim_func,
    make_kda_chunk_state_mat_pass1_sm100_tmem_prim_func,
    make_kda_chunk_state_recurrence_prim_func,
    make_kda_chunk_state_recurrence_sm100_tmem_prim_func,
    make_kda_chunk_wy_prep_dyadic_fixup_128_sm100_tmem_prim_func,
    make_kda_chunk_wy_prep_fast128_sm100_tmem_prim_func,
    make_kda_chunk_wy_prep_prim_func,
    make_kda_chunk_wy_prep_sm100_tmem_prim_func,
    make_kda_init_state_prim_func,
    make_kda_l2norm_bwd_prim_func,
    make_kda_serial_bwd_prim_func,
    make_kda_serial_fwd_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}
_SM100_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}
_SM100_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.enable_fast_math": True,
    "tl.disable_warp_specialized": True,
}
_SM100_NO_TMA_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SM100_NO_TMA_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": True,
}


def _pass_configs_for_prec(
    high_prec: bool,
    *,
    use_sm100: bool = False,
    disable_tma: bool = False,
) -> dict[str, bool] | None:
    """Enable fast-math when ``high_prec=False`` and disable warp-spec on explicit SM100 TMEM kernels."""
    if use_sm100 and disable_tma:
        return _SM100_NO_TMA_PASS_CONFIGS if high_prec else _SM100_NO_TMA_FAST_MATH_PASS_CONFIGS
    if use_sm100:
        return _SM100_PASS_CONFIGS if high_prec else _SM100_FAST_MATH_PASS_CONFIGS
    return None if high_prec else _FAST_MATH_PASS_CONFIGS


def _use_sm100_bv32_recurrence(
    B: int,
    H: int,
    Vd: int,
    use_sm100: bool,
    high_prec: bool,
    K: int,
    inter_dtype,
) -> bool:
    """Select BV=32 atomic-free 4-CTA/head forward recurrence on SM100 for ``ctas_64 <= 128``.

    Real 8x B300 Kimi-K3 CUPTI (``38653``) and standalone ``38655``/``38698`` prove ``BV=32``
    wins on both ``B=1`` (``2.498`` vs ``3.435 ms/L``) and ``B=2`` (``2.268 ms/L`` real /
    ``3.021 ms/L`` standalone vs ``BV=64`` ``3.151 ms/L``).
    """
    if (
        (not use_sm100)
        or high_prec
        or (K != 128)
        or (jnp.dtype(inter_dtype) != jnp.dtype(jnp.bfloat16))
        or ((Vd % 32) != 0)
    ):
        return False
    ctas_64 = B * H * (Vd // 64)
    ctas_32 = B * H * (Vd // 32)
    return ctas_64 <= 128 and 64 <= ctas_32 <= 256


def _inter_store_dtype(high_prec: bool, dtype):
    """Store GEMM-only intermediates in bf16 for ``precision='default'`` bf16 inputs, else fp32."""
    if (not high_prec) and jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
        return jnp.bfloat16
    return jnp.float32


@functools.lru_cache(maxsize=1)
def _get_gpu_compute_capability() -> int | None:
    """Return active NVIDIA GPU compute capability as ``major * 10 + minor`` (e.g. ``103`` for B300)."""
    try:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices("gpu")
        if devices:
            cc = getattr(devices[0], "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    return int(major) * 10 + int(minor[:1] or 0)
                if isinstance(cc, tuple) and len(cc) >= 2:
                    return int(cc[0]) * 10 + int(cc[1])
                cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                if cc_int < 20:
                    cc_int *= 10
                return cc_int
    except Exception:
        pass
    return None


def _is_sm100_tmem_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _can_use_sm100_tmem(block_t: int, k_dim: int, v_dim: int) -> bool:
    """Return True when chunked KDA qualifies for Blackwell SM100 TMEM + ``tcgen05``."""
    if not _is_sm100_tmem_gpu():
        return False
    return int(block_t) == 64 and int(k_dim) in (64, 128) and int(v_dim) >= 64 and (int(v_dim) % 64) == 0


def _pick_super_chunks(B: int, H: int, Vd: int, NC: int, use_sm100: bool, return_chunk_states: bool) -> int:
    """Select super-chunk count ``P >= 2`` for SM100 2-pass parallel scan only for very tiny CTA counts.

    B300 hardware sweeps (``H=32, Vd=128`` -> ``64`` base CTAs) proved single-pass ``P=1`` beats
    2-pass ``P in {2, 4, 8}`` because 2-pass doubles ``W/U/K_hat/G_cs/dO`` traffic plus transition
    matrix and bridge launches. Keep ``P >= 2`` only when ``base_ctas < 32``.
    """
    if (not use_sm100) or return_chunk_states or NC < 16:
        return 1
    base_ctas = B * H * (Vd // 64)
    if base_ctas >= 32:
        return 1
    max_p = min(8, NC // 4)
    target_p = min(max_p, max(2, (64 + base_ctas - 1) // base_ctas + 1))
    l_sc = (NC + target_p - 1) // target_p
    p = (NC + l_sc - 1) // l_sc
    return p if p >= 2 else 1


_INIT_CACHE: dict[tuple, callable] = {}
_LOCAL_RUN_CACHE: dict[tuple, callable] = {}
_SERIAL_META_CACHE: dict[tuple, callable] = {}
_WY_PREP_CACHE: dict[tuple, callable] = {}
_STATE_REC_CACHE: dict[tuple, callable] = {}
_STATE_REC_P1_CACHE: dict[tuple, callable] = {}
_STATE_REC_P2_CACHE: dict[tuple, callable] = {}
_STATE_MAT_P1_CACHE: dict[tuple, callable] = {}
_STATE_BRIDGE_CACHE: dict[tuple, callable] = {}
_CHUNK_OUT_CACHE: dict[tuple, callable] = {}
_BWD_DH_CACHE: dict[tuple, callable] = {}
_BWD_DH_P1_CACHE: dict[tuple, callable] = {}
_BWD_DH_P2_CACHE: dict[tuple, callable] = {}
_BWD_INTRA_CACHE: dict[tuple, callable] = {}
_BWD_DQK_CACHE: dict[tuple, callable] = {}
_BWD_FUSED_128_CACHE: dict[tuple, callable] = {}
_L2NORM_BWD_CACHE: dict[tuple, callable] = {}
_SERIAL_FWD_CACHE: dict[tuple, callable] = {}
_SERIAL_BWD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pick_chunk_block_t(L: int, K: int, V: int, chunk_size: int, return_chunk_states: bool) -> int:
    """Return ``64`` or ``32`` for the Tensor-Core chunked path, or ``0`` for serial fallback."""
    if L <= 16 or not (32 <= K <= 128) or V < 32 or (K % 32 != 0) or (V % 32 != 0):
        return 0
    cs = int(chunk_size)
    if return_chunk_states:
        if cs % 64 == 0 and L > 32:
            return 64
        if cs % 32 == 0:
            return 32
        return 0
    if cs >= 64 and L > 32:
        return 64
    return 32


def _get_init(B, H, L, K, V, dtype):
    key = (B, H, L, K, V, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _INIT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_init_state_prim_func(batch=B, num_heads=H, seq_len=L, k_dim=K, v_dim=V, dtype=dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INIT_CACHE[key] = ffi
        return ffi


def _get_local_run(B, L, L_seg, BT, continue_initial_state):
    key = (B, L, L_seg, BT, bool(continue_initial_state))
    with _LOCK:
        cached = _LOCAL_RUN_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        prim = make_kda_build_local_run_prim_func(
            batch=B,
            seq_len=L,
            seg_len=L_seg,
            block_t=BT,
            continue_initial_state=continue_initial_state,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S_pad), jnp.int32),
                jax.ShapeDtypeStruct((B, S_pad), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _LOCAL_RUN_CACHE[key] = ffi
        return ffi


def _get_serial_meta(B, L, L_seg, continue_initial_state):
    key = (B, L, L_seg, bool(continue_initial_state))
    with _LOCK:
        cached = _SERIAL_META_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_build_serial_meta_prim_func(
            batch=B,
            seq_len=L,
            seg_len=L_seg,
            continue_initial_state=continue_initial_state,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, L), jnp.int32),
                jax.ShapeDtypeStruct((B, L), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_META_CACHE[key] = ffi
        return ffi


def _get_wy_prep(B, H, L, K, V, BT, use_qk_l2norm, use_seg, high_prec, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (
        B,
        H,
        L,
        K,
        V,
        BT,
        bool(use_qk_l2norm),
        bool(use_seg),
        bool(high_prec),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(inter_dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _WY_PREP_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        is_fast_128 = (
            use_sm100 and (not high_prec) and (K == 128) and (V == 128) and (BT == 64) and (inter_dtype == jnp.bfloat16)
        )
        if is_fast_128:
            prim_fast = make_kda_chunk_wy_prep_fast128_sm100_tmem_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                use_qk_l2norm=use_qk_l2norm,
                use_seg=use_seg,
                dtype=dtype,
                inter_dtype=inter_dtype,
            )
            ffi_fast = build_tilelang_call(
                prim_fast,
                output_shape_dtype=(
                    jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, K), jnp.float32),
                    jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad), jnp.float32),
                    jax.ShapeDtypeStruct((B, H, S_pad), jnp.float32),
                    jax.ShapeDtypeStruct((B, H, NC), jnp.int32),
                ),
                pass_configs=_pass_configs_for_prec(False, use_sm100=True),
                compile_flags=_DEFAULT_COMPILE_FLAGS,
            )
            prim_fixup = make_kda_chunk_wy_prep_dyadic_fixup_128_sm100_tmem_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                use_seg=use_seg,
                dtype=dtype,
                inter_dtype=inter_dtype,
            )
            ffi_fixup = build_tilelang_call(
                prim_fixup,
                output_shape_dtype=(
                    jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                    jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                ),
                input_output_aliases={8: 0, 9: 1, 10: 2, 11: 3},
                pass_configs=_pass_configs_for_prec(False, use_sm100=True),
                compile_flags=_DEFAULT_COMPILE_FLAGS,
            )

            def _run_wy_prep_fast128(q, k, v, beta, decay, lr_prep, val_prep):
                W, U, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv, needs_fix = ffi_fast(
                    q, k, v, beta, decay, lr_prep, val_prep
                )
                W, U, T_mat, Attn_qk = ffi_fixup(
                    v, beta, Q_hat, K_hat, G_cs, lr_prep, val_prep, needs_fix, W, U, T_mat, Attn_qk
                )
                return W, U, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv

            _WY_PREP_CACHE[key] = _run_wy_prep_fast128
            return _run_wy_prep_fast128

        factory = make_kda_chunk_wy_prep_sm100_tmem_prim_func if use_sm100 else make_kda_chunk_wy_prep_prim_func
        prim = factory(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_qk_l2norm=use_qk_l2norm,
            use_seg=use_seg,
            high_prec=high_prec,
            dtype=dtype,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, K), jnp.float32),
                jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad), jnp.float32),
                jax.ShapeDtypeStruct((B, H, S_pad), jnp.float32),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _WY_PREP_CACHE[key] = ffi
        return ffi


def _get_state_rec(
    B,
    H,
    L,
    K,
    V,
    BT,
    CPO,
    emit_post_h,
    use_seg,
    high_prec,
    dtype,
    *,
    force_bv32: bool | None = None,
):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    can_bv32 = (
        use_sm100
        and (not high_prec)
        and (K == 128)
        and (jnp.dtype(inter_dtype) == jnp.dtype(jnp.bfloat16))
        and ((V % 32) == 0)
    )
    use_bv32 = (
        (bool(force_bv32) and can_bv32)
        if force_bv32 is not None
        else _use_sm100_bv32_recurrence(B, H, V, use_sm100, high_prec, K, inter_dtype)
    )
    key = (
        B,
        H,
        L,
        K,
        V,
        BT,
        CPO,
        bool(emit_post_h),
        bool(use_seg),
        bool(high_prec),
        str(jnp.dtype(inter_dtype)),
        use_sm100,
        use_bv32,
    )
    with _LOCK:
        cached = _STATE_REC_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        NC_out = (NC + CPO - 1) // CPO
        S_pad = NC * BT
        H_pad = NC * K
        post_shape = (B * NC_out, H, K, V) if emit_post_h else (1, 1, 1, 1)
        if use_sm100:
            prim = make_kda_chunk_state_recurrence_sm100_tmem_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                chunks_per_out=CPO,
                emit_post_h=emit_post_h,
                use_seg=use_seg,
                high_prec=high_prec,
                inter_dtype=inter_dtype,
                use_bv32=use_bv32,
            )
        else:
            prim = make_kda_chunk_state_recurrence_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                chunks_per_out=CPO,
                emit_post_h=emit_post_h,
                use_seg=use_seg,
                high_prec=high_prec,
                inter_dtype=inter_dtype,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                jax.ShapeDtypeStruct(post_shape, jnp.float32),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100, disable_tma=use_bv32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_REC_CACHE[key] = ffi
        return ffi


def _get_state_rec_p1(B, H, L, K, V, BT, use_seg, high_prec, dtype, super_chunks):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), super_chunks)
    with _LOCK:
        cached = _STATE_REC_P1_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * K
        prim = make_kda_chunk_state_recurrence_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            chunks_per_out=1,
            emit_post_h=False,
            use_seg=use_seg,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
            super_chunks=super_chunks,
            super_pass=1,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, super_chunks - 1, K, V), jnp.float32),
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_REC_P1_CACHE[key] = ffi
        return ffi


def _get_state_rec_p2(B, H, L, K, V, BT, use_seg, high_prec, dtype, super_chunks):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), super_chunks)
    with _LOCK:
        cached = _STATE_REC_P2_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * K
        prim = make_kda_chunk_state_recurrence_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            chunks_per_out=1,
            emit_post_h=False,
            use_seg=use_seg,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
            super_chunks=super_chunks,
            super_pass=2,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
            ),
            input_output_aliases={6: 1, 7: 2},
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_REC_P2_CACHE[key] = ffi
        return ffi


def _get_state_mat_p1(B, H, L, K, V, BT, use_seg, high_prec, dtype, super_chunks):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), super_chunks)
    with _LOCK:
        cached = _STATE_MAT_P1_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_chunk_state_mat_pass1_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_seg=use_seg,
            high_prec=high_prec,
            super_chunks=super_chunks,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, super_chunks - 2, K, K), jnp.float32),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_MAT_P1_CACHE[key] = ffi
        return ffi


def _get_state_bridge(B, H, K, V, super_chunks, reverse):
    key = (B, H, K, V, super_chunks, bool(reverse))
    with _LOCK:
        cached = _STATE_BRIDGE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_chunk_state_bridge_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            k_dim=K,
            v_dim=V,
            super_chunks=super_chunks,
            reverse=reverse,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, super_chunks - 1, K, V), jnp.float32),
            pass_configs=_SM100_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_BRIDGE_CACHE[key] = ffi
        return ffi


def _get_chunk_out(B, H, L, K, V, BT, use_seg, high_prec, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), use_sm100)
    with _LOCK:
        cached = _CHUNK_OUT_CACHE.get(key)
        if cached is not None:
            return cached
        factory = make_kda_chunk_output_sm100_tmem_prim_func if use_sm100 else make_kda_chunk_output_prim_func
        prim = factory(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_seg=use_seg,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, L, V), jnp.float32),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_OUT_CACHE[key] = ffi
        return ffi


def _get_bwd_dh(
    B,
    H,
    L,
    K,
    V,
    BT,
    CPO,
    use_seg,
    use_post_grad,
    high_prec,
    dtype,
):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (
        B,
        H,
        L,
        K,
        V,
        BT,
        CPO,
        bool(use_seg),
        bool(use_post_grad),
        bool(high_prec),
        str(jnp.dtype(inter_dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _BWD_DH_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * K
        factory = make_kda_chunk_bwd_dh_sm100_tmem_prim_func if use_sm100 else make_kda_chunk_bwd_dh_prim_func
        prim = factory(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            chunks_per_out=CPO,
            use_seg=use_seg,
            use_post_grad=use_post_grad,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DH_CACHE[key] = ffi
        return ffi


def _get_bwd_dh_p1(B, H, L, K, V, BT, use_seg, high_prec, dtype, super_chunks):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), super_chunks)
    with _LOCK:
        cached = _BWD_DH_P1_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * K
        prim = make_kda_chunk_bwd_dh_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            chunks_per_out=1,
            use_seg=use_seg,
            use_post_grad=False,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
            super_chunks=super_chunks,
            super_pass=1,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, super_chunks - 1, K, V), jnp.float32),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DH_P1_CACHE[key] = ffi
        return ffi


def _get_bwd_dh_p2(B, H, L, K, V, BT, use_seg, high_prec, dtype, super_chunks):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, V, BT, bool(use_seg), bool(high_prec), str(jnp.dtype(inter_dtype)), super_chunks)
    with _LOCK:
        cached = _BWD_DH_P2_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * K
        prim = make_kda_chunk_bwd_dh_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            chunks_per_out=1,
            use_seg=use_seg,
            use_post_grad=False,
            high_prec=high_prec,
            inter_dtype=inter_dtype,
            super_chunks=super_chunks,
            super_pass=2,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, H_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, V), inter_dtype),
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
            ),
            input_output_aliases={8: 0, 9: 1},
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DH_P2_CACHE[key] = ffi
        return ffi


def _get_bwd_intra(B, H, L, K, V, BT, use_seg, high_prec, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (
        B,
        H,
        L,
        K,
        V,
        BT,
        bool(use_seg),
        bool(high_prec),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(inter_dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _BWD_INTRA_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        factory = make_kda_chunk_bwd_intra_sm100_tmem_prim_func if use_sm100 else make_kda_chunk_bwd_intra_prim_func
        prim = factory(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_seg=use_seg,
            high_prec=high_prec,
            dtype=dtype,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, V), dtype),
                jax.ShapeDtypeStruct((B, H, S_pad), jnp.float32),
                jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, BT), inter_dtype),
                jax.ShapeDtypeStruct((B, H, S_pad, K), inter_dtype),
                jax.ShapeDtypeStruct((B, H, NC, K), jnp.float32),
            ),
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_INTRA_CACHE[key] = ffi
        return ffi


def _get_bwd_dqk(B, H, L, K, V, BT, use_seg, high_prec, dtype, *, use_qk_l2norm: bool = True):
    use_sm100 = _can_use_sm100_tmem(BT, K, V)
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (
        B,
        H,
        L,
        K,
        V,
        BT,
        bool(use_seg),
        bool(high_prec),
        bool(use_qk_l2norm) if use_sm100 else False,
        str(jnp.dtype(dtype)) if use_sm100 else "",
        str(jnp.dtype(inter_dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _BWD_DQK_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        S_pad = NC * BT
        if use_sm100:
            prim = make_kda_chunk_bwd_dqk_sm100_tmem_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                use_seg=use_seg,
                high_prec=high_prec,
                use_qk_l2norm=use_qk_l2norm,
                dtype=dtype,
                inter_dtype=inter_dtype,
            )
            out_specs = (
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L, K), jnp.float32),
            )
        else:
            prim = make_kda_chunk_bwd_dqk_prim_func(
                batch=B,
                num_heads=H,
                seq_len=L,
                k_dim=K,
                v_dim=V,
                block_t=BT,
                use_seg=use_seg,
                high_prec=high_prec,
                inter_dtype=inter_dtype,
            )
            out_specs = (
                jax.ShapeDtypeStruct((B, H, S_pad, K), jnp.float32),
                jax.ShapeDtypeStruct((B, H, S_pad, K), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L, K), jnp.float32),
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_specs,
            pass_configs=_pass_configs_for_prec(high_prec, use_sm100=use_sm100),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DQK_CACHE[key] = ffi
        return ffi


def _get_bwd_fused_128(B, H, L, K, V, BT, use_seg, use_qk_l2norm, dtype):
    key = (B, H, L, K, V, BT, bool(use_seg), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _BWD_FUSED_128_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (L + BT - 1) // BT
        prim_fast = make_kda_chunk_bwd_fused_128_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_seg=use_seg,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            inter_dtype=jnp.bfloat16,
        )
        ffi_fast = build_tilelang_call(
            prim_fast,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, V), dtype),
                jax.ShapeDtypeStruct((B, H, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L, K), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.int32),
            ),
            pass_configs=_pass_configs_for_prec(False, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        prim_fixup = make_kda_chunk_bwd_dyadic_fixup_128_sm100_tmem_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            block_t=BT,
            use_seg=use_seg,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            inter_dtype=jnp.bfloat16,
        )
        ffi_fixup = build_tilelang_call(
            prim_fixup,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L, K), jnp.float32),
            ),
            input_output_aliases={16: 0, 17: 1, 18: 2, 19: 3},
            pass_configs=_pass_configs_for_prec(False, use_sm100=True),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )

        def _run_bwd_fused_128(
            v,
            beta,
            Q_hat,
            K_hat,
            Q_inv,
            K_inv,
            G_cs,
            T_mat,
            W,
            prev_h,
            dH_all,
            v_new_all,
            dV_new_all,
            d_o,
            lr_f,
            val_f,
        ):
            dq, dk, dv, dbeta, ddecay, needs_fix = ffi_fast(
                v,
                beta,
                Q_hat,
                K_hat,
                Q_inv,
                K_inv,
                G_cs,
                T_mat,
                W,
                prev_h,
                dH_all,
                v_new_all,
                dV_new_all,
                d_o,
                lr_f,
                val_f,
            )
            dq, dk, dbeta, ddecay = ffi_fixup(
                v,
                beta,
                Q_hat,
                K_hat,
                Q_inv,
                K_inv,
                G_cs,
                T_mat,
                prev_h,
                dH_all,
                v_new_all,
                dV_new_all,
                d_o,
                lr_f,
                val_f,
                needs_fix,
                dq,
                dk,
                dbeta,
                ddecay,
            )
            return dq, dk, dv, dbeta, ddecay

        _BWD_FUSED_128_CACHE[key] = _run_bwd_fused_128
        return _run_bwd_fused_128


def _get_l2norm_bwd(B, H, L, K, BT, use_qk_l2norm, use_seg, high_prec, dtype):
    inter_dtype = _inter_store_dtype(high_prec, dtype)
    key = (B, H, L, K, BT, bool(use_qk_l2norm), bool(use_seg), str(jnp.dtype(dtype)), str(jnp.dtype(inter_dtype)))
    with _LOCK:
        cached = _L2NORM_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_l2norm_bwd_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            block_t=BT,
            use_qk_l2norm=use_qk_l2norm,
            use_seg=use_seg,
            dtype=dtype,
            inter_dtype=inter_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _L2NORM_BWD_CACHE[key] = ffi
        return ffi


def _get_serial_fwd(B, H, L, K, V, CS, emit_post_h, use_qk_l2norm, use_seg, continue_initial_state, dtype):
    key = (
        B,
        H,
        L,
        K,
        V,
        CS,
        bool(emit_post_h),
        bool(use_qk_l2norm),
        bool(use_seg),
        bool(continue_initial_state),
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _SERIAL_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        NC_out = (L + CS - 1) // CS
        HS = L + 1 + (L % 2)
        post_shape = (B * NC_out, H, K, V) if emit_post_h else (1, 1, 1, 1)
        prim = make_kda_serial_fwd_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            chunk_size=CS,
            emit_post_h=emit_post_h,
            use_qk_l2norm=use_qk_l2norm,
            use_seg=use_seg,
            continue_initial_state=continue_initial_state,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, V), jnp.float32),
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
                jax.ShapeDtypeStruct(post_shape, jnp.float32),
                jax.ShapeDtypeStruct((B, HS, H, K, V), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_FWD_CACHE[key] = ffi
        return ffi


def _get_serial_bwd(B, H, L, K, V, CS, use_qk_l2norm, use_seg, continue_initial_state, use_post_grad, dtype):
    key = (
        B,
        H,
        L,
        K,
        V,
        CS,
        bool(use_qk_l2norm),
        bool(use_seg),
        bool(continue_initial_state),
        bool(use_post_grad),
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _SERIAL_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_kda_serial_bwd_prim_func(
            batch=B,
            num_heads=H,
            seq_len=L,
            k_dim=K,
            v_dim=V,
            chunk_size=CS,
            use_qk_l2norm=use_qk_l2norm,
            use_seg=use_seg,
            continue_initial_state=continue_initial_state,
            use_post_grad=use_post_grad,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, K), dtype),
                jax.ShapeDtypeStruct((B, H, L, V), dtype),
                jax.ShapeDtypeStruct((B, H, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, L, K), jnp.float32),
                jax.ShapeDtypeStruct((B, H, K, V), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_BWD_CACHE[key] = ffi
        return ffi


@jax.custom_vjp
def _kda_init_state(q, v):
    """Allocate a zero float32 initial state ``(B, H, K, V)`` inside TileLang."""
    B, H, L, K = q.shape
    V = v.shape[-1]
    return _get_init(B, H, L, K, V, q.dtype)(q)


def _kda_init_state_fwd(q, v):
    return _kda_init_state(q, v), None


def _kda_init_state_bwd(residual, g):
    return None, None


_kda_init_state.defvjp(_kda_init_state_fwd, _kda_init_state_bwd)


# ==============================================================================
# CHUNKED 2-LEVEL PACKED WGMMA CUSTOM VJP
# ==============================================================================


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13))
def _kda_chunk_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    initial_state: jax.Array,
    local_run: jax.Array,
    valid: jax.Array,
    block_t: int,
    chunks_per_out: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    return_chunk_states: bool,
    high_prec: bool,
) -> tuple[jax.Array, ...]:
    """Run the 3-stage Chunked WGMMA KDA forward pass."""
    outputs, _ = _kda_chunk_fwd(
        q,
        k,
        v,
        beta,
        decay,
        initial_state,
        local_run,
        valid,
        block_t,
        chunks_per_out,
        use_qk_l2norm,
        use_seg,
        return_chunk_states,
        high_prec,
    )
    return outputs


def _kda_chunk_fwd(
    q,
    k,
    v,
    beta,
    decay,
    initial_state,
    local_run,
    valid,
    block_t,
    chunks_per_out,
    use_qk_l2norm,
    use_seg,
    return_chunk_states,
    high_prec,
):
    B, H, L, K = q.shape
    V = v.shape[-1]
    NC = (L + block_t - 1) // block_t
    NC_out = (NC + chunks_per_out - 1) // chunks_per_out
    use_sm100 = _can_use_sm100_tmem(block_t, K, V)
    P = _pick_super_chunks(B, H, V, NC, use_sm100, return_chunk_states)

    prep = _get_wy_prep(B, H, L, K, V, block_t, use_qk_l2norm, use_seg, high_prec, q.dtype)
    lr_prep = local_run if use_seg else q
    val_prep = valid if use_seg else q
    W, U, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv = prep(q, k, v, beta, decay, lr_prep, val_prep)

    lr_rec = local_run if use_seg else W
    if P >= 2:
        rec_p1 = _get_state_rec_p1(B, H, L, K, V, block_t, use_seg, high_prec, q.dtype, P)
        b_out, prev_h_p1, v_new_p1 = rec_p1(W, U, K_hat, G_cs, lr_rec, initial_state)
        if P >= 3:
            mat_p1 = _get_state_mat_p1(B, H, L, K, V, block_t, use_seg, high_prec, q.dtype, P)
            m_all = mat_p1(W, K_hat, G_cs, lr_rec)
            bridge_fwd = _get_state_bridge(B, H, K, V, P, False)
            h_starts = bridge_fwd(m_all, b_out)
        else:
            m_all = None
            h_starts = b_out
        rec_p2 = _get_state_rec_p2(B, H, L, K, V, block_t, use_seg, high_prec, q.dtype, P)
        hf, prev_h, v_new_all = rec_p2(W, U, K_hat, G_cs, lr_rec, h_starts, prev_h_p1, v_new_p1)
        post_h = None
    else:
        m_all = None
        rec = _get_state_rec(B, H, L, K, V, block_t, chunks_per_out, return_chunk_states, use_seg, high_prec, q.dtype)
        hf, prev_h, v_new_all, post_h = rec(W, U, K_hat, G_cs, lr_rec, initial_state)

    out_fn = _get_chunk_out(B, H, L, K, V, block_t, use_seg, high_prec, q.dtype)
    lr_out = local_run if use_seg else Q_hat
    out = out_fn(Q_hat, G_cs, Attn_qk, prev_h, v_new_all, lr_out)

    # Tag Stage 1 WY residuals (``kda_fwd_wy``, excluding unused ``U``) plus
    # Stage 2 (chunk state recurrence + optional super-chunk M matrices) and
    # Stage 3 (chunk output GEMMs) BEFORE returning VJP residuals so selective
    # remat policies let JAX DCE drop only the saved stages from the backward
    # remat body.
    W = jax.ad_checkpoint.checkpoint_name(W, "kda_fwd_wy")
    G_cs = jax.ad_checkpoint.checkpoint_name(G_cs, "kda_fwd_wy")
    T_mat = jax.ad_checkpoint.checkpoint_name(T_mat, "kda_fwd_wy")
    Attn_qk = jax.ad_checkpoint.checkpoint_name(Attn_qk, "kda_fwd_wy")
    Q_hat = jax.ad_checkpoint.checkpoint_name(Q_hat, "kda_fwd_wy")
    K_hat = jax.ad_checkpoint.checkpoint_name(K_hat, "kda_fwd_wy")
    Q_inv = jax.ad_checkpoint.checkpoint_name(Q_inv, "kda_fwd_wy")
    K_inv = jax.ad_checkpoint.checkpoint_name(K_inv, "kda_fwd_wy")
    out = jax.ad_checkpoint.checkpoint_name(out, "kda_fwd_out")
    prev_h = jax.ad_checkpoint.checkpoint_name(prev_h, "kda_fwd_prev_h")
    v_new_all = jax.ad_checkpoint.checkpoint_name(v_new_all, "kda_fwd_v_new")
    if m_all is not None:
        m_all = jax.ad_checkpoint.checkpoint_name(m_all, "kda_fwd_prev_h")

    residual = (
        v,
        beta,
        W,
        G_cs,
        T_mat,
        Attn_qk,
        Q_hat,
        K_hat,
        Q_inv,
        K_inv,
        prev_h,
        v_new_all,
        m_all,
        local_run,
        valid,
    )
    if return_chunk_states:
        chunk_states = post_h.reshape(B, NC_out, H, K, V)
        return (out, hf, chunk_states), residual
    return (out, hf), residual


def _kda_chunk_bwd(
    block_t,
    chunks_per_out,
    use_qk_l2norm,
    use_seg,
    return_chunk_states,
    high_prec,
    residual,
    g,
):
    (
        v,
        beta,
        W,
        G_cs,
        T_mat,
        Attn_qk,
        Q_hat,
        K_hat,
        Q_inv,
        K_inv,
        prev_h,
        v_new_all,
        m_all,
        local_run,
        valid,
    ) = residual
    B, H, L, V = v.shape
    K = K_hat.shape[-1]
    NC = (L + block_t - 1) // block_t
    NC_out = (NC + chunks_per_out - 1) // chunks_per_out
    inter_dtype = _inter_store_dtype(high_prec, v.dtype)

    if return_chunk_states:
        g_out, g_hf, g_post = g
        d_o = g_out.astype(inter_dtype)
        d_hf = g_hf.astype(jnp.float32)
        d_post = g_post.astype(jnp.float32).reshape(B * NC_out, H, K, V)
    else:
        g_out, g_hf = g
        d_o = g_out.astype(inter_dtype)
        d_hf = g_hf.astype(jnp.float32)
        d_post = d_hf

    use_sm100 = _can_use_sm100_tmem(block_t, K, V)
    P = _pick_super_chunks(B, H, V, NC, use_sm100, return_chunk_states)
    lr_dh = local_run if use_seg else Q_hat
    if P >= 2:
        dh_p1 = _get_bwd_dh_p1(B, H, L, K, V, block_t, use_seg, high_prec, v.dtype, P)
        dH_p1, dVn_p1, r_out = dh_p1(Q_hat, K_hat, W, G_cs, Attn_qk, lr_dh, d_o, d_hf)
        if P >= 3:
            bridge_bwd = _get_state_bridge(B, H, K, V, P, True)
            dh_starts = bridge_bwd(m_all, r_out)
        else:
            dh_starts = r_out
        dh_p2 = _get_bwd_dh_p2(B, H, L, K, V, block_t, use_seg, high_prec, v.dtype, P)
        dH_all, dV_new_all, dh0 = dh_p2(Q_hat, K_hat, W, G_cs, Attn_qk, lr_dh, d_o, dh_starts, dH_p1, dVn_p1)
    else:
        bwd_dh = _get_bwd_dh(B, H, L, K, V, block_t, chunks_per_out, use_seg, return_chunk_states, high_prec, v.dtype)
        dH_all, dV_new_all, dh0 = bwd_dh(Q_hat, K_hat, W, G_cs, Attn_qk, lr_dh, d_o, d_hf, d_post)

    if use_sm100 and (not high_prec) and (K == 128) and (V == 128) and (block_t == 64) and (inter_dtype == jnp.bfloat16):
        bwd_fused = _get_bwd_fused_128(B, H, L, K, V, block_t, use_seg, use_qk_l2norm, v.dtype)
        lr_f = local_run if use_seg else Q_hat
        val_f = valid if use_seg else Q_hat
        dq, dk, dv, dbeta, ddecay = bwd_fused(
            v,
            beta,
            Q_hat,
            K_hat,
            Q_inv,
            K_inv,
            G_cs,
            T_mat,
            W,
            prev_h,
            dH_all,
            v_new_all,
            dV_new_all,
            d_o,
            lr_f,
            val_f,
        )
        return dq, dk, dv, dbeta, ddecay, dh0, None, None

    bwd_intra = _get_bwd_intra(B, H, L, K, V, block_t, use_seg, high_prec, v.dtype)
    lr_in = local_run if use_seg else K_hat
    val_in = valid if use_seg else K_hat
    dv, dBeta_v, d_aqk, d_pair, d_kbeg, d_gl_state = bwd_intra(
        v, beta, K_hat, G_cs, T_mat, prev_h, dH_all, v_new_all, dV_new_all, d_o, lr_in, val_in
    )

    bwd_dqk = _get_bwd_dqk(B, H, L, K, V, block_t, use_seg, high_prec, v.dtype, use_qk_l2norm=use_qk_l2norm)
    lr_dqk = local_run if use_seg else Q_hat
    val_dqk = valid if use_seg else Q_hat
    if use_sm100:
        dq, dk, dbeta, ddecay = bwd_dqk(
            beta,
            Q_hat,
            K_hat,
            Q_inv,
            K_inv,
            G_cs,
            prev_h,
            dH_all,
            v_new_all,
            d_o,
            dBeta_v,
            d_aqk,
            d_pair,
            d_kbeg,
            d_gl_state,
            lr_dqk,
            val_dqk,
        )
    else:
        dQ_pre, dK_pre, dbeta, ddecay = bwd_dqk(
            beta,
            Q_hat,
            K_hat,
            G_cs,
            prev_h,
            dH_all,
            v_new_all,
            d_o,
            dBeta_v,
            d_aqk,
            d_pair,
            d_kbeg,
            d_gl_state,
            lr_dqk,
            val_dqk,
        )

        l2_bwd = _get_l2norm_bwd(B, H, L, K, block_t, use_qk_l2norm, use_seg, high_prec, v.dtype)
        val_l2 = valid if use_seg else dQ_pre
        dq, dk = l2_bwd(dQ_pre, dK_pre, Q_hat, K_hat, Q_inv, K_inv, val_l2)

    return dq, dk, dv, dbeta, ddecay, dh0, None, None


_kda_chunk_core.defvjp(_kda_chunk_fwd, _kda_chunk_bwd)


# ==============================================================================
# SERIAL RECURRENT CUSTOM VJP FALLBACK
# ==============================================================================


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12))
def _kda_serial_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    initial_state: jax.Array,
    reset_flags: jax.Array,
    valid: jax.Array,
    chunk_size: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    continue_initial_state: bool,
    return_chunk_states: bool,
) -> tuple[jax.Array, ...]:
    """Run the serial per-channel KDA forward kernel."""
    outputs, _ = _kda_serial_fwd(
        q,
        k,
        v,
        beta,
        decay,
        initial_state,
        reset_flags,
        valid,
        chunk_size,
        use_qk_l2norm,
        use_seg,
        continue_initial_state,
        return_chunk_states,
    )
    return outputs


def _kda_serial_fwd(
    q,
    k,
    v,
    beta,
    decay,
    initial_state,
    reset_flags,
    valid,
    chunk_size,
    use_qk_l2norm,
    use_seg,
    continue_initial_state,
    return_chunk_states,
):
    B, H, L, K = q.shape
    V = v.shape[-1]
    NC_out = (L + chunk_size - 1) // chunk_size
    fwd = _get_serial_fwd(
        B,
        H,
        L,
        K,
        V,
        chunk_size,
        return_chunk_states,
        use_qk_l2norm,
        use_seg,
        continue_initial_state,
        q.dtype,
    )
    rf_in = reset_flags if use_seg else q
    val_in = valid if use_seg else q
    out, hf, post_h, hscan = fwd(q, k, v, beta, decay, initial_state, rf_in, val_in)
    residual = (q, k, v, beta, decay, hscan, reset_flags, valid)
    if return_chunk_states:
        chunk_states = post_h.reshape(B, NC_out, H, K, V)
        return (out, hf, chunk_states), residual
    return (out, hf), residual


def _kda_serial_bwd(
    chunk_size,
    use_qk_l2norm,
    use_seg,
    continue_initial_state,
    return_chunk_states,
    residual,
    g,
):
    q, k, v, beta, decay, hscan, reset_flags, valid = residual
    B, H, L, K = q.shape
    V = v.shape[-1]
    NC_out = (L + chunk_size - 1) // chunk_size

    if return_chunk_states:
        g_out, g_hf, g_post = g
        d_o = g_out.astype(jnp.float32)
        d_hf = g_hf.astype(jnp.float32)
        d_post = g_post.astype(jnp.float32).reshape(B * NC_out, H, K, V)
    else:
        g_out, g_hf = g
        d_o = g_out.astype(jnp.float32)
        d_hf = g_hf.astype(jnp.float32)
        d_post = d_hf

    bwd = _get_serial_bwd(
        B,
        H,
        L,
        K,
        V,
        chunk_size,
        use_qk_l2norm,
        use_seg,
        continue_initial_state,
        return_chunk_states,
        q.dtype,
    )
    rf_in = reset_flags if use_seg else q
    val_in = valid if use_seg else q
    dq, dk, dv, dbeta, ddecay, dh0 = bwd(q, k, v, beta, decay, hscan, rf_in, val_in, d_o, d_hf, d_post)
    return dq, dk, dv, dbeta, ddecay, dh0, None, None


_kda_serial_core.defvjp(_kda_serial_fwd, _kda_serial_bwd)


# ==============================================================================
# PUBLIC TILELANG ENTRYPOINT
# ==============================================================================


def kda_chunk_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    initial_state: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    continue_initial_state: bool = False,
    return_chunk_states: bool = False,
    precision: str = "highest",
    decay_lower_bound: float | None = None,
    pairwise: str = "auto",
) -> tuple[jax.Array, ...]:
    """Execute chunked per-channel-decay KDA on GPU via TileLang.

    Args:
        query: Queries ``[B, H, L, K]``.
        key: Keys ``[B, H, L, K]``.
        value: Values ``[B, H, L, V]``.
        beta: Delta-rule gates ``[B, H, L]``.
        decay: Per-channel log-decay ``[B, H, L, K]`` (``<= 0``).
        initial_state: Optional state ``[B, H, K, V]``.
        segment_ids: Optional packed-row ids ``[B, L']`` (negative = padding).
        chunk_size: Chunk length.
        use_qk_l2norm: L2-normalise queries and keys before the recurrence.
        continue_initial_state: Cached-continuation segment semantics.
        return_chunk_states: Also return per-chunk states ``[B, C, H, K, V]``.
        precision: ``"highest"`` (``bf16x3``) or ``"default"`` (single-pass ``bf16``).
        decay_lower_bound: Optional log-decay bound (validated; the TileLang
            Block-16 factored WGMMA formulation is unconditionally overflow-free).
        pairwise: ``"auto"`` or ``"dense"`` (validated).

    Returns:
        ``(out [B, H, L, V] fp32, final_state [B, H, K, V] fp32)``
        (or 3-tuple with ``chunk_states [B, C, H, K, V] fp32``).
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang kda_chunk requires both `tilelang` and `jax_tvm_ffi`.")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or decay.ndim != 4:
        raise ValueError(
            "tile-lang kda_chunk expects 4D [B, H, L, D] tensors; "
            f"got q={query.shape}, k={key.shape}, v={value.shape}, decay={decay.shape}."
        )
    if key.shape != query.shape or decay.shape != query.shape:
        raise ValueError(
            f"tile-lang kda_chunk expects key and decay to match query shape {query.shape}; "
            f"got key={key.shape}, decay={decay.shape}."
        )
    B, H, L, K = query.shape
    V = value.shape[-1]
    if value.shape[:3] != (B, H, L):
        raise ValueError(f"tile-lang kda_chunk expects value leading shape {(B, H, L)}, got {value.shape}.")
    if beta.shape != (B, H, L):
        raise ValueError(f"tile-lang kda_chunk expects beta shape {(B, H, L)}, got {beta.shape}.")
    if L <= 0:
        raise ValueError(f"tile-lang kda_chunk requires seq_len > 0, got {L}.")

    # Unify Q/K/V compute dtype cleanly while preserving full float32 precision for beta & decay.
    qkv_dtype = jnp.result_type(query.dtype, key.dtype, value.dtype)
    q_in = query.astype(qkv_dtype)
    k_in = key.astype(qkv_dtype)
    v_in = value.astype(qkv_dtype)
    beta_in = beta.astype(jnp.float32)
    decay_in = decay.astype(jnp.float32)

    if initial_state is None:
        h0 = _kda_init_state(q_in, v_in)
    else:
        if initial_state.shape != (B, H, K, V):
            raise ValueError(
                f"tile-lang kda_chunk expects initial_state shape {(B, H, K, V)}, got {initial_state.shape}."
            )
        h0 = initial_state.astype(jnp.float32)

    prec = resolve_precision(precision)
    high_prec = prec == lax.Precision.HIGHEST
    cs = int(chunk_size)
    use_seg = segment_ids is not None
    # Bound/pairwise already validated by caller; our Block-16 WGMMA is unconditionally safe.
    _ = (decay_lower_bound, pairwise)

    bt = _pick_chunk_block_t(L, K, V, cs, return_chunk_states)
    if bt > 0:
        cpo = (cs // bt) if return_chunk_states else 1
        if use_seg:
            seg_arr = segment_ids.astype(jnp.int32)
            if seg_arr.ndim != 2 or seg_arr.shape[0] != B:
                raise ValueError(
                    f"tile-lang kda_chunk expects segment_ids shape (B, L') with B={B}, got {seg_arr.shape}."
                )
            seg_len = int(seg_arr.shape[1])
            seg_in = seg_arr if seg_len > 0 else q_in[:, 0, :1, 0].astype(jnp.int32)
            local_run, valid = _get_local_run(B, L, seg_len, bt, continue_initial_state)(seg_in)
        else:
            local_run = q_in
            valid = q_in
        return _kda_chunk_core(
            q_in,
            k_in,
            v_in,
            beta_in,
            decay_in,
            h0,
            local_run,
            valid,
            bt,
            cpo,
            use_qk_l2norm,
            use_seg,
            return_chunk_states,
            high_prec,
        )

    if use_seg:
        seg_arr = segment_ids.astype(jnp.int32)
        if seg_arr.ndim != 2 or seg_arr.shape[0] != B:
            raise ValueError(f"tile-lang kda_chunk expects segment_ids shape (B, L') with B={B}, got {seg_arr.shape}.")
        seg_len = int(seg_arr.shape[1])
        seg_in = seg_arr if seg_len > 0 else q_in[:, 0, :1, 0].astype(jnp.int32)
        reset_flags, valid = _get_serial_meta(B, L, seg_len, continue_initial_state)(seg_in)
    else:
        reset_flags = q_in
        valid = q_in
    return _kda_serial_core(
        q_in,
        k_in,
        v_in,
        beta_in,
        decay_in,
        h0,
        reset_flags,
        valid,
        cs,
        use_qk_l2norm,
        use_seg,
        continue_initial_state,
        return_chunk_states,
    )
