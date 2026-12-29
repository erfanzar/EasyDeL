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

"""JAX glue layer that bridges TileLang Chunked WY & Serial GDR/KDA kernels with JAX.

Routing:
- **Chunked WY-Representation Tensor-Core path** (``_gdr_chunk_core``): used when
  ``use_chunked=True``, ``S > 16``, ``32 <= Dq <= 128``, ``Dv >= 32``, and both
  ``Dq`` and ``Dv`` are multiples of 32. Runs 3 Tensor-Core forward stages +
  3 Tensor-Core backward stages with ``jax.custom_vjp`` and 64x lower residual
  memory than per-step state history.
- **Fast serial recurrent path** (``_gdr_serial_core``): used for ``S <= 16``,
  ``use_chunked=False``, or small/unaligned head dimensions.

Both paths support standard MHA (``H_q == H_v``) and grouped Qwen4 GDR
(``H_v % H_q == 0``) natively in TileLang with zero banned JAX compute calls.
"""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    _pick_chunk_tile,
    make_bwd_prim_func,
    make_chunk_bwd_dh_prim_func,
    make_chunk_bwd_dh_sm100_tmem_prim_func,
    make_chunk_bwd_dqk_prim_func,
    make_chunk_bwd_dqk_sm100_tmem_prim_func,
    make_chunk_bwd_intra_prim_func,
    make_chunk_bwd_intra_sm100_tmem_prim_func,
    make_chunk_output_prim_func,
    make_chunk_output_sm100_tmem_prim_func,
    make_chunk_state_recurrence_prim_func,
    make_chunk_state_recurrence_sm100_tmem_prim_func,
    make_chunk_wy_prep_prim_func,
    make_chunk_wy_prep_sm100_tmem_prim_func,
    make_fwd_states_prim_func,
    make_init_state_prim_func,
    make_reduce_grouped_qk_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})


def _pass_configs_for_dtype(dtype) -> dict[str, bool] | None:
    """Enable TileLang fast-math (hardware SFU ``ex2.approx.ftz.f32`` / ``rsqrt``) for fp16/bf16."""
    if jnp.dtype(dtype) in _LOW_PREC_DTYPES:
        return _FAST_MATH_PASS_CONFIGS
    return None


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


def is_sm100_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _can_use_sm100_tmem(block_t: int, qk_head_dim: int, v_head_dim: int, dtype) -> bool:
    """Return True when chunked WY GDR qualifies for Blackwell SM100 TMEM + ``tcgen05``."""
    return (
        is_sm100_gpu()
        and jnp.dtype(dtype) in _LOW_PREC_DTYPES
        and int(block_t) == 64
        and int(qk_head_dim) in (64, 128)
        and int(v_head_dim) >= 64
        and (int(v_head_dim) % 64) == 0
    )


_SERIAL_FWD_CACHE: dict[tuple, callable] = {}
_SERIAL_BWD_CACHE: dict[tuple, callable] = {}
_INIT_CACHE: dict[tuple, callable] = {}
_REDUCE_QK_CACHE: dict[tuple, callable] = {}
_WY_PREP_CACHE: dict[tuple, callable] = {}
_STATE_REC_CACHE: dict[tuple, callable] = {}
_CHUNK_OUT_CACHE: dict[tuple, callable] = {}
_CHUNK_BWD_DH_CACHE: dict[tuple, callable] = {}
_CHUNK_BWD_INTRA_CACHE: dict[tuple, callable] = {}
_CHUNK_BWD_DQK_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _serial_threads(qk_head_dim: int, v_head_dim: int) -> int:
    """Select CTA thread count for serial fallback kernels by state tile area."""
    area = qk_head_dim * v_head_dim
    if area <= 64:
        return 32
    if area >= 8192:
        return 512
    return 128


def _use_chunked_wy(S: int, Dq: int, Dv: int, use_chunked: bool, chunk_size: int) -> bool:
    """Return True when the Tensor-Core WY chunked path should execute."""
    return (
        bool(use_chunked)
        and int(chunk_size) >= 16
        and S > 16
        and 32 <= Dq <= 128
        and Dv >= 32
        and (Dq % 32 == 0)
        and (Dv % 32 == 0)
    )


def _get_init(B, S, Hq, Hv, Dq, Dv, dtype):
    key = (B, S, Hq, Hv, Dq, Dv, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _INIT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_init_state_prim_func(
            batch=B,
            seq_len=S,
            num_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            dtype=dtype,
            num_qk_heads=Hq,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, Hv, Dq, Dv), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INIT_CACHE[key] = ffi
        return ffi


def _get_reduce_qk(B, S, Hq, Hv, Dq, dtype):
    key = (B, S, Hq, Hv, Dq, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _REDUCE_QK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_grouped_qk_prim_func(
            batch=B,
            seq_len=S,
            num_qk_heads=Hq,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, Hq, Dq), dtype),
                jax.ShapeDtypeStruct((B, S, Hq, Dq), dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_QK_CACHE[key] = ffi
        return ffi


def _get_serial_fwd(B, S, Hq, Hv, Dq, Dv, scale, use_decay, use_qk_l2norm, dtype):
    key = (B, S, Hq, Hv, Dq, Dv, round(float(scale), 8), bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _SERIAL_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_states_prim_func(
            batch=B,
            seq_len=S,
            num_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            softmax_scale=float(scale),
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            num_qk_heads=Hq,
            threads=_serial_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, Hv, Dv), dtype),
                jax.ShapeDtypeStruct((B, Hv, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((B, S + 1 + (S % 2), Hv, Dq, Dv), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_FWD_CACHE[key] = ffi
        return ffi


def _get_serial_bwd(B, S, Hq, Hv, Dq, Dv, scale, use_decay, use_qk_l2norm, dtype):
    key = (B, S, Hq, Hv, Dq, Dv, round(float(scale), 8), bool(use_decay), bool(use_qk_l2norm), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _SERIAL_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_prim_func(
            batch=B,
            seq_len=S,
            num_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            softmax_scale=float(scale),
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
            num_qk_heads=Hq,
            threads=_serial_threads(Dq, Dv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, Hv, Dq), dtype),
                jax.ShapeDtypeStruct((B, S, Hv, Dq), dtype),
                jax.ShapeDtypeStruct((B, S, Hv, Dv), dtype),
                jax.ShapeDtypeStruct((B, S, Hv), dtype),
                jax.ShapeDtypeStruct((B, S, Hv), dtype),
                jax.ShapeDtypeStruct((B, Hv, Dq, Dv), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_BWD_CACHE[key] = ffi
        return ffi


def _get_wy_prep(B, S, Hq, Hv, Dq, Dv, BT, scale, use_decay, use_qk_l2norm, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (
        B,
        S,
        Hq,
        Hv,
        Dq,
        Dv,
        BT,
        round(float(scale), 8),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _WY_PREP_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (S + BT - 1) // BT
        S_pad = NC * BT
        factory = make_chunk_wy_prep_sm100_tmem_prim_func if use_sm100 else make_chunk_wy_prep_prim_func
        prim = factory(
            batch=B,
            seq_len=S,
            num_qk_heads=Hq,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            softmax_scale=float(scale),
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dq), dtype),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dv), dtype),
                jax.ShapeDtypeStruct((B, Hv, S_pad), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, BT), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dq), dtype),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dq), dtype),
                jax.ShapeDtypeStruct((B, Hv, S_pad), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _WY_PREP_CACHE[key] = ffi
        return ffi


def _get_state_rec(B, S, Hv, Dq, Dv, BT, use_decay, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (B, S, Hv, Dq, Dv, BT, bool(use_decay), str(jnp.dtype(dtype)), use_sm100)
    with _LOCK:
        cached = _STATE_REC_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (S + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * Dq
        factory = (
            make_chunk_state_recurrence_sm100_tmem_prim_func if use_sm100 else make_chunk_state_recurrence_prim_func
        )
        prim = factory(
            batch=B,
            seq_len=S,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            use_decay=use_decay,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Hv, Dq, Dv), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, H_pad, Dv), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dv), dtype),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_REC_CACHE[key] = ffi
        return ffi


def _get_chunk_out(B, S, Hv, Dq, Dv, BT, use_decay, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (B, S, Hv, Dq, Dv, BT, bool(use_decay), str(jnp.dtype(dtype)), use_sm100)
    with _LOCK:
        cached = _CHUNK_OUT_CACHE.get(key)
        if cached is not None:
            return cached
        factory = make_chunk_output_sm100_tmem_prim_func if use_sm100 else make_chunk_output_prim_func
        prim = factory(
            batch=B,
            seq_len=S,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            use_decay=use_decay,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, Hv, Dv), dtype),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_OUT_CACHE[key] = ffi
        return ffi


def _get_chunk_bwd_dh(B, S, Hv, Dq, Dv, BT, use_decay, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (B, S, Hv, Dq, Dv, BT, bool(use_decay), str(jnp.dtype(dtype)), use_sm100)
    with _LOCK:
        cached = _CHUNK_BWD_DH_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (S + BT - 1) // BT
        S_pad = NC * BT
        H_pad = NC * Dq
        factory = make_chunk_bwd_dh_sm100_tmem_prim_func if use_sm100 else make_chunk_bwd_dh_prim_func
        prim = factory(
            batch=B,
            seq_len=S,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            use_decay=use_decay,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Hv, H_pad, Dv), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dv), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, Dq, Dv), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_BWD_DH_CACHE[key] = ffi
        return ffi


def _get_chunk_bwd_intra(B, S, Hv, Dq, Dv, BT, use_decay, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (B, S, Hv, Dq, Dv, BT, bool(use_decay), str(jnp.dtype(dtype)), use_sm100)
    with _LOCK:
        cached = _CHUNK_BWD_INTRA_CACHE.get(key)
        if cached is not None:
            return cached
        NC = (S + BT - 1) // BT
        S_pad = NC * BT
        factory = make_chunk_bwd_intra_sm100_tmem_prim_func if use_sm100 else make_chunk_bwd_intra_prim_func
        prim = factory(
            batch=B,
            seq_len=S,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            use_decay=use_decay,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, Hv, Dv), dtype),
                jax.ShapeDtypeStruct((B, Hv, S_pad), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, BT), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, BT), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad, Dq), jnp.float32),
                jax.ShapeDtypeStruct((B, Hv, S_pad), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_BWD_INTRA_CACHE[key] = ffi
        return ffi


def _get_chunk_bwd_dqk(B, S, Hv, Dq, Dv, BT, scale, use_decay, use_qk_l2norm, dtype):
    use_sm100 = _can_use_sm100_tmem(BT, Dq, Dv, dtype)
    key = (
        B,
        S,
        Hv,
        Dq,
        Dv,
        BT,
        round(float(scale), 8),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        use_sm100,
    )
    with _LOCK:
        cached = _CHUNK_BWD_DQK_CACHE.get(key)
        if cached is not None:
            return cached
        factory = make_chunk_bwd_dqk_sm100_tmem_prim_func if use_sm100 else make_chunk_bwd_dqk_prim_func
        prim = factory(
            batch=B,
            seq_len=S,
            num_value_heads=Hv,
            qk_head_dim=Dq,
            v_head_dim=Dv,
            block_t=BT,
            softmax_scale=float(scale),
            use_decay=use_decay,
            use_qk_l2norm=use_qk_l2norm,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, Hv, Dq), dtype),
                jax.ShapeDtypeStruct((B, S, Hv, Dq), dtype),
                jax.ShapeDtypeStruct((B, S, Hv), dtype),
                jax.ShapeDtypeStruct((B, S, Hv), dtype),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_BWD_DQK_CACHE[key] = ffi
        return ffi


@jax.custom_vjp
def _gdr_init_state(q, v):
    """Return a zero float32 hidden state ``(B, H_v, Dq, Dv)``."""
    B, S, Hq, Dq = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    return _get_init(B, S, Hq, Hv, Dq, Dv, q.dtype)(q)


def _gdr_init_state_fwd(q, v):
    return _gdr_init_state(q, v), None


def _gdr_init_state_bwd(residual, g):
    return None, None


_gdr_init_state.defvjp(_gdr_init_state_fwd, _gdr_init_state_bwd)


def _resolve_scale(scale, qk_head_dim):
    if scale is None:
        return 1.0 / math.sqrt(qk_head_dim)
    return float(scale)


# ==============================================================================
# CHUNKED WY-REPRESENTATION CUSTOM VJP
# ==============================================================================


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9))
def _gdr_chunk_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay_buf: jax.Array,
    initial_state: jax.Array,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    block_t: int,
) -> tuple[jax.Array, jax.Array]:
    """Execute the 3-stage Tensor-Core Chunked WY GDR forward pass."""
    (o, hf), _ = _gdr_chunk_fwd(
        q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm, block_t
    )
    return o, hf


def _gdr_chunk_fwd(q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm, block_t):
    B, S, Hq, Dq = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    prep = _get_wy_prep(B, S, Hq, Hv, Dq, Dv, block_t, softmax_scale, use_decay, use_qk_l2norm, q.dtype)
    W, U, G_cs, T_mat, K_hat, Q_hat, Q_inv, K_inv = prep(q, k, v, beta, decay_buf)
    rec = _get_state_rec(B, S, Hv, Dq, Dv, block_t, use_decay, q.dtype)
    hf, prev_h, v_new_all = rec(W, U, K_hat, G_cs, initial_state)
    out_fn = _get_chunk_out(B, S, Hv, Dq, Dv, block_t, use_decay, q.dtype)
    o = out_fn(Q_hat, K_hat, G_cs, prev_h, v_new_all)
    # Tag Stage 2 (sequential chunk state recurrence) and Stage 3 (chunk output
    # GEMMs) BEFORE returning VJP residuals so selective remat policies
    # (``save_attn_ssm_fwd`` / ``save_attn_ssm_moe_fwd``) let JAX DCE drop both
    # stages from the backward remat body while recomputing only the parallel
    # Stage 1 ``wy_prep`` (~1.50 GiB/layer vs ~2.51 GiB/layer at S=32K, Hv=32).
    o = jax.ad_checkpoint.checkpoint_name(o, "gdr_fwd_out")
    prev_h = jax.ad_checkpoint.checkpoint_name(prev_h, "gdr_fwd_prev_h")
    v_new_all = jax.ad_checkpoint.checkpoint_name(v_new_all, "gdr_fwd_v_new")
    residual = (v, beta, W, G_cs, T_mat, K_hat, Q_hat, Q_inv, K_inv, prev_h, v_new_all, Hq)
    return (o, hf), residual


def _gdr_chunk_bwd(softmax_scale, use_decay, use_qk_l2norm, block_t, residual, g):
    v, beta, W, G_cs, T_mat, K_hat, Q_hat, Q_inv, K_inv, prev_h, v_new_all, Hq = residual
    g_o, g_hf = g
    B, S, Hv, Dv = v.shape
    Dq = K_hat.shape[-1]
    dtype = v.dtype
    d_o = g_o.astype(dtype)
    d_hf = g_hf.astype(jnp.float32)

    bwd_dh = _get_chunk_bwd_dh(B, S, Hv, Dq, Dv, block_t, use_decay, dtype)
    dH_all, dV_new_all, dh0 = bwd_dh(Q_hat, K_hat, W, G_cs, d_o, d_hf)

    bwd_intra = _get_chunk_bwd_intra(B, S, Hv, Dq, Dv, block_t, use_decay, dtype)
    dv, dBeta_v, dQK_raw, dKK, dK_beta_g, dg_part1 = bwd_intra(
        v, beta, Q_hat, K_hat, G_cs, T_mat, prev_h, dH_all, v_new_all, dV_new_all, d_o
    )

    bwd_dqk = _get_chunk_bwd_dqk(B, S, Hv, Dq, Dv, block_t, softmax_scale, use_decay, use_qk_l2norm, dtype)
    dq_exp, dk_exp, dbeta, ddecay = bwd_dqk(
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
        dQK_raw,
        dKK,
        dK_beta_g,
        dg_part1,
    )

    if Hv != Hq:
        reduce_qk = _get_reduce_qk(B, S, Hq, Hv, Dq, dtype)
        dq, dk = reduce_qk(dq_exp, dk_exp)
    else:
        dq, dk = dq_exp, dk_exp

    if not use_decay:
        ddecay = None
    return dq, dk, dv, dbeta, ddecay, dh0


_gdr_chunk_core.defvjp(_gdr_chunk_fwd, _gdr_chunk_bwd)


# ==============================================================================
# SERIAL RECURRENT CUSTOM VJP (S <= 16 OR SMALL / UNALIGNED Dq, Dv)
# ==============================================================================


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8))
def _gdr_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay_buf: jax.Array,
    initial_state: jax.Array,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
) -> tuple[jax.Array, jax.Array]:
    """Execute the serial GDR forward kernel."""
    B, S, Hq, Dq = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    ffi = _get_serial_fwd(B, S, Hq, Hv, Dq, Dv, softmax_scale, use_decay, use_qk_l2norm, q.dtype)
    o, hf, _hscan = ffi(q, k, v, beta, decay_buf, initial_state)
    return o, hf


def _gdr_fwd(q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm):
    B, S, Hq, Dq = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    fwd = _get_serial_fwd(B, S, Hq, Hv, Dq, Dv, softmax_scale, use_decay, use_qk_l2norm, q.dtype)
    o, hf, hscan = fwd(q, k, v, beta, decay_buf, initial_state)
    return (o, hf), (q, k, v, beta, decay_buf, hscan)


def _gdr_bwd(softmax_scale, use_decay, use_qk_l2norm, residual, g):
    q, k, v, beta, decay_buf, hscan = residual
    g_o, g_hf = g
    B, S, Hq, Dq = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    bwd = _get_serial_bwd(B, S, Hq, Hv, Dq, Dv, softmax_scale, use_decay, use_qk_l2norm, q.dtype)
    dq_exp, dk_exp, dv, dbeta, ddecay, dh0 = bwd(
        q,
        k,
        v,
        beta,
        decay_buf,
        hscan,
        g_o.astype(q.dtype),
        g_hf.astype(jnp.float32),
    )
    if Hv != Hq:
        reduce_qk = _get_reduce_qk(B, S, Hq, Hv, Dq, q.dtype)
        dq, dk = reduce_qk(dq_exp, dk_exp)
    else:
        dq, dk = dq_exp, dk_exp
    if not use_decay:
        ddecay = None
    return dq, dk, dv, dbeta, ddecay, dh0


_gdr_core.defvjp(_gdr_fwd, _gdr_bwd)


def delta_rule_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None = None,
    *,
    initial_state: jax.Array | None = None,
    softmax_scale: float | None = None,
    use_qk_l2norm: bool = True,
    chunk_size: int = 64,
    use_chunked: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Run GDR/KDA on GPU via TileLang (Chunked WY Tensor-Core or fast serial fallback).

    Args:
        query: ``(B, S, H_q, Dq)`` float tensor.
        key: ``(B, S, H_q, Dq)`` float tensor.
        value: ``(B, S, H_v, Dv)`` float tensor with ``H_v % H_q == 0``.
        beta: ``(B, S, H_v)`` float gate tensor.
        decay: Optional ``(B, S, H_v)`` float log-decay.
        initial_state: Optional float32 ``(B, H_v, Dq, Dv)`` initial state.
        softmax_scale: Optional scalar multiplied into queries (default ``1 / sqrt(Dq)``).
        use_qk_l2norm: Whether to L2-normalise ``q`` and ``k`` inside the kernel.
        chunk_size: Chunk tile hint (default 64; selects 32 or 64 for Tensor-Core WY).
        use_chunked: When ``True`` and shapes are Tensor-Core tileable with ``S > 16``,
            runs the 3-stage Chunked WY Tensor-Core algorithm.

    Returns:
        ``(output, final_state)`` where ``output`` matches ``query.dtype`` and
        ``final_state`` is float32.
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang gated_delta_rule requires both `tilelang` and `jax_tvm_ffi`.")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"tile-lang gated_delta_rule expects (B, S, H, D) tensors; got q={query.shape} k={key.shape} v={value.shape}"
        )
    if key.shape != query.shape:
        raise ValueError(f"tile-lang gated_delta_rule expects key shape {query.shape}, got {key.shape}.")
    if value.shape[:2] != query.shape[:2]:
        raise ValueError("tile-lang gated_delta_rule expects q, k and v to share batch and sequence axes.")
    B, S, Hq, Dq = query.shape
    Hv, Dv = value.shape[2], value.shape[3]
    if Hv % Hq != 0:
        raise ValueError(
            f"tile-lang gated_delta_rule requires value heads ({Hv}) to be a multiple of query heads ({Hq})."
        )
    if beta.shape != (B, S, Hv):
        raise ValueError(f"tile-lang gated_delta_rule beta must have shape {(B, S, Hv)}, got {beta.shape}.")
    scale = _resolve_scale(softmax_scale, Dq)

    if initial_state is None:
        initial_state = _gdr_init_state(query, value)
    elif initial_state.dtype != jnp.float32:
        initial_state = initial_state.astype(jnp.float32)

    use_decay = decay is not None
    decay_buf = decay if decay is not None else beta
    if decay_buf.shape != (B, S, Hv):
        raise ValueError(f"tile-lang gated_delta_rule decay must have shape {(B, S, Hv)}, got {decay_buf.shape}.")

    beta_cast = beta.astype(query.dtype)
    decay_cast = decay_buf.astype(query.dtype)

    if _use_chunked_wy(S, Dq, Dv, use_chunked, chunk_size):
        bt = _pick_chunk_tile(S, int(chunk_size))
        return _gdr_chunk_core(
            query,
            key,
            value,
            beta_cast,
            decay_cast,
            initial_state,
            scale,
            use_decay,
            use_qk_l2norm,
            bt,
        )

    return _gdr_core(
        query,
        key,
        value,
        beta_cast,
        decay_cast,
        initial_state,
        scale,
        use_decay,
        use_qk_l2norm,
    )
