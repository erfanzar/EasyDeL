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

"""JAX glue for Blackwell SM100 TileLang SSM-2 (Mamba-2 SSD) forward and backward.

Dispatches the 3-stage SM100 TMEM + ``tcgen05`` chunked forward
(``cumsum_and_states`` -> ``state_passing`` -> ``chunk_output``) and 3-stage
fused SM100 TMEM chunked backward (``bwd_dh_out`` -> ``bwd_state_passing`` ->
``bwd_stage3_fused`` + ``reduce_bhc_pair``), unified across segmented and
non-segmented execution via a compile-time ``has_seg: bool`` parameter.

Public entry-point: :func:`ssm2_tilelang`.
"""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    make_bwd_state_passing_prim_func,
    make_chunk_bwd_dh_out_sm100_tmem_prim_func,
    make_chunk_bwd_stage3_fused_sm100_tmem_prim_func,
    make_chunk_cumsum_and_states_sm100_tmem_prim_func,
    make_chunk_output_sm100_tmem_prim_func,
    make_init_state_prim_func,
    make_reduce_bhc_pair_prim_func,
    make_state_passing_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True, "tl.disable_warp_specialized": True}
_NO_WS_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}
_SM100_CHUNK_SIZE: int = 128
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})

_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _get_gpu_compute_capability() -> int | None:
    """Return active NVIDIA GPU compute capability as ``major * 10 + minor`` (e.g. ``103``)."""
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
                return cc_int * 10 if cc_int < 20 else cc_int
    except Exception:
        pass
    return None


def _is_sm100_tmem_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _can_use_sm100_tmem(chunk_size: int, head_dim: int, ssm_state_size: int, dtype) -> bool:
    """Return True when chunked SSD forward qualifies for SM100 TMEM + ``tcgen05``."""
    return (
        _is_sm100_tmem_gpu()
        and jnp.dtype(dtype) in _LOW_PREC_DTYPES
        and int(chunk_size) == _SM100_CHUNK_SIZE
        and int(head_dim) >= 64
        and (int(head_dim) % 64) == 0
        and int(ssm_state_size) >= 64
        and (int(ssm_state_size) % 64) == 0
    )


def _pass_configs_for_dtype(dtype) -> dict[str, bool]:
    """Enable fast-math SFU ``ex2`` for fp16/bf16 and disable warp specialization."""
    return _FAST_MATH_PASS_CONFIGS if jnp.dtype(dtype) in _LOW_PREC_DTYPES else _NO_WS_PASS_CONFIGS


def _state_store_dtype(dtype):
    """Store chunk boundary states in ``bfloat16`` for ``bfloat16`` inputs, ``float32`` otherwise."""
    return jnp.bfloat16 if jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16) else jnp.float32


def _cached_ffi(key: tuple, prim_builder, *, output_shape_dtype, input_output_aliases=None, pass_configs=None):
    """Return a cached compiled TileLang FFI callable, building under lock on miss."""
    with _LOCK:
        cached = _FFI_CACHE.get(key)
        if cached is not None:
            return cached
        kwargs = {"output_shape_dtype": output_shape_dtype, "compile_flags": _DEFAULT_COMPILE_FLAGS}
        if input_output_aliases is not None:
            kwargs["input_output_aliases"] = input_output_aliases
        if pass_configs is not None:
            kwargs["pass_configs"] = pass_configs
        ffi = build_tilelang_call(prim_builder(), **kwargs)
        _FFI_CACHE[key] = ffi
        return ffi


@jax.custom_vjp
def _ssm2_init_state(x, Bp):
    B, S, H, P = x.shape
    N = Bp.shape[-1]
    ffi = _cached_ffi(
        ("init", B, S, H, P, N, str(jnp.dtype(x.dtype))),
        lambda: make_init_state_prim_func(batch=B, seq_len=S, num_heads=H, head_dim=P, ssm_state_size=N, dtype=x.dtype),
        output_shape_dtype=jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
    )
    return ffi(x)


def _ssm2_init_state_fwd(x, Bp):
    return _ssm2_init_state(x, Bp), None


def _ssm2_init_state_bwd(residual, g):
    return None, None


_ssm2_init_state.defvjp(_ssm2_init_state_fwd, _ssm2_init_state_bwd)


def _run_chunked_fwd(x, A_f32, Bp_ts, C_ts, D_f32, dt_f32, initial_state, seg_i32, chunk_size: int, has_seg: bool):
    """Execute the 3-stage SM100 TMEM chunked forward and return intermediates."""
    B, S, H, P = x.shape
    G, N = Bp_ts.shape[-2], Bp_ts.shape[-1]
    L = int(chunk_size)
    NC = math.ceil(S / L)
    st_dtype = _state_store_dtype(x.dtype)
    dt_s, st_s = str(jnp.dtype(x.dtype)), str(st_dtype)
    flag_shape = (B, NC) if has_seg else (1,)
    base = dict(
        batch=B,
        seq_len=S,
        num_heads=H,
        head_dim=P,
        ssm_state_size=N,
        chunk_size=L,
        state_dtype=st_dtype,
        has_seg=has_seg,
    )

    dA_cumsum, states, chunk_flags = _cached_ffi(
        ("s1", B, S, H, G, P, N, L, dt_s, st_s, has_seg),
        lambda: make_chunk_cumsum_and_states_sm100_tmem_prim_func(n_groups=G, dtype=x.dtype, **base),
        output_shape_dtype=(
            jax.ShapeDtypeStruct((B, H, NC, L), jnp.float32),
            jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
            jax.ShapeDtypeStruct(flag_shape, jnp.int32),
        ),
        pass_configs=_pass_configs_for_dtype(x.dtype),
    )(x, A_f32, Bp_ts, dt_f32, seg_i32)

    prev_states, hf, chunk_gates = _cached_ffi(
        ("s2", B, S, H, P, N, L, st_s, has_seg),
        lambda: make_state_passing_prim_func(**base),
        output_shape_dtype=(
            jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
            jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            jax.ShapeDtypeStruct(flag_shape, jnp.int32),
        ),
        input_output_aliases={0: 0},
        pass_configs=_pass_configs_for_dtype(st_dtype),
    )(states, dA_cumsum, initial_state, chunk_flags)

    y = _cached_ffi(
        ("s3", B, S, H, G, P, N, L, dt_s, st_s, has_seg),
        lambda: make_chunk_output_sm100_tmem_prim_func(n_groups=G, dtype=x.dtype, **base),
        output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, P), x.dtype),
        pass_configs=_pass_configs_for_dtype(x.dtype),
    )(x, Bp_ts, C_ts, D_f32, dt_f32, dA_cumsum, prev_states, seg_i32)
    return y, hf, dA_cumsum, prev_states, chunk_gates


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9))
def _ssm2_core(x, A, Bp, C, D, dt, initial_state, seg_i32, chunk_size: int, has_seg: bool):
    y, hf, _, _, _ = _run_chunked_fwd(
        x,
        A.astype(jnp.float32),
        Bp.astype(x.dtype),
        C.astype(x.dtype),
        D.astype(jnp.float32),
        dt.astype(jnp.float32),
        initial_state,
        seg_i32,
        chunk_size,
        has_seg,
    )
    return y, hf


def _ssm2_fwd(x, A, Bp, C, D, dt, initial_state, seg_i32, chunk_size: int, has_seg: bool):
    y, hf, dA_cumsum, prev_states, chunk_gates = _run_chunked_fwd(
        x,
        A.astype(jnp.float32),
        Bp.astype(x.dtype),
        C.astype(x.dtype),
        D.astype(jnp.float32),
        dt.astype(jnp.float32),
        initial_state,
        seg_i32,
        chunk_size,
        has_seg,
    )
    y = jax.ad_checkpoint.checkpoint_name(y, "ssm_fwd_out")
    dA_cumsum = jax.ad_checkpoint.checkpoint_name(dA_cumsum, "ssm_fwd_dA_cumsum")
    prev_states = jax.ad_checkpoint.checkpoint_name(prev_states, "ssm_fwd_prev_states")
    if has_seg:
        chunk_gates = jax.ad_checkpoint.checkpoint_name(chunk_gates, "ssm_fwd_chunk_gates")
    else:
        # Unpacked reverse state passing never reads FlagsIn. Reuse the
        # one-element segment placeholder rather than making backward depend
        # on an unwritten FFI result and replaying both state stages in remat.
        chunk_gates = seg_i32
    return (y, hf), (x, A, Bp, C, D, dt, initial_state, seg_i32, dA_cumsum, prev_states, chunk_gates)


def _ssm2_bwd(chunk_size: int, has_seg: bool, residual, g):
    g_y, g_hf = g
    x, A, Bp, C, D, dt, initial_state, seg_i32, dA_cumsum, prev_states, chunk_gates = residual
    B, S, H, P = x.shape
    G, N = Bp.shape[-2], Bp.shape[-1]
    if P != 64 or N != 128:
        raise EjkernelRuntimeError(
            f"tile-lang SM100 state_space_v2 fused backward requires head_dim=64, ssm_state_size=128, "
            f"got head_dim={P}, ssm_state_size={N}. Use platform='xla' for other shapes."
        )

    L = int(chunk_size)
    NC = math.ceil(S / L)
    st_dtype = _state_store_dtype(x.dtype)
    bc_dtype = Bp.dtype if Bp.dtype == C.dtype else jnp.float32
    dt_s, st_s, bc_s = str(jnp.dtype(x.dtype)), str(st_dtype), str(jnp.dtype(bc_dtype))
    Bp_ts, C_ts, dY_ts = Bp.astype(x.dtype), C.astype(x.dtype), g_y.astype(x.dtype)
    base = dict(
        batch=B,
        seq_len=S,
        num_heads=H,
        head_dim=P,
        ssm_state_size=N,
        chunk_size=L,
        state_dtype=st_dtype,
        has_seg=has_seg,
    )

    dH_out = _cached_ffi(
        ("b1", B, S, H, G, P, N, L, dt_s, st_s, has_seg),
        lambda: make_chunk_bwd_dh_out_sm100_tmem_prim_func(n_groups=G, dtype=x.dtype, **base),
        output_shape_dtype=jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
        pass_configs=_pass_configs_for_dtype(x.dtype),
    )(dY_ts, C_ts, dA_cumsum, seg_i32)

    dZ, dH0, _ = _cached_ffi(
        ("b2", B, S, H, P, N, L, st_s, has_seg),
        lambda: make_bwd_state_passing_prim_func(**base),
        output_shape_dtype=(
            jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
            jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ),
        input_output_aliases={0: 0},
        pass_configs=_pass_configs_for_dtype(st_dtype),
    )(dH_out, dA_cumsum, g_hf.astype(jnp.float32), chunk_gates)

    # TileLang 0.1.9 ThreadSync cannot combine vector predicates on masked
    # shared-memory accesses with scalar loop guards. Limit scalarization to
    # the affected stage; aligned, unpacked training keeps its vector loads.
    stage3_passes = _pass_configs_for_dtype(x.dtype)
    if has_seg or S % L:
        stage3_passes = {**stage3_passes, "tir.disable_vectorize": True}
    dX, dBp, dC, dDt, dA_bhc, dD_bhc = _cached_ffi(
        ("b3", B, S, H, G, P, N, L, dt_s, bc_s, st_s, has_seg),
        lambda: make_chunk_bwd_stage3_fused_sm100_tmem_prim_func(
            n_groups=G, dtype=x.dtype, bc_out_dtype=bc_dtype, **base
        ),
        output_shape_dtype=(
            jax.ShapeDtypeStruct((B, S, H, P), x.dtype),
            jax.ShapeDtypeStruct((B, S, G, N), bc_dtype),
            jax.ShapeDtypeStruct((B, S, G, N), bc_dtype),
            jax.ShapeDtypeStruct((B, S, H), jnp.float32),
            jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
            jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
        ),
        pass_configs=stage3_passes,
    )(
        x,
        A.astype(jnp.float32),
        Bp_ts,
        C_ts,
        D.astype(jnp.float32),
        dt.astype(jnp.float32),
        dA_cumsum,
        prev_states,
        dY_ts,
        dZ,
        seg_i32,
    )

    dA, dD = _cached_ffi(
        ("rbhc", B, H, NC, str(jnp.dtype(A.dtype)), str(jnp.dtype(D.dtype))),
        lambda: make_reduce_bhc_pair_prim_func(batch=B, num_heads=H, num_chunks=NC, a_dtype=A.dtype, d_dtype=D.dtype),
        output_shape_dtype=(jax.ShapeDtypeStruct((H,), A.dtype), jax.ShapeDtypeStruct((H,), D.dtype)),
    )(dA_bhc, dD_bhc)

    return (
        dX,
        dA.astype(A.dtype),
        dBp.astype(Bp.dtype),
        dC.astype(C.dtype),
        dD.astype(D.dtype),
        dDt.astype(dt.dtype),
        dH0.astype(initial_state.dtype),
        None,
    )


_ssm2_core.defvjp(_ssm2_fwd, _ssm2_bwd)


def ssm2_tilelang(x, A, Bp, C, D, dt, *, initial_state=None, segment_ids=None, chunk_size: int | None = None):
    """SM100 TMEM + ``tcgen05`` SSM-2 (Mamba-2 SSD) forward + fused backward."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("ssm2_tilelang requires tilelang + jax_tvm_ffi.")
    eff_chunk_size = _SM100_CHUNK_SIZE if chunk_size is None else int(chunk_size)
    _, _, _, P = x.shape
    N = Bp.shape[-1]
    if not _can_use_sm100_tmem(eff_chunk_size, P, N, x.dtype):
        raise EjkernelRuntimeError(
            "tile-lang state_space_v2 requires a Blackwell SM100/SM103 GPU (100 <= cc < 120), "
            f"float16/bfloat16 inputs, chunk_size=128, and head_dim/ssm_state_size divisible by 64 "
            f"(got dtype={x.dtype}, P={P}, N={N}, chunk_size={eff_chunk_size}). Use platform='xla' otherwise."
        )
    initial_state = _ssm2_init_state(x, Bp) if initial_state is None else initial_state.astype(jnp.float32)

    if segment_ids is None:
        has_seg = False
        seg_i32 = jnp.empty((1,), dtype=jnp.int32)
    else:
        if tuple(segment_ids.shape) != tuple(x.shape[:2]):
            raise ValueError(
                f"ssm2_tilelang segment_ids shape {tuple(segment_ids.shape)} must match x[:2] {tuple(x.shape[:2])}."
            )
        has_seg = True
        seg_i32 = segment_ids.astype(jnp.int32)

    return _ssm2_core(x, A, Bp, C, D, dt, initial_state, seg_i32, eff_chunk_size, has_seg)
