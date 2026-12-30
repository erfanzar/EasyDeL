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

"""JAX glue for TileLang SSM-2 (Mamba-2 SSD) forward and backward.

Dispatches across three native TileLang paths based on static shapes (with
optional native packed ``segment_ids`` isolation on every path):

* **Single-step decode (``S == 1``):** specialized tiled decode kernel with
  in-place ``H0 -> Hf`` buffer aliasing on inference.
* **Chunked Tensor-Core SSD (``S > 16, P >= 16, N >= 16``):** 3-stage
  ``T.gemm`` chunked forward (cumsum+states -> inter-chunk passing -> fused
  intra+inter output) and exact 4-stage ``T.gemm`` chunked backward saving
  only ``dA_cumsum`` and ``PrevStates`` (``chunk_size`` x less activation HBM
  than full state history). Defaults to ``chunk_size=128`` for ``bf16``/``fp16``
  when ``S >= 256`` and ``64`` otherwise. On datacenter Blackwell GPUs
  (``100 <= cc < 120``) for ``bf16``/``fp16`` with ``chunk_size == 128``,
  ``P % 64 == 0``, and ``N % 64 == 0``, all five GEMM stages dispatch to
  Blackwell TMEM + ``tcgen05.mma`` kernels (``*_sm100_tmem_prim_func``).
* **Serial fallback (``1 < S <= 16`` or ``P < 16`` or ``N < 16``):** single
  fused CTA scan with zero chunking launch overhead.

All compiled FFI callables are cached per static shape/dtype/chunk/segment
tuple under a module-level lock. Zero JAX-side compute or orchestration calls
are used.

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

from ._kernel import (
    make_bwd_prim_func,
    make_bwd_state_passing_prim_func,
    make_chunk_bwd_db_dc_prim_func,
    make_chunk_bwd_db_dc_sm100_tmem_prim_func,
    make_chunk_bwd_dh_out_prim_func,
    make_chunk_bwd_dh_out_sm100_tmem_prim_func,
    make_chunk_bwd_dx_ddt_prim_func,
    make_chunk_bwd_dx_ddt_sm100_tmem_prim_func,
    make_chunk_bwd_stage3_fused_sm100_tmem_prim_func,
    make_chunk_cumsum_and_states_prim_func,
    make_chunk_cumsum_and_states_sm100_tmem_prim_func,
    make_chunk_output_prim_func,
    make_chunk_output_sm100_tmem_prim_func,
    make_decode_fwd_prim_func,
    make_fwd_prim_func,
    make_fwd_states_prim_func,
    make_init_state_prim_func,
    make_reduce_bh_prim_func,
    make_reduce_bhc_pair_prim_func,
    make_reduce_bhc_prim_func,
    make_reduce_bshn_to_bsgn_prim_func,
    make_state_passing_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
# SSM-2 chunked kernels use explicit T.serial loops (never T.Pipelined) and explicit
# tcgen05 mbarriers; disable ProducerConsumerWarpSpecialized to prevent TileLang 0.1.9
# from injecting warp-specialized mbarrier waits around TMA-fallback T.copy sites.
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.enable_fast_math": True,
    "tl.disable_warp_specialized": True,
}
_NO_WS_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}
_DEFAULT_CHUNK_SIZE: int = 64
_LARGE_SEQ_CHUNK_SIZE: int = 128
_LARGE_SEQ_THRESHOLD: int = 256
_MIN_CHUNKED_SEQ_LEN: int = 17
_MIN_TC_DIM: int = 16
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES: int = 216 * 1024
_SMEM_BUDGET_AMPERE_BYTES: int = 156 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES: int = 96 * 1024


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


def _can_use_sm100_tmem(chunk_size: int, head_dim: int, ssm_state_size: int, dtype) -> bool:
    """Return True when chunked SSD qualifies for Blackwell SM100 TMEM + ``tcgen05``."""
    if not _is_sm100_tmem_gpu():
        return False
    if jnp.dtype(dtype) not in _LOW_PREC_DTYPES:
        return False
    return (
        int(chunk_size) == 128
        and int(head_dim) >= 64
        and (int(head_dim) % 64) == 0
        and int(ssm_state_size) >= 64
        and (int(ssm_state_size) % 64) == 0
    )


def _can_use_sm100_fused_stage3(chunk_size: int, head_dim: int, ssm_state_size: int, dtype) -> bool:
    """Return True when Backward Stage 3 qualifies for single-kernel fused SM100 TMEM."""
    return _can_use_sm100_tmem(chunk_size, head_dim, ssm_state_size, dtype) and (
        int(head_dim) == 64 and int(ssm_state_size) == 128
    )


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture."""
    cc_int = _get_gpu_compute_capability()
    if cc_int is None:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int >= 90:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int == 80:
        return _SMEM_BUDGET_AMPERE_BYTES
    return _SMEM_BUDGET_SMALL_GPU_BYTES


def _pass_configs_for_dtype(dtype) -> dict[str, bool]:
    """Enable fast-math SFU ``ex2.approx.ftz.f32`` for fp16/bf16 and disable warp specialization."""
    if jnp.dtype(dtype) in _LOW_PREC_DTYPES:
        return _FAST_MATH_PASS_CONFIGS
    return _NO_WS_PASS_CONFIGS


def _state_store_dtype(dtype):
    """Select compact storage dtype for chunk boundary states ``PrevStates`` / ``dZ``.

    Stores chunk boundary states in ``bfloat16`` for ``bfloat16`` inputs
    (preserving full float32 exponent range while halving HBM traffic across
    chunked forward/backward stages and halving saved remat HBM), while keeping
    exact ``float32`` recurrence state ``h_run``/``Hf``/``dH0`` and keeping
    ``float32`` storage for ``float16``/``float32`` inputs.
    """
    if jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
        return jnp.bfloat16
    return jnp.float32


_DECODE_FWD_CACHE: dict[tuple, callable] = {}
_CHUNK_STATES_CACHE: dict[tuple, callable] = {}
_STATE_PASS_CACHE: dict[tuple, callable] = {}
_CHUNK_OUT_CACHE: dict[tuple, callable] = {}
_BWD_DH_OUT_CACHE: dict[tuple, callable] = {}
_BWD_STATE_PASS_CACHE: dict[tuple, callable] = {}
_BWD_DB_DC_CACHE: dict[tuple, callable] = {}
_BWD_DX_DDT_CACHE: dict[tuple, callable] = {}
_BWD_STAGE3_FUSED_CACHE: dict[tuple, callable] = {}
_REDUCE_BHC_CACHE: dict[tuple, callable] = {}
_REDUCE_BHC_PAIR_CACHE: dict[tuple, callable] = {}
_FFI_CACHE: dict[tuple, callable] = {}
_FWD_STATES_CACHE: dict[tuple, callable] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_REDUCE_BH_CACHE: dict[tuple, callable] = {}
_REDUCE_GROUPS_CACHE: dict[tuple, callable] = {}
_INIT_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _use_chunked_path(seq_len: int, head_dim: int, ssm_state_size: int) -> bool:
    """Return True when the Tensor-Core chunked SSD path should be used."""
    return seq_len >= _MIN_CHUNKED_SEQ_LEN and head_dim >= _MIN_TC_DIM and ssm_state_size >= _MIN_TC_DIM


def _resolve_chunk_size(seq_len: int, dtype, chunk_size: int | None) -> int:
    """Resolve the chunk size for TileLang chunked SSD.

    Defaults to ``128`` for ``bfloat16``/``float16`` inputs with ``S >= 256``
    and ``64`` otherwise (keeping ``float32`` at ``64`` so SMEM stays <= 192 KB
    across Hopper and Blackwell GPUs).
    """
    canonical = jnp.dtype(dtype)
    if chunk_size is None:
        if seq_len >= _LARGE_SEQ_THRESHOLD and canonical in _LOW_PREC_DTYPES:
            return _LARGE_SEQ_CHUNK_SIZE
        return _DEFAULT_CHUNK_SIZE
    cs = int(chunk_size)
    if cs not in (32, 64, 128):
        raise ValueError(f"ssm2_tilelang chunk_size must be 32, 64, or 128, got {cs}.")
    if cs == 128 and canonical == jnp.dtype(jnp.float32):
        return _DEFAULT_CHUNK_SIZE
    return cs


def _get_decode_fwd_ffi(B, H, G, P, N, dtype, has_segment_ids: bool = False):
    has_seg = bool(has_segment_ids)
    key = (B, H, G, P, N, str(jnp.dtype(dtype)), has_seg)
    with _LOCK:
        cached = _DECODE_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_decode_fwd_prim_func(
            batch=B,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            dtype=dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, 1, H, P), dtype),
                jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            ),
            input_output_aliases={6: 1},
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_FWD_CACHE[key] = ffi
        return ffi


def _get_chunk_states_ffi(B, S, H, G, P, N, L, dtype, state_dtype=None, has_segment_ids: bool = False):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    st_dtype = _state_store_dtype(dtype) if state_dtype is None else jnp.dtype(state_dtype)
    use_sm100 = _can_use_sm100_tmem(L, P, N, dtype)
    key = (B, S, H, G, P, N, L, str(jnp.dtype(dtype)), str(st_dtype), has_seg, use_sm100)
    with _LOCK:
        cached = _CHUNK_STATES_CACHE.get(key)
        if cached is not None:
            return cached
        if use_sm100:
            prim = make_chunk_cumsum_and_states_sm100_tmem_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        else:
            prim = make_chunk_cumsum_and_states_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        out_specs = (
            jax.ShapeDtypeStruct((B, H, NC, L), jnp.float32),
            jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
        )
        if has_seg:
            out_specs = (*out_specs, jax.ShapeDtypeStruct((B, NC), jnp.int32))
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_specs,
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_STATES_CACHE[key] = ffi
        return ffi


def _get_state_passing_ffi(B, S, H, P, N, L, state_dtype=jnp.float32, has_segment_ids: bool = False):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    st_dtype = jnp.dtype(state_dtype)
    key = (B, S, H, P, N, L, str(st_dtype), has_seg)
    with _LOCK:
        cached = _STATE_PASS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_state_passing_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            head_dim=P,
            ssm_state_size=N,
            chunk_size=L,
            state_dtype=st_dtype,
            has_segment_ids=has_seg,
        )
        out_specs = (
            jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
            jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
        )
        if has_seg:
            out_specs = (*out_specs, jax.ShapeDtypeStruct((B, NC), jnp.int32))
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_specs,
            input_output_aliases={0: 0},
            pass_configs=_pass_configs_for_dtype(st_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_PASS_CACHE[key] = ffi
        return ffi


def _get_chunk_output_ffi(B, S, H, G, P, N, L, dtype, state_dtype=jnp.float32, has_segment_ids: bool = False):
    has_seg = bool(has_segment_ids)
    st_dtype = jnp.dtype(state_dtype)
    use_sm100 = _can_use_sm100_tmem(L, P, N, dtype)
    key = (B, S, H, G, P, N, L, str(jnp.dtype(dtype)), str(st_dtype), has_seg, use_sm100)
    with _LOCK:
        cached = _CHUNK_OUT_CACHE.get(key)
        if cached is not None:
            return cached
        if use_sm100:
            prim = make_chunk_output_sm100_tmem_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        else:
            prim = make_chunk_output_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, P), dtype),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_OUT_CACHE[key] = ffi
        return ffi


def _get_bwd_dh_out_ffi(B, S, H, G, P, N, L, dtype, state_dtype=None, has_segment_ids: bool = False):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    st_dtype = _state_store_dtype(dtype) if state_dtype is None else jnp.dtype(state_dtype)
    use_sm100 = _can_use_sm100_tmem(L, P, N, dtype)
    key = (B, S, H, G, P, N, L, str(jnp.dtype(dtype)), str(st_dtype), has_seg, use_sm100)
    with _LOCK:
        cached = _BWD_DH_OUT_CACHE.get(key)
        if cached is not None:
            return cached
        if use_sm100:
            prim = make_chunk_bwd_dh_out_sm100_tmem_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        else:
            prim = make_chunk_bwd_dh_out_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DH_OUT_CACHE[key] = ffi
        return ffi


def _get_bwd_state_passing_ffi(B, S, H, P, N, L, state_dtype=jnp.float32, has_segment_ids: bool = False):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    st_dtype = jnp.dtype(state_dtype)
    key = (B, S, H, P, N, L, str(st_dtype), has_seg)
    with _LOCK:
        cached = _BWD_STATE_PASS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_state_passing_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            head_dim=P,
            ssm_state_size=N,
            chunk_size=L,
            state_dtype=st_dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, H, NC, P, N), st_dtype),
                jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            ),
            input_output_aliases={0: 0},
            pass_configs=_pass_configs_for_dtype(st_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_STATE_PASS_CACHE[key] = ffi
        return ffi


def _get_bwd_db_dc_ffi(
    B,
    S,
    H,
    G,
    P,
    N,
    L,
    dtype,
    bc_out_dtype=None,
    state_dtype=jnp.float32,
    has_segment_ids: bool = False,
):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    eff_bc_dtype = jnp.float32 if bc_out_dtype is None else jnp.dtype(bc_out_dtype)
    st_dtype = jnp.dtype(state_dtype)
    use_sm100 = _can_use_sm100_tmem(L, P, N, dtype)
    smem_budget = _get_smem_budget_bytes()
    key = (
        B,
        S,
        H,
        G,
        P,
        N,
        L,
        str(jnp.dtype(dtype)),
        str(eff_bc_dtype),
        str(st_dtype),
        has_seg,
        smem_budget,
        use_sm100,
    )
    with _LOCK:
        cached = _BWD_DB_DC_CACHE.get(key)
        if cached is not None:
            return cached
        if use_sm100:
            prim = make_chunk_bwd_db_dc_sm100_tmem_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                bc_out_dtype=eff_bc_dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        else:
            prim = make_chunk_bwd_db_dc_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                bc_out_dtype=eff_bc_dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
                smem_budget_bytes=smem_budget,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, G, N), eff_bc_dtype),
                jax.ShapeDtypeStruct((B, S, G, N), eff_bc_dtype),
                jax.ShapeDtypeStruct((B, H, NC, L), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DB_DC_CACHE[key] = ffi
        return ffi


def _get_bwd_dx_ddt_ffi(B, S, H, G, P, N, L, dtype, state_dtype=jnp.float32, has_segment_ids: bool = False):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    st_dtype = jnp.dtype(state_dtype)
    use_sm100 = _can_use_sm100_tmem(L, P, N, dtype)
    key = (B, S, H, G, P, N, L, str(jnp.dtype(dtype)), str(st_dtype), has_seg, use_sm100)
    with _LOCK:
        cached = _BWD_DX_DDT_CACHE.get(key)
        if cached is not None:
            return cached
        if use_sm100:
            prim = make_chunk_bwd_dx_ddt_sm100_tmem_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        else:
            prim = make_chunk_bwd_dx_ddt_prim_func(
                batch=B,
                seq_len=S,
                num_heads=H,
                n_groups=G,
                head_dim=P,
                ssm_state_size=N,
                chunk_size=L,
                dtype=dtype,
                state_dtype=st_dtype,
                has_segment_ids=has_seg,
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, H, P), dtype),
                jax.ShapeDtypeStruct((B, S, H), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DX_DDT_CACHE[key] = ffi
        return ffi


def _get_bwd_stage3_fused_ffi(
    B,
    S,
    H,
    G,
    P,
    N,
    L,
    dtype,
    bc_out_dtype=None,
    state_dtype=jnp.float32,
    has_segment_ids: bool = False,
):
    NC = math.ceil(S / L)
    has_seg = bool(has_segment_ids)
    eff_bc_dtype = jnp.float32 if bc_out_dtype is None else jnp.dtype(bc_out_dtype)
    st_dtype = jnp.dtype(state_dtype)
    key = (B, S, H, G, P, N, L, str(jnp.dtype(dtype)), str(eff_bc_dtype), str(st_dtype), has_seg)
    with _LOCK:
        cached = _BWD_STAGE3_FUSED_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_chunk_bwd_stage3_fused_sm100_tmem_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            chunk_size=L,
            dtype=dtype,
            bc_out_dtype=eff_bc_dtype,
            state_dtype=st_dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, H, P), dtype),
                jax.ShapeDtypeStruct((B, S, G, N), eff_bc_dtype),
                jax.ShapeDtypeStruct((B, S, G, N), eff_bc_dtype),
                jax.ShapeDtypeStruct((B, S, H), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
                jax.ShapeDtypeStruct((B, H, NC), jnp.float32),
            ),
            pass_configs=_pass_configs_for_dtype(dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_STAGE3_FUSED_CACHE[key] = ffi
        return ffi


def _get_reduce_bhc(B, H, NC, dtype):
    key = (B, H, NC, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _REDUCE_BHC_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_bhc_prim_func(batch=B, num_heads=H, num_chunks=NC, dtype=dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((H,), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_BHC_CACHE[key] = ffi
        return ffi


def _get_reduce_bhc_pair(B, H, NC, a_dtype, d_dtype):
    key = (B, H, NC, str(jnp.dtype(a_dtype)), str(jnp.dtype(d_dtype)))
    with _LOCK:
        cached = _REDUCE_BHC_PAIR_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_bhc_pair_prim_func(
            batch=B,
            num_heads=H,
            num_chunks=NC,
            a_dtype=a_dtype,
            d_dtype=d_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((H,), a_dtype),
                jax.ShapeDtypeStruct((H,), d_dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_BHC_PAIR_CACHE[key] = ffi
        return ffi


def _get_ffi(B, S, H, G, P, N, dtype, has_segment_ids: bool = False):
    has_seg = bool(has_segment_ids)
    key = (B, S, H, G, P, N, str(jnp.dtype(dtype)), has_seg)
    with _LOCK:
        cached = _FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            dtype=dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, H, P), dtype),
                jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FFI_CACHE[key] = ffi
        return ffi


def _get_fwd_states_ffi(B, S, H, G, P, N, dtype, has_segment_ids: bool = False):
    has_seg = bool(has_segment_ids)
    key = (B, S, H, G, P, N, str(jnp.dtype(dtype)), has_seg)
    with _LOCK:
        cached = _FWD_STATES_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_states_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            dtype=dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, H, P), dtype),
                jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
                jax.ShapeDtypeStruct((B, S, H, P, N), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_STATES_CACHE[key] = ffi
        return ffi


def _get_bwd_ffi(B, S, H, G, P, N, dtype, has_segment_ids: bool = False):
    has_seg = bool(has_segment_ids)
    key = (B, S, H, G, P, N, str(jnp.dtype(dtype)), has_seg)
    with _LOCK:
        cached = _BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            head_dim=P,
            ssm_state_size=N,
            dtype=dtype,
            has_segment_ids=has_seg,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, S, H, P), jnp.float32),
                jax.ShapeDtypeStruct((B, H), jnp.float32),
                jax.ShapeDtypeStruct((B, S, H, N), jnp.float32),
                jax.ShapeDtypeStruct((B, S, H, N), jnp.float32),
                jax.ShapeDtypeStruct((B, H), jnp.float32),
                jax.ShapeDtypeStruct((B, S, H), jnp.float32),
                jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_CACHE[key] = ffi
        return ffi


def _get_init_ffi(B, S, H, P, N, dtype):
    key = (B, S, H, P, N, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _INIT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_init_state_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            head_dim=P,
            ssm_state_size=N,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, P, N), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INIT_CACHE[key] = ffi
        return ffi


@jax.custom_vjp
def _ssm2_init_state(x, Bp):
    B, S, H, P = x.shape
    N = Bp.shape[-1]
    return _get_init_ffi(B, S, H, P, N, x.dtype)(x)


def _ssm2_init_state_fwd(x, Bp):
    return _ssm2_init_state(x, Bp), None


def _ssm2_init_state_bwd(residual, g):
    return None, None


_ssm2_init_state.defvjp(_ssm2_init_state_fwd, _ssm2_init_state_bwd)


def _get_reduce_bh(B, H, dtype):
    key = (B, H, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _REDUCE_BH_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_bh_prim_func(batch=B, num_heads=H, dtype=dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((H,), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_BH_CACHE[key] = ffi
        return ffi


def _get_reduce_groups(B, S, H, G, N, dtype):
    key = (B, S, H, G, N, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _REDUCE_GROUPS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_bshn_to_bsgn_prim_func(
            batch=B,
            seq_len=S,
            num_heads=H,
            n_groups=G,
            ssm_state_size=N,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, G, N), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_GROUPS_CACHE[key] = ffi
        return ffi


def _run_chunked_fwd(x, A_f32, Bp_ts, C_ts, D_f32, dt_f32, initial_state, chunk_size: int):
    """Execute the 3-stage Tensor-Core chunked forward and return intermediates."""
    B, S, H, P = x.shape
    G = Bp_ts.shape[-2]
    N = Bp_ts.shape[-1]
    L = int(chunk_size)
    st_dtype = _state_store_dtype(x.dtype)

    dA_cumsum, states = _get_chunk_states_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype)(
        x, A_f32, Bp_ts, dt_f32
    )
    prev_states, hf = _get_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype)(states, dA_cumsum, initial_state)
    y = _get_chunk_output_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype)(
        x,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        dA_cumsum,
        prev_states,
    )
    return y, hf, dA_cumsum, prev_states


def _run_chunked_fwd_seg(x, A_f32, Bp_ts, C_ts, D_f32, dt_f32, initial_state, seg_i32, chunk_size: int):
    """Execute the 3-stage segmented Tensor-Core chunked forward and return intermediates."""
    B, S, H, P = x.shape
    G = Bp_ts.shape[-2]
    N = Bp_ts.shape[-1]
    L = int(chunk_size)
    st_dtype = _state_store_dtype(x.dtype)

    dA_cumsum, states, chunk_flags = _get_chunk_states_ffi(
        B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype, has_segment_ids=True
    )(
        x,
        A_f32,
        Bp_ts,
        dt_f32,
        seg_i32,
    )
    prev_states, hf, chunk_gates = _get_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype, has_segment_ids=True)(
        states,
        dA_cumsum,
        initial_state,
        chunk_flags,
    )
    y = _get_chunk_output_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype, has_segment_ids=True)(
        x,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        dA_cumsum,
        prev_states,
        seg_i32,
    )
    return y, hf, dA_cumsum, prev_states, chunk_gates


@functools.partial(jax.custom_vjp, nondiff_argnums=(7,))
def _ssm2_core(x, A, Bp, C, D, dt, initial_state, chunk_size: int):
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)

    if S == 1 and P >= 32:
        return _get_decode_fwd_ffi(B, H, G, P, N, x.dtype)(
            x,
            A_f32,
            Bp_ts,
            C_ts,
            D_f32,
            dt_f32,
            initial_state,
        )

    if _use_chunked_path(S, P, N):
        y, hf, _, _ = _run_chunked_fwd(x, A_f32, Bp_ts, C_ts, D_f32, dt_f32, initial_state, chunk_size)
        return y, hf

    return _get_ffi(B, S, H, G, P, N, x.dtype)(x, A_f32, Bp_ts, C_ts, D_f32, dt_f32, initial_state)


def _ssm2_fwd(x, A, Bp, C, D, dt, initial_state, chunk_size: int):
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)

    if _use_chunked_path(S, P, N):
        y, hf, dA_cumsum, prev_states = _run_chunked_fwd(
            x,
            A_f32,
            Bp_ts,
            C_ts,
            D_f32,
            dt_f32,
            initial_state,
            chunk_size,
        )
        # Tag chunked forward outputs and compact boundary states BEFORE returning
        # VJP residuals so selective remat policies (e.g. ``save_attn_ssm_fwd`` /
        # ``save_attn_ssm_moe_fwd``) allow JAX DCE to remove all three chunked
        # forward stages from the backward remat body.
        y = jax.ad_checkpoint.checkpoint_name(y, "ssm_fwd_out")
        dA_cumsum = jax.ad_checkpoint.checkpoint_name(dA_cumsum, "ssm_fwd_dA_cumsum")
        prev_states = jax.ad_checkpoint.checkpoint_name(prev_states, "ssm_fwd_prev_states")
        return (y, hf), (x, A, Bp, C, D, dt, initial_state, dA_cumsum, prev_states)

    y, hf, hall = _get_fwd_states_ffi(B, S, H, G, P, N, x.dtype)(
        x,
        A_f32,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        initial_state,
    )
    return (y, hf), (x, A, Bp, C, D, dt, initial_state, hall)


def _ssm2_bwd(chunk_size: int, residual, g):
    g_y, g_hf = g
    x = residual[0]
    Bp = residual[2]
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]

    if _use_chunked_path(S, P, N):
        x, A, Bp, C, D, dt, initial_state, dA_cumsum, prev_states = residual
        L = int(chunk_size)
        NC = math.ceil(S / L)
        st_dtype = _state_store_dtype(x.dtype)
        A_f32 = A.astype(jnp.float32)
        D_f32 = D.astype(jnp.float32)
        dt_f32 = dt.astype(jnp.float32)
        Bp_ts = Bp.astype(x.dtype)
        C_ts = C.astype(x.dtype)
        dY_ts = g_y.astype(x.dtype)
        dHf_f32 = g_hf.astype(jnp.float32)

        dH_out = _get_bwd_dh_out_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype)(dY_ts, C_ts, dA_cumsum)
        dZ, dH0 = _get_bwd_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype)(dH_out, dA_cumsum, dHf_f32)
        bc_out_dtype = Bp.dtype if Bp.dtype == C.dtype else jnp.float32
        if _can_use_sm100_fused_stage3(L, P, N, x.dtype):
            dX, dBp, dC, dDt, dA_bhc, dD_bhc = _get_bwd_stage3_fused_ffi(
                B,
                S,
                H,
                G,
                P,
                N,
                L,
                x.dtype,
                bc_out_dtype=bc_out_dtype,
                state_dtype=st_dtype,
            )(
                x,
                A_f32,
                Bp_ts,
                C_ts,
                D_f32,
                dt_f32,
                dA_cumsum,
                prev_states,
                dY_ts,
                dZ,
            )
        else:
            dBp, dC, ds1, dS_inter = _get_bwd_db_dc_ffi(
                B,
                S,
                H,
                G,
                P,
                N,
                L,
                x.dtype,
                bc_out_dtype=bc_out_dtype,
                state_dtype=st_dtype,
            )(
                x,
                Bp_ts,
                C_ts,
                dt_f32,
                dA_cumsum,
                prev_states,
                dY_ts,
                dZ,
            )
            dX, dDt, dA_bhc, dD_bhc = _get_bwd_dx_ddt_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype)(
                x,
                A_f32,
                Bp_ts,
                C_ts,
                D_f32,
                dt_f32,
                dA_cumsum,
                dY_ts,
                dZ,
                ds1,
                dS_inter,
            )
        dA, dD = _get_reduce_bhc_pair(B, H, NC, A.dtype, D.dtype)(dA_bhc, dD_bhc)
        return (
            dX,
            dA.astype(A.dtype),
            dBp.astype(Bp.dtype),
            dC.astype(C.dtype),
            dD.astype(D.dtype),
            dDt.astype(dt.dtype),
            dH0.astype(initial_state.dtype),
        )

    x, A, Bp, C, D, dt, initial_state, hall = residual
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)
    dX, dA_p, dBp_h, dC_h, dD_p, dDt, dH0 = _get_bwd_ffi(B, S, H, G, P, N, x.dtype)(
        x,
        A_f32,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        initial_state,
        hall,
        g_y.astype(x.dtype),
        g_hf.astype(jnp.float32),
    )
    dA = _get_reduce_bh(B, H, A.dtype)(dA_p)
    dD = _get_reduce_bh(B, H, D.dtype)(dD_p)
    dBp = dBp_h if G == H else _get_reduce_groups(B, S, H, G, N, jnp.float32)(dBp_h)
    dC = dC_h if G == H else _get_reduce_groups(B, S, H, G, N, jnp.float32)(dC_h)
    return (
        dX.astype(x.dtype),
        dA.astype(A.dtype),
        dBp.astype(Bp.dtype),
        dC.astype(C.dtype),
        dD.astype(D.dtype),
        dDt.astype(dt.dtype),
        dH0.astype(initial_state.dtype),
    )


_ssm2_core.defvjp(_ssm2_fwd, _ssm2_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8,))
def _ssm2_core_seg(x, A, Bp, C, D, dt, initial_state, segment_ids, chunk_size: int):
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)
    seg_i32 = segment_ids.astype(jnp.int32)

    if S == 1 and P >= 32:
        return _get_decode_fwd_ffi(B, H, G, P, N, x.dtype, has_segment_ids=True)(
            x,
            A_f32,
            Bp_ts,
            C_ts,
            D_f32,
            dt_f32,
            initial_state,
            seg_i32,
        )

    if _use_chunked_path(S, P, N):
        y, hf, _, _, _ = _run_chunked_fwd_seg(
            x,
            A_f32,
            Bp_ts,
            C_ts,
            D_f32,
            dt_f32,
            initial_state,
            seg_i32,
            chunk_size,
        )
        return y, hf

    return _get_ffi(B, S, H, G, P, N, x.dtype, has_segment_ids=True)(
        x,
        A_f32,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        initial_state,
        seg_i32,
    )


def _ssm2_seg_fwd(x, A, Bp, C, D, dt, initial_state, segment_ids, chunk_size: int):
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)
    seg_i32 = segment_ids.astype(jnp.int32)

    if _use_chunked_path(S, P, N):
        y, hf, dA_cumsum, prev_states, chunk_gates = _run_chunked_fwd_seg(
            x,
            A_f32,
            Bp_ts,
            C_ts,
            D_f32,
            dt_f32,
            initial_state,
            seg_i32,
            chunk_size,
        )
        y = jax.ad_checkpoint.checkpoint_name(y, "ssm_fwd_out")
        dA_cumsum = jax.ad_checkpoint.checkpoint_name(dA_cumsum, "ssm_fwd_dA_cumsum")
        prev_states = jax.ad_checkpoint.checkpoint_name(prev_states, "ssm_fwd_prev_states")
        chunk_gates = jax.ad_checkpoint.checkpoint_name(chunk_gates, "ssm_fwd_chunk_gates")
        return (y, hf), (x, A, Bp, C, D, dt, initial_state, seg_i32, dA_cumsum, prev_states, chunk_gates)

    y, hf, hall = _get_fwd_states_ffi(B, S, H, G, P, N, x.dtype, has_segment_ids=True)(
        x,
        A_f32,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        initial_state,
        seg_i32,
    )
    return (y, hf), (x, A, Bp, C, D, dt, initial_state, seg_i32, hall)


def _ssm2_seg_bwd(chunk_size: int, residual, g):
    g_y, g_hf = g
    x = residual[0]
    Bp = residual[2]
    B, S, H, P = x.shape
    G = Bp.shape[-2]
    N = Bp.shape[-1]

    if _use_chunked_path(S, P, N):
        x, A, Bp, C, D, dt, initial_state, seg_i32, dA_cumsum, prev_states, chunk_gates = residual
        L = int(chunk_size)
        NC = math.ceil(S / L)
        st_dtype = _state_store_dtype(x.dtype)
        A_f32 = A.astype(jnp.float32)
        D_f32 = D.astype(jnp.float32)
        dt_f32 = dt.astype(jnp.float32)
        Bp_ts = Bp.astype(x.dtype)
        C_ts = C.astype(x.dtype)
        dY_ts = g_y.astype(x.dtype)
        dHf_f32 = g_hf.astype(jnp.float32)

        dH_out = _get_bwd_dh_out_ffi(B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype, has_segment_ids=True)(
            dY_ts,
            C_ts,
            dA_cumsum,
            seg_i32,
        )
        dZ, dH0 = _get_bwd_state_passing_ffi(B, S, H, P, N, L, state_dtype=st_dtype, has_segment_ids=True)(
            dH_out,
            dA_cumsum,
            dHf_f32,
            chunk_gates,
        )
        bc_out_dtype = Bp.dtype if Bp.dtype == C.dtype else jnp.float32
        if _can_use_sm100_fused_stage3(L, P, N, x.dtype):
            dX, dBp, dC, dDt, dA_bhc, dD_bhc = _get_bwd_stage3_fused_ffi(
                B,
                S,
                H,
                G,
                P,
                N,
                L,
                x.dtype,
                bc_out_dtype=bc_out_dtype,
                state_dtype=st_dtype,
                has_segment_ids=True,
            )(
                x,
                A_f32,
                Bp_ts,
                C_ts,
                D_f32,
                dt_f32,
                dA_cumsum,
                prev_states,
                dY_ts,
                dZ,
                seg_i32,
            )
        else:
            dBp, dC, ds1, dS_inter = _get_bwd_db_dc_ffi(
                B,
                S,
                H,
                G,
                P,
                N,
                L,
                x.dtype,
                bc_out_dtype=bc_out_dtype,
                state_dtype=st_dtype,
                has_segment_ids=True,
            )(
                x,
                Bp_ts,
                C_ts,
                dt_f32,
                dA_cumsum,
                prev_states,
                dY_ts,
                dZ,
                seg_i32,
            )
            dX, dDt, dA_bhc, dD_bhc = _get_bwd_dx_ddt_ffi(
                B, S, H, G, P, N, L, x.dtype, state_dtype=st_dtype, has_segment_ids=True
            )(
                x,
                A_f32,
                Bp_ts,
                C_ts,
                D_f32,
                dt_f32,
                dA_cumsum,
                dY_ts,
                dZ,
                ds1,
                dS_inter,
                seg_i32,
            )
        dA, dD = _get_reduce_bhc_pair(B, H, NC, A.dtype, D.dtype)(dA_bhc, dD_bhc)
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

    x, A, Bp, C, D, dt, initial_state, seg_i32, hall = residual
    A_f32 = A.astype(jnp.float32)
    D_f32 = D.astype(jnp.float32)
    dt_f32 = dt.astype(jnp.float32)
    Bp_ts = Bp.astype(x.dtype)
    C_ts = C.astype(x.dtype)
    dX, dA_p, dBp_h, dC_h, dD_p, dDt, dH0 = _get_bwd_ffi(B, S, H, G, P, N, x.dtype, has_segment_ids=True)(
        x,
        A_f32,
        Bp_ts,
        C_ts,
        D_f32,
        dt_f32,
        initial_state,
        hall,
        g_y.astype(x.dtype),
        g_hf.astype(jnp.float32),
        seg_i32,
    )
    dA = _get_reduce_bh(B, H, A.dtype)(dA_p)
    dD = _get_reduce_bh(B, H, D.dtype)(dD_p)
    dBp = dBp_h if G == H else _get_reduce_groups(B, S, H, G, N, jnp.float32)(dBp_h)
    dC = dC_h if G == H else _get_reduce_groups(B, S, H, G, N, jnp.float32)(dC_h)
    return (
        dX.astype(x.dtype),
        dA.astype(A.dtype),
        dBp.astype(Bp.dtype),
        dC.astype(C.dtype),
        dD.astype(D.dtype),
        dDt.astype(dt.dtype),
        dH0.astype(initial_state.dtype),
        None,
    )


_ssm2_core_seg.defvjp(_ssm2_seg_fwd, _ssm2_seg_bwd)


def ssm2_tilelang(
    x,
    A,
    Bp,
    C,
    D,
    dt,
    *,
    initial_state=None,
    segment_ids=None,
    chunk_size: int | None = None,
):
    """SSM-2 (Mamba-2 SSD) forward + backward via native TileLang kernels.

    ``Bp`` / ``C`` keep their grouped shape ``(B, S, G, N)``. Supports mixed
    precision (e.g. bf16 ``x/Bp/C`` with fp32 ``A/D/dt``) and optional native
    packed ``segment_ids`` isolation. Dispatches to:

    * Specialized tiled single-step decode for ``S == 1``.
    * Tensor-Core chunked SSD (``chunk_size=128`` default for ``bf16``/``fp16``
      at ``S >= 256``, else ``64``) for ``S > 16, P >= 16, N >= 16``.
    * Fused serial CTA scan for short sequences / tiny dims.

    Args:
        x: Input tensor ``(B, S, H, P)``.
        A: Per-head log-eigenvalue ``(H,)``.
        Bp: Grouped B projection ``(B, S, G, N)``.
        C: Grouped C projection ``(B, S, G, N)``.
        D: Per-head skip weight ``(H,)``.
        dt: Per-head step size ``(B, S, H)``.
        initial_state: Optional initial state ``(B, H, P, N)``; defaults to zeros.
        segment_ids: Optional packed segment IDs ``(B, S)`` int32 where negative
            IDs represent padding and positive ID transitions reset state.
        chunk_size: Optional chunk length in ``{32, 64, 128}`` (default ``128``
            for ``bf16``/``fp16`` with ``S >= 256``, else ``64``).

    Returns:
        Tuple ``(y, hf)`` with ``y`` of shape ``(B, S, H, P)`` in ``x.dtype``
        and ``hf`` of shape ``(B, H, P, N)`` in ``float32``.
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("ssm2_tilelang requires tilelang + jax_tvm_ffi.")
    eff_chunk_size = _resolve_chunk_size(int(x.shape[1]), x.dtype, chunk_size)
    if initial_state is None:
        initial_state = _ssm2_init_state(x, Bp)
    else:
        initial_state = initial_state.astype(jnp.float32)
    if segment_ids is None:
        return _ssm2_core(x, A, Bp, C, D, dt, initial_state, eff_chunk_size)
    if tuple(segment_ids.shape) != tuple(x.shape[:2]):
        raise ValueError(
            f"ssm2_tilelang segment_ids shape {tuple(segment_ids.shape)} must match x[:2] {tuple(x.shape[:2])}."
        )
    return _ssm2_core_seg(x, A, Bp, C, D, dt, initial_state, segment_ids, eff_chunk_size)
